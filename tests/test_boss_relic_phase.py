"""Epoch 5 (fidelity39-boss-relic-epoch5): the boss chest is a macro decision.

The Rust engine now ends the boss card reward in `RunPhase::BossRelic` with three
distinct candidates and expects `step_macro(i)` to grant one of them. This test
locks the Python contract that the trainer depends on:

* `build_choices` maps BOSS_RELIC to the SAME descriptor shape as the treasure
  chest (DT_SHOP + SITEM=1 + relic slot), so no obs dimension changes and the
  existing weights already carry a prior for "take this relic";
* every candidate carries exactly one relic-slot feature, and the three slots are
  distinct, so the scorer can actually tell the candidates apart;
* nothing is offered as pass/skip, and an empty candidate list degrades safely.
"""

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "slay_next"))

from slay_next.training.train_coevolution import (
    DT_SHOP,
    OFF_CARD,
    OFF_DTYPE,
    OFF_PASS,
    OFF_SITEM,
    OFF_SPRICE,
    VOCAB_CAP,
    _relic_slot,
    boss_relic_act,
    build_choices,
)

BOSS_CHOICES = ["SneckoEye", "TinyHouse", "CoffeeDripper"]


class DummyBossEngine:
    """Minimal engine stub: only the BOSS_RELIC surface is used."""

    def __init__(self, choices=None):
        self._choices = BOSS_CHOICES if choices is None else choices

    def phase_str(self):
        return "BOSS_RELIC"

    def valid_actions(self):
        return list(range(len(self._choices)))

    def get_boss_relic_choices(self):
        return list(self._choices)


def _relic_slots(desc):
    """(slot, value) pairs of the live relic region of one descriptor."""
    return [(i, desc[OFF_CARD + i]) for i in range(VOCAB_CAP) if desc[OFF_CARD + i] != 0.0]


def test_boss_relic_phase_returns_three_scored_candidates():
    kind, descs, actions = build_choices(DummyBossEngine())

    assert kind == "boss_relic"
    assert actions == [0, 1, 2], "exec actions are the candidate indices"
    assert len(descs) == 3

    for i, desc in enumerate(descs):
        assert desc[OFF_DTYPE + DT_SHOP] == 1.0, f"candidate {i} must be a shop-style pick"
        assert desc[OFF_SITEM + 1] == 1.0, f"candidate {i} must be an item choice"
        assert desc[OFF_PASS] == 0.0, f"candidate {i} must NOT be encoded as pass/skip"
        assert desc[OFF_SPRICE] == 0.0, "boss relics are free"
        slots = _relic_slots(desc)
        assert len(slots) == 1, f"candidate {i} must set exactly one relic slot, got {slots}"
        assert slots[0][1] == 1.0


def test_boss_relic_candidates_have_distinct_slots_matching_their_names():
    _, descs, _ = build_choices(DummyBossEngine())

    expected = [_relic_slot(name) for name in BOSS_CHOICES]
    assert all(s is not None for s in expected), (
        "every pool relic must exist in macro_obs_relics.json; "
        f"missing: {[n for n, s in zip(BOSS_CHOICES, expected) if s is None]}"
    )
    got = [_relic_slots(d)[0][0] for d in descs]
    assert got == expected, f"slot order must follow the engine's candidate order: {got} != {expected}"
    assert len(set(got)) == len(got), f"slots must be distinct, got {got}"


def test_boss_relic_relic_slot_is_spelling_insensitive():
    """The engine reports CamelCase, the JSON also carries spaced names."""
    assert _relic_slot("SneckoEye") == _relic_slot("Snecko Eye") == _relic_slot("SNECKO_EYE") == 62
    assert _relic_slot("sneckoeye") == 62
    assert _relic_slot("NotARealRelic") is None
    assert _relic_slot("") is None


def test_boss_relic_without_candidates_is_safe():
    """No candidates -> no macro decision: the shared `not acts` guard returns the
    bare phase (no rows), which the trainer treats as "nothing to score"."""
    kind, descs, actions = build_choices(DummyBossEngine([]))
    assert kind == "BOSS_RELIC", "empty candidate list must not synthesize rows"
    assert descs == [] and actions == [], "no candidates -> no rows, no crash"


def test_boss_relic_unknown_relic_name_still_yields_a_descriptor():
    """A relic outside the 179-slot vocab must not drop the candidate."""
    kind, descs, actions = build_choices(DummyBossEngine(["TotallyUnknownRelic", "Sozu"]))
    assert kind == "boss_relic"
    assert actions == [0, 1]
    assert _relic_slots(descs[0]) == [], "unknown name -> no slot bit, but row still exists"
    assert len(_relic_slots(descs[1])) == 1


def test_boss_relic_act_is_the_act_that_just_ended():
    """The chest sits ON the boss floor, so act = the act that just ended.

    This is the axis the tax telemetry splits on: a Sozu/Ectoplasm taken at floor 16
    costs two acts of income, the same relic at floor 50 costs none, and a flat
    histogram (ep14: Ectoplasm 432, Sozu 423) cannot tell those apart.
    """
    assert boss_relic_act(16) == 1
    assert boss_relic_act(33) == 2
    assert boss_relic_act(50) == 3
    # Only 16/33/50 are chest floors. The label is read from the floor BEFORE the
    # pick resolves (execute_boss_relic_choice advances the act), and the smoke run
    # of 2026-10-30 confirmed the reading: 8 runs, 10 chests -> a1 7 (floor 16) and
    # a2 3 (floor 33), zero a3 with no Act-3 clear. A post-resolve read would have
    # reported every one of them one act too late.
    assert boss_relic_act(17) == 2 and boss_relic_act(34) == 3


def test_real_engine_has_no_pending_boss_relic_on_a_fresh_run():
    """The accessor must exist and be empty outside the phase (three-end contract)."""
    import sts_rust_engine as eng

    if not hasattr(eng, "RustFullRunEnv"):
        pytest.skip("RustFullRunEnv binding not available in this build")
    env = eng.RustFullRunEnv(1234, 0.0)
    assert hasattr(env, "get_boss_relic_choices"), (
        "py_binding must expose get_boss_relic_choices() for the epoch-5 phase"
    )
    assert env.get_boss_relic_choices() == []
