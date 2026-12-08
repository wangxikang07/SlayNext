"""The --force-map random arm: a denominator for the learned map judgement.

Context (approved plan, stage E2): MAP is the most frequent macro surface (16.1
decisions per run in the [PREFLIGHT] telemetry) and no counterfactual arm has ever
touched it, so "what is the map prior worth in floors" has never been measured. The
arm must be deterministic at any --workers (the run is a measurement, not a roll of
dice) and must never fire on another surface.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.eval_sim_search import map_hook  # noqa: E402


def _ctx(acts, chosen=0, phase="MAP"):
    return {"phase": phase, "exec_actions": acts, "chosen_idx": chosen}


def test_off_by_default_and_silent_on_other_surfaces():
    assert map_hook("none") is None
    hook = map_hook("random")
    assert hook(_ctx([0, 1], phase="CARD_REWARD")) is None
    assert hook(_ctx([0, 1], phase="SHOP")) is None


def test_always_returns_a_legal_index():
    hook = map_hook("random")
    for n in (2, 3, 4, 5, 6):
        for _ in range(20):
            got = hook(_ctx(list(range(n))))
            assert isinstance(got, int) and 0 <= got < n


def test_deterministic_across_instances():
    """Two processes must walk the same map: the arm is a measurement."""
    a, b = map_hook("random"), map_hook("random")
    seq_a = [a(_ctx([0, 1, 2, 3])) for _ in range(40)]
    seq_b = [b(_ctx([0, 1, 2, 3])) for _ in range(40)]
    assert seq_a == seq_b


def test_visits_every_node_and_is_not_an_argmax_in_disguise():
    """A multiplier that only ever picked node 0 would measure nothing."""
    hook = map_hook("random")
    seen = {hook(_ctx([0, 1, 2, 3, 4])) for _ in range(200)}
    assert seen == {0, 1, 2, 3, 4}


def test_single_candidate_is_not_steering():
    hook = map_hook("random")
    assert hook(_ctx([7])) is None


def test_stats_count_steers_and_overrides():
    stats = {}
    hook = map_hook("random", stats)
    ctx = _ctx([0, 1, 2, 3], chosen=99)
    hook(ctx)
    hook(dict(ctx, chosen_idx=0))
    assert stats["map_steers"] == 2
    assert stats["map_overrides"] in (1, 2), "chosen_idx 99 never matches, so >=1 override"


def test_wired_into_cli_and_dump():
    src = open(os.path.join(ROOT, "tools", "eval_sim_search.py"), encoding="utf-8").read()
    assert '"--force-map"' in src
    assert '"force_map": args.force_map' in src
    assert "force_map)" in src, "the value has to reach the worker task tuple"