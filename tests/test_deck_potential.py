"""Learned deck-quality potential phi(loadout) = P(heart win).

The critic's auxiliary head cannot serve as the PBRS potential: replayed on real
Act-3-clear loadouts it predicts 0.0052 at Act-4 entry against a realised 20.8%,
AUC 0.393 offline and 0.340 online (`[AUX]` telemetry over 624 entries) -- the
4/4 winners scored LOWEST. A potential that is worse than blind is not a no-op,
because the telescope redistributes within-episode credit along an anti-
correlated axis.

`tools/fit_deck_potential.py` instead fits P(heart win) directly to the OUTCOMES
stored in `champion_decks.json` (every Act-3-clear run records its deck, relics
and `is_win`). The weights live on the obs card/relic block, so scoring a macro
observation needs no extra rollout bookkeeping:
`obs[14:234]` is the deck (card counts in 1/7 units) and `obs[234:412]` the
relics, the same encoding `obs_vec()` produces on both ends.

These tests pin the encoding round-trip, the deck-size normalisation (without it
phi mostly measures deck size, so shaping would reward taking every card), and
the telescope that keeps the episode total equal to the real bounty.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

import torch  # noqa: E402

from slay_next.training.train_coevolution import (  # noqa: E402
    BASE_OBS_DIM,
    DECK_PHI_CARD_OFF,
    DECK_PHI_RELIC_OFF,
    DECK_PHI_RELIC_SLOTS,
    OBS_CARD_CAP,
    _norm_card_key,
    _obs_cards,
    _obs_cards_norm,
    _obs_relics,
    apply_heart_potential,
    deck_heart_prob,
    load_deck_potential,
)

STARTER = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"]
N_FEAT = (DECK_PHI_RELIC_OFF - DECK_PHI_CARD_OFF) + DECK_PHI_RELIC_SLOTS


def obs_for(deck: list[str], relics: list[str]) -> torch.Tensor:
    """The card+relic block exactly as `obs_vec()` writes it."""
    o = torch.zeros(BASE_OBS_DIM)
    for c in deck:
        up = "+" in c
        base = c.split("+")[0].strip()
        slot = _obs_cards_norm.get(_norm_card_key(base), _obs_cards.get(base))
        if slot is not None and 0 <= slot < OBS_CARD_CAP:
            i = DECK_PHI_CARD_OFF + slot * 2 + (1 if up else 0)
            o[i] = min(1.0, float(o[i]) + 1.0 / 7.0)
    for r in relics:
        slot = _obs_relics.get(r)
        if slot is not None and 0 <= slot < DECK_PHI_RELIC_SLOTS:
            o[DECK_PHI_RELIC_OFF + slot] = 1.0
    return o


def make_spec(w=None, normalize=True, b=0.0):
    """A spec whose weights are hand-set, so the assertions are exact."""
    w = list(w) if w is not None else [0.0] * N_FEAT
    assert len(w) == N_FEAT
    return {
        "version": 1, "kind": "deck_heart_potential", "obs_dim": N_FEAT,
        "mean": [0.0] * N_FEAT, "std": [1.0] * N_FEAT, "w": w, "b": b,
        "deck_normalize": normalize, "n": 0, "positives": 0, "cv_auc": 0.0,
    }


def card_slot_index(card: str, upgraded: bool = False) -> int:
    slot = _obs_cards_norm.get(_norm_card_key(card), _obs_cards.get(card))
    assert slot is not None, card
    return DECK_PHI_CARD_OFF + slot * 2 + (1 if upgraded else 0) - DECK_PHI_CARD_OFF


def relic_slot_index(relic: str) -> int:
    slot = _obs_relics[relic]
    return (DECK_PHI_RELIC_OFF - DECK_PHI_CARD_OFF) + slot


def test_zero_weights_is_the_prior():
    spec = make_spec(b=0.0)
    p = deck_heart_prob(torch.stack([obs_for(STARTER, [])]), spec)
    assert abs(float(p[0]) - 0.5) < 1e-6


def test_card_fraction_normalisation_kills_the_deck_size_confound():
    """A bloated copy of the starter deck must NOT score higher than the starter.

    With raw 1/7-unit counts a 30-card pile out-scores a 10-card deck no matter
    what is in it, and PBRS would reward taking every card offered. The fit and
    `deck_heart_prob` both divide by the capped slot sum, so phi is about
    composition.
    """
    spec = make_spec(w=[0.0] * N_FEAT, normalize=True, b=0.0)
    spec["w"][card_slot_index("Strike_R")] = 1.0
    # Same composition, twice the copies, no slot hits the 7-card cap -> identical phi.
    d3 = ["Strike_R", "Defend_R", "Bash"]
    small = float(deck_heart_prob(torch.stack([obs_for(d3, [])]), spec)[0])
    doubled = float(deck_heart_prob(torch.stack([obs_for(d3 * 2, [])]), spec)[0])
    assert abs(small - doubled) < 1e-5, (small, doubled)
    # And padding a deck with a thick starter pile must not raise phi either: past
    # the per-slot cap the extra copies stop counting, so the Strike fraction falls.
    thin = float(deck_heart_prob(torch.stack([obs_for(STARTER, [])]), spec)[0])
    fat = float(deck_heart_prob(torch.stack([obs_for(STARTER * 3, [])]), spec)[0])
    assert fat <= thin + 1e-6, (thin, fat)


def test_raw_counts_mode_is_still_supported():
    spec = make_spec(w=[0.0] * N_FEAT, normalize=False, b=0.0)
    spec["w"][card_slot_index("Strike_R")] = 1.0
    thin = float(deck_heart_prob(torch.stack([obs_for(STARTER, [])]), spec)[0])
    fat = float(deck_heart_prob(torch.stack([obs_for(STARTER * 3, [])]), spec)[0])
    assert fat > thin + 0.05, (thin, fat)


def test_relic_indicators_move_the_potential():
    spec = make_spec(w=[0.0] * N_FEAT, b=0.0)
    spec["w"][relic_slot_index("TungstenRod")] = 2.0
    without = float(deck_heart_prob(torch.stack([obs_for(STARTER, [])]), spec)[0])
    with_rod = float(deck_heart_prob(torch.stack([obs_for(STARTER, ["TungstenRod"])]), spec)[0])
    assert with_rod > without
    # sigmoid(2.0) = 0.8808
    assert abs(with_rod - 0.880797) < 1e-5


def test_load_deck_potential_rejects_wrong_shapes(tmp_path):
    good = make_spec()
    p = tmp_path / "good.json"
    p.write_text(json.dumps(good), encoding="utf-8")
    assert load_deck_potential(str(p))["kind"] == "deck_heart_potential"

    bad_kind = dict(good, kind="something_else")
    p2 = tmp_path / "bad_kind.json"
    p2.write_text(json.dumps(bad_kind), encoding="utf-8")
    with pytest.raises(ValueError):
        load_deck_potential(str(p2))

    bad_len = dict(good, w=[0.0] * 7)
    p3 = tmp_path / "bad_len.json"
    p3.write_text(json.dumps(bad_len), encoding="utf-8")
    with pytest.raises(ValueError):
        load_deck_potential(str(p3))


def test_telescope_preserves_the_bounty_with_a_deck_potential():
    """The whole point: totals stay equal to the real bounty for ANY phi.

    `apply_heart_potential` replaces the terminal spike by
    floor + hp + gamma*phi(s') - phi(s) with phi(terminal) = coef on a win and 0
    otherwise, so the discounted episode total is (bounty - phi(s_0)) regardless
    of the potential -- deck picks get credited early, and nothing is invented.
    """
    gamma = 0.995
    coef = 3.0
    floor_terms = [1.0 / 55.0] * 6
    hp_terms = [0.0] * 6
    phis = [coef * v for v in (0.10, 0.12, 0.40, 0.40, 0.80, 0.95)]
    # A WIN: the terminal potential is the real bounty.
    win = apply_heart_potential(floor_terms, hp_terms, phis, coef, gamma)
    total = sum((gamma ** t) * r for t, r in enumerate(win))
    expected = sum((gamma ** t) * (f + h) for t, (f, h) in enumerate(zip(floor_terms, hp_terms)))
    # Exact telescope: sum_t gamma^t (gamma*phi_{t+1} - phi_t) = gamma^T * phi_T - phi_0.
    expected += (gamma ** len(phis)) * coef - phis[0]
    assert abs(total - expected) < 1e-9
    # A LOSS: the terminal potential is 0, so the episode total is -phi(s_0) (plus floors).
    lose = apply_heart_potential(floor_terms, hp_terms, phis, 0.0, gamma)
    total_l = sum((gamma ** t) * r for t, r in enumerate(lose))
    expected_l = sum((gamma ** t) * (f + h) for t, (f, h) in enumerate(zip(floor_terms, hp_terms)))
    assert abs(total_l - (expected_l - phis[0])) < 1e-9
    # And the shaping is exactly zero at steps where the deck did not change.
    flat = [coef * 0.3] * 6
    flat_r = apply_heart_potential(floor_terms, hp_terms, flat, 0.0, gamma)
    for t in range(5):
        assert abs(flat_r[t] - floor_terms[t] - (gamma - 1.0) * flat[t]) < 1e-9


def test_fitted_potential_ranks_the_known_heart_tech_above_a_starter_deck():
    """Sanity-check the SHIPPED fit, not the encoding.

    Skipped when data/deck_potential.json is absent (it is a gitignored artifact
    regenerated by tools/fit_deck_potential.py from the live champion pool).
    """
    path = os.path.join(ROOT, "data", "deck_potential.json")
    if not os.path.exists(path):
        pytest.skip("no fitted deck potential on disk")
    spec = load_deck_potential(path)
    starter = float(deck_heart_prob(torch.stack([obs_for(STARTER, [])]), spec)[0])
    # Tungsten Rod nullifies Beat of Death 1 and Torii shrinks every small hit:
    # both are the human-verified heart-tech relics, and the fit re-derives them
    # from outcomes alone.
    rod = float(deck_heart_prob(
        torch.stack([obs_for(STARTER, ["TungstenRod", "SneckoEye"])]), spec)[0])
    assert rod > starter, (starter, rod)
    assert 0.0 <= starter <= 1.0 and 0.0 <= rod <= 1.0

def test_fit_block_and_runtime_scoring_agree():
    """The fit sees `deck_obs_block()` (card FRACTIONS); the rollout sees the raw
    macro observation and `deck_heart_prob()` turns it into fractions itself. If
    those two paths disagree by even one slot index, the shipped potential is
    scoring a different vector than the one it was fitted on -- silently."""
    from slay_next.training.train_coevolution import deck_obs_block

    torch.manual_seed(3)
    w = torch.zeros(N_FEAT)
    for i in (card_slot_index("DemonForm", True), card_slot_index("Impervious", True),
              relic_slot_index("TungstenRod"), relic_slot_index("SneckoEye"),
              card_slot_index("Strike_R"), card_slot_index("Bash")):
        w[i] = float(torch.randn(1).item())
    spec = make_spec(w=[float(v) for v in w], normalize=True, b=0.25)

    deck = STARTER + ["DemonForm+", "Impervious+"]
    relics = ["TungstenRod", "SneckoEye"]
    block = deck_obs_block(deck, relics)
    assert abs(float(block.sum()) - (1.0 + len(relics))) < 1e-4, float(block.sum())
    # Fractions sum to 1 over the card block.
    card_frac = float(block[:DECK_PHI_RELIC_OFF - DECK_PHI_CARD_OFF].sum())
    assert abs(card_frac - 1.0) < 1e-5

    p_fit = float(torch.sigmoid(block @ torch.tensor(spec["w"]) + spec["b"]))
    p_run = float(deck_heart_prob(torch.stack([obs_for(deck, relics)]), spec)[0])
    assert abs(p_fit - p_run) < 1e-5, (p_fit, p_run)


def test_in_process_fit_produces_a_loadable_spec(tmp_path):
    """`fit_deck_potential_from_rows` is what `--macro-deck-potential-refit-every`
    calls mid-run, so its output must load through the same validator the trainer
    uses at startup."""
    from slay_next.training.train_coevolution import fit_deck_potential_from_rows

    # A separable synthetic problem: decks with DemonForm+ win, decks without lose.
    rows = []
    for i in range(30):
        win = i % 3 == 0
        deck = list(STARTER) + (["DemonForm+"] if win else ["Anger"])
        rows.append({"deck": deck, "relics": ["TungstenRod"] if win else [],
                     "win": win})
    spec = fit_deck_potential_from_rows(rows, l2=0.3)
    assert spec["kind"] == "deck_heart_potential"
    assert spec["n"] == 30 and spec["positives"] == 10
    assert spec["cv_auc"] > 0.5
    # phi is calibrated: the mean over the pool equals the base rate.
    from slay_next.training.train_coevolution import deck_obs_block
    X = torch.stack([deck_obs_block(r["deck"], r["relics"]) for r in rows])
    p = torch.sigmoid((X @ torch.tensor(spec["w"])) + spec["b"])
    assert abs(float(p.mean()) - 10 / 30) < 0.02, float(p.mean())
    out = tmp_path / "spec.json"
    import json as _json
    out.write_text(_json.dumps({k: v for k, v in spec.items() if k != "_diag"}), encoding="utf-8")
    assert load_deck_potential(str(out))["cv_auc"] == spec["cv_auc"]


def test_load_champion_pool_rows_filters_and_dedups(tmp_path):
    from slay_next.training.train_coevolution import load_champion_pool_rows

    good = {"deck": list(STARTER) + ["DemonForm+"], "relics": ["TungstenRod"],
            "floor": 52, "is_win": True, "max_hp": 80, "hp": 80, "gold": 0}
    too_low = dict(good, floor=40, is_win=False)
    dup = dict(good)
    tiny = dict(good, deck=["Strike_R"], floor=55)
    legacy_list = list(STARTER)          # format-1 entry: no labels, must be skipped
    p = tmp_path / "champion_decks.json"
    p.write_text(json.dumps({"champions": [good, too_low, dup, tiny, legacy_list]}),
                 encoding="utf-8")
    rows = load_champion_pool_rows([str(p)], min_floor=51)
    assert len(rows) == 1, rows
    assert rows[0]["win"] is True and rows[0]["floor"] == 52
    # Missing / unreadable files are skipped, never fatal (a refit must not stop training).
    assert load_champion_pool_rows([str(tmp_path / "nope.json")]) == []

def test_deck_log_roundtrip(tmp_path):
    """--deck-log exists because the champion pool is capped at 150 entries: a
    4000-game phase produces ~900 Act-3-clear decks and throws ~85% away, and
    those decks are the ONLY training data for phi(deck). The log must be
    readable straight back by the refit loader."""
    from slay_next.training.train_coevolution import append_deck_log, load_champion_pool_rows

    log = tmp_path / "deck_log.jsonl"
    base = {"deck_cards": list(STARTER) + ["DemonForm+"], "seed": 7,
            "loadout": {"relics": ["TungstenRod"], "max_hp": 80, "hp": 40, "gold": 120}}
    append_deck_log(str(log), dict(base, floor=52, win=True))
    append_deck_log(str(log), dict(base, floor=41, win=False))          # not Act-3 clear
    append_deck_log(str(log), dict(base, floor=55, win=False,
                                  deck_cards=list(STARTER) + ["Anger"],      # different deck
                                  loadout={"relics": [], "max_hp": 80}))
    with open(log, encoding="utf-8") as f:
        lines = [ln for ln in f.read().splitlines() if ln.strip()]
    assert len(lines) == 3
    rows = load_champion_pool_rows([str(log)], min_floor=51)
    assert len(rows) == 2, rows
    wins = sorted(r["win"] for r in rows)
    assert wins == [False, True]
    assert all(r["floor"] >= 51 and len(r["deck"]) >= 10 for r in rows)
    # Deduping also covers a deck that appears in BOTH the log and a pool file.
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"champions": [
        {"deck": list(STARTER) + ["DemonForm+"], "relics": ["TungstenRod"],
         "floor": 52, "is_win": True}]}), encoding="utf-8")
    rows2 = load_champion_pool_rows([str(log), str(pool)], min_floor=51)
    assert len(rows2) == 2, rows2
