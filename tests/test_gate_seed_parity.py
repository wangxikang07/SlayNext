import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import real_gate as rg  # noqa: E402

GATE_SRC = open(os.path.join(ROOT, "scripts", "real_gate.py"), encoding="utf-8").read()


def _arm(seeds, floors=None):
    """Minimal arm metrics: the shape compute_paired_stats() reads."""
    floors = floors or {}
    return {"seeds": list(seeds),
            "seed_runs": {s: {"floor": floors.get(s, 10), "act_score": 1} for s in seeds}}


def test_identical_seed_sets_need_no_note():
    seeds = ["1", "2", "3"]
    assert rg.seed_parity(_arm(seeds), _arm(seeds)) is None


def test_one_stray_seed_per_arm_is_recorded_not_fatal():
    # The 2026-10-29 batch: 25 seeds per arm, one stray each (a resumed save),
    # 24 in common. The old code raised here and lost both history entries.
    common = [str(x) for x in range(24)]
    search = _arm(common + ["-2635145494376840560"])
    pure = _arm(common + ["1881089404"])

    parity = rg.seed_parity(search, pure)

    assert parity["n_search"] == 25
    assert parity["n_pure"] == 25
    assert parity["n_common"] == 24
    assert parity["search_only"] == ["-2635145494376840560"]
    assert parity["pure_only"] == ["1881089404"]


def test_pairing_still_works_across_a_seed_drift():
    common = [str(x) for x in range(5)]
    floors_a = {s: 20 for s in common}
    floors_b = {s: 8 for s in common}
    search = _arm(common + ["777"], floors_a)
    pure = _arm(common + ["888"], floors_b)

    stats = rg.compute_paired_stats(search, pure)

    assert stats["n_paired"] == 5
    assert stats["mean_diff_floor"] == 12.0
    assert sorted(stats["common_seeds"]) == sorted(common)


def test_examples_are_capped_at_five_per_side():
    common = ["1"]
    search = _arm(common + [str(100 + i) for i in range(9)])
    pure = _arm(common + [str(200 + i) for i in range(9)])

    parity = rg.seed_parity(search, pure)

    assert len(parity["search_only"]) == 5
    assert len(parity["pure_only"]) == 5
    assert parity["n_common"] == 1


def test_missing_seed_lists_do_not_explode():
    assert rg.seed_parity({}, {}) is None


def test_run_dual_records_parity_instead_of_raising():
    # A regression anchor: the AssertionError must only remain on the
    # uninterpretable path (nothing in common), and both entries must carry the
    # drift so a later reader can see why n_paired < arm_games.
    assert "seed_parity" in GATE_SRC
    assert 'entry_search["seed_parity"]' in GATE_SRC
    assert 'entry_pure["seed_parity"]' in GATE_SRC
    assert "played no seed in common" in GATE_SRC
    assert "Paired seeds mismatch between dual arms" not in GATE_SRC
    # and the warning has to say the delta uses only the overlap
    assert "the paired delta uses the" in GATE_SRC
