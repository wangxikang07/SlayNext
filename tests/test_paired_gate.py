"""Unit tests for T3: paired seed injection, statistics, and gate validation.

Validates:
1. Seed file loading (.json and .txt, comments, empty lines, error handling).
2. Paired difference statistics (mean, sample sd, standard error, z-score, p-value, act_score).
3. Symmetric seed set assertion between search and pure arms.
4. CLI --dual --dry-run with --seeds works end-to-end without crashing.
"""
from __future__ import annotations

import json
import math
import os
import pytest

import scripts.real_gate as real_gate_mod
from scripts.parallel_real_run import load_seeds_file
from scripts.real_gate import compute_paired_stats, main as real_gate_main, run_dual


def test_load_seeds_json():
    json_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "confirm_seeds_100.json")
    seeds = load_seeds_file(json_path)
    assert len(seeds) == 100
    assert seeds[0] == "900017309"
    assert seeds[-1] == "923826773"



def test_load_seeds_txt(tmp_path):
    txt_path = tmp_path / "test_seeds.txt"
    txt_path.write_text("""
# Comment line
123456789
  987654321  
# Another comment

ALPHA35SEED
""", encoding="utf-8")
    seeds = load_seeds_file(str(txt_path))
    assert seeds == ["123456789", "987654321", "ALPHA35SEED"]


def test_load_seeds_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_seeds_file(str(tmp_path / "nonexistent.txt"))

    empty_path = tmp_path / "empty.txt"
    empty_path.write_text("# only comments\n\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_seeds_file(str(empty_path))


def test_compute_paired_stats_exact():
    m_search = {
        "seeds": ["S1", "S2", "S3"],
        "seed_runs": {
            "S1": {"floor": 50, "act_score": 3, "victory": False},
            "S2": {"floor": 56, "act_score": 4, "victory": True},
            "S3": {"floor": 33, "act_score": 1, "victory": False},
        }
    }
    m_pure = {
        "seeds": ["S1", "S2", "S3"],
        "seed_runs": {
            "S1": {"floor": 40, "act_score": 2, "victory": False},
            "S2": {"floor": 50, "act_score": 3, "victory": False},
            "S3": {"floor": 35, "act_score": 2, "victory": False},
        }
    }

    ps = compute_paired_stats(m_search, m_pure)
    assert ps is not None
    assert ps["n_paired"] == 3
    # diffs: +10, +6, -2 -> mean = 14/3 = 4.6667
    assert math.isclose(ps["mean_diff_floor"], 4.6667, abs_tol=1e-3)
    # var = ((10-4.6667)^2 + (6-4.6667)^2 + (-2-4.6667)^2)/2 = 37.3333
    # sd = sqrt(37.3333) = 6.1101
    assert math.isclose(ps["sd_diff_floor"], 6.1101, abs_tol=1e-3)
    # se = 6.1101 / sqrt(3) = 3.5277
    assert math.isclose(ps["se_diff_floor"], 3.5277, abs_tol=1e-3)
    # z = 4.6667 / 3.5277 = 1.3229
    assert math.isclose(ps["z_score"], 1.3229, abs_tol=1e-3)

    # act_score diffs: +1, +1, -1 -> mean = 1/3 = 0.3333
    assert math.isclose(ps["mean_diff_act_score"], 0.3333, abs_tol=1e-3)


def test_compute_paired_stats_empty_or_disjoint():
    m_a = {"seeds": ["A"], "seed_runs": {"A": {"floor": 10, "act_score": 0}}}
    m_b = {"seeds": ["B"], "seed_runs": {"B": {"floor": 20, "act_score": 1}}}
    assert compute_paired_stats(m_a, m_b) is None
    assert compute_paired_stats(None, m_b) is None


def test_paired_dual_disjoint_seed_sets_raise(monkeypatch, tmp_path):
    seeds_file = tmp_path / "seeds.txt"
    seeds_file.write_text("S1\nS2\nS3\nS4\n", encoding="utf-8")

    # Mock run_batch to return mismatched seeds for the two arms
    call_count = [0]
    def mock_run_batch(total, n_par, tag, mode, dry_run=False, quiet=False, timeout=None, seeds=None):
        call_count[0] += 1
        if mode == "search":
            return {"n": 2, "avg_floor": 40.0, "boss_reach": 1.0, "seeds": ["S1", "S2"], "seed_runs": {"S1": {"floor": 40, "act_score": 2}, "S2": {"floor": 40, "act_score": 2}}}
        else:
            # Different seeds!
            return {"n": 2, "avg_floor": 35.0, "boss_reach": 0.9, "seeds": ["S3", "S4"], "seed_runs": {"S3": {"floor": 35, "act_score": 2}, "S4": {"floor": 35, "act_score": 2}}}

    monkeypatch.setattr("scripts.real_gate.run_batch", mock_run_batch)

    # Two arms with nothing in common cannot be paired at all -- that is the one
    # case that still aborts. A ONE-seed drift is recorded instead of fatal:
    # on 2026-10-29 that assertion threw away 50 finished games (see
    # tests/test_gate_seed_parity.py).
    with pytest.raises(AssertionError, match="no seed in common"):
        run_dual(4, 2, "test-mismatch", dry_run=False, seeds_file=str(seeds_file))


def test_paired_dual_seed_drift_is_recorded_not_fatal(monkeypatch, tmp_path):
    """24 of 25 seeds shared, one stray per arm: keep both entries, say why."""
    seeds_file = tmp_path / "seeds.txt"
    seeds_file.write_text("S1\nS2\nS3\n", encoding="utf-8")
    hist = tmp_path / "history.json"
    monkeypatch.setattr(real_gate_mod, "HISTORY", str(hist))

    def _m(seeds, floor):
        return {"n": len(seeds), "avg_floor": float(floor), "floor_se": 1.0,
                "boss_reach": 1.0, "act1_clear": 1.0, "act2_clear": 0.0,
                "win_rate": 0.0, "max_floor": floor, "killers": {"nothing": 1},
                "seeds": list(seeds),
                "seed_runs": {s: {"floor": floor, "act_score": 1} for s in seeds}}

    def mock_run_batch(total, n_par, tag, mode, dry_run=False, quiet=False,
                       timeout=None, seeds=None):
        if mode == "search":
            return _m(["S1", "S2", "S3", "stray-a"], 40)
        return _m(["S1", "S2", "S3", "stray-b"], 35)

    monkeypatch.setattr("scripts.real_gate.run_batch", mock_run_batch)

    run_dual(4, 2, "test-drift", dry_run=False, seeds_file=str(seeds_file))

    entries = json.load(open(hist, encoding="utf-8"))
    assert len(entries) == 2, "a one-seed drift must not lose the batch"
    for e in entries:
        assert e["seed_parity"]["n_common"] == 3
        assert e["seed_parity"]["n_search"] == 4
        assert e["seed_parity"]["n_pure"] == 4
        assert e["paired_stats"]["n_paired"] == 3


def test_paired_dual_odd_total_raises(tmp_path):
    seeds_file = tmp_path / "seeds.txt"
    seeds_file.write_text("S1\nS2\nS3\nS4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="requires an even total number of runs"):
        run_dual(5, 2, "test-odd", dry_run=False, seeds_file=str(seeds_file))


def test_real_gate_dual_dry_run_with_seeds(capsys):
    ret = real_gate_main([
        "--dual",
        "--dry-run",
        "20",
        "2",
        "dryrun-test",
        "--seeds",
        "data/confirm_seeds_100.json",
    ])
    assert ret == 0
    captured = capsys.readouterr().out
    assert "[GATE] DUAL-ARM GATE" in captured
    assert "10 fixed seeds" in captured
    assert "[GATE][DRY-RUN]" in captured
