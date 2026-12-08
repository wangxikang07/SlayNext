#!/usr/bin/env python3
"""Tests for scripts/golden_gate.py.

All tests mock the eval subprocess to avoid running real evals on the active CPU.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest

import scripts.golden_gate as golden_gate
from scripts.golden_gate import (
    check_per_seed_agreement,
    compute_key,
    load_golden_database,
    main,
)


def _make_seeds_file(path: Path, count: int = 50) -> Path:
    seeds = [1000000 + i * 7919 for i in range(count)]
    payload = {
        "schema": "gate-seeds/1",
        "master": 20261101,
        "n": len(seeds),
        "seeds": [str(s) for s in seeds],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _make_mock_dump(seeds: list[int], floors: list[int] | float, se: float = 0.5) -> dict:
    if isinstance(floors, (int, float)):
        floor_list = [int(floors)] * len(seeds)
        mean_floor = float(floors)
    else:
        floor_list = [int(f) for f in floors]
        mean_floor = float(statistics.mean(floor_list))

    rows = [
        {
            "seed": s,
            "floor": fl,
            "win": fl >= 55,
            "deck_len": 25,
            "hp": 20 if fl >= 51 else 0,
            "phase": "VICTORY" if fl >= 51 else "GAME_OVER",
        }
        for s, fl in zip(seeds, floor_list)
    ]
    return {
        "rows": rows,
        "mean_floor": round(mean_floor, 4),
        "se": round(se, 4),
        "n": len(rows),
        "panel": {"source": "mock_seeds.json", "n_used": len(rows)},
        "mode": "search",
        "sim_version": "fidelity39-boss-relic-epoch5",
        "macro_sha": "a1b2c3d4e5f60000",
        "battle_sha": "1234567890abcdef",
    }


def test_record_then_check_pass(tmp_path, monkeypatch, capsys):
    seeds_file = _make_seeds_file(tmp_path / "seeds.json", count=50)
    ckpt_file = tmp_path / "best_macro.pt"
    ckpt_file.write_bytes(b"checkpoint_weights_v1")
    golden_file = tmp_path / "golden.json"

    seeds = [int(s) for s in json.loads(seeds_file.read_text(encoding="utf-8"))["seeds"][:40]]

    def mock_eval(**kwargs):
        return _make_mock_dump(seeds, floors=42.0, se=0.45)

    monkeypatch.setattr(golden_gate, "run_eval_subprocess", mock_eval)

    # 1. Record baseline
    rec_code = main([
        "record",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_file),
        "--golden-file", str(golden_file),
        "-n", "40",
        "-t", "1.0",
    ])
    assert rec_code == 0
    assert golden_file.is_file()

    db = load_golden_database(golden_file)
    key = compute_key(seeds_file, ckpt_file)
    assert key in db
    assert db[key]["mean_floor"] == 42.0
    assert db[key]["tolerance"] == 1.0
    assert len(db[key]["per_seed_floors"]) == 40

    # 2. Check against identical baseline -> PASS
    check_code = main([
        "check",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_file),
        "--golden-file", str(golden_file),
        "-n", "40",
    ])
    assert check_code == 0

    out = capsys.readouterr().out
    assert "[GOLDEN] Golden Gate Check" in out
    assert "[GOLDEN] Verdict:         PASS" in out
    assert "Delta:           +0.00 floors" in out


def test_floor_drift_fails(tmp_path, monkeypatch, capsys):
    seeds_file = _make_seeds_file(tmp_path / "seeds.json", count=50)
    ckpt_file = tmp_path / "model.pt"
    ckpt_file.write_bytes(b"checkpoint_weights_v1")
    golden_file = tmp_path / "golden.json"

    seeds = [int(s) for s in json.loads(seeds_file.read_text(encoding="utf-8"))["seeds"][:40]]

    # Step 1: Record at 42.0 floors
    def mock_baseline(**kwargs):
        return _make_mock_dump(seeds, floors=42.0, se=0.5)

    monkeypatch.setattr(golden_gate, "run_eval_subprocess", mock_baseline)

    rec_code = main([
        "record",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_file),
        "--golden-file", str(golden_file),
        "-n", "40",
        "-t", "1.0",
    ])
    assert rec_code == 0

    # Step 2: Now current eval suffers a -2.0 floor drift (drops to 40.0)
    def mock_degraded(**kwargs):
        return _make_mock_dump(seeds, floors=40.0, se=0.5)

    monkeypatch.setattr(golden_gate, "run_eval_subprocess", mock_degraded)

    check_code = main([
        "check",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_file),
        "--golden-file", str(golden_file),
        "-n", "40",
        "-t", "1.0",
    ])
    assert check_code == 1

    out = capsys.readouterr().out
    assert "[GOLDEN] Verdict:         FAIL" in out
    assert "Delta:           -2.00 floors" in out


def test_different_checkpoint_file_gives_different_key(tmp_path):
    seeds_file = _make_seeds_file(tmp_path / "seeds.json", count=50)

    ckpt_a = tmp_path / "ckpt_a.pt"
    ckpt_a.write_bytes(b"weights_version_alpha")

    ckpt_b = tmp_path / "ckpt_b.pt"
    ckpt_b.write_bytes(b"weights_version_beta")

    key_a = compute_key(seeds_file, ckpt_a)
    key_b = compute_key(seeds_file, ckpt_b)

    assert key_a != key_b
    assert len(key_a) == 64
    assert len(key_b) == 64


def test_different_seeds_gives_different_key(tmp_path):
    seeds_a = _make_seeds_file(tmp_path / "seeds_a.json", count=40)
    seeds_b = _make_seeds_file(tmp_path / "seeds_b.json", count=50)

    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"shared_weights")

    key_a = compute_key(seeds_a, ckpt)
    key_b = compute_key(seeds_b, ckpt)

    assert key_a != key_b


def test_tolerance_math(tmp_path, monkeypatch):
    seeds_file = _make_seeds_file(tmp_path / "seeds.json", count=50)
    ckpt_file = tmp_path / "model.pt"
    ckpt_file.write_bytes(b"checkpoint_weights")
    golden_file = tmp_path / "golden.json"

    seeds = [int(s) for s in json.loads(seeds_file.read_text(encoding="utf-8"))["seeds"][:40]]

    # Record baseline at 40.0 floors
    monkeypatch.setattr(golden_gate, "run_eval_subprocess", lambda **kw: _make_mock_dump(seeds, floors=40.0))
    assert main([
        "record",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_file),
        "--golden-file", str(golden_file),
        "-n", "40",
    ]) == 0

    # Case 1: Drift is -1.5 floors (mean = 38.5)
    monkeypatch.setattr(golden_gate, "run_eval_subprocess", lambda **kw: _make_mock_dump(seeds, floors=38.5))

    # Tolerance 1.0 -> FAIL
    code_strict = main([
        "check",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_file),
        "--golden-file", str(golden_file),
        "-n", "40",
        "-t", "1.0",
    ])
    assert code_strict == 1

    # Tolerance 2.0 -> PASS
    code_lenient = main([
        "check",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_file),
        "--golden-file", str(golden_file),
        "-n", "40",
        "-t", "2.0",
    ])
    assert code_lenient == 0

    # Case 2: Drift is +0.8 floors (mean = 40.8)
    monkeypatch.setattr(golden_gate, "run_eval_subprocess", lambda **kw: _make_mock_dump(seeds, floors=40.8))

    # Tolerance 1.0 -> PASS (0.8 <= 1.0)
    assert main([
        "check",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_file),
        "--golden-file", str(golden_file),
        "-n", "40",
        "-t", "1.0",
    ]) == 0

    # Tolerance 0.5 -> FAIL (0.8 > 0.5)
    assert main([
        "check",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_file),
        "--golden-file", str(golden_file),
        "-n", "40",
        "-t", "0.5",
    ]) == 1


def test_missing_golden_file_exits_2(tmp_path, capsys):
    seeds_file = _make_seeds_file(tmp_path / "seeds.json", count=50)
    ckpt_file = tmp_path / "model.pt"
    ckpt_file.write_bytes(b"dummy")
    missing_file = tmp_path / "does_not_exist.json"

    with pytest.raises(SystemExit) as exc_info:
        main([
            "check",
            "--seeds-file", str(seeds_file),
            "--checkpoint", str(ckpt_file),
            "--golden-file", str(missing_file),
        ])

    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "Golden file not found" in err


def test_missing_baseline_key_exits_2(tmp_path, monkeypatch, capsys):
    seeds_file = _make_seeds_file(tmp_path / "seeds.json", count=50)
    ckpt_a = tmp_path / "ckpt_a.pt"
    ckpt_a.write_bytes(b"weights_a")
    ckpt_b = tmp_path / "ckpt_b.pt"
    ckpt_b.write_bytes(b"weights_b")
    golden_file = tmp_path / "golden.json"

    seeds = [int(s) for s in json.loads(seeds_file.read_text(encoding="utf-8"))["seeds"][:40]]
    monkeypatch.setattr(golden_gate, "run_eval_subprocess", lambda **kw: _make_mock_dump(seeds, floors=40.0))

    # Record baseline for ckpt_a
    assert main([
        "record",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_a),
        "--golden-file", str(golden_file),
        "-n", "40",
    ]) == 0

    # Run check with ckpt_b against golden_file (which only has ckpt_a)
    with pytest.raises(SystemExit) as exc_info:
        main([
            "check",
            "--seeds-file", str(seeds_file),
            "--checkpoint", str(ckpt_b),
            "--golden-file", str(golden_file),
            "-n", "40",
        ])

    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "No baseline found for key" in err


def test_extend_golden_database(tmp_path, monkeypatch):
    seeds_file = _make_seeds_file(tmp_path / "seeds.json", count=50)
    ckpt_a = tmp_path / "ckpt_a.pt"
    ckpt_a.write_bytes(b"weights_a")
    ckpt_b = tmp_path / "ckpt_b.pt"
    ckpt_b.write_bytes(b"weights_b")
    golden_file = tmp_path / "golden.json"

    seeds = [int(s) for s in json.loads(seeds_file.read_text(encoding="utf-8"))["seeds"][:40]]

    # Record A
    monkeypatch.setattr(golden_gate, "run_eval_subprocess", lambda **kw: _make_mock_dump(seeds, floors=41.0))
    assert main([
        "record",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_a),
        "--golden-file", str(golden_file),
        "-n", "40",
    ]) == 0

    # Record B (extends file)
    monkeypatch.setattr(golden_gate, "run_eval_subprocess", lambda **kw: _make_mock_dump(seeds, floors=43.0))
    assert main([
        "record",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_b),
        "--golden-file", str(golden_file),
        "-n", "40",
    ]) == 0

    db = load_golden_database(golden_file)
    key_a = compute_key(seeds_file, ckpt_a)
    key_b = compute_key(seeds_file, ckpt_b)

    assert key_a in db
    assert key_b in db
    assert db[key_a]["mean_floor"] == 41.0
    assert db[key_b]["mean_floor"] == 43.0

    # Check both pass
    monkeypatch.setattr(golden_gate, "run_eval_subprocess", lambda **kw: _make_mock_dump(seeds, floors=41.0))
    assert main([
        "check",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_a),
        "--golden-file", str(golden_file),
        "-n", "40",
    ]) == 0

    monkeypatch.setattr(golden_gate, "run_eval_subprocess", lambda **kw: _make_mock_dump(seeds, floors=43.0))
    assert main([
        "check",
        "--seeds-file", str(seeds_file),
        "--checkpoint", str(ckpt_b),
        "--golden-file", str(golden_file),
        "-n", "40",
    ]) == 0


def test_per_seed_agreement_sanity():
    # Unit test for check_per_seed_agreement
    baseline_floors = {str(i): 40 for i in range(20)}

    # Identical floors -> sane
    sane, summary, metrics = check_per_seed_agreement(baseline_floors, baseline_floors, tolerance=1.0)
    assert sane is True
    assert metrics["exact_matches"] == 20

    # Uniform shift -> sane (stdev of diffs is 0)
    shifted = {str(i): 38 for i in range(20)}
    sane, summary, metrics = check_per_seed_agreement(baseline_floors, shifted, tolerance=1.0)
    assert sane is True
    assert metrics["sd_diff"] == 0.0

    # Missing seeds -> insane
    partial = {str(i): 40 for i in range(15)}
    sane, summary, metrics = check_per_seed_agreement(baseline_floors, partial, tolerance=1.0)
    assert sane is False
    assert "Incomplete seed coverage" in summary

    # Invalid floor number -> insane
    invalid = {str(i): (75 if i == 0 else 40) for i in range(20)}
    sane, summary, metrics = check_per_seed_agreement(baseline_floors, invalid, tolerance=1.0)
    assert sane is False
    assert "Invalid floor value" in summary

    # Chaotic explosion in per-seed diffs -> insane (floors valid 1..56, but diffs wild)
    wild = {str(i): (10 if i % 2 == 0 else 50) for i in range(20)}
    sane, summary, metrics = check_per_seed_agreement(baseline_floors, wild, tolerance=1.0)
    assert sane is False
    assert "exceeds sanity threshold" in summary

def test_key_separates_scoring_calibers(tmp_path: Path) -> None:
    """The key must change with mode / search_prior: floors from different

    scoring calibers are not comparable (docs/STATE.md: 同一权重 5 sims 与 200 sims
    差 7-8 层), so a baseline recorded on one caliber must never be "checked"
    against a run on another.
    """
    seeds_file = _make_seeds_file(tmp_path / "seeds.json")
    ckpt = tmp_path / "latest_macro.pt"
    ckpt.write_bytes(b"analysis-caliber-weights")

    search_off = compute_key(seeds_file, ckpt, mode="search", search_prior="off")
    search_on = compute_key(seeds_file, ckpt, mode="search", search_prior="on")
    pure_off = compute_key(seeds_file, ckpt, mode="pure", search_prior="off")

    assert search_off != search_on
    assert search_off != pure_off
    assert search_on != pure_off
    # Same caliber, same inputs -> stable key.
    assert compute_key(seeds_file, ckpt, mode="search", search_prior="off") == search_off

