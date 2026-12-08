"""Unit tests for tools/diag_key_credit.py (T12: Sapphire chest key credit)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import pytest

from tools.diag_key_credit import wilson_ci, summarize_chest_credit


def test_wilson_ci_known_values():
    assert wilson_ci(0, 0) == (0.0, 0.0)

    # For 50/100, Wilson 95% CI is approximately 0.4038 to 0.5962
    lo, hi = wilson_ci(50, 100)
    assert math.isclose(lo, 0.4038, abs_tol=1e-3)
    assert math.isclose(hi, 0.5962, abs_tol=1e-3)

    # Edge cases: 0/10 and 10/10
    lo0, hi0 = wilson_ci(0, 10)
    assert lo0 == 0.0
    assert hi0 > 0.0 and hi0 < 0.35

    lo1, hi1 = wilson_ci(10, 10)
    assert lo1 > 0.65 and lo1 < 1.0
    assert hi1 == 1.0


def test_summarize_chest_credit_partition():
    mock_rows = [
        # Run 1: Chest key offered and taken, reached Act 4, won Heart
        {
            "floor": 56, "win": True, "keys": [True, True, True],
            "events": [{"kind": "chest_key", "taken": True, "margin": 1.5}]
        },
        # Run 2: Chest key offered and taken, died in Act 3
        {
            "floor": 40, "win": False, "keys": [False, False, True],
            "events": [{"kind": "chest_key", "taken": True, "margin": 0.5}]
        },
        # Run 3: Chest key offered and refused, reached Act 4, died at Heart
        {
            "floor": 53, "win": False, "keys": [True, True, False],
            "events": [{"kind": "chest_key", "taken": False, "margin": -2.0}]
        },
        # Run 4: Chest key offered and refused, died in Act 2
        {
            "floor": 25, "win": False, "keys": [False, False, False],
            "events": [{"kind": "chest_key", "taken": False, "margin": -4.0}]
        },
        # Run 5: Never offered (died before chest)
        {
            "floor": 10, "win": False, "keys": [False, False, False],
            "events": []
        },
    ]

    stats = summarize_chest_credit(mock_rows)
    assert stats["taken"]["n"] == 2
    assert stats["taken"]["act4"] == 1
    assert stats["taken"]["act4_rate"] == 0.5
    assert stats["taken"]["heart"] == 1
    assert stats["taken"]["heart_rate"] == 0.5

    assert stats["refused"]["n"] == 2
    assert stats["refused"]["act4"] == 1
    assert stats["refused"]["act4_rate"] == 0.5
    assert stats["refused"]["heart"] == 0
    assert stats["refused"]["heart_rate"] == 0.0

    assert stats["never"]["n"] == 1
    assert stats["never"]["act4"] == 0
    assert stats["never"]["heart"] == 0


def test_diag_key_credit_cli_load(tmp_path):
    mock_rows = [
        {
            "seed": 1, "floor": 56, "win": True, "keys": [True, True, True],
            "combat": [],
            "events": [{"kind": "chest_key", "taken": True, "margin": 1.0}]
        },
        {
            "seed": 2, "floor": 30, "win": False, "keys": [False, False, False],
            "combat": [],
            "events": [{"kind": "chest_key", "taken": False, "margin": -1.0}]
        }
    ]
    dump_file = tmp_path / "dumped_runs.json"
    dump_file.write_text(json.dumps(mock_rows), encoding="utf-8")

    cmd = [
        sys.executable,
        "tools/diag_key_credit.py",
        "--load",
        str(dump_file)
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "SAPPHIRE (CHEST KEY) CREDIT TABLE" in res.stdout
    assert "Key Taken (Sapphire)" in res.stdout
    assert "Key Refused (Relic)" in res.stdout
