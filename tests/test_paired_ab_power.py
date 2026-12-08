# -*- coding: utf-8 -*-
"""Tests for tools/ab_power.py and the paired_ab interface/serialisation contract.

The point of these numbers is to stop a real mistake we already made once: reading
a flat heart-rate comparison at n=30 as "the change did not help". So the tests pin
the resolution arithmetic and the CLI's refusal of the flag that never existed.
"""
import math
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools import ab_power as ap  # noqa: E402


def test_floor_resolution_matches_the_two_proportion_formula():
    # 1.96 * 2.0 * sqrt(2/30) = 1.012 floors: at 30 games a +-1 floor claim is the edge
    assert ap.floor_delta_resolution(30) == pytest.approx(1.96 * 2.0 * math.sqrt(2 / 30), rel=1e-9)
    assert ap.floor_delta_resolution(30) == pytest.approx(1.012, abs=0.002)


def test_more_games_always_resolve_finer_and_zero_is_infinite():
    prev = float("inf")
    for n in (10, 30, 50, 200, 500):
        cur = ap.floor_delta_resolution(n)
        assert cur < prev
        prev = cur
    assert ap.floor_delta_resolution(0) == float("inf")


def test_heart_resolution_is_wide_at_small_n():
    # ~13.7 pp at 30 games and an 8% base rate: that is why 2/30 vs 3/30 is noise
    assert ap.heart_delta_resolution(30) == pytest.approx(0.137, abs=0.002)
    assert ap.heart_delta_resolution(200) < 0.06
    assert ap.heart_delta_resolution(30) > ap.heart_delta_resolution(200)


def test_games_needed_for_a_five_point_heart_change_is_about_two_hundred():
    n = ap.games_for_heart_delta(0.05)
    assert 200 <= n <= 240, n
    # and it agrees with the forward formula at that n
    assert ap.heart_delta_resolution(n) <= 0.05 + 1e-9


def test_games_for_heart_delta_rejects_a_non_delta():
    with pytest.raises(ValueError):
        ap.games_for_heart_delta(0.0)
    with pytest.raises(ValueError):
        ap.games_for_heart_delta(-0.1)


def test_power_block_warns_below_the_documented_floor():
    lines = ap.power_block(30)
    assert len(lines) == 3
    text = "\n".join(lines)
    assert "n=30 games/arm" in text and "+-1.01 floors" in text
    assert "+-13.7 pp" in text and "games/arm" in text
    assert "[POWER][WARN]" in text and "NOT" in text and "underpowered" in text


def test_power_block_is_quiet_once_the_sample_is_adequate():
    lines = ap.power_block(ap.MIN_HEART_GAMES_PER_ARM)
    assert len(lines) == 2 and not any("WARN" in ln for ln in lines)


def test_paired_ab_rejects_the_flag_that_never_existed():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "paired_ab.py"),
                        "--arm-a", "a.pt:b.pt", "--arm-b", "c.pt:d.pt",
                        "--candidate-weights", "x.pt"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=300)
    assert r.returncode == 2, r.stderr[-500:]
    msg = (r.stdout or "") + (r.stderr or "")
    assert "--candidate-weights does not exist" in msg
    assert "--arm-a MACRO.pt:BATTLE.pt" in msg
