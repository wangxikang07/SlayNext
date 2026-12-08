# -*- coding: utf-8 -*-
"""Tests for the real_gate noise accounting (2026-10-29).

Why this file exists: the gate's PASS rule is a fixed 0.50-floor tolerance, but
the measured batch-to-batch spread of the SAME weights is 0.12-0.40 floors for
the champion and up to 2.62 (pooled within-group sd over 9 replicate pairs) for
a model that is still moving. So the rule is a policy decision, not a
statistical test, and the script must print -- and record in history -- what the
batch could actually resolve. These tests pin the arithmetic of that record so a
later refactor cannot silently turn "indistinguishable" back into "regression".
"""
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import real_gate as rg


def _write_run(tmp_path, idx, floor, victory=False, mtime=None):
    p = tmp_path / ("run%d.run" % idx)
    p.write_text(json.dumps({
        "floor_reached": floor,
        "victory": victory,
        "campfire_choices": [{"key": "SMITH"}, {"key": "SMITH"}, {"key": "REST"}],
        "master_deck": ["Strike_R", "Strike_R+1", "Bash"],
        "potions_floor_usage": [3] if idx % 2 == 0 else [],
        "killed_by": "The Guardian",
    }), encoding="utf-8")
    if mtime is not None:
        os.utime(str(p), (mtime, mtime))
    return str(p)


def _metrics(**over):
    m = dict(n=50, avg_floor=42.98, boss_reach=1.0, act1_reach=1.0, act1_clear=0.98,
             act2_reach=0.72, act2_clear=0.72, act3_reach=0.5, act3_clear=0.44,
             act4_reach=0.44, heart_reach=0.44, win_rate=0.40, max_floor=56,
             smiths=0, rests=0, potion_runs=0, upgraded_cards=0, total_cards=0,
             killers={}, floor_sd=2.0, floor_se=0.283,
             floor_p10=40.0, floor_p50=43.0, floor_p90=46.0,
             act_score=2.4, censor={"16": 0})
    m.update(over)
    return m


# ---------------------------------------------------------------------------
# distribution statistics
# ---------------------------------------------------------------------------

def test_analyze_latest_reports_sd_se_quantiles_and_act_score(tmp_path):
    floors = [16, 16, 17, 33, 50, 51]
    files = [_write_run(tmp_path, i, f, mtime=1_600_000_000 + i) for i, f in enumerate(floors)]
    m = rg.analyze_latest(len(floors), run_files=files)

    assert m["n"] == 6
    assert m["avg_floor"] == pytest.approx(30.5)
    # sample sd (ddof=1): var = 1409.5/5 = 281.9
    assert m["floor_sd"] == pytest.approx(math.sqrt(281.9), abs=1e-4)
    assert m["floor_se"] == pytest.approx(math.sqrt(281.9) / math.sqrt(6), abs=1e-4)
    # linear-interpolation quantiles over [16,16,17,33,50,51]
    assert m["floor_p10"] == pytest.approx(16.0)
    assert m["floor_p50"] == pytest.approx(25.0)
    assert m["floor_p90"] == pytest.approx(50.5)
    # act_score = acts cleared + heart, i.e. >=17 (4) + >=34 (2) + >=51 (1) + wins (0).
    # analyze_latest rounds it to 4 decimals, so compare at that resolution.
    assert m["act_score"] == pytest.approx(7 / 6, abs=1e-4)
    # wall census counts exact wall floors so saturation is visible
    assert m["censor"]["16"] == 2 and m["censor"]["33"] == 1
    assert m["censor"]["51"] == 1 and m["censor"]["50"] == 1


def test_a_heart_win_counts_toward_act_score(tmp_path):
    files = [_write_run(tmp_path, i, 56, victory=True, mtime=1_600_000_000 + i) for i in range(4)]
    m = rg.analyze_latest(4, run_files=files)
    assert m["win_rate"] == 1.0
    # every run cleared all four acts (floor 56 is past >=17/>=34/>=51 and won)
    assert m["act_score"] == pytest.approx(4.0)
    assert m["censor"]["56"] == 4


def test_single_run_has_zero_sd_not_a_crash(tmp_path):
    files = [_write_run(tmp_path, 0, 33, mtime=1_600_000_000)]
    m = rg.analyze_latest(1, run_files=files)
    assert m["n"] == 1 and m["floor_sd"] == 0.0 and m["floor_se"] == 0.0
    assert m["floor_p50"] == 33.0 and m["floor_p10"] == 33.0


# ---------------------------------------------------------------------------
# history entries: policy verdict vs statistical verdict
# ---------------------------------------------------------------------------

def test_entry_records_statistical_verdict_separately_from_pass_fail():
    # -0.4 floors is INSIDE the 0.50 tolerance, so the policy says PASS ...
    e_pass = rg.make_entry("t", "pure", _metrics(avg_floor=rg.BASELINE["avg_floor"] - 0.4,
                                                 floor_se=0.2))
    assert e_pass["verdict"] == "PASS"
    # ... but with SE 0.2 that is z = -2.0, i.e. a real regression. Both facts
    # must be recorded; the PASS alone would hide it.
    assert e_pass["verdict_stat"] == "regression"
    assert e_pass["delta_floor"] == pytest.approx(-0.4, abs=1e-6)
    assert e_pass["delta_se"] == pytest.approx(0.2)

    e_fail = rg.make_entry("t", "pure", _metrics(avg_floor=rg.BASELINE["avg_floor"] - 0.9,
                                                 floor_se=2.0))
    assert e_fail["verdict"] == "FAIL"
    # -0.9 floors with SE 2.0 is indistinguishable from parity: the FAIL is a
    # policy guardrail, not evidence of a regression.
    assert e_fail["verdict_stat"] == "indistinguishable"


def test_entry_without_floor_se_keeps_old_schema():
    m = _metrics()
    del m["floor_se"]
    e = rg.make_entry("t", "pure", m)
    assert e["verdict"] in ("PASS", "FAIL")
    assert "verdict_stat" not in e and "delta_se" not in e


# ---------------------------------------------------------------------------
# verdict block
# ---------------------------------------------------------------------------

def test_baseline_is_the_deployed_champion_and_old_value_is_kept():
    assert rg.BASELINE["avg_floor"] == 42.98
    assert rg.BASELINE["tag"] == "coevolve-20k-step10240-fidelity-search-2x25"
    assert rg.BASELINE_SUPERSEDED["avg_floor"] == 34.92


def test_verdict_block_prints_tolerance_in_se_and_parity_fail_rate(capsys):
    rg.print_baseline_block(_metrics(avg_floor=42.0, floor_se=1.27))
    out = capsys.readouterr().out
    assert "[STAT] delta" in out
    # 0.5 / 1.27 = 0.39 SE -> far inside the noise, and flagged as such
    assert "0.39 SE" in out and "INSIDE THE NOISE" in out
    # P(fail | exact parity) = Phi(-0.5/1.27) = 34.7%
    assert "35% of the time" in out
    assert "quantiles p10/p50/p90" in out and "act_score" in out


def test_verdict_block_says_nothing_about_noise_when_se_is_zero(capsys):
    rg.print_baseline_block(_metrics(floor_se=0.0, floor_sd=0.0))
    out = capsys.readouterr().out
    assert "VERDICT:" in out
    assert "[STAT] delta" not in out


def test_norm_cdf_matches_known_values():
    assert rg._norm_cdf(0.0) == pytest.approx(0.5)
    assert rg._norm_cdf(-1.96) == pytest.approx(0.025, abs=1e-3)
    assert rg._norm_cdf(1.0) == pytest.approx(0.8413, abs=1e-4)
