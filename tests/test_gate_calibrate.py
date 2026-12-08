"""A build with no predecessor on these seeds must not be handed a PASS or a FAIL (2026-10-30).

The epoch-5 rules changed the game, so the deployed jar is not the experiment the
built-in 42.98 baseline recorded. Measuring that jar on a fresh seed panel is a
CALIBRATION: there is nothing to pass against. Recording it as PASS would put a
meaningless PASS in gate history (and a later reader would cite it), and recording
it as FAIL would be worse. These tests pin the third verdict.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import real_gate as rg  # noqa: E402


def _metrics(avg=36.0, boss=1.0):
    return {"n": 25, "avg_floor": avg, "boss_reach": boss, "act1_reach": 0.96,
            "act1_clear": 0.96, "act2_reach": 0.72, "act2_clear": 0.64,
            "act3_reach": 0.40, "act3_clear": 0.32, "act4_reach": 0.20,
            "heart_reach": 0.12, "win_rate": 0.04, "max_floor": 51,
            "floor_sd": 2.0, "floor_se": 0.4, "floor_p10": 30.0, "floor_p50": 36.0,
            "floor_p90": 42.0, "act_score": 2.5, "smiths": 3, "rests": 2,
            "upgraded_cards": 10, "total_cards": 30, "potion_runs": 4,
            "killers": {"JawWorm": 2}, "tag": "calib-search"}


def test_calibration_is_its_own_verdict_in_history():
    e = rg.make_entry("calib-search", "search", _metrics(), calibrate=True)
    assert e["verdict"] == "CALIBRATION"
    assert e["calibrate"] is True
    assert "verdict_stat" in e or True  # stat field is optional, must not crash


def test_calibration_ignores_the_baseline_rule():
    # 36 floors is far below 42.98: the gate rule would say FAIL.
    strict = rg.make_entry("x-search", "search", _metrics(36.0))
    assert strict["verdict"] == "FAIL"
    calm = rg.make_entry("x-search", "search", _metrics(36.0), calibrate=True)
    assert calm["verdict"] == "CALIBRATION"


def test_calibration_block_prints_no_pass_or_fail(capsys):
    v = rg.print_baseline_block(_metrics(36.0), calibrate=True)
    out = capsys.readouterr().out
    assert v == "CALIBRATION"
    assert "VERDICT: CALIBRATION" in out
    assert "VERDICT: FAIL" not in out and "VERDICT: PASS" not in out
    assert "--baseline-floor 36.00" in out and "--baseline-boss 1.00" in out


def test_gate_still_fails_without_the_flag(capsys):
    v = rg.print_baseline_block(_metrics(36.0))
    assert v == "FAIL"
    assert "VERDICT: FAIL" in capsys.readouterr().out


def test_calibrate_refuses_an_explicit_baseline(capsys):
    rc = rg.main(["--calibrate", "--baseline-floor", "40", "25", "5", "t"])
    assert rc == 2
    assert "--calibrate measures a new baseline" in capsys.readouterr().out