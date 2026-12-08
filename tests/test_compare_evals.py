"""Tests for tools/compare_evals.py.

The tool exists because a raw mean-floor comparison between two 30-seed evals
throws away the pairing. These tests pin the arithmetic (mean, sd, se, t, CI),
the funnel counts, and the two loud failure modes: no shared seeds, and dumps
produced under different SIM_VERSIONs.
"""
from __future__ import annotations

import json
import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.compare_evals import compare, load_dump, report  # noqa: E402


def _dump(tmp_path, name, rows, sim_version="fidelity39-boss-relic-epoch5"):
    payload = {"rows": rows, "mean_floor": sum(r["floor"] for r in rows) / len(rows),
               "wins": 0, "n": len(rows), "mode": "search",
               "battle_search_value": "rollout", "sim_version": sim_version}
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _row(seed, floor, heart_win=False, hp=10.0):
    return {"seed": seed, "floor": floor, "heart_win": heart_win, "hp": hp}


def test_paired_difference_matches_hand_arithmetic(tmp_path):
    a = _dump(tmp_path, "a.json", [_row(1, 50), _row(2, 40), _row(3, 30)])
    b = _dump(tmp_path, "b.json", [_row(1, 40), _row(2, 40), _row(3, 20)])
    out = compare(load_dump(a), load_dump(b))
    # diffs = [10, 0, 10] -> mean 20/3, sd = 5.7735, se = 3.3333
    assert out["n_common"] == 3
    assert out["mean_diff"] == pytest.approx(20.0 / 3.0)
    assert out["se"] == pytest.approx(3.3333333, rel=1e-6)
    assert out["t"] == pytest.approx(2.0)
    assert (out["a_better"], out["b_better"], out["tied"]) == (2, 0, 1)
    assert out["same_rules"] is True


def test_funnel_counts_use_floor_thresholds(tmp_path):
    a = _dump(tmp_path, "a.json", [_row(1, 51, hp=20.0), _row(2, 52), _row(3, 55, True, 5.0)])
    b = _dump(tmp_path, "b.json", [_row(1, 50), _row(2, 34), _row(3, 16)])
    out = compare(load_dump(a), load_dump(b))
    # floor 51 is the Act-3 boss clear, 52 the first Act-4 step: the two thresholds
    # are deliberately one apart, so a run that clears the boss but never enters
    # Act 4 counts once in act3_clear and not in act4_reach.
    assert out["funnel_a"]["act3_clear"] == 3
    assert out["funnel_a"]["act4_reach"] == 2
    assert out["funnel_a"]["heart_win"] == 1
    assert out["funnel_a"]["mean_hp"] == pytest.approx((20.0 + 10.0 + 5.0) / 3.0)
    assert out["funnel_b"]["act3_clear"] == 0
    assert out["funnel_b"]["heart_win"] == 0


def test_only_common_seeds_are_compared(tmp_path):
    a = _dump(tmp_path, "a.json", [_row(1, 50), _row(2, 40)])
    b = _dump(tmp_path, "b.json", [_row(2, 30), _row(9, 20)])
    out = compare(load_dump(a), load_dump(b))
    assert out["n_common"] == 1
    assert out["mean_diff"] == pytest.approx(10.0)
    assert out["se"] == 0.0  # a single pair has no spread; the report must still render


def test_no_common_seeds_is_a_loud_failure(tmp_path):
    a = _dump(tmp_path, "a.json", [_row(1, 50)])
    b = _dump(tmp_path, "b.json", [_row(2, 30)])
    with pytest.raises(SystemExit):
        compare(load_dump(a), load_dump(b))


def test_different_sim_versions_are_flagged_and_do_not_claim_a_verdict(tmp_path, capsys):
    a = _dump(tmp_path, "a.json", [_row(1, 50), _row(2, 40)], sim_version="fidelity39-boss-relic-epoch5")
    b = _dump(tmp_path, "b.json", [_row(1, 30), _row(2, 20)], sim_version="fidelity38-act4-heart-epoch4")
    la, lb = load_dump(a), load_dump(b)
    out = compare(la, lb)
    assert out["same_rules"] is False
    report(la, lb, "a", "b", out)
    text = capsys.readouterr().out
    assert "[WARN]" in text and "different SIM_VERSIONs" in text


def _dump_meta(tmp_path, name, rows, **meta):
    payload = {"rows": rows, "mean_floor": sum(r["floor"] for r in rows) / len(rows),
               "wins": 0, "n": len(rows), "mode": "search",
               "battle_search_value": "rollout", "sim_version": "fidelity39-boss-relic-epoch5"}
    payload.update(meta)
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_a_weight_swap_is_called_out_even_when_the_arithmetic_is_fine(tmp_path, capsys):
    # The 2026-10-29 near-miss: defaults are checkpoints/coevolution/best_*, the deployed
    # jar is scratch/ep9_verify/*, and the pairing reported an 8-floor prior effect.
    a = _dump_meta(tmp_path, "a.json", [_row(1, 50), _row(2, 40)],
                   macro_sha="aaaaaaaaaaaaaaaa", battle_sha="bbbbbbbbbbbbbbbb", search_prior=True)
    b = _dump_meta(tmp_path, "b.json", [_row(1, 40), _row(2, 30)],
                   macro_sha="cccccccccccccccc", battle_sha="bbbbbbbbbbbbbbbb", search_prior=False)
    la, lb = load_dump(a), load_dump(b)
    out = compare(la, lb)
    report(la, lb, "a", "b", out)
    text = capsys.readouterr().out
    assert "macro weights differ" in text
    assert "policy prior differs" in text
    assert "battle weights differ" not in text


def test_missing_provenance_is_unknown_not_equal(tmp_path, capsys):
    a = _dump(tmp_path, "a.json", [_row(1, 50)])
    b = _dump_meta(tmp_path, "b.json", [_row(1, 40)],
                   macro_sha="cccccccccccccccc", battle_sha="bbbbbbbbbbbbbbbb")
    la, lb = load_dump(a), load_dump(b)
    report(la, lb, "a", "b", compare(la, lb))
    assert "no weight provenance" in capsys.readouterr().out


def test_matching_provenance_is_silent(tmp_path, capsys):
    a = _dump_meta(tmp_path, "a.json", [_row(1, 50)],
                   macro_sha="aaaa", battle_sha="bbbb", search_prior=False)
    b = _dump_meta(tmp_path, "b.json", [_row(1, 40)],
                   macro_sha="aaaa", battle_sha="bbbb", search_prior=False)
    la, lb = load_dump(a), load_dump(b)
    report(la, lb, "a", "b", compare(la, lb))
    assert "provenance" not in capsys.readouterr().out

def test_verdict_says_inside_the_noise_when_the_ci_straddles_zero(tmp_path, capsys):
    a = _dump(tmp_path, "a.json", [_row(1, 50), _row(2, 20)])
    b = _dump(tmp_path, "b.json", [_row(1, 20), _row(2, 50)])
    la, lb = load_dump(a), load_dump(b)
    out = compare(la, lb)
    report(la, lb, "a", "b", out)
    assert "inside the noise" in capsys.readouterr().out


# --- McNemar on the binary funnel (opt-in; default output must not move) -----

def _by_metric(out):
    return {m["metric"]: m for m in out["mcnemar"]}


def test_mcnemar_is_p_one_everywhere_when_the_two_dumps_agree(tmp_path):
    # Identical dumps: no discordant seed exists, so every metric must report
    # n=0 as p=1.0 (not a NaN, and not a 0 that would look like a huge win).
    rows = [_row(1, 55, True), _row(2, 51), _row(3, 40)]
    a = _dump(tmp_path, "a.json", rows)
    b = _dump(tmp_path, "b.json", [dict(r) for r in rows])
    out = compare(load_dump(a), load_dump(b), mcnemar=True)
    assert set(_by_metric(out)) == {"act3_clear", "act4_reach", "heart_win"}
    for metric, m in _by_metric(out).items():
        assert (m["a_only"], m["b_only"]) == (0, 0), metric
        assert m["p"] == 1.0, metric


def test_mcnemar_counts_discordant_seeds_and_computes_the_exact_p(tmp_path, capsys):
    # 10 seeds where a clears Act 3 and b does not, 1 seed the other way.
    # floor 51 clears Act 3 but not Act 4, so act4_reach stays undiscordant.
    a = _dump(tmp_path, "a.json", [_row(s, 51) for s in range(1, 11)] + [_row(11, 50)])
    b = _dump(tmp_path, "b.json", [_row(s, 50) for s in range(1, 11)] + [_row(11, 51)])
    la, lb = load_dump(a), load_dump(b)
    out = compare(la, lb, mcnemar=True)
    m = _by_metric(out)["act3_clear"]
    assert (m["a_only"], m["b_only"]) == (10, 1)
    # exact two-sided binomial on n = 11 discordant pairs:
    #   2 * (C(11,0) + C(11,1)) / 2**11 = 24 / 2048 = 0.01171875
    expected = min(1.0, 2 * sum(math.comb(11, k) for k in range(2)) / 2 ** 11)
    assert expected == pytest.approx(0.01171875)
    assert m["p"] == pytest.approx(expected)
    # the other two metrics have no discordant pair at all
    assert _by_metric(out)["act4_reach"]["p"] == 1.0
    assert _by_metric(out)["heart_win"]["p"] == 1.0
    # the report prints exactly one line per metric, in the documented shape
    report(la, lb, "a", "b", out)
    text = capsys.readouterr().out
    assert "mcnemar act3_clear: a-only 10 | b-only 1 | p=0.0117" in text
    assert text.count("mcnemar ") == 3


def test_mcnemar_key_and_report_lines_exist_only_when_asked(tmp_path, capsys):
    a = _dump(tmp_path, "a.json", [_row(1, 55, True)])
    b = _dump(tmp_path, "b.json", [_row(1, 40)])
    la, lb = load_dump(a), load_dump(b)

    default = compare(la, lb)
    assert "mcnemar" not in default
    report(la, lb, "a", "b", default)
    assert "mcnemar " not in capsys.readouterr().out

    out = compare(la, lb, mcnemar=True)
    assert isinstance(out["mcnemar"], list) and out["mcnemar"]
    # the result goes straight into --json, so it must survive json.dumps
    assert json.loads(json.dumps(out))["mcnemar"] == out["mcnemar"]
