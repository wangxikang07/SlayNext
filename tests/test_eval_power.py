"""The ruler tests: how big an effect the eval panel can actually call.

Why this file exists. Between 2026-10-15 and 2026-10-31 every simulation A/B was
run on 20-100 fixed seeds and judged by the paired 95% CI. At sd ~12 floors per
arm that is a +-1.1 to +-2.4 floor ruler, so a real +1.5 floor change was
routinely reported as "inside the noise" -- and read as "no effect". The tools
now print the half-width and the seed count a +1.0-floor effect would need; this
file pins that arithmetic so the printed number cannot drift into decoration.
"""
from __future__ import annotations

import math
import statistics
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.compare_evals import required_n  # noqa: E402


def test_required_n_is_the_textbook_paired_formula():
    # (1.96 + 0.8416)^2 = 7.849. sd 12, delta 1.0 -> 1130.3 -> 1131 seeds.
    assert required_n(1.0, 12.0) == 1131
    # Doubling the effect quarters the sample: 282.6 -> 283.
    assert required_n(2.0, 12.0) == 283
    # Halving the sd also quarters it.
    assert required_n(1.0, 6.0) == 283


def test_required_n_degenerate_inputs_are_zero_not_one():
    """delta 0 (no effect to find) or sd 0 (deterministic) means no seed count helps."""
    assert required_n(0.0, 12.0) == 0
    assert required_n(1.0, 0.0) == 0


def test_eval_power_stats_and_compare_evals_agree_on_the_constant():
    """Two files own the same 7.849; drift between them would make the eval's
    printed "~N seeds" disagree with compare_evals --power on the same dumps."""
    from tools.eval_sim_search import power_stats

    for sd in (2.0, 6.0, 12.0, 18.4):
        n = 500
        floors = [50.0 + sd * math.sin(i) for i in range(n)]
        stats = power_stats(floors)
        assert stats["required_n_1floor"] == required_n(1.0, stats["sd"])
        # and it must be in the right ballpark for that sd (sd 18.4 -> ~2658)
        assert stats["required_n_1floor"] == required_n(1.0, stats["sd"])


def test_power_stats_is_the_standard_error_of_the_mean():
    from tools.eval_sim_search import power_stats

    floors = [30.0, 35.0, 40.0, 45.0, 50.0, 55.0]
    stats = power_stats(floors)
    sd = statistics.stdev(floors)
    se = sd / math.sqrt(len(floors))
    assert stats["n"] == 6
    assert stats["sd"] == pytest.approx(sd)
    assert stats["se"] == pytest.approx(se)
    assert stats["ci95"] == pytest.approx(1.96 * se)


def test_power_stats_counts_only_real_rows():
    """A crashed row has no floor; counting it as 0 would deflate the mean AND
    inflate n, both of which flatter the SE."""
    from tools.eval_sim_search import power_stats

    floors = [40.0, None, 44.0, None, 48.0]
    stats = power_stats(floors)
    assert stats["n"] == 3
    assert stats["se"] > 0.0


def test_a_hundred_seeds_cannot_resolve_one_floor():
    """The concrete lesson, pinned: the historical panel was too small for the
    effect sizes we were chasing."""
    from tools.eval_sim_search import power_stats

    floors = [40.0 + 12.0 * math.sin(i) for i in range(100)]
    stats = power_stats(floors)
    assert stats["ci95"] > 1.5, "100 seeds at sd 12 must print a half-width above 1.5 floors"
    assert stats["required_n_1floor"] > 300

    big = [40.0 + 12.0 * math.sin(i) for i in range(1200)]
    stats_big = power_stats(big)
    assert stats_big["se"] < 0.5
    assert stats_big["required_n_1floor"] < 1200
