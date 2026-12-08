"""Champion promotion is a non-inferiority test, not a superiority test.

Measured 2026-10-29: every Gate-2 verdict in ep10/ep12 was a REJECT on a paired
difference of -0.6 to -2.1 floors, and ep11 was rejected at +1.48 floors with a
lower 95% bound of -0.11 -- i.e. a genuine +1.5 gain cleared the bar roughly 40%
of the time. The championship froze while the policy kept moving. These tests pin
the replacement rule: promote unless the candidate is provably worse by more than
the margin, and never let the margin compound across a chain of promotions.
"""

import pytest

from slay_next.training import train_coevolution as tc


def test_a_genuine_improvement_is_promoted():
    passed, note = tc.gate2_decision((+1.48, 0.97, 100), 40.60, 40.98)
    assert passed
    assert "PASS" in note and "non-inferiority" in note


def test_a_flat_candidate_inside_the_margin_is_promoted():
    # -0.10 +- 0.20 floors: indistinguishable, and the margin says that is enough.
    passed, _ = tc.gate2_decision((-0.10, 0.20, 100), 40.50, 40.98)
    assert passed


def test_a_provably_worse_candidate_is_rejected():
    passed, note = tc.gate2_decision((-2.03, 1.16, 100), 38.95, 40.98)
    assert not passed
    assert "REJECT" in note


def test_the_margin_is_a_half_floor_and_is_stated_in_the_note():
    assert tc.GATE2_INFERIORITY_MARGIN == 0.5
    _, note = tc.gate2_decision((-0.10, 0.40, 100), 40.90, 40.98)
    assert "-0.50 non-inferiority margin" in note


def test_the_absolute_guard_stops_the_margin_from_compounding():
    # A paired result inside the margin, but the candidate is 0.9 floors below the
    # best sealed floor ever recorded: promoting it would let a chain of promotions
    # random-walk the champion down 0.5 at a time.
    passed, note = tc.gate2_decision((+0.10, 0.30, 100), 40.05, 40.98)
    assert not passed
    assert "absolute guard" in note


def test_no_sealed_baseline_promotes_unconditionally():
    passed, note = tc.gate2_decision(None, 40.0, 0.0)
    assert passed
    assert "no sealed baseline" in note


def test_the_trainer_routes_the_paired_path_through_the_helper():
    import inspect

    src = inspect.getsource(tc)
    assert "gate2_passed, _gate2_note = gate2_decision(" in src
    # the old superiority test must be gone
    assert "(_m - 1.645 * _se) > 0.0" not in src
