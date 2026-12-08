"""The macro hp term must be a potential, and the win term must be terminal.

Why this file exists (memo section 8 T4). The macro return is a sum of per-step
terms, and PPO spends them as if each step's reward were an independent fact.
That is only true for a TERMINAL signal. A per-step LEVEL term (`hp_coef *
hp_ratio`, the default) is not terminal: it pays for duration a second time, so
"survive more steps at the same HP" is rewarded even when nothing was achieved,
and the sum depends on how finely the run happens to be chopped into macro
decisions. A DELTA term telescopes: sum over steps == hp_coef * (last - first)
regardless of the number of steps, which is what makes `--macro-hp-mode delta`
a shaping term rather than a second objective.

These tests pin three properties that must hold no matter how the coefficients
are tuned:

  (a) delta mode telescopes exactly (including under step splitting),
  (b) level mode does not, and grows with the step count,
  (c) the win bounty is paid exactly once, on the last step, and only for a
      heart kill -- a bounty paid on every step would be a length reward again.

The one non-telescoping piece of delta mode is the terminal heart survival bonus
(0.5 * final hp ratio). It is a terminal payment by construction, so it is
allowed to appear once and only on the final step.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slay_next.training.train_coevolution import (  # noqa: E402
    macro_reward_terms,
    macro_reward_summary,
    macro_step_rewards,
)

# A record is (obs, descs, action, floor, hp, max_hp, is_campfire[, logp]);
# macro_reward_terms only reads fields 3, 4 and 5.
def _rec(floor, hp, max_hp=80, is_campfire=False):
    return (None, None, 0, floor, hp, max_hp, is_campfire)


def _walk():
    """A plausible short run: some HP lost, one floor gained per step."""
    return [
        _rec(1, 80),
        _rec(2, 74),
        _rec(3, 71),
        _rec(5, 60),
        _rec(6, 58),
    ]


def test_delta_mode_telescopes_to_the_hp_change():
    recs = _walk()
    terms = macro_reward_terms(recs, final_floor=7, final_hp=52, max_hp=80,
                               is_heart=False, hp_mode="delta")
    first_ratio = 80 / 80.0
    last_ratio = 52 / 80.0
    expected = 0.08 * (last_ratio - first_ratio)
    assert sum(terms["hp"]) == pytest.approx(expected, abs=1e-12)


def test_delta_mode_is_invariant_to_step_splitting():
    """Splitting a step into two (same endpoints, same HP) must not change the sum.

    This is the property level mode lacks, and the reason delta mode can be
    described as a potential rather than as a second reward.
    """
    coarse = [_rec(1, 80), _rec(3, 60), _rec(6, 40)]
    fine = [_rec(1, 80), _rec(2, 70), _rec(3, 60), _rec(4, 50), _rec(6, 40)]
    a = macro_reward_terms(coarse, final_floor=6, final_hp=40, max_hp=80,
                           is_heart=False, hp_mode="delta")
    b = macro_reward_terms(fine, final_floor=6, final_hp=40, max_hp=80,
                           is_heart=False, hp_mode="delta")
    assert sum(a["hp"]) == pytest.approx(sum(b["hp"]), abs=1e-12)


def test_level_mode_pays_for_duration():
    """Same endpoints, more steps => strictly larger hp return in level mode."""
    coarse = [_rec(1, 80), _rec(3, 60), _rec(6, 40)]
    fine = [_rec(1, 80), _rec(2, 70), _rec(3, 60), _rec(4, 50), _rec(6, 40)]
    a = macro_reward_terms(coarse, final_floor=6, final_hp=40, max_hp=80,
                           is_heart=False, hp_mode="level")
    b = macro_reward_terms(fine, final_floor=6, final_hp=40, max_hp=80,
                           is_heart=False, hp_mode="level")
    assert sum(b["hp"]) > sum(a["hp"])
    # ...and it is not a function of the endpoints alone.
    assert sum(a["hp"]) != pytest.approx(sum(b["hp"]), abs=1e-6)


def test_none_mode_has_no_hp_term():
    terms = macro_reward_terms(_walk(), final_floor=7, final_hp=52, max_hp=80,
                               is_heart=False, hp_mode="none")
    assert all(x == 0.0 for x in terms["hp"])


def test_win_bounty_is_terminal_and_conditional():
    recs = _walk()
    heart = macro_reward_terms(recs, final_floor=55, final_hp=20, max_hp=80,
                               is_heart=True, hp_mode="delta")
    assert heart["win"][-1] == 3.0
    assert all(x == 0.0 for x in heart["win"][:-1])
    no_heart = macro_reward_terms(recs, final_floor=50, final_hp=20, max_hp=80,
                                  is_heart=False, hp_mode="delta")
    assert all(x == 0.0 for x in no_heart["win"])


def test_terminal_heart_survival_bonus_is_paid_once():
    recs = _walk()
    for mode in ("delta", "level"):
        p = macro_reward_terms(recs, final_floor=55, final_hp=20, max_hp=80,
                               is_heart=False, hp_mode=mode)
        h = macro_reward_terms(recs, final_floor=55, final_hp=20, max_hp=80,
                               is_heart=True, hp_mode=mode)
        diff = sum(h["hp"]) - sum(p["hp"])
        assert diff == pytest.approx(0.5 * (20 / 80.0), abs=1e-12)
        # every other step is identical
        assert h["hp"][:-1] == p["hp"][:-1]


def test_floor_term_is_unnormalised_but_extinction_safe():
    """Floors pay +1/55 per floor, never negative, and are not clipped at 1.0."""
    recs = [_rec(1, 80), _rec(2, 80), _rec(2, 80), _rec(120, 80)]
    terms = macro_reward_terms(recs, final_floor=120, final_hp=80, max_hp=80,
                               is_heart=False, hp_mode="none")
    assert terms["floor"][0] == pytest.approx(1 / 55.0)
    # a step that does not advance the floor earns nothing (max(0, ...))
    assert terms["floor"][1] == 0.0
    # a 55-floor jump is worth exactly 1.0; a longer one is NOT clamped to it,
    # which is what makes the floor term's scale a documented choice and not an
    # accident of a min(1.0, ...) somewhere.
    assert terms["floor"][2] == pytest.approx(118 / 55.0)


def test_step_rewards_equal_the_sum_of_terms():
    for mode in ("level", "delta", "none"):
        terms = macro_reward_terms(_walk(), final_floor=55, final_hp=20, max_hp=80,
                                   is_heart=True, hp_mode=mode)
        total = macro_step_rewards(_walk(), final_floor=55, final_hp=20, max_hp=80,
                                   is_heart=True, hp_mode=mode)
        assert len(total) == len(terms["floor"])
        for i, got in enumerate(total):
            assert got == pytest.approx(
                terms["floor"][i] + terms["hp"][i] + terms["win"][i], abs=1e-12)


def test_summary_reports_the_mix_that_the_reward_line_prints():
    terms = macro_reward_terms(_walk(), final_floor=55, final_hp=20, max_hp=80,
                               is_heart=True, hp_mode="delta")
    s = macro_reward_summary(terms)
    assert s["steps"] == len(_walk())
    assert s["grand"] == pytest.approx(
        sum(terms["floor"]) + sum(terms["hp"]) + sum(terms["win"]), abs=1e-9)
    assert set(s["shares"]) == {"floor", "hp", "win"}
    assert sum(s["shares"].values()) == pytest.approx(1.0, abs=1e-9)
