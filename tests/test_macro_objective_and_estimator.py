"""Tests for the macro objective mix and the macro policy-gradient estimator.

Two independent defects are pinned here, both measured 2026-10-18:

A. Objective mix (`macro_reward_terms`)
   The legacy macro reward pays `0.08 * hp_ratio` on EVERY macro step. Because a
   longer run also has more macro steps, that term pays for duration twice and
   contributed 83.0% of the return on 6 sampled rollouts (floor progress: 17.0%,
   heart bounty: 0.0%; one macro step of hp == 0.0648 floors, versus 4/55 = 0.0727
   for entering Act 4). The replacement (`hp_mode="delta"`) pays only the hp
   CHANGE between consecutive decisions, so it cannot be farmed by taking more
   steps at the same hp; its sum is the net hp change of the rollout.
   Tests: legacy parity, telescoping, duration invariance, term additivity.

B. Estimator bias (`game_loss(use_is_ratio=True)`)
   Macro actions are sampled from `mu = (1-eps)*softmax(scores/T) + eps*uniform`,
   so mu != pi. The plain `-log pi(a) * A` form is then a gradient estimator for
   mu, not pi. The clipped importance-ratio surrogate fixes it and bounds the step.
   Tests: ratio == 1 reproduces the plain loss; a low behaviour log-prob is clipped.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "slay_next"))

from slay_next.models.macro_scorer import MacroScorer, MacroCritic
from slay_next.training.train_coevolution import (
    MACRO_HP_MODES, macro_reward_terms, macro_step_rewards, macro_reward_summary, game_loss,
)


# ---------------------------------------------------------------------------
# A. objective mix
# ---------------------------------------------------------------------------
def _records(triples, final_floor, final_hp, max_hp):
    """triples: [(floor, hp), ...] -> raw_macro_records-shaped tuples."""
    out = []
    for floor, hp in triples:
        out.append(([0.0], [[]], 0, floor, hp, max_hp, False, 0.0))
    return out


def _legacy_reward(records, final_floor, final_hp, max_hp, is_heart):
    """Verbatim copy of the pre-2026-10-18 inline formula (the thing being replaced)."""
    T = len(records)
    rewards = []
    for idx in range(T):
        p_floor = records[idx][3]
        if idx + 1 < T:
            next_floor = records[idx + 1][3]
            next_hp = records[idx + 1][4]
            next_max_hp = records[idx + 1][5]
            step_win = 0.0
        else:
            next_floor = final_floor
            next_hp = final_hp
            next_max_hp = max_hp
            step_win = 3.0 if is_heart else 0.0
        delta_f = max(0, next_floor - p_floor)
        step_survival = 0.08 * (float(next_hp) / max(1, next_max_hp))
        if idx + 1 == T and is_heart:
            step_survival += 0.5 * (float(final_hp) / max(1, max_hp))
        rewards.append((delta_f / 55.0) + step_survival + step_win)
    return rewards


def test_level_mode_is_bit_identical_to_the_legacy_formula():
    for is_heart in (False, True):
        records = _records([(5, 80), (6, 71), (7, 80), (8, 60)], 8, 60, 80)
        legacy = _legacy_reward(records, 8, 60, 80, is_heart)
        for hp_mode in MACRO_HP_MODES:
            got = macro_step_rewards(records, 8, 60, 80, is_heart, hp_mode=hp_mode)
            if hp_mode == "level":
                assert got == pytest.approx(legacy, abs=1e-12)
            else:
                # The non-legacy modes must NOT be silently equal to legacy.
                assert got != pytest.approx(legacy, abs=1e-6)


def test_terms_sum_to_the_step_reward_in_every_mode():
    records = _records([(10, 75), (11, 75), (12, 66)], 12, 66, 80)
    for hp_mode in MACRO_HP_MODES:
        terms = macro_reward_terms(records, 12, 66, 80, False, hp_mode=hp_mode)
        s = macro_step_rewards(records, 12, 66, 80, False, hp_mode=hp_mode)
        summed = [f + h + w for f, h, w in zip(terms["floor"], terms["hp"], terms["win"])]
        assert summed == pytest.approx(s, abs=1e-12)
        assert len(terms["floor"]) == len(records)


def test_delta_hp_term_telescopes_to_the_net_change():
    """Sum of the delta terms == coef * (final ratio - first ratio), path independent."""
    max_hp = 80
    records = _records([(20, 80), (21, 64), (22, 72), (23, 50)], 23, 50, max_hp)
    terms = macro_reward_terms(records, 23, 50, max_hp, False, hp_mode="delta", hp_coef=0.08)
    expected = 0.08 * ((50 / max_hp) - (80 / max_hp))
    assert sum(terms["hp"]) == pytest.approx(expected, abs=1e-12)


def test_delta_mode_does_not_pay_for_duration_but_level_mode_does():
    """Same hp trajectory, twice as many decisions: delta invariant, legacy doubles."""
    # 10 decisions descending 80 -> 60, then the same 10 floors with 20 decisions.
    sparse = _records([(floor, 80 - (floor - 10) * 2) for floor in range(10, 20)], 20, 60, 80)
    dense = []
    for floor in range(10, 20):
        hp = 80 - (floor - 10) * 2
        dense.append((floor, hp))
        dense.append((floor, hp))  # duplicate decision at the same hp/floor
    dense_records = _records(dense, 20, 60, 80)

    lvl_s = sum(macro_reward_terms(sparse, 20, 60, 80, False, hp_mode="level")["hp"])
    lvl_d = sum(macro_reward_terms(dense_records, 20, 60, 80, False, hp_mode="level")["hp"])
    dlt_s = sum(macro_reward_terms(sparse, 20, 60, 80, False, hp_mode="delta")["hp"])
    dlt_d = sum(macro_reward_terms(dense_records, 20, 60, 80, False, hp_mode="delta")["hp"])

    assert lvl_d > 1.8 * lvl_s, f"level mode should pay for duration: sparse={lvl_s}, dense={lvl_d}"
    assert dlt_d == pytest.approx(dlt_s, abs=1e-12)


def test_reward_summary_reports_shares_that_sum_to_one():
    records = _records([(1, 80), (2, 70), (3, 60)], 3, 60, 80)
    terms = macro_reward_terms(records, 3, 60, 80, False, hp_mode="level")
    s = macro_reward_summary(terms)
    assert abs(sum(s["shares"].values()) - 1.0) < 1e-9
    assert s["steps"] == 3


# ---------------------------------------------------------------------------
# B. estimator
# ---------------------------------------------------------------------------
def _traj(obs, logp):
    """One-step macro trajectory with a recorded behaviour log-prob."""
    descs = [[0.0] * 368 for _ in range(3)]
    for i, d in enumerate(descs):
        d[i] = 1.0
    item = (obs, descs, 0, 0.1, obs, 1.0, False, 3, logp)
    return [item]


def _models():
    torch.manual_seed(0)
    net = MacroScorer(input_dim=791, aux_dim=4)
    net.eval()
    critic = MacroCritic(obs_dim=423, aux_dim=4)
    critic.eval()
    return net, critic


def _current_logp(net, obs, descs, a):
    with torch.no_grad():
        return float(torch.log_softmax(net.score(torch.tensor(obs), descs), dim=0)[a].item())


def test_ratio_one_reproduces_the_plain_gradient():
    """At r == 1 the surrogate is a different CONSTANT but the same gradient.

    The plain form is ``-log pi(a) * A``; the surrogate is ``-r * A`` with
    ``r = exp(log pi(a) - log mu(a))``.  At r == 1 they differ by the constant
    ``log mu(a) * A`` and therefore have identical parameter gradients, which is
    the property that matters (loss magnitudes are not comparable across the two
    forms, so comparing values would be a wrong test).
    """
    net, critic = _models()
    obs = [0.4] * 423
    descs = _traj(obs, 0.0)[0][1]
    logp = _current_logp(net, obs, descs, 0)
    traj = _traj(obs, logp)

    plain, _ = game_loss(net, critic, traj, [1.0], [0.5], entropy_coef=0.0)
    net.zero_grad()
    plain.backward()
    g_plain = [p.grad.detach().clone() for p in net.parameters() if p.grad is not None]

    net.zero_grad()
    diag: dict = {}
    ratio, _ = game_loss(net, critic, traj, [1.0], [0.5], entropy_coef=0.0,
                         use_is_ratio=True, diag=diag)
    ratio.backward()
    g_ratio = [p.grad.detach().clone() for p in net.parameters() if p.grad is not None]

    assert diag["is_ratio_enabled"] is True
    assert diag["ratio_mean"] == pytest.approx(1.0, abs=1e-6)
    assert diag["clip_frac"] == 0.0
    assert len(g_plain) == len(g_ratio) and len(g_plain) > 0
    for a, b in zip(g_plain, g_ratio):
        assert torch.allclose(a, b, atol=1e-7, rtol=1e-6)
    # And the surrogate's value is the advantage baseline, not -log pi(a) * A.
    assert float(ratio) == pytest.approx(-1.0, abs=1e-6)


def test_low_behaviour_logp_is_clipped_and_bounded():
    net, critic = _models()
    obs = [0.4] * 423
    descs = _traj(obs, 0.0)[0][1]
    logp = _current_logp(net, obs, descs, 0)
    # Behaviour policy put 100x less mass on the action -> ratio ~100, well past clip.
    traj = _traj(obs, logp - 4.605170185988092)  # log(100)
    diag: dict = {}
    loss, _ = game_loss(net, critic, traj, [1.0], [0.5], entropy_coef=0.0,
                        use_is_ratio=True, clip_ratio=0.2, diag=diag)
    assert diag["clip_frac"] == 1.0
    assert diag["ratio_max"] > 50.0
    # Clipped surrogate = -min(r*A, 1.2*A) = -1.2 for A=1, however large r is.
    assert float(loss) == pytest.approx(-1.2, abs=1e-6)


def test_missing_behaviour_logp_falls_back_to_the_plain_estimator():
    net, critic = _models()
    traj = _traj([0.4] * 423, 0.0)
    traj[0] = traj[0][:8]  # drop the logp slot
    plain, _ = game_loss(net, critic, traj, [1.0], [0.5], entropy_coef=0.0)
    diag: dict = {}
    fb, _ = game_loss(net, critic, traj, [1.0], [0.5], entropy_coef=0.0,
                      use_is_ratio=True, diag=diag)
    assert diag["is_ratio_enabled"] is False
    assert float(fb) == pytest.approx(float(plain), rel=1e-6, abs=1e-7)
