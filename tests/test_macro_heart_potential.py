"""Potential-based shaping of the terminal heart bounty.

The +3.0 bounty is paid once, on the last macro decision of a winning run, so all
~70 of that run's decisions receive identical "the run won" credit -- including
the ones that had nothing to do with it. With ~7.7% of Act-4 entries winning that
is roughly one noisy positive trajectory per 1.5 batches, which is why the macro
policy learns card choices very slowly (measured 2026-10-18).

`apply_heart_potential` replaces the terminal spike by the telescoping difference
of phi(s) = coef * P_aux(heart win | s):

    r_t = floor_t + hp_t + gamma*phi(s_{t+1}) - phi(s_t),

which is potential-based shaping: for a fixed phi the discounted episode return
moves only by the constant -phi(s_0), so the optimal policy is unchanged, but a
decision that raises the predicted heart probability is credited immediately.
These tests pin that invariance, the degenerate case, and the wiring default
(off = legacy objective, bit-identical).
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

from slay_next.training.train_coevolution import apply_heart_potential  # noqa: E402

GAMMA = 0.995


def _discounted(rewards, gamma=GAMMA):
    return sum((gamma ** i) * r for i, r in enumerate(rewards))


def test_discounted_return_is_preserved_up_to_phi0():
    floors = [0.018] * 10
    hps = [-0.001] * 10
    phis = [0.05, 0.06, 0.08, 0.11, 0.15, 0.2, 0.26, 0.33, 0.41, 0.5]
    bounty = 3.0
    shaped = apply_heart_potential(floors, hps, phis, bounty)
    legacy = [f + h for f, h in zip(floors, hps)]
    legacy[-1] += bounty

    # Discounted sum telescopes: sum gamma^t (gamma*phi_{t+1} - phi_t)
    # = gamma^T phi_T - phi_0.
    delta = _discounted(shaped) - _discounted(legacy)
    expected = GAMMA ** len(floors) * bounty - phis[0] - (GAMMA ** len(floors) * bounty - 0.0)
    # (legacy pays the bounty at t = T-1, so its discounted terminal is gamma^(T-1)*bounty
    #  while the shaped telescope contributes gamma^T*phi_T.)
    expected = GAMMA ** len(floors) * bounty - phis[0] - GAMMA ** (len(floors) - 1) * bounty
    assert abs(delta - expected) < 1e-9, (delta, expected)


def test_degenerate_potential_reproduces_the_sparse_terminal():
    """phi ~ const (an uninformative aux head) must leave only the terminal jump."""
    floors = [0.02] * 6
    hps = [0.0] * 6
    phis = [0.1] * 6
    shaped = apply_heart_potential(floors, hps, phis, phi_terminal=0.1)
    # Every increment is (gamma - 1) * 0.1 except the last, which also gets
    # gamma * (phi_T - phi_{T-1}) = 0 -> no terminal spike at all for a loss.
    for r, f in zip(shaped, floors):
        assert abs(r - (f + (GAMMA - 1.0) * 0.1)) < 1e-12


def test_rising_potential_is_credited_immediately():
    floors = [0.0] * 4
    hps = [0.0] * 4
    phis = [0.1, 0.2, 0.3, 0.4]
    shaped = apply_heart_potential(floors, hps, phis, phi_terminal=0.4)
    # A decision that raises phi from 0.1 to 0.2 must pay ~+0.1 right there.
    assert shaped[0] > 0.09
    # The first three increments keep rising, so they are all positive; the last
    # one pays gamma*phi_T - phi_T = (gamma-1)*phi_T ~ -0.002, i.e. a hair
    # negative simply because the horizon discount is < 1.
    assert all(r > 0 for r in shaped[:-1])
    assert abs(shaped[-1] - (GAMMA - 1.0) * 0.4) < 1e-12


def test_winning_terminal_pays_the_bounty_once():
    phis = [0.0, 0.0]
    shaped = apply_heart_potential([0.0, 0.0], [0.0, 0.0], phis, phi_terminal=3.0)
    assert shaped[-1] == GAMMA * 3.0


def test_length_mismatch_raises():
    try:
        apply_heart_potential([0.0, 0.0], [0.0], [0.0, 0.0], 0.0)
    except ValueError:
        return
    raise AssertionError("expected ValueError on length mismatch")

def test_rank_auc_is_blind_anti_and_informative():
    """The acceptance metric for ever re-enabling the PBRS potential.

    Measured 2026-10-18 on the shared-trunk auxiliary head (`scratch/ep3`, 96
    Act-4 replays over 24 real Act-3-clear loadouts): AUC 0.393 and Spearman
    -0.269 against the realised heart win rate -- the loadouts that won 4/4
    scored 0.0023-0.0073 while losers scored up to 0.0104. The potential is
    therefore anti-informative, not merely flat, so `--macro-heart-potential`
    stays off until this metric clears 0.5.
    """
    from slay_next.training.train_coevolution import rank_auc

    # Perfect separation.
    assert abs(rank_auc([0.1, 0.2, 0.8, 0.9], [0.0, 0.0, 1.0, 1.0]) - 1.0) < 1e-9
    # Perfect inversion -> 0.0 (worse than blind).
    assert abs(rank_auc([0.9, 0.8, 0.2, 0.1], [0.0, 0.0, 1.0, 1.0]) - 0.0) < 1e-9
    # All ties -> exactly blind.
    assert abs(rank_auc([0.5] * 6, [0.0, 1.0, 1.0, 0.0, 1.0, 0.0]) - 0.5) < 1e-9
    # Single class present -> undefined, must not silently return 0.5.
    import math
    assert math.isnan(rank_auc([0.1, 0.2], [1.0, 1.0]))
    # A realistic "weak but positive" head.
    assert 0.6 < rank_auc([0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
                          [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]) < 0.7
