"""The deck-quality potential must actually REACH the reward.

Regression guard for a shaping bug measured on 2026-10-19: with
`--macro-deck-potential data/deck_potential.json --macro-heart-potential 3.0`
the trainer computed phi(deck) for every macro record, published it as the
`P_aux@Act4` / `[PHI/deck]` telemetry -- and then never touched `step_rewards`,
because the only `apply_heart_potential` call sat inside the `elif` aux branch.
So the deck potential was a READOUT masquerading as a reward term, and every
A/B of its knobs (refit cadence, l2, pool) compared two identical objectives.

These tests pin: (a) the deck branch sets a shaping source, (b) the returned step
rewards differ from the un-shaped floor+hp+win sum, and (c) `--macro-heart-potential 0`
keeps the readout but leaves the reward alone (the control).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slay_next.models.entity_transformer import EntityTransformer  # noqa: E402
from slay_next.models.macro_scorer import MacroCritic, MacroScorer  # noqa: E402
from slay_next.training.train_coevolution import (  # noqa: E402
    key_phi_values,
    load_deck_potential,
    macro_reward_terms,
    play_coevolve_game,
)

PHI_PATH = ROOT / "data" / "deck_potential.json"


def _nets():
    torch.manual_seed(7)
    macro = MacroScorer().eval()
    battle = EntityTransformer().eval()
    critic = MacroCritic().eval()
    return macro, battle, critic


def _rollout(phi_coef: float):
    macro, battle, critic = _nets()
    opts = {
        "hp_mode": "delta",
        "hp_coef": 0.08,
        "heart_potential": phi_coef,
        "deck_potential": load_deck_potential(str(PHI_PATH)),
    }
    return play_coevolve_game(
        seed=20269101, macro_net=macro, battle_net=battle, macro_critic=critic,
        train=True, mcts_sims=1, eval_mode="pure", teacher_prob=0.0,
        teacher_prob_act3=0.0, reward_opts=opts, max_steps=40,
    ), opts


@pytest.mark.skipif(not PHI_PATH.exists(), reason="deck potential file not shipped")
def test_deck_potential_shapes_the_reward():
    g, _ = _rollout(phi_coef=3.0)
    terms = g["reward_terms"]
    assert terms is not None
    assert terms.get("phi_source") == "deck", (
        "the deck potential did not reach the reward: this reproduces the bug where "
        "phi(deck) was computed for telemetry only")
    phis = terms.get("heart_phi")
    assert phis, "no per-step potential recorded"
    # The shaped step rewards must not equal the un-shaped sum.
    unshaped = [f + h + w for f, h, w in
                zip(terms["floor"], terms["hp"], terms["win"])]
    shaped = g["macro_traj"]
    shaped_rewards = [float(row[3]) for row in shaped]
    assert len(shaped_rewards) == len(unshaped)
    assert any(abs(a - b) > 1e-6 for a, b in zip(shaped_rewards, unshaped)), (
        "shaped rewards are bit-identical to the un-shaped objective")
    # PBRS telescopes: the episode total may only differ by the constant -phi(s_0).
    gamma = 0.995
    phi_ext = list(phis) + [3.0 if g["is_heart_win"] else 0.0]
    telescoped = [
        gamma * phi_ext[i + 1] - phi_ext[i] for i in range(len(phis))
    ]
    for a, b, t in zip(shaped_rewards, unshaped, telescoped):
        assert abs((a - b) - t) < 1e-4


@pytest.mark.skipif(not PHI_PATH.exists(), reason="deck potential file not shipped")
def test_zero_heart_potential_keeps_reward_unshaped():
    g, _ = _rollout(phi_coef=0.0)
    terms = g["reward_terms"]
    assert terms is not None
    assert terms.get("phi_source") is None
    assert terms.get("heart_phi") is None
    unshaped = [f + h + w for f, h, w in
                zip(terms["floor"], terms["hp"], terms["win"])]
    shaped_rewards = [float(row[3]) for row in g["macro_traj"]]
    assert shaped_rewards == pytest.approx(unshaped, abs=1e-9)


def _rollout_keys(phi_coef: float, key_w: float):
    macro, battle, critic = _nets()
    opts = {
        "hp_mode": "delta",
        "hp_coef": 0.08,
        "heart_potential": phi_coef,
        "key_potential": key_w,
        "deck_potential": load_deck_potential(str(PHI_PATH)) if PHI_PATH.exists() else None,
    }
    return play_coevolve_game(
        seed=20269102, macro_net=macro, battle_net=battle, macro_critic=critic,
        train=True, mcts_sims=1, eval_mode="pure", teacher_prob=0.0,
        teacher_prob_act3=0.0, reward_opts=opts, max_steps=40,
    )


def test_key_phi_values_exact():
    """phi_key must be exactly weight * keys/3, read from the obs key one-hots."""
    import numpy as np

    rows = []
    for dim, idx0 in ((423, 420), (491, 480)):
        dim_rows = []
        for keys in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)):
            o = np.zeros(dim, dtype=np.float32)
            o[idx0], o[idx0 + 1], o[idx0 + 2] = keys
            dim_rows.append(o)
        if dim == 491:
            ep6_vals = key_phi_values(dim_rows, 1.5)
            assert np.allclose(ep6_vals, [0.0, 0.5, 1.0, 1.5])
        else:
            rows = dim_rows
    vals = key_phi_values(rows, 1.5)
    assert vals == pytest.approx([0.0, 0.5, 1.0, 1.5], abs=1e-9)
    # weight scales linearly and 0 is the exact control
    assert key_phi_values(rows, 0.0) == [0.0, 0.0, 0.0, 0.0]
    assert key_phi_values(rows, 3.0) == pytest.approx([0.0, 1.0, 2.0, 3.0], abs=1e-9)


def test_key_potential_shapes_without_deck_potential():
    """A key-only potential must reach the reward on its own (and keep the bounty)."""
    g = _rollout_keys(phi_coef=0.0, key_w=1.5)
    terms = g["reward_terms"]
    assert terms is not None
    assert terms.get("heart_phi"), "key potential did not reach the reward"
    assert "key" in (terms.get("phi_source") or "")
    # The terminal bounty must survive the telescope even with heart_potential=0:
    # if phi_T were taken from the coefficient it would be 0 and the +3.0 bounty
    # would silently vanish.
    phis = list(terms["heart_phi"])
    gamma = 0.995
    phi_term = float(terms["win"][-1])
    assert phi_term == pytest.approx(3.0 if g["is_heart_win"] else 0.0)
    phi_ext = phis + [phi_term]
    telescoped = [gamma * phi_ext[i + 1] - phi_ext[i] for i in range(len(phis))]
    unshaped = [f + h + w for f, h, w in
                zip(terms["floor"], terms["hp"], terms["win"])]
    shaped = [float(row[3]) for row in g["macro_traj"]]
    for a, b, t in zip(shaped, unshaped, telescoped):
        assert abs((a - b) - t) < 1e-4
