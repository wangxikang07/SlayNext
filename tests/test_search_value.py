"""Contract tests for the learned battle leaf value (the hand-score replacement).

The point of these is not arithmetic: it is that the search ranks actions by the
value function and that the diagnostics which decide "is this value usable at
all" actually move.  A silently-constant value would look fine here and fail in
training, so `test_leaf_decision_uses_value_fn_to_rank` asserts the RANKING.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

from slay_next.training.search_value import (  # noqa: E402
    ACTION_DIM,
    ACTION_END_TURN,
    CTX_DIM,
    RunValueNet,
    aggregate_leaf_qs,
    context_from_row,
    leaf_decision,
    make_run_value_fn,
    summarise_stats,
)


def test_aggregate_leaf_qs_empty_is_end_turn():
    best, dist = aggregate_leaf_qs([], [])
    assert best == ACTION_END_TURN
    assert len(dist) == ACTION_DIM
    assert sum(dist) == 0.0


def test_aggregate_leaf_qs_averages_repeated_action_visits():
    # action 3 visited twice (0.0, 4.0 -> mean 2.0) beats action 5 (1.0)
    best, dist = aggregate_leaf_qs([3, 3, 5], [0.0, 4.0, 1.0], temp=0.5)
    assert best == 3
    assert dist[3] > dist[5]
    assert dist[5] > 0.0
    assert abs(sum(dist) - 1.0) < 1e-6


def test_aggregate_leaf_qs_temperature_controls_sharpness():
    _, sharp = aggregate_leaf_qs([3, 5], [1.0, 0.0], temp=0.01)
    _, flat = aggregate_leaf_qs([3, 5], [1.0, 0.0], temp=10.0)
    assert sharp[3] > 0.99
    assert flat[3] < 0.6


class _FakeEnv:
    """Minimal stand-in for RustFullRunEnv's battle API."""

    def __init__(self, acts, leaf_obs, floor=10, act=1, boss=False):
        self._acts = acts
        self._obs = leaf_obs
        self._floor = floor
        self._act = act
        self._boss = boss
        self.kwargs = None

    def get_battle_leaves(self, n_sims, horizon_turns, horizon_steps, early_stop, n_dets):
        self.kwargs = (n_sims, horizon_turns, horizon_steps, early_stop, n_dets)
        return list(self._acts), [None] * len(self._acts), [list(o) for o in self._obs]

    def get_current_floor(self):
        return self._floor

    def get_act(self):
        return self._act

    def is_boss(self):
        return self._boss

    def is_elite_or_boss(self):
        return self._boss


def test_leaf_decision_uses_value_fn_to_rank():
    # Two actions, three visits each.  The value function is a pure lookup on the
    # first observation dim, so the winner is determined by construction.
    acts = [2, 2, 2, 7, 7, 7]
    obs = [[0.1], [0.1], [0.1], [0.9], [0.9], [0.9]]
    env = _FakeEnv(acts, obs)

    def value_fn(batch, ctx):
        return np.asarray(batch, dtype=np.float32)[:, 0]

    stats: dict = {}
    best, dist = leaf_decision(env, value_fn, n_sims=6, temp=0.05, stats=stats)
    assert best == 7
    assert dist[7] > dist[2]
    assert env.kwargs[0] == 6
    assert stats["calls"] == 1
    assert stats["leaves"] == 6
    assert stats["n_unique_act"] == 2
    assert stats["q_max"] == pytest.approx(0.9)
    assert stats["dist_max"] > 0.5


def test_leaf_decision_reports_zero_spread_for_constant_value():
    """A dead value function must be VISIBLE, not silently uniform."""
    env = _FakeEnv([2, 7], [[0.5], [0.5]])
    stats: dict = {}
    leaf_decision(env, lambda b, c: np.zeros(len(b), dtype=np.float32), n_sims=2, stats=stats)
    assert stats["spread"] == pytest.approx(0.0)
    assert stats["dist_max"] == pytest.approx(0.5, abs=0.01)
    assert "spread" in summarise_stats(stats)


def test_leaf_decision_returns_none_without_leaves():
    env = _FakeEnv([], [])
    assert leaf_decision(env, lambda b, c: np.zeros(len(b)), n_sims=8) is None


def test_context_from_row_matches_expected_shape_and_act():
    for floor, act in ((1, 1), (16, 1), (17, 2), (33, 2), (34, 3), (50, 3), (55, 4)):
        ctx = context_from_row(floor)
        assert ctx.shape == (CTX_DIM,)
        assert ctx[1] * 4.0 == pytest.approx(act)


def test_run_value_net_dual_head():
    import torch
    net = RunValueNet(obs_dim=10, ctx_dim=4, hidden=32, dual_head=True)
    assert hasattr(net, "floor_head")
    assert hasattr(net, "heart_head")
    assert net.heart_head is not None
    assert net.head is net.floor_head

    obs = torch.randn(5, 10)
    ctx = torch.randn(5, 4)
    v_floor = net(obs, ctx, return_heart=False)
    assert v_floor.shape == (5,)

    v_heart = net(obs, ctx, return_heart=True)
    assert v_heart.shape == (5,)
    # Sigmoid output in [0, 1]
    assert (v_heart >= 0.0).all() and (v_heart <= 1.0).all()


def test_run_value_net_single_head_backward_compatibility():
    import torch
    net = RunValueNet(obs_dim=10, ctx_dim=4, hidden=32, dual_head=False)
    assert net.heart_head is None
    obs = torch.randn(5, 10)
    ctx = torch.randn(5, 4)
    v_floor = net(obs, ctx, return_heart=False)
    v_heart_fallback = net(obs, ctx, return_heart=True)
    assert torch.allclose(v_floor, v_heart_fallback)


def test_make_run_value_fn_switches_to_heart_head_on_floor_50_plus():
    import torch
    net = RunValueNet(obs_dim=10, ctx_dim=4, hidden=32, dual_head=True)
    # Force floor_head and heart_head to distinct constant biases
    with torch.no_grad():
        net.floor_head.weight.zero_()
        net.floor_head.bias.fill_(0.25)
        net.heart_head.weight.zero_()
        net.heart_head.bias.fill_(2.0)  # sigmoid(2.0) ~= 0.8808

    fn = make_run_value_fn(net, device="cpu", heart_threshold_floor=50)

    # Floor 20: Act 2 -> should return floor_head (0.25)
    ctx_act2 = np.array([20.0 / 55.0, 2.0 / 4.0, 0.0, 0.0], dtype=np.float32)
    obs_batch = np.zeros((3, 10), dtype=np.float32)
    val_act2 = fn(obs_batch, ctx_act2)
    assert np.allclose(val_act2, 0.25, atol=1e-4)

    # Floor 55: Heart -> should return heart_head sigmoid (approx 0.8808)
    ctx_heart = np.array([55.0 / 55.0, 4.0 / 4.0, 1.0, 1.0], dtype=np.float32)
    val_heart = fn(obs_batch, ctx_heart)
    assert np.allclose(val_heart, 0.8808, atol=1e-3)

