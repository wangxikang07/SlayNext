"""Macro prioritized replay: capacity, priority, and the guard rails.

Why this file exists: the macro learner consumes each batch of 64 runs and then
discards it, so the trajectories that actually carry the signal -- 8.3% Act-4
entries, 1.7% heart wins -- contribute to one update and vanish. The buffer
keeps them and re-scores them with the CURRENT critic, which makes it safe (no
stale advantages) but off-policy, hence the hard requirement on
--macro-is-ratio.

These tests pin the three properties that make it safe to switch on:
  * the step budget bounds memory (observations are 423 floats per decision);
  * rarity (Act 4 / heart) actually drives the sampling, not just the mix;
  * it stays OFF by default, and refuses to run without the IS ratio.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from slay_next.training import train_coevolution as tc  # noqa: E402


def _traj(n_steps, tag=0):
    """A macro trajectory is a list of tuples. The buffer only looks at length,
    but the tests need to identify which trajectory came back out of sample(),
    so the tag rides in slot 2 (the action index)."""
    return [({"obs": i}, None, tag, 0.0, None, 0.0, False, 0, -0.1) for i in range(n_steps)]


def test_empty_trajectory_is_ignored():
    buf = tc.MacroReplayBuffer(max_steps=1000)
    assert buf.add([]) is False
    assert len(buf) == 0 and buf.total_steps == 0


def test_step_budget_evicts_oldest_first():
    buf = tc.MacroReplayBuffer(max_steps=100)
    for _ in range(4):
        buf.add(_traj(30))          # 4 x 30 = 120 > 100 -> the oldest must go
    assert buf.total_steps <= 100
    assert len(buf) == 3
    assert buf.steps == [30, 30, 30]


def test_a_single_oversized_trajectory_is_kept_not_dropped():
    # A run longer than the whole budget must still be storable: silently
    # ignoring every add would make the switch look enabled while doing nothing.
    buf = tc.MacroReplayBuffer(max_steps=10)
    buf.add(_traj(50))
    assert len(buf) == 1 and buf.total_steps == 50


def test_priority_prefers_act4_and_heart_trajectories():
    buf = tc.MacroReplayBuffer(max_steps=100000, act4_boost=8.0, heart_boost=25.0, seed=7)
    for _ in range(20):
        buf.add(_traj(4, tag=0))                       # plain run
    for _ in range(10):
        buf.add(_traj(4, tag=1), reached_act4=True)    # reached Act 4
    for _ in range(2):
        buf.add(_traj(4, tag=2), reached_act4=True, heart_win=True)  # broke the heart

    assert buf.act4_runs == 12 and buf.heart_runs == 2
    assert buf.priorities[0] == pytest.approx(1.0)
    assert buf.priorities[20] == pytest.approx(9.0)
    assert buf.priorities[-1] == pytest.approx(34.0)

    # Heart runs are 2/32 of the buffer (6.25%) but carry priority 34/178 =
    # 19% of the mass each. Over many draws they must be heavily over-represented,
    # which is the whole point: uniform replay would keep under-sampling them.
    draws = [buf.sample(8) for _ in range(300)]
    total = sum(len(b) for b in draws)
    heart = sum(1 for b in draws for t in b if t[0][2] == 2)
    act4 = sum(1 for b in draws for t in b if t[0][2] in (1, 2))
    # Observed: 22.7% of all picks are heart runs (uniform 6.25%) and 91% of
    # batches contain at least one (uniform: 1 - C(30,8)/C(32,8) = 44%).
    assert heart / total > 0.15
    assert act4 / total > 0.70           # uniform would be 0.375
    assert sum(1 for b in draws if any(t[0][2] == 2 for t in b)) > 0.8 * len(draws)


def test_sample_returns_distinct_trajectories_within_bounds():
    buf = tc.MacroReplayBuffer(max_steps=100000, seed=3)
    for i in range(8):
        buf.add(_traj(3))
    got = buf.sample(5)
    assert len(got) == 5 and all(len(t) == 3 for t in got)
    # asking for more than the buffer holds clamps instead of crashing
    assert len(buf.sample(99)) == 8
    assert buf.sample(0) == []


def test_describe_reports_the_rare_event_share():
    buf = tc.MacroReplayBuffer(max_steps=100000)
    assert buf.describe() == "empty"
    for _ in range(9):
        buf.add(_traj(5))
    buf.add(_traj(5), reached_act4=True, heart_win=True)
    d = buf.describe()
    assert "10 trajs / 50 steps" in d and "act4 10%" in d and "heart 10%" in d


def test_replay_flag_defaults_to_off_and_requires_the_is_ratio():
    cfg_src = open(
        os.path.join(os.path.dirname(tc.__file__), "config.py"),
        encoding="utf-8",
    ).read()
    src = open(tc.__file__, encoding="utf-8").read()
    assert 'parser.add_argument("--macro-replay", type=int, default=0,' in cfg_src
    # enabling without the ratio must warn and stay off, never silently bias
    assert "--macro-replay requires --macro-is-ratio" in src
    assert "replay stays OFF" in src
