"""The floor50 objective arm: terminal only, final_floor / 50, nothing else.

Approved plan stage E3. The shipped objective is a telescope (floor deltas + hp
term + heart bounty on every step); an external project trains the same macro head
with reward = floor / 50 paid once at the end. If the sparse shape trains just as
well, our dense shaping is decoration; if it trains worse, the shaping is load
bearing and credit assignment is the wrong diagnosis.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from slay_next.training.train_coevolution import (  # noqa: E402
    MACRO_REWARD_MODES,
    macro_reward_terms,
    macro_step_rewards,
)


def _records(n=6):
    return [(None, [], 0, 1 + i, 70 - i, 80, False) for i in range(n)]


def test_modes_are_declared():
    assert MACRO_REWARD_MODES == ("telescope", "floor50")


def test_floor50_pays_once_on_the_last_step():
    recs = _records(6)
    terms = macro_reward_terms(recs, final_floor=42, final_hp=61, max_hp=80,
                               is_heart=False, reward_mode="floor50")
    assert terms["floor"][:-1] == [0.0] * 5
    assert terms["floor"][-1] == pytest.approx(42 / 50.0)
    assert terms["hp"] == [0.0] * 6
    assert terms["win"] == [0.0] * 6

def test_floor50_ignores_hp_mode_and_heart():
    recs = _records(4)
    a = macro_reward_terms(recs, 55, 20, 80, True, hp_mode="level", reward_mode="floor50")
    b = macro_reward_terms(recs, 55, 20, 80, True, hp_mode="delta", reward_mode="floor50")
    assert a == b
    assert sum(a["hp"]) == 0.0 and sum(a["win"]) == 0.0
    assert a["floor"][-1] == pytest.approx(55 / 50.0)


def test_floor50_total_is_the_final_floor_over_50():
    recs = _records(9)
    rewards = macro_step_rewards(recs, 48, 30, 80, False, hp_mode="none",
                                 reward_mode="floor50")
    assert sum(rewards) == pytest.approx(48 / 50.0)
    assert sum(rewards[:-1]) == 0.0


def test_telescope_is_still_the_default():
    recs = _records(6)
    default = macro_reward_terms(recs, 7, 64, 80, False)
    explicit = macro_reward_terms(recs, 7, 64, 80, False, reward_mode="telescope")
    assert default == explicit
    assert sum(default["floor"]) == pytest.approx(6 / 55.0)


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="reward_mode"):
        macro_reward_terms(_records(3), 5, 60, 80, False, reward_mode="floor60")


def test_empty_episode_does_not_crash():
    terms = macro_reward_terms([], 0, 80, 80, False, reward_mode="floor50")
    assert terms == {"floor": [], "hp": [], "win": []}


def test_cli_exposes_the_arm():
    cfg_src = open(os.path.join(ROOT, "slay_next", "training", "config.py"),
                   encoding="utf-8").read()
    mf_src = open(os.path.join(ROOT, "slay_next", "training", "macro_features.py"),
                  encoding="utf-8").read()
    assert "--macro-reward" in cfg_src
    assert "reward_mode" in mf_src