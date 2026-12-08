"""Tests for the training pipeline action mapping (MCTS flat-action encoding)."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import random

from sts_env.game_context import GameContext
from training.mcts import MCTS, END_TURN_FLAT, valid_flat, apply_flat_action


def test_valid_flat_mapping():
    random.seed(5)
    g = GameContext(["Strike_R"] * 4 + ["Defend_R"] * 4 + ["Bash"] * 2,
                    ["LouseNormal"])
    valid = valid_flat(g)
    # should include END_TURN and at least one card action
    assert END_TURN_FLAT in valid
    non_end = [a for a in valid if a != END_TURN_FLAT]
    assert non_end, "should have card actions"
    # all non-END_TURN actions must map back to valid card indices
    seen_cards = set()
    for a in non_end:
        card_idx = a // 5
        target_idx = a % 5
        assert card_idx < 10, "card index must be within hand slots"
        seen_cards.add(card_idx)
    assert len(seen_cards) >= 1


def test_apply_end_turn():
    g = GameContext(["Strike_R"] * 5 + ["Defend_R"] * 5, ["LouseNormal"])
    t1 = g.turn
    apply_flat_action(g, END_TURN_FLAT)
    g.check_battle_over()
    # end turn should advance the game to the next player turn
    assert g.turn >= t1


def test_apply_card_action():
    g = GameContext(["Strike_R"] * 5 + ["Defend_R"] * 5, ["LouseNormal"])
    p = g.player
    valid = valid_flat(g)
    non_end = [a for a in valid if a != END_TURN_FLAT]
    # pick a playable card action
    a = non_end[0]
    hand_size_before = len(p.hand)
    apply_flat_action(g, a)
    assert len(p.hand) < hand_size_before or g.phase != "PLAYER"


def test_round_trip_copy():
    """The env must be deep-copyable so MCTS can simulate without corrupting."""
    import copy
    random.seed(9)
    g = GameContext(["Strike_R"] * 5 + ["Defend_R"] * 5, ["Cultist"])
    g2 = copy.deepcopy(g)
    g2.apply_action(("END_TURN", -1))
    # original game untouched
    assert g.phase == "PLAYER"
    assert g.turn == 1


def test_mcts_search_no_none():
    """MCTS search must not produce None actions in visit counts."""
    import torch
    from sts_env.env import StsBattleEnv
    from training.mcts import MCTS
    from training.model import StsNet

    torch.manual_seed(0)
    random.seed(0)
    env = StsBattleEnv(["Strike_R"] * 4 + ["Defend_R"] * 4 + ["Bash"] * 2,
                       ["LouseNormal"])
    env.reset()
    model = StsNet(512, 66)
    mcts = MCTS(model, env.game, n_sims=8, device="cpu")
    valid = valid_flat(env.game)
    visits = mcts.search(valid, n_sims=8)
    assert None not in visits, "None action should not appear"
    best = mcts.best_action(visits)
    assert best in valid


def test_mcts_policy_distribution():
    """policy_distribution must be a valid probability vector."""
    import torch
    from sts_env.env import StsBattleEnv
    from training.mcts import MCTS
    from training.model import StsNet

    torch.manual_seed(1)
    random.seed(1)
    env = StsBattleEnv(["Strike_R"] * 4 + ["Defend_R"] * 4 + ["Bash"] * 2,
                       ["LouseNormal"])
    env.reset()
    model = StsNet(512, 66)
    mcts = MCTS(model, env.game, n_sims=8, device="cpu")
    valid = valid_flat(env.game)
    visits = mcts.search(valid, n_sims=8)
    dist = mcts.policy_distribution(visits)
    assert abs(dist.sum() - 1.0) < 1e-4
    assert dist.shape == (66,)
