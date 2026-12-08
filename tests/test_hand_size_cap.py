"""Regression tests for the hand-size cap and MCTS action-space overflow.

Root cause of a crash at iter 65 of full-run training: Player.draw() did not
cap the hand at 10 cards, so drawing beyond 10 overflowed the MCTS flat action
encoding (card_idx * MAX_ENEMIES + target), which collided with END_TURN and
potion slots and decoded a card action as potion slot 3 -> IndexError.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sts_env.player import Player, HAND_MAX
from sts_env.cards.ironclad import create_card


def test_draw_caps_hand_at_10():
    p = Player()
    # 20-card deck; drawing 20 should only fill hand to 10
    p.draw_pile = [create_card("Strike_R") for _ in range(20)]
    drawn = p.draw(20)
    assert len(p.hand) == HAND_MAX
    assert drawn == HAND_MAX
    # remaining cards stay in the draw pile
    assert len(p.draw_pile) == 20 - HAND_MAX


def test_add_to_hand_overflow_goes_to_discard():
    p = Player()
    p.hand = [create_card("Strike_R") for _ in range(HAND_MAX)]
    overflow_card = create_card("Defend_R")
    p.add_to_hand(overflow_card)
    assert len(p.hand) == HAND_MAX  # unchanged
    assert len(p.discard_pile) == 1  # overflow -> discard


def test_mcts_flat_action_never_overflows_with_full_hand():
    """With a full 10-card hand, card actions stay below END_TURN(50)."""
    from training.mcts import END_TURN_FLAT, POTION_BASE, MAX_ENEMIES
    # worst case: card_idx = 9, target = 4 -> 9*5 + 4 = 49 < 50
    assert (HAND_MAX - 1) * MAX_ENEMIES + (MAX_ENEMIES - 1) == 49
    assert 49 < END_TURN_FLAT
    assert END_TURN_FLAT == 50
    assert POTION_BASE == 51
