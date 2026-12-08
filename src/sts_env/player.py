"""Player character — hand, draw pile, discard pile, energy, turn flow."""
from __future__ import annotations

import random
from typing import List, Optional

from .card import AbstractCard
from .creature import Creature

HAND_MAX = 10


class Player(Creature):
    def __init__(self, max_hp: int = 80):
        super().__init__(max_hp, is_player=True)
        self.hand: List[AbstractCard] = []
        self.draw_pile: List[AbstractCard] = []
        self.discard_pile: List[AbstractCard] = []
        self.exhaust_pile: List[AbstractCard] = []
        self.limbo: List[AbstractCard] = []
        self.energy = 3
        self.energy_master = 3
        self.relics = []
        self.game_hand_size = 5
        self.cards_played_this_turn = 0
        self.turn = 0
        self.retained: List[AbstractCard] = []
        self.game = None
        # full-run state
        self.gold = 0
        self.master_deck: List[AbstractCard] = []
        self.potions = [None, None, None]
        self.potion_slots = 3

    # ---- deck management ----
    def init_deck(self, cards: List[str | AbstractCard]) -> None:
        from .cards.ironclad import create_card
        self.draw_pile = []
        for c in cards:
            if isinstance(c, str):
                self.draw_pile.append(create_card(c))
            elif hasattr(c, "make_stat_equivalent_copy"):
                self.draw_pile.append(c.make_stat_equivalent_copy())
            else:
                self.draw_pile.append(c)
        self.shuffle_draw_pile()
        self.hand = []
        self.discard_pile = []
        self.exhaust_pile = []

    def shuffle_draw_pile(self) -> None:
        random.shuffle(self.draw_pile)

    def get_top_card(self) -> AbstractCard:
        # top of draw pile = END of list
        return self.draw_pile[-1]

    def draw(self, num_cards: int) -> int:
        """Draw up to num_cards. Returns how many were actually drawn.

        Mirrors DrawCardAction: if the hand is already full (10 cards),
        drawing stops (the remaining cards stay in the draw pile).
        """
        if self.has_power("NoDraw"):
            return 0
        drawn = 0
        for _ in range(num_cards):
            if len(self.hand) >= HAND_MAX:
                # hand is full; extra draws are skipped (cards stay in deck)
                break
            if not self.draw_pile:
                # shuffle discard pile into draw pile
                if not self.discard_pile:
                    break
                self.draw_pile = self.discard_pile
                self.discard_pile = []
                self.shuffle_draw_pile()
            card = self.get_top_card()
            card.trigger_when_drawn()
            self.hand.append(card)
            self.draw_pile.pop()
            for p in self.powers:
                p.on_card_draw(card)
            drawn += 1
        return drawn

    def add_to_hand(self, card: AbstractCard) -> None:
        """Add a card to hand, respecting HAND_MAX (overflow -> discard pile).

        Mirrors MakeTempCardInHandAction: cards beyond the 10-card hand limit
        are placed into the discard pile instead.
        """
        if len(self.hand) < HAND_MAX:
            self.hand.append(card)
        else:
            self.discard_pile.append(card)

    def discard_hand_at_end_of_turn(self) -> None:
        """Default: discard all hand cards unless retained."""
        retain = []
        rest = []
        for c in self.hand:
            if c.is_retain or c.self_retain or c.retain:
                retain.append(c)
            else:
                rest.append(c)
        self.discard_pile.extend(rest)
        self.retained = retain
        self.hand = retain  # retained cards stay in hand for next turn

    def lose_block_turn_start(self) -> None:
        """Clear block at start of turn (unless Barricade/Blur; Calipers leaves 15)."""
        if self.has_power("Barricade") or self.has_power("Blur"):
            return
        if self.has_relic("Calipers"):
            self.lose_block(max(0, self.current_block - 15))
        else:
            self.lose_block(999)
    def has_relic(self, relic_id: str) -> bool:
        return any(r.relic_id == relic_id for r in self.relics)

    def apply_start_of_turn(self) -> None:
        self.lose_block_turn_start()
        self.energy = self.energy_master
        for p in self.powers:
            p.at_start_of_turn()
        self.draw(self.game_hand_size)
        for p in self.powers:
            p.at_start_of_turn_post_draw()

    def apply_end_of_turn(self) -> None:
        for p in list(self.powers):
            p.at_end_of_turn(True)
        for p in list(self.powers):
            p.at_end_of_turn_pre_end_turn_cards(True)
        # burn status cards deal damage at end of turn
        for c in list(self.hand):
            if hasattr(c, "trigger_on_end_of_turn"):
                c.trigger_on_end_of_turn(self)
        self.discard_hand_at_end_of_turn()
