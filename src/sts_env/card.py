"""AbstractCard — card fields and effects. Mirrors decompiled AbstractCard.java.

Cards store base_* values; damage/block/magic_number are recomputed from
base each time via apply_powers / apply_powers_to_block before use.
"""
from __future__ import annotations

from enum import Enum
from math import floor
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    from .creature import Creature
    from .damage_info import DamageType


class CardType(Enum):
    ATTACK = 0
    SKILL = 1
    POWER = 2
    STATUS = 3
    CURSE = 4


class CardTarget(Enum):
    ENEMY = 0
    ALL_ENEMY = 1
    SELF = 2
    NONE = 3
    SELF_AND_ENEMY = 4
    ALL = 5


class CardRarity(Enum):
    BASIC = 0
    SPECIAL = 1
    COMMON = 2
    UNCOMMON = 3
    RARE = 4
    CURSE = 5


class CardColor(Enum):
    RED = 0
    GREEN = 1
    BLUE = 2
    PURPLE = 3
    COLORLESS = 4
    CURSE = 5


class AbstractCard:
    card_id = ""
    name = ""
    type: CardType = CardType.SKILL
    target: CardTarget = CardTarget.NONE
    rarity: CardRarity = CardRarity.COMMON
    color: CardColor = CardColor.RED
    cost = 0
    cost_for_turn = 0
    exhaust = False
    is_ethereal = False
    is_retain = False
    is_innate = False
    tags: List[str] = []

    def __init__(self):
        self.base_damage = -1
        self.base_block = -1
        self.base_magic_number = -1
        self.damage = -1
        self.block = -1
        self.magic_number = -1
        self.upgraded = False
        self.times_upgraded = 0
        self.is_multi_damage = False
        self.multi_damage: List[int] = []
        self.cost_for_turn = self.cost
        self.free_to_play_once = False
        self.is_in_autoplay = False
        self.energy_on_use = -1
        self.exhaust_on_use_once = False
        self.retain = False
        self.self_retain = False
        self.is_innate = False

    # ---- upgrade helpers ----
    def upgrade_name(self):
        self.times_upgraded += 1
        self.upgraded = True
        self.name = self.name + "+"

    def upgrade_damage(self, amount):
        self.base_damage += amount
        self.upgraded_damage = True

    def upgrade_block(self, amount):
        self.base_block += amount
        self.upgraded_block = True

    def upgrade_magic_number(self, amount):
        self.base_magic_number += amount
        self.magic_number = self.base_magic_number
        self.upgraded_magic_number = True

    def upgrade_base_cost(self, new_cost):
        self.cost = new_cost
        self.cost_for_turn = new_cost

    def upgrade(self):
        """Override per card."""

    # ---- stat computation ----
    def apply_powers_to_block(self, player: "Creature") -> None:
        tmp = float(self.base_block)
        for p in player.powers:
            tmp = p.modify_block(tmp)
        for p in player.powers:
            tmp = p.modify_block_last(tmp)
        tmp = max(0.0, tmp)
        self.block = floor(tmp)
        self.is_block_modified = self.block != self.base_block

    def apply_powers(self, player: "Creature", enemies: List["Creature"]) -> None:
        """Compute damage/block values from base + powers. For UI/display and use."""
        if self.base_damage >= 0:
            self.damage = self._calc_damage(player)
            self.is_damage_modified = self.damage != self.base_damage
        if self.base_block >= 0:
            self.apply_powers_to_block(player)

    def calculate_card_damage(self, player: "Creature", target: "Creature") -> int:
        """Damage against a specific target (includes target Vulnerable)."""
        return self._calc_damage(player, target)

    def _calc_damage(self, player: "Creature", target: "Creature | None" = None) -> int:
        tmp = float(self.base_damage)
        for p in player.powers:
            tmp = p.at_damage_give(tmp, self.damage_type_for_turn())
        if player.stance is not None:
            tmp = player.stance.at_damage_give(tmp, self.damage_type_for_turn())
        if target is not None:
            for p in target.powers:
                tmp = p.at_damage_receive(tmp, self.damage_type_for_turn())
            for p in player.powers:
                tmp = p.at_damage_final_give(tmp, self.damage_type_for_turn())
            for p in target.powers:
                tmp = p.at_damage_final_receive(tmp, self.damage_type_for_turn())
        else:
            for p in player.powers:
                tmp = p.at_damage_final_give(tmp, self.damage_type_for_turn())
        tmp = max(0.0, tmp)
        return floor(tmp)

    def damage_type_for_turn(self) -> "DamageType":
        from .damage_info import DamageType
        return DamageType.NORMAL

    def reset_attributes(self) -> None:
        self.damage = self.base_damage
        self.block = self.base_block
        self.magic_number = self.base_magic_number
        self.is_damage_modified = False
        self.is_block_modified = False
        self.is_magic_number_modified = False

    # ---- playability ----
    def has_enough_energy(self, player) -> bool:
        return player.energy >= self.cost_for_turn or self.free_to_play_once

    def can_play(self, player, target=None) -> bool:
        if self.cost_for_turn < -1 and self.type == CardType.STATUS:
            return False  # Medical Kit would allow
        if self.cost_for_turn < -1 and self.type == CardType.CURSE:
            return False  # Blue Candle would allow
        return self.has_enough_energy(player)

    def make_stat_equivalent_copy(self) -> "AbstractCard":
        card = self.make_copy()
        for _ in range(self.times_upgraded):
            card.upgrade()
        card.name = self.name
        card.target = self.target
        card.base_damage = self.base_damage
        card.base_block = self.base_block
        card.base_magic_number = self.base_magic_number
        card.cost = self.cost
        card.cost_for_turn = self.cost_for_turn
        return card

    def make_copy(self) -> "AbstractCard":
        from .cards.ironclad import create_card
        try:
            return create_card(self.card_id)
        except Exception:
            import copy
            return copy.deepcopy(self)

    # ---- effects ----
    def use(self, player, target) -> None:
        """Override per card. Effects are applied directly to the game state."""
        raise NotImplementedError

    def trigger_on_end_of_player_turn(self) -> None:
        """Ethereal cards exhaust at end of turn."""
        if self.is_ethereal:
            from .game import GameContext
            # handled by the discard/exhaust step in game.py

    def on_play_card(self) -> None:
        pass

    def trigger_when_drawn(self) -> None:
        """Hook called when the card is drawn into hand."""

    def can_play_extra(self, player) -> bool:
        """Extra playability checks (e.g. Clash requires all-ATTACK hand)."""
        return True

    def on_exhaust(self, player) -> None:
        """Hook called when the card is exhausted (e.g. Sentinel energy)."""

    def on_hp_lost(self, info, amount) -> None:
        """Hook called when the player loses HP (e.g. Blood for Blood cost)."""
