"""Power base class. Mirrors AbstractPower hooks relevant to combat."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .creature import Creature
    from .damage_info import DamageInfo, DamageType


class Power:
    ID = ""

    def __init__(self, owner: "Creature", amount: int):
        self.owner = owner
        self.amount = amount
        self.can_go_negative = False
        self.is_turn_based = False
        self.skip_first = False
        self.type = "BUFF"

    def stack(self, amount: int) -> None:
        self.amount += amount
        if self.amount > 999:
            self.amount = 999
        if self.amount < -999:
            self.amount = -999
        if self.amount == 0 and self.can_go_negative:
            self.owner.powers.remove(self)

    def at_damage_give(self, dmg: float, dtype: "DamageType") -> float:
        return dmg

    def at_damage_receive(self, dmg: float, dtype: "DamageType") -> float:
        return dmg

    def at_damage_final_give(self, dmg: float, dtype: "DamageType") -> float:
        return dmg

    def at_damage_final_receive(self, dmg: float, dtype: "DamageType") -> float:
        return dmg

    def modify_block(self, block: float) -> float:
        return block

    def modify_block_last(self, block: float) -> float:
        return block

    def on_gained_block(self, block: float) -> float:
        return block

    def at_start_of_turn(self) -> None:
        pass

    def at_start_of_turn_post_draw(self) -> None:
        pass

    def at_end_of_turn(self, is_player: bool) -> None:
        pass

    def at_end_of_turn_pre_end_turn_cards(self, is_player: bool) -> None:
        pass

    def at_end_of_round(self) -> None:
        """Called once per full round (all creatures acted). For decrements."""
        if self.is_turn_based and not self.skip_first:
            self.amount -= 1
            if self.amount <= 0:
                self.owner.powers.remove(self)

    def on_attacked(self, info: "DamageInfo", dmg: int) -> int:
        return dmg

    def on_use_card(self, card, monster) -> None:
        pass

    def on_card_draw(self, card) -> None:
        pass

    def on_hp_lost(self, info: "DamageInfo", amount: int) -> None:
        pass

    def on_death(self) -> None:
        pass

    def reduce_power(self, amount: int) -> None:
        self.amount -= amount
        if self.amount == 0 and self.can_go_negative:
            self.owner.powers.remove(self)
