"""Damage info and damage calculation, mirroring the decompiled DamageInfo.java.

Damage pipeline (from decompiled source):
    baseDamage
      -> relics.atDamageModify
      -> owner powers.atDamageGive (Strength +amount / Weak *0.75)
      -> owner stance.atDamageGive
      -> target powers.atDamageReceive (Vulnerable *1.5)
      -> owner powers.atDamageFinalGive
      -> target powers.atDamageFinalReceive
      -> max(0, floor(tmp))
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import floor
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .creature import Creature


class DamageType(Enum):
    NORMAL = 0
    THORNS = 1
    HP_LOSS = 2


@dataclass
class DamageInfo:
    owner: "Creature | None"
    base: int
    type: DamageType = DamageType.NORMAL
    output: int = field(init=False)

    def __post_init__(self):
        self.output = self.base

    def apply_powers(self, owner: "Creature", target: "Creature") -> None:
        """Compute final output from base, owner powers, target powers, stance."""
        tmp = float(self.base)
        for p in owner.powers:
            tmp = p.at_damage_give(tmp, self.type)
        if owner.stance is not None:
            tmp = owner.stance.at_damage_give(tmp, self.type)
        for p in target.powers:
            tmp = p.at_damage_receive(tmp, self.type)
        if target.stance is not None and not target.is_player:
            tmp = target.stance.at_damage_receive(tmp, self.type)
        for p in owner.powers:
            tmp = p.at_damage_final_give(tmp, self.type)
        for p in target.powers:
            tmp = p.at_damage_final_receive(tmp, self.type)
        self.output = max(0, floor(tmp))

    def apply_enemy_powers_only(self, target: "Creature") -> None:
        """Damage as displayed on an enemy intent (owner side is the monster)."""
        self.output = self.base
        tmp = float(self.output)
        for p in target.powers:
            tmp = p.at_damage_receive(self.output, self.type)
        for p in target.powers:
            tmp = p.at_damage_final_receive(self.output, self.type)
        tmp = max(0.0, tmp)
        self.output = floor(tmp)
