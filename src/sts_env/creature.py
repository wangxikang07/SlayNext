"""Creature base class — damage, block, HP, powers. Mirrors AbstractCreature.

Key mechanics (from decompiled source):
- Block absorbs damage BEFORE HP loss; overflow is not converted to healing.
- HP_LOSS type bypasses block entirely.
- Intangible: any damage >1 becomes 1 (after block deduction is skipped).
- add_block: relics/powers can modify, floor, clamp to 999.
"""
from __future__ import annotations

from math import floor
from typing import TYPE_CHECKING, List

from .damage_info import DamageInfo, DamageType

if TYPE_CHECKING:
    from .power import Power

BLOCK_MAX = 999


class Creature:
    def __init__(self, max_hp: int, is_player: bool = False):
        self.max_hp = max_hp
        self.current_hp = max_hp
        self.is_player = is_player
        self.current_block = 0
        self.powers: List["Power"] = []
        self.stance = None  # player stance (Wrath etc.) — None for now
        self.is_dying = False
        self.is_dead = False
        self.half_dead = False  # only multi-stage bosses use this
        self.is_escaping = False
        self.damage_received_this_turn = 0
        self.last_damage_taken = 0

    # ---- powers ----
    def get_power(self, power_id: str) -> "Power | None":
        for p in self.powers:
            if p.ID == power_id:
                return p
        return None

    def has_power(self, power_id: str) -> bool:
        return self.get_power(power_id) is not None

    def add_power(self, power: "Power") -> None:
        """Add a power, stacking with an existing one of the same ID."""
        existing = self.get_power(power.ID)
        if existing is not None:
            existing.stack(power.amount)
        else:
            self.powers.append(power)
        # remove zero-amount powers
        self.powers = [p for p in self.powers if p.amount != 0 or not p.can_go_negative]

    # ---- block ----
    def add_block(self, amount: int) -> None:
        tmp = float(amount)
        if self.is_player:
            for r in getattr(self, "relics", []):
                tmp = r.on_player_gained_block(tmp)
            for p in self.powers:
                tmp = p.on_gained_block(tmp)
        self.current_block += floor(tmp)
        if self.current_block > BLOCK_MAX:
            self.current_block = BLOCK_MAX
        if self.current_block < 0:
            self.current_block = 0

    def lose_block(self, amount: int) -> None:
        self.current_block -= amount
        if self.current_block < 0:
            self.current_block = 0

    def decrement_block(self, info: DamageInfo, damage_amount: int) -> int:
        """Return overflow damage after block absorption. Bypasses on HP_LOSS."""
        if info.type == DamageType.HP_LOSS or self.current_block <= 0:
            return damage_amount
        if damage_amount > self.current_block:
            overflow = damage_amount - self.current_block
            self.current_block = 0
            return overflow
        if damage_amount == self.current_block:
            self.current_block = 0
            return 0
        self.lose_block(damage_amount)
        return 0

    # ---- damage ----
    def damage(self, info: DamageInfo) -> None:
        dmg = info.output
        if dmg < 0:
            dmg = 0
        if self.has_power("Intangible") and dmg > 1:
            dmg = 1
        dmg = self.decrement_block(info, dmg)

        # onAttacked hooks
        dmg = self.on_attacked(info, dmg)
        # relic on-attacked hooks (Centennial Puzzle etc.)
        if self.is_player:
            for r in getattr(self, "relics", []):
                dmg = r.on_attacked(info.owner, dmg)

        self.last_damage_taken = min(dmg, self.current_hp)
        if dmg > 0:
            self.current_hp -= dmg
            if self.current_hp < 0:
                self.current_hp = 0
            self.damage_received_this_turn += dmg
            # powers triggered on HP loss (Rupture)
            for p in list(self.powers):
                p.on_hp_lost(info, dmg)
            # cards triggered on HP loss (Blood for Blood)
            if self.is_player:
                for c in list(getattr(self, "hand", [])):
                    if hasattr(c, "on_hp_lost"):
                        c.on_hp_lost(info, dmg)
                for c in list(getattr(self, "draw_pile", [])) + list(getattr(self, "discard_pile", [])):
                    if hasattr(c, "on_hp_lost"):
                        c.on_hp_lost(info, dmg)
            if self.current_hp < 1 and not self.is_dying and not self.is_dead:
                self.die()

    def on_attacked(self, info: DamageInfo, dmg: int) -> int:
        """Hook for powers like Thorns, Plated Armor."""
        for p in list(self.powers):
            dmg = p.on_attacked(info, dmg)
        return dmg

    def die(self) -> None:
        if not self.is_dead:
            self.is_dying = True
            if self.current_hp < 0:
                self.current_hp = 0
            for p in list(self.powers):
                p.on_death()
            self.is_dead = True

    def heal(self, amount: int) -> None:
        if self.is_player:
            for r in getattr(self, "relics", []):
                amount = r.on_player_heal(amount)
        self.current_hp += amount
        if self.current_hp > self.max_hp:
            self.current_hp = self.max_hp

    def is_dead_or_escaped(self) -> bool:
        return self.is_dead or self.is_dying or self.half_dead or self.is_escaping
