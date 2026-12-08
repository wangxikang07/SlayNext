"""Potions for the full-run environment.

Values and effects are ported from the decompiled game source
(decompiled/com/megacrit/cardcrawl/potions/*.java). A potion has:
  - id       : registry key (matches potion_pool in full_run.py)
  - name     : display name
  - potency  : magnitude (ascension-scaled in the real game; we keep base)
  - target_required : True if the player must pick an enemy
  - use(game) : apply the effect to a battle GameContext
"""

from __future__ import annotations

from typing import List, Optional


class AbstractPotion:
    id: str = ""
    name: str = ""
    target_required: bool = False

    def __init__(self, potency: Optional[int] = None):
        # potency stored; get_potency() computes the real value
        self._potency_override = potency

    def potency(self) -> int:
        if self._potency_override is not None:
            return self._potency_override
        return self.get_potency()

    def get_potency(self) -> int:
        return 0

    def can_use(self, game) -> bool:
        return True

    def use(self, game, target=None) -> None:
        """Apply the potion's effect to the game state."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{self.id} potency={self.potency()}>"


# ---------------------------------------------------------------------------
# Offensive potions
# ---------------------------------------------------------------------------

class FirePotion(AbstractPotion):
    id = "FirePotion"
    name = "Fire Potion"
    target_required = True

    def get_potency(self) -> int:
        return 20

    def use(self, game, target=None):
        if target is None:
            target = game.alive_monsters()[0] if game.alive_monsters() else None
        if target is not None:
            from .game import deal_damage
            deal_damage(game.player, target, self.potency())


class ExplosivePotion(AbstractPotion):
    id = "ExplosivePotion"
    name = "Explosive Potion"
    target_required = False

    def get_potency(self) -> int:
        return 10

    def use(self, game, target=None):
        from .game import deal_damage_to_all
        deal_damage_to_all(game.player, self.potency())


class PoisonPotion(AbstractPotion):
    id = "PoisonPotion"
    name = "Poison Potion"
    target_required = True

    def get_potency(self) -> int:
        return 6

    def use(self, game, target=None):
        if target is None:
            target = game.alive_monsters()[0] if game.alive_monsters() else None
        if target is not None:
            from .game import apply_power_to
            apply_power_to(target, game.player, "Poison", self.potency())


class FearPotion(AbstractPotion):
    id = "FearPotion"
    name = "Fear Potion"
    target_required = True

    def get_potency(self) -> int:
        return 3

    def use(self, game, target=None):
        if target is None:
            target = game.alive_monsters()[0] if game.alive_monsters() else None
        if target is not None:
            from .game import apply_power_to
            apply_power_to(target, game.player, "Vulnerable", self.potency())


class WeakenPotion(AbstractPotion):
    id = "WeakenPotion"
    name = "Weaken Potion"
    target_required = True

    def get_potency(self) -> int:
        return 3

    def use(self, game, target=None):
        if target is None:
            target = game.alive_monsters()[0] if game.alive_monsters() else None
        if target is not None:
            from .game import apply_power_to
            apply_power_to(target, game.player, "Weakened", self.potency())


# ---------------------------------------------------------------------------
# Defensive / utility potions
# ---------------------------------------------------------------------------

class BlockPotion(AbstractPotion):
    id = "BlockPotion"
    name = "Block Potion"
    target_required = False

    def get_potency(self) -> int:
        return 12

    def use(self, game, target=None):
        from .game import gain_block
        gain_block(game.player, self.potency())


class StrengthPotion(AbstractPotion):
    id = "StrengthPotion"
    name = "Strength Potion"
    target_required = False

    def get_potency(self) -> int:
        return 2

    def use(self, game, target=None):
        from .game import apply_power_to
        apply_power_to(game.player, game.player, "Strength", self.potency())


class DexterityPotion(AbstractPotion):
    id = "DexterityPotion"
    name = "Dexterity Potion"
    target_required = False

    def get_potency(self) -> int:
        return 2

    def use(self, game, target=None):
        from .game import apply_power_to
        apply_power_to(game.player, game.player, "Dexterity", self.potency())


class SwiftPotion(AbstractPotion):
    id = "SwiftPotion"
    name = "Swift Potion"
    target_required = False

    def get_potency(self) -> int:
        return 3

    def use(self, game, target=None):
        from .game import draw_cards
        draw_cards(game.player, self.potency())


class EnergyPotion(AbstractPotion):
    id = "EnergyPotion"
    name = "Energy Potion"
    target_required = False

    def get_potency(self) -> int:
        return 2

    def use(self, game, target=None):
        from .game import gain_energy
        gain_energy(game.player, self.potency())


class BloodPotion(AbstractPotion):
    id = "BloodPotion"
    name = "Blood Potion"
    target_required = False

    def get_potency(self) -> int:
        return 20

    def use(self, game, target=None):
        # heal potency% of max hp
        p = game.player
        heal = int(p.max_hp * self.potency() / 100.0)
        p.heal(heal)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

POTION_REGISTRY = {
    cls.id: cls for cls in [
        FirePotion, ExplosivePotion, PoisonPotion, FearPotion, WeakenPotion,
        BlockPotion, StrengthPotion, DexterityPotion, SwiftPotion, EnergyPotion,
        BloodPotion,
    ]
}


def create_potion(pid: str, potency: Optional[int] = None) -> AbstractPotion:
    """Create a potion instance by registry id."""
    cls = POTION_REGISTRY.get(pid)
    if cls is None:
        raise KeyError(f"Unknown potion: {pid}")
    return cls(potency)


def all_potion_ids() -> List[str]:
    return list(POTION_REGISTRY.keys())
