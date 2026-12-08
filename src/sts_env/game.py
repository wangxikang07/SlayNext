"""Combat helpers used by card effects. These mutate the game state directly
(the game is deterministic-stepped; no async action queue needed).

Each helper takes the relevant creatures/context as arguments.
"""
from __future__ import annotations

import random
from typing import TYPE_CHECKING, List, Optional

from .damage_info import DamageInfo, DamageType

if TYPE_CHECKING:
    from .creature import Creature
    from .player import Player


def deal_damage(source: "Creature", target: "Creature", amount: int) -> None:
    """Card damage from source to target (NORMAL type)."""
    if target is None:
        return
    info = DamageInfo(source, amount, DamageType.NORMAL)
    info.apply_powers(source, target)
    target.damage(info)


def deal_damage_to_all(source: "Creature", amount: int) -> None:
    """AoE damage to all alive enemies (e.g. Cleave)."""
    game = get_game(source)
    for m in game.monsters:
        if not m.is_dead_or_escaped():
            deal_damage(source, m, amount)


def deal_damage_random(source: "Creature", amount: int) -> None:
    """Hit a random alive enemy (e.g. Sword Boomerang)."""
    game = get_game(source)
    alive = [m for m in game.monsters if not m.is_dead_or_escaped()]
    if alive:
        deal_damage(source, random.choice(alive), amount)


def monster_attack(monster: "Creature", amount: int) -> None:
    """Monster attacks the player with its own powers applied."""
    game = get_game(monster)
    player = game.player
    info = DamageInfo(monster, amount, DamageType.NORMAL)
    info.apply_powers(monster, player)
    player.damage(info)


def gain_block(target: "Creature", amount: int) -> None:
    target.add_block(amount)


def apply_power_to(target: "Creature", source: "Creature", power_id: str, amount: int) -> None:
    """Apply a power by registry ID."""
    from .powers import (AngerPower, BarricadePower, BerserkPower, BrutalityPower,
                         BufferPower, CombustPower, CorruptionPower, CurlUpPower,
                         DarkEmbracePower, DemonFormPower, DexterityPower,
                         DoubleTapPower, EntanglePower, EvolvePower,
                         FeelNoPainPower, FireBreathingPower, FlameBarrierPower,
                         FrailPower, IntangiblePlayerPower, JuggernautPower,
                         LoseStrengthPower, MetallicizePower, NoDrawPower,
                         PlatedArmorPower, PoisonPower, RagePower, RegenPower,
                         RitualPower, RupturePower, SharpHidePower,
                         SporeCloudPower, StrengthPower, ThornsPower, VigorPower,
                         VulnerablePower, WeakPower)
    registry = {
        "Strength": StrengthPower,
        "Dexterity": DexterityPower,
        "Buffer": BufferPower,
        "Vulnerable": VulnerablePower,
        "Weakened": WeakPower,
        "Poison": PoisonPower,
        "Regeneration": RegenPower,
        "Thorns": ThornsPower,
        "Metallicize": MetallicizePower,
        "Ritual": RitualPower,
        "Demon Form": DemonFormPower,
        "Plated Armor": PlatedArmorPower,
        "Anger": AngerPower,
        "CurlUp": CurlUpPower,
        "Intangible": IntangiblePlayerPower,
        "Barricade": BarricadePower,
        "Corruption": CorruptionPower,
        "FeelNoPain": FeelNoPainPower,
        "DarkEmbrace": DarkEmbracePower,
        "NoDraw": NoDrawPower,
        "FlameBarrier": FlameBarrierPower,
        "Berserk": BerserkPower,
        "Entangled": EntanglePower,
        "Frail": FrailPower,
        "SporeCloud": SporeCloudPower,
        "SharpHide": SharpHidePower,
        "Vigor": VigorPower,
        "Double Tap": DoubleTapPower,
        "Evolve": EvolvePower,
        "Fire Breathing": FireBreathingPower,
        "Juggernaut": JuggernautPower,
        "Rage": RagePower,
        "Rupture": RupturePower,
        "Combust": CombustPower,
        "Flex": LoseStrengthPower,
        "Brutality": BrutalityPower,
    }
    cls = registry.get(power_id)
    if cls is None:
        raise KeyError(f"Unknown power: {power_id}")
    if target is None or getattr(target, "is_dead", False) and not target.is_player:
        return
    power = cls(target, amount)
    if power_id == "Poison" and hasattr(power, "source"):
        power.source = source
    target.add_power(power)


def lose_hp(target: "Creature", amount: int) -> None:
    """Lose HP directly, ignoring block (e.g. Offering self-damage)."""
    info = DamageInfo(None, amount, DamageType.HP_LOSS)
    info.output = amount
    target.damage(info)


def gain_energy(player: "Player", amount: int) -> None:
    player.energy += amount
    if player.energy > 999:
        player.energy = 999


def draw_cards(player: "Player", amount: int) -> None:
    player.draw(amount)


def add_to_discard(player: "Player", card) -> None:
    player.discard_pile.append(card)


def exhaust_card(player: "Player", card) -> None:
    """Exhaust a card from hand, triggering exhaust powers."""
    if card in player.hand:
        player.hand.remove(card)
    player.exhaust_pile.append(card)
    if hasattr(card, "on_exhaust"):
        card.on_exhaust(player)
    for p in player.powers:
        if hasattr(p, "on_card_exhausted"):
            p.on_card_exhausted()


def get_game(creature: "Creature"):
    return creature.game


def is_combat_over(game) -> bool:
    player = game.player
    return player.is_dead or all(m.is_dead_or_escaped() for m in game.monsters)
