"""Concrete powers with exact rules from the decompiled source."""
from __future__ import annotations

from typing import TYPE_CHECKING

from .damage_info import DamageInfo, DamageType
from .power import Power

if TYPE_CHECKING:
    from .creature import Creature
    from .card import AbstractCard


class StrengthPower(Power):
    ID = "Strength"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.can_go_negative = True
        self.type = "BUFF"

    def at_damage_give(self, dmg, dtype):
        if dtype == DamageType.NORMAL:
            return dmg + self.amount
        return dmg


class DexterityPower(Power):
    ID = "Dexterity"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.can_go_negative = True
        self.type = "BUFF"

    def modify_block(self, block):
        return max(0.0, block + self.amount)


class VulnerablePower(Power):
    ID = "Vulnerable"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.is_turn_based = True
        self.type = "DEBUFF"
        self.skip_first = False
        self.just_applied = False

    def at_damage_receive(self, dmg, dtype):
        if dtype == DamageType.NORMAL:
            return dmg * 1.5
        return dmg

    def at_end_of_round(self):
        # justApplied protection: newly applied vulnerable does not decrement
        # the first round.
        if self.just_applied:
            self.just_applied = False
            return
        self.amount -= 1
        if self.amount <= 0:
            self.owner.powers.remove(self)


class WeakPower(Power):
    ID = "Weakened"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.is_turn_based = True
        self.type = "DEBUFF"
        self.skip_first = False
        self.just_applied = False

    def at_damage_give(self, dmg, dtype):
        if dtype == DamageType.NORMAL:
            return dmg * 0.75
        return dmg

    def at_end_of_round(self):
        if self.just_applied:
            self.just_applied = False
            return
        self.amount -= 1
        if self.amount <= 0:
            self.owner.powers.remove(self)


class PoisonPower(Power):
    ID = "Poison"

    def __init__(self, owner, amount, source=None):
        super().__init__(owner, amount)
        self.is_turn_based = True
        self.type = "DEBUFF"
        self.source = source

    def at_start_of_turn(self):
        # Poison deals HP_LOSS at start of turn, then decrements by 1.
        dmg = self.amount
        info = DamageInfo(self.source, dmg, DamageType.HP_LOSS)
        info.output = dmg
        self.owner.damage(info)
        self.amount -= 1
        if self.amount <= 0:
            self.owner.powers.remove(self)


class RegenPower(Power):
    ID = "Regeneration"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.is_turn_based = True
        self.type = "BUFF"

    def at_end_of_turn(self, is_player):
        self.owner.heal(self.amount)
        if is_player:
            self.amount -= 1
            if self.amount <= 0:
                self.owner.powers.remove(self)


class ThornsPower(Power):
    ID = "Thorns"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_attacked(self, info, dmg):
        if info.type not in (DamageType.THORNS, DamageType.HP_LOSS):
            attacker = info.owner
            if attacker is not None and attacker is not self.owner and not getattr(attacker, "is_dying", False) and not getattr(attacker, "is_dead", False):
                thorns = DamageInfo(self.owner, self.amount, DamageType.THORNS)
                thorns.output = self.amount
                attacker.damage(thorns)
        return dmg


class MetallicizePower(Power):
    ID = "Metallicize"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def at_end_of_turn_pre_end_turn_cards(self, is_player):
        self.owner.add_block(self.amount)


class RitualPower(Power):
    ID = "Ritual"

    def __init__(self, owner, amount, on_player=False):
        super().__init__(owner, amount)
        self.on_player = on_player
        self.type = "BUFF"
        self.skip_first = True

    def at_end_of_turn(self, is_player):
        if is_player and self.on_player:
            from .powers_apply import apply_power
            apply_power(self.owner, self.owner, StrengthPower(self.owner, self.amount))

    def at_end_of_round(self):
        if not self.on_player:
            if not self.skip_first:
                from .powers_apply import apply_power
                apply_power(self.owner, self.owner, StrengthPower(self.owner, self.amount))
            else:
                self.skip_first = False


class DemonFormPower(Power):
    ID = "Demon Form"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def at_start_of_turn_post_draw(self):
        from .powers_apply import apply_power
        apply_power(self.owner, self.owner, StrengthPower(self.owner, self.amount))


class PlatedArmorPower(Power):
    ID = "Plated Armor"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def at_end_of_turn_pre_end_turn_cards(self, is_player):
        self.owner.add_block(self.amount)

    def on_attacked(self, info, dmg):
        if info.type not in (DamageType.HP_LOSS, DamageType.THORNS) and dmg > 0:
            self.amount -= 1
            if self.amount <= 0:
                self.owner.powers.remove(self)
        return dmg


class AngerPower(Power):
    """Gremlin Nob: gains strength when the player plays a SKILL card."""
    ID = "Anger"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_use_card(self, card, monster):
        from .card import CardType
        if card.type == CardType.SKILL:
            from .powers_apply import apply_power
            apply_power(self.owner, self.owner, StrengthPower(self.owner, self.amount))


class CurlUpPower(Power):
    """Louse: reduces damage by 1 stack on hit, then loses a stack."""
    ID = "CurlUp"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_attacked(self, info, dmg):
        if dmg > 0 and self.amount > 0:
            self.amount -= 1
            reduced = min(dmg, 1)
            if self.amount <= 0:
                self.owner.powers.remove(self)
            return dmg - reduced
        return dmg


class IntangiblePlayerPower(Power):
    ID = "Intangible"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.is_turn_based = True
        self.type = "BUFF"

    def at_end_of_turn(self, is_player):
        self.amount -= 1
        if self.amount <= 0:
            self.owner.powers.remove(self)


class BarricadePower(Power):
    ID = "Barricade"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"


class CorruptionPower(Power):
    ID = "Corruption"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"


class FeelNoPainPower(Power):
    ID = "FeelNoPain"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_card_exhausted(self):
        self.owner.add_block(self.amount)


class DarkEmbracePower(Power):
    ID = "DarkEmbrace"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_card_exhausted(self):
        from .player import Player
        if isinstance(self.owner, Player):
            self.owner.draw(self.amount)


class NoDrawPower(Power):
    ID = "NoDraw"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.is_turn_based = True
        self.type = "DEBUFF"

    def at_end_of_turn(self, is_player):
        self.amount -= 1
        if self.amount <= 0:
            self.owner.powers.remove(self)


class FlameBarrierPower(Power):
    ID = "FlameBarrier"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_attacked(self, info, dmg):
        from .damage_info import DamageType
        if info.type not in (DamageType.THORNS, DamageType.HP_LOSS):
            attacker = info.owner
            if attacker is not None and attacker is not self.owner and not getattr(attacker, "is_dying", False) and not getattr(attacker, "is_dead", False):
                from .damage_info import DamageInfo
                fb = DamageInfo(self.owner, self.amount, DamageType.THORNS)
                fb.output = self.amount
                attacker.damage(fb)
        return dmg


class BerserkPower(Power):
    ID = "Berserk"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def at_start_of_turn(self):
        from .player import Player
        if isinstance(self.owner, Player):
            self.owner.energy += self.amount


class EntanglePower(Power):
    """SlaverRed: player cannot play ATTACK cards this turn."""
    ID = "Entangled"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.is_turn_based = True
        self.type = "DEBUFF"


class FrailPower(Power):
    """Frail: block gain reduced by 25%."""
    ID = "Frail"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.is_turn_based = True
        self.type = "DEBUFF"
        self.just_applied = False

    def modify_block(self, block):
        return block * 0.75

    def at_end_of_round(self):
        if self.just_applied:
            self.just_applied = False
            return
        self.amount -= 1
        if self.amount <= 0:
            self.owner.powers.remove(self)


class SporeCloudPower(Power):
    """FungiBeast: on death, apply Vulnerable to the player."""
    ID = "SporeCloud"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_death(self):
        from .powers_apply import apply_power
        from .damage_info import DamageType
        if self.owner.game is not None and self.owner.game.player is not None:
            apply_power(self.owner.game.player, self.owner,
                        VulnerablePower(self.owner.game.player, self.amount))


class SharpHidePower(Power):
    """Guardian defensive mode: player takes Thorns damage for each Attack card."""
    ID = "SharpHide"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_use_card(self, card, monster):
        from .card import CardType
        if card.type == CardType.ATTACK:
            from .damage_info import DamageInfo, DamageType
            info = DamageInfo(self.owner, self.amount, DamageType.THORNS)
            info.output = self.amount
            self.owner.game.player.damage(info)


class VigorPower(Power):
    """Vigor: next attack deals +amount damage, then consumed."""
    ID = "Vigor"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def at_damage_give(self, dmg, dtype):
        from .damage_info import DamageType
        if dtype == DamageType.NORMAL:
            return dmg + self.amount
        return dmg

    def on_use_card(self, card, monster):
        from .card import CardType
        if card.type == CardType.ATTACK:
            self.owner.powers.remove(self)


class BufferPower(Power):
    """Buffer: prevent the next HP loss (damage) entirely, then expire."""
    ID = "Buffer"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_attacked(self, info, dmg):
        if dmg > 0:
            self.amount -= 1
            if self.amount <= 0:
                self.owner.powers.remove(self)
            return 0
        return dmg


class DoubleTapPower(Power):
    """Double Tap: the next ATTACK card this turn is played twice."""
    ID = "Double Tap"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_use_card(self, card, monster):
        from .card import CardType
        if card.type == CardType.ATTACK and self.amount > 0:
            self.amount -= 1
            # replay the attack's effect on the same target (free duplicate)
            card.use(self.owner, monster)
            if self.amount <= 0:
                self.owner.powers.remove(self)

    def at_end_of_turn(self, is_player):
        if is_player and self in self.owner.powers:
            self.owner.powers.remove(self)


class EvolvePower(Power):
    """Evolve: draw a card whenever a STATUS card is drawn."""
    ID = "Evolve"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_card_draw(self, card):
        from .card import CardType
        if getattr(self, "_firing", False):
            return
        if card.type == CardType.STATUS and not self.owner.has_power("NoDraw"):
            self._firing = True
            self.owner.draw(self.amount)
            self._firing = False


class FireBreathingPower(Power):
    """Fire Breathing: deal THORNS damage to all enemies when a STATUS or
    CURSE card is drawn."""
    ID = "Fire Breathing"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_card_draw(self, card):
        from .card import CardType
        if card.type not in (CardType.STATUS, CardType.CURSE):
            return
        game = self.owner.game
        if game is None:
            return
        for m in list(game.monsters):
            if not m.is_dead_or_escaped():
                info = DamageInfo(None, self.amount, DamageType.THORNS)
                info.output = self.amount
                m.damage(info)


class JuggernautPower(Power):
    """Juggernaut: whenever you gain block, deal damage to a random enemy."""
    ID = "Juggernaut"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_gained_block(self, block):
        if block > 0 and self.owner.game is not None:
            game = self.owner.game
            alive = [m for m in game.monsters if not m.is_dead_or_escaped()]
            if alive:
                import random
                m = random.choice(alive)
                info = DamageInfo(self.owner, self.amount, DamageType.THORNS)
                info.output = self.amount
                m.damage(info)
        return block


class RagePower(Power):
    """Rage: whenever you play an ATTACK this turn, gain block."""
    ID = "Rage"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_use_card(self, card, monster):
        from .card import CardType
        if card.type == CardType.ATTACK:
            self.owner.add_block(self.amount)

    def at_end_of_turn(self, is_player):
        if is_player and self in self.owner.powers:
            self.owner.powers.remove(self)


class RupturePower(Power):
    """Rupture: whenever you lose HP from a card, gain Strength."""
    ID = "Rupture"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def on_hp_lost(self, info, amount):
        if amount > 0 and info.owner is self.owner:
            from .powers_apply import apply_power
            apply_power(self.owner, self.owner, StrengthPower(self.owner, self.amount))


class CombustPower(Power):
    """Combust: lose 1 HP and deal damage to all enemies at end of turn."""
    ID = "Combust"

    def __init__(self, owner, hp_loss, damage_amount):
        super().__init__(owner, damage_amount)
        self.hp_loss = hp_loss
        self.type = "BUFF"

    def stack(self, amount):
        self.amount += amount
        self.hp_loss += 1

    def at_end_of_turn(self, is_player):
        if not is_player:
            return
        game = self.owner.game
        if game is None:
            return
        if not any(not m.is_dead_or_escaped() for m in game.monsters):
            return
        from .game import lose_hp
        lose_hp(self.owner, self.hp_loss)
        for m in list(game.monsters):
            if not m.is_dead_or_escaped():
                info = DamageInfo(None, self.amount, DamageType.THORNS)
                info.output = self.amount
                m.damage(info)


class LoseStrengthPower(Power):
    """Flex: lose this much Strength at end of turn."""
    ID = "Flex"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "DEBUFF"

    def at_end_of_turn(self, is_player):
        if not is_player:
            return
        from .powers_apply import apply_power
        apply_power(self.owner, self.owner, StrengthPower(self.owner, -self.amount))
        if self in self.owner.powers:
            self.owner.powers.remove(self)


class BrutalityPower(Power):
    """Brutality: at start of turn (post-draw), draw a card and lose 1 HP."""
    ID = "Brutality"

    def __init__(self, owner, amount):
        super().__init__(owner, amount)
        self.type = "BUFF"

    def at_start_of_turn_post_draw(self):
        self.owner.draw(self.amount)
        from .game import lose_hp
        lose_hp(self.owner, self.amount)
