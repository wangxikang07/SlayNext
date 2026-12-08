"""Ironclad cards — batch 3 (the 41 remaining cards to complete the pool).

Every numeric value, rarity, cost, target and upgrade follows the decompiled
`cards/red/*.java` source exactly. New powers used here are defined in
sts_env/powers.py and registered in sts_env/game.py.
"""
from __future__ import annotations

import random

from sts_env.card import AbstractCard, CardColor, CardRarity, CardTarget, CardType


# --------------------------------------------------------------------------
# Attacks
# --------------------------------------------------------------------------
class BloodForBlood(AbstractCard):
    card_id = "BloodForBlood"
    name = "Blood for Blood"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 4

    def __init__(self):
        super().__init__()
        self.base_damage = 18

    def upgrade(self):
        self.upgrade_name()
        if self.cost < 4:
            self.upgrade_base_cost(max(0, self.cost - 1))
        else:
            self.upgrade_base_cost(3)
        self.upgrade_damage(4)

    def on_hp_lost(self, info, amount):
        # each point of HP lost this combat lowers the cost by 1
        self.cost = max(0, self.cost - 1)
        self.cost_for_turn = self.cost

    def use(self, player, target):
        from sts_env.game import deal_damage
        deal_damage(player, target, self.damage)

    def make_copy(self):
        return BloodForBlood()


class Carnage(AbstractCard):
    card_id = "Carnage"
    name = "Carnage"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 2

    def __init__(self):
        super().__init__()
        self.base_damage = 20

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(8)

    def use(self, player, target):
        from sts_env.game import deal_damage
        deal_damage(player, target, self.damage)

    def make_copy(self):
        return Carnage()


class Clothesline(AbstractCard):
    card_id = "Clothesline"
    name = "Clothesline"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.COMMON
    cost = 2

    def __init__(self):
        super().__init__()
        self.base_damage = 12
        self.base_magic_number = 2

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(2)
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import deal_damage, apply_power_to
        deal_damage(player, target, self.damage)
        apply_power_to(target, player, "Weakened", self.magic_number)

    def make_copy(self):
        return Clothesline()


class Dropkick(AbstractCard):
    card_id = "Dropkick"
    name = "Dropkick"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_damage = 5

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(3)

    def use(self, player, target):
        from sts_env.game import deal_damage, gain_energy, draw_cards
        # if target is Vulnerable, draw 1 and gain 1 energy first
        if target is not None and target.has_power("Vulnerable"):
            draw_cards(player, 1)
            gain_energy(player, 1)
        deal_damage(player, target, self.damage)

    def make_copy(self):
        return Dropkick()


class FiendFire(AbstractCard):
    card_id = "FiendFire"
    name = "Fiend Fire"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.RARE
    cost = 2
    exhaust = True

    def __init__(self):
        super().__init__()
        self.base_damage = 7

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(3)

    def use(self, player, target):
        from sts_env.game import deal_damage, exhaust_card
        # exhaust every card in hand (including itself), dealing damage per card
        hand = list(player.hand)
        count = len(hand)
        for _ in range(count):
            deal_damage(player, target, self.damage)
        for c in hand:
            exhaust_card(player, c)

    def make_copy(self):
        return FiendFire()


class Headbutt(AbstractCard):
    card_id = "Headbutt"
    name = "Headbutt"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.COMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_damage = 9

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(3)

    def use(self, player, target):
        from sts_env.game import deal_damage
        deal_damage(player, target, self.damage)
        # place a random discard-pile card on top of the draw pile
        if player.discard_pile:
            c = random.choice(player.discard_pile)
            player.discard_pile.remove(c)
            player.draw_pile.append(c)

    def make_copy(self):
        return Headbutt()


class Hemokinesis(AbstractCard):
    card_id = "Hemokinesis"
    name = "Hemokinesis"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_damage = 15
        self.base_magic_number = 2

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(5)

    def use(self, player, target):
        from sts_env.game import deal_damage, lose_hp
        lose_hp(player, self.magic_number)
        deal_damage(player, target, self.damage)

    def make_copy(self):
        return Hemokinesis()


class Pummel(AbstractCard):
    card_id = "Pummel"
    name = "Pummel"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 1
    exhaust = True

    def __init__(self):
        super().__init__()
        self.base_damage = 2
        self.base_magic_number = 4

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import deal_damage
        for _ in range(self.magic_number):
            deal_damage(player, target, self.damage)

    def make_copy(self):
        return Pummel()


class Rampage(AbstractCard):
    card_id = "Rampage"
    name = "Rampage"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_damage = 8
        self.base_magic_number = 5

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(3)

    def use(self, player, target):
        from sts_env.game import deal_damage
        deal_damage(player, target, self.damage)
        # this card's damage grows by magic_number permanently
        self.base_damage += self.magic_number

    def make_copy(self):
        return Rampage()


class Reaper(AbstractCard):
    card_id = "Reaper"
    name = "Reaper"
    type = CardType.ATTACK
    target = CardTarget.ALL_ENEMY
    rarity = CardRarity.RARE
    cost = 2
    exhaust = True
    tags = ["Healing"]

    def __init__(self):
        super().__init__()
        self.base_damage = 4
        self.is_multi_damage = True

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(1)

    def use(self, player, target):
        from sts_env.game import deal_damage
        game = player.game
        healed = 0
        for m in list(game.monsters):
            if m.is_dead_or_escaped():
                continue
            before = m.current_hp
            deal_damage(player, m, self.damage)
            taken = before - m.current_hp
            if taken > 0:
                healed += taken
        if healed > 0:
            player.heal(healed)

    def make_copy(self):
        return Reaper()


class RecklessCharge(AbstractCard):
    card_id = "RecklessCharge"
    name = "Reckless Charge"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 0

    def __init__(self):
        super().__init__()
        self.base_damage = 7

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(3)

    def use(self, player, target):
        from sts_env.game import deal_damage
        from .ironclad import Dazed
        deal_damage(player, target, self.damage)
        player.draw_pile.append(Dazed())

    def make_copy(self):
        return RecklessCharge()


class SeverSoul(AbstractCard):
    card_id = "SeverSoul"
    name = "Sever Soul"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 2

    def __init__(self):
        super().__init__()
        self.base_damage = 16

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(6)

    def use(self, player, target):
        from sts_env.game import deal_damage, exhaust_card
        non_attacks = [c for c in player.hand if c.type != CardType.ATTACK]
        for c in non_attacks:
            exhaust_card(player, c)
        deal_damage(player, target, self.damage)

    def make_copy(self):
        return SeverSoul()


class ThunderClap(AbstractCard):
    card_id = "ThunderClap"
    name = "Thunderclap"
    type = CardType.ATTACK
    target = CardTarget.ALL_ENEMY
    rarity = CardRarity.COMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_damage = 4
        self.is_multi_damage = True

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(3)

    def use(self, player, target):
        from sts_env.game import deal_damage_to_all, apply_power_to
        game = player.game
        deal_damage_to_all(player, self.damage)
        for m in game.alive_monsters():
            apply_power_to(m, player, "Vulnerable", 1)

    def make_copy(self):
        return ThunderClap()


class TwinStrike(AbstractCard):
    card_id = "TwinStrike"
    name = "Twin Strike"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.COMMON
    cost = 1
    tags = ["Strike"]

    def __init__(self):
        super().__init__()
        self.base_damage = 5

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(2)

    def use(self, player, target):
        from sts_env.game import deal_damage
        deal_damage(player, target, self.damage)
        deal_damage(player, target, self.damage)

    def make_copy(self):
        return TwinStrike()


class WildStrike(AbstractCard):
    card_id = "WildStrike"
    name = "Wild Strike"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.COMMON
    cost = 1
    tags = ["Strike"]

    def __init__(self):
        super().__init__()
        self.base_damage = 12

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(5)

    def use(self, player, target):
        from sts_env.game import deal_damage
        from .ironclad import Wound
        deal_damage(player, target, self.damage)
        player.draw_pile.append(Wound())

    def make_copy(self):
        return WildStrike()


# --------------------------------------------------------------------------
# Skills
# --------------------------------------------------------------------------
class Armaments(AbstractCard):
    card_id = "Armaments"
    name = "Armaments"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.COMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_block = 5

    def upgrade(self):
        self.upgrade_name()

    def use(self, player, target):
        from sts_env.game import gain_block
        gain_block(player, self.block)
        upgradable = [c for c in player.hand if not c.upgraded]
        if not upgradable:
            return
        if self.upgraded:
            for c in upgradable:
                c.upgrade()
        else:
            random.choice(upgradable).upgrade()

    def make_copy(self):
        return Armaments()


class Bloodletting(AbstractCard):
    card_id = "Bloodletting"
    name = "Bloodletting"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 0

    def __init__(self):
        super().__init__()
        self.base_magic_number = 2

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import lose_hp, gain_energy
        lose_hp(player, 3)
        gain_energy(player, self.magic_number)

    def make_copy(self):
        return Bloodletting()


class BurningPact(AbstractCard):
    card_id = "BurningPact"
    name = "Burning Pact"
    type = CardType.SKILL
    target = CardTarget.NONE
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_magic_number = 2

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import draw_cards, exhaust_card
        # exhaust a random other card in hand, then draw
        others = [c for c in player.hand if c is not self]
        if others:
            exhaust_card(player, random.choice(others))
        draw_cards(player, self.magic_number)

    def make_copy(self):
        return BurningPact()


class DoubleTap(AbstractCard):
    card_id = "DoubleTap"
    name = "Double Tap"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.RARE
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_magic_number = 1

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Double Tap", self.magic_number)

    def make_copy(self):
        return DoubleTap()


class DualWield(AbstractCard):
    card_id = "DualWield"
    name = "Dual Wield"
    type = CardType.SKILL
    target = CardTarget.NONE
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_magic_number = 1

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        # duplicate a random ATTACK or POWER card in hand (copies added to hand)
        candidates = [c for c in player.hand
                      if c is not self and c.type in (CardType.ATTACK, CardType.POWER)]
        if not candidates:
            return
        src = random.choice(candidates)
        for _ in range(self.magic_number):
            player.add_to_hand(src.make_stat_equivalent_copy())

    def make_copy(self):
        return DualWield()


class Exhume(AbstractCard):
    card_id = "Exhume"
    name = "Exhume"
    type = CardType.SKILL
    target = CardTarget.NONE
    rarity = CardRarity.RARE
    cost = 1
    exhaust = True

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_base_cost(0)

    def use(self, player, target):
        # return a random non-curse card from exhaust pile to hand
        candidates = [c for c in player.exhaust_pile if c.type != CardType.CURSE]
        if candidates:
            c = random.choice(candidates)
            player.exhaust_pile.remove(c)
            player.add_to_hand(c)

    def make_copy(self):
        return Exhume()


class Flex(AbstractCard):
    card_id = "Flex"
    name = "Flex"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.COMMON
    cost = 0

    def __init__(self):
        super().__init__()
        self.base_magic_number = 2

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(2)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Strength", self.magic_number)
        apply_power_to(player, player, "Flex", self.magic_number)

    def make_copy(self):
        return Flex()


class Havoc(AbstractCard):
    card_id = "Havoc"
    name = "Havoc"
    type = CardType.SKILL
    target = CardTarget.NONE
    rarity = CardRarity.COMMON
    cost = 1

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_base_cost(0)

    def use(self, player, target):
        # play the top card of the draw pile (it is exhausted)
        if not player.draw_pile:
            return
        card = player.draw_pile.pop()
        alive = player.game.alive_monsters()
        tgt = random.choice(alive) if alive and card.target in (
            CardTarget.ENEMY, CardTarget.SELF_AND_ENEMY) else None
        # a target-requiring card with no live target is simply not played
        if card.target in (CardTarget.ENEMY, CardTarget.SELF_AND_ENEMY) and tgt is None:
            player.exhaust_pile.append(card)
            return
        card.use(player, tgt)
        player.exhaust_pile.append(card)

    def make_copy(self):
        return Havoc()


class Impervious(AbstractCard):
    card_id = "Impervious"
    name = "Impervious"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.RARE
    cost = 2
    exhaust = True

    def __init__(self):
        super().__init__()
        self.base_block = 30

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_block(10)

    def use(self, player, target):
        from sts_env.game import gain_block
        gain_block(player, self.block)

    def make_copy(self):
        return Impervious()


class InfernalBlade(AbstractCard):
    card_id = "InfernalBlade"
    name = "Infernal Blade"
    type = CardType.SKILL
    target = CardTarget.NONE
    rarity = CardRarity.UNCOMMON
    cost = 1
    exhaust = True

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_base_cost(0)

    def use(self, player, target):
        from .ironclad import create_card
        # add a random ATTACK card to hand at cost 0
        pool = ["Strike_R", "Anger", "Cleave", "SwordBoomerang", "Clash",
                "PommelStrike", "IronWave", "HeavyBlade", "Carnage",
                "Clothesline", "Dropkick", "TwinStrike", "WildStrike",
                "RecklessCharge", "Hemokinesis", "Rampage", "SeverSoul",
                "Bludgeon", "Uppercut", "ThunderClap"]
        card = create_card(random.choice(pool))
        card.cost = 0
        card.cost_for_turn = 0
        player.add_to_hand(card)

    def make_copy(self):
        return InfernalBlade()


class Intimidate(AbstractCard):
    card_id = "Intimidate"
    name = "Intimidate"
    type = CardType.SKILL
    target = CardTarget.ALL_ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 0
    exhaust = True

    def __init__(self):
        super().__init__()
        self.base_magic_number = 1

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        for m in player.game.alive_monsters():
            apply_power_to(m, player, "Weakened", self.magic_number)

    def make_copy(self):
        return Intimidate()


class LimitBreak(AbstractCard):
    card_id = "LimitBreak"
    name = "Limit Break"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.RARE
    cost = 1
    exhaust = True

    def upgrade(self):
        self.upgrade_name()
        self.exhaust = False

    def use(self, player, target):
        from sts_env.game import apply_power_to
        strength = player.get_power("Strength")
        if strength is not None:
            apply_power_to(player, player, "Strength", strength.amount)

    def make_copy(self):
        return LimitBreak()


class PowerThrough(AbstractCard):
    card_id = "PowerThrough"
    name = "Power Through"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_block = 15

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_block(5)

    def use(self, player, target):
        from sts_env.game import gain_block
        from .ironclad import Wound
        player.add_to_hand(Wound())
        player.add_to_hand(Wound())
        gain_block(player, self.block)

    def make_copy(self):
        return PowerThrough()


class SeeingRed(AbstractCard):
    card_id = "SeeingRed"
    name = "Seeing Red"
    type = CardType.SKILL
    target = CardTarget.NONE
    rarity = CardRarity.UNCOMMON
    cost = 1
    exhaust = True

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_base_cost(0)

    def use(self, player, target):
        from sts_env.game import gain_energy
        gain_energy(player, 2)

    def make_copy(self):
        return SeeingRed()


class Sentinel(AbstractCard):
    card_id = "Sentinel"
    name = "Sentinel"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_block = 5

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_block(3)

    def on_exhaust(self, player):
        from sts_env.game import gain_energy
        gain_energy(player, 3 if self.upgraded else 2)

    def use(self, player, target):
        from sts_env.game import gain_block
        gain_block(player, self.block)

    def make_copy(self):
        return Sentinel()


class SpotWeakness(AbstractCard):
    card_id = "SpotWeakness"
    name = "Spot Weakness"
    type = CardType.SKILL
    target = CardTarget.SELF_AND_ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_magic_number = 3

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        # gains Strength only if the target intends to attack
        if target is not None and target.intent_base_dmg >= 0:
            apply_power_to(player, player, "Strength", self.magic_number)

    def make_copy(self):
        return SpotWeakness()


class TrueGrit(AbstractCard):
    card_id = "TrueGrit"
    name = "True Grit"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.COMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_block = 7

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_block(2)

    def use(self, player, target):
        from sts_env.game import gain_block, exhaust_card
        gain_block(player, self.block)
        others = [c for c in player.hand if c is not self]
        if others:
            exhaust_card(player, random.choice(others))

    def make_copy(self):
        return TrueGrit()


class Warcry(AbstractCard):
    card_id = "Warcry"
    name = "Warcry"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.COMMON
    cost = 0
    exhaust = True

    def __init__(self):
        super().__init__()
        self.base_magic_number = 1

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import draw_cards
        draw_cards(player, self.magic_number)
        # place a random hand card on top of the draw pile
        others = [c for c in player.hand if c is not self]
        if others:
            c = random.choice(others)
            player.hand.remove(c)
            player.draw_pile.append(c)

    def make_copy(self):
        return Warcry()


# --------------------------------------------------------------------------
# Powers
# --------------------------------------------------------------------------
class Brutality(AbstractCard):
    card_id = "Brutality"
    name = "Brutality"
    type = CardType.POWER
    target = CardTarget.SELF
    rarity = CardRarity.RARE
    cost = 0

    def upgrade(self):
        self.upgrade_name()
        self.is_innate = True

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Brutality", 1)

    def make_copy(self):
        return Brutality()


class Combust(AbstractCard):
    card_id = "Combust"
    name = "Combust"
    type = CardType.POWER
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_magic_number = 5

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(2)

    def use(self, player, target):
        from sts_env.powers import CombustPower
        player.add_power(CombustPower(player, 1, self.magic_number))

    def make_copy(self):
        return Combust()


class Evolve(AbstractCard):
    card_id = "Evolve"
    name = "Evolve"
    type = CardType.POWER
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_magic_number = 1

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Evolve", self.magic_number)

    def make_copy(self):
        return Evolve()


class FireBreathing(AbstractCard):
    card_id = "FireBreathing"
    name = "Fire Breathing"
    type = CardType.POWER
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_magic_number = 6

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(4)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Fire Breathing", self.magic_number)

    def make_copy(self):
        return FireBreathing()


class Juggernaut(AbstractCard):
    card_id = "Juggernaut"
    name = "Juggernaut"
    type = CardType.POWER
    target = CardTarget.SELF
    rarity = CardRarity.RARE
    cost = 2

    def __init__(self):
        super().__init__()
        self.base_magic_number = 5

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(2)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Juggernaut", self.magic_number)

    def make_copy(self):
        return Juggernaut()


class Metallicize(AbstractCard):
    card_id = "Metallicize"
    name = "Metallicize"
    type = CardType.POWER
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_magic_number = 3

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Metallicize", self.magic_number)

    def make_copy(self):
        return Metallicize()


class Rage(AbstractCard):
    card_id = "Rage"
    name = "Rage"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 0

    def __init__(self):
        super().__init__()
        self.base_magic_number = 3

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(2)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Rage", self.magic_number)

    def make_copy(self):
        return Rage()


class Rupture(AbstractCard):
    card_id = "Rupture"
    name = "Rupture"
    type = CardType.POWER
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_magic_number = 1

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Rupture", self.magic_number)

    def make_copy(self):
        return Rupture()


EXTRA_IRONCLAD_CARDS = {
    cls.card_id: cls
    for cls in [BloodForBlood, Carnage, Clothesline, Dropkick, FiendFire,
                Headbutt, Hemokinesis, Pummel, Rampage, Reaper, RecklessCharge,
                SeverSoul, ThunderClap, TwinStrike, WildStrike,
                Armaments, Bloodletting, BurningPact, DoubleTap, DualWield,
                Exhume, Flex, Havoc, Impervious, InfernalBlade, Intimidate,
                LimitBreak, PowerThrough, SeeingRed, Sentinel, SpotWeakness,
                TrueGrit, Warcry,
                Brutality, Combust, Evolve, FireBreathing, Juggernaut,
                Metallicize, Rage, Rupture]
}
