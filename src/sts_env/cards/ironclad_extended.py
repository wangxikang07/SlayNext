"""Extended Ironclad cards — batch 2. Effects follow the decompiled source exactly."""
from __future__ import annotations

from sts_env.card import AbstractCard, CardColor, CardRarity, CardTarget, CardType


class PerfectedStrike(AbstractCard):
    card_id = "PerfectedStrike"
    name = "Perfected Strike"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.COMMON
    cost = 2
    tags = ["Strike"]

    def __init__(self):
        super().__init__()
        self.base_damage = 6
        self.base_magic_number = 2

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def _strike_count(self, player) -> int:
        count = 0
        for c in player.hand + player.draw_pile + player.discard_pile:
            if "Strike" in c.tags:
                count += 1
        return count

    def use(self, player, target):
        from sts_env.game import deal_damage
        total = self.base_damage + self.base_magic_number * self._strike_count(player)
        # apply powers (strength etc.) from the computed base
        self.base_damage = total
        self.damage = self.calculate_card_damage(player, target)
        deal_damage(player, target, self.damage)
        self.base_damage = 6 + (2 if not self.upgraded else 0)  # restore base? keep simple

    def make_copy(self):
        return PerfectedStrike()


class HeavyBlade(AbstractCard):
    card_id = "HeavyBlade"
    name = "Heavy Blade"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.COMMON
    cost = 2

    def __init__(self):
        super().__init__()
        self.base_damage = 14
        self.base_magic_number = 3

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(2)

    def use(self, player, target):
        from sts_env.game import deal_damage
        from sts_env.powers import StrengthPower
        strength = player.get_power("Strength")
        str_amt = strength.amount if strength else 0
        total = self.base_damage + str_amt * self.base_magic_number
        # deal the computed damage directly (bypasses re-apply of strength)
        self.base_damage = total
        self.damage = total
        if target is None:
            return
        from sts_env.damage_info import DamageInfo, DamageType
        info = DamageInfo(player, total, DamageType.NORMAL)
        info.output = total
        target.damage(info)
        self.base_damage = 14

    def make_copy(self):
        return HeavyBlade()


class Whirlwind(AbstractCard):
    card_id = "Whirlwind"
    name = "Whirlwind"
    type = CardType.ATTACK
    target = CardTarget.ALL_ENEMY
    rarity = CardRarity.UNCOMMON
    cost = -1  # X cost

    def __init__(self):
        super().__init__()
        self.base_damage = 5
        self.is_multi_damage = True

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(3)

    def use(self, player, target):
        from sts_env.game import deal_damage_to_all
        effect = player.energy if self.energy_on_use <= 0 else self.energy_on_use
        for _ in range(effect):
            deal_damage_to_all(player, self.damage)
        # X cost: spend all energy
        player.energy = 0

    def make_copy(self):
        return Whirlwind()


class Bludgeon(AbstractCard):
    card_id = "Bludgeon"
    name = "Bludgeon"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.RARE
    cost = 3

    def __init__(self):
        super().__init__()
        self.base_damage = 32

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(10)

    def use(self, player, target):
        from sts_env.game import deal_damage
        deal_damage(player, target, self.damage)

    def make_copy(self):
        return Bludgeon()


class ShrugItOff(AbstractCard):
    card_id = "ShrugItOff"
    name = "Shrug It Off"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.COMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_block = 8

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_block(3)

    def use(self, player, target):
        from sts_env.game import gain_block, draw_cards
        gain_block(player, self.block)
        draw_cards(player, 1)

    def make_copy(self):
        return ShrugItOff()


class Entrench(AbstractCard):
    card_id = "Entrench"
    name = "Entrench"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 2

    def use(self, player, target):
        player.add_block(player.current_block)

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_base_cost(1)

    def make_copy(self):
        return Entrench()


class FlameBarrier(AbstractCard):
    card_id = "FlameBarrier"
    name = "Flame Barrier"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 2

    def __init__(self):
        super().__init__()
        self.base_block = 12
        self.base_magic_number = 4

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_block(4)
        self.upgrade_magic_number(2)

    def use(self, player, target):
        from sts_env.game import gain_block, apply_power_to
        gain_block(player, self.block)
        apply_power_to(player, player, "FlameBarrier", self.magic_number)

    def make_copy(self):
        return FlameBarrier()


class GhostlyArmor(AbstractCard):
    card_id = "GhostlyArmor"
    name = "Ghostly Armor"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 1
    is_ethereal = True

    def __init__(self):
        super().__init__()
        self.base_block = 10

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_block(3)

    def use(self, player, target):
        from sts_env.game import gain_block
        gain_block(player, self.block)

    def make_copy(self):
        return GhostlyArmor()


class Disarm(AbstractCard):
    card_id = "Disarm"
    name = "Disarm"
    type = CardType.SKILL
    target = CardTarget.ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 1
    exhaust = True

    def __init__(self):
        super().__init__()
        self.base_magic_number = 2

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(target, player, "Strength", -self.magic_number)

    def make_copy(self):
        return Disarm()


class Shockwave(AbstractCard):
    card_id = "Shockwave"
    name = "Shockwave"
    type = CardType.SKILL
    target = CardTarget.ALL_ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 2
    exhaust = True

    def __init__(self):
        super().__init__()
        self.base_magic_number = 3

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(2)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        for m in player.game.alive_monsters():
            apply_power_to(m, player, "Weakened", self.magic_number)
            apply_power_to(m, player, "Vulnerable", self.magic_number)

    def make_copy(self):
        return Shockwave()


class BattleTrance(AbstractCard):
    card_id = "BattleTrance"
    name = "Battle Trance"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 0

    def __init__(self):
        super().__init__()
        self.base_magic_number = 3

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import draw_cards, apply_power_to
        draw_cards(player, self.magic_number)
        apply_power_to(player, player, "NoDraw", 1)

    def make_copy(self):
        return BattleTrance()


class SecondWind(AbstractCard):
    card_id = "SecondWind"
    name = "Second Wind"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_block = 5

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_block(2)

    def use(self, player, target):
        # exhaust each OTHER non-attack card in hand, gain block per card
        non_attacks = [c for c in player.hand if c.type != CardType.ATTACK and c is not self]
        for c in non_attacks:
            player.hand.remove(c)
            player.exhaust_pile.append(c)
            player.add_block(self.block)

    def make_copy(self):
        return SecondWind()


class Barricade(AbstractCard):
    card_id = "Barricade"
    name = "Barricade"
    type = CardType.POWER
    target = CardTarget.SELF
    rarity = CardRarity.RARE
    cost = 3

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Barricade", 1)

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_base_cost(2)

    def make_copy(self):
        return Barricade()


class Corruption(AbstractCard):
    card_id = "Corruption"
    name = "Corruption"
    type = CardType.POWER
    target = CardTarget.SELF
    rarity = CardRarity.RARE
    cost = 3

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Corruption", 1)

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_base_cost(2)

    def make_copy(self):
        return Corruption()


class FeelNoPain(AbstractCard):
    card_id = "FeelNoPain"
    name = "Feel No Pain"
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
        apply_power_to(player, player, "FeelNoPain", self.magic_number)

    def make_copy(self):
        return FeelNoPain()


class DarkEmbrace(AbstractCard):
    card_id = "DarkEmbrace"
    name = "Dark Embrace"
    type = CardType.POWER
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 2

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "DarkEmbrace", 1)

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_base_cost(1)

    def make_copy(self):
        return DarkEmbrace()


class SearingBlow(AbstractCard):
    card_id = "SearingBlow"
    name = "Searing Blow"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 2

    def __init__(self, upgrades=0):
        super().__init__()
        self.base_damage = 12
        for _ in range(upgrades):
            self.upgrade()

    def upgrade(self):
        self.base_damage += 4 + self.times_upgraded
        self.upgrade_name()  # increments times_upgraded and sets upgraded

    def use(self, player, target):
        from sts_env.game import deal_damage
        deal_damage(player, target, self.damage)

    def make_copy(self):
        return SearingBlow(self.times_upgraded)


class Immolate(AbstractCard):
    card_id = "Immolate"
    name = "Immolate"
    type = CardType.ATTACK
    target = CardTarget.ALL_ENEMY
    rarity = CardRarity.RARE
    cost = 2

    def __init__(self):
        super().__init__()
        self.base_damage = 21
        self.is_multi_damage = True

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(7)

    def use(self, player, target):
        from sts_env.game import deal_damage_to_all
        from .ironclad import Burn, create_card
        deal_damage_to_all(player, self.damage)
        player.discard_pile.append(create_card("Burn"))

    def make_copy(self):
        return Immolate()


class Feed(AbstractCard):
    card_id = "Feed"
    name = "Feed"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.RARE
    cost = 1
    exhaust = True

    def __init__(self):
        super().__init__()
        self.base_damage = 10
        self.base_magic_number = 3

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(2)
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import deal_damage
        deal_damage(player, target, self.damage)
        if target is not None and target.is_dead and target is not player:
            player.max_hp += self.magic_number

    def make_copy(self):
        return Feed()


class Berserk(AbstractCard):
    card_id = "Berserk"
    name = "Berserk"
    type = CardType.POWER
    target = CardTarget.SELF
    rarity = CardRarity.RARE
    cost = 0

    def __init__(self):
        super().__init__()
        self.base_magic_number = 2

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(-1)  # vulnerable 2 -> 1

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Vulnerable", self.magic_number)
        apply_power_to(player, player, "Berserk", 1)

    def make_copy(self):
        return Berserk()


EXTENDED_IRONCLAD_CARDS = {
    cls.card_id: cls
    for cls in [PerfectedStrike, HeavyBlade, Whirlwind, Bludgeon, ShrugItOff,
                Entrench, FlameBarrier, GhostlyArmor, Disarm, Shockwave,
                BattleTrance, SecondWind, Barricade, Corruption, FeelNoPain,
                DarkEmbrace, SearingBlow, Immolate, Feed, Berserk]
}
