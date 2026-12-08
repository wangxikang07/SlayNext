"""Ironclad cards — first batch. Effects follow the decompiled source exactly."""
from __future__ import annotations

from sts_env.card import AbstractCard, CardColor, CardRarity, CardTarget, CardType
from sts_env.damage_info import DamageInfo, DamageType


# ---------- Starter cards ----------
class StrikeRed(AbstractCard):
    card_id = "Strike_R"
    name = "Strike"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.BASIC
    cost = 1
    tags = ["Strike"]

    def __init__(self):
        super().__init__()
        self.base_damage = 6

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(3)

    def use(self, player, target):
        from sts_env.game import deal_damage
        deal_damage(player, target, self.damage)

    def make_copy(self):
        return StrikeRed()


class DefendRed(AbstractCard):
    card_id = "Defend_R"
    name = "Defend"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.BASIC
    cost = 1
    tags = ["StarterDefend"]

    def __init__(self):
        super().__init__()
        self.base_block = 5

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_block(3)

    def use(self, player, target):
        from sts_env.game import gain_block
        gain_block(player, self.block)

    def make_copy(self):
        return DefendRed()


class Bash(AbstractCard):
    card_id = "Bash"
    name = "Bash"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.BASIC
    cost = 2

    def __init__(self):
        super().__init__()
        self.base_damage = 8
        self.base_magic_number = 2

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(2)
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import deal_damage, apply_power_to
        deal_damage(player, target, self.damage)
        apply_power_to(target, player, "Vulnerable", self.magic_number)

    def make_copy(self):
        return Bash()


# ---------- Attacks ----------
class Anger(AbstractCard):
    card_id = "Anger"
    name = "Anger"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.COMMON
    cost = 0

    def __init__(self):
        super().__init__()
        self.base_damage = 6

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(2)

    def use(self, player, target):
        from sts_env.game import deal_damage, add_to_discard
        deal_damage(player, target, self.damage)
        add_to_discard(player, self.make_stat_equivalent_copy())

    def make_copy(self):
        return Anger()


class Cleave(AbstractCard):
    card_id = "Cleave"
    name = "Cleave"
    type = CardType.ATTACK
    target = CardTarget.ALL_ENEMY
    rarity = CardRarity.COMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_damage = 8
        self.is_multi_damage = True

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(3)

    def use(self, player, target):
        from sts_env.game import deal_damage_to_all
        deal_damage_to_all(player, self.damage)

    def make_copy(self):
        return Cleave()


class SwordBoomerang(AbstractCard):
    card_id = "SwordBoomerang"
    name = "Sword Boomerang"
    type = CardType.ATTACK
    target = CardTarget.ALL_ENEMY
    rarity = CardRarity.COMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_damage = 3
        self.base_magic_number = 3

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import deal_damage_random
        for _ in range(self.magic_number):
            deal_damage_random(player, self.damage)

    def make_copy(self):
        return SwordBoomerang()


class Uppercut(AbstractCard):
    card_id = "Uppercut"
    name = "Uppercut"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.UNCOMMON
    cost = 2

    def __init__(self):
        super().__init__()
        self.base_damage = 13
        self.base_magic_number = 1

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import deal_damage, apply_power_to
        deal_damage(player, target, self.damage)
        apply_power_to(target, player, "Weakened", self.magic_number)
        apply_power_to(target, player, "Vulnerable", self.magic_number)

    def make_copy(self):
        return Uppercut()


class PommelStrike(AbstractCard):
    card_id = "PommelStrike"
    name = "Pommel Strike"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.COMMON
    cost = 1
    tags = ["Strike"]

    def __init__(self):
        super().__init__()
        self.base_damage = 9
        self.base_magic_number = 1

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(1)
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import deal_damage, draw_cards
        deal_damage(player, target, self.damage)
        draw_cards(player, self.magic_number)

    def make_copy(self):
        return PommelStrike()


class IronWave(AbstractCard):
    card_id = "IronWave"
    name = "Iron Wave"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.COMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_damage = 5
        self.base_block = 5

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(2)
        self.upgrade_block(2)

    def use(self, player, target):
        from sts_env.game import deal_damage, gain_block
        gain_block(player, self.block)
        deal_damage(player, target, self.damage)

    def make_copy(self):
        return IronWave()


class BodySlam(AbstractCard):
    card_id = "BodySlam"
    name = "Body Slam"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.COMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_damage = 0

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_base_cost(0)

    def use(self, player, target):
        from sts_env.game import deal_damage
        dmg = player.current_block
        self.base_damage = player.current_block
        self.damage = dmg
        deal_damage(player, target, self.damage)

    def make_copy(self):
        return BodySlam()


class Clash(AbstractCard):
    card_id = "Clash"
    name = "Clash"
    type = CardType.ATTACK
    target = CardTarget.ENEMY
    rarity = CardRarity.COMMON
    cost = 0

    def __init__(self):
        super().__init__()
        self.base_damage = 14

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_damage(4)

    def can_play_extra(self, player) -> bool:
        from sts_env.card import CardType
        # All cards in hand must be ATTACK type
        for c in player.hand:
            if c.type != CardType.ATTACK:
                return False
        return True

    def use(self, player, target):
        from sts_env.game import deal_damage
        deal_damage(player, target, self.damage)

    def make_copy(self):
        return Clash()


# ---------- Skills / Powers ----------
class Offering(AbstractCard):
    card_id = "Offering"
    name = "Offering"
    type = CardType.SKILL
    target = CardTarget.SELF
    rarity = CardRarity.RARE
    cost = 0
    exhaust = True

    def __init__(self):
        super().__init__()
        self.base_magic_number = 3

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(2)

    def use(self, player, target):
        from sts_env.game import lose_hp, gain_energy, draw_cards
        lose_hp(player, 6)
        gain_energy(player, 2)
        draw_cards(player, self.magic_number)

    def make_copy(self):
        return Offering()


class Inflame(AbstractCard):
    card_id = "Inflame"
    name = "Inflame"
    type = CardType.POWER
    target = CardTarget.SELF
    rarity = CardRarity.UNCOMMON
    cost = 1

    def __init__(self):
        super().__init__()
        self.base_magic_number = 2

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Strength", self.magic_number)

    def make_copy(self):
        return Inflame()


class DemonForm(AbstractCard):
    card_id = "DemonForm"
    name = "Demon Form"
    type = CardType.POWER
    target = CardTarget.NONE
    rarity = CardRarity.RARE
    cost = 3

    def __init__(self):
        super().__init__()
        self.base_magic_number = 2

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(1)

    def use(self, player, target):
        from sts_env.game import apply_power_to
        apply_power_to(player, player, "Demon Form", self.magic_number)

    def make_copy(self):
        return DemonForm()


# ---------- Status cards ----------
class Dazed(AbstractCard):
    card_id = "Dazed"
    name = "Dazed"
    type = CardType.STATUS
    target = CardTarget.NONE
    rarity = CardRarity.SPECIAL
    color = CardColor.COLORLESS
    cost = -2
    is_ethereal = True

    def use(self, player, target):
        pass

    def upgrade(self):
        pass

    def make_copy(self):
        return Dazed()


class Wound(AbstractCard):
    card_id = "Wound"
    name = "Wound"
    type = CardType.STATUS
    target = CardTarget.NONE
    rarity = CardRarity.SPECIAL
    color = CardColor.COLORLESS
    cost = -2

    def use(self, player, target):
        pass

    def upgrade(self):
        pass

    def make_copy(self):
        return Wound()


class Slimed(AbstractCard):
    card_id = "Slimed"
    name = "Slimed"
    type = CardType.STATUS
    target = CardTarget.NONE
    rarity = CardRarity.SPECIAL
    color = CardColor.COLORLESS
    cost = 1
    exhaust = True

    def use(self, player, target):
        pass

    def upgrade(self):
        pass

    def make_copy(self):
        return Slimed()


class Burn(AbstractCard):
    card_id = "Burn"
    name = "Burn"
    type = CardType.STATUS
    target = CardTarget.NONE
    rarity = CardRarity.SPECIAL
    color = CardColor.COLORLESS
    cost = -2

    def __init__(self):
        super().__init__()
        self.base_magic_number = 2

    def upgrade(self):
        self.upgrade_name()
        self.upgrade_magic_number(2)

    def use(self, player, target):
        pass

    def trigger_on_end_of_turn(self, player):
        from ..damage_info import DamageInfo, DamageType
        info = DamageInfo(None, self.magic_number, DamageType.THORNS)
        info.output = self.magic_number
        player.damage(info)

    def make_copy(self):
        return Burn()


# card registry for deck building
from .ironclad_extended import EXTENDED_IRONCLAD_CARDS
from .ironclad_extra import EXTRA_IRONCLAD_CARDS

IRONCLAD_CARDS = {
    cls.card_id: cls
    for cls in [StrikeRed, DefendRed, Bash, Anger, Cleave, SwordBoomerang,
                Uppercut, PommelStrike, IronWave, BodySlam, Clash,
                Offering, Inflame, DemonForm, Dazed, Wound, Burn, Slimed]
}
IRONCLAD_CARDS.update(EXTENDED_IRONCLAD_CARDS)
IRONCLAD_CARDS.update(EXTRA_IRONCLAD_CARDS)


def create_card(card_id: str) -> AbstractCard:
    cls = IRONCLAD_CARDS.get(card_id)
    if cls is None:
        # Unknown card (curse/special from events): return a generic curse
        # placeholder with no combat effect so battles don't crash.
        return GenericCurse(card_id)
    return cls()


class GenericCurse(AbstractCard):
    """Fallback for curse/status cards not in the registry (no combat effect)."""
    type = CardType.CURSE
    target = CardTarget.NONE
    rarity = CardRarity.CURSE
    color = CardColor.CURSE
    cost = -2

    def __init__(self, card_id: str):
        super().__init__()
        self.card_id = card_id
        self.name = card_id

    def use(self, player, target):
        pass

    def upgrade(self):
        pass

    def make_copy(self):
        return GenericCurse(self.card_id)
