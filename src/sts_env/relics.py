"""Relics for the full-run environment. Key effects from decompiled source."""
from __future__ import annotations

from typing import TYPE_CHECKING

from .card import CardRarity

if TYPE_CHECKING:
    from .player import Player


class AbstractRelic:
    relic_id = ""
    name = ""
    rarity: CardRarity = CardRarity.COMMON

    def __init__(self, owner: "Player"):
        self.owner = owner

    # ---- combat hooks ----
    def on_victory(self, player: "Player") -> None:
        pass

    def at_battle_start(self) -> None:
        pass

    def at_turn_start(self) -> None:
        pass

    def at_turn_end(self) -> None:
        pass

    def on_play_card(self, card, target) -> None:
        pass

    def on_attack(self, source, target, damage: int) -> int:
        return damage

    def on_attacked(self, source, damage: int) -> int:
        return damage

    def on_player_gained_block(self, block: float) -> float:
        return block

    def on_use_potion(self, potion) -> None:
        pass

    def on_card_draw(self, card) -> None:
        pass

    def on_monster_death(self, monster) -> None:
        pass

    # ---- run hooks ----
    def on_equip(self, player: "Player") -> None:
        pass

    def on_gain_gold(self, amount: int) -> int:
        return amount

    def on_spend_gold(self, amount: int) -> int:
        return amount

    def on_player_heal(self, amount: int) -> int:
        return amount

    def on_gain_energy(self, amount: int) -> int:
        return amount

    def on_enter_rest_room(self) -> None:
        pass

    def on_smith(self) -> None:
        pass

    def on_rest(self) -> None:
        pass

    def can_use_campfire_rest(self) -> bool:
        return True

    def can_use_campfire_smith(self) -> bool:
        return True


class BurningBlood(AbstractRelic):
    relic_id = "BurningBlood"
    name = "Burning Blood"
    rarity = CardRarity.SPECIAL

    def on_victory(self, player: "Player") -> None:
        if player.current_hp > 0:
            player.heal(6)


class Vajra(AbstractRelic):
    relic_id = "Vajra"
    name = "Vajra"
    rarity = CardRarity.COMMON

    def at_battle_start(self) -> None:
        from .powers import StrengthPower
        self.owner.add_power(StrengthPower(self.owner, 1))


class Akabeko(AbstractRelic):
    relic_id = "Akabeko"
    name = "Akabeko"
    rarity = CardRarity.COMMON

    def at_battle_start(self) -> None:
        from .powers import VigorPower
        self.owner.add_power(VigorPower(self.owner, 8))


class Anchor(AbstractRelic):
    relic_id = "Anchor"
    name = "Anchor"
    rarity = CardRarity.COMMON

    def at_battle_start(self) -> None:
        self.owner.add_block(10)


class BagOfPreparation(AbstractRelic):
    relic_id = "BagOfPreparation"
    name = "Bag of Preparation"
    rarity = CardRarity.COMMON

    def at_battle_start(self) -> None:
        self.owner.draw(2)


class BagOfMarbles(AbstractRelic):
    relic_id = "BagOfMarbles"
    name = "Bag of Marbles"
    rarity = CardRarity.COMMON

    def at_battle_start(self) -> None:
        if self.owner.game is not None:
            from .powers import VulnerablePower
            for m in self.owner.game.alive_monsters():
                m.add_power(VulnerablePower(m, 1))


class OddlySmoothStone(AbstractRelic):
    relic_id = "OddlySmoothStone"
    name = "Oddly Smooth Stone"
    rarity = CardRarity.COMMON

    def at_battle_start(self) -> None:
        from .powers import DexterityPower
        self.owner.add_power(DexterityPower(self.owner, 1))


class Lantern(AbstractRelic):
    relic_id = "Lantern"
    name = "Lantern"
    rarity = CardRarity.COMMON

    def at_battle_start(self) -> None:
        self.owner.energy += 1


class BronzeScales(AbstractRelic):
    relic_id = "BronzeScales"
    name = "Bronze Scales"
    rarity = CardRarity.COMMON

    def at_battle_start(self) -> None:
        from .powers import ThornsPower
        self.owner.add_power(ThornsPower(self.owner, 3))


class BloodVial(AbstractRelic):
    relic_id = "BloodVial"
    name = "Blood Vial"
    rarity = CardRarity.COMMON

    def at_battle_start(self) -> None:
        self.owner.heal(2)


class Strawberry(AbstractRelic):
    relic_id = "Strawberry"
    name = "Strawberry"
    rarity = CardRarity.COMMON

    def on_equip(self, player: "Player") -> None:
        player.max_hp += 7


class SmilingMask(AbstractRelic):
    relic_id = "SmilingMask"
    name = "Smiling Mask"
    rarity = CardRarity.COMMON


class PreservedInsect(AbstractRelic):
    relic_id = "PreservedInsect"
    name = "Preserved Insect"
    rarity = CardRarity.COMMON

    def at_battle_start(self) -> None:
        game = getattr(self.owner, "game", None)
        if game is None or not getattr(game, "elite", False):
            return
        for m in game.monsters:
            if m.is_dead_or_escaped():
                continue
            reduced = int(m.max_hp * 0.75)
            if m.current_hp > reduced:
                m.current_hp = reduced


class Whetstone(AbstractRelic):
    relic_id = "Whetstone"
    name = "Whetstone"
    rarity = CardRarity.COMMON

    def on_equip(self, player: "Player") -> None:
        attacks = [c for c in player.master_deck if not c.upgraded]
        for _ in range(min(2, len(attacks))):
            if attacks:
                from random import choice
                choice(attacks).upgrade()


class WarPaint(AbstractRelic):
    relic_id = "WarPaint"
    name = "War Paint"
    rarity = CardRarity.COMMON

    def on_equip(self, player: "Player") -> None:
        skills = [c for c in player.master_deck if not c.upgraded]
        for _ in range(min(2, len(skills))):
            if skills:
                from random import choice
                choice(skills).upgrade()


class Shuriken(AbstractRelic):
    relic_id = "Shuriken"
    name = "Shuriken"
    rarity = CardRarity.UNCOMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0

    def at_turn_start(self) -> None:
        self._counter = 0

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        from .powers import StrengthPower
        if card.type == CardType.ATTACK:
            self._counter += 1
            if self._counter % 3 == 0:
                self._counter = 0
                self.owner.add_power(StrengthPower(self.owner, 1))


class Kunai(AbstractRelic):
    relic_id = "Kunai"
    name = "Kunai"
    rarity = CardRarity.UNCOMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0

    def at_turn_start(self) -> None:
        self._counter = 0

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        from .powers import DexterityPower
        if card.type == CardType.ATTACK:
            self._counter += 1
            if self._counter % 3 == 0:
                self._counter = 0
                self.owner.add_power(DexterityPower(self.owner, 1))


class CentennialPuzzle(AbstractRelic):
    relic_id = "CentennialPuzzle"
    name = "Centennial Puzzle"
    rarity = CardRarity.UNCOMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._used = False

    def at_battle_start(self) -> None:
        self._used = False

    def on_attacked(self, source, damage: int) -> int:
        if damage > 0 and not self._used:
            self._used = True
            from .game import draw_cards
            draw_cards(self.owner, 3)
        return damage


class DreamCatcher(AbstractRelic):
    relic_id = "DreamCatcher"
    name = "Dream Catcher"
    rarity = CardRarity.UNCOMMON


class FossilizedHelix(AbstractRelic):
    relic_id = "FossilizedHelix"
    name = "Fossilized Helix"
    rarity = CardRarity.RARE

    def at_battle_start(self) -> None:
        from .powers import BufferPower
        self.owner.add_power(BufferPower(self.owner, 1))


class LizardTail(AbstractRelic):
    relic_id = "LizardTail"
    name = "Lizard Tail"
    rarity = CardRarity.RARE


class InkBottle(AbstractRelic):
    relic_id = "InkBottle"
    name = "Ink Bottle"
    rarity = CardRarity.UNCOMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0

    def on_play_card(self, card, target) -> None:
        self._counter += 1
        if self._counter == 10:
            self._counter = 0
            from .game import draw_cards
            draw_cards(self.owner, 1)


class Nunchaku(AbstractRelic):
    relic_id = "Nunchaku"
    name = "Nunchaku"
    rarity = CardRarity.COMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        if card.type == CardType.ATTACK:
            self._counter += 1
            if self._counter % 10 == 0:
                self._counter = 0
                from .game import gain_energy
                gain_energy(self.owner, 1)


class MercuryHourglass(AbstractRelic):
    relic_id = "MercuryHourglass"
    name = "Mercury Hourglass"
    rarity = CardRarity.UNCOMMON

    def at_turn_start(self) -> None:
        from .game import lose_hp
        game = self.owner.game
        for m in list(game.monsters):
            if not m.is_dead_or_escaped():
                lose_hp(m, 3)


class Orichalcum(AbstractRelic):
    relic_id = "Orichalcum"
    name = "Orichalcum"
    rarity = CardRarity.COMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._trigger = False

    def at_turn_start(self) -> None:
        self._trigger = False

    def at_turn_end(self) -> None:
        if self.owner.current_block == 0 or self._trigger:
            self._trigger = False
            self.owner.add_block(6)


class HappyFlower(AbstractRelic):
    relic_id = "HappyFlower"
    name = "Happy Flower"
    rarity = CardRarity.COMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0

    def at_turn_start(self) -> None:
        self._counter += 1
        if self._counter == 3:
            self._counter = 0
            from .game import gain_energy
            gain_energy(self.owner, 1)


# ---- boss relics ----
class CoffeeDripper(AbstractRelic):
    relic_id = "CoffeeDripper"
    name = "Coffee Dripper"
    rarity = CardRarity.RARE

    def can_use_campfire_rest(self) -> bool:
        return False


class Sozu(AbstractRelic):
    relic_id = "Sozu"
    name = "Sozu"
    rarity = CardRarity.RARE


class Ectoplasm(AbstractRelic):
    relic_id = "Ectoplasm"
    name = "Ectoplasm"
    rarity = CardRarity.RARE

    def on_gain_gold(self, amount: int) -> int:
        return 0


class PhilosopherStone(AbstractRelic):
    relic_id = "PhilosopherStone"
    name = "Philosopher's Stone"
    rarity = CardRarity.RARE


class RunicPyramid(AbstractRelic):
    relic_id = "RunicPyramid"
    name = "Runic Pyramid"
    rarity = CardRarity.RARE


class BustedCrown(AbstractRelic):
    relic_id = "BustedCrown"
    name = "Busted Crown"
    rarity = CardRarity.RARE


class FusionHammer(AbstractRelic):
    relic_id = "FusionHammer"
    name = "Fusion Hammer"
    rarity = CardRarity.RARE

    def can_use_campfire_smith(self) -> bool:
        return False


class MarkOfPain(AbstractRelic):
    relic_id = "MarkOfPain"
    name = "Mark of Pain"
    rarity = CardRarity.RARE


class PandorasBox(AbstractRelic):
    relic_id = "PandorasBox"
    name = "Pandora's Box"
    rarity = CardRarity.RARE


class VelvetChoker(AbstractRelic):
    relic_id = "VelvetChoker"
    name = "Velvet Choker"
    rarity = CardRarity.RARE


class CursedKey(AbstractRelic):
    relic_id = "CursedKey"
    name = "Cursed Key"
    rarity = CardRarity.RARE


class Astrolabe(AbstractRelic):
    relic_id = "Astrolabe"
    name = "Astrolabe"
    rarity = CardRarity.RARE


class BlackStar(AbstractRelic):
    relic_id = "BlackStar"
    name = "Black Star"
    rarity = CardRarity.RARE


class CallingBell(AbstractRelic):
    relic_id = "CallingBell"
    name = "Calling Bell"
    rarity = CardRarity.RARE


class EmptyCage(AbstractRelic):
    relic_id = "EmptyCage"
    name = "Empty Cage"
    rarity = CardRarity.RARE


class TheCourier(AbstractRelic):
    relic_id = "TheCourier"
    name = "The Courier"
    rarity = CardRarity.UNCOMMON


class MembershipCard(AbstractRelic):
    relic_id = "MembershipCard"
    name = "Membership Card"
    rarity = CardRarity.RARE


class OrangePellets(AbstractRelic):
    relic_id = "OrangePellets"
    name = "Orange Pellets"
    rarity = CardRarity.UNCOMMON


class RunicDome(AbstractRelic):
    relic_id = "RunicDome"
    name = "Runic Dome"
    rarity = CardRarity.RARE

    def on_equip(self, player: "Player") -> None:
        player.energy_master += 1


class SlaversCollar(AbstractRelic):
    relic_id = "SlaversCollar"
    name = "Slaver's Collar"
    rarity = CardRarity.RARE

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._bonus = False

    def at_battle_start(self) -> None:
        game = getattr(self.owner, "game", None)
        is_elite_or_boss = False
        if game is not None:
            if getattr(game, "elite", False):
                is_elite_or_boss = True
            for m in getattr(game, "monsters", []):
                if getattr(m, "boss", False) or getattr(m, "is_boss", False):
                    is_elite_or_boss = True
        if is_elite_or_boss:
            self.owner.energy_master += 1
            self._bonus = True

    def on_victory(self, player: "Player") -> None:
        if self._bonus:
            player.energy_master -= 1
            self._bonus = False


class SneckoEye(AbstractRelic):
    relic_id = "SneckoEye"
    name = "Snecko Eye"
    rarity = CardRarity.RARE

    def on_equip(self, player: "Player") -> None:
        player.game_hand_size += 2

    # NOTE: In the real game Snecko Eye also applies Confusion (random card
    # costs each turn). This environment has no Confusion power; the +2 hand
    # size below is the only deterministic effect captured here.
    def at_battle_start(self) -> None:
        pass


class SacredBark(AbstractRelic):
    relic_id = "SacredBark"
    name = "Sacred Bark"
    rarity = CardRarity.RARE


class BlackBlood(AbstractRelic):
    relic_id = "BlackBlood"
    name = "Black Blood"
    rarity = CardRarity.RARE

    def on_victory(self, player: "Player") -> None:
        if player.current_hp > 0:
            player.heal(12)


class RingOfTheSerpent(AbstractRelic):
    relic_id = "RingOfTheSerpent"
    name = "Ring of the Serpent"
    rarity = CardRarity.RARE

    def on_equip(self, player: "Player") -> None:
        player.game_hand_size += 1


class Girya(AbstractRelic):
    relic_id = "Girya"
    name = "Girya"
    rarity = CardRarity.RARE

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0  # number of lifts used (strength gained)

    def at_battle_start(self) -> None:
        if self._counter != 0:
            from .powers import StrengthPower
            self.owner.add_power(StrengthPower(self.owner, self._counter))

    def on_rest(self) -> None:
        # Girya offers a "lift" option at rest; auto-apply if not maxed.
        if self._counter < 3:
            self._counter += 1


class Mango(AbstractRelic):
    relic_id = "Mango"
    name = "Mango"
    rarity = CardRarity.RARE

    def on_equip(self, player: "Player") -> None:
        player.max_hp += 14


class Pear(AbstractRelic):
    relic_id = "Pear"
    name = "Pear"
    rarity = CardRarity.UNCOMMON

    def on_equip(self, player: "Player") -> None:
        player.max_hp += 10


class Waffle(AbstractRelic):
    relic_id = "Waffle"
    name = "Lee's Waffle"
    rarity = CardRarity.RARE

    def on_equip(self, player: "Player") -> None:
        player.max_hp += 7
        player.current_hp = player.max_hp


class Feather(AbstractRelic):
    relic_id = "Feather"
    name = "Eternal Feather"
    rarity = CardRarity.UNCOMMON

    def on_enter_rest_room(self) -> None:
        amount = len(self.owner.master_deck) // 5 * 3
        if amount > 0:
            self.owner.heal(amount)


class MeatOnTheBone(AbstractRelic):
    relic_id = "MeatOnTheBone"
    name = "Meat on the Bone"
    rarity = CardRarity.UNCOMMON

    def on_victory(self, player: "Player") -> None:
        if 0 < player.current_hp <= player.max_hp // 2:
            player.heal(12)


class RegalPillow(AbstractRelic):
    relic_id = "RegalPillow"
    name = "Regal Pillow"
    rarity = CardRarity.COMMON


# ------------------- Shop / event / boss relics -------------------

class OldCoin(AbstractRelic):
    relic_id = "OldCoin"
    name = "Old Coin"
    rarity = CardRarity.COMMON

    def on_equip(self, player: "Player") -> None:
        player.gold += 300


class MawBank(AbstractRelic):
    relic_id = "MawBank"
    name = "Maw Bank"
    rarity = CardRarity.COMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._flag = True  # already banked before first combat

    def on_enter_rest_room(self) -> None:
        # visiting a shop resets the ability to bank gold before the next combat
        self._flag = False


class TinyHouse(AbstractRelic):
    relic_id = "TinyHouse"
    name = "Tiny House"
    rarity = CardRarity.RARE

    def on_equip(self, player: "Player") -> None:
        player.max_hp += 5
        player.current_hp += 5
        player.potion_slots += 1
        player.gold += 50


class Matryoshka(AbstractRelic):
    relic_id = "Matryoshka"
    name = "Matryoshka"
    rarity = CardRarity.UNCOMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0


class TinyChest(AbstractRelic):
    relic_id = "TinyChest"
    name = "Tiny Chest"
    rarity = CardRarity.COMMON


class Shovel(AbstractRelic):
    relic_id = "Shovel"
    name = "Shovel"
    rarity = CardRarity.RARE

    def on_rest(self) -> None:
        self.owner.gold += 0  # approximated; real game offers a dig option at rest


class PeacePipe(AbstractRelic):
    relic_id = "PeacePipe"
    name = "Peace Pipe"
    rarity = CardRarity.RARE

    def on_rest(self) -> None:
        self.owner.gold += 0  # approximated; offers "remove a card" option at rest


class SingingBowl(AbstractRelic):
    relic_id = "SingingBowl"
    name = "Singing Bowl"
    rarity = CardRarity.RARE

    def on_skip_card_reward(self) -> None:
        self.owner.max_hp += 2


class MealTicket(AbstractRelic):
    relic_id = "MealTicket"
    name = "Meal Ticket"
    rarity = CardRarity.COMMON

    def on_enter_rest_room(self) -> None:
        self.owner.heal(15)


class SsserpentHead(AbstractRelic):
    relic_id = "SsserpentHead"
    name = "Ssserpent Head"
    rarity = CardRarity.SPECIAL


class SpiritPoop(AbstractRelic):
    relic_id = "SpiritPoop"
    name = "Spirit Poop"
    rarity = CardRarity.SPECIAL

    def on_equip(self, player: "Player") -> None:
        player.gold += 1


class JuzuBracelet(AbstractRelic):
    relic_id = "JuzuBracelet"
    name = "Juzu Bracelet"
    rarity = CardRarity.COMMON


class WingBoots(AbstractRelic):
    relic_id = "WingBoots"
    name = "Wing Boots"
    rarity = CardRarity.UNCOMMON


class PrayerWheel(AbstractRelic):
    relic_id = "PrayerWheel"
    name = "Prayer Wheel"
    rarity = CardRarity.UNCOMMON


class QuestionCard(AbstractRelic):
    relic_id = "QuestionCard"
    name = "Question Card"
    rarity = CardRarity.RARE


class Orrery(AbstractRelic):
    relic_id = "Orrery"
    name = "Orrery"
    rarity = CardRarity.RARE

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._used = False


class PotionBelt(AbstractRelic):
    relic_id = "PotionBelt"
    name = "Potion Belt"
    rarity = CardRarity.COMMON

    def on_equip(self, player: "Player") -> None:
        player.potion_slots += 2


class GoldenEye(AbstractRelic):
    relic_id = "GoldenEye"
    name = "Golden Eye"
    rarity = CardRarity.UNCOMMON


class Melange(AbstractRelic):
    relic_id = "Melange"
    name = "Melange"
    rarity = CardRarity.SPECIAL

    def at_turn_start(self) -> None:
        # See the top card of the draw pile every turn (purely informational;
        # the environment already exposes the draw pile).
        pass


class ToyOrnithopter(AbstractRelic):
    relic_id = "ToyOrnithopter"
    name = "Toy Ornithopter"
    rarity = CardRarity.COMMON

    def on_use_potion(self, potion) -> None:
        self.owner.heal(5)


# ------------------- Combat relics -------------------

class ChampionBelt(AbstractRelic):
    relic_id = "ChampionBelt"
    name = "Champion Belt"
    rarity = CardRarity.RARE

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        from .powers import VulnerablePower
        if target is not None and card.type == CardType.ATTACK:
            if target.has_power("Vulnerable"):
                target.add_power(VulnerablePower(target, 1))


class CharonsAshes(AbstractRelic):
    relic_id = "CharonsAshes"
    name = "Charon's Ashes"
    rarity = CardRarity.RARE

    def on_card_exhausted(self) -> None:
        from .game import deal_damage_to_all
        deal_damage_to_all(self.owner, 3)


class DeadBranch(AbstractRelic):
    relic_id = "DeadBranch"
    name = "Dead Branch"
    rarity = CardRarity.RARE

    def on_card_exhausted(self) -> None:
        # add a random card to hand; approximated by drawing 1 if possible
        from .game import draw_cards
        draw_cards(self.owner, 1)


class StrangeSpoon(AbstractRelic):
    relic_id = "StrangeSpoon"
    name = "Strange Spoon"
    rarity = CardRarity.COMMON

    # NOTE: 50% chance to NOT exhaust. Deterministic approximation: never exhaust.
    def on_should_exhaust(self, card) -> bool:
        return False


class IceCream(AbstractRelic):
    relic_id = "IceCream"
    name = "Ice Cream"
    rarity = CardRarity.RARE

    # Energy retained between turns. The environment's start_turn resets
    # energy to energy_master; Ice Cream means we should NOT reset. Handled
    # by flagging the player so start_turn leaves leftover energy intact.
    def on_equip(self, player: "Player") -> None:
        player._retain_energy = True


class ClockworkSouvenir(AbstractRelic):
    relic_id = "ClockworkSouvenir"
    name = "Clockwork Souvenir"
    rarity = CardRarity.UNCOMMON

    def at_battle_start(self) -> None:
        # Gain 1 Artifact. This env has no Artifact power (negates next
        # debuff), so approximated as a Buffer power (negates next HP loss).
        from .powers import BufferPower
        self.owner.add_power(BufferPower(self.owner, 1))


class Ginger(AbstractRelic):
    relic_id = "Ginger"
    name = "Ginger"
    rarity = CardRarity.RARE

    # Immune to Weakened. Not modeled (env only applies Weak via specific
    # powers); no-op.


class Turnip(AbstractRelic):
    relic_id = "Turnip"
    name = "Turnip"
    rarity = CardRarity.RARE
    # Immune to Frail. Not modeled; no-op.


class SneckoSkull(AbstractRelic):
    relic_id = "SneckoSkull"
    name = "Snecko Skull"
    rarity = CardRarity.UNCOMMON

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        if target is not None and card.type == CardType.SKILL:
            from .powers import PoisonPower
            if target.has_power("Poison"):
                target.add_power(PoisonPower(target, 1, self.owner))


class Torii(AbstractRelic):
    relic_id = "Torii"
    name = "Torii"
    rarity = CardRarity.RARE

    def on_attacked(self, source, damage: int) -> int:
        if 0 < damage < 5:
            return 1
        return damage


class TungstenRod(AbstractRelic):
    relic_id = "TungstenRod"
    name = "Tungsten Rod"
    rarity = CardRarity.RARE

    def on_attacked(self, source, damage: int) -> int:
        if damage > 0:
            return damage - 1
        return damage


class OddMushroom(AbstractRelic):
    relic_id = "OddMushroom"
    name = "Odd Mushroom"
    rarity = CardRarity.SPECIAL

    def on_attacked(self, source, damage: int) -> int:
        if damage > 0:
            return int(damage * 0.75)
        return damage


class PaperCrane(AbstractRelic):
    relic_id = "PaperCrane"
    name = "Paper Crane"
    rarity = CardRarity.UNCOMMON

    # Enemies with Weakened deal 40% less. Approximated on_attacked when the
    # SOURCE is Weakened (source is the enemy here).
    def on_attacked(self, source, damage: int) -> int:
        if source is not None and source.has_power("Weakened"):
            return int(damage * 0.6)
        return damage


class PaperFrog(AbstractRelic):
    relic_id = "PaperFrog"
    name = "Paper Frog"
    rarity = CardRarity.UNCOMMON

    # Enemies with Vulnerable take 75% MORE. Approximated on_attack.
    def on_attack(self, source, target, damage: int) -> int:
        if target is not None and target.has_power("Vulnerable"):
            return int(damage * 1.75)
        return damage


class HandDrill(AbstractRelic):
    relic_id = "HandDrill"
    name = "Hand Drill"
    rarity = CardRarity.UNCOMMON

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        if target is not None and card.type == CardType.ATTACK:
            if target.has_power("Block") or target.current_block > 0:
                target.current_block = 0


class ToxicEgg2(AbstractRelic):
    relic_id = "ToxicEgg2"
    name = "Toxic Egg 2"
    rarity = CardRarity.RARE

    # Skills are upgraded when obtained; approximated by no-op here.


class BottledFlame(AbstractRelic):
    relic_id = "BottledFlame"
    name = "Bottled Flame"
    rarity = CardRarity.UNCOMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._card = None  # specific card set at equip time


class BottledLightning(AbstractRelic):
    relic_id = "BottledLightning"
    name = "Bottled Lightning"
    rarity = CardRarity.UNCOMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._card = None


class BottledTornado(AbstractRelic):
    relic_id = "BottledTornado"
    name = "Bottled Tornado"
    rarity = CardRarity.UNCOMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._card = None


class ChemicalX(AbstractRelic):
    relic_id = "ChemicalX"
    name = "Chemical X"
    rarity = CardRarity.RARE

    # X-cost cards get +2. No X-cost support in this env; no-op.


class DuVuDoll(AbstractRelic):
    relic_id = "DuVuDoll"
    name = "Du-Vu Doll"
    rarity = CardRarity.RARE

    def at_battle_start(self) -> None:
        from .card import CardType
        from .powers import StrengthPower
        curses = sum(1 for c in self.owner.master_deck if c.type == CardType.CURSE)
        if curses > 0:
            self.owner.add_power(StrengthPower(self.owner, curses))


class DarkstonePeriapt(AbstractRelic):
    relic_id = "DarkstonePeriapt"
    name = "Darkstone Periapt"
    rarity = CardRarity.COMMON

    def on_obtain_curse(self) -> None:
        self.owner.max_hp += 6


class Omamori(AbstractRelic):
    relic_id = "Omamori"
    name = "Omamori"
    rarity = CardRarity.UNCOMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._charges = 2


class TheSpecimen(AbstractRelic):
    relic_id = "TheSpecimen"
    name = "The Specimen"
    rarity = CardRarity.RARE

    def on_monster_death(self, monster) -> None:
        from .powers import PoisonPower
        if monster.has_power("Poison"):
            p = monster.get_power("Poison")
            for m in self.owner.game.alive_monsters():
                m.add_power(PoisonPower(m, p.amount, self.owner))


class GremlinHorn(AbstractRelic):
    relic_id = "GremlinHorn"
    name = "Gremlin Horn"
    rarity = CardRarity.UNCOMMON

    def on_monster_death(self, monster) -> None:
        from .game import gain_energy, draw_cards
        gain_energy(self.owner, 1)
        draw_cards(self.owner, 1)


class IncenseBurner(AbstractRelic):
    relic_id = "IncenseBurner"
    name = "Incense Burner"
    rarity = CardRarity.RARE

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0

    def at_turn_start(self) -> None:
        self._counter += 1
        if self._counter == 6:
            self._counter = 0
            from .powers import IntangiblePlayerPower
            self.owner.add_power(IntangiblePlayerPower(self.owner, 1))


class HornCleat(AbstractRelic):
    relic_id = "HornCleat"
    name = "Horn Cleat"
    rarity = CardRarity.UNCOMMON

    def at_turn_start(self) -> None:
        if self.owner.turn == 2:
            from .game import gain_block
            gain_block(self.owner, 14)


class StoneCalendar(AbstractRelic):
    relic_id = "StoneCalendar"
    name = "Stone Calendar"
    rarity = CardRarity.RARE

    def at_turn_start(self) -> None:
        if self.owner.turn == 7:
            from .game import lose_hp
            for m in self.owner.game.alive_monsters():
                lose_hp(m, 52)


class ThreadAndNeedle(AbstractRelic):
    relic_id = "ThreadAndNeedle"
    name = "Thread and Needle"
    rarity = CardRarity.RARE

    def at_battle_start(self) -> None:
        from .powers import PlatedArmorPower
        self.owner.add_power(PlatedArmorPower(self.owner, 4))


class TeardropLocket(AbstractRelic):
    relic_id = "TeardropLocket"
    name = "Teardrop Locket"
    rarity = CardRarity.UNCOMMON

    # Real effect: start combat in "Calm" (Watcher stance). This env has no
    # stance system; approximated by starting combat with 1 Strength.
    def at_battle_start(self) -> None:
        from .powers import StrengthPower
        self.owner.add_power(StrengthPower(self.owner, 1))


class TwistedFunnel(AbstractRelic):
    relic_id = "TwistedFunnel"
    name = "Twisted Funnel"
    rarity = CardRarity.UNCOMMON

    def at_battle_start(self) -> None:
        from .powers import PoisonPower
        for m in self.owner.game.alive_monsters():
            m.add_power(PoisonPower(m, 4, self.owner))


class MutagenicStrength(AbstractRelic):
    relic_id = "MutagenicStrength"
    name = "Mutagenic Strength"
    rarity = CardRarity.SPECIAL

    def at_battle_start(self) -> None:
        from .powers import StrengthPower, DexterityPower
        self.owner.add_power(StrengthPower(self.owner, 3))
        self.owner.add_power(DexterityPower(self.owner, -3))


class NlothsGift(AbstractRelic):
    relic_id = "NlothsGift"
    name = "Nloth's Gift"
    rarity = CardRarity.SPECIAL

    def at_battle_start(self) -> None:
        from .powers import StrengthPower
        self.owner.add_power(StrengthPower(self.owner, 1))


class RedSkull(AbstractRelic):
    relic_id = "RedSkull"
    name = "Red Skull"
    rarity = CardRarity.RARE

    def at_turn_start(self) -> None:
        if self.owner.current_hp <= int(self.owner.max_hp * 0.5):
            from .powers import StrengthPower
            self.owner.add_power(StrengthPower(self.owner, 3))


class SelfFormingClay(AbstractRelic):
    relic_id = "SelfFormingClay"
    name = "Self-Forming Clay"
    rarity = CardRarity.UNCOMMON

    def on_attacked(self, source, damage: int) -> int:
        if damage > 0:
            self.owner.add_block(1)
        return damage


class ToughBandages(AbstractRelic):
    relic_id = "ToughBandages"
    name = "Tough Bandages"
    rarity = CardRarity.UNCOMMON

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        if card.type == CardType.SKILL:
            # Triggers on DISCARDING a skill; approximated on playing a skill.
            self.owner.add_block(3)


class Tingsha(AbstractRelic):
    relic_id = "Tingsha"
    name = "Tingsha"
    rarity = CardRarity.RARE

    def on_card_discarded(self) -> None:
        from .game import deal_damage_to_all
        deal_damage_to_all(self.owner, 3)


class WristBlade(AbstractRelic):
    relic_id = "WristBlade"
    name = "Wrist Blade"
    rarity = CardRarity.UNCOMMON

    # 0-1 cost Attacked doubled. Approximated via on_attack flag.
    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._last_card_cost = -1

    def on_play_card(self, card, target) -> None:
        self._last_card_cost = card.cost_for_turn

    def on_attack(self, source, target, damage: int) -> int:
        if 0 <= self._last_card_cost <= 1:
            return damage * 2
        return damage


class StrikeDummy(AbstractRelic):
    relic_id = "StrikeDummy"
    name = "Strike Dummy"
    rarity = CardRarity.UNCOMMON

    # +1 damage to "Strike" cards. Approximated via on_attack with name check.
    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._current_card_name = ""

    def on_play_card(self, card, target) -> None:
        self._current_card_name = card.name

    def on_attack(self, source, target, damage: int) -> int:
        if "Strike" in self._current_card_name:
            return damage + 1
        return damage


class PenNib(AbstractRelic):
    relic_id = "PenNib"
    name = "Pen Nib"
    rarity = CardRarity.COMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        if card.type == CardType.ATTACK:
            self._counter += 1

    def on_attack(self, source, target, damage: int) -> int:
        if self._counter == 10:
            self._counter = 0
            return damage * 2
        return damage


class OrnamentalFan(AbstractRelic):
    relic_id = "OrnamentalFan"
    name = "Ornamental Fan"
    rarity = CardRarity.UNCOMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0

    def at_turn_start(self) -> None:
        self._counter = 0

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        if card.type == CardType.ATTACK:
            self._counter += 1
            if self._counter % 3 == 0:
                self._counter = 0
                self.owner.add_block(4)


class LetterOpener(AbstractRelic):
    relic_id = "LetterOpener"
    name = "Letter Opener"
    rarity = CardRarity.UNCOMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0

    def at_turn_start(self) -> None:
        self._counter = 0

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        if card.type == CardType.SKILL:
            self._counter += 1
            if self._counter % 3 == 0:
                from .game import deal_damage_to_all
                deal_damage_to_all(self.owner, 5)


class Sundial(AbstractRelic):
    relic_id = "Sundial"
    name = "Sundial"
    rarity = CardRarity.UNCOMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0

    def on_shuffle(self) -> None:
        self._counter += 1
        if self._counter % 3 == 0:
            from .game import gain_energy
            gain_energy(self.owner, 2)


class UnceasingTop(AbstractRelic):
    relic_id = "UnceasingTop"
    name = "Unceasing Top"
    rarity = CardRarity.RARE

    def at_turn_start(self) -> None:
        if not self.owner.hand:
            from .game import draw_cards
            draw_cards(self.owner, 1)


class Pocketwatch(AbstractRelic):
    relic_id = "Pocketwatch"
    name = "Pocketwatch"
    rarity = CardRarity.UNCOMMON

    def at_turn_start(self) -> None:
        if self.owner.turn % 2 == 1:
            from .game import draw_cards
            draw_cards(self.owner, 3)


class GamblingChip(AbstractRelic):
    relic_id = "GamblingChip"
    name = "Gambling Chip"
    rarity = CardRarity.RARE

    # Real effect: at combat start, discard any number of cards and redraw.
    # Deterministic approximation: the battle-start draw is already handled by
    # the environment; no additional action taken here.


class Toolbox(AbstractRelic):
    relic_id = "Toolbox"
    name = "Toolbox"
    rarity = CardRarity.SPECIAL

    def at_battle_start(self) -> None:
        # Add a random colorless card; approximated by drawing 1.
        from .game import draw_cards
        draw_cards(self.owner, 1)


class Enchiridion(AbstractRelic):
    relic_id = "Enchiridion"
    name = "Enchiridion"
    rarity = CardRarity.SPECIAL

    def at_battle_start(self) -> None:
        from .game import draw_cards
        draw_cards(self.owner, 1)


class NilrysCodex(AbstractRelic):
    relic_id = "NilrysCodex"
    name = "Nilry's Codex"
    rarity = CardRarity.SPECIAL


class NinjaScroll(AbstractRelic):
    relic_id = "NinjaScroll"
    name = "Ninja Scroll"
    rarity = CardRarity.SPECIAL

    def at_battle_start(self) -> None:
        from .game import draw_cards
        draw_cards(self.owner, 3)


class Necronomicon(AbstractRelic):
    relic_id = "Necronomicon"
    name = "Necronomicon"
    rarity = CardRarity.SPECIAL

    # Real effect: the first 2-cost Attack card each turn is played twice.
    # Approximated by dealing the attack's damage a second time when a card
    # with cost 2 is played.
    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._triggered_this_turn = False

    def at_turn_start(self) -> None:
        self._triggered_this_turn = False

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        if (not self._triggered_this_turn and card.type == CardType.ATTACK
                and card.cost_for_turn == 2):
            self._triggered_this_turn = True
            if card.base_damage >= 0 and target is not None:
                from .game import deal_damage
                deal_damage(self.owner, target, card.damage)


class MummifiedHand(AbstractRelic):
    relic_id = "MummifiedHand"
    name = "Mummified Hand"
    rarity = CardRarity.UNCOMMON

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        if card.type == CardType.POWER:
            for c in self.owner.hand:
                if (not c.free_to_play_once
                        and c.type not in (CardType.STATUS, CardType.CURSE)):
                    c.free_to_play_once = True
                    break


class MedicalKit(AbstractRelic):
    relic_id = "MedicalKit"
    name = "Medical Kit"
    rarity = CardRarity.UNCOMMON

    # Status cards can be played to exhaust them. This env does not model
    # status cards in hand; no-op.


class Abacus(AbstractRelic):
    relic_id = "TheAbacus"
    name = "Abacus"
    rarity = CardRarity.RARE

    # Base game: gain 6 Block whenever you shuffle your draw pile. This env's
    # Player.draw() reshuffles discard into draw implicitly; approximated by
    # no-op since shuffling is not exposed as a discrete event.


class AncientTeaSet(AbstractRelic):
    relic_id = "AncientTeaSet"
    name = "Ancient Tea Set"
    rarity = CardRarity.COMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        # -2 = charged (rested at a campfire), -1 = uncharged/used
        self._counter = -1
        self._first_turn = True

    def at_battle_start(self) -> None:
        self._first_turn = True

    def at_turn_start(self) -> None:
        from .game import gain_energy
        if self._first_turn:
            if self._counter == -2:
                self._counter = -1
                gain_energy(self.owner, 2)
            self._first_turn = False

    def on_enter_rest_room(self) -> None:
        self._counter = -2


class ArtOfWar(AbstractRelic):
    relic_id = "ArtOfWar"
    name = "Art of War"
    rarity = CardRarity.COMMON

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._gain_energy_next = False
        self._first_turn = False

    def at_battle_start(self) -> None:
        self._first_turn = True
        self._gain_energy_next = True

    def at_turn_start(self) -> None:
        from .game import gain_energy
        if self._gain_energy_next and not self._first_turn:
            gain_energy(self.owner, 1)
        self._first_turn = False
        self._gain_energy_next = True

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        if card.type == CardType.ATTACK:
            self._gain_energy_next = False


class BirdFacedUrn(AbstractRelic):
    relic_id = "BirdFacedUrn"
    name = "Bird Faced Urn"
    rarity = CardRarity.RARE

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        if card.type == CardType.POWER:
            self.owner.heal(2)


class BloodyIdol(AbstractRelic):
    relic_id = "BloodyIdol"
    name = "Bloody Idol"
    rarity = CardRarity.SPECIAL

    def on_gain_gold(self, amount: int) -> int:
        self.owner.heal(5)
        return amount


class BlueCandle(AbstractRelic):
    relic_id = "BlueCandle"
    name = "Blue Candle"
    rarity = CardRarity.UNCOMMON

    # Curse cards can be played to exhaust them at the cost of 1 HP. This env
    # does not model curse cards in hand; no-op.


class Boot(AbstractRelic):
    relic_id = "Boot"
    name = "Boot"
    rarity = CardRarity.COMMON

    def on_attack(self, source, target, damage: int) -> int:
        # Unblockable/Thorns should not be boosted; approximated unconditionally.
        if 0 < damage < 5:
            return 5
        return damage


class Brimstone(AbstractRelic):
    relic_id = "Brimstone"
    name = "Brimstone"
    rarity = CardRarity.RARE

    def at_turn_start(self) -> None:
        from .powers import StrengthPower
        self.owner.add_power(StrengthPower(self.owner, 2))
        if self.owner.game is not None:
            for m in self.owner.game.alive_monsters():
                m.add_power(StrengthPower(m, 1))


class Calipers(AbstractRelic):
    relic_id = "Calipers"
    name = "Calipers"
    rarity = CardRarity.RARE

    # You lose 15 Block at end of turn instead of all of it. If this env's
    # player.apply_end_of_turn() resets block to zero, this needs a hook there;
    # approximated as no-op here (nothing to modify on the base class).


class CaptainsWheel(AbstractRelic):
    relic_id = "CaptainsWheel"
    name = "Captain's Wheel"
    rarity = CardRarity.RARE

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0  # turns elapsed without taking HP damage

    def at_battle_start(self) -> None:
        self._counter = 0

    def at_turn_start(self) -> None:
        self._counter += 1
        if self._counter >= 3:
            from .game import gain_block
            gain_block(self.owner, 18)
            self._counter = -1  # spent for this battle

    def on_attacked(self, source, damage: int) -> int:
        if damage > 0 and self._counter >= 0:
            self._counter = 0  # reset the count on taking HP damage
        return damage


class Cauldron(AbstractRelic):
    relic_id = "Cauldron"
    name = "Cauldron"
    rarity = CardRarity.RARE

    # On equip: brew 5 random potions into combat rewards; this env's shop
    # reward pipeline is not modeled here. no-op.


class CeramicFish(AbstractRelic):
    relic_id = "CeramicFish"
    name = "Ceramic Fish"
    rarity = CardRarity.COMMON

    # Gain 9 gold whenever you add a card to your deck (onObtainCard). No card
    # acquisition hook on AbstractRelic; approximated by no-op.


class CloakClasp(AbstractRelic):
    relic_id = "CloakClasp"
    name = "Cloak Clasp"
    rarity = CardRarity.RARE

    def at_turn_end(self) -> None:
        from .game import gain_block
        hand_size = len(self.owner.hand)
        if hand_size > 0:
            gain_block(self.owner, hand_size)


class Courier(AbstractRelic):
    relic_id = "TheCourier"
    name = "The Courier"
    rarity = CardRarity.UNCOMMON

    # 20% shop discount; approximates shop system, no generic gold hook. no-op.


class Damaru(AbstractRelic):
    relic_id = "Damaru"
    name = "Damaru"
    rarity = CardRarity.COMMON

    def at_turn_start(self) -> None:
        pass
        # Gains 1 Mantra per turn; no mantra/stance system in this env. no-op.


class DataDisk(AbstractRelic):
    relic_id = "DataDisk"
    name = "Data Disk"
    rarity = CardRarity.COMMON

    def at_battle_start(self) -> None:
        pass
        # +1 Focus; no orb/focus system in this env. no-op.


class DiscerningMonocle(AbstractRelic):
    relic_id = "DiscerningMonocle"
    name = "Discerning Monocle"
    rarity = CardRarity.UNCOMMON

    # 20% shop discount; no generic shop gold hook. no-op.


class DollysMirror(AbstractRelic):
    relic_id = "DollysMirror"
    name = "Dolly's Mirror"
    rarity = CardRarity.RARE

    # On equip: duplicate any card in your deck. Requires a card-selection UI;
    # approximated as no-op.


class Duality(AbstractRelic):
    relic_id = "Duality"
    name = "Duality"
    rarity = CardRarity.UNCOMMON

    def on_play_card(self, card, target) -> None:
        from .card import CardType
        if card.type == CardType.ATTACK:
            # +1 Dexterity until end of turn.
            from .powers import DexterityPower
            self.owner.add_power(DexterityPower(self.owner, 1))


class EmotionChip(AbstractRelic):
    relic_id = "EmotionChip"
    name = "Emotion Chip"
    rarity = CardRarity.RARE

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._triggered = False  # HP lost last turn

    def at_turn_start(self) -> None:
        if self._triggered:
            self._triggered = False
            # Trigger a random orbs' passive once more; no orb system. no-op.

    def on_attacked(self, source, damage: int) -> int:
        if damage > 0:
            self._triggered = True
        return damage


class FrozenEye(AbstractRelic):
    relic_id = "FrozenEye"
    name = "Frozen Eye"
    rarity = CardRarity.RARE

    # Allows viewing draw pile order; informational UI, no state effect. no-op.


class GoldenIdol(AbstractRelic):
    relic_id = "GoldenIdol"
    name = "Golden Idol"
    rarity = CardRarity.SPECIAL

    def on_gain_gold(self, amount: int) -> int:
        # +25% gold from all sources (multiplicative).
        return int(amount * 1.25)


class GremlinMask(AbstractRelic):
    relic_id = "GremlinMask"
    name = "Gremlin Mask"
    rarity = CardRarity.SPECIAL

    def at_battle_start(self) -> None:
        # Start each combat Weak (1). No Weak modelling? Weak IS modelled.
        from .powers import WeakPower
        self.owner.add_power(WeakPower(self.owner, 1))


class HolyWater(AbstractRelic):
    relic_id = "HolyWater"
    name = "Holy Water"
    rarity = CardRarity.RARE

    def at_battle_start(self) -> None:
        pass
        # Replaces Pure Water: add 3 Miracle (0-cost energy) cards at battle start.
        # No Miracle card modelling; no-op to avoid distorting energy economy.


class Inserter(AbstractRelic):
    relic_id = "Inserter"
    name = "Inserter"
    rarity = CardRarity.RARE

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 0

    def at_turn_start(self) -> None:
        self._counter += 1
        if self._counter == 2:
            self._counter = 0
            # +1 max orb; no orb system. no-op.


class MagicFlower(AbstractRelic):
    relic_id = "MagicFlower"
    name = "Magic Flower"
    rarity = CardRarity.RARE

    def on_player_heal(self, amount: int) -> int:
        # +50% healing during combat (rounded). Approximated unconditionally.
        return int(amount * 1.5)


class MarkOfTheBloom(AbstractRelic):
    relic_id = "MarkOfTheBloom"
    name = "Mark of the Bloom"
    rarity = CardRarity.SPECIAL

    def on_player_heal(self, amount: int) -> int:
        # You can no longer heal.
        return 0


class MoltenEgg2(AbstractRelic):
    relic_id = "MoltenEgg2"
    name = "Molten Egg 2"
    rarity = CardRarity.UNCOMMON

    # Attacks obtained are automatically upgraded. No card-obtain upgrade hook;
    # see MoltenEgg (ToxicEgg2) above. no-op.


class NeowsLament(AbstractRelic):
    relic_id = "NeowsLament"
    name = "Neow's Lament"
    rarity = CardRarity.SPECIAL

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 3

    def at_battle_start(self) -> None:
        if self._counter > 0:
            self._counter -= 1
            if self.owner.game is not None:
                for m in self.owner.game.alive_monsters():
                    # First 3 combats: enemies start with 1 HP.
                    m.current_hp = 1


class NlothsMask(AbstractRelic):
    relic_id = "NlothsMask"
    name = "N'loth's Mask"
    rarity = CardRarity.SPECIAL

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._counter = 1

    # Next non-boss chest is empty; chest-reward manipulation not modelled. no-op.


class NuclearBattery(AbstractRelic):
    relic_id = "NuclearBattery"
    name = "Nuclear Battery"
    rarity = CardRarity.RARE

    def at_battle_start(self) -> None:
        pass
        # Channel 1 Plasma orb at battle start; no orb system. no-op.


class Pantograph(AbstractRelic):
    relic_id = "Pantograph"
    name = "Pantograph"
    rarity = CardRarity.UNCOMMON

    def at_battle_start(self) -> None:
        game = self.owner.game
        if game is not None and any(getattr(m, "is_boss", False) for m in game.alive_monsters()):
            self.owner.heal(25)


class PrismaticShard(AbstractRelic):
    relic_id = "PrismaticShard"
    name = "Prismatic Shard"
    rarity = CardRarity.RARE

    def on_equip(self, player: "Player") -> None:
        pass
        # Enables cross-class cards and orbs; card-pool handled at reward gen. no-op.


class RunicCapacitor(AbstractRelic):
    relic_id = "RunicCapacitor"
    name = "Runic Capacitor"
    rarity = CardRarity.RARE

    def __init__(self, owner: "Player"):
        super().__init__(owner)
        self._first_turn = True

    def at_battle_start(self) -> None:
        self._first_turn = True

    def at_turn_start(self) -> None:
        if self._first_turn:
            self._first_turn = False
            # +3 max orb slots; no orb system. no-op.


class RunicCube(AbstractRelic):
    relic_id = "RunicCube"
    name = "Runic Cube"
    rarity = CardRarity.RARE

    def on_attacked(self, source, damage: int) -> int:
        if damage > 0:
            from .game import draw_cards
            draw_cards(self.owner, 1)
        return damage


class Sling(AbstractRelic):
    relic_id = "Sling"
    name = "Sling"
    rarity = CardRarity.RARE

    def at_battle_start(self) -> None:
        game = self.owner.game
        if game is not None and getattr(game, "elite", False):
            from .powers import StrengthPower
            self.owner.add_power(StrengthPower(self.owner, 2))


class SnakeRing(AbstractRelic):
    relic_id = "SnakeRing"
    name = "Ring of the Snake"
    rarity = CardRarity.SPECIAL

    def at_battle_start(self) -> None:
        from .game import draw_cards
        draw_cards(self.owner, 2)


class SymbioticVirus(AbstractRelic):
    relic_id = "SymbioticVirus"
    name = "Symbiotic Virus"
    rarity = CardRarity.UNCOMMON

    def at_battle_start(self) -> None:
        pass
        # Channel 1 Dark orb; no orb system. no-op.


class VioletLotus(AbstractRelic):
    relic_id = "VioletLotus"
    name = "Violet Lotus"
    rarity = CardRarity.RARE

    # +1 energy when you exit Calm stance; no stance system. no-op.


class WarpedTongs(AbstractRelic):
    relic_id = "WarpedTongs"
    name = "Warped Tongs"
    rarity = CardRarity.SPECIAL

    def at_turn_start(self) -> None:
        pass
        # Upgrade a random card at the start of each turn. Requires card.upgrade()
        # support; no-op (no card model mutation here).


class WhiteBeast(AbstractRelic):
    relic_id = "WhiteBeast"
    name = "White Beast Statue"
    rarity = CardRarity.UNCOMMON

    # Potions always drop from combat; reward-generation concern. no-op.


class FrozenEgg2(AbstractRelic):
    relic_id = "FrozenEgg2"
    name = "Frozen Egg 2"
    rarity = CardRarity.UNCOMMON

    # Powers obtained are automatically upgraded; see ToxicEgg2. no-op.


RELIC_REGISTRY = {
    cls.relic_id: cls
    for cls in [BurningBlood, Vajra, Akabeko, Anchor, BagOfPreparation,
                BagOfMarbles, OddlySmoothStone, Lantern, BronzeScales,
                BloodVial, Strawberry, SmilingMask, PreservedInsect,
                Whetstone, WarPaint, Shuriken, Kunai, CentennialPuzzle,
                DreamCatcher, FossilizedHelix, LizardTail,
                InkBottle, Nunchaku, MercuryHourglass, Orichalcum, HappyFlower,
                CoffeeDripper,
                Sozu, Ectoplasm, PhilosopherStone, RunicPyramid, BustedCrown,
                FusionHammer, MarkOfPain, PandorasBox, VelvetChoker, CursedKey,
                Astrolabe, BlackStar, CallingBell, EmptyCage, TheCourier,
                MembershipCard, OrangePellets, RunicDome, SlaversCollar,
                SneckoEye, SacredBark, BlackBlood, RingOfTheSerpent, Girya,
                Mango, Pear, Waffle, Feather, MeatOnTheBone, RegalPillow,
                OldCoin, MawBank, TinyHouse, Matryoshka, TinyChest, Shovel,
                PeacePipe, SingingBowl, MealTicket, SsserpentHead, SpiritPoop,
                JuzuBracelet, WingBoots, PrayerWheel, QuestionCard, Orrery,
                PotionBelt, GoldenEye, Melange, ToyOrnithopter,
                ChampionBelt, CharonsAshes, DeadBranch, StrangeSpoon, IceCream,
                ClockworkSouvenir, Ginger, Turnip, SneckoSkull, Torii,
                TungstenRod, OddMushroom, PaperCrane, PaperFrog, HandDrill,
                ToxicEgg2, BottledFlame, BottledLightning, BottledTornado,
                ChemicalX, DuVuDoll, DarkstonePeriapt, Omamori, TheSpecimen,
                GremlinHorn, IncenseBurner, HornCleat, StoneCalendar,
                ThreadAndNeedle, TeardropLocket, TwistedFunnel, MutagenicStrength,
                NlothsGift, RedSkull, SelfFormingClay, ToughBandages, Tingsha,
                WristBlade, StrikeDummy, PenNib, OrnamentalFan, LetterOpener,
                Sundial, UnceasingTop, Pocketwatch, GamblingChip, Toolbox,
                Enchiridion, NilrysCodex, NinjaScroll, Necronomicon,
                MummifiedHand, MedicalKit,
                Abacus, AncientTeaSet, ArtOfWar, BirdFacedUrn, BloodyIdol,
                BlueCandle, Boot, Brimstone, Calipers, CaptainsWheel, Cauldron,
                CeramicFish, CloakClasp, Courier, Damaru, DataDisk,
                DiscerningMonocle, DollysMirror, Duality, EmotionChip,
                FrozenEye, GoldenIdol, GremlinMask, HolyWater, Inserter,
                MagicFlower, MarkOfTheBloom, MoltenEgg2, NeowsLament,
                NlothsMask, NuclearBattery, Pantograph, PrismaticShard,
                RunicCapacitor, RunicCube, Sling, SnakeRing, SymbioticVirus,
                VioletLotus, WarpedTongs, WhiteBeast, FrozenEgg2]
}


def create_relic(relic_id: str, owner: "Player") -> AbstractRelic:
    relic = RELIC_REGISTRY[relic_id](owner)
    relic.on_equip(owner)
    return relic
