"""Additional first-act monsters: GremlinThief, GremlinWarrior, GremlinWizard,
Lagavulin (elite), ApologySlime — exact AI from decompiled source."""
from __future__ import annotations

import random

from sts_env.monster import AbstractMonster, Intent
from sts_env.game import monster_attack, gain_block, apply_power_to


class GremlinThief(AbstractMonster):
    monster_id = "GremlinThief"
    name = "Gremlin Thief"
    SNEAK = 1

    def __init__(self, ascension: int = 0):
        hp = random.randint(11, 15) if ascension >= 2 else random.randint(10, 14)
        super().__init__(hp)
        self.ascension = ascension
        self.thief_dmg = 9 if ascension >= 2 else 8

    def get_move(self, num):
        self.set_move(self.SNEAK, Intent.ATTACK, self.thief_dmg)

    def take_turn(self):
        monster_attack(self, self.thief_dmg)


class GremlinWarrior(AbstractMonster):
    monster_id = "GremlinWarrior"
    name = "Gremlin Warrior"
    SHIELD_BASH = 1

    def __init__(self, ascension: int = 0):
        hp = random.randint(21, 25) if ascension >= 2 else random.randint(20, 24)
        super().__init__(hp)
        self.ascension = ascension
        self.shield_bash_dmg = 6 if ascension >= 2 else 5
        self.block_amt = 8

    def get_move(self, num):
        if num < 60:
            self.set_move(self.SHIELD_BASH, Intent.ATTACK_DEFEND, self.shield_bash_dmg)
        else:
            self.set_move(self.SHIELD_BASH, Intent.ATTACK_DEFEND, self.shield_bash_dmg)

    def take_turn(self):
        monster_attack(self, self.shield_bash_dmg)
        gain_block(self, self.block_amt)


class GremlinWizard(AbstractMonster):
    monster_id = "GremlinWizard"
    name = "Gremlin Wizard"
    ULTRASLAM = 1
    SCRATCH = 2

    def __init__(self, ascension: int = 0):
        hp = random.randint(22, 26) if ascension >= 2 else random.randint(21, 25)
        super().__init__(hp)
        self.ascension = ascension
        self.ultraslam_dmg = 20 if ascension >= 2 else 18

    def get_move(self, num):
        # First turn: prepares (SCRATCH intent), then ultra slam
        self.set_move(self.SCRATCH, Intent.UNKNOWN)

    def take_turn(self):
        if self.next_move == self.SCRATCH:
            self.set_move(self.ULTRASLAM, Intent.ATTACK, self.ultraslam_dmg)
        elif self.next_move == self.ULTRASLAM:
            monster_attack(self, self.ultraslam_dmg)
            self.set_move(self.SCRATCH, Intent.UNKNOWN)


class Lagavulin(AbstractMonster):
    monster_id = "Lagavulin"
    name = "Lagavulin"
    is_elite = True
    ATTACK = 1
    ATTACK_DEBUFF = 3
    SLEEP = 5

    def __init__(self, ascension: int = 0):
        hp = random.randint(112, 115) if ascension >= 2 else random.randint(109, 111)
        super().__init__(hp)
        self.ascension = ascension
        self.attack_dmg = 18
        self.debuff = -1  # strength/dex reduction
        self.awakened = False

    def get_move(self, num):
        if not self.awakened:
            # Lagavulin sleeps for 3 turns then wakes
            self.set_move(self.SLEEP, Intent.SLEEP)
        elif num < 33:
            self.set_move(self.ATTACK, Intent.ATTACK, self.attack_dmg)
        elif num < 66:
            self.set_move(self.ATTACK_DEBUFF, Intent.ATTACK_DEBUFF, self.attack_dmg)
        else:
            self.set_move(self.ATTACK, Intent.ATTACK, self.attack_dmg)

    def take_turn(self):
        if self.next_move == self.SLEEP:
            self.awakened = True
            self.set_move(self.ATTACK, Intent.ATTACK, self.attack_dmg)
        elif self.next_move == self.ATTACK:
            monster_attack(self, self.attack_dmg)
        elif self.next_move == self.ATTACK_DEBUFF:
            monster_attack(self, self.attack_dmg)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Strength", -1)
                apply_power_to(self.game.player, self, "Dexterity", -1)


class ApologySlime(AbstractMonster):
    monster_id = "ApologySlime"
    name = "Apology Slime"
    TACKLE = 1

    def __init__(self, ascension: int = 0):
        hp = random.randint(8, 12)
        super().__init__(hp)
        self.ascension = ascension
        self.tackle_dmg = 5 if ascension >= 2 else 4

    def get_move(self, num):
        self.set_move(self.TACKLE, Intent.ATTACK, self.tackle_dmg)

    def take_turn(self):
        monster_attack(self, self.tackle_dmg)


FIRST_ACT_MISSING = {
    "GremlinThief": GremlinThief,
    "GremlinWarrior": GremlinWarrior,
    "GremlinWizard": GremlinWizard,
    "Lagavulin": Lagavulin,
    "ApologySlime": ApologySlime,
}
