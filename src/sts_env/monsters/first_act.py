"""Concrete monsters from the first act, with exact AI from decompiled source."""
from __future__ import annotations

import random

from sts_env.monster import AbstractMonster, Intent


class Cultist(AbstractMonster):
    monster_id = "Cultist"
    name = "Cultist"
    INCANTATION = 3
    DARK_STRIKE = 1

    def __init__(self, ascension: int = 0):
        hp = random.randint(48, 54) if ascension < 7 else random.randint(50, 56)
        super().__init__(hp)
        self.ascension = ascension
        self.ritual_amount = 4 if ascension >= 2 else 3
        self.attacks = [DamageInfoStub(6)]

    def use_pre_battle_action(self):
        pass

    def get_move(self, num):
        if self.first_move:
            self.first_move = False
            self.set_move(self.INCANTATION, Intent.BUFF)
            return
        self.set_move(self.DARK_STRIKE, Intent.ATTACK, 6)

    def take_turn(self):
        if self.next_move == self.INCANTATION:
            amount = self.ritual_amount + 1 if self.ascension >= 17 else self.ritual_amount
            self._add_power_ritual(amount)
        elif self.next_move == self.DARK_STRIKE:
            self._attack(6)

    def _add_power_ritual(self, amount):
        from ..powers import RitualPower
        self.add_power(RitualPower(self, amount, on_player=False))

    def _attack(self, dmg):
        from sts_env.monster import Intent
        from sts_env.game import monster_attack
        monster_attack(self, dmg)


class DamageInfoStub:
    """Minimal placeholder so `damage` list can hold attack values."""
    def __init__(self, base):
        self.base = base
        self.output = base


class GremlinNob(AbstractMonster):
    monster_id = "GremlinNob"
    name = "Gremlin Nob"
    is_elite = True
    BELLOW = 3
    SKULL_BASH = 2
    BULL_RUSH = 1

    def __init__(self, ascension: int = 0):
        hp = random.randint(82, 86) if ascension < 3 else random.randint(85, 90)
        super().__init__(hp)
        self.ascension = ascension
        self.rush_dmg = 16 if ascension >= 3 else 14
        self.bash_dmg = 8 if ascension >= 3 else 6
        self.angry_level = 3 if ascension >= 18 else 2
        self.used_bellow = False
        self.attacks = [DamageInfoStub(self.rush_dmg), DamageInfoStub(self.bash_dmg)]

    def use_pre_battle_action(self):
        pass

    def get_move(self, num):
        if not self.used_bellow:
            self.used_bellow = True
            self.set_move(self.BELLOW, Intent.BUFF)
            return
        if self.ascension >= 18:
            if not self.last_move(self.SKULL_BASH) and not self.last_move_before(self.SKULL_BASH):
                self.set_move(self.SKULL_BASH, Intent.ATTACK_DEBUFF, self.bash_dmg)
                return
            if self.last_two_moves(self.BULL_RUSH):
                self.set_move(self.SKULL_BASH, Intent.ATTACK_DEBUFF, self.bash_dmg)
            else:
                self.set_move(self.BULL_RUSH, Intent.ATTACK, self.rush_dmg)
        else:
            if num < 33:
                self.set_move(self.SKULL_BASH, Intent.ATTACK_DEBUFF, self.bash_dmg)
                return
            if self.last_two_moves(self.BULL_RUSH):
                self.set_move(self.SKULL_BASH, Intent.ATTACK_DEBUFF, self.bash_dmg)
            else:
                self.set_move(self.BULL_RUSH, Intent.ATTACK, self.rush_dmg)

    def take_turn(self):
        if self.next_move == self.BELLOW:
            from ..powers import AngerPower
            self.add_power(AngerPower(self, self.angry_level))
        elif self.next_move == self.SKULL_BASH:
            from ..game import monster_attack, apply_power_to
            monster_attack(self, self.bash_dmg)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Vulnerable", 2)
        elif self.next_move == self.BULL_RUSH:
            from ..game import monster_attack
            monster_attack(self, self.rush_dmg)


class JawWorm(AbstractMonster):
    monster_id = "JawWorm"
    name = "Jaw Worm"
    CHOMP = 1
    BELLOW = 2
    THRASH = 3

    def __init__(self, ascension: int = 0, hard_mode: bool = False):
        hp = random.randint(40, 44) if ascension < 7 else random.randint(42, 46)
        super().__init__(hp)
        self.ascension = ascension
        self.chomp_dmg = 12 if ascension >= 2 else 11
        self.thrash_dmg = 7
        self.thrash_block = 5
        self.bellow_str = 5 if ascension >= 17 else (4 if ascension >= 2 else 3)
        self.bellow_block = 9 if ascension >= 17 else 6
        self.hard_mode = hard_mode
        self.attacks = [DamageInfoStub(self.chomp_dmg), DamageInfoStub(self.thrash_dmg)]

    def use_pre_battle_action(self):
        if self.hard_mode:
            from ..powers import StrengthPower
            self.add_power(StrengthPower(self, self.bellow_str))
            self.add_block(self.bellow_block)

    def get_move(self, num):
        if self.first_move:
            self.first_move = False
            self.set_move(self.CHOMP, Intent.ATTACK, self.chomp_dmg)
            return
        if num < 25:
            if self.last_move(self.CHOMP):
                if random.random() < 0.5625:
                    self.set_move(self.BELLOW, Intent.DEFEND_BUFF)
                else:
                    self.set_move(self.THRASH, Intent.ATTACK_DEFEND, self.thrash_dmg)
            else:
                self.set_move(self.CHOMP, Intent.ATTACK, self.chomp_dmg)
        elif num < 55:
            if self.last_two_moves(self.THRASH):
                if random.random() < 0.357:
                    self.set_move(self.CHOMP, Intent.ATTACK, self.chomp_dmg)
                else:
                    self.set_move(self.BELLOW, Intent.DEFEND_BUFF)
            else:
                self.set_move(self.THRASH, Intent.ATTACK_DEFEND, self.thrash_dmg)
        elif self.last_move(self.BELLOW):
            if random.random() < 0.416:
                self.set_move(self.CHOMP, Intent.ATTACK, self.chomp_dmg)
            else:
                self.set_move(self.THRASH, Intent.ATTACK_DEFEND, self.thrash_dmg)
        else:
            self.set_move(self.BELLOW, Intent.DEFEND_BUFF)

    def take_turn(self):
        from ..game import monster_attack, gain_block, apply_power_to
        if self.next_move == self.CHOMP:
            monster_attack(self, self.chomp_dmg)
        elif self.next_move == self.BELLOW:
            gain_block(self, self.bellow_block)
            from ..powers import StrengthPower
            self.add_power(StrengthPower(self, self.bellow_str))
        elif self.next_move == self.THRASH:
            monster_attack(self, self.thrash_dmg)
            gain_block(self, self.thrash_block)


class LouseNormal(AbstractMonster):
    monster_id = "LouseNormal"
    name = "Red Louse"
    BITE = 3
    STRENGTHEN = 4

    def __init__(self, ascension: int = 0):
        hp = random.randint(10, 15) if ascension < 7 else random.randint(11, 16)
        super().__init__(hp)
        self.ascension = ascension
        self.bite_damage = random.randint(6, 8) if ascension >= 2 else random.randint(5, 7)
        self.attacks = [DamageInfoStub(self.bite_damage)]

    def use_pre_battle_action(self):
        from ..powers import CurlUpPower
        amt = random.randint(9, 12) if self.ascension >= 17 else (random.randint(4, 8) if self.ascension >= 7 else random.randint(3, 7))
        self.add_power(CurlUpPower(self, amt))

    def get_move(self, num):
        if self.ascension >= 17:
            if num < 25:
                if self.last_move(self.STRENGTHEN):
                    self.set_move(self.BITE, Intent.ATTACK, self.bite_damage)
                else:
                    self.set_move(self.STRENGTHEN, Intent.BUFF)
            elif self.last_two_moves(self.BITE):
                self.set_move(self.STRENGTHEN, Intent.BUFF)
            else:
                self.set_move(self.BITE, Intent.ATTACK, self.bite_damage)
        elif num < 25:
            if self.last_two_moves(self.STRENGTHEN):
                self.set_move(self.BITE, Intent.ATTACK, self.bite_damage)
            else:
                self.set_move(self.STRENGTHEN, Intent.BUFF)
        elif self.last_two_moves(self.BITE):
            self.set_move(self.STRENGTHEN, Intent.BUFF)
        else:
            self.set_move(self.BITE, Intent.ATTACK, self.bite_damage)

    def take_turn(self):
        from ..game import monster_attack, apply_power_to
        if self.next_move == self.BITE:
            monster_attack(self, self.bite_damage)
        elif self.next_move == self.STRENGTHEN:
            from ..powers import StrengthPower
            amt = 4 if self.ascension >= 17 else 3
            self.add_power(StrengthPower(self, amt))


class LouseDefensive(AbstractMonster):
    monster_id = "LouseDefensive"
    name = "Green Louse"
    BITE = 3
    WEAKEN = 4

    def __init__(self, ascension: int = 0):
        hp = random.randint(11, 17) if ascension < 7 else random.randint(12, 18)
        super().__init__(hp)
        self.ascension = ascension
        self.bite_damage = random.randint(6, 8) if ascension >= 2 else random.randint(5, 7)
        self.attacks = [DamageInfoStub(self.bite_damage)]

    def use_pre_battle_action(self):
        from ..powers import CurlUpPower
        amt = random.randint(9, 12) if self.ascension >= 17 else (random.randint(4, 8) if self.ascension >= 7 else random.randint(3, 7))
        self.add_power(CurlUpPower(self, amt))

    def get_move(self, num):
        if self.ascension >= 17:
            if num < 25:
                if self.last_move(self.WEAKEN):
                    self.set_move(self.BITE, Intent.ATTACK, self.bite_damage)
                else:
                    self.set_move(self.WEAKEN, Intent.DEBUFF)
            elif self.last_two_moves(self.BITE):
                self.set_move(self.WEAKEN, Intent.DEBUFF)
            else:
                self.set_move(self.BITE, Intent.ATTACK, self.bite_damage)
        elif num < 25:
            if self.last_two_moves(self.WEAKEN):
                self.set_move(self.BITE, Intent.ATTACK, self.bite_damage)
            else:
                self.set_move(self.WEAKEN, Intent.DEBUFF)
        elif self.last_two_moves(self.BITE):
            self.set_move(self.WEAKEN, Intent.DEBUFF)
        else:
            self.set_move(self.BITE, Intent.ATTACK, self.bite_damage)

    def take_turn(self):
        from ..game import monster_attack, apply_power_to
        if self.next_move == self.BITE:
            monster_attack(self, self.bite_damage)
        elif self.next_move == self.WEAKEN:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", 2)


MONSTER_REGISTRY = {
    "Cultist": Cultist,
    "GremlinNob": GremlinNob,
    "JawWorm": JawWorm,
    "LouseNormal": LouseNormal,
    "LouseDefensive": LouseDefensive,
}


def create_monster(monster_id: str, ascension: int = 0) -> AbstractMonster:
    return MONSTER_REGISTRY[monster_id](ascension)
