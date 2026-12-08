"""More first-act monsters — exact AI from decompiled source."""
from __future__ import annotations

import random

from sts_env.monster import AbstractMonster, Intent
from sts_env.monsters.first_act import DamageInfoStub
from sts_env.game import monster_attack, gain_block, apply_power_to


class SlaverBlue(AbstractMonster):
    monster_id = "SlaverBlue"
    name = "Blue Slaver"
    STAB = 1
    RAKE = 4

    def __init__(self, ascension: int = 0):
        hp = random.randint(46, 50) if ascension < 7 else random.randint(48, 52)
        super().__init__(hp)
        self.ascension = ascension
        self.stab_dmg = 13 if ascension >= 2 else 12
        self.rake_dmg = 8 if ascension >= 2 else 7
        self.weak_amt = 2 if ascension >= 17 else 1

    def get_move(self, num):
        if num >= 40 and not self.last_two_moves(self.STAB):
            self.set_move(self.STAB, Intent.ATTACK, self.stab_dmg)
        else:
            if self.ascension >= 17:
                if not self.last_move(self.RAKE):
                    self.set_move(self.RAKE, Intent.ATTACK_DEBUFF, self.rake_dmg)
                else:
                    self.set_move(self.STAB, Intent.ATTACK, self.stab_dmg)
            else:
                if not self.last_two_moves(self.RAKE):
                    self.set_move(self.RAKE, Intent.ATTACK_DEBUFF, self.rake_dmg)
                else:
                    self.set_move(self.STAB, Intent.ATTACK, self.stab_dmg)

    def take_turn(self):
        if self.next_move == self.STAB:
            monster_attack(self, self.stab_dmg)
        elif self.next_move == self.RAKE:
            monster_attack(self, self.rake_dmg)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", self.weak_amt)


class SlaverRed(AbstractMonster):
    monster_id = "SlaverRed"
    name = "Red Slaver"
    STAB = 1
    ENTANGLE = 2
    SCRAPE = 3

    def __init__(self, ascension: int = 0):
        hp = random.randint(46, 50) if ascension < 7 else random.randint(48, 52)
        super().__init__(hp)
        self.ascension = ascension
        self.stab_dmg = 14 if ascension >= 2 else 13
        self.scrape_dmg = 9 if ascension >= 2 else 8
        self.vuln_amt = 2 if ascension >= 17 else 1
        self.used_entangle = False
        self.first_turn = True

    def get_move(self, num):
        if self.first_turn:
            self.first_turn = False
            self.set_move(self.STAB, Intent.ATTACK, self.stab_dmg)
            return
        if num >= 75 and not self.used_entangle:
            self.set_move(self.ENTANGLE, Intent.STRONG_DEBUFF)
        elif num >= 55 and self.used_entangle and not self.last_two_moves(self.STAB):
            self.set_move(self.STAB, Intent.ATTACK, self.stab_dmg)
        else:
            if self.ascension >= 17:
                if not self.last_move(self.SCRAPE):
                    self.set_move(self.SCRAPE, Intent.ATTACK_DEBUFF, self.scrape_dmg)
                else:
                    self.set_move(self.STAB, Intent.ATTACK, self.stab_dmg)
            else:
                if not self.last_two_moves(self.SCRAPE):
                    self.set_move(self.SCRAPE, Intent.ATTACK_DEBUFF, self.scrape_dmg)
                else:
                    self.set_move(self.STAB, Intent.ATTACK, self.stab_dmg)

    def take_turn(self):
        if self.next_move == self.STAB:
            monster_attack(self, self.stab_dmg)
        elif self.next_move == self.ENTANGLE:
            self.used_entangle = True
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Entangled", 1)
        elif self.next_move == self.SCRAPE:
            monster_attack(self, self.scrape_dmg)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Vulnerable", self.vuln_amt)


class GremlinFat(AbstractMonster):
    monster_id = "GremlinFat"
    name = "Fat Gremlin"
    BLUNT = 2

    def __init__(self, ascension: int = 0):
        hp = random.randint(13, 17) if ascension < 7 else random.randint(14, 18)
        super().__init__(hp)
        self.ascension = ascension
        self.blunt_dmg = 5 if ascension >= 2 else 4

    def get_move(self, num):
        self.set_move(self.BLUNT, Intent.ATTACK_DEBUFF, self.blunt_dmg)

    def take_turn(self):
        monster_attack(self, self.blunt_dmg)
        if self.game and self.game.player:
            apply_power_to(self.game.player, self, "Weakened", 1)
            if self.ascension >= 17:
                apply_power_to(self.game.player, self, "Frail", 1)


class GremlinTsundere(AbstractMonster):
    monster_id = "GremlinTsundere"
    name = "Tsundere Gremlin"
    PROTECT = 1
    BASH = 2

    def __init__(self, ascension: int = 0):
        hp = random.randint(12, 15) if ascension < 7 else random.randint(13, 17)
        super().__init__(hp)
        self.ascension = ascension
        self.block_amt = 11 if ascension >= 17 else (8 if ascension >= 7 else 7)
        self.bash_dmg = 8 if ascension >= 2 else 6

    def get_move(self, num):
        self.set_move(self.PROTECT, Intent.DEFEND)

    def take_turn(self):
        alive = self.game.alive_monsters() if self.game else [self]
        if len(alive) > 1:
            # give block to a random alive monster
            m = random.choice(alive)
            m.add_block(self.block_amt)
            self.set_move(self.PROTECT, Intent.DEFEND)
        else:
            # alone -> bash
            monster_attack(self, self.bash_dmg)
            self.set_move(self.BASH, Intent.ATTACK, self.bash_dmg)


class Looter(AbstractMonster):
    monster_id = "Looter"
    name = "Looter"
    MUG = 1
    SMOKE_BOMB = 2
    ESCAPE = 3
    LUNGE = 4

    def __init__(self, ascension: int = 0):
        hp = random.randint(44, 48) if ascension < 7 else random.randint(46, 50)
        super().__init__(hp)
        self.ascension = ascension
        self.mug_dmg = 11 if ascension >= 2 else 10
        self.lunge_dmg = 14 if ascension >= 2 else 12
        self.gold_amt = 20 if ascension >= 17 else 15
        self.stolen_gold = 0
        self.slash_count = 0

    def get_move(self, num):
        self.set_move(self.MUG, Intent.ATTACK, self.mug_dmg)

    def take_turn(self):
        if self.next_move == self.MUG:
            monster_attack(self, self.mug_dmg)
            self.slash_count += 1
            if self.slash_count >= 2:
                if random.random() < 0.5:
                    self.set_move(self.SMOKE_BOMB, Intent.DEFEND)
                else:
                    self.set_move(self.LUNGE, Intent.ATTACK, self.lunge_dmg)
            else:
                self.set_move(self.MUG, Intent.ATTACK, self.mug_dmg)
        elif self.next_move == self.LUNGE:
            monster_attack(self, self.lunge_dmg)
            self.set_move(self.SMOKE_BOMB, Intent.DEFEND)
        elif self.next_move == self.SMOKE_BOMB:
            gain_block(self, 6)
            self.set_move(self.ESCAPE, Intent.ESCAPE)
        elif self.next_move == self.ESCAPE:
            self.is_escaping = True


class Sentry(AbstractMonster):
    monster_id = "Sentry"
    name = "Sentry"
    BOLT = 3
    BEAM = 4

    def __init__(self, ascension: int = 0, index: int = 0):
        hp = random.randint(38, 42) if ascension < 8 else random.randint(39, 45)
        super().__init__(hp)
        self.ascension = ascension
        self.index = index
        self.beam_dmg = 10 if ascension >= 3 else 9
        self.dazed_count = 3 if ascension >= 18 else 2

    def get_move(self, num):
        if self.first_move:
            self.first_move = False
            if self.index % 2 == 0:
                self.set_move(self.BOLT, Intent.DEBUFF)
            else:
                self.set_move(self.BEAM, Intent.ATTACK, self.beam_dmg)
        else:
            if self.last_move(self.BEAM):
                self.set_move(self.BOLT, Intent.DEBUFF)
            else:
                self.set_move(self.BEAM, Intent.ATTACK, self.beam_dmg)

    def take_turn(self):
        if self.next_move == self.BOLT:
            from sts_env.cards.ironclad import create_card
            for _ in range(self.dazed_count):
                self.game.player.discard_pile.append(create_card("Dazed"))
        elif self.next_move == self.BEAM:
            monster_attack(self, self.beam_dmg)


class FungiBeast(AbstractMonster):
    monster_id = "FungiBeast"
    name = "Fungi Beast"
    BITE = 1
    GROW = 2

    def __init__(self, ascension: int = 0):
        hp = random.randint(22, 28) if ascension < 7 else random.randint(24, 28)
        super().__init__(hp)
        self.ascension = ascension
        self.bite_dmg = 6
        self.grow_str = (5 if ascension >= 17 else 4) if ascension >= 2 else 3

    def use_pre_battle_action(self):
        from sts_env.powers import SporeCloudPower
        self.add_power(SporeCloudPower(self, 2))

    def get_move(self, num):
        if num < 60:
            if not self.last_two_moves(self.BITE):
                self.set_move(self.BITE, Intent.ATTACK, self.bite_dmg)
            else:
                self.set_move(self.GROW, Intent.BUFF)
        else:
            if not self.last_move(self.GROW):
                self.set_move(self.GROW, Intent.BUFF)
            else:
                self.set_move(self.BITE, Intent.ATTACK, self.bite_dmg)

    def take_turn(self):
        if self.next_move == self.BITE:
            monster_attack(self, self.bite_dmg)
        elif self.next_move == self.GROW:
            from sts_env.powers import StrengthPower
            self.add_power(StrengthPower(self, self.grow_str))


class AcidSlimeM(AbstractMonster):
    monster_id = "AcidSlime_M"
    name = "Acid Slime (M)"
    WOUND_TACKLE = 1
    NORMAL_TACKLE = 2
    WEAK_LICK = 4

    def __init__(self, ascension: int = 0):
        hp = random.randint(28, 32) if ascension < 7 else random.randint(29, 34)
        super().__init__(hp)
        self.ascension = ascension
        self.wound_dmg = 8 if ascension >= 2 else 7
        self.normal_dmg = 12 if ascension >= 2 else 10

    def get_move(self, num):
        if self.ascension >= 17:
            if num < 40:
                if not self.last_two_moves(self.WOUND_TACKLE):
                    self.set_move(self.WOUND_TACKLE, Intent.ATTACK_DEBUFF, self.wound_dmg)
                else:
                    if random.random() < 0.5:
                        self.set_move(self.NORMAL_TACKLE, Intent.ATTACK, self.normal_dmg)
                    else:
                        self.set_move(self.WEAK_LICK, Intent.DEBUFF)
            elif num < 80:
                if not self.last_two_moves(self.NORMAL_TACKLE):
                    self.set_move(self.NORMAL_TACKLE, Intent.ATTACK, self.normal_dmg)
                else:
                    if random.random() < 0.5:
                        self.set_move(self.WOUND_TACKLE, Intent.ATTACK_DEBUFF, self.wound_dmg)
                    else:
                        self.set_move(self.WEAK_LICK, Intent.DEBUFF)
            else:
                if not self.last_move(self.WEAK_LICK):
                    if random.random() < 0.4:
                        self.set_move(self.WOUND_TACKLE, Intent.ATTACK_DEBUFF, self.wound_dmg)
                    else:
                        self.set_move(self.NORMAL_TACKLE, Intent.ATTACK, self.normal_dmg)
                else:
                    self.set_move(self.WEAK_LICK, Intent.DEBUFF)
        else:
            if num < 30:
                if not self.last_two_moves(self.WOUND_TACKLE):
                    self.set_move(self.WOUND_TACKLE, Intent.ATTACK_DEBUFF, self.wound_dmg)
                else:
                    if random.random() < 0.5:
                        self.set_move(self.NORMAL_TACKLE, Intent.ATTACK, self.normal_dmg)
                    else:
                        self.set_move(self.WEAK_LICK, Intent.DEBUFF)
            elif num < 70:
                if not self.last_move(self.NORMAL_TACKLE):
                    self.set_move(self.NORMAL_TACKLE, Intent.ATTACK, self.normal_dmg)
                else:
                    if random.random() < 0.4:
                        self.set_move(self.WOUND_TACKLE, Intent.ATTACK_DEBUFF, self.wound_dmg)
                    else:
                        self.set_move(self.WEAK_LICK, Intent.DEBUFF)
            else:
                if not self.last_two_moves(self.WEAK_LICK):
                    if random.random() < 0.4:
                        self.set_move(self.WOUND_TACKLE, Intent.ATTACK_DEBUFF, self.wound_dmg)
                    else:
                        self.set_move(self.NORMAL_TACKLE, Intent.ATTACK, self.normal_dmg)
                else:
                    self.set_move(self.WEAK_LICK, Intent.DEBUFF)

    def take_turn(self):
        from sts_env.cards.ironclad import create_card
        if self.next_move == self.WOUND_TACKLE:
            monster_attack(self, self.wound_dmg)
            self.game.player.discard_pile.append(create_card("Slimed"))
        elif self.next_move == self.NORMAL_TACKLE:
            monster_attack(self, self.normal_dmg)
        elif self.next_move == self.WEAK_LICK:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", 1)


class AcidSlimeS(AbstractMonster):
    monster_id = "AcidSlime_S"
    name = "Acid Slime (S)"
    TACKLE = 1
    DEBUFF = 2

    def __init__(self, ascension: int = 0):
        hp = random.randint(8, 12) if ascension < 7 else random.randint(9, 13)
        super().__init__(hp)
        self.ascension = ascension
        self.tackle_dmg = 4 if ascension >= 2 else 3

    def get_move(self, num):
        if self.ascension >= 17:
            if not self.last_two_moves(self.TACKLE):
                self.set_move(self.TACKLE, Intent.ATTACK, self.tackle_dmg)
            else:
                self.set_move(self.DEBUFF, Intent.DEBUFF)
        else:
            if random.random() < 0.5:
                self.set_move(self.TACKLE, Intent.ATTACK, self.tackle_dmg)
            else:
                self.set_move(self.DEBUFF, Intent.DEBUFF)

    def take_turn(self):
        if self.next_move == self.TACKLE:
            monster_attack(self, self.tackle_dmg)
        elif self.next_move == self.DEBUFF:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", 1)


class SpikeSlimeM(AbstractMonster):
    monster_id = "SpikeSlime_M"
    name = "Spike Slime (M)"
    FLAME_TACKLE = 1
    FRAIL_LICK = 4

    def __init__(self, ascension: int = 0):
        hp = random.randint(28, 32) if ascension < 7 else random.randint(29, 34)
        super().__init__(hp)
        self.ascension = ascension
        self.tackle_dmg = 10 if ascension >= 2 else 8

    def get_move(self, num):
        if self.ascension >= 17:
            if num < 30:
                if not self.last_two_moves(self.FLAME_TACKLE):
                    self.set_move(self.FLAME_TACKLE, Intent.ATTACK_DEBUFF, self.tackle_dmg)
                else:
                    self.set_move(self.FRAIL_LICK, Intent.DEBUFF)
            else:
                if not self.last_move(self.FRAIL_LICK):
                    self.set_move(self.FRAIL_LICK, Intent.DEBUFF)
                else:
                    self.set_move(self.FLAME_TACKLE, Intent.ATTACK_DEBUFF, self.tackle_dmg)
        else:
            if num < 30:
                if not self.last_two_moves(self.FLAME_TACKLE):
                    self.set_move(self.FLAME_TACKLE, Intent.ATTACK_DEBUFF, self.tackle_dmg)
                else:
                    self.set_move(self.FRAIL_LICK, Intent.DEBUFF)
            else:
                if not self.last_two_moves(self.FRAIL_LICK):
                    self.set_move(self.FRAIL_LICK, Intent.DEBUFF)
                else:
                    self.set_move(self.FLAME_TACKLE, Intent.ATTACK_DEBUFF, self.tackle_dmg)

    def take_turn(self):
        from sts_env.cards.ironclad import create_card
        if self.next_move == self.FLAME_TACKLE:
            monster_attack(self, self.tackle_dmg)
            self.game.player.discard_pile.append(create_card("Slimed"))
        elif self.next_move == self.FRAIL_LICK:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Frail", 1)


class SpikeSlimeS(AbstractMonster):
    monster_id = "SpikeSlime_S"
    name = "Spike Slime (S)"
    TACKLE = 1

    def __init__(self, ascension: int = 0):
        hp = random.randint(10, 14) if ascension < 7 else random.randint(11, 15)
        super().__init__(hp)
        self.ascension = ascension
        self.tackle_dmg = 6 if ascension >= 2 else 5

    def get_move(self, num):
        self.set_move(self.TACKLE, Intent.ATTACK, self.tackle_dmg)

    def take_turn(self):
        monster_attack(self, self.tackle_dmg)


MONSTER_REGISTRY_EXT = {
    "SlaverBlue": SlaverBlue,
    "SlaverRed": SlaverRed,
    "GremlinFat": GremlinFat,
    "GremlinTsundere": GremlinTsundere,
    "Looter": Looter,
    "Sentry": Sentry,
    "FungiBeast": FungiBeast,
    "AcidSlime_M": AcidSlimeM,
    "AcidSlime_S": AcidSlimeS,
    "SpikeSlime_M": SpikeSlimeM,
    "SpikeSlime_S": SpikeSlimeS,
}
