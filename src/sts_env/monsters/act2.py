"""Act 2 (city) monsters — exact AI from decompiled source.

Implementations ported from:
  decompiled/com/megacrit/cardcrawl/monsters/city/*.java
"""
from __future__ import annotations

import random

from sts_env.monster import AbstractMonster, Intent
from sts_env.game import monster_attack, gain_block, apply_power_to

# Helper for status cards (Wound / Dazed / Slimed), mirroring first_act_extended.
def _make_status(card_id: str):
    from sts_env.cards.ironclad import create_card
    return create_card(card_id)


# ---------------------------------------------------------------------------
# Bandit mobs (multi-monster encounter: Leader + Bear + Pointy)
# ---------------------------------------------------------------------------

class BanditBear(AbstractMonster):
    monster_id = "BanditBear"
    name = "Bear"
    MAUL = 1
    BEAR_HUG = 2
    LUNGE = 3
    LUNGE_BLOCK = 9

    def __init__(self, ascension: int = 0):
        hp = random.randint(40, 44) if ascension >= 7 else random.randint(38, 42)
        super().__init__(hp)
        self.ascension = ascension
        self.maulDmg = 20 if ascension >= 2 else 18
        self.lungeDmg = 10 if ascension >= 2 else 9
        self.con_reduction = -4 if ascension >= 17 else -2

    def get_move(self, num):
        self.set_move(self.BEAR_HUG, Intent.STRONG_DEBUFF)

    def take_turn(self):
        if self.next_move == self.BEAR_HUG:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Dexterity", self.con_reduction)
            self.set_move(self.LUNGE, Intent.ATTACK_DEFEND, self.lungeDmg)
        elif self.next_move == self.MAUL:
            monster_attack(self, self.maulDmg)
            self.set_move(self.LUNGE, Intent.ATTACK_DEFEND, self.lungeDmg)
        elif self.next_move == self.LUNGE:
            monster_attack(self, self.lungeDmg)
            gain_block(self, self.LUNGE_BLOCK)
            self.set_move(self.MAUL, Intent.ATTACK, self.maulDmg)


class BanditLeader(AbstractMonster):
    monster_id = "BanditLeader"
    name = "Romeo"
    CROSS_SLASH = 1
    MOCK = 2
    AGONIZING_SLASH = 3

    def __init__(self, ascension: int = 0):
        hp = random.randint(37, 41) if ascension >= 7 else random.randint(35, 39)
        super().__init__(hp)
        self.ascension = ascension
        self.slashDmg = 17 if ascension >= 2 else 15
        self.agonizeDmg = 12 if ascension >= 2 else 10
        self.weakAmount = 3 if ascension >= 17 else 2

    def get_move(self, num):
        self.set_move(self.MOCK, Intent.UNKNOWN)

    def take_turn(self):
        # MOCK — no effect, just queues agonizing slash.
        if self.next_move == self.MOCK:
            self.set_move(self.AGONIZING_SLASH, Intent.ATTACK_DEBUFF, self.agonizeDmg)
        elif self.next_move == self.AGONIZING_SLASH:
            monster_attack(self, self.agonizeDmg)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", self.weakAmount)
            self.set_move(self.CROSS_SLASH, Intent.ATTACK, self.slashDmg)
        elif self.next_move == self.CROSS_SLASH:
            monster_attack(self, self.slashDmg)
            if self.ascension >= 17 and not self.last_two_moves(self.CROSS_SLASH):
                self.set_move(self.CROSS_SLASH, Intent.ATTACK, self.slashDmg)
            else:
                self.set_move(self.AGONIZING_SLASH, Intent.ATTACK_DEBUFF, self.agonizeDmg)


class BanditPointy(AbstractMonster):
    monster_id = "BanditChild"
    name = "Pointy"
    POINTY_SPECIAL = 1

    def __init__(self, ascension: int = 0):
        hp = 34 if ascension >= 7 else 30
        super().__init__(hp)
        self.ascension = ascension
        self.attackDmg = 6 if ascension >= 2 else 5

    def get_move(self, num):
        self.set_move(self.POINTY_SPECIAL, Intent.ATTACK, self.attackDmg, 2, True)

    def take_turn(self):
        for _ in range(2):
            monster_attack(self, self.attackDmg)
        self.set_move(self.POINTY_SPECIAL, Intent.ATTACK, self.attackDmg, 2, True)


# ---------------------------------------------------------------------------
# Book of Stabbing (elite)
# ---------------------------------------------------------------------------

class BookOfStabbing(AbstractMonster):
    monster_id = "BookOfStabbing"
    name = "Book of Stabbing"
    is_elite = True
    STAB = 1
    BIG_STAB = 2

    def __init__(self, ascension: int = 0):
        hp = random.randint(168, 172) if ascension >= 8 else random.randint(160, 164)
        super().__init__(hp)
        self.ascension = ascension
        self.stabDmg = 7 if ascension >= 3 else 6
        self.bigStabDmg = 24 if ascension >= 3 else 21
        self.stabCount = 1

    def get_move(self, num):
        if num < 15:
            if self.last_move(self.BIG_STAB):
                self.stabCount += 1
                self.set_move(self.STAB, Intent.ATTACK, self.stabDmg, self.stabCount, True)
            else:
                self.set_move(self.BIG_STAB, Intent.ATTACK, self.bigStabDmg)
                if self.ascension >= 18:
                    self.stabCount += 1
        elif self.last_two_moves(self.STAB):
            self.set_move(self.BIG_STAB, Intent.ATTACK, self.bigStabDmg)
            if self.ascension >= 18:
                self.stabCount += 1
        else:
            self.stabCount += 1
            self.set_move(self.STAB, Intent.ATTACK, self.stabDmg, self.stabCount, True)

    def take_turn(self):
        if self.next_move == self.STAB:
            for _ in range(self.stabCount):
                monster_attack(self, self.stabDmg)
        elif self.next_move == self.BIG_STAB:
            monster_attack(self, self.bigStabDmg)


# ---------------------------------------------------------------------------
# Byrd
# ---------------------------------------------------------------------------

class Byrd(AbstractMonster):
    monster_id = "Byrd"
    name = "Byrd"
    PECK = 1
    GO_AIRBORNE = 2
    SWOOP = 3
    STUNNED = 4
    HEADBUTT = 5
    CAW = 6
    HEADBUTT_DMG = 3

    def __init__(self, ascension: int = 0):
        hp = random.randint(26, 33) if ascension >= 7 else random.randint(25, 31)
        super().__init__(hp)
        self.ascension = ascension
        self.flightAmt = 4 if ascension >= 17 else 3
        self.peckDmg = 1
        if ascension >= 2:
            self.peckCount = 6
            self.swoopDmg = 14
        else:
            self.peckCount = 5
            self.swoopDmg = 12
        self.firstMove = True
        self.isFlying = True

    def get_move(self, num):
        if self.firstMove:
            self.firstMove = False
            if random.random() < 0.375:
                self.set_move(self.CAW, Intent.BUFF)
            else:
                self.set_move(self.PECK, Intent.ATTACK, self.peckDmg, self.peckCount, True)
            return
        if self.isFlying:
            if num < 50:
                if self.last_two_moves(self.PECK):
                    if random.random() < 0.4:
                        self.set_move(self.SWOOP, Intent.ATTACK, self.swoopDmg)
                    else:
                        self.set_move(self.CAW, Intent.BUFF)
                else:
                    self.set_move(self.PECK, Intent.ATTACK, self.peckDmg, self.peckCount, True)
            elif num < 70:
                if self.last_move(self.SWOOP):
                    if random.random() < 0.375:
                        self.set_move(self.CAW, Intent.BUFF)
                    else:
                        self.set_move(self.PECK, Intent.ATTACK, self.peckDmg, self.peckCount, True)
                else:
                    self.set_move(self.SWOOP, Intent.ATTACK, self.swoopDmg)
            elif self.last_move(self.CAW):
                if random.random() < 0.2857:
                    self.set_move(self.SWOOP, Intent.ATTACK, self.swoopDmg)
                else:
                    self.set_move(self.PECK, Intent.ATTACK, self.peckDmg, self.peckCount, True)
            else:
                self.set_move(self.CAW, Intent.BUFF)
        else:
            self.set_move(self.HEADBUTT, Intent.ATTACK, self.HEADBUTT_DMG)

    def take_turn(self):
        if self.next_move == self.PECK:
            for _ in range(self.peckCount):
                monster_attack(self, self.peckDmg)
        elif self.next_move == self.HEADBUTT:
            monster_attack(self, self.HEADBUTT_DMG)
            self.set_move(self.GO_AIRBORNE, Intent.UNKNOWN)
        elif self.next_move == self.GO_AIRBORNE:
            self.isFlying = True
            # Flight is not modeled; regaining Flight observed via next moves.
        elif self.next_move == self.CAW:
            apply_power_to(self, self, "Strength", 1)
        elif self.next_move == self.SWOOP:
            monster_attack(self, self.swoopDmg)
            self.isFlying = False
            # Grounded: next get_move rolls HEADBUTT.
        elif self.next_move == self.STUNNED:
            pass

    def damage(self, info):
        from sts_env.damage_info import DamageType
        super().damage(info)
        # Taking HP damage while flying grounds the Byrds via Flight power loss.
        # We model it simply: losing Flight -> grounded next move sequence.
        if (getattr(info, "owner", None) is not None
                and getattr(info, "type", None) != DamageType.THORNS
                and getattr(info, "output", 0) > 0):
            self.isFlying = False


# ---------------------------------------------------------------------------
# Centurion
# ---------------------------------------------------------------------------

class Centurion(AbstractMonster):
    monster_id = "Centurion"
    name = "Centurion"
    SLASH = 1
    PROTECT = 2
    FURY = 3

    def __init__(self, ascension: int = 0):
        hp = random.randint(78, 83) if ascension >= 7 else random.randint(76, 80)
        super().__init__(hp)
        self.ascension = ascension
        self.slashDmg = 14 if ascension >= 2 else 12
        self.furyDmg = 7 if ascension >= 2 else 6
        self.furyHits = 3
        self.blockAmount = 20 if ascension >= 17 else 15

    def _alive_count(self):
        if self.game is None:
            return 1
        return len([m for m in self.game.monsters
                    if not m.is_dead_or_escaped()])

    def get_move(self, num):
        if num >= 65 and not self.last_two_moves(self.PROTECT) and not self.last_two_moves(self.FURY):
            if self._alive_count() > 1:
                self.set_move(self.PROTECT, Intent.DEFEND)
            else:
                self.set_move(self.FURY, Intent.ATTACK, self.furyDmg, self.furyHits, True)
            return
        if not self.last_two_moves(self.SLASH):
            self.set_move(self.SLASH, Intent.ATTACK, self.slashDmg)
            return
        if self._alive_count() > 1:
            self.set_move(self.PROTECT, Intent.DEFEND)
        else:
            self.set_move(self.FURY, Intent.ATTACK, self.furyDmg, self.furyHits, True)

    def take_turn(self):
        if self.next_move == self.SLASH:
            monster_attack(self, self.slashDmg)
        elif self.next_move == self.PROTECT:
            # Game randomly shields any alive monster (often itself).
            targets = [m for m in (self.game.monsters if self.game else [self])
                       if not m.is_dead_or_escaped()]
            target = random.choice(targets) if targets else self
            gain_block(target, self.blockAmount)
        elif self.next_move == self.FURY:
            for _ in range(self.furyHits):
                monster_attack(self, self.furyDmg)


# ---------------------------------------------------------------------------
# Chosen
# ---------------------------------------------------------------------------

class Chosen(AbstractMonster):
    monster_id = "Chosen"
    name = "Chosen"
    ZAP = 1
    DRAIN = 2
    DEBILITATE = 3
    HEX = 4
    POKE = 5

    def __init__(self, ascension: int = 0):
        hp = random.randint(98, 103) if ascension >= 7 else random.randint(95, 99)
        super().__init__(hp)
        self.ascension = ascension
        if ascension >= 2:
            self.zapDmg = 21
            self.debilitateDmg = 12
            self.pokeDmg = 6
        else:
            self.zapDmg = 18
            self.debilitateDmg = 10
            self.pokeDmg = 5
        self.firstTurn = True
        self.usedHex = False

    def get_move(self, num):
        if self.ascension >= 17:
            if not self.usedHex:
                self.usedHex = True
                self.set_move(self.HEX, Intent.STRONG_DEBUFF)
                return
            if not self.last_move(self.DEBILITATE) and not self.last_move(self.DRAIN):
                if num < 50:
                    self.set_move(self.DEBILITATE, Intent.ATTACK_DEBUFF, self.debilitateDmg)
                else:
                    self.set_move(self.DRAIN, Intent.DEBUFF)
                return
            if num < 40:
                self.set_move(self.ZAP, Intent.ATTACK, self.zapDmg)
            else:
                self.set_move(self.POKE, Intent.ATTACK, self.pokeDmg, 2, True)
            return
        if self.firstTurn:
            self.firstTurn = False
            self.set_move(self.POKE, Intent.ATTACK, self.pokeDmg, 2, True)
            return
        if not self.usedHex:
            self.usedHex = True
            self.set_move(self.HEX, Intent.STRONG_DEBUFF)
            return
        if not self.last_move(self.DEBILITATE) and not self.last_move(self.DRAIN):
            if num < 50:
                self.set_move(self.DEBILITATE, Intent.ATTACK_DEBUFF, self.debilitateDmg)
            else:
                self.set_move(self.DRAIN, Intent.DEBUFF)
            return
        if num < 40:
            self.set_move(self.ZAP, Intent.ATTACK, self.zapDmg)
        else:
            self.set_move(self.POKE, Intent.ATTACK, self.pokeDmg, 2, True)

    def take_turn(self):
        if self.next_move == self.POKE:
            for _ in range(2):
                monster_attack(self, self.pokeDmg)
        elif self.next_move == self.ZAP:
            monster_attack(self, self.zapDmg)
        elif self.next_move == self.DRAIN:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", 3)
            apply_power_to(self, self, "Strength", 3)
        elif self.next_move == self.DEBILITATE:
            monster_attack(self, self.debilitateDmg)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Vulnerable", 2)
        elif self.next_move == self.HEX:
            # Hex (dazed each turn) is not modeled by an available power.
            pass


# ---------------------------------------------------------------------------
# Gremlin Leader (elite) — summons gremlins, buffs all minions
# ---------------------------------------------------------------------------

class GremlinLeader(AbstractMonster):
    monster_id = "GremlinLeader"
    name = "Gremlin Leader"
    is_elite = True
    RALLY = 2
    ENCOURAGE = 3
    STAB = 4
    STAB_DMG = 6
    STAB_AMT = 3

    def __init__(self, ascension: int = 0):
        hp = random.randint(145, 155) if ascension >= 8 else random.randint(140, 148)
        super().__init__(hp)
        self.ascension = ascension
        if ascension >= 18:
            self.strAmt = 5
            self.blockAmt = 10
        elif ascension >= 3:
            self.strAmt = 4
            self.blockAmt = 6
        else:
            self.strAmt = 3
            self.blockAmt = 6

    def _num_alive_gremlins(self):
        if self.game is None:
            return 0
        return len([m for m in self.game.monsters
                    if m is not self and not m.is_dead_or_escaped()])

    def get_move(self, num):
        n = self._num_alive_gremlins()
        if n == 0:
            if num < 75:
                if not self.last_move(self.RALLY):
                    self.set_move(self.RALLY, Intent.UNKNOWN)
                else:
                    self.set_move(self.STAB, Intent.ATTACK, self.STAB_DMG, self.STAB_AMT, True)
            elif not self.last_move(self.STAB):
                self.set_move(self.STAB, Intent.ATTACK, self.STAB_DMG, self.STAB_AMT, True)
            else:
                self.set_move(self.RALLY, Intent.UNKNOWN)
        elif n < 2:
            if num < 50:
                if not self.last_move(self.RALLY):
                    self.set_move(self.RALLY, Intent.UNKNOWN)
                else:
                    self.get_move(random.randint(50, 99))
            elif num < 80:
                if not self.last_move(self.ENCOURAGE):
                    self.set_move(self.ENCOURAGE, Intent.DEFEND_BUFF)
                else:
                    self.set_move(self.STAB, Intent.ATTACK, self.STAB_DMG, self.STAB_AMT, True)
            elif not self.last_move(self.STAB):
                self.set_move(self.STAB, Intent.ATTACK, self.STAB_DMG, self.STAB_AMT, True)
            else:
                self.get_move(random.randint(0, 80))
        else:
            if num < 66:
                if not self.last_move(self.ENCOURAGE):
                    self.set_move(self.ENCOURAGE, Intent.DEFEND_BUFF)
                else:
                    self.set_move(self.STAB, Intent.ATTACK, self.STAB_DMG, self.STAB_AMT, True)
            elif not self.last_move(self.STAB):
                self.set_move(self.STAB, Intent.ATTACK, self.STAB_DMG, self.STAB_AMT, True)
            else:
                self.set_move(self.ENCOURAGE, Intent.DEFEND_BUFF)

    def take_turn(self):
        if self.next_move == self.RALLY:
            if self.game:
                # Summon two gremlin minions (Fat minions available in pool).
                self.game.spawn_monster("GremlinFat", self.ascension)
                self.game.spawn_monster("GremlinFat", self.ascension)
        elif self.next_move == self.ENCOURAGE:
            if self.game:
                for m in self.game.monsters:
                    if m is self:
                        apply_power_to(m, self, "Strength", self.strAmt)
                        continue
                    if m.is_dead_or_escaped():
                        continue
                    apply_power_to(m, self, "Strength", self.strAmt)
                    gain_block(m, self.blockAmt)
        elif self.next_move == self.STAB:
            for _ in range(self.STAB_AMT):
                monster_attack(self, self.STAB_DMG)

    def die(self):
        super().die()
        # Remaining minions escape when the Leader dies.
        if self.game:
            for m in self.game.monsters:
                if m is not self and not m.is_dead_or_escaped():
                    m.is_escaping = True


# ---------------------------------------------------------------------------
# Healer
# ---------------------------------------------------------------------------

class Healer(AbstractMonster):
    monster_id = "Healer"
    name = "Healer"
    ATTACK = 1
    HEAL = 2
    BUFF = 3

    def __init__(self, ascension: int = 0):
        hp = random.randint(50, 58) if ascension >= 7 else random.randint(48, 56)
        super().__init__(hp)
        self.ascension = ascension
        if ascension >= 17:
            self.magicDmg = 9
            self.strAmt = 4
            self.healAmt = 20
        elif ascension >= 2:
            self.magicDmg = 9
            self.strAmt = 3
            self.healAmt = 16
        else:
            self.magicDmg = 8
            self.strAmt = 2
            self.healAmt = 16

    def _need_to_heal(self):
        if self.game is None:
            return 0
        return sum(m.max_hp - m.current_hp for m in self.game.monsters
                   if not m.is_dead_or_escaped())

    def get_move(self, num):
        need = self._need_to_heal()
        threshold = 20 if self.ascension >= 17 else 15
        if need > threshold and not self.last_two_moves(self.HEAL):
            self.set_move(self.HEAL, Intent.BUFF)
            return
        if self.ascension >= 17:
            if num >= 40 and not self.last_move(self.ATTACK):
                self.set_move(self.ATTACK, Intent.ATTACK_DEBUFF, self.magicDmg)
                return
        elif num >= 40 and not self.last_two_moves(self.ATTACK):
            self.set_move(self.ATTACK, Intent.ATTACK_DEBUFF, self.magicDmg)
            return
        if not self.last_two_moves(self.BUFF):
            self.set_move(self.BUFF, Intent.BUFF)
            return
        self.set_move(self.ATTACK, Intent.ATTACK_DEBUFF, self.magicDmg)

    def take_turn(self):
        if self.next_move == self.ATTACK:
            monster_attack(self, self.magicDmg)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Frail", 2)
        elif self.next_move == self.HEAL:
            if self.game:
                for m in self.game.monsters:
                    if not m.is_dead_or_escaped():
                        m.heal(self.healAmt)
        elif self.next_move == self.BUFF:
            if self.game:
                for m in self.game.monsters:
                    if not m.is_dead_or_escaped():
                        apply_power_to(m, self, "Strength", self.strAmt)


# ---------------------------------------------------------------------------
# Mugger
# ---------------------------------------------------------------------------

class Mugger(AbstractMonster):
    monster_id = "Mugger"
    name = "Mugger"
    MUG = 1
    SMOKE_BOMB = 2
    ESCAPE = 3
    BIGSWIPE = 4

    def __init__(self, ascension: int = 0):
        hp = random.randint(50, 54) if ascension >= 7 else random.randint(48, 52)
        super().__init__(hp)
        self.ascension = ascension
        self.goldAmt = 20 if ascension >= 17 else 15
        if ascension >= 2:
            self.swipeDmg = 11
            self.bigSwipeDmg = 18
        else:
            self.swipeDmg = 10
            self.bigSwipeDmg = 16
        self.escapeDef = 11
        self.slashCount = 0
        self.stolenGold = 0

    def _steal(self):
        player = self.game.player if self.game else None
        if player is None:
            return
        stolen = min(self.goldAmt, player.gold)
        self.stolenGold += stolen
        player.gold -= stolen

    def get_move(self, num):
        self.set_move(self.MUG, Intent.ATTACK, self.swipeDmg)

    def take_turn(self):
        if self.next_move == self.MUG:
            self._steal()
            monster_attack(self, self.swipeDmg)
            self.slashCount += 1
            if self.slashCount == 2:
                if random.random() < 0.5:
                    self.set_move(self.SMOKE_BOMB, Intent.DEFEND)
                else:
                    self.set_move(self.BIGSWIPE, Intent.ATTACK, self.bigSwipeDmg)
            else:
                self.set_move(self.MUG, Intent.ATTACK, self.swipeDmg)
        elif self.next_move == self.BIGSWIPE:
            self.slashCount += 1
            self._steal()
            monster_attack(self, self.bigSwipeDmg)
            self.set_move(self.SMOKE_BOMB, Intent.DEFEND)
        elif self.next_move == self.SMOKE_BOMB:
            amt = self.escapeDef + 6 if self.ascension >= 17 else self.escapeDef
            gain_block(self, amt)
            self.set_move(self.ESCAPE, Intent.ESCAPE)
        elif self.next_move == self.ESCAPE:
            self.is_escaping = True
            self.set_move(self.ESCAPE, Intent.ESCAPE)


# ---------------------------------------------------------------------------
# Shelled Parasite
# ---------------------------------------------------------------------------

class ShelledParasite(AbstractMonster):
    monster_id = "Shelled Parasite"
    name = "Shelled Parasite"
    FELL = 1
    DOUBLE_STRIKE = 2
    LIFE_SUCK = 3
    STUNNED = 4
    PLATED_ARMOR_AMT = 14

    def __init__(self, ascension: int = 0):
        hp = random.randint(70, 75) if ascension >= 7 else random.randint(68, 72)
        super().__init__(hp)
        self.ascension = ascension
        if ascension >= 2:
            self.doubleStrikeDmg = 7
            self.fellDmg = 21
            self.suckDmg = 12
        else:
            self.doubleStrikeDmg = 6
            self.fellDmg = 18
            self.suckDmg = 10
        self.firstMove = True

    def use_pre_battle_action(self):
        from sts_env.powers import PlatedArmorPower
        self.add_power(PlatedArmorPower(self, self.PLATED_ARMOR_AMT))
        gain_block(self, self.PLATED_ARMOR_AMT)

    def get_move(self, num):
        if self.firstMove:
            self.firstMove = False
            if self.ascension >= 17:
                self.set_move(self.FELL, Intent.ATTACK_DEBUFF, self.fellDmg)
                return
            if random.random() < 0.5:
                self.set_move(self.DOUBLE_STRIKE, Intent.ATTACK, self.doubleStrikeDmg, 2, True)
            else:
                self.set_move(self.LIFE_SUCK, Intent.ATTACK_BUFF, self.suckDmg)
            return
        if num < 20:
            if not self.last_move(self.FELL):
                self.set_move(self.FELL, Intent.ATTACK_DEBUFF, self.fellDmg)
            else:
                self.get_move(random.randint(20, 99))
        elif num < 60:
            if not self.last_two_moves(self.DOUBLE_STRIKE):
                self.set_move(self.DOUBLE_STRIKE, Intent.ATTACK, self.doubleStrikeDmg, 2, True)
            else:
                self.set_move(self.LIFE_SUCK, Intent.ATTACK_BUFF, self.suckDmg)
        elif not self.last_two_moves(self.LIFE_SUCK):
            self.set_move(self.LIFE_SUCK, Intent.ATTACK_BUFF, self.suckDmg)
        else:
            self.set_move(self.DOUBLE_STRIKE, Intent.ATTACK, self.doubleStrikeDmg, 2, True)

    def take_turn(self):
        if self.next_move == self.FELL:
            monster_attack(self, self.fellDmg)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Frail", 2)
        elif self.next_move == self.DOUBLE_STRIKE:
            for _ in range(2):
                monster_attack(self, self.doubleStrikeDmg)
        elif self.next_move == self.LIFE_SUCK:
            # VampireDamageAction: heal self for the unblocked damage dealt.
            player = self.game.player if self.game else None
            heal = self.suckDmg
            if player is not None:
                absorbed = min(player.current_block, self.suckDmg)
                heal = max(0, self.suckDmg - absorbed)
            monster_attack(self, self.suckDmg)
            self.heal(heal)
        elif self.next_move == self.STUNNED:
            self.set_move(self.FELL, Intent.ATTACK_DEBUFF, self.fellDmg)


# ---------------------------------------------------------------------------
# Snake Plant
# ---------------------------------------------------------------------------

class SnakePlant(AbstractMonster):
    monster_id = "SnakePlant"
    name = "Snake Plant"
    CHOMPY_CHOMPS = 1
    SPORES = 2
    CHOMPY_AMT = 3

    def __init__(self, ascension: int = 0):
        hp = random.randint(78, 82) if ascension >= 7 else random.randint(75, 79)
        super().__init__(hp)
        self.ascension = ascension
        self.chompyDmg = 8 if ascension >= 2 else 7

    def get_move(self, num):
        a17 = self.ascension >= 17
        if a17:
            if num < 65:
                if self.last_two_moves(self.CHOMPY_CHOMPS):
                    self.set_move(self.SPORES, Intent.STRONG_DEBUFF)
                else:
                    self.set_move(self.CHOMPY_CHOMPS, Intent.ATTACK, self.chompyDmg, self.CHOMPY_AMT, True)
            elif self.last_move(self.SPORES) or self.last_move_before(self.SPORES):
                self.set_move(self.CHOMPY_CHOMPS, Intent.ATTACK, self.chompyDmg, self.CHOMPY_AMT, True)
            else:
                self.set_move(self.SPORES, Intent.STRONG_DEBUFF)
            return
        if num < 65:
            if self.last_two_moves(self.CHOMPY_CHOMPS):
                self.set_move(self.SPORES, Intent.STRONG_DEBUFF)
            else:
                self.set_move(self.CHOMPY_CHOMPS, Intent.ATTACK, self.chompyDmg, self.CHOMPY_AMT, True)
        elif self.last_move(self.SPORES):
            self.set_move(self.CHOMPY_CHOMPS, Intent.ATTACK, self.chompyDmg, self.CHOMPY_AMT, True)
        else:
            self.set_move(self.SPORES, Intent.STRONG_DEBUFF)

    def take_turn(self):
        if self.next_move == self.CHOMPY_CHOMPS:
            for _ in range(self.CHOMPY_AMT):
                monster_attack(self, self.chompyDmg)
        elif self.next_move == self.SPORES:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Frail", 2)
                apply_power_to(self.game.player, self, "Weakened", 2)


# ---------------------------------------------------------------------------
# Snecko
# ---------------------------------------------------------------------------

class Snecko(AbstractMonster):
    monster_id = "Snecko"
    name = "Snecko"
    GLARE = 1
    BITE = 2
    TAIL = 3

    def __init__(self, ascension: int = 0):
        hp = random.randint(120, 125) if ascension >= 7 else random.randint(114, 120)
        super().__init__(hp)
        self.ascension = ascension
        if ascension >= 2:
            self.biteDmg = 18
            self.tailDmg = 10
        else:
            self.biteDmg = 15
            self.tailDmg = 8
        self.firstTurn = True

    def get_move(self, num):
        if self.firstTurn:
            self.firstTurn = False
            self.set_move(self.GLARE, Intent.STRONG_DEBUFF)
            return
        if num < 40:
            self.set_move(self.TAIL, Intent.ATTACK_DEBUFF, self.tailDmg)
            return
        if self.last_two_moves(self.BITE):
            self.set_move(self.TAIL, Intent.ATTACK_DEBUFF, self.tailDmg)
        else:
            self.set_move(self.BITE, Intent.ATTACK, self.biteDmg)

    def take_turn(self):
        if self.next_move == self.GLARE:
            # Confusion (randomize card costs) is not modeled.
            pass
        elif self.next_move == self.BITE:
            monster_attack(self, self.biteDmg)
        elif self.next_move == self.TAIL:
            monster_attack(self, self.tailDmg)
            if self.game and self.game.player:
                if self.ascension >= 17:
                    apply_power_to(self.game.player, self, "Weakened", 2)
                apply_power_to(self.game.player, self, "Vulnerable", 2)


# ---------------------------------------------------------------------------
# Spheric Guardian (elite)
# ---------------------------------------------------------------------------

class SphericGuardian(AbstractMonster):
    monster_id = "SphericGuardian"
    name = "Spheric Guardian"
    is_elite = True
    BIG_ATTACK = 1
    INITIAL_BLOCK_GAIN = 2
    BLOCK_ATTACK = 3
    FRAIL_ATTACK = 4

    def __init__(self, ascension: int = 0):
        super().__init__(20)
        self.ascension = ascension
        self.dmg = 11 if ascension >= 2 else 10
        self.firstMove = True
        self.secondMove = True

    def use_pre_battle_action(self):
        from sts_env.powers import BarricadePower
        if not self.has_power("Barricade"):
            self.add_power(BarricadePower(self, 1))
        # Artifact (3) not modeled; only Barricade affects block retention here.
        gain_block(self, 40)

    def get_move(self, num):
        if self.firstMove:
            self.firstMove = False
            self.set_move(self.INITIAL_BLOCK_GAIN, Intent.DEFEND)
            return
        if self.secondMove:
            self.secondMove = False
            self.set_move(self.FRAIL_ATTACK, Intent.ATTACK_DEBUFF, self.dmg)
            return
        if self.last_move(self.BIG_ATTACK):
            self.set_move(self.BLOCK_ATTACK, Intent.ATTACK_DEFEND, self.dmg)
        else:
            self.set_move(self.BIG_ATTACK, Intent.ATTACK, self.dmg, 2, True)

    def take_turn(self):
        if self.next_move == self.INITIAL_BLOCK_GAIN:
            amt = 35 if self.ascension >= 17 else 25
            gain_block(self, amt)
        elif self.next_move == self.FRAIL_ATTACK:
            from sts_env.powers import SharpHidePower
            gain_block(self, self.dmg)
            monster_attack(self, self.dmg)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Frail", 5)
        elif self.next_move == self.BLOCK_ATTACK:
            gain_block(self, 15)
            monster_attack(self, self.dmg)
        elif self.next_move == self.BIG_ATTACK:
            for _ in range(2):
                monster_attack(self, self.dmg)


# ---------------------------------------------------------------------------
# Taskmaster (elite)
# ---------------------------------------------------------------------------

class Taskmaster(AbstractMonster):
    monster_id = "SlaverBoss"
    name = "Taskmaster"
    is_elite = True
    SCOURING_WHIP = 2

    def __init__(self, ascension: int = 0):
        hp = random.randint(57, 64) if ascension >= 8 else random.randint(54, 60)
        super().__init__(hp)
        self.ascension = ascension
        self.whipDmg = 4
        self.scouringWhipDmg = 7
        if ascension >= 18:
            self.woundCount = 3
        elif ascension >= 3:
            self.woundCount = 2
        else:
            self.woundCount = 1

    def get_move(self, num):
        self.set_move(self.SCOURING_WHIP, Intent.ATTACK_DEBUFF, self.scouringWhipDmg)

    def take_turn(self):
        monster_attack(self, self.scouringWhipDmg)
        if self.game and self.game.player:
            for _ in range(self.woundCount):
                self.game.player.discard_pile.append(_make_status("Wound"))
        if self.ascension >= 18:
            apply_power_to(self, self, "Strength", 1)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ACT2_REGISTRY = {
    "BanditBear": BanditBear,
    "BanditLeader": BanditLeader,
    "BanditPointy": BanditPointy,
    "BookOfStabbing": BookOfStabbing,
    "Byrd": Byrd,
    "Centurion": Centurion,
    "Chosen": Chosen,
    "GremlinLeader": GremlinLeader,
    "Healer": Healer,
    "Mugger": Mugger,
    "ShelledParasite": ShelledParasite,
    "SnakePlant": SnakePlant,
    "Snecko": Snecko,
    "SphericGuardian": SphericGuardian,
    "Taskmaster": Taskmaster,
}
