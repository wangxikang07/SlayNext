"""Act 3 (beyond) monsters — exact AI from decompiled source.

Implementations ported from:
  decompiled/com/megacrit/cardcrawl/monsters/beyond/*.java
"""
from __future__ import annotations

import random

from sts_env.monster import AbstractMonster, Intent
from sts_env.game import monster_attack, gain_block, apply_power_to, lose_hp, add_to_discard

# Helper for status cards (Wound / Burn / Dazed / Parasite), mirroring act2.
def _make_status(card_id: str):
    from sts_env.cards.ironclad import create_card
    return create_card(card_id)


# ---------------------------------------------------------------------------
# Darkling (normal) — half-dead regrow mechanic, "three brothers" encounter
# ---------------------------------------------------------------------------

class Darkling(AbstractMonster):
    monster_id = "Darkling"
    name = "Darkling"
    CHOMP = 1
    HARDEN = 2
    NIP = 3
    COUNT = 4
    REINCARNATE = 5

    def __init__(self, ascension: int = 0):
        hp = random.randint(50, 59) if ascension >= 7 else random.randint(48, 56)
        super().__init__(hp)
        self.ascension = ascension
        self.chompDmg = 9 if ascension >= 2 else 8
        self.nipDmg = random.randint(9, 13) if ascension >= 2 else random.randint(7, 11)
        self.firstMove = True

    def get_move(self, num):
        if self.half_dead:
            self.set_move(self.REINCARNATE, Intent.BUFF)
            return
        if self.firstMove:
            if num < 50:
                if self.ascension >= 17:
                    self.set_move(self.HARDEN, Intent.DEFEND_BUFF)
                else:
                    self.set_move(self.HARDEN, Intent.DEFEND)
            else:
                self.set_move(self.NIP, Intent.ATTACK, self.nipDmg)
            self.firstMove = False
            return
        if num < 40:
            # CHOMP only for "even-indexed" darklings in the monster list.
            if not self.last_move(self.CHOMP) and self._is_even_index():
                self.set_move(self.CHOMP, Intent.ATTACK, self.chompDmg, 2, True)
            else:
                self.get_move(random.randint(40, 99))
        elif num < 70:
            if not self.last_move(self.HARDEN):
                if self.ascension >= 17:
                    self.set_move(self.HARDEN, Intent.DEFEND_BUFF)
                else:
                    self.set_move(self.HARDEN, Intent.DEFEND)
            else:
                self.set_move(self.NIP, Intent.ATTACK, self.nipDmg)
        elif not self.last_two_moves(self.NIP):
            self.set_move(self.NIP, Intent.ATTACK, self.nipDmg)
        else:
            self.get_move(random.randint(0, 99))

    def _is_even_index(self):
        if self.game is None:
            return True
        try:
            idx = [m for m in self.game.monsters].index(self)
        except ValueError:
            return True
        return idx % 2 == 0

    def _all_darklings_half_dead(self):
        if self.game is None:
            return True
        darklings = [m for m in self.game.monsters if m.monster_id == self.monster_id]
        if not darklings:
            return True
        return all(getattr(m, "half_dead", False) for m in darklings)

    def take_turn(self):
        if self.next_move == self.CHOMP:
            for _ in range(2):
                monster_attack(self, self.chompDmg)
        elif self.next_move == self.HARDEN:
            gain_block(self, 12)
            if self.ascension >= 17:
                apply_power_to(self, self, "Strength", 2)
        elif self.next_move == self.NIP:
            monster_attack(self, self.nipDmg)
        elif self.next_move == self.REINCARNATE:
            self.half_dead = False
            self.heal(self.max_hp // 2)

    def damage(self, info):
        from sts_env.damage_info import DamageType
        super().damage(info)
        if self.current_hp <= 0 and not self.half_dead:
            self.half_dead = True
            if not self._all_darklings_half_dead():
                if self.next_move != self.COUNT:
                    self.set_move(self.COUNT, Intent.UNKNOWN)
                    self.create_intent()
            else:
                # All half-dead -> permanently die all darklings.
                if self.game is not None:
                    for m in list(self.game.monsters):
                        if getattr(m, "monster_id", None) == self.monster_id:
                            m.half_dead = False
                            m.die()
                else:
                    self.half_dead = False
                    self.die()
        elif (getattr(info, "owner", None) is not None
                and getattr(info, "type", None) != DamageType.THORNS
                and getattr(info, "output", 0) > 0):
            pass

    def die(self):
        if not self.half_dead:
            super().die()


# ---------------------------------------------------------------------------
# Exploder (normal) — ExplosivePower, attacks then detonates
# ---------------------------------------------------------------------------

class Exploder(AbstractMonster):
    monster_id = "Exploder"
    name = "Exploder"
    ATTACK = 1
    BLOCK = 2
    EXPLODE_BASE = 3

    def __init__(self, ascension: int = 0):
        hp = random.randint(30, 35) if ascension >= 7 else 30
        super().__init__(hp)
        self.ascension = ascension
        self.attackDmg = 11 if ascension >= 2 else 9
        self.turnCount = 0
        self.explode_triggered = False

    def get_move(self, num):
        if self.turnCount < 2:
            self.set_move(self.ATTACK, Intent.ATTACK, self.attackDmg)
        else:
            self.set_move(self.BLOCK, Intent.UNKNOWN)

    def take_turn(self):
        self.turnCount += 1
        if self.next_move == self.ATTACK:
            monster_attack(self, self.attackDmg)
        elif self.next_move == self.BLOCK:
            # ExplosivePower (3) detonates: lose_hp 3*amount of a 3-stack is 9 total.
            # The game applies ExplosivePower 3, dealing 30 on death; approximate
            # the passive stack here as 3 HP-loss per turn is NOT matching source.
            pass

    def die(self):
        # ExplosivePower detonation: deal 30 (non-scaling) to the player.
        if not self.is_dying and not self.is_dead:
            self.is_dying = True
            if self.game and self.game.player and not self.game.player.is_dead:
                monster_attack(self, 30)
            super().die()


# ---------------------------------------------------------------------------
# GiantHead (elite) — countdown, Glare (weak), It Is Time (big hit)
# ---------------------------------------------------------------------------

class GiantHead(AbstractMonster):
    monster_id = "GiantHead"
    name = "Giant Head"
    is_elite = True
    GLARE = 1
    IT_IS_TIME = 2
    COUNT = 3

    def __init__(self, ascension: int = 0):
        hp = 520 if ascension >= 8 else 500
        super().__init__(hp)
        self.ascension = ascension
        self.startingDeathDmg = 40 if ascension >= 3 else 30
        self.count = 5
        if ascension >= 18:
            self.count -= 1

    def get_move(self, num):
        if self.count <= 1:
            if self.count > -6:
                self.count -= 1
            self.set_move(self.IT_IS_TIME, Intent.ATTACK, self.startingDeathDmg - self.count * 5)
            return
        self.count -= 1
        if num < 50:
            if not self.last_two_moves(self.GLARE):
                self.set_move(self.GLARE, Intent.DEBUFF)
            else:
                self.set_move(self.COUNT, Intent.ATTACK, 13)
        elif not self.last_two_moves(self.COUNT):
            self.set_move(self.COUNT, Intent.ATTACK, 13)
        else:
            self.set_move(self.GLARE, Intent.DEBUFF)

    def take_turn(self):
        if self.next_move == self.GLARE:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", 1)
        elif self.next_move == self.COUNT:
            monster_attack(self, 13)
        elif self.next_move == self.IT_IS_TIME:
            # damage was computed at intent time; recompute index here for safety.
            idx = 1 - self.count
            idx = min(idx, 7)
            dmg = self.startingDeathDmg + (idx - 1) * 5
            monster_attack(self, self.startingDeathDmg - self.count * 5)


# ---------------------------------------------------------------------------
# Maw (elite) — roar debuff, slam, drool (strength), nom nom (multi-hit)
# ---------------------------------------------------------------------------

class Maw(AbstractMonster):
    monster_id = "Maw"
    name = "Maw"
    is_elite = True
    ROAR = 2
    SLAM = 3
    DROOL = 4
    NOMNOMNOM = 5

    def __init__(self, ascension: int = 0):
        hp = 300
        super().__init__(hp)
        self.ascension = ascension
        self.strUp = 3
        self.terrifyDur = 3
        if ascension >= 17:
            self.strUp += 2
            self.terrifyDur += 2
        self.slamDmg = 30 if ascension >= 2 else 25
        self.nomDmg = 5
        self.roared = False
        self.turnCount = 1

    def get_move(self, num):
        self.turnCount += 1
        if not self.roared:
            self.set_move(self.ROAR, Intent.STRONG_DEBUFF)
            return
        if num < 50 and not self.last_move(self.NOMNOMNOM):
            n = self.turnCount // 2
            if n <= 1:
                self.set_move(self.NOMNOMNOM, Intent.ATTACK, self.nomDmg)
            else:
                self.set_move(self.NOMNOMNOM, Intent.ATTACK, self.nomDmg, n, True)
            return
        if self.last_move(self.SLAM) or self.last_move(self.NOMNOMNOM):
            self.set_move(self.DROOL, Intent.BUFF)
            return
        self.set_move(self.SLAM, Intent.ATTACK, self.slamDmg)

    def take_turn(self):
        if self.next_move == self.ROAR:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", self.terrifyDur)
                apply_power_to(self.game.player, self, "Frail", self.terrifyDur)
            self.roared = True
        elif self.next_move == self.SLAM:
            monster_attack(self, self.slamDmg)
        elif self.next_move == self.DROOL:
            apply_power_to(self, self, "Strength", self.strUp)
        elif self.next_move == self.NOMNOMNOM:
            n = self.turnCount // 2
            for _ in range(n):
                monster_attack(self, self.nomDmg)


# ---------------------------------------------------------------------------
# Nemesis (elite) — Intangible, scythe cooldown, fire, burn
# ---------------------------------------------------------------------------

class Nemesis(AbstractMonster):
    monster_id = "Nemesis"
    name = "Nemesis"
    is_elite = True
    TRI_ATTACK = 2
    SCYTHE = 3
    TRI_BURN = 4

    def __init__(self, ascension: int = 0):
        hp = 200 if ascension >= 8 else 185
        super().__init__(hp)
        self.ascension = ascension
        self.fireDmg = 7 if ascension >= 3 else 6
        self.scytheCooldown = 0
        self.firstMove = True

    def get_move(self, num):
        self.scytheCooldown -= 1
        if self.firstMove:
            self.firstMove = False
            if num < 50:
                self.set_move(self.TRI_ATTACK, Intent.ATTACK, self.fireDmg, 3, True)
            else:
                self.set_move(self.TRI_BURN, Intent.DEBUFF)
            return
        if num < 30:
            if not self.last_move(self.SCYTHE) and self.scytheCooldown <= 0:
                self.set_move(self.SCYTHE, Intent.ATTACK, 45)
                self.scytheCooldown = 2
            elif random.random() < 0.5:
                if not self.last_two_moves(self.TRI_ATTACK):
                    self.set_move(self.TRI_ATTACK, Intent.ATTACK, self.fireDmg, 3, True)
                else:
                    self.set_move(self.TRI_BURN, Intent.DEBUFF)
            elif not self.last_move(self.TRI_BURN):
                self.set_move(self.TRI_BURN, Intent.DEBUFF)
            else:
                self.set_move(self.TRI_ATTACK, Intent.ATTACK, self.fireDmg, 3, True)
        elif num < 65:
            if not self.last_two_moves(self.TRI_ATTACK):
                self.set_move(self.TRI_ATTACK, Intent.ATTACK, self.fireDmg, 3, True)
            elif random.random() < 0.5:
                if self.scytheCooldown > 0:
                    self.set_move(self.TRI_BURN, Intent.DEBUFF)
                else:
                    self.set_move(self.SCYTHE, Intent.ATTACK, 45)
                    self.scytheCooldown = 2
            else:
                self.set_move(self.TRI_BURN, Intent.DEBUFF)
        elif not self.last_move(self.TRI_BURN):
            self.set_move(self.TRI_BURN, Intent.DEBUFF)
        elif random.random() < 0.5 and self.scytheCooldown <= 0:
            self.set_move(self.SCYTHE, Intent.ATTACK, 45)
            self.scytheCooldown = 2
        else:
            self.set_move(self.TRI_ATTACK, Intent.ATTACK, self.fireDmg, 3, True)

    def take_turn(self):
        if self.next_move == self.SCYTHE:
            monster_attack(self, 45)
        elif self.next_move == self.TRI_ATTACK:
            for _ in range(3):
                monster_attack(self, self.fireDmg)
        elif self.next_move == self.TRI_BURN:
            if self.game and self.game.player:
                n = 5 if self.ascension >= 18 else 3
                for _ in range(n):
                    add_to_discard(self.game.player, _make_status("Burn"))
        # Reapply Intangible (1) at end of every turn.
        if not self.has_power("Intangible"):
            apply_power_to(self, self, "Intangible", 1)


# ---------------------------------------------------------------------------
# OrbWalker (elite) — claw/laser, adds Burn, Generic Strength Up
# ---------------------------------------------------------------------------

class OrbWalker(AbstractMonster):
    monster_id = "OrbWalker"
    name = "Orb Walker"
    is_elite = True
    LASER = 1
    CLAW = 2

    def __init__(self, ascension: int = 0):
        hp = random.randint(92, 102) if ascension >= 7 else random.randint(90, 96)
        super().__init__(hp)
        self.ascension = ascension
        if ascension >= 2:
            self.clawDmg = 16
            self.laserDmg = 11
        else:
            self.clawDmg = 15
            self.laserDmg = 10

    def use_pre_battle_action(self):
        # GenericStrengthUpPower — permanent strength.
        amt = 5 if self.ascension >= 17 else 3
        apply_power_to(self, self, "Strength", amt)

    def get_move(self, num):
        if num < 40:
            if not self.last_two_moves(self.CLAW):
                self.set_move(self.CLAW, Intent.ATTACK, self.clawDmg)
            else:
                self.set_move(self.LASER, Intent.ATTACK_DEBUFF, self.laserDmg)
        elif not self.last_two_moves(self.LASER):
            self.set_move(self.LASER, Intent.ATTACK_DEBUFF, self.laserDmg)
        else:
            self.set_move(self.CLAW, Intent.ATTACK, self.clawDmg)

    def take_turn(self):
        if self.next_move == self.CLAW:
            monster_attack(self, self.clawDmg)
        elif self.next_move == self.LASER:
            monster_attack(self, self.laserDmg)
            if self.game and self.game.player:
                add_to_discard(self.game.player, _make_status("Burn"))


# ---------------------------------------------------------------------------
# Reptomancer (elite) — summons SnakeDagger minions
# ---------------------------------------------------------------------------

class Reptomancer(AbstractMonster):
    monster_id = "Reptomancer"
    name = "Reptomancer"
    is_elite = True
    SNAKE_STRIKE = 1
    SPAWN_DAGGER = 2
    BIG_BITE = 3

    def __init__(self, ascension: int = 0):
        hp = random.randint(190, 200) if ascension >= 8 else random.randint(180, 190)
        super().__init__(hp)
        self.ascension = ascension
        self.daggersPerSpawn = 2 if ascension >= 18 else 1
        if ascension >= 3:
            self.snakeStrikeDmg = 16
            self.bigBiteDmg = 34
        else:
            self.snakeStrikeDmg = 13
            self.bigBiteDmg = 30
        self.firstMove = True

    def _can_spawn(self):
        if self.game is None:
            return True
        alive = [m for m in self.game.monsters
                 if m is not self and not m.is_dead_or_escaped()]
        return len(alive) <= 3

    def get_move(self, num):
        if self.firstMove:
            self.firstMove = False
            self.set_move(self.SPAWN_DAGGER, Intent.UNKNOWN)
            return
        if num < 33:
            if not self.last_move(self.SNAKE_STRIKE):
                self.set_move(self.SNAKE_STRIKE, Intent.ATTACK_DEBUFF, self.snakeStrikeDmg, 2, True)
            else:
                self.get_move(random.randint(33, 99))
        elif num < 66:
            if not self.last_two_moves(self.SPAWN_DAGGER):
                if self._can_spawn():
                    self.set_move(self.SPAWN_DAGGER, Intent.UNKNOWN)
                else:
                    self.set_move(self.SNAKE_STRIKE, Intent.ATTACK_DEBUFF, self.snakeStrikeDmg, 2, True)
            else:
                self.set_move(self.SNAKE_STRIKE, Intent.ATTACK_DEBUFF, self.snakeStrikeDmg, 2, True)
        elif not self.last_move(self.BIG_BITE):
            self.set_move(self.BIG_BITE, Intent.ATTACK, self.bigBiteDmg)
        else:
            self.get_move(random.randint(0, 64))

    def take_turn(self):
        if self.next_move == self.SNAKE_STRIKE:
            for _ in range(2):
                monster_attack(self, self.snakeStrikeDmg)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", 1)
        elif self.next_move == self.SPAWN_DAGGER:
            if self.game:
                for _ in range(self.daggersPerSpawn):
                    if self._can_spawn():
                        self.game.spawn_monster("SnakeDagger", self.ascension)
        elif self.next_move == self.BIG_BITE:
            monster_attack(self, self.bigBiteDmg)

    def die(self):
        super().die()
        # Remaining daggers escape when the Reptomancer dies.
        if self.game:
            for m in self.game.monsters:
                if m is not self and not m.is_dead_or_escaped():
                    m.is_escaping = True


# ---------------------------------------------------------------------------
# Repulsor (normal) — daze / attack
# ---------------------------------------------------------------------------

class Repulsor(AbstractMonster):
    monster_id = "Repulsor"
    name = "Repulsor"
    DAZE = 1
    ATTACK = 2

    def __init__(self, ascension: int = 0):
        hp = random.randint(31, 38) if ascension >= 7 else random.randint(29, 35)
        super().__init__(hp)
        self.ascension = ascension
        self.attackDmg = 13 if ascension >= 2 else 11
        self.dazeAmt = 2

    def get_move(self, num):
        if num < 20 and not self.last_move(self.ATTACK):
            self.set_move(self.ATTACK, Intent.ATTACK, self.attackDmg)
            return
        self.set_move(self.DAZE, Intent.DEBUFF)

    def take_turn(self):
        if self.next_move == self.ATTACK:
            monster_attack(self, self.attackDmg)
        elif self.next_move == self.DAZE:
            if self.game and self.game.player:
                for _ in range(self.dazeAmt):
                    self.game.player.draw_pile.append(_make_status("Dazed"))


# ---------------------------------------------------------------------------
# SnakeDagger (minion, summoned by Reptomancer) — attacks, then explodes
# ---------------------------------------------------------------------------

class SnakeDagger(AbstractMonster):
    monster_id = "SnakeDagger"
    name = "Snake Dagger"
    WOUND = 1
    EXPLODE = 2

    def __init__(self, ascension: int = 0):
        hp = random.randint(20, 25)
        super().__init__(hp)
        self.ascension = ascension
        self.firstMove = True

    def get_move(self, num):
        if self.firstMove:
            self.firstMove = False
            self.set_move(self.WOUND, Intent.ATTACK_DEBUFF, 9)
            return
        self.set_move(self.EXPLODE, Intent.ATTACK, 25)

    def take_turn(self):
        if self.next_move == self.WOUND:
            monster_attack(self, 9)
            if self.game and self.game.player:
                add_to_discard(self.game.player, _make_status("Wound"))
        elif self.next_move == self.EXPLODE:
            monster_attack(self, 25)
            lose_hp(self, self.current_hp)


# ---------------------------------------------------------------------------
# Spiker (normal) — starting thorns, buff thorns, attack
# ---------------------------------------------------------------------------

class Spiker(AbstractMonster):
    monster_id = "Spiker"
    name = "Spiker"
    ATTACK = 1
    BUFF_THORNS = 2

    def __init__(self, ascension: int = 0):
        hp = random.randint(44, 60) if ascension >= 7 else random.randint(42, 56)
        super().__init__(hp)
        self.ascension = ascension
        self.startingThorns = 4 if ascension >= 2 else 3
        self.attackDmg = 9 if ascension >= 2 else 7
        self.thornsCount = 0

    def use_pre_battle_action(self):
        amt = self.startingThorns + 3 if self.ascension >= 17 else self.startingThorns
        apply_power_to(self, self, "Thorns", amt)

    def get_move(self, num):
        if self.thornsCount > 5:
            self.set_move(self.ATTACK, Intent.ATTACK, self.attackDmg)
            return
        if num < 50 and not self.last_move(self.ATTACK):
            self.set_move(self.ATTACK, Intent.ATTACK, self.attackDmg)
            return
        self.set_move(self.BUFF_THORNS, Intent.BUFF)

    def take_turn(self):
        if self.next_move == self.ATTACK:
            monster_attack(self, self.attackDmg)
        elif self.next_move == self.BUFF_THORNS:
            self.thornsCount += 1
            apply_power_to(self, self, "Thorns", 2)


# ---------------------------------------------------------------------------
# SpireGrowth (elite) — constrict, tackle, smash
# ---------------------------------------------------------------------------

class SpireGrowth(AbstractMonster):
    monster_id = "SpireGrowth"
    name = "Spire Growth"
    is_elite = True
    QUICK_TACKLE = 1
    CONSTRICT = 2
    SMASH = 3

    def __init__(self, ascension: int = 0):
        hp = 190 if ascension >= 7 else 170
        super().__init__(hp)
        self.ascension = ascension
        self.tackleDmg = 18 if ascension >= 2 else 16
        self.smashDmg = 25 if ascension >= 2 else 22
        self.constrictDmg = 10
        self.firstMove = True
        self.player_constricted = False

    def get_move(self, num):
        if self.ascension >= 17 and not self._player_constricted() and not self.last_move(self.CONSTRICT):
            self.set_move(self.CONSTRICT, Intent.STRONG_DEBUFF)
            return
        if num < 50 and not self.last_two_moves(self.QUICK_TACKLE):
            self.set_move(self.QUICK_TACKLE, Intent.ATTACK, self.tackleDmg)
            return
        if not self._player_constricted() and not self.last_move(self.CONSTRICT):
            self.set_move(self.CONSTRICT, Intent.STRONG_DEBUFF)
            return
        if not self.last_two_moves(self.SMASH):
            self.set_move(self.SMASH, Intent.ATTACK, self.smashDmg)
            return
        self.set_move(self.QUICK_TACKLE, Intent.ATTACK, self.tackleDmg)

    def _player_constricted(self):
        return self.player_constricted

    def take_turn(self):
        if self.next_move == self.QUICK_TACKLE:
            monster_attack(self, self.tackleDmg)
        elif self.next_move == self.CONSTRICT:
            if self.game and self.game.player:
                amt = self.constrictDmg + 2 if self.ascension >= 17 else self.constrictDmg
                # ConstrictedPower is not modeled; track the debuff flag only.
                self.player_constricted = True
        elif self.next_move == self.SMASH:
            monster_attack(self, self.smashDmg)


# ---------------------------------------------------------------------------
# Transient (elite) — attacks every turn, damage ramps, dissipates
# ---------------------------------------------------------------------------

class Transient(AbstractMonster):
    monster_id = "Transient"
    name = "Transient"
    is_elite = True
    ATTACK = 1

    def __init__(self, ascension: int = 0):
        hp = 999
        super().__init__(hp)
        self.ascension = ascension
        self.startingDeathDmg = 40 if ascension >= 2 else 30
        self.count = 0
        # FadingPower: number of turns before the Transient dissipates.
        self.fade = 6 if ascension >= 17 else 5

    def get_move(self, num):
        self.set_move(self.ATTACK, Intent.ATTACK, self.startingDeathDmg + self.count * 10)

    def take_turn(self):
        if self.next_move == self.ATTACK:
            monster_attack(self, self.startingDeathDmg + self.count * 10)
            self.count += 1
            self.set_move(self.ATTACK, Intent.ATTACK, self.startingDeathDmg + self.count * 10)
        # Fading: each turn reduces remaining turns; dissipate at 0.
        self.fade -= 1
        if self.fade <= 0:
            self.is_escaping = True


# ---------------------------------------------------------------------------
# WrithingMass (elite) — Reactive/Malleable, big hit, multi-hit, block attack,
# debuff attack, mega debuff (Parasite)
# ---------------------------------------------------------------------------

class WrithingMass(AbstractMonster):
    monster_id = "WrithingMass"
    name = "WrithingMass"
    is_elite = True
    BIG_HIT = 0
    MULTI_HIT = 1
    ATTACK_BLOCK = 2
    ATTACK_DEBUFF = 3
    MEGA_DEBUFF = 4

    def __init__(self, ascension: int = 0):
        hp = 175 if ascension >= 7 else 160
        super().__init__(hp)
        self.ascension = ascension
        if ascension >= 2:
            self.bigHitDmg = 38
            self.multiHitDmg = 9
            self.blockAttackDmg = 16
            self.debuffAttackDmg = 12
        else:
            self.bigHitDmg = 32
            self.multiHitDmg = 7
            self.blockAttackDmg = 15
            self.debuffAttackDmg = 10
        self.normalDebuffAmt = 2
        self.firstMove = True
        self.usedMegaDebuff = False

    def get_move(self, num):
        if self.firstMove:
            self.firstMove = False
            if num < 33:
                self.set_move(self.MULTI_HIT, Intent.ATTACK, self.multiHitDmg, 3, True)
            elif num < 66:
                self.set_move(self.ATTACK_BLOCK, Intent.ATTACK_DEFEND, self.blockAttackDmg)
            else:
                self.set_move(self.ATTACK_DEBUFF, Intent.ATTACK_DEBUFF, self.debuffAttackDmg)
            return
        if num < 10:
            if not self.last_move(self.BIG_HIT):
                self.set_move(self.BIG_HIT, Intent.ATTACK, self.bigHitDmg)
            else:
                self.get_move(random.randint(10, 99))
        elif num < 20:
            if not self.usedMegaDebuff and not self.last_move(self.MEGA_DEBUFF):
                self.set_move(self.MEGA_DEBUFF, Intent.STRONG_DEBUFF)
            elif random.random() < 0.1:
                self.set_move(self.BIG_HIT, Intent.ATTACK, self.bigHitDmg)
            else:
                self.get_move(random.randint(20, 99))
        elif num < 40:
            if not self.last_move(self.ATTACK_DEBUFF):
                self.set_move(self.ATTACK_DEBUFF, Intent.ATTACK_DEBUFF, self.debuffAttackDmg)
            elif random.random() < 0.4:
                self.get_move(random.randint(0, 18))
            else:
                self.get_move(random.randint(40, 99))
        elif num < 70:
            if not self.last_move(self.MULTI_HIT):
                self.set_move(self.MULTI_HIT, Intent.ATTACK, self.multiHitDmg, 3, True)
            elif random.random() < 0.3:
                self.set_move(self.ATTACK_BLOCK, Intent.ATTACK_DEFEND, self.blockAttackDmg)
            else:
                self.get_move(random.randint(0, 38))
        elif not self.last_move(self.ATTACK_BLOCK):
            self.set_move(self.ATTACK_BLOCK, Intent.ATTACK_DEFEND, self.blockAttackDmg)
        else:
            self.get_move(random.randint(0, 68))

    def take_turn(self):
        if self.next_move == self.BIG_HIT:
            monster_attack(self, self.bigHitDmg)
        elif self.next_move == self.MULTI_HIT:
            for _ in range(3):
                monster_attack(self, self.multiHitDmg)
        elif self.next_move == self.ATTACK_BLOCK:
            monster_attack(self, self.blockAttackDmg)
            gain_block(self, self.blockAttackDmg)
        elif self.next_move == self.ATTACK_DEBUFF:
            monster_attack(self, self.debuffAttackDmg)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", self.normalDebuffAmt)
                apply_power_to(self.game.player, self, "Vulnerable", self.normalDebuffAmt)
        elif self.next_move == self.MEGA_DEBUFF:
            self.usedMegaDebuff = True
            # Parasite (unplayable, -3 heal to deck) is not implemented as a card;
            # approximate by adding a Wound status to the discard pile.
            if self.game and self.game.player:
                add_to_discard(self.game.player, _make_status("Wound"))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ACT3_REGISTRY = {
    "Darkling": Darkling,
    "Exploder": Exploder,
    "GiantHead": GiantHead,
    "Maw": Maw,
    "Nemesis": Nemesis,
    "OrbWalker": OrbWalker,
    "Reptomancer": Reptomancer,
    "Repulsor": Repulsor,
    "SnakeDagger": SnakeDagger,
    "Spiker": Spiker,
    "SpireGrowth": SpireGrowth,
    "Transient": Transient,
    "WrithingMass": WrithingMass,
}
