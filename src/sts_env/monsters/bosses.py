"""Act 1 bosses: SlimeBoss, Hexaghost, The Guardian.

Ports of decompiled/com/megacrit/cardcrawl/monsters/exordium/*.java.
Values and mechanics follow the game source (HP, damage, intent loops,
split mechanics). Multi-monster summoning is supported via GameContext.spawn.
"""
from __future__ import annotations

import random
from typing import List, Optional

from ..monster import AbstractMonster, Intent
from ..damage_info import DamageInfo
from ..game import (monster_attack, apply_power_to, add_to_discard,
                    gain_block, deal_damage, lose_hp)


# ---------------------------------------------------------------------------
# SlimeBoss — 140 HP, splits at 50% into SpikeSlime_L + AcidSlime_L
# ---------------------------------------------------------------------------

def _make_slimed():
    """Create a Slimed status card (uses the real card implementation)."""
    from ..cards.ironclad import create_card
    return create_card("Slimed")


class SlimeBoss(AbstractMonster):
    monster_id = "SlimeBoss"
    name = "Slime Boss"
    is_boss = True

    SLAM = 1
    PREP_SLAM = 2
    SPLIT = 3
    STICKY = 4

    def __init__(self, ascension: int = 0):
        hp = 150 if ascension >= 9 else 140
        super().__init__(hp)
        self.ascension = ascension
        self.tackle_dmg = 10 if ascension >= 4 else 9
        self.slam_dmg = 38 if ascension >= 4 else 35
        self.attacks = [DamageInfo(self, self.tackle_dmg),
                        DamageInfo(self, self.slam_dmg)]
        self.first_turn = True
        self.split_triggered = False
        self.move_history = []

    def get_move(self, num):
        if self.first_turn:
            self.first_turn = False
            self.set_move(self.STICKY, Intent.STRONG_DEBUFF)

    def take_turn(self):
        if self.next_move == self.STICKY:
            # make 3 Slimed cards in discard (A19: 5)
            n = 5 if self.ascension >= 19 else 3
            for _ in range(n):
                if self.game and self.game.player:
                    add_to_discard(self.game.player, _make_slimed())
            self.set_move(self.PREP_SLAM, Intent.UNKNOWN)
        elif self.next_move == self.PREP_SLAM:
            self.set_move(self.SLAM, Intent.ATTACK, self.slam_dmg)
        elif self.next_move == self.SLAM:
            monster_attack(self, self.slam_dmg)
            self.set_move(self.STICKY, Intent.STRONG_DEBUFF)
        elif self.next_move == self.SPLIT:
            # split into SpikeSlime_L + AcidSlime_L with current HP
            if self.game:
                g = self.game
                hp = max(1, self.current_hp)
                g.spawn_monster("SpikeSlime_L", self.ascension)
                g.spawn_monster("AcidSlime_L", self.ascension)
                # set their HP to match the boss's remaining (game does this)
                for m in g.monsters:
                    if m.monster_id in ("SpikeSlime_L", "AcidSlime_L"):
                        m.current_hp = hp
                        m.max_hp = max(hp, m.max_hp)
            self.current_hp = 0  # boss dies from splitting
            self.half_dead = True  # mark non-targetable (mirrors SuicideAction)
            self.is_dying = True
            self.set_move(self.SPLIT, Intent.UNKNOWN)

    def damage(self, info: DamageInfo) -> None:
        super().damage(info)
        # trigger split at <= 50% HP (like the game's SplitPower)
        if (not self.split_triggered and not self.is_dead
                and self.current_hp > 0
                and self.current_hp <= self.max_hp / 2.0
                and self.next_move != self.SPLIT):
            self.split_triggered = True
            self.set_move(self.SPLIT, Intent.UNKNOWN)
            self.create_intent()


# ---------------------------------------------------------------------------
# Spike Slime (L) — splits into two SpikeSlime_M
# ---------------------------------------------------------------------------

class SpikeSlimeL(AbstractMonster):
    monster_id = "SpikeSlime_L"
    name = "Spike Slime (L)"
    is_boss = True  # spawned by boss, counts as part of the encounter

    FLAME_TACKLE = 1
    SPLIT = 3
    FRAIL_LICK = 4

    def __init__(self, ascension: int = 0):
        hp = random.randint(67, 73) if ascension >= 7 else random.randint(64, 70)
        super().__init__(hp)
        self.ascension = ascension
        self.tackle_dmg = 18 if ascension >= 2 else 16
        self.attacks = [DamageInfo(self, self.tackle_dmg)]
        self.split_triggered = False

    def get_move(self, num):
        if self.ascension >= 17:
            if num < 30:
                if self.last_two_moves(self.FLAME_TACKLE):
                    self.set_move(self.FRAIL_LICK, Intent.DEBUFF)
                else:
                    self.set_move(self.FLAME_TACKLE, Intent.ATTACK_DEBUFF, self.tackle_dmg)
            elif self.last_move(self.FRAIL_LICK):
                self.set_move(self.FLAME_TACKLE, Intent.ATTACK_DEBUFF, self.tackle_dmg)
            else:
                self.set_move(self.FRAIL_LICK, Intent.DEBUFF)
        elif num < 30:
            if self.last_two_moves(self.FLAME_TACKLE):
                self.set_move(self.FRAIL_LICK, Intent.DEBUFF)
            else:
                self.set_move(self.FLAME_TACKLE, Intent.ATTACK_DEBUFF, self.tackle_dmg)
        elif self.last_two_moves(self.FRAIL_LICK):
            self.set_move(self.FLAME_TACKLE, Intent.ATTACK_DEBUFF, self.tackle_dmg)
        else:
            self.set_move(self.FRAIL_LICK, Intent.DEBUFF)

    def take_turn(self):
        if self.next_move == self.FLAME_TACKLE:
            monster_attack(self, self.tackle_dmg)
            if self.game and self.game.player:
                add_to_discard(self.game.player, _make_slimed())
        elif self.next_move == self.FRAIL_LICK:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Frail", 2)
        elif self.next_move == self.SPLIT:
            if self.game:
                g = self.game
                hp = max(1, self.current_hp)
                g.spawn_monster("SpikeSlime_M", self.ascension)
                g.spawn_monster("SpikeSlime_M", self.ascension)
                for m in g.monsters:
                    if m.monster_id == "SpikeSlime_M" and m is not self:
                        m.current_hp = hp
                        m.max_hp = max(hp, m.max_hp)
            self.current_hp = 0
            self.half_dead = True
            self.is_dying = True
            self.set_move(self.SPLIT, Intent.UNKNOWN)

    def damage(self, info: DamageInfo) -> None:
        super().damage(info)
        if (not self.split_triggered and not self.is_dead
                and self.current_hp > 0
                and self.current_hp <= self.max_hp / 2.0
                and self.next_move != self.SPLIT):
            self.split_triggered = True
            self.set_move(self.SPLIT, Intent.UNKNOWN)
            self.create_intent()


# ---------------------------------------------------------------------------
# Acid Slime (L) — splits into two AcidSlime_M
# ---------------------------------------------------------------------------

class AcidSlimeL(AbstractMonster):
    monster_id = "AcidSlime_L"
    name = "Acid Slime (L)"
    is_boss = True

    SLIME_TACKLE = 1
    NORMAL_TACKLE = 2
    SPLIT = 3
    WEAK_LICK = 4

    def __init__(self, ascension: int = 0):
        hp = random.randint(65, 69) if ascension < 7 else random.randint(68, 72)
        super().__init__(hp)
        self.ascension = ascension
        self.weak_tackle_dmg = 12 if ascension >= 2 else 11
        self.normal_tackle_dmg = 18 if ascension >= 2 else 16
        self.attacks = [DamageInfo(self, self.weak_tackle_dmg),
                        DamageInfo(self, self.normal_tackle_dmg)]
        self.split_triggered = False

    def get_move(self, num):
        if self.ascension >= 17:
            if num < 30:
                if not self.last_two_moves(self.SLIME_TACKLE):
                    self.set_move(self.SLIME_TACKLE, Intent.ATTACK_DEBUFF, self.weak_tackle_dmg)
                else:
                    self.set_move(self.NORMAL_TACKLE, Intent.ATTACK, self.normal_tackle_dmg)
            else:
                if not self.last_two_moves(self.WEAK_LICK):
                    self.set_move(self.WEAK_LICK, Intent.DEBUFF)
                else:
                    self.set_move(self.NORMAL_TACKLE, Intent.ATTACK, self.normal_tackle_dmg)
        elif num < 40:
            if not self.last_two_moves(self.SLIME_TACKLE):
                self.set_move(self.SLIME_TACKLE, Intent.ATTACK_DEBUFF, self.weak_tackle_dmg)
            else:
                self.set_move(self.NORMAL_TACKLE, Intent.ATTACK, self.normal_tackle_dmg)
        elif num < 70:
            self.set_move(self.NORMAL_TACKLE, Intent.ATTACK, self.normal_tackle_dmg)
        else:
            self.set_move(self.WEAK_LICK, Intent.DEBUFF)

    def take_turn(self):
        if self.next_move == self.SLIME_TACKLE:
            monster_attack(self, self.weak_tackle_dmg)
            if self.game and self.game.player:
                add_to_discard(self.game.player, _make_slimed())
        elif self.next_move == self.NORMAL_TACKLE:
            monster_attack(self, self.normal_tackle_dmg)
        elif self.next_move == self.WEAK_LICK:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", 2)
        elif self.next_move == self.SPLIT:
            if self.game:
                g = self.game
                hp = max(1, self.current_hp)
                g.spawn_monster("AcidSlime_M", self.ascension)
                g.spawn_monster("AcidSlime_M", self.ascension)
                for m in g.monsters:
                    if m.monster_id == "AcidSlime_M" and m is not self:
                        m.current_hp = hp
                        m.max_hp = max(hp, m.max_hp)
            self.current_hp = 0
            self.half_dead = True
            self.is_dying = True
            self.set_move(self.SPLIT, Intent.UNKNOWN)

    def damage(self, info: DamageInfo) -> None:
        super().damage(info)
        if (not self.split_triggered and not self.is_dead
                and self.current_hp > 0
                and self.current_hp <= self.max_hp / 2.0
                and self.next_move != self.SPLIT):
            self.split_triggered = True
            self.set_move(self.SPLIT, Intent.UNKNOWN)
            self.create_intent()


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Hexaghost — 250 HP, 6 orbs, Divider (HP/12+1 x6), Burn
# ---------------------------------------------------------------------------

class Hexaghost(AbstractMonster):
    monster_id = "Hexaghost"
    name = "Hexaghost"
    is_boss = True

    DIVIDER = 1
    TACKLE = 2
    INFLAME = 3
    SEAR = 4
    ACTIVATE = 5
    INFERNO = 6

    def __init__(self, ascension: int = 0):
        hp = 264 if ascension >= 9 else 250
        super().__init__(hp)
        self.ascension = ascension
        if ascension >= 19:
            self.str_amount = 3
            self.sear_burn_count = 2
            self.fire_tackle_dmg = 6
            self.inferno_dmg = 3
        elif ascension >= 4:
            self.str_amount = 2
            self.sear_burn_count = 1
            self.fire_tackle_dmg = 6
            self.inferno_dmg = 3
        else:
            self.str_amount = 2
            self.sear_burn_count = 1
            self.fire_tackle_dmg = 5
            self.inferno_dmg = 2
        self.sear_dmg = 6
        self.strengthen_block = 12
        self.fire_tackle_count = 2
        self.inferno_hits = 6
        self.activated = False
        self.orb_active_count = 0
        self.attacks = [DamageInfo(self, self.fire_tackle_dmg),
                        DamageInfo(self, self.sear_dmg),
                        DamageInfo(self, -1),
                        DamageInfo(self, self.inferno_dmg)]

    def get_move(self, num):
        if not self.activated:
            self.activated = True
            self.set_move(self.ACTIVATE, Intent.UNKNOWN)
        else:
            # orb cycle: 0=SEAR, 1=TACKLE, 2=SEAR, 3=INFLAME, 4=TACKLE,
            # 5=SEAR, 6=INFERNO (then resets)
            orb = self.orb_active_count % 7
            if orb == 0 or orb == 2 or orb == 5:
                self.set_move(self.SEAR, Intent.ATTACK_DEBUFF, self.sear_dmg)
            elif orb == 1 or orb == 4:
                self.set_move(self.TACKLE, Intent.ATTACK, self.fire_tackle_dmg,
                              self.fire_tackle_count, True)
            elif orb == 3:
                self.set_move(self.INFLAME, Intent.DEFEND_BUFF)
            else:  # orb == 6
                self.set_move(self.INFERNO, Intent.ATTACK_DEBUFF, self.inferno_dmg,
                              self.inferno_hits, True)

    def take_turn(self):
        if self.next_move == self.ACTIVATE:
            # Divider: HP/12 + 1, 6 hits
            d = self.game.player.current_hp // 12 + 1 if self.game else 1
            self.set_move(self.DIVIDER, Intent.ATTACK, d, 6, True)
        elif self.next_move == self.DIVIDER:
            d = self.game.player.current_hp // 12 + 1 if self.game else 1
            for _ in range(6):
                monster_attack(self, d)
            self.orb_active_count = 0
        elif self.next_move == self.TACKLE:
            for _ in range(self.fire_tackle_count):
                monster_attack(self, self.fire_tackle_dmg)
            self.orb_active_count += 1
        elif self.next_move == self.SEAR:
            monster_attack(self, self.sear_dmg)
            if self.game and self.game.player:
                from ..cards.ironclad import create_card
                for _ in range(self.sear_burn_count):
                    add_to_discard(self.game.player, create_card("Burn"))
            self.orb_active_count += 1
        elif self.next_move == self.INFLAME:
            gain_block(self, self.strengthen_block)
            if self.game:
                apply_power_to(self, self, "Strength", self.str_amount)
            self.orb_active_count += 1
        elif self.next_move == self.INFERNO:
            for _ in range(self.inferno_hits):
                monster_attack(self, self.inferno_dmg)
            self.orb_active_count = 0


# ---------------------------------------------------------------------------
# The Guardian — 240 HP, offensive/defensive modes, thorns
# ---------------------------------------------------------------------------

class TheGuardian(AbstractMonster):
    monster_id = "TheGuardian"
    name = "The Guardian"
    is_boss = True

    CLOSE_UP = 1
    FIERCE_BASH = 2
    ROLL_ATTACK = 3
    TWIN_SLAM = 4
    WHIRLWIND = 5
    CHARGE_UP = 6
    VENT_STEAM = 7

    def __init__(self, ascension: int = 0):
        hp = 250 if ascension >= 9 else 240
        super().__init__(hp)
        self.ascension = ascension
        if ascension >= 19:
            self.dmg_threshold = 40
            self.thorns_dmg = 4
        elif ascension >= 9:
            self.dmg_threshold = 35
            self.thorns_dmg = 3
        else:
            self.dmg_threshold = 30
            self.thorns_dmg = 3
        self.fierce_bash_dmg = 36 if ascension >= 4 else 32
        self.roll_dmg = 10 if ascension >= 4 else 9
        self.whirlwind_dmg = 5
        self.twin_slam_dmg = 8
        self.whirlwind_count = 4
        self.block_amount = 9
        self.vent_debuff = 2
        self.is_open = True
        self.close_up_triggered = False
        self.mode_shift = False
        self.dmg_taken = 0
        self.attacks = [DamageInfo(self, self.fierce_bash_dmg),
                        DamageInfo(self, self.roll_dmg),
                        DamageInfo(self, self.whirlwind_dmg),
                        DamageInfo(self, self.twin_slam_dmg)]

    def get_move(self, num):
        if self.mode_shift:
            # defensive mode: alternate charge up / close up
            if not self.is_open:
                self.set_move(self.CHARGE_UP, Intent.DEFEND)
            else:
                self.set_move(self.ROLL_ATTACK, Intent.ATTACK, self.roll_dmg)
        else:
            # offensive mode cycle
            if num < 25:
                if not self.last_two_moves(self.FIERCE_BASH):
                    self.set_move(self.FIERCE_BASH, Intent.ATTACK, self.fierce_bash_dmg)
                else:
                    self.set_move(self.VENT_STEAM, Intent.STRONG_DEBUFF)
            elif num < 50:
                self.set_move(self.VENT_STEAM, Intent.STRONG_DEBUFF)
            else:
                self.set_move(self.ROLL_ATTACK, Intent.ATTACK, self.roll_dmg)

    def take_turn(self):
        if self.next_move == self.FIERCE_BASH:
            monster_attack(self, self.fierce_bash_dmg)
            self.set_move(self.VENT_STEAM, Intent.STRONG_DEBUFF)
        elif self.next_move == self.VENT_STEAM:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", self.vent_debuff)
                apply_power_to(self.game.player, self, "Vulnerable", self.vent_debuff)
            self.set_move(self.WHIRLWIND, Intent.ATTACK, self.whirlwind_dmg,
                          self.whirlwind_count, True)
        elif self.next_move == self.ROLL_ATTACK:
            monster_attack(self, self.roll_dmg)
            self.set_move(self.TWIN_SLAM, Intent.ATTACK_BUFF, self.twin_slam_dmg, 2, True)
        elif self.next_move == self.TWIN_SLAM:
            for _ in range(2):
                monster_attack(self, self.twin_slam_dmg)
            self.set_move(self.WHIRLWIND, Intent.ATTACK, self.whirlwind_dmg,
                          self.whirlwind_count, True)
        elif self.next_move == self.WHIRLWIND:
            for _ in range(self.whirlwind_count):
                monster_attack(self, self.whirlwind_dmg)
            self.set_move(self.ROLL_ATTACK, Intent.ATTACK, self.roll_dmg)
        elif self.next_move == self.CHARGE_UP:
            gain_block(self, self.block_amount)
            self.is_open = True
            self.set_move(self.ROLL_ATTACK, Intent.ATTACK, self.roll_dmg)
        elif self.next_move == self.CLOSE_UP:
            # defensive mode: gain thorns
            apply_power_to(self, self, "Thorns", self.thorns_dmg)
            self.is_open = False
            self.set_move(self.ROLL_ATTACK, Intent.ATTACK, self.roll_dmg)

    def damage(self, info: DamageInfo) -> None:
        # mode shift: after taking 30 damage, enter defensive mode
        prev = self.current_hp
        super().damage(info)
        taken = prev - self.current_hp
        if taken > 0 and not self.mode_shift:
            self.dmg_taken += taken
            if self.dmg_taken >= self.dmg_threshold:
                self.mode_shift = True
                self.dmg_taken = 0
                self.set_move(self.CLOSE_UP, Intent.BUFF)
                self.create_intent()


# ---------------------------------------------------------------------------
# Act 2 bosses
# ---------------------------------------------------------------------------

class TorchHead(AbstractMonster):
    """Torch Head — summoned by TheCollector."""
    monster_id = "TorchHead"
    name = "Torch Head"
    is_boss = True

    def __init__(self, ascension: int = 0):
        hp = random.randint(38, 40)
        super().__init__(hp)
        self.ascension = ascension
        self.attack_dmg = 7

    def get_move(self, num):
        self.set_move(1, Intent.ATTACK, self.attack_dmg)

    def take_turn(self):
        monster_attack(self, self.attack_dmg)


class BronzeOrb(AbstractMonster):
    """Bronze Orb — summoned by BronzeAutomaton."""
    monster_id = "BronzeOrb"
    name = "Bronze Orb"
    is_boss = True

    def __init__(self, ascension: int = 0):
        hp = random.randint(52, 58)
        super().__init__(hp)
        self.ascension = ascension
        self.beam_dmg = 8
        self.block_amt = 12

    def get_move(self, num):
        self.set_move(1, Intent.ATTACK_DEFEND, self.beam_dmg)

    def take_turn(self):
        monster_attack(self, self.beam_dmg)
        gain_block(self, self.block_amt)


class Champ(AbstractMonster):
    """The Champ — 420 HP, executes at <50%."""
    monster_id = "Champ"
    name = "The Champ"
    is_boss = True

    LIMIT_BREAK = 7
    SLASH = 1
    STANCE = 2
    EXECUTE = 3
    SLAP = 4
    BUFF = 5
    DEBUFF = 6

    def __init__(self, ascension: int = 0):
        hp = 440 if ascension >= 9 else 420
        super().__init__(hp)
        self.ascension = ascension
        if ascension >= 4:
            self.slash_dmg = 18
            self.slap_dmg = 14
            self.str_amt = 4 if ascension >= 19 else 3
            self.forge_amt = 7 if ascension >= 19 else (6 if ascension >= 9 else 5)
            self.block_amt = 20 if ascension >= 19 else (18 if ascension >= 9 else 15)
        else:
            self.slash_dmg = 16
            self.slap_dmg = 12
            self.str_amt = 2
            self.forge_amt = 5
            self.block_amt = 15
        self.execute_dmg = 10
        self.debuff_amt = 2
        self.exec_count = 2
        self.num_turns = 0
        self.forge_times = 0
        self.forge_threshold = 2
        self.threshold_reached = False
        self.attacks = [DamageInfo(self, self.slash_dmg),
                        DamageInfo(self, self.execute_dmg),
                        DamageInfo(self, self.slap_dmg)]

    def get_move(self, num):
        self.num_turns += 1
        if self.current_hp < self.max_hp / 2 and not self.threshold_reached:
            self.threshold_reached = True
            self.set_move(self.LIMIT_BREAK, Intent.BUFF)
            return
        if (not self.last_move(self.EXECUTE) and not self.last_move_before(self.EXECUTE)
                and self.threshold_reached):
            self.set_move(self.EXECUTE, Intent.ATTACK, self.execute_dmg, 2, True)
            return
        if self.num_turns == 4 and not self.threshold_reached:
            self.set_move(self.DEBUFF, Intent.DEBUFF)
            self.num_turns = 0
            return
        if not self.last_move(self.STANCE) and self.forge_times < self.forge_threshold and num <= 15:
            self.forge_times += 1
            self.set_move(self.STANCE, Intent.DEFEND_BUFF)
            return
        if not self.last_move(self.BUFF) and not self.last_move(self.STANCE) and num <= 30:
            self.set_move(self.BUFF, Intent.BUFF)
            return
        if not self.last_move(self.SLAP) and num <= 55:
            self.set_move(self.SLAP, Intent.ATTACK_DEBUFF, self.slap_dmg)
            return
        if not self.last_move(self.SLASH):
            self.set_move(self.SLASH, Intent.ATTACK, self.slash_dmg)
        else:
            self.set_move(self.SLAP, Intent.ATTACK_DEBUFF, self.slap_dmg)

    def take_turn(self):
        if self.next_move == self.LIMIT_BREAK:
            # remove debuffs, gain 3x strength
            self.powers = [p for p in self.powers if p.type != "DEBUFF"]
            apply_power_to(self, self, "Strength", self.str_amt * 3)
        elif self.next_move == self.SLASH:
            monster_attack(self, self.slash_dmg)
        elif self.next_move == self.STANCE:
            gain_block(self, self.block_amt)
            apply_power_to(self, self, "Metallicize", self.forge_amt)
        elif self.next_move == self.EXECUTE:
            for _ in range(self.exec_count):
                monster_attack(self, self.execute_dmg)
        elif self.next_move == self.SLAP:
            monster_attack(self, self.slap_dmg)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Frail", self.debuff_amt)
                apply_power_to(self.game.player, self, "Vulnerable", self.debuff_amt)
        elif self.next_move == self.BUFF:
            apply_power_to(self, self, "Strength", self.str_amt)
        elif self.next_move == self.DEBUFF:
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Weakened", self.debuff_amt)
                apply_power_to(self.game.player, self, "Vulnerable", self.debuff_amt)


class BronzeAutomaton(AbstractMonster):
    """Bronze Automaton — 300 HP, summons Bronze Orbs, beam every 4 turns."""
    monster_id = "BronzeAutomaton"
    name = "Bronze Automaton"
    is_boss = True

    FLAIL = 1
    BEAM = 2
    STUN = 3
    SUMMON = 4
    BUFF = 5

    def __init__(self, ascension: int = 0):
        hp = 320 if ascension >= 9 else 300
        super().__init__(hp)
        self.ascension = ascension
        if ascension >= 4:
            self.flail_dmg = 8
            self.beam_dmg = 50
            self.str_amt = 4
        else:
            self.flail_dmg = 7
            self.beam_dmg = 45
            self.str_amt = 3
        self.block_amt = 12 if ascension >= 9 else 9
        self.num_turns = 0
        self.attacks = [DamageInfo(self, self.flail_dmg),
                        DamageInfo(self, self.beam_dmg)]

    def get_move(self, num):
        self.num_turns += 1
        if self.num_turns == 4:
            self.set_move(self.BEAM, Intent.ATTACK, self.beam_dmg)
            self.num_turns = 0
            return
        if num <= 25 and not self.last_move(self.BUFF):
            self.set_move(self.BUFF, Intent.DEFEND_BUFF)
            return
        if num <= 60:
            self.set_move(self.STUN, Intent.STUN)
            return
        if not self.last_move(self.FLAIL):
            self.set_move(self.FLAIL, Intent.ATTACK, self.flail_dmg, 2, True)
        else:
            self.set_move(self.BUFF, Intent.DEFEND_BUFF)

    def take_turn(self):
        if self.next_move == self.SUMMON:
            if self.game:
                g = self.game
                g.spawn_monster("BronzeOrb", self.ascension)
                g.spawn_monster("BronzeOrb", self.ascension)
            self.set_move(self.FLAIL, Intent.ATTACK, self.flail_dmg, 2, True)
        elif self.next_move == self.FLAIL:
            for _ in range(2):
                monster_attack(self, self.flail_dmg)
        elif self.next_move == self.BEAM:
            monster_attack(self, self.beam_dmg)
        elif self.next_move == self.STUN:
            pass  # stun in game just plays animation; no lasting effect here
        elif self.next_move == self.BUFF:
            gain_block(self, self.block_amt)
            apply_power_to(self, self, "Strength", self.str_amt)


class TheCollector(AbstractMonster):
    """The Collector — 282 HP, summons Torch Heads, mega-debuff."""
    monster_id = "TheCollector"
    name = "The Collector"
    is_boss = True

    SUMMON = 1
    RAKE = 2
    DEFEND = 3
    MEGA_DEBUFF = 4
    SUMMON2 = 5

    def __init__(self, ascension: int = 0):
        hp = 300 if ascension >= 9 else 282
        super().__init__(hp)
        self.ascension = ascension
        if ascension >= 19:
            self.rake_dmg = 21
            self.str_amt = 5
        elif ascension >= 4:
            self.rake_dmg = 21
            self.str_amt = 4
        else:
            self.rake_dmg = 18
            self.str_amt = 3
        self.block_amt = 18 if ascension >= 9 else 15
        self.mega_debuff_amt = 3
        self.is_open = False
        self.attacks = [DamageInfo(self, self.rake_dmg)]

    def get_move(self, num):
        if not self.is_open:
            self.is_open = True
            self.set_move(self.SUMMON, Intent.UNKNOWN)
            return
        if self.is_minion_dead() and num <= 25 and not self.last_move(self.SUMMON2):
            self.set_move(self.SUMMON2, Intent.UNKNOWN)
            return
        if num <= 70 and not self.last_two_moves(self.RAKE):
            self.set_move(self.RAKE, Intent.ATTACK, self.rake_dmg)
            return
        if num <= 85:
            self.set_move(self.MEGA_DEBUFF, Intent.STRONG_DEBUFF)
            return
        self.set_move(self.DEFEND, Intent.DEFEND_BUFF)

    def is_minion_dead(self) -> bool:
        if not self.game:
            return False
        return all(m.is_dead_or_escaped() for m in self.game.monsters
                   if m is not self)

    def take_turn(self):
        if self.next_move == self.SUMMON or self.next_move == self.SUMMON2:
            if self.game:
                g = self.game
                # summon 2-3 Torch Heads
                n = 2 if self.next_move == self.SUMMON else 3
                for _ in range(n):
                    g.spawn_monster("TorchHead", self.ascension)
            self.set_move(self.RAKE, Intent.ATTACK, self.rake_dmg)
        elif self.next_move == self.RAKE:
            monster_attack(self, self.rake_dmg)
        elif self.next_move == self.DEFEND:
            gain_block(self, self.block_amt)
        elif self.next_move == self.MEGA_DEBUFF:
            if self.game and self.game.player:
                p = self.game.player
                apply_power_to(p, self, "Weakened", self.mega_debuff_amt)
                apply_power_to(p, self, "Vulnerable", self.mega_debuff_amt)
                apply_power_to(p, self, "Frail", self.mega_debuff_amt)


# ---------------------------------------------------------------------------
# Act 3 bosses
# ---------------------------------------------------------------------------

class AwakenedOne(AbstractMonster):
    """Awakened One — 300 HP x2 phases, Dark Echo 40, summons cultists."""
    monster_id = "AwakenedOne"
    name = "Awakened One"
    is_boss = True

    SLASH = 1
    SOUL_SUCK = 2
    DARK_ECHO = 5
    SLUDGE = 6
    TACKLE = 8

    def __init__(self, ascension: int = 0):
        hp = 320 if ascension >= 9 else 300
        super().__init__(hp)
        self.ascension = ascension
        self.form1 = True  # phase 1 (after rebirth -> form2)
        self.first_turn = True
        self.reborn = False
        self.slash_dmg = 20
        self.ss_dmg = 6
        self.ss_amt = 4
        self.echo_dmg = 40
        self.sludge_dmg = 18
        self.tackle_dmg = 10
        self.attacks = [DamageInfo(self, self.slash_dmg),
                        DamageInfo(self, self.ss_dmg),
                        DamageInfo(self, self.echo_dmg),
                        DamageInfo(self, self.sludge_dmg),
                        DamageInfo(self, self.tackle_dmg)]

    def get_move(self, num):
        if self.form1:
            if self.first_turn:
                self.set_move(self.SLASH, Intent.ATTACK, self.slash_dmg)
                self.first_turn = False
                return
            if num < 25:
                if not self.last_move(self.SOUL_SUCK):
                    self.set_move(self.SOUL_SUCK, Intent.ATTACK, self.ss_dmg,
                                  self.ss_amt, True)
                else:
                    self.set_move(self.SLASH, Intent.ATTACK, self.slash_dmg)
            elif not self.last_two_moves(self.SLASH):
                self.set_move(self.SLASH, Intent.ATTACK, self.slash_dmg)
            else:
                self.set_move(self.SOUL_SUCK, Intent.ATTACK, self.ss_dmg,
                              self.ss_amt, True)
        else:
            if self.first_turn:
                self.set_move(self.DARK_ECHO, Intent.ATTACK, self.echo_dmg)
                return
            if num < 50:
                if not self.last_two_moves(self.SLUDGE):
                    self.set_move(self.SLUDGE, Intent.ATTACK_DEBUFF, self.sludge_dmg)
                else:
                    self.set_move(self.TACKLE, Intent.ATTACK, self.tackle_dmg, 3, True)
            elif not self.last_two_moves(self.TACKLE):
                self.set_move(self.TACKLE, Intent.ATTACK, self.tackle_dmg, 3, True)
            else:
                self.set_move(self.SLUDGE, Intent.ATTACK_DEBUFF, self.sludge_dmg)

    def take_turn(self):
        if self.next_move == self.SLASH:
            monster_attack(self, self.slash_dmg)
        elif self.next_move == self.SOUL_SUCK:
            for _ in range(self.ss_amt):
                monster_attack(self, self.ss_dmg)
        elif self.next_move == self.DARK_ECHO:
            monster_attack(self, self.echo_dmg)
        elif self.next_move == self.SLUDGE:
            monster_attack(self, self.sludge_dmg)
        elif self.next_move == self.TACKLE:
            for _ in range(3):
                monster_attack(self, self.tackle_dmg)

    def damage(self, info: DamageInfo) -> None:
        # rebirth at death: heal to full, enter phase 2
        prev = self.current_hp
        super().damage(info)
        if self.current_hp <= 0 and not self.reborn and self.form1:
            self.reborn = True
            self.form1 = False
            self.first_turn = True
            self.current_hp = self.max_hp
            self.half_dead = False


class Donu(AbstractMonster):
    """Donu — 250 HP, circle (strength buff to both)."""
    monster_id = "Donu"
    name = "Donu"
    is_boss = True

    BEAM = 0
    CIRCLE = 2

    def __init__(self, ascension: int = 0):
        hp = 265 if ascension >= 9 else 250
        super().__init__(hp)
        self.ascension = ascension
        self.beam_dmg = 12 if ascension >= 4 else 10
        self.circle_str_amt = 3
        self.attacks = [DamageInfo(self, self.beam_dmg)]

    def get_move(self, num):
        if num < 50 or self.last_move(self.CIRCLE):
            self.set_move(self.BEAM, Intent.ATTACK, self.beam_dmg, 2, True)
        else:
            self.set_move(self.CIRCLE, Intent.BUFF)

    def take_turn(self):
        if self.next_move == self.BEAM:
            for _ in range(2):
                monster_attack(self, self.beam_dmg)
        elif self.next_move == self.CIRCLE:
            if self.game:
                # buff strength of both Donu and Deca
                for m in self.game.monsters:
                    if m.monster_id in ("Donu", "Deca"):
                        apply_power_to(m, self, "Strength", self.circle_str_amt)


class Deca(AbstractMonster):
    """Deca — 250 HP, shields self, adds dazes."""
    monster_id = "Deca"
    name = "Deca"
    is_boss = True

    BEAM = 0
    SHIELD = 2
    DEFEND = 3

    def __init__(self, ascension: int = 0):
        hp = 265 if ascension >= 9 else 250
        super().__init__(hp)
        self.ascension = ascension
        self.beam_dmg = 12 if ascension >= 4 else 10
        self.protect_block = 16
        self.attacks = [DamageInfo(self, self.beam_dmg)]

    def get_move(self, num):
        if self.last_move(self.SHIELD):
            self.set_move(self.BEAM, Intent.ATTACK_DEBUFF, self.beam_dmg, 2, True)
        elif num < 30:
            self.set_move(self.SHIELD, Intent.DEFEND_BUFF)
        elif self.last_move(self.DEFEND):
            self.set_move(self.BEAM, Intent.ATTACK_DEBUFF, self.beam_dmg, 2, True)
        else:
            self.set_move(self.DEFEND, Intent.DEFEND)

    def take_turn(self):
        if self.next_move == self.BEAM:
            for _ in range(2):
                monster_attack(self, self.beam_dmg)
            if self.game and self.game.player:
                from ..cards.ironclad import create_card
                add_to_discard(self.game.player, create_card("Dazed"))
        elif self.next_move == self.SHIELD:
            gain_block(self, self.protect_block)
        elif self.next_move == self.DEFEND:
            gain_block(self, self.protect_block)


class TimeEater(AbstractMonster):
    """Time Eater — 456 HP, reverb (7x3), head slam 26, haste at <50%."""
    monster_id = "TimeEater"
    name = "Time Eater"
    is_boss = True

    REVERB = 2
    RIPPLE = 3
    HEAD_SLAM = 4
    HASTE = 5

    def __init__(self, ascension: int = 0):
        hp = 480 if ascension >= 9 else 456
        super().__init__(hp)
        self.ascension = ascension
        self.reverb_dmg = 8 if ascension >= 4 else 7
        self.reverb_amt = 3
        self.ripple_block = 20
        self.head_slam_dmg = 32 if ascension >= 4 else 26
        self.used_haste = False
        self.attacks = [DamageInfo(self, self.reverb_dmg),
                        DamageInfo(self, self.head_slam_dmg)]

    def get_move(self, num):
        if self.current_hp < self.max_hp / 2 and not self.used_haste:
            self.used_haste = True
            self.set_move(self.HASTE, Intent.BUFF)
            return
        if num < 50:
            if not self.last_move(self.REVERB):
                self.set_move(self.REVERB, Intent.ATTACK, self.reverb_dmg,
                              self.reverb_amt, True)
            else:
                self.set_move(self.RIPPLE, Intent.DEFEND_DEBUFF)
        elif self.last_move(self.RIPPLE):
            self.set_move(self.REVERB, Intent.ATTACK, self.reverb_dmg,
                          self.reverb_amt, True)
        else:
            self.set_move(self.HEAD_SLAM, Intent.ATTACK_DEBUFF, self.head_slam_dmg)

    def take_turn(self):
        if self.next_move == self.REVERB:
            for _ in range(self.reverb_amt):
                monster_attack(self, self.reverb_dmg)
        elif self.next_move == self.RIPPLE:
            gain_block(self, self.ripple_block)
            if self.game and self.game.player:
                apply_power_to(self.game.player, self, "Vulnerable", 1)
                apply_power_to(self.game.player, self, "Weakened", 1)
                if self.ascension >= 19:
                    apply_power_to(self.game.player, self, "Frail", 1)
        elif self.next_move == self.HEAD_SLAM:
            monster_attack(self, self.head_slam_dmg)
        elif self.next_move == self.HASTE:
            # heal to half HP, remove debuffs, gain block at A19
            self.heal(self.max_hp // 2 - self.current_hp)
            self.powers = [p for p in self.powers
                           if p.type != "DEBUFF"]
            if self.ascension >= 19:
                gain_block(self, self.head_slam_dmg)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

BOSS_REGISTRY = {
    "SlimeBoss": SlimeBoss,
    "SpikeSlime_L": SpikeSlimeL,
    "AcidSlime_L": AcidSlimeL,
    "Hexaghost": Hexaghost,
    "TheGuardian": TheGuardian,
    "Champ": Champ,
    "BronzeAutomaton": BronzeAutomaton,
    "TheCollector": TheCollector,
    "TorchHead": TorchHead,
    "BronzeOrb": BronzeOrb,
    "AwakenedOne": AwakenedOne,
    "Donu": Donu,
    "Deca": Deca,
    "TimeEater": TimeEater,
}


def create_boss(monster_id: str, ascension: int = 0) -> AbstractMonster:
    return BOSS_REGISTRY[monster_id](ascension)
