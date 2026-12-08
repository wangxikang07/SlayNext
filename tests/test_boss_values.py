"""Regression tests locking in verified boss values against decompiled source.

These are the values extracted from decompiled monsters/{exordium,city,beyond}
constructor blocks. They previously had several ascension-threshold bugs
(ascension >= 2 where the game uses >= 9, wrong HP ranges, wrong damage values).
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sts_env.monsters.bosses import BOSS_REGISTRY


def _hp(mid, asc):
    return BOSS_REGISTRY[mid](asc).current_hp


def test_slime_boss_hp():
    assert _hp("SlimeBoss", 0) == 140
    assert _hp("SlimeBoss", 9) == 150
    assert _hp("SlimeBoss", 19) == 150


def test_hexaghost_hp():
    assert _hp("Hexaghost", 0) == 250
    assert _hp("Hexaghost", 9) == 264


def test_guardian_hp():
    assert _hp("TheGuardian", 0) == 240
    assert _hp("TheGuardian", 9) == 250
    assert _hp("TheGuardian", 19) == 250


def test_champ_hp():
    assert _hp("Champ", 0) == 420
    assert _hp("Champ", 9) == 440


def test_bronze_automaton_hp():
    assert _hp("BronzeAutomaton", 0) == 300
    assert _hp("BronzeAutomaton", 9) == 320


def test_collector_hp():
    assert _hp("TheCollector", 0) == 282
    assert _hp("TheCollector", 9) == 300


def test_awakened_one_hp():
    assert _hp("AwakenedOne", 0) == 300
    assert _hp("AwakenedOne", 9) == 320


def test_donu_hp():
    assert _hp("Donu", 0) == 250
    assert _hp("Donu", 9) == 265


def test_deca_hp():
    assert _hp("Deca", 0) == 250
    assert _hp("Deca", 9) == 265


def test_time_eater_hp():
    assert _hp("TimeEater", 0) == 456
    assert _hp("TimeEater", 9) == 480


def test_time_eater_damage():
    base = BOSS_REGISTRY["TimeEater"](0)
    assert base.reverb_dmg == 7
    assert base.head_slam_dmg == 26
    a4 = BOSS_REGISTRY["TimeEater"](4)
    assert a4.reverb_dmg == 8
    assert a4.head_slam_dmg == 32


def test_donu_deca_beam_damage():
    assert BOSS_REGISTRY["Donu"](0).beam_dmg == 10
    assert BOSS_REGISTRY["Donu"](4).beam_dmg == 12
    assert BOSS_REGISTRY["Deca"](0).beam_dmg == 10
    assert BOSS_REGISTRY["Deca"](4).beam_dmg == 12


def test_spike_slime_l_values():
    # L variant is the big one: HP 64-70 (not 28-32), tackle 16/18
    b = BOSS_REGISTRY["SpikeSlime_L"](0)
    assert 64 <= b.current_hp <= 70
    assert b.tackle_dmg == 16
    assert BOSS_REGISTRY["SpikeSlime_L"](2).tackle_dmg == 18


def test_slime_boss_split_marks_parent_dead():
    """SlimeBoss split must mark the parent non-targetable, else alive count
    overflows MCTS MAX_ENEMIES=5 (was 10 before fix, causing IndexError 66)."""
    from sts_env.game_context import GameContext
    from sts_env.monster import Intent
    game = GameContext(["Strike_R"], ["SlimeBoss"])
    boss = game.monsters[0]
    boss.current_hp = 1
    boss.set_move(boss.SPLIT, Intent.UNKNOWN)
    boss.create_intent()  # copies move.next_move -> next_move
    boss.take_turn()
    assert boss.is_dead_or_escaped(), "split parent must be non-targetable"
    assert len(game.alive_monsters()) <= 4
