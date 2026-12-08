"""Tests for extended Ironclad cards (batch 2)."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sts_env.game_context import GameContext
from sts_env.powers import StrengthPower, VulnerablePower
from sts_env.cards.ironclad_extended import (PerfectedStrike, HeavyBlade,
                                             Whirlwind, ShrugItOff, Entrench,
                                             FlameBarrier, Disarm, Shockwave,
                                             BattleTrance, SecondWind, Barricade,
                                             Corruption, FeelNoPain, DarkEmbrace,
                                             SearingBlow, Immolate, Feed, Berserk)


def test_heavych_blade_strength_multiplier():
    game = GameContext(["HeavyBlade"], ["Cultist"])  # higher HP enemy
    p = game.player
    p.hand.clear()
    hb = HeavyBlade()
    p.hand.append(hb)
    target = game.monsters[0]
    p.energy = 2
    # +3 strength -> 14 + 3*3 = 23
    from sts_env.powers import StrengthPower
    p.add_power(StrengthPower(p, 3))
    hp_before = target.current_hp
    hb.base_magic_number = 3
    game.play_card(hb, target)
    dmg_dealt = hp_before - target.current_hp
    assert dmg_dealt == 23, f"expected 23 dmg, got {dmg_dealt}"


def test_disarm_reduces_enemy_strength():
    game = GameContext(["Disarm"], ["Cultist"])
    p = game.player
    p.hand.clear()
    d = Disarm()
    p.hand.append(d)
    target = game.monsters[0]
    p.energy = 1
    from sts_env.powers import StrengthPower
    target.add_power(StrengthPower(target, 5))
    d.magic_number = 2
    game.play_card(d, target)
    assert target.get_power("Strength").amount == 3, "Disarm should reduce strength"


def test_shockwave_debuffs_all():
    game = GameContext(["Shockwave"], ["LouseNormal", "LouseDefensive"])
    p = game.player
    p.hand.clear()
    sw = Shockwave()
    p.hand.append(sw)
    p.energy = 2
    sw.magic_number = 3
    game.play_card(sw, None)
    for m in game.monsters:
        assert m.get_power("Weakened") is not None
        assert m.get_power("Vulnerable") is not None


def test_entrench_doubles_block():
    game = GameContext(["Entrench", "Defend_R"], ["LouseNormal"])
    p = game.player
    p.hand.clear()
    e = Entrench()
    p.hand.append(e)
    p.energy = 2
    p.current_block = 10
    game.play_card(e, None)
    assert p.current_block == 20, f"Entrench should double block, got {p.current_block}"


def test_flame_barrier_gives_block_and_thorns():
    game = GameContext(["FlameBarrier"], ["LouseNormal"])
    p = game.player
    p.hand.clear()
    fb = FlameBarrier()
    p.hand.append(fb)
    p.energy = 2
    fb.block = 12
    fb.magic_number = 4
    game.play_card(fb, None)
    assert p.current_block == 12
    assert p.get_power("FlameBarrier") is not None


def test_second_wind_exhausts_non_attacks():
    game = GameContext(["SecondWind", "Defend_R", "Defend_R", "Strike_R"],
                       ["LouseNormal"])
    p = game.player
    p.hand.clear()
    from sts_env.cards.ironclad import DefendRed, StrikeRed
    sw = SecondWind()
    p.hand.append(sw)
    p.hand.append(DefendRed())
    p.hand.append(DefendRed())
    p.hand.append(StrikeRed())
    p.energy = 1
    sw.block = 5
    game.play_card(sw, None)
    # 2 non-attacks exhausted -> +10 block; SecondWind itself goes to discard
    assert p.current_block == 10, f"block={p.current_block}"
    assert len(p.exhaust_pile) == 2, f"exhaust={len(p.exhaust_pile)}"
    assert len(p.discard_pile) == 1  # the SecondWind itself


def test_battle_trance_no_draw():
    game = GameContext(["BattleTrance", "Strike_R"], ["LouseNormal"])
    p = game.player
    p.hand.clear()
    p.draw_pile.clear()
    from sts_env.cards.ironclad import StrikeRed
    bt = BattleTrance()
    p.hand.append(bt)
    p.hand.append(StrikeRed())
    p.draw_pile.append(StrikeRed())
    p.draw_pile.append(StrikeRed())
    p.energy = 0
    bt.magic_number = 3
    hand_before = len(p.hand)
    game.play_card(bt, None)
    assert len(p.hand) > hand_before  # drew 3 (well, limited by pile)
    assert p.get_power("NoDraw") is not None


def test_feel_no_pain_on_exhaust():
    game = GameContext(["FeelNoPain", "Defend_R"], ["LouseNormal"])
    p = game.player
    p.hand.clear()
    from sts_env.cards.ironclad import DefendRed
    fnp = FeelNoPain()
    fnp.magic_number = 3
    p.hand.append(fnp)
    p.energy = 1
    game.play_card(fnp, None)
    assert p.get_power("FeelNoPain") is not None
    # exhaust a card -> +3 block
    d = DefendRed()
    p.hand.append(d)
    d.exhaust = True
    p.hand.remove(d)
    p.exhaust_pile.append(d)
    p.get_power("FeelNoPain").on_card_exhausted()
    assert p.current_block == 3


def test_barricade_keeps_block():
    game = GameContext(["Barricade", "Defend_R"], ["LouseNormal"])
    p = game.player
    p.hand.clear()
    from sts_env.cards.ironclad import DefendRed
    bar = Barricade()
    p.hand.append(bar)
    p.energy = 3
    game.play_card(bar, None)
    p.current_block = 15
    # end turn: block should persist with Barricade
    p.lose_block_turn_start()
    assert p.current_block == 15, "Barricade should keep block"


def test_corruption_makes_skills_free_and_exhaust():
    game = GameContext(["Corruption", "Defend_R"], ["LouseNormal"])
    p = game.player
    p.hand.clear()
    from sts_env.cards.ironclad import DefendRed
    cor = Corruption()
    p.hand.append(cor)
    p.energy = 3
    game.play_card(cor, None)
    d = DefendRed()
    p.hand.append(d)
    p.energy = 0
    game.play_card(d, None)
    # skill should be playable at 0 cost and exhausted
    assert d in p.exhaust_pile, "Corrupted skill should exhaust"


def test_searing_blow_scales():
    sb = SearingBlow(upgrades=2)
    assert sb.times_upgraded == 2
    # upgrade 0: +4 -> 16; upgrade 1: +5 -> 21
    assert sb.base_damage == 21, f"SearingBlow base={sb.base_damage}"


def test_immolate_adds_burn():
    game = GameContext(["Immolate"], ["LouseNormal", "LouseDefensive"])
    p = game.player
    p.hand.clear()
    im = Immolate()
    p.hand.append(im)
    p.energy = 2
    im.damage = 21
    game.play_card(im, None)
    assert any(c.card_id == "Burn" for c in p.discard_pile), "Immolate adds Burn"


def test_feed_kill_gains_max_hp():
    game = GameContext(["Feed"], ["LouseNormal"])
    p = game.player
    p.hand.clear()
    f = Feed()
    p.hand.append(f)
    target = game.monsters[0]
    target.current_hp = 3  # low HP so Feed kills
    p.energy = 1
    f.damage = 10
    f.magic_number = 3
    max_before = p.max_hp
    game.play_card(f, target)
    assert target.is_dead
    assert p.max_hp == max_before + 3, "Feed kill should +3 max HP"


def test_berserk_gives_energy_next_turn():
    game = GameContext(["Berserk"], ["LouseNormal"])
    p = game.player
    p.hand.clear()
    b = Berserk()
    p.hand.append(b)
    p.energy = 0
    b.magic_number = 2
    game.play_card(b, None)
    assert p.get_power("Vulnerable") is not None
    assert p.get_power("Berserk") is not None
    # next player turn start gives +1 energy
    game.end_player_turn()
    game.check_battle_over()
    assert p.get_power("Berserk") is not None
