"""Unit tests for the Python battle environment, cross-checked against
the decompiled rules docs (docs/rules/).
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from sts_env.damage_info import DamageInfo, DamageType
from sts_env.creature import Creature
from sts_env.powers import (StrengthPower, DexterityPower, VulnerablePower,
                            WeakPower, PoisonPower, ThornsPower, RitualPower)
from sts_env.game_context import GameContext
from sts_env.player import Player
from sts_env.cards.ironclad import (StrikeRed, DefendRed, Bash, Anger, Cleave,
                                    SwordBoomerang, Uppercut, PommelStrike,
                                    IronWave, BodySlam, Clash, Offering,
                                    Inflame, DemonForm)


# ---------- damage mechanics ----------
def test_strength_adds_to_damage():
    source = Creature(50)
    target = Creature(50)
    source.add_power(StrengthPower(source, 3))
    dmg = DamageInfo(source, 6, DamageType.NORMAL)
    dmg.apply_powers(source, target)
    assert dmg.output == 9, f"expected 9, got {dmg.output}"


def test_weak_multiplies_damage():
    source = Creature(50)
    target = Creature(50)
    source.add_power(WeakPower(source, 1))
    dmg = DamageInfo(source, 6, DamageType.NORMAL)
    dmg.apply_powers(source, target)
    assert dmg.output == 4, f"expected 4 (floor 4.5), got {dmg.output}"


def test_vulnerable_receive():
    source = Creature(50)
    target = Creature(50)
    target.add_power(VulnerablePower(target, 1))
    dmg = DamageInfo(source, 6, DamageType.NORMAL)
    dmg.apply_powers(source, target)
    assert dmg.output == 9, f"expected 9, got {dmg.output}"


def test_block_absorbs_before_hp():
    target = Creature(50)
    target.add_block(5)
    dmg = DamageInfo(None, 8, DamageType.NORMAL)
    dmg.output = 8
    target.damage(dmg)
    assert target.current_hp == 50 - 3, f"hp={target.current_hp}"
    assert target.current_block == 0


def test_block_full_absorb():
    target = Creature(50)
    target.add_block(10)
    dmg = DamageInfo(None, 8, DamageType.NORMAL)
    dmg.output = 8
    target.damage(dmg)
    assert target.current_hp == 50
    assert target.current_block == 2


def test_hp_loss_bypasses_block():
    target = Creature(50)
    target.add_block(10)
    dmg = DamageInfo(None, 8, DamageType.HP_LOSS)
    dmg.output = 8
    target.damage(dmg)
    assert target.current_hp == 42
    assert target.current_block == 10  # block untouched


def test_intangible_caps_damage():
    from sts_env.powers import IntangiblePlayerPower
    target = Creature(50)
    target.add_power(IntangiblePlayerPower(target, 1))
    dmg = DamageInfo(None, 30, DamageType.NORMAL)
    dmg.output = 30
    target.damage(dmg)
    assert target.current_hp == 49, f"hp={target.current_hp}"


def test_dexterity_adds_block():
    # Dexterity modifies block at card calc time (apply_powers_to_block),
    # not inside add_block itself.
    from sts_env.powers import DexterityPower
    target = Creature(50)
    target.add_power(DexterityPower(target, 2))
    # simulate a card granting 5 block with +2 dex -> 7
    from sts_env.card import AbstractCard
    tmp = 5.0
    for p in target.powers:
        tmp = p.modify_block(tmp)
    assert int(tmp) == 7


def test_poison_damage_and_decrement():
    target = Creature(50)
    poison = PoisonPower(target, 3, source=None)
    target.add_power(poison)
    poison.at_start_of_turn()
    assert target.current_hp == 47, f"hp={target.current_hp}"
    assert target.get_power("Poison").amount == 2


def test_thorns_reflects():
    target = Creature(50)
    attacker = Creature(50)
    target.add_power(ThornsPower(target, 3))
    dmg = DamageInfo(attacker, 10, DamageType.NORMAL)
    dmg.output = 10
    target.damage(dmg)  # attacking the thorns-holder reflects damage to attacker
    assert target.current_hp == 40
    assert attacker.current_hp == 47, f"thorns should deal 3, got {attacker.current_hp}"


def test_ritual_skip_first():
    m = Creature(50)
    ritual = RitualPower(m, 3, on_player=False)
    m.add_power(ritual)
    ritual.at_end_of_round()  # first round: skip
    assert m.get_power("Strength") is None
    ritual.at_end_of_round()  # second round: +3
    assert m.get_power("Strength").amount == 3


# ---------- card effects ----------
def test_strike_deals_damage():
    game = GameContext(["Strike_R", "Strike_R", "Strike_R"], ["LouseNormal"])
    p = game.player
    # force a strike in hand
    p.hand.clear()
    p.draw_pile.clear()
    strike = StrikeRed()
    p.hand.append(strike)
    target = game.monsters[0]
    hp_before = target.current_hp
    p.energy = 3
    strike.damage = 6
    # Louse has CurlUp (pre-battle power) that reduces 1 dmg per hit
    curl = target.get_power("CurlUp")
    expected = 6 - (1 if curl else 0)
    game.play_card(strike, target)
    assert target.current_hp == hp_before - expected, \
        f"expected {hp_before - expected}, got {target.current_hp} (curl={curl})"


def test_anger_adds_copy_to_discard():
    game = GameContext(["Anger"], ["LouseNormal"])
    p = game.player
    p.hand.clear()
    anger = Anger()
    p.hand.append(anger)
    target = game.monsters[0]
    p.energy = 0
    anger.damage = 6
    game.play_card(anger, target)
    assert len(p.discard_pile) == 2  # played Anger + copy both go to discard
    assert any(c.card_id == "Anger" for c in p.discard_pile)


def test_uppercut_applies_weak_and_vulnerable():
    game = GameContext(["Uppercut"], ["LouseNormal"])
    p = game.player
    p.hand.clear()
    up = Uppercut()
    p.hand.append(up)
    target = game.monsters[0]
    target.current_hp = 100  # ensure Uppercut (13 dmg) doesn't kill it
    target.max_hp = 100
    p.energy = 2
    up.damage = 13
    up.magic_number = 1
    game.play_card(up, target)
    assert target.get_power("Weakened") is not None
    assert target.get_power("Vulnerable") is not None


def test_offering_loses_hp_gains_energy_draws():
    game = GameContext(["Offering", "Strike_R", "Strike_R"], ["LouseNormal"])
    p = game.player
    p.hand.clear()
    off = Offering()
    p.hand.append(off)
    p.energy = 3
    hp_before = p.current_hp
    off.magic_number = 3
    game.play_card(off, None)
    assert p.current_hp == hp_before - 6
    assert p.energy == 3 - 0 + 2  # cost 0, +2
    assert len(p.discard_pile) == 0  # Offering exhausts
    assert len(p.exhaust_pile) == 1


def test_bodyslam_damage_equals_block():
    game = GameContext(["BodySlam"], ["LouseNormal"])
    p = game.player
    p.hand.clear()
    bs = BodySlam()
    p.hand.append(bs)
    target = game.monsters[0]
    p.energy = 1
    p.current_block = 20
    game.play_card(bs, target)
    # Louse has 10-15 HP, so 20 damage kills it; verify it took >= 20 total.
    assert target.current_hp == 0 or target.current_hp == target.max_hp - 20


# ---------- battle flow ----------
def test_full_battle_random_ends():
    import random
    random.seed(42)
    game = GameContext(["Strike_R"] * 5 + ["Defend_R"] * 5, ["LouseNormal"])
    steps = 0
    while not game.is_terminal() and steps < 500:
        actions = game.valid_actions()
        game.apply_action(random.choice(actions))
        steps += 1
    assert game.is_terminal()
    print(f"battle ended in {steps} steps, victory={game.victory}")


def test_env_step():
    from sts_env.env import StsBattleEnv
    env = StsBattleEnv(["Strike_R"] * 5 + ["Defend_R"] * 5, ["LouseNormal"])
    obs, info = env.reset()
    assert obs.shape == (512,)
    done = False
    steps = 0
    while not done and steps < 100:
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        done = term or trunc
        steps += 1
    assert done


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
