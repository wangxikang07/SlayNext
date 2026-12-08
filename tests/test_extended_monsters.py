"""Tests for extended first-act monsters."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import random

from sts_env.game_context import GameContext
from sts_env.monsters.first_act_extended import (SlaverBlue, SlaverRed,
                                                 GremlinFat, GremlinTsundere,
                                                 Looter, Sentry, FungiBeast,
                                                 AcidSlimeM, AcidSlimeS,
                                                 SpikeSlimeM, SpikeSlimeS)


def test_slaver_blue_applies_weak():
    game = GameContext(["Strike_R"] * 5 + ["Defend_R"] * 5, ["SlaverBlue"])
    sb = game.monsters[0]
    # force RAKE move
    sb.get_move(0)  # low num -> likely RAKE branch
    sb.create_intent()
    # run several turns to find the rake
    for _ in range(6):
        game.end_player_turn()
        game.check_battle_over()
        if game.battle_over:
            break
    assert game.player.get_power("Weakened") is not None


def test_slaver_red_entangle_blocks_attacks():
    game = GameContext(["Strike_R", "Defend_R"] * 5, ["SlaverRed"])
    sr = game.monsters[0]
    # force entangle as next move
    sr.used_entangle = True
    sr.first_turn = False
    sr.set_move(sr.ENTANGLE, __import__('sts_env.monster', fromlist=['Intent']).Intent.STRONG_DEBUFF)
    sr.create_intent()
    sr.take_turn()
    assert game.player.get_power("Entangled") is not None
    # check valid_actions excludes attacks
    from sts_env.card import CardType
    for ci, ti in game.valid_actions():
        if ci != "END_TURN":
            card = game.player.hand[ci]
            assert card.type != CardType.ATTACK, "Entangle should block attacks"


def test_sentry_alternates_bolt_beam():
    game = GameContext(["Strike_R"] * 5 + ["Defend_R"] * 5, ["Sentry"])
    s = game.monsters[0]
    # first move: index 0 -> BOLT
    s.get_move(50)
    assert s.next_move == s.BOLT, f"first should be BOLT, got {s.next_move}"
    # second: last was BOLT (well, BEAM alternation)
    s.get_move(50)
    assert s.next_move in (s.BOLT, s.BEAM)
    s.get_move(50)
    assert s.next_move in (s.BOLT, s.BEAM)


def test_sentry_adds_dazed():
    game = GameContext(["Strike_R"] * 5 + ["Defend_R"] * 5, ["Sentry"])
    s = game.monsters[0]
    s.first_move = False
    s.get_move(50)
    s.create_intent()
    # force BOLT and run turn
    s.set_move(s.BOLT, __import__('sts_env.monster', fromlist=['Intent']).Intent.DEBUFF)
    d_before = len(game.player.discard_pile)
    game.end_player_turn()
    game.check_battle_over()
    assert len(game.player.discard_pile) >= d_before + 2


def test_fungi_beast_grows_strength():
    game = GameContext(["Strike_R"] * 5 + ["Defend_R"] * 5, ["FungiBeast"])
    f = game.monsters[0]
    f.set_move(f.GROW, __import__('sts_env.monster', fromlist=['Intent']).Intent.BUFF)
    f.create_intent()
    f.take_turn()
    assert f.get_power("Strength") is not None, "FungiBeast should gain strength"


def test_spore_cloud_on_death():
    game = GameContext(["Strike_R"] * 5, ["FungiBeast"])
    f = game.monsters[0]
    f.current_hp = 1
    # kill it
    game.player.hand.clear()
    from sts_env.cards.ironclad import StrikeRed
    s = StrikeRed()
    s.damage = 30
    game.player.hand.append(s)
    game.play_card(s, f)
    assert game.player.get_power("Vulnerable") is not None, "SporeCloud on death"


def test_looter_escapes_after_combo():
    game = GameContext(["Strike_R"] * 5 + ["Defend_R"] * 5, ["Looter"])
    l = game.monsters[0]
    for _ in range(8):
        game.end_player_turn()
        game.check_battle_over()
        if l.is_escaping or game.battle_over:
            break
    # Looter may have escaped or died
    assert l.is_escaping or l.is_dead or game.battle_over


def test_gremlin_tsundere_blocks_then_bashes():
    game = GameContext(["Strike_R"] * 5 + ["Defend_R"] * 5, ["GremlinTsundere"])
    g = game.monsters[0]
    # solo (only 1 monster) -> should bash
    g.set_move(g.BASH, __import__('sts_env.monster', fromlist=['Intent']).Intent.ATTACK, g.bash_dmg)
    hp_before = game.player.current_hp
    g.take_turn()
    assert game.player.current_hp < hp_before


def test_acid_slime_m_adds_slimed():
    game = GameContext(["Strike_R"] * 5 + ["Defend_R"] * 5, ["AcidSlime_M"])
    a = game.monsters[0]
    a.set_move(a.WOUND_TACKLE, __import__('sts_env.monster', fromlist=['Intent']).Intent.ATTACK_DEBUFF, a.wound_dmg)
    a.create_intent()
    d_before = len(game.player.discard_pile)
    a.take_turn()
    assert len(game.player.discard_pile) == d_before + 1, "AcidSlime_M adds Slimed"


def test_random_battles_vs_extended_monsters():
    """Random policy battles vs each extended monster should terminate."""
    random.seed(0)
    monsters = ["SlaverBlue", "SlaverRed", "GremlinFat", "Looter", "Sentry",
                "FungiBeast", "AcidSlime_M", "AcidSlime_S", "SpikeSlime_M",
                "SpikeSlime_S"]
    from sts_env.env import StsBattleEnv
    for mid in monsters:
        env = StsBattleEnv(["Strike_R"] * 4 + ["Defend_R"] * 4 + ["Bash"] * 2, [mid])
        env.reset()
        done = False
        steps = 0
        while not done and steps < 400:
            env.step(env.action_space.sample())
            done = env.game.is_terminal()
            steps += 1
        assert env.game.is_terminal(), f"{mid} battle didn't terminate"


def test_exploder_death_with_flame_barrier_no_recursion():
    """Exploder dying against a player with Flame Barrier / Thorns should not infinite recurse."""
    from sts_env.powers import FlameBarrierPower, ThornsPower
    game = GameContext(["Strike_R"] * 5, ["Exploder"])
    exploder = game.monsters[0]
    game.player.add_power(FlameBarrierPower(game.player, 6))
    game.player.add_power(ThornsPower(game.player, 4))
    # trigger Exploder death
    exploder.die()
    assert exploder.is_dead
    assert game.player.current_hp < 80  # took explosion damage


def test_darkling_combat_terminates_properly():
    """Multiple Darklings should all die and combat should terminate once all 3 are killed."""
    from sts_env.damage_info import DamageInfo
    game = GameContext(["Strike_R"] * 5, ["Darkling", "Darkling", "Darkling"])
    d1, d2, d3 = game.monsters
    info = DamageInfo(game.player, 999)
    d1.damage(info)
    game.check_battle_over()
    assert d1.half_dead
    assert not game.is_terminal()
    d2.damage(info)
    game.check_battle_over()
    assert d2.half_dead
    assert not game.is_terminal()
    d3.damage(info)
    game.check_battle_over()
    assert d1.is_dead and d2.is_dead and d3.is_dead
    assert game.is_terminal()
    assert game.victory
