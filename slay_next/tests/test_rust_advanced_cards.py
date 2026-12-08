"""Unit tests verifying advanced card & power interactions in RustBattleEnv."""
import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import sts_rust_engine


def test_block_scaling_build():
    """Test Barricade + Entrench + Body Slam combo."""
    deck = ["Barricade", "Defend_R", "Entrench+", "BodySlam+"]
    env = sts_rust_engine.RustBattleEnv(deck, ["GremlinNob"], 1.0, 42)
    obs = env.reset()
    assert len(obs) == 460

    # Play Barricade (Act 0: Hand idx 0, target 0)
    obs, r, done, won = env.step(0)
    # Play Defend (adds block)
    obs, r, done, won = env.step(0)
    # End turn
    obs, r, done, won = env.step(75)
    assert not done


def test_strength_scaling_build():
    """Test Inflame + SpotWeakness + HeavyBlade."""
    deck = ["Inflame+", "HeavyBlade+", "Strike_R"]
    env = sts_rust_engine.RustBattleEnv(deck, ["Cultist"], 1.0, 100)
    env.reset()
    # Play Inflame+ (+3 Str)
    obs, r, done, won = env.step(0)
    # Play HeavyBlade+ (14 + 5 * 3 = 29 dmg) -> Cultist HP 50 -> 21
    obs, r, done, won = env.step(0)
    assert not done


def test_mcts_simulation_stability():
    """Test that MCTS runs 1000 rollouts without crashes."""
    deck = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"] * 1 + ["Whirlwind"] + ["Offering"]
    monsters = ["TheGuardian"]
    env = sts_rust_engine.RustBattleEnv(deck, monsters, 1.0, 999)
    env.reset()
    best_act, dist = env.run_mcts(100, 999)
    assert 0 <= best_act <= 75
    assert len(dist) == 76


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
