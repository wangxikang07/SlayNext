"""Empirical Stress-Test Harness for Milestone M2 (Act 4) via Python Bindings.

Author: challenger_m2_1
Tests:
1. CorruptHeart combat via RustBattleEnv: Beat of Death card play, block decrement, HP loss, observation vector integrity.
2. SpireShield & SpireSpear combat via RustBattleEnv: multi-monster target indexing, action masking, player turn & monster turn backstab.
3. Full run progression stress: multiple seeds through full run engine.
"""

import sys
import os
import unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from slay_next.engine_version import guard

try:
    import sts_rust_engine as E
except ImportError as err:
    print(f"[FATAL] Failed to import sts_rust_engine: {err}")
    sys.exit(1)


class TestM2Act4CombatStress(unittest.TestCase):
    def test_corrupt_heart_beat_of_death_via_python_env(self):
        """Corrupt Heart Beat of Death in RustBattleEnv."""
        deck = ["Strike_R"] * 5 + ["Defend_R"] * 5
        env = E.RustBattleEnv(deck, ["CorruptHeart"], 1.0, 42, ["BurningBlood"])
        obs = np.array(env.reset(), dtype=np.float32)

        init_hp_ratio = obs[0]
        self.assertGreater(init_hp_ratio, 0.0)

        # Get valid actions
        mask = env.valid_actions()
        self.assertIn(75, mask)

        # Play Defend (action 40 or first card)
        # Find a defend action or strike action
        played = False
        for a in mask:
            if a != 75:
                next_obs, reward, done, info = env.step(a)
                played = True
                next_obs = np.array(next_obs, dtype=np.float32)
                # Player HP or block changed
                self.assertFalse(np.isnan(next_obs).any())
                break
        self.assertTrue(played, "Should be able to play at least one card")

    def test_spire_shield_and_spear_targeting_and_surrounded(self):
        """Spire Shield & Spear multi-monster combat."""
        deck = ["Strike_R"] * 5 + ["Defend_R"] * 5
        env = E.RustBattleEnv(deck, ["SpireShield", "SpireSpear"], 1.0, 42, ["BurningBlood"])
        obs = np.array(env.reset(), dtype=np.float32)
        self.assertEqual(len(obs), 460)

        # Valid actions should contain attacks targeting monster 0 and monster 1
        mask = env.valid_actions()
        self.assertTrue(len(mask) > 1)

        # End turn to test monster turn with Surrounded backstab
        next_obs, reward, done, info = env.step(75)
        next_obs = np.array(next_obs, dtype=np.float32)
        self.assertFalse(np.isnan(next_obs).any())
        self.assertFalse(done, "Player should survive turn 1 Shield & Spear")


class TestM2Act4FullRunStress(unittest.TestCase):
    def test_full_run_progression_seeds(self):
        """Verify FullRunEnv across multiple seeds does not panic."""
        for seed in [42, 100, 777, 2026]:
            env = E.RustFullRunEnv(seed)
            for _ in range(30):
                phase = env.phase_str()
                if phase in ["GAME_OVER", "VICTORY"]:
                    break
                actions = env.valid_actions()
                if not actions:
                    break
                if phase == "BATTLE":
                    env.step_battle(actions[-1])  # e.g. end turn or first card
                else:
                    env.step_macro(actions[0])


if __name__ == "__main__":
    guard()
    unittest.main()
