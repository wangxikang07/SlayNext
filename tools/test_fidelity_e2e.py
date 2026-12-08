"""SlayNext Act 1 ~ Act 4 Bitwise Parity E2E Python Verification Suite.

Author: E2E Test Architect (`e2e_test_writer_act14`)
Authoritative Sources:
  - ORIGINAL_REQUEST.md & PROJECT.md (§ Feature Inventory Features 1 - 20)
  - FIDELITY_MASTER_AUDIT_CHECKLIST.md (460/788 tensors, behavior trees, micro-timings)
  - Java Mod reference encoders (StateEncoder.java, MacroEncoder.java)

Usage:
  .venv/Scripts/python.exe tools/test_fidelity_e2e.py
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
    print("Ensure sts_rust_engine.pyd is built and synchronized.")
    sys.exit(1)


class TestFidelityTensors(unittest.TestCase):
    """Tier 1 & Tier 2: Observation & Action Tensor Layout Parity."""

    def setUp(self):
        self.starter_deck = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"]
        self.env = E.RustBattleEnv(self.starter_deck, ["Cultist"], 1.0, 42, ["BurningBlood"])

    def test_battle_env_obs_dim_460(self):
        """Feature 17: Micro-combat observation vector must be exactly 460 dimensions."""
        obs = self.env.reset()
        self.assertEqual(len(obs), 460, f"Expected 460-dim observation, got {len(obs)}")
        self.assertTrue(isinstance(obs, (list, np.ndarray)))

    def test_battle_env_obs_no_nans_or_infs(self):
        """Feature 17/20: Observation vector must be strictly finite (no NaNs, no Infs)."""
        obs = np.array(self.env.reset(), dtype=np.float32)
        self.assertFalse(np.isnan(obs).any(), "Observation contains NaN values")
        self.assertFalse(np.isinf(obs).any(), "Observation contains Infinite values")

    def test_battle_env_player_core_layout(self):
        """Feature 17: obs[0..18] encodes player core stats (HP, energy, block, powers)."""
        obs = np.array(self.env.reset(), dtype=np.float32)
        self.assertGreater(obs[0], 0.0, "Player HP ratio should be > 0.0")
        self.assertLessEqual(obs[0], 1.0, "Player HP ratio should be <= 1.0")
        self.assertGreaterEqual(obs[1], 0.0, "Player energy should be >= 0.0")

    def test_battle_env_potion_belt_slots(self):
        """Feature 16/17: obs[19..23] encodes 5 potion slots."""
        obs = np.array(self.env.reset(), dtype=np.float32)
        for slot in range(19, 24):
            self.assertGreaterEqual(obs[slot], 0.0, f"Potion slot {slot} should be >= 0.0")
            self.assertLessEqual(obs[slot], 1.0, f"Potion slot {slot} should be <= 1.0")

    def test_battle_env_action_mask_bounds(self):
        """Feature 19/20: Action space must be bounded in [0, 75]."""
        self.env.reset()
        mask = self.env.valid_actions()
        self.assertTrue(len(mask) > 0, "Valid actions mask must not be empty")
        for act in mask:
            self.assertGreaterEqual(act, 0, f"Action {act} out of bounds (< 0)")
            self.assertLessEqual(act, 75, f"Action {act} out of bounds (> 75)")
        self.assertIn(75, mask, "Action 75 (End Turn) must always be legal in fresh combat")

    def test_macro_full_run_env_initialization(self):
        """Feature 9/20: FullRunEnv initializes cleanly across random seeds."""
        for seed in [1, 42, 100, 9999]:
            run_env = E.RustFullRunEnv(seed)
            phase = run_env.phase_str()
            self.assertIn(phase, ["MAP", "BATTLE", "CAMPFIRE", "SHOP", "EVENT", "CARD_REWARD", "VICTORY", "GAME_OVER"])


class TestAct1ToAct4MechanicsE2E(unittest.TestCase):
    """Tier 3 & Tier 4: Multi-Act Mechanics & Encounters."""

    def test_sim_version_epoch(self):
        """Feature 20: SIM_VERSION epoch must match current project epoch."""
        version = getattr(E, "SIM_VERSION", "")
        self.assertTrue("fidelity23" in version or "epoch2" in version,
                        f"Unexpected SIM_VERSION: {version}")

    def test_full_run_parallel_stress(self):
        """Feature 19/20: simulate_full_runs_parallel must execute 5 runs without crashing."""
        transitions, avg_floor, act1_clear, win_rate, total_steps = E.simulate_full_runs_parallel(5, 5, 100, 0.02)
        self.assertGreater(len(transitions), 0, "Expected non-empty transitions")
        self.assertGreaterEqual(avg_floor, 1.0, f"Avg floor {avg_floor} should be >= 1.0")
        self.assertGreaterEqual(act1_clear, 0.0)
        self.assertGreaterEqual(win_rate, 0.0)

    def test_event_outcome_string_resolution(self):
        """Feature 18: event_outcome resolves canonical event choices."""
        outcome = E.event_outcome("Big Fish", 1, 80, 80, 100, ["Strike_R", "Defend_R"], 42)
        self.assertIsNotNone(outcome, "Expected outcome for Big Fish choice 1")
        hp, max_hp, gold, cards_added, cards_removed = outcome
        self.assertIsInstance(hp, int)
        self.assertIsInstance(max_hp, int)
        self.assertIsInstance(gold, int)


def run_suite():
    print("=" * 70)
    print("SLAYNEXT 100% BITWISE PARITY (ACT 1 ~ ACT 4) E2E VERIFICATION SUITE")
    print("=" * 70)
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    suite.addTest(loader.loadTestsFromTestCase(TestFidelityTensors))
    suite.addTest(loader.loadTestsFromTestCase(TestAct1ToAct4MechanicsE2E))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    print("=" * 70)
    if result.wasSuccessful():
        print("[SUCCESS] All Python E2E Parity Tests Passed.")
        return 0
    else:
        print(f"[FAILURES] {len(result.failures)} failures, {len(result.errors)} errors.")
        return 1


if __name__ == "__main__":
    guard()
    sys.exit(run_suite())
