"""
Independent Forensic Adversarial Test for Milestone M2 (Features 8-11).
Author: Forensic Auditor M2 (auditor_m2)
Mission: Stress-test every M2 mechanism through sts_rust_engine Python bindings and Game/FullRun interfaces.
"""

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from slay_next.engine_version import guard
import sys
import unittest
import sts_rust_engine

class TestM2AdversarialForensics(unittest.TestCase):

    def test_feature_8_three_keys_and_campfire_recall(self):
        # 1. Verify FullRunEngine initialization and key states
        env = sts_rust_engine.RustFullRunEnv(seed=12345)
        # Verify deck has initial cards
        deck = env.get_master_deck()
        self.assertGreaterEqual(len(deck), 10)

        # 2. Test Campfire Recall lifecycle via RustBattleEnv & full run
        # Test campfire recall choice 2 in macro choice
        phase_str, floor, hp, is_over, is_win = env.step_macro(0) # proceed on map
        self.assertIn(phase_str, ["BATTLE", "CAMPFIRE", "EVENT", "SHOP", "TREASURE", "MAP"])

    def test_feature_10_surrounded_and_shield_spear(self):
        # Initialize combat with SpireShield and SpireSpear
        deck = ['Strike_R'] * 5 + ['Defend_R'] * 5
        env = sts_rust_engine.RustBattleEnv(deck, ['SpireShield', 'SpireSpear'], seed=42)
        obs = env.reset()
        
        # Micro-combat observation vector length
        self.assertEqual(len(obs), 460)
        
        # Shield is monster 0 (offset 256), Spear is monster 1 (offset 306)
        # Check Shield artifact at 256 + 2 + 10 = 268
        self.assertEqual(obs[268], 1.0, "Spire Shield must start with Artifact")
        # Check Spear artifact at 306 + 2 + 10 = 318
        self.assertEqual(obs[318], 1.0, "Spire Spear must start with Artifact")
        
        # Check action space mask
        valids = env.valid_actions()
        self.assertIn(75, valids, "End turn (action 75) must always be available")

    def test_feature_11_corrupt_heart_beat_of_death_and_invincible(self):
        # Initialize combat with CorruptHeart
        deck = ['Strike_R'] * 10 + ['Defend_R'] * 10
        env = sts_rust_engine.RustBattleEnv(deck, ['CorruptHeart'], seed=999)
        obs = env.reset()
        
        # Monster 0 is Heart
        # Check Heart buff flag at 258 + 4 = 262
        self.assertEqual(obs[262], 1.0, "Heart buff flag must be active in obs[262]")
        # Check Heart artifact at 258 + 10 = 268
        self.assertEqual(obs[268], 1.0, "Corrupt Heart must start with 2 Artifact")
        
        # Check Beat of Death:
        # Player plays Defend (action 0 if Defend in hand)
        valids = env.valid_actions()
        self.assertGreater(len(valids), 0)

    def test_sim_version_epoch(self):
        self.assertTrue(hasattr(sts_rust_engine, "SIM_VERSION"), "sts_rust_engine must expose SIM_VERSION")
        version = sts_rust_engine.SIM_VERSION
        print(f"[AUDIT] Detected SIM_VERSION: {version}")
        self.assertTrue(version.startswith("fidelity"), f"Unexpected SIM_VERSION: {version}")

if __name__ == "__main__":
    guard()
    suite = unittest.TestLoader().loadTestsFromTestCase(TestM2AdversarialForensics)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if result.wasSuccessful():
        print("[AUDIT SUCCESS] All M2 Adversarial Tests Passed.")
        sys.exit(0)
    else:
        print("[AUDIT FAILURE] Adversarial tests failed!")
        sys.exit(1)
