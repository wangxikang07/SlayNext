import unittest
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import sts_rust_engine as E
from scripts.search_server import parse_snapshot_to_sync_args, _aggregate_leaf_qs
from slay_next.training.train_coevolution import (
    MacroScorer, MacroCritic, EntityTransformer,
    compute_gae, play_coevolve_game, INPUT_DIM, OBS_DIM
)

class TestParityBugs(unittest.TestCase):

    def test_energy_parsing_zero(self):
        """Bug 2 verification: player with 0 energy must NOT be parsed as 3."""
        state = {
            "combat_state": {
                "player": {"energy": 0, "current_hp": 60, "max_hp": 80, "block": 0}
            }
        }
        args = parse_snapshot_to_sync_args(state)
        player_tuple = args[0]
        self.assertEqual(player_tuple[3], 0, f"Expected 0 energy, got {player_tuple[3]}")

        # Non-zero energy
        state2 = {
            "combat_state": {
                "player": {"energy": 2, "current_hp": 60, "max_hp": 80, "block": 0}
            }
        }
        args2 = parse_snapshot_to_sync_args(state2)
        self.assertEqual(args2[0][3], 2)

    def test_avoid_premature_endturn(self):
        """Bug 3 verification: when player has energy and playable cards, End Turn (Action 75) should not win on noise."""
        acts = [0, 4, 75]
        # Action 75 has a tiny float advantage (0.002 vs 0.001) within noise threshold (<0.05)
        qs = [0.001, 0.002, 0.003]

        # With avoid_premature_endturn=True, action 4 should be preferred over premature pass
        best_act, _ = _aggregate_leaf_qs(acts, qs, temp=0.5, avoid_premature_endturn=True)
        self.assertEqual(best_act, 4, f"Expected active play 4, got {best_act}")

        # When avoid_premature_endturn=False (0 energy), 75 can be chosen
        best_act_no_guard, _ = _aggregate_leaf_qs(acts, qs, temp=0.5, avoid_premature_endturn=False)
        self.assertEqual(best_act_no_guard, 75, f"Expected 75 when guard inactive, got {best_act_no_guard}")

    def test_macro_gae_computation(self):
        """Task 4 verification: macro advantages and returns compute true GAE with TD deltas."""
        critic = MacroCritic(obs_dim=OBS_DIM)
        # 3 mock steps
        dummy_o = [0.0] * OBS_DIM
        mock_traj = [
            (dummy_o, [], 0, 0.50, dummy_o, 0.0, False),
            (dummy_o, [], 0, 0.35, dummy_o, 0.0, True),
            (dummy_o, [], 0, 0.20, dummy_o, 1.0, False),
        ]
        gamma = 0.99
        gae_lambda = 0.95
        advs, rets = compute_gae(critic, mock_traj, gamma=gamma, gae_lambda=gae_lambda)
        self.assertEqual(len(advs), 3)
        self.assertEqual(len(rets), 3)
        with torch.no_grad():
            v0, b_l = critic(torch.tensor([dummy_o], dtype=torch.float32), return_aux=True)
            v0 = v0.item()
            if b_l.dim() > 1 and b_l.shape[-1] >= 4:
                probs = (
                    0.1 * torch.sigmoid(b_l[:, 0])
                    + 0.2 * torch.sigmoid(b_l[:, 1])
                    + 0.3 * torch.sigmoid(b_l[:, 2])
                    + 0.4 * torch.sigmoid(b_l[:, 3])
                )
                phi0 = (0.2 * probs).item()
            elif b_l.dim() > 1 and b_l.shape[-1] >= 2:
                probs = 0.6 * torch.sigmoid(b_l[:, 0]) + 0.4 * torch.sigmoid(b_l[:, 1])
                phi0 = (0.2 * probs).item()
            else:
                phi0 = (0.2 * torch.sigmoid(b_l)).item()
        self.assertAlmostEqual(rets[0], advs[0] + v0, places=4)
        self.assertAlmostEqual(rets[1], advs[1] + v0, places=4)
        self.assertAlmostEqual(rets[2], advs[2] + v0, places=4)
        delta_2 = (0.20 - phi0) - v0
        self.assertAlmostEqual(advs[2], delta_2, places=4)

    def test_eval_pure_mode_execution(self):
        """Task 1 verification: play_coevolve_game runs in pure eval mode without MCTS teacher."""
        macro_net = MacroScorer(input_dim=INPUT_DIM)
        battle_net = EntityTransformer(obs_dim=492, action_dim=76, d_model=256, n_heads=4, n_layers=4)
        macro_net.eval()
        battle_net.eval()

        res = play_coevolve_game(
            seed=42, macro_net=macro_net, battle_net=battle_net,
            train=False, mcts_sims=0, asc=0, max_steps=100, eval_mode="pure"
        )
        self.assertIn("floor", res)
        self.assertGreaterEqual(res["floor"], 1)
        self.assertEqual(len(res["macro_traj"]), 0) # In eval mode, no training trajectories recorded
        self.assertEqual(len(res["battle_traj"]), 0)

if __name__ == "__main__":
    unittest.main()
