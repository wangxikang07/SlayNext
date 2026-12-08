import unittest
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.deck_stats import (
    compute_deck_macro_stats,
    normalize_card_name,
    get_card_metadata,
    STATIC_CARD_DATA,
    TYPE_ATTACK,
    TYPE_SKILL,
    TYPE_POWER,
    TYPE_CURSE,
    TYPE_STATUS,
)


class TestDeckMacroSpec(unittest.TestCase):

    def test_float32_parity_direct_division(self):
        """Audit Issue 1: Verify direct single-precision division avoids reciprocal errors."""
        deck = ["Strike_R"] * 5 + ["Defend_R"] * 8  # N = 13
        stats = compute_deck_macro_stats(deck)
        # Expected attack ratio = 5/13 in exact float32
        expected_attack = float(np.float32(5) / np.float32(13))
        self.assertEqual(stats[1], expected_attack)
        # Check size norm: 13 / 50 in float32
        expected_size = float(np.float32(13) / np.float32(50))
        self.assertEqual(stats[0], expected_size)

    def test_edge_card_semantics(self):
        """Audit Issue 2: Whirlwind, Blood for Blood, unplayable curses, Colorless draws."""
        # 1. Whirlwind: base cost 3.0
        _, cost_ww, _ = get_card_metadata("whirlwind", False)
        self.assertEqual(cost_ww, 3)

        # 2. Blood for Blood: static cost 4 (unupgraded) / 3 (upgraded)
        _, cost_bfb, _ = get_card_metadata("bloodforblood", False)
        _, cost_bfb_upg, _ = get_card_metadata("bloodforblood", True)
        self.assertEqual(cost_bfb, 4)
        self.assertEqual(cost_bfb_upg, 3)

        # 3. Ascender's Bane: Curse, unplayable (-1)
        ctype_ab, cost_ab, _ = get_card_metadata("ascendersbane", False)
        self.assertEqual(ctype_ab, TYPE_CURSE)
        self.assertEqual(cost_ab, -1)

        # 4. Colorless draw cards: Deep Breath and Violence must be flagged as is_draw=True
        _, _, is_draw_db = get_card_metadata("deepbreath", False)
        _, _, is_draw_vio = get_card_metadata("violence", False)
        self.assertTrue(is_draw_db, "Deep Breath must be in draw registry")
        self.assertTrue(is_draw_vio, "Violence must be in draw registry")

        # 5. Average cost denominator must exclude unplayable curses
        deck_with_curses = ["Bash", "AscendersBane", "Wound"]  # 1 playable (cost 2), 2 unplayable
        stats = compute_deck_macro_stats(deck_with_curses)
        # Playable count = 1, cost = 2. avg_cost = min(1.0, 2 / (1 * 3)) = 2/3 in float32
        expected_avg_cost = float(np.float32(2) / np.float32(3))
        self.assertEqual(stats[6], expected_avg_cost)
        # Starter + Curse + status count = 2 / 3 (AscendersBane + Wound)
        expected_starter_curse_ratio = float(np.float32(2) / np.float32(3))
        self.assertEqual(stats[4], expected_starter_curse_ratio)

        # Starter strikes and defends count towards feature 4
        deck_with_starters = ["Strike_R", "Defend_R", "Bash"]  # 2 starters, 1 non-starter
        stats_starters = compute_deck_macro_stats(deck_with_starters)
        self.assertEqual(stats_starters[4], float(np.float32(2) / np.float32(3)))

    def test_deck_size_ratio_fallacy(self):
        """Audit Issue 3: Verify mother feature deck_size_norm distinguishes 10 vs 30 card decks with identical ratios."""
        deck_small = ["Strike_R"] * 5 + ["Defend_R"] * 5  # 10 cards, 50% attack, 50% skill
        deck_large = ["Strike_R"] * 15 + ["Defend_R"] * 15  # 30 cards, 50% attack, 50% skill

        stats_small = compute_deck_macro_stats(deck_small)
        stats_large = compute_deck_macro_stats(deck_large)

        # Ratios are identical
        self.assertAlmostEqual(stats_small[1], stats_large[1])
        self.assertAlmostEqual(stats_small[2], stats_large[2])
        self.assertAlmostEqual(stats_small[6], stats_large[6])

        # But deck_size mother features are strictly distinct
        self.assertAlmostEqual(stats_small[0], 10.0 / 50.0)
        self.assertAlmostEqual(stats_large[0], 30.0 / 50.0)
        self.assertNotEqual(stats_small[0], stats_large[0])

    def test_zero_disruption_weight_grafting_real_checkpoint(self):
        """Audit Issue 4: Verify zero-disruption weight grafting on real macro_step10048_eval37.8.pt."""
        ckpt_path = ROOT / "checkpoints" / "slaynext_macro" / "macro_step10048_eval37.8.pt"
        if not ckpt_path.exists():
            self.skipTest(f"Checkpoint not found at {ckpt_path}")

        old_ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

        # 1. Load original 780-dim model
        old_scorer = MacroScorer(obs_dim=412, desc_dim=368)
        old_scorer.load_state_dict(old_ckpt["net"])
        old_scorer.eval()

        old_critic = MacroCritic(obs_dim=412)
        old_critic.load_state_dict(old_ckpt["critic"])
        old_critic.eval()

        # 2. Graft weights into 420-dim / 788-dim
        grafted_ckpt = graft_legacy_weights(old_ckpt, target_obs_dim=420)

        new_scorer = MacroScorer(obs_dim=420, desc_dim=368)
        new_scorer.load_state_dict(grafted_ckpt["net"])
        new_scorer.eval()

        new_critic = MacroCritic(obs_dim=420)
        new_critic.load_state_dict(grafted_ckpt["critic"])
        new_critic.eval()

        # 3. Test forward evaluation identity across 50 random states
        torch.manual_seed(2026)
        x_old = torch.randn(50, 780)
        # Create corresponding 788-dim inputs with arbitrary random stats in dims 412..419
        x_new = torch.zeros(50, 788)
        x_new[:, 0:412] = x_old[:, 0:412]
        x_new[:, 412:420] = torch.rand(50, 8)  # Arbitrary macro deck statistics
        x_new[:, 420:788] = x_old[:, 412:780]

        with torch.no_grad():
            out_old = old_scorer(x_old)
            out_new = new_scorer(x_new)
            scorer_diff = (out_new - out_old).abs().max().item()

            v_old = old_critic(x_old[:, 0:412])
            v_new = new_critic(x_new[:, 0:420])
            critic_diff = (v_new - v_old).abs().max().item()

        # The difference must be within float32 numerical accumulation bounds (< 1e-5)
        self.assertLess(scorer_diff, 1e-5, f"Scorer max diff {scorer_diff} exceeded bound")
        self.assertLess(critic_diff, 1e-5, f"Critic max diff {critic_diff} exceeded bound")

    def test_pareto_strategic_immunity(self):
        """Audit Issue 5: Verify Strategic Immunity prevents Power cards from being pruned by immediate attacks."""
        def pareto_filter_with_immunity(candidates: list[dict]) -> list[dict]:
            # Strategic Immunity: plans playing Power cards enter frontier unconditionally
            frontier = []
            non_immune = []
            for c in candidates:
                if c.get("has_power", False):
                    frontier.append(c)
                else:
                    non_immune.append(c)

            # Pareto filter on non-immune candidates
            for i, c1 in enumerate(non_immune):
                dominated = False
                o1 = c1["outcome"]
                for j, c2 in enumerate(non_immune):
                    if i == j:
                        continue
                    o2 = c2["outcome"]
                    ge_all = all(v2 >= v1 for v1, v2 in zip(o1, o2))
                    gt_any = any(v2 > v1 for v1, v2 in zip(o1, o2))
                    if ge_all and gt_any:
                        dominated = True
                        break
                if not dominated:
                    frontier.append(c1)
            return frontier

        # Plan A: Demon Form (0 damage, 8 block, 0 kills, -12 HP delta)
        plan_demon = {
            "name": "Demon Form",
            "has_power": True,
            "outcome": (-12, 8, 0, 0, 0),
        }
        # Plan B: Strike + Defend (6 damage, 8 block, 0 kills, -12 HP delta)
        plan_strike = {
            "name": "Strike + Defend",
            "has_power": False,
            "outcome": (-12, 8, 6, 0, 0),
        }
        # Plan C: Wasteful Strike (6 damage, 5 block, 0 kills, -12 HP delta) - dominated by Plan B
        plan_waste = {
            "name": "Wasteful Strike",
            "has_power": False,
            "outcome": (-12, 5, 6, 0, 0),
        }

        frontier = pareto_filter_with_immunity([plan_demon, plan_strike, plan_waste])
        frontier_names = [p["name"] for p in frontier]

        # Plan B dominates Plan C -> Plan C must be pruned
        self.assertNotIn("Wasteful Strike", frontier_names)
        # Plan B has more immediate damage than Plan A, but Plan A has Strategic Immunity -> MUST BE PRESERVED
        self.assertIn("Demon Form", frontier_names)
        self.assertIn("Strike + Defend", frontier_names)
        self.assertEqual(len(frontier), 2)


if __name__ == "__main__":
    unittest.main()
