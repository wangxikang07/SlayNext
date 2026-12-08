import unittest
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "slay_next"))

from slay_next.models.entity_transformer import EntityTransformer
from slay_next.models.macro_scorer import MacroScorer
from tools.graft_battle_actor_76 import (
    graft_battle_state_dict,
    graft_macro_state_dict,
)


class TestGraft76(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

    def test_battle_actor_slice_grafting_logits_identity(self):
        """Verifies that 66-dim to 76-dim weight grafting preserves 100% mathematical
        identity on actions 0..64 and action 75 (old action 65)."""
        # Create a 66-dim battle model with random weights
        model_66 = EntityTransformer(obs_dim=460, action_dim=66, d_model=256, n_heads=4, n_layers=4)
        model_66.eval()
        sd_66 = model_66.state_dict()

        # Graft to 76-dim
        sd_76 = graft_battle_state_dict(sd_66)
        model_76 = EntityTransformer(obs_dim=460, action_dim=76, d_model=256, n_heads=4, n_layers=4)
        model_76.load_state_dict(sd_76, strict=True)
        model_76.eval()

        # Generate 10 test states
        obs = torch.randn(10, 460)

        with torch.no_grad():
            logits_66, val_66 = model_66(obs)
            logits_76, val_76 = model_76(obs)

        # 1. Critic value must be 100% bit-exact
        val_diff = (val_66 - val_76).abs().max().item()
        self.assertLess(val_diff, 1e-6, f"Value head diverged: diff={val_diff}")

        # 2. Card actions (0..49) must be 100% identical
        card_diff = (logits_66[:, 0:50] - logits_76[:, 0:50]).abs().max().item()
        self.assertLess(card_diff, 1e-6, f"Card actions 0..49 diverged: diff={card_diff}")

        # 3. Potion slots 0..2 (50..64) must be 100% identical
        pot_diff = (logits_66[:, 50:65] - logits_76[:, 50:65]).abs().max().item()
        self.assertLess(pot_diff, 1e-6, f"Potion actions 50..64 diverged: diff={pot_diff}")

        # 4. End Turn action (old 65, new 75) must be 100% identical
        endturn_diff = (logits_66[:, 65] - logits_76[:, 75]).abs().max().item()
        self.assertLess(endturn_diff, 1e-6, f"End Turn action diverged: diff={endturn_diff}")

        # 5. Masked Softmax Policy Identity:
        # When potion slots 3 and 4 are masked out (legal mask for 65..74 is 0),
        # masked policy probabilities over valid actions must match old policy exactly.
        mask_66 = torch.zeros(10, 66)
        mask_66[:, 0:10] = 1.0   # first 10 card actions valid
        mask_66[:, 50:53] = 1.0  # 3 potion actions valid
        mask_66[:, 65] = 1.0     # end turn valid

        mask_76 = torch.zeros(10, 76)
        mask_76[:, 0:10] = 1.0
        mask_76[:, 50:53] = 1.0
        mask_76[:, 75] = 1.0     # shifted end turn
        # mask_76[:, 65:75] is strictly 0.0 (no Potion Belt)

        huge_neg = -1e9
        masked_logits_66 = torch.where(mask_66 > 0.5, logits_66, torch.tensor(huge_neg))
        prob_66 = F.softmax(masked_logits_66, dim=-1)

        masked_logits_76 = torch.where(mask_76 > 0.5, logits_76, torch.tensor(huge_neg))
        prob_76 = F.softmax(masked_logits_76, dim=-1)

        prob_card_diff = (prob_66[:, 0:50] - prob_76[:, 0:50]).abs().max().item()
        prob_pot_diff = (prob_66[:, 50:65] - prob_76[:, 50:65]).abs().max().item()
        prob_end_diff = (prob_66[:, 65] - prob_76[:, 75]).abs().max().item()

        self.assertLess(prob_card_diff, 1e-6, f"Policy prob diff on cards: {prob_card_diff}")
        self.assertLess(prob_pot_diff, 1e-6, f"Policy prob diff on potions: {prob_pot_diff}")
        self.assertLess(prob_end_diff, 1e-6, f"Policy prob diff on end turn: {prob_end_diff}")

    def test_potion_slots_3_4_smooth_initialization(self):
        """Verifies that weights for potion slots 3 and 4 are initialized from
        the mean of slots 0..2 for each target."""
        model_66 = EntityTransformer(obs_dim=460, action_dim=66, d_model=256, n_heads=4, n_layers=4)
        sd_66 = model_66.state_dict()
        sd_76 = graft_battle_state_dict(sd_66)

        w_old = sd_66["potion_head.2.weight"]
        b_old = sd_66["potion_head.2.bias"]
        w_new = sd_76["potion_head.2.weight"]
        b_new = sd_76["potion_head.2.bias"]

        for slot in (3, 4):
            for target in range(5):
                idx = slot * 5 + target
                ref = [s * 5 + target for s in range(3)]
                expected_w = w_old[ref].mean(dim=0)
                expected_b = b_old[ref].mean()
                self.assertTrue(torch.allclose(w_new[idx], expected_w, atol=1e-7))
                self.assertTrue(torch.allclose(b_new[idx], expected_b, atol=1e-7))

    def test_macro_zero_bias_column_initialization(self):
        """Verifies that zeroing column 416 in MacroScorer removes any activation shift
        from the new starter_curse_ratio feature at t=0."""
        macro_model = MacroScorer(input_dim=788)
        sd = graft_macro_state_dict(macro_model.state_dict())
        macro_model.load_state_dict(sd)
        macro_model.eval()

        # Base input state
        x_base = torch.randn(8, 788)
        # Input state with starter_curse_ratio (column 416) altered dramatically (e.g. from 0.0 to 1.0)
        x_altered = x_base.clone()
        x_altered[:, 416] = 1.0
        x_base[:, 416] = 0.0

        with torch.no_grad():
            score_base = macro_model(x_base)
            score_altered = macro_model(x_altered)

        diff = (score_base - score_altered).abs().max().item()
        self.assertAlmostEqual(diff, 0.0, places=6,
                               msg=f"starter_curse_ratio column 416 introduced non-zero activation bias: {diff}")


if __name__ == "__main__":
    unittest.main()
