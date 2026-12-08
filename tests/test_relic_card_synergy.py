"""Comprehensive unit tests for Relic-Card Synergy Modeling in MacroScorer.

Tests:
  1. Zero-disruption weight grafting identity & policy Softmax invariance (t=0)
  2. LayerNorm numerical stability across relic counts (0, 1, 25, 178 relics)
  3. Strict decision gating isolation (MAP, CAMPFIRE, SHOP relics/potions/purge, EVENT, CARD skip)
  4. Gradient flow and learning dynamics on card vs non-card decisions
  5. ONNX opset 11 export and ORT execution parity
"""
from __future__ import annotations

import unittest
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "slay_next"))

from slay_next.models.macro_scorer import (
    MacroScorer,
    MacroCritic,
    graft_legacy_weights,
    graft_scorer_state_dict,
)


class TestRelicCardSynergy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ckpt_latest = ROOT / "checkpoints" / "coevolution" / "latest_macro.pt"
        cls.ckpt_legacy = ROOT / "checkpoints" / "slaynext_macro" / "macro_step10048_eval37.8.pt"

    def test_weight_grafting_identity_latest_macro(self):
        """Verify that loading latest_macro.pt (788-dim, card-only synergy) produces exact 0.0 drift."""
        if not self.ckpt_latest.exists():
            self.skipTest(f"Checkpoint not found at {self.ckpt_latest}")

        raw_ckpt = torch.load(str(self.ckpt_latest), map_location="cpu", weights_only=False)
        old_net_sd = raw_ckpt.get("ema", raw_ckpt.get("net"))

        # Build baseline scorer with old 96-dim synergy manually
        class LegacyScorer(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(788, 128), nn.ReLU(),
                    nn.Linear(128, 128), nn.ReLU(),
                    nn.Linear(128, 1),
                )
                self.deck_embed = nn.Linear(220, 32, bias=False)
                self.cand_embed = nn.Linear(256, 32, bias=False)
                self.synergy_mlp = nn.Sequential(
                    nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, 1),
                )

            def forward(self, x):
                base_score = self.net(x)
                off = 420
                cand = x[:, off + 5 : off + 261]
                is_card_reward = x[:, off + 4] > 0.5
                is_shop_card = (x[:, off + 2] > 0.5) & (x[:, off + 289] > 0.5)
                is_card = ((is_card_reward | is_shop_card) & (cand.sum(dim=-1) > 0.5)).unsqueeze(-1).float()
                deck = x[:, 14:234]
                e_deck = self.deck_embed(deck)
                e_cand = self.cand_embed(cand)
                inter = torch.cat([e_cand, e_deck, e_cand * e_deck], dim=-1)
                syn_score = self.synergy_mlp(inter) * is_card
                return base_score + syn_score

        legacy_model = LegacyScorer()
        legacy_sd = {
            k: v for k, v in old_net_sd.items()
            if not (k.startswith("relic_") or k.startswith("boss_head") or k.startswith("context_"))
        }
        if old_net_sd.get("synergy_mlp.0.weight", torch.empty(0)).shape[1] > 96:
            legacy_sd["synergy_mlp.0.weight"] = old_net_sd["synergy_mlp.0.weight"][:, :96]
        if "net.0.weight" in legacy_sd and legacy_sd["net.0.weight"].shape[1] == 791:
            legacy_sd["net.0.weight"] = torch.cat([legacy_sd["net.0.weight"][:, :420], legacy_sd["net.0.weight"][:, 423:791]], dim=1)
        legacy_model.load_state_dict(legacy_sd)
        legacy_model.eval()

        # Load into new MacroScorer with relic synergy via graft_scorer_state_dict
        new_model = MacroScorer(input_dim=788)
        new_model.load_state_dict(graft_scorer_state_dict(legacy_sd, target_obs_dim=420))
        new_model.eval()

        # Generate 100 diverse inputs including card rewards and non-card actions
        torch.manual_seed(42)
        batch = torch.randn(100, 788)
        # 40 card rewards with random cards and relics
        batch[:40, 420 + 4] = 1.0  # DT_CARD
        for i in range(40):
            card_id = i % 256
            batch[i, 420 + 5 + card_id] = 1.0
            n_relics = (i * 3) % 25
            if n_relics > 0:
                relic_slots = torch.randperm(178)[:n_relics]
                batch[i, 234 + relic_slots] = 1.0

        # 30 shop cards with random relics
        batch[40:70, 420 + 2] = 1.0    # DT_SHOP
        batch[40:70, 420 + 289] = 1.0  # SITEM card
        for i in range(40, 70):
            card_id = (i * 7) % 256
            batch[i, 420 + 5 + card_id] = 1.0
            batch[i, 234 + torch.randperm(178)[:5]] = 1.0

        # 30 map / rest / shop relic actions (non-cards)
        batch[70:80, 420 + 0] = 1.0    # DT_MAP
        batch[80:90, 420 + 1] = 1.0    # DT_REST
        batch[90:100, 420 + 2] = 1.0   # DT_SHOP
        batch[90:100, 420 + 290] = 1.0 # SITEM relic

        with torch.no_grad():
            y_legacy = legacy_model(batch)
            y_new = new_model(batch)
            diff = (y_new - y_legacy).abs().max().item()

        self.assertEqual(diff, 0.0, f"Forward output drifted by {diff} at t=0!")

        # Also test softmax action probabilities over candidates in a simulated card draft
        cand_batch = batch[:4] # 4 candidate cards
        with torch.no_grad():
            prob_legacy = F.softmax(legacy_model(cand_batch).squeeze(-1), dim=-1)
            prob_new = F.softmax(new_model(cand_batch).squeeze(-1), dim=-1)
            prob_diff = (prob_new - prob_legacy).abs().max().item()
        self.assertEqual(prob_diff, 0.0, f"Softmax probabilities drifted by {prob_diff} at t=0!")

    def test_weight_grafting_legacy_780dim(self):
        """Verify grafting from legacy 780-dim checkpoint (macro_step10048_eval37.8.pt)."""
        if not self.ckpt_legacy.exists():
            self.skipTest(f"Checkpoint not found at {self.ckpt_legacy}")

        old_ckpt = torch.load(str(self.ckpt_legacy), map_location="cpu", weights_only=False)
        grafted = graft_legacy_weights(old_ckpt, target_obs_dim=420)

        scorer = MacroScorer(input_dim=788)
        scorer.load_state_dict(grafted["net"])
        scorer.eval()

        self.assertEqual(scorer.synergy_mlp[0].weight.shape, (32, 224))
        self.assertEqual(scorer.relic_embed.weight.shape, (32, 178))
        self.assertEqual(scorer.relic_norm.weight.shape, (32,))

    def test_layernorm_numerical_stability(self):
        """Verify LayerNorm prevents norm explosion across 0, 1, 25, 178 relics without NaNs."""
        scorer = MacroScorer(input_dim=788)
        scorer.eval()

        # 1. Zero relics: has_relic gate must keep e_relic strictly zero
        x_zero = torch.zeros(10, 788)
        x_zero[:, 420 + 4] = 1.0 # card reward
        x_zero[:, 420 + 10] = 1.0
        relic_zero = x_zero[:, 234:412]
        has_relic_zero = (relic_zero.sum(dim=-1, keepdim=True) > 0.5).float()
        e_relic_zero = scorer.relic_norm(scorer.relic_embed(relic_zero)) * has_relic_zero
        self.assertEqual(e_relic_zero.abs().max().item(), 0.0)

        # 2. Compare norm for 1 relic vs 25 relics vs 178 relics
        x_1 = torch.zeros(10, 788)
        x_1[:, 234] = 1.0 # 1 relic
        e_1 = scorer.relic_norm(scorer.relic_embed(x_1[:, 234:412]))
        norm_1 = torch.norm(e_1, dim=-1).mean().item()

        x_25 = torch.zeros(10, 788)
        x_25[:, 234 : 234 + 25] = 1.0 # 25 relics
        e_25 = scorer.relic_norm(scorer.relic_embed(x_25[:, 234:412]))
        norm_25 = torch.norm(e_25, dim=-1).mean().item()

        x_all = torch.zeros(10, 788)
        x_all[:, 234:412] = 1.0 # 178 relics
        e_all = scorer.relic_norm(scorer.relic_embed(x_all[:, 234:412]))
        norm_all = torch.norm(e_all, dim=-1).mean().item()

        # Without LayerNorm, 25 relics would have ~5x the norm of 1 relic.
        # With LayerNorm, all norms are strictly bounded to sqrt(embed_dim) = sqrt(32) ≈ 5.65.
        self.assertAlmostEqual(norm_1, np.sqrt(32), delta=0.5)
        self.assertAlmostEqual(norm_25, np.sqrt(32), delta=0.5)
        self.assertAlmostEqual(norm_all, np.sqrt(32), delta=0.5)
        self.assertFalse(torch.isnan(e_all).any())
        self.assertFalse(torch.isinf(e_all).any())

    def test_strict_gating_isolation(self):
        """Verify that non-card actions (MAP, REST, SHOP relics/potions/purge, EVENT, skips) produce zero synergy."""
        scorer = MacroScorer(input_dim=788)

        # Test cases: (name, setup_fn, expected_is_card)
        cases = []

        # Case 1: MAP
        def make_map():
            x = torch.zeros(1, 788)
            x[0, 420 + 0] = 1.0 # DT_MAP
            x[0, 420 + 261] = 1.0 # room type
            x[0, 234 + 5] = 1.0 # has relic
            return x
        cases.append(("MAP", make_map(), 0.0))

        # Case 2: REST
        def make_rest():
            x = torch.zeros(1, 788)
            x[0, 420 + 1] = 1.0 # DT_REST
            x[0, 420 + 282] = 1.0 # rest option
            x[0, 234 + 5] = 1.0
            return x
        cases.append(("REST", make_rest(), 0.0))

        # Case 3: SHOP Relic (CRITICAL AUDIT: relic ID stored in OFF_CARD [5..260])
        def make_shop_relic():
            x = torch.zeros(1, 788)
            x[0, 420 + 2] = 1.0   # DT_SHOP
            x[0, 420 + 290] = 1.0 # SITEM Relic (OFF_SITEM + 1)
            x[0, 420 + 5 + 42] = 1.0 # relic index 42 in OFF_CARD space!
            x[0, 234 + 5] = 1.0
            return x
        cases.append(("SHOP_RELIC", make_shop_relic(), 0.0))

        # Case 4: SHOP Potion
        def make_shop_potion():
            x = torch.zeros(1, 788)
            x[0, 420 + 2] = 1.0   # DT_SHOP
            x[0, 420 + 291] = 1.0 # SITEM Potion
            x[0, 420 + 5 + 12] = 1.0
            return x
        cases.append(("SHOP_POTION", make_shop_potion(), 0.0))

        # Case 5: SHOP Purge
        def make_shop_purge():
            x = torch.zeros(1, 788)
            x[0, 420 + 2] = 1.0   # DT_SHOP
            x[0, 420 + 292] = 1.0 # SITEM Purge
            x[0, 420 + 5 + 15] = 1.0
            return x
        cases.append(("SHOP_PURGE", make_shop_purge(), 0.0))

        # Case 6: SHOP Leave
        def make_shop_leave():
            x = torch.zeros(1, 788)
            x[0, 420 + 2] = 1.0   # DT_SHOP
            x[0, 420 + 293] = 1.0 # SITEM Leave
            x[0, 420 + 367] = 1.0 # OFF_PASS
            return x
        cases.append(("SHOP_LEAVE", make_shop_leave(), 0.0))

        # Case 7: EVENT option
        def make_event():
            x = torch.zeros(1, 788)
            x[0, 420 + 3] = 1.0   # DT_EVENT
            x[0, 420 + 295] = 1.0 # event id
            x[0, 234 + 1] = 1.0
            return x
        cases.append(("EVENT", make_event(), 0.0))

        # Case 8: CARD REWARD SKIP
        def make_card_skip():
            x = torch.zeros(1, 788)
            x[0, 420 + 4] = 1.0   # DT_CARD
            x[0, 420 + 367] = 1.0 # OFF_PASS (cand slots all 0)
            x[0, 234 + 1] = 1.0
            return x
        cases.append(("CARD_SKIP", make_card_skip(), 0.0))

        # Case 9: ACTUAL CARD REWARD (positive control)
        def make_card_reward():
            x = torch.zeros(1, 788)
            x[0, 420 + 4] = 1.0   # DT_CARD
            x[0, 420 + 5 + 33] = 1.0 # Demon Form
            x[0, 234 + 1] = 1.0
            return x
        cases.append(("CARD_REWARD", make_card_reward(), 1.0))

        # Case 10: ACTUAL SHOP CARD (positive control)
        def make_shop_card():
            x = torch.zeros(1, 788)
            x[0, 420 + 2] = 1.0   # DT_SHOP
            x[0, 420 + 289] = 1.0 # SITEM Card
            x[0, 420 + 5 + 33] = 1.0
            x[0, 234 + 1] = 1.0
            return x
        cases.append(("SHOP_CARD", make_shop_card(), 1.0))

        for name, x, exp_is_card in cases:
            off = scorer.obs_dim
            cand = x[:, off + 5 : off + 261]
            is_card_reward = x[:, off + 4] > 0.5
            is_shop_card = (x[:, off + 2] > 0.5) & (x[:, off + 289] > 0.5)
            is_card = ((is_card_reward | is_shop_card) & (cand.sum(dim=-1) > 0.5)).unsqueeze(-1).float()

            self.assertEqual(
                is_card.item(),
                exp_is_card,
                f"Action '{name}' expected is_card={exp_is_card}, got {is_card.item()}"
            )

            # Check backward isolation for non-card actions
            if exp_is_card == 0.0:
                scorer.zero_grad()
                out = scorer(x)
                out.backward()
                self.assertTrue(
                    scorer.relic_embed.weight.grad is None
                    or scorer.relic_embed.weight.grad.norm().item() == 0.0,
                    f"Action '{name}' leaked gradient to relic_embed!"
                )

    def test_relic_synergy_gradient_flow_and_expressiveness(self):
        """Verify that card actions with active relics receive strong, non-zero gradients on synergy weights."""
        scorer = MacroScorer(input_dim=788)
        scorer.train()

        x = torch.zeros(4, 788)
        x[:, 420 + 4] = 1.0 # DT_CARD
        x[:, 420 + 5 + 10] = 1.0 # Card candidate
        x[:, 14 + 2] = 1.0 # Deck card
        x[:, 234 + 5] = 1.0 # Owned relic

        # Give synergy layer random weights to simulate mid-training state
        nn.init.normal_(scorer.synergy_mlp[0].weight, std=0.1)

        scorer.zero_grad()
        score = scorer(x).sum()
        score.backward()

        self.assertIsNotNone(scorer.relic_embed.weight.grad)
        self.assertGreater(scorer.relic_embed.weight.grad.norm().item(), 1e-4)
        self.assertIsNotNone(scorer.relic_norm.weight.grad)
        self.assertGreater(scorer.relic_norm.weight.grad.norm().item(), 1e-4)

    def test_onnx_export_and_runtime_parity(self):
        """Verify that MacroScorer with Relic-Card synergy exports to ONNX and matches PyTorch output."""
        import onnxruntime as ort

        scorer = MacroScorer(input_dim=788)
        scorer.eval()

        dummy = torch.randn(5, 788)
        dummy[:, 420 + 4] = 1.0
        dummy[:, 420 + 5 + 7] = 1.0
        dummy[:, 234 + 3] = 1.0

        tmp_onnx = ROOT / "tmp_test_macro_scorer.onnx"
        try:
            torch.onnx.export(
                scorer,
                dummy,
                str(tmp_onnx),
                input_names=["input"],
                output_names=["score"],
                dynamic_axes={"input": {0: "batch_size"}, "score": {0: "batch_size"}},
                opset_version=11,
            )

            sess = ort.InferenceSession(str(tmp_onnx))
            for b_size in (1, 3, 16):
                x_test = torch.randn(b_size, 788)
                torch_out = scorer(x_test).detach().numpy()
                ort_out = sess.run(None, {"input": x_test.numpy()})[0]
                diff = np.max(np.abs(torch_out - ort_out))
                self.assertLess(diff, 1e-5, f"ORT vs PyTorch diff {diff} exceeded 1e-5 for batch {b_size}")
        finally:
            if tmp_onnx.exists():
                tmp_onnx.unlink()

    def test_forward_1d_tensor_support(self):
        """Verify MacroScorer.forward supports 1D tensors [input_dim] without indexing crash."""
        scorer = MacroScorer(input_dim=788)
        scorer.eval()

        # 1D single candidate tensor
        x_1d = torch.randn(788)
        x_1d[420 + 4] = 1.0       # DT_CARD
        x_1d[420 + 5 + 10] = 1.0  # Card ID
        x_1d[234 + 3] = 1.0       # Relic

        out_1d = scorer(x_1d)
        self.assertEqual(out_1d.shape, torch.Size([1]))

        # Check equivalence with 2D unsqueezed batch
        out_2d = scorer(x_1d.unsqueeze(0)).squeeze(0)
        self.assertEqual(out_1d.item(), out_2d.item())

    def test_score_empty_candidates_returns_empty_tensor(self):
        """Verify MacroScorer.score handles empty candidate descriptor list without crashing on stack."""
        scorer = MacroScorer(input_dim=788)
        obs = torch.randn(420)
        scores = scorer.score(obs, [])
        self.assertEqual(scores.shape, torch.Size([0]))

    def test_pure_mlp_checkpoint_grafting_zero_drift(self):
        """Verify grafting a legacy checkpoint with NO synergy layer (pure Base MLP) achieves strict 0.0 drift."""
        pure_sd = {}
        for i in (0, 2, 4):
            in_f = 780 if i == 0 else 128
            out_f = 1 if i == 4 else 128
            pure_sd[f"net.{i}.weight"] = torch.randn(out_f, in_f)
            pure_sd[f"net.{i}.bias"] = torch.randn(out_f)

        scorer = MacroScorer(input_dim=788)
        scorer.load_state_dict(pure_sd, strict=True)
        scorer.eval()

        x = torch.randn(20, 788)
        x[:10, 420 + 4] = 1.0       # DT_CARD
        x[:10, 420 + 5 + 12] = 1.0  # Card candidate
        x[:10, 234 + 5] = 1.0       # Relic

        with torch.no_grad():
            full_out = scorer(x)
            base_out = scorer.net(x)
            diff = (full_out - base_out).abs().max().item()

        self.assertEqual(diff, 0.0, f"Pure MLP grafting introduced {diff} non-zero synergy drift at t=0!")

    def test_raw_critic_checkpoint_graft_legacy_weights(self):
        """Verify that passing a raw MacroCritic state dict to graft_legacy_weights expands obs_dim without adding relic weights."""
        c_sd = {
            "net.0.weight": torch.randn(128, 412),
            "net.0.bias": torch.zeros(128),
            "net.2.weight": torch.randn(64, 128),
            "net.2.bias": torch.zeros(64),
            "net.4.weight": torch.randn(1, 64),
            "net.4.bias": torch.zeros(1),
        }

        grafted_c = graft_legacy_weights(c_sd, target_obs_dim=420)
        self.assertEqual(grafted_c["net.0.weight"].shape, (128, 420))
        self.assertNotIn("relic_embed.weight", grafted_c)
        self.assertNotIn("relic_norm.weight", grafted_c)
        self.assertNotIn("relic_cand_embed.weight", grafted_c)
        self.assertNotIn("relic_synergy_mlp.0.weight", grafted_c)

        critic = MacroCritic(obs_dim=420)
        critic.load_state_dict(grafted_c, strict=True)

    def test_bidirectional_down_grafting(self):
        """Verify down-grafting from 788-dim to 780-dim Scorer and 420-dim to 412-dim Critic."""
        scorer_788 = MacroScorer(input_dim=788)
        sd_788 = scorer_788.state_dict()

        scorer_780 = MacroScorer(input_dim=780)
        scorer_780.load_state_dict(sd_788, strict=True)
        self.assertEqual(scorer_780.net[0].weight.shape, (128, 780))

        critic_420 = MacroCritic(obs_dim=420)
        sd_420 = critic_420.state_dict()

        critic_412 = MacroCritic(obs_dim=412)
        critic_412.load_state_dict(sd_420, strict=True)
        self.assertEqual(critic_412.net[0].weight.shape, (128, 412))

    def test_candidate_relic_gating_isolation(self):
        """Verify candidate relic synergy is strictly isolated to SHOP relics with non-empty relic slot."""
        scorer = MacroScorer(input_dim=788)
        off = scorer.obs_dim

        cases = []
        # 1. MAP
        x_map = torch.zeros(1, 788)
        x_map[0, off + 0] = 1.0
        x_map[0, off + 5 + 10] = 1.0
        x_map[0, 14 + 5] = 1.0
        cases.append(("MAP", x_map))

        # 2. REST
        x_rest = torch.zeros(1, 788)
        x_rest[0, off + 1] = 1.0
        x_rest[0, off + 5 + 10] = 1.0
        x_rest[0, 14 + 5] = 1.0
        cases.append(("REST", x_rest))

        # 3. CARD REWARD
        x_card = torch.zeros(1, 788)
        x_card[0, off + 4] = 1.0
        x_card[0, off + 5 + 10] = 1.0
        x_card[0, 14 + 5] = 1.0
        cases.append(("CARD_REWARD", x_card))

        # 4. CARD SKIP
        x_skip = torch.zeros(1, 788)
        x_skip[0, off + 4] = 1.0
        x_skip[0, off + 367] = 1.0
        x_skip[0, 14 + 5] = 1.0
        cases.append(("CARD_SKIP", x_skip))

        # 5. SHOP CARD
        x_scard = torch.zeros(1, 788)
        x_scard[0, off + 2] = 1.0
        x_scard[0, off + 289] = 1.0
        x_scard[0, off + 5 + 10] = 1.0
        x_scard[0, 14 + 5] = 1.0
        cases.append(("SHOP_CARD", x_scard))

        # 6. SHOP POTION
        x_pot = torch.zeros(1, 788)
        x_pot[0, off + 2] = 1.0
        x_pot[0, off + 291] = 1.0
        x_pot[0, off + 5 + 10] = 1.0
        x_pot[0, 14 + 5] = 1.0
        cases.append(("SHOP_POTION", x_pot))

        # 7. SHOP PURGE
        x_purge = torch.zeros(1, 788)
        x_purge[0, off + 2] = 1.0
        x_purge[0, off + 292] = 1.0
        x_purge[0, off + 5 + 10] = 1.0
        x_purge[0, 14 + 5] = 1.0
        cases.append(("SHOP_PURGE", x_purge))

        # 8. SHOP LEAVE
        x_leave = torch.zeros(1, 788)
        x_leave[0, off + 2] = 1.0
        x_leave[0, off + 293] = 1.0
        x_leave[0, off + 367] = 1.0
        x_leave[0, 14 + 5] = 1.0
        cases.append(("SHOP_LEAVE", x_leave))

        # 9. EVENT
        x_event = torch.zeros(1, 788)
        x_event[0, off + 3] = 1.0
        x_event[0, off + 5 + 10] = 1.0
        x_event[0, 14 + 5] = 1.0
        cases.append(("EVENT", x_event))

        # 10. SHOP RELIC WITH EMPTY CANDIDATE SLOT
        x_empty_relic = torch.zeros(1, 788)
        x_empty_relic[0, off + 2] = 1.0
        x_empty_relic[0, off + 290] = 1.0
        x_empty_relic[0, 14 + 5] = 1.0
        cases.append(("SHOP_RELIC_EMPTY", x_empty_relic))

        for name, x in cases:
            relic_cand = x[:, off + 5 : off + 5 + 178]
            is_shop_relic = (x[:, off + 2] > 0.5) & (x[:, off + 290] > 0.5)
            is_relic = (is_shop_relic & (relic_cand.sum(dim=-1) > 0.5)).unsqueeze(-1).float()
            self.assertEqual(is_relic.item(), 0.0, f"Action '{name}' should have is_relic=0.0!")

            scorer.zero_grad()
            out = scorer(x)
            out.backward()
            self.assertTrue(
                scorer.relic_cand_embed.weight.grad is None
                or scorer.relic_cand_embed.weight.grad.norm().item() == 0.0,
                f"Action '{name}' leaked gradient to relic_cand_embed!"
            )
            self.assertTrue(
                scorer.relic_synergy_mlp[0].weight.grad is None
                or scorer.relic_synergy_mlp[0].weight.grad.norm().item() == 0.0,
                f"Action '{name}' leaked gradient to relic_synergy_mlp!"
            )

        # 11. Positive Control: Valid SHOP RELIC
        x_valid_relic = torch.zeros(1, 788)
        x_valid_relic[0, off + 2] = 1.0
        x_valid_relic[0, off + 290] = 1.0
        x_valid_relic[0, off + 5 + 42] = 1.0
        x_valid_relic[0, 14 + 5] = 1.0

        relic_cand = x_valid_relic[:, off + 5 : off + 5 + 178]
        is_shop_relic = (x_valid_relic[:, off + 2] > 0.5) & (x_valid_relic[:, off + 290] > 0.5)
        is_relic = (is_shop_relic & (relic_cand.sum(dim=-1) > 0.5)).unsqueeze(-1).float()
        self.assertEqual(is_relic.item(), 1.0, "Valid SHOP_RELIC must have is_relic=1.0!")

        scorer.zero_grad()
        out_valid = scorer(x_valid_relic)
        out_valid.backward()
        self.assertIsNotNone(scorer.relic_cand_embed.weight.grad)
        self.assertGreater(scorer.relic_cand_embed.weight.grad.norm().item(), 1e-4)
        self.assertIsNotNone(scorer.relic_synergy_mlp[0].weight.grad)
        self.assertGreater(scorer.relic_synergy_mlp[0].weight.grad.norm().item(), 1e-4)
        self.assertIsNotNone(scorer.relic_synergy_mlp[2].weight.grad)
        self.assertGreater(scorer.relic_synergy_mlp[2].weight.grad.norm().item(), 1e-4)


    def test_vocab_collision_physical_isolation(self):
        """Verify complete physical isolation: Card actions never touch relic_cand_embed, and Relic actions never touch cand_embed."""
        scorer = MacroScorer(input_dim=788)
        off = scorer.obs_dim

        # Case A: Card candidate at slot 10
        x_card = torch.zeros(1, 788)
        x_card[0, off + 4] = 1.0
        x_card[0, off + 5 + 10] = 1.0
        x_card[0, 14 + 3] = 1.0

        scorer.zero_grad()
        out_card = scorer(x_card)
        out_card.backward()

        self.assertIsNotNone(scorer.cand_embed.weight.grad)
        self.assertGreater(scorer.cand_embed.weight.grad.norm().item(), 1e-5)
        self.assertTrue(
            scorer.relic_cand_embed.weight.grad is None
            or scorer.relic_cand_embed.weight.grad.norm().item() == 0.0,
            "Card candidate illegally leaked gradients to relic_cand_embed!"
        )

        # Case B: Shop relic candidate at the SAME slot 10
        x_relic = torch.zeros(1, 788)
        x_relic[0, off + 2] = 1.0
        x_relic[0, off + 290] = 1.0
        x_relic[0, off + 5 + 10] = 1.0
        x_relic[0, 14 + 3] = 1.0

        scorer.zero_grad()
        out_relic = scorer(x_relic)
        out_relic.backward()

        self.assertIsNotNone(scorer.relic_cand_embed.weight.grad)
        self.assertGreater(scorer.relic_cand_embed.weight.grad.norm().item(), 1e-5)
        self.assertTrue(
            scorer.cand_embed.weight.grad is None
            or scorer.cand_embed.weight.grad.norm().item() == 0.0,
            "Relic candidate illegally leaked gradients to cand_embed!"
        )

    def test_candidate_relic_gradient_flow_and_bilinear_dynamics(self):
        """Verify gradient flow across relic_cand_embed, deck_embed, and relic_synergy_mlp, and verify deck responsiveness."""
        scorer = MacroScorer(input_dim=788)
        scorer.train()
        off = scorer.obs_dim

        x = torch.zeros(4, 788)
        x[:, off + 2] = 1.0
        x[:, off + 290] = 1.0
        for i in range(4):
            x[i, off + 5 + (i * 15)] = 1.0
            x[i, 14 + (i * 10)] = 2.0

        scorer.zero_grad()
        score = scorer(x).sum()
        score.backward()

        self.assertIsNotNone(scorer.relic_cand_embed.weight.grad)
        self.assertGreater(scorer.relic_cand_embed.weight.grad.norm().item(), 1e-4)

        self.assertIsNotNone(scorer.deck_embed.weight.grad)
        self.assertGreater(scorer.deck_embed.weight.grad.norm().item(), 1e-4)

        self.assertIsNotNone(scorer.relic_synergy_mlp[0].weight.grad)
        self.assertGreater(scorer.relic_synergy_mlp[0].weight.grad.norm().item(), 1e-4)

        self.assertIsNotNone(scorer.relic_synergy_mlp[2].weight.grad)
        self.assertGreater(scorer.relic_synergy_mlp[2].weight.grad.norm().item(), 1e-4)

        # Bilinear responsiveness: changing deck composition changes the isolated candidate relic synergy score
        scorer.eval()
        x_deck_a = torch.zeros(1, 788)
        x_deck_a[0, off + 2] = 1.0
        x_deck_a[0, off + 290] = 1.0
        x_deck_a[0, off + 5 + 5] = 1.0  # Brimstone candidate
        x_deck_a[0, 14 + 1] = 5.0       # Heavy attacks in Deck A

        x_deck_b = x_deck_a.clone()
        x_deck_b[0, 14 + 1] = 0.0
        x_deck_b[0, 14 + 20] = 5.0      # Skills in Deck B

        with torch.no_grad():
            syn_a = scorer(x_deck_a).item() - scorer.net(x_deck_a).item()
            syn_b = scorer(x_deck_b).item() - scorer.net(x_deck_b).item()

        self.assertNotEqual(syn_a, 0.0, "Synergy component was dead (0.0) on Deck A!")
        self.assertNotEqual(syn_b, 0.0, "Synergy component was dead (0.0) on Deck B!")
        self.assertNotEqual(syn_a, syn_b, "Bilinear synergy score failed to respond to deck differences!")


    def test_candidate_relic_zero_disruption_grafting(self):
        """Verify that loading latest_macro.pt preserves exact 0.0 drift on candidate relics at t=0 and enables immediate training."""
        if not self.ckpt_latest.exists():
            self.skipTest(f"Checkpoint not found at {self.ckpt_latest}")

        raw_ckpt = torch.load(str(self.ckpt_latest), map_location="cpu", weights_only=False)
        old_net_sd = raw_ckpt.get("ema", raw_ckpt.get("net"))
        # Strip evolved candidate relic synergy weights to simulate t=0 cold-start grafting from a pre-relic checkpoint
        legacy_sd = {
            k: v for k, v in old_net_sd.items()
            if not k.startswith("relic_cand_embed") and not k.startswith("relic_synergy_mlp")
        }

        grafted_sd = graft_scorer_state_dict(legacy_sd, target_obs_dim=420)
        scorer = MacroScorer(input_dim=788)
        scorer.load_state_dict(grafted_sd)
        scorer.eval()
        off = 420

        # Generate 20 diverse shop relic candidates across various decks
        torch.manual_seed(2026)
        batch = torch.randn(20, 788)
        batch[:, off + 2] = 1.0    # DT_SHOP
        batch[:, off + 290] = 1.0  # SITEM Relic
        batch[:, off + 4] = 0.0    # DT_CARD
        batch[:, off + 289] = 0.0  # SITEM Card
        for i in range(20):
            batch[i, off + 5 : off + 5 + 178] = 0.0
            batch[i, off + 5 + (i * 7) % 178] = 1.0

        with torch.no_grad():
            full_out = scorer(batch)
            base_out = scorer.net(batch)
            diff = (full_out - base_out).abs().max().item()

        self.assertEqual(diff, 0.0, f"Grafted candidate relic synergy introduced {diff} non-zero drift at t=0!")

        # Verify immediate training responsiveness: backward pass produces non-zero gradient for W2
        scorer.train()
        scorer.zero_grad()
        loss = scorer(batch).sum()
        loss.backward()

        self.assertIsNotNone(scorer.relic_synergy_mlp[2].weight.grad)
        self.assertGreater(
            scorer.relic_synergy_mlp[2].weight.grad.norm().item(),
            0.0,
            "Grafted relic_synergy_mlp[2] gradient was dead at step 0!"
        )

        # Verify step 1 full gradient flow: optimizer step makes W2 non-zero, activating W0 & relic_cand_embed
        opt = torch.optim.SGD(scorer.parameters(), lr=0.01)
        opt.step()

        scorer.zero_grad()
        loss1 = scorer(batch).sum()
        loss1.backward()

        self.assertIsNotNone(scorer.relic_cand_embed.weight.grad)
        self.assertGreater(
            scorer.relic_cand_embed.weight.grad.norm().item(),
            0.0,
            "relic_cand_embed gradient remained dead after step 1!"
        )
        self.assertIsNotNone(scorer.relic_synergy_mlp[0].weight.grad)
        self.assertGreater(
            scorer.relic_synergy_mlp[0].weight.grad.norm().item(),
            0.0,
            "relic_synergy_mlp[0] gradient remained dead after step 1!"
        )

    def test_candidate_relic_boundary_indices_and_1d(self):
        """Verify candidate relics at index 0 (Akabeko) and 177 (last relic) evaluate correctly in 1D and 2D."""
        scorer = MacroScorer(input_dim=788)
        scorer.eval()
        off = scorer.obs_dim

        for r_idx in (0, 177):
            x_1d = torch.zeros(788)
            x_1d[off + 2] = 1.0       # DT_SHOP
            x_1d[off + 290] = 1.0     # SITEM Relic
            x_1d[off + 5 + r_idx] = 1.0
            x_1d[14 + 10] = 1.0       # Deck card

            out_1d = scorer(x_1d)
            self.assertEqual(out_1d.shape, torch.Size([1]))

            out_2d = scorer(x_1d.unsqueeze(0)).squeeze(0)
            self.assertEqual(out_1d.item(), out_2d.item())

    def test_shop_relic_name_resolution_across_rust_and_mod(self):
        """Verify all 31 relics in Rust engine shop pool resolve directly to valid 0..177 slots in macro_obs_relics.json."""
        import json
        json_path = ROOT / "mod" / "src" / "main" / "resources" / "macro_obs_relics.json"
        with open(json_path, "r", encoding="utf-8") as f:
            relic_map = json.load(f)

        rust_shop_pool = [
            "Vajra", "Anchor", "BronzeScales", "ThreadAndNeedle", "PaperPhrog",
            "ChampionBelt", "Torii", "TungstenRod", "Sundial", "HappyFlower",
            "PrismaticShard", "Calipers", "UnceasingTop", "MedicalKit",
            "MeatOnTheBone", "Girya", "PeacePipe", "Shovel", "Pocketwatch",
            "ClockworkSouvenir", "OddlySmoothStone", "BagOfMarbles",
            "CentennialPuzzle", "MummifiedHand", "IceCream", "DeadBranch",
            "OrnamentalFan", "Kunai", "Shuriken", "LetterOpener", "StrikeDummy"
        ]

        for r in rust_shop_pool:
            slot = relic_map.get(r)
            self.assertIsNotNone(slot, f"Rust shop relic '{r}' failed to resolve in macro_obs_relics.json!")
            self.assertTrue(0 <= slot < 178, f"Relic '{r}' mapped to invalid slot {slot} (must be in 0..177)!")



if __name__ == "__main__":
    unittest.main()
