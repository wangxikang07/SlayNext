"""Unit and regression tests for Macro Card x Context Cross-Synergy in MacroScorer.

Tests:
  1. Forward pass shape & parameter validation (context_embed, context_norm, synergy_mlp 224-dim).
  2. Strict Zero-Drift Weight Grafting Identity from 160-dim & 96-dim checkpoints.
  3. Gate isolation on non-card candidates (MAP, CAMPFIRE, SHOP relics, EVENT).
  4. Gradient flow to context_embed and e_cand * e_ctx interaction.
  5. Dynamic response to floor / hp / deck stats shifts.
"""
from __future__ import annotations

import unittest
from pathlib import Path
import os
import sys
import tempfile
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "slay_next"))

from slay_next.models.macro_scorer import (
    MacroScorer,
    graft_legacy_weights,
    graft_scorer_state_dict,
)


class TestMacroContextSynergy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ckpt_latest = ROOT / "checkpoints" / "coevolution" / "latest_macro.pt"

    def test_context_synergy_initialization_and_forward(self):
        """Verify MacroScorer initializes context_embed, context_norm, and forward pass works."""
        model = MacroScorer(input_dim=788)
        self.assertTrue(hasattr(model, "context_embed"))
        self.assertTrue(hasattr(model, "context_norm"))
        self.assertEqual(model.context_embed.in_features, 12)
        self.assertEqual(model.context_embed.out_features, 32)
        self.assertEqual(model.synergy_mlp[0].in_features, 32 * 7)  # 224

        # 2D batch
        x = torch.randn(8, 788)
        out = model(x)
        self.assertEqual(out.shape, (8, 1))

        # 1D single observation
        x_1d = torch.randn(788)
        out_1d = model(x_1d)
        self.assertEqual(out_1d.shape, (1,))

    def test_zero_drift_grafting_from_160dim(self):
        """Verify that grafting an existing 160-dim synergy checkpoint results in EXACT 0.0 drift."""
        embed_dim = 32
        # Construct a synthetic 160-dim synergy state dict
        legacy_sd = {
            "net.0.weight": torch.randn(128, 788),
            "net.0.bias": torch.randn(128),
            "net.2.weight": torch.randn(128, 128),
            "net.2.bias": torch.randn(128),
            "net.4.weight": torch.randn(1, 128),
            "net.4.bias": torch.randn(1),
            "deck_embed.weight": torch.randn(embed_dim, 220),
            "cand_embed.weight": torch.randn(embed_dim, 256),
            "relic_embed.weight": torch.randn(embed_dim, 178),
            "relic_norm.weight": torch.ones(embed_dim),
            "relic_norm.bias": torch.zeros(embed_dim),
            "synergy_mlp.0.weight": torch.randn(embed_dim, embed_dim * 5),  # 160-dim
            "synergy_mlp.0.bias": torch.randn(embed_dim),
            "synergy_mlp.2.weight": torch.randn(1, embed_dim),
            "synergy_mlp.2.bias": torch.randn(1),
            "relic_cand_embed.weight": torch.randn(embed_dim, 178),
            "relic_synergy_mlp.0.weight": torch.randn(embed_dim, embed_dim * 3),
            "relic_synergy_mlp.0.bias": torch.randn(embed_dim),
            "relic_synergy_mlp.2.weight": torch.randn(1, embed_dim),
            "relic_synergy_mlp.2.bias": torch.randn(1),
            "boss_head.0.weight": torch.randn(32, 128),
            "boss_head.0.bias": torch.randn(32),
            "boss_head.2.weight": torch.randn(1, 32),
            "boss_head.2.bias": torch.randn(1),
        }

        # Build manual baseline model matching 160-dim synergy
        class Baseline160Scorer(nn.Module):
            def __init__(self, sd):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(788, 128), nn.ReLU(),
                    nn.Linear(128, 128), nn.ReLU(),
                    nn.Linear(128, 1),
                )
                self.deck_embed = nn.Linear(220, 32, bias=False)
                self.cand_embed = nn.Linear(256, 32, bias=False)
                self.relic_embed = nn.Linear(178, 32, bias=False)
                self.relic_norm = nn.LayerNorm(32)
                self.synergy_mlp = nn.Sequential(
                    nn.Linear(160, 32), nn.ReLU(), nn.Linear(32, 1),
                )
                self.relic_cand_embed = nn.Linear(178, 32, bias=False)
                self.relic_synergy_mlp = nn.Sequential(
                    nn.Linear(96, 32), nn.ReLU(), nn.Linear(32, 1),
                )
                self.load_state_dict({k: v for k, v in sd.items() if not k.startswith("boss_head")})

            def forward(self, x):
                base_score = self.net(x)
                off = 420
                cand = x[:, off + 5 : off + 261]
                is_card_reward = x[:, off + 4] > 0.5
                is_shop_card = (x[:, off + 2] > 0.5) & (x[:, off + 289] > 0.5)
                is_card = ((is_card_reward | is_shop_card) & (cand.sum(dim=-1) > 0.5)).unsqueeze(-1).float()
                deck = x[:, 14:234]
                relic = x[:, 234:412]
                e_deck = self.deck_embed(deck)
                e_cand = self.cand_embed(cand)
                has_relic = (relic.sum(dim=-1, keepdim=True) > 0.5).float()
                e_relic = self.relic_norm(self.relic_embed(relic)) * has_relic
                inter = torch.cat([e_cand, e_deck, e_cand * e_deck, e_relic, e_cand * e_relic], dim=-1)
                syn_score = self.synergy_mlp(inter) * is_card

                relic_cand = x[:, off + 5 : off + 5 + 178]
                is_shop_relic = (x[:, off + 2] > 0.5) & (x[:, off + 290] > 0.5)
                is_relic = (is_shop_relic & (relic_cand.sum(dim=-1) > 0.5)).unsqueeze(-1).float()
                e_relic_cand = self.relic_cand_embed(relic_cand)
                inter_relic = torch.cat([e_relic_cand, e_deck, e_relic_cand * e_deck], dim=-1)
                syn_relic_score = self.relic_synergy_mlp(inter_relic) * is_relic
                return base_score + syn_score + syn_relic_score

        base_model = Baseline160Scorer(legacy_sd)
        base_model.eval()

        # Load into new MacroScorer with context synergy via graft_scorer_state_dict
        new_model = MacroScorer(input_dim=788)
        grafted_sd = graft_scorer_state_dict(legacy_sd)
        new_model.load_state_dict(grafted_sd)
        new_model.eval()

        # Verify on 50 diverse test samples
        torch.manual_seed(12345)
        batch = torch.randn(50, 788)
        # 25 card rewards
        batch[:25, 420 + 4] = 1.0
        for i in range(25):
            batch[i, 420 + 5 + (i * 7 % 256)] = 1.0
        # 15 shop relics
        batch[25:40, 420 + 2] = 1.0
        batch[25:40, 420 + 290] = 1.0
        for i in range(25, 40):
            batch[i, 420 + 5 + (i % 178)] = 1.0

        with torch.no_grad():
            expected = base_model(batch)
            actual = new_model(batch)
            max_diff = torch.max(torch.abs(expected - actual)).item()

        self.assertLess(max_diff, 1e-6, f"Grafting drift {max_diff} exceeded 1e-6 threshold")

    def test_gating_isolation(self):
        """Verify non-card actions (MAP, CAMPFIRE, EVENT) are strictly isolated from synergy."""
        model = MacroScorer(input_dim=788)
        batch = torch.randn(20, 788)
        # Clear card reward and shop card flags
        batch[:, 420 + 4] = 0.0
        batch[:, 420 + 2] = 0.0
        batch[:, 420 + 289] = 0.0

        with torch.no_grad():
            base_score = model.net(batch)
            total_score = model(batch)
            diff = torch.max(torch.abs(base_score - total_score)).item()

        self.assertLess(diff, 1e-6, "Non-card actions should have exactly zero synergy score")

    def test_gradient_flow_to_context_and_synergy_weights(self):
        """Verify gradients flow to synergy context weights at t=0 and to context_embed when active."""
        model = MacroScorer(input_dim=788)
        batch = torch.randn(10, 788)
        # Mark all as card reward with a card chosen
        batch[:, 420 + 4] = 1.0
        for i in range(10):
            batch[i, 420 + 5 + (i * 11 % 256)] = 1.0

        # At t=0: synergy_mlp[0].weight[:, 160:224] receives non-zero gradient to start learning
        out = model(batch)
        loss = out.sum()
        loss.backward()

        self.assertIsNotNone(model.synergy_mlp[0].weight.grad)
        # Check context columns [160:224] in synergy_mlp[0]
        context_w_grad = model.synergy_mlp[0].weight.grad[:, 32 * 5 :]
        self.assertGreater(context_w_grad.norm().item(), 0.0, "synergy_mlp context columns should receive gradient at t=0")

        # When synergy weights are active (mid-training state), gradients flow back to context_embed & context_norm
        model.zero_grad()
        nn.init.normal_(model.synergy_mlp[0].weight, std=0.05)
        out2 = model(batch)
        out2.sum().backward()

        self.assertIsNotNone(model.context_embed.weight.grad)
        self.assertGreater(model.context_embed.weight.grad.norm().item(), 1e-4, "context_embed should receive gradient")
        self.assertIsNotNone(model.context_norm.weight.grad)
        self.assertGreater(model.context_norm.weight.grad.norm().item(), 1e-4, "context_norm should receive gradient")

    def test_zero_drift_grafting_from_96dim(self):
        """Verify grafting from card-card only 96-dim synergy checkpoint results in zero drift."""
        embed_dim = 32
        legacy_96_sd = {
            "net.0.weight": torch.randn(128, 788) * 0.05,
            "net.0.bias": torch.zeros(128),
            "net.2.weight": torch.randn(128, 128) * 0.05,
            "net.2.bias": torch.zeros(128),
            "net.4.weight": torch.randn(1, 128) * 0.05,
            "net.4.bias": torch.zeros(1),
            "deck_embed.weight": torch.randn(embed_dim, 220) * 0.05,
            "cand_embed.weight": torch.randn(embed_dim, 256) * 0.05,
            "synergy_mlp.0.weight": torch.randn(embed_dim, embed_dim * 3) * 0.05,
            "synergy_mlp.0.bias": torch.zeros(embed_dim),
            "synergy_mlp.2.weight": torch.randn(1, embed_dim) * 0.05,
            "synergy_mlp.2.bias": torch.zeros(1),
        }

        class Baseline96Scorer(nn.Module):
            def __init__(self, sd):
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
                self.load_state_dict(sd)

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

        base96 = Baseline96Scorer(legacy_96_sd)
        base96.eval()

        new_model = MacroScorer(input_dim=788)
        new_model.load_state_dict(legacy_96_sd)
        new_model.eval()

        batch = torch.rand(50, 788)
        batch[:25, 420 + 4] = 1.0
        batch[25:, 420 + 4] = 0.0
        batch[:, 420 + 2] = 0.0
        for i in range(25):
            batch[i, 420 + 5 + (i * 7 % 256)] = 1.0

        with torch.no_grad():
            y_old = base96(batch)
            y_new = new_model(batch)
            diff = (y_old - y_new).abs().max().item()

        self.assertLess(diff, 1e-6, f"96-dim grafting drift {diff} exceeded 1e-6 threshold")

    def test_zero_drift_grafting_from_780dim(self):
        """Verify grafting from legacy 780-dim checkpoint to 788-dim with context synergy preserves outputs."""
        embed_dim = 32
        legacy_780_sd = {
            "net.0.weight": torch.randn(128, 780) * 0.05,
            "net.0.bias": torch.zeros(128),
            "net.2.weight": torch.randn(128, 128) * 0.05,
            "net.2.bias": torch.zeros(128),
            "net.4.weight": torch.randn(1, 128) * 0.05,
            "net.4.bias": torch.zeros(1),
            "deck_embed.weight": torch.randn(embed_dim, 220) * 0.05,
            "cand_embed.weight": torch.randn(embed_dim, 256) * 0.05,
            "relic_embed.weight": torch.randn(embed_dim, 178) * 0.05,
            "relic_norm.weight": torch.ones(embed_dim),
            "relic_norm.bias": torch.zeros(embed_dim),
            "synergy_mlp.0.weight": torch.randn(embed_dim, embed_dim * 5) * 0.05,
            "synergy_mlp.0.bias": torch.zeros(embed_dim),
            "synergy_mlp.2.weight": torch.randn(1, embed_dim) * 0.05,
            "synergy_mlp.2.bias": torch.zeros(1),
        }

        class Baseline780Scorer(nn.Module):
            def __init__(self, sd):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(780, 128), nn.ReLU(),
                    nn.Linear(128, 128), nn.ReLU(),
                    nn.Linear(128, 1),
                )
                self.deck_embed = nn.Linear(220, 32, bias=False)
                self.cand_embed = nn.Linear(256, 32, bias=False)
                self.relic_embed = nn.Linear(178, 32, bias=False)
                self.relic_norm = nn.LayerNorm(32)
                self.synergy_mlp = nn.Sequential(
                    nn.Linear(160, 32), nn.ReLU(), nn.Linear(32, 1),
                )
                self.load_state_dict(sd)

            def forward(self, x):
                base_score = self.net(x)
                off = 412
                cand = x[:, off + 5 : off + 261]
                is_card_reward = x[:, off + 4] > 0.5
                is_shop_card = (x[:, off + 2] > 0.5) & (x[:, off + 289] > 0.5)
                is_card = ((is_card_reward | is_shop_card) & (cand.sum(dim=-1) > 0.5)).unsqueeze(-1).float()
                deck = x[:, 14:234]
                relic = x[:, 234:412]
                e_deck = self.deck_embed(deck)
                e_cand = self.cand_embed(cand)
                has_relic = (relic.sum(dim=-1, keepdim=True) > 0.5).float()
                e_relic = self.relic_norm(self.relic_embed(relic)) * has_relic
                inter = torch.cat([e_cand, e_deck, e_cand * e_deck, e_relic, e_cand * e_relic], dim=-1)
                syn_score = self.synergy_mlp(inter) * is_card
                return base_score + syn_score

        base780 = Baseline780Scorer(legacy_780_sd)
        base780.eval()

        new_model_788 = MacroScorer(input_dim=788)
        new_model_788.load_state_dict(legacy_780_sd)
        new_model_788.eval()

        batch_780 = torch.rand(40, 780)
        batch_788 = torch.zeros(40, 788)
        batch_788[:, 0:412] = batch_780[:, 0:412]
        batch_788[:, 412:420] = torch.rand(40, 8)  # new deck stats
        batch_788[:, 420:788] = batch_780[:, 412:780]

        with torch.no_grad():
            y_780 = base780(batch_780)
            y_788 = new_model_788(batch_788)
            diff_780 = (y_780 - y_788).abs().max().item()

        self.assertLess(diff_780, 1e-6, f"780->788 grafting drift {diff_780} exceeded 1e-6")

    def test_extreme_boundary_numerical_stability(self):
        """Verify model handles all-zeros, extreme values, empty deck, 0 HP without NaN or Inf."""
        model = MacroScorer(input_dim=788)
        model.eval()

        # All zeros
        zeros = torch.zeros(5, 788)
        zeros[:2, 420 + 4] = 1.0  # card reward
        zeros[:2, 420 + 5] = 1.0  # strike
        with torch.no_grad():
            out_zeros = model(zeros)
        self.assertFalse(torch.isnan(out_zeros).any(), "NaN found on zero input")
        self.assertFalse(torch.isinf(out_zeros).any(), "Inf found on zero input")

        # Large values
        large = torch.ones(5, 788) * 100.0
        with torch.no_grad():
            out_large = model(large)
        self.assertFalse(torch.isnan(out_large).any(), "NaN found on large input")
        self.assertFalse(torch.isinf(out_large).any(), "Inf found on large input")

        # Backward pass gradient stability under zero input
        model.train()
        model.zero_grad()
        loss = model(zeros).sum()
        loss.backward()
        for name, param in model.named_parameters():
            if param.grad is not None:
                self.assertFalse(torch.isnan(param.grad).any(), f"NaN grad in {name}")
                self.assertFalse(torch.isinf(param.grad).any(), f"Inf grad in {name}")

    def test_dynamic_context_shift_response(self):
        """Verify that when context synergy weights are active, context shifts (floor/hp) adjust card values."""
        model = MacroScorer(input_dim=788)
        nn.init.normal_(model.context_embed.weight, std=0.1)
        nn.init.normal_(model.synergy_mlp[0].weight, std=0.1)
        nn.init.normal_(model.synergy_mlp[2].weight, std=0.1)
        model.eval()

        # Card reward state at floor 1 vs floor 50
        sample_f1 = torch.zeros(1, 788)
        sample_f1[0, 0] = 0.8  # hp
        sample_f1[0, 3] = 1.0 / 60.0  # floor 1
        sample_f1[0, 420 + 4] = 1.0  # card reward
        sample_f1[0, 420 + 5 + 10] = 1.0  # candidate card

        sample_f50 = sample_f1.clone()
        sample_f50[0, 3] = 50.0 / 60.0  # floor 50

        with torch.no_grad():
            s1 = model(sample_f1).item()
            s50 = model(sample_f50).item()

        self.assertGreater(abs(s1 - s50), 1e-3, "Model should dynamically adjust score when context changes")

    def test_onnx_export_and_ort_parity(self):
        """Verify ONNX export (opset 11) runs in ONNX Runtime with shape [batch, 1] and max error < 1e-5."""
        try:
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnxruntime not installed")

        model = MacroScorer(input_dim=788)
        model.eval()

        with tempfile.TemporaryDirectory() as tmpdir:
            onnx_path = os.path.join(tmpdir, "test_macro_scorer.onnx")
            dummy = torch.randn(1, 788)
            torch.onnx.export(
                model, dummy, onnx_path,
                input_names=["input"], output_names=["score"],
                dynamic_axes={"input": {0: "batch_size"}, "score": {0: "batch_size"}},
                opset_version=11,
            )

            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            for bsz in [1, 4, 16]:
                x_np = np.random.randn(bsz, 788).astype(np.float32)
                with torch.no_grad():
                    py_out = model(torch.from_numpy(x_np)).numpy()
                ort_out = sess.run(None, {"input": x_np})[0]

                self.assertEqual(ort_out.shape, (bsz, 1))
                max_err = float(np.max(np.abs(py_out - ort_out)))
                self.assertLess(max_err, 1e-5, f"ORT max error {max_err} exceeded 1e-5")


if __name__ == "__main__":
    unittest.main()
