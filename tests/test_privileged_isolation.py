"""Strict isolation & contract tests for Epoch 8 UnifiedNet and ONNX export."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.export.export_onnx import UNIFIED_INPUT_NAMES, export_unified_onnx
from slay_next.models.unified_net import UnifiedConfig, UnifiedNet, UnifiedOnnxWrapper


def _make_sample_batch(cfg: UnifiedConfig, batch_size: int = 4) -> dict[str, torch.Tensor]:
    torch.manual_seed(42)
    ti = torch.zeros(batch_size, cfg.n_core, 4, dtype=torch.int64)
    ti[:, 0, 0] = 1
    ti[:, 1, 0] = 2
    ti[:, 2:6, 0] = 3
    ti[:, 2:6, 1] = torch.randint(1, 120, (batch_size, 4))
    cr = torch.zeros(batch_size, cfg.n_cands, 4, dtype=torch.int64) - 1
    cr[:, :, 0] = torch.arange(cfg.n_cands).unsqueeze(0)
    cr[:, :4, 1] = 2
    cr[:, :4, 3] = torch.randint(1, 120, (batch_size, 4))
    cm = torch.zeros(batch_size, cfg.n_cands, dtype=torch.float32)
    cm[:, :4] = 1.0
    cm[:, 75] = 1.0
    return {
        "tok_ints": ti,
        "tok_feats": torch.randn(batch_size, cfg.n_core, cfg.tok_feat_dim),
        "pool_ids": torch.randint(0, 120, (batch_size, cfg.n_pools, cfg.pool_cap)),
        "pool_feats": torch.randn(batch_size, cfg.n_pools, cfg.pool_cap, cfg.pool_feat_dim),
        "pool_counts": torch.randint(1, 20, (batch_size, cfg.n_pools)).float(),
        "cand_refs": cr,
        "cand_feats": torch.randn(batch_size, cfg.n_cands, cfg.cand_feat_dim),
        "cand_mask": cm,
        "mode": torch.tensor([1, 0, 1, 1][:batch_size], dtype=torch.int64),
        "decision_type": torch.tensor([0, 0, 3, 6][:batch_size], dtype=torch.int64),
        "pw_ints": torch.zeros(batch_size, cfg.pw_cap, 2, dtype=torch.int64),
        "pw_feats": torch.zeros(batch_size, cfg.pw_cap, cfg.pw_feat_dim),
        "mv_ints": torch.zeros(batch_size, cfg.mv_cap, 2, dtype=torch.int64),
        "mv_feats": torch.zeros(batch_size, cfg.mv_cap, cfg.mv_feat_dim),
        "priv_feats": torch.randn(batch_size, cfg.priv_dim),
    }


def test_privileged_isolation_policy_and_onnx() -> None:
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128)
    net = UnifiedNet(cfg).eval()
    # Perturb priv_proj non-zero to verify policy immunity AND critic sensitivity
    with torch.no_grad():
        for p in net.priv_proj.parameters():
            p.normal_(0.0, 0.5)

    b1 = _make_sample_batch(cfg, 4)
    b2 = {k: v.clone() for k, v in b1.items()}
    b2["priv_feats"] = torch.randn_like(b1["priv_feats"]) * 10.0 + 3.0

    with torch.inference_mode():
        out1 = net(b1, use_priv=True)
        out2 = net(b2, use_priv=True)
        out_pub = net(b1, use_priv=False)

    # Policy logits must be strictly bit-identical under arbitrary priv_feats changes
    assert torch.equal(out1["logits"], out2["logits"]), "Policy logits must NOT depend on priv_feats"
    assert torch.equal(out1["logits"], out_pub["logits"]), "Policy logits must NOT depend on use_priv flag"

    # Critic value SHOULD respond to non-zero priv_feats when use_priv=True,
    # while v_pub (and use_priv=False) remains strictly immune AND bit-identical.
    assert (out1["value"] - out2["value"]).abs().max().item() > 1e-3, "Privileged critic should use priv_feats"
    with torch.inference_mode():
        out_pub2 = net(b2, use_priv=False)
    assert torch.equal(out_pub["value"], out_pub2["value"])
    assert torch.equal(out1["v_pub"], out_pub["value"])
    assert torch.equal(out2["v_pub"], out_pub["value"])

    # Loss.backward from logits AND v_pub must produce ZERO gradient on priv_proj weights
    net.train()
    net.zero_grad(set_to_none=True)
    out_grad = net(b1, use_priv=True)
    loss_pi_pub = out_grad["logits"].sum() + out_grad["v_pub"].sum()
    loss_pi_pub.backward()
    for name, p in net.named_parameters():
        if name.startswith(("priv_proj.", "value_mlp_", "value_hl_", "value_aux.")):
            assert p.grad is None or p.grad.abs().max().item() == 0.0, f"Leak into {name}"

    # ONNX export must accept ZERO priv inputs and match wrapper numerics
    net.eval()
    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = os.path.join(tmp, "unified_test.onnx")
        diffs = export_unified_onnx(net, onnx_path, opset=17)
        assert diffs["max_diff_logits"] < 1e-4, diffs
        assert diffs["max_diff_value"] < 1e-4, diffs

        import onnxruntime as ort

        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        in_names = [i.name for i in sess.get_inputs()]
        assert tuple(in_names) == UNIFIED_INPUT_NAMES
        assert not any("priv" in n.lower() for n in in_names)

        wrapper = UnifiedOnnxWrapper(net).eval()
        md = torch.stack([b1["mode"], b1["decision_type"]], dim=-1)
        w_l, w_v = wrapper(
            b1["tok_ints"],
            b1["tok_feats"],
            b1["pool_ids"],
            b1["pool_feats"],
            b1["pool_counts"],
            b1["cand_refs"],
            b1["cand_feats"],
            b1["cand_mask"],
            md,
            b1["pw_ints"],
            b1["pw_feats"],
            b1["mv_ints"],
            b1["mv_feats"],
        )
        assert torch.allclose(w_l, out_pub["logits"], atol=1e-5)
        assert torch.allclose(w_v.squeeze(-1), out_pub["value"], atol=1e-5)
