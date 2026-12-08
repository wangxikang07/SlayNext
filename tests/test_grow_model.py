"""Zero-drift growth tests (`grow_depth` and `grow_width`) on trained-like checkpoints."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.models.unified_net import UnifiedConfig, UnifiedNet, load_unified_state_dict_compat
from tools.grow_model import _verify_drift, grow_depth, grow_width


def _randomize_all_weights(net: UnifiedNet) -> UnifiedNet:
    torch.manual_seed(99)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if not p.requires_grad:
                continue
            p.normal_(0.0, 0.15)
        # Keep hl_beta / pub_hl_beta non-zero to verify both HL-Gauss heads under width growth
        net.hl_beta.fill_(0.5)
        net.pub_hl_beta.fill_(0.5)
    return net.eval()


def test_grow_depth_zero_drift() -> None:
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128, pub_value_mode="blend", use_factored_macro_critic=True)
    net = _randomize_all_weights(UnifiedNet(cfg))
    deeper = grow_depth(net, 5).eval()
    dl, dv = _verify_drift(net, deeper)
    assert dl < 1e-6, f"grow_depth logits drift {dl}"
    assert dv < 1e-6, f"grow_depth value drift {dv}"


def test_grow_width_zero_drift_both_head_modes() -> None:
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128, pub_value_mode="blend", use_factored_macro_critic=True)
    net = _randomize_all_weights(UnifiedNet(cfg))

    # Mode 1: add heads while keeping head_dim constant (64/2=32 -> 96/3=32)
    w1 = grow_width(net, d_new=96, n_heads_new=3, d_ff_new=256).eval()
    dl1, dv1 = _verify_drift(net, w1)
    assert dl1 < 1e-5, f"grow_width (new heads) logits drift {dl1}"
    assert dv1 < 1e-5, f"grow_width (new heads) value drift {dv1}"

    # Mode 2: keep n_heads=2 while expanding head_dim (64/2=32 -> 96/2=48)
    w2 = grow_width(net, d_new=96, n_heads_new=2, d_ff_new=256).eval()
    dl2, dv2 = _verify_drift(net, w2)
    assert dl2 < 1e-5, f"grow_width (wider heads) logits drift {dl2}"
    assert dv2 < 1e-5, f"grow_width (wider heads) value drift {dv2}"


def test_grow_cli_drops_optimizer_and_updates_cfg(monkeypatch) -> None:
    from tools import grow_model as gm

    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128)
    net = _randomize_all_weights(UnifiedNet(cfg))
    with tempfile.TemporaryDirectory() as tmp:
        in_p = Path(tmp) / "in.pt"
        out_p = Path(tmp) / "out.pt"
        torch.save(
            {
                "model_config": cfg.to_dict(),
                "model_state_dict": net.state_dict(),
                "ema": net.state_dict(),
                "optimizer": {"stale": 1},
            },
            in_p,
        )
        monkeypatch.setattr(
            sys,
            "argv",
            ["grow_model.py", "--in", str(in_p), "--out", str(out_p), "--d-model", "96", "--n-layers", "3"],
        )
        gm.main()
        blob = torch.load(out_p, map_location="cpu", weights_only=False)
        assert "optimizer" not in blob
        assert blob["model_config"]["d_model"] == 96
        assert blob["model_config"]["n_layers"] == 3
        grown = UnifiedNet(UnifiedConfig(**blob["model_config"]))
        grown.load_state_dict(blob["model_state_dict"], strict=True)
        grown.load_state_dict(blob["ema"], strict=True)


def test_compat_load_dec_emb_8_to_12() -> None:
    old_cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, n_decisions=8)
    old_net = _randomize_all_weights(UnifiedNet(old_cfg))
    old_sd = old_net.state_dict()
    new_cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, n_decisions=12)
    new_net = UnifiedNet(new_cfg)
    notes = load_unified_state_dict_compat(new_net, old_sd)
    assert any(n.startswith("pad_dec_emb:8->12") for n in notes), notes
    assert torch.equal(new_net.dec_emb.weight[:8], old_net.dec_emb.weight)
    assert torch.equal(new_net.dec_emb.weight[8:], torch.zeros(4, 64))
