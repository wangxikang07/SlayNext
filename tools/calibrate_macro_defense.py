"""Calibrates MacroScorer checkpoint to eliminate unearned defense card valuation collapse.

Optimizes MacroScorer on gauge regularization constraints:
1. compute_card_draft_gauge_loss: ensures foundational Ironclad defense cards
   (Shrug It Off, Feel No Pain, True Grit, Power Through, Barricade, Impervious,
    Flame Barrier, Disarm, Ghostly Armor) do not collapse below SKIP in defense-deficient decks.
2. compute_campfire_gauge_loss: preserves neutral baseline balance between Rest and Smith.
3. Anchor regularization: minimizes L2 distance from original checkpoint to preserve existing skills.
"""
import sys
import torch
import torch.nn as nn
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "slay_next"))

from slay_next.models.macro_scorer import MacroScorer
from slay_next.training.train_coevolution import (
    compute_card_draft_gauge_loss,
    compute_campfire_gauge_loss,
    card_idx, _blank, OFF_DTYPE, DT_CARD, OFF_CARD, OFF_PASS
)


def calibrate():
    ckpt_path = ROOT / "checkpoints" / "coevolution" / "best_macro.pt"
    if not ckpt_path.exists():
        print(f"Error: {ckpt_path} not found")
        sys.exit(1)

    print(f"Loading checkpoint: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["ema"] if "ema" in ck else ck["net"]

    net = MacroScorer(obs_dim=420, desc_dim=368)
    net.load_state_dict(sd)

    # Cache original parameters for L2 anchoring
    orig_params = {k: v.clone().detach() for k, v in net.named_parameters()}

    # Check baseline status
    o = [0.0] * 420
    o[0] = 50 / 200.0; o[1] = 80 / 200.0; o[3] = 20 / 60.0
    d_skip = _blank()
    d_skip[OFF_DTYPE + DT_CARD] = 1.0
    d_skip[OFF_PASS] = 1.0
    with torch.no_grad():
        skip_score = net.score(torch.tensor(o, dtype=torch.float32), [d_skip]).item()

    print(f"Initial Baseline at Floor 20: SKIP = {skip_score:.4f}")
    check_cards = ["ShrugItOff", "FeelNoPain", "TrueGrit", "PowerThrough", "Barricade", "Impervious"]
    for c in check_cards:
        d = _blank()
        d[OFF_DTYPE + DT_CARD] = 1.0
        d[OFF_CARD + card_idx(c)] = 1.0
        with torch.no_grad():
            s = net.score(torch.tensor(o, dtype=torch.float32), [d]).item()
        print(f"  {c:<15}: {s:.4f} (diff vs SKIP: {s - skip_score:+.4f})")

    # Optimizer
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)

    print("\nRunning vectorized gauge calibration...")
    for step in range(1, 151):
        opt.zero_grad()
        card_loss = compute_card_draft_gauge_loss(net, weight=1.0)
        camp_loss = compute_campfire_gauge_loss(net, weight=0.1)

        # L2 anchor to preserve original policy
        anchor_loss = 0.005 * sum(torch.sum((p - orig_params[n]) ** 2) for n, p in net.named_parameters())

        total_loss = card_loss + camp_loss + anchor_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        if step % 25 == 0 or step == 1 or card_loss.item() < 1e-4:
            print(f"Step {step:3d} | Total Loss: {total_loss.item():.4f} | Card Gauge: {card_loss.item():.4f} | Camp: {camp_loss.item():.4f}")
            if card_loss.item() < 1e-4:
                break

    # Re-evaluate
    print("\nPost-calibration verification at Floor 20:")
    with torch.no_grad():
        new_skip = net.score(torch.tensor(o, dtype=torch.float32), [d_skip]).item()
    print(f"Calibrated SKIP = {new_skip:.4f}")
    for c in check_cards:
        d = _blank()
        d[OFF_DTYPE + DT_CARD] = 1.0
        d[OFF_CARD + card_idx(c)] = 1.0
        with torch.no_grad():
            s = net.score(torch.tensor(o, dtype=torch.float32), [d]).item()
        print(f"  {c:<15}: {s:.4f} (diff vs SKIP: {s - new_skip:+.4f})")

    # Update checkpoint
    ck["net"] = net.state_dict()
    if "ema" in ck:
        ck["ema"] = net.state_dict()
    torch.save(ck, ckpt_path)
    print(f"\nSaved calibrated checkpoint -> {ckpt_path}")

    # Export ONNX
    onnx_dest = ROOT / "mod" / "src" / "main" / "resources" / "macro_model.onnx"
    dummy_input = torch.zeros((1, 788), dtype=torch.float32)
    torch.onnx.export(
        net,
        dummy_input,
        str(onnx_dest),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=14,
    )
    print(f"Exported calibrated ONNX -> {onnx_dest}")


if __name__ == "__main__":
    calibrate()
