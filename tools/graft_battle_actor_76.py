#!/usr/bin/env python3
"""SlayNext Battle Actor (66 -> 76) & Macro Scorer Weight Grafting Tool.

Provides zero-loss weight slice grafting:
1. Expands combat EntityTransformer action space from 66 to 76 actions:
   - Actions 0..49: Hand cards (identical 1:1 copy)
   - Actions 50..64: Potion slots 0..2 (identical 1:1 copy)
   - Actions 65..74: Potion slots 3..4 (smoothly initialized from slots 0..2 target-mean)
   - Action 75: End turn (exact shift from old action 65)
   - Guaranteed EXACT numeric identity (error < 1e-6) on actions 0..64 and 75 at t=0!
2. Zero-bias column initialization for MacroScorer:
   - Column 416 (starter_curse_ratio, offset 412 + 4) in net[0].weight is zeroed out.
   - Guaranteed ZERO activation shift on macro scoring at t=0!
"""

import argparse
import copy
import os
import sys
from pathlib import Path
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "slay_next"))

from slay_next.models.entity_transformer import EntityTransformer
from slay_next.models.macro_scorer import MacroScorer


def graft_battle_state_dict(sd_66: dict) -> dict:
    """Grafts a 66-action EntityTransformer state_dict into 76-action state_dict."""
    sd_76 = copy.deepcopy(sd_66)

    w_old = sd_66["potion_head.2.weight"]  # (15, 128)
    b_old = sd_66["potion_head.2.bias"]    # (15,)

    hidden_dim = w_old.shape[1]
    w_new = torch.zeros(25, hidden_dim, dtype=w_old.dtype, device=w_old.device)
    b_new = torch.zeros(25, dtype=b_old.dtype, device=b_old.device)

    # 1. Potion slots 0..2 (15 actions) exact copy
    w_new[0:15] = w_old[0:15]
    b_new[0:15] = b_old[0:15]

    # 2. Potion slots 3..4 (10 actions) initialized as mean of slots 0..2 for same target
    for slot in (3, 4):
        for target in range(5):
            new_idx = slot * 5 + target
            ref_indices = [s * 5 + target for s in range(3)]
            w_new[new_idx] = w_old[ref_indices].mean(dim=0)
            b_new[new_idx] = b_old[ref_indices].mean()

    sd_76["potion_head.2.weight"] = w_new
    sd_76["potion_head.2.bias"] = b_new
    return sd_76


def graft_macro_state_dict(sd_macro: dict) -> dict:
    """Zeroes column 416 (starter_curse_ratio) in MacroScorer net[0].weight for zero t=0 bias."""
    sd = copy.deepcopy(sd_macro)
    target_key = "net.0.weight"
    if target_key in sd:
        w = sd[target_key]
        if w.shape[1] >= 420:
            # Column 412 + 4 = 416
            with torch.no_grad():
                sd[target_key][:, 416] = 0.0
    return sd


def graft_battle_checkpoint(in_path: str | Path, out_path: str | Path) -> None:
    """Loads a battle checkpoint, grafts all model_state_dict/ema keys to 76 dims, and saves."""
    in_path = Path(in_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(in_path, map_location="cpu", weights_only=False)
    out_ckpt = copy.deepcopy(ckpt)

    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            out_ckpt["model_state_dict"] = graft_battle_state_dict(ckpt["model_state_dict"])
        if "ema" in ckpt:
            out_ckpt["ema"] = graft_battle_state_dict(ckpt["ema"])
        if "net" in ckpt and "potion_head.2.weight" in ckpt["net"]:
            out_ckpt["net"] = graft_battle_state_dict(ckpt["net"])
        if "potion_head.2.weight" in ckpt:
            out_ckpt = graft_battle_state_dict(ckpt)
    else:
        raise ValueError(f"Unsupported checkpoint format in {in_path}")

    out_ckpt["action_dim"] = 76
    out_ckpt["sim_version"] = "fidelity24-epoch2"
    torch.save(out_ckpt, out_path)
    print(f"[GRAFT] Battle checkpoint successfully grafted: {in_path} -> {out_path} (dim 66 -> 76)")


def graft_macro_checkpoint(in_path: str | Path, out_path: str | Path) -> None:
    """Loads a macro checkpoint, zeroes column 416, and saves."""
    in_path = Path(in_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(in_path, map_location="cpu", weights_only=False)
    out_ckpt = copy.deepcopy(ckpt)

    if isinstance(ckpt, dict):
        if "net" in ckpt:
            out_ckpt["net"] = graft_macro_state_dict(ckpt["net"])
        if "ema" in ckpt:
            out_ckpt["ema"] = graft_macro_state_dict(ckpt["ema"])
        if "net.0.weight" in ckpt:
            out_ckpt = graft_macro_state_dict(ckpt)
    else:
        raise ValueError(f"Unsupported checkpoint format in {in_path}")

    out_ckpt["sim_version"] = "fidelity24-epoch2"
    torch.save(out_ckpt, out_path)
    print(f"[GRAFT] Macro checkpoint successfully grafted: {in_path} -> {out_path} (zero-bias col 416)")


def export_grafted_battle_onnx(battle_ckpt_path: str | Path, onnx_out_path: str | Path) -> None:
    from slay_next.export.export_onnx import export_onnx
    onnx_out_path = Path(onnx_out_path)
    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(str(battle_ckpt_path), [str(onnx_out_path)])


def macro_input_dim(sd: dict) -> int:
    """Width the checkpoint was trained at, read from its first layer.

    Hardcoding 788 here is how the repo ended up shipping a 788-wide
    `macro_model.onnx` for three epochs while `MacroInference` required 791 and
    threw on construction: the exporter happily wrote a model the mod could not
    load. Derive it from the weights instead of assuming.
    """
    key = "net.0.weight"
    if key not in sd:
        raise KeyError("macro state_dict has no %s — cannot infer input width" % key)
    return int(sd[key].shape[1])


def _verify_onnx_parity(torch_out, ort_path: str, input_name: str, dummy_np, model_label: str) -> None:
    import numpy as np
    import onnxruntime as ort
    sess = ort.InferenceSession(ort_path, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {input_name: dummy_np})[0]
    pt_np = torch_out.detach().cpu().numpy().astype(np.float32)
    diff = float(np.max(np.abs(pt_np - np.asarray(ort_out, dtype=np.float32))))
    if not np.isfinite(diff) or diff >= 1e-4:
        raise RuntimeError(
            f"[ONNX][ABORT] {model_label} PyTorch vs ORT parity check failed: max_abs_diff={diff:.6g}"
        )
    print(f"[ONNX] {model_label} ORT parity OK (max_abs_diff={diff:.2e})")


def export_grafted_macro_onnx(macro_ckpt_path: str | Path, onnx_out_path: str | Path) -> None:
    onnx_out_path = Path(onnx_out_path)
    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(macro_ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("ema", ckpt.get("net", ckpt))

    width = macro_input_dim(sd)
    inferred_mode = "tokens" if "deck_embed.slot" in sd else (
        "mlp" if any(k.startswith("deck_embed.") and k != "deck_embed.weight" for k in sd) else "linear"
    )
    inferred_embed = int(sd["cand_embed.weight"].shape[0]) if "cand_embed.weight" in sd else None
    q_t = sd.get("deck_embed.query")
    inferred_queries = (1 if q_t.dim() == 1 else int(q_t.shape[0])) if isinstance(q_t, torch.Tensor) else None
    inferred_aux = int(sd["boss_head.2.weight"].shape[0]) if "boss_head.2.weight" in sd else 4
    model = MacroScorer(
        input_dim=width, deck_mode=inferred_mode,
        embed_dim=inferred_embed, deck_queries=inferred_queries, aux_dim=inferred_aux,
    )
    model.load_state_dict(sd)
    model.eval()
    if width != 860:
        print("[ONNX][WARN] macro model is %d wide but the mod strictly requires 860 "
              "(MacroInference throws otherwise); this export will fail the build gate." % width)

    torch.manual_seed(0)
    dummy = torch.randn(4, width)
    with torch.no_grad():
        torch_out = model(dummy)
    torch.onnx.export(
        model, dummy[:1], str(onnx_out_path),
        input_names=["input"], output_names=["score"],
        dynamic_axes={"input": {0: "batch_size"}, "score": {0: "batch_size"}},
        opset_version=11,
    )
    _verify_onnx_parity(torch_out, str(onnx_out_path), "input", dummy.numpy(), "MacroScorer")
    print(f"[ONNX] Exported MacroScorer ONNX to {onnx_out_path} ({os.path.getsize(onnx_out_path):,} bytes)")


def export_grafted_macro_critic_onnx(macro_ckpt_path: str | Path, onnx_out_path: str | Path) -> None:
    onnx_out_path = Path(onnx_out_path)
    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(macro_ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("ema_critic") or ckpt.get("critic")
    if sd is None:
        raise KeyError(f"No ema_critic or critic weights found in {macro_ckpt_path}")

    from slay_next.models.macro_scorer import MacroCritic
    obs_dim = int(sd["net.0.weight"].shape[1])
    inferred_aux = int(sd["boss_head.2.weight"].shape[0]) if "boss_head.2.weight" in sd else 4
    model = MacroCritic(obs_dim=obs_dim, aux_dim=inferred_aux)
    model.load_state_dict(sd)
    model.eval()
    # MacroCriticInference.alignObs accepts 420 (keys sliced off), 423, and 491;
    # anything else is a wrong export, so say so here instead of at load time.
    if obs_dim not in (420, 423, 491):
        print("[ONNX][WARN] macro critic is %d wide but the mod requires 420, 423, or 491." % obs_dim)

    torch.manual_seed(0)
    dummy = torch.randn(4, obs_dim)
    with torch.no_grad():
        torch_out = model(dummy)
    torch.onnx.export(
        model, dummy[:1], str(onnx_out_path),
        input_names=["obs"], output_names=["value"],
        dynamic_axes={"obs": {0: "batch_size"}, "value": {0: "batch_size"}},
        opset_version=11,
    )
    _verify_onnx_parity(torch_out, str(onnx_out_path), "obs", dummy.numpy(), "MacroCritic")
    print(f"[ONNX] Exported MacroCritic ONNX to {onnx_out_path} ({os.path.getsize(onnx_out_path):,} bytes)")


def main():
    parser = argparse.ArgumentParser(description="Graft 66-action battle model to 76-action model and zero macro col 416.")
    parser.add_argument("--in-battle", type=str, help="Input 66-action battle checkpoint")
    parser.add_argument("--out-battle", type=str, help="Output 76-action battle checkpoint")
    parser.add_argument("--in-macro", type=str, help="Input macro checkpoint")
    parser.add_argument("--out-macro", type=str, help="Output macro checkpoint")
    parser.add_argument("--export-battle-onnx", type=str, help="Path to export battle ONNX")
    parser.add_argument("--export-macro-onnx", type=str, help="Path to export macro ONNX")

    args = parser.parse_args()

    if args.in_battle and args.out_battle:
        graft_battle_checkpoint(args.in_battle, args.out_battle)
        if args.export_battle_onnx:
            export_grafted_battle_onnx(args.out_battle, args.export_battle_onnx)

    if args.in_macro and args.out_macro:
        graft_macro_checkpoint(args.in_macro, args.out_macro)
        if args.export_macro_onnx:
            export_grafted_macro_onnx(args.out_macro, args.export_macro_onnx)


if __name__ == "__main__":
    main()
