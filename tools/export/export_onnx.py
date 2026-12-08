"""Export a trained battle model to ONNX for use in the Java mod.

Usage:
    python -m tools.export.export_onnx --ckpt checkpoints/cultist_v1/best.pt --out mod/ai_model.onnx
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/cultist_v1/best.pt")
    parser.add_argument("--out", default="mod/ai_model.onnx")
    parser.add_argument("--obs-dim", type=int, default=512)
    parser.add_argument("--n-actions", type=int, default=51)
    parser.add_argument("--hidden", type=int, default=256)
    args = parser.parse_args()

    import torch
    import numpy as np

    ckpt = torch.load(args.ckpt, map_location="cpu")
    if "battle_net" in ckpt:
        from training.fullrun_train import RunNet
        model = RunNet(obs_dim=args.obs_dim)
        model.load_state_dict(ckpt["battle_net"])
        n_actions = model.battle_head.out_features
    elif "net" in ckpt or "model" in ckpt:
        from training.fullrun_train import RunNet
        from training.model import StsNet
        src = ckpt.get("net", ckpt.get("model"))
        # check if it's a 3-layer RunNet trunk or 2-layer StsNet
        if "trunk.4.weight" in src:
            model = RunNet(obs_dim=args.obs_dim)
            sd = model.state_dict()
            for k, v in src.items():
                if k in sd and sd[k].shape == v.shape:
                    sd[k] = v
                elif k.startswith("policy_head."):
                    target = "battle_head." + k.split(".", 1)[1]
                    if target in sd and sd[target].shape == v.shape:
                        sd[target] = v
            model.load_state_dict(sd)
            n_actions = model.battle_head.out_features
        else:
            model = StsNet(args.obs_dim, args.n_actions, args.hidden)
            model.load_state_dict(src)
            n_actions = args.n_actions
    else:
        raise ValueError(f"Unknown checkpoint format in {args.ckpt}, keys: {list(ckpt.keys())}")

    model.eval()

    # export with example input and action mask
    dummy_obs = torch.randn(1, args.obs_dim)
    dummy_mask = torch.ones(1, n_actions)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.onnx.export(
        model,
        (dummy_obs, dummy_mask),
        args.out,
        input_names=["obs", "action_mask"],
        output_names=["policy_logits", "value"],
        dynamic_axes={"obs": {0: "batch"}, "action_mask": {0: "batch"}},
        opset_version=13,
    )
    print(f"exported ONNX ({n_actions} actions) to {args.out}")


if __name__ == "__main__":
    main()
