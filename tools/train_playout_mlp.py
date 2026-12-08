"""Train the 48 -> 32 -> 1 factorized neural playout MLP from high-compute PUCT MCTS.

Usage:
    .venv\\Scripts\\python.exe tools\\train_playout_mlp.py --fights 480 --sims 180 --epochs 60 --write-rust
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import guard

guard()
import sts_rust_engine as E  # noqa: E402


class PlayoutMLP(nn.Module):
    def __init__(self, feat_dim: int = 48, hidden_dim: int = 32):
        super().__init__()
        self.fc1 = nn.Linear(feat_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x))).squeeze(-1)

    def export_flat(self) -> list[float]:
        w1 = self.fc1.weight.detach().cpu().numpy().astype(np.float32).reshape(-1)
        b1 = self.fc1.bias.detach().cpu().numpy().astype(np.float32).reshape(-1)
        w2 = self.fc2.weight.detach().cpu().numpy().astype(np.float32).reshape(-1)
        b2 = self.fc2.bias.detach().cpu().numpy().astype(np.float32).reshape(-1)
        return np.concatenate([w1, b1, w2, b2]).tolist()


def _pack_groups(data: dict):
    feat_dim = int(data["feat_dim"])
    feats = np.asarray(data["cand_feats_flat"], dtype=np.float32).reshape(-1, feat_dim)
    tdists = np.asarray(data["target_dists_flat"], dtype=np.float32)
    lens = list(map(int, data["group_lens"]))
    chosen = list(map(int, data["chosen_indices"]))
    weights = list(map(float, data["weights"]))

    groups = []
    off = 0
    for g_len, ch, w in zip(lens, chosen, weights):
        gf = feats[off : off + g_len]
        gt = tdists[off : off + g_len]
        off += g_len
        if g_len >= 2 and np.isfinite(gf).all() and np.isfinite(gt).all():
            s = float(gt.sum())
            gt_norm = (gt / s) if s > 1e-6 else np.eye(g_len, dtype=np.float32)[ch]
            groups.append((gf, gt_norm, ch, w))
    return groups, feat_dim, int(data["hidden_dim"])


def evaluate_groups(model: PlayoutMLP, groups: list, device: torch.device) -> tuple[float, float]:
    model.eval()
    correct = 0
    total_w = 0.0
    ce_sum = 0.0
    with torch.no_grad():
        for gf, gt, ch, w in groups:
            x = torch.from_numpy(gf).to(device)
            logits = model(x)
            pred = int(torch.argmax(logits).item())
            if pred == ch:
                correct += 1
            log_p = F.log_softmax(logits, dim=0)
            target_t = torch.from_numpy(gt).to(device)
            ce = float(-(target_t * log_p).sum().item())
            ce_sum += ce * w
            total_w += w
    acc = correct / max(1, len(groups))
    return acc, ce_sum / max(1e-6, total_w)


def train_playout_mlp(args: argparse.Namespace) -> list[float]:
    t0 = time.perf_counter()
    print(f"[PLAYOUT-TRAIN] Collecting {args.fights} MCTS fights @ {args.sims} sims/ply (seed={args.seed})...", flush=True)
    data = E.collect_playout_expert_data(
        n_fights=args.fights,
        sims_per_ply=args.sims,
        seed=args.seed,
        only_wins=args.only_wins,
    )
    dt = time.perf_counter() - t0
    print(
        f"[PLAYOUT-TRAIN] Collected {len(data['group_lens'])} plies from "
        f"{data['wins']}/{data['total_fights']} won fights in {dt:.1f}s",
        flush=True,
    )
    groups, feat_dim, hidden_dim = _pack_groups(data)
    if len(groups) < 20:
        raise RuntimeError(f"Too few training plies collected: {len(groups)}")

    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(len(groups))
    split = int(len(groups) * 0.85)
    train_groups = [groups[i] for i in idx[:split]]
    val_groups = [groups[i] for i in idx[split:]]

    # Batch padded tensors for super fast vectorized GPU/CPU CE optimization
    max_c = max(g[0].shape[0] for g in groups)
    n_tr = len(train_groups)
    X_tr = np.zeros((n_tr, max_c, feat_dim), dtype=np.float32)
    T_tr = np.zeros((n_tr, max_c), dtype=np.float32)
    M_tr = np.zeros((n_tr, max_c), dtype=np.float32)
    C_tr = np.zeros(n_tr, dtype=np.int64)
    W_tr = np.zeros(n_tr, dtype=np.float32)
    for i, (gf, gt, ch, w) in enumerate(train_groups):
        k = gf.shape[0]
        X_tr[i, :k] = gf
        T_tr[i, :k] = gt
        M_tr[i, :k] = 1.0
        C_tr[i] = ch
        W_tr[i] = w

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    model = PlayoutMLP(feat_dim=feat_dim, hidden_dim=hidden_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    X_t = torch.from_numpy(X_tr).to(device)
    T_t = torch.from_numpy(T_tr).to(device)
    M_t = torch.from_numpy(M_tr).to(device)
    C_t = torch.from_numpy(C_tr).to(device)
    W_t = torch.from_numpy(W_tr).to(device)

    bs = min(256, n_tr)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, bs):
            b = perm[s : s + bs]
            xb = X_t[b]
            tb = T_t[b]
            mb = M_t[b]
            cb = C_t[b]
            wb = W_t[b]

            logits = model(xb.reshape(-1, feat_dim)).reshape(xb.shape[0], max_c)
            logits = logits.masked_fill(mb < 0.5, -1e9)
            log_p = F.log_softmax(logits, dim=-1)
            kl_soft = -(tb * log_p * mb).sum(dim=-1)
            ce_hard = F.nll_loss(log_p, cb, reduction="none")
            loss = ((0.35 * kl_soft + 0.65 * ce_hard) * wb).sum() / wb.sum().clamp_min(1e-6)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep == 1 or ep % 15 == 0 or ep == args.epochs:
            val_acc, val_ce = evaluate_groups(model, val_groups, device)
            tr_acc, _ = evaluate_groups(model, train_groups[:min(400, len(train_groups))], device)
            print(f"[PLAYOUT-TRAIN] ep {ep:3d}/{args.epochs} | tr_acc={tr_acc:.3f} | val_acc={val_acc:.3f} | val_ce={val_ce:.4f}", flush=True)

    return model.export_flat()


def write_rust_weights(weights: list[float], out_path: Path) -> None:
    expected = int(E.get_playout_weights_count()) if hasattr(E, "get_playout_weights_count") else 4225
    assert len(weights) == expected, f"Expected {expected} weights, got {len(weights)}"
    lines = [
        "//! Learned weights for the 64 -> 64 -> 1 factorized ReLU playout MLP.",
        "//!",
        "//! Generated by `tools/train_playout_mlp.py` via CE distillation from",
        "//! high-compute multi-step PUCT MCTS combat trajectories.",
        "",
        f"pub const DEFAULT_PLAYOUT_WEIGHTS: [f32; {len(weights)}] = [",
    ]
    for i in range(0, len(weights), 8):
        chunk = ", ".join(f"{v:.7f}" for v in weights[i : i + 8])
        lines.append(f"    {chunk},")
    lines.append("];")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fights", type=int, default=450)
    ap.add_argument("--sims", type=int, default=180)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--only-wins", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--write-rust", action="store_true")
    ap.add_argument("--out-json", type=str, default=str(ROOT / "data" / "playout_weights.json"))
    args = ap.parse_args()

    weights = train_playout_mlp(args)
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(weights), encoding="utf-8")
    print(f"[PLAYOUT-TRAIN] Wrote {len(weights)} MLP weights to {out_json}")

    if args.write_rust:
        rust_path = ROOT / "slay_next" / "rust_engine" / "src" / "playout_weights_default.rs"
        write_rust_weights(weights, rust_path)
        print(f"[PLAYOUT-TRAIN] Updated compile-time weights in {rust_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
