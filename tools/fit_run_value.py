#!/usr/bin/env python3
"""Fit V_fight(s) = E[remaining floors / 55] on real run outcomes.

This is the learned replacement for the hand-tuned battle leaf value in
`rust_engine/src/mcts.rs` (`0.8 + 2.2*hp_retained`, `-2.0 + ...`, 25-turn cap).
Rows come from `tools/collect_run_value_data.py`.

The admission question is NOT "is the label predictable" -- `final_floor` is
mostly explained by the floor number itself, so any model gets a high R^2 by
learning "act 1 states are followed by many floors".  The question that decides
whether this value can teach anything is:

    within-decision signal

i.e. does V MOVE when the battle state changes, by more than the noise it adds?
A model that predicts only "expected floors given the act" is useless as a
search leaf no matter how well calibrated it is, because every candidate action
in a decision shares the act.  So this tool reports, on held-out RUNS:

  * overall CV R^2 vs a floor-only baseline (`mean label per floor`),
  * CV R^2 of the residual after removing that baseline,
  * within-fight SD of V (the movement that a search can actually use),
  * the implied marginal value of 1 HP, in floors,
  * sign checks that are not negotiable (more HP must not lower V).

Grouped cross-validation is by RUN, never by row: rows inside a run share one
label, so a row-wise split leaks the answer into the validation fold.

Usage
  .venv\\Scripts\\python.exe tools/fit_run_value.py --rows data/run_value_rows_keys.npz
  .venv\\Scripts\\python.exe tools/fit_run_value.py --rows data/run_value_rows_keys.npz \\
      --save data/run_value_model.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import torch
import torch.nn as nn

from slay_next.training.search_value import CTX_DIM, FLOOR_MAX, RunValueNet

OBS_DIM = 460


def build_ctx(floor: np.ndarray, is_hard: np.ndarray) -> np.ndarray:
    floor = floor.astype(np.float32)
    act = np.where(floor <= 16, 1.0, np.where(floor <= 33, 2.0, np.where(floor <= 51, 3.0, 4.0)))
    is_boss = np.isin(floor.astype(int), [16, 33, 50, 55]).astype(np.float32)
    hard = is_hard.astype(np.float32)
    return np.stack([floor / FLOOR_MAX, act / 4.0, is_boss, hard], axis=1).astype(np.float32)


def load_rows(paths: list[str]) -> dict:
    parts = []
    for p in paths:
        with np.load(p) as z:
            parts.append({k: z[k] for k in z.files})
    if not parts:
        raise SystemExit("no rows")
    out = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    return out


def floor_baseline(floor: np.ndarray, y: np.ndarray, train_idx: np.ndarray, eval_idx: np.ndarray):
    """Predict the mean label per floor bucket (fit on train only)."""
    table: dict[int, float] = {}
    global_mean = float(y[train_idx].mean())
    for fl in np.unique(floor[train_idx]):
        sel = train_idx[floor[train_idx] == fl]
        if sel.size >= 3:
            table[int(fl)] = float(y[sel].mean())
    pred = np.full(eval_idx.size, global_mean, dtype=np.float32)
    for i, idx in enumerate(eval_idx):
        pred[i] = table.get(int(floor[idx]), global_mean)
    return pred, table


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / max(1e-9, ss_tot)


def ridge_fit(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    n, d = X.shape
    A = X.T @ X + lam * np.eye(d, dtype=X.dtype)
    b = X.T @ y
    return np.linalg.solve(A, b)


def compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = [float(s) for s, y in zip(scores, labels) if y > 0.5]
    neg = [float(s) for s, y in zip(scores, labels) if y <= 0.5]
    if not pos or not neg:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_sum_pos = sum(r for r, y in zip(ranks, labels) if y > 0.5)
    n_p, n_n = len(pos), len(neg)
    return (rank_sum_pos - n_p * (n_p + 1) / 2.0) / (n_p * n_n)


def mlp_fit(Xtr, ctr, ytr, Xva=None, cva=None, yva=None, ytr_heart=None, yva_heart=None,
            epochs: int = 40, lr: float = 1e-3, wd: float = 1e-4, hidden: int = 128, seed: int = 0,
            device: str | torch.device | None = None):
    """Train a RunValueNet. When a validation set is given, keep the best epoch.

    With `Xva=None` there is NO early stopping (the final deployment model is
    trained on every row for the same fixed budget; selecting a "best epoch" on
    training data would just pick the most overfit one).
    """
    torch.manual_seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    dual_head = ytr_heart is not None
    net = RunValueNet(obs_dim=Xtr.shape[1], ctx_dim=ctr.shape[1], hidden=hidden, dual_head=dual_head).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)

    try:
        Xtr_t = torch.from_numpy(Xtr).to(device)
        ctr_t = torch.from_numpy(ctr).to(device)
        ytr_t = torch.from_numpy(ytr).to(device)
        ytr_h_t = torch.from_numpy(ytr_heart).float().to(device) if dual_head else None
        floor_tr = ctr[:, 0] * 55.0
        heart_mask_tr = torch.from_numpy(floor_tr >= 50.0).to(device)
        pos_weight = torch.tensor([3.0], device=device)
        Xva_t = torch.from_numpy(Xva).to(device) if Xva is not None else None
        cva_t = torch.from_numpy(cva).to(device) if cva is not None else None
        yva_t = torch.from_numpy(yva).to(device) if yva is not None else None
    except RuntimeError:
        device = torch.device("cpu")
        net = net.to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        Xtr_t = torch.from_numpy(Xtr).to(device)
        ctr_t = torch.from_numpy(ctr).to(device)
        ytr_t = torch.from_numpy(ytr).to(device)
        ytr_h_t = torch.from_numpy(ytr_heart).float().to(device) if dual_head else None
        floor_tr = ctr[:, 0] * 55.0
        heart_mask_tr = torch.from_numpy(floor_tr >= 50.0).to(device)
        pos_weight = torch.tensor([3.0], device=device)
        Xva_t = torch.from_numpy(Xva).to(device) if Xva is not None else None
        cva_t = torch.from_numpy(cva).to(device) if cva is not None else None
        yva_t = torch.from_numpy(yva).to(device) if yva is not None else None

    bs = 512
    best = (1e18, None)
    n = Xtr.shape[0]
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        net.train()
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            feat = net.body(torch.cat([Xtr_t[idx], ctr_t[idx]], dim=-1))
            loss = nn.functional.mse_loss(net.floor_head(feat).squeeze(-1), ytr_t[idx])
            if dual_head:
                hm = heart_mask_tr[idx]
                if hm.any():
                    loss_h = nn.functional.binary_cross_entropy_with_logits(
                        net.heart_head(feat[hm]).squeeze(-1),
                        ytr_h_t[idx][hm],
                        pos_weight=pos_weight,
                    )
                    loss = loss + 0.5 * loss_h
            opt.zero_grad()
            loss.backward()
            opt.step()
        if Xva_t is not None and yva_t is not None:
            net.eval()
            with torch.no_grad():
                va_feat = net.body(torch.cat([Xva_t, cva_t], dim=-1))
                va_loss = float(nn.functional.mse_loss(net.floor_head(va_feat).squeeze(-1), yva_t))
            if va_loss < best[0]:
                best = (va_loss, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    if best[1] is not None:
        net.load_state_dict(best[1])
    net = net.to("cpu")
    net.eval()
    return net


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit the run-outcome search leaf value")
    ap.add_argument("--rows", nargs="+", default=[os.path.join(ROOT, "data/run_value_rows_keys.npz")])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--max-runs", type=int, default=0, help="subsample runs (debug)")
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    blob = load_rows(args.rows)
    obs = blob["obs"].astype(np.float32)
    floor = blob["floor"].astype(np.int32)
    is_hard = blob["is_hard"].astype(np.float32)
    run_id = blob["run_id"].astype(np.int64)
    final_floor = blob["final_floor"].astype(np.float32)
    is_final = blob["is_final"].astype(np.float32)
    y_heart = blob["heart"].astype(np.float32) if "heart" in blob else (final_floor >= 56).astype(np.float32)

    if args.max_runs:
        keep = np.isin(run_id, np.unique(run_id)[: args.max_runs])
        obs, floor, is_hard, run_id = obs[keep], floor[keep], is_hard[keep], run_id[keep]
        final_floor, is_final, y_heart = final_floor[keep], is_final[keep], y_heart[keep]

    y = (final_floor - floor.astype(np.float32)) / FLOOR_MAX
    ctx = build_ctx(floor, is_hard)
    runs = np.unique(run_id)
    n_rows = len(y)
    print(f"[RUN-VALUE-FIT] rows {n_rows} | runs {len(runs)} | "
          f"label mean {y.mean():.4f} sd {y.std():.4f} | resolved rows {100.0 * is_final.mean():.1f}%")
    if len(runs) < args.folds * 4:
        raise SystemExit("[RUN-VALUE-FIT] too few runs to cross-validate")

    rng = np.random.default_rng(20261020)
    shuffled = runs.copy()
    rng.shuffle(shuffled)
    fold_of_run = {int(r): i % args.folds for i, r in enumerate(shuffled)}

    # --- Ridge on the raw observation: fast, and its coefficient read-out is a
    # sanity check on whether the model learned "HP is worth something".
    # NOTE: many observation dims are structurally constant (unused potion slots,
    # absent monster tokens). Standardising a near-constant column by its ~0 std
    # explodes the design matrix -- the first version of this tool reported
    # R2 = -109/-163 that way, i.e. a numerical artefact dressed up as a modelling
    # result. DROP such columns instead of flooring their scale (a feature whose
    # sd is under 1% of a unit carries no information anyway).
    X_ridge = np.concatenate([obs, ctx], axis=1)
    sd_all = X_ridge.std(axis=0)
    keep_cols = sd_all >= 0.01
    Xk = X_ridge[:, keep_cols]
    mu = Xk.mean(axis=0, keepdims=True)
    sd = Xk.std(axis=0, keepdims=True)
    sd[sd < 1e-6] = 1.0
    Xr = (Xk - mu) / sd
    hp_dim = 0 if keep_cols[0] else None  # obs[0] = current_hp / max_hp
    print(f"[RUN-VALUE-FIT] ridge design matrix: kept {int(keep_cols.sum())}/{keep_cols.size} "
          f"columns (sd >= 0.01)")

    ridge_pred = np.zeros(n_rows, dtype=np.float32)
    base_pred = np.zeros(n_rows, dtype=np.float32)
    mlp_pred = np.zeros(n_rows, dtype=np.float32)
    mlp_pred_heart = np.zeros(n_rows, dtype=np.float32)
    for f in range(args.folds):
        va_mask = np.array([fold_of_run[int(r)] == f for r in run_id])
        tr_idx = np.where(~va_mask)[0]
        va_idx = np.where(va_mask)[0]
        bp, _tab = floor_baseline(floor, y, tr_idx, va_idx)
        base_pred[va_idx] = bp
        # Center y for the fold: X is centered, so without an intercept the fit
        # is forced through the origin and the prediction mean would be 0 while
        # the label mean is ~0.3 -- that artefact alone produced the R2 = -109
        # this tool used to report.
        y_mean = float(y[tr_idx].mean())
        w = ridge_fit(Xr[tr_idx], y[tr_idx] - y_mean, lam=50.0)
        ridge_pred[va_idx] = Xr[va_idx] @ w + y_mean
        net = mlp_fit(obs[tr_idx], ctx[tr_idx], y[tr_idx], obs[va_idx], ctx[va_idx], y[va_idx],
                      ytr_heart=y_heart[tr_idx], yva_heart=y_heart[va_idx],
                      epochs=args.epochs, lr=args.lr, wd=args.wd, hidden=args.hidden, seed=1000 + f)
        with torch.no_grad():
            o_va = torch.from_numpy(obs[va_idx])
            c_va = torch.from_numpy(ctx[va_idx])
            mlp_pred[va_idx] = net(o_va, c_va).numpy()
            mlp_pred_heart[va_idx] = net(o_va, c_va, return_heart=True).numpy()
        va_50 = (floor[va_idx] >= 50) & (y_heart[va_idx] >= 0)
        va_55 = (floor[va_idx] == 55) & (y_heart[va_idx] >= 0)
        auc_50 = compute_auc(mlp_pred_heart[va_idx][va_50], y_heart[va_idx][va_50]) if va_50.any() else float("nan")
        auc_55 = compute_auc(mlp_pred_heart[va_idx][va_55], y_heart[va_idx][va_55]) if va_55.any() else float("nan")
        hp_txt = ""
        if hp_dim is not None:
            hp_txt = f" | ridge dV/d(hp_ratio) {w[hp_dim] / sd[0, 0]:+.4f}"
        print(f"  fold {f}: n_train {tr_idx.size} n_val {va_idx.size} | "
              f"ridge R2 {r2(y[va_idx], ridge_pred[va_idx]):.3f} | "
              f"mlp R2 {r2(y[va_idx], mlp_pred[va_idx]):.3f} | "
              f"floor-baseline R2 {r2(y[va_idx], bp):.3f} | "
              f"heart AUC(fl>=50) {auc_50:.4f} | heart AUC(fl==55) {auc_55:.4f}{hp_txt}")

    print("\n[RUN-VALUE-FIT] out-of-fold scores (grouped by run):")
    print(f"  floor-only baseline R2      {r2(y, base_pred):.3f}")
    print(f"  ridge(obs+ctx)      R2      {r2(y, ridge_pred):.3f}")
    print(f"  mlp(obs+ctx)        R2      {r2(y, mlp_pred):.3f}")
    # residual vs the floor baseline: this is the part that can discriminate
    # between two actions inside one decision.
    resid = y - base_pred
    for name, pred in (("ridge", ridge_pred), ("mlp", mlp_pred)):
        r_pred = pred - base_pred
        denom = float((resid ** 2).sum())
        num = float(((resid - r_pred) ** 2).sum())
        print(f"  {name:5s} R2 on the floor-baseline RESIDUAL  {1.0 - num / max(1e-9, denom):+.3f}")

    m50 = (floor >= 50) & (y_heart >= 0)
    m55 = (floor == 55) & (y_heart >= 0)
    oof_auc_50 = compute_auc(mlp_pred_heart[m50], y_heart[m50])
    oof_auc_55 = compute_auc(mlp_pred_heart[m55], y_heart[m55])
    print(f"\n[RUN-VALUE-FIT] out-of-fold Heart Win AUC (grouped by run):")
    print(f"  floor >= 50 (n={int(m50.sum())}, wins={int(y_heart[m50].sum())}) AUC = {oof_auc_50:.4f}")
    print(f"  floor == 55 (n={int(m55.sum())}, wins={int(y_heart[m55].sum())}) AUC = {oof_auc_55:.4f}")

    # --- Within-fight movement: the only thing a search leaf can use.
    order = np.argsort(run_id * 10000 + floor, kind="stable")
    grp_key = run_id * 10000 + floor
    spans_mlp, spans_obs_hp = [], []
    start = 0
    k = grp_key[order]
    for i in range(1, len(order) + 1):
        if i == len(order) or k[i] != k[start]:
            sel = order[start:i]
            if sel.size >= 3:
                spans_mlp.append(float(mlp_pred[sel].max() - mlp_pred[sel].min()))
                spans_obs_hp.append(float(obs[sel, 0].max() - obs[sel, 0].min()))
            start = i
    within_sd = float(np.mean([s / 2.0 for s in spans_mlp])) if spans_mlp else float("nan")
    print(f"\n[RUN-VALUE-FIT] within-fight movement (n_fights {len(spans_mlp)}):")
    print(f"  mean V span across a fight      {np.mean(spans_mlp) if spans_mlp else float('nan'):.4f} floors/55 "
          f"(= {55.0 * np.mean(spans_mlp) if spans_mlp else float('nan'):.2f} floors)")
    print(f"  residual SD (unexplained)       {float(np.std(y - mlp_pred)):.4f}")
    print(f"  label SD                        {float(np.std(y)):.4f}")

    # --- Sign checks that are not negotiable.
    corr_hp = float(np.corrcoef(obs[:, 0], mlp_pred)[0, 1])
    print(f"\n[RUN-VALUE-FIT] sanity: corr(hp_ratio, V) = {corr_hp:+.3f} "
          f"(must be > 0: more HP cannot be worse)")
    for act, lo, hi in ((1, 1, 16), (2, 17, 33), (3, 34, 50), (4, 51, 56)):
        m = (floor >= lo) & (floor <= hi)
        if m.sum() > 50:
            print(f"  Act {act}: n={int(m.sum()):6d} | V mean {mlp_pred[m].mean():.4f} "
                  f"| label mean {y[m].mean():.4f}")

    if args.save:
        # Fit the final model on ALL rows for deployment (the CV number above is
        # the honest estimate of its quality).
        print(f"\n[RUN-VALUE-FIT] fitting final dual-head model on all {n_rows} rows...")
        net = mlp_fit(obs, ctx, y, ytr_heart=y_heart, epochs=args.epochs, lr=args.lr, wd=args.wd,
                      hidden=args.hidden, seed=7)
        payload = {
            "state_dict": net.state_dict(),
            "obs_dim": int(obs.shape[1]),
            "ctx_dim": int(ctx.shape[1]),
            "hidden": int(args.hidden),
            "dual_head": True,
            "meta": {
                "n_runs": int(len(runs)),
                "n_rows": int(n_rows),
                "cv_r2": float(r2(y, mlp_pred)),
                "floor_baseline_r2": float(r2(y, base_pred)),
                "within_fight_span": float(np.mean(spans_mlp)) if spans_mlp else float("nan"),
                "within_decision_std": within_sd,
                "corr_hp_ratio": corr_hp,
                "label_mean": float(y.mean()),
                "oof_heart_auc_50": float(oof_auc_50),
                "oof_heart_auc_55": float(oof_auc_55),
                "rows_file": ",".join(os.path.basename(p) for p in args.rows),
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.save)) or ".", exist_ok=True)
        torch.save(payload, args.save)
        print(f"[RUN-VALUE-FIT] wrote {args.save}")


if __name__ == "__main__":
    main()
