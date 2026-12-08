#!/usr/bin/env python3
"""Is the MACRO CRITIC informative enough for PPO to learn from?

PPO's advantage is `return_to_go - V(s)`; if V carries no information, every
advantage for a given act is dominated by noise and the policy update is close to
a random walk (which is exactly what a long plateau looks like). Nothing in the
training log reports this, so it had never been measured.

This tool runs training-shaped rollouts (teacher disabled for speed, same reward
opts as the run under test), then reports, per Act:

  * R^2 of V(s) against the realized discounted return-to-go (the critic's own
    regression target), computed BOTH pooled and as the mean of per-game R^2
    (pooled R^2 is inflated by between-game variance: a critic that only predicts
    "this run is going well" scores high pooled and ~0 within a run, which is
    useless for choosing actions);
  * the correlation between V(s) and the run's final floor (between-game signal);
  * the within-game R^2 of the trivial mean baseline, i.e. how much of the target
    is even predictable by "the run's average level".

Usage
  .venv\\Scripts\\python.exe tools/critic_r2.py --games 12 --workers 8 \\
      --macro-path checkpoints/coevolution/best_macro.pt
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import torch

from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game

GAMMA = 0.995


def _load(path: str, battle: bool = False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if battle:
        return ck["ema"] if "ema" in ck else ck["model_state_dict"], ck
    ck = graft_legacy_weights(ck, target_obs_dim=423, target_aux_dim=4)
    return ck["ema"] if "ema" in ck else ck["net"], ck


def run_one(task):
    seed, macro_sd, battle_sd, critic_sd = task
    m = MacroScorer().eval()
    m.load_state_dict(macro_sd)
    b = EntityTransformer().eval()
    b.load_state_dict(battle_sd)
    c = MacroCritic().eval()
    c.load_state_dict(critic_sd)
    opts = {"hp_mode": "delta", "hp_coef": 0.08, "heart_potential": 0.0,
            "key_potential": 0.0, "deck_potential": None}
    g = play_coevolve_game(
        seed=seed, macro_net=m, battle_net=b, macro_critic=None, train=True,
        mcts_sims=10, eval_mode="pure", teacher_prob=0.0, teacher_prob_act3=0.0,
        reward_opts=opts,
    )
    terms = g.get("reward_terms")
    traj = g.get("macro_traj") or []
    if not terms or not traj:
        return None
    rewards = [f + h + w for f, h, w in
               zip(terms["floor"], terms["hp"], terms["win"])]
    n = min(len(rewards), len(traj))
    rewards = rewards[:n]
    rets = [0.0] * n
    run = 0.0
    for i in reversed(range(n)):
        run = rewards[i] + GAMMA * run
        rets[i] = run
    obs = torch.tensor(np.asarray([traj[i][0] for i in range(n)], dtype=np.float32))
    with torch.no_grad():
        v = c(obs)
        v = v[0] if isinstance(v, tuple) else v
        v = v.reshape(-1).numpy()
    acts = [1 if traj[i][7] <= 16 else (2 if traj[i][7] <= 33 else (3 if traj[i][7] <= 51 else 4))
            for i in range(n)]
    return {"seed": int(seed), "floor": int(g["floor"]), "rets": rets, "v": v.tolist(),
            "acts": acts}


def r2(target: np.ndarray, pred: np.ndarray) -> float:
    ss_res = float(((target - pred) ** 2).sum())
    ss_tot = float(((target - target.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description="Macro-critic informativeness (R^2) per Act")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--seed-base", type=int, default=20269501)
    args = ap.parse_args()

    msd, mc = _load(args.macro_path)
    bsd, _ = _load(args.battle_path, battle=True)
    if "critic" not in mc:
        print("[CRITIC] checkpoint has no 'critic' state_dict")
        return
    csd = mc["critic"]
    tasks = [(args.seed_base + i * 7, msd, bsd, csd) for i in range(args.games)]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_one, tasks):
            if r:
                rows.append(r)
    if not rows:
        print("[CRITIC] no usable rollouts")
        return

    print(f"[CRITIC] {len(rows)} rollouts, {sum(len(r['rets']) for r in rows)} decisions")
    for act in (1, 2, 3, 4):
        T, V, per_game = [], [], []
        for r in rows:
            idx = [i for i, a in enumerate(r["acts"]) if a == act]
            if len(idx) < 3:
                continue
            t = np.array([r["rets"][i] for i in idx])
            v = np.array([r["v"][i] for i in idx])
            T.extend(t.tolist())
            V.extend(v.tolist())
            per_game.append(r2(t, v))
        if not T:
            continue
        T = np.array(T)
        V = np.array(V)
        pooled = r2(T, V)
        mean_within = statistics.mean([x for x in per_game if np.isfinite(x)]) if per_game else float("nan")
        corr = float(np.corrcoef(T, V)[0, 1]) if T.std() > 1e-9 and V.std() > 1e-9 else float("nan")
        print(f"  Act {act}: n={len(T):5d} | pooled R2 {pooled:+.3f} | "
              f"mean within-game R2 {mean_within:+.3f} | corr(V, return) {corr:+.3f}")
    # between-game signal: does V(s_0..) separate good runs from bad ones?
    floors = np.array([r["floor"] for r in rows], dtype=float)
    first_v = np.array([r["v"][0] for r in rows], dtype=float)
    mean_v = np.array([statistics.mean(r["v"]) for r in rows], dtype=float)
    if floors.std() > 1e-9:
        print(f"  between-game: corr(V(s0), final floor) {np.corrcoef(first_v, floors)[0, 1]:+.3f} | "
              f"corr(mean V, final floor) {np.corrcoef(mean_v, floors)[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
