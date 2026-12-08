#!/usr/bin/env python3
"""Collect (battle state -> run outcome) rows to FIT the search leaf value.

Why
----
`docs/plans/2026-10-20-teacher-value-plan.md` §3: the battle search's leaf value
should be regressed on REAL run outcomes instead of the hand-tuned constants in
`rust_engine/src/mcts.rs` (`0.8 + 2.2*hp_retained`, `-2.0 + ... `, 25-turn cap).

The quantity we can actually measure from a run is where the run ENDED, so the
label of a battle state is

    y = (final_floor - floor_at_decision) / 55       # expected remaining floors

which is exactly the objective the project is graded on (层数), needs no hand
written value at all, and prices HP / potions / deck quality through what they
actually produced in real runs.

Rows come from `play_coevolve_game(train=True, teacher_prob=0.0)`: the policy
samples its OWN actions (no teacher, no search), which is the state distribution
the teacher is queried on under DAgger.  Whatever the student does badly is
exactly what the value has to judge.

Both decision states AND the post-battle ("resolved") state are recorded: the
search scores resolved leaves with the same function as horizon leaves, so the
value must be defined there too.

Usage
  .venv\\Scripts\\python.exe tools/collect_run_value_data.py --games 1200 --workers 12 \\
      --out data/run_value_rows.npz
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import statistics
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import torch

import slay_next.training.train_coevolution as tc
from slay_next.models.macro_scorer import MacroScorer, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer

OBS_DIM = 460
# Decisions kept per fight.  A fight has 5-40 decisions and they are highly
# correlated; keeping all of them would multiply the disk and the rows without
# adding independent information (the LABEL is per run, not per decision).
MAX_ROWS_PER_FIGHT = 8


def _load_nets(macro_path: str, battle_path: str):
    ck = torch.load(macro_path, map_location="cpu", weights_only=False)
    ck = graft_legacy_weights(ck, target_obs_dim=423, target_aux_dim=4)
    macro_sd = ck["ema"] if "ema" in ck else ck["net"]
    bck = torch.load(battle_path, map_location="cpu", weights_only=False)
    battle_sd = bck["ema"] if "ema" in bck else bck["model_state_dict"]
    return macro_sd, battle_sd


def _subsample(rows: list[dict]) -> list[dict]:
    n = len(rows)
    if n <= MAX_ROWS_PER_FIGHT:
        return list(rows)
    idx = sorted({0, n - 1} | {
        int(round(i * (n - 1) / (MAX_ROWS_PER_FIGHT - 1))) for i in range(MAX_ROWS_PER_FIGHT)
    })
    return [rows[i] for i in idx]


def run_one(task):
    seed, macro_sd, battle_sd, grant_keys = task
    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4).eval()
    macro_net.load_state_dict(macro_sd)
    battle_net = EntityTransformer(action_dim=76).eval()
    battle_net.load_state_dict(battle_sd)

    tc._DUMP_FINAL_OBS = True
    g = tc.play_coevolve_game(
        int(seed), macro_net, battle_net, train=True, teacher_prob=0.0,
        mcts_sims=10, eval_mode="pure", grant_keys=bool(grant_keys),
    )
    final_floor = int(g["floor"])
    heart = bool(g.get("is_heart_win", False))

    traj = g.get("battle_traj") or []
    by_fight: dict[int, list[dict]] = {}
    for r in traj:
        by_fight.setdefault(int(r.get("floor", 0)), []).append(r)

    obs_rows: list[np.ndarray] = []
    floors: list[int] = []
    hards: list[int] = []
    wins: list[int] = []
    finals: list[int] = []
    for fl, rows in by_fight.items():
        keep = _subsample(rows)
        for r in keep:
            obs_rows.append(np.asarray(r["obs"], dtype=np.float32))
            floors.append(int(r.get("floor", fl)))
            hards.append(int(bool(r.get("is_hard", False))))
            wins.append(int(bool(r.get("win", False))))
            finals.append(0)
        last = rows[-1]
        if "final_obs" in last:
            obs_rows.append(np.asarray(last["final_obs"], dtype=np.float32))
            floors.append(int(last.get("floor", fl)))
            hards.append(int(bool(last.get("is_hard", False))))
            wins.append(int(bool(last.get("win", False))))
            finals.append(1)

    if not obs_rows:
        return None
    return {
        "obs": np.stack(obs_rows).astype(np.float16),
        "floor": np.asarray(floors, dtype=np.int16),
        "is_hard": np.asarray(hards, dtype=np.uint8),
        "won_fight": np.asarray(wins, dtype=np.uint8),
        "is_final": np.asarray(finals, dtype=np.uint8),
        "final_floor": np.full(len(floors), final_floor, dtype=np.int16),
        "heart": np.full(len(floors), int(heart), dtype=np.uint8),
        "run_id": np.full(len(floors), int(seed), dtype=np.int64),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect run-outcome rows for the search leaf value")
    ap.add_argument("--games", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed-base", type=int, default=77000001)
    ap.add_argument("--seed-step", type=int, default=13)
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--grant-keys", action="store_true", default=False,
                    help="Pre-grant the three keys so runs can enter Act 4 (the deployment funnel).")
    ap.add_argument("--out", default=os.path.join(ROOT, "data/run_value_rows.npz"))
    args = ap.parse_args()

    macro_sd, battle_sd = _load_nets(args.macro_path, args.battle_path)
    seeds = [args.seed_base + i * args.seed_step for i in range(args.games)]
    tasks = [(s, macro_sd, battle_sd, args.grant_keys) for s in seeds]
    print(f"[RUN-VALUE-DATA] {len(seeds)} games | workers {args.workers} | "
          f"policy=own (teacher_prob=0) | grant_keys={args.grant_keys} | out {args.out}", flush=True)

    t0 = time.time()
    chunks: list[dict] = []
    floors: list[int] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_one, tasks)):
            if r is not None:
                chunks.append(r)
                floors.append(int(r["final_floor"][0]))
            if (i + 1) % 100 == 0:
                el = time.time() - t0
                print(f"[RUN-VALUE-DATA] {i + 1}/{len(tasks)} games | {3600.0 * (i + 1) / el:.0f} g/h "
                      f"| mean floor so far {statistics.mean(floors):.2f}", flush=True)

    if not chunks:
        raise SystemExit("[RUN-VALUE-DATA] no rows collected")
    blob = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}
    n_runs = len({int(x) for x in blob["run_id"]})
    heart_wins = int(sum(int(c["heart"][0]) for c in chunks))
    print(f"\n[RUN-VALUE-DATA] runs {n_runs} | rows {len(blob['obs'])} | "
          f"mean floor {statistics.mean(floors):.2f} | heart wins {heart_wins}/{len(chunks)} | "
          f"elapsed {time.time() - t0:.0f}s")
    print(f"[RUN-VALUE-DATA] resolved rows {int(blob['is_final'].sum())} "
          f"({100.0 * blob['is_final'].mean():.1f}%)")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    np.savez_compressed(args.out, **blob)
    print(f"[RUN-VALUE-DATA] wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
