#!/usr/bin/env python3
"""Measure (and optionally record) a checkpoint's 100-seed SEALED baseline.

Why this exists: Gate 2 compares a candidate against the incumbent's sealed
score. That comparison is only trustworthy when it is PAIRED on the same 100
seeds -- seed variance is most of the variance at n=100 (floor SD ~11, so the SE
of the mean is ~1.1 floors and "any epsilon improvement" promotes noise; measured
2026-10-19, a +0.35-floor candidate was promoted).

The per-seed record lives in the champion checkpoint (`best_sealed_per_seed`).
A champion promoted before that field existed has no per-seed record, so every
Gate 2 against it falls back to the unpaired "+1.0 floor" rule.  This tool
re-measures such a checkpoint on exactly the seeds the trainer uses
(`data/sealed_eval_seeds_100.json`) and, with --write, records the baseline in
place so all future promotions are paired.

Weights: the trainer's eval pool runs the EMA shadow on CPU, so this does too.

Usage
  # measure only (no writes)
  .venv\\Scripts\\python.exe tools\\sealed_baseline.py --workers 12

  # record it into the champion checkpoint (makes Gate 2 paired from now on)
  .venv\\Scripts\\python.exe tools\\sealed_baseline.py --workers 12 --write

  # measure some other arm against the same seeds
  .venv\\Scripts\\python.exe tools\\sealed_baseline.py --macro-path scratch/key1/latest_macro.pt \\
      --battle-path scratch/key1/latest_battle.pt
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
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

import torch

from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game, SIM_VERSION


def _load_macro(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ck = graft_legacy_weights(ck, target_obs_dim=423, target_aux_dim=4)
    return ck["ema"] if "ema" in ck else ck["net"], ck


def _load_battle(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["ema"] if "ema" in ck else ck["model_state_dict"]


def run_one(task):
    seed, macro_sd, battle_sd, sims, search_value, rv_path, horizon_turns, horizon_steps, n_dets = task
    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4).eval()
    macro_net.load_state_dict(macro_sd)
    battle_net = EntityTransformer(action_dim=76).eval()
    battle_net.load_state_dict(battle_sd)
    rv_fn = None
    if search_value == "run_value":
        from slay_next.training.train_coevolution import load_run_value_model
        from slay_next.training.search_value import make_run_value_fn
        net, _blob = load_run_value_model(rv_path)
        rv_fn = make_run_value_fn(net, device="cpu")
    g = play_coevolve_game(
        seed=seed, macro_net=macro_net, battle_net=battle_net, macro_critic=None,
        train=False, mcts_sims=sims, eval_mode="search",
        battle_search_value=search_value, run_value_fn=rv_fn,
        battle_search_horizon_turns=horizon_turns, battle_search_horizon_steps=horizon_steps, battle_search_dets=n_dets,
    )
    return {"seed": int(seed), "floor": int(g["floor"]),
            "win": bool(g.get("is_heart_win")), "act1_reach": int(g["floor"]) >= 16}


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure/record a 100-seed sealed baseline")
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--seed-set", default=os.path.join(ROOT, "data/sealed_eval_seeds_100.json"))
    ap.add_argument("--games", type=int, default=0, help="0 = all seeds in the set")
    ap.add_argument("--sims", type=int, default=25)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--write", action="store_true",
                    help="record the result as the checkpoint's sealed baseline (macro checkpoint)")
    ap.add_argument("--dump", default="", help="write per-seed results to this JSON file")
    ap.add_argument("--battle-search-value", default="rollout", choices=["rollout", "run_value", "rollout_flat"],
                    help="Battle leaf value used by the eval search. 'run_value' = the learned "
                         "V(s)=E[remaining floors] model, i.e. the hand-tuned rollout score is gone.")
    ap.add_argument("--horizon-turns", type=int, default=2,
                    help="Learned-leaf playout depth in player turns (rollout value ignores it)")
    ap.add_argument("--horizon-steps", type=int, default=12, help="Max actions per playout before the leaf is scored")
    ap.add_argument("--dets", type=int, default=3, help="Determinizations for the learned-leaf search")
    ap.add_argument("--run-value-path", default=os.path.join(ROOT, "data/run_value_model.pt"),
                    help="Fitted RunValueNet payload (tools/fit_run_value.py --save)")
    args = ap.parse_args()

    with open(args.seed_set, encoding="utf-8") as fh:
        blob = json.load(fh)
    seeds = blob["seeds"] if isinstance(blob, dict) else blob
    seeds = [int(s) for s in seeds]
    if args.games:
        seeds = seeds[: args.games]
    print(f"[SEALED] {len(seeds)} seeds from {os.path.basename(args.seed_set)} | "
          f"macro={args.macro_path} battle={args.battle_path} mode=search "
          f"| battle search value={args.battle_search_value}", flush=True)

    macro_sd, macro_ck = _load_macro(args.macro_path)
    battle_sd = _load_battle(args.battle_path)
    tasks = [(s, macro_sd, battle_sd, args.sims, args.battle_search_value, args.run_value_path,
              args.horizon_turns, args.horizon_steps, args.dets)
             for s in seeds]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_one, tasks)):
            rows.append(r)
            print(f"[{i + 1:03d}/{len(tasks)}] seed {r['seed']} -> floor {r['floor']:2d}"
                  f"{'  HEART WIN' if r['win'] else ''}", flush=True)

    floors = [r["floor"] for r in rows]
    wins = sum(1 for r in rows if r["win"])
    a1 = sum(1 for r in rows if r["act1_reach"])
    print("\n" + "=" * 70)
    print(f"SEALED RESULT | n={len(rows)} | mean floor {statistics.mean(floors):.2f} "
          f"(sd {statistics.pstdev(floors):.2f}) | Act1 reach {a1}/{len(rows)} | "
          f"heart wins {wins}/{len(rows)} ({100.0 * wins / len(rows):.1f}%)")

    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as fh:
            json.dump({"rows": rows, "mean_floor": statistics.mean(floors),
                       "wins": wins, "n": len(rows)}, fh)

    if args.write:
        macro_ck["best_sealed_floor"] = float(statistics.mean(floors))
        macro_ck["best_sealed_win_rate"] = float(wins) / len(rows)
        macro_ck["best_sealed_per_seed"] = {int(r["seed"]): int(r["floor"]) for r in rows}
        macro_ck["best_sealed_epoch"] = SIM_VERSION
        macro_ck["best_sealed_search_value"] = str(args.battle_search_value)
        macro_ck["sealed_eval_sha"] = blob.get("sha256", "") if isinstance(blob, dict) else ""
        torch.save(macro_ck, args.macro_path)
        print(f"[SEALED] recorded baseline into {args.macro_path}: "
              f"floor={macro_ck['best_sealed_floor']:.2f} win={macro_ck['best_sealed_win_rate']:.1%} "
              f"per_seed={len(macro_ck['best_sealed_per_seed'])} epoch={SIM_VERSION}")


if __name__ == "__main__":
    main()
