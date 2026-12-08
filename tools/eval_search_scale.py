#!/usr/bin/env python3
"""Is the agent limited by SEARCH BUDGET or by EVALUATION QUALITY?

The deployed protocol uses a fixed MCTS schedule (boss/elite 80/150/200,
hallway 40-140 by act and threat), which is why `--sims` cannot probe evaluation
strength.  This tool scales that schedule and runs the SAME paired seeds across
scales, so the question becomes answerable:

  * if floors and boss win rate rise with scale  -> the network is under-searched
    and the fix is budget (deployment-side; the Java client pays the cost), not
    more training;
  * if they are flat                           -> the value/policy is the limit and
    extra search only burns time.

It also reports per-Act boss win rate, because the bosses are where the objective
is lost (measured on the epoch-4 champion: boss 80%, hallway 99%).

Usage
  .venv\\Scripts\\python.exe tools/eval_search_scale.py --games 20 --workers 10 --scales 1,2,4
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

import torch

from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game


def _load(path: str, battle: bool = False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if battle:
        return ck["ema"] if "ema" in ck else ck["model_state_dict"]
    ck = graft_legacy_weights(ck, target_obs_dim=423, target_aux_dim=4)
    return ck["ema"] if "ema" in ck else ck["net"]


def run_one(task):
    seed, macro_sd, battle_sd, sims, scale, grant_keys = task
    m = MacroScorer().eval()
    m.load_state_dict(macro_sd)
    b = EntityTransformer().eval()
    b.load_state_dict(battle_sd)
    g = play_coevolve_game(
        seed=seed, macro_net=m, battle_net=b, macro_critic=None, train=False,
        mcts_sims=sims, eval_mode="search", grant_keys=grant_keys,
        search_sims_scale=scale,
    )
    boss = [c for c in (g.get("combat_summary") or []) if c.get("is_boss")]
    elite = [c for c in (g.get("combat_summary") or []) if c.get("is_elite")]
    return {
        "seed": int(seed), "scale": float(scale),
        "floor": int(g["floor"]), "win": bool(g.get("is_heart_win")),
        "act3": int(g["floor"]) >= 51, "act4": int(g["floor"]) >= 52,
        "boss_n": len(boss), "boss_w": sum(1 for c in boss if c.get("win")),
        "elite_n": len(elite), "elite_w": sum(1 for c in elite if c.get("win")),
        "hp_lost": sum(int(c.get("dmg_lost", 0) or 0) for c in boss),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired search-budget scaling sweep")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--scales", default="1,2,4")
    ap.add_argument("--sims", type=int, default=25)
    ap.add_argument("--grant-keys", action="store_true")
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--seed-base", type=int, default=20261001)
    ap.add_argument("--seed-step", type=int, default=7)
    args = ap.parse_args()

    scales = [float(x) for x in args.scales.split(",") if x.strip()]
    msd = _load(args.macro_path)
    bsd = _load(args.battle_path, battle=True)
    seeds = [args.seed_base + i * args.seed_step for i in range(args.games)]
    tasks = [(s, msd, bsd, args.sims, sc, args.grant_keys) for sc in scales for s in seeds]
    print(f"[SCALE-SWEEP] {len(seeds)} paired seeds x scales {scales} | "
          f"{args.macro_path}", flush=True)

    res: dict[float, dict[int, dict]] = {sc: {} for sc in scales}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_one, tasks):
            res[r["scale"]][r["seed"]] = r
            print(f"  scale {r['scale']:.0f} seed {r['seed']} -> floor {r['floor']:2d} "
                  f"| boss {r['boss_w']}/{r['boss_n']}", flush=True)

    print("\n" + "=" * 78)
    base = scales[0]
    for sc in scales:
        rows = [res[sc][s] for s in seeds]
        floors = [r["floor"] for r in rows]
        bw = sum(r["boss_w"] for r in rows)
        bn = sum(r["boss_n"] for r in rows)
        ew = sum(r["elite_w"] for r in rows)
        en = sum(r["elite_n"] for r in rows)
        line = (f"scale {sc:>4.1f} | mean floor {statistics.mean(floors):5.2f} | "
                f"Act3 clear {sum(1 for r in rows if r['act3']):2d}/{len(rows)} | "
                f"boss {bw}/{bn} ({100.0 * bw / max(1, bn):.0f}%) | "
                f"elite {ew}/{en} ({100.0 * ew / max(1, en):.0f}%)")
        if sc != base:
            d = [res[sc][s]["floor"] - res[base][s]["floor"] for s in seeds]
            m = statistics.mean(d)
            se = statistics.stdev(d) / (len(d) ** 0.5) if len(d) > 1 else 0.0
            line += f" | paired vs {base:.0f}: {m:+.2f} (SE {se:.2f})"
        print(line)


if __name__ == "__main__":
    main()
