#!/usr/bin/env python3
"""Does the agent drink potions?  An invisible capability check.

The 76-action battle space contains 25 potion actions (50..74 = 5 slots x 5
potions) and `EndTurn` is 75, so potion use is fully representable.  Nothing in
the training telemetry reports whether the policy ever takes one, which means a
policy that fights every Act-2/3 boss and the heart *without* potions looks
identical to one that uses them well.  At A0 potions are worth roughly a full
elite's worth of HP per boss, so this is a first-order lever, not a detail.

What this measures, per arm:
  * how many battle decisions had a LEGAL potion action available,
  * how often a potion was actually played on those decisions,
  * the same split by Act (the boss acts are what matter),
  * a strict comparison of boss-fight win rate with/without any potion played.

Usage
  .venv\\Scripts\\python.exe tools/diag_potions.py --games 30 --workers 12 --mode pure \\
      --arm "deployed|checkpoints\\coevolution\\best_macro.pt|checkpoints\\coevolution\\best_battle.pt" \\
      --arm "is1|scratch\\is1\\latest_macro.pt|scratch\\is1\\latest_battle.pt"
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
    seed, macro_sd, battle_sd, sims, mode, arm = task
    macro_net = MacroScorer().eval()
    macro_net.load_state_dict(macro_sd)
    battle_net = EntityTransformer().eval()
    battle_net.load_state_dict(battle_sd)
    g = play_coevolve_game(
        seed=seed, macro_net=macro_net, battle_net=battle_net, macro_critic=None,
        train=False, mcts_sims=sims, eval_mode=mode,
    )
    return {
        "arm": arm, "seed": seed, "floor": int(g["floor"]), "win": bool(g["win"]),
        "is_act3_clear": bool(g.get("is_act3_clear")),
        "potion_legal_steps": int(g.get("potion_legal_steps", 0)),
        "potion_uses": int(g.get("potion_uses", 0)),
        "potion_legal_by_act": dict(g.get("potion_legal_by_act", {}) or {}),
        "potion_uses_by_act": dict(g.get("potion_uses_by_act", {}) or {}),
        "combat": [
            {"floor": int(c.get("floor", 0)), "is_elite": bool(c.get("is_elite")),
             "is_boss": bool(c.get("is_boss")), "win": bool(c.get("win")),
             "potions": int(c.get("potions", 0) or 0),
             "monsters": str(c.get("monsters", ""))[:40]}
            for c in (g.get("combat_summary") or [])
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Potion-use diagnostics across arms")
    ap.add_argument("--games", type=int, default=30, help="Games per arm")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sims", type=int, default=25)
    ap.add_argument("--mode", default="pure", choices=["pure", "search"])
    ap.add_argument("--arm", action="append", default=[],
                    help="Repeatable: LABEL|MACRO.pt|BATTLE.pt")
    ap.add_argument("--seed-base", type=int, default=20267001)
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    if len(args.arm) < 1:
        ap.error("need at least one --arm LABEL|MACRO|BATTLE")

    arms = {}
    for spec in args.arm:
        label, m, b = spec.split("|")
        arms[label] = (_load(m), _load(b, battle=True))
        print(f"[ARM {label}] macro={m} battle={b}", flush=True)

    tasks = [(args.seed_base + i * 7, msd, bsd, args.sims, args.mode, label)
             for label, (msd, bsd) in arms.items() for i in range(args.games)]
    rows: list[dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_one, tasks)):
            rows.append(r)
            print(f"[{i + 1:03d}/{len(tasks)}] {r['arm']:<10s} seed {r['seed']} "
                  f"floor={r['floor']:2d} potions {r['potion_uses']}/{r['potion_legal_steps']}",
                  flush=True)

    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as fh:
            json.dump(rows, fh)

    print("\n" + "=" * 78)
    for label in arms:
        rs = [r for r in rows if r["arm"] == label]
        if not rs:
            continue
        legal = sum(r["potion_legal_steps"] for r in rs)
        used = sum(r["potion_uses"] for r in rs)
        floors = [r["floor"] for r in rs]
        runs_used = sum(1 for r in rs if r["potion_uses"] > 0)
        print(f"\n[{label}] n={len(rs)} | avg floor {statistics.mean(floors):.2f} | "
              f"act3 clear {sum(1 for f in floors if f >= 51)} | heart "
              f"{sum(1 for r in rs if r['win'])}")
        print(f"  potion opportunities {legal} over {len(rs)} runs "
              f"({legal / max(1, len(rs)):.1f}/run) | played {used} "
              f"({100.0 * used / max(1, legal):.2f}% of opportunities) | "
              f"runs that drank >=1 potion {runs_used}/{len(rs)}")
        for act in (1, 2, 3, 4):
            la = sum(r["potion_legal_by_act"].get(act, 0)
                     for r in rs if str(act) in r["potion_legal_by_act"] or act in r["potion_legal_by_act"])
            ua = sum(r["potion_uses_by_act"].get(act, 0)
                     for r in rs if str(act) in r["potion_uses_by_act"] or act in r["potion_uses_by_act"])
            # dict keys survive pickling as ints, but be tolerant of both
            la = sum(int(r["potion_legal_by_act"].get(act, r["potion_legal_by_act"].get(str(act), 0))) for r in rs)
            ua = sum(int(r["potion_uses_by_act"].get(act, r["potion_uses_by_act"].get(str(act), 0))) for r in rs)
            if la or ua:
                print(f"    Act {act}: legal {la:5d} | played {ua:5d} "
                      f"({100.0 * ua / max(1, la):6.2f}%)")
        # Boss fights: does the agent spend potions on them, and does it matter?
        # Boss fights are the wall (80% win rate, 41 HP lost mean), and a policy that
        # hoards potions all run fights every boss at a structural handicap.
        bosses = [c for r in rs for c in r["combat"] if c["is_boss"]]
        if bosses:
            bw = sum(1 for c in bosses if c["win"])
            print(f"  boss fights {len(bosses)} | won {bw} ({100.0 * bw / len(bosses):.1f}%)")
            with_p = [c for c in bosses if int(c.get("potions", 0) or 0) > 0]
            without = [c for c in bosses if int(c.get("potions", 0) or 0) == 0]
            if with_p:
                w1 = sum(1 for c in with_p if c["win"])
                print(f"    boss WITH >=1 potion: {len(with_p)} fights, won {w1} "
                      f"({100.0 * w1 / len(with_p):.1f}%)")
            if without:
                w0 = sum(1 for c in without if c["win"])
                print(f"    boss WITHOUT potion : {len(without)} fights, won {w0} "
                      f"({100.0 * w0 / len(without):.1f}%)")
            print(f"    NOTE: this split is observational, not causal -- the agent may "
                  f"hold potions precisely when it is winning comfortably.")


if __name__ == "__main__":
    main()
