#!/usr/bin/env python3
"""Harvest REAL end-of-Act-3 loadouts (relics / max HP / gold / deck).

The Act-4 reverse curriculum (`jump_act4`) keeps the champion *deck* but leaves
the player with the starter relic only: 14/16 such rollouts die to Shield &
Spear, the same fight is won 5/6 with a realistic relic set, and the Corrupt
Heart is never killed, so the +3.0 heart bounty is never collected. Because the
macro reward pays only 4/55 = 0.073 for entering Act 4, an uncollectable bounty
prices the Ruby Key -- and therefore campfire Recall -- at ~0. That is the
upstream cause of the Recall collapse documented in
docs/PROJECT_HANDOVER_2026-10-18.md.

This tool collects the loadout a run actually has when it reaches the Act-3 boss
room, so the curriculum can start from a representative state instead of a
relic-less one.

Usage
  .venv\\Scripts\\python.exe tools\\harvest_act3_loadouts.py --games 120 --workers 12 \
      --out data/act3_loadouts.pt --jsonl logs/act3_loadouts.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch

from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game


def run_one(task: tuple) -> dict:
    seed, macro_sd, battle_sd, critic_sd, sims, min_floor = task
    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4)
    macro_net.load_state_dict(macro_sd)
    macro_net.eval()
    battle_net = EntityTransformer(action_dim=76)
    battle_net.load_state_dict(battle_sd)
    battle_net.eval()
    critic = None
    if critic_sd is not None:
        critic = MacroCritic(obs_dim=423, aux_dim=4)
        critic.load_state_dict(critic_sd)
        critic.eval()

    hit: dict = {}

    def hook(info: dict) -> None:
        if info["floor"] >= min_floor and info.get("loadout"):
            lo = info["loadout"]
            hit.update({
                "seed": seed,
                "floor": info["floor"],
                "relics": list(lo.get("relics", [])),
                "max_hp": int(lo.get("max_hp", 80)),
                "hp": int(lo.get("hp", 80)),
                "gold": int(lo.get("gold", 0)),
                "deck": list(info.get("deck", [])),
            })
        return None

    g = play_coevolve_game(
        seed=seed, macro_net=macro_net, battle_net=battle_net, macro_critic=critic,
        train=False, mcts_sims=sims, eval_mode="search", macro_hook=hook,
    )
    return {"seed": seed, "floor": g["floor"], "win": bool(g["win"]), "loadout": hit or None}


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest real Act-3-clear loadouts")
    ap.add_argument("--games", type=int, default=120)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--min-floor", type=int, default=50)
    ap.add_argument("--seed-base", type=int, default=20264000)
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data/act3_loadouts.pt"))
    ap.add_argument("--jsonl", default="")
    args = ap.parse_args()

    ck_m = torch.load(args.macro_path, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=423, target_aux_dim=4)
    macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]
    critic_sd = ck_m.get("critic")
    ck_b = torch.load(args.battle_path, map_location="cpu", weights_only=False)
    battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]

    tasks = [(args.seed_base + i, macro_sd, battle_sd, critic_sd, args.sims, args.min_floor)
             for i in range(args.games)]
    t0 = time.time()
    outs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, o in enumerate(ex.map(run_one, tasks)):
            outs.append(o)
            lo = o["loadout"]
            if lo:
                print(f"[{i+1:03d}/{args.games}] seed {o['seed']} floor={o['floor']:2d} "
                      f"relics={len(lo['relics']):2d} max_hp={lo['max_hp']:3d} gold={lo['gold']:4d} "
                      f"deck={len(lo['deck']):2d}", flush=True)
            if (i + 1) % 20 == 0:
                print(f"    ... {i+1} games, {sum(1 for x in outs if x['loadout'])} loadouts, "
                      f"{time.time()-t0:.0f}s", flush=True)

    loadouts = [o["loadout"] for o in outs if o["loadout"]]
    floors = [o["floor"] for o in outs]
    print("\n" + "=" * 70)
    print(f"[LOADOUT] {len(loadouts)} loadouts from {len(outs)} games "
          f"(avg floor {sum(floors)/max(1,len(floors)):.2f}, act3-reach {len(loadouts)})")
    if loadouts:
        print(f"[LOADOUT] mean relics {sum(len(l['relics']) for l in loadouts)/len(loadouts):.1f}, "
              f"mean max_hp {sum(l['max_hp'] for l in loadouts)/len(loadouts):.1f}, "
              f"mean gold {sum(l['gold'] for l in loadouts)/len(loadouts):.0f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"loadouts": loadouts, "meta": {"games": len(outs), "min_floor": args.min_floor,
                                               "sims": args.sims, "mode": "search",
                                               "macro_path": args.macro_path}},
               args.out)
    print(f"[LOADOUT] wrote {args.out}")
    if args.jsonl:
        with open(args.jsonl, "w", encoding="utf-8") as f:
            for o in outs:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        print(f"[LOADOUT] wrote {args.jsonl}")


if __name__ == "__main__":
    main()
