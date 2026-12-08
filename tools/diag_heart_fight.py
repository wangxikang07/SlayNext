#!/usr/bin/env python3
"""Diagnose the Corrupt Heart fight: how the pilot loses, and whether search depth helps.

The whole Act-4 chain is gated on P(heart win | Act 4). The measured number has
been flat at 3-7% across ~1000 dense Act-4 curriculum episodes, so the question
is no longer "does the policy need exposure" but "what is the wall":

  * pilot skill  -> a deeper search with the SAME weights and the SAME decks
                    should convert some losses into wins (and the fight should
                    look different: more turns, more damage output);
  * deck quality -> even a deep search cannot win, because the deck cannot deal
                    ~300 damage/turn while surviving Beat of Death.

This tool reports, per game, the heart-fight row of `combat_summary`
(actions = battle decisions, a proxy for turns; hp_start/hp_end) plus the
Act-4 elite row, so the two hypotheses can be told apart with paired seeds.

Usage
  .venv\\Scripts\\python.exe tools\\diag_heart_fight.py --games 36 --sims 50 --full-heal \\
      --loadout-pool data/act3_loadouts_v2_eval.pt
  .venv\\Scripts\\python.exe tools\\diag_heart_fight.py --games 36 --sims 150 --full-heal \\
      --loadout-pool data/act3_loadouts_v2_eval.pt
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
    idx, seed, macro_sd, battle_sd, critic_sd, sims, mode, loadout = task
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
    g = play_coevolve_game(
        seed=seed, macro_net=macro_net, battle_net=battle_net, macro_critic=critic,
        train=False, mcts_sims=sims, eval_mode=mode, jump_act4=True, loadout=loadout,
    )
    fights = g.get("combat_summary") or []
    heart = next((f for f in fights if f.get("is_boss")), None)
    elite = next((f for f in fights if f.get("is_elite")), None)
    return {"idx": idx, "seed": seed, "floor": g["floor"], "win": bool(g["win"]),
            "heart": heart, "elite": elite,
            "hp_entry": (loadout or {}).get("hp"), "max_hp": (loadout or {}).get("max_hp")}


def main() -> None:
    ap = argparse.ArgumentParser(description="Corrupt Heart fight diagnosis")
    ap.add_argument("--games", type=int, default=36)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--mode", default="search", choices=["pure", "search"])
    ap.add_argument("--loadout-pool", default=os.path.join(ROOT, "data/act3_loadouts_v2_eval.pt"))
    ap.add_argument("--full-heal", action="store_true", default=True)
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    ck_m = torch.load(args.macro_path, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=423, target_aux_dim=4)
    macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]
    critic_sd = ck_m.get("critic")
    ck_b = torch.load(args.battle_path, map_location="cpu", weights_only=False)
    battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]

    raw = torch.load(args.loadout_pool, map_location="cpu", weights_only=False)
    pool = list(raw.get("loadouts", raw)) if isinstance(raw, dict) else list(raw)
    pool = [x for x in pool if isinstance(x, dict)]
    print(f"[HEART-DIAG] pool {len(pool)} loadouts | sims={args.sims} mode={args.mode} "
          f"full_heal={args.full_heal} games={args.games}")

    tasks = []
    for i in range(args.games):
        lo = dict(pool[i % len(pool)])
        if args.full_heal:
            lo["hp"] = int(lo.get("max_hp") or lo.get("hp") or 80)
        tasks.append((i % len(pool), 20263001 + i * 3, macro_sd, battle_sd, critic_sd,
                      args.sims, args.mode, lo))

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_one, tasks)):
            results.append(r)
            h = r["heart"] or {}
            print(f"[{i+1:03d}/{args.games}] lo#{r['idx']:02d} seed {r['seed']} floor={r['floor']:2d} "
                  f"win={r['win']} | heart: acts={h.get('actions', '-')} "
                  f"hp {h.get('hp_start', '-')}->{h.get('hp_end', '-')} "
                  f"dmg_lost={h.get('dmg_lost', '-')}", flush=True)

    wins = [r for r in results if r["win"]]
    losses = [r for r in results if not r["win"] and r["heart"]]
    print("\n" + "=" * 78)
    print(f"[HEART-DIAG] sims={args.sims} heart WINS {len(wins)}/{len(results)} "
          f"({100.0 * len(wins) / max(1, len(results)):.1f}%)")

    def _stats(rows, key):
        vals = [r["heart"][key] for r in rows if r["heart"] and r["heart"].get(key) is not None]
        if not vals:
            return "n/a"
        return f"mean {statistics.mean(vals):.1f} med {statistics.median(vals):.0f} " \
               f"min {min(vals)} max {max(vals)}"

    print(f"  losing heart fights  : {len(losses)}")
    print(f"    decisions (actions): {_stats(losses, 'actions')}")
    print(f"    hp_start           : {_stats(losses, 'hp_start')}")
    if wins:
        print(f"    decisions (actions): {_stats(wins, 'actions')}")
    # How many losses end with the player at 0 (killed) vs a stalled combat.
    zero_hp = sum(1 for r in losses if (r["heart"].get("hp_end") or 0) <= 0)
    print(f"  losses ending at 0 hp: {zero_hp}/{len(losses)}")
    elite = [r["elite"] for r in results if r["elite"]]
    if elite:
        print(f"  Shield&Spear         : {sum(1 for e in elite if e.get('win'))}/{len(elite)} won, "
              f"mean dmg_lost {statistics.mean([e.get('dmg_lost', 0) for e in elite]):.1f}")
    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "results": results}, f, ensure_ascii=False, indent=1)
        print(f"  [dump] {args.dump}")


if __name__ == "__main__":
    main()
