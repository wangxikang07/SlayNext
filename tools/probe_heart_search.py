#!/usr/bin/env python3
"""How good can Act 4 be with a pure native-MCTS pilot and a large sim budget?

Why: dense Act-4 practice (1773 branch rollouts, 3000 games) left P(heart|Act4)
flat at ~4%, and strong end-game decks also lose (0/36), so neither exposure nor
deck quality is the wall. The remaining suspect is *play strength*: the shipped
pilot is MCTS(25 sims in training / Java-parity 180-sim schedule at eval) guided
by a policy/value net that has never seen a 750-HP damage-capped boss.

This probe answers one question with no training at all: does a bigger search
budget convert these same decks into heart wins? If yes, the lever is search
depth (and distillation from deep search), not more episodes. If no, the sim or
the objective is wrong and more search will not save it.

Macro phases are handled deterministically (map = value-guided node, campfire =
smith, shop = leave) because this probe is about the Battle net, not the macro
policy. The Act-4 elite is fought with a fixed budget so the heart is reached.

Usage
  .venv\\Scripts\\python.exe tools\\probe_heart_search.py --games 24 --heart-sims 200
  .venv\\Scripts\\python.exe tools\\probe_heart_search.py --games 24 --heart-sims 2000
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
from slay_next.engine_version import guard

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch

from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer


def play_act4(seed: int, loadout: dict, macro_sd, battle_sd, critic_sd,
              elite_sims: int, heart_sims: int, full_heal: bool) -> dict:
    import sts_rust_engine as E

    env = E.RustFullRunEnv(seed=seed, shaping_coef=0.0)
    env.set_master_deck(list(loadout["deck"]))
    env.jump_to_act4()
    max_hp = int(loadout.get("max_hp") or 80)
    hp = max_hp if full_heal else int(loadout.get("hp") or max_hp)
    env.set_player_loadout(list(loadout.get("relics") or []), max_hp, hp, int(loadout.get("gold") or 0))

    heart = {"reached": False, "win": False, "decisions": 0, "hp_entry": 0}
    steps = 0
    fight = {"sims": elite_sims}
    while env.phase_str() not in ("VICTORY", "GAME_OVER") and steps < 600:
        steps += 1
        ph = env.phase_str()
        if ph == "BATTLE":
            floor = env.get_current_floor()
            if floor >= 55 and not heart["reached"]:
                heart["reached"] = True
                heart["hp_entry"] = env.get_current_hp()
                fight["sims"] = heart_sims
            a, _ = env.get_battle_mcts(int(fight["sims"]), prior=None)
            obs, _r, over, win = env.step_battle(int(a))
            if heart["reached"]:
                heart["decisions"] += 1
            if over:
                if heart["reached"]:
                    heart["win"] = bool(win)
                    break
        else:
            va = env.valid_actions()
            if not va:
                break
            if ph == "MAP":
                a = env.get_best_value_guided_map_node()
            elif ph == "CAMPFIRE":
                a = 1 if 1 in va else va[0]          # smith at full HP
            elif ph == "SHOP":
                a = 99 if 99 in va else va[-1]        # leave
            else:
                a = va[0]
            env.step_macro(int(a))
    heart["floor"] = env.get_current_floor()
    heart["hp_end"] = env.get_current_hp()
    return heart


def _run(task: tuple) -> dict:
    seed, loadout, _m, _b, _c, elite_sims, heart_sims, full_heal = task
    return play_act4(seed, loadout, None, None, None, elite_sims, heart_sims, full_heal)


def main() -> None:
    guard()
    ap = argparse.ArgumentParser(description="Act-4 heart win rate under a pure MCTS pilot")
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--heart-sims", type=int, default=200)
    ap.add_argument("--elite-sims", type=int, default=150)
    ap.add_argument("--loadout-pool", default=os.path.join(ROOT, "data/act3_loadouts_v2_eval.pt"))
    ap.add_argument("--full-heal", action="store_true", default=True)
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    raw = torch.load(args.loadout_pool, map_location="cpu", weights_only=False)
    pool = list(raw.get("loadouts", raw)) if isinstance(raw, dict) else list(raw)
    pool = [x for x in pool if isinstance(x, dict)]
    print(f"[HEART-SEARCH] pool={len(pool)} heart_sims={args.heart_sims} "
          f"elite_sims={args.elite_sims} games={args.games}")

    tasks = []
    for i in range(args.games):
        tasks.append((20263001 + i * 3, dict(pool[i % len(pool)]), None, None, None,
                      args.elite_sims, args.heart_sims, args.full_heal))

    out = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(_run, tasks)):
            out.append(r)
            print(f"[{i+1:03d}/{args.games}] lo#{i % len(pool):02d} floor={r['floor']:2d} "
                  f"heart_reached={r['reached']} win={r['win']} entry_hp={r['hp_entry']:3d} "
                  f"decisions={r['decisions']}", flush=True)

    reached = [r for r in out if r["reached"]]
    wins = sum(1 for r in reached if r["win"])
    print("\n" + "=" * 70)
    print(f"[HEART-SEARCH] heart_sims={args.heart_sims}")
    print(f"  heart reached : {len(reached)}/{len(out)}")
    print(f"  heart WINS    : {wins}/{len(reached)} = "
          f"{100.0 * wins / max(1, len(reached)):.1f}%  (of all games {wins}/{len(out)})")
    if reached:
        print(f"  mean decisions: {statistics.mean([r['decisions'] for r in reached]):.1f}")
    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "results": out}, f, indent=1)
        print(f"  [dump] {args.dump}")


if __name__ == "__main__":
    main()
