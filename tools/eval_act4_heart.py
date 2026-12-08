#!/usr/bin/env python3
"""Measure the heart-kill capability of the deployed battle policy.

Why this exists: the macro reward only pays 4/55 = 0.073 for entering Act 4; the
whole Act-4 chain is worth something only through the +3.0 heart-win terminal
bonus. If P(heart win | Act-4 entry) is ~0, then Recall (which costs a campfire
upgrade) is *rationally* worthless and no amount of macro credit assignment can
change the argmax. Before changing the macro objective we therefore measure the
battle side directly: reverse-curriculum Act-4 rollouts (jump_to_act4) with real
champion decks, in the deployment ("search") battle mode.

Usage
  .venv\\Scripts\\python.exe tools\\eval_act4_heart.py --games 20 --workers 8 --sims 50
  .venv\\Scripts\\python.exe tools\\eval_act4_heart.py --games 20 --deck starter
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
from slay_next.training.train_coevolution import play_coevolve_game

STARTER = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"]


def run_one(task: tuple) -> dict:
    idx, seed, deck, macro_sd, battle_sd, critic_sd, sims, mode, loadout = task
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
        seed=seed,
        macro_net=macro_net,
        battle_net=battle_net,
        macro_critic=critic,
        train=False,
        mcts_sims=sims,
        eval_mode=mode,
        jump_act4=True,
        initial_deck=deck,
        loadout=loadout,
    )
    return {"idx": idx, "seed": seed, "floor": g["floor"], "win": bool(g["win"]),
            "hp": g["hp"], "max_hp": g.get("max_hp"), "phase": g.get("phase", ""),
            "deck_len": len(g["deck_cards"]),
            "lo_hp": (loadout or {}).get("hp"), "lo_max_hp": (loadout or {}).get("max_hp")}


def main() -> None:
    guard()
    ap = argparse.ArgumentParser(description="Act-4 / heart-room win rate of the battle policy")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--mode", default="search", choices=["pure", "search"])
    ap.add_argument("--deck", default="champion", choices=["champion", "starter"])
    ap.add_argument("--loadout-pool", default="", help="harvested Act-3-clear loadouts (tools/harvest_act3_loadouts.py)")
    ap.add_argument("--full-heal", action="store_true",
                    help="Enter Act 4 at FULL HP, which is what the real game does: "
                         "AbstractDungeon.dungeonTransitionSetup() calls player.heal(maxHealth) on every act "
                         "transition at ascension < 5 (decompiled AbstractDungeon.java:2562-2566). The "
                         "harvested loadout HP is the PRE-transition HP, so using it directly measures a "
                         "strictly harder state than the real machine ever presents.")
    ap.add_argument("--champion-path", default=os.path.join(ROOT, "checkpoints/coevolution/champion_decks.json"))
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--dump", default="", help="write per-game results to this JSON path")
    args = ap.parse_args()

    ck_m = torch.load(args.macro_path, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=423, target_aux_dim=4)
    macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]
    critic_sd = ck_m.get("critic")
    ck_b = torch.load(args.battle_path, map_location="cpu", weights_only=False)
    battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]

    pool = []
    if args.loadout_pool:
        raw = torch.load(args.loadout_pool, map_location="cpu", weights_only=False)
        pool = list(raw.get("loadouts", raw)) if isinstance(raw, dict) else list(raw)
        pool = [x for x in pool if isinstance(x, dict)]
        print(f"[ACT4] loadout pool: {len(pool)} real Act-3-clear loadouts")

    if args.deck == "starter":
        decks = [STARTER]
    else:
        with open(args.champion_path, "r", encoding="utf-8") as f:
            decks = json.load(f)["champions"]
        print(f"[ACT4] champion deck pool: {len(decks)} decks")

    tasks = []
    for i in range(args.games):
        deck = decks[i % len(decks)]
        lo = pool[i % len(pool)] if pool else None
        if lo is not None:
            lo = dict(lo)
            if args.full_heal:
                # Real Act-4 entry is at full HP (see --full-heal help).
                lo["hp"] = int(lo.get("max_hp") or lo.get("hp") or 80)
        tasks.append((i % len(pool) if pool else -1, 20263001 + i * 3, deck, macro_sd,
                      battle_sd, critic_sd, args.sims, args.mode, lo))

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_one, tasks)):
            results.append(r)
            print(f"[{i+1:03d}/{args.games}] lo#{r['idx']:02d} seed {r['seed']} floor={r['floor']:2d} "
                  f"win={r['win']} hp={r['hp']:3d} deck={r['deck_len']:2d} phase={r['phase']}", flush=True)

    n = len(results)
    floors = [r["floor"] for r in results]
    wins = sum(r["win"] for r in results)
    print("\n" + "=" * 70)
    print(f"[ACT4] mode={args.mode} sims={args.sims} deck={args.deck} full_heal={args.full_heal}")
    print(f"  games          : {n}")
    print(f"  heart room(>=55): {sum(f >= 55 for f in floors)}/{n}")
    print(f"  heart WINS      : {wins}/{n}  ({wins/n*100:.1f}%)")
    print(f"  act4 elite (>=54): {sum(f >= 54 for f in floors)}/{n}")
    print(f"  mean floor      : {statistics.mean(floors):.2f}")
    print(f"  deaths at 52/53/54/55: "
          f"{sum(f == 52 for f in floors)}/{sum(f == 53 for f in floors)}/"
          f"{sum(f == 54 for f in floors)}/{sum(f == 55 for f in floors)}")
    # Per-loadout breakdown: with a 24-entry pool most of the variance is WHICH
    # loadout was drawn, so an aggregate win rate alone cannot be attributed.
    by_lo: dict = {}
    for r in results:
        by_lo.setdefault(r["idx"], []).append(r)
    print("  per-loadout (idx: wins/games, floors, entry hp/max):")
    for idx in sorted(by_lo):
        rs = by_lo[idx]
        print(f"    lo#{idx:02d}: {sum(x['win'] for x in rs)}/{len(rs)} "
              f"floors={[x['floor'] for x in rs]} "
              f"hp={rs[0]['lo_hp']}/{rs[0]['lo_max_hp']}")
    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "results": results}, f, ensure_ascii=False, indent=1)
        print(f"  [dump] {args.dump}")


if __name__ == "__main__":
    main()
