"""Measure what the champion-annealing rollouts were actually missing: relics.

Defect (measured 2026-10-18)
----------------------------
`ChampionDeckPool` stored only the DECK.  `play_coevolve_game` therefore started
every champion rollout with the starter relic (Burning Blood) and no other relic,
so ~20% of every training batch (`champion_prob=0.20`) trained the combat net on
states that no real run can reach -- a floor-1 run carrying a floor-35+ deck with
zero relics.  The same class of defect was already proven fatal for the Act-4
reverse curriculum (`jump_to_act4` left the starter relic only: 2/16 vs 14/16
Shield & Spear pass rate once a harvested loadout was applied).

This tool replays the SAME champion decks on the SAME seeds under
    none   -> legacy behaviour (deck only, starter relic)
    relics -> deck + the relics of a real Act-3-clear run (what the fix does)
    full   -> deck + relics + that run's max_hp / hp / gold
and reports the paired differences.  Pure (greedy) eval mode: no MCTS, so the
comparison is cheap and contains no sampling noise.

Usage
-----
    python tools/measure_champion_loadout.py --games 12 \
        --pool checkpoints/coevolution/champion_decks.json \
        --loadouts data/act3_loadouts.pt --workers 8
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

import numpy as np
import torch

from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game

ARMS = ("none", "relics", "full")


def _load_models(macro_path: str, battle_path: str):
    ck_m = torch.load(macro_path, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=423, target_aux_dim=4)
    ck_b = torch.load(battle_path, map_location="cpu", weights_only=False)
    return (
        ck_m["ema"] if "ema" in ck_m else ck_m["net"],
        ck_m.get("critic"),
        ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"],
    )


def _run(task):
    seed, deck, loadout, macro_sd, critic_sd, battle_sd, arm = task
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
        train=False, mcts_sims=0, eval_mode="pure",
        initial_deck=deck, loadout=loadout, teacher_prob=0.0,
    )
    return {
        "arm": arm, "seed": seed, "floor": int(g["floor"]),
        "hp": int(g["hp"]),
        "max_hp": int((g.get("loadout") or {}).get("max_hp") or 0),
        "deck": len(g.get("deck_cards", [])),
        "relics": list((g.get("loadout") or {}).get("relics") or []),
        "start_relics": list((g.get("start_loadout") or {}).get("relics") or []),
        "heart_win": bool(g.get("is_heart_win", False)),
    }


def main():
    ap = argparse.ArgumentParser(description="Paired A/B of champion rollouts with/without relics")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--pool", default=os.path.join(ROOT, "checkpoints/coevolution/champion_decks.json"))
    ap.add_argument("--loadouts", default=os.path.join(ROOT, "data/act3_loadouts.pt"))
    ap.add_argument("--macro", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=20263001)
    ap.add_argument("--seed-step", type=int, default=7)
    args = ap.parse_args()

    with open(args.pool, "r", encoding="utf-8") as f:
        data = json.load(f)
    entries = data.get("champions", [])
    decks = []
    for e in entries:
        if isinstance(e, dict) and isinstance(e.get("deck"), list):
            decks.append(e["deck"])
        elif isinstance(e, list):
            decks.append(e)
    if not decks:
        raise SystemExit(f"[MEASURE] no champion decks in {args.pool}")

    raw = torch.load(args.loadouts, map_location="cpu", weights_only=False)
    pool = list(raw.get("loadouts", raw)) if isinstance(raw, dict) else list(raw)
    pool = [x for x in pool if isinstance(x, dict)]

    rng = random.Random(1234)
    # One (deck, real loadout) pair per seed, held fixed across the three arms.
    pairs = []
    for i in range(args.games):
        d = decks[i % len(decks)]
        lw = dict(rng.choice(pool)) if pool else {}
        lw.pop("deck", None)
        pairs.append((args.seed_base + i * args.seed_step, d, lw))
    print(f"[MEASURE] {len(decks)} champion decks in pool, {len(pool)} real Act-3 loadouts, "
          f"{args.games} paired seeds x {len(ARMS)} arms, pure eval (no MCTS)")

    msd, csd, bsd = _load_models(args.macro, args.battle)
    tasks = []
    for seed, deck, lw in pairs:
        for arm in ARMS:
            if arm == "none":
                lo = None
            elif arm == "relics":
                lo = {"relics": lw.get("relics", []), "max_hp": None, "hp": None, "gold": None}
            else:
                lo = {"relics": lw.get("relics", []), "max_hp": lw.get("max_hp"),
                      "hp": lw.get("hp"), "gold": lw.get("gold")}
            tasks.append((seed, list(deck), lo, msd, csd, bsd, arm))

    res: dict[str, dict[int, dict]] = {a: {} for a in ARMS}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_run, tasks):
            res[r["arm"]][r["seed"]] = r

    seeds = [s for s, _, _ in pairs]
    print("\n" + "=" * 74)
    print("CHAMPION ROLLOUT LOADOUT A/B (paired seeds, pure eval)")
    print("=" * 74)
    for arm in ARMS:
        floors = np.array([res[arm][s]["floor"] for s in seeds], dtype=float)
        hps = np.array([res[arm][s]["hp"] for s in seeds], dtype=float)
        n_win = sum(res[arm][s]["heart_win"] for s in seeds)
        print(f"  {arm:<6s} mean floor {floors.mean():6.2f} (sd {floors.std(ddof=1):5.2f}) | "
              f"mean final hp {hps.mean():6.1f} | A3 clear {int((floors >= 51).sum()):2d}/{len(seeds)} | "
              f"heart win {n_win:2d}/{len(seeds)}")
        if arm == "none":
            print(f"         START relics: {res[arm][seeds[0]]['start_relics']} "
                  f"(final: {res[arm][seeds[0]]['relics']})")
        else:
            print(f"         START relics: {res[arm][seeds[0]]['start_relics']}")

    for arm in ("relics", "full"):
        d = np.array([res[arm][s]["floor"] - res["none"][s]["floor"] for s in seeds], dtype=float)
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
        print(f"  paired diff {arm} - none: {d.mean():+.3f} floors (SE {se:.3f}), "
              f"better {int((d > 0).sum())}, tie {int((d == 0).sum())}, worse {int((d < 0).sum())}")
    print("-" * 74)
    print("Reading: the defect is about the STATE distribution the combat net trains on, so a")
    print("floor delta of ~0 with a large final-hp delta still confirms it (the decks already")
    print("clear Act 3 at floor 1); a nonzero floor delta is the stronger form.")


if __name__ == "__main__":
    main()
