#!/usr/bin/env python3
"""Is the Act-4 elite pair / the heart beatable by the current search at all?

The macro side can only value "enter Act 4" through the heart bounty; if the
Act-4 fights are unwinnable the bounty is a lottery nobody can win and Recall is
correctly worth ~0. This tool isolates the *combat* question from the run-level
question, using the battle engine directly (RustBattleEnv), a real champion deck
and a plausible relic set:

    env = RustBattleEnv(deck, ["SpireShield", "SpireSpear"], seed=..., relics=[...])
    won, hp_left, turns = env.simulate_full_game(mcts_sims)

It sweeps sims so a policy/search limitation can be told apart from an
engine-tuning (fidelity) problem.
"""
from __future__ import annotations

import argparse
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

import sts_rust_engine as E

IRONCLAD_RELICS = [
    "BurningBlood", "Vajra", "BagofPreparation", "ThreadandNeedle", "Anchor",
    "Lantern", "PenNib", "Shuriken", "Kunai", "FossilizedHelix",
]

# Deliberately overpowered ceiling deck: proves whether the ENGINE allows the
# kill (Barricade + Demon Form + Impervious + Body Slam). Losing with this deck
# would point at an engine-fidelity bug, not at the evolved deck pool.
GOD_DECK = [
    "Barricade", "Barricade",
    "Impervious+", "Impervious+", "Impervious+",
    "DemonForm+", "DemonForm+",
    "LimitBreak+", "LimitBreak+",
    "BodySlam+", "BodySlam+", "BodySlam+",
    "FeelNoPain+", "FeelNoPain+",
    "ShrugItOff+", "ShrugItOff+",
    "Offering+", "Offering+",
    "TrueGrit+", "TrueGrit+",
    "BurningPact+", "BurningPact+",
]
STARTER = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"]


def bench(deck: list[str], monsters: list[str], sims: int, seed: int, relics: list[str]):
    env = E.RustBattleEnv(list(deck), list(monsters), None, seed, list(relics) if relics else None)
    try:
        won, hp, turns = env.simulate_full_game(sims)
    except Exception as exc:  # engine-level guard: never let one fight kill the sweep
        return {"won": False, "hp": -1, "turns": -1, "error": repr(exc)}
    return {"won": bool(won), "hp": int(hp), "turns": int(turns)}


def main() -> None:
    guard()
    ap = argparse.ArgumentParser(description="Act-4 combat feasibility sweep")
    ap.add_argument("--decks", type=int, default=8)
    ap.add_argument("--deck", default="champion", choices=["champion", "god", "starter"],
                    help="champion = evolved pool; god = ceiling deck; starter = reference floor")
    ap.add_argument("--sims", type=int, nargs="+", default=[50, 200, 800])
    ap.add_argument("--monsters", default="shield_spear",
                    choices=["shield_spear", "heart"])
    ap.add_argument("--relics", default="plausible", choices=["plausible", "none"])
    ap.add_argument("--champion-path",
                    default=os.path.join(ROOT, "checkpoints/coevolution/champion_decks.json"))
    args = ap.parse_args()

    with open(args.champion_path, "r", encoding="utf-8") as f:
        decks = json.load(f)["champions"]
    if args.deck == "god":
        decks = [GOD_DECK]
    elif args.deck == "starter":
        decks = [STARTER]
    else:
        decks = decks[: args.decks]
    monsters = ["SpireShield", "SpireSpear"] if args.monsters == "shield_spear" else ["CorruptHeart"]
    relics = IRONCLAD_RELICS if args.relics == "plausible" else []

    print(f"[ACT4-COMBAT] monsters={monsters} relics={'plausible(10)' if relics else 'none'}")
    print(f"[ACT4-COMBAT] decks={len(decks)} sims={args.sims}")
    print("=" * 78)
    for sims in args.sims:
        rows = []
        for i, deck in enumerate(decks):
            r = bench(deck, monsters, sims, 1000 + 7 * i, relics)
            rows.append(r)
            print(f"  sims={sims:4d} deck[{i:02d}] len={len(deck):2d} won={r['won']} "
                  f"hp={r['hp']:3d} turns={r['turns']:2d} {r.get('error','')}")
        wins = sum(r["won"] for r in rows)
        hps = [r["hp"] for r in rows if r["hp"] >= 0]
        print(f"  -> sims={sims:4d}: {wins}/{len(rows)} wins | mean hp left "
              f"{statistics.mean(hps):.1f}" if hps else "")
        print("-" * 78)


if __name__ == "__main__":
    main()
