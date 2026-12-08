"""Deck-shape probe: how big are the decks the champion actually finishes with?

A0 Ironclad decks that clear the heart are ~25-32 cards with a few key cards;
a policy that accepts every card reward ends up at 35-45 and draws its answers
too rarely.  Nothing in the training telemetry reports deck size at the boss or
at the heart, so this had never been measured on the epoch-4 champion.

Usage
  .venv\\Scripts\\python.exe tools/deck_shape.py --games 16 --workers 8 --mode pure
  .venv\\Scripts\\python.exe tools/deck_shape.py --games 16 --workers 8 --mode search
"""
from __future__ import annotations

import argparse
import collections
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
    seed, macro_sd, battle_sd, mode, sims = task
    m = MacroScorer().eval()
    m.load_state_dict(macro_sd)
    b = EntityTransformer().eval()
    b.load_state_dict(battle_sd)
    g = play_coevolve_game(
        seed=seed, macro_net=m, battle_net=b, macro_critic=None,
        train=False, mcts_sims=sims, eval_mode=mode,
    )
    cards = list(g.get("deck_cards") or [])
    return {"seed": int(seed), "floor": int(g["floor"]), "win": bool(g.get("is_heart_win")),
            "deck": cards, "n": len(cards),
            "card_offers": int(g.get("card_offers", 0)),
            "card_picks": int(g.get("card_picks", 0)),
            "upgraded": sum(1 for c in cards if str(c).endswith("+")),
            "rares": sum(1 for c in cards if str(c) in ("DemonForm", "DemonForm+", "Reaper",
                                                        "Reaper+", "Impervious", "Impervious+",
                                                        "Bludgeon", "Bludgeon+", "Feed", "Feed+",
                                                        "Corruption", "Corruption+", "Barricade",
                                                        "Barricade+", "LimitBreak", "LimitBreak+",
                                                        "Offering", "Offering+", "Warcry"))}


def main() -> None:
    ap = argparse.ArgumentParser(description="Deck-shape probe")
    ap.add_argument("--games", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mode", default="pure", choices=["pure", "search"])
    ap.add_argument("--sims", type=int, default=25)
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--seed-base", type=int, default=20269001)
    args = ap.parse_args()

    msd = _load(args.macro_path)
    bsd = _load(args.battle_path, battle=True)
    tasks = [(args.seed_base + i * 7, msd, bsd, args.mode, args.sims) for i in range(args.games)]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_one, tasks):
            rows.append(r)
            print(f"[{len(rows):02d}/{args.games}] seed {r['seed']} floor {r['floor']:2d} "
                  f"deck {r['n']:2d} picks {r['card_picks']}/{r['card_offers']} "
                  f"upgraded {r['upgraded']:2d} key-cards {r['rares']}"
                  f"{'  HEART WIN' if r['win'] else ''}", flush=True)

    ns = [r["n"] for r in rows]
    print("\n" + "=" * 70)
    print(f"[DECK] n={len(rows)} | size mean {statistics.mean(ns):.1f} "
          f"median {statistics.median(ns):.0f} min {min(ns)} max {max(ns)}")
    print(f"       card picks mean {statistics.mean([r['card_picks'] for r in rows]):.1f} / "
          f"offered {statistics.mean([r['card_offers'] for r in rows]):.1f} "
          f"({100.0 * sum(r['card_picks'] for r in rows) / max(1, sum(r['card_offers'] for r in rows)):.0f}%)")
    print(f"       upgraded mean {statistics.mean([r['upgraded'] for r in rows]):.1f} "
          f"| key-cards mean {statistics.mean([r['rares'] for r in rows]):.1f}")
    bands = collections.Counter()
    for n in ns:
        bands["<=24" if n <= 24 else "25-29" if n <= 29 else "30-34" if n <= 34 else "35+"] += 1
    print("       size bands: " + " | ".join(f"{k} {v}" for k, v in sorted(bands.items())))
    # The most-picked cards across runs: a policy that hoovers up every reward
    # shows up here as a long tail of 1-2 copies of everything.
    cnt = collections.Counter()
    for r in rows:
        for c in r["deck"]:
            cnt[str(c)] += 1
    print("       top cards: " + ", ".join(f"{k} {v}" for k, v in cnt.most_common(14)))


if __name__ == "__main__":
    main()
