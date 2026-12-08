#!/usr/bin/env python3
"""Turn a champion-deck pool into an Act-4 loadout pool, so the heart rate can be
measured on the policy's OWN decks instead of a harvested snapshot.

`champion_decks.json` records every run that reached floor >= 35 (plus, since
2026-10-18, its floor and win flag). The interesting subset is the decks that
actually cleared the Act-3 boss, because those are the ones that would enter Act
4 in a real run. Entering Act 4 is at FULL HP (the real game heals on every act
transition), so the emitted loadouts use hp = max_hp.

Usage
  .venv\\Scripts\\python.exe tools/own_deck_heart_pool.py --pool scratch/deck4/champion_decks.json \\
      --min-floor 50 --out data/own_decks_act3clear.pt
  .venv\\Scripts\\python.exe tools/eval_act4_heart.py --games 36 --workers 12 --deck champion \\
      --loadout-pool data/own_decks_act3clear.pt --full-heal
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Champion pool -> Act-4 loadout pool")
    ap.add_argument("--pool", default=os.path.join(ROOT, "scratch/deck4/champion_decks.json"))
    ap.add_argument("--min-floor", type=int, default=50,
                    help="keep decks whose run reached this floor (50 = cleared the Act-3 boss)")
    ap.add_argument("--max-floor", type=int, default=0,
                    help="keep decks whose run reached at most this floor (0 = no cap). "
                         "Use 34..50 to harvest MID-GAME decks for the act-3 entry curriculum: "
                         "those are real Act-3 entries, not end-of-Act-3 decks.")
    ap.add_argument("--min-cards", type=int, default=15)
    ap.add_argument("--max", type=int, default=0, help="cap the number of loadouts kept (0 = all)")
    ap.add_argument("--out", default=os.path.join(ROOT, "data/own_decks_act3clear.pt"))
    args = ap.parse_args()

    with open(args.pool, encoding="utf-8") as f:
        data = json.load(f)
    entries = []
    for e in data.get("champions", []):
        if isinstance(e, list):          # legacy format 1: deck only
            e = {"deck": e}
        if not isinstance(e, dict):
            continue
        deck = e.get("deck") or []
        if len(deck) < args.min_cards:
            continue
        floor = int(e.get("floor", 0) or 0)
        if floor < args.min_floor:
            continue
        if args.max_floor and floor > args.max_floor:
            continue
        max_hp = int(e.get("max_hp") or 80)
        entries.append({
            "seed": 0,
            "floor": floor,
            "relics": list(e.get("relics") or []),
            "max_hp": max_hp,
            "hp": max_hp,                # Act-4 entry is at full HP
            "gold": int(e.get("gold") or 0),
            "deck": list(deck),
            "source": "champion_pool",
        })
    if args.max:
        entries = entries[:args.max]
    if not entries:
        print(f"[OWN-DECKS] no entry with floor >= {args.min_floor} in {args.pool}")
        print("[OWN-DECKS] (floor is recorded from 2026-10-18 on; older pools have no floor field)")
        return
    torch.save({"loadouts": entries,
                "meta": {"source": args.pool, "min_floor": args.min_floor,
                         "note": "policy's own Act-3-clear decks, Act-4 entry at full HP"}},
               args.out)
    floors = [e["floor"] for e in entries]
    relics = [len(e["relics"]) for e in entries]
    decks = [len(e["deck"]) for e in entries]
    print(f"[OWN-DECKS] {len(entries)} loadouts (floor {min(floors)}..{max(floors)}, "
          f"mean relics {sum(relics)/len(relics):.1f}, mean deck {sum(decks)/len(decks):.1f}) -> {args.out}")


if __name__ == "__main__":
    main()
