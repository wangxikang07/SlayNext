import glob
import os
import time
import json

cutoff = time.time() - 4000
runs = [f for f in glob.glob("_sts_instances/p*/runs/IRONCLAD/*.run") if os.path.getmtime(f) > cutoff]
print(f"Total runs found in last ~1 hour: {len(runs)}")
runs.sort(key=os.path.getmtime)

outcomes = []
for r in runs:
    with open(r, "r", encoding="utf-8", errors="ignore") as f:
        d = json.load(f)
    t = time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(r)))
    fl = d.get("floor_reached", 0)
    vic = d.get("victory", False)
    killer = d.get("killed_by", "Victory" if vic else "Unknown")
    deck = d.get("master_deck", [])
    relics = d.get("relics", [])
    score = d.get("score", 0)
    outcomes.append({
        "time": t, "file": r, "floor": fl, "victory": vic, "killer": killer,
        "deck_len": len(deck), "deck": deck, "relics": relics, "score": score,
        "damage_taken": d.get("damage_taken", []),
        "card_choices": d.get("card_choices", []),
        "relics_obtained": d.get("relics_obtained", []),
        "campfire_choices": d.get("campfire_choices", []),
    })
    print(f"{t} | Floor {fl:2d} | {'VICTORY' if vic else f'Defeat by {killer}':<24} | Deck {len(deck):2d} | Relics {len(relics):2d} | Score {score:3d}")

print("\n--- Summary Statistics ---")
floors = [x["floor"] for x in outcomes]
if floors:
    print(f"Count: {len(floors)}")
    print(f"Average Floor: {sum(floors)/len(floors):.2f}")
    print(f"Act 1 Reach: {sum(1 for f in floors if f >= 16)}/{len(floors)} ({sum(1 for f in floors if f >= 16)/len(floors)*100:.1f}%)")
    print(f"Act 1 Clear: {sum(1 for f in floors if f >= 17)}/{len(floors)} ({sum(1 for f in floors if f >= 17)/len(floors)*100:.1f}%)")
    print(f"Act 2 Reach: {sum(1 for f in floors if f >= 33)}/{len(floors)} ({sum(1 for f in floors if f >= 33)/len(floors)*100:.1f}%)")
    print(f"Act 2 Clear: {sum(1 for f in floors if f >= 34)}/{len(floors)} ({sum(1 for f in floors if f >= 34)/len(floors)*100:.1f}%)")
    print(f"Act 3 Reach: {sum(1 for f in floors if f >= 50)}/{len(floors)} ({sum(1 for f in floors if f >= 50)/len(floors)*100:.1f}%)")
    print(f"Act 3 Clear / Win: {sum(1 for x in outcomes if x['victory'] or x['floor'] >= 51)}/{len(floors)} ({sum(1 for x in outcomes if x['victory'] or x['floor'] >= 51)/len(floors)*100:.1f}%)")

from collections import Counter
killers = Counter(x["killer"] for x in outcomes)
print(f"Killers: {dict(killers.most_common())}")
