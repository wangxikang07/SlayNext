import glob
import os
import json

runs = sorted(glob.glob("_sts_instances/p*/runs/IRONCLAD/*.run"), key=os.path.getmtime)[-17:]
for idx in [0, 1, 2, 3, 4, 11]: # 11 is the victory run
    r = runs[idx]
    with open(r, "r", encoding="utf-8", errors="ignore") as f:
        d = json.load(f)
    print("=" * 70)
    print(f"Run #{idx+1} (Floor {d.get('floor_reached')}, Vic: {d.get('victory')}, Killer: {d.get('killed_by')}):")
    print("Card choices:")
    for c in d.get("card_choices", []):
        fl = c.get("floor")
        picked = c.get("picked")
        not_picked = c.get("not_picked")
        print(f"  F{fl:2d}: picked {picked:<20} | not_picked: {not_picked}")
