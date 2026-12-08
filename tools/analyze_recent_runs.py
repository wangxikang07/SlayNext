import glob
import json
import os

inst = r"C:\made_in_AI\slay\_sts_instances"
files = []
for rd in glob.glob(os.path.join(inst, "p*", "runs", "IRONCLAD", "*.run")):
    files.append((os.path.getmtime(rd), rd))
files.sort(reverse=True)

runs = []
for mt, rd in files[:25]:
    try:
        d = json.load(open(rd, encoding="utf-8", errors="ignore"))
        runs.append((rd, d))
    except Exception as e:
        pass

print(f"Loaded {len(runs)} latest runs:")
floors = []
for i, (path, r) in enumerate(runs):
    floor = r.get("floor_reached", 0)
    floors.append(floor)
    killer = r.get("killed_by", "VICTORY" if r.get("victory", False) else "UNKNOWN")
    dt = r.get("damage_taken", [])
    summary = ", ".join([f"{x.get('enemies', '')} (f{x.get('floor', '')}: -{x.get('damage', 0)})" for x in dt[-3:]])
    print(f"Run {i+1:02d}: Floor {floor:02d} | Killed by: {killer:15s} | Last combats: {summary}")

print(f"\nAverage floor: {sum(floors)/len(floors):.2f}")
