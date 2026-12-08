import glob
import json
import os

INST = r"C:\made_in_AI\slay\_sts_instances"
files = sorted(glob.glob(os.path.join(INST, "p*", "runs", "IRONCLAD", "*.run")), key=os.path.getmtime, reverse=True)[:50]

print(f"Checking latest {len(files)} runs...")
collector_runs = []
champ_runs = []

for f in files:
    try:
        d = json.load(open(f, encoding="utf-8", errors="ignore"))
    except Exception:
        continue
    kb = d.get("killed_by")
    if kb in ("Collector", "The Collector"):
        collector_runs.append((f, d))
    elif kb in ("Champ", "The Champ"):
        champ_runs.append((f, d))

print(f"\n--- Collector Deaths ({len(collector_runs)}) ---")
for f, d in collector_runs:
    print(f"File: {os.path.basename(f)}")
    print(f"  Floor reached: {d.get('floor_reached')}")
    print(f"  Potions floor usage: {d.get('potions_floor_usage')}")
    print(f"  Potions floor spawned: {d.get('potions_floor_spawned')}")
    print(f"  Damage taken at floor 33: {[dt for dt in d.get('damage_taken', []) if dt.get('floor') == 33]}")
    print(f"  Current deck size: {len(d.get('master_deck', []))}")
    print(f"  Relics: {d.get('relics')}")

print(f"\n--- Champ Deaths ({len(champ_runs)}) ---")
for f, d in champ_runs:
    print(f"File: {os.path.basename(f)}")
    print(f"  Floor reached: {d.get('floor_reached')}")
    print(f"  Potions floor usage: {d.get('potions_floor_usage')}")
    print(f"  Damage taken at floor 33: {[dt for dt in d.get('damage_taken', []) if dt.get('floor') == 33]}")
