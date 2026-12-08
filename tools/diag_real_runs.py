import os
import glob
import json
from collections import defaultdict

def analyze_real_runs():
    all_runs = []
    for inst in range(1, 6):
        pattern = f"_sts_instances/p{inst}/runs/IRONCLAD/*.run"
        for f in glob.glob(pattern):
            try:
                with open(f, 'r', encoding='utf-8') as fh:
                    data = json.load(fh)
                    ts = data.get('timestamp', 0)
                    # Oct 2 20:45 to 21:28 (search batch)
                    # 1790945000 to 1790947600 approximately
                    all_runs.append((ts, f, data))
            except Exception as e:
                pass

    all_runs.sort(key=lambda x: x[0])
    
    # Filter the search batch from Oct 2
    # Search batch had 25 games, avg_floor=29.16
    search_runs = [r for r in all_runs if 1790945000 <= r[0] <= 1790947600]
    print(f"Found {len(search_runs)} search runs from Oct 2 batch!")
    
    if not search_runs:
        print("Fallback: showing latest 25 runs before 1790947600")
        search_runs = [r for r in all_runs if r[0] <= 1790947600][-25:]
        print(f"Selected {len(search_runs)} runs")

    avg_floor = sum(r[2].get('floor_reached', 0) for r in search_runs) / len(search_runs)
    print(f"Batch Avg Floor: {avg_floor:.2f}")

    # Aggregate damage taken by enemies across all runs
    enemy_damage = defaultdict(list)
    enemy_turns = defaultdict(list)
    enemy_encounters = defaultdict(int)

    for _, _, d in search_runs:
        dmg_list = d.get('damage_taken', [])
        for entry in dmg_list:
            enemies = entry.get('enemies', 'Unknown')
            dmg = entry.get('damage', 0)
            turns = entry.get('turns', 0)
            fl = entry.get('floor', 0)
            enemy_damage[enemies].append((fl, dmg, turns))
            enemy_turns[enemies].append(turns)
            enemy_encounters[enemies] += 1

    print("\n=== Real Search Batch: Combat Damage & Turns by Encounter ===")
    for enemy, enc_list in sorted(enemy_damage.items(), key=lambda x: len(x[1]), reverse=True):
        count = len(enc_list)
        avg_dmg = sum(x[1] for x in enc_list) / count
        avg_turns = sum(x[2] for x in enc_list) / count
        max_dmg = max(x[1] for x in enc_list)
        floors = [x[0] for x in enc_list]
        print(f"{enemy:32s} | Encounters: {count:2d} | Avg Turns: {avg_turns:.1f} | Avg Dmg: {avg_dmg:.1f} | Max Dmg: {max_dmg:2d} | Floors: {min(floors)}-{max(floors)}")

    # Check deaths
    deaths = defaultdict(int)
    for _, _, d in search_runs:
        if not d.get('victory', False):
            kb = d.get('killed_by', 'Unknown')
            fl = d.get('floor_reached', 0)
            deaths[f"{kb} (fl {fl})"] += 1
    print("\n=== Deaths by Killer ===")
    for k, v in sorted(deaths.items(), key=lambda x: x[1], reverse=True):
        print(f"  {k:35s}: {v}")

if __name__ == '__main__':
    analyze_real_runs()
