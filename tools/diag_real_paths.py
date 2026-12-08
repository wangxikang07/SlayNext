import glob
import json
from collections import defaultdict, Counter

def analyze_real_paths():
    all_runs = []
    for inst in range(1, 6):
        pattern = f"_sts_instances/p{inst}/runs/IRONCLAD/*.run"
        for f in glob.glob(pattern):
            try:
                with open(f, 'r', encoding='utf-8') as fh:
                    data = json.load(fh)
                    ts = data.get('timestamp', 0)
                    all_runs.append((ts, f, data))
            except Exception:
                pass

    all_runs.sort(key=lambda x: x[0])
    search_runs = [r for r in all_runs if 1790945000 <= r[0] <= 1790947600]
    if not search_runs:
        search_runs = [r for r in all_runs if r[0] <= 1790947600][-24:]

    print(f"Analyzing {len(search_runs)} real search runs...")

    act1_room_counts = defaultdict(int)
    act1_event_damage = defaultdict(int)
    act1_events = Counter()
    act1_rests = 0
    act1_smiths = 0
    total_act1_combat_dmg = []
    total_act1_event_dmg = []

    for _, _, d in search_runs:
        path = d.get('path_per_floor', [])
        # Act 1 floors: indices 0 to 14 (floors 1 to 15)
        act1_path = path[:15]
        for r in act1_path:
            act1_room_counts[r] += 1

        # Campfire stats
        c_rest = d.get('campfire_rested', 0)
        c_upg = d.get('campfire_upgraded', 0)
        # Check campfires specifically in act 1
        # From campfire_choices
        c_choices = d.get('campfire_choices', [])
        for c in c_choices:
            fl = c.get('floor', 0)
            key = c.get('key', '')
            if fl <= 16:
                if key == 'REST':
                    act1_rests += 1
                elif key == 'SMITH':
                    act1_smiths += 1

        # Combat damage in Act 1
        combats = d.get('damage_taken', [])
        run_act1_c_dmg = sum(c.get('damage', 0) for c in combats if c.get('floor', 0) <= 16)
        total_act1_combat_dmg.append(run_act1_c_dmg)

        # Event damage in Act 1
        events = d.get('event_choices', [])
        run_act1_e_dmg = 0
        for ev in events:
            fl = ev.get('floor', 0)
            if fl <= 16:
                ev_name = ev.get('event_name', 'Unknown')
                dmg = ev.get('damage_taken', 0)
                run_act1_e_dmg += dmg
                act1_events[ev_name] += 1
                act1_event_damage[ev_name] += dmg
        total_act1_event_dmg.append(run_act1_e_dmg)

    n = len(search_runs)
    print("\n=== Real Act 1 Rooms per Run (avg) ===")
    for r, count in sorted(act1_room_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  Room '{r}': {count / n:.2f} per run (total {count})")

    print("\n=== Real Act 1 Campfire Decisions (Floors 1-16) ===")
    print(f"  REST  in Act 1: {act1_rests} ({act1_rests / n:.2f} per run)")
    print(f"  SMITH in Act 1: {act1_smiths} ({act1_smiths / n:.2f} per run)")

    print("\n=== Real Act 1 Damage Breakdown (Floors 1-16) ===")
    avg_c_dmg = sum(total_act1_combat_dmg) / n
    avg_e_dmg = sum(total_act1_event_dmg) / n
    print(f"  Avg Combat Damage Taken: {avg_c_dmg:.1f} HP")
    print(f"  Avg Event Damage Taken:  {avg_e_dmg:.1f} HP")
    print(f"  Total Damage Taken in Act 1: {avg_c_dmg + avg_e_dmg:.1f} HP")

    print("\n=== Events Encountered in Act 1 ===")
    for ev, cnt in act1_events.most_common():
        dmg = act1_event_damage[ev]
        print(f"  {ev:30s} | Encounters: {cnt:2d} | Total Dmg: {dmg:3d} (avg {dmg/cnt:.1f})")

if __name__ == '__main__':
    analyze_real_paths()
