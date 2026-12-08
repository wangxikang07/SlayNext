import os
import glob
import json

def inspect_death_runs():
    all_runs = []
    for inst in range(1, 6):
        pattern = f"_sts_instances/p{inst}/runs/IRONCLAD/*.run"
        for f in glob.glob(pattern):
            try:
                with open(f, 'r', encoding='utf-8') as fh:
                    d = json.load(fh)
                    ts = d.get('timestamp', 0)
                    all_runs.append((ts, f, d))
            except:
                pass
    all_runs.sort(key=lambda x: x[0])
    search_runs = [r for r in all_runs if 1790945000 <= r[0] <= 1790947600]

    for _, f, d in search_runs:
        kb = d.get('killed_by', '')
        fl = d.get('floor_reached', 0)
        if 'Champ' in kb or 'Automaton' in kb or fl == 33:
            print(f"\n=======================================================")
            print(f"Run {os.path.basename(f)}: Floor {fl}, Killed By: {kb}")
            print(f"Deck ({len(d.get('master_deck', []))}): {d.get('master_deck', [])}")
            print(f"Campfire choices: {d.get('campfire_choices', [])}")
            print("Damage taken by floor:")
            for dt in d.get('damage_taken', []):
                print(f"  Fl {dt.get('floor'):2d} [{dt.get('enemies'):25s}]: took {dt.get('damage'):2d} dmg in {dt.get('turns'):2d} turns")

if __name__ == '__main__':
    inspect_death_runs()
