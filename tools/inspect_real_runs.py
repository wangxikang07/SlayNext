import glob, json, os

files = []
for rd in glob.glob(os.path.join('_sts_instances', 'p*', 'runs', 'IRONCLAD', '*.run')):
    files.append((os.path.getmtime(rd), rd))
files.sort(reverse=True)
runs = []
for _mt, rd in files:
    try:
        d = json.load(open(rd, encoding='utf-8', errors='ignore'))
    except:
        continue
    if d.get('floor_reached', 0) > 1:
        runs.append((_mt, d))

print(f"Total runs found: {len(runs)}")

# The last two gate batches:
# The most recent 25 runs (Pure):
pure_runs = [d for _mt, d in runs[:25]]
pure_floors = [d['floor_reached'] for d in pure_runs]
print(f"Pure (0..25): Avg = {sum(pure_floors)/25:.2f}, Act1 Clear = {sum(f >= 17 for f in pure_floors)/25*100:.1f}%")

search_runs = [d for _mt, d in runs[25:50]]
search_floors = [d['floor_reached'] for d in search_runs]
print(f"Search (25..50): Avg = {sum(search_floors)/25:.2f}, Act1 Clear = {sum(f >= 17 for f in search_floors)/25*100:.1f}%, Act2 Clear = {sum(f >= 34 for f in search_floors)/25*100:.1f}%")

print("\n--- Search Runs Detailed Breakdown ---")
for i, d in enumerate(search_runs):
    fl = d['floor_reached']
    kb = d.get('killed_by', 'VICTORY')
    hp_loss_list = [f"{e.get('enemies','?')}:{e.get('damage',0)}" for e in d.get('damage_taken', [])]
    # Print act 2 damage
    act2_dmg = [f"{e.get('floor',0)}:{e.get('enemies','?')}({e.get('damage',0)}dmg)" for e in d.get('damage_taken', []) if 17 <= e.get('floor',0) <= 33]
    print(f"[{i+1:2d}] Floor {fl:2d} | Killed by: {kb:20s} | Act 2 Fights: {' | '.join(act2_dmg)}")
