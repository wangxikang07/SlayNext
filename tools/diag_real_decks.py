import os
import glob
import json
from collections import Counter

def analyze_real_decks():
    all_runs = []
    for inst in range(1, 6):
        pattern = f"_sts_instances/p{inst}/runs/IRONCLAD/*.run"
        for f in glob.glob(pattern):
            try:
                with open(f, 'r', encoding='utf-8') as fh:
                    data = json.load(fh)
                    ts = data.get('timestamp', 0)
                    all_runs.append((ts, f, data))
            except Exception as e:
                pass

    all_runs.sort(key=lambda x: x[0])
    # Oct 2 search batch
    search_runs = [r for r in all_runs if 1790945000 <= r[0] <= 1790947600]
    print(f"Total search runs: {len(search_runs)}")

    all_cards = []
    deck_sizes = []
    floors = []

    for _, f, d in search_runs:
        deck = d.get('master_deck', [])
        fl = d.get('floor_reached', 0)
        floors.append(fl)
        deck_sizes.append(len(deck))
        all_cards.extend(deck)
        # Show sample deck for runs reaching Act 2 or dying in Act 2
        if 20 <= fl <= 35:
            print(f"\nRun floor {fl} (killed by {d.get('killed_by')}): {len(deck)} cards")
            counts = Counter(deck)
            top = [f"{c}:{cnt}" for c, cnt in counts.most_common(12)]
            print("  Top cards:", ", ".join(top))

    print("\n=== Most Picked Cards Across All 24 Real Search Games ===")
    counts = Counter(all_cards)
    for c, cnt in counts.most_common(25):
        print(f"  {c:25s}: {cnt}")

    print(f"\nAverage deck size: {sum(deck_sizes)/len(deck_sizes):.1f}")

if __name__ == '__main__':
    analyze_real_decks()
