import glob
import json
import os

files = sorted(glob.glob('_sts_instances/p*/runs/IRONCLAD/*.run'), key=os.path.getmtime, reverse=True)

print("=== REAL RUNS INSPECTION (latest 50) ===")
for mode_name, batch in [("Latest 25 (Pure)", files[:25]), ("Previous 25 (Search)", files[25:50])]:
    print(f"\n--- {mode_name} ---")
    died_16 = 0
    cleared_1 = 0
    died_early = 0
    for f in batch:
        d = json.load(open(f, encoding='utf-8', errors='ignore'))
        fl = d.get('floor_reached', 0)
        kb = d.get('killed_by', 'VICTORY' if d.get('victory') else 'UNKNOWN')
        if fl < 16:
            died_early += 1
            print(f"Early death: floor {fl} by {kb}")
        elif fl == 16:
            died_16 += 1
            ch = d.get('current_hp_per_floor', [])
            mh = d.get('max_hp_per_floor', [])
            dmg = d.get('damage_taken', [])
            boss_info = dmg[-1] if dmg else {}
            turns = boss_info.get('turns', '?')
            damage = boss_info.get('damage', '?')
            entering_hp = ch[-2] if len(ch) >= 2 else '?'
            max_hp = mh[-2] if len(mh) >= 2 else '?'
            cfs = d.get('campfire_choices', [])
            last_cf = cfs[-1] if cfs else {}
            deck = d.get('master_deck', [])
            print(f"Boss death: floor 16 by {kb}, entering HP={entering_hp}/{max_hp}, campfire={last_cf.get('key')}, deck_len={len(deck)}, turns={turns}, boss dealt={damage}")
        else:
            cleared_1 += 1
    print(f"Summary: early died={died_early}, floor 16 died={died_16}, act 1 cleared={cleared_1}")
