import glob
import json
import os
import sys
import torch

ROOT = r'c:\made_in_AI\slay'
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'slay_next'))
from slay_next.engine_version import guard

import sts_rust_engine
from slay_next.models.entity_transformer import EntityTransformer

def test_hexaghost():
    # Find a run that fought Hexaghost
    target_run = None
    for inst in range(1, 6):
        pattern = f"_sts_instances/p{inst}/runs/IRONCLAD/*.run"
        for f in glob.glob(pattern):
            try:
                with open(f, 'r', encoding='utf-8') as fh:
                    d = json.load(fh)
                    combats = d.get('damage_taken', [])
                    for c in combats:
                        if c.get('enemies') == 'Hexaghost':
                            target_run = (f, d, c)
                            break
            except Exception:
                pass
            if target_run: break
        if target_run: break

    if not target_run:
        print("No Hexaghost combat found in runs!")
        return

    f, run_data, h_combat = target_run
    print(f"Found Hexaghost fight from {f}:")
    print(f"  Turns: {h_combat.get('turns')}, Damage taken: {h_combat.get('damage')}, Floor: {h_combat.get('floor')}")
    print(f"  Master deck size: {len(run_data.get('master_deck', []))}")
    print(f"  Cards: {run_data.get('master_deck')}")
    print(f"  Relics: {run_data.get('relics')}")

if __name__ == '__main__':
    guard()
    test_hexaghost()
