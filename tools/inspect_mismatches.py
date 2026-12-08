import glob
import json
import os
import sys
import numpy as np

ROOT = '.'
sys.path.insert(0, ROOT)
from slay_next.engine_version import guard
guard()
import sts_rust_engine as E
from tools.sync_parity_real import sync_args

paths = glob.glob('_sts_instances/p*/obsdump.jsonl')
print(f"Checking {len(paths)} dump paths...")

for p in paths:
    with open(p, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            try:
                r = json.loads(line)
                if 'audit-fix' not in r.get('build', ''):
                    continue
                args = sync_args(r)
                obs2 = np.asarray(E.sync_battle_encode(*args), dtype=np.float32)
                obs1 = np.asarray(r['obs'], dtype=np.float32)
                diff = np.abs(obs1 - obs2)
                bad = np.where(diff > 0.02)[0]
                if len(bad) > 0:
                    print(f"\n--- Discrepancy at step={r.get('step')} floor={r.get('floor')} ---")
                    print(f"bad dims: {bad.tolist()}")
                    for d in bad:
                        print(f"  dim {d}: java={obs1[d]:.4f} rust={obs2[d]:.4f}")
                    snap = r.get('snap', {})
                    if any(d in [70, 71, 72] for d in bad):
                        print(f"  deck stats mismatch: relics={r.get('relics')}")
                    if any(256 <= d < 456 for d in bad):
                        print(f"  monsters in snap: {snap.get('monsters')}")

                va = E.sync_battle_valid_actions(*args)
                m1_raw = np.asarray(r['mask'], dtype=np.float32) > 0.5
                if len(m1_raw) == 66:
                    m1 = np.zeros(76, dtype=bool)
                    m1[:65] = m1_raw[:65]
                    m1[75] = m1_raw[65]
                elif len(m1_raw) == 76:
                    m1 = m1_raw
                else:
                    continue
                m2 = np.zeros(76, dtype=bool)
                m2[list(va)] = True
                m2[75] = True
                if not np.array_equal(m1, m2):
                    diff_idx = np.where(m1 != m2)[0]
                    print(f"\n*** Mask Mismatch at step={r.get('step')} floor={r.get('floor')} ***")
                    print(f"diff actions: {diff_idx.tolist()}")
                    for a in diff_idx:
                        print(f"  action {a}: java={m1[a]} rust={m2[a]}")
                    print(f"  hand: {snap.get('hand')}")
                    print(f"  energy: {r.get('energy')}")
                    print(f"  monsters in snap: {snap.get('monsters')}")
            except Exception as ex:
                pass
