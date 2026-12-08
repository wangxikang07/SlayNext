"""Action Mask Parity Test: Compare Java StateEncoder action mask vs Rust engine valid actions.

Validates that for every real-game decision point dumped in obsdump.jsonl,
the 66-dim action mask produced by Java Mod matches the valid actions
produced by sts_rust_engine.sync_battle_valid_actions.
"""
import collections
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INST = os.path.join(ROOT, "_sts_instances")
sys.path.insert(0, ROOT)
from slay_next.engine_version import guard
import sts_rust_engine as E  # noqa: E402
from tools.sync_parity_real import sync_args  # noqa: E402


def main():
    guard()
    paths = sorted(glob.glob(os.path.join(INST, "p*", "obsdump.jsonl")))
    recs = []
    for path in paths:
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                try:
                    recs.append(json.loads(line))
                except Exception:
                    continue

    print(f"[LOAD] Loaded {len(recs)} records from {len(paths)} dumps", flush=True)

    by_build = collections.defaultdict(lambda: {"total": 0, "clean": 0, "diffs": collections.Counter()})
    total_checked = 0
    total_clean = 0
    global_diffs = collections.Counter()
    sample_diffs = []

    for r in recs:
        if "mask" not in r or "snap" not in r:
            continue
        build = r.get("build", "unknown")
        args = sync_args(r)
        try:
            va = E.sync_battle_valid_actions(*args)
        except Exception as e:
            continue

        m_real_raw = np.asarray(r["mask"], dtype=np.float32) > 0.5
        if len(m_real_raw) == 66:
            m_real = np.zeros(76, dtype=bool)
            m_real[:65] = m_real_raw[:65]
            m_real[75] = m_real_raw[65]  # old End Turn (65) -> 75
        elif len(m_real_raw) == 76:
            m_real = m_real_raw
        else:
            continue

        m_sim = np.zeros(76, dtype=bool)
        m_sim[list(va)] = True
        m_sim[75] = True  # End Turn always offered (75 for 76-dim)

        diff_indices = np.where(m_real != m_sim)[0]
        total_checked += 1
        by_build[build]["total"] += 1

        if len(diff_indices) == 0:
            total_clean += 1
            by_build[build]["clean"] += 1
        else:
            for idx in diff_indices:
                global_diffs[idx] += 1
                by_build[build]["diffs"][idx] += 1

            if len(sample_diffs) < 10:
                snap = r.get("snap", {})
                sample_diffs.append({
                    "step": r.get("step"),
                    "floor": r.get("floor"),
                    "build": build,
                    "diffs": [
                        {
                            "action": int(i),
                            "real": bool(m_real[i]),
                            "sim": bool(m_sim[i]),
                        }
                        for i in diff_indices[:5]
                    ],
                    "hand": snap.get("hand", []),
                    "potions": snap.get("potions", []),
                })

    print(f"\n[SUMMARY] Overall: checked={total_checked}, clean={total_clean} "
          f"({100.0 * total_clean / max(1, total_checked):.2f}% parity)", flush=True)

    print("\n[BREAKDOWN BY BUILD]")
    for build, stats in sorted(by_build.items(), key=lambda kv: kv[0]):
        pct = 100.0 * stats["clean"] / max(1, stats["total"])
        top_diff = stats["diffs"].most_common(5)
        print(f"  {build}: {stats['clean']}/{stats['total']} ({pct:.1f}%) top_diffs={top_diff}")

    if global_diffs:
        print("\n[TOP MISMATCHING ACTIONS]")
        for act, cnt in global_diffs.most_common(15):
            desc = ""
            if act < 40:
                desc = f"Card targeted slot {act // 4} tgt {act % 4}"
            elif act < 50:
                desc = f"Card non-targeted slot {act - 40}"
            elif act < 75:
                desc = f"Potion slot {(act - 50) // 5} tgt {(act - 50) % 5}"
            else:
                desc = "End Turn"
            print(f"  Action {act:2d} ({desc:30s}): {cnt:5d} mismatches")

    if sample_diffs:
        print("\n[SAMPLE MISMATCH DETAILS]")
        for s in sample_diffs[:5]:
            print(f"  Step {s['step']} (Floor {s['floor']}, {s['build']}):")
            print(f"    Hand: {s['hand']}")
            print(f"    Potions: {s['potions']}")
            print(f"    Diffs: {s['diffs']}")


if __name__ == "__main__":
    main()
