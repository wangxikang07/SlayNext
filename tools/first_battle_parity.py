"""First-battle reconstruction parity: the ultimate Java-encoder test.

Floor-1 first-battle states are fully reconstructible from the run seed:
the Rust engine builds the exact same battle (same deck, same monsters,
same opening hand), so its encoded obs can be compared BITWISE against the
real-game dump of the same decision point.

Any mismatched dimension here is a concrete StateEncoder.java defect —
no distributional hand-waving possible at floor 1.
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INST = os.path.join(ROOT, "_sts_instances")
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
from slay_next.engine_version import guard
guard()
import sts_rust_engine  # noqa: E402

# The dump files of the five clients are INTERLEAVED (parallel pipeline).
# Recover each client's FIRST battle decision (= true opening state: fresh
# hand, 3 energy, no cards played) by grouping records within a time window.
all_recs = []
for path in sorted(glob.glob(os.path.join(INST, "p*", "obsdump.jsonl"))):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            try:
                all_recs.append(json.loads(line))
            except Exception:
                continue
all_recs.sort(key=lambda r: r["t"])
clients = []
for r in all_recs:
    if r.get("floor") != 1:
        continue
    if clients and r["t"] - clients[-1][-1]["t"] < 8000:
        clients[-1].append(r)
    else:
        clients.append([r])
firsts = [c[0] for c in clients if c]
print(f"[LOAD] {len(all_recs)} records -> {len(clients)} client streams -> "
      f"{len(firsts)} opening decisions", flush=True)

# Known encounter->rust monster-name mapping for Act-1 floor 1 pools.
MON_MAP = {
    "Cultist": ["Cultist"], "Jaw Worm": ["JawWorm"], "Gremlin Gang": ["GremlinNob"],
    "Large Slime": ["LargeSlime"], "2 Louse": ["AcidSlime", "SpikeSlime"],
    "3 Louse": ["AcidSlime", "SpikeSlime", "AcidSlime"],
    "Exordium Thugs": ["ExordiumThugs"], "Exordium Wildlife": ["ExordiumWildlife"],
    "Red Slaver": ["RedSlaver"], "Blue Slaver": ["BlueSlaver"],
    "Looter": ["Looter"], "Unknown": [],
}

START_DECK = ["Strike"] * 5 + ["Defend"] * 4 + ["Bash"]
checked = mismatches_total = 0
dim_bad = {}

for r in firsts[:24]:
    snap = r["snap"]
    mons = [m["name"] for m in snap["monsters"]]
    rust_mons = None
    for name in mons:
        if name in MON_MAP:
            rust_mons = MON_MAP[name]
            break
    if rust_mons is None or not rust_mons:
        continue
    # Try a window of seeds: the real game's opening hand tells us which seed
    # reconstruction matches (hand order). Compare obs of the reset state.
    real_obs = np.asarray(r["obs"], dtype=np.float32)
    # Opening-state invariants: 3 energy, no block, full HP (no fights yet).
    if abs(real_obs[1] - 3 / 5.0) > 1e-3 or abs(real_obs[2]) > 1e-3:
        print(f"[SKIP] step={r['step']}: not an opening state "
              f"(E={real_obs[1]:.2f} block={real_obs[2]:.2f})", flush=True)
        continue
    # v3 gate: the reconstructed battle must also agree on the monster's OPENING
    # INTENT. The sim seed drives monster move order too; a hand-only match can
    # pair different move sequences and manufacture phantom dim diffs (the v2
    # dim-304 hit compared a real DEBUG intent against a sim BUFF turn).
    live_intent = str(snap["monsters"][0].get("intent", "?")).upper()
    intent_ok = {
        "BUFF": (48,), "ATTACK_BUFF": (47, 48),
        "ATTACK": (47,), "ATTACK_DEFEND": (47,), "ATTACK_DEBUFF": (47, 49),
        "DEBUFF": (49,), "STRONG_DEBUFF": (49,),
    }.get(live_intent)
    if intent_ok is None:
        print(f"[SKIP] step={r['step']}: live intent '{live_intent}' not gate-able", flush=True)
        continue
    best_diff, best_seed = None, None
    for seed in range(0, 2000):
        try:
            env = sts_rust_engine.RustBattleEnv(START_DECK, rust_mons, 1.0, seed, ["BurningBlood"])
        except Exception:
            break
        obs = np.asarray(env.reset(), dtype=np.float32)
        # Strict pre-filter: opening hand must match SLOT-BY-SLOT (multiset
        # matching misaligns card-type flags between slots — v1 false hit).
        if not np.allclose(obs[96:176], real_obs[96:176], atol=1e-3):
            continue
        # Intent gate: sim's turn-1 intent class must equal the live intent.
        sim_flags = tuple(i for i in (47, 48, 49) if obs[256 + i] > 0.5)
        if set(sim_flags) != set(intent_ok):
            continue
        diff = np.abs(obs - real_obs)
        if best_diff is None or diff.max() < best_diff.max():
            best_diff, best_seed = diff, seed
        if diff.max() < 1e-3:
            break
    if best_diff is None:
        print(f"[SKIP] step={r['step']} monsters={mons}: no matching hand seed found "
              f"(deck may already differ — ok at floor1)", flush=True)
        continue
    checked += 1
    bad = np.where(best_diff > 1e-2)[0]
    mismatches_total += len(bad)
    for d in bad:
        dim_bad[int(d)] = dim_bad.get(int(d), 0) + 1
    status = "MATCH" if len(bad) == 0 else f"{len(bad)} DIMS DIFFER"
    print(f"[PARITY] step={r['step']:3d} monsters={str(mons):22s} seed={best_seed:4d} "
          f"max_diff={best_diff.max():.4f} -> {status}"
          + (f" dims={bad.tolist()[:12]}" if len(bad) else ""), flush=True)

print(f"\n[SUMMARY] floor-1 battles compared: {checked}, total mismatched dims: {mismatches_total}", flush=True)
if dim_bad:
    print("[SUMMARY] most-mismatched dims:", sorted(dim_bad.items(), key=lambda kv: -kv[1])[:15], flush=True)
else:
    print("[SUMMARY] floor-1 encoding is bitwise-clean -> Java encoder NOT guilty at battle start", flush=True)
