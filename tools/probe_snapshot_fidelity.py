"""Measure how much of the live fight survives the snapshot -> engine round trip.

The mod serialises the fight as JSON, the engine parses it back into a Game, and
search then reasons about *that* reconstruction. Every "search does not help in
the real game" hypothesis reduces to this one question, so measure it:

    engine.encode_snapshot_json(json).obs  vs  the Java obs for the same decision

Both are 460-dimensional views of the same instant, so the diff is the handoff
error, dimension by dimension. Needs dumps produced with -Dstsai.obsdump=1
(snapdump.jsonl + obsdump.jsonl).

  .venv/Scripts/python.exe tools/probe_snapshot_fidelity.py --build ep9-41dbg
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# A freshly built .pyd can be locked by another process (Windows) while the six
# canonical copies are being synced; allow a one-off override so this probe can
# still run against the new build.
sys.path.insert(0, ROOT)
_override = os.environ.get("STS_ENGINE_PYD", "")
if _override:
    sys.path.insert(0, _override)

from slay_next.engine_version import guard  # noqa: E402

guard()

# Known feature blocks of the real-game 460-dim encoder (docs/STATE.md).
BLOCKS = [
    (0, 14, "player"),
    (14, 234, "deck"),
    (234, 256, "hand window"),
    (256, 300, "monsters"),
    (300, 340, "relics"),
    (340, 400, "intents/powers"),
    (400, 460, "context"),
]


def load_jsonl(path, build):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if build in str(rec.get("build", "")):
                out.append(rec)
    return out


def pair(snaps, obss, window_ms):
    obss = sorted(obss, key=lambda r: r.get("t", 0))
    used = set()
    pairs = []
    for s in sorted(snaps, key=lambda r: r.get("t", 0)):
        best, best_dt = None, None
        for i, o in enumerate(obss):
            if i in used:
                continue
            dt = abs(o.get("t", 0) - s.get("t", 0))
            if best_dt is None or dt < best_dt:
                best, best_dt = i, dt
        if best is not None and best_dt is not None and best_dt <= window_ms:
            used.add(best)
            pairs.append((s, obss[best]))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--instances", default="p1,p2,p3,p4,p5")
    ap.add_argument("--build", default="ep9-41dbg")
    ap.add_argument("--window-ms", type=float, default=500.0)
    ap.add_argument("--vocab", default=os.path.join(ROOT, "mod/src/main/resources/macro_obs_cards.json"))
    ap.add_argument("--detail", type=int, default=0,
                    help="print the dim-by-dim diff for the N worst decisions")
    args = ap.parse_args()

    import sts_rust_engine as E
    if not hasattr(E, "encode_snapshot_json"):
        print("[FIDELITY] this .pyd predates encode_snapshot_json; rebuild the engine")
        return 2

    snaps, obss = [], []
    for name in args.instances.split(","):
        d = os.path.join(ROOT, "_sts_instances", name.strip())
        snaps += load_jsonl(os.path.join(d, "snapdump.jsonl"), args.build)
        obss += load_jsonl(os.path.join(d, "obsdump.jsonl"), args.build)

    pairs = pair(snaps, obss, args.window_ms)
    print(f"[FIDELITY] snapshots={len(snaps)} obs={len(obss)} paired={len(pairs)} build~{args.build}")
    if not pairs:
        print("[FIDELITY] nothing paired; is -Dstsai.obsdump=1 set?")
        return 1

    exact = 0
    stats = []          # (worst_diff, ndiff, act, floor, monsters, player)
    dim_hits = {}
    for snap, obs in pairs:
        j_obs = obs.get("obs") or []
        if len(j_obs) != 460:
            continue
        try:
            rec = E.encode_snapshot_json(json.dumps(snap["json"]))
        except Exception as exc:
            print(f"  [SKIP] engine rejected a snapshot: {str(exc)[:80]}")
            continue
        e_obs = rec["obs"]
        diff = [(abs(e_obs[i] - j_obs[i]), i) for i in range(460)]
        worst, worst_dim = max(diff)
        ndiff = sum(1 for d, _ in diff if d > 1e-4)
        if ndiff == 0:
            exact += 1
        for d, i in diff:
            if d > 1e-4:
                dim_hits[i] = dim_hits.get(i, 0) + 1
        stats.append((worst, ndiff, snap["json"].get("act"), snap["json"].get("floor"),
                      [(m["name"], m["hp"], m["alive"]) for m in rec["monsters"]],
                      rec["player_hp"], rec["player_energy"], len(rec["hand"])))

    n = len(stats)
    if not n:
        print("[FIDELITY] no comparable pairs")
        return 1
    stats.sort(key=lambda r: -r[0])
    print(f"\n=== {n} decisions, {exact} bit-identical ({100.0*exact/n:.1f}%) ===")
    print("worst 12 decisions:")
    for worst, ndiff, act, floor, mons, hp, en, hand in stats[:12]:
        print(f"  maxdiff {worst:8.4f}  dims>1e-4 {ndiff:3d}  act={act} floor={floor} "
              f"hp={hp} energy={en} hand={hand} monsters={mons}")

    if args.detail:
        print(f"\n=== dim-by-dim diff for the {min(args.detail, n)} worst decisions ===")
        for snap, obs in sorted(pairs, key=lambda p: 0)[:0]:
            pass
        worst_pairs = []
        for snap, obs in pairs:
            j_obs = obs.get("obs") or []
            if len(j_obs) != 460:
                continue
            try:
                rec = E.encode_snapshot_json(json.dumps(snap["json"]))
            except Exception:
                continue
            e_obs = rec["obs"]
            diff = [(abs(e_obs[i] - j_obs[i]), i) for i in range(460)]
            worst_pairs.append((max(diff)[0], diff, snap, rec))
        worst_pairs.sort(key=lambda t: -t[0])
        for worst, diff, snap, rec in worst_pairs[:args.detail]:
            g = snap["json"]
            print(f"\n-- act={g.get('act')} floor={g.get('floor')} encounter={g.get('encounter_name')} "
                  f"maxdiff={worst:.4f} hp={rec['player_hp']} energy={rec['player_energy']} "
                  f"hand={rec['hand']} monsters={[(m['name'], m['hp'], m['intent_dmg'], m['intent_hits']) for m in rec['monsters']]}")
            bad = sorted(diff, key=lambda t: -t[0])[:20]
            for d, i in bad:
                if d <= 1e-4:
                    break
                blk = next((name for lo, hi, name in BLOCKS if lo <= i < hi), "?")
                print(f"     dim {i:3d} ({blk:12s}) java={obs['obs'][i]:8.4f} engine={rec['obs'][i]:8.4f}  diff={d:.4f}")

    print("\nmost often wrong dimensions:")
    for dim, cnt in sorted(dim_hits.items(), key=lambda kv: -kv[1])[:15]:
        blk = next((name for lo, hi, name in BLOCKS if lo <= dim < hi), "?")
        print(f"  dim {dim:3d} ({blk:12s}) differs on {cnt:4d}/{n} decisions ({100.0*cnt/n:5.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
