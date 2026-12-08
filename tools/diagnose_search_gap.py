"""Diagnose why on-device search does not beat the raw policy.

Two files record the same decision from two sides:
  snapdump.jsonl  the EXACT JSON handed to SearchClient (added 2026-10-29)
  obsdump.jsonl   the Java-side obs / mask / logits / chosen action

Pairing them by timestamp lets us answer, offline and without the game:
  1. does the engine reproduce the action the mod actually played?  (wiring)
  2. how often does the search agree with the plain policy argmax?  (is it inert?)
  3. what is the search's own value estimate for that state?        (is the leaf model sane?)

Usage:
  .venv/Scripts/python.exe tools/diagnose_search_gap.py --build ep9-41dbg
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from slay_next.engine_version import guard  # noqa: E402

guard()


def load_jsonl(path, build):
    out = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if build and build not in str(rec.get("build", "")):
                continue
            out.append(rec)
    return out


def pair(snaps, obss, window_ms=500.0):
    used = [False] * len(obss)
    pairs = []
    for s in snaps:
        best = -1
        best_dt = None
        for i, o in enumerate(obss):
            if used[i]:
                continue
            dt = abs(o.get("t", 0) - s.get("t", 0))
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best = i
        if best >= 0 and best_dt is not None and best_dt <= window_ms:
            used[best] = True
            pairs.append((s, obss[best]))
    return pairs


def masked_argmax(logits, mask, exclude):
    best, bestv = -1, -1e30
    for a, v in enumerate(logits):
        if a in exclude or a >= len(mask) or mask[a] <= 0.5:
            continue
        if v > bestv:
            best, bestv = a, v
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--instances", default="p1,p2,p3,p4,p5")
    ap.add_argument("--build", default="ep9-41dbg", help="substring of the dump build id")
    ap.add_argument("--sims", type=int, default=40, help="search budget to replay with")
    ap.add_argument("--window-ms", type=float, default=500.0)
    ap.add_argument("--exclude", default="75", help="comma separated actions to ignore (default: end turn)")
    args = ap.parse_args()

    exclude = {int(x) for x in args.exclude.split(",") if x.strip()}

    import sts_rust_engine as E

    snaps, obss = [], []
    for name in args.instances.split(","):
        d = os.path.join(ROOT, "_sts_instances", name.strip())
        sp = os.path.join(d, "snapdump.jsonl")
        op = os.path.join(d, "obsdump.jsonl")
        if os.path.exists(sp):
            snaps.extend(load_jsonl(sp, args.build))
        if os.path.exists(op):
            obss.extend(load_jsonl(op, args.build))

    print(f"[DUMP] snapshots={len(snaps)} obs={len(obss)} build~{args.build}")
    if not snaps:
        print("[DUMP] nothing to analyse (is -Dstsai.obsdump=1 set and the build stamped?)")
        return 1

    pairs = pair(snaps, obss, args.window_ms)
    print(f"[DUMP] paired decisions={len(pairs)}")

    n = 0
    agree_pure = 0
    engine_ok = 0
    engine_pure = 0
    vals = []
    rows = []
    for snap, obs in pairs:
        logits = obs.get("logits") or []
        mask = obs.get("mask") or []
        chosen = obs.get("chosen", -1)
        if not logits or not mask or chosen is None:
            continue
        pure = masked_argmax(logits, mask, exclude)
        try:
            res = json.loads(E.jni_search(json.dumps(snap["json"]), args.sims))
        except Exception as exc:  # pragma: no cover - engine failure is the finding
            rows.append((chosen, pure, -1, None, str(exc)[:40]))
            n += 1
            continue
        eng = int(res.get("action_id", -1))
        val = res.get("val")
        n += 1
        if pure is not None and chosen == pure and chosen not in exclude:
            agree_pure += 1
        if eng == chosen:
            engine_ok += 1
        if pure is not None and eng == pure:
            engine_pure += 1
        if isinstance(val, (int, float)):
            vals.append(float(val))
        rows.append((chosen, pure, eng, val, res.get("desc", "")))

    if not n:
        print("[DUMP] paired but no usable decisions")
        return 1

    def pct(a, b):
        return f"{100.0 * a / b:5.1f}% ({a}/{b})" if b else "n/a"

    print("\n=== are the search and the plain policy the same decision? ===")
    print(f"  mod played the policy argmax      : {pct(agree_pure, n)}")
    print(f"  engine replay == mod's action     : {pct(engine_ok, n)}   (wiring check)")
    print(f"  engine replay == policy argmax    : {pct(engine_pure, n)}   (inert check)")
    if vals:
        vals.sort()
        print(f"  search leaf value  min/p50/max    : {vals[0]:.3f} / {vals[len(vals)//2]:.3f} / {vals[-1]:.3f}")

    print("\n=== first decisions where the search disagreed with the policy ===")
    shown = 0
    for chosen, pure, eng, val, desc in rows:
        if chosen == pure or eng < 0:
            continue
        print(f"  chosen={chosen:3d} pure={pure} engine={eng:3d} val={val if val is None else round(float(val), 3)} {desc}")
        shown += 1
        if shown >= 12:
            break
    if not shown:
        print("  (none - the search never left the policy's top action)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
