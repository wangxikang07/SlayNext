#!/usr/bin/env python
"""Measure how the search's rollout actually ends, per fight kind.

mcts.rs scores a leaf from a greedy playout played to a real ending. Three
endings exist and the scalar value hides all three:
  Win      1.0 + 0.5*(hp_retained, potion retention)          -> [1.0, 1.5]
  Death   -1.0 + 0.8*(0.6*damage + 0.25*self_hp + 0.15*turn)  -> [-1.0, -0.2]
  Horizon (same shape as Death, just a different kind label)  -> [-1.0, -0.2]

A pessimistic leaf (p50 -0.27 on Act-1 boss decisions) could be either "the
playout really loses" or "the playout times out and is charged for damage",
and those two have completely different fixes. This prints the mix.

Usage: python tools/probe_rollout_ends.py [--dump PATH] [--n 32] [--limit 0]
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from slay_next.engine_version import guard  # noqa: E402

DEFAULT_DUMPS = ["_sts_instances/p2/snapdump.jsonl", "_sts_instances/p1/snapdump.jsonl"]


def load_records(path):
    out = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            payload = rec.get("json")
            if not payload:
                continue
            out.append({"act": rec.get("act"), "floor": rec.get("floor"),
                        "json": payload, "build": rec.get("build")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="append", default=None)
    ap.add_argument("--n", type=int, default=32, help="rollouts per decision")
    ap.add_argument("--limit", type=int, default=0, help="cap decisions per group (0 = all)")
    ap.add_argument("--seed", type=int, default=1234567)
    ap.add_argument("--pyd-dir", default=None,
                    help="load a candidate engine build from here instead of the deployed copy")
    args = ap.parse_args()

    if args.pyd_dir:
        pdir = args.pyd_dir if os.path.isabs(args.pyd_dir) else os.path.join(ROOT, args.pyd_dir)
        sys.path.insert(0, pdir)
        print("[ENDS] engine: %s (candidate build, not deployed)" % pdir)
    # guard() imports the engine to compare its SIM_VERSION, so the candidate path
    # must already be first or ROOT's pyd wins and the flag is a no-op.
    guard()
    import sts_rust_engine as E

    paths = args.dump or [p for p in DEFAULT_DUMPS if os.path.exists(os.path.join(ROOT, p))]
    if not paths:
        print("[ENDS] no snapdump found; run the mod with -Dstsai.obsdump=1 first")
        return 1

    groups = {}
    total = 0
    for rel in paths:
        path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        if not os.path.exists(path):
            continue
        for rec in load_records(path):
            payload = rec["json"]
            act = payload.get("act")
            boss = bool(payload.get("is_hard_or_boss"))
            enc = payload.get("encounter_name") or "?"
            key = "act%s %s" % (act, "BOSS/ELITE" if boss else "hallway")
            g = groups.setdefault(key, {"n": 0, "wins": 0, "deaths": 0, "horizon": 0,
                                        "mean": 0.0, "enc": {}})
            if args.limit and g["n"] >= args.limit:
                continue
            try:
                r = E.rollout_probe_json(json.dumps(payload), args.n, args.seed, 0)
            except Exception as exc:
                print("[ENDS][WARN] probe failed for %s f%s: %s" % (enc, rec.get("floor"), exc))
                continue
            g["n"] += 1
            g["wins"] += r["wins"]
            g["deaths"] += r["deaths"]
            g["horizon"] += r["horizon"]
            g["mean"] += r["mean_value"]
            g["enc"][enc] = g["enc"].get(enc, 0) + 1
            total += 1

    if not total:
        print("[ENDS] parsed no usable decisions")
        return 1

    print("[ENDS] %d decisions x %d rollouts each" % (total, args.n))
    print("[ENDS] %-22s %5s %7s %7s %8s %8s" % ("group", "decs", "win%", "death%", "horiz%", "mean"))
    for key in sorted(groups):
        g = groups[key]
        rolls = g["n"] * args.n
        if not rolls:
            continue
        print("[ENDS] %-22s %5d %6.1f%% %6.1f%% %7.1f%% %8.3f"
              % (key, g["n"], 100.0 * g["wins"] / rolls, 100.0 * g["deaths"] / rolls,
                 100.0 * g["horizon"] / rolls, g["mean"] / g["n"]))
        top = sorted(g["enc"].items(), key=lambda kv: -kv[1])[:4]
        print("[ENDS] %-22s    encounters: %s" % ("", ", ".join("%s x%d" % (k, v) for k, v in top)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
