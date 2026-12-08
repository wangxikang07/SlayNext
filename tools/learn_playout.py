#!/usr/bin/env python
"""Fit the learned playout weights (teardown section 5, P0-3) on real decisions.

The search scores a leaf by playing the fight out under a hand-written
lexicographic policy. That policy cannot trade damage for HP: it says "a kill
beats 8 damage" always, so on Act-1 boss decisions its rollouts win 45.5% of the
time and on the Act-2 Slavers fight 0.0%. Reordering it measured worse, so the
next thing on the list is a *learned* playout: score each candidate with a linear
w . phi(s, a) and fit w by REINFORCE on playout outcomes (mcts.rs::rollout_learned).

This tool feeds the rust binding real snapshot JSON from snapdump.jsonl and writes
data/playout_weights.json. It changes nothing by itself: the engine only uses the
weights when STS_PLAYOUT_W is set, so the device keeps the greedy leaf until the
weights are priced with tools/probe_rollout_ends.py and a paired 100-seed A/B.

Usage:
  python tools/learn_playout.py --boss-only --states 300 --iters 25
  STS_PLAYOUT_W=$(python -c "...") python tools/probe_rollout_ends.py --n 32
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from slay_next.engine_version import guard  # noqa: E402


def load_states(paths, boss_only, limit):
    """Snapshot JSON strings, one per line of snapdump, bucketed by fight."""
    seen = set()
    rows = []
    for rel in paths:
        path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        if not os.path.exists(path):
            continue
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
                if boss_only:
                    true_boss = (payload.get("floors_to_boss") == 0.0
                                 and payload.get("is_hard_or_boss"))
                    if not true_boss:
                        continue
                blob = json.dumps(payload, sort_keys=True)
                if blob in seen:
                    continue
                seen.add(blob)
                rows.append(blob)
                if limit and len(rows) >= limit:
                    return rows
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="append", default=None)
    ap.add_argument("--states", type=int, default=300, help="cap distinct decisions")
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--rollouts", type=int, default=8, help="playouts per decision per iter")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--boss-only", action="store_true",
                    help="learn only on real boss fights (where the playout loses)")
    ap.add_argument("--objective", choices=("reinforce", "rank", "neural"), default="reinforce",
                    help="reinforce fits each candidate's absolute value; rank fits the "
                         "*order* of candidates at a decision; neural trains the 48->32->1 "
                         "factorized playout MLP via train_playout_mlp (mcts::learn_playout_rank)")
    ap.add_argument("--margin", type=float, default=0.05,
                    help="rank objective only: how much score a correctly ordered pair "
                         "must lead by before the hinge stops pushing")
    ap.add_argument("--out", default="data/playout_weights.json")
    ap.add_argument("--pyd-dir", default=None,
                    help="load a candidate engine build from here instead of the deployed copy")
    args = ap.parse_args()

    if args.objective == "neural":
        from pathlib import Path
        from tools.train_playout_mlp import train_playout_mlp, write_rust_weights
        mlp_args = argparse.Namespace(
            fights=max(480, args.states * 2),
            sims=max(160, args.rollouts * 20),
            epochs=max(60, args.iters * 3),
            lr=3e-3,
            seed=args.seed,
            only_wins=True,
            cpu=False,
        )
        weights = train_playout_mlp(mlp_args)
        out = os.path.join(ROOT, args.out) if not os.path.isabs(args.out) else args.out
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(weights, fh)
        write_rust_weights(weights, Path(ROOT) / "slay_next" / "rust_engine" / "src" / "playout_weights_default.rs")
        print("[PLAYOUT] wrote %d neural MLP weights to %s" % (len(weights), os.path.relpath(out, ROOT)))
        return 0

    if args.pyd_dir:
        pdir = args.pyd_dir if os.path.isabs(args.pyd_dir) else os.path.join(ROOT, args.pyd_dir)
        sys.path.insert(0, pdir)
        print("[PLAYOUT] engine: %s (candidate build, not deployed)" % pdir)
    # guard() imports the engine to compare its SIM_VERSION, so the candidate path
    # must already be first or ROOT's pyd wins and the flag is a no-op.
    guard()
    import sts_rust_engine as E

    if not hasattr(E, "learn_playout_weights_json"):
        print("[PLAYOUT] this pyd has no learn_playout_weights_json; rebuild with scripts/build_engine.py")
        return 2
    if args.objective == "rank" and not hasattr(E, "learn_playout_rank_json"):
        print("[PLAYOUT] this pyd has no learn_playout_rank_json; rebuild with scripts/build_engine.py")
        return 2

    paths = args.dump or sorted(glob.glob(os.path.join(ROOT, "_sts_instances", "p*", "snapdump.jsonl")))
    states = load_states(paths, args.boss_only, args.states)
    if not states:
        print("[PLAYOUT] no snapshots found; run the mod with -Dstsai.obsdump=1 first")
        return 1
    print("[PLAYOUT] %d decisions (%s), iters %d x rollouts %d, lr %.3f, temp %.2f"
          % (len(states), "boss only" if args.boss_only else "all fights",
             args.iters, args.rollouts, args.lr, args.temp))

    if args.objective == "rank":
        rep = E.learn_playout_rank_json(states, args.iters, args.rollouts,
                                        args.lr, args.temp, args.seed, args.margin)
    else:
        rep = E.learn_playout_weights_json(states, args.iters, args.rollouts,
                                           args.lr, args.temp, args.seed)
    hist = rep["history"]
    print("[PLAYOUT] %d playouts over %d states" % (rep["rollouts"], rep["states"]))
    step = max(1, len(hist) // 10)
    for i, (mean_v, win) in enumerate(hist):
        if i % step == 0 or i == len(hist) - 1:
            print("[PLAYOUT] iter %3d  mean value %+.3f  win rate %.1f%%" % (i + 1, mean_v, 100.0 * win))
    if args.objective == "rank":
        print("[PLAYOUT] pairs %d, ordered correctly %.1f%% at margin %.3f"
              % (rep.get("pairs", 0), 100.0 * rep.get("pair_acc", 0.0), args.margin))
    w = rep["weights"]
    print("[PLAYOUT] weights: " + ",".join("%.4f" % x for x in w))
    print("[PLAYOUT] export with: STS_PLAYOUT_W=" + ",".join("%.4f" % x for x in w))

    out = os.path.join(ROOT, args.out) if not os.path.isabs(args.out) else args.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"weights": w,
                   "objective": args.objective,
                   "margin": args.margin if args.objective == "rank" else None,
                   "pair_acc": rep.get("pair_acc"),
                   "history": hist,
                   "states": rep["states"],
                   "rollouts": rep["rollouts"],
                   "iters": args.iters,
                   "rollouts_per_state": args.rollouts,
                   "lr": args.lr,
                   "temp": args.temp,
                   "seed": args.seed,
                   "boss_only": bool(args.boss_only),
                   "note": "features: kills, net_hp/10, setup, debuff, dmg/10, "
                           "-weakest/50, block/10, potion, unblocked/20, hp_diff/10, end_turn"},
                  fh, indent=2)
    print("[PLAYOUT] wrote %s" % os.path.relpath(out, ROOT))
    print("[PLAYOUT] next: measure it, do not ship it -- tools/probe_rollout_ends.py --n 32")
    return 0


if __name__ == "__main__":
    sys.exit(main())
