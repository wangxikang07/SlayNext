#!/usr/bin/env python
"""Pair two real-gate batches by seed and report the paired difference.

Why this exists: `scripts/real_gate.py` prints a batch mean, and two batch means
on 25 seeds cannot resolve anything smaller than ~2 floors (sd ~12 => SE ~2.4).
But the gate already records per-seed results (`seed_runs` in
logs/real_gate_history.json), so two batches that ran the SAME seeds can be
paired per seed -- which is what actually answers "did this change help?".

The arithmetic is not reimplemented here: batches are converted to the dump shape
`tools/eval_sim_search.py --dump` writes and handed to `tools/compare_evals.py`,
so the paired t, the funnel and the exact McNemar p have one definition in the
repo instead of two that can drift.

Usage:
    python tools/compare_gate_batches.py --list 12
    python tools/compare_gate_batches.py --a 104 --b 106 --mcnemar
    python tools/compare_gate_batches.py --a-tag flatsearch-h1 --b-tag coevolve-ep12-epoch5

Caveat the output states: history records floor/act_score/killed_by per seed but
not the end-of-run HP, so the funnel's mean-hp column is 0.0 for both arms and
`heart_win` is only known when the batch recorded it. Floor and act-3/act-4
thresholds are exact.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HISTORY = os.path.join(ROOT, "logs", "real_gate_history.json")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import compare_evals as ce  # noqa: E402


def load_history(path: str = HISTORY) -> list:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def entry_to_dump(entry: dict, path: str) -> dict:
    """History entry -> the shape compare_evals.load_dump() produces."""
    rows = {}
    for seed, rec in (entry.get("seed_runs") or {}).items():
        fl = int(rec.get("floor", 0))
        vic = bool(rec.get("victory"))
        rows[str(seed)] = {
            "seed": str(seed),
            "floor": fl,
            "act_score": rec.get("act_score"),
            "killed_by": rec.get("killed_by"),
            "victory": vic,
            "heart_win": bool(rec.get("heart_win") or (vic and fl >= 55)),
        }
    return {
        "path": path,
        "rows": rows,
        "n": len(rows),
        "mean_floor": entry.get("avg_floor"),
        "mode": entry.get("mode"),
        "sim_version": entry.get("sim_version") or "",
        "macro_sha": entry.get("macro_onnx_sha"),
        "battle_sha": entry.get("onnx_sha"),
        "macro_critic_sha": entry.get("macro_critic_sha"),
        "playout_weights_sha": entry.get("playout_weights_sha"),
        "search_prior": entry.get("search_prior"),
        "search_root": entry.get("search_root"),
        "search_prior_tau": entry.get("search_prior_tau"),
    }


def describe(entry: dict, index: int) -> str:
    sr = entry.get("seed_runs") or {}
    return ("[%d] %s | %s | %s | floor %.2f | boss %s | %d seeds | %s"
            % (index, entry.get("date"), entry.get("tag"), entry.get("mode"),
               float(entry.get("avg_floor") or 0.0),
               entry.get("boss_reach"), len(sr), entry.get("verdict", "")))


def pick(entries: list, index=None, tag=None) -> tuple:
    if index is not None:
        if index < 0:
            index += len(entries)
        return index, entries[index]
    hits = [(i, e) for i, e in enumerate(entries) if tag and tag in str(e.get("tag", ""))]
    if not hits:
        raise SystemExit("no history entry whose tag contains %r" % tag)
    if len(hits) > 1:
        listing = "\n  ".join(describe(e, i) for i, e in hits)
        raise SystemExit("tag %r matches %d entries; use --a/--b with an index:\n  %s"
                         % (tag, len(hits), listing))
    return hits[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=int, help="index into the history (0-based; negative from the end)")
    ap.add_argument("--b", type=int, help="index into the history")
    ap.add_argument("--a-tag", type=str, help="substring of the tag for arm a")
    ap.add_argument("--b-tag", type=str, help="substring of the tag for arm b")
    ap.add_argument("--list", type=int, default=0, metavar="N", help="show the last N entries and exit")
    ap.add_argument("--mcnemar", action="store_true", help="add exact McNemar rows per binary metric")
    ap.add_argument("--history", type=str, default=HISTORY)
    args = ap.parse_args(argv)

    entries = load_history(args.history)
    if args.list:
        for i, e in list(enumerate(entries))[-args.list:]:
            print(describe(e, i))
        return 0
    if args.a is None and args.a_tag is None:
        raise SystemExit("give --a INDEX or --a-tag SUBSTRING (or --list N)")
    if args.b is None and args.b_tag is None:
        raise SystemExit("give --b INDEX or --b-tag SUBSTRING")

    ia, ea = pick(entries, args.a, args.a_tag)
    ib, eb = pick(entries, args.b, args.b_tag)
    if not (ea.get("seed_runs") and eb.get("seed_runs")):
        raise SystemExit("both entries need per-seed results (seed_runs); one of them has none")
    if ea.get("sim_version") != eb.get("sim_version"):
        print("[WARN] different SIM_VERSION (%s vs %s): a floor is a property of weights AND rules"
              % (ea.get("sim_version"), eb.get("sim_version")))

    da = entry_to_dump(ea, "history[%d] %s" % (ia, ea.get("tag")))
    db = entry_to_dump(eb, "history[%d] %s" % (ib, eb.get("tag")))
    out = ce.compare(da, db, mcnemar=args.mcnemar)
    ce.report(da, db,
              "a: %s (%s, %s)" % (ea.get("tag"), ea.get("mode"), ea.get("date")),
              "b: %s (%s, %s)" % (eb.get("tag"), eb.get("mode"), eb.get("date")),
              out)
    if out["funnel_a"]["mean_hp"] == 0.0 and out["funnel_b"]["mean_hp"] == 0.0:
        print("[NOTE] history records no end-of-run HP, so mean hp reads 0.0 for both arms;")
        print("       floor and the act-3/act-4 thresholds are exact.")
    return 0 if out["ci95"][0] > 0 else 1 if out["ci95"][1] < 0 else 2


if __name__ == "__main__":
    sys.exit(main())
