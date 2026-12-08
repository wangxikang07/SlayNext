#!/usr/bin/env python3
"""Which embedding tables in a checkpoint were actually trained?

Two checkpoints of the same model, one training iteration apart, cannot tell you
whether a decision surface learned anything: the loss is global and the per-table
gradient only exists if the trainer happened to log it.  The cheap alternative is
the weight delta itself.  An embedding row that took a gradient moves as a whole
vector, and how far it moves depends on the examples that hit it -- so a table
learned iff *some* of its rows moved much more than the rest.  A table where every
row moved by the same infinitesimal amount is only feeling the optimizer's weight
decay: no gradient ever reached it, and the policy is still running on whatever
the initialisation happened to be.  That is a silently untrained decision surface,
and it is invisible in every aggregate metric.

So this probe reports, per 2-D parameter, the row-drift histogram as:

  changed_rows      rows whose mean |delta| > 1e-6 (the row moved at all)
  dead_rows         the rest
  median_row_drift  median over the rows that moved (0.0 when none did)
  max_row_drift     the single most-moved row
  verdict           DEAD   median < 1e-7  (no row crossed the noise floor)
                    LOW    median < 1e-4  (moved, but barely)
                    ACTIVE otherwise

The median is taken over the rows that MOVED on purpose.  A table where 3 of 16
rows learned and 13 sat still is learning; a median over all 16 rows would report
0 and file it next to an untrained table -- exactly the confusion this probe
exists to prevent.  dead_rows keeps the "most of the table is gone" half visible,
and a DEAD table means no row moved past 1e-6 at all (uniform-only drift: the
weight-decay term, not learning).

Checkpoint containers handled (train_coevolution.py writes the first two):
  * a bare state dict                 (torch.save(model.state_dict()))
  * {'net': sd}                       (MacroScorer, latest_macro.pt)
  * {'model_state_dict': sd}          (battle EntityTransformer)
  * {'ema': sd}                       (either model's EMA shadow)

Neither the simulator nor the rust engine is imported: this is a pure weight diff,
so it runs on a checkpoint from any epoch.

Usage
  .venv/Scripts/python.exe tools/check_embedding_drift.py OLD.pt NEW.pt
  .venv/Scripts/python.exe tools/check_embedding_drift.py scratch/ep11_noruby/latest_macro.pt scratch/ep12/latest_macro.pt --json scratch/drift_ep12.json
  .venv/Scripts/python.exe tools/check_embedding_drift.py A.pt B.pt --min-rows 4
"""
from __future__ import annotations

import argparse
import json
import os
import statistics

CHANGED_EPS = 1e-6   # a row moved at all
DEAD_EPS = 1e-7      # ... but nowhere near enough to be a gradient
LOW_EPS = 1e-4       # moved, but a rounding error next to a real update

STATE_KEYS = ("net", "model_state_dict", "ema")


# --------------------------------------------------------------------------- #
# checkpoint containers (no torch import: the tensor API is enough)
# --------------------------------------------------------------------------- #
def _is_tensor(v) -> bool:
    """Duck-typed tensor check, so torch is not imported just to look at keys."""
    return hasattr(v, "shape") and hasattr(v, "dtype") and hasattr(v, "double") and hasattr(v, "dim")


def _state_dict(obj, depth: int = 0):
    """First of: obj if it is all tensors, obj['net'], obj['model_state_dict'], obj['ema'].

    Returns {} when nothing matches, so the caller can report 'no comparable 2-D
    tensors' instead of raising KeyError on an unknown checkpoint layout.
    """
    if not isinstance(obj, dict):
        return {}
    vals = list(obj.values())
    if vals and all(_is_tensor(v) for v in vals):
        return obj
    if depth >= 2:
        return {}
    for key in STATE_KEYS:
        if key in obj:
            inner = _state_dict(obj[key], depth + 1)
            if inner:
                return inner
    return {}


def load_state_dict(path: str):
    """torch.load the checkpoint and pull the state dict out of whatever wraps it."""
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return _state_dict(ckpt)


# --------------------------------------------------------------------------- #
# pure-numeric core (imported by tests)
# --------------------------------------------------------------------------- #
def row_drifts(old, new) -> list[float]:
    """Mean |new - old| per row, for two same-shaped 2-D tensors."""
    return (new.double() - old.double()).abs().mean(dim=1).tolist()


def summarise_table(name: str, old, new) -> dict:
    """Row-drift statistics and verdict for one 2-D parameter."""
    drift = row_drifts(old, new)
    moved = [d for d in drift if d > CHANGED_EPS]
    median = float(statistics.median(moved)) if moved else 0.0
    if median < DEAD_EPS:
        verdict = "DEAD"
    elif median < LOW_EPS:
        verdict = "LOW"
    else:
        verdict = "ACTIVE"
    rows = len(drift)
    return {
        "name": name,
        "rows": rows,
        "cols": int(old.shape[1]),
        "changed_rows": len(moved),
        "dead_rows": rows - len(moved),
        "frac_changed": (len(moved) / rows) if rows else 0.0,
        "median_row_drift": median,
        "max_row_drift": float(max(drift)) if drift else 0.0,
        "verdict": verdict,
    }


def compare_state_dicts(old_sd, new_sd, min_rows: int = 4):
    """Compare every 2-D parameter present in both dicts with the same shape.

    Returns (tables, skipped).  tables is sorted by median drift ascending, so the
    tables nobody trained come first.  skipped counts 2-D parameters that exist in
    both files but cannot be compared (shape changed between iterations) or are
    narrower than min_rows; 1-D biases are ignored silently, they are not tables.
    """
    tables, skipped = [], {"shape_mismatch": [], "too_small": []}
    for name in sorted(set(old_sd) | set(new_sd)):
        a, b = old_sd.get(name), new_sd.get(name)
        if not (_is_tensor(a) and _is_tensor(b)):
            continue
        if a.dim() != 2 or b.dim() != 2:
            continue
        if tuple(a.shape) != tuple(b.shape):
            skipped["shape_mismatch"].append(name)
            continue
        if int(a.shape[0]) < min_rows or int(a.shape[1]) < 1:
            skipped["too_small"].append(name)
            continue
        tables.append(summarise_table(name, a, b))
    tables.sort(key=lambda t: (t["median_row_drift"], t["name"]))
    return tables, skipped


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _print_table(tables) -> None:
    name_w = max([len("table")] + [len(t["name"]) for t in tables])
    head = (f"{'table':<{name_w}}  {'rows':>5}  {'moved':>5}  {'dead':>5}"
            f"  {'median':>10}  {'max':>10}  verdict")
    print(head)
    print("-" * len(head))
    for t in tables:
        print(f"{t['name']:<{name_w}}"
              f"  {t['rows']:>5d}  {t['changed_rows']:>5d}  {t['dead_rows']:>5d}"
              f"  {t['median_row_drift']:>10.3e}  {t['max_row_drift']:>10.3e}  {t['verdict']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", help="earlier checkpoint (path passed to torch.load)")
    ap.add_argument("new", help="later checkpoint (path passed to torch.load)")
    ap.add_argument("--json", default=None, help="write {old, new, tables, dead} here")
    ap.add_argument("--min-rows", type=int, default=4,
                    help="ignore 2-D tensors with fewer rows than this (default 4)")
    args = ap.parse_args(argv)
    if args.min_rows < 1:
        print("[DRIFT][ABORT] --min-rows must be >= 1")
        return 1

    for path in (args.old, args.new):
        if not os.path.isfile(path):
            print(f"[DRIFT][ABORT] no such file: {path}")
            return 1

    try:
        old_sd = load_state_dict(args.old)
        new_sd = load_state_dict(args.new)
    except Exception as exc:  # noqa: BLE001 - the checkpoint layout is the input
        print(f"[DRIFT][ABORT] cannot read checkpoint: {type(exc).__name__}: {exc}")
        return 1

    if not old_sd or not new_sd:
        which = args.old if not old_sd else args.new
        print(f"[DRIFT][ABORT] {which} has no state dict (expected bare tensors, "
              f"'net', 'model_state_dict' or 'ema')")
        return 1

    tables, skipped = compare_state_dicts(old_sd, new_sd, args.min_rows)
    n_skip = len(skipped["shape_mismatch"]) + len(skipped["too_small"])
    if not tables:
        print(f"[DRIFT][ABORT] no comparable 2-D tensors between {args.old} and "
              f"{args.new} (min rows {args.min_rows}, skipped {n_skip})")
        return 1

    dead = [t["name"] for t in tables if t["verdict"] == "DEAD"]
    low = [t["name"] for t in tables if t["verdict"] == "LOW"]
    active = [t["name"] for t in tables if t["verdict"] == "ACTIVE"]

    print(f"[DRIFT] old {args.old}")
    print(f"[DRIFT] new {args.new}")
    print(f"[DRIFT] {len(tables)} tables with >= {args.min_rows} rows: "
          f"{len(dead)} DEAD, {len(low)} LOW, {len(active)} ACTIVE"
          + (f"; skipped {n_skip} (shape mismatch / below min rows)" if n_skip else ""))
    _print_table(tables)
    for name in dead:
        print(f"[DEAD] {name} never reached by gradient (uniform-only drift)")
    for name in low:
        print(f"[LOW] {name} moved, but under 1e-4: check it before trusting it")
    if dead:
        print(f"[DRIFT] VERDICT: {len(dead)} of {len(tables)} tables never trained "
              f"-- see the [DEAD] lines")
    else:
        print(f"[DRIFT] VERDICT: all {len(tables)} tables moved unevenly enough "
              f"to have seen a gradient")

    if args.json:
        payload = {
            "old": args.old,
            "new": args.new,
            "tables": tables,
            "dead": dead,
        }
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"[DRIFT] wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
