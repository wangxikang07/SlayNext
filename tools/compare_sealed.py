#!/usr/bin/env python3
"""Paired comparison on the 100-seed sealed set (the tightest instrument we have).

`tools/sealed_baseline.py` measures a checkpoint on the trainer's sealed seeds and
`--write` records the per-seed floors as the champion's baseline.  This tool turns
a candidate's measurement into a DECISION:

  * paired mean floor difference with a one-sided 95% lower bound (the promotion
    criterion used by Gate 2: lower bound > 0 promotes, otherwise reject);
  * heart-win comparison (the actual objective) with an exact McNemar-style count;
  * a per-Act breakdown so "better on average but worse at Act 3" cannot hide.

Usage
  # measure the candidate, then compare it against the champion's recorded baseline
  .venv\\Scripts\\python.exe tools\\sealed_baseline.py --macro-path scratch/long1/latest_macro.pt \\
      --battle-path scratch/long1/latest_battle.pt --workers 10 --dump scratch/sealed_long1.json
  .venv\\Scripts\\python.exe tools\\compare_sealed.py scratch\\sealed_long1.json

  # or compare two dumps directly
  .venv\\Scripts\\python.exe tools\\compare_sealed.py A.json B.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import torch

Z_ONE_SIDED_95 = 1.645


def _load_dump(path: str) -> dict[int, dict]:
    with open(path, encoding="utf-8") as fh:
        blob = json.load(fh)
    rows = blob["rows"] if isinstance(blob, dict) else blob
    return {int(r["seed"]): r for r in rows}


def _load_champion_baseline(path: str) -> dict[int, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    per_seed = ck.get("best_sealed_per_seed") or {}
    if not per_seed:
        raise SystemExit(f"{path}: no best_sealed_per_seed (run tools/sealed_baseline.py --write)")
    # The trainer records FLOORS only, so the baseline's heart-win count is unknown.
    # Mark it None rather than False: printing "baseline 0/100 wins" when the truth is
    # "not recorded" is exactly the silent telemetry lie this project keeps fixing.
    return {int(k): {"floor": int(v), "win": None}
            for k, v in per_seed.items()}


def act_of(floor: int) -> int:
    return 1 if floor <= 16 else 2 if floor <= 33 else 3 if floor <= 51 else 4


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired sealed-set comparison")
    ap.add_argument("candidates", nargs="+", help="dump JSON file(s) from sealed_baseline.py --dump")
    ap.add_argument("--baseline-dump", default="",
                    help="baseline dump JSON; default = the champion checkpoint's recorded per-seed")
    ap.add_argument("--champion", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    args = ap.parse_args()

    if args.baseline_dump:
        base = _load_dump(args.baseline_dump)
        base_name = os.path.basename(args.baseline_dump)
    else:
        base = _load_champion_baseline(args.champion)
        base_name = "champion (best_sealed_per_seed)"

    for cand_path in args.candidates:
        cand = _load_dump(cand_path)
        common = sorted(set(base) & set(cand))
        if len(common) < 20:
            print(f"[PAIRED] {cand_path}: only {len(common)} common seeds -> cannot compare")
            continue
        diffs = [cand[s]["floor"] - base[s]["floor"] for s in common]
        n = len(diffs)
        mean = sum(diffs) / n
        var = sum((d - mean) ** 2 for d in diffs) / max(1, n - 1)
        se = (var / n) ** 0.5
        lo = mean - Z_ONE_SIDED_95 * se
        better = sum(1 for d in diffs if d > 0)
        worse = sum(1 for d in diffs if d < 0)
        tie = n - better - worse
        cw = sum(1 for s in common if cand[s].get("win"))
        bw_known = all(base[s].get("win") is not None for s in common)
        bw = sum(1 for s in common if base[s].get("win")) if bw_known else None
        print("=" * 74)
        print(f"[PAIRED] {os.path.basename(cand_path)} vs {base_name} | n={n} paired seeds")
        print(f"  floor: mean diff {mean:+.2f}  SE {se:.2f}  one-sided 95% lower bound {lo:+.2f}"
              f"  -> {'PROMOTE' if lo > 0 else 'REJECT'}")
        print(f"  per-seed: better {better} / tie {tie} / worse {worse}")
        print(f"  heart wins: candidate {cw}/{n} vs baseline "
              f"{f'{bw}/{n}' if bw is not None else 'NOT RECORDED (per-seed floors only)'}")
        for act in (1, 2, 3, 4):
            sub = [s for s in common if act_of(cand[s]["floor"]) == act or act_of(base[s]["floor"]) == act]
            if len(sub) < 5:
                continue
            d = [cand[s]["floor"] - base[s]["floor"] for s in sub]
            print(f"    Act {act} band (n={len(sub):3d}): mean diff {sum(d) / len(d):+.2f}")


if __name__ == "__main__":
    main()
