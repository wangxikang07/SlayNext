#!/usr/bin/env python3
"""Fit a deck-quality potential from OUTCOMES, not from a hand-written card table.

Why this exists
---------------
`P(heart win | Act 4)` is a property of the DECK (measured 2026-10-18: 4 of 24
real Act-3-clear loadouts produce all the wins; the other 20 are 0/74). The
terminal +3.0 bounty is paid once per winning run, so a card pick that makes the
heart killable is credited ~70 decisions later, drowned in noise. The obvious fix
is potential-based shaping with phi(s) = P(heart win | s), but the critic's
auxiliary head is not usable for that: replayed on 24 loadouts x4 it predicts
0.0052 at Act-4 entry against a realised 20.8%, with AUC 0.393 (the 4/4 winners
scored LOWEST) -- see tools/probe_aux_potential.py and the online `[AUX]`
telemetry (AUC 0.340 over 624 entries).

This tool learns the potential directly from run outcomes instead. Every training
run that clears the Act-3 boss stores its deck + relics + `is_win` in
`champion_decks.json`, so under `--scaffold-keys 3` the pool IS a growing labelled
dataset of (loadout -> killed the heart?). Because `obs_vec()` encodes the deck in
`obs[14:234]` and the relics in `obs[234:412]`, the fitted weights apply to a
macro observation directly, so the potential only moves when a decision changes
the deck -- exactly where the credit needs to land.

The model itself lives in `slay_next/training/train_coevolution.py`
(`fit_deck_potential_from_rows`), so the trainer can refit it in-process
(`--macro-deck-potential-refit-every`) without a second implementation drifting
away from this one.

IMPORTANT: only pass pools produced by keys=3 runs. Without all three keys an
Act-3 clear merely ends in Victory, so `is_win` would be a false negative.

Usage
  .venv\\Scripts\\python.exe tools/fit_deck_potential.py --pool scratch/*/champion_decks.json
  .venv\\Scripts\\python.exe tools/fit_deck_potential.py --pool ... --l2 0.3 --save data/deck_potential.json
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

from slay_next.training.train_coevolution import (  # noqa: E402
    _deck_phi_card_names,
    deck_obs_block,
    fit_deck_potential_from_rows,
    load_champion_pool_rows,
)


def univariate_table(rows: list[dict], top: int) -> None:
    """Per-feature heart-win rate when present. Robust at small n, and it is what
    a human would sanity-check first (n>=3 only: a card seen once is noise)."""
    X = [deck_obs_block(r["deck"], r["relics"]) for r in rows]
    names = _deck_phi_card_names()
    base = sum(1 for r in rows if r["win"]) / len(rows)
    buckets: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        for j in range(len(names)):
            if float(X[i][j]) > 0.0:
                b = buckets.setdefault(j, [0, 0])
                b[0] += 1
                b[1] += 1 if r["win"] else 0
    uni = [(names[j], n, w / n, w / n - base) for j, (n, w) in buckets.items() if n >= 3]
    uni.sort(key=lambda t: (-t[3], -t[1]))
    print(f"\n[DECK-PHI] base heart-win rate = {100.0 * base:.1f}%")
    print("[DECK-PHI] strongest univariate (present in >=3 decks):")
    print(f"    {'card/relic':28s} {'n':>4s} {'win%':>6s} {'excess':>7s}")
    for nm, n, wr, ex in uni[:top]:
        print(f"    {nm:28s} {n:4d} {100.0 * wr:5.1f}% {100.0 * ex:+6.1f}pp")
    if len(uni) > top:
        print(f"    {'...':28s}")
        for nm, n, wr, ex in uni[-6:]:
            print(f"    {nm:28s} {n:4d} {100.0 * wr:5.1f}% {100.0 * ex:+6.1f}pp")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit phi(deck) = P(heart win) from run outcomes")
    ap.add_argument("--pool", nargs="+",
                    default=[os.path.join(ROOT, "scratch/ep5/champion_decks.json")],
                    help="champion_decks.json files from keys=3 runs (globs allowed)")
    ap.add_argument("--min-floor", type=int, default=52,
                    help="keep only decks whose run actually ENTERED Act 4 (default 52). 51 "
                         "('cleared the Act-3 boss') is only equivalent while all three keys are "
                         "pre-granted -- under --scaffold-keys < 3 a run that clears Act 3 without "
                         "the Ruby Key ends in Victory at 51 and never fights the heart, so is_win "
                         "would be a false negative.")
    ap.add_argument("--l2", type=float, default=0.3,
                    help="L2 strength (default 0.3: same CV AUC as 0.01 but a much "
                         "narrower phi spread, so one card pick cannot dominate the shaping)")
    ap.add_argument("--top", type=int, default=18)
    ap.add_argument("--save", default="", help="write the fitted weights (JSON) here")
    args = ap.parse_args()

    rows = load_champion_pool_rows(args.pool, min_floor=args.min_floor)
    n = len(rows)
    wins = sum(1 for r in rows if r["win"])
    print(f"[DECK-PHI] pools={args.pool}")
    print(f"[DECK-PHI] n={n} Act-3-clear decks | heart wins {wins} "
          f"({100.0 * wins / max(1, n):.1f}%)")
    if n < 12:
        print("[DECK-PHI] too few labelled decks to fit anything; keep training.")
        return

    univariate_table(rows, args.top)

    spec = fit_deck_potential_from_rows(rows, l2=args.l2)
    diag = spec["_diag"]
    print(f"\n[DECK-PHI] logistic fit: pos_weight={diag['pos_weight']:.2f} | l2={args.l2} | "
          f"train AUC={diag['train_auc']:.3f}")
    print(f"[DECK-PHI] 5-fold CV AUC = {spec['cv_auc']:.3f}  (n={n}, positives={wins}; "
          f"treat as a lower bound until the pool has hundreds of wins)")
    print(f"[DECK-PHI] phi on observed decks (intercept recalibrated to the base rate): "
          f"p10 {diag['phi_p10']:.3f} | p50 {diag['phi_p50']:.3f} | "
          f"p90 {diag['phi_p90']:.3f} | max {diag['phi_max']:.3f}")

    names = diag["card_names"]
    w = spec["w"]
    order = sorted(range(len(w)), key=lambda i: -w[i])
    print("\n[DECK-PHI] top push toward killing the heart:")
    for j in order[:10]:
        print(f"    {names[j]:28s} w={w[j]:+.3f}")
    print("[DECK-PHI] top push away:")
    for j in order[-6:]:
        print(f"    {names[j]:28s} w={w[j]:+.3f}")

    if args.save:
        payload = {k: v for k, v in spec.items() if k != "_diag"}
        os.makedirs(os.path.dirname(os.path.abspath(args.save)) or ".", exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1)
        print(f"\n[DECK-PHI] wrote {args.save}")


if __name__ == "__main__":
    main()
