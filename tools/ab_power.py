# -*- coding: utf-8 -*-
"""Sample-size arithmetic for the A/B tools. No torch, no engine, no I/O.

Why this module exists
----------------------
tools/paired_ab.py reports a paired 95% CI, but a CI is only interpretable next to
what the test *could* have seen.  The failure mode this module guards against is
reading "heart win 2/30 vs 3/30, no difference" as evidence that a change did not
help: at a ~8% base rate, 30 games per arm cannot separate anything smaller than
about 14 percentage points, so a flat heart number is the expected output of a
blind test, not a finding.

The formulas are the conservative independent-two-proportion numbers.  Paired data
(same seed in both arms) is strictly more informative, so these are upper bounds on
the games needed -- which is the right direction for "you are underpowered" advice.

Numbers are anchored on measurements, not guesses:
  * FLOOR_SIGMA = 2.0 floors: single-batch sigma of mean floor at 25-30 games
    (docs/STATE.md, real_gate.py uses two batches for exactly this reason).
  * HEART_BASE_RATE = 0.08: the 7.7% heart-win rate measured on the deck4 arm
    (17 hearts / 220 Act-4 entries, 1020 full runs).
"""
from __future__ import annotations

import math

Z_95 = 1.96
FLOOR_SIGMA = 2.0
HEART_BASE_RATE = 0.08
MIN_HEART_GAMES_PER_ARM = 200


def floor_delta_resolution(n, sigma=FLOOR_SIGMA, z=Z_95):
    """Smallest floor difference n games/arm can call at 95% (unpaired worst case)."""
    if n <= 0:
        return float("inf")
    return z * sigma * math.sqrt(2.0 / n)


def heart_delta_resolution(n, p=HEART_BASE_RATE, z=Z_95):
    """Smallest absolute heart-rate difference (as a fraction, not pp) n games/arm can call."""
    if n <= 0:
        return 1.0
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return z * math.sqrt(2.0 * p * (1.0 - p) / n)


def games_for_heart_delta(delta, p=HEART_BASE_RATE, z=Z_95):
    """Games per arm needed to resolve an absolute heart-rate delta (fraction)."""
    if delta <= 0:
        raise ValueError("delta must be a positive absolute rate difference, e.g. 0.05 for 5pp")
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return int(math.ceil(z * z * 2.0 * p * (1.0 - p) / (delta * delta)))


def power_block(n, p=HEART_BASE_RATE, sigma=FLOOR_SIGMA):
    """Human-readable resolution statement for an n-games-per-arm run."""
    fd = floor_delta_resolution(n, sigma)
    hd = heart_delta_resolution(n, p)
    need = games_for_heart_delta(0.05, p)
    lines = [
        f"[POWER] n={n} games/arm | floor: 95% resolution +-{fd:.2f} floors at sigma {sigma:.1f} "
        f"(unpaired worst case; the paired SE below is what actually decides)",
        f"[POWER] heart: {p * 100:.1f}% base rate -> 95% resolution +-{hd * 100:.1f} pp; "
        f"a 5 pp change needs ~{need} games/arm",
    ]
    if n < MIN_HEART_GAMES_PER_ARM:
        lines.append(
            f"[POWER][WARN] n={n} < {MIN_HEART_GAMES_PER_ARM}: a flat heart number here is NOT "
            "evidence of no effect. Report it as 'underpowered', or raise --games.")
    return lines
