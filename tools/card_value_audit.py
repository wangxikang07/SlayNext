#!/usr/bin/env python
"""Card-level value audit over existing eval dumps.

Answers questions of the form "is drafting Iron Wave actually good?" from data we
already have, WITHOUT retraining: every eval dump records the final deck of every
seed, so a card's marginal value can be estimated from presence vs outcome.

The naive estimate is biased upwards: a card can only be in a deck that lived long
enough to be offered it.  We therefore stratify by (act reached bucket) x (deck
length bucket) and report a Mantel-Haenszel odds ratio, which compares decks that
got equally far and are equally large -- so the comparison is between runs that
had the same opportunity to draft the card.

This is still associational, not causal: a card that the policy drafts only when it
is already winning will look good.  Read the numbers as "which cards travel with
success at equal depth", not "adding this card gains floors".
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict

UPGRADE_RE = re.compile(r"\+\d*$")


def normalize(card: str) -> tuple[str, bool]:
    """'Strike_R+1' -> ('Strike_R', True); 'Bash+' -> ('Bash', True)."""
    m = UPGRADE_RE.search(card or "")
    if m:
        return card[: m.start()], True
    return card, False


def deck_set(cards) -> set[str]:
    return {normalize(c)[0] for c in cards or []}


def act_bucket(row: dict) -> int:
    floor = int(row.get("floor") or 0)
    if row.get("act4_reach"):
        return 4
    if floor <= 16:
        return 1
    if floor <= 33:
        return 2
    return 3


def len_bucket(n: int) -> str:
    if n <= 12:
        return "<=12"
    if n <= 16:
        return "13-16"
    if n <= 20:
        return "17-20"
    if n <= 24:
        return "21-24"
    return "25+"


def load_dumps(pattern: str, panel: str | None) -> list[dict]:
    out = []
    paths = sorted(set(glob.glob(pattern, recursive=True)))
    for p in paths:
        if os.path.basename(p).startswith("exp_ledger"):
            continue
        try:
            with open(p, "r", encoding="utf-8") as fh:
                d = json.load(fh)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            continue
        rows = d.get("rows") if isinstance(d, dict) else None
        if not isinstance(rows, list) or not rows:
            continue
        if not isinstance(rows[0], dict) or "deck_cards" not in rows[0]:
            continue
        master = None
        pan = d.get("panel")
        if isinstance(pan, dict):
            master = pan.get("master") or pan.get("panel_master")
        if panel and str(master) != str(panel):
            continue
        out.append({"path": p, "master": master, "rows": rows})
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - s) / d, (c + s) / d)


def stratum_table(rows, card: str, outcome: str, stratify_act: bool = False) -> dict[tuple, list[int]]:
    """stratum -> [with_pos, with_neg, without_pos, without_neg].

    Strata are deck-length buckets.  Act reached is deliberately NOT a default
    stratum: act3_clear is almost a restatement of "reached act 4", so conditioning
    on it removes the very variation we are measuring.  Use --min-floor to restrict
    the population to runs that reached a depth instead (a conditional design), and
    --stratify-act only for exploratory tables.
    """
    tab = defaultdict(lambda: [0, 0, 0, 0])
    for r in rows:
        has = card in deck_set(r.get("deck_cards"))
        ln = int(r.get("deck_len") or len(r.get("deck_cards") or []))
        key = (act_bucket(r), len_bucket(ln)) if stratify_act else (len_bucket(ln),)
        hit = bool(r.get(outcome))
        cell = 0 if has else 2
        tab[key][cell + (0 if hit else 1)] += 1
    return tab


def mantel_haenszel(tab: dict[tuple, list[int]]) -> dict:
    num = den = 0.0
    rs = []  # (a,b,c,d,n, R, S) for the variance term
    strata = used = 0
    for key, (a, b, c, d) in sorted(tab.items()):
        strata += 1
        if (a + b) == 0 or (c + d) == 0:
            continue
        n = a + b + c + d
        r = a * d / n
        s = b * c / n
        num += r
        den += s
        rs.append((r, s, a, b, c, d, n))
        if a * d > 0 and b * c > 0:
            used += 1
    if den <= 0 or num <= 0:
        return {"or": None, "lo": None, "hi": None, "strata": strata, "informative": used}
    or_ = num / den
    # Robins-Breslow-Greenland variance of log(MH OR)
    pr = ps = qr = qs = 0.0
    for r, s, a, b, c, d, n in rs:
        pr += (a + d) * r / n
        ps += (a + d) * s / n
        qr += (b + c) * r / n
        qs += (b + c) * s / n
    var = pr / (2 * num * num) + ps / (2 * num * den) + qr / (2 * den * den) + qs / (2 * den * num)
    se = math.sqrt(var) if var > 0 else float("nan")
    lo = math.exp(math.log(or_) - 1.96 * se) if se == se else None
    hi = math.exp(math.log(or_) + 1.96 * se) if se == se else None
    return {"or": or_, "lo": lo, "hi": hi, "strata": strata, "informative": used}


def analyse(rows, outcomes, min_presence=0.005, stratify_act=False):
    total = len(rows)
    present = Counter()
    copies = Counter()
    for r in rows:
        ids = [normalize(c)[0] for c in r.get("deck_cards") or []]
        counts = Counter(ids)
        for cid, k in counts.items():
            present[cid] += 1
            copies[cid] += k
    cards = []
    for cid, n in present.items():
        if n / total < min_presence:
            continue
        rec = {
            "card": cid,
            "runs": n,
            "presence": n / total,
            "mean_copies": copies[cid] / n,
        }
        for outcome in outcomes:
            rec[outcome] = mantel_haenszel(stratum_table(rows, cid, outcome, stratify_act))
            k_with = sum(1 for r in rows if cid in deck_set(r.get("deck_cards")) and r.get(outcome))
            rec[outcome + "_rate_with"] = k_with / n
        cards.append(rec)
    return {"runs": total, "cards": cards}


def fmt_or(blk: dict) -> str:
    if blk.get("or") is None:
        return "     n/a     "
    lo = "" if blk.get("lo") is None else f"{blk['lo']:.2f}"
    hi = "" if blk.get("hi") is None else f"{blk['hi']:.2f}"
    return f"{blk['or']:6.2f} [{lo:>5},{hi:>5}]"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default="scratch/**/*.json", help="glob for eval dumps")
    ap.add_argument("--panel-master", default=None, help="only dumps whose panel.master matches")
    ap.add_argument("--all", action="store_true", help="merge every caliber found")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--card", default=None)
    ap.add_argument("--min-presence", type=float, default=0.005)
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--outcomes", default="act3_clear,act4_reach,heart_win")
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--min-floor", type=int, default=None,
                    help="keep only runs whose floor is >= N (conditional design: "
                         "e.g. 34 = everyone who entered act 3)")
    ap.add_argument("--max-floor", type=int, default=None)
    ap.add_argument("--stratify-act", action="store_true",
                    help="add act-reached to the stratum (exploratory; over-controls act3_clear)")
    args = ap.parse_args(argv)

    dumps = load_dumps(args.sources, None if (args.all or args.discover) else args.panel_master)
    if args.discover:
        by_master = Counter()
        for d in dumps:
            by_master[str(d["master"])] += 1
            print(f"{d['path']:60s} rows={len(d['rows']):4d} master={d['master']}")
        print("\nmasters found:", dict(by_master))
        return 0
    if not dumps:
        print("no dumps found for that selector", file=sys.stderr)
        return 2

    rows = [r for d in dumps for r in d["rows"]]
    masters = sorted({str(d["master"]) for d in dumps})
    if args.min_floor is not None:
        rows = [r for r in rows if int(r.get("floor") or 0) >= args.min_floor]
    if args.max_floor is not None:
        rows = [r for r in rows if int(r.get("floor") or 0) <= args.max_floor]
    outcomes = [o.strip() for o in args.outcomes.split(",") if o.strip()]
    keep = [o for o in outcomes if any(o in r for r in rows[:1])]
    if len(keep) != len(outcomes):
        print(f"note: outcomes not present in these rows were dropped: {sorted(set(outcomes) - set(keep))}")
        outcomes = keep
    pop = "" if args.min_floor is None and args.max_floor is None else f" population=floor[{args.min_floor},{args.max_floor}]"
    print(f"dumps={len(dumps)} runs={len(rows)} calibers={masters}{pop}")
    print("WARNING: associational, not causal. MH stratifies on deck-length buckets;")
    print("         a card drafted only when already ahead still looks positive here.\n")

    res = analyse(rows, outcomes, args.min_presence, args.stratify_act)

    if args.card:
        cid = normalize(args.card)[0]
        hit = next((c for c in res["cards"] if c["card"] == cid), None)
        if hit is None:
            near = [c["card"] for c in res["cards"] if cid.lower() in c["card"].lower()][:10]
            print(f"{cid}: not present (or below min presence). near matches: {near}")
            return 1
        print(f"card {cid}: in {hit['runs']}/{res['runs']} runs ({hit['presence']*100:.1f}%), "
              f"mean copies {hit['mean_copies']:.2f}")
        for outcome in outcomes:
            blk = hit[outcome]
            print(f"  {outcome:12s} rate_with={hit[outcome+'_rate_with']*100:5.1f}%  MH OR {fmt_or(blk)}"
                  f"  strata={blk['strata']} informative={blk['informative']}")
        tab = stratum_table(rows, cid, outcomes[0], args.stratify_act)
        print(f"  strata detail for {outcomes[0]}:")
        for key, (a, b, c, d) in sorted(tab.items()):
            label = f"act{key[0]} " if len(key) > 1 else ""
            print(f"    {label}len{key[-1]:>3s}: with {a}/{a+b}  without {c}/{c+d}")
        return 0

    for outcome in outcomes:
        graded = [c for c in res["cards"]
                  if c[outcome]["or"] is not None and c[outcome]["informative"] >= 3]
        graded.sort(key=lambda c: (-c[outcome]["or"], c["card"]))
        print(f"=== {outcome}: MH odds ratio, top {args.top} positive ===")
        for c in graded[: args.top]:
            print(f"  {c['card']:24s} OR {fmt_or(c[outcome])} strata={c[outcome]['informative']:3d} "
                  f"presence={c['presence']*100:5.1f}% copies={c['mean_copies']:.2f}")
        print(f"=== {outcome}: top {args.top} negative ===")
        for c in graded[-args.top:][::-1]:
            print(f"  {c['card']:24s} OR {fmt_or(c[outcome])} strata={c[outcome]['informative']:3d} "
                  f"presence={c['presence']*100:5.1f}% copies={c['mean_copies']:.2f}")
        print()

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"dumps": len(dumps), "calibers": masters, "result": res}, fh, indent=1)
        print("wrote", args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
