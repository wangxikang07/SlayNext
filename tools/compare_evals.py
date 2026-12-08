"""Compare two `tools/eval_sim_search.py --dump` files on their common seeds.

Why this exists: single-batch floors have sd ~12 on 30 fixed seeds, so comparing
two run means (42.77 vs 35.07) throws away the fact that the two models played
the SAME seeds. Pairing per seed removes the run-to-run variance and is the only
way to call a 1-2 floor difference at this sample size.

Usage:
    python tools/compare_evals.py scratch/eval_a.json scratch/eval_b.json
    python tools/compare_evals.py a.json b.json --label-a epoch4 --label-b deployed
    python tools/compare_evals.py a.json b.json --mcnemar

The output is deliberately three lines: means, the paired difference with its
t-statistic, and the funnel counts (act-3 clear / act-4 reach / heart win), since
a mean-floor delta without the funnel cannot say WHERE the floors went.

--mcnemar adds one line per binary funnel metric: the discordant counts
(a-only / b-only) and the exact two-sided McNemar p. Floors are continuous and
get the paired t; act3_clear / act4_reach / heart_win are 0/1, and averaging
those hides the thing a gate cares about -- on how many seeds the arms actually
disagreed. Off by default so existing logs stay byte-identical.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys


def load_dump(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    rows = data.get("rows") or []
    by_seed = {}
    for r in rows:
        seed = r.get("seed")
        if seed is None:
            continue
        by_seed[seed] = r
    return {
        "path": path,
        "rows": by_seed,
        "n": int(data.get("n") or len(rows)),
        "mean_floor": data.get("mean_floor"),
        "mode": data.get("mode"),
        "sim_version": data.get("sim_version", ""),
        "battle_search_value": data.get("battle_search_value", ""),
        "macro_sha": data.get("macro_sha"),
        "battle_sha": data.get("battle_sha"),
        "macro_critic_sha": data.get("macro_critic_sha"),
        "playout_weights_sha": data.get("playout_weights_sha"),
        "search_prior": data.get("search_prior"),
        "search_root": data.get("search_root"),
        "search_prior_tau": data.get("search_prior_tau"),
        "playout_weights_len": data.get("playout_weights_len"),
        "playout_nnue_len": data.get("playout_nnue_len"),
        "force_campfire": data.get("force_campfire"),
        "force_cardpick": data.get("force_cardpick"),
        "force_boss_relic": data.get("force_boss_relic"),
        "force_shop": data.get("force_shop"),
        "force_map": data.get("force_map"),
    }


def provenance_warnings(a: dict, b: dict) -> list[str]:
    """Dumps made by different weights, or with the policy prior on in one arm only,
    are not two policies on the same model -- they are two experiments. A 2026-10-29
    pairing did exactly this by accident (the committed default is
    checkpoints/coevolution/best_*, the deployed jar is scratch/ep9_verify/*) and
    reported an 8-floor "prior effect" that was a weight swap. Older dumps carry no
    provenance, so a missing field is unknown, not equal."""
    notes = []
    for field, label in (("macro_sha", "macro weights"), ("battle_sha", "battle weights")):
        x, y = a.get(field), b.get(field)
        if x and y and x != y:
            notes.append(f"{label} differ: {x} vs {y}")
    pa, pb = a.get("search_prior"), b.get("search_prior")
    if pa is not None and pb is not None and pa != pb:
        notes.append(f"policy prior differs: a={'on' if pa else 'off'}, b={'on' if pb else 'off'}")
    if not (a.get("macro_sha") and b.get("macro_sha")):
        notes.append("one dump has no weight provenance (older format), so a weight swap cannot be ruled out")
    for field, label in (
        ("mode", "eval mode"),
        ("battle_search_value", "search value"),
        ("search_root", "search root"),
        ("search_prior_tau", "prior tau"),
        ("playout_weights_len", "playout weights len"),
        ("playout_nnue_len", "playout nnue len"),
        ("macro_critic_sha", "macro critic"),
        ("playout_weights_sha", "playout weights"),
        ("force_campfire", "force_campfire"),
        ("force_cardpick", "force_cardpick"),
        ("force_boss_relic", "force_boss_relic"),
        ("force_shop", "force_shop"),
        ("force_map", "force_map"),
    ):
        x, y = a.get(field), b.get(field)
        if x is not None and y is not None and x != y:
            notes.append(f"{label} differs: {x} vs {y}")
    return notes


# The funnel thresholds live here and only here: 51 is the Act-3 boss clear, 52
# the first Act-4 step (deliberately one apart, so a run that kills the Act-3
# boss but never enters Act 4 counts in act3_clear and not in act4_reach).
# BINARY_METRICS is derived from the same flags, so a McNemar test on a metric
# can never drift from the count the funnel line printed for it.
ACT3_CLEAR_FLOOR = 51
ACT4_REACH_FLOOR = 52
BINARY_METRICS = ("act3_clear", "act4_reach", "heart_win")


def _metric_flags(row: dict) -> dict:
    """One row's truth value per binary funnel metric (thresholds are the ones above)."""
    floor = int(row.get("floor", 0))
    return {
        "act3_clear": floor >= ACT3_CLEAR_FLOOR,
        "act4_reach": floor >= ACT4_REACH_FLOOR,
        "heart_win": bool(row.get("heart_win")),
    }


def _funnel(rows: list[dict]) -> dict:
    flags = [_metric_flags(r) for r in rows]
    return {
        "act3_clear": sum(1 for f in flags if f["act3_clear"]),
        "act4_reach": sum(1 for f in flags if f["act4_reach"]),
        "heart_win": sum(1 for f in flags if f["heart_win"]),
        "mean_hp": statistics.mean([float(r.get("hp", 0.0)) for r in rows]) if rows else 0.0,
    }


def binomial_two_sided(a_only: int, b_only: int) -> float:
    """Exact two-sided McNemar p over the discordant pairs.

    Under "the two arms are the same policy" every discordant seed is a coin
    flip, so the discordant count is Binomial(n = a_only + b_only, 0.5) and the
    two-sided p is twice the lower tail, capped at 1.0. n == 0 (the dumps agree
    on every seed) is p = 1.0 by definition, not a division by zero.

    Computed with integer arithmetic on purpose: the numerator is a sum of
    binomial coefficients and can exceed float range, so the single int/int
    division at the end is what keeps a 2000-seed dump from overflowing.
    """
    n = int(a_only) + int(b_only)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(int(a_only), int(b_only)) + 1))
    p = 2 * tail / 2 ** n
    return 1.0 if p > 1.0 else p


def _mcnemar(fa: list[dict], fb: list[dict]) -> list[dict]:
    """One exact McNemar row per binary funnel metric, on seeds in BOTH dumps.

    fa/fb are already aligned on the common seeds by compare(); doing it here
    again would be a second definition of "common", which is how two tools end
    up disagreeing about how many seeds they compared.
    """
    rows = []
    for metric in BINARY_METRICS:
        a_only = b_only = 0
        for x, y in zip(fa, fb):
            ta, tb = _metric_flags(x)[metric], _metric_flags(y)[metric]
            if ta and not tb:
                a_only += 1
            elif tb and not ta:
                b_only += 1
        rows.append({"metric": metric, "a_only": a_only, "b_only": b_only,
                     "p": binomial_two_sided(a_only, b_only)})
    return rows


def required_n(delta: float, sd: float) -> int:
    """Paired seed count needed to call an effect of `delta` floors at 80% power.

    n = (1.96 + 0.8416)^2 * sd^2 / delta^2 for a two-sided 5% paired t-test.
    `sd` is the sd of PER-SEED DIFFERENCES, so pairing is already priced in: with
    sd ~ 12 (single-arm floors) two arms need ~1131 paired seeds to see +1.0 floor,
    which is why the old 30-seed dumps could not resolve anything under ~2 floors.
    Degenerate inputs (delta 0, sd 0) return 0 = "no seeds would help", not 1.
    """
    if delta == 0 or sd == 0:
        return 0
    return int(math.ceil(7.849 * (float(sd) / float(delta)) ** 2))


def _fmt_p(p: float) -> str:
    """4 decimals like the example line (p=0.0386); scientific when that would print 0.0000."""
    return f"{p:.4f}" if p >= 1e-4 else f"{p:.2e}"


def compare(a: dict, b: dict, mcnemar: bool = False) -> dict:
    common = sorted(set(a["rows"]) & set(b["rows"]))
    if not common:
        raise SystemExit(f"no common seeds between {a['path']} and {b['path']}")
    fa = [a["rows"][s] for s in common]
    fb = [b["rows"][s] for s in common]
    diffs = [float(x.get("floor", 0)) - float(y.get("floor", 0)) for x, y in zip(fa, fb)]
    mean_diff = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    se = sd / math.sqrt(len(diffs)) if diffs else float("nan")
    t = mean_diff / se if se else float("nan")
    out = {
        "n_common": len(common),
        "n_a": len(a["rows"]),
        "n_b": len(b["rows"]),
        "mean_a": statistics.mean([float(r.get("floor", 0)) for r in fa]),
        "mean_b": statistics.mean([float(r.get("floor", 0)) for r in fb]),
        "mean_diff": mean_diff,
        "se": se,
        "t": t,
        "ci95": (mean_diff - 1.96 * se, mean_diff + 1.96 * se),
        "a_better": sum(1 for d in diffs if d > 0),
        "b_better": sum(1 for d in diffs if d < 0),
        "tied": sum(1 for d in diffs if d == 0),
        "funnel_a": _funnel(fa),
        "funnel_b": _funnel(fb),
        "same_rules": a["sim_version"] == b["sim_version"],
        "provenance": provenance_warnings(a, b),
        "sim_version_a": a["sim_version"],
        "sim_version_b": b["sim_version"],
    }
    # Opt-in: the key is absent (not empty) unless asked for, so a --json dump of
    # the default run keeps the exact shape older consumers were written against.
    if mcnemar:
        out["mcnemar"] = _mcnemar(fa, fb)
    return out


def report(a: dict, b: dict, label_a: str, label_b: str, out: dict, power: bool = False) -> str:
    lines = []
    lines.append(f"rules: {out['sim_version_a'] or '?'} (a) vs {out['sim_version_b'] or '?'} (b)"
                 + ("" if out["same_rules"] else "  [WARN] different rule sets: a floor is a")
                 + ("" if out["same_rules"] else " property of weights AND rules"))
    lines.append(f"seeds: {out['n_common']} common (a has {out['n_a']}, b has {out['n_b']})")
    lines.append(f"mean floor: {label_a} {out['mean_a']:.2f} | {label_b} {out['mean_b']:.2f} "
                 f"| paired diff {out['mean_diff']:+.2f} +- {out['se']:.2f} (t={out['t']:.2f}) "
                 f"| 95% CI [{out['ci95'][0]:+.2f}, {out['ci95'][1]:+.2f}]")
    lines.append(f"per-seed: a better {out['a_better']}, b better {out['b_better']}, "
                 f"tied {out['tied']}")
    fa, fb = out["funnel_a"], out["funnel_b"]
    lines.append(f"funnel: act3 clear {fa['act3_clear']}/{fb['act3_clear']} | "
                 f"act4 reach {fa['act4_reach']}/{fb['act4_reach']} | "
                 f"heart win {fa['heart_win']}/{fb['heart_win']} | "
                 f"mean hp {fa['mean_hp']:.1f}/{fb['mean_hp']:.1f}")
    for m in out.get("mcnemar") or []:
        lines.append(f"mcnemar {m['metric']}: a-only {m['a_only']} | b-only {m['b_only']} "
                     f"| p={_fmt_p(m['p'])}")
    if power:
        sd_paired = out["se"] * math.sqrt(out["n_common"]) if out["n_common"] else 0.0
        need = required_n(1.0, sd_paired)
        lines.append(f"power: sd of the paired diff {sd_paired:.2f} -> a true +1.0 floor needs "
                     f"~{need} paired seeds (this run: {out['n_common']}); underpowered runs "
                     f"report 'inside the noise', which is not 'no effect'")
    verdict = ("a is better" if out["ci95"][0] > 0 else
               "b is better" if out["ci95"][1] < 0 else "inside the noise")
    lines.append(f"verdict: {verdict} (the CI on the paired difference "
                 f"{'excludes' if verdict != 'inside the noise' else 'includes'} zero)")
    text = "\n".join(lines)
    print(text)
    if not out["same_rules"]:
        print("[WARN] the two dumps were produced under different SIM_VERSIONs; the"
              " paired diff subtracts two different games, not two policies.")
    for note in out["provenance"]:
        print(f"[WARN] provenance: {note}")
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="baseline dump (tools/eval_sim_search.py --dump)")
    ap.add_argument("b", help="candidate dump")
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    ap.add_argument("--json", default=None, help="write the comparison as JSON here")
    ap.add_argument("--mcnemar", action="store_true",
                    help="also run an exact two-sided McNemar on the binary funnel metrics "
                         "(act3_clear / act4_reach / heart_win) over the common seeds; "
                         "prints one line per metric and adds result['mcnemar']")
    ap.add_argument("--power", action="store_true",
                    help="also print how many paired seeds a +1.0-floor effect would need "
                         "at 80%% power for this pairing (off by default: existing output "
                         "stays byte-identical)")
    args = ap.parse_args(argv)

    a, b = load_dump(args.a), load_dump(args.b)
    out = compare(a, b, mcnemar=args.mcnemar)
    report(a, b, args.label_a or args.a, args.label_b or args.b, out, power=args.power)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"[COMPARE] wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
