#!/usr/bin/env python3
"""One-screen summary of a training run log, with consistent denominators.

Every "is it getting better?" question in this project has tripped over the
denominator: heart wins were once measured against ALL full runs, then against
Act-4 entries, then against a pooled set that silently mixed reverse-curriculum
branches into the Act-4 count. This tool reads a run log and reports each rate
with the denominator it actually used, plus a Wilson interval, so two runs can be
compared without re-deriving the arithmetic by hand.

Usage
  .venv\\Scripts\\python.exe tools/run_report.py scratch/ep6/run.log
  .venv\\Scripts\\python.exe tools/run_report.py scratch/ep*/run.log --json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import statistics
import sys


def read_text(path: str) -> str:
    """PowerShell `>` redirects write UTF-16LE; the trainer's own tee writes UTF-8."""
    raw = open(path, "rb").read()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if raw[:3] == b"\xef\xbb\xbf":
        return raw[3:].decode("utf-8", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass
    # The trainer writes ONNX-export lines through the Windows console codec, so a
    # mixed log is mostly ASCII with a few cp936 bytes (e.g. the delta in
    # "max|logits|"). Decoding that as utf-16 "succeeds" and silently halves the
    # log -- which is how a ladder could report "no [STEP] telemetry" on a full run.
    try:
        return raw.decode("gbk")
    except UnicodeDecodeError:
        return raw.decode("utf-16", errors="replace")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


STEP_RE = re.compile(
    r"\[STEP (\d+)/(\d+)\].*?Standard Floor: ([\d.]+).*?Act EMA: \[([\d.]+)%, ([\d.]+)%, ([\d.]+)%\]"
    r".*?(\d+) g/h.*?batch ([\d.]+)s = rollout ([\d.]+)s \+ learner ([\d.]+)s")
A4_RE = re.compile(r"Keys: (\d+) \(A4: ([\d.]+)%\)")
RUN_RE = re.compile(
    r"\[RUN (\d+)/(\d+)\] full runs (\d+) \| mean floor ([\d.]+) \| Act3 clear (\d+) \(([\d.]+)%\)"
    r" \| Act4 reach (\d+) \| HEART WIN (\d+)/(\d+)")
# Pooled [RUN-CUM] line -- the ONLY line a curriculum rung may be judged on
# (a single [RUN] line is ~64 runs, batch-to-batch heart sd ~3.8pp).
CUM_RE = re.compile(
    r"\[RUN-CUM (\d+)/(\d+)\] pooled (\d+) runs \| mean floor ([\d.]+) "
    r"\| Act3 clear (\d+) \(([\d.]+)%\) \| Act4 reach (\d+) "
    r"\| HEART WIN (\d+)/(\d+) \(([\d.]+)%\) \| keys (\d+)%/(\d+)%/(\d+)% "
    r"\| cards (\d+)/(\d+)"
    r"(?: \| boss relics (\d+))?"
    r"(?: \| chest (\d+)/(\d+) steps \| key (\d+)/(\d+) taken)?"
    # Added 2026-10-29: pooled campfire mix, so the recall rung has a
    # decision-level readout instead of a ratio that the rotate doping can fake.
    r"(?: \| recall (\d+)/(\d+) campfire)?")
AUX_RE = re.compile(r"\[(?:AUX|PHI/\w+) \d+/\d+\] P(?:\(heart\|Act4\)|_aux@Act4) over last (\d+)"
                    r" (?:Act-4 )?entries? \| mean pred ([\d.]+) \| realised ([\d.]+)% \| AUC ([\d.]+)"
                    r"(?: \| gate (on|off))?")
REWARD_RE = re.compile(r"\[REWARD (\d+)/\d+\] macro steps (\d+) \| floor ([\d.-]+) \(([\d.]+)%\) "
                       r"hp ([\d.-]+) \(([\d.-]+)%\) win ([\d.-]+) \(([\d.]+)%\)")
PHI_RE = re.compile(r"\[DECK-PHI (\d+)/\d+\] refit on (\d+) decks / (\d+) wins \| CV AUC ([\d.]+)")
BATTLE_RE = re.compile(r"\[BATTLE\] update (\d+) samples \| mb (\d+) x (\d+) epochs = (\d+) steps "
                       r"\| ([\d.]+)s = ([\d.]+) ms/step \| ([\d,]+) samples/s")


def _parse_text(text: str) -> dict:
    """Fallback path: recover the same records from the human-facing log lines.

    Kept because old logs have no events.jsonl and because the fallback is the
    thing that has to agree with the structured path -- a divergence between the
    two is a bug in one of them, not a preference.
    """
    steps, runs, aux, rewards, phis, battles, cums = [], [], [], [], [], [], []
    for line in text.splitlines():
        m = STEP_RE.search(line)
        if m:
            a4m = A4_RE.search(line)
            steps.append(dict(done=int(m.group(1)), total=int(m.group(2)),
                              floor=float(m.group(3)),
                              act1=float(m.group(4)), act2=float(m.group(5)), act3=float(m.group(6)),
                              a4=(float(a4m.group(2)) if a4m else None),
                              gph=int(m.group(7)), batch=float(m.group(8)),
                              rollout=float(m.group(9)), learner=float(m.group(10))))
            continue
        m = CUM_RE.search(line)
        if m:
            cums.append(dict(done=int(m.group(1)), n=int(m.group(3)),
                             floor=float(m.group(4)), act3=int(m.group(5)),
                             act3_pct=float(m.group(6)), act4=int(m.group(7)),
                             heart=int(m.group(8)), heart_pct=float(m.group(10)),
                             keys=[int(m.group(11)), int(m.group(12)), int(m.group(13))],
                             card_picks=int(m.group(14)), card_offers=int(m.group(15)),
                             boss_relics=(int(m.group(16)) if m.group(16) else None),
                             chest_offers=(int(m.group(17)) if m.group(17) else None),
                             treasure_steps=(int(m.group(18)) if m.group(18) else None),
                             key_takes=(int(m.group(19)) if m.group(19) else None),
                             key_offers=(int(m.group(20)) if m.group(20) else None),
                             recall_takes=(int(m.group(21)) if m.group(21) else None),
                             campfire_steps=(int(m.group(22)) if m.group(22) else None)))
            continue
        m = RUN_RE.search(line)
        if m:
            runs.append(dict(done=int(m.group(1)), full=int(m.group(3)), mean_floor=float(m.group(4)),
                             a3=int(m.group(5)), a4=int(m.group(7)),
                             heart=int(m.group(8)), denom=int(m.group(9))))
            continue
        m = AUX_RE.search(line)
        if m:
            aux.append(dict(n=int(m.group(1)), pred=float(m.group(2)),
                            realised=float(m.group(3)), auc=float(m.group(4)),
                            gate=(m.group(5) or "")))
            continue
        m = REWARD_RE.search(line)
        if m:
            rewards.append(dict(done=int(m.group(1)), steps=int(m.group(2)),
                                floor=float(m.group(3)), floor_pct=float(m.group(4)),
                                hp=float(m.group(5)), hp_pct=float(m.group(6)),
                                win=float(m.group(7)), win_pct=float(m.group(8))))
            continue
        m = PHI_RE.search(line)
        if m:
            phis.append(dict(done=int(m.group(1)), decks=int(m.group(2)),
                             wins=int(m.group(3)), cv_auc=float(m.group(4))))
            continue
        m = BATTLE_RE.search(line)
        if m:
            battles.append(dict(samples=int(m.group(1)), steps=int(m.group(4)),
                                secs=float(m.group(5)), ms_step=float(m.group(6)),
                                sps=int(m.group(7).replace(",", ""))))

    return dict(steps=steps, runs=runs, aux=aux, rewards=rewards, phis=phis,
                battles=battles, cums=cums)


EVENT_KINDS = {"step": "steps", "run_batch": "runs", "run_cum": "cums", "aux": "aux",
               "reward": "rewards", "deck_phi": "phis", "battle": "battles"}


def default_events_path(log_path: str) -> str:
    """Where the trainer puts the structured twin of `log_path`."""
    stem, _ext = os.path.splitext(log_path)
    return stem + ".events.jsonl"


def _parse_events(path: str) -> dict:
    """Read the trainer's structured telemetry (one JSON object per line).

    Unknown kinds are ignored on purpose: the trainer may add events before this
    reader learns about them, and an unknown record must not break a report.
    A truncated final line (process killed mid-write) is skipped, not fatal.
    """
    out: dict = {name: [] for name in EVENT_KINDS.values()}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            bucket = EVENT_KINDS.get(rec.get("kind"))
            if not bucket:
                continue
            rec.pop("kind", None)
            rec.pop("t", None)
            out[bucket].append(rec)
    return out


def summarize(path: str, events_path: str = "", prefer_events: bool = True) -> dict:
    """Summarize one run. Structured telemetry wins; the log regex is the fallback."""
    ev = events_path or default_events_path(path)
    parsed = None
    source = "log-regex"
    if prefer_events and ev and os.path.exists(ev):
        try:
            parsed = _parse_events(ev)
        except OSError:
            parsed = None
        if parsed is not None and parsed["steps"]:
            source = "events"
        else:
            # The file exists but carries no usable [STEP] records (e.g. a run that
            # died before the first batch): still report whatever it has.
            source = "events" if parsed is not None and any(parsed.values()) else "log-regex"
            if source == "log-regex":
                parsed = None
    if parsed is None:
        parsed = _parse_text(read_text(path))
        ev = None
    steps, runs, aux, rewards, phis, battles, cums = (
        parsed["steps"], parsed["runs"], parsed["aux"], parsed["rewards"],
        parsed["phis"], parsed["battles"], parsed["cums"])

    out: dict = {"log": path, "source": source, "events": (ev if source == "events" else None)}
    if steps:
        last, first = steps[-1], steps[0]
        out["progress"] = f"{last['done']}/{last['total']}"
        out["batches"] = len(steps)
        # Throughput: median batch time is the honest number; the mean is destroyed
        # by a single slept/suspended batch (observed: one batch reported 14094 s).
        bt = [s["batch"] for s in steps]
        deltas = [
            int(steps[i]["done"]) - int(steps[i - 1]["done"])
            for i in range(1, len(steps))
            if isinstance(steps[i].get("done"), (int, float))
            and isinstance(steps[i - 1].get("done"), (int, float))
            and (int(steps[i]["done"]) - int(steps[i - 1]["done"])) > 0
        ]
        if deltas:
            batch_sz = int(round(statistics.median(deltas)))
        elif len(steps) == 1 and isinstance(steps[0].get("done"), (int, float)) and 0 < int(steps[0]["done"]) <= 64:
            batch_sz = int(steps[0]["done"])
        else:
            batch_sz = 64
        out["batch_s_median"] = round(statistics.median(bt), 1)
        out["batch_s_max"] = round(max(bt), 1)
        out["games_per_h_median"] = round(3600.0 / statistics.median(bt) * batch_sz, 0) if bt else None
        out["rollout_s_median"] = round(statistics.median([s["rollout"] for s in steps]), 1)
        out["learner_s_median"] = round(statistics.median([s["learner"] for s in steps]), 1)
        out["act_ema_first"] = [first["act1"], first["act2"], first["act3"]]
        out["act_ema_last"] = [last["act1"], last["act2"], last["act3"]]
        # Single-batch floor is *very* noisy (range 35-45 on identical weights), so
        # compare medians of the first and last third of the batches instead.
        third = max(1, len(steps) // 3)
        out["floor_first"] = round(statistics.median([s["floor"] for s in steps[:third]]), 2)
        out["floor_last"] = round(statistics.median([s["floor"] for s in steps[-third:]]), 2)
        out["act3_ema_first"] = round(statistics.median([s["act3"] for s in steps[:third]]), 1)
        out["act3_ema_last"] = round(statistics.median([s["act3"] for s in steps[-third:]]), 1)
        out["a4_ema_last"] = last["a4"]
    if runs:
        full = sum(r["full"] for r in runs)
        a4 = sum(r["a4"] for r in runs)
        heart = sum(r["heart"] for r in runs)
        out["full_runs"] = full
        out["act3_clear"] = sum(r["a3"] for r in runs)
        out["act3_clear_pct"] = round(100.0 * out["act3_clear"] / max(1, full), 1)
        out["act4_reach"] = a4
        out["heart_wins"] = heart
        out["heart_per_run_pct"] = round(100.0 * heart / max(1, full), 1)
        out["heart_per_act4_pct"] = round(100.0 * heart / max(1, a4), 1) if a4 else None
        lo, hi = wilson(heart, a4) if a4 else (float("nan"), float("nan"))
        out["heart_per_act4_wilson95"] = [round(100 * lo, 1), round(100 * hi, 1)] if a4 else None
        # Trend: split the batches in half so "is it learning?" has an answer that
        # is not just the last noisy batch.
        half = len(runs) // 2
        if half >= 2:
            for name, part in (("early", runs[:half]), ("late", runs[half:])):
                a4p = sum(r["a4"] for r in part)
                hp = sum(r["heart"] for r in part)
                out[f"heart_per_act4_{name}"] = (round(100.0 * hp / a4p, 1) if a4p else None)
                out[f"act3_clear_{name}_pct"] = round(
                    100.0 * sum(r["a3"] for r in part) / max(1, sum(r["full"] for r in part)), 1)
    if cums:
        c = cums[-1]
        out["cum_last"] = c
        # Decision-level mechanism rates, lifted to the top level because a gate
        # that has to reach into cum_last is a gate that will be read wrong once.
        if c.get("key_offers"):
            out["key_take_rate"] = round(c["key_takes"] / c["key_offers"], 4)
            out["key_offers"] = c["key_offers"]
        if c.get("campfire_steps"):
            out["recall_take_rate"] = round(c["recall_takes"] / c["campfire_steps"], 4)
            out["campfire_steps"] = c["campfire_steps"]
        if c["act4"]:
            lo, hi = wilson(c["heart"], c["act4"])
            out["cum_heart_per_act4_wilson95"] = [round(100 * lo, 1), round(100 * hi, 1)]
    if aux:
        out["aux_last"] = aux[-1]
    if rewards:
        out["reward_last"] = rewards[-1]
    if phis:
        out["deck_phi_refits"] = len(phis)
        out["deck_phi_last"] = phis[-1]
    if battles:
        out["battle_ms_step_median"] = round(statistics.median([b["ms_step"] for b in battles]), 1)
        out["battle_samples_per_s_median"] = round(statistics.median([b["sps"] for b in battles]), 0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize training-run telemetry")
    ap.add_argument("logs", nargs="+", help="run logs (globs allowed)")
    ap.add_argument("--json", action="store_true", help="dump the raw summary instead of a table")
    ap.add_argument("--events", default="",
                    help="Explicit events.jsonl (default: <log stem>.events.jsonl next to the log)")
    ap.add_argument("--no-events", action="store_true",
                    help="Ignore events.jsonl and parse the log text (exercises the fallback)")
    args = ap.parse_args()

    paths: list[str] = []
    for pat in args.logs:
        hit = sorted(glob.glob(pat))
        paths.extend(hit if hit else [pat])

    rows = [summarize(p, events_path=args.events, prefer_events=not args.no_events)
            for p in paths if os.path.exists(p)]
    if args.json:
        print(json.dumps(rows, indent=1, ensure_ascii=False))
        return
    for r in rows:
        print("=" * 78)
        print(f"{r['log']}")
        if r.get("events"):
            print(f"  data source       : events.jsonl ({r['events']})")
        else:
            print("  data source       : log text (regex fallback)")
        if "progress" not in r:
            print("  (no [STEP] telemetry found)")
            continue
        print(f"  progress          : {r['progress']} over {r['batches']} batches")
        print(f"  batch time        : median {r['batch_s_median']}s (max {r['batch_s_max']}s) "
              f"| rollout {r['rollout_s_median']}s | learner {r['learner_s_median']}s")
        print(f"  throughput        : ~{int(r['games_per_h_median'] or 0)} games/h (median batch)")
        print(f"  Act-1/2/3 EMA     : {r['act_ema_first']} -> {r['act_ema_last']}")
        print(f"  batch floor       : {r['floor_first']} -> {r['floor_last']} "
              f"(median of first/last third of batches) | Act-3 EMA median "
              f"{r['act3_ema_first']}% -> {r['act3_ema_last']}% | Act-4 reach EMA {r['a4_ema_last']}%")
        if "full_runs" in r:
            print(f"  full runs         : {r['full_runs']} | Act-3 clear {r['act3_clear']} "
                  f"({r['act3_clear_pct']}%) | Act-4 reach {r['act4_reach']}")
            print(f"  HEART WIN         : {r['heart_wins']} = {r['heart_per_run_pct']}% of runs, "
                  f"{r['heart_per_act4_pct']}% of Act-4 entries "
                  f"(Wilson95 {r['heart_per_act4_wilson95']}%)")
            if "heart_per_act4_early" in r:
                print(f"  trend (halves)    : P(heart|Act4) {r['heart_per_act4_early']}% -> "
                      f"{r['heart_per_act4_late']}% | Act-3 clear {r['act3_clear_early_pct']}% -> "
                      f"{r['act3_clear_late_pct']}%")
        if "cum_last" in r:
            c = r["cum_last"]
            line = (f"  pooled (RUN-CUM)  : {c['n']} runs | floor {c['floor']} | "
                    f"Act-3 clear {c['act3_pct']}% | Act-4 reach {c['act4']} | "
                    f"HEART {c['heart']}/{c['n']} = {c['heart_pct']}% of runs | "
                    f"keys {c['keys'][0]}%/{c['keys'][1]}%/{c['keys'][2]}% | "
                    f"cards {c['card_picks']}/{c['card_offers']}")
            if c.get("boss_relics"):
                line += f" | boss relics {c['boss_relics']}"
            if c.get("chest_offers"):
                line += (f" | chest {c['chest_offers']}/{c['treasure_steps']} steps"
                         f" | key {c['key_takes']}/{c['key_offers']} taken")
            if c.get("campfire_steps"):
                line += (f" | recall {c['recall_takes']}/{c['campfire_steps']} campfire"
                         f" ({100.0 * c['recall_takes'] / max(1, c['campfire_steps']):.1f}%)")
            print(line)
            if "cum_heart_per_act4_wilson95" in r:
                print(f"  pooled P(heart|A4): {c['heart']}/{c['act4']} Wilson95 "
                      f"{r['cum_heart_per_act4_wilson95']}%")
        if "reward_last" in r:
            w = r["reward_last"]
            print(f"  reward mix @{w['done']:5d}   : floor {w['floor_pct']}% | hp {w['hp_pct']}% "
                  f"| win {w['win_pct']}% (total {w['floor'] + w['hp'] + w['win']:.2f} over "
                  f"{w['steps']} macro steps)")
        if "aux_last" in r:
            a = r["aux_last"]
            _g = a.get("gate") or ""
            print(f"  aux head (online) : n={a['n']} pred {a['pred']} vs realised {a['realised']}% "
                  f"-> AUC {a['auc']}" + (f" | deck-phi gate {_g}" if _g else ""))
        if "deck_phi_last" in r:
            d = r["deck_phi_last"]
            print(f"  deck phi refits   : {r['deck_phi_refits']} | last @{d['done']} on "
                  f"{d['decks']} decks/{d['wins']} wins, CV AUC {d['cv_auc']}")
        if "battle_ms_step_median" in r:
            print(f"  battle learner    : {r['battle_ms_step_median']} ms/step, "
                  f"{int(r['battle_samples_per_s_median'])} samples/s")


if __name__ == "__main__":
    main()
