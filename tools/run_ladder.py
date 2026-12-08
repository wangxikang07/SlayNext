#!/usr/bin/env python3
"""Run the key ladder unattended: one phase at a time, gated, warm-started.

The ladder is serial by construction -- concurrent heavy jobs cost 2.75x
throughput (measured 2377 -> 863 games/hour), and each rung has to be warm-started
from the previous rung's weights. That means hours of wall clock, and every
hand-off is a chance to lose them. This driver chains the phases, carries the
champion pool and the deck log forward, and refuses to climb if a rung did not
actually learn its mechanism.

Why the phases look like this
-----------------------------
* keys=3  -- deck building. Every Act-3 clear enters Act 4 with the run's own
             deck, so the +3.0 heart bounty lands on the real terminal and the
             gradient reaches the card rewards. This is the rung that raises
             P(heart | Act 4); the measured wall is the deck, not the piloting.
* keys=2  -- one mechanism at a time, PINNED (--scaffold-key-mode), because the
             rotating default gives each of Recall / chest / burning elite only a
             third of the stage and the three are not comparable problems
             (real collection rates measured 2026-10-18: emerald 82%, chest 27%,
             campfire Recall 2%).
* keys=1  -- two mechanisms at once.
* keys=0  -- the real game. This is the rung that produces a deployable model.

Exploration is `symmetric` on every rung below keys=3. The legacy schedule
raises the campfire epsilon to 0.30/0.15 only when Recall is offered and forces
0.60/0.40 random chest choices -- i.e. hand-written priors for exactly the two
mechanisms being learned, which the P0 work order forbids.

Usage
  .venv\\Scripts\\python.exe tools/run_ladder.py --start deck2 --games 4000
  .venv\\Scripts\\python.exe tools/run_ladder.py --start recall2 --games 2000 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from slay_next.engine_version import guard
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from tools.run_report import summarize  # noqa: E402

PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
TRAINER = os.path.join(ROOT, "slay_next", "training", "train_coevolution.py")
DECKS_POOLS = [
    "scratch/ep3/champion_decks.json",
    "scratch/ep4/champion_decks.json",
    "scratch/deck5/champion_decks.json",
    "scratch/deck6/champion_decks.json",
]
DECK_LOG = "scratch/deck_log.jsonl"

PHASES = [
    {"name": "deck", "keys": 3, "mode": "rotate", "mechanism": None},
    {"name": "recall", "keys": 2, "mode": "no-ruby", "mechanism": "recall"},
    {"name": "chest", "keys": 2, "mode": "no-sapphire", "mechanism": "chest"},
    {"name": "keys1", "keys": 1, "mode": "no-ruby", "mechanism": None},
    {"name": "real", "keys": 0, "mode": "rotate", "mechanism": None},
]

# Per-mechanism acceptance thresholds (docs/plans/2026-10-29-roadmap-review.md 2.3).
# The Act-4/Act-3 ratio alone is NOT enough on a pinned rung: every pinned rung
# also runs --scaffold-key-rotate-prob 0.2, which hands the withheld key out for
# free on ~20% of runs, so a 0.30 ratio is reachable with the mechanism still
# unlearned. The rung therefore has to move its OWN decision rate.
MIN_KEY_OFFERS = 300        # below this the chest trade-off was barely exercised
MIN_KEY_TAKE_RATE = 0.50    # key_takes / key_offers: the sapphire trade-off, learned
MIN_CAMPFIRE_STEPS = 150    # campfire decisions seen (Recall is offered at ~all of them)
MIN_RECALL_TAKE_RATE = 0.10 # recall_takes / campfire_steps: 0.02 in the legacy policy


def trainer_running() -> bool:
    """Refuse to start a second trainer: concurrency costs 2.75x throughput."""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
             "Where-Object { $_.CommandLine -like '*train_coevolution*' }).Count"],
            capture_output=True, text=True, timeout=60)
        return int((out.stdout or "0").strip() or 0) > 0
    except Exception:
        return False


def build_cmd(phase: dict, games: int, prev_dir: str | None, init_prefix: str | None = None) -> list[str]:
    name = phase["name"]
    ck = os.path.join(ROOT, "scratch", f"ladder_{name}")
    cmd = [PY, TRAINER,
           "--games", str(games), "--batch", "64", "--workers", "12", "--mcts-sims", "25",
           "--scaffold-keys", str(phase["keys"]),
           "--scaffold-key-mode", phase["mode"],
           "--scaffold-keys-decay-steps", "100000",
           "--scaffold-act4-prob", "0",
           "--macro-hp-mode", "delta",
           "--macro-deck-potential", "data/deck_potential.json",
           # 0.0, not 3.0: the PBRS potential was measured to be ANTI-informative
           # (tools/probe_aux_potential.py on 24 real Act-3 clear loadouts x 4
           # games: phi at Act-4 entry 0.0052 vs a realised 20.8%, AUC 0.393,
           # Spearman -0.269 -- the decks that won 4/4 had the LOWEST phi). It
           # cannot change the optimal policy (telescoping), but it mis-assigns
           # credit along exactly the deck-quality axis this curriculum is trying
           # to learn. Re-enable only when [AUX] reports an online AUC > 0.5.
           "--macro-heart-potential", "0.0",
           "--macro-deck-potential-refit-every", "500",
           "--macro-deck-potential-pool", DECK_LOG, *DECKS_POOLS,
           "--deck-log", DECK_LOG,
           "--double-buffer", "--staleness", "1",
           "--battle-batch-size", "512", "--battle-amp",
           "--ckpt-every", "8",
           "--ckpt-dir", ck,
           "--eval-every", "1024",
           "--no-export",
           "--reward-report-every", "200"]
    if phase["keys"] < 3:
        cmd += ["--macro-explore", "symmetric", "--macro-explore-eps", "0.15"]
    if phase["mode"] != "rotate":
        # Keep the two untrained key mechanisms alive during a long pinned rung.
        cmd += ["--scaffold-key-rotate-prob", "0.2"]
    if prev_dir:
        for kind in ("macro", "battle"):
            prev = os.path.join(ROOT, "scratch", f"ladder_{prev_dir}", f"latest_{kind}.pt")
            if os.path.exists(prev):
                cmd += [f"--load-{kind}", prev]
    elif init_prefix:
        for kind in ("macro", "battle"):
            candidate = init_prefix.replace("*", f"{kind}.pt")
            if not os.path.exists(candidate):
                candidate = os.path.join(init_prefix, f"latest_{kind}.pt")
            if os.path.exists(candidate):
                cmd += [f"--load-{kind}", candidate]
    return cmd


def gate(phase: dict, summary: dict) -> tuple[bool, str]:
    """Acceptance test for a rung.

    The rung exists to learn ONE mechanism, so the test is whether that mechanism
    actually delivers Act-4 entries. `act4_per_act3` is the direct readout: with
    the key pre-granted it is ~1.0, with it withheld it is the probability that
    the policy collects it.
    """
    a3 = summary.get("act3_clear", 0)
    a4 = summary.get("act4_reach", 0)
    if a3 < 40:
        return False, f"too few Act-3 clears to judge ({a3}); the rung did not even run"
    ratio = a4 / max(1, a3)
    if phase["keys"] >= 3:
        if ratio < 0.9:
            return False, f"keys=3 but Act-4 reach / Act-3 clear = {ratio:.2f} (expect ~1.0)"
    else:
        if ratio < 0.30:
            return False, (f"{phase['mode']}: Act-4 reach / Act-3 clear = {ratio:.2f} < 0.30 -- "
                           f"the mechanism was not learned; do NOT climb with an unlearned key")
    if summary.get("act3_clear_pct", 0) < 15.0:
        return False, f"Act-3 clear collapsed to {summary.get('act3_clear_pct')}%"
    mech = phase.get("mechanism")
    if mech == "chest":
        offers = summary.get("key_offers") or 0
        rate = summary.get("key_take_rate")
        if offers < MIN_KEY_OFFERS:
            return False, (f"chest rung: only {offers} key offers (< {MIN_KEY_OFFERS}); the "
                           f"trade-off was not exercised enough to judge")
        if rate is None or rate < MIN_KEY_TAKE_RATE:
            return False, (f"chest rung: key taken on {100.0 * (rate or 0.0):.0f}% of "
                           f"{offers} offers (< {100.0 * MIN_KEY_TAKE_RATE:.0f}%) -- the "
                           f"sapphire trade-off was not learned")
    if mech == "recall":
        steps = summary.get("campfire_steps") or 0
        rate = summary.get("recall_take_rate")
        if steps < MIN_CAMPFIRE_STEPS:
            return False, (f"recall rung: only {steps} campfire decisions seen "
                           f"(< {MIN_CAMPFIRE_STEPS}); not enough Recall exposure to judge")
        if rate is None or rate < MIN_RECALL_TAKE_RATE:
            return False, (f"recall rung: Recall chosen on {100.0 * (rate or 0.0):.1f}% of "
                           f"{steps} campfire decisions (< {100.0 * MIN_RECALL_TAKE_RATE:.0f}%) "
                           f"-- the ruby key is still being ignored")
    detail = f"Act-4/Act-3 = {ratio:.2f}, Act-3 clear {summary.get('act3_clear_pct')}%"
    if mech == "chest":
        detail += f", key taken {100.0 * (summary.get('key_take_rate') or 0.0):.0f}% of {summary.get('key_offers')}"
    if mech == "recall":
        detail += (f", Recall {100.0 * (summary.get('recall_take_rate') or 0.0):.1f}% of "
                   f"{summary.get('campfire_steps')}")
    return True, detail


def main() -> None:
    guard()
    ap = argparse.ArgumentParser(description="Unattended key-ladder driver")
    ap.add_argument("--start", default=PHASES[0]["name"],
                    help=f"phase to start at: {[p['name'] for p in PHASES]}")
    ap.add_argument("--games", type=int, default=4000, help="games per rung")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--report", default="scratch/ladder_report.json")
    ap.add_argument("--init", default="",
                    help="initial weights path or prefix to warm start the first phase (e.g. scratch/ep4/latest_*)")
    args = ap.parse_args()

    names = [p["name"] for p in PHASES]
    if args.start not in names:
        raise SystemExit(f"--start must be one of {names}")
    idx = names.index(args.start)

    if not args.dry_run and trainer_running():
        raise SystemExit("a trainer is already running; the ladder needs the machine to itself")

    prev = None
    if idx > 0:
        prev = PHASES[idx - 1]["name"]
    report = []
    for phase in PHASES[idx:]:
        name = phase["name"]
        ck = os.path.join(ROOT, "scratch", f"ladder_{name}")
        os.makedirs(ck, exist_ok=True)
        # Carry the champion pool forward so annealing rollouts start from decks
        # the previous rung actually built instead of a stale 150-deck snapshot.
        if prev:
            src = os.path.join(ROOT, "scratch", f"ladder_{prev}", "champion_decks.json")
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(ck, "champion_decks.json"))
        if not os.path.exists(os.path.join(ck, "champion_decks.json")):
            shutil.copyfile(os.path.join(ROOT, "checkpoints", "coevolution", "champion_decks.json"),
                            os.path.join(ck, "champion_decks.json"))

        init_p = args.init if (phase == PHASES[idx] and args.init) else None
        cmd = build_cmd(phase, args.games, prev, init_prefix=init_p)
        log = os.path.join(ck, "run.log")
        print("=" * 78)
        print(f"[LADDER] phase {name} (keys={phase['keys']}, mode={phase['mode']}, "
              f"games={args.games}) -> {ck}")
        print("  " + " ".join(cmd[1:]))
        if args.dry_run:
            report.append({"phase": name, "dry_run": True})
            prev = name
            continue

        t0 = time.time()
        with open(log, "wb") as f:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        dur = time.time() - t0
        s = summarize(log) if os.path.exists(log) else {}
        ok, why = gate(phase, s)
        entry = {"phase": name, "returncode": rc, "seconds": round(dur),
                 "gate_pass": ok, "gate_reason": why,
                 "act3_clear_pct": s.get("act3_clear_pct"),
                 "act4_reach": s.get("act4_reach"),
                 "heart_per_act4_pct": s.get("heart_per_act4_pct"),
                 "heart_per_act4_wilson95": s.get("heart_per_act4_wilson95"),
                 "games_per_h_median": s.get("games_per_h_median")}
        report.append(entry)
        with open(os.path.join(ROOT, args.report), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        print(f"[LADDER] {name}: rc={rc} after {dur / 60:.0f} min | gate "
              f"{'PASS' if ok else 'FAIL'}: {why}")
        print(f"[LADDER]   Act-3 clear {s.get('act3_clear_pct')}% | Act-4 reach "
              f"{s.get('act4_reach')} | P(heart|Act4) {s.get('heart_per_act4_pct')}% "
              f"{s.get('heart_per_act4_wilson95')}")
        if rc != 0 or not ok:
            print(f"[LADDER] stopping at {name}: {'trainer failed' if rc else 'gate failed'}")
            break
        prev = name

    print("=" * 78)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
