"""Paired-seed A/B evaluator for two (macro, battle) checkpoint arms.

Why paired
----------
A single 25-30 game batch has sigma ~ 2 floors, so two independent batches differ
by ~3 floors for free: any A/B that compares two *unpaired* means at that sample
size is mostly noise.  Running both arms on the SAME seeds and diffing per seed
removes the seed-to-seed variance (which is most of the variance) and turns the
comparison into a paired test with a much smaller standard error.  This is the
same reason the zero-drift re-check of the campfire key-cross change could be
claimed as exact: 30/30 seeds were bit-identical, not "about the same on average".

Usage
-----
    # two checkpoints, 30 paired games, search mode:
    python tools/paired_ab.py --games 30 --mode search --sims 50 --workers 8 \
        --arm-a checkpoints/coevolution/best_macro.pt:checkpoints/coevolution/best_battle.pt \
        --arm-b /tmp/new_macro.pt:/tmp/new_battle.pt --label-a baseline --label-b candidate

    # same model, different CLI/code paths, is NOT supported here (this tool only
    # compares persisted weights); for behaviour switches use the trainer's own
    # paired A/B harness instead.

Output: per-arm means, per-seed diffs, paired mean diff with 95% CI, win/tie/loss
on floors, and the paired diff restricted to the seeds where both arms reached
Act 3+ (where macro decisions actually bite).

Interface (the one that exists)
-------------------------------
Weights are passed as `--arm-a MACRO.pt:BATTLE.pt` (or repeatable
`--arm LABEL|MACRO.pt|BATTLE.pt`). There is no `--candidate-weights` option: this
tool compares *persisted checkpoints*, so a candidate has to be saved first. The
old flag is recognised only to fail with that hint.

Power (read this before believing a "no difference")
----------------------------------------------------
Paired seeds remove most of the variance, but they do not create information. At a
~8% heart-win base rate, 30 games per arm cannot resolve anything smaller than
~14 percentage points (tools/ab_power.py prints the exact number for the run).
So:
  * floors: 30-50 paired games is fine for the +-1 floor effects we care about;
  * heart rate: use ~200 games per arm for a 5 pp question, and never report a
    flat heart number at n=30 as "the change did not help".
The tool prints a `[POWER]` block and a `[POWER][WARN]` for n < 200 for this
reason.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

import numpy as np
import torch

from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer
from tools.ab_power import HEART_BASE_RATE, heart_delta_resolution, power_block  # noqa: E402

from slay_next.training.train_coevolution import play_coevolve_game  # noqa: E402


def _load_arm(macro_path: str, battle_path: str):
    ck_m = torch.load(macro_path, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=423, target_aux_dim=4)
    macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]
    critic_sd = ck_m.get("critic")
    ck_b = torch.load(battle_path, map_location="cpu", weights_only=False)
    battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]
    return macro_sd, battle_sd, critic_sd


def _run(task):
    seed, macro_sd, battle_sd, critic_sd, mode, sims, arm = task
    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4)
    macro_net.load_state_dict(macro_sd)
    macro_net.eval()
    battle_net = EntityTransformer(action_dim=76)
    battle_net.load_state_dict(battle_sd)
    battle_net.eval()
    critic = None
    if critic_sd is not None:
        critic = MacroCritic(obs_dim=423, aux_dim=4)
        critic.load_state_dict(critic_sd)
        critic.eval()
    g = play_coevolve_game(
        seed=seed, macro_net=macro_net, battle_net=battle_net, macro_critic=critic,
        train=False, mcts_sims=sims, eval_mode=mode,
    )
    floor = int(g["floor"])
    return {
        "arm": arm,
        "seed": seed,
        "floor": floor,
        "a3_clear": floor >= 51,
        "a4_reach": floor >= 52,
        "heart_win": bool(g.get("is_heart_win", False)),
        "deck": len(g.get("deck_cards", [])),
    }


def _sha(p: str) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description="Paired-seed A/B of two checkpoint arms")
    ap.add_argument("--games", type=int, default=30, help="Paired games (same seed in both arms)")
    ap.add_argument("--mode", default="search", choices=["pure", "search", "pure_lookahead"])
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arm-a", default="", help="MACRO.pt:BATTLE.pt")
    ap.add_argument("--arm-b", default="", help="MACRO.pt:BATTLE.pt")
    ap.add_argument("--arm", action="append", default=[],
                    help="Repeatable: LABEL|MACRO.pt|BATTLE.pt. Use '|' as the separator so Windows "
                         "drive-letter colons do not need escaping. Preferred over --arm-a/--arm-b for "
                         "3+ arms, which share the same paired seeds.")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--baseline", default="",
                    help="Label of the arm to diff against (default: the first arm given)")
    ap.add_argument("--seed-base", type=int, default=20261001)
    ap.add_argument("--seed-step", type=int, default=7)
    ap.add_argument("--act3-only", action="store_true",
                    help="Only report the paired diff on seeds where either arm cleared Act 3 "
                         "(macro/campfire decisions matter most there)")
    ap.add_argument("--candidate-weights", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.candidate_weights is not None:
        ap.error("--candidate-weights does not exist: this tool compares saved checkpoints. "
                 "Pass the candidate as --arm-a MACRO.pt:BATTLE.pt "
                 "(or --arm CAB|MACRO.pt|BATTLE.pt); see the module docstring.")

    arms = {}
    specs: list[tuple[str, str, str]] = []
    for spec in args.arm:
        label, macro_path, battle_path = spec.split("|")
        specs.append((label, macro_path, battle_path))
    if args.arm_a:
        m, b = args.arm_a.rsplit(":", 1) if ":" in args.arm_a[2:] else (args.arm_a, args.arm_a)
        specs.append((args.label_a, m, b))
    if args.arm_b:
        m, b = args.arm_b.rsplit(":", 1) if ":" in args.arm_b[2:] else (args.arm_b, args.arm_b)
        specs.append((args.label_b, m, b))
    if len(specs) < 2:
        ap.error("need at least two arms (--arm LABEL|MACRO|BATTLE, or --arm-a/--arm-b)")
    for label, macro_path, battle_path in specs:
        msd, bsd, csd = _load_arm(macro_path, battle_path)
        arms[label] = (msd, bsd, csd)
        print(f"[ARM {label}] macro={macro_path} (sha {_sha(macro_path)}) "
              f"battle={battle_path} (sha {_sha(battle_path)})")

    seeds = [args.seed_base + i * args.seed_step for i in range(args.games)]
    tasks = []
    for label, (msd, bsd, csd) in arms.items():
        for s in seeds:
            tasks.append((s, msd, bsd, csd, args.mode, args.sims, label))

    print(f"[PAIRED-AB] {args.games} seeds x {len(arms)} arms | mode={args.mode} sims={args.sims} "
          f"| seed base {args.seed_base} step {args.seed_step} | workers={args.workers}")
    for line in power_block(args.games):
        print(line, flush=True)
    if args.mode == "search":
        print("[PAIRED-AB][WARN] --sims is IGNORED by eval+search (fixed Java-parity schedule "
              "80/150/200 elite+boss, 40-60/80-120/100-140 hallway, measured 2026-10-18). Arms are "
              "compared at the same fixed strength, which is what an A/B needs, but this also means "
              "no --sims sweep can be used to probe evaluation strength.")
    t0 = time.time()
    results: dict[str, dict[int, dict]] = {k: {} for k in arms}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(_run, tasks)):
            results[r["arm"]][r["seed"]] = r
            print(f"  [{i + 1:02d}/{len(tasks)}] {r['arm']:<10s} seed {r['seed']} -> floor {r['floor']:2d}"
                  f"{'  HEART WIN' if r['heart_win'] else ''}", flush=True)
    elapsed = time.time() - t0

    labels = [lbl for lbl, _, _ in specs]
    base = args.baseline or labels[0]
    if base not in arms:
        ap.error(f"--baseline {base!r} is not one of {labels}")
    floors = {lbl: np.array([results[lbl][s]["floor"] for s in seeds], dtype=float) for lbl in labels}
    n = len(seeds)

    def _tcrit(k):
        if k <= 1:
            return 0.0
        try:
            from scipy import stats as _st
            return float(_st.t.ppf(0.975, k - 1))
        except Exception:
            return {5: 2.57, 10: 2.23, 15: 2.14, 20: 2.09, 25: 2.06, 30: 2.05}.get(k, 2.0)

    print("\n" + "=" * 74)
    print(f"PAIRED A/B RESULT ({elapsed:.0f}s, {n} paired seeds, mode={args.mode}, sims={args.sims})")
    print("=" * 74)
    for lbl in labels:
        f = floors[lbl]
        sdv = f.std(ddof=1) if n > 1 else 0.0
        print(f"{lbl:<16s} mean floor {f.mean():6.2f} (sd {sdv:5.2f}) | "
              f"Act3 clear {int((f >= 51).sum()):2d}/{n} | Act4 reach {int((f >= 52).sum()):2d}/{n} | "
              f"heart {int(sum(results[lbl][s]['heart_win'] for s in seeds)):2d}/{n}")
    print("-" * 74)
    for lbl in labels:
        if lbl == base:
            continue
        d = floors[lbl] - floors[base]
        mean_d = float(d.mean())
        sd = float(d.std(ddof=1)) if n > 1 else 0.0
        se = sd / np.sqrt(n) if n > 0 else 0.0
        tc = _tcrit(n)
        ci_lo, ci_hi = mean_d - tc * se, mean_d + tc * se
        wins, ties, losses = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
        print(f"paired {lbl} - {base}: {mean_d:+.3f} floors, SE {se:.3f}, "
              f"95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}] -> "
              f"{'SIGNIFICANT' if (ci_lo > 0 or ci_hi < 0) else 'NOT significant (CI straddles 0)'}")
        print(f"    per-seed: better {wins}, tie {ties}, worse {losses}")
        var_b = floors[base].var(ddof=1) if n > 1 else 0.0
        var_a = floors[lbl].var(ddof=1) if n > 1 else 0.0
        unpaired_se = float(np.sqrt(var_a / n + var_b / n))
        if unpaired_se > 0:
            tighter = (f"{unpaired_se / se:.2f}x tighter" if se > 1e-9
                       else "infinitely tighter (paired diff is exactly 0 on every seed: this "
                            "comparison is deterministic)")
            print(f"    unpaired reference: diff of means {floors[lbl].mean() - floors[base].mean():+.3f} "
                  f"with SE {unpaired_se:.3f} -> paired SE is {tighter}")
    if args.act3_only:
        for lbl in labels:
            if lbl == base:
                continue
            d = floors[lbl] - floors[base]
            mask = (floors[base] >= 51) | (floors[lbl] >= 51)
            if mask.sum() > 1:
                dd = d[mask]
                print(f"Act3+ subset {lbl} - {base} ({int(mask.sum())} seeds): {dd.mean():+.3f} "
                      f"(SE {dd.std(ddof=1) / np.sqrt(len(dd)):.3f})")
    print("-" * 74)
    print("Interpretation rule: a change is only 'better' if the paired 95% CI excludes 0.")
    print("A CI that includes 0 at 30 paired games means the effect is below this test's resolution.")
    if n < 200:
        print(f"Heart-rate note: at {n} games/arm the heart CI is wider than any plausible effect "
              f"(+-{heart_delta_resolution(n) * 100:.0f} pp at an {HEART_BASE_RATE * 100:.0f}% base "
              f"rate). 'No heart difference' here means 'not measured', not 'no effect'.")


if __name__ == "__main__":
    main()
