"""Real-game validation gate: fight sim-overfitting by making REAL-GAME metrics
the export/selection criterion instead of sim scores.

Usage:
    python scripts/real_gate.py [total_runs] [n_parallel] [model_tag] [mode]
    mode: "pure" (default) | "search" -- recorded in history for dual-arm attribution

    python scripts/real_gate.py --dual [total_runs] [n_parallel] [model_tag]
        RECOMMENDED: run the same-weight search arm and pure control arm against
        the same deployed jar, then analyse / record / compare them together.

    python scripts/real_gate.py --check-only
        Validate logs/real_gate_history.json for dual-arm violations and exit
        non-zero if a search entry is unpaired (CI / pre-flight friendly).

    python scripts/real_gate.py --dual --dry-run 50 5 my-tag
        Print the exact commands a --dual run would launch, launch nothing,
        write nothing (proof that the code path is what you think it is).

    Flags: --dual | --dry-run | --check-only | --allow-unpaired

Runs `total_runs` real games through the parallel pipeline, computes the key
metrics, compares against the gate baseline (best historical batch), appends
the result to logs/real_gate_history.json, and prints a PASS/FAIL verdict.

Rule: PASS if avg_floor >= baseline - 0.5 AND boss_reach >= baseline - 0.05.

NOISE DISCIPLINE (added 2026-10-29, after item "the tolerance is narrower than
the noise"): every batch now records its own floor sd / SE / quantiles / wall
census, and the verdict prints the tolerance IN SE UNITS plus the false-FAIL
rate that a model at exact parity would suffer at this batch's own SE. Measured
on the champion family (2x25 replicate pairs in logs/real_gate_history.json):
43.04 vs 42.92 and 40.56 vs 40.96, i.e. batch-to-batch differences of 0.12 and
0.40 floors -- the 0.5 tolerance is 1.2-4x that, NOT inside the noise, for a
strong model. Across all same-weights replicate groups (9 pairs, df=21, weak
models included) the pooled within-group sd is 2.62 floors, so for a model that
is still moving the same tolerance IS inside the noise. That is why the number
is printed per batch instead of assumed.
A model that scores high in sim but fails this gate must NOT be trusted --
that is exactly the sim-overfit pattern this gate exists to catch.

GATE RULES (fidelity12, binding):
  1. SAMPLE SIZE: verdict batches use 25-30 runs (default 25). At sigma~4.5
     floors, n=15 cannot resolve a 1-1.5 floor effect (SE~1.16); the
     13.6/13.7/15.9 three-gate noise trap must not repeat. For final
     verdicts use TWO batches and average.
  2. DUAL-ARM DISCIPLINE: every search-mode gate runs a SAME-WEIGHT pure-mode
     batch alongside (search arm + control arm, identical ONNX, same epoch).
     Attribution stays clean; "search hiding a distillation failure" is barred.
     ENFORCED MECHANICALLY SINCE 2026-10-01 (audit sec.3.1-5): a search-mode run
     refuses to launch unless a pure entry with the SAME onnx_sha +
     macro_onnx_sha already exists in the history, or --allow-unpaired is
     passed. `--dual` is the blessed way to produce the pair.
  3. MODE IN HISTORY: every entry records "mode" (pure|search) + build_tag +
     onnx_sha, so trend lines never break across the search introduction.
  4. MEASUREMENT FIRST: gate-statistics fixes (broken counters) are a HARD
     precondition of any gate work -- this project was once misdirected by a
     field that always read zero.
  5. DELTA IS THE VERDICT: the only number that answers "how much of this score
     is search vs policy" is search-pure on the SAME weights. `--dual` prints
     it and records it in BOTH entries (paired_arm / pair_id), so a later reader
     never has to re-read two history entries to reconstruct the comparison.

History schema is ADDITIVE ONLY: new keys (pair_id, arm_games, paired_arm,
macro_onnx_sha, ...) are added alongside the existing ones; nothing is renamed
or removed, so old readers keep working.
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import uuid
from collections import Counter

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
scripts_dir = os.path.join(ROOT, "scripts")
if scripts_dir not in sys.path:
    sys.path.insert(0, scripts_dir)
from slay_next.engine_version import guard
from parallel_real_run import main as run_parallel, load_seeds_file  # noqa: E402

INST = r"C:\made_in_AI\slay\_sts_instances"

HISTORY = os.path.join(ROOT, "logs", "real_gate_history.json")

# Baseline: best historical real-game batch. fidelity12 gate rules require
# 25-30 runs per verdict batch and TWO batches averaged for final verdicts.
# ghost-rest-fix1 (2026-09-02, 2x25, SAME onnx_sha 83dd02d6bc47b847 as
# fidelity14-gate -- pure execution-layer gain): the GHOST-REST fix (direct-drive
# heal, CampfireSleepEffect frozen by map screen since forever) moved the
# 2-batch mean +1.04 floor / +10pp act1 / +4pp boss vs the pre-fix batches.
# Per-batch verdicts were PASS/FAIL (16.88 vs 15.60) -- exactly the noise trap
# the two-batch rule exists for.
# coevolve-202k-eval38-search-all-2x25 (2026-09-12, 2x25, onnx_sha 0d460218fc0a209e):
# Hexaghost/15-monster misc_info reflection + EventRoom combat deadlock fix + STSAI_SEARCH_MODE=all.
# Smashed prior baseline: +4.08 avg floor (34.92), boss reach 100%, act1 clear 90.0%, floor 51 VICTORY!
# 2026-10-29: moved to the DEPLOYED champion (AGENTS.md sec.2.2 / history).
# The previous value (34.92, coevolve-202k-eval38-search-all-2x25, 2026-09-12)
# stayed in the file for five epochs, so for months every new model passed a gate
# that was 8 floors behind it -- a PASS from that baseline said nothing.
BASELINE = {"avg_floor": 42.98, "boss_reach": 1.00, "act1_clear": 0.98,
            "act2_clear": 0.72, "win_rate": 0.40,
            "max_floor": 51, "tag": "coevolve-20k-step10240-fidelity-search-2x25",
            "n_batches": 2, "batches": [43.04, 42.92],
            # WHICH MODEL produced those two batches (added 2026-10-29). The
            # numbers alone let a batch played by a different network print
            # PASS/FAIL as if it were the same experiment: the jar installed on
            # 2026-10-16 is coevolve-20k-step8192-act4 (sha 315fcbcce0d8), not
            # the a533a4ab9306 that logged 43.04/42.92. A verdict is only about
            # the baseline if the weights are the same, so the identity travels
            # with the number and a mismatch downgrades the verdict below.
            "onnx_sha": "a533a4ab9306e109",
            "macro_onnx_sha": "8514f393a613d85d",
            "sim_version": "fidelity30-scaling-powers"}
BASELINE_SUPERSEDED = {"avg_floor": 34.92, "tag": "coevolve-202k-eval38-search-all-2x25"}

# THE FIXED-SEED BASELINE (added 2026-10-29, re-measured 2026-10-30).
#
# BASELINE above is a RANDOM-seed, three-epochs-old experiment: 42.98 floors with
# the network prior wanted by the MCTS (18.67 on device with the same jar) and a
# ruleset two epochs behind the current engine. Both of its numbers moved, so the
# deployed model is measured again, from scratch, on a fixed seed set -- and that
# measurement is what a gate is compared against.
#
# The 34.68 recorded here on 2026-10-30 morning (panel 20261030, batches 35.12 /
# 34.24, prior OFF) was SUPERSEDED the same evening, when the prior default was
# flipped back on: see "2026-10-30 evening" below. The number stays in this history
# because the flip was measured against it, paired, on that panel.
#
# 2026-10-30 evening (same jar shas, `-Dstsai.search.prior` now defaults to 1,
# panel data/gate_seeds_50_ep5c.json master=20261031):
#   batch 1: h1.json (seeds 1-25)  -> search 42.96 (boss 100%, act1 100%, act2 68%)
#   batch 2: h2.json (seeds 26-50) -> search 33.44 (boss 100%, act1 92%, act2 32%)
#   pooled:  50 runs, 38.20 floors, boss 100%, act1 96%, act2 50%, act3 16%
# READ THAT SPREAD BEFORE READING THE MEAN: the two halves of one panel differ by
# 9.52 floors (act2 clear 68% vs 32%). A 2x25 batch has an SE of ~2 floors about its
# own mean, so a 9.5-floor gap between two 25-run batches of IDENTICAL weights is
# dungeon luck, not drift. It also means 38.20 is not "+3.5 over 34.68": the panel
# changed, so the two numbers are different experiments.
# What IS measured about the prior itself is the PAIRED comparison on the ep5b panel
# (same 47 seeds, only the flag moved): 34.68 -> 36.62, +1.53 +- 1.72. That is the
# number to quote for the flip; this baseline is just the reference a same-panel
# gate is now compared against.
# The older 35.18 belongs to ep9-43-noprior on the panel before that (20261029) and a
# different build; it is not subtractable from this one, which is why the seed file
# and the identity triple move together.
#
# Every field here is a property of BOTH the weights and the rule set, so the
# identity triple is part of the record, exactly like BASELINE's. When the next
# jar is deployed this baseline goes stale and a gate must be re-measured rather
# than subtracted -- resolve_baseline() enforces that by matching all three
# hashes and the seed set before it will call the comparison comparable.
BASELINE_FIXED_SEED = {"avg_floor": 38.20, "boss_reach": 1.00, "act1_clear": 0.96,
                       "act2_clear": 0.50, "act3_clear": 0.16, "win_rate": 0.00,
                       "max_floor": 51, "tag": "coevolve-ep12-epoch5-prior-2x25",
                       "n_batches": 2, "batches": [42.96, 33.44],
                       "mode": "search",
                       "seeds": "data/gate_seeds_50_ep5c.json",
                       "onnx_sha": "69749b010a816ad8",
                       "macro_onnx_sha": "69af47037400d8cd",
                       "sim_version": "fidelity39-boss-relic-epoch5",
                       # The control arm is part of the baseline: a jar whose search
                       # arm drops without a matching pure-arm drop is a search-layer
                       # bug, not a model regression. 2026-10-30 morning: 25.04/23.96
                       # on the ep5b panel. NOT re-measured on the ep5c panel -- a
                       # dual gate measures its own pure arm anyway, and the panel is
                       # spent, so None here means "unknown", never "unmoved".
                       "pure_avg_floor": None}
BASELINE_FIXED_SEED_SOURCE = ("fixed-seed batches on coevolve-ep12-epoch5 (prior ON) "
                              "(42.96/33.44 search, 2x25, panel 20261031; halves differ "
                              "by 9.52 floors, so this is a reference, not a gain)")

# SEED DISCIPLINE (added 2026-10-29, after "the fixed-seed gate has no fixed-seed
# baseline"): BASELINE above was measured on RANDOM dungeon seeds -- two 25-run
# batches that logged 43.04 and 42.92. A batch launched with --seeds plays a fixed
# set of dungeons instead, so its mean is a different random variable with a
# different (usually smaller, sometimes luckier) bias: comparing the two is how a
# real +1 floor gets read as a regression, or a real -1 as a pass. So the baseline
# carries its provenance, and a fixed-seed batch against the random-seed baseline
# is recorded as NOT COMPARABLE unless the caller states the same-seed baseline it
# measured (--baseline-floor / --baseline-boss).
BASELINE_SOURCE_RANDOM_SEED = "random-seed legacy batches (43.04/42.92, 2x25)"

DEPLOYED_JAR = r"D:\SteamLibrary\steamapps\common\SlayTheSpire\mods\stsai-mod.jar"

METRIC_KEYS = ("n", "avg_floor", "boss_reach", "act1_reach", "act1_clear",
               "act2_reach", "act2_clear", "act3_reach", "act3_clear",
               "act4_reach", "heart_reach", "win_rate", "max_floor",
               # 2026-10-29 (noise discipline): the floor is a right-censored,
               # wall-piled variable, so a mean alone cannot say whether a delta
               # is signal. These ride along on every entry (additive schema).
               "floor_sd", "floor_se", "floor_p10", "floor_p50", "floor_p90",
               "act_score", "censor")


def read_jar_buildinfo():
    """fidelity11: read buildinfo.properties from the DEPLOYED jar so every gate
    entry records the exact build the game ran (stale-jar incidents are now
    visible in real_gate_history.json instead of silently polluting results).
    2026-10-01: also record macro_onnx.sha256 -- GATE RULE 2 pairs arms on BOTH
    ONNX hashes, so a battle/macro weight swap has to be visible."""
    out = {"build_tag": "UNKNOWN", "build_ts": "UNKNOWN", "onnx_sha": "UNKNOWN",
           "macro_onnx_sha": None, "macro_critic_sha": None, "playout_weights_sha": None,
           "unified_onnx_sha": None, "sim_version": "UNKNOWN", "ckpt_sim_version": None}
    try:
        import zipfile
        with zipfile.ZipFile(DEPLOYED_JAR) as z:
            with z.open("buildinfo.properties") as f:
                for raw in f.read().decode("utf-8", "ignore").splitlines():
                    raw = raw.strip()
                    if not raw or "=" not in raw or raw.startswith("#"):
                        continue
                    k, _, v = raw.partition("=")
                    k, v = k.strip(), v.strip()
                    if k == "build.tag": out["build_tag"] = v
                    elif k == "build.timestamp": out["build_ts"] = v
                    elif k == "onnx.sha256": out["onnx_sha"] = v[:16]
                    elif k == "macro_onnx.sha256":
                        out["macro_onnx_sha"] = v[:16] if v else None
                    elif k == "macro_critic.sha256":
                        out["macro_critic_sha"] = v[:16] if v else None
                    elif k == "playout_weights.sha256":
                        out["playout_weights_sha"] = v[:16] if v else None
                    elif k == "unified_onnx.sha256":
                        out["unified_onnx_sha"] = v[:16] if (v and v != "none") else None
                    elif k == "sim.version":
                        out["sim_version"] = v
                    elif k == "ckpt.sim_version":
                        out["ckpt_sim_version"] = v or None
    except Exception as e:
        out["build_tag"] = "UNREADABLE(%s)" % type(e).__name__
    return out


def analyze_latest(n, run_files=None):
    if run_files is not None:
        files = [(os.path.getmtime(rd), rd) for rd in run_files if os.path.exists(rd)]
    else:
        files = []
        for rd in glob.glob(os.path.join(INST, "p*", "runs", "IRONCLAD", "*.run")):
            files.append((os.path.getmtime(rd), rd))
    files.sort(reverse=True)
    runs = []
    selected_pairs = []
    for _mt, rd in files:
        try:
            d = json.load(open(rd, encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        if d.get("floor_reached", 0) > 1:
            runs.append(d)
            selected_pairs.append((rd, d))
            if len(runs) >= n:
                break
    if not runs:
        return None
    floors = [d["floor_reached"] for d in runs]
    smiths = rests = pot_runs = ups = cards = 0
    for d in runs:
        for c in d.get("campfire_choices", []):
            if c.get("key") == "SMITH":
                smiths += 1
            elif c.get("key") == "REST":
                rests += 1
        if len(d.get("potions_floor_usage", [])) > 0:
            pot_runs += 1
        # fidelity11 display fix: count REAL upgraded cards from the final
        # master deck (entries look like 'Strike_R+1'). The old code read a
        # nonexistent 'basemod:card_modifiers' field and always reported 0,
        # which once disguised 45 runs of broken smithing as "model never smiths".
        md = d.get("master_deck", [])
        ups += sum(1 for c in md if isinstance(c, str) and "+" in c)
        cards += len(md)
    # --- noise nuisance (2026-10-29) -------------------------------------
    # The real-game floor is right-censored and piles up on the act walls
    # (16/33/50/51), so avg_floor is a coarse instrument: two 25-run batches of
    # the SAME weights differ by 0.12-0.40 floors for the champion but by
    # 1.8-4.3 for a model that is still moving. Recording the sd, the SE, the
    # quantiles and the wall census per batch is what lets a later reader see
    # which regime a verdict was taken in. act_score (0..4: acts cleared plus
    # heart) is the less-censored companion metric -- it keeps counting how deep
    # a run got after the floor has already saturated on a wall.
    _m = sum(floors) / len(runs)
    _var = sum((f - _m) ** 2 for f in floors) / max(1, len(floors) - 1)
    _sd = _var ** 0.5
    _se = _sd / (len(floors) ** 0.5)
    _ss = sorted(floors)

    def _q(p):
        if not _ss:
            return 0.0
        k = p * (len(_ss) - 1)
        lo, hi = int(k), min(int(k) + 1, len(_ss) - 1)
        return float(_ss[lo] + (_ss[hi] - _ss[lo]) * (k - lo))

    _wins = sum(1 for r in runs
                if r.get("floor_reached", 0) >= 56 and r.get("victory", False))
    _act_score = (sum(1 for f in floors if f >= 17) + sum(1 for f in floors if f >= 34)
                  + sum(1 for f in floors if f >= 51) + _wins) / len(floors)

    seed_runs = {}
    seeds = []
    for d in runs:
        s = str(d.get("seed_played", "")).strip()
        if s:
            seeds.append(s)
            fl = d.get("floor_reached", 0)
            vic = bool(fl >= 56 and d.get("victory", False))
            act_sc = (1 if fl >= 17 else 0) + (1 if fl >= 34 else 0) + (1 if fl >= 51 else 0) + (1 if vic else 0)
            seed_runs[s] = {
                "floor": fl,
                "victory": vic,
                "act_score": act_sc,
                "killed_by": d.get("killed_by", "Unknown"),
            }

    return {
        "n": len(runs),
        "avg_floor": _m,
        "floor_sd": round(_sd, 4), "floor_se": round(_se, 4),
        "floor_p10": round(_q(0.10), 4), "floor_p50": round(_q(0.50), 4),
        "floor_p90": round(_q(0.90), 4),
        "act_score": round(_act_score, 4),
        "censor": {str(k): sum(1 for f in floors if f == k)
                   for k in (16, 33, 50, 51, 55, 56)},
        "boss_reach": sum(1 for f in floors if f >= 16) / len(runs),
        "act1_reach": sum(1 for f in floors if f >= 16) / len(runs),
        "act1_clear": sum(1 for f in floors if f >= 17) / len(runs),
        "act2_reach": sum(1 for f in floors if f >= 33) / len(runs),
        "act2_clear": sum(1 for f in floors if f >= 34) / len(runs),
        "act3_reach": sum(1 for f in floors if f >= 50) / len(runs),
        "act3_clear": sum(1 for f in floors if f >= 51) / len(runs),
        "act4_reach": sum(1 for f in floors if f >= 52) / len(runs),
        "heart_reach": sum(1 for f in floors if f >= 55) / len(runs),
        "win_rate": sum(1 for r in runs if (r.get("floor_reached", 0) >= 56 and r.get("victory", False))) / len(runs),
        "max_floor": max(floors),
        "smiths": smiths, "rests": rests,
        "potion_runs": pot_runs,
        "upgraded_cards": ups, "total_cards": cards,
        "killers": dict(Counter(str(d.get("killed_by")) for d in runs).most_common(5)),
        "seeds": seeds,
        "seed_runs": seed_runs,
        "unknown_entities": aggregate_unknown_telemetry(selected_pairs),
    }


def aggregate_unknown_telemetry(run_pairs):
    """Aggregate `unknown_entities.jsonl` telemetry alongside selected `.run` files.

    `run_pairs` is a sequence of `(run_file_path, parsed_run_dict)` or file paths.
    Matches lines in `<instance>/telemetry/unknown_entities.jsonl` (or legacy sibling
    `<instance>/runs/<CHAR>/unknown_entities.jsonl`) by `(seed, floor)` when possible,
    preferring the relocated `telemetry/` file and falling back when needed.
    """
    by_dir = {}
    for entry in (run_pairs or []):
        if isinstance(entry, tuple):
            rpath, rdata = entry[0], (entry[1] or {})
        else:
            rpath = entry
            rdata = {}
            try:
                with open(rpath, encoding="utf-8", errors="ignore") as rf:
                    parsed = json.load(rf)
                    if isinstance(parsed, dict):
                        rdata = parsed
            except Exception:
                rdata = {}
        parent = os.path.dirname(os.path.abspath(rpath))
        by_dir.setdefault(parent, []).append((str(rdata.get("seed_played", "")).strip(), rdata.get("floor_reached")))

    totals = Counter()
    by_kind = {"card": 0, "potion": 0, "relic": 0, "power": 0}
    runs_with_tel = 0

    for pdir, items in by_dir.items():
        legacy_path = os.path.join(pdir, "unknown_entities.jsonl")
        new_path = os.path.join(os.path.dirname(os.path.dirname(pdir)), "telemetry", "unknown_entities.jsonl")
        tel_candidates = []
        seen_paths = set()
        for cand_path in (legacy_path, new_path):
            norm_path = os.path.normcase(os.path.abspath(cand_path))
            if norm_path not in seen_paths:
                seen_paths.add(norm_path)
                tel_candidates.append(cand_path)

        records = []
        for tel_path in tel_candidates:
            if not os.path.exists(tel_path):
                continue
            try:
                with open(tel_path, encoding="utf-8", errors="ignore") as f:
                    for raw in f:
                        line = raw.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        if isinstance(obj, dict) and isinstance(obj.get("counts"), dict):
                            records.append(obj)
            except Exception:
                continue
        if not records:
            continue

        used = [False] * len(records)
        matched = []
        for seed_s, floor_v in items:
            picked_idx = None
            if seed_s and floor_v is not None:
                for idx in range(len(records) - 1, -1, -1):
                    if not used[idx] and str(records[idx].get("seed", "")).strip() == seed_s and records[idx].get("floor") == floor_v:
                        picked_idx = idx
                        break
            if picked_idx is None and seed_s:
                for idx in range(len(records) - 1, -1, -1):
                    if not used[idx] and str(records[idx].get("seed", "")).strip() == seed_s:
                        picked_idx = idx
                        break
            if picked_idx is None and not seed_s:
                for idx in range(len(records) - 1, -1, -1):
                    if not used[idx]:
                        picked_idx = idx
                        break
            if picked_idx is not None:
                used[picked_idx] = True
                matched.append(records[picked_idx])

        for rec in matched:
            runs_with_tel += 1
            for k, val in (rec.get("counts") or {}).items():
                try:
                    cnt = int(val)
                except Exception:
                    continue
                if cnt <= 0:
                    continue
                totals[str(k)] += cnt
                kind = str(k).split(":", 1)[0]
                if kind in by_kind:
                    by_kind[kind] += cnt

    top = [[k, int(v)] for k, v in sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]
    return {
        "runs_with_telemetry": runs_with_tel,
        "total_hits": int(sum(totals.values())),
        "by_kind": by_kind,
        "top": top,
    }


def compute_paired_stats(m_search, m_pure):
    """Compute paired statistics between two arms by matching on seed_played."""
    if not m_search or not m_pure:
        return None
    sr_a = m_search.get("seed_runs") or {}
    sr_b = m_pure.get("seed_runs") or {}
    order = m_search.get("seeds") or []
    common_seeds = [s for s in order if s in sr_b]
    if not common_seeds:
        common_seeds = sorted(set(sr_a.keys()) & set(sr_b.keys()))
    if not common_seeds:
        return None

    diffs_floor = [sr_a[s]["floor"] - sr_b[s]["floor"] for s in common_seeds]
    diffs_act = [sr_a[s]["act_score"] - sr_b[s]["act_score"] for s in common_seeds]
    n = len(common_seeds)
    mean_d = sum(diffs_floor) / n
    sd_d = (sum((d - mean_d) ** 2 for d in diffs_floor) / max(1, n - 1)) ** 0.5
    se_d = sd_d / (n ** 0.5) if n > 0 else 0.0
    z = (mean_d / se_d) if se_d > 0.0 else 0.0
    p_val = 2.0 * (1.0 - _norm_cdf(abs(z)))

    mean_act_d = sum(diffs_act) / n
    sd_act_d = (sum((d - mean_act_d) ** 2 for d in diffs_act) / max(1, n - 1)) ** 0.5
    se_act_d = sd_act_d / (n ** 0.5) if n > 0 else 0.0
    z_act = (mean_act_d / se_act_d) if se_act_d > 0.0 else 0.0

    return {
        "n_paired": n,
        "n_total_search": len(sr_a),
        "n_total_pure": len(sr_b),
        "mean_diff_floor": round(mean_d, 4),
        "sd_diff_floor": round(sd_d, 4),
        "se_diff_floor": round(se_d, 4),
        "z_score": round(z, 4),
        "p_value": round(p_val, 4),
        "mean_diff_act_score": round(mean_act_d, 4),
        "z_act_score": round(z_act, 4),
        "common_seeds": common_seeds,
    }



def seed_parity(m_search, m_pure):
    """Compare the two arms' seed sets, and describe any drift instead of dying.

    Returns None when both arms played exactly the same seeds. Otherwise a dict
    with the counts and up to five examples per side.

    Why not assert: on 2026-10-29 a dual-arm batch (25 pure + 25 search on jar
    ep11-rung1) finished cleanly and then lost both history entries to an
    AssertionError raised HERE -- before append_history. One client had resumed
    a save and carried a seed that was never in the task list (one per arm), so
    the symmetric difference was 2 out of 50 runs. compute_paired_stats()
    already pairs on the intersection, so the honest move is to record the drift
    and pair what is common; only an EMPTY intersection makes the batch
    uninterpretable.
    """
    sr_a = m_search.get("seeds") or []
    sr_b = m_pure.get("seeds") or []
    a, b = set(sr_a), set(sr_b)
    if a == b:
        return None
    common = a & b
    return {
        "n_search": len(a),
        "n_pure": len(b),
        "n_common": len(common),
        "search_only": sorted(a - b)[:5],
        "pure_only": sorted(b - a)[:5],
    }


# ===========================================================================
# GATE RULE 2 -- dual-arm discipline, enforced mechanically
# ===========================================================================

def load_history():
    """Read the gate history defensively: a corrupt/truncated file must never
    take the gate down with it (it returns [] and the run proceeds)."""
    if os.path.exists(HISTORY):
        try:
            hist = json.load(open(HISTORY, encoding="utf-8"))
            if isinstance(hist, list):
                return hist
        except Exception:
            return []
    return []


def arm_key(entry):
    """The identity of the weights an entry was produced with.

    BOTH hashes matter: deploying a new macro head onto an old battle head is
    exactly the kind of silent weight swap that makes a trend line lie.
    """
    return (entry.get("onnx_sha"), entry.get("macro_onnx_sha"))


def find_paired_arm(entry, history):
    """The pure control arm for a SEARCH entry, or None.

    A pure arm may stand alone (rule 2 is one-directional), so this returns None
    for pure entries. The match requires the SAME deployed weights
    (onnx_sha AND macro_onnx_sha) -- 'similar' is not a control arm.
    """
    if entry.get("mode") != "search":
        return None
    for other in history:
        if other is entry:
            continue
        if other.get("mode") != "pure":
            continue
        if arm_key(other) != arm_key(entry):
            continue
        return other
    return None


def pairing_violations(history):
    """Every search entry that has no same-weight pure arm in the history."""
    return [e for e in history
            if e.get("mode") == "search" and find_paired_arm(e, history) is None]


def _describe(entry):
    return "%s | %s | onnx_sha=%s macro=%s | avg_floor=%.2f boss=%.0f%%" % (
        entry.get("date", "?"), entry.get("tag", "?"), entry.get("onnx_sha", "?"),
        entry.get("macro_onnx_sha") or "-", entry.get("avg_floor", float("nan")),
        100.0 * entry.get("boss_reach", float("nan")))


def preflight_pair_check(mode, tag, allow_unpaired, dry_run=False):
    """GATE RULE 2 pre-flight: a search arm may not run unattributable.

    Returns True when the run may proceed. Refusing (rather than warning) is the
    whole point: the last violation of this rule silently cost six tags of
    attribution (audit sec.3.1-5).
    """
    if mode != "search":
        print("[GATE] pre-flight: mode=%s -- a pure arm may stand alone, no control arm required." % mode,
              flush=True)
        return True

    info = read_jar_buildinfo()
    probe = {"mode": "search", "onnx_sha": info["onnx_sha"],
             "macro_onnx_sha": info.get("macro_onnx_sha")}
    paired = find_paired_arm(probe, load_history())
    if paired is not None:
        print("[GATE] pre-flight: paired control arm found -- %s" % _describe(paired), flush=True)
        print("[GATE] pre-flight: search %s will be attributed against onnx_sha=%s macro=%s"
              % (tag, info["onnx_sha"], info.get("macro_onnx_sha")), flush=True)
        return True

    print("", flush=True)
    print("[GATE] REFUSING TO RUN -- dual-arm discipline (GATE RULE 2) violated.", flush=True)
    print("[GATE]   mode=search, deployed jar %s" % DEPLOYED_JAR, flush=True)
    print("[GATE]   onnx_sha=%s macro_onnx_sha=%s" % (info["onnx_sha"], info.get("macro_onnx_sha")), flush=True)
    print("[GATE]   logs/real_gate_history.json holds NO pure entry with those same weights,", flush=True)
    print("[GATE]   so this batch cannot be attributed ('how much is search vs policy?' would", flush=True)
    print("[GATE]   stay unanswerable -- audit sec.3.1-5, six tags already lost that way).", flush=True)
    if dry_run:
        print("[GATE]   (dry-run: no games would be launched, but this refusal would still fire.)",
              flush=True)
        return True
    print("[GATE] Run the paired batches instead -- this is the blessed path:", flush=True)
    print("[GATE]     python scripts/real_gate.py --dual 50 5 %s" % tag, flush=True)
    print("[GATE] or record the control arm first and then re-run this batch:", flush=True)
    print("[GATE]     python scripts/real_gate.py 25 5 %s pure" % tag, flush=True)
    print("[GATE]     python scripts/real_gate.py 25 5 %s search" % tag, flush=True)
    print("[GATE] or run  scripts/real_gate.py --check-only  to see every unpaired entry.", flush=True)
    print("[GATE] To override deliberately (entry will be flagged unattributable):", flush=True)
    print("[GATE]     python scripts/real_gate.py 25 5 %s search --allow-unpaired" % tag, flush=True)
    print("", flush=True)
    return allow_unpaired


def verify_pairing(history, verbose=True):
    """Validate the whole history. Returns (violations, total_search, paired)."""
    violations = pairing_violations(history)
    search_entries = [e for e in history if e.get("mode") == "search"]
    paired = len(search_entries) - len(violations)
    if verbose:
        print("=" * 78, flush=True)
        print("DUAL-ARM PAIRING CHECK  (GATE RULE 2)  %s" % HISTORY, flush=True)
        print("=" * 78, flush=True)
        print("history entries            : %d" % len(history), flush=True)
        print("search entries             : %d" % len(search_entries), flush=True)
        print("search entries with a pure control arm at the same weights : %d" % paired, flush=True)
        print("UNPAIRED search entries    : %d" % len(violations), flush=True)
        if violations:
            print("-" * 78, flush=True)
            for e in violations:
                print("  [UNPAIRED] %s" % _describe(e), flush=True)
            print("-" * 78, flush=True)
            recent = violations[-6:]
            print("the %d most recent unpaired entries above are the audit sec.3.1-5 regression" % len(recent),
                  flush=True)
            print("(last 6 gate tags were all mode=search with no same-weight pure arm).", flush=True)
        else:
            print("no unpaired search entries -- dual-arm discipline holds.", flush=True)
        print("=" * 78, flush=True)
    return violations, len(search_entries), paired


def print_dual_arm_summary(search_entry, pure_entry):
    """The [GATE] delta line: search-pure on identical weights."""
    d_floor = search_entry["avg_floor"] - pure_entry["avg_floor"]
    d_boss = 100.0 * (search_entry["boss_reach"] - pure_entry["boss_reach"])
    d_act1 = 100.0 * (search_entry["act1_clear"] - pure_entry["act1_clear"])
    ps = search_entry.get("paired_stats") or pure_entry.get("paired_stats")
    if ps is None:
        ps = compute_paired_stats(search_entry, pure_entry)
    print("=" * 78)
    print("DUAL-ARM COMPARISON  (same weights: onnx_sha=%s macro=%s, pair_id=%s)" % (
        search_entry.get("onnx_sha"), search_entry.get("macro_onnx_sha") or "-",
        search_entry.get("pair_id") or "(historical pair)"))
    print("=" * 78)
    print("%-30s %10s %14s %14s" % ("arm", "avg floor", "boss reach", "act1 clear"))
    print("-" * 78)
    for label, e in (("search (%s)" % search_entry.get("tag"), search_entry),
                     ("pure   (%s)" % pure_entry.get("tag"), pure_entry)):
        print("%-30s %10.2f %13.0f%% %13.1f%%" % (
            label[:30], e["avg_floor"], e["boss_reach"] * 100, e["act1_clear"] * 100))
    print("-" * 78)
    print("%-22s %10.2f %14s %14s" % ("delta (search-pure)", d_floor, "", ""))
    if ps is not None:
        print("[PAIRED] n=%d mean diff %+.2f±%.2f floors (SE %.2f) z=%+.2f (p=%.4f) | act_score diff %+.2f (z=%+.2f)"
              % (ps["n_paired"], ps["mean_diff_floor"], ps["sd_diff_floor"], ps["se_diff_floor"],
                 ps["z_score"], ps["p_value"], ps["mean_diff_act_score"], ps["z_act_score"]))
    print("[GATE] search-pure = %+.2f avg floor (%.2f -> %.2f), %+.1fpp boss reach (%.0f%% -> %.0f%%), "
          "%+.1fpp act1 clear (%.1f%% -> %.1f%%)"
          % (d_floor, search_entry["avg_floor"], pure_entry["avg_floor"],
             d_boss, search_entry["boss_reach"] * 100, pure_entry["boss_reach"] * 100,
             d_act1, search_entry["act1_clear"] * 100, pure_entry["act1_clear"] * 100))
    print("[GATE] of the %.2f-floor search score, %.2f floors are the policy itself and "
          "%+.2f floors come from search." % (search_entry["avg_floor"], pure_entry["avg_floor"], d_floor))
    print("[GATE] boss reach: search %.0f%% vs pure %.0f%% (%+.1fpp)." % (
        search_entry["boss_reach"] * 100, pure_entry["boss_reach"] * 100, d_boss))
    print("=" * 78)


def model_identity_mismatch(info, baseline=None):
    """Reasons the deployed build is not the build BASELINE was measured on.

    A floor is a property of weights + rule set, so comparing a batch played by a
    different jar against BASELINE is not a regression test -- it is two
    experiments subtracted. Nothing in the old code noticed: BASELINE carried only
    its numbers and a human-readable tag, so the step8192 jar installed on
    2026-10-16 (onnx 315fcbcce0d8) could be judged against the a533a4ab9306 batch
    that produced 42.98 and print PASS.
    """
    if not info:
        return []
    tag = str(info.get("build_tag", ""))
    if tag.startswith("UNREADABLE"):
        return ["deployed jar is unreadable (%s)" % tag]
    out = []
    _base = BASELINE if baseline is None else baseline
    for field, label in (("onnx_sha", "battle weights"),
                         ("macro_onnx_sha", "macro weights"),
                         ("sim_version", "sim version")):
        want, got = _base.get(field), info.get(field)
        if not want or not got or got == "UNKNOWN":
            continue
        if got != want:
            out.append("%s: baseline %s, deployed %s" % (label, want, got))
    return out


def _load_seed_set(path):
    """The seed values in a gate-seed file, as a set of strings (or None)."""
    if not path:
        return None
    try:
        import os as _os
        if not _os.path.isabs(path):
            path = _os.path.join(ROOT, path)
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except Exception:
        return None
    if isinstance(doc, dict):
        doc = doc.get("seeds", [])
    try:
        return {str(int(s)) for s in doc}
    except Exception:
        return {str(s) for s in doc}


def seeds_covered(seeds_path, baseline_seeds_path):
    """True when this batch plays dungeons the fixed-seed baseline also played.

    The baseline was measured on two halves of the 50-seed set (25 + 25), so a
    batch using either half is covered. A batch using seeds the baseline never
    saw is a different random variable and must say so.
    """
    got = _load_seed_set(seeds_path)
    want = _load_seed_set(baseline_seeds_path)
    if not got or not want:
        return False
    return got.issubset(want)


def resolve_ascension(ascension=None):
    raw = ascension if ascension is not None else os.environ.get("STSAI_ASCENSION", "0")
    if raw is None or str(raw).strip() == "":
        return 0
    try:
        val = int(str(raw).strip())
    except (TypeError, ValueError) as e:
        raise ValueError(f"invalid ascension level {raw!r} (expected 0..20)") from e
    if val < 0 or val > 20:
        raise ValueError(f"ascension level {val} out of range (expected 0..20)")
    return val


def resolve_baseline(floor=None, boss=None, tag=None, fixed_seeds=False, identity=None,
                     seeds_path=None, ascension=0):
    """Which baseline this verdict is judged against, and whether that is fair.

    Returns (baseline_dict, meta). meta["comparable"] is False when the batch is
    not the same experiment the baseline recorded -- a fixed seed set playing a
    random-seed baseline, or a different model than the baseline's weights, or
    a non-A0 ascension run judged against an A0 baseline. The verdict is still
    printed (it is the shipping guardrail) but the history and the log mark it
    as not comparable, so nobody later reads it as evidence.
    """
    asc = resolve_ascension(ascension)
    if floor is None and boss is None and fixed_seeds and seeds_path:
        # A fixed-seed batch that plays exactly the dungeons the fixed-seed
        # baseline played, on exactly those weights and rules, is the one
        # comparison that needs no caveat: same seeds, same jar, same engine, same A0.
        why_fixed = model_identity_mismatch(identity, BASELINE_FIXED_SEED)
        covered = seeds_covered(seeds_path, BASELINE_FIXED_SEED.get("seeds"))
        if not why_fixed and covered and asc == 0:
            return dict(BASELINE_FIXED_SEED), {"source": BASELINE_FIXED_SEED_SOURCE,
                                               "comparable": True}
        reasons = []
        if not covered:
            reasons.append("a different seed set")
        if why_fixed:
            reasons.append("a different model is deployed")
        if asc > 0:
            reasons.append(f"ascension {asc} vs A0 baseline")
        meta = {"source": BASELINE_FIXED_SEED_SOURCE, "comparable": False,
                "reasons": reasons}
        if why_fixed:
            meta["identity_mismatch"] = why_fixed
        return dict(BASELINE_FIXED_SEED), meta

    base = dict(BASELINE)
    why_identity = model_identity_mismatch(identity)
    if floor is not None or boss is not None:
        if floor is not None:
            base["avg_floor"] = float(floor)
        if boss is not None:
            base["boss_reach"] = float(boss)
        base["tag"] = tag or "explicit same-seed baseline"
        meta = {"source": "explicit", "comparable": True}
        if why_identity:
            # An explicit baseline is supposed to be measured on THIS build, so
            # the legacy identity does not apply -- but say so out loud rather
            # than pretending the question went away.
            meta["identity_mismatch"] = why_identity
            meta["identity_note"] = ("explicit baseline overrides the built-in one; "
                                     "the identity lines above are informational")
    else:
        reasons = []
        if fixed_seeds:
            reasons.append("fixed seeds vs random seeds")
        if why_identity:
            reasons.append("a different model is deployed")
        if asc > 0:
            reasons.append(f"ascension {asc} vs A0 baseline")
        meta = {"source": BASELINE_SOURCE_RANDOM_SEED,
                "comparable": not reasons, "reasons": reasons}
        if why_identity:
            meta["identity_mismatch"] = why_identity
    return base, meta


def _seeds_provenance(path):
    """One line for the log: which seed set this batch is being measured on."""
    if not path:
        return ""
    try:
        from make_gate_seeds import describe as _describe
    except Exception:
        return "%s (seeds file, provenance unknown)" % path
    return _describe(path)


def panel_identity(path):
    """Which seed panel a batch spends, as data instead of prose.

    The registry in docs/gate-panel.md is a markdown table, and the one mistake it
    cannot prevent is a panel spent twice: the second batch looks exactly like the
    first. Storing the panel on every history entry makes the check mechanical
    (warn_spent_panel below), which is the only version that actually fires.
    """
    if not path:
        return None
    ident = {"file": os.path.basename(path)}
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        if isinstance(doc, dict):
            if doc.get("master") is not None:
                ident["master"] = doc["master"]
            if isinstance(doc.get("seeds"), list):
                ident["n"] = len(doc["seeds"])
    except Exception:
        ident["master"] = None
    return ident


def _seed_set(values):
    """History stores seeds as strings and ints depending on the writer; normalise."""
    out = set()
    for v in (values or []):
        try:
            out.add(int(v))
        except (TypeError, ValueError):
            continue
    return out


def warn_spent_panel(panel, seeds_path=None):
    """Print who already spent this panel. Returns the number of earlier batches.

    Entries written before 2026-10-30 have no panel field, but they do carry the seed
    list they played, so the panel they spent is still recoverable by intersection --
    which matters, because those are exactly the batches that spent the current one.
    """
    if not panel:
        return 0
    mine = set()
    if seeds_path:
        try:
            with open(seeds_path, encoding="utf-8") as f:
                doc = json.load(f)
            mine = _seed_set(doc.get("seeds") if isinstance(doc, dict) else doc)
        except Exception:
            mine = set()
    prior = []
    for e in load_history():
        p = e.get("panel") or {}
        if p.get("file") == panel.get("file"):
            prior.append("%s (%s)" % (e.get("tag", "?"), e.get("date", "?")))
        elif not p and mine:
            overlap = mine & _seed_set(e.get("seeds"))
            if overlap:
                prior.append("%s (%s, %d/%d seeds overlap)"
                             % (e.get("tag", "?"), e.get("date", "?"),
                                len(overlap), len(mine)))
    if prior:
        print("[GATE][WARN] panel already spent: %s (master=%s) was used by %d earlier batch%s: %s"
              % (panel.get("file"), panel.get("master"), len(prior),
                 "" if len(prior) == 1 else "es", "; ".join(prior[:4])), flush=True)
        print("[GATE][WARN]   a panel answers one question once (docs/gate-panel.md): the next"
              " comparison needs a panel nobody has seen, or the winner is the panel's pick.",
              flush=True)
    return len(prior)


def append_history(entries):
    """Append one or more entries (additive schema, never rewrites old ones)."""
    hist = load_history()
    hist.extend(entries)
    json.dump(hist, open(HISTORY, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[GATE] history appended -> %s (%d entries)" % (HISTORY, len(hist)))


def resolve_search_prior(environ=None) -> str:
    """Resolve effective -Dstsai.search.prior flag from STSAI_JVM_ARGS or STSAI_SEARCH_PRIOR."""
    env = os.environ if environ is None else environ
    jvm_args = str(env.get("STSAI_JVM_ARGS", "") or "").split()
    found = None
    for tok in jvm_args:
        if tok.startswith("-Dstsai.search.prior="):
            found = tok.split("=", 1)[1].strip()
    if found:
        return found
    raw = str(env.get("STSAI_SEARCH_PRIOR", "") or "").strip()
    return raw if raw else "1"


def resolve_unified_mode(environ=None) -> str:
    """Resolve effective -Dstsai.unified mode ('1', '0', or 'auto') from env/JVM args."""
    env = os.environ if environ is None else environ
    jvm_args = str(env.get("STSAI_JVM_ARGS", "") or "").split()
    found = None
    for tok in jvm_args:
        if tok.startswith("-Dstsai.unified="):
            found = tok.split("=", 1)[1].strip().lower()
    raw = found if found is not None else str(env.get("STSAI_UNIFIED", "") or "").strip().lower()
    if raw in ("1", "true", "on", "yes"):
        return "1"
    if raw in ("0", "false", "off", "no"):
        return "0"
    return "auto"


def make_entry(tag, mode, metrics, pair_id=None, arm_games=None, paired_arm=None,
               baseline=None, baseline_meta=None, calibrate=False,
               ascension=0, seed_offset=0):
    """Build a history entry. Superset of the pre-2026-10-01 keys -- nothing
    renamed, nothing dropped."""
    base = baseline if baseline is not None else BASELINE
    meta = baseline_meta or {"source": BASELINE_SOURCE_RANDOM_SEED, "comparable": True}
    asc = resolve_ascension(ascension)
    offset = int(seed_offset or 0)
    entry = {"date": time.strftime("%Y-%m-%d %H:%M"), "tag": tag, "mode": mode,
             "ascension": asc, "seed_offset": offset,
             "baseline_tag": base.get("tag"), "baseline_floor": base.get("avg_floor"),
             "baseline_source": meta.get("source"),
             "baseline_comparable": bool(meta.get("comparable", True))}
    if meta.get("reasons"):
        entry["baseline_not_comparable_reasons"] = list(meta["reasons"])
    if meta.get("identity_mismatch"):
        entry["baseline_identity_mismatch"] = list(meta["identity_mismatch"])
    if mode == "search":
        entry["search_mode"] = os.environ.get("STSAI_SEARCH_MODE", "all")
        entry["search_prior"] = resolve_search_prior()
        entry["search_root"] = os.environ.get("STSAI_SEARCH_ROOT", os.environ.get("STS_MCTS_ROOT", "puct"))
        entry["search_prior_tau"] = os.environ.get("STSAI_SEARCH_PRIOR_TAU", os.environ.get("STS_MCTS_PRIOR_TAU", "1.6"))
    if pair_id:
        entry["pair_id"] = pair_id
    if arm_games is not None:
        entry["arm_games"] = arm_games
    jar_info = read_jar_buildinfo()
    entry.update(jar_info)  # fidelity11: version the game actually ran
    u_mode = resolve_unified_mode()
    if u_mode != "auto" or jar_info.get("unified_onnx_sha"):
        entry["unified_mode"] = u_mode
    # Wave 3B-2 & Wave 5 additive provenance (Audit H4)
    _mkb_raw = str(os.environ.get("STSAI_MAP_KEY_BONUS", "") or "").strip()
    if _mkb_raw:
        try:
            entry["map_key_bonus"] = float(_mkb_raw)
        except ValueError:
            pass
    _gpu_srv_raw = str(os.environ.get("STSAI_GPU_SERVER", "") or "").strip()
    if _gpu_srv_raw:
        entry["gpu_server"] = True
        entry["gpu_bf16"] = str(os.environ.get("STSAI_GPU_BF16", "0") or "").strip() == "1"
    entry.update({k: v for k, v in metrics.items() if k != "killers"})
    entry["killers"] = metrics["killers"]
    if "seeds" in metrics:
        entry["seeds"] = metrics["seeds"]
    if "seed_runs" in metrics:
        entry["seed_runs"] = metrics["seed_runs"]
    if metrics.get("panel"):
        entry["panel"] = metrics["panel"]
    if "paired_stats" in metrics:
        entry["paired_stats"] = metrics["paired_stats"]
    if paired_arm:
        entry["paired_arm"] = paired_arm
    if calibrate:
        # A calibration measures a build that has no predecessor on these seeds.
        # Recording PASS would mean nothing (there is nothing to pass against) and
        # recording FAIL would be worse, so the entry says what it is.
        entry["verdict"] = "CALIBRATION"
        entry["calibrate"] = True
    else:
        entry["verdict"] = "PASS" if (metrics["avg_floor"] >= base["avg_floor"] - 0.5
                                      and metrics["boss_reach"] >= base["boss_reach"] - 0.05) else "FAIL"
    # The pass/fail above encodes a POLICY decision (do not ship a regression).
    # This field records what the batch can actually resolve: a -0.4 floor delta
    # with SE 0.2 is indistinguishable from parity, and saying so in the history
    # is what stops a later reader from treating FAIL as proof of regression.
    _se = float(metrics.get("floor_se") or 0.0)
    if _se > 0.0:
        _delta = float(metrics["avg_floor"]) - base["avg_floor"]
        _z = _delta / _se
        entry["delta_floor"] = round(_delta, 4)
        entry["delta_se"] = round(_se, 4)
        entry["verdict_stat"] = ("regression" if _z < -1.96 else
                                 "improvement" if _z > 1.96 else "indistinguishable")
    return entry



def paired_arm_summary(entry):
    """The paired arm's headline numbers, as recorded inside this entry so a
    later reader sees the search-vs-pure delta without re-reading two entries."""
    return {k: entry.get(k) for k in METRIC_KEYS} | {"tag": entry.get("tag"),
                                                      "mode": entry.get("mode"),
                                                      "date": entry.get("date")}


def run_batch(total, n_par, tag, mode, dry_run=False, quiet=False, timeout=None, seeds=None):
    """Launch one arm (sequential by construction -- the two arms must not share
    the same instance dirs at the same time) and analyse it.

    Returns the metrics dict, or None when dry-running / nothing usable landed.
    """
    os.environ["STSAI_SEARCH"] = "1" if mode == "search" else "0"
    if mode == "search":
        os.environ["STSAI_SEARCH_MODE"] = os.environ.get("STSAI_SEARCH_MODE", "all")
    asc = resolve_ascension()
    gate_timeout = timeout if timeout is not None else int(os.environ.get("STSAI_GATE_TIMEOUT", "7200"))
    asc_tag = f" STSAI_ASCENSION={asc}" if asc > 0 else ""
    print("[GATE] Mode '%s': STSAI_SEARCH=%s STSAI_SEARCH_MODE=%s%s (timeout=%ds)"
          % (mode, os.environ["STSAI_SEARCH"], os.environ.get("STSAI_SEARCH_MODE", "none"), asc_tag, gate_timeout), flush=True)

    if dry_run:
        arm_tag = "%s-%s" % (tag, mode)
        exe = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", ".venv", "Scripts", "python.exe").replace("\\", "/")
        print("[GATE][DRY-RUN] would run arm '%s' against the SAME deployed jar:" % mode, flush=True)
        seeds_arg = f" --seeds <{len(seeds)} seeds>" if seeds else ""
        asc_cli = f" --ascension {asc}" if asc > 0 else ""
        print("[GATE][DRY-RUN]   %s scripts/real_gate.py %d %d %s %s%s%s"
              % (os.path.relpath(exe, ROOT).replace("\\", "/"), total, n_par, arm_tag, mode, seeds_arg, asc_cli), flush=True)
        print("[GATE][DRY-RUN]   env STSAI_SEARCH=%s STSAI_SEARCH_MODE=%s%s STSAI_GATE_TIMEOUT=%d"
              % (os.environ["STSAI_SEARCH"], os.environ.get("STSAI_SEARCH_MODE", "none"), asc_tag, gate_timeout),
              flush=True)
        print("[GATE][DRY-RUN]   in-process: parallel_real_run.main(total=%d, timeout=%d, n_parallel=%d, seeds=%s, ascension=%d)"
              % (total, gate_timeout, n_par, f"[{len(seeds)} seeds]" if seeds else "None", asc), flush=True)
        print("[GATE][DRY-RUN]   then analyze_latest(%d) -> metrics -> history entry "
              "(mode=%s, pair_id=..., arm_games=%d)" % (total, mode, total), flush=True)
        return None

    completed = run_parallel(total, gate_timeout, n_par, seeds=seeds, ascension=asc)
    if not completed or len(completed) < total:
        print("[GATE] only %d/%d runs completed (incomplete run) -- gate inconclusive" %
              (len(completed) if completed else 0, total))
        return None
    m = analyze_latest(total, run_files=[r["filepath"] for r in completed])
    if m is None:
        print("[GATE] no valid runs produced -- gate inconclusive")
        return None
    if not quiet:
        print("\n" + "=" * 78)
        print("REAL-GAME GATE  (model: %s, arm: %s)" % (tag, mode))
        print("=" * 78)
        print("runs %d | avg floor %.2f (sd %.2f, SE %.2f) | act_score %.2f/4 | max %d" % (
            m["n"], m["avg_floor"], m.get("floor_sd") or 0.0, m.get("floor_se") or 0.0,
            m.get("act_score") or 0.0, m["max_floor"]))
        print("  Act 1: reach %.1f%% (>=16) | clear %.1f%% (>=17)" % (m["act1_reach"] * 100, m["act1_clear"] * 100))
        print("  Act 2: reach %.1f%% (>=33) | clear %.1f%% (>=34)" % (m["act2_reach"] * 100, m["act2_clear"] * 100))
        print("  Act 3: reach %.1f%% (>=50) | clear %.1f%% (>=51)" % (m["act3_reach"] * 100, m["act3_clear"] * 100))
        print("  Act 4: reach %.1f%% (>=52) | heart reach %.1f%% (>=55) | win rate (Heartbreaker): %.1f%%" % (
            m["act4_reach"] * 100, m["heart_reach"] * 100, m["win_rate"] * 100))
        print("campfire SMITH %d / REST %d | upgraded cards %d/%d | potion runs %d" % (
            m["smiths"], m["rests"], m["upgraded_cards"], m["total_cards"], m["potion_runs"]))
        print("top killers:", m["killers"])
        unk = m.get("unknown_entities") or {}
        if unk.get("runs_with_telemetry", 0) > 0:
            top_str = ", ".join("%s:%d" % (k, c) for k, c in (unk.get("top") or [])[:5]) or "none"
            print("[UNKNOWN] %d hits across %d runs | by_kind=%s | top=[%s]" % (
                unk.get("total_hits", 0), unk.get("runs_with_telemetry", 0),
                unk.get("by_kind", {}), top_str))
    return m


def _norm_cdf(z):
    """Standard normal CDF (no scipy: this file must run in a bare venv)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def print_baseline_block(metrics, paired_stats=None, baseline=None, baseline_meta=None,
                        calibrate=False):
    base = baseline if baseline is not None else BASELINE
    meta = baseline_meta or {"source": BASELINE_SOURCE_RANDOM_SEED, "comparable": True}
    print("-" * 78)
    print("baseline (%s): avg %.2f | boss %.0f%% | act1 %.1f%%" % (
        base["tag"], base["avg_floor"], base["boss_reach"] * 100,
        base["act1_clear"] * 100))
    print("  rule: PASS if avg_floor >= base - 0.50 AND boss_reach >= base - 0.05"
          " | base is %d-batch mean %s" % (
              base.get("n_batches", 1),
              "/".join("%.2f" % b for b in base.get("batches", [])) or "n/a"))
    _reasons = list(meta.get("reasons") or ([] if meta.get("comparable", True)
                                            else ["fixed seeds vs random seeds"]))
    print("  baseline source: %s%s" % (
        meta.get("source"),
        "" if not _reasons else "  << NOT COMPARABLE with this batch (%s)" % " + ".join(_reasons)))
    for _w in (meta.get("identity_mismatch") or []):
        print("[STAT][WARN] model identity: %s" % _w)
    if not meta.get("comparable", True):
        if "fixed seeds vs random seeds" in _reasons:
            print("[STAT][WARN] this batch played a FIXED seed set, so its mean is not the same "
                  "random variable as the baseline's.")
        if "a different model is deployed" in _reasons:
            print("[STAT][WARN] the deployed jar is NOT the model the baseline measured. A floor is a "
                  "property of weights AND rule set, so the delta below subtracts two experiments.")
        print("[STAT][WARN] the PASS/FAIL below is a shipping guardrail only -- to read it as a "
              "measurement, re-measure the baseline on the same seeds (and the same jar) and pass "
              "--baseline-floor / --baseline-boss (see docs/plans/2026-10-29-roadmap-review.md 2.4).")
    if calibrate:
        verdict = "CALIBRATION"
        improved = False
    else:
        floor_ok = metrics["avg_floor"] >= base["avg_floor"] - 0.5
        boss_ok = metrics["boss_reach"] >= base["boss_reach"] - 0.05
        verdict = "PASS" if (floor_ok and boss_ok) else "FAIL"
        improved = (metrics["avg_floor"] > base["avg_floor"]
                    and metrics["boss_reach"] >= base["boss_reach"])
    # --- how much of the verdict is actually measurable (2026-10-29) -------
    _se = float(metrics.get("floor_se") or 0.0)
    _delta = float(metrics["avg_floor"]) - base["avg_floor"]
    if _se > 0.0:
        _z = _delta / _se
        _parity_fail = 100.0 * _norm_cdf(-0.5 / _se)
        print("[STAT] delta %+0.2f floors | batch sd %.2f | SE %.2f (n=%d) -> z %+0.2f" % (
            _delta, float(metrics.get("floor_sd") or 0.0), _se, metrics["n"], _z))
        print("[STAT] the 0.50-floor tolerance is %.2f SE%s" % (
            0.5 / _se, "" if 0.5 >= _se else "  << INSIDE THE NOISE"))
        print("[STAT] a model at exact parity would fail this rule %.0f%% of the time "
              "at this batch's SE" % _parity_fail)
        print("[STAT] quantiles p10/p50/p90 %.1f/%.1f/%.1f | walls %s | act_score %.2f/4" % (
            float(metrics.get("floor_p10") or 0), float(metrics.get("floor_p50") or 0),
            float(metrics.get("floor_p90") or 0),
            ", ".join("%s: %d" % (k, v) for k, v in
                      sorted((metrics.get("censor") or {}).items(), key=lambda kv: int(kv[0]))
                      if v), float(metrics.get("act_score") or 0)))
    if paired_stats is not None:
        ps = paired_stats
        print("[PAIRED] n=%d mean diff %+.2f±%.2f floors (SE %.2f) z=%+.2f (p=%.4f) | act_score diff %+.2f"
              % (ps["n_paired"], ps["mean_diff_floor"], ps["sd_diff_floor"], ps["se_diff_floor"],
                 ps["z_score"], ps["p_value"], ps["mean_diff_act_score"]))
    if calibrate:
        print("VERDICT: CALIBRATION  (no gate applied: this build has no predecessor on these seeds)")
        print("[GATE] record it as the next baseline with: --baseline-floor %.2f --baseline-boss %.2f "
              "--baseline-tag %s" % (metrics["avg_floor"], metrics["boss_reach"], metrics.get("tag") or ""))
        return verdict
    print("VERDICT: %s%s%s" % (
        verdict,
        "  (+ new best, baseline candidate)" if improved else "",
        "" if meta.get("comparable", True) else
        "  [NOT COMPARABLE: %s]" % " + ".join(_reasons)))
    return verdict


def run_dual(total, n_par, tag, dry_run=False, allow_unpaired=False, timeout=None, seeds_file=None,
             baseline=None, baseline_meta=None, calibrate=False, ascension=0, seed_offset=0):
    """The recommended path: same-weight search arm + pure control arm, recorded
    together with a shared pair_id and compared side by side.

    --dual always runs BOTH arms (that is what makes it GATE-RULE-2 compliant),
    so `allow_unpaired` has nothing to waive here and is accepted only so the
    CLI can stay uniform.
    """
    asc = resolve_ascension(ascension)
    offset = int(seed_offset or 0)
    if offset < 0:
        raise ValueError(f"seed_offset must be >= 0, got {offset}")
    search_n = total // 2
    pure_n = total - search_n
    pair_id = uuid.uuid4().hex[:12]
    panel = panel_identity(seeds_file)
    if seeds_file:
        prov = _seeds_provenance(seeds_file)
        if prov:
            print("[GATE] seeds: %s" % prov, flush=True)
        warn_spent_panel(panel, seeds_file)
        if baseline_meta is not None and not baseline_meta.get("comparable", True):
            print("[GATE] NOTE: this batch is not the baseline's experiment (%s) -> the absolute "
                  "verdict is guardrail-only; the SEARCH-PURE delta below is the number that means "
                  "something." % " + ".join(baseline_meta.get("reasons") or ["see baseline block"]),
                  flush=True)

    seeds = None
    if seeds_file:
        if search_n != pure_n:
            raise ValueError(
                f"--dual with --seeds requires an even total number of runs so both arms evaluate the "
                f"exact same seed set, got total={total} (search={search_n}, pure={pure_n}). "
                f"Please pass e.g. {total-1} or {total+1}."
            )
        seeds = load_seeds_file(seeds_file)
        if offset > 0:
            seeds = seeds[offset:]
        if len(seeds) < search_n:
            raise ValueError(
                f"Seeds file '{seeds_file}' (after seed_offset={offset}) contains {len(seeds)} seeds, "
                f"but need at least {search_n}"
            )
        seeds = seeds[:search_n]

    print("=" * 78, flush=True)
    print("[GATE] DUAL-ARM GATE  tag=%s  pair_id=%s" % (tag, pair_id), flush=True)
    offset_desc = f" offset={offset}" if offset > 0 else ""
    seed_desc = f" | {len(seeds)} fixed seeds ({seeds_file}{offset_desc})" if seeds else ""
    asc_desc = f" | Ascension={asc}" if asc > 0 else ""
    print("[GATE]   search arm: %d games | pure control arm: %d games | same deployed jar, same n_parallel=%d%s%s"
          % (search_n, pure_n, n_par, seed_desc, asc_desc), flush=True)
    print("[GATE]   (GATE RULE 2 -- the control arm is not optional; --dual is the blessed path)",
          flush=True)
    # NOTE: NO pre-flight refusal here. The single-arm path refuses a search run
    # that has no same-weight pure arm in history; --dual is how such a pair gets
    # CREATED, so refusing it would make GATE RULE 2 unsatisfiable. The pair_id
    # recorded below is what the next search batch's pre-flight will accept.
    weights = arm_key(read_jar_buildinfo())
    existing = [e for e in load_history() if e.get("mode") == "pure" and arm_key(e) == weights]
    if existing:
        print("[GATE]   note: %d pure entr%s already exist at these weights; this pair_id is a new, "
              "independently comparable one." % (len(existing), "y" if len(existing) == 1 else "ies"),
              flush=True)
    print("=" * 78, flush=True)

    prev_asc_env = os.environ.get("STSAI_ASCENSION")
    os.environ["STSAI_ASCENSION"] = str(asc)
    try:
        if dry_run:
            # Show the whole plan, launch nothing.
            _mi = read_jar_buildinfo()
            print("[GATE][DRY-RUN] pair_id would be %s" % pair_id, flush=True)
            print("[GATE][DRY-RUN] both arms would be measured against onnx_sha=%s macro_onnx_sha=%s"
                  % (_mi["onnx_sha"], _mi.get("macro_onnx_sha")), flush=True)
            if seeds:
                print("[GATE][DRY-RUN] both arms would receive the same %d seeds from %s (offset=%d)"
                      % (len(seeds), seeds_file, offset), flush=True)
            if asc > 0:
                print("[GATE][DRY-RUN] both arms would run at Ascension %d" % asc, flush=True)
            run_batch(search_n, n_par, tag, "search", dry_run=True, seeds=seeds)
            run_batch(pure_n, n_par, tag, "pure", dry_run=True, seeds=seeds)
            print("[GATE][DRY-RUN] would append 2 history entries (mode=search, mode=pure) sharing "
                  "pair_id=%s," % pair_id, flush=True)
            print("[GATE][DRY-RUN] each carrying the other arm's numbers in 'paired_arm'.", flush=True)
            print("[GATE][DRY-RUN] would print a side-by-side table and a [GATE] search-pure delta line.",
                  flush=True)
            print("[GATE][DRY-RUN] NOTHING launched, NOTHING written.", flush=True)
            return 0

        # ---- arm 1: search ----
        m_search = run_batch(search_n, n_par, tag, "search", timeout=timeout, seeds=seeds)
        if m_search is None:
            print("[GATE] search arm produced no usable runs -- dual-arm gate aborted before the control arm.")
            return 3
        # ---- arm 2: pure control (same jar, same instance dirs, sequential) ----
        m_pure = run_batch(pure_n, n_par, tag, "pure", timeout=timeout, seeds=seeds)
    finally:
        if prev_asc_env is None:
            os.environ.pop("STSAI_ASCENSION", None)
        else:
            os.environ["STSAI_ASCENSION"] = prev_asc_env

    if m_pure is None:
        print("[GATE] pure control arm produced no usable runs -- recording the search arm anyway "
              "(flag: attribution incomplete).")
        entry = make_entry(tag, "search", m_search, pair_id=pair_id, arm_games=search_n,
                           paired_arm={"tag": tag, "mode": "pure", "n": 0, "error": "control arm failed"},
                           baseline=baseline, baseline_meta=baseline_meta, calibrate=calibrate,
                           ascension=asc, seed_offset=offset)
        append_history([entry])
        return 3

    # T3 seed parity. The arms are supposed to play the same dungeons; when one
    # client comes back with a seed nobody asked for (a resumed save), record it
    # and pair the overlap -- do NOT lose the batch on the way to append_history.
    if panel:
        m_search["panel"] = panel
        m_pure["panel"] = panel
    parity = seed_parity(m_search, m_pure) if seeds_file else None
    if parity:
        if not parity["n_common"]:
            raise AssertionError(
                "[GATE] The two arms played no seed in common (search %d, pure %d); "
                "there is nothing to pair. search-only %s | pure-only %s"
                % (parity["n_search"], parity["n_pure"],
                   parity["search_only"], parity["pure_only"]))
        print("[GATE] WARNING: the arms did not play the same seed set "
              "(search %d, pure %d, common %d)."
              % (parity["n_search"], parity["n_pure"], parity["n_common"]), flush=True)
        print("[GATE]   the paired delta uses the %d common seeds only; the stray runs still "
              "count in each arm's own mean." % parity["n_common"], flush=True)
        print("[GATE]   search-only: %s | pure-only: %s"
              % (parity["search_only"], parity["pure_only"]), flush=True)

    paired_stats = compute_paired_stats(m_search, m_pure)

    t_search = "%s-search" % tag
    t_pure = "%s-pure" % tag
    entry_search = make_entry(t_search, "search", m_search, pair_id=pair_id, arm_games=search_n,
                              baseline=baseline, baseline_meta=baseline_meta, calibrate=calibrate,
                              ascension=asc, seed_offset=offset)
    entry_pure = make_entry(t_pure, "pure", m_pure, pair_id=pair_id, arm_games=pure_n,
                            baseline=baseline, baseline_meta=baseline_meta, calibrate=calibrate,
                            ascension=asc, seed_offset=offset)
    if paired_stats:
        entry_search["paired_stats"] = paired_stats
        entry_pure["paired_stats"] = paired_stats
    if parity:
        entry_search["seed_parity"] = dict(parity)
        entry_pure["seed_parity"] = dict(parity)
    entry_search["paired_arm"] = paired_arm_summary(entry_pure)
    entry_pure["paired_arm"] = paired_arm_summary(entry_search)
    append_history([entry_search, entry_pure])

    m_search.setdefault("tag", t_search)
    print_dual_arm_summary(entry_search, entry_pure)
    verdict = print_baseline_block(m_search, paired_stats=paired_stats,
                                   baseline=baseline, baseline_meta=baseline_meta,
                                   calibrate=calibrate)
    print("[GATE] verdict above is the SEARCH arm; the pure control arm just recorded: "
          "avg %.2f | boss %.0f%% | act1 %.1f%%" % (
              m_pure["avg_floor"], m_pure["boss_reach"] * 100, m_pure["act1_clear"] * 100))
    print("[GATE] dual-arm gate done -- pair_id=%s recorded on both entries." % pair_id)
    return 0 if verdict in ("PASS", "CALIBRATION") else 1


def run_single(total, n_par, tag, mode, allow_unpaired=False, dry_run=False, timeout=None,
               seeds_file=None, baseline=None, baseline_meta=None, calibrate=False,
               ascension=0, seed_offset=0):
    """The legacy single-arm path (unchanged CLI, unchanged output) plus the
    GATE RULE 2 pre-flight and the delta-against-existing-control-arm line."""
    asc = resolve_ascension(ascension)
    offset = int(seed_offset or 0)
    if offset < 0:
        raise ValueError(f"seed_offset must be >= 0, got {offset}")
    if not preflight_pair_check(mode, tag, allow_unpaired, dry_run=dry_run):
        return 2
    seeds = None
    panel = panel_identity(seeds_file)
    if seeds_file:
        prov = _seeds_provenance(seeds_file)
        if prov:
            print("[GATE] seeds: %s" % prov, flush=True)
        warn_spent_panel(panel, seeds_file)
        seeds = load_seeds_file(seeds_file)
        if offset > 0:
            seeds = seeds[offset:]
        if len(seeds) < total:
            raise ValueError(
                f"Seeds file '{seeds_file}' (after seed_offset={offset}) contains {len(seeds)} seeds, "
                f"but need at least {total}"
            )
        seeds = seeds[:total]

    prev_asc_env = os.environ.get("STSAI_ASCENSION")
    os.environ["STSAI_ASCENSION"] = str(asc)
    try:
        m = run_batch(total, n_par, tag, mode, dry_run=dry_run, quiet=True, timeout=timeout, seeds=seeds)
    finally:
        if prev_asc_env is None:
            os.environ.pop("STSAI_ASCENSION", None)
        else:
            os.environ["STSAI_ASCENSION"] = prev_asc_env
    if dry_run:
        return 0
    if m is None:
        print("[GATE] no valid runs produced -- gate inconclusive")
        return 4
    if panel:
        m["panel"] = panel
    print("\n" + "=" * 78)
    print("REAL-GAME GATE  (model: %s)" % tag)
    print("=" * 78)
    print("runs %d | avg floor %.2f (sd %.2f) | boss reach %.0f%% | act1 clear %.1f%% | "
          "act_score %.2f/4 | max %d" % (
              m["n"], m["avg_floor"], m.get("floor_sd") or 0.0,
              m["boss_reach"] * 100, m["act1_clear"] * 100,
              m.get("act_score") or 0.0, m["max_floor"]))
    print("campfire SMITH %d / REST %d | upgraded cards %d/%d | potion runs %d" % (
        m["smiths"], m["rests"], m["upgraded_cards"], m["total_cards"], m["potion_runs"]))
    print("top killers:", m["killers"])

    _jar_info = read_jar_buildinfo()
    m.setdefault("onnx_sha", _jar_info.get("onnx_sha"))
    m.setdefault("macro_onnx_sha", _jar_info.get("macro_onnx_sha"))
    m.setdefault("tag", tag)

    hist = load_history()
    paired = find_paired_arm({"mode": mode, "onnx_sha": m.get("onnx_sha"), "macro_onnx_sha": m.get("macro_onnx_sha")}, hist) if mode == "search" else None

    paired_stats = None
    if paired and "seed_runs" in paired and "seed_runs" in m:
        paired_stats = compute_paired_stats(m, paired)

    verdict = print_baseline_block(m, paired_stats=paired_stats,
                                   baseline=baseline, baseline_meta=baseline_meta,
                                   calibrate=calibrate)
    entry = make_entry(tag, mode, m, baseline=baseline, baseline_meta=baseline_meta, calibrate=calibrate,
                       ascension=asc, seed_offset=offset)
    if paired_stats:
        entry["paired_stats"] = paired_stats
    search_entry = entry if mode == "search" else None
    append_history([entry])

    # If a same-weight control arm already exists (dual run or a legacy pair),
    # print the delta -- it is the only number that answers "search vs policy".
    if search_entry is not None and paired is None:
        print("[GATE] NOTE: no pure control arm at onnx_sha=%s macro=%s -- this search score cannot be "
              "attributed. Run: python scripts/real_gate.py --dual %d %d %s"
              % (entry.get("onnx_sha"), entry.get("macro_onnx_sha"), max(2 * total, 2), n_par, tag),
              flush=True)
    elif search_entry is not None and paired is not None and paired.get("pair_id") != entry.get("pair_id"):
        print_dual_arm_summary(search_entry, paired)
    else:
        other = None
        for e in hist:
            if e.get("mode") == "search" and e is not entry and arm_key(e) == arm_key(entry):
                other = e
                break
        if other is not None:
            print_dual_arm_summary(other, entry)
    return 0 if verdict in ("PASS", "CALIBRATION") else 1


def main(argv=None):
    guard()
    parser = argparse.ArgumentParser(
        prog="real_gate.py",
        description="Real-game validation gate (PASS/FAIL vs BASELINE). "
                    "GATE RULE 2 (dual-arm discipline) is enforced mechanically: "
                    "a search arm refuses to run without a same-weight pure control arm "
                    "unless --allow-unpaired is passed.",
        epilog="Recommended: python scripts/real_gate.py --dual 50 5 <tag>  "
               "(25 search + 25 pure at the same weights, one shared pair_id, "
               "side-by-side search-pure delta printed and stored in both entries).")
    parser.add_argument("total", nargs="?", type=int, default=25,
                        help="total games for the batch (verdict batches: 25-30)")
    parser.add_argument("n_parallel", nargs="?", type=int, default=5,
                        help="concurrent game clients")
    parser.add_argument("tag", nargs="?", default="untagged", help="model/build tag")
    parser.add_argument("mode", nargs="?", default="pure",
                        help='"pure" (default) or "search"; ignored when --dual')
    parser.add_argument("--dual", action="store_true",
                        help="run BOTH arms (total/2 search + total/2 pure) against the same "
                             "deployed jar and compare them (GATE RULE 2 compliant)")
    parser.add_argument("--dry-run", action="store_true",
                        help="with --dual: print the exact arm invocations, launch nothing, "
                             "write nothing")
    parser.add_argument("--check-only", action="store_true",
                        help="validate logs/real_gate_history.json for unpaired search entries; "
                             "exit non-zero if any")
    parser.add_argument("--allow-unpaired", action="store_true",
                        help="override the dual-arm pre-flight refusal (entry stays unattributable)")
    parser.add_argument("--seeds", type=str, default=None,
                        help="path to seeds file (.json or .txt) for paired run evaluation")
    parser.add_argument("--seed-offset", type=int, default=0,
                        help="skip the first K seeds when slicing --seeds (default: 0)")
    parser.add_argument("--ascension", type=int, default=0,
                        help="Ascension level 0..20 (default: 0; marks A0 baselines NOT COMPARABLE when >0 "
                             "unless --baseline-floor is passed)")
    parser.add_argument("--baseline-floor", type=float, default=None,
                        help="same-seed baseline avg floor; REQUIRED to make a --seeds verdict "
                             "comparable (the built-in 42.98 was measured on random seeds)")
    parser.add_argument("--baseline-boss", type=float, default=None,
                        help="same-seed baseline boss_reach (0-1); defaults to the legacy 1.00")
    parser.add_argument("--baseline-tag", type=str, default="",
                        help="label recorded with an explicit baseline (e.g. tag it was measured on)")
    parser.add_argument("--timeout", type=int, default=7200,
                        help="gate timeout in seconds (default: 7200)")
    parser.add_argument("--calibrate", action="store_true",
                        help="record this batch as a CALIBRATION of the deployed build instead of a "
                             "gate: no PASS/FAIL is written, the measured floor/boss become the "
                             "--baseline-floor/--baseline-boss a later gate is judged against")
    parser.add_argument("--gpu-server", action="store_true",
                        help="Wave 5: launch shared local GPU micro-batch inference daemon (127.0.0.1) "
                             "and verify its checkpoint matches the deployed Jar's unified_model.onnx")
    parser.add_argument("--gpu-ckpt", type=str, default="",
                        help="Optional UnifiedNet .pt checkpoint for --gpu-server (auto-resolved from deploy_history.json if omitted)")
    parser.add_argument("--gpu-bf16", action="store_true",
                        help="Enable CUDA BF16 autocast inside --gpu-server")
    parser.add_argument("--map-key-bonus", type=float, default=None,
                        help="Optional Wave 3B-2 -Dstsai.map.key_bonus override forwarded to all clients")
    args = parser.parse_args(argv)
    if args.ascension < 0 or args.ascension > 20:
        print(f"[GATE] invalid --ascension {args.ascension} (expected 0..20)")
        return 2
    if args.seed_offset < 0:
        print(f"[GATE] invalid --seed-offset {args.seed_offset} (expected >= 0)")
        return 2
    if args.calibrate and (args.baseline_floor is not None or args.baseline_boss is not None):
        print("[GATE] --calibrate measures a new baseline, so it cannot be judged against one "
              "(--baseline-floor/--baseline-boss given). Drop them.")
        return 2

    if args.check_only:
        violations, _nsearch, _npaired = verify_pairing(load_history())
        if violations:
            print("[GATE] FAIL: %d unpaired search entr%s -- restore the control arm before "
                  "trusting any of them." % (len(violations), "y" if len(violations) == 1 else "ies"),
                  flush=True)
            return 1
        print("[GATE] OK: every search entry has a same-weight pure control arm.")
        return 0

    _deployed = read_jar_buildinfo()
    baseline, baseline_meta = resolve_baseline(
        floor=args.baseline_floor, boss=args.baseline_boss, tag=args.baseline_tag or None,
        fixed_seeds=bool(args.seeds), identity=_deployed,
        seeds_path=args.seeds or None, ascension=args.ascension)
    if _deployed.get("build_tag", "").startswith("UNREADABLE"):
        print("[GATE] WARNING: cannot read the deployed jar's buildinfo (%s) -- this verdict has no "
              "model identity." % _deployed.get("build_tag"), flush=True)
    elif baseline_meta.get("identity_mismatch") and args.baseline_floor is None and args.baseline_boss is None:
        print("[GATE] WARNING: the deployed jar is not the build the baseline recorded -- %s"
              % "; ".join(baseline_meta["identity_mismatch"]), flush=True)
    if args.baseline_tag and args.baseline_floor is None and args.baseline_boss is None:
        print("[GATE] note: --baseline-tag is ignored without --baseline-floor/--baseline-boss",
              flush=True)
    if args.baseline_floor is not None or args.baseline_boss is not None:
        print("[GATE] explicit baseline: avg %.2f | boss %.0f%% | tag %s"
              % (baseline["avg_floor"], baseline["boss_reach"] * 100, baseline["tag"]), flush=True)
    elif args.seeds and not baseline_meta["comparable"]:
        print("[GATE] WARNING: --seeds fixes the dungeons but this batch is not the experiment the "
              "baseline recorded (%s).\n[GATE]   The absolute verdict below is NOT comparable; only "
              "the search-pure delta is. Re-measure the baseline on these seeds and this jar, then "
              "pass --baseline-floor." % " + ".join(baseline_meta.get("reasons") or ["unknown"]),
              flush=True)
    elif args.ascension > 0 and not baseline_meta["comparable"]:
        print("[GATE] WARNING: --ascension %d cannot be compared against an A0 baseline (%s).\n"
              "[GATE]   The absolute verdict below is NOT comparable; pass --baseline-floor to "
              "supply a same-Ascension baseline."
              % (args.ascension, " + ".join(baseline_meta.get("reasons") or ["unknown"])),
              flush=True)

    if args.mode not in ("pure", "search"):
        print(f"[GATE] invalid mode '{args.mode}' (pure|search) -- refusing to run an unattributable gate")
        return 2

    if args.calibrate:
        print("[GATE] CALIBRATION MODE: no PASS/FAIL is recorded. These runs measure what the "
              "deployed jar actually does on these seeds, and the numbers become the baseline a "
              "later gate is judged against (the built-in %s was measured on other weights AND "
              "other rules)." % BASELINE.get("tag"), flush=True)

    if args.dual:
        if args.mode != "pure":
            print("[GATE] note: --dual runs BOTH arms, so the '%s' positional is ignored." % args.mode,
                  flush=True)

    # Wave 5: Optional shared local GPU micro-batch inference daemon + Wave 3B-2 map_key_bonus forwarding
    gpu_proc = None
    gpu_port_file = None
    bound_port = 0
    prev_gpu_env = os.environ.get("STSAI_GPU_SERVER")
    prev_bf16_env = os.environ.get("STSAI_GPU_BF16")
    prev_mkb_env = os.environ.get("STSAI_MAP_KEY_BONUS")
    try:
        if args.map_key_bonus is not None:
            mkb_v = float(args.map_key_bonus)
            if not math.isfinite(mkb_v) or mkb_v < 0.0:
                print(f"[GATE] invalid --map-key-bonus {args.map_key_bonus} (expected finite >= 0.0)")
                return 2
            os.environ["STSAI_MAP_KEY_BONUS"] = str(mkb_v)
            print(f"[GATE] Wave 3B-2 Map 3-Key DP bonus enabled: -Dstsai.map.key_bonus={mkb_v:.2f}", flush=True)
        if args.gpu_server:
            if args.dry_run:
                bf_flag = " --bf16" if args.gpu_bf16 else ""
                mkb_s = f" STSAI_MAP_KEY_BONUS={os.environ.get('STSAI_MAP_KEY_BONUS', '0')}"
                print(f"[GATE][DRY-RUN] would launch scripts/gpu_infer_server.py --ckpt {args.gpu_ckpt or '<auto>'} --verify-onnx {DEPLOYED_JAR} --parent-pid {os.getpid()}{bf_flag}{mkb_s}", flush=True)
            else:
                import subprocess
                import tempfile
                from gpu_infer_server import ping_server, shutdown_server

                ckpt_use = str(args.gpu_ckpt or "").strip()
                if not ckpt_use:
                    # Auto-resolve deployed unified_ckpt from logs/deploy_history.json (prefer exact relpath, Audit H5)
                    dep_sha = str(_deployed.get("unified_onnx_sha", "") or "")
                    dh_path = os.path.join(ROOT, "logs", "deploy_history.json")
                    if os.path.isfile(dh_path):
                        try:
                            with open(dh_path, "r", encoding="utf-8") as dh_fh:
                                dh = json.load(dh_fh)
                            for ent in reversed(dh):
                                if dep_sha and str(ent.get("unified_onnx_sha256", "")).startswith(dep_sha[:12]):
                                    rel_p = str(ent.get("unified_ckpt_relpath", "") or "").strip()
                                    if rel_p:
                                        cand_abs = rel_p if os.path.isabs(rel_p) else os.path.join(ROOT, rel_p)
                                        if os.path.isfile(cand_abs):
                                            ckpt_use = cand_abs
                                            break
                                    cand_name = str(ent.get("unified_ckpt", "") or "")
                                    ent_tag = str(ent.get("tag", "") or "").lower()
                                    if cand_name:
                                        matches = glob.glob(os.path.join(ROOT, "checkpoints", "**", cand_name), recursive=True)
                                        if matches:
                                            matches.sort(
                                                key=lambda p: (
                                                    1 if (ent_tag and os.path.basename(os.path.dirname(p)).lower() in ent_tag) else 0,
                                                    os.path.getmtime(p),
                                                ),
                                                reverse=True,
                                            )
                                            ckpt_use = matches[0]
                                            break
                        except Exception:
                            pass
                if not ckpt_use or not os.path.isfile(ckpt_use):
                    print("[GATE] ERROR: --gpu-server requires a matching --gpu-ckpt <.pt> (auto-resolution failed).", flush=True)
                    return 2
                fd, gpu_port_file = tempfile.mkstemp(prefix="stsai_gpu_port_", suffix=".txt")
                os.close(fd)
                os.remove(gpu_port_file)
                srv_cmd = [
                    sys.executable,
                    os.path.join(ROOT, "scripts", "gpu_infer_server.py"),
                    "--ckpt", ckpt_use,
                    "--verify-onnx", DEPLOYED_JAR,
                    "--port", "0",
                    "--port-file", gpu_port_file,
                    "--parent-pid", str(os.getpid()),
                ]
                if args.gpu_bf16:
                    srv_cmd.append("--bf16")
                gpu_proc = subprocess.Popen(srv_cmd, cwd=ROOT)
                t_wait = time.time() + 30.0
                while time.time() < t_wait:
                    if gpu_proc.poll() is not None:
                        print(f"[GATE] ERROR: gpu_infer_server.py exited early with rc={gpu_proc.returncode}", flush=True)
                        return 2
                    if os.path.isfile(gpu_port_file):
                        try:
                            with open(gpu_port_file, "r", encoding="utf-8") as pf_fh:
                                txt_p = pf_fh.read().strip()
                            if txt_p:
                                bound_port = int(txt_p)
                                if ping_server("127.0.0.1", bound_port, timeout=0.5):
                                    break
                        except Exception:
                            pass
                    time.sleep(0.1)
                if bound_port <= 0 or not ping_server("127.0.0.1", bound_port, timeout=0.5):
                    print("[GATE] ERROR: gpu_infer_server.py failed readiness ping within 30s.", flush=True)
                    return 2
                os.environ["STSAI_GPU_SERVER"] = f"127.0.0.1:{bound_port}"
                os.environ["STSAI_GPU_BF16"] = "1" if args.gpu_bf16 else "0"
                print(f"[GATE] Wave 5 GPU inference daemon READY at 127.0.0.1:{bound_port} (ckpt={ckpt_use}, bf16={int(args.gpu_bf16)})", flush=True)

        if args.dual:
            return run_dual(args.total, args.n_parallel, args.tag, args.dry_run, args.allow_unpaired,
                            timeout=args.timeout, seeds_file=args.seeds,
                            baseline=baseline, baseline_meta=baseline_meta,
                            calibrate=args.calibrate, ascension=args.ascension,
                            seed_offset=args.seed_offset)

        return run_single(args.total, args.n_parallel, args.tag, args.mode, args.allow_unpaired,
                          args.dry_run, timeout=args.timeout, seeds_file=args.seeds,
                          baseline=baseline, baseline_meta=baseline_meta,
                          calibrate=args.calibrate, ascension=args.ascension,
                          seed_offset=args.seed_offset)
    finally:
        if prev_gpu_env is None:
            os.environ.pop("STSAI_GPU_SERVER", None)
        else:
            os.environ["STSAI_GPU_SERVER"] = prev_gpu_env
        if prev_bf16_env is None:
            os.environ.pop("STSAI_GPU_BF16", None)
        else:
            os.environ["STSAI_GPU_BF16"] = prev_bf16_env
        if prev_mkb_env is None:
            os.environ.pop("STSAI_MAP_KEY_BONUS", None)
        else:
            os.environ["STSAI_MAP_KEY_BONUS"] = prev_mkb_env
        if gpu_proc is not None and gpu_proc.poll() is None:
            # Graceful localhost TCP shutdown flushes [GPU-SERVER] STOPPED latency stats on Windows (Audit M8)
            if bound_port > 0:
                try:
                    from gpu_infer_server import shutdown_server as _sd_srv
                    _sd_srv("127.0.0.1", bound_port, timeout=0.5)
                    gpu_proc.wait(timeout=3)
                except Exception:
                    pass
            if gpu_proc.poll() is None:
                try:
                    gpu_proc.terminate()
                    gpu_proc.wait(timeout=5)
                except Exception:
                    try:
                        gpu_proc.kill()
                    except Exception:
                        pass
        if gpu_port_file and os.path.isfile(gpu_port_file):
            try:
                os.remove(gpu_port_file)
            except OSError:
                pass



if __name__ == "__main__":
    sys.exit(main())
