#!/usr/bin/env python3
"""Golden Gate: regression-detection evaluation for pinned checkpoints and seeds.

Evaluates a pinned checkpoint on a pinned seed subset and asserts that the mean floor
is within tolerance and per-seed agreement is sane, preventing silent performance loss
from refactors or code drift.

Subcommands:
    record: Run an eval and write/extend a golden JSON baseline.
    check:  Run an eval and compare against the stored golden baseline (exit 0 PASS / 1 FAIL).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS_FILE = ROOT / "data" / "gate_seeds_50.json"
DEFAULT_CHECKPOINT_DIR = ROOT / "checkpoints" / "coevolution"
DEFAULT_GOLDEN_FILE = ROOT / "data" / "golden_gate.json"
DEFAULT_N_SEEDS = 40
DEFAULT_TOLERANCE = 1.0


def get_checkpoint_bytes(
    ckpt_path: str | Path,
    macro_path: str | Path | None = None,
    battle_path: str | Path | None = None,
) -> bytes:
    """Read bytes representing the checkpoint weights for hashing."""
    if macro_path and battle_path:
        mp = Path(macro_path)
        bp = Path(battle_path)
        if not mp.is_file():
            raise FileNotFoundError(f"Macro model not found: {mp}")
        if not bp.is_file():
            raise FileNotFoundError(f"Battle model not found: {bp}")
        return mp.read_bytes() + bp.read_bytes()

    p = Path(ckpt_path)
    if p.is_file():
        return p.read_bytes()

    if p.is_dir():
        pairs = [
            ("best_macro.pt", "best_battle.pt"),
            ("latest_macro.pt", "latest_battle.pt"),
            ("deployed_macro.pt", "deployed_battle.pt"),
        ]
        for m_name, b_name in pairs:
            m = p / m_name
            b = p / b_name
            if m.is_file() and b.is_file():
                return m.read_bytes() + b.read_bytes()

        pt_files = sorted(p.glob("*.pt"))
        if pt_files:
            buf = bytearray()
            for f in pt_files:
                buf.extend(f.read_bytes())
            return bytes(buf)

        raise FileNotFoundError(f"No checkpoint .pt files found in directory: {p}")

    raise FileNotFoundError(f"Checkpoint path not found: {p}")


def resolve_models(
    ckpt_path: str | Path,
    macro_path: str | Path | None = None,
    battle_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve paths to macro and battle model files."""
    if macro_path and battle_path:
        mp = Path(macro_path)
        bp = Path(battle_path)
        if not mp.is_file():
            raise FileNotFoundError(f"Macro model not found: {mp}")
        if not bp.is_file():
            raise FileNotFoundError(f"Battle model not found: {bp}")
        return mp, bp

    p = Path(ckpt_path)
    if p.is_dir():
        pairs = [
            ("best_macro.pt", "best_battle.pt"),
            ("latest_macro.pt", "latest_battle.pt"),
            ("deployed_macro.pt", "deployed_battle.pt"),
        ]
        for m_name, b_name in pairs:
            m = p / m_name
            b = p / b_name
            if m.is_file() and b.is_file():
                return m, b

        pt_files = sorted(p.glob("*.pt"))
        m_candidates = [f for f in pt_files if "macro" in f.name]
        b_candidates = [f for f in pt_files if "battle" in f.name]
        if m_candidates and b_candidates:
            return m_candidates[0], b_candidates[0]
        if len(pt_files) >= 2:
            return pt_files[0], pt_files[1]
        if len(pt_files) == 1:
            return pt_files[0], pt_files[0]

        raise FileNotFoundError(f"No checkpoint files found in directory: {p}")

    if p.is_file():
        return p, p

    raise FileNotFoundError(f"Checkpoint path not found: {p}")


def _protocol_tag(
    mode: str = "search",
    search_prior: str = "off",
    n_seeds: int = DEFAULT_N_SEEDS,
    sims: int | None = None,
    search_root: str = "puct",
    search_prior_tau: float = 1.6,
    sim_version: str | None = None,
) -> bytes:
    """Canonical header for every scoring caliber that is NOT inside the weight bytes.

    mode / search_prior / n_seeds decide what a floor number MEANS.  Leaving them
    out of the key lets a baseline recorded on one caliber be "checked" against a
    run on another -- exactly the cross-caliber subtraction this repo forbids
    (docs/STATE.md: 训练 5 sims 与评测 80/200 sims 同一权重差 7-8 层).  So they go
    into the hash: change the caliber and the key changes with it.
    """
    header = "mode=%s|prior=%s|n=%d|root=%s|tau=%.4g" % (
        mode,
        search_prior,
        int(n_seeds),
        search_root,
        float(search_prior_tau),
    )
    if sims is not None:
        header += "|sims=%d" % int(sims)
    if sim_version:
        header += "|sim=%s" % sim_version
    return header.encode("utf-8")


def compute_key(
    seeds_path: str | Path,
    ckpt_path: str | Path,
    macro_path: str | Path | None = None,
    battle_path: str | Path | None = None,
    mode: str = "search",
    search_prior: str = "off",
    n_seeds: int = DEFAULT_N_SEEDS,
    sims: int | None = None,
    search_root: str = "puct",
    search_prior_tau: float = 1.6,
    sim_version: str | None = None,
) -> str:
    """Compute sha256 of (scoring caliber + seeds bytes + checkpoint bytes).

    Ensures a new checkpoint, changed seeds, or a different scoring caliber can
    never silently reuse an old baseline.
    """
    seeds_p = Path(seeds_path)
    if not seeds_p.is_file():
        raise FileNotFoundError(f"Seeds file not found: {seeds_p}")

    seeds_bytes = seeds_p.read_bytes()
    ckpt_bytes = get_checkpoint_bytes(ckpt_path, macro_path, battle_path)

    h = hashlib.sha256()
    h.update(_protocol_tag(
        mode=mode,
        search_prior=search_prior,
        n_seeds=n_seeds,
        sims=sims,
        search_root=search_root,
        search_prior_tau=search_prior_tau,
        sim_version=sim_version,
    ))
    h.update(b"\x00")
    h.update(seeds_bytes)
    h.update(b"\x00")
    h.update(ckpt_bytes)
    return h.hexdigest()


def run_eval_subprocess(
    seeds_file: str | Path,
    checkpoint_path: str | Path,
    n_seeds: int = DEFAULT_N_SEEDS,
    mode: str = "search",
    search_prior: str = "off",
    workers: int = 4,
    macro_path: str | None = None,
    battle_path: str | None = None,
    report_gph: bool = False,
    extra_args: list[str] | None = None,
) -> dict:
    """Execute tools/eval_sim_search.py in a subprocess with an explicit temp --dump file.

    Never imports the trainer. Returns parsed dump dictionary.
    """
    macro_p, battle_p = resolve_models(checkpoint_path, macro_path, battle_path)
    eval_script = ROOT / "tools" / "eval_sim_search.py"
    if not eval_script.is_file():
        raise FileNotFoundError(f"Eval script not found at {eval_script}")

    py_exec = sys.executable

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tmp:
        dump_file = Path(tmp.name)

    try:
        cmd = [
            py_exec,
            str(eval_script),
            "--games", str(n_seeds),
            "--mode", mode,
            "--search-prior", search_prior,
            "--workers", str(workers),
            "--seeds-file", str(seeds_file),
            "--macro-path", str(macro_p),
            "--battle-path", str(battle_p),
            "--dump", str(dump_file),
        ]
        if report_gph:
            cmd.append("--report-gph")
        if extra_args:
            cmd.extend(extra_args)

        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=False, check=False)
        out = res.stdout.decode("utf-8", errors="replace")
        err = res.stderr.decode("utf-8", errors="replace")
        if res.returncode != 0:
            err_msg = err or out
            raise RuntimeError(f"eval_sim_search.py failed with returncode {res.returncode}:\n{err_msg}")

        if not dump_file.is_file() or dump_file.stat().st_size == 0:
            raise RuntimeError(f"eval_sim_search.py did not write dump file or file is empty: {dump_file}")

        with open(dump_file, "r", encoding="utf-8") as f:
            dump_data = json.load(f)
        return dump_data
    finally:
        if dump_file.is_file():
            try:
                dump_file.unlink()
            except OSError:
                pass


def load_golden_database(golden_path: str | Path) -> dict[str, dict]:
    """Load golden baseline entries from JSON file."""
    gp = Path(golden_path)
    if not gp.is_file():
        raise FileNotFoundError(f"Golden baseline file not found: {gp}")
    with open(gp, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "key" in data and isinstance(data["key"], str) and "mean_floor" in data:
        return {data["key"]: data}
    return data


def get_baseline(golden_path: str | Path, key: str) -> dict | None:
    """Retrieve golden baseline dict for a given key."""
    try:
        db = load_golden_database(golden_path)
    except FileNotFoundError:
        return None
    return db.get(key)


def save_golden_baseline(golden_path: str | Path, baseline: dict) -> None:
    """Save or extend golden baseline JSON database with a new entry."""
    gp = Path(golden_path)
    db = {}
    if gp.is_file():
        try:
            db = load_golden_database(gp)
        except Exception:
            db = {}
    db[baseline["key"]] = baseline
    gp.parent.mkdir(parents=True, exist_ok=True)
    with open(gp, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)


def check_per_seed_agreement(
    baseline_floors: dict[str, int],
    current_floors: dict[str, int],
    tolerance: float,
) -> tuple[bool, str, dict]:
    """Assess whether per-seed floor agreement is sane between current run and baseline.

    Returns:
        (is_sane, summary_str, metrics_dict)
    """
    b_seeds = set(baseline_floors.keys())
    c_seeds = set(current_floors.keys())
    common = sorted(b_seeds & c_seeds)

    if not common:
        return False, "No common seeds found between current run and golden baseline", {}

    if len(common) < len(b_seeds):
        return False, f"Incomplete seed coverage: {len(common)}/{len(b_seeds)} baseline seeds present", {}

    diffs = [current_floors[s] - baseline_floors[s] for s in common]
    exact_matches = sum(1 for d in diffs if d == 0)
    max_diff = max(abs(d) for d in diffs)
    mean_abs_diff = statistics.mean([abs(d) for d in diffs])
    sd_diff = statistics.stdev(diffs) if len(diffs) > 1 else 0.0

    metrics = {
        "common_count": len(common),
        "exact_matches": exact_matches,
        "max_diff": max_diff,
        "mean_abs_diff": mean_abs_diff,
        "sd_diff": sd_diff,
    }

    # Sanity checks:
    # 1. No invalid floors (<0 or >60 in STS)
    for s in common:
        fl = current_floors[s]
        if fl < 0 or fl > 60:
            return False, f"Invalid floor value {fl} on seed {s}", metrics

    # 2. Per-seed diff spread: standard deviation of per-seed differences should not be chaotic
    max_allowed_sd = max(6.0, tolerance * 4.0)
    if sd_diff > max_allowed_sd:
        return False, f"Per-seed diff stdev ({sd_diff:.2f}) exceeds sanity threshold ({max_allowed_sd:.2f})", metrics

    summary = (
        f"{len(common)} seeds, {exact_matches}/{len(common)} exact matches "
        f"({exact_matches/len(common)*100:.1f}%), max |diff|: {max_diff}"
    )
    return True, summary, metrics


def record_cmd(args: argparse.Namespace) -> int:
    """Execute 'record' subcommand: evaluate and write baseline to golden JSON."""
    sims = getattr(args, "sims", None)
    search_root = getattr(args, "search_root", "puct")
    search_prior_tau = float(getattr(args, "search_prior_tau", 1.6))
    key = compute_key(
        args.seeds_file, args.checkpoint, args.macro_path, args.battle_path,
        args.mode, args.search_prior,
        n_seeds=args.n_seeds, sims=sims,
        search_root=search_root, search_prior_tau=search_prior_tau,
    )
    tol = args.tolerance if args.tolerance is not None else DEFAULT_TOLERANCE

    extra_eval_args = ["--search-root", str(search_root), "--search-prior-tau", str(search_prior_tau)]
    if sims is not None:
        extra_eval_args.extend(["--sims", str(sims)])

    dump = run_eval_subprocess(
        seeds_file=args.seeds_file,
        checkpoint_path=args.checkpoint,
        n_seeds=args.n_seeds,
        mode=args.mode,
        search_prior=args.search_prior,
        workers=args.workers,
        macro_path=args.macro_path,
        battle_path=args.battle_path,
        report_gph=args.report_gph,
        extra_args=extra_eval_args,
    )

    mean_floor = float(dump.get("mean_floor", 0.0))
    se = float(dump.get("se", 0.0))
    per_seed = {str(r["seed"]): int(r["floor"]) for r in dump.get("rows", [])}

    baseline = {
        "key": key,
        "mean_floor": round(mean_floor, 4),
        "per_seed_floors": per_seed,
        "per-seed floors": per_seed,
        "se": round(se, 4),
        "tolerance": round(tol, 2),
        "provenance": {
            "seeds_file": str(args.seeds_file),
            "checkpoint": str(args.checkpoint),
            "n_seeds": args.n_seeds,
            "mode": args.mode,
            "search_prior": args.search_prior,
            "search_root": dump.get("search_root", search_root),
            "search_prior_tau": dump.get("search_prior_tau", search_prior_tau),
            "sims": sims,
            "playout_weights_len": dump.get("playout_weights_len", 0),
            "playout_nnue_len": dump.get("playout_nnue_len", 0),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "sim_version": dump.get("sim_version", ""),
            "macro_sha": dump.get("macro_sha", ""),
            "battle_sha": dump.get("battle_sha", ""),
        },
    }

    save_golden_baseline(args.golden_file, baseline)

    print("=" * 70)
    print("[GOLDEN] Recorded Baseline")
    print(f"[GOLDEN] Key:             {key}")
    print(f"[GOLDEN] Mean floor:      {mean_floor:.2f} (SE: {se:.3f})")
    print(f"[GOLDEN] Seeds evaluated: {len(per_seed)}")
    print(f"[GOLDEN] Tolerance:       +-{tol:.2f}")
    print(f"[GOLDEN] Output file:     {args.golden_file}")
    print("=" * 70)
    return 0


def check_cmd(args: argparse.Namespace) -> int:
    """Execute 'check' subcommand: evaluate and compare with golden baseline."""
    gp = Path(args.golden_file)
    if not gp.is_file():
        print(f"[GOLDEN][ERROR] Golden file not found: {gp}", file=sys.stderr)
        print(f"[GOLDEN][ERROR] Run 'python scripts/golden_gate.py record' to establish a baseline.", file=sys.stderr)
        sys.exit(2)

    sims = getattr(args, "sims", None)
    search_root = getattr(args, "search_root", "puct")
    search_prior_tau = float(getattr(args, "search_prior_tau", 1.6))
    key = compute_key(
        args.seeds_file, args.checkpoint, args.macro_path, args.battle_path,
        args.mode, args.search_prior,
        n_seeds=args.n_seeds, sims=sims,
        search_root=search_root, search_prior_tau=search_prior_tau,
    )
    baseline = get_baseline(gp, key)
    if baseline is None:
        print(f"[GOLDEN][ERROR] No baseline found for key: {key}", file=sys.stderr)
        print(f"[GOLDEN][ERROR] Golden file exists at {gp}, but has no entry matching this checkpoint and seeds file.", file=sys.stderr)
        sys.exit(2)

    tol = args.tolerance if args.tolerance is not None else float(baseline.get("tolerance", DEFAULT_TOLERANCE))
    extra_eval_args = ["--search-root", str(search_root), "--search-prior-tau", str(search_prior_tau)]
    if sims is not None:
        extra_eval_args.extend(["--sims", str(sims)])

    dump = run_eval_subprocess(
        seeds_file=args.seeds_file,
        checkpoint_path=args.checkpoint,
        n_seeds=args.n_seeds,
        mode=args.mode,
        search_prior=args.search_prior,
        workers=args.workers,
        macro_path=args.macro_path,
        battle_path=args.battle_path,
        report_gph=args.report_gph,
        extra_args=extra_eval_args,
    )

    current_mean = float(dump.get("mean_floor", 0.0))
    current_se = float(dump.get("se", 0.0))
    current_per_seed = {str(r["seed"]): int(r["floor"]) for r in dump.get("rows", [])}

    baseline_mean = float(baseline.get("mean_floor", 0.0))
    baseline_se = float(baseline.get("se", 0.0))
    diff = current_mean - baseline_mean

    base_per_seed = baseline.get("per_seed_floors") or baseline.get("per-seed floors") or {}
    is_sane, sanity_summary, _ = check_per_seed_agreement(base_per_seed, current_per_seed, tol)

    base_sim = str((baseline.get("provenance") or {}).get("sim_version") or "")
    curr_sim = str(dump.get("sim_version") or "")
    sim_ok = not (base_sim and curr_sim and base_sim != curr_sim)

    mean_ok = abs(diff) <= (tol + 1e-9)
    verdict = mean_ok and is_sane and sim_ok

    print("=" * 70)
    print(f"[GOLDEN] Golden Gate Check")
    print(f"[GOLDEN] Key:             {key[:16]}... ({key})")
    print(f"[GOLDEN] Baseline mean:   {baseline_mean:.2f} floors (SE: {baseline_se:.3f})")
    print(f"[GOLDEN] Current mean:    {current_mean:.2f} floors (SE: {current_se:.3f})")
    print(f"[GOLDEN] Delta:           {diff:+.2f} floors (Tolerance: +-{tol:.2f})")
    print(f"[GOLDEN] Per-seed:        {sanity_summary}")
    print(f"[GOLDEN] Sanity:          {'PASS' if is_sane else 'FAIL: ' + sanity_summary}")
    if not sim_ok:
        print(f"[GOLDEN] SimVer:          FAIL: baseline={base_sim!r} != current={curr_sim!r}")

    reason = f"|diff| {abs(diff):.2f} <= {tol:.2f}" if mean_ok else f"|diff| {abs(diff):.2f} > {tol:.2f}"
    if not is_sane:
        reason += " and per-seed agreement failed"
    if not sim_ok:
        reason += f" and sim_version mismatch ({base_sim} != {curr_sim})"
    print(f"[GOLDEN] Verdict:         {'PASS' if verdict else 'FAIL'} ({reason})")
    print("=" * 70)

    return 0 if verdict else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(description="Golden Gate: regression-detection evaluation.")
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to execute")

    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument(
        "--checkpoint", "--checkpoint-dir", "--ckpt",
        dest="checkpoint",
        default=str(DEFAULT_CHECKPOINT_DIR),
        help=f"Checkpoint file or directory (default: {DEFAULT_CHECKPOINT_DIR})",
    )
    parent_parser.add_argument(
        "--seeds-file", "--seeds",
        dest="seeds_file",
        default=str(DEFAULT_SEEDS_FILE),
        help=f"Path to seeds JSON file (default: {DEFAULT_SEEDS_FILE})",
    )
    parent_parser.add_argument(
        "-n", "--games", "--n-seeds",
        dest="n_seeds",
        type=int,
        default=DEFAULT_N_SEEDS,
        help=f"Number of seeds to evaluate (default: {DEFAULT_N_SEEDS})",
    )
    parent_parser.add_argument(
        "-t", "--tolerance",
        dest="tolerance",
        type=float,
        default=None,
        help="Tolerance in floors (default: 1.0 for record, stored tolerance for check)",
    )
    parent_parser.add_argument(
        "--golden-file", "--golden",
        dest="golden_file",
        default=str(DEFAULT_GOLDEN_FILE),
        help=f"Golden baseline JSON file (default: {DEFAULT_GOLDEN_FILE})",
    )
    parent_parser.add_argument(
        "--mode",
        choices=["search", "pure"],
        default="search",
        help="Evaluation mode (default: search)",
    )
    parent_parser.add_argument(
        "--search-prior",
        choices=["on", "off"],
        default="off",
        help="Search prior switch (default: off)",
    )
    parent_parser.add_argument(
        "--sims",
        type=int,
        default=None,
        help="Optional MCTS sim count override (hashed into key when specified)",
    )
    parent_parser.add_argument(
        "--search-root",
        choices=["puct", "gumbel"],
        default="puct",
        help="Search root selector (default: puct)",
    )
    parent_parser.add_argument(
        "--search-prior-tau",
        type=float,
        default=1.6,
        help="Prior temperature softening tau (default: 1.6)",
    )
    parent_parser.add_argument(
        "-w", "--workers",
        type=int,
        default=4,
        help="Subprocess worker count (default: 4)",
    )
    parent_parser.add_argument(
        "--macro-path",
        default=None,
        help="Explicit macro model path",
    )
    parent_parser.add_argument(
        "--battle-path",
        default=None,
        help="Explicit battle model path",
    )
    parent_parser.add_argument(
        "--report-gph",
        action="store_true",
        default=False,
        help="Report games per hour in eval output",
    )

    subparsers.add_parser("record", parents=[parent_parser], help="Run eval and record golden baseline")
    subparsers.add_parser("check", parents=[parent_parser], help="Run eval and check against golden baseline")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "record":
        return record_cmd(args)
    elif args.subcommand == "check":
        return check_cmd(args)
    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())
