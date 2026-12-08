#!/usr/bin/env python3
"""Experiment ledger and paired evaluation comparison tool.

Subcommands:
  harvest   Scan root for eval dumps, deduplicate by identity, save to JSONL.
  list      Display fixed-width summary table with filters.
  pair      Paired seed-by-seed comparison between two eval dumps.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent


def to_repo_rel(path: Path | str) -> str:
    """Return repo-relative path with forward slashes."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path).replace("\\", "/")


def is_eval_dump(data: object) -> bool:
    """Accept only dicts with mean_floor, n, and panel dict containing master."""
    if not isinstance(data, dict):
        return False
    if "mean_floor" not in data or "n" not in data or "panel" not in data:
        return False
    panel = data["panel"]
    return isinstance(panel, dict) and "master" in panel


def extract_record(file_path: Path, data: dict) -> dict:
    """Extract standard ledger record fields from an eval dump."""
    mtime = datetime.datetime.fromtimestamp(
        file_path.stat().st_mtime, tz=datetime.timezone.utc
    ).isoformat()
    panel = data.get("panel") or {}
    return {
        "path": to_repo_rel(file_path),
        "mtime": mtime,
        "mean_floor": data.get("mean_floor"),
        "wins": data.get("wins"),
        "n": data.get("n"),
        "se": data.get("se"),
        "mode": data.get("mode"),
        "search_prior": data.get("search_prior"),
        "dets": data.get("dets"),
        "sim_version": data.get("sim_version"),
        "panel_master": panel.get("master"),
        "panel_source": panel.get("source"),
        "macro_sha": data.get("macro_sha"),
        "battle_sha": data.get("battle_sha"),
        "macro_path": data.get("macro_path"),
        "battle_path": data.get("battle_path"),
        "wall_s": data.get("wall_s"),
        "games_per_hour": data.get("games_per_hour"),
        "workers": data.get("workers"),
    }


def compute_identity(rec: dict) -> str:
    """SHA-1 identity key across panel_master, mode, search_prior, dets, macro_sha, battle_sha."""
    raw = (
        f"{rec.get('panel_master')}|{rec.get('mode')}|"
        f"{rec.get('search_prior')}|{rec.get('dets')}|"
        f"{rec.get('macro_sha')}|{rec.get('battle_sha')}"
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def binomial_two_sided(a_only: int, b_only: int) -> float:
    """Exact two-sided McNemar p-value via binomial test on discordant pairs."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1))
    p = 2 * tail / (2 ** n)
    return min(1.0, p)


def cmd_harvest(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path

    ledger: dict[str, dict] = {}
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if args.prune and not (REPO_ROOT / rec.get("path", "")).exists():
                    continue
                ident = compute_identity(rec)
                if ident not in ledger or rec.get("mtime", "") > ledger[ident].get("mtime", ""):
                    ledger[ident] = rec

    initial_keys = set(ledger.keys())
    root_path = Path(args.root)
    if not root_path.is_absolute():
        root_path = REPO_ROOT / root_path

    files_scanned = 0
    files_accepted = 0

    if root_path.exists():
        for p in sorted(root_path.rglob("*.json")):
            files_scanned += 1
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except Exception:
                continue
            if not is_eval_dump(data):
                continue

            files_accepted += 1
            rec = extract_record(p, data)
            ident = compute_identity(rec)
            if ident not in ledger or rec.get("mtime", "") > ledger[ident].get("mtime", ""):
                ledger[ident] = rec

    if args.prune:
        ledger = {k: v for k, v in ledger.items() if (REPO_ROOT / v.get("path", "")).exists()}

    new_identities = len(set(ledger.keys()) - initial_keys)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_records = sorted(
        ledger.values(),
        key=lambda r: (
            r.get("panel_master") is None,
            str(r.get("panel_master")),
            -(r.get("mean_floor") if r.get("mean_floor") is not None else -999.0),
            r.get("path", ""),
        ),
    )
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in sorted_records:
            fh.write(json.dumps(r) + "\n")

    pm_breakdown: dict[object, int] = {}
    for r in ledger.values():
        pm = r.get("panel_master")
        pm_breakdown[pm] = pm_breakdown.get(pm, 0) + 1

    bd_str = ", ".join(f"{pm}: {pm_breakdown[pm]}" for pm in sorted(pm_breakdown.keys(), key=lambda k: (k is None, str(k))))
    new_str = f"{new_identities} new" if new_identities > 0 else "0 new; no new unique identities"
    print(f"Files scanned: {files_scanned} | accepted: {files_accepted} | unique: {len(ledger)} ({new_str})")
    print(f"Breakdown by panel_master: {bd_str}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    in_path = Path(args.file)
    if not in_path.is_absolute():
        in_path = REPO_ROOT / in_path
    if not in_path.exists():
        sys.exit(f"Error: Ledger file not found at {in_path}. Run 'harvest' first.")

    records = []
    with open(in_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass

    if args.panel_master is not None:
        records = [r for r in records if str(r.get("panel_master")) == str(args.panel_master)]
    if args.mode is not None:
        records = [r for r in records if r.get("mode") == args.mode]

    if args.sort == "mtime":
        records.sort(key=lambda r: str(r.get("mtime") or ""), reverse=True)
    else:
        records.sort(
            key=lambda r: float(r.get("mean_floor") if r.get("mean_floor") is not None else -999.0),
            reverse=True,
        )

    records = records[:args.top]
    cols = ("mean_floor", "n", "se", "mode", "prior", "panel_master", "macro_sha", "path")
    print(f"{cols[0]:>10}  {cols[1]:>5}  {cols[2]:>6}  {cols[3]:<6}  {cols[4]:<5}  {cols[5]:<12}  {cols[6]:<16}  {cols[7]}")
    print(f"{'-'*10}  {'-'*5}  {'-'*6}  {'-'*6}  {'-'*5}  {'-'*12}  {'-'*16}  {'-'*35}")
    for r in records:
        mf = f"{r['mean_floor']:.2f}" if r.get("mean_floor") is not None else ""
        n = str(r.get("n", ""))
        se = f"{r['se']:.2f}" if r.get("se") is not None else ""
        mode = str(r.get("mode") or "")
        prior = str(r.get("search_prior"))
        pm = str(r.get("panel_master"))
        msha = str(r.get("macro_sha") or "")
        path = str(r.get("path") or "")
        print(f"{mf:>10}  {n:>5}  {se:>6}  {mode:<6}  {prior:<5}  {pm:<12}  {msha:<16}  {path}")
    return 0


def cmd_pair(args: argparse.Namespace) -> int:
    def load_dump_file(path_str: str) -> dict:
        p = Path(path_str)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists():
            sys.exit(f"Error: Dump file not found: {path_str}")
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)

    data_a, data_b = load_dump_file(args.path_a), load_dump_file(args.path_b)
    panel_a = data_a.get("panel") if isinstance(data_a.get("panel"), dict) else {}
    panel_b = data_b.get("panel") if isinstance(data_b.get("panel"), dict) else {}
    master_a, master_b = panel_a.get("master"), panel_b.get("master")

    if master_a != master_b and not args.force:
        sys.exit(
            f"REFUSAL: Cannot compare dumps with different panel masters "
            f"({master_a} vs {master_b}). Dumps with different panel masters "
            f"differ by ~0.68 floors and are not comparable. Pass --force to override."
        )
    if master_a != master_b and args.force:
        print(f"[WARN] --force: comparing across different panel masters ({master_a} vs {master_b}); biased by ~0.68 floors.")

    sim_a, sim_b = data_a.get("sim_version", ""), data_b.get("sim_version", "")
    rules_line = f"rules: {sim_a or '?'} (a) vs {sim_b or '?'} (b)"
    if sim_a != sim_b:
        rules_line += "  [WARN] different rule sets: a floor is a property of weights AND rules"
    print(rules_line)

    rows_a = {str(r["seed"]): r for r in data_a.get("rows", []) if "seed" in r}
    rows_b = {str(r["seed"]): r for r in data_b.get("rows", []) if "seed" in r}
    common = sorted(set(rows_a.keys()) & set(rows_b.keys()))
    if not common:
        sys.exit(f"Error: No common seeds between {args.path_a} and {args.path_b}")

    print(f"seeds: {len(common)} common (a has {len(rows_a)}, b has {len(rows_b)})")
    fa = [rows_a[s] for s in common]
    fb = [rows_b[s] for s in common]

    diffs = [float(x.get("floor", 0)) - float(y.get("floor", 0)) for x, y in zip(fa, fb)]
    mean_a = statistics.mean([float(r.get("floor", 0)) for r in fa])
    mean_b = statistics.mean([float(r.get("floor", 0)) for r in fb])
    mean_diff = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    se = sd / math.sqrt(len(diffs)) if diffs else float("nan")
    t = mean_diff / se if se else float("nan")
    ci95 = (mean_diff - 1.96 * se, mean_diff + 1.96 * se)

    a_better = sum(1 for d in diffs if d > 0)
    b_better = sum(1 for d in diffs if d < 0)
    tied = sum(1 for d in diffs if d == 0)

    win_a_only = win_b_only = win_both = win_neither = 0
    for x, y in zip(fa, fb):
        wa = bool(x.get("heart_win") or x.get("win"))
        wb = bool(y.get("heart_win") or y.get("win"))
        if wa and wb:
            win_both += 1
        elif wa and not wb:
            win_a_only += 1
        elif wb and not wa:
            win_b_only += 1
        else:
            win_neither += 1

    p_val = binomial_two_sided(win_a_only, win_b_only)
    print(
        f"mean floor: {args.path_a} {mean_a:.2f} | {args.path_b} {mean_b:.2f} "
        f"| paired diff {mean_diff:+.2f} +- {se:.2f} (t={t:.2f}) "
        f"| 95% CI [{ci95[0]:+.2f}, {ci95[1]:+.2f}]"
    )
    print(f"per-seed floors: a better {a_better}, b better {b_better}, tied {tied}")
    print(f"per-seed wins: a-only {win_a_only}, b-only {win_b_only}, both {win_both} (neither {win_neither})")
    print(f"mcnemar win: a-only {win_a_only} | b-only {win_b_only} | p={p_val:.4f}")

    verdict = "a is better" if ci95[0] > 0 else "b is better" if ci95[1] < 0 else "inside the noise"
    print(f"verdict: {verdict} (the CI on the paired difference {'excludes' if verdict != 'inside the noise' else 'includes'} zero)")

    m_a, m_b = data_a.get("macro_sha"), data_b.get("macro_sha")
    b_a, b_b = data_a.get("battle_sha"), data_b.get("battle_sha")
    if m_a and m_b and m_a != m_b:
        print(f"[WARN] provenance: macro weights differ: {m_a} vs {m_b}")
    if b_a and b_b and b_a != b_b:
        print(f"[WARN] provenance: battle weights differ: {b_a} vs {b_b}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Experiment ledger and paired comparison tool for SLAY eval dumps.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # harvest
    ap_harvest = subparsers.add_parser("harvest", help="Harvest eval dumps into jsonl ledger.")
    ap_harvest.add_argument("--root", default="scratch", help="Directory to scan (default: scratch)")
    ap_harvest.add_argument("--out", default="data/exp_ledger.jsonl", help="Output path (default: data/exp_ledger.jsonl)")
    ap_harvest.add_argument("--prune", action="store_true", help="Drop records whose source file no longer exists")

    # list
    ap_list = subparsers.add_parser("list", help="List harvested runs.")
    ap_list.add_argument("--file", default="data/exp_ledger.jsonl", help="Ledger file (default: data/exp_ledger.jsonl)")
    ap_list.add_argument("--panel-master", help="Filter by panel master integer or string")
    ap_list.add_argument("--mode", choices=["search", "pure"], help="Filter by mode")
    ap_list.add_argument("--top", type=int, default=20, help="Number of rows to show (default: 20)")
    ap_list.add_argument("--sort", choices=["mean", "mtime"], default="mean", help="Sort order (default: mean desc)")

    # pair
    ap_pair = subparsers.add_parser("pair", help="Paired comparison between two dumps.")
    ap_pair.add_argument("path_a", help="Path to first dump")
    ap_pair.add_argument("path_b", help="Path to second dump")
    ap_pair.add_argument("--force", action="store_true", help="Force comparison across different panel masters")

    args = parser.parse_args(argv)
    if args.command == "harvest":
        return cmd_harvest(args)
    elif args.command == "list":
        return cmd_list(args)
    elif args.command == "pair":
        return cmd_pair(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
