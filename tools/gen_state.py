#!/usr/bin/env python3
"""Generate live system state document.

Produces docs/STATE_AUTO.md or outputs JSON with live values:
1. Git (branch, HEAD sha + subject, dirty count, last 5 commits)
2. Running processes (Win32_Process filtered for training/eval)
3. Checkpoints (scratch/* directories with latest_macro.pt or latest_battle.pt)
4. Latest eval dumps (10 most recent *.json with mean_floor & panel)
5. Chains (scratch/*/chain.log last 3 non-empty lines)
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slay_next.engine_version import SIM_VERSION  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def _fmt_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    if n < 1024 * 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    return f"{n / (1024 * 1024 * 1024):.2f} GB"

def _parse_ps_date(cd: str | None) -> datetime.datetime | None:
    if not cd:
        return None
    m = re.search(r"/Date\((\d+)(?:[+-]\d+)?\)/", str(cd))
    if m:
        try:
            return datetime.datetime.fromtimestamp(int(m.group(1)) / 1000.0)
        except Exception:
            return None
    try:
        return datetime.datetime.fromisoformat(str(cd))
    except Exception:
        return None

def collect_git_state() -> dict:
    res = {"branch": "unknown", "head_sha": "unknown", "head_subject": "", "dirty_count": 0, "recent_commits": [], "error": None}

    def _git(args: list[str]) -> str:
        r = subprocess.run(["git"] + args, cwd=REPO_ROOT, capture_output=True, timeout=10)
        for enc in ("utf-8", "gbk", "cp936"):
            try:
                return r.stdout.decode(enc)
            except Exception:
                pass
        return r.stdout.decode("utf-8", errors="replace")

    try:
        b = _git(["rev-parse", "--abbrev-ref", "HEAD"]).strip()
        if b:
            res["branch"] = b
        head = _git(["log", "-1", "--format=%h\t%s"]).strip()
        if head:
            parts = head.split("\t", 1)
            res["head_sha"] = parts[0]
            res["head_subject"] = parts[1] if len(parts) > 1 else ""
        dirty = [l for l in _git(["status", "--porcelain"]).splitlines() if l.strip()]
        res["dirty_count"] = len(dirty)
        log5 = _git(["log", "-5", "--format=%h\t%s"]).strip()
        res["recent_commits"] = [{"sha": p[0], "subject": p[1] if len(p) > 1 else ""} for l in log5.splitlines() if l.strip() for p in [l.split("\t", 1)]]
    except Exception as e:
        res["error"] = str(e)
    return res

def collect_running_processes() -> tuple[list[dict], str | None]:
    targets = ("train_unified", "eval_is_tree", "gpu_infer_server", "real_gate", "eval_component_benches", "train_coevolution")
    exclude = ("gen_state.py", "agy", "DeepSeek Harness")
    ps = 'Get-CimInstance Win32_Process | Select-Object ProcessId,CreationDate,CommandLine | ConvertTo-Json -Depth 3'
    try:
        p = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=60)
        raw = ""
        for enc in ("gbk", "cp936", "utf-8"):
            try:
                raw = p.stdout.decode(enc)
                break
            except Exception:
                pass
        if not raw:
            raw = p.stdout.decode("utf-8", errors="replace")
        data = json.loads(raw)
        procs = [data] if isinstance(data, dict) else (data if isinstance(data, list) else [])
        now = datetime.datetime.now()
        cur_pid = os.getpid()
        matched = []
        seen: set[str] = set()
        for proc in procs:
            pid = proc.get("ProcessId")
            cmd = proc.get("CommandLine") or ""
            if not cmd or pid == cur_pid or any(ex in cmd for ex in exclude) or not any(t in cmd for t in targets):
                continue
            s_dt = _parse_ps_date(proc.get("CreationDate"))
            if s_dt:
                s_str = s_dt.strftime("%Y-%m-%d %H:%M:%S")
                el = max(0, int((now - s_dt).total_seconds()))
                h, rem = divmod(el, 3600)
                m, s = divmod(rem, 60)
                el_str = f"{h}:{m:02d}:{s:02d}"
            else:
                s_str, el_str = "unknown", "unknown"
            short = cmd[:197] + "..." if len(cmd) > 200 else cmd
            # A wrapper shell and the shell it re-execs (or a venv python and its
            # base interpreter) are ONE job: collapse on argv-after-the-exe, else a
            # single training looks like two processes running at once.
            m = re.match(r'^\s*(".*?"|\S+)\s+(.*)$', cmd)
            key = ((m.group(2) if m else cmd).strip())[:120]
            if key in seen:
                continue
            seen.add(key)
            matched.append({"pid": pid, "start_time": s_str, "elapsed": el_str, "command": short})
        return matched, None
    except Exception as e:
        return [], str(e)

def collect_checkpoints() -> list[dict]:
    roots = [d for d in (REPO_ROOT / "checkpoints", REPO_ROOT / "scratch") if d.is_dir()]
    if not roots:
        return []
    dirs: set[Path] = set()
    for base in roots:
        for name in ("latest_unified.pt", "best_pure_unified.pt", "latest_macro.pt", "latest_battle.pt"):
            for p in base.rglob(name):
                dirs.add(p.parent)
    res = []
    for d in dirs:
        pts = list(d.glob("*.pt"))
        if not pts:
            continue
        total = sum(f.stat().st_size for f in pts)
        targets = [
            p
            for p in (d / "latest_unified.pt", d / "best_pure_unified.pt", d / "latest_macro.pt", d / "latest_battle.pt")
            if p.exists()
        ]
        mtime = max(f.stat().st_mtime for f in (targets or pts))
        res.append({
            "dir": d.relative_to(REPO_ROOT).as_posix(),
            "mtime": datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "mtime_raw": mtime,
            "size": total,
            "size_human": _fmt_size(total),
            "pt_count": len(pts),
        })
    res.sort(key=lambda x: x["mtime_raw"], reverse=True)
    return res[:25]


def collect_eval_dumps() -> list[dict]:
    roots = [d for d in (REPO_ROOT / "logs", REPO_ROOT / "scratch") if d.is_dir()]
    if not roots:
        return []
    dumps = []
    for base in roots:
        for p in base.rglob("*.json"):
            try:
                if p.stat().st_size > 20 * 1024 * 1024:
                    continue
                with open(p, "r", encoding="utf-8", errors="replace") as f:
                    d = json.load(f)
                if not isinstance(d, dict):
                    continue
                mf = d.get("mean_floor")
                if mf is None and isinstance(d.get("is_tree"), dict):
                    mf = d["is_tree"].get("avg_floor")
                if mf is None:
                    continue
                st = p.stat()
                panel = d.get("panel")
                pm = panel.get("master") if isinstance(panel, dict) else panel
                dumps.append({
                    "mtime": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "mtime_raw": st.st_mtime,
                    "mean_floor": mf,
                    "n": d.get("n") or d.get("seeds"),
                    "se": d.get("se"),
                    "mode": d.get("mode") or ("is_tree" if "is_tree" in d else None),
                    "search_prior": d.get("search_prior"),
                    "panel_master": pm or d.get("ascension"),
                    "macro_sha": d.get("macro_sha") or d.get("sim_version"),
                    "path": p.relative_to(REPO_ROOT).as_posix(),
                })
            except Exception:
                continue
    dumps.sort(key=lambda x: x["mtime_raw"], reverse=True)
    return dumps[:10]

def collect_chains() -> list[dict]:
    scratch = REPO_ROOT / "scratch"
    if not scratch.is_dir():
        return []
    chains = []
    for p in sorted(scratch.glob("*/chain.log")):
        try:
            st = p.stat()
            mtime = datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                lines = [l.rstrip("\r\n") for l in f if l.strip()]
            chains.append({"path": p.relative_to(REPO_ROOT).as_posix(), "mtime": mtime, "last_lines": lines[-3:] if len(lines) >= 3 else lines})
        except Exception:
            continue
    return chains

def generate_markdown(state: dict) -> str:
    now_iso, host = state["generated_at"], state["machine"]
    lines = [
        f"<!-- GENERATED by tools/gen_state.py at {now_iso}; do not edit by hand -->",
        "",
        f"Active `SIM_VERSION`: `{SIM_VERSION}`",
        "",
        "## Git",
    ]
    git = state["git"]
    if git.get("error"):
        lines.append(f"_failed to inspect git repository: {git['error']}_")
    else:
        lines.append(f"- **Branch**: `{git['branch']}`")
        lines.append(f"- **HEAD**: `{git['head_sha']}` {git['head_subject']}")
        lines.append(f"- **Dirty files**: {git['dirty_count']}")
        lines.append("")
        lines.append("Recent commits:")
        for c in git.get("recent_commits", []):
            lines.append(f"- `{c['sha']}` {c['subject']}")

    lines.extend(["", "## Running processes"])
    if state.get("process_error"):
        lines.append(f"_failed to query processes: {state['process_error']}_")
    elif not state.get("running_processes"):
        lines.append("_no training or eval process is running_")
    else:
        for p in state["running_processes"]:
            lines.append(f"- pid {p['pid']} | start: {p['start_time']} | elapsed: {p['elapsed']} | `{p['command']}`")

    lines.extend(["", "## Checkpoints"])
    ckpts = state.get("checkpoints", [])
    if not ckpts:
        lines.append("_no checkpoints found under scratch/_")
    else:
        lines.append("| dir | mtime | size | pt_count |")
        lines.append("| --- | --- | --- | --- |")
        for c in ckpts:
            lines.append(f"| {c['dir']} | {c['mtime']} | {c['size_human']} | {c['pt_count']} |")

    lines.extend(["", "## Latest eval dumps"])
    dumps = state.get("latest_eval_dumps", [])
    if not dumps:
        lines.append("_no eval dumps found under scratch/_")
    else:
        lines.append("| mtime | mean_floor | n | se | mode | search_prior | panel.master | macro_sha | path |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for d in dumps:
            mf = f"{d['mean_floor']:.2f}" if isinstance(d.get("mean_floor"), (int, float)) else str(d.get("mean_floor"))
            se = f"{d['se']:.4f}" if isinstance(d.get("se"), (int, float)) else str(d.get("se"))
            lines.append(f"| {d['mtime']} | {mf} | {d['n']} | {se} | {d['mode']} | {d['search_prior']} | {d['panel_master']} | {d['macro_sha']} | {d['path']} |")

    lines.extend(["", "## Chains"])
    chains = state.get("chains", [])
    if not chains:
        lines.append("_no chain logs found under scratch/*/chain.log_")
    else:
        for ch in chains:
            lines.append(f"### {ch['path']}")
            lines.append(f"- **mtime**: {ch['mtime']}")
            lines.append("```text")
            for l in ch["last_lines"]:
                lines.append(l)
            lines.append("```")
            lines.append("")

    lines.append(f"Generated at {now_iso}. Machine: {host}.")
    return "\n".join(lines) + "\n"

def main() -> int:
    parser = argparse.ArgumentParser(description="Generate live system state document.")
    parser.add_argument("--out", default="docs/STATE_AUTO.md", help="Output markdown path (default: docs/STATE_AUTO.md)")
    parser.add_argument("--json", action="store_true", help="Print state as JSON to stdout instead of writing markdown")
    args = parser.parse_args()

    now_iso = datetime.datetime.now().astimezone().replace(microsecond=0).isoformat()
    git_state = collect_git_state()
    procs, proc_err = collect_running_processes()
    checkpoints = collect_checkpoints()
    eval_dumps = collect_eval_dumps()
    chains = collect_chains()

    for c in checkpoints:
        c.pop("mtime_raw", None)
    for d in eval_dumps:
        d.pop("mtime_raw", None)

    state = {
        "generated_at": now_iso,
        "machine": socket.gethostname(),
        "git": git_state,
        "running_processes": procs,
        "process_error": proc_err,
        "checkpoints": checkpoints,
        "latest_eval_dumps": eval_dumps,
        "chains": chains,
    }

    if args.json:
        sys.stdout.write(json.dumps(state, indent=2, ensure_ascii=False) + "\n")
        return 0

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(generate_markdown(state), encoding="utf-8")
    return 0

if __name__ == "__main__":
    sys.exit(main())
