#!/usr/bin/env python3
"""Kill ORPHANED rollout workers left behind by killed training runs.

Why this exists: every trainer spawns `--workers N` `multiprocessing` children
(`spawn_main`).  Killing a trainer with `Stop-Process -Id <trainer>` (or a crash)
leaves those children alive, and they keep burning CPU forever.  Measured
2026-10-19: after several killed arms there were 36 orphan workers from three dead
parents, which cut training throughput from ~4000 to ~1800 games/h -- a silent
2.2x slowdown that looks exactly like "the model got slower", and it also breaks
`python tools/sync_pyd.py` ("Not all copies match") because dead-but-alive workers
hold `sts_rust_engine.pyd` open.

An orphan is a `spawn_main` process whose `parent_pid` (and real Windows parent) is
no longer running.  Live trainers and their children are never touched.

Usage
  .venv\\Scripts\\python.exe tools/kill_orphan_workers.py           # report only
  .venv\\Scripts\\python.exe tools/kill_orphan_workers.py --kill
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _ps(cmd: str) -> str:
    """Run one PowerShell statement via a temp .ps1.

    Passing complex quoted statements through `powershell -Command` from Python
    mangles the quotes (the WMI filter needs embedded double quotes), so the script
    is written to a temp file and executed with -File.
    """
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".ps1")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(cmd)
        return subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        ).stdout
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def list_python_processes() -> list[dict]:
    out = _ps(
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        "Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress\n"
    ).strip()
    if not out:
        return []
    import json
    try:
        data = json.loads(out)
    except Exception:
        return []
    if isinstance(data, dict):
        data = [data]
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description="Kill orphaned rollout workers")
    ap.add_argument("--kill", action="store_true", help="actually terminate them")
    ap.add_argument("--include-foreign", action="store_true",
                    help="also consider non-repo python installs (e.g. AzurLaneAutoScript)")
    args = ap.parse_args()

    procs = list_python_processes()
    by_pid = {p["ProcessId"]: p for p in procs}
    orphans = []
    for p in procs:
        cmd = p.get("CommandLine") or ""
        if "spawn_main" not in cmd:
            continue
        if not args.include_foreign and "anaconda" not in cmd and ".venv" not in cmd:
            continue
        ppid = p.get("ParentProcessId")
        if ppid not in by_pid:
            orphans.append(p)

    live_trainers = [p for p in procs if "train_coevolution" in (p.get("CommandLine") or "")]
    print(f"[SCAN] python processes: {len(procs)} | live trainers: {len(live_trainers)} | "
          f"orphaned spawn_main workers: {len(orphans)}")
    for p in orphans:
        print(f"  orphan pid={p['ProcessId']} (parent {p.get('ParentProcessId')} is gone)")
    if not orphans:
        print("[SCAN] nothing to do")
        return
    if not args.kill:
        print("[SCAN] re-run with --kill to terminate them")
        return
    killed = 0
    for p in orphans:
        try:
            os.kill(int(p["ProcessId"]), 9)
            killed += 1
        except Exception as exc:
            print(f"  [WARN] pid {p['ProcessId']}: {exc}")
    print(f"[DONE] killed {killed}/{len(orphans)} orphaned workers")


if __name__ == "__main__":
    main()
