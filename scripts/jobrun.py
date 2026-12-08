#!/usr/bin/env python
"""jobrun.py -- the smallest job runner that would have saved this repo two nights.

Why it exists
-------------
2026-11-01: scratch/vol4 died at 4096/5000 games because "detached" started via
Start-Process was still inside the DSH job object, and nothing noticed for 25 min.
Everything else in the training stack (idempotent chains, per-block checkpoints,
eval dumps) was already fine; what was missing was a supervisor that knows a job
is running, keeps a heartbeat, and can say "this one is dead".

What it does
------------
* launch    -- start a command detached from the DSH process tree (via WMI), under
               a supervisor that owns a per-class lock, heartbeats every 10 s and
               records exit code / finish time.
* class     -- "train" (the default) guarantees AT MOST ONE training job; a second
               launch of the same class queues until the first one releases.
* status    -- one table: state, pid, age, heartbeat age, exit code.
* health    -- chain-log staleness: "job says running but its log has not moved for
               20 minutes" is the exact failure mode that cost us a block.
* kill/wait/logs

State lives in scratch/jobrun/ (gitignored), one JSON record per job.
Deliberately ~330 lines of stdlib and nothing else.

Usage
-----
  python scripts/jobrun.py launch --name vol6 --bash scratch/chain_vol6.sh
  python scripts/jobrun.py status
  python scripts/jobrun.py health
  python scripts/jobrun.py logs --name vol6 --tail 5
  python scripts/jobrun.py wait --name vol6 --timeout 60
  python scripts/jobrun.py kill --name vol6
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "scratch" / "jobrun"
JOBS = STATE / "jobs"
LOCKS = STATE / "locks"
BEAT_S = 10.0
STALE_S = 120.0
LOG_STALL_S = 20 * 60

BASH = r"C:\Program Files\Git\bin\bash.exe"
if not Path(BASH).exists():
    BASH = r"C:\Program Files\Git\usr\bin\bash.exe"


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_dirs() -> None:
    for d in (JOBS, LOCKS):
        d.mkdir(parents=True, exist_ok=True)


def record_path(name: str) -> Path:
    return JOBS / (name + ".json")


def load(name: str) -> dict:
    p = record_path(name)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save(rec: dict) -> None:
    ensure_dirs()
    p = record_path(rec["name"])
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "PID eq %s" % pid, "/NH"],
            capture_output=True, text=True, errors="replace", timeout=20,
        ).stdout
    except Exception:
        return False
    return str(pid) in out


def last_line(p: Path) -> str:
    try:
        with open(p, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 4096))
            tail = f.read().decode("utf-8", "replace").splitlines()
        return next((ln.strip() for ln in reversed(tail) if ln.strip()), "")
    except Exception:
        return ""


def foreign_trainers() -> list:
    """Live python processes running the trainer that jobrun did not launch.
    The 2026-11-01 chains predate this tool; without this guard a launch could
    put a second trainer on the box and both would crawl."""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and "
             "$_.CommandLine -match 'train_coevolution|eval_sim_search' -and "
             "$_.CommandLine -notmatch 'multiprocessing' } | Select-Object ProcessId,CommandLine "
             "| ConvertTo-Json -Depth 2"],
            capture_output=True, text=True, errors="replace", timeout=90,
        ).stdout.strip()
    except Exception:
        return []
    if not out:
        return []
    try:
        data = json.loads(out)
    except Exception:
        return []
    if isinstance(data, dict):
        data = [data]
    # A venv python.exe re-execs its base interpreter with the same argv, so the
    # same trainer shows up twice; collapse on the argv tail.
    seen, out = set(), []
    for d in data:
        cl = d.get("CommandLine") or ""
        tail = cl.split("train_coevolution")[-1][:80] if "train_coevolution" in cl else cl[-80:]
        key = tail or str(d.get("ProcessId"))
        if key in seen:
            continue
        seen.add(key)
        out.append((d.get("ProcessId"), cl[:120]))
    return out


def age_s(ts):
    return None if not ts else time.time() - ts


def fmt_age(s) -> str:
    if s is None:
        return "-"
    s = int(s)
    if s < 90:
        return "%ds" % s
    if s < 5400:
        return "%dm" % (s // 60)
    return "%dh%02dm" % (s // 3600, (s % 3600) // 60)


class ClassLock:
    """Per-class mutex. Released by the supervisor; a dead supervisor's lock is
    stolen after STALE_S of silence, so a hard kill cannot wedge the queue."""

    def __init__(self, klass: str):
        ensure_dirs()
        self.path = LOCKS / (klass + ".lock")

    def try_acquire(self, owner: str) -> bool:
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            self._steal_if_dead()
            if not self.path.exists():      # stolen from a dead holder: retry once
                try:
                    return self.try_acquire(owner)
                except Exception:
                    return False
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps({"owner": owner, "pid": os.getpid(), "at": now_iso()}))
        return True

    def _steal_if_dead(self) -> None:
        try:
            info = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            info = {}
        pid = info.get("pid")
        mtime = self.path.stat().st_mtime if self.path.exists() else 0
        if not pid_alive(pid) and time.time() - mtime > STALE_S:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass

    def touch(self) -> None:
        try:
            os.utime(self.path, None)
        except OSError:
            pass

    def release(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


def normalize(cmd):
    """A bare .sh path becomes a Git-bash invocation, so launch --name x --bash a.sh works."""
    if len(cmd) == 1 and cmd[0].endswith(".sh"):
        p = Path(cmd[0])
        if not p.is_absolute():
            p = ROOT / p
        return [BASH, str(p)]
    return cmd


def launch_detached(argv) -> int:
    """Start 'python jobrun.py _supervise ... argv' through the WMI provider host."""
    python = sys.executable
    inner = " ".join([python, str(Path(__file__).resolve())] + list(argv))
    # PowerShell single-quoted literal: only ' needs doubling. Keeping argv in a JSON
    # spec file (below) means the command line here is short and quote-free in practice.
    inner_ps = inner.replace("'", "''")
    ps = (
        "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{\n"
        "    CommandLine      = '%s'\n"
        "    CurrentDirectory = '%s'\n"
        "}\n"
        'Write-Output ("wmi pid=" + $r.ProcessId + " rc=" + $r.ReturnValue)\n'
    ) % (inner_ps, str(ROOT).replace("'", "''"))
    ensure_dirs()
    ps_path = STATE / "launch.ps1"
    ps_path.write_text(ps, encoding="utf-8")
    out = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_path)],
        capture_output=True, text=True, errors="replace", timeout=120,
    )
    print((out.stdout + out.stderr).strip())
    return 0 if "rc=0" in out.stdout else 1


def supervise(name: str, klass: str, cmd) -> int:
    ensure_dirs()
    cmd = normalize(cmd)
    rec = load(name) or {"name": name, "class": klass, "cmd": cmd,
                         "created": now_iso(), "created_ts": time.time()}
    rec.update({"state": "queued", "supervisor_pid": os.getpid()})
    save(rec)

    lock = ClassLock(klass)
    waited = 0.0
    while not lock.try_acquire(name):
        rec.update({"state": "queued", "heartbeat": time.time(), "waited_s": round(waited)})
        save(rec)
        time.sleep(5.0)
        waited += 5.0
        if waited > 24 * 3600:
            rec.update({"state": "failed", "rc": None, "error": "lock wait timeout"})
            save(rec)
            return 3

    rec.update({"state": "running", "started": now_iso(), "started_ts": time.time(),
                "heartbeat": time.time(), "waited_s": round(waited)})
    save(rec)

    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(BEAT_S):
            rec["heartbeat"] = time.time()
            save(rec)
            lock.touch()

    threading.Thread(target=beat, daemon=True).start()

    log_path = STATE / (name + ".log")
    rc = None
    try:
        with open(log_path, "ab") as log:
            proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            rec.update({"child_pid": proc.pid})
            save(rec)
            rc = proc.wait()
    except Exception as exc:  # supervisor must never die silently
        rec["error"] = "%s: %s" % (type(exc).__name__, exc)
        rc = -1
    finally:
        stop.set()
        lock.release()
        rec.update({"state": "finished" if rc == 0 else "failed", "rc": rc,
                    "finished": now_iso(), "finished_ts": time.time()})
        save(rec)
    return rc


def cmd_launch(args) -> int:
    ensure_dirs()
    name = args.name
    rec = load(name)
    if rec.get("state") in ("running", "queued") and pid_alive(rec.get("supervisor_pid")):
        print("[JOBRUN] %s already %s (pid %s); refusing" % (name, rec.get("state"), rec.get("supervisor_pid")))
        return 2
    if args.klass == "train" and not args.force:
        busy = foreign_trainers()
        if busy:
            print("[JOBRUN] refusing: %d trainer/eval process(es) already running outside jobrun"
                  % len(busy))
            for pid, cl in busy[:4]:
                print("   pid %s  %s" % (pid, cl))
            print("   use --force only if you know the box is free")
            return 2
    cmd = [args.bash] if args.bash else list(args.rest)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("[JOBRUN] nothing to run: pass --bash <script.sh> or -- <command...>")
        return 2
    # argv travels through a JSON spec, never through a shell: quoting a python -c
    # one-liner into a PowerShell string literal is how launch paths rot.
    specs = STATE / "specs"
    specs.mkdir(parents=True, exist_ok=True)
    spec = specs / (name + ".json")
    spec.write_text(json.dumps({"name": name, "class": args.klass, "cmd": cmd}, ensure_ascii=False),
                    encoding="utf-8")
    save({"name": name, "class": args.klass, "cmd": cmd, "spec": str(spec), "created": now_iso(),
          "created_ts": time.time(), "state": "launching"})
    return launch_detached(["_supervise", "--spec", str(spec)])


def cmd_status(args) -> int:
    ensure_dirs()
    rows = []
    for p in sorted(JOBS.glob("*.json")):
        rec = load(p.stem)
        if not rec:
            continue
        state = rec.get("state", "?")
        beat = age_s(rec.get("heartbeat"))
        if state in ("running", "queued") and not pid_alive(rec.get("supervisor_pid")) \
                and (beat or 0) > STALE_S:
            state = "DEAD"
        rows.append({"name": rec.get("name", p.stem), "class": rec.get("class", "-"),
                     "state": state, "pid": rec.get("child_pid") or rec.get("supervisor_pid") or "-",
                     "age": fmt_age(age_s(rec.get("started_ts") or rec.get("created_ts"))),
                     "beat": fmt_age(beat) if state in ("running", "queued") else "-",
                     "rc": rec.get("rc", "-")})
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    if not rows:
        print("no jobs recorded")
        return 0
    w = max(len(str(r["name"])) for r in rows) + 1
    print("%-*s %-6s %-9s %-7s %-7s %-6s %s" % (w, "NAME", "CLASS", "STATE", "PID", "AGE", "BEAT", "RC"))
    for r in rows:
        print("%-*s %-6s %-9s %-7s %-7s %-6s %s" % (w, r["name"], r["class"], r["state"],
                                                     r["pid"], r["age"], r["beat"], r["rc"]))
    return 0


def active_stage(directory: Path):
    """The stage the chain's own log says it is in, as (token, kind).

    A chain appends '=== train c2 start ... ===' at each boundary, so this is the
    only in-band signal of which log is still being written.
    """
    chain = directory / "chain.log"
    if not chain.exists():
        return None
    stage = None
    for line in chain.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"\b(train|eval)\s+(\w+)\s+start", line)
        if m:
            stage = (m.group(2), m.group(1))
    return stage


def cmd_health(args) -> int:
    """The failure mode that cost us a block: supervisor believes it is running,
    the log has not moved for 20 minutes, nobody is looking."""
    ensure_dirs()
    bad = 0
    seen = set()
    paths = []
    for pat in ("*/chain.log", "*/c*.log", "*/eval_*.log"):
        for p in sorted((ROOT / "scratch").glob(pat)):
            key = str(p.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            paths.append(p)
    active = {d: active_stage(d) for d in {p.parent for p in paths}}
    for p in sorted(paths, key=lambda q: q.stat().st_mtime, reverse=True):
        stall = age_s(p.stat().st_mtime)
        stage = active.get(p.parent)
        if stage and p.name != "chain.log":
            token, kind = stage
            mine = (p.stem == token) or (kind == "eval" and p.stem == "eval_" + token)
            if not mine:
                # c1.log keeps its last line forever once the chain moved to c2;
                # calling that STALLED teaches people to ignore the warning.
                print("%-8s %7s  %s" % ("retired", fmt_age(stall), p.relative_to(ROOT).as_posix()))
                continue
        if stall <= LOG_STALL_S:
            flag = "ok"
        elif p.name == "chain.log" and stage:
            stage_log = p.parent / (("eval_%s.log" if stage[1] == "eval" else "%s.log") % stage[0])
            flag = "ok" if stage_log.exists() and age_s(stage_log.stat().st_mtime) <= LOG_STALL_S else "STALLED"
            if flag == "STALLED":
                bad += 1
        elif last_line(p).lower().startswith(("waiting", "[vol", "sleep")):
            flag = "waiting"          # a queue loop, not a hang
        else:
            flag = "STALLED"
            bad += 1
        print("%-8s %7s  %s" % (flag, fmt_age(stall), p.relative_to(ROOT).as_posix()))
    print("\n%d stalled log(s); threshold %d min" % (bad, LOG_STALL_S // 60))
    return 0


def cmd_wait(args) -> int:
    t0 = time.time()
    while True:
        rec = load(args.name)
        if not rec:
            print("[JOBRUN] no such job: %s" % args.name)
            return 2
        if rec.get("state") in ("finished", "failed", "killed"):
            print("[JOBRUN] %s %s rc=%s finished=%s" % (args.name, rec.get("state"),
                                                        rec.get("rc"), rec.get("finished")))
            return 0 if rec.get("rc") == 0 else 1
        if args.timeout and time.time() - t0 > args.timeout:
            print("[JOBRUN] %s still %s after %ds" % (args.name, rec.get("state"), args.timeout))
            return 4
        time.sleep(5)


def cmd_kill(args) -> int:
    rec = load(args.name)
    if not rec:
        print("[JOBRUN] no such job: %s" % args.name)
        return 2
    for key in ("child_pid", "supervisor_pid"):
        pid = rec.get(key)
        if pid and pid_alive(pid):
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                           capture_output=True, text=True, errors="replace")
    lock = ClassLock(rec.get("class", "train"))
    try:
        owner = json.loads(lock.path.read_text(encoding="utf-8")).get("owner")
    except Exception:
        owner = None
    if owner == args.name:            # never free a lock another job is holding
        lock.release()
    rec.update({"state": "killed", "finished": now_iso(), "finished_ts": time.time()})
    save(rec)
    print("[JOBRUN] killed %s" % args.name)
    return 0


def cmd_logs(args) -> int:
    p = STATE / (args.name + ".log")
    if not p.exists():
        print("[JOBRUN] no log for %s" % args.name)
        return 2
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    print("\n".join(lines[-args.tail:]))
    return 0


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(prog="jobrun", description="minimal local job runner")
    sub = ap.add_subparsers(dest="sub", required=True)

    p = sub.add_parser("launch")
    p.add_argument("--name", required=True)
    p.add_argument("--class", dest="klass", default="train")
    p.add_argument("--bash")
    p.add_argument("--force", action="store_true")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_launch)

    p = sub.add_parser("_supervise")
    p.add_argument("--spec", required=True)
    p.add_argument("rest", nargs=argparse.REMAINDER)

    p = sub.add_parser("status")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("health")
    p.set_defaults(func=cmd_health)

    p = sub.add_parser("wait")
    p.add_argument("--name", required=True)
    p.add_argument("--timeout", type=int, default=0)
    p.set_defaults(func=cmd_wait)

    p = sub.add_parser("kill")
    p.add_argument("--name", required=True)
    p.set_defaults(func=cmd_kill)

    p = sub.add_parser("logs")
    p.add_argument("--name", required=True)
    p.add_argument("--tail", type=int, default=20)
    p.set_defaults(func=cmd_logs)

    args = ap.parse_args(argv)
    if args.sub == "_supervise":
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        return supervise(spec["name"], spec.get("class", "train"), spec["cmd"])
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
