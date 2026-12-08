#!/usr/bin/env python3
"""Double-buffered actor-learner pipeline: measured A/B throughput benchmark.

Runs the REAL training path (`slay_next/training/train_coevolution.py`) headlessly
as a subprocess, once per arm, and reports games/hour, games/sec, wall-clock,
mean process-tree CPU% and mean GPU utilisation for each arm plus a side-by-side
comparison.

Why a subprocess and not an in-process harness: the thing being measured is the
scheduling of the real loop (16 spawn worker processes + one GPU learner).  Any
in-process re-implementation would measure something else.

Usage
-----
    python tools/bench_double_buffer.py --games 400 --batch 32 --workers 16 --double-buffer 0
    python tools/bench_double_buffer.py --games 400 --batch 32 --workers 16 --double-buffer 1

Both arms are measured by a single invocation if you pass `--double-buffer both`.

Measurement notes
-----------------
* `Games/hour` (the headline) = games / (last `[STEP n/N]` timestamp - first
  `[STEP n/N]` timestamp), i.e. the steady-state training window.  That excludes
  interpreter start-up, checkpoint loading, worker spawn and the final ONNX
  export.  `Games/hour (full)` charges those too, so neither number can hide the
  other.
* CPU% is measured from the OS process times (kernel+user) of the whole training
  process TREE, sampled continuously: `((cpu_seconds delta) / (wall delta *
  n_cores)) * 100`.  It needs no third-party package (psutil is NOT installed in
  this project's venv).
* GPU utilisation is sampled from `nvidia-smi` when it is on PATH (GPU index 0 =
  the CUDA device torch uses); the GPU idle fraction is `100 - mean(utilisation)`.
  If nvidia-smi is missing the script says so instead of guessing.
* The real `checkpoints/coevolution` directory is NEVER touched: each arm runs
  with its own `--ckpt-dir` under a fresh temp directory plus `--no-export`.
* `--mcts-sims 50` matches the operator's real config (the staged combat budget
  inside `play_coevolve_game` scales with it: 30/50/70 hallway, 50/120/180
  elite+boss).
"""
from __future__ import annotations

import argparse
import ctypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "slay_next" / "training" / "train_coevolution.py"
PY = ROOT / ".venv" / "Scripts" / "python.exe"

STEP_RE = re.compile(r"^\[STEP (\d+)/(\d+)\]")


# ---------------------------------------------------------------------------
# OS-level process-tree CPU accounting (no psutil needed)
# ---------------------------------------------------------------------------
def _proc_cpu_seconds(pid: int) -> float:
    """Kernel+user CPU seconds consumed by one process (Windows)."""
    import ctypes.wintypes as wt  # noqa: F401  (imported for clarity only)

    PROCESS_QUERY_INFORMATION = 0x0400
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION, False, pid)
    if not handle:
        return 0.0
    try:
        creation = wt.FILETIME()
        exit_t = wt.FILETIME()
        k = wt.FILETIME()
        u = wt.FILETIME()
        ok = kernel32.GetProcessTimes(
            handle,
            ctypes.byref(creation), ctypes.byref(exit_t),
            ctypes.byref(k), ctypes.byref(u),
        )
        if not ok:
            return 0.0

        def _ft(t: wt.FILETIME) -> int:
            return (t.dwHighDateTime << 32) | t.dwLowDateTime

        # FILETIME is in 100ns units
        return (_ft(k) + _ft(u)) / 1e7
    finally:
        kernel32.CloseHandle(handle)


def _descendant_pids(root_pid: int) -> list[int]:
    """All pids of `root_pid` and its children (best effort, Windows toolhelp)."""
    TH32CS_SNAPPROCESS = 0x00000002

    class PROCESSENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.c_ulong),
            ("cntUsage", ctypes.c_ulong),
            ("th32ProcessID", ctypes.c_ulong),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", ctypes.c_ulong),
            ("cntThreads", ctypes.c_ulong),
            ("th32ParentProcessID", ctypes.c_ulong),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", ctypes.c_ulong),
            ("szExeFile", ctypes.c_char * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == -1:
        return [root_pid]
    entries: list[tuple[int, int]] = []
    try:
        pe = PROCESSENTRY32()
        pe.dwSize = ctypes.sizeof(PROCESSENTRY32)
        ok = kernel32.Process32First(snap, ctypes.byref(pe))
        while ok:
            entries.append((int(pe.th32ProcessID), int(pe.th32ParentProcessID)))
            ok = kernel32.Process32Next(snap, ctypes.byref(pe))
    finally:
        kernel32.CloseHandle(snap)

    by_parent: dict[int, list[int]] = {}
    for pid, ppid in entries:
        by_parent.setdefault(ppid, []).append(pid)
    out, stack = [], [root_pid]
    while stack:
        cur = stack.pop()
        out.append(cur)
        stack.extend(by_parent.get(cur, []))
    return out


class CpuSampler:
    """Samples CPU seconds of a whole process tree."""

    def __init__(self, root_pid: int, n_cores: int):
        self.root_pid = root_pid
        self.n_cores = max(1, n_cores)
        self.samples: list[float] = []   # fraction of one core, 0..1
        self._last = None
        self._last_t = None
        self.cpu_seconds = 0.0

    def start(self):
        self._last = self._tree_cpu()
        self._last_t = time.time()

    def _tree_cpu(self) -> float:
        total = 0.0
        for pid in _descendant_pids(self.root_pid):
            try:
                total += _proc_cpu_seconds(pid)
            except Exception:
                pass
        return total

    def tick(self):
        now = self._tree_cpu()
        t = time.time()
        if self._last is not None and t > self._last_t:
            frac = (now - self._last) / ((t - self._last_t) * self.n_cores)
            self.samples.append(max(0.0, min(1.0, frac)))
        self._last, self._last_t = now, t
        self.cpu_seconds = max(self.cpu_seconds, now)

    def stop(self):
        self.tick()

    @property
    def mean_cpu_pct(self) -> float | None:
        if not self.samples:
            return None
        return 100.0 * sum(self.samples) / len(self.samples)


class GpuSampler:
    """Samples GPU utilisation via nvidia-smi (optional)."""

    def __init__(self):
        self.available = shutil.which("nvidia-smi") is not None
        self.samples: list[float] = []      # fractions 0..1, GPU index 0 (the CUDA device)
        self.n_gpus = 0
        self.names: list[str] = []

    def tick(self):
        if not self.available:
            return
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if out.returncode != 0:
                return
            rows = [r.strip() for r in out.stdout.splitlines() if r.strip()]
            if not rows:
                return
            self.n_gpus = len(rows)
            if not self.names:
                self.names = [r.split(",", 1)[1].strip() if "," in r else r for r in rows]
            # GPU 0 is the device torch uses (torch.cuda.current_device() == 0); on a
            # laptop with a mux this is the discrete GPU.
            first = rows[0]
            self.samples.append(float(first.rsplit(",", 1)[1].strip()) / 100.0)
        except Exception:
            pass

    @property
    def mean_util_pct(self) -> float | None:
        if not self.samples:
            return None
        return 100.0 * sum(self.samples) / len(self.samples)


# ---------------------------------------------------------------------------
# One benchmark arm
# ---------------------------------------------------------------------------
def run_arm(games: int, batch: int, workers: int, double_buffer: bool,
            mcts_sims: int, staleness: int, eval_every: int, extra: list[str],
            wall_cap: float | None) -> dict:
    n_cores = os.cpu_count() or 1
    tmp = Path(tempfile.mkdtemp(prefix=f"bench_db{int(double_buffer)}_"))
    ckpt_dir = tmp / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(PY), str(TRAIN_SCRIPT),
        "--games", str(games),
        "--batch", str(batch),
        "--workers", str(workers),
        "--mcts-sims", str(mcts_sims),
        "--eval-every", str(eval_every),
        "--ckpt-dir", str(ckpt_dir),
        "--no-export",
    ]
    if double_buffer:
        cmd += ["--double-buffer", "--staleness", str(staleness)]
    else:
        cmd += ["--no-double-buffer"]
    cmd += list(extra)

    print(f"[BENCH] $ {' '.join(_printable_cmd(cmd))}", flush=True)
    log_path = tmp / "train.log"
    t_start = time.time()
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)

    cpu = CpuSampler(proc.pid, n_cores)
    cpu.start()
    gpu = GpuSampler()
    if not gpu.available:
        print("[BENCH] nvidia-smi not on PATH -> GPU utilisation will be reported as n/a "
              "(games/hour, the headline metric, is unaffected).", flush=True)

    games_done = 0
    log_lines: list[str] = []
    timed_out = False
    t_first_step = None
    t_last_step = None
    t_last_report = time.time()

    def _note_step(n: int):
        nonlocal games_done, t_first_step, t_last_step
        now_t = time.time()
        games_done = max(games_done, n)
        if t_first_step is None:
            t_first_step = now_t
        t_last_step = now_t

    while True:
        line = proc.stdout.readline()
        if line:
            log_lines.append(line.rstrip("\n"))
            m = STEP_RE.match(line.strip())
            if m:
                _note_step(int(m.group(1)))
            cpu.tick()
            gpu.tick()
            if time.time() - t_last_report >= 30.0:
                t_last_report = time.time()
                print(f"[BENCH]   ... {time.time() - t_start:6.0f}s elapsed, "
                      f"{games_done}/{games} games, cpu%={fmt(cpu.mean_cpu_pct)}", flush=True)
            continue
        if proc.poll() is not None:
            break
        if wall_cap is not None and (time.time() - t_start) > wall_cap:
            timed_out = True
            print(f"[BENCH] wall-clock cap {wall_cap:.0f}s reached -> terminating arm", flush=True)
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
            break
        cpu.tick()
        gpu.tick()
        time.sleep(0.5)

    # drain whatever is left
    try:
        rest = proc.stdout.read() or ""
        for ln in rest.splitlines():
            log_lines.append(ln)
            m = STEP_RE.match(ln.strip())
            if m:
                _note_step(int(m.group(1)))
    except Exception:
        pass
    rc = proc.poll()
    if rc is None:
        proc.wait()
        rc = proc.returncode
    wall = time.time() - t_start
    cpu.stop()
    mean_cpu = cpu.mean_cpu_pct
    mean_gpu = gpu.mean_util_pct
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8", errors="ignore")

    # Steady-state window: first [STEP] line -> last [STEP] line.  Excludes the
    # fixed overheads (interpreter start, checkpoint load, worker spawn, final
    # ONNX export) that would dilute a short run.  `games_per_hour_full` below
    # keeps the whole-subprocess number visible so nothing is hidden.
    train_wall = (t_last_step - t_first_step) if (t_first_step and t_last_step) else wall
    games_per_hour = (games_done / train_wall * 3600.0) if train_wall > 0 else 0.0
    games_per_sec = (games_done / train_wall) if train_wall > 0 else 0.0

    return {
        "label": "double-buffer" if double_buffer else "no-double-buffer",
        "double_buffer": bool(double_buffer),
        "staleness": staleness if double_buffer else 0,
        "games_target": games,
        "games_done": games_done,
        "wall_clock_s": wall,
        "train_wall_s": train_wall,
        "games_per_sec": games_per_sec,
        "games_per_hour": games_per_hour,
        "games_per_hour_full": (games_done / wall * 3600.0) if wall > 0 else 0.0,
        "cpu_seconds": cpu.cpu_seconds,
        "mean_cpu_pct": mean_cpu,
        "mean_gpu_util_pct": mean_gpu,
        "gpu_idle_pct": (100.0 - mean_gpu) if mean_gpu is not None else None,
        "gpu_names": gpu.names,
        "n_gpus": gpu.n_gpus,
        "returncode": rc,
        "timed_out": timed_out,
        "ckpt_dir": str(tmp),
        "log": str(log_path),
    }


def _printable_cmd(cmd: list[str]) -> list[str]:
    """ASCII-safe rendering of the command (the temp path can contain non-ASCII)."""
    out = []
    for i, part in enumerate(cmd):
        if i > 0 and cmd[i - 1] == "--ckpt-dir":
            out.append("<TMPDIR>/ckpt")
        else:
            out.append(part)
    return out


def fmt(v, suffix="", nd=2):
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}{suffix}"


def print_table(rows: list[dict]) -> None:
    keys = [
        ("label", "Arm", "s"),
        ("games_done", "Games", "d"),
        ("wall_clock_s", "Wall (s)", "f1"),
        ("train_wall_s", "Train (s)", "f1"),
        ("games_per_sec", "Games/s", "f4"),
        ("games_per_hour", "Games/hour", "f0"),
        ("mean_cpu_pct", "Mean CPU%", "f1"),
        ("mean_gpu_util_pct", "Mean GPU%", "f1"),
        ("gpu_idle_pct", "GPU idle%", "f1"),
        ("cpu_seconds", "CPU sec", "f0"),
        ("staleness", "Staleness", "d"),
        ("returncode", "rc", "d"),
    ]
    w = max(len(r["label"]) for r in rows + [{"label": "Arm"}]) + 2
    header = "Metric".ljust(22) + "".join(r["label"].ljust(w) for r in rows)
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for key, title, kind in keys:
        cells = []
        for r in rows:
            v = r.get(key)
            if v is None:
                cells.append("n/a".ljust(w))
            elif kind == "s":
                cells.append(str(v).ljust(w))
            elif kind == "d":
                cells.append(str(int(v)).ljust(w))
            elif kind == "f0":
                cells.append(f"{v:.0f}".ljust(w))
            elif kind == "f1":
                cells.append(f"{v:.1f}".ljust(w))
            else:
                cells.append(f"{v:.4f}".ljust(w))
        print(title.ljust(22) + "".join(cells))
    print("=" * len(header))
    if rows and rows[0].get("gpu_names"):
        print(f"GPU(s) sampled: {rows[0]['gpu_names']} (GPU index 0 = the CUDA device torch uses)")


def main():
    ap = argparse.ArgumentParser(description="A/B throughput benchmark for the double-buffered "
                                             "actor-learner pipeline in train_coevolution.py")
    ap.add_argument("--games", type=int, default=400, help="games per arm")
    ap.add_argument("--batch", type=int, default=32, help="batch size per PPO update")
    ap.add_argument("--workers", type=int, default=16, help="worker processes")
    ap.add_argument("--mcts-sims", type=int, default=50, help="base MCTS sims (staged budget scales with it)")
    ap.add_argument("--eval-every", type=int, default=10 ** 9,
                    help="eval interval; keep it above --games so evals do not pollute the measurement")
    ap.add_argument("--staleness", type=int, default=1, help="staleness window for the double-buffer arm")
    ap.add_argument("--double-buffer", default="both", choices=["0", "1", "both"],
                    help="which arm(s) to run (default: both)")
    ap.add_argument("--wall-cap", type=float, default=None,
                    help="hard wall-clock cap per arm in seconds (default: none)")
    ap.add_argument("--keep-tmp", action="store_true", help="keep the temp ckpt dirs (deleted by default)")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="extra args appended verbatim to BOTH arms (e.g. --extra --macro-temp-max 1.0)")
    args = ap.parse_args()

    arms = [False, True] if args.double_buffer == "both" else [args.double_buffer == "1"]

    print("=" * 78)
    print("DOUBLE-BUFFER PIPELINE A/B THROUGHPUT BENCHMARK")
    print("=" * 78)
    print(f"python           : {PY}")
    print(f"training script  : {TRAIN_SCRIPT}")
    print(f"games/arm        : {args.games}   batch: {args.batch}   workers: {args.workers}   "
          f"mcts_sims: {args.mcts_sims}")
    print(f"logical cores    : {os.cpu_count()}")
    print(f"arms             : {[('double-buffer' if a else 'no-double-buffer') for a in arms]}")
    if args.extra:
        print(f"extra args       : {' '.join(args.extra)}")

    rows = []
    for arm in arms:
        r = run_arm(args.games, args.batch, args.workers, arm, args.mcts_sims,
                    args.staleness, args.eval_every, args.extra, args.wall_cap)
        rows.append(r)
        print(f"[BENCH] arm '{r['label']}': games={r['games_done']} wall={r['wall_clock_s']:.1f}s "
              f"games/h={r['games_per_hour']:.0f} cpu%={fmt(r['mean_cpu_pct'])} "
              f"gpu%={fmt(r['mean_gpu_util_pct'])} rc={r['returncode']}", flush=True)

    print_table(rows)

    if len(rows) == 2:
        a, b = rows
        print("\n" + "-" * 78)
        print("SIDE-BY-SIDE")
        print("-" * 78)
        print(f"  no-double-buffer : {a['games_per_hour']:8.0f} games/hour  ({a['games_done']} games "
              f"over {a['train_wall_s']:.1f}s steady-state, {a['games_per_sec']:.4f} games/s; "
              f"full subprocess {a['wall_clock_s']:.1f}s -> {a['games_per_hour_full']:.0f} games/h)")
        print(f"  double-buffer    : {b['games_per_hour']:8.0f} games/hour  ({b['games_done']} games "
              f"over {b['train_wall_s']:.1f}s steady-state, {b['games_per_sec']:.4f} games/s; "
              f"full subprocess {b['wall_clock_s']:.1f}s -> {b['games_per_hour_full']:.0f} games/h)")
        if a['games_per_hour'] > 0:
            ratio = b['games_per_hour'] / a['games_per_hour']
            delta = b["games_per_hour"] - a["games_per_hour"]
            verdict = "HELPED" if ratio > 1.03 else ("HURT" if ratio < 0.97 else "NEUTRAL")
            print(f"  delta            : {delta:+8.0f} games/hour  ({ratio:.3f}x)  ->  {verdict}")
        if a["mean_cpu_pct"] is not None and b["mean_cpu_pct"] is not None:
            print(f"  mean CPU%        : {a['mean_cpu_pct']:.1f}%  ->  {b['mean_cpu_pct']:.1f}%  "
                  f"({b['mean_cpu_pct'] - a['mean_cpu_pct']:+.1f} pp)")
        if a["mean_gpu_util_pct"] is not None and b["mean_gpu_util_pct"] is not None:
            print(f"  mean GPU%        : {a['mean_gpu_util_pct']:.1f}%  ->  {b['mean_gpu_util_pct']:.1f}%  "
                  f"(idle {a['gpu_idle_pct']:.1f}%  ->  {b['gpu_idle_pct']:.1f}%)")
        print(f"  logs             : {a['log']}\n                     {b['log']}")
        print("-" * 78)
        print("  NOTE: `Games/hour` (the headline) = games / (last [STEP] - first [STEP]), i.e. the")
        print("        steady-state training window.  `Games/hour (full)` additionally charges each arm")
        print("        its interpreter start-up, checkpoint load, worker spawn and final ONNX export.")
        print("        Both numbers are printed so neither can hide the other.")
        if a["returncode"] != 0 or b["returncode"] != 0:
            print("  WARNING: at least one arm exited non-zero -- read its log before trusting the numbers.")

    if not args.keep_tmp:
        for r in rows:
            shutil.rmtree(r["ckpt_dir"], ignore_errors=True)
    else:
        print(f"[BENCH] kept temp dirs: {[r['ckpt_dir'] for r in rows]}")


if __name__ == "__main__":
    main()
