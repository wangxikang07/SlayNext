"""Parallel real-game runner: worker-pool of N concurrent game clients.

Each worker is one game client in an isolated instance dir. Each client plays
ONE run then exits (the stsai-mod calls System.exit at run end); the supervisor
relaunches a worker when it exits, until total_runs runs have been collected.
Completed runs are counted by watching each instance's runs/IRONCLAD/ dir.
"""

import os
import sys
import time
import json
import glob
import subprocess
import threading
import ctypes

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040

def _prevent_sleep():
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED)
        except Exception:
            pass

def _allow_sleep():
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        except Exception:
            pass

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

GAME_DIR = r"D:\SteamLibrary\steamapps\common\SlayTheSpire"
MOD_THE_SPIRE = r"D:\SteamLibrary\steamapps\workshop\content\646570\1605060445\ModTheSpire.jar"
JAVA_EXE = os.path.join(GAME_DIR, "jre", "bin", "java.exe")

# Bounded heap & GC threads for bundled JRE8 (1.8.0_144): without -Xmx, JRE8 ergonomics on a 64 GB
# host defaults to InitialHeapSize=1G / MaxHeapSize=3.92G / ParallelGCThreads=15 (~3.4 GB WS/instance),
# whereas live STS heap stays ~285-573 MB (Old Gen ~100-139 MB, Metaspace ~60 MB).
# Override any individual flag via STSAI_JVM_ARGS, or disable defaults via STSAI_JVM_DEFAULT_HEAP=0.
DEFAULT_JVM_HEAP_GC_ARGS = ("-Xms128m", "-Xmx640m", "-XX:ParallelGCThreads=2")


def _build_jvm_heap_gc_args(extra_args, env=None):
    """Return default JVM heap/GC and low-memory flags omitted whenever caller overrides them."""
    env_map = os.environ if env is None else env
    tokens = list(extra_args or ())
    out = []
    if str(env_map.get("STSAI_JVM_DEFAULT_HEAP", "1")).strip().lower() not in ("0", "false", "off", "no"):
        has_xms = any(t.startswith("-Xms") for t in tokens)
        has_xmx = any(t.startswith("-Xmx") for t in tokens)
        has_gc_threads = any(t.startswith("-XX:ParallelGCThreads=") for t in tokens)
        xms_flag, xmx_flag, gc_flag = DEFAULT_JVM_HEAP_GC_ARGS
        # Skip -Xms128m if caller supplies either -Xms or -Xmx (prevents -Xms > caller -Xmx error)
        if not has_xms and not has_xmx:
            out.append(xms_flag)
        if not has_xmx:
            out.append(xmx_flag)
        if not has_gc_threads:
            out.append(gc_flag)
    # Low-memory parallel client defaults: 800x450 OpenGL framebuffer, skip intro splash, skip 368 OpenAL SFX buffers.
    # Independent of STSAI_JVM_DEFAULT_HEAP; disable with STSAI_LOWMEM=0 or override via STSAI_JVM_ARGS.
    if str(env_map.get("STSAI_LOWMEM", "1")).strip().lower() not in ("0", "false", "off", "no"):
        for prop_key, flag in (
            ("-Dstsai.window_small=", "-Dstsai.window_small=1"),
            ("-Dstsai.skip_intro=", "-Dstsai.skip_intro=1"),
            ("-Dstsai.mute_audio=", "-Dstsai.mute_audio=1"),
        ):
            if not any(t.startswith(prop_key) for t in tokens):
                out.append(flag)
    return out

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from parallel_real_eval import setup_all, instance_dir, INST_ROOT  # noqa: E402



def _quarantine(inst_dir: str):
    """Remove leftover autosave in this instance so the client starts fresh."""
    quarantine = os.path.join(inst_dir, "autosave_quarantine")
    os.makedirs(quarantine, exist_ok=True)
    names = ("STSSaveSlots", "STSSaveSlots.backUp",
             os.path.join("saves", "IRONCLAD.autosave"),
             os.path.join("saves", "IRONCLAD.autosave.backUp"))
    for name in names:
        src = os.path.join(inst_dir, name)
        if os.path.exists(src):
            try:
                flat = name.replace(os.sep, "_")
                os.rename(src, os.path.join(quarantine, f"{flat}.{int(time.time()*1000)}"))
            except OSError:
                pass


def load_seeds_file(path: str) -> list[str]:
    """Load a list of seeds from a JSON or TXT file."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Seeds file not found: {path}")
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "seeds" in data:
            raw = data["seeds"]
        elif isinstance(data, list):
            raw = data
        else:
            raise ValueError(f"Invalid JSON seeds format in {path} (expected dict with 'seeds' or list)")
        seeds = [str(s).strip() for s in raw if str(s).strip()]
    else:
        seeds = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    seeds.append(line)
    if not seeds:
        raise ValueError(f"No seeds found in {path}")
    return seeds


def _parse_ascension(raw=None) -> int:
    val = raw if raw is not None else os.environ.get("STSAI_ASCENSION", "0")
    if val is None or str(val).strip() == "":
        return 0
    try:
        n = int(str(val).strip())
    except ValueError as e:
        raise ValueError(f"invalid ascension level {val!r} (expected 0..20)") from e
    if n < 0 or n > 20:
        raise ValueError(f"ascension level {n} out of range (expected 0..20)")
    return n


class Worker:
    def __init__(self, idx: int):
        self.idx = idx
        self.dir = instance_dir(idx)
        self.runs_dir = os.path.join(self.dir, "runs", "IRONCLAD")
        self.proc = None
        self.seen = set(glob.glob(os.path.join(self.runs_dir, "*.run"))) if os.path.isdir(self.runs_dir) else set()
        self.log_path = os.path.join(self.dir, "sendToDevs", "logs", "SlayTheSpire.log")
        self.current_seed = None

    def launch(self, seed: str = None, ascension: int = None):
        _quarantine(self.dir)
        self.current_seed = str(seed).strip() if seed is not None else None
        asc = _parse_ascension(ascension)
        seed_file = os.path.join(self.dir, "stsai_seed.txt")
        if self.current_seed:
            try:
                with open(seed_file, "w", encoding="utf-8") as f:
                    f.write(self.current_seed + "\n")
            except OSError:
                pass
        else:
            if os.path.isfile(seed_file):
                try:
                    os.remove(seed_file)
                except OSError:
                    pass

        extra = os.environ.get("STSAI_JVM_ARGS", "").strip()
        extra_tokens = extra.split() if extra else []
        cmd = [JAVA_EXE] + _build_jvm_heap_gc_args(extra_tokens)
        if self.current_seed:
            cmd.append(f"-Dstsai.seed={self.current_seed}")
        if asc > 0:
            cmd.append(f"-Dstsai.ascension={asc}")
        # fidelity12 parity experiment: STSAI_OBSDUMP=1 forwards -Dstsai.obsdump=1

        # so the mod dumps every combat decision (obs/mask/logits/state) to
        # obsdump.jsonl in the instance cwd.
        if os.environ.get("STSAI_OBSDUMP", "0") == "1":
            cmd.append("-Dstsai.obsdump=1")
        # fidelity13 telemetry: prediction-vs-actual outcome log (charter §6).
        if os.environ.get("STSAI_TELEMETRY", "0") == "1":
            cmd.append("-Dstsai.telemetry=1")
        search_prior_env = os.environ.get("STSAI_SEARCH_PRIOR", "").strip()
        if search_prior_env:
            cmd.append(f"-Dstsai.search.prior={search_prior_env}")
        unified_env = os.environ.get("STSAI_UNIFIED", "").strip().lower()
        if unified_env in ("1", "true", "on", "yes"):
            cmd.append("-Dstsai.unified=1")
        elif unified_env in ("0", "false", "off", "no"):
            cmd.append("-Dstsai.unified=0")
        gpu_srv_env = os.environ.get("STSAI_GPU_SERVER", "").strip()
        if gpu_srv_env:
            cmd.append(f"-Dstsai.gpu_server={gpu_srv_env}")
        map_kb_env = os.environ.get("STSAI_MAP_KEY_BONUS", "").strip()
        if map_kb_env:
            cmd.append(f"-Dstsai.map.key_bonus={map_kb_env}")
        # Escape hatch for one-off JVM flags in a controlled experiment, e.g.
        #   STSAI_JVM_ARGS=-Dstsai.search.prior=0   (suppress the policy prior in MCTS;
        #   on by default since 2026-10-30: 34.68 floors without it and 36.62 with it on
        #   the same jar and panels, paired +1.53 +- 1.72. The 2026-10-29 "18.67" that
        #   first turned it off was a 3-run batch, not 25 seeds: history [94].)
        # Kept last so a caller can also override a -D set above it.
        if extra_tokens:
            cmd += extra_tokens
        # Milestone 3 on-device Boss & Elite MCTS search
        search_env = os.environ.get("STSAI_SEARCH")
        search_mode = os.environ.get("STSAI_SEARCH_MODE")
        mode_enabled = bool(search_mode and search_mode.lower() not in ("pure", "off", "none", "0"))
        search_disabled = bool(search_env and search_env.strip().lower() in ("0", "false", "off", "no"))
        search_explicit = bool(search_env and search_env.strip().lower() in ("1", "true", "on", "yes"))
        if search_explicit or (mode_enabled and not search_disabled):
            cmd.append("-Dstsai.search=1")
            mode = search_mode if mode_enabled else "all"
            cmd.append(f"-Dstsai.search_mode={mode}")
        elif search_disabled:
            cmd.append("-Dstsai.search=0")
            if search_mode:
                cmd.append(f"-Dstsai.search_mode={search_mode}")
        elif search_mode:
            cmd.append(f"-Dstsai.search_mode={search_mode}")
        cmd += ["-jar", MOD_THE_SPIRE, "--mods", "basemod,stsai", "--skip-launcher"]
        # Capture each client's stdout for post-mortem (SafetyNet / diag lines).
        # Also preserve stdout_{mode}.log so dual runs don't overwrite search arm logs.
        if getattr(self, "_logfh", None) and not self._logfh.closed:
            try:
                self._logfh.close()
            except Exception:
                pass
        mode_tag = "pure" if search_disabled else ("search" if (search_explicit or mode_enabled) else "pure")
        self._mode_log_path = os.path.join(self.dir, f"stdout_{mode_tag}.log")
        self._logfh = open(self._mode_log_path, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            cmd, cwd=self.dir,
            stdout=self._logfh, stderr=subprocess.STDOUT)
        print(f"[P{self.idx}] launched (pid {self.proc.pid})", flush=True)

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def new_run_files(self):
        if not os.path.isdir(self.runs_dir):
            return []
        cur = set(glob.glob(os.path.join(self.runs_dir, "*.run")))
        new = sorted(cur - self.seen, key=os.path.getmtime)
        self.seen = cur
        return new

    def stop(self):
        if self.alive():
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        try:
            if getattr(self, "_logfh", None) and not self._logfh.closed:
                self._logfh.close()
            if hasattr(self, "_mode_log_path") and os.path.isfile(self._mode_log_path):
                import shutil
                shutil.copyfile(self._mode_log_path, os.path.join(self.dir, "stdout.log"))
        except Exception:
            pass


def _parse_run(nf: str):
    with open(nf, "r", encoding="utf-8", errors="ignore") as f:
        data = json.load(f)
    fl = data.get("floor_reached", 0)
    playtime = data.get("playtime", 0)
    if fl <= 0 or (fl <= 1 and playtime < 2):
        return None
    vic = data.get("victory", False)
    killer = data.get("killed_by")
    if not killer:
        if vic:
            killer = "Victory"
        else:
            pf = data.get("path_per_floor") or []
            killer = f"Event (F{fl})" if (pf and pf[-1] == "?") else "Unknown"
    cards = data.get("master_deck", [])
    ro = data.get("relics_obtained", [])
    relic_count = len(ro) if ro else len(data.get("relics", []))
    damage_taken = sum(d.get("damage", 0) for d in data.get("damage_taken", []))
    return {
        "filepath": nf, "floor": fl, "victory": vic,
        "score": data.get("score", 0), "killed_by": killer,
        "deck_size": len(cards), "relic_count": relic_count,
        "damage_taken": damage_taken,
        "seed_played": str(data.get("seed_played", "")),
        "chose_seed": data.get("chose_seed", False),
        "time": time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(nf))),
    }


def _launch_worker(w, seed, asc: int):
    if asc > 0:
        w.launch(seed=seed, ascension=asc)
    else:
        w.launch(seed=seed)


def main(total_runs: int, max_timeout_s: int, n_parallel: int, seeds: list = None, ascension: int = None):
    _prevent_sleep()
    asc = _parse_ascension(ascension)
    prev_asc_env = os.environ.get("STSAI_ASCENSION") if ascension is not None else None
    if ascension is not None:
        os.environ["STSAI_ASCENSION"] = str(asc)
    dirs = setup_all(n_parallel)
    workers = [Worker(i) for i in range(1, n_parallel + 1)]
    use_fixed_seeds = bool(seeds)
    seed_queue = [str(s).strip() for s in seeds] if use_fixed_seeds else []
    try:
        for w in workers:
            if use_fixed_seeds and not seed_queue:
                break
            s = seed_queue.pop(0) if seed_queue else None
            _launch_worker(w, s, asc)
            time.sleep(1.0)

        completed = []
        start = time.time()
        print("=" * 70, flush=True)
        seed_info = f" with {len(seeds)} fixed seeds" if seeds else ""
        asc_info = f" at Ascension {asc}" if asc > 0 else ""
        print(f"[PARALLEL] {n_parallel} concurrent clients, target {total_runs} runs{seed_info}{asc_info}", flush=True)
        print("=" * 70, flush=True)

        while len(completed) < total_runs and (time.time() - start) < max_timeout_s:
            for w in workers:
                # Collect newly completed runs from this worker.
                for nf in w.new_run_files():
                    try:
                        time.sleep(0.3)
                        r = _parse_run(nf)
                        if r is None:
                            print(f"[P{w.idx}] skipping abnormal run file", flush=True)
                            continue
                        r["worker"] = w.idx
                        r["run_idx"] = len(completed) + 1
                        completed.append(r)
                        w.current_seed = None
                        seed_str = f" | Seed {r['seed_played']}" if r.get("seed_played") else ""
                        print(f"\n🌟 [RUN #{len(completed)}/{total_runs}] (client P{w.idx}) "
                              f"Floor {r['floor']} | {'VICTORY' if r['victory'] else 'Defeat by ' + str(r['killed_by'])} | "
                              f"Score {r['score']} | Deck {r['deck_size']} | Relics {r['relic_count']}{seed_str}", flush=True)
                        if len(completed) >= total_runs:
                            break
                    except Exception as e:
                        print(f"[P{w.idx}] note reading run file: {e}", flush=True)

                # Relaunch a finished worker if we still need runs.
                if len(completed) < total_runs and not w.alive():
                    if w.current_seed is not None:
                        print(f"[P{w.idx}] client exited without finishing seed {w.current_seed}; requeuing seed", flush=True)
                        seed_queue.insert(0, w.current_seed)
                        w.current_seed = None
                    if use_fixed_seeds and not seed_queue:
                        continue
                    print(f"[P{w.idx}] client exited; relaunching for more runs", flush=True)
                    time.sleep(1)
                    s = seed_queue.pop(0) if seed_queue else None
                    _launch_worker(w, s, asc)

            time.sleep(0.5)
    finally:
        for w in workers:
            w.stop()
        if ascension is not None:
            if prev_asc_env is None:
                os.environ.pop("STSAI_ASCENSION", None)
            else:
                os.environ["STSAI_ASCENSION"] = prev_asc_env
        _allow_sleep()

    _report(completed, total_runs, time.time() - start)
    return completed



def _report(completed, target, elapsed):
    print("\n" + "=" * 80, flush=True)
    print("SLAY THE SPIRE - PARALLEL REAL-GAME FINAL REPORT")
    print("=" * 80, flush=True)
    print(f"{'#':<3} | {'Cli':<3} | {'Time':<8} | {'Floor':<6} | {'Outcome':<16} | "
          f"{'Killed By':<18} | {'Score':<6} | {'Deck':<5} | {'Rel'}", flush=True)
    print("-" * 80, flush=True)
    victories = act1 = act2 = 0
    total_floors = 0
    for r in completed:
        status = "VICTORY" if r["victory"] else "Defeat"
        print(f"{r['run_idx']:<3} | P{r['worker']:<2} | {r['time']:<8} | {r['floor']:<6} | "
              f"{status:<16} | {str(r['killed_by']):<18} | {r['score']:<6} | "
              f"{r['deck_size']:<5} | {r['relic_count']}", flush=True)
        total_floors += r["floor"]
        if r["victory"]:
            victories += 1
        if r["floor"] >= 17:
            act1 += 1
        if r["floor"] >= 34:
            act2 += 1
    n = len(completed)
    print("=" * 80, flush=True)
    if n:
        print(f"Completed Runs:      {n}/{target}")
        print(f"Average Floor:       {total_floors/n:.2f}")
        print(f"Max / Min Floor:     {max(r['floor'] for r in completed)} / {min(r['floor'] for r in completed)}")
        print(f"Act 1 Clear Rate:    {act1/n*100:.1f}% ({act1}/{n})")
        print(f"Act 2 Clear Rate:    {act2/n*100:.1f}% ({act2}/{n})")
        print(f"Final Victory Rate:  {victories/n*100:.1f}% ({victories}/{n})")
        print(f"Wall-clock time:     {elapsed:.0f}s ({elapsed/n:.1f}s per run amortized)")
    print("=" * 80, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Parallel real-game runner")
    parser.add_argument("total", nargs="?", type=int, default=6, help="Total runs")
    parser.add_argument("timeout", nargs="?", type=int, default=2400, help="Max timeout (seconds)")
    parser.add_argument("n_parallel", nargs="?", type=int, default=3, help="Concurrent workers")
    parser.add_argument("--seeds", type=str, default=None, help="Path to seeds file (.json or .txt)")
    parser.add_argument("--ascension", type=int, default=None, help="Ascension level 0..20 (default 0; falls back to STSAI_ASCENSION)")
    parser.add_argument("--seed-offset", type=int, default=0, help="Skip first K seeds when using --seeds (default 0)")
    args = parser.parse_args()
    if args.seed_offset < 0:
        raise ValueError(f"--seed-offset must be >= 0, got {args.seed_offset}")
    seed_list = load_seeds_file(args.seeds) if args.seeds else None
    if seed_list is not None and args.seed_offset > 0:
        seed_list = seed_list[args.seed_offset:]
    main(args.total, args.timeout, args.n_parallel, seeds=seed_list, ascension=args.ascension)

