"""Cross-platform hybrid-CPU topology detection, EcoQoS suppression, and affinity helpers.

Handles:
- Windows Intel hybrid CPUs via Win32 `GetLogicalProcessorInformationEx` + `ABOVE_NORMAL` + EcoQoS off.
- WSL2 Linux: explicitly detects `microsoft`/`WSL` kernel and avoids naive even-LP SMT masking
  because Hyper-V virtualizes 6P+8E (20T) into 10 fake symmetric SMT pairs (disguising physical
  E-cores LP 12..19 as hyperthreads).
- Bare-metal Linux: reads `/sys/devices/system/cpu/cpu*/topology` and applies `os.sched_setaffinity`.
"""
from __future__ import annotations

import atexit
from dataclasses import dataclass
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import time
from typing import Any, Callable


@dataclass(frozen=True)
class CpuTopology:
    """Logical processor bitmasks partitioned by Intel hybrid efficiency class."""

    all_mask: int
    pcore_mask: int
    pcore_phys_mask: int
    ecore_mask: int
    phys_hybrid_mask: int
    n_pcores: int
    n_ecores: int
    n_logical: int


_CACHED_TOPOLOGY: CpuTopology | None = None
_TOPOLOGY_PROBED: bool = False


def is_wsl_linux() -> bool:
    """Return True when running inside Microsoft WSL2 Linux kernel."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        ver = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
        return "microsoft" in ver or "wsl" in ver
    except Exception:
        return False


def _detect_linux_topology() -> CpuTopology | None:
    """Detect bare-metal Linux CPU topology; returns None on WSL2 where Hyper-V virtualizes SMT."""
    if is_wsl_linux():
        return None
    cpu_root = Path("/sys/devices/system/cpu")
    if not cpu_root.exists():
        return None
    try:
        groups: dict[tuple[int, ...], int] = {}
        all_mask = 0
        n_logical = 0
        for d in sorted(cpu_root.glob("cpu[0-9]*")):
            suffix = d.name[3:]
            if not suffix.isdigit():
                continue
            cpu_id = int(suffix)
            sib_path = d / "topology" / "thread_siblings_list"
            if not sib_path.exists():
                continue
            raw = sib_path.read_text(encoding="utf-8").strip()
            sibs: list[int] = []
            for part in raw.split(","):
                part = part.strip()
                if "-" in part:
                    lo, hi = part.split("-", 1)
                    sibs.extend(range(int(lo), int(hi) + 1))
                elif part.isdigit():
                    sibs.append(int(part))
            key = tuple(sorted(set(sibs))) if sibs else (cpu_id,)
            cap_path = d / "cpu_capacity"
            cap = int(cap_path.read_text().strip()) if cap_path.exists() else 1024
            groups[key] = max(groups.get(key, 0), cap)
            all_mask |= 1 << cpu_id
            n_logical += 1
        if not groups:
            return None
        max_cap = max(groups.values())
        min_cap = min(groups.values())
        pcore_mask = 0
        pcore_phys_mask = 0
        ecore_mask = 0
        n_pcores = 0
        n_ecores = 0
        for sibs, cap in sorted(groups.items()):
            mask = 0
            for c in sibs:
                mask |= 1 << c
            is_ecore = (max_cap > min_cap and cap < max_cap) or (len(sibs) == 1 and any(len(k) > 1 for k in groups))
            if is_ecore:
                n_ecores += 1
                ecore_mask |= mask
            else:
                n_pcores += 1
                pcore_mask |= mask
                pcore_phys_mask |= 1 << sibs[0]
        phys_hybrid_mask = (pcore_phys_mask | ecore_mask) if (pcore_phys_mask and ecore_mask) else (pcore_phys_mask or all_mask)
        return CpuTopology(
            all_mask=all_mask,
            pcore_mask=pcore_mask,
            pcore_phys_mask=pcore_phys_mask,
            ecore_mask=ecore_mask,
            phys_hybrid_mask=phys_hybrid_mask,
            n_pcores=n_pcores,
            n_ecores=n_ecores,
            n_logical=n_logical,
        )
    except Exception:
        return None


def detect_cpu_topology() -> CpuTopology | None:
    """Query Win32 `GetLogicalProcessorInformationEx` or bare-metal Linux sysfs for P/E masks."""
    global _CACHED_TOPOLOGY, _TOPOLOGY_PROBED
    if _TOPOLOGY_PROBED:
        return _CACHED_TOPOLOGY
    _TOPOLOGY_PROBED = True
    if sys.platform.startswith("linux"):
        _CACHED_TOPOLOGY = _detect_linux_topology()
        return _CACHED_TOPOLOGY
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        import ctypes.wintypes as wt

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetLogicalProcessorInformationEx.argtypes = [
            wt.DWORD,
            ctypes.c_void_p,
            ctypes.POINTER(wt.DWORD),
        ]
        kernel32.GetLogicalProcessorInformationEx.restype = wt.BOOL
        relation_processor_core = 0
        buf_len = wt.DWORD(0)
        kernel32.GetLogicalProcessorInformationEx(relation_processor_core, None, ctypes.byref(buf_len))
        if buf_len.value <= 0:
            return None
        buf = (ctypes.c_ubyte * buf_len.value)()
        ok = kernel32.GetLogicalProcessorInformationEx(relation_processor_core, buf, ctypes.byref(buf_len))
        if not ok:
            return None

        all_mask = 0
        pcore_mask = 0
        pcore_phys_mask = 0
        ecore_mask = 0
        n_pcores = 0
        n_ecores = 0
        n_logical = 0

        off = 0
        raw = bytes(buf)
        while off + 40 <= buf_len.value:
            sz = int.from_bytes(raw[off + 4 : off + 8], "little")
            if sz < 40 or off + sz > buf_len.value:
                break
            if sz >= 42:
                group = int.from_bytes(raw[off + 40 : off + 42], "little")
                if group != 0:
                    off += sz
                    continue
            eff_class = int(raw[off + 9])
            mask = int.from_bytes(raw[off + 32 : off + 40], "little")
            lps = [bit for bit in range(64) if (mask >> bit) & 1]
            all_mask |= mask
            n_logical += len(lps)
            if eff_class > 0:
                n_pcores += 1
                pcore_mask |= mask
                if lps:
                    pcore_phys_mask |= 1 << lps[0]
            else:
                n_ecores += 1
                ecore_mask |= mask
            off += sz

        # If homogeneous CPU (only one efficiency class reported), treat all as P-cores
        if n_pcores == 0 and n_ecores > 0:
            pcore_mask = all_mask
            pcore_phys_mask = all_mask
            ecore_mask = 0
            n_pcores = n_ecores
            n_ecores = 0

        phys_hybrid_mask = (pcore_phys_mask | ecore_mask) if (pcore_phys_mask and ecore_mask) else all_mask
        _CACHED_TOPOLOGY = CpuTopology(
            all_mask=all_mask,
            pcore_mask=pcore_mask,
            pcore_phys_mask=pcore_phys_mask,
            ecore_mask=ecore_mask,
            phys_hybrid_mask=phys_hybrid_mask,
            n_pcores=n_pcores,
            n_ecores=n_ecores,
            n_logical=n_logical,
        )
        return _CACHED_TOPOLOGY
    except Exception:
        return None


def _mask_to_cpu_set(mask: int) -> set[int]:
    return {bit for bit in range(256) if (mask >> bit) & 1}


def configure_training_process(
    affinity: str = "auto",
    boost_priority: bool = True,
    disable_eco_qos: bool = True,
) -> dict[str, Any]:
    """Elevate priority, disable Windows EcoQoS throttling, and apply safe CPU affinity."""
    info: dict[str, Any] = {
        "platform": sys.platform,
        "affinity_mode": str(affinity),
        "priority_set": False,
        "eco_qos_disabled": False,
        "affinity_mask": None,
        "topology": None,
    }
    ensure_default_single_thread_blas()
    if sys.platform.startswith("linux"):
        n_cpus = os.cpu_count() or 1
        if is_wsl_linux():
            # Hyper-V exposes hybrid P+E cores as symmetric fake SMT pairs; do NOT drop odd LPs
            # because LP 12..19 are physical E-cores disguised as hyperthreads.
            info["topology"] = f"wsl2-hyperv-{n_cpus}T"
            return info
        topo = detect_cpu_topology()
        if topo is not None:
            info["topology"] = f"{topo.n_pcores}P+{topo.n_ecores}E/{topo.n_logical}T"
            mode = str(affinity or "auto").strip().lower()
            target_mask: int | None = None
            if mode in ("auto", "phys14"):
                if topo.n_pcores > 0 and topo.n_ecores > 0 and topo.phys_hybrid_mask:
                    target_mask = topo.phys_hybrid_mask
            elif mode == "pcores":
                if topo.pcore_mask:
                    target_mask = topo.pcore_mask
            if target_mask is not None and target_mask != 0 and hasattr(os, "sched_setaffinity"):
                try:
                    os.sched_setaffinity(0, _mask_to_cpu_set(target_mask))
                    info["affinity_mask"] = hex(target_mask)
                except Exception as exc:
                    info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    if sys.platform != "win32":
        return info

    try:
        import ctypes
        import ctypes.wintypes as wt

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wt.HANDLE
        kernel32.SetPriorityClass.argtypes = [wt.HANDLE, wt.DWORD]
        kernel32.SetPriorityClass.restype = wt.BOOL
        kernel32.SetProcessAffinityMask.argtypes = [wt.HANDLE, ctypes.c_size_t]
        kernel32.SetProcessAffinityMask.restype = wt.BOOL
        kernel32.SetProcessInformation.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
        kernel32.SetProcessInformation.restype = wt.BOOL
        h_proc = kernel32.GetCurrentProcess()

        if boost_priority:
            above_normal_priority_class = 0x00008000
            if kernel32.SetPriorityClass(h_proc, wt.DWORD(above_normal_priority_class)):
                info["priority_set"] = True

        if disable_eco_qos:
            class _POWER_THROTTLING_STATE(ctypes.Structure):
                _fields_ = [
                    ("Version", wt.ULONG),
                    ("ControlMask", wt.ULONG),
                    ("StateMask", wt.ULONG),
                ]

            process_power_throttling = 4
            process_power_throttling_execution_speed = 0x1
            state = _POWER_THROTTLING_STATE(1, process_power_throttling_execution_speed, 0)
            if kernel32.SetProcessInformation(
                h_proc,
                process_power_throttling,
                ctypes.byref(state),
                ctypes.sizeof(state),
            ):
                info["eco_qos_disabled"] = True

        topo = detect_cpu_topology()
        if topo is not None:
            info["topology"] = (
                f"{topo.n_pcores}P+{topo.n_ecores}E/{topo.n_logical}T"
            )
            mode = str(affinity or "auto").strip().lower()
            target_mask: int | None = None
            if mode in ("auto", "phys14"):
                if topo.n_pcores > 0 and topo.n_ecores > 0 and topo.phys_hybrid_mask:
                    target_mask = topo.phys_hybrid_mask
            elif mode == "pcores":
                if topo.pcore_mask:
                    target_mask = topo.pcore_mask
            elif mode in ("all", "none"):
                target_mask = None

            if target_mask is not None and target_mask != 0:
                if kernel32.SetProcessAffinityMask(h_proc, ctypes.c_size_t(target_mask)):
                    info["affinity_mask"] = hex(target_mask)
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def pin_current_thread_to_ecores() -> bool:
    """Pin the calling background thread to E-cores (if present) to avoid P-core preemption."""
    if sys.platform != "win32":
        return False
    topo = detect_cpu_topology()
    if topo is None or topo.ecore_mask == 0:
        return False
    try:
        import ctypes
        import ctypes.wintypes as wt

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentThread.argtypes = []
        kernel32.GetCurrentThread.restype = wt.HANDLE
        kernel32.SetThreadAffinityMask.argtypes = [wt.HANDLE, ctypes.c_size_t]
        kernel32.SetThreadAffinityMask.restype = ctypes.c_size_t
        h_thread = kernel32.GetCurrentThread()
        res = kernel32.SetThreadAffinityMask(h_thread, ctypes.c_size_t(topo.ecore_mask))
        return bool(res)
    except Exception:
        return False


def format_sys_perf_banner(info: dict[str, Any]) -> str:
    """Render a compact one-line `[SYS-PERF]` diagnostic summary."""
    msg = (
        f"[SYS-PERF] topo={info.get('topology') or 'unknown'} "
        f"affinity={info.get('affinity_mode')}({info.get('affinity_mask') or 'unpinned'}) "
        f"above_normal={int(bool(info.get('priority_set')))} "
        f"eco_qos_off={int(bool(info.get('eco_qos_disabled')))}"
    )
    if "keep_awake" in info and info["keep_awake"] is not None:
        msg += f" keep_awake={info['keep_awake']}"
    return msg


def ensure_default_single_thread_blas() -> None:
    """Default BLAS/OMP threads to 1 when caller did not explicitly override them."""
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, "1")


_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002
_ES_AWAKE_FLAGS = _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED

_WSL_POWERSHELL_PATH = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
_WSL_WIN_PY_CANDIDATES = (
    "/mnt/c/made_in_AI/slay/.venv/Scripts/python.exe",
    "/mnt/c/made_in_AI/slay/.venv/Scripts/pythonw.exe",
)
_WSL_WIN_PY_KEEP_AWAKE = (
    "import ctypes,ctypes.wintypes as wt,sys,threading;"
    "k=ctypes.WinDLL('kernel32',use_last_error=True);"
    "k.SetThreadExecutionState.argtypes=[wt.DWORD];"
    "k.SetThreadExecutionState.restype=wt.DWORD;"
    "ok=k.SetThreadExecutionState(wt.DWORD(0x80000003));"
    "print('OK' if ok else 'FAIL',flush=True);"
    "sys.exit(2) if not ok else None;"
    "ev=threading.Event();"
    "t=threading.Thread(target=lambda:(sys.stdin.readline(),ev.set()),daemon=True);"
    "t.start();"
    "[k.SetThreadExecutionState(wt.DWORD(0x80000003)) for _ in iter(lambda:not ev.wait(60.0),False)];"
    "k.SetThreadExecutionState(wt.DWORD(0x80000000))"
)
_WSL_KEEP_AWAKE_PS = (
    "Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; "
    "public static class Win32KeepAwake { "
    "[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint esFlags); }'; "
    "$prev = [Win32KeepAwake]::SetThreadExecutionState([uint32]2147483651); "
    "if ($prev -eq 0) { [Console]::Out.WriteLine('FAIL'); [Console]::Out.Flush(); exit 2 }; "
    "[Console]::Out.WriteLine('OK'); [Console]::Out.Flush(); "
    "$t = [Console]::In.ReadLineAsync(); "
    "while (-not $t.Wait(60000)) { [void][Win32KeepAwake]::SetThreadExecutionState([uint32]2147483651) }; "
    "[void][Win32KeepAwake]::SetThreadExecutionState([uint32]2147483648)"
)


def _resolve_wsl_powershell() -> str | None:
    if Path(_WSL_POWERSHELL_PATH).exists():
        return _WSL_POWERSHELL_PATH
    return shutil.which("powershell.exe")


def _resolve_wsl_win_python() -> str | None:
    for cand in _WSL_WIN_PY_CANDIDATES:
        if Path(cand).exists():
            return cand
    return shutil.which("python.exe")


def _build_wsl_keep_awake_cmd() -> list[str] | None:
    win_py = _resolve_wsl_win_python()
    if win_py:
        return [win_py, "-u", "-c", _WSL_WIN_PY_KEEP_AWAKE]
    ps_exe = _resolve_wsl_powershell()
    if ps_exe:
        return [ps_exe, "-NoProfile", "-InputFormat", "None", "-NonInteractive", "-Command", _WSL_KEEP_AWAKE_PS]
    return None


class TrainingKeepAwake:
    """Guard against Windows S0 Modern Standby display-idle 30W GPU throttling during training.

    On Windows (`win32`), calls `kernel32.SetThreadExecutionState(ES_CONTINUOUS |
    ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)` directly via ctypes and restores
    `ES_CONTINUOUS` on stop. On WSL2 Linux, spawns a hidden Windows `powershell.exe`
    sidecar over WSL interop bound to an open `stdin` pipe: if the training process
    exits (cleanly or via `SIGKILL`), EOF on `stdin` causes the sidecar to release
    the execution state and exit immediately.
    """

    def __init__(self, enabled: bool = True, refresh_s: float = 60.0) -> None:
        self.enabled = bool(enabled)
        self.refresh_s = max(5.0, float(refresh_s))
        self.mode: str = "off"
        self.active: bool = False
        self.error: str | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._atexit_registered = False

    def start(self) -> str:
        if not self.enabled or self.active:
            return self.mode
        if sys.platform == "win32":
            try:
                import ctypes
                import ctypes.wintypes as wt

                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.SetThreadExecutionState.argtypes = [wt.DWORD]
                kernel32.SetThreadExecutionState.restype = wt.DWORD
                prev = kernel32.SetThreadExecutionState(wt.DWORD(_ES_AWAKE_FLAGS))
                if prev != 0:
                    self.active = True
                    self.mode = "win32"
                    self._register_atexit()
                else:
                    self.error = "SetThreadExecutionState returned 0"
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
            return self.mode

        if is_wsl_linux():
            cmd = _build_wsl_keep_awake_cmd()
            if not cmd:
                self.error = "no Windows keep-awake interop binary (python.exe/powershell.exe) found"
                return self.mode
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                ready_line = ""
                if proc.stdout is not None:
                    try:
                        rlist, _, _ = select.select([proc.stdout], [], [], 5.0)
                        if rlist:
                            ready_line = proc.stdout.readline().decode("utf-8", errors="ignore").strip()
                    except Exception:
                        ready_line = proc.stdout.readline().decode("utf-8", errors="ignore").strip()
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                if ready_line == "OK" and proc.poll() is None:
                    self._proc = proc
                    self.active = True
                    self.mode = "wsl2-win32"
                    self._register_atexit()
                else:
                    self.error = f"sidecar handshake failed ({ready_line!r}, rc={proc.poll()})"
                    try:
                        if proc.stdin is not None:
                            proc.stdin.close()
                        proc.wait(timeout=1.5)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
            return self.mode

        self.mode = "off"
        return self.mode

    def _register_atexit(self) -> None:
        if not self._atexit_registered:
            atexit.register(self.stop)
            self._atexit_registered = True

    def stop(self) -> None:
        was_active = self.active
        self.active = False
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            self.mode = "off"
            return

        if was_active and sys.platform == "win32":
            try:
                import ctypes
                import ctypes.wintypes as wt

                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.SetThreadExecutionState.argtypes = [wt.DWORD]
                kernel32.SetThreadExecutionState.restype = wt.DWORD
                kernel32.SetThreadExecutionState(wt.DWORD(_ES_CONTINUOUS))
            except Exception:
                pass
        self.mode = "off"

    def ensure_alive(self) -> bool:
        """Restart the WSL2 Win32 keep-awake sidecar if it exited unexpectedly."""
        if not self.enabled or self.mode != "wsl2-win32":
            return False
        proc = self._proc
        if proc is None or proc.poll() is None:
            return False
        self.stop()
        self.start()
        return bool(self.active)

    def __enter__(self) -> "TrainingKeepAwake":
        self.start()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.stop()


def _parse_float_field(val: str) -> float | None:
    s = val.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "NOT SUPPORTED", "[NOT SUPPORTED]"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_bool_flag(val: str) -> bool:
    return val.strip().lower() in ("active", "true", "1", "yes")


def query_gpu_power_telemetry(timeout_s: float = 0.5) -> dict[str, Any] | None:
    """Query `nvidia-smi` for GPU power draw, power limit, temperature, utilization, and clocks."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=power.draw,power.limit,temperature.gpu,utilization.gpu,clocks.sm,"
                "clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=float(timeout_s),
        )
    except Exception:
        return None
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    if not lines:
        return None
    parts = [p.strip() for p in lines[0].split(",")]
    if len(parts) < 5:
        return None
    power_w = _parse_float_field(parts[0])
    limit_w = _parse_float_field(parts[1])
    temp_c = _parse_float_field(parts[2])
    util_pct = _parse_float_field(parts[3])
    sm_mhz = _parse_float_field(parts[4])
    sw_power_cap = _parse_bool_flag(parts[5]) if len(parts) > 5 else False
    hw_thermal = _parse_bool_flag(parts[6]) if len(parts) > 6 else False
    if power_w is None or temp_c is None:
        return None
    return {
        "power_w": power_w,
        "limit_w": limit_w,
        "temp_c": temp_c,
        "util_pct": util_pct,
        "sm_mhz": sm_mhz,
        "sw_power_cap": sw_power_cap,
        "hw_thermal": hw_thermal,
    }


class GpuPowerWatchdog:
    """Rate-limited GPU power/thermal sampler detecting Modern Standby 30W TGP clamping."""

    def __init__(
        self,
        interval_s: float = 30.0,
        low_power_w: float = 50.0,
        busy_util_pct: float = 70.0,
        timeout_s: float = 0.5,
        thermal_guard_c: float = 0.0,
        thermal_resume_c: float = 77.0,
        thermal_max_wait_s: float = 25.0,
        hot_interval_s: float = 5.0,
    ) -> None:
        self.interval_s = max(1.0, float(interval_s))
        self.low_power_w = float(low_power_w)
        self.busy_util_pct = float(busy_util_pct)
        self.timeout_s = float(timeout_s)
        self.thermal_guard_c = float(thermal_guard_c)
        self.thermal_resume_c = float(thermal_resume_c)
        self.thermal_max_wait_s = max(0.0, float(thermal_max_wait_s))
        self.hot_interval_s = max(1.0, float(hot_interval_s))
        self._last_sample_t: float = -1e18
        self.last: dict[str, Any] | None = None
        self.low_power_hits: int = 0

    def _record_sample(self, tel: dict[str, Any]) -> dict[str, Any]:
        util = tel.get("util_pct")
        throttled = bool(
            util is not None and util >= self.busy_util_pct and float(tel["power_w"]) < self.low_power_w
        )
        tel["throttled"] = throttled
        if throttled:
            self.low_power_hits += 1
        else:
            self.low_power_hits = 0
        self.last = tel
        return tel

    def maybe_sample(self, now: float | None = None) -> dict[str, Any] | None:
        """Query GPU telemetry if `interval_s` elapsed; returns fresh sample or None."""
        cur_t = time.monotonic() if now is None else float(now)
        eff_interval = self.interval_s
        if self.thermal_guard_c > 0.0:
            eff_interval = min(self.interval_s, self.hot_interval_s)
        if (cur_t - self._last_sample_t) < eff_interval:
            return None
        self._last_sample_t = cur_t
        tel = query_gpu_power_telemetry(timeout_s=self.timeout_s)
        if tel is None:
            return None
        return self._record_sample(tel)

    def maybe_cooldown(
        self,
        tel: dict[str, Any] | None,
        *,
        sync_fn: Callable[[], None] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        query_fn: Callable[[], dict[str, Any] | None] | None = None,
        mono_fn: Callable[[], float] = time.monotonic,
    ) -> tuple[float, float | None]:
        """Pause briefly when `temp_c >= thermal_guard_c` to prevent laptop 85C -> 29W power latch."""
        if (
            self.thermal_guard_c <= 0.0
            or self.thermal_max_wait_s <= 0.0
            or tel is None
            or float(tel["temp_c"]) < self.thermal_guard_c
        ):
            return 0.0, None
        target_c = min(self.thermal_resume_c, self.thermal_guard_c - 2.0)
        if sync_fn is not None:
            sync_fn()
        poller = query_fn if query_fn is not None else (lambda: query_gpu_power_telemetry(timeout_s=self.timeout_s))
        waited = 0.0
        last_temp: float | None = float(tel["temp_c"])
        while waited < self.thermal_max_wait_s:
            dt = min(2.0, self.thermal_max_wait_s - waited)
            if dt <= 0.0:
                break
            sleep_fn(dt)
            waited += dt
            fresh = poller()
            if fresh is not None:
                self._record_sample(fresh)
                self._last_sample_t = mono_fn()
                last_temp = float(fresh["temp_c"])
                if last_temp <= target_c:
                    break
        return waited, last_temp

    def format_perf_tag(self) -> str:
        """Format compact `[PERF]` suffix such as `' gpu=78W/81C'`."""
        if not self.last:
            return ""
        pw = float(self.last["power_w"])
        tc = float(self.last["temp_c"])
        suffix = "[LOW-PWR!]" if self.last.get("throttled") else ""
        return f" gpu={pw:.0f}W/{tc:.0f}C{suffix}"
