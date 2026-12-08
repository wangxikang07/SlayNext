"""Wave 3A tests: GPU Infer Server parent-PID watchdog and real_gate.py wiring."""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from scripts import gpu_infer_server
from scripts.gpu_infer_server import _ParentPidWatchdog


ROOT = Path(__file__).resolve().parents[1]


def test_parent_pid_watchdog_tracks_real_subprocess_lifecycle() -> None:
    """Watchdog must stay quiet while parent lives (no CTRL_C_EVENT kill) and fire once it exits."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
    stop_ev = threading.Event()
    wd = _ParentPidWatchdog(proc.pid, stop_ev.set, poll_s=0.1)
    try:
        t = wd.start()
        assert t is not None
        time.sleep(0.5)
        assert proc.poll() is None, "watchdog must NOT terminate parent process (no os.kill(pid, 0) on Win32)"
        assert not stop_ev.is_set(), "watchdog fired prematurely while parent was still alive"

        proc.terminate()
        proc.wait(timeout=5)
        assert stop_ev.wait(timeout=2.5), "watchdog did not trigger stop_ev within 2.5s after parent exited"
    finally:
        wd.stop(timeout=2.0)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


@pytest.mark.parametrize("bad_pid", [0, -1, -42])
def test_parent_pid_watchdog_disabled_for_non_positive_pid(bad_pid: int) -> None:
    fired = threading.Event()
    wd = _ParentPidWatchdog(bad_pid, fired.set, poll_s=0.05)
    assert wd.start() is None
    wd.run()
    assert not fired.is_set()


def test_main_parent_pid_zero_disables_watchdog_and_runs_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """--parent-pid 0 must not start _ParentPidWatchdog and must allow normal server lifecycle."""
    watchdog_started = False

    class _FailIfStartedWatchdog:
        def __init__(self, *args, **kwargs) -> None:
            nonlocal watchdog_started
            watchdog_started = True

        def start(self):
            raise AssertionError("watchdog must not start when --parent-pid 0")

        def stop(self, timeout=None):
            pass

    class _FakeServer:
        def __init__(self, **kwargs) -> None:
            self.backend_label = "fake:cpu"
            self.model_sha = "deadbeef"
            self.max_batch = 8
            self.shutdown_requested = threading.Event()
            self.started = False
            self.stopped = False

        def start(self) -> int:
            self.started = True
            # Request normal shutdown immediately after READY
            threading.Timer(0.05, self.shutdown_requested.set).start()
            return 12345

        def stats(self) -> dict[str, float]:
            return {
                "reqs": 0.0,
                "batches": 0.0,
                "frames": 0.0,
                "errors": 0.0,
                "avg_batch": 0.0,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
            }

        def stop(self) -> None:
            self.stopped = True

    fake_instances: list[_FakeServer] = []

    def _make_fake(**kwargs) -> _FakeServer:
        inst = _FakeServer(**kwargs)
        fake_instances.append(inst)
        return inst

    monkeypatch.setattr(gpu_infer_server, "_ParentPidWatchdog", _FailIfStartedWatchdog)
    monkeypatch.setattr(gpu_infer_server, "GpuInferServer", _make_fake)

    rc = gpu_infer_server.main(["--ckpt", "dummy.pt", "--parent-pid", "0"])
    assert rc == 0
    assert not watchdog_started
    assert len(fake_instances) == 1
    assert fake_instances[0].started
    assert fake_instances[0].stopped


def test_main_parent_pid_triggers_clean_server_shutdown(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """main() with --parent-pid > 0 shuts down cleanly when the parent process exits."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])

    class _FakeServer:
        def __init__(self, **kwargs) -> None:
            self.backend_label = "fake:cpu"
            self.model_sha = "cafebabe"
            self.max_batch = 8
            self.shutdown_requested = threading.Event()
            self.stopped = False

        def start(self) -> int:
            return 23456

        def stats(self) -> dict[str, float]:
            return {
                "reqs": 1.0,
                "batches": 1.0,
                "frames": 1.0,
                "errors": 0.0,
                "avg_batch": 1.0,
                "p50_ms": 0.1,
                "p95_ms": 0.1,
                "p99_ms": 0.1,
            }

        def stop(self) -> None:
            self.stopped = True

    fake_instances: list[_FakeServer] = []

    def _make_fake(**kwargs) -> _FakeServer:
        inst = _FakeServer(**kwargs)
        fake_instances.append(inst)
        return inst

    os_exit_calls: list[int] = []
    monkeypatch.setattr(gpu_infer_server, "GpuInferServer", _make_fake)
    monkeypatch.setattr(gpu_infer_server.os, "_exit", lambda code: os_exit_calls.append(code))

    def _kill_parent_soon() -> None:
        time.sleep(0.3)
        proc.terminate()
        proc.wait(timeout=5)

    killer = threading.Thread(target=_kill_parent_soon, daemon=True)
    killer.start()
    try:
        t0 = time.monotonic()
        rc = gpu_infer_server.main(["--ckpt", "dummy.pt", "--parent-pid", str(proc.pid)])
        elapsed = time.monotonic() - t0
    finally:
        killer.join(timeout=5)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    assert rc == 0
    assert elapsed < 4.0
    assert not os_exit_calls, "clean shutdown should finish well before 5s os._exit fallback"
    assert len(fake_instances) == 1
    assert fake_instances[0].stopped
    out = capsys.readouterr().out
    assert f"[GPU-SERVER] parent_pid={proc.pid} exited; initiating shutdown" in out
    assert "[GPU-SERVER] STOPPED" in out


def test_real_gate_srv_cmd_passes_parent_pid() -> None:
    """Verify scripts/real_gate.py passes --parent-pid str(os.getpid()) when launching gpu_infer_server.py."""
    src = (ROOT / "scripts" / "real_gate.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    srv_cmd_nodes: list[ast.List] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "srv_cmd" and isinstance(node.value, ast.List):
                    srv_cmd_nodes.append(node.value)

    assert len(srv_cmd_nodes) == 1, f"expected single srv_cmd list assignment, found {len(srv_cmd_nodes)}"
    elts = srv_cmd_nodes[0].elts

    str_literals = [e.value for e in elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    assert "--parent-pid" in str_literals

    idx = next(
        i for i, e in enumerate(elts) if isinstance(e, ast.Constant) and e.value == "--parent-pid"
    )
    assert idx + 1 < len(elts), "--parent-pid must be followed by value in srv_cmd"
    val_dump = ast.dump(elts[idx + 1])
    assert "getpid" in val_dump, f"expected str(os.getpid()) after --parent-pid, got {val_dump}"


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 ctypes HANDLE verification")
def test_parent_pid_watchdog_win32_ctypes_and_access_denied() -> None:
    """Verify Win32 OpenProcess uses 64-bit HANDLE restype and treats ERROR_ACCESS_DENIED (5) as alive."""
    import ctypes
    from ctypes import wintypes

    # Live elevated/system PID=4 triggers ERROR_ACCESS_DENIED (5), never parent-exit callback
    fired = threading.Event()
    wd_sys = _ParentPidWatchdog(4, fired.set, poll_s=0.05)
    wd_sys.start()
    time.sleep(0.25)
    wd_sys.stop(timeout=2.0)
    assert not fired.is_set(), "ERROR_ACCESS_DENIED on live PID must not trigger shutdown"

    # Non-existent PID returns ERROR_INVALID_PARAMETER (87) -> immediately triggers callback
    fired_dead = threading.Event()
    wd_dead = _ParentPidWatchdog(99_999_992, fired_dead.set, poll_s=0.05)
    wd_dead.start()
    try:
        assert fired_dead.wait(timeout=1.0), "Non-existent PID must trigger shutdown"
    finally:
        wd_dead.stop(timeout=2.0)

    # Dedicated WinDLL kernel32 OpenProcess signature sanity
    from scripts.gpu_infer_server import _get_win32_kernel32

    k32 = _get_win32_kernel32()
    assert k32.OpenProcess.restype == wintypes.HANDLE
    assert k32.WaitForSingleObject.restype == wintypes.DWORD
    assert k32.CloseHandle.restype == wintypes.BOOL
