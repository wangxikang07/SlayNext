"""Tests for `TrainingKeepAwake`, `GpuPowerWatchdog`, and `[SYS-PERF]` keep-awake banner."""
from __future__ import annotations

from pathlib import Path
import sys
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.training import sys_perf


def test_keep_awake_disabled_and_banner() -> None:
    ka = sys_perf.TrainingKeepAwake(enabled=False)
    assert ka.start() == "off"
    assert not ka.active
    ka.stop()

    banner = sys_perf.format_sys_perf_banner(
        {
            "topology": "wsl2-hyperv-20T",
            "affinity_mode": "auto",
            "affinity_mask": None,
            "priority_set": False,
            "eco_qos_disabled": False,
            "keep_awake": "wsl2-win32",
        }
    )
    assert "keep_awake=wsl2-win32" in banner


def test_keep_awake_win32_context_if_windows() -> None:
    ka = sys_perf.TrainingKeepAwake(enabled=True)
    with ka:
        if sys.platform == "win32":
            assert ka.mode == "win32"
            assert ka.active
        else:
            assert ka.mode in ("wsl2-win32", "off")
    assert not ka.active
    assert ka.mode == "off"


def test_keep_awake_wsl_sidecar_lifecycle_mocked() -> None:
    """Verify WSL2 stdin-bound sidecar spawns cleanly and exits cleanly on `stop()` EOF."""
    import subprocess

    dummy_ps = sys.executable
    real_popen = subprocess.Popen
    holder: list[subprocess.Popen[bytes]] = []

    def _fake_popen(_cmd, **_kwargs):
        proc = real_popen(
            [sys.executable, "-c", "import sys; print('OK', flush=True); sys.stdin.readline()"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        holder.append(proc)
        return proc

    with (
        mock.patch.object(sys_perf.sys, "platform", "linux"),
        mock.patch.object(sys_perf, "is_wsl_linux", return_value=True),
        mock.patch.object(sys_perf, "_build_wsl_keep_awake_cmd", return_value=[dummy_ps, "-c", "pass"]),
        mock.patch.object(sys_perf.select, "select", side_effect=lambda r, w, x, _t=None: (r, [], [])),
        mock.patch.object(sys_perf.subprocess, "Popen", side_effect=_fake_popen),
    ):
        ka = sys_perf.TrainingKeepAwake(enabled=True)
        mode = ka.start()
        assert mode == "wsl2-win32"
        assert ka.active
        assert len(holder) == 1
        assert holder[0].poll() is None
        ka.stop()
        assert not ka.active
        assert ka.mode == "off"
        assert holder[0].poll() == 0


def test_gpu_power_watchdog_detects_throttling_and_rate_limits() -> None:
    wd = sys_perf.GpuPowerWatchdog(interval_s=30.0, low_power_w=50.0, busy_util_pct=70.0)
    full_csv = "79.5, 140.0, 83, 98, 2505, Not Active, Not Active\n"
    throttled_csv = "29.8, 140.0, 66, 95, 1140, Active, Not Active\n"

    with mock.patch.object(sys_perf.subprocess, "check_output", return_value=full_csv):
        s1 = wd.maybe_sample(now=100.0)
        assert s1 is not None
        assert s1["throttled"] is False
        assert wd.format_perf_tag() == " gpu=80W/83C"
        # Rate-limited within 30s
        assert wd.maybe_sample(now=110.0) is None

    with mock.patch.object(sys_perf.subprocess, "check_output", return_value=throttled_csv):
        s2 = wd.maybe_sample(now=131.0)
        assert s2 is not None
        assert s2["throttled"] is True
        assert s2["sw_power_cap"] is True
        assert wd.low_power_hits == 1
        assert "[LOW-PWR!]" in wd.format_perf_tag()


def test_wsl_keep_awake_win32_script_typed_and_ensure_alive(monkeypatch) -> None:
    import subprocess

    assert "argtypes=[wt.DWORD]" in sys_perf._WSL_WIN_PY_KEEP_AWAKE
    assert "restype=wt.DWORD" in sys_perf._WSL_WIN_PY_KEEP_AWAKE
    if sys.platform == "win32":
        proc = subprocess.Popen(
            [sys.executable, "-u", "-c", sys_perf._WSL_WIN_PY_KEEP_AWAKE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None and proc.stdin is not None
        line = proc.stdout.readline().decode("utf-8", errors="ignore").strip()
        proc.stdin.close()
        rc = proc.wait(timeout=5.0)
        assert line == "OK" and rc == 0

    ka = sys_perf.TrainingKeepAwake(enabled=True)
    ka.mode = "wsl2-win32"
    ka.active = True

    class _DeadProc:
        def poll(self):
            return 1

    ka._proc = _DeadProc()  # type: ignore[assignment]
    calls = {"stop": 0, "start": 0}

    def _fake_stop():
        calls["stop"] += 1
        ka.active = False
        ka._proc = None
        ka.mode = "off"

    def _fake_start():
        calls["start"] += 1
        ka.active = True
        ka.mode = "wsl2-win32"
        return "wsl2-win32"

    monkeypatch.setattr(ka, "stop", _fake_stop)
    monkeypatch.setattr(ka, "start", _fake_start)
    assert ka.ensure_alive() is True
    assert calls == {"stop": 1, "start": 1}


def test_gpu_power_watchdog_thermal_guard_and_hot_polling() -> None:
    wd = sys_perf.GpuPowerWatchdog(
        interval_s=30.0,
        thermal_guard_c=82.0,
        thermal_resume_c=77.0,
        thermal_max_wait_s=10.0,
        hot_interval_s=10.0,
    )
    warm_csv = "72.0, 140.0, 80, 95, 2400, Not Active, Not Active\n"
    with mock.patch.object(sys_perf.subprocess, "check_output", return_value=warm_csv):
        s0 = wd.maybe_sample(now=100.0)
        assert s0 is not None
        # At 80C (>= 82-3=79C), hot_interval_s=10.0 applies: 105s skipped, 111s sampled
        assert wd.maybe_sample(now=105.0) is None
        s1 = wd.maybe_sample(now=111.0)
        assert s1 is not None

    # Below threshold -> zero-wait pass-through
    synced = {"n": 0}
    w0, c0 = wd.maybe_cooldown({"temp_c": 81.9, "power_w": 70.0, "util_pct": 90.0}, sync_fn=lambda: synced.__setitem__("n", synced["n"] + 1))
    assert (w0, c0) == (0.0, None) and synced["n"] == 0

    # At >= 82C -> sync_fn called once, stops early as soon as temp <= 77C
    temps = iter([80.0, 77.0])
    sleeps: list[float] = []
    w1, c1 = wd.maybe_cooldown(
        {"temp_c": 83.0, "power_w": 71.0, "util_pct": 95.0},
        sync_fn=lambda: synced.__setitem__("n", synced["n"] + 1),
        sleep_fn=lambda d: sleeps.append(d),
        query_fn=lambda: {"temp_c": next(temps), "power_w": 30.0, "util_pct": 5.0},
        mono_fn=lambda: 200.0,
    )
    assert synced["n"] == 1
    assert sleeps == [2.0, 2.0]
    assert w1 == 4.0 and c1 == 77.0

    # Remains hot -> caps wait cleanly at thermal_max_wait_s=10.0
    sleeps_cap: list[float] = []
    w2, c2 = wd.maybe_cooldown(
        {"temp_c": 84.0, "power_w": 72.0, "util_pct": 95.0},
        sleep_fn=lambda d: sleeps_cap.append(d),
        query_fn=lambda: {"temp_c": 81.0, "power_w": 25.0, "util_pct": 0.0},
        mono_fn=lambda: 300.0,
    )
    assert w2 == 10.0 and c2 == 81.0 and sum(sleeps_cap) == 10.0


def test_gpu_power_watchdog_stays_on_hot_interval_after_cooldown() -> None:
    """After cooldown drops temp well below guard, polling stays on `hot_interval_s` (<= 5s)."""
    wd = sys_perf.GpuPowerWatchdog(
        interval_s=30.0,
        thermal_guard_c=78.0,
        thermal_resume_c=72.0,
        thermal_max_wait_s=25.0,
    )
    assert wd.hot_interval_s == 5.0
    temps = iter([72.0])
    w, c = wd.maybe_cooldown(
        {"temp_c": 79.0, "power_w": 70.0, "util_pct": 95.0},
        sleep_fn=lambda _d: None,
        query_fn=lambda: {"temp_c": next(temps), "power_w": 25.0, "util_pct": 5.0},
        mono_fn=lambda: 200.0,
    )
    assert (w, c) == (2.0, 72.0)
    assert wd.last is not None and wd.last["temp_c"] == 72.0

    fresh_csv = "71.0, 115.0, 77, 96, 2460, Not Active, Not Active\n"
    with mock.patch.object(sys_perf.subprocess, "check_output", return_value=fresh_csv):
        assert wd.maybe_sample(now=204.0) is None
        s = wd.maybe_sample(now=205.5)
        assert s is not None and s["temp_c"] == 77.0
