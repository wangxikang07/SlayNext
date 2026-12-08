"""Tests for scripts/jobrun.py -- the supervisor that decides whether a training
job is alive. These cover the pure logic (no WMI, no real processes)."""
import importlib.util
import json
import os
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("jobrun", ROOT / "scripts" / "jobrun.py")
jobrun = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jobrun)


def test_fmt_age_buckets():
    assert jobrun.fmt_age(None) == "-"
    assert jobrun.fmt_age(5) == "5s"
    assert jobrun.fmt_age(120) == "2m"
    assert jobrun.fmt_age(7200) == "2h00m"


def test_age_s_handles_missing():
    assert jobrun.age_s(None) is None
    assert jobrun.age_s(time.time() - 10) == pytest.approx(10, abs=1)


def test_normalize_bare_sh_becomes_bash():
    cmd = jobrun.normalize(["scratch/chain_vol6.sh"])
    assert cmd[0] == jobrun.BASH
    assert cmd[1].endswith("chain_vol6.sh")


def test_normalize_leaves_argv_alone():
    cmd = ["python", "-c", "print(1)"]
    assert jobrun.normalize(cmd) == cmd


def test_last_line_skips_trailing_blank(tmp_path):
    p = tmp_path / "x.log"
    p.write_text("a\n\nb\n\n", encoding="utf-8")
    assert jobrun.last_line(p) == "b"
    assert jobrun.last_line(tmp_path / "missing.log") == ""


def test_lock_is_exclusive(tmp_path, monkeypatch):
    monkeypatch.setattr(jobrun, "LOCKS", tmp_path)
    a = jobrun.ClassLock("train")
    b = jobrun.ClassLock("train")
    assert a.try_acquire("job-a") is True
    assert b.try_acquire("job-b") is False
    a.release()
    assert b.try_acquire("job-b") is True
    b.release()


def test_dead_lock_is_stolen_after_stale_window(tmp_path, monkeypatch):
    monkeypatch.setattr(jobrun, "LOCKS", tmp_path)
    lock = jobrun.ClassLock("train")
    lock.path.write_text(json.dumps({"owner": "ghost", "pid": 999999}), encoding="utf-8")
    old = time.time() - jobrun.STALE_S - 10
    os.utime(lock.path, (old, old))
    assert lock.try_acquire("me") is True
    assert json.loads(lock.path.read_text(encoding="utf-8"))["owner"] == "me"


def test_live_lock_is_not_stolen(tmp_path, monkeypatch):
    monkeypatch.setattr(jobrun, "LOCKS", tmp_path)
    monkeypatch.setattr(jobrun, "pid_alive", lambda pid: True)
    lock = jobrun.ClassLock("train")
    lock.path.write_text(json.dumps({"owner": "other", "pid": os.getpid()}), encoding="utf-8")
    old = time.time() - jobrun.STALE_S - 10
    os.utime(lock.path, (old, old))
    assert lock.try_acquire("me") is False
    assert json.loads(lock.path.read_text(encoding="utf-8"))["owner"] == "other"


def test_record_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(jobrun, "STATE", tmp_path)
    monkeypatch.setattr(jobrun, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(jobrun, "LOCKS", tmp_path / "locks")
    jobrun.save({"name": "j1", "state": "running", "rc": None})
    assert jobrun.load("j1")["state"] == "running"
    assert jobrun.load("nope") == {}


def test_health_marks_stalled_and_waiting(tmp_path, monkeypatch, capsys):
    scratch = tmp_path / "scratch"
    (scratch / "volx").mkdir(parents=True)
    root = tmp_path
    monkeypatch.setattr(jobrun, "ROOT", root)
    stale = scratch / "volx" / "c1.log"
    stale.write_text("boom\n", encoding="utf-8")
    old = time.time() - jobrun.LOG_STALL_S - 60
    os.utime(stale, (old, old))
    waiting = scratch / "volx" / "chain.log"
    waiting.write_text("waiting for vol4\n", encoding="utf-8")
    os.utime(waiting, (old, old))
    jobrun.cmd_health(type("A", (), {})())
    out = capsys.readouterr().out
    assert "STALLED" in out and "waiting" in out
    assert "1 stalled log(s)" in out


def test_health_retires_logs_of_earlier_stages(tmp_path, monkeypatch, capsys):
    """c1.log stops growing once the chain moves to c2 -- that is not a stall.

    Before this, every completed block left a permanent STALLED row and the one
    row that mattered drowned in it.
    """
    scratch = tmp_path / "scratch"
    d = scratch / "vol4"
    d.mkdir(parents=True)
    monkeypatch.setattr(jobrun, "ROOT", tmp_path)
    old = time.time() - jobrun.LOG_STALL_S - 600
    for name in ("c1.log", "eval_c1.log"):
        p = d / name
        p.write_text("[VOL4] done\n", encoding="utf-8")
        os.utime(p, (old, old))
    (d / "chain.log").write_text(
        "[VOL4] === eval c1 start 17:15:33 ===\n"
        "[VOL4] === train c2 start 17:31:57 from c1 ===\n", encoding="utf-8")
    os.utime(d / "chain.log", (old, old))       # chain log only moves at boundaries
    (d / "c2.log").write_text("[STEP 64/5000]\n", encoding="utf-8")
    jobrun.cmd_health(type("A", (), {})())
    out = capsys.readouterr().out
    assert "0 stalled log(s)" in out
    assert out.count("retired") == 2
    assert "ok" in out                      # c2 is the live stage, chain.log rides along
