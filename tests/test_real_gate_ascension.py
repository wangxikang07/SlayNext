"""Unit tests for Steam Ascension injection and --seed-offset forwarding."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.parallel_real_run as prr
import scripts.real_gate as rg


def test_worker_launch_ascension_flags(monkeypatch, tmp_path):
    monkeypatch.setattr(prr, "INST_ROOT", str(tmp_path))
    monkeypatch.setattr(prr, "_quarantine", lambda d: None)
    monkeypatch.delenv("STSAI_ASCENSION", raising=False)

    launched_cmds = []

    class DummyProc:
        pid = 12345

    def fake_popen(cmd, **kwargs):
        launched_cmds.append(list(cmd))
        return DummyProc()

    monkeypatch.setattr(prr.subprocess, "Popen", fake_popen)

    w = prr.Worker(1)
    os.makedirs(w.dir, exist_ok=True)
    w.launch(seed="ABC123")
    assert not any(arg.startswith("-Dstsai.ascension=") for arg in launched_cmds[-1])
    assert "-Dstsai.seed=ABC123" in launched_cmds[-1]

    w.launch(seed="ABC123", ascension=0)
    assert not any(arg.startswith("-Dstsai.ascension=") for arg in launched_cmds[-1])

    w.launch(seed="ABC123", ascension=10)
    assert "-Dstsai.ascension=10" in launched_cmds[-1]

    monkeypatch.setenv("STSAI_ASCENSION", "17")
    w.launch(seed="ABC123")
    assert "-Dstsai.ascension=17" in launched_cmds[-1]

    with pytest.raises(ValueError):
        w.launch(seed="ABC123", ascension=21)
    with pytest.raises(ValueError):
        w.launch(seed="ABC123", ascension=-1)


def test_resolve_baseline_marks_non_a0_not_comparable():
    ident = {
        "onnx_sha": rg.BASELINE_FIXED_SEED["onnx_sha"],
        "macro_onnx_sha": rg.BASELINE_FIXED_SEED["macro_onnx_sha"],
        "sim_version": rg.BASELINE_FIXED_SEED["sim_version"],
    }
    base, meta = rg.resolve_baseline(fixed_seeds=False, identity=ident, ascension=10)
    assert meta["comparable"] is False
    assert any("ascension 10" in r for r in meta["reasons"])

    # Even with explicit matching fixed seeds & identity, A0 baseline is NOT comparable at A>0.
    base_fs, meta_fs = rg.resolve_baseline(
        fixed_seeds=True,
        identity=ident,
        seeds_path="data/gate_seeds_50_ep5c.json",
        ascension=5,
    )
    assert base_fs["tag"] == rg.BASELINE_FIXED_SEED["tag"]
    assert meta_fs["comparable"] is False
    assert any("ascension 5" in r for r in meta_fs["reasons"])

    # Explicit --baseline-floor overrides and is comparable.
    base_exp, meta_exp = rg.resolve_baseline(
        floor=31.5,
        boss=0.80,
        tag="a10-cal",
        fixed_seeds=True,
        identity=ident,
        ascension=10,
    )
    assert meta_exp["comparable"] is True
    assert base_exp["avg_floor"] == pytest.approx(31.5)


def test_real_gate_dual_seed_offset_and_ascension_history(monkeypatch, tmp_path):
    seeds = [f"SEED_{i:02d}" for i in range(50)]
    seeds_file = tmp_path / "seeds50.json"
    seeds_file.write_text(json.dumps({"seeds": seeds}), encoding="utf-8")

    hist_file = tmp_path / "real_gate_history.json"
    monkeypatch.setattr(rg, "HISTORY", str(hist_file))
    monkeypatch.delenv("STSAI_ASCENSION", raising=False)

    seen_calls = []

    def _metrics(seed_list, floor):
        return {
            "n": len(seed_list),
            "avg_floor": float(floor),
            "floor_sd": 1.0,
            "floor_se": 0.5,
            "boss_reach": 1.0,
            "act1_reach": 1.0,
            "act1_clear": 1.0,
            "act2_reach": 1.0,
            "act2_clear": 0.5,
            "win_rate": 0.0,
            "max_floor": int(floor),
            "act_score": 2.0,
            "smiths": 1,
            "rests": 1,
            "upgraded_cards": 2,
            "total_cards": 15,
            "potion_runs": 1,
            "killers": {"TheChamp": 1},
            "seeds": list(seed_list),
            "seed_runs": {s: {"floor": floor, "act_score": 2} for s in seed_list},
        }

    def mock_run_batch(total, n_par, tag, mode, dry_run=False, quiet=False, timeout=None, seeds=None):
        seen_calls.append((mode, total, list(seeds), os.environ.get("STSAI_ASCENSION")))
        return _metrics(seeds, 36 if mode == "search" else 30)

    monkeypatch.setattr(rg, "run_batch", mock_run_batch)

    rc = rg.main([
        "--dual",
        "--seeds", str(seeds_file),
        "--seed-offset", "25",
        "--ascension", "12",
        "10", "2", "test-a12-offset",
    ])
    # A0 baseline (38.20 / 42.98) minus 0.5 vs 36 -> FAIL verdict -> rc=1, history recorded.
    assert rc in (0, 1)
    assert os.environ.get("STSAI_ASCENSION") is None

    expected_slice = seeds[25:30]
    assert len(seen_calls) == 2
    assert seen_calls[0] == ("search", 5, expected_slice, "12")
    assert seen_calls[1] == ("pure", 5, expected_slice, "12")

    entries = json.loads(hist_file.read_text(encoding="utf-8"))
    assert len(entries) == 2
    for entry in entries:
        assert entry["ascension"] == 12
        assert entry["seed_offset"] == 25
        assert entry["baseline_comparable"] is False
        assert any("ascension 12" in r for r in entry["baseline_not_comparable_reasons"])


def test_real_gate_seed_offset_bounds_and_dry_run(tmp_path):
    seeds = [f"S_{i}" for i in range(10)]
    seeds_file = tmp_path / "seeds10.txt"
    seeds_file.write_text("\n".join(seeds) + "\n", encoding="utf-8")

    assert rg.main(["--dual", "--dry-run", "--seeds", str(seeds_file), "--seed-offset", "5", "--ascension", "10", "6", "2", "dry"]) == 0
    assert rg.main(["--dual", "--dry-run", "--ascension", "21", "4", "2", "bad-asc"]) == 2
    assert rg.main(["--dual", "--dry-run", "--seed-offset", "-1", "4", "2", "bad-off"]) == 2

    with pytest.raises(ValueError, match="seed_offset=8"):
        rg.run_dual(6, 2, "too-short", dry_run=True, seeds_file=str(seeds_file), seed_offset=8)


def test_java_ascension_hooks_present():
    unlock_src = (ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai" / "STSAIUnlockPatch.java").read_text(
        encoding="utf-8"
    )
    assert "readAscensionOverride" in unlock_src
    assert 'System.getProperty("stsai.ascension")' in unlock_src
    assert 'System.getenv("STSAI_ASCENSION")' in unlock_src
    assert 'method = "isAscensionUnlocked"' in unlock_src
    assert 'method = "updateHitbox"' in unlock_src
    assert "maxAscensionLevel" in unlock_src

    bridge_src = (ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai" / "ModLifecycleBridge.java").read_text(
        encoding="utf-8"
    )
    assert "injectAscensionIfSpecified" in bridge_src
    assert "[STS-AI] Injected Ascension level: " in bridge_src


def test_parallel_main_zero_ascension_uses_single_arg_launch_and_overrides_env(monkeypatch, tmp_path):
    monkeypatch.setenv("STSAI_ASCENSION", "7")
    monkeypatch.setattr(prr, "setup_all", lambda n: [str(tmp_path)])
    monkeypatch.setattr(prr, "_prevent_sleep", lambda: None)
    monkeypatch.setattr(prr, "_allow_sleep", lambda: None)
    monkeypatch.setattr(prr.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        prr,
        "_parse_run",
        lambda p: {
            "filepath": p,
            "floor": 10,
            "victory": False,
            "killed_by": "Cultist",
            "score": 10,
            "deck_size": 10,
            "relic_count": 1,
            "seed_played": "S1",
            "chose_seed": True,
            "time": "00:00:00",
        },
    )

    seen_env = []

    class SingleArgWorker:
        def __init__(self, idx):
            self.idx = idx
            self.current_seed = None

        def launch(self, seed=None):
            seen_env.append((seed, os.environ.get("STSAI_ASCENSION")))

        def new_run_files(self):
            return ["run1.run"]

        def alive(self):
            return False

        def stop(self):
            pass

    monkeypatch.setattr(prr, "Worker", SingleArgWorker)
    done = prr.main(1, 30, 1, seeds=["S1"], ascension=0)
    assert len(done) == 1
    assert seen_env == [("S1", "0")]
    assert os.environ.get("STSAI_ASCENSION") == "7"
