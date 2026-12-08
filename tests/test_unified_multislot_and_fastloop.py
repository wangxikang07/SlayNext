"""Regression tests for 7+ monster slots in UnifiedEncoder, ORT thread bounds, FastLoopPatch defaults, and fixed-seed worker pool."""

from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def test_parallel_real_run_fixed_seeds_never_spawn_unseeded_workers(tmp_path: Path, monkeypatch) -> None:
    from scripts import parallel_real_run as prr

    launched: list[tuple[int, str | None]] = []

    class FakeWorker:
        def __init__(self, idx: int):
            self.idx = idx
            self.current_seed = None
            self._alive = False
            self._runs_to_emit: list[dict] = []

        def launch(self, seed: str | None = None):
            self.current_seed = str(seed).strip() if seed is not None else None
            self._alive = True
            launched.append((self.idx, self.current_seed))
            if self.idx == 1 and self.current_seed == "101":
                self._runs_to_emit.append({
                    "filepath": str(tmp_path / "r1.run"),
                    "floor": 16,
                    "victory": False,
                    "killed_by": "Hexaghost",
                    "score": 100,
                    "deck_size": 15,
                    "relic_count": 2,
                    "seed_played": "101",
                    "chose_seed": True,
                })

        def new_run_files(self):
            if self._runs_to_emit:
                out = list(self._runs_to_emit)
                self._runs_to_emit.clear()
                self._alive = False
                return [x["filepath"] for x in out]
            if self.idx == 2 and self._alive:
                self._alive = False
                return [str(tmp_path / "r2.run")]
            return []

        def alive(self) -> bool:
            return self._alive

        def stop(self):
            self._alive = False

    def fake_parse(path: str):
        seed = "101" if "r1" in path else "202"
        return {
            "filepath": path,
            "time": "15:00:00",
            "floor": 51 if seed == "202" else 16,
            "victory": seed == "202",
            "killed_by": None if seed == "202" else "Hexaghost",
            "score": 700 if seed == "202" else 100,
            "deck_size": 20,
            "relic_count": 4,
            "seed_played": seed,
            "chose_seed": True,
        }

    monkeypatch.setattr(prr, "_prevent_sleep", lambda: None)
    monkeypatch.setattr(prr, "_allow_sleep", lambda: None)
    monkeypatch.setattr(prr, "setup_all", lambda n: [str(tmp_path)] * n)
    monkeypatch.setattr(prr, "Worker", FakeWorker)
    monkeypatch.setattr(prr, "_parse_run", fake_parse)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    out = prr.main(total_runs=2, max_timeout_s=10, n_parallel=4, seeds=["101", "202"])
    assert len(out) == 2
    assert launched == [(1, "101"), (2, "202")]
    assert all(seed is not None for _, seed in launched)


def test_java_mod_fastloop_and_ort_options_present() -> None:
    fast_src = (ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai" / "FastLoopPatch.java").read_text(encoding="utf-8")
    assert "stsai.fast_ticks" in fast_src
    assert "stsai.render_every" in fast_src
    assert "config.backgroundFPS = FAST_FPS" in fast_src

    uni_src = (ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai" / "UnifiedInference.java").read_text(encoding="utf-8")
    assert "createOrtSessionOptions" in uni_src
    for fname in ("ONNXInference.java", "MacroInference.java", "MacroCriticInference.java"):
        src = (ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai" / fname).read_text(encoding="utf-8")
        assert "UnifiedInference.createOrtSessionOptions(1)" in src
