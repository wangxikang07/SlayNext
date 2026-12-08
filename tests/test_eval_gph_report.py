"""The speed instrument has to be checkable, or a "speedup" is a feeling.

memo section 8.2 S6: every speed change must be judged at fixed wall clock, which
means the eval has to report games/hour and store the wall time next to the floor.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
if not Path(PY).is_file():
    PY = sys.executable


def test_report_gph_prints_and_stores_throughput(tmp_path):
    dump = tmp_path / "gph.json"
    cmd = [PY, str(ROOT / "tools" / "eval_sim_search.py"),
           "--games", "2", "--mode", "pure", "--workers", "1",
           "--macro-path", str(ROOT / "scratch" / "ep12" / "latest_macro.pt"),
           "--battle-path", str(ROOT / "scratch" / "ep12" / "latest_battle.pt"),
           "--report-gph", "--dump", str(dump)]
    if not (ROOT / "scratch" / "ep12" / "latest_macro.pt").is_file():
        import pytest
        pytest.skip("no ep12 checkpoint on this machine")
    # Capture BYTES: the tool prints emoji, and the default cp936 decode leaves
    # stdout as None instead of failing loudly (which is how this test first broke).
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, timeout=300)
    out = r.stdout.decode("utf-8", "replace")
    err = r.stderr.decode("utf-8", "replace")
    assert r.returncode == 0, err[-2000:]
    assert "[GPH]" in out
    d = json.load(open(dump, encoding="utf-8"))
    assert d["workers"] == 1
    assert d["wall_s"] > 0
    assert d["games_per_hour"] > 0
