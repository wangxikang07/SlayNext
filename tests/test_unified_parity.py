"""Lockstep Java <-> Rust Epoch 8 parity tests."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.lockstep_parity_audit import run_audit


def test_unified_java_rust_lockstep_parity() -> None:
    int_mm, max_diff = run_audit(n_combat=15, n_maps=10, seed=101)
    assert int_mm == 0
    assert max_diff < 1e-4
