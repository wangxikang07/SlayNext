"""Pytest suite for Step 2F combat transition & candidate-mask parity invariants."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.transition_parity_audit import audit_transitions  # noqa: E402


def test_combat_transition_and_mask_parity() -> None:
    stats = audit_transitions(n_fights=8, seed=202611)
    assert stats["fights"] == 8
    assert stats["steps"] > 0
