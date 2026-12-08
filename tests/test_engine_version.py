"""The epoch literal has exactly one home: slay_next/engine_version.py.

Why this test exists: the trainer drifted to "fidelity36-act4-heart-epoch2" while the
engine moved to epoch 5, so checkpoints were stamped with an epoch they did not
simulate, and AGENTS.md pointed at a file that was not the live pipeline. Any future
re-typed literal has to fail here, not in a comparison table six weeks later.
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sts_rust_engine as eng  # noqa: E402

from slay_next.engine_version import (  # noqa: E402
    SIM_VERSION,
    SUPERSEDED_EPOCHS,
    assert_engine_matches,
    engine_version,
    is_superseded,
)


def test_loaded_engine_reports_the_pinned_epoch():
    assert engine_version() == SIM_VERSION == eng.SIM_VERSION


def test_assert_engine_matches_returns_the_marker_on_a_matching_engine():
    assert assert_engine_matches("test") == SIM_VERSION


def test_assert_engine_matches_names_the_epoch_and_the_where(monkeypatch):
    monkeypatch.setattr(eng, "SIM_VERSION", "fidelity38-act4-heart-epoch4")
    with pytest.raises(SystemExit) as exc:
        assert_engine_matches("train_coevolution")
    msg = str(exc.value)
    assert "train_coevolution" in msg
    assert SIM_VERSION in msg
    assert "fidelity38-act4-heart-epoch4" in msg


def test_superseded_covers_the_epochs_we_actually_shipped():
    for epoch in ("fidelity36-act4-heart-epoch2", "fidelity38-act4-heart-epoch4"):
        assert is_superseded(epoch) is True
    # fidelity37-any is a prefix rule (37 had several tags), not a literal tag.
    assert is_superseded("fidelity37-any") is True
    assert is_superseded("fidelity37-rollout-epoch3") is True


def test_current_and_unknown_epochs_are_not_superseded():
    assert is_superseded(SIM_VERSION) is False
    assert is_superseded("") is False
    assert is_superseded("fidelity99-made-up") is False


def test_superseded_list_never_contains_the_live_epoch():
    assert SIM_VERSION not in SUPERSEDED_EPOCHS


def test_retired_trainers_removed_from_active_training_package():
    """Retired legacy trainers must not linger inside slay_next/training/."""
    for script_name in ("train_long_run.py", "train_macro.py", "train_slaynext.py"):
        assert not (ROOT / "slay_next" / "training" / script_name).exists(), (
            f"Legacy trainer {script_name} should stay removed/archived outside slay_next/training/"
        )
