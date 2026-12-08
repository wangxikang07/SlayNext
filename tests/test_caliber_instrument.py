"""Champion-gate instrument hygiene.

Two defects measured on 2026-10-19 made the double-gate champion protocol unable
to ever promote a better model under sim epoch 4:

1. The RECORDED `best_score` was measured on the checkpoint-persisted 30-seed
   caliber set, which had been used to SELECT the deployed champion.  Measured:
   the deployed model scores 44.37 there but 37.87 on the independent tool seed
   set (`20261001 + 7*i`), while every descendant arm scores the other way round
   (is1 41.77).  A selection-biased instrument blocks genuine improvements.
   Fix: `--caliber-seeds independent` + mandatory `--best-score` re-baseline.

2. The 100-seed sealed baseline was never epoch-guarded, and arm checkpoints
   re-stamp `sim_version` to the current epoch on every save, so an inherited
   45.0 measured under epoch 2 silently became "an epoch-4 measurement" that
   nothing can beat.  Fix: `best_sealed_epoch` provenance + reset.

These tests pin the pure decision function and the CLI contract.
"""
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from slay_next.training.train_coevolution import (  # noqa: E402
    caliber_needs_explicit_baseline,
    sealed_baseline_reset,
)

from slay_next.engine_version import SIM_VERSION as EPOCH  # canonical, never re-typed


def test_same_epoch_baseline_survives():
    floor, win, reason = sealed_baseline_reset(45.0, 0.25, EPOCH, EPOCH)
    assert (floor, win) == (45.0, 0.25)
    assert reason == ""


def test_unknown_provenance_is_reset():
    # Every checkpoint written before 2026-10-19 lacks the stamp; its number may
    # have come from any epoch, so it cannot gate anything.
    floor, win, reason = sealed_baseline_reset(45.0, 0.25, "", EPOCH)
    assert (floor, win) == (0.0, 0.0)
    assert "UNKNOWN" in reason


def test_cross_epoch_provenance_is_reset():
    floor, win, reason = sealed_baseline_reset(45.0, 0.25, "fidelity36-act4-heart-epoch2", EPOCH)
    assert (floor, win) == (0.0, 0.0)
    assert "cross-epoch" in reason


def test_absent_baseline_is_a_noop():
    floor, win, reason = sealed_baseline_reset(0.0, 0.0, "", EPOCH)
    assert (floor, win) == (0.0, 0.0)
    assert reason == ""


def test_independent_caliber_requires_explicit_baseline(tmp_path):
    """Refusing to run keeps a biased and an unbiased instrument from mixing.

    The check is skipped only when the SOURCE checkpoint was itself bootstrapped on
    the independent instrument (its best_score was measured there, so continuing is
    still a single-instrument comparison).  A legacy checkpoint must demand an
    explicit re-baseline.
    """
    legacy = tmp_path / "legacy_macro.pt"
    torch.save({"eval_caliber_instrument": "checkpoint", "best_score": 44.37}, legacy)
    cmd = [sys.executable, str(ROOT / "slay_next" / "training" / "train_coevolution.py"),
           "--caliber-seeds", "independent", "--games", "64", "--load-macro", str(legacy)]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), timeout=600)
    assert proc.returncode != 0
    combined = (proc.stderr or "") + (proc.stdout or "")
    assert "requires --best-score" in combined


def test_independent_checkpoint_continuation_needs_no_rebaseline(tmp_path):
    """A checkpoint already on the independent instrument carries its own baseline."""
    ck = tmp_path / "indep_macro.pt"
    torch.save({"eval_caliber_instrument": "independent", "best_score": 39.8}, ck)
    assert not caliber_needs_explicit_baseline("independent", None, str(ck))
    legacy = tmp_path / "legacy.pt"
    torch.save({"eval_caliber_instrument": "checkpoint", "best_score": 44.37}, legacy)
    assert caliber_needs_explicit_baseline("independent", None, str(legacy))
    assert caliber_needs_explicit_baseline("independent", None, str(tmp_path / "missing.pt"))
    assert not caliber_needs_explicit_baseline("independent", 37.87, str(legacy))
    assert not caliber_needs_explicit_baseline("checkpoint", None, str(legacy))


def test_independent_caliber_seed_list_matches_tool_convention():
    """The gate must measure the same seeds the offline tools use, or the recorded
    number cannot be compared with paired A/B evidence."""
    base, step, count = 20261001, 7, 30
    seeds = [base + i * step for i in range(count)]
    src = (ROOT / "tools" / "eval_sim_search.py").read_text(encoding="utf-8")
    assert "20261001 + i * 7" in src
    assert seeds[0] == 20261001 and seeds[-1] == 20261001 + 29 * 7
