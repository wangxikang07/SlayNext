"""The deck-potential gate: hysteresis, NaN handling, and report visibility.

Why this file exists: the deck potential phi(deck) = P(heart win | loadout) is a
fitted estimate, and a fitted estimate can drift to AUC ~= 0.5 (or below) once
the policy builds decks the champion pool does not cover. PBRS keeps the
episode total correct, but a below-chance potential still redistributes the
heart bounty along a WRONG axis. The measured case was the critic's aux head:
AUC 0.393 offline / 0.340 online, with the 4/4 winning decks scoring lowest.
The gate turns the shaping off in that state instead of training through it.

These tests pin the two properties that make the gate safe:
  * hysteresis (0.55 off / 0.60 on), so a hovering estimate cannot flap the
    objective every batch;
  * "no evidence, no change" -- a short window or a NaN AUC leaves the state
    alone, so an early batch cannot switch the reward off by accident.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from slay_next.training import train_coevolution as tc  # noqa: E402
from tools.run_report import summarize  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_gate():
    """Every test starts from the historical state (shaping on)."""
    saved = dict(tc._DECK_PHI_GATE)
    tc._DECK_PHI_GATE["on"] = True
    try:
        yield
    finally:
        tc._DECK_PHI_GATE.clear()
        tc._DECK_PHI_GATE.update(saved)


def test_gate_opens_off_below_055_and_only_reopens_at_060():
    assert tc.deck_phi_gate_update(0.58, 800) == (True, False)    # above off, below on
    assert tc.deck_phi_gate_update(0.40, 800) == (False, True)    # anti-information
    assert tc.deck_phi_gate_update(0.55, 800) == (False, False)   # exactly at off: stays off
    assert tc.deck_phi_gate_update(0.59, 800) == (False, False)   # recovered, not enough
    assert tc.deck_phi_gate_update(0.60, 800) == (True, True)     # hysteresis band cleared


def test_gate_ignores_windows_shorter_than_min_n():
    """A 50-deck window has an AUC standard error near 0.1: not evidence."""
    assert tc.deck_phi_gate_update(0.10, 50) == (True, False)
    tc._DECK_PHI_GATE["on"] = False
    assert tc.deck_phi_gate_update(0.99, 199) == (False, False)


def test_gate_ignores_nan_auc():
    """No heart wins (or none missing) in the window is not a verdict."""
    assert tc.deck_phi_gate_update(float("nan"), 800) == (True, False)
    tc._DECK_PHI_GATE["on"] = False
    assert tc.deck_phi_gate_update(float("nan"), 800) == (False, False)


def test_gate_defaults_to_off_so_old_runs_are_reproducible(tmp_path):
    """`off` must keep the exact historical reward: no flag, no gate."""
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "slay_next", "training", "config.py"),
               encoding="utf-8").read()
    assert 'add_argument("--macro-deck-phi-gate", default="off"' in src
    # the gate initialises ON, so "off" is a no-op on the shaping path
    assert tc._DECK_PHI_GATE["on"] is True


PHI_LINE = ("[PHI/deck 128/4000] P(heart|Act4) over last 640 entries | mean pred 0.0731 | "
            "realised 9.5% | AUC 0.612 | gate on\n"
            "[PHI/gate 128/4000] deck potential DISABLED: trailing-640 AUC 0.481 < 0.55 "
            "(anti-information) -> the reward falls back to the sparse terminal bounty\n")


def test_run_report_shows_the_gate_state_from_the_text_log(tmp_path):
    path = tmp_path / "run.log"
    path.write_text(PHI_LINE, encoding="utf-8")
    out = summarize(str(path), prefer_events=False)
    assert out["aux_last"]["gate"] == "on"
    assert out["aux_last"]["auc"] == 0.612


def test_run_report_shows_the_gate_state_from_events(tmp_path):
    """events.jsonl is the primary path; `gate` rides along on the aux event."""
    log = tmp_path / "run.log"
    log.write_text("[STEP 1/2] placeholder\n", encoding="utf-8")
    ev = tmp_path / "run.events.jsonl"
    ev.write_text(json.dumps({"kind": "aux", "src": "deck", "n": 640, "pred": 0.0731,
                              "realised": 9.5, "auc": 0.481, "gate": "off",
                              "gate_flip": True}) + "\n", encoding="utf-8")
    out = summarize(str(log))
    assert out["source"] == "events"
    assert out["aux_last"]["gate"] == "off"


def test_shaping_is_guarded_by_the_gate_while_the_readout_is_not():
    """Source-level pin: the gate must gate the SHAPING, never the READOUT.

    The readout (heart_p_at_act4) is what the gate is judged on, so it must be
    computed unconditionally -- otherwise the gate could only ever close.
    """
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "slay_next", "training", "rollout_worker.py")
    src = open(path, encoding="utf-8").read()
    assert '_deck_phi_applied = bool(_phi_coef > 0.0 and _DECK_PHI_GATE["on"])' in src
    # the shaping assignment is inside 'if _deck_phi_applied:'
    shaped = src.split('_deck_phi_applied = bool(', 1)[1]
    assert 'if _deck_phi_applied:\n                    _phis = [_phi_coef * v' in shaped
    # the phi_source label must not claim a shaping that is not running
    assert 'if _deck_phi is not None and _phi_coef > 0.0 and _deck_phi_applied:' in src

