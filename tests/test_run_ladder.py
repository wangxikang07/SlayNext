"""Acceptance gates for the unattended key-ladder driver.

A rung exists to learn exactly ONE mechanism, and the direct readout is
`Act-4 reach / Act-3 clear`: with the key pre-granted it is ~1.0, with the key
withheld it is the probability the policy collects it (measured 2026-10-18 on the
real game: emerald 82%, chest 27%, campfire Recall 2%).

Without this gate the driver would climb the ladder carrying an unlearned key
into the next rung, spend hours there, and report a small number that cannot be
attributed -- which is precisely how the earlier "Recall is unlearnable"
conclusion was reached on top of a missing measurement.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.run_ladder import PHASES, build_cmd, gate  # noqa: E402


def s(a3, a4, a3_pct=23.0):
    return {"act3_clear": a3, "act4_reach": a4, "act3_clear_pct": a3_pct}


def phase(name):
    return next(p for p in PHASES if p["name"] == name)


def test_keys3_rung_requires_act4_entry_to_track_act3_clears():
    ok, why = gate(phase("deck"), s(300, 300, 23.0))
    assert ok, why
    ok, why = gate(phase("deck"), s(300, 250, 23.0))     # keys granted but doors missed
    assert not ok and "expect ~1.0" in why


def test_partial_ladder_rung_fails_when_the_mechanism_was_not_learned():
    # chest / recall rung at the historical 2% collection rate -> ratio ~0.02
    ok, why = gate(phase("recall"), s(300, 6, 23.0))
    assert not ok and "not learned" in why
    # the ratio alone is no longer enough: 20% of games get the withheld key for
    # free (rotate doping), so a rung can look learned while Recall itself is
    # still ignored. No campfire telemetry -> refuse to judge, do not pass.
    ok, why = gate(phase("recall"), s(300, 200, 23.0))
    assert not ok and "campfire decisions" in why
    # a genuinely learned mechanism: ratio holds AND Recall is actually chosen
    learned = s(300, 200, 23.0)
    learned.update(campfire_steps=400, recall_take_rate=0.22)
    ok, why = gate(phase("recall"), learned)
    assert ok, why


def test_gate_refuses_to_judge_a_rung_that_did_not_run():
    ok, why = gate(phase("recall"), s(10, 5, 20.0))
    assert not ok and "did not even run" in why


def test_gate_stops_if_act3_clear_collapses():
    ok, why = gate(phase("recall"), s(300, 200, 9.0))
    assert not ok and "collapsed" in why


def test_build_cmd_pins_the_mechanism_and_uses_symmetric_exploration():
    cmd = build_cmd(phase("recall"), 1000, None)
    joined = " ".join(cmd)
    assert "--scaffold-key-mode no-ruby" in joined
    assert "--macro-explore symmetric" in joined
    # keys=3 keeps the legacy schedule (nothing to learn, and it must stay
    # bit-identical to the arms already measured).
    deck_cmd = " ".join(build_cmd(phase("deck"), 1000, None))
    assert "--macro-explore" not in deck_cmd
    # Double-buffering is worth 1.31x on this machine (measured 2026-10-19).
    assert "--double-buffer" in joined and "--staleness 1" in joined


def test_build_cmd_warm_starts_from_the_previous_rung():
    prev_dir = os.path.join(ROOT, "scratch", "ladder_recall")
    created = []
    try:
        os.makedirs(prev_dir, exist_ok=True)
        for kind in ("macro", "battle"):
            p = os.path.join(prev_dir, f"latest_{kind}.pt")
            if not os.path.exists(p):
                with open(p, "wb") as f:
                    f.write(b"stub")
                created.append(p)
        joined = " ".join(build_cmd(phase("chest"), 1000, "recall"))
        assert "ladder_recall" in joined
        assert "--load-macro" in joined and "--load-battle" in joined
        # With no previous rung on disk the flags must be omitted, not point at
        # a path the trainer would fail to load.
        assert "--load-macro" not in " ".join(build_cmd(phase("deck"), 1000, None))
    finally:
        for p in created:
            try:
                os.remove(p)
            except OSError:
                pass
