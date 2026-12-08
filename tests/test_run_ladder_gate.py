# -*- coding: utf-8 -*-
"""Tests for the ladder rung gate (tools/run_ladder.py) and the telemetry it reads.

Why: the ladder's whole value is that it refuses to climb a rung that did not learn
its mechanism. The old gate only looked at Act-4 reach / Act-3 clear, which every
pinned rung can satisfy through the 20% rotate doping that grants the withheld key
for free -- i.e. it could pass a rung that learned nothing. These tests pin the
per-mechanism second condition, and the build command that keeps the rung honest.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

import run_ladder as rl  # noqa: E402
from tools import run_report as rr  # noqa: E402

PHASE = {p["name"]: p for p in rl.PHASES}


def _summary(a3=100, a4=60, act3_pct=20.0, **kw):
    s = {"act3_clear": a3, "act4_reach": a4, "act3_clear_pct": act3_pct}
    s.update(kw)
    return s


# --- the headline checks that already existed -------------------------------

def test_too_few_act3_clears_never_passes():
    ok, why = rl.gate(PHASE["deck"], _summary(a3=10, a4=10))
    assert not ok and "too few Act-3 clears" in why


def test_keys3_rung_wants_act4_to_follow_act3_almost_always():
    ok, _ = rl.gate(PHASE["deck"], _summary(a4=95))
    assert ok
    ok, why = rl.gate(PHASE["deck"], _summary(a4=80))
    assert not ok and "expect ~1.0" in why


def test_act3_clear_collapse_fails():
    # ratio is fine (0.95) so the only thing left to trip is the collapse check
    ok, why = rl.gate(PHASE["deck"], _summary(a3=100, a4=95, act3_pct=9.0))
    assert not ok and "collapsed" in why


def test_real_rung_only_needs_the_ratio():
    # keys=0 has no withheld mechanism, so a 0.35 ratio is a pass on its own
    ok, _ = rl.gate(PHASE["real"], _summary(a3=200, a4=70))
    assert ok


# --- the new per-mechanism condition ---------------------------------------

def test_recall_rung_fails_even_when_the_ratio_looks_fine():
    # ratio 0.60 is reachable through rotate doping while Recall stays at the
    # legacy ~2%: that is exactly the false pass this gate exists to stop.
    ok, why = rl.gate(PHASE["recall"],
                      _summary(a3=100, a4=60, campfire_steps=400, recall_take_rate=0.02))
    assert not ok
    assert "Recall chosen on 2.0%" in why and "ruby key is still being ignored" in why


def test_recall_rung_passes_when_recall_is_actually_chosen():
    ok, why = rl.gate(PHASE["recall"],
                      _summary(a3=100, a4=60, campfire_steps=400, recall_take_rate=0.22))
    assert ok and "Recall 22.0% of 400" in why


def test_recall_rung_refuses_to_judge_without_exposure():
    ok, why = rl.gate(PHASE["recall"],
                      _summary(a3=100, a4=60, campfire_steps=40, recall_take_rate=0.30))
    assert not ok and "not enough Recall exposure" in why


def test_chest_rung_fails_when_the_key_is_rarely_taken():
    ok, why = rl.gate(PHASE["chest"],
                      _summary(a3=100, a4=60, key_offers=500, key_take_rate=0.31))
    assert not ok and "trade-off was not learned" in why


def test_chest_rung_passes_on_a_learned_trade_off():
    ok, why = rl.gate(PHASE["chest"],
                      _summary(a3=100, a4=60, key_offers=420, key_take_rate=0.58))
    assert ok and "key taken 58% of 420" in why


def test_chest_rung_refuses_a_thin_sample():
    ok, why = rl.gate(PHASE["chest"],
                      _summary(a3=100, a4=60, key_offers=120, key_take_rate=0.9))
    assert not ok and "not exercised enough" in why


def test_missing_telemetry_is_a_failure_not_a_pass():
    # An old log without the new fields must not be waved through: the counts are
    # NULL, which reads as "0 offers" -> fail with a reason, not a silent pass.
    ok, why = rl.gate(PHASE["chest"], _summary())
    assert not ok and "key offers" in why
    ok, why = rl.gate(PHASE["recall"], _summary())
    assert not ok and "campfire decisions" in why


# --- the build command that makes the rung honest ---------------------------

def test_build_cmd_keeps_the_measured_anti_informative_potential_off():
    cmd = rl.build_cmd(PHASE["recall"], 4000, prev_dir=None)
    assert "--macro-heart-potential" in cmd
    assert cmd[cmd.index("--macro-heart-potential") + 1] == "0.0", (
        "the PBRS potential measured AUC 0.393 / Spearman -0.269 on 24 real Act-3 "
        "clear loadouts; re-enabling it silently would re-introduce the dead drift")


def test_build_cmd_withholds_exactly_the_rung_mechanism():
    assert rl.build_cmd(PHASE["recall"], 10, None)[
        rl.build_cmd(PHASE["recall"], 10, None).index("--scaffold-key-mode") + 1] == "no-ruby"
    assert rl.build_cmd(PHASE["chest"], 10, None)[
        rl.build_cmd(PHASE["chest"], 10, None).index("--scaffold-key-mode") + 1] == "no-sapphire"
    assert rl.build_cmd(PHASE["deck"], 10, None)[
        rl.build_cmd(PHASE["deck"], 10, None).index("--scaffold-keys") + 1] == "3"


# --- the telemetry the gate depends on -------------------------------------

RUN_LINE = ("[RUN 1024/8000] full runs 1024 | mean floor 44.10 | Act3 clear 210 (20.5%) | "
            "Act4 reach 70 | HEART WIN 4/1024 (0.39%) | boss relics 512")

CUM_LINE = ("[RUN-CUM 1024/8000] pooled 1024 runs | mean floor 44.10 | "
            "Act3 clear 210 (20.5%) | Act4 reach 61 | HEART WIN 4/1024 (0.39%) | "
            "keys 24%/95%/71% | cards 900/2100 | boss relics 512 | "
            "chest 300/1900 steps | key 168/300 taken | recall 41/1200 campfire")


def test_cum_line_carrying_recall_parses_end_to_end(tmp_path):
    log = tmp_path / "run.log"
    log.write_text(CUM_LINE + "\n", encoding="utf-8")
    s = rr.summarize(str(log))
    c = s["cum_last"]
    assert (c["recall_takes"], c["campfire_steps"]) == (41, 1200)
    assert (c["key_takes"], c["key_offers"]) == (168, 300)
    assert s["recall_take_rate"] == pytest.approx(41 / 1200, abs=1e-4)
    assert s["key_take_rate"] == pytest.approx(168 / 300, abs=1e-4)
    assert s["campfire_steps"] == 1200 and s["key_offers"] == 300


def test_a_legacy_cum_line_without_the_new_tail_still_parses(tmp_path):
    legacy = CUM_LINE.split(" | recall")[0]
    log = tmp_path / "old.log"
    log.write_text(legacy + "\n", encoding="utf-8")
    c = rr.summarize(str(log))["cum_last"]
    assert (c["key_takes"], c["key_offers"]) == (168, 300)
    # the new fields are Optional: absent, not zero-filled with a fake rate
    assert c["recall_takes"] is None and c["campfire_steps"] is None


def test_summary_feeds_the_gate_directly(tmp_path):
    # a real log line, summarised the way the ladder does it, then judged: the
    # ladder must never need to re-parse anything behind summarize()'s back.
    log = tmp_path / "run.log"
    log.write_text(RUN_LINE + "\n" + CUM_LINE + "\n", encoding="utf-8")
    s = rr.summarize(str(log))
    ok, why = rl.gate(PHASE["chest"], s)
    assert ok, why
    assert "key taken 56% of 300" in why and "Act-4/Act-3 = 0.33" in why


def test_the_same_summary_fails_the_chest_rung_when_the_trade_off_is_not_there(tmp_path):
    log = tmp_path / "run.log"
    line = CUM_LINE.replace("key 168/300", "key 60/300")
    log.write_text(RUN_LINE + "\n" + line + "\n", encoding="utf-8")
    ok, why = rl.gate(PHASE["chest"], rr.summarize(str(log)))
    assert not ok and "trade-off was not learned" in why
