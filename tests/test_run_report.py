"""Regression tests for tools/run_report.py.

Two failure modes are pinned here because both silently blind the curriculum
ladder (which judges rungs on the pooled [RUN-CUM] line):

1. Encoding: the trainer emits ONNX-export lines through the Windows console
   codec, so a real log is mostly ASCII with a few cp936 bytes (the delta in
   "max|logits|"). Decoding such a file as utf-16 "succeeds" and halves it.
2. Field drift: [RUN-CUM] gained "| boss relics N" in epoch 5, ahead of the
   optional chest/key segment.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.run_report import (  # noqa: E402
    CUM_RE, default_events_path, read_text, summarize,
)


GBK_LOG = (
    "[STEP 32/64] Standard Floor: 36.03 | Champ: 53.7 | Combat loss: 17.9 | "
    "Macro loss: 0.07 | Act EMA: [86.6%, 55.5%, 22.7%] (α: [1.00, 0.94, 0.15]) | "
    "Keys: 2 (A4: 3.4%) | Temp: 1.05 | bLR: 1.0e-05 | 1164 g/h | "
    "batch 59.0s = rollout 31.0s + learner 28.0s (battle 26.5s + macro 1.4s)\n"
    "[EXPORT] Numeric verification passed: max|Δlogits|=7.27e-06, max|Δvalue|=8.58e-05\n"
    "[RUN-CUM 64/64] pooled 52 runs | mean floor 34.67 | Act3 clear 3 (5.8%) | "
    "Act4 reach 2 | HEART WIN 1/52 (1.92%) | keys 100%/100%/83% | "
    "cards 608/875 | boss relics 71 | chest 84/84 steps | key 43/84 taken\n"
)


def _write(tmp_path, name: str, text: str, encoding: str) -> str:
    path = tmp_path / name
    path.write_bytes(text.encode(encoding))
    return str(path)


def test_read_text_survives_cp936_bytes_in_an_ascii_log(tmp_path):
    """A cp936 delta must not turn the log into utf-16 garbage."""
    path = _write(tmp_path, "mixed.log", GBK_LOG, "gbk")
    text = read_text(path)
    assert "max|Δlogits|" in text
    assert "run_report" not in text  # sanity: not decoded from the wrong offset
    assert summarize(path)["progress"] == "32/64"  # the only [STEP] line in the fixture


def test_summarize_parses_pooled_line_with_boss_relics(tmp_path):
    path = _write(tmp_path, "mixed.log", GBK_LOG, "gbk")
    out = summarize(path)
    c = out["cum_last"]
    assert c["n"] == 52
    assert c["boss_relics"] == 71
    assert (c["chest_offers"], c["treasure_steps"]) == (84, 84)
    assert (c["key_takes"], c["key_offers"]) == (43, 84)


def test_cum_re_keeps_old_shape_without_boss_relics_or_chest():
    """Pre-epoch-5 logs must still parse (both new segments are optional)."""
    line = ("[RUN-CUM 128/4000] pooled 8128 runs | mean floor 44.31 | "
            "Act3 clear 1702 (20.9%) | Act4 reach 1789 | "
            "HEART WIN 131/8128 (1.61%) | keys 82%/27%/2% | cards 5123/6001")
    m = CUM_RE.search(line)
    assert m is not None
    assert (m.group(14), m.group(15)) == ("5123", "6001")
    assert m.group(16) is None and m.group(17) is None


# ---------------------------------------------------------------------------
# Structured telemetry path
# ---------------------------------------------------------------------------
STEP_LINE = ("[STEP 32/64] Standard Floor: 36.03 | Champ: 53.7 | Combat loss: 17.9 | "
             "Macro loss: 0.07 | Act EMA: [86.6%, 55.5%, 22.7%] (α: [1.00, 0.94, 0.15]) | "
             "Keys: 2 (A4: 3.4%) | Temp: 1.05 | bLR: 1.0e-05 | 1164 g/h | "
             "batch 59.0s = rollout 31.0s + learner 28.0s (battle 26.5s + macro 1.4s)\n")


def _events_file(tmp_path, name: str, records: list) -> str:
    import json as _json
    path = tmp_path / name
    path.write_text("".join(_json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return str(path)


def test_default_events_path_sits_next_to_the_log(tmp_path):
    log = str(tmp_path / "coevolution_64_20261028_120000.log")
    assert default_events_path(log).endswith("coevolution_64_20261028_120000.events.jsonl")


def test_events_win_over_a_log_that_says_something_else(tmp_path):
    """The whole point: the log is a rendering, the events file is the record."""
    log = _write(tmp_path, "run.log", STEP_LINE, "utf-8")
    _events_file(tmp_path, "run.events.jsonl", [
        {"kind": "step", "t": 1.0, "done": 64, "total": 64, "floor": 41.5,
         "act1": 0.9, "act2": 0.7, "act3": 0.3, "a4": 0.12, "gph": 1200,
         "batch": 50.0, "rollout": 30.0, "learner": 20.0},
    ])
    out = summarize(log)
    assert out["source"] == "events"
    assert out["progress"] == "64/64"          # not the log's 32/64
    assert out["batches"] == 1


def test_missing_events_falls_back_to_the_log(tmp_path):
    log = _write(tmp_path, "run.log", STEP_LINE, "utf-8")
    out = summarize(log)
    assert out["source"] == "log-regex"
    assert out["events"] is None
    assert out["progress"] == "32/64"


def test_empty_events_file_falls_back_to_the_log(tmp_path):
    """A run killed before its first event must not summarize as 'no telemetry'."""
    log = _write(tmp_path, "run.log", STEP_LINE, "utf-8")
    (tmp_path / "run.events.jsonl").write_text("", encoding="utf-8")
    out = summarize(log)
    assert out["source"] == "log-regex"
    assert out["progress"] == "32/64"


def test_events_without_steps_are_still_reported(tmp_path):
    """A run killed mid-batch has a [RUN-CUM] but no [STEP]: report what exists."""
    log = _write(tmp_path, "run.log", "", "utf-8")
    _events_file(tmp_path, "run.events.jsonl", [
        {"kind": "run_cum", "t": 2.0, "done": 64, "total": 64, "n": 52,
         "floor": 34.67, "act3": 3, "act3_pct": 5.8, "act4": 2, "heart": 1,
         "heart_pct": 1.92, "keys": [100, 100, 83], "card_picks": 608,
         "card_offers": 875, "boss_relics": 71, "chest_offers": 84,
         "treasure_steps": 84, "key_takes": 43, "key_offers": 84},
    ])
    out = summarize(log)
    assert out["source"] == "events"
    assert out["cum_last"]["boss_relics"] == 71
    assert out["cum_heart_per_act4_wilson95"][0] > 0


def test_truncated_final_event_line_is_skipped(tmp_path):
    log = _write(tmp_path, "run.log", "", "utf-8")
    path = tmp_path / "run.events.jsonl"
    good = '{"kind":"step","done":32,"total":64,"floor":36.0,"act1":0.8,"act2":0.5,' \
           '"act3":0.2,"a4":0.03,"gph":1100,"batch":59.0,"rollout":31.0,"learner":28.0}'
    path.write_text(good + "\n" + good[:-20], encoding="utf-8")
    out = summarize(log)
    assert out["source"] == "events"
    assert out["batches"] == 1  # the half-written record is dropped, not fatal


def test_explicit_events_path_overrides_the_default(tmp_path):
    log = _write(tmp_path, "run.log", STEP_LINE, "utf-8")
    other = _events_file(tmp_path, "elsewhere.jsonl", [
        {"kind": "step", "done": 8, "total": 8, "floor": 20.0, "act1": 0.5,
         "act2": 0.1, "act3": 0.0, "a4": 0.0, "gph": 900, "batch": 40.0,
         "rollout": 20.0, "learner": 20.0},
    ])
    out = summarize(log, events_path=other)
    assert out["source"] == "events"
    assert out["progress"] == "8/8"


def test_no_events_flag_reproduces_the_regex_path(tmp_path):
    log = _write(tmp_path, "run.log", GBK_LOG, "gbk")
    _write(tmp_path, "run.events.jsonl", '{"kind":"step","done":1,"total":2,"floor":1.0,'
           '"act1":0.1,"act2":0.1,"act3":0.1,"a4":0.0,"gph":1,"batch":1.0,'
           '"rollout":1.0,"learner":1.0}\n', "utf-8")
    assert summarize(log)["progress"] == "1/2"
    assert summarize(log, prefer_events=False)["progress"] == "32/64"


def test_events_and_regex_agree_on_the_same_measurements(tmp_path):
    """Both paths must report the same numbers, in the same units (percent).

    This is the test that would have caught two real unit/scale disagreements on
    the first smoke run: EMA rates recorded as fractions in the JSON but parsed as
    percent from the log, and per-run key COUNTS recorded where the log prints
    percentages.
    """
    log = _write(tmp_path, "run.log", GBK_LOG, "gbk")
    _events_file(tmp_path, "run.events.jsonl", [
        {"kind": "step", "done": 32, "total": 64, "floor": 36.03,
         "act1": 86.6, "act2": 55.5, "act3": 22.7, "a4": 3.4, "gph": 1164,
         "batch": 59.0, "rollout": 31.0, "learner": 28.0},
        {"kind": "run_cum", "done": 64, "total": 64, "n": 52, "floor": 34.67,
         "act3": 3, "act3_pct": 5.8, "act4": 2, "heart": 1, "heart_pct": 1.92,
         "keys": [100, 100, 83], "card_picks": 608, "card_offers": 875,
         "boss_relics": 71, "chest_offers": 84, "treasure_steps": 84,
         "key_takes": 43, "key_offers": 84},
    ])
    ev = summarize(log)
    rx = summarize(log, prefer_events=False)
    assert ev["source"] == "events" and rx["source"] == "log-regex"
    # Units: percent, not fractions, on both paths.
    assert ev["act_ema_last"] == rx["act_ema_last"] == [86.6, 55.5, 22.7]
    assert ev["act_ema_last"][2] > 1.0
    assert ev["cum_last"]["keys"] == rx["cum_last"]["keys"] == [100, 100, 83]
    assert abs(ev["cum_last"]["floor"] - rx["cum_last"]["floor"]) < 0.01
    assert ev["cum_last"]["heart"] == rx["cum_last"]["heart"] == 1
    assert ev["cum_last"]["boss_relics"] == rx["cum_last"]["boss_relics"] == 71


@pytest.mark.parametrize("with_relics", [False, True])
def test_cum_re_handles_chest_segment_in_both_shapes(with_relics):
    base = ("[RUN-CUM 64/64] pooled 52 runs | mean floor 34.67 | Act3 clear 3 (5.8%) | "
            "Act4 reach 2 | HEART WIN 1/52 (1.92%) | keys 100%/100%/83% | cards 608/875")
    line = base + (" | boss relics 71" if with_relics else "") + \
        " | chest 84/84 steps | key 43/84 taken"
    m = CUM_RE.search(line)
    assert m is not None
    assert (m.group(17), m.group(18), m.group(19), m.group(20)) == ("84", "84", "43", "84")
    assert (m.group(16) == "71") is with_relics

def test_cum_re_parses_after_a_relic_pick_histogram_is_appended():
    """The pooled line now ends with "| relic picks A n, B m"; older groups survive."""
    line = ("[RUN-CUM 64/64] pooled 64 runs | mean floor 37.41 | Act3 clear 7 (10.9%) | "
            "Act4 reach 7 | HEART WIN 2/64 (3.12%) | keys 100%/100%/100% | cards 756/1151 "
            "| boss relics 97 | chest 30/40 steps | key 12/30 taken "
            "| recall 0/403 campfire "
            "| relic picks SlaversCollar 21, CallingBell 14, Ectoplasm 9")
    m = CUM_RE.search(line)
    assert m is not None
    assert m.group(3) == "64"
    assert m.group(16) == "97"
    assert (m.group(17), m.group(18), m.group(19), m.group(20)) == ("30", "40", "12", "30")
    assert (m.group(21), m.group(22)) == ("0", "403")


def test_relic_pick_histogram_reaches_cum_last_from_events(tmp_path):
    """The epoch-5 decision has to be answerable from the record, not just the log."""
    log = _write(tmp_path, "run.log", "", "utf-8")
    _events_file(tmp_path, "run.events.jsonl", [
        {"kind": "run_cum", "done": 64, "total": 64, "n": 64, "floor": 37.41,
         "act3": 7, "act3_pct": 10.9, "act4": 7, "heart": 2, "heart_pct": 3.12,
         "keys": [100, 100, 100], "card_picks": 756, "card_offers": 1151,
         "boss_relics": 97, "boss_relic_picks": {"SlaversCollar": 21, "CallingBell": 14}},
    ])
    out = summarize(log)
    assert out["cum_last"]["boss_relic_picks"] == {"SlaversCollar": 21, "CallingBell": 14}

