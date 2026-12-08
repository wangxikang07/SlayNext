"""The EVAL task tuple must carry the battle-search instrument.

Regression test for a measured 21-floor artefact (2026-10-21): the trainer's
Gate-1 caliber eval kept the 2-turn/12-step playout defaults while the training
teacher ran 25 turns/200 steps. `rollout_flat` scores an UNRESOLVED leaf with a
neutral 0.0 (the hand score only exists for a finished fight), so a shallow
playout turns the search into "pick an arbitrary legal action": the same weights
measured 20.80 floors through the gate and 41.97 through the offline harness.
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

from slay_next.training.train_coevolution import parse_eval_task  # noqa: E402


def test_legacy_five_element_task_defaults_to_pure_and_rollout():
    ev = parse_eval_task(("EVAL", 123, 25, 0, "track1"))
    assert ev["seed"] == 123
    assert ev["eval_mode"] == "pure"
    assert ev["search_value"] == "rollout"
    assert (ev["horizon_turns"], ev["horizon_steps"], ev["dets"]) == (2, 12, 3)


def test_six_element_task_pins_search_mode():
    ev = parse_eval_task(("EVAL", 7, 25, 0, "dyn", "search"))
    assert ev["eval_mode"] == "search"
    assert ev["tag"] == "dyn"


def test_search_instrument_travels_with_the_task():
    """This is the bug: value/horizon/steps/dets must survive the queue."""
    ev = parse_eval_task(("EVAL", 655339245, 25, 0, "sealed", "search",
                          "rollout_flat", "", 25, 200, 3))
    assert ev["search_value"] == "rollout_flat"
    assert ev["horizon_turns"] == 25
    assert ev["horizon_steps"] == 200
    assert ev["dets"] == 3
    assert ev["eval_mode"] == "search"


def test_run_value_task_carries_its_model_path():
    ev = parse_eval_task(("EVAL", 1, 25, 0, "caliber", "search",
                          "run_value", "data/run_value_model.pt", 2, 12, 3))
    assert ev["search_value"] == "run_value"
    assert ev["run_value_path"] == "data/run_value_model.pt"


def test_none_placeholder_does_not_override_defaults():
    ev = parse_eval_task(("EVAL", 1, 25, 0, "caliber", "search", None, "", None, None, None))
    assert ev["search_value"] == "rollout"
    assert (ev["horizon_turns"], ev["horizon_steps"], ev["dets"]) == (2, 12, 3)


def test_empty_run_value_path_is_treated_as_missing():
    ev = parse_eval_task(("EVAL", 1, 25, 0, "caliber", "search", "run_value", ""))
    assert ev["run_value_path"] == ""


@pytest.mark.parametrize("tag,expected", [("caliber", "search"), ("sealed", "search"), ("dyn", "search")])
def test_all_gate_tags_are_search_mode(tag, expected):
    ev = parse_eval_task(("EVAL", 1, 25, 0, tag, expected, "rollout_flat", "", 25, 200, 3))
    assert ev["eval_mode"] == expected
