import importlib.util
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_tool():
    path = os.path.join(ROOT, "tools", "learn_playout.py")
    spec = importlib.util.spec_from_file_location("learn_playout_tool", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_dump(tmp_path, rows):
    path = tmp_path / "snapdump.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"act": 1, "floor": 1, "json": r}) + "\n")
    return str(path)


def test_boss_filter_keeps_only_real_boss_fights(tmp_path):
    tool = _load_tool()
    path = _write_dump(tmp_path, [
        {"floors_to_boss": 0.0, "is_hard_or_boss": True, "turn": 1},
        {"floors_to_boss": 3.0, "is_hard_or_boss": False, "turn": 1},
        {"floors_to_boss": 1.0, "is_hard_or_boss": True, "turn": 1},
    ])
    rows = tool.load_states([path], True, 0)
    assert len(rows) == 1
    assert json.loads(rows[0])["floors_to_boss"] == 0.0


def test_states_are_deduplicated_and_capped(tmp_path):
    tool = _load_tool()
    same = {"floors_to_boss": 0.0, "is_hard_or_boss": True, "turn": 1,
            "act": 1, "floor": 16, "encounter_name": "Hexaghost"}
    other = dict(same, turn=2)
    path = _write_dump(tmp_path, [same, dict(same), other, other])
    assert len(tool.load_states([path], False, 0)) == 2
    assert len(tool.load_states([path], False, 1)) == 1


def test_missing_dump_is_an_empty_list_not_a_crash(tmp_path):
    tool = _load_tool()
    assert tool.load_states([str(tmp_path / "nope.jsonl")], True, 0) == []


def test_the_engine_exposes_the_learner():
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from slay_next.engine_version import guard

    guard()
    import sts_rust_engine as E

    if not hasattr(E, "learn_playout_weights_json"):
        pytest.skip("this pyd predates the learner; run scripts/build_engine.py")
    states = []
    rep = E.learn_playout_weights_json(states, 1, 1, 0.05, 1.0, 1)
    assert rep["states"] == 0
    assert rep["rollouts"] == 0
    assert len(rep["weights"]) == 11
    assert all(isinstance(x, float) for x in rep["weights"])


def test_the_engine_exposes_the_rank_learner():
    """The pairwise learner must be reachable from Python, and an empty state set
    must be a no-op rather than a crash (the fit starts from the shipped weights)."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from slay_next.engine_version import guard

    guard()
    import sts_rust_engine as E

    if not hasattr(E, "learn_playout_rank_json"):
        pytest.skip("this pyd predates the rank learner; run scripts/build_engine.py")
    rep = E.learn_playout_rank_json([], 2, 2, 0.05, 0.5, 1, 0.05)
    assert rep["states"] == 0
    assert rep["rollouts"] == 0
    assert rep["pairs"] == 0
    assert rep["pair_acc"] == 0.0
    assert len(rep["weights"]) == 11
    assert all(isinstance(x, float) for x in rep["weights"])
    assert all(x == x and abs(x) != float("inf") for x in rep["weights"])


def test_the_tool_offers_both_objectives():
    tool = _load_tool()
    src = open(os.path.join(ROOT, "tools", "learn_playout.py"), encoding="utf-8").read()
    assert '"--objective"' in src
    assert "learn_playout_rank_json" in src
    assert callable(tool.load_states)
