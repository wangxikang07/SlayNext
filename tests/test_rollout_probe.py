"""The search's leaf is a playout outcome, and a scalar hides why it is low.

A pessimistic boss leaf can mean "the playout loses the fight" (fix: the playout
policy) or "the playout ran out of turns and got charged for damage" (fix: the
horizon value). Only the second one is cheap. These pins keep the distinction
observable, so a future refactor cannot quietly collapse it back into one float.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "slay_next", "rust_engine", "src")


def _read(*parts):
    with open(os.path.join(*parts), "r", encoding="utf-8", errors="replace") as fh:
        return fh.read()


def test_mcts_reports_how_a_rollout_ended():
    src = _read(SRC, "mcts.rs")
    assert "pub enum RolloutEnd" in src
    for variant in ("Win", "Death", "Horizon"):
        assert ("RolloutEnd::" + variant) in src
    assert "pub fn rollout_trace(" in src
    # the search itself must keep receiving one scalar
    assert "rollout_trace(sim_game, rng, root_game).0" in src


def test_every_ending_carries_its_own_value():
    src = _read(SRC, "mcts.rs")
    assert "(0.3, RolloutEnd::Win)" in src, "smoke-bomb escape"
    assert "RolloutEnd::Death)" in src
    assert "RolloutEnd::Horizon)" in src


def test_binding_is_registered():
    lib = _read(SRC, "lib.rs")
    assert lib.count("rollout_probe_json") >= 2, "import + add_function"
    binding = _read(SRC, "py_binding.rs")
    assert "pub fn rollout_probe_json(" in binding
    for bucket in ('set_item("wins"', 'set_item("deaths"', 'set_item("horizon"'):
        assert bucket in binding


def test_probe_tool_reports_three_buckets():
    tool = _read(ROOT, "tools", "probe_rollout_ends.py")
    for bucket in ('"wins"', '"deaths"', '"horizon"'):
        assert bucket in tool
    assert "guard()" in tool, "tools that touch the engine must call guard()"


def test_engine_exposes_the_probe():
    import pytest

    E = pytest.importorskip("sts_rust_engine")
    assert hasattr(E, "rollout_probe_json"), "rebuild the engine and resync the six copies"
