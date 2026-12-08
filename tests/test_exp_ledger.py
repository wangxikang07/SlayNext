"""Tests for tools/exp_ledger.py -- the experiment registry.

The point of this tool is that "these two numbers are comparable" becomes a
mechanical check instead of a memory exercise. So the tests pin exactly that:
identity collapses duplicates, identity separates panels/modes, and a
cross-panel comparison refuses loudly instead of printing a plausible number.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("exp_ledger", ROOT / "tools" / "exp_ledger.py")
ledger = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ledger)


def _dump(master=20261102, mean=42.5, macro="aaa", battle="bbb", mode="search",
          prior=True, rows=None):
    return {
        "mean_floor": mean, "n": 600, "se": 0.48, "wins": 3, "mode": mode,
        "search_prior": prior, "dets": 3, "sim_version": "epoch5",
        "panel": {"source": "data/eval_seeds_600.json", "master": master, "n_used": 600},
        "macro_sha": macro, "battle_sha": battle,
        "rows": rows if rows is not None else [{"seed": 1, "floor": 42}],
    }


def _write(tmp_path, name, data):
    p = tmp_path / name
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def _pair_args(a, b, force=False):
    # cmd_pair takes an argparse namespace; only these three attributes are used.
    return type("Args", (), {"path_a": str(a), "path_b": str(b), "force": force})()


def test_is_eval_dump_requires_panel_and_mean():
    assert ledger.is_eval_dump(_dump()) is True
    assert ledger.is_eval_dump({"mean_floor": 1.0}) is False
    assert ledger.is_eval_dump([1, 2, 3]) is False
    # panel without master is not a comparable dump
    assert ledger.is_eval_dump({"mean_floor": 1.0, "n": 600, "panel": {"source": "x"}}) is False


def test_identity_is_stable_across_mean_and_path(tmp_path):
    a = ledger.extract_record(_write(tmp_path, "a.json", _dump(mean=42.5)), _dump(mean=42.5))
    b = ledger.extract_record(_write(tmp_path, "b.json", _dump(mean=41.0)), _dump(mean=41.0))
    assert ledger.compute_identity(a) == ledger.compute_identity(b)


def test_identity_separates_panel_and_mode(tmp_path):
    base = ledger.extract_record(_write(tmp_path, "a.json", _dump()), _dump())
    other_panel = ledger.extract_record(_write(tmp_path, "b.json", _dump(master=20261103)),
                                        _dump(master=20261103))
    other_mode = ledger.extract_record(_write(tmp_path, "c.json", _dump(mode="pure")),
                                       _dump(mode="pure"))
    ids = {ledger.compute_identity(base), ledger.compute_identity(other_panel),
           ledger.compute_identity(other_mode)}
    assert len(ids) == 3


def test_record_carries_the_fields_a_decision_needs(tmp_path):
    rec = ledger.extract_record(_write(tmp_path, "x.json", _dump()), _dump())
    for key in ("mean_floor", "n", "se", "mode", "search_prior", "panel_master",
                "panel_source", "macro_sha", "battle_sha", "path", "mtime"):
        assert key in rec
    assert rec["panel_master"] == 20261102


def test_binomial_is_sane():
    assert ledger.binomial_two_sided(5, 5) == 1.0
    assert ledger.binomial_two_sided(0, 0) == 1.0
    assert ledger.binomial_two_sided(0, 10) < 0.01


def test_pair_refuses_across_panels(tmp_path, capsys):
    a = _write(tmp_path, "a.json", _dump(master=20261102))
    b = _write(tmp_path, "b.json", _dump(master=20261103))
    with pytest.raises(SystemExit) as exc:
        ledger.cmd_pair(_pair_args(a, b))
    assert "REFUSAL" in str(exc.value)
    assert "not comparable" in str(exc.value)


def test_pair_force_overrides_refusal(tmp_path, capsys):
    a = _write(tmp_path, "a.json", _dump(master=20261102))
    b = _write(tmp_path, "b.json", _dump(master=20261103))
    rc = ledger.cmd_pair(_pair_args(a, b, force=True))
    assert rc == 0
    assert "paired diff" in capsys.readouterr().out.lower()


def test_pair_reports_paired_diff(tmp_path, capsys):
    rows = [{"seed": i, "floor": 40 + i % 3} for i in range(50)]
    up = [{"seed": i, "floor": r["floor"] + 1} for i, r in enumerate(rows)]
    a = _write(tmp_path, "a.json", _dump(mean=41.0, rows=rows))
    b = _write(tmp_path, "b.json", _dump(mean=42.0, rows=up))
    assert ledger.cmd_pair(_pair_args(a, b)) == 0
    out = capsys.readouterr().out.lower()
    assert "paired diff" in out
    # every seed improves by exactly one floor and nothing else moves
    assert "50" in out


def test_to_repo_rel_is_stable_for_outside_paths(tmp_path):
    inside = ROOT / "docs" / "STATE_AUTO.md"
    assert ledger.to_repo_rel(inside) == "docs/STATE_AUTO.md"
    outside = tmp_path / "x.json"
    assert "/" in ledger.to_repo_rel(outside) and "\\" not in ledger.to_repo_rel(outside)
