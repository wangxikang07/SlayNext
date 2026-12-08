# -*- coding: utf-8 -*-
"""compare_gate_batches: pair two recorded gate batches by seed.

The value of this tool is that it does NOT reimplement the statistics -- it feeds
the gate's per-seed records into tools/compare_evals.py -- so the tests here check
the conversion and the selection, not the maths.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import compare_gate_batches as cgb  # noqa: E402


def _entry(tag, floors, mode="search", sim="fidelity39-boss-relic-epoch5", date="2026-10-30 10:00"):
    seed_runs = {str(1000 + i): {"floor": f, "victory": f >= 55, "act_score": 1, "killed_by": "x"}
                 for i, f in enumerate(floors)}
    return {"date": date, "tag": tag, "mode": mode, "verdict": "CALIBRATION",
            "avg_floor": sum(floors) / len(floors), "boss_reach": 1.0,
            "seed_runs": seed_runs, "sim_version": sim, "onnx_sha": "aa", "macro_onnx_sha": "bb"}


def test_the_dump_shape_matches_compare_evals():
    row = cgb.entry_to_dump(_entry("t", [10, 51]), "hist[0]")["rows"]["1001"]
    assert row["floor"] == 51 and row["seed"] == "1001"
    # compare_evals decides act3/act4 on the floor thresholds; the conversion must
    # keep floor where it expects it.
    assert cgb.entry_to_dump(_entry("t", [51]), "x")["rows"]["1000"]["floor"] >= 51


def test_paired_difference_uses_only_common_seeds():
    a = cgb.entry_to_dump(_entry("a", [40, 41, 42]), "a")
    b = cgb.entry_to_dump(_entry("b", [30, 31, 42]), "b")
    out = cgb.ce.compare(a, b, mcnemar=True)
    assert out["n_common"] == 3
    # floors 40-30, 41-31 and 42-42: two seeds moved ten floors, one did not move
    assert out["mean_diff"] == pytest.approx(20.0 / 3.0)
    assert out["a_better"] == 2 and out["tied"] == 1 and out["b_better"] == 0


def test_disjoint_seeds_are_refused_not_averaged():
    a = cgb.entry_to_dump(_entry("a", [40]), "a")
    b = cgb.entry_to_dump(_entry("b", [30]), "b")
    b["rows"] = {"9999": b["rows"]["1000"]}
    with pytest.raises(SystemExit):
        cgb.ce.compare(a, b)


def test_selecting_by_tag_refuses_an_ambiguous_match():
    entries = [_entry("dup", [40]), _entry("dup", [41])]
    with pytest.raises(SystemExit):
        cgb.pick(entries, None, "dup")
    with pytest.raises(SystemExit):
        cgb.pick(entries, None, "absent")
    idx, e = cgb.pick(entries, 1, None)
    assert idx == 1 and e["avg_floor"] == 41.0


def test_a_history_without_seed_runs_is_refused(tmp_path):
    hist = [{"date": "2026-10-01", "tag": "old", "mode": "search", "avg_floor": 30.0}]
    path = tmp_path / "hist.json"
    path.write_text(json.dumps(hist), encoding="utf-8")
    with pytest.raises(SystemExit):
        cgb.main(["--a", "0", "--b", "0", "--history", str(path)])
