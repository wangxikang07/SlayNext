"""Tests for tools/check_embedding_drift.py.

The tool's job is to tell "this table learned" from "this table only felt weight
decay" using nothing but two checkpoints, so the tests build checkpoints with
torch.save of random tensors and poke exactly those two cases, plus the container
shapes the trainer writes and the CLI failure modes.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.check_embedding_drift import (  # noqa: E402
    _state_dict,
    compare_state_dicts,
    main,
    summarise_table,
)


def _table(rows, cols, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(rows, cols, generator=g, dtype=torch.float32)


def _save(path, obj):
    torch.save(obj, path)
    return str(path)


def test_partially_moved_table_is_learning_and_not_dead(tmp_path):
    old = _table(16, 8, seed=1)
    new = old.clone()
    for row in (2, 5, 9):
        new[row] += 0.05                      # only 3 of 16 rows took a gradient
    a = _save(tmp_path / "old.pt", {"net": {"emb.weight": old}})
    b = _save(tmp_path / "new.pt", {"net": {"emb.weight": new}})
    out = tmp_path / "out.json"

    rc = main(["--min-rows", "4", "--json", str(out), a, b])

    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    table = next(t for t in data["tables"] if t["name"] == "emb.weight")
    assert table["changed_rows"] == 3
    assert table["dead_rows"] == 13
    assert table["verdict"] in ("LOW", "ACTIVE")
    assert table["median_row_drift"] > 1e-4
    assert "emb.weight" not in data["dead"]


def test_zero_drift_table_is_dead_and_listed(tmp_path):
    sd = {"deck_embed.weight": _table(12, 6, seed=2), "cand_embed.weight": _table(5, 4, seed=3)}
    old = {"net": sd}
    new = {"net": {k: v.clone() for k, v in sd.items()}}
    a = _save(tmp_path / "old.pt", old)
    b = _save(tmp_path / "new.pt", new)
    out = tmp_path / "drift.json"

    rc = main(["--json", str(out), a, b])

    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    verdicts = {t["name"]: t["verdict"] for t in data["tables"]}
    assert verdicts == {"deck_embed.weight": "DEAD", "cand_embed.weight": "DEAD"}
    assert set(data["dead"]) == {"deck_embed.weight", "cand_embed.weight"}
    for t in data["tables"]:
        assert t["changed_rows"] == 0
        assert t["median_row_drift"] == 0.0


def test_uniform_tiny_drift_is_weight_decay_not_learning():
    old = _table(16, 4, seed=4)
    new = old + 1e-8                          # every row moved, all of it noise
    row = summarise_table("decayed.weight", old, new)
    assert row["changed_rows"] == 0
    assert row["verdict"] == "DEAD"


def test_shape_mismatch_is_skipped_not_fatal(tmp_path):
    keep_old = _table(8, 6, seed=5)
    keep_new = keep_old.clone()
    keep_new[0] += 0.05                       # this one is comparable and learned
    a = _save(tmp_path / "old.pt", {"net": {
        "moved.weight": _table(8, 4, seed=6),
        "keep.weight": keep_old,
    }})
    b = _save(tmp_path / "new.pt", {"net": {
        "moved.weight": _table(8, 5, seed=7),  # width changed between iterations
        "keep.weight": keep_new,
    }})

    tables, skipped = compare_state_dicts(
        _state_dict(torch.load(a, map_location="cpu", weights_only=False)),
        _state_dict(torch.load(b, map_location="cpu", weights_only=False)),
    )
    names = [t["name"] for t in tables]
    assert names == ["keep.weight"]
    assert skipped["shape_mismatch"] == ["moved.weight"]

    out = tmp_path / "o.json"
    assert main(["--json", str(out), a, b]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert "moved.weight" not in [t["name"] for t in data["tables"]]


def test_bare_state_dict_and_net_container_parse_the_same(tmp_path):
    sd = {"emb.weight": _table(8, 4, seed=8)}
    assert _state_dict(sd) is sd
    assert _state_dict({"net": sd}) is sd
    assert _state_dict({"model_state_dict": sd}) is sd
    assert _state_dict({"ema": sd}) is sd
    assert _state_dict({"epoch": 12, "done": True}) == {}

    moved = {"emb.weight": sd["emb.weight"] + 0.05}
    bare = _save(tmp_path / "bare.pt", sd)
    bare_new = _save(tmp_path / "bare_new.pt", moved)
    net = _save(tmp_path / "net.pt", {"net": sd})
    net_new = _save(tmp_path / "net_new.pt", {"net": moved})

    def _rows(x, y):
        tables, _ = compare_state_dicts(_state_dict(torch.load(x, weights_only=False)),
                                        _state_dict(torch.load(y, weights_only=False)))
        return [(t["name"], t["changed_rows"], t["verdict"]) for t in tables]

    assert _rows(bare, bare_new) == _rows(net, net_new) != []


def test_missing_file_exits_one(tmp_path):
    a = _save(tmp_path / "old.pt", {"net": {"emb.weight": _table(8, 4, seed=9)}})
    assert main([a, str(tmp_path / "does_not_exist.pt")]) == 1

    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "tools", "check_embedding_drift.py"),
         a, str(tmp_path / "does_not_exist.pt")],
        capture_output=True, text=True,
    )
    assert proc.returncode == 1
    combined = (proc.stdout + proc.stderr).lower()
    assert "no such file" in combined
    assert "does_not_exist.pt" in proc.stdout + proc.stderr


def test_no_comparable_tensors_exits_one(tmp_path, capsys):
    # only 1-D parameters: nothing to call a table
    a = _save(tmp_path / "old.pt", {"bias": torch.zeros(8)})
    b = _save(tmp_path / "new.pt", {"bias": torch.ones(8)})
    assert main([a, b]) == 1
    assert "no comparable 2-D tensors" in capsys.readouterr().out


def test_min_rows_filters_narrow_tables():
    small_old, small_new = _table(3, 8, seed=10), _table(3, 8, seed=11)
    big_old = _table(6, 8, seed=12)
    big_new = big_old.clone()
    big_new[0] += 0.05
    old = {"small.weight": small_old, "big.weight": big_old}
    new = {"small.weight": small_new, "big.weight": big_new}

    tables, skipped = compare_state_dicts(old, new, min_rows=4)
    assert [t["name"] for t in tables] == ["big.weight"]
    assert skipped["too_small"] == ["small.weight"]

    tables_all, _ = compare_state_dicts(old, new, min_rows=2)
    assert {t["name"] for t in tables_all} == {"small.weight", "big.weight"}
