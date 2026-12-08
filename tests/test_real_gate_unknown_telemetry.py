"""Tests for unknown-entity telemetry aggregation in scripts/real_gate.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.real_gate import aggregate_unknown_telemetry, analyze_latest  # noqa: E402


def test_aggregate_unknown_telemetry_and_analyze_latest(tmp_path: Path) -> None:
    p0 = tmp_path / "p0" / "runs" / "IRONCLAD"
    p1 = tmp_path / "p1" / "runs" / "IRONCLAD"
    p0.mkdir(parents=True)
    p1.mkdir(parents=True)

    run0 = p0 / "run0.run"
    run1 = p1 / "run1.run"
    run0.write_text(json.dumps({
        "floor_reached": 22,
        "seed_played": "1001",
        "victory": False,
        "master_deck": ["Strike_R", "Bash+1"],
        "killed_by": "GremlinNob",
    }), encoding="utf-8")
    run1.write_text(json.dumps({
        "floor_reached": 56,
        "seed_played": "1002",
        "victory": True,
        "master_deck": ["Strike_R"],
    }), encoding="utf-8")

    # Include an older unrelated line plus a malformed line before the matching lines
    (p0 / "unknown_entities.jsonl").write_text(
        "\n".join([
            "{broken json",
            json.dumps({"seed": "999", "floor": 5, "counts": {"card:oldjunk": 99}}),
            json.dumps({"seed": "1001", "floor": 22, "counts": {"relic:unknownrel": 2, "potion:weirdpot": 1}}),
        ]) + "\n",
        encoding="utf-8",
    )
    (p1 / "unknown_entities.jsonl").write_text(
        json.dumps({"seed": "1002", "floor": 56, "counts": {"card:modcard": 3, "power:custompw": 1}}) + "\n",
        encoding="utf-8",
    )

    agg = aggregate_unknown_telemetry([str(run0), str(run1)])
    assert agg["runs_with_telemetry"] == 2
    assert agg["total_hits"] == 7
    assert agg["by_kind"] == {"card": 3, "potion": 1, "relic": 2, "power": 1}
    assert agg["top"][0] == ["card:modcard", 3]

    metrics = analyze_latest(2, run_files=[str(run0), str(run1)])
    assert metrics is not None
    assert metrics["unknown_entities"] == agg

    # Non-matching seed must NOT be falsely consumed by fallback matching
    p2 = tmp_path / "p2" / "runs" / "IRONCLAD"
    p2.mkdir(parents=True)
    run2 = p2 / "run2.run"
    run2.write_text(json.dumps({
        "floor_reached": 12,
        "seed_played": "7777",
        "victory": False,
        "master_deck": ["Strike_R"],
    }), encoding="utf-8")
    (p2 / "unknown_entities.jsonl").write_text(
        json.dumps({"seed": "8888", "floor": 12, "counts": {"relic:mismatch": 5}}) + "\n",
        encoding="utf-8",
    )
    agg_mismatch = aggregate_unknown_telemetry([str(run2)])
    assert agg_mismatch["runs_with_telemetry"] == 0
    assert agg_mismatch["total_hits"] == 0


def test_aggregate_unknown_telemetry_prefers_telemetry_dir_outside_runs(tmp_path: Path) -> None:
    inst = tmp_path / "p3"
    runs_dir = inst / "runs" / "IRONCLAD"
    tel_dir = inst / "telemetry"
    runs_dir.mkdir(parents=True)
    tel_dir.mkdir(parents=True)

    run_a = runs_dir / "run_a.run"
    run_a.write_text(json.dumps({
        "floor_reached": 30,
        "seed_played": "4242",
        "victory": False,
        "master_deck": ["Strike_R"],
    }), encoding="utf-8")

    # Works when unknown_entities.jsonl lives solely in <inst>/telemetry/
    (tel_dir / "unknown_entities.jsonl").write_text(
        json.dumps({"seed": "4242", "floor": 30, "counts": {"relic:freshrel": 4}}) + "\n",
        encoding="utf-8",
    )
    agg_only_new = aggregate_unknown_telemetry([str(run_a)])
    assert agg_only_new["runs_with_telemetry"] == 1
    assert agg_only_new["total_hits"] == 4
    assert agg_only_new["top"] == [["relic:freshrel", 4]]

    # When both legacy runs/ and relocated telemetry/ have matching (seed, floor), telemetry/ wins
    (runs_dir / "unknown_entities.jsonl").write_text(
        json.dumps({"seed": "4242", "floor": 30, "counts": {"relic:stalelegacy": 9}}) + "\n",
        encoding="utf-8",
    )
    agg_pref = aggregate_unknown_telemetry([str(run_a)])
    assert agg_pref["runs_with_telemetry"] == 1
    assert agg_pref["total_hits"] == 4
    assert agg_pref["top"] == [["relic:freshrel", 4]]
