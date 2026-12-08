# -*- coding: utf-8 -*-
"""Tests for the fixed-seed baseline discipline in scripts/real_gate.py.

Why: the 42.98 baseline was measured on RANDOM dungeon seeds. Once --seeds pins
the dungeons, the batch mean is a different random variable, so a verdict against
the old baseline cannot be read as "better" or "worse" -- only as a shipping
guardrail. These tests pin the three behaviours that make that honest:
  1. the baseline carries its provenance, and fixed seeds mark it not comparable;
  2. --baseline-floor / --baseline-boss give a comparable same-seed baseline and
     do change the verdict (they are not decoration);
  3. both the log and the recorded history entry say which baseline was used.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from scripts import real_gate as rg  # noqa: E402
from scripts import make_gate_seeds as mgs  # noqa: E402


def _metrics(avg_floor=43.0, boss_reach=1.0):
    return {"n": 25, "avg_floor": avg_floor, "floor_sd": 6.0, "floor_se": 1.2,
            "boss_reach": boss_reach, "act1_clear": 0.98, "act2_clear": 0.72,
            "act_score": 2.9, "max_floor": 51, "floor_p10": 30.0, "floor_p50": 44.0,
            "floor_p90": 51.0, "censor": {}, "killers": {}}


# --- the baseline record ----------------------------------------------------

def test_default_baseline_is_the_random_seed_legacy_batch_and_is_comparable():
    base, meta = rg.resolve_baseline()
    assert base["avg_floor"] == rg.BASELINE["avg_floor"]
    assert base["boss_reach"] == rg.BASELINE["boss_reach"]
    assert meta["source"] == rg.BASELINE_SOURCE_RANDOM_SEED
    # no --seeds, so the batch is drawn from the same distribution: fair to compare
    assert meta["comparable"] is True


def test_fixed_seeds_mark_the_legacy_baseline_not_comparable():
    _, meta = rg.resolve_baseline(fixed_seeds=True)
    assert meta["comparable"] is False
    assert "random-seed" in meta["source"]


def test_explicit_same_seed_baseline_is_comparable_and_keeps_other_fields():
    base, meta = rg.resolve_baseline(floor=41.25, boss=0.92, tag="same-seed rerun")
    assert meta == {"source": "explicit", "comparable": True}
    assert base["avg_floor"] == pytest.approx(41.25)
    assert base["boss_reach"] == pytest.approx(0.92)
    assert base["tag"] == "same-seed rerun"
    # fields the caller did not override must survive from BASELINE
    assert base["act1_clear"] == rg.BASELINE["act1_clear"]


def test_explicit_floor_alone_gets_a_default_tag():
    base, _ = rg.resolve_baseline(floor=40.0)
    assert base["tag"] == "explicit same-seed baseline"


# --- the verdict actually moves with the baseline ---------------------------

def test_same_metrics_flip_from_fail_to_pass_under_a_lower_same_seed_baseline():
    m = _metrics(avg_floor=41.0)  # 42.98 - 0.5 = 42.48 -> FAIL on the legacy baseline
    assert rg.make_entry("legacy", "pure", m)["verdict"] == "FAIL"
    base, meta = rg.resolve_baseline(floor=41.25)  # 41.25 - 0.5 = 40.75 -> PASS
    entry = rg.make_entry("same-seed", "pure", m, baseline=base, baseline_meta=meta)
    assert entry["verdict"] == "PASS"
    # ... and the recorded delta is against the SAME baseline the verdict used
    assert entry["delta_floor"] == pytest.approx(41.0 - 41.25, abs=1e-6)


def test_make_entry_records_baseline_provenance_in_both_regimes():
    e = rg.make_entry("t", "pure", _metrics())
    assert e["baseline_source"] == rg.BASELINE_SOURCE_RANDOM_SEED
    assert e["baseline_comparable"] is True
    assert e["baseline_floor"] == rg.BASELINE["avg_floor"]
    assert e["baseline_tag"] == rg.BASELINE["tag"]

    base, meta = rg.resolve_baseline(fixed_seeds=True)
    e2 = rg.make_entry("t2", "pure", _metrics(), baseline=base, baseline_meta=meta)
    assert e2["baseline_comparable"] is False
    assert e2["baseline_source"] == rg.BASELINE_SOURCE_RANDOM_SEED

    base3, meta3 = rg.resolve_baseline(floor=41.25, tag="ss")
    e3 = rg.make_entry("t3", "pure", _metrics(), baseline=base3, baseline_meta=meta3)
    assert (e3["baseline_source"], e3["baseline_comparable"], e3["baseline_floor"]) == ("explicit", True, 41.25)


# --- what the operator sees -------------------------------------------------

def test_not_comparable_block_labels_the_verdict_and_says_what_to_do(capsys):
    base, meta = rg.resolve_baseline(fixed_seeds=True)
    verdict = rg.print_baseline_block(_metrics(), baseline=base, baseline_meta=meta)
    out = capsys.readouterr().out
    assert verdict in ("PASS", "FAIL")
    assert "NOT COMPARABLE with this batch (fixed seeds vs random seeds)" in out
    assert "[NOT COMPARABLE: fixed seeds vs random seeds]" in out
    assert "[STAT][WARN]" in out
    assert "--baseline-floor" in out
    assert "roadmap-review" in out


def test_comparable_block_has_no_warning(capsys):
    base, meta = rg.resolve_baseline(floor=41.25)
    rg.print_baseline_block(_metrics(), baseline=base, baseline_meta=meta)
    out = capsys.readouterr().out
    assert "baseline source: explicit" in out
    assert "[STAT][WARN]" not in out
    assert "NOT COMPARABLE" not in out


# --- the CLI -----------------------------------------------------------------

@pytest.fixture()
def seed_file(tmp_path):
    """The first eight dungeons of the panel the current baseline was measured on.

    Derived from the baseline instead of hardcoding a master: when the panel moves,
    a hardcoded master silently turns this fixture into a FOREIGN seed set, and the
    test then passes for the wrong reason (it asserts silence).
    """
    master = json.load(open(os.path.join(ROOT, rg.BASELINE_FIXED_SEED["seeds"]),
                            encoding="utf-8"))["master"]
    p = tmp_path / "seeds.json"
    p.write_text(json.dumps(mgs.build_doc(master, 8)), encoding="utf-8")
    return p


@pytest.fixture()
def foreign_seed_file(tmp_path):
    """Dungeons no recorded baseline has ever played."""
    p = tmp_path / "foreign.json"
    p.write_text(json.dumps(mgs.build_doc(999001, 8)), encoding="utf-8")
    return p


def test_cli_warns_when_seeds_are_fixed_but_the_baseline_is_not(foreign_seed_file, capsys):
    # 2026-10-29: a fixed-seed batch that plays the dungeons of a fixed-seed
    # baseline IS comparable now (see test_gate_fixed_seed_baseline.py), so the
    # warning is about a seed set nobody has a baseline for.
    rc = rg.main(["--dual", "--dry-run", "4", "5", "t-discipline",
                  "--seeds", str(foreign_seed_file)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[GATE] WARNING: --seeds fixes the dungeons" in out
    assert "a different seed set" in out
    # the seed set is named, with its provenance, before any verdict is printed
    assert "[GATE] seeds: " in out
    assert "master=999001" in out


def test_cli_is_quiet_when_the_seed_set_has_a_baseline(seed_file, capsys, monkeypatch):
    # seed_file() is the first eight dungeons of the CURRENT baseline panel, i.e. a
    # subset of the set the fixed-seed baseline was measured on.
    # The jar identity is pinned to the baseline's own, because this test is about
    # the SEED SET: whatever model happens to be installed (2026-10-29: ep11-rung1)
    # must not decide whether the seed-coverage path is exercised.
    monkeypatch.setattr(rg, "read_jar_buildinfo", lambda: {
        "build_tag": rg.BASELINE_FIXED_SEED["tag"],
        "onnx_sha": rg.BASELINE_FIXED_SEED["onnx_sha"],
        "macro_onnx_sha": rg.BASELINE_FIXED_SEED["macro_onnx_sha"],
        "sim_version": rg.BASELINE_FIXED_SEED["sim_version"]})
    rc = rg.main(["--dual", "--dry-run", "4", "5", "t-discipline3",
                  "--seeds", str(seed_file)])
    out = capsys.readouterr().out
    assert rc == 0
    # no "this batch is not the experiment the baseline recorded" warning
    assert "not the experiment the baseline recorded" not in out


def test_cli_accepts_an_explicit_same_seed_baseline(seed_file, capsys):
    rc = rg.main(["--dual", "--dry-run", "4", "5", "t-discipline2",
                  "--seeds", str(seed_file),
                  "--baseline-floor", "41.25", "--baseline-boss", "0.92",
                  "--baseline-tag", "same-seed baseline 2x25"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "[GATE] explicit baseline: avg 41.25 | boss 92% | tag same-seed baseline 2x25" in out
    assert "[GATE] WARNING: --seeds fixes the dungeons" not in out


def test_cli_says_a_bare_tag_is_ignored(seed_file, capsys):
    rc = rg.main(["--dual", "--dry-run", "4", "5", "t-discipline3",
                  "--seeds", str(seed_file), "--baseline-tag", "orphan"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "note: --baseline-tag is ignored without --baseline-floor/--baseline-boss" in out


def test_cli_without_seeds_never_warns_about_comparability(capsys):
    rc = rg.main(["--dual", "--dry-run", "4", "5", "t-discipline4"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "NOT COMPARABLE" not in out
