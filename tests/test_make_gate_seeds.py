# -*- coding: utf-8 -*-
"""Tests for scripts/make_gate_seeds.py (fixed gate seed sets with provenance).

Why this file exists: a fixed seed set is only worth having if it is the SAME
set tomorrow, and if a reader can tell whether the baseline was measured on it.
The generator is therefore pinned two ways here -- the derivation itself, and the
refusal paths (legacy files, hand edits, clobbering a file a baseline points at).
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts import make_gate_seeds as mgs


def test_derivation_is_pinned_byte_for_byte():
    # Golden values: if splitmix64 or the fold changes, every historical gate seed
    # file silently becomes "wrong", so this test is the anchor for that promise.
    assert mgs.splitmix64(0) == 0xE220A8397B1DCDAF
    # computed from the definition, then confirmed against the module itself
    assert mgs.derive_seed(20261029, 0) == 105747195
    assert mgs.derive_seed(20261029, 1) == 678719880
    # and the same master must always give the same file
    assert mgs.derive_seed(1, 0) == mgs.derive_seed(1, 0)


def test_same_master_reproduces_and_different_master_does_not():
    a = mgs.generate(20261029, 50)
    assert a == mgs.generate(20261029, 50)
    b = mgs.generate(20261030, 50)
    assert len(set(a) & set(b)) <= 2


def test_seeds_are_distinct_and_inside_the_documented_range():
    seeds = mgs.generate(7, 200)
    assert len(seeds) == 200 and len(set(seeds)) == 200
    assert all(1 <= s <= mgs.SEED_MAX for s in seeds)


def test_generate_refuses_to_return_short_sets():
    assert len(mgs.generate(3, 1)) == 1
    with pytest.raises(RuntimeError):
        # simulate a hash that always collides
        original = mgs.derive_seed
        try:
            mgs.derive_seed = lambda _m, _i: 42
            mgs.generate(1, 3)
        finally:
            mgs.derive_seed = original


def test_check_accepts_a_generated_file_and_rejects_an_edited_one():
    doc = mgs.build_doc(20261029, 10)
    assert mgs.check_doc(doc) == []
    tampered = json.loads(json.dumps(doc))
    tampered["seeds"][3] = "12345"
    problems = mgs.check_doc(tampered)
    assert any("do not match splitmix64" in p for p in problems), problems


def test_check_reports_a_legacy_bare_list_as_unreproducible():
    problems = mgs.check_doc([900017309, 900295025])
    assert problems and "no master" in problems[0]


def test_check_flags_the_repo_legacy_files_as_unreproducible():
    # data/confirm_seeds_100.json predates this generator; the point of the check is
    # to SAY so, not to pretend the baseline is reproducible.
    legacy = os.path.join(ROOT, "data", "confirm_seeds_100.json")
    if not os.path.exists(legacy):
        pytest.skip("legacy seed file not present")
    with open(legacy, "r", encoding="utf-8") as f:
        assert mgs.check_doc(json.load(f))


def test_cli_writes_then_refuses_to_overwrite_then_force_wins(tmp_path, capsys):
    out = str(tmp_path / "seeds.json")
    assert mgs.main(["--n", "8", "--out", out]) == 0
    first = json.load(open(out, encoding="utf-8"))
    assert first["n"] == 8 and len(first["seeds"]) == 8
    # same file, no --force: refuse (a seed file that changes under a baseline is
    # worse than no seed file)
    assert mgs.main(["--n", "8", "--master", "5", "--out", out]) == 1
    assert json.load(open(out, encoding="utf-8"))["master"] == mgs.DEFAULT_MASTER
    assert mgs.main(["--n", "8", "--master", "5", "--out", out, "--force"]) == 0
    assert json.load(open(out, encoding="utf-8"))["master"] == 5
    assert mgs.main(["--check", out]) == 0


def test_cli_check_fails_on_a_tampered_file(tmp_path, capsys):
    out = str(tmp_path / "seeds.json")
    assert mgs.main(["--n", "5", "--out", out]) == 0
    doc = json.load(open(out, encoding="utf-8"))
    doc["seeds"][0] = "7"
    json.dump(doc, open(out, "w", encoding="utf-8"))
    assert mgs.main(["--check", out]) == 1
    assert "do not match splitmix64" in capsys.readouterr().out


def test_generated_file_loads_through_the_gate_seed_loader(tmp_path):
    out = str(tmp_path / "seeds.json")
    assert mgs.main(["--n", "6", "--out", out]) == 0
    scripts_dir = os.path.join(ROOT, "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from parallel_real_run import load_seeds_file

    loaded = load_seeds_file(out)
    doc = json.load(open(out, encoding="utf-8"))
    assert loaded == doc["seeds"]  # same order: pairing matches on seed_played


def test_a_slice_of_a_panel_stays_reproducible(tmp_path, capsys):
    """The 2x25 protocol plays one panel in two batches; a half must verify too.

    Before this existed the half files carried no master at all and the gate logged
    "provenance BROKEN -- schema is None", which is how an unverifiable seed set gets
    quietly reused for a second comparison.
    """
    full, half = str(tmp_path / "full.json"), str(tmp_path / "half2.json")
    assert mgs.main(["--master", "20261030", "--n", "50", "--out", full]) == 0
    assert mgs.main(["--master", "20261030", "--n", "25", "--offset", "25",
                     "--out", half]) == 0
    assert mgs.main(["--check", half]) == 0
    out = capsys.readouterr().out
    assert "slice offset=25" in out and "reproducible" in out
    doc_full = json.load(open(full, encoding="utf-8"))
    doc_half = json.load(open(half, encoding="utf-8"))
    assert doc_half["seeds"] == doc_full["seeds"][25:]
    assert doc_half["derived_from"] == {"master": 20261030, "offset": 25}


def test_a_slice_with_the_wrong_offset_is_caught(tmp_path):
    """A half that claims the wrong rows is a rerun of a spent panel, so refuse it."""
    half = str(tmp_path / "half.json")
    assert mgs.main(["--master", "20261030", "--n", "25", "--offset", "25",
                     "--out", half]) == 0
    doc = json.load(open(half, encoding="utf-8"))
    doc["derived_from"]["offset"] = 0
    json.dump(doc, open(half, "w", encoding="utf-8"))
    assert mgs.main(["--check", half]) == 1
