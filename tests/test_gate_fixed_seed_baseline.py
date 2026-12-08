import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import real_gate as rg  # noqa: E402
import make_gate_seeds as mgs  # noqa: E402

SEEDS = os.path.join(ROOT, rg.BASELINE_FIXED_SEED["seeds"])
# The identity of the jar the fixed-seed baseline was measured on. It is read off
# the baseline itself, because a test that hardcodes it goes stale silently and
# then pins the WRONG experiment (that is how the 35.18 baseline outlived two epochs).
DEPLOYED = {"build_tag": rg.BASELINE_FIXED_SEED["tag"],
            "onnx_sha": rg.BASELINE_FIXED_SEED["onnx_sha"],
            "macro_onnx_sha": rg.BASELINE_FIXED_SEED["macro_onnx_sha"],
            "sim_version": rg.BASELINE_FIXED_SEED["sim_version"]}


def _subset_seeds(tmp_path, n=25):
    """The first n dungeons of the baseline panel, in the baseline's own schema."""
    doc = json.load(open(SEEDS, encoding="utf-8"))
    out = tmp_path / "half.json"
    json.dump(dict(doc, n=n, seeds=doc["seeds"][:n]), open(out, "w"))
    return str(out)


def test_fixed_seed_baseline_matches_the_recorded_numbers():
    b = rg.BASELINE_FIXED_SEED
    assert b["tag"] == "coevolve-ep12-epoch5-prior-2x25"
    assert os.path.exists(SEEDS)
    assert b["onnx_sha"] and b["macro_onnx_sha"] and b["sim_version"]
    assert [round(x, 2) for x in b["batches"]] == [42.96, 33.44]
    assert b["avg_floor"] == pytest.approx(sum(b["batches"]) / len(b["batches"]), abs=0.01)
    # The control arm is part of what these weights are worth; a search arm that
    # moves without it is a search-layer question, not a model one. It is None for
    # the ep5c panel -- not re-measured there -- and None must not be read as 0.
    assert b["pure_avg_floor"] is None


def test_the_two_halves_of_this_panel_are_far_apart():
    """The record has to keep saying this, because the mean hides it.

    42.96 vs 33.44 on one panel with identical weights is dungeon luck; a reader
    who only sees 38.20 will treat +-1 floor as signal. Assert the spread so that a
    future edit that flattens the batches (or replaces them with a smoothed mean)
    fails instead of quietly deleting the evidence.
    """
    b = rg.BASELINE_FIXED_SEED
    spread = abs(b["batches"][0] - b["batches"][1])
    assert spread > 9.0
    # And the pooled floor must stay the plain mean of the halves.
    assert b["avg_floor"] == pytest.approx(sum(b["batches"]) / 2, abs=0.01)


def test_the_baseline_panel_is_reproducible():
    """A baseline on an unverifiable seed file cannot be re-measured later."""
    doc = json.load(open(SEEDS, encoding="utf-8"))
    assert doc["master"] == 20261031
    assert mgs.check_doc(doc) == []
    assert len(doc["seeds"]) % (rg.BASELINE_FIXED_SEED["n_batches"]) == 0


def test_same_seeds_and_same_jar_is_comparable(tmp_path):
    base, meta = rg.resolve_baseline(fixed_seeds=True, identity=DEPLOYED,
                                     seeds_path=_subset_seeds(tmp_path))
    assert base["tag"] == rg.BASELINE_FIXED_SEED["tag"]
    assert meta["comparable"] is True
    assert meta["source"] == rg.BASELINE_FIXED_SEED_SOURCE


def test_a_foreign_seed_makes_it_not_comparable(tmp_path):
    out = tmp_path / "foreign.json"
    json.dump({"seeds": ["1", "2", "3"]}, open(out, "w"))
    _base, meta = rg.resolve_baseline(fixed_seeds=True, identity=DEPLOYED,
                                      seeds_path=str(out))
    assert meta["comparable"] is False
    assert "a different seed set" in meta["reasons"]


def test_a_different_jar_makes_it_not_comparable():
    other = dict(DEPLOYED, onnx_sha="deadbeefdeadbeef")
    _base, meta = rg.resolve_baseline(fixed_seeds=True, identity=other, seeds_path=SEEDS)
    assert meta["comparable"] is False
    assert "a different model is deployed" in meta["reasons"]
    assert meta["identity_mismatch"]


def test_without_a_seed_file_the_random_seed_path_is_unchanged():
    # Backward compatibility: no --seeds means no evidence about which dungeons
    # were played, so the fixed-seed baseline cannot be claimed.
    base, meta = rg.resolve_baseline(fixed_seeds=True)
    assert base["tag"] == rg.BASELINE["tag"]
    assert meta["reasons"] == ["fixed seeds vs random seeds"]


def test_the_printed_block_says_which_baseline_and_why(tmp_path, capsys):
    base, meta = rg.resolve_baseline(fixed_seeds=True, identity=DEPLOYED,
                                     seeds_path=_subset_seeds(tmp_path))
    metrics = {"n": 25, "avg_floor": 36.0, "boss_reach": 0.96, "act1_reach": 0.9,
               "act1_clear": 0.8, "act2_reach": 0.5, "act2_clear": 0.4,
               "act3_reach": 0.2, "act3_clear": 0.1, "act4_reach": 0.0,
               "heart_reach": 0.0, "win_rate": 0.0, "max_floor": 50,
               "floor_sd": 13.0, "floor_se": 2.6, "floor_p10": 16, "floor_p50": 33,
               "floor_p90": 50, "act_score": 1.0, "censor": {},
               "smiths": 1, "rests": 2, "upgraded_cards": 4, "total_cards": 40,
               "potion_runs": 0, "killers": []}
    rg.print_baseline_block(metrics, baseline=base, baseline_meta=meta)
    out = capsys.readouterr().out
    assert rg.BASELINE_FIXED_SEED["tag"] in out
    assert "NOT COMPARABLE" not in out
    assert "VERDICT" in out or "PASS" in out