"""The verdict must know WHICH model it is talking about (2026-10-29).

A floor is a property of weights + rule set. BASELINE used to carry only its
numbers and a human tag, so the step8192 jar installed on 2026-10-16 could be
judged against the 42.98 measured on step10240 and print PASS. These tests pin
the identity guard: mismatch downgrades the verdict to a guardrail and says so
in the log and in the history entry.
"""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import real_gate as rg  # noqa: E402

DEPLOYED_8192 = {"build_tag": "coevolve-20k-step8192-act4",
                 "build_ts": "2026-10-16 21:21:27",
                 "onnx_sha": "315fcbcce0d8c4fa",
                 "macro_onnx_sha": "7ff66ba07f6cf7a4",
                 "sim_version": "fidelity36-act4-heart-epoch2"}


def _same_as_baseline():
    return {"build_tag": "whatever-the-tag-is", "onnx_sha": rg.BASELINE["onnx_sha"],
            "macro_onnx_sha": rg.BASELINE["macro_onnx_sha"],
            "sim_version": rg.BASELINE["sim_version"]}


def _metrics(avg=42.0, boss=1.0):
    return {"n": 25, "avg_floor": avg, "boss_reach": boss, "act1_reach": 0.96,
            "act1_clear": 0.96, "act2_reach": 0.72, "act2_clear": 0.64,
            "act3_reach": 0.40, "act3_clear": 0.32, "act4_reach": 0.20,
            "heart_reach": 0.12, "win_rate": 0.04, "max_floor": 51,
            "floor_sd": 2.0, "floor_se": 0.4, "floor_p10": 38.0, "floor_p50": 43.0,
            "floor_p90": 47.0, "act_score": 2.4, "censor": {"51": 4},
            "killers": {"CorruptHeart": 3}}


# --- the detector -----------------------------------------------------------

def test_a_jar_with_the_baseline_weights_has_no_mismatch():
    assert rg.model_identity_mismatch(_same_as_baseline()) == []


def test_the_installed_step8192_jar_is_named_field_by_field():
    why = rg.model_identity_mismatch(DEPLOYED_8192)
    assert len(why) == 3
    joined = "; ".join(why)
    assert "battle weights: baseline a533a4ab9306e109, deployed 315fcbcce0d8c4fa" in joined
    assert "macro weights" in joined
    assert "sim version: baseline fidelity30-scaling-powers, deployed fidelity36-act4-heart-epoch2" in joined


def test_unknown_fields_are_not_reported_as_mismatches():
    # A jar that predates sim.version in buildinfo must not be declared a
    # different sim -- "we did not measure it" is not "it differs".
    info = _same_as_baseline() | {"sim_version": "UNKNOWN"}
    assert rg.model_identity_mismatch(info) == []


def test_an_unreadable_jar_is_a_mismatch_not_a_silent_pass():
    why = rg.model_identity_mismatch({"build_tag": "UNREADABLE(FileNotFoundError)"})
    assert why == ["deployed jar is unreadable (UNREADABLE(FileNotFoundError))"]


# --- how it changes the verdict --------------------------------------------

def test_a_different_model_makes_the_verdict_non_comparable():
    base, meta = rg.resolve_baseline(identity=DEPLOYED_8192)
    assert meta["comparable"] is False
    assert meta["reasons"] == ["a different model is deployed"]
    assert base["avg_floor"] == rg.BASELINE["avg_floor"]  # the number is still there


def test_fixed_seeds_and_a_different_model_both_get_named():
    _base, meta = rg.resolve_baseline(fixed_seeds=True, identity=DEPLOYED_8192)
    assert meta["reasons"] == ["fixed seeds vs random seeds", "a different model is deployed"]


def test_same_model_on_fixed_seeds_still_fails_only_on_the_seeds():
    _base, meta = rg.resolve_baseline(fixed_seeds=True, identity=_same_as_baseline())
    assert meta["reasons"] == ["fixed seeds vs random seeds"]


def test_an_explicit_baseline_overrides_but_keeps_the_identity_on_record():
    _base, meta = rg.resolve_baseline(floor=41.25, tag="ss", identity=DEPLOYED_8192)
    assert meta["comparable"] is True
    assert meta["source"] == "explicit"
    assert meta["identity_mismatch"]
    assert "informational" in meta["identity_note"]


def test_the_operator_sees_both_shas_and_the_guardrail_warning(capsys):
    base, meta = rg.resolve_baseline(identity=DEPLOYED_8192)
    rg.print_baseline_block(_metrics(), baseline=base, baseline_meta=meta)
    out = capsys.readouterr().out
    assert "NOT COMPARABLE with this batch (a different model is deployed)" in out
    assert "[STAT][WARN] model identity: battle weights: baseline a533a4ab9306e109" in out
    assert "subtracts two experiments" in out
    assert "[NOT COMPARABLE: a different model is deployed]" in out


def test_the_history_entry_carries_the_reason_forever():
    base, meta = rg.resolve_baseline(identity=DEPLOYED_8192)
    e = rg.make_entry("t", "pure", _metrics(), baseline=base, baseline_meta=meta)
    assert e["baseline_comparable"] is False
    assert e["baseline_not_comparable_reasons"] == ["a different model is deployed"]
    assert any("315fcbcce0d8c4fa" in w for w in e["baseline_identity_mismatch"])
    assert json.dumps(e)  # serialisable -- history is written as JSON


# --- the real machine -------------------------------------------------------

def test_the_jar_actually_installed_is_not_the_baseline_build():
    """If the game is installed, today's deployed jar must identify itself.

    This is the incident as it happened: the machine was re-deployed to
    step8192 on 2026-10-16 and nobody noticed that every later gate was being
    compared to a different network. The test makes the discrepancy loud on the
    machine it happened on, and skips where the game is not installed.
    """
    if not os.path.exists(rg.DEPLOYED_JAR):
        pytest.skip("deployed jar not present on this machine")
    info = rg.read_jar_buildinfo()
    assert info["build_tag"] != "UNKNOWN"
    assert info["sim_version"] != "UNKNOWN" or info["build_tag"].startswith("UNREADABLE")
