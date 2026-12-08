"""Tests for the ONNX input-width gate in scripts/deploy_model.py (2026-10-29).

Why this file exists: mod/src/main/resources/macro_model.onnx shipped an input width
of 788 while every checkpoint in checkpoints/coevolution is 791 wide. MacroInference
(T13) throws at construction when the width is not 791, so packaging that resource
produces a jar whose macro decisions all die at load time -- and the deploy pipeline
reported success, because nothing compared the model against the contract it ships to.
These tests pin the gate so a reused --skip-export cannot get through again.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import deploy_model as dm


def _fake_models(tmp_path, monkeypatch, dims):
    """Create placeholder files and stub onnx_input_dim with {filename: dim}."""
    for name in dims:
        (tmp_path / name).write_bytes(b"not really onnx")
    monkeypatch.setattr(dm, "MOD_RES", str(tmp_path))
    monkeypatch.setattr(dm, "onnx_input_dim", lambda path: dims[os.path.basename(path)])
    return tmp_path


def test_contract_accepts_the_shipping_widths(tmp_path, monkeypatch):
    _fake_models(tmp_path, monkeypatch, {"ai_model.onnx": 492, "macro_model.onnx": 860,
                                         "macro_critic.onnx": 491})
    assert dm.check_onnx_contract() == {
        "ai_model.onnx": 492, "macro_model.onnx": 860, "macro_critic.onnx": 491}


def test_stale_788_macro_model_aborts_before_buildinfo(tmp_path, monkeypatch, capsys):
    """A legacy 788/791-wide resource must stop the deploy expecting 860."""
    _fake_models(tmp_path, monkeypatch, {"ai_model.onnx": 492, "macro_model.onnx": 788,
                                         "macro_critic.onnx": 491})
    with pytest.raises(SystemExit):
        dm.check_onnx_contract()
    msg = capsys.readouterr().out
    assert "macro_model.onnx" in msg and "788" in msg and "860" in msg
    assert "Re-export from the checkpoint" in msg


def test_battle_width_is_also_enforced(tmp_path, monkeypatch, capsys):
    _fake_models(tmp_path, monkeypatch, {"ai_model.onnx": 456})
    with pytest.raises(SystemExit):
        dm.check_onnx_contract()
    msg = capsys.readouterr().out
    assert "ai_model.onnx" in msg and "456" in msg


def test_missing_battle_model_aborts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dm, "MOD_RES", str(tmp_path))
    with pytest.raises(SystemExit):
        dm.check_onnx_contract()
    assert "ai_model.onnx" in capsys.readouterr().out


def test_optional_critic_may_be_absent(tmp_path, monkeypatch):
    """A deploy without the critic export is allowed; the gate reports what it saw."""
    _fake_models(tmp_path, monkeypatch, {"ai_model.onnx": 492, "macro_model.onnx": 860})
    assert dm.check_onnx_contract() == {"ai_model.onnx": 492, "macro_model.onnx": 860}


def test_buildinfo_records_the_widths_it_validated():
    """build.info keys are written from the same dict, so a jar can be audited later."""
    src = open(dm.__file__, encoding="utf-8").read()
    assert chr(34) + "ai.input_dim=%d" + chr(34) in src
    assert chr(34) + "macro.input_dim=%d" + chr(34) in src
    assert chr(34) + "macro_critic.input_dim=%d" + chr(34) in src
    assert "1b/5" in src, "the contract step must print before buildinfo is written"
