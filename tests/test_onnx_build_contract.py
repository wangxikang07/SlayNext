"""Tests for scripts/check_onnx_contract.py -- the build-path half of the width gate.

deploy_model.py refuses to *deploy* a mis-sized ONNX. build_mod.ps1 can be run on
its own, though, and it copies whatever sits in mod/src/main/resources straight into
the jar and then into the game's mods directory. On 2026-10-16 that directory held a
788-wide macro model; MacroInference's constructor (T13) throws
"input dimension is 788, but production deployment strictly requires 791" unless the
legacy override is set, so that jar cannot make a single macro decision.

These tests pin the build-path wrapper, and pin the fact that build_mod.ps1 actually
calls it *before* it copies anything into the package.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import check_onnx_contract as coc

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_PS1 = os.path.join(REPO, "mod", "build_mod.ps1")
MACRO_JAVA = os.path.join(REPO, "mod", "src", "main", "java", "com", "stsai", "MacroInference.java")


def _fake(tmp_path, monkeypatch, dims, unreadable=()):
    for name in dims:
        (tmp_path / name).write_bytes(b"not really onnx")
    monkeypatch.setattr(coc, "onnx_input_dim", lambda path: dims[os.path.basename(path)])
    for name in unreadable:
        def boom(path, _n=name):
            if os.path.basename(path) == _n:
                raise ValueError("InvalidProtobuf")
            return dims[os.path.basename(path)]
        monkeypatch.setattr(coc, "onnx_input_dim", boom)


GOOD = {"ai_model.onnx": 492, "macro_model.onnx": 860, "macro_critic.onnx": 491}


def test_shipping_widths_pass_and_are_reported(tmp_path, monkeypatch, capsys):
    _fake(tmp_path, monkeypatch, GOOD)
    assert coc.main(["--res-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "macro_model.onnx=860" in out and "ai_model.onnx=492" in out


def test_stale_788_macro_model_fails_the_build(tmp_path, monkeypatch, capsys):
    """A stale 788-wide macro model must fail the build gate expecting 860."""
    dims = dict(GOOD, **{"macro_model.onnx": 788})
    _fake(tmp_path, monkeypatch, dims)
    assert coc.main(["--res-dir", str(tmp_path), "--for-build"]) == 1
    out = capsys.readouterr().out
    assert "refusing to package this jar" in out
    assert "macro_model.onnx is 788 wide, this build requires 860" in out
    assert "Re-export from a checkpoint" in out


def test_missing_ai_model_is_fatal_but_missing_macro_is_tolerated(tmp_path, monkeypatch, capsys):
    (tmp_path / "macro_model.onnx").write_bytes(b"x")
    monkeypatch.setattr(coc, "onnx_input_dim", lambda path: 860)
    assert coc.main(["--res-dir", str(tmp_path), "--quiet"]) == 1
    assert "no battle model at all" in capsys.readouterr().out

    (tmp_path / "ai_model.onnx").write_bytes(b"x")
    (tmp_path / "macro_model.onnx").unlink()
    monkeypatch.setattr(coc, "onnx_input_dim", lambda path: 492)
    assert coc.main(["--res-dir", str(tmp_path)]) == 0
    assert "macro_model.onnx=absent" in capsys.readouterr().out


def test_unreadable_model_is_a_violation_not_a_skip(tmp_path, monkeypatch, capsys):
    dims = dict(GOOD)
    (tmp_path / "ai_model.onnx").write_bytes(b"x")
    (tmp_path / "macro_model.onnx").write_bytes(b"x")
    (tmp_path / "macro_critic.onnx").write_bytes(b"x")
    monkeypatch.setattr(coc, "onnx_input_dim",
                        lambda p: (_ for _ in ()).throw(ValueError("InvalidProtobuf")))
    assert coc.main(["--res-dir", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "could not be read (ValueError: InvalidProtobuf)" in out


def test_contract_matches_the_java_loader():
    """The widths the build enforces must be the widths MacroInference enforces."""
    with open(MACRO_JAVA, encoding="utf-8") as f:
        src = f.read()
    assert "strictly requires 860" in src
    assert "expectedDim != 860 || inputVector.length != 860" in src
    assert coc.allowed_widths(coc.ONNX_INPUT_CONTRACT["macro_model.onnx"]) == (860,)
    assert coc.allowed_widths(coc.ONNX_INPUT_CONTRACT["ai_model.onnx"]) == (492,)
    assert set(coc.allowed_widths(coc.ONNX_INPUT_CONTRACT["macro_critic.onnx"])) == {420, 423, 491}


def test_build_script_checks_before_it_packages():
    with open(BUILD_PS1, encoding="utf-8") as f:
        src = f.read()
    check = src.index("check_onnx_contract.py")
    package = src.index("# 3. Package JAR")
    assert check < package, "the width gate must run before the resources are copied into the jar"
    assert "--for-build" in src
    assert re.search(r"if \(\$LASTEXITCODE -ne 0\)", src[check:check + 400])
    assert "MODEL CONTRACT FAILURE" in src
