"""Tests for scripts/stamp_buildinfo.py -- a jar's identity comes from its bytes.

Context: `mod/src/main/resources/buildinfo.properties` was a committed file
claiming `tag=coevolve-20k-step8192-act4` / `sim.version=fidelity36-act4-heart-epoch2`
while the tree's engine was epoch 5, and build_mod.ps1 copied it verbatim into
every locally built jar. real_gate.py read that copy and believed it. The fix is
that the file is generated from the ONNX files being packaged, and that
sim.version (the rules) is never taken from a checkpoint (the weights).
"""
import os
import sys
import zipfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import deploy_model as dm
from scripts import stamp_buildinfo as sb
from slay_next.engine_version import SIM_VERSION

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_PS1 = os.path.join(REPO, "mod", "build_mod.ps1")
DEPLOY_PY = os.path.join(REPO, "scripts", "deploy_model.py")

DIMS = {"ai_model.onnx": 492, "macro_model.onnx": 860, "macro_critic.onnx": 491}


def _models(tmp_path, names=("ai_model.onnx", "macro_model.onnx", "macro_critic.onnx")):
    for name in names:
        (tmp_path / name).write_bytes(b"onnx-" + name.encode())
    return tmp_path


def _dim(path):
    return DIMS[os.path.basename(path)]


def _read(path):
    out = {}
    with open(path, encoding="ascii") as f:
        for line in f:
            line = line.strip()
            if line:
                k, _, v = line.partition("=")
                out[k] = v
    return out


def test_stamp_records_the_bytes_it_saw(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "onnx_input_dim", _dim)
    _models(tmp_path)
    out = tmp_path / "buildinfo.properties"
    info = sb.stamp(res_dir=str(tmp_path), tag="local-build", out=str(out))
    got = _read(out)

    assert got["build.tag"] == "local-build"
    assert got["ai.input_dim"] == "492"
    assert got["macro.input_dim"] == "860"
    assert got["macro_critic.input_dim"] == "491"
    assert got["onnx.sha256"] == dm.sha256_of(str(tmp_path / "ai_model.onnx"))
    assert got["macro_onnx.sha256"] == dm.sha256_of(str(tmp_path / "macro_model.onnx"))
    assert got["sim.version"] == SIM_VERSION
    assert got["ckpt.sim_version"] == "unknown"
    assert info["build.tag"] == "local-build"


def test_rules_epoch_never_comes_from_the_checkpoint(tmp_path, monkeypatch):
    """A checkpoint trained under an old epoch must not relabel the rules."""
    monkeypatch.setattr(sb, "onnx_input_dim", _dim)
    _models(tmp_path)
    out = tmp_path / "buildinfo.properties"
    sb.stamp(res_dir=str(tmp_path), ckpt_meta={"sim_version": "fidelity36-act4-heart-epoch2"},
             out=str(out))
    got = _read(out)
    assert got["sim.version"] == SIM_VERSION
    assert got["sim.version"] != "fidelity36-act4-heart-epoch2"
    assert got["ckpt.sim_version"] == "fidelity36-act4-heart-epoch2"


def test_no_battle_model_refuses_to_stamp(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sb, "onnx_input_dim", _dim)
    (tmp_path / "macro_model.onnx").write_bytes(b"x")
    assert sb.main(["--res-dir", str(tmp_path), "--quiet"]) == 1
    out = capsys.readouterr().out
    assert "[BUILDINFO][ABORT]" in out and "nothing to stamp" in out


def test_java_only_rebuild_tolerates_missing_macro(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "onnx_input_dim", _dim)
    _models(tmp_path, names=("ai_model.onnx",))
    out = tmp_path / "buildinfo.properties"
    sb.stamp(res_dir=str(tmp_path), out=str(out))
    got = _read(out)
    assert got["macro_onnx.sha256"] == "none"
    assert got["macro.input_dim"] == "-1"
    assert got["onnx.sha256"] != "none"


def test_real_gate_can_read_what_we_stamp(tmp_path, monkeypatch):
    """The stamper and the gate must agree on key names, or the guard is blind."""
    from scripts import real_gate as rg

    monkeypatch.setattr(sb, "onnx_input_dim", _dim)
    _models(tmp_path)
    out = tmp_path / "buildinfo.properties"
    sb.stamp(res_dir=str(tmp_path), tag="local-build", out=str(out))

    jar = tmp_path / "stsai-mod.jar"
    with zipfile.ZipFile(jar, "w") as z:
        z.write(out, "buildinfo.properties")
    monkeypatch.setattr(rg, "DEPLOYED_JAR", str(jar))
    info = rg.read_jar_buildinfo()
    assert info["build_tag"] == "local-build"
    assert info["sim_version"] == SIM_VERSION
    assert info["onnx_sha"] == dm.sha256_of(str(tmp_path / "ai_model.onnx"))[:16]
    # ... and a local build is not the deployed model, so the gate must say so.
    assert rg.model_identity_mismatch(info)


def test_build_stamps_before_it_packages(tmp_path):
    with open(BUILD_PS1, encoding="utf-8") as f:
        src = f.read()
    stamp_at = src.index("stamp_buildinfo.py")
    package_at = src.index("# 3. Package JAR")
    assert stamp_at < package_at, "buildinfo must be stamped before resources are copied"
    assert "BUILDINFO STAMP FAILURE" in src
    # No fallback identity: a jar that cannot say what it is must not be packaged.
    assert "unversioned" not in src


def test_deploy_hands_its_identity_to_the_build():
    with open(DEPLOY_PY, encoding="utf-8") as f:
        src = f.read()
    assert '"STSAI_BUILD_TAG"' in src
    assert src.index("STSAI_BUILD_TAG") < src.index("build_mod.ps1\")")
    # ... and there must be exactly one formatter of the file in the tree: the
    # split between "deploy writes it" and "build copies whatever it finds" is
    # how a local jar ended up carrying a deployment's identity.
    assert src.count('"build.tag=%s" % tag,') == 1


def _write_ckpt(path, payload):
    torch = pytest.importorskip("torch")
    torch.save(payload, str(path))
    return str(path)


def test_battle_checkpoint_metadata_is_not_unknown(tmp_path):
    """A battle checkpoint calls its counters done/best_floor; buildinfo must say 512."""
    ck = _write_ckpt(tmp_path / "latest_battle.pt", {
        "done": 512, "best_floor": 41.25, "sim_version": SIM_VERSION,
        "ema": {}, "model_state_dict": {},
    })
    meta = dm.ckpt_metadata(ck)
    assert meta["iter"] == 512, "ckpt.iter would ship as unknown for a real checkpoint"
    assert meta["best_score"] == 41.25
    assert meta["sim_version"] == SIM_VERSION


def test_metadata_falls_back_to_the_macro_checkpoint_in_the_same_directory(tmp_path):
    torch = pytest.importorskip("torch")
    (tmp_path / "latest_macro.pt").write_bytes(b"")
    torch.save({"done": 256, "best_score": 39.8, "sim_version": SIM_VERSION},
               str(tmp_path / "latest_macro.pt"))
    ck = _write_ckpt(tmp_path / "latest_battle.pt", {"ema": {}, "model_state_dict": {}})
    meta = dm.ckpt_metadata(ck)
    assert meta["iter"] == 256
    assert meta["best_score"] == 39.8


def test_missing_metadata_is_written_as_unknown_not_as_a_question_mark(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "onnx_input_dim", _dim)
    _models(tmp_path)
    shas, dims = sb.measure(str(tmp_path))
    out = tmp_path / "buildinfo.properties"
    sb.stamp(str(tmp_path), tag="t", ckpt_label="c.pt", ckpt_meta={}, out=str(out))
    got = _read(str(out))
    assert got["ckpt.iter"] == "unknown"
    assert got["ckpt.best_score"] == "unknown"
    assert "?" not in open(str(out), encoding="ascii").read()
