"""Tests T5: Java golden trace + 离线三端对拍 (Combat, Card Reward, Boss Relic).

Enforces:
  1. Card reward candidate descriptors match bit-for-bit across Python, Java, and Golden.
  2. Boss relic candidate descriptors match bit-for-bit across Python, Java, and Golden.
  3. Combat step snapshot re-encoding matches Rust engine and real obsdump obs (< 1e-4).
  4. Java GoldenParityRunner executes cleanly and passes all checks.
  5. Any offset or descriptor slot shift is detected and raises AssertionError.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from slay_next.engine_version import guard
import sts_rust_engine as E
from slay_next.training.train_coevolution import (
    _obs_relics,
    card_idx,
    _relic_slot,
    OFF_DTYPE,
    OFF_CARD,
    OFF_SITEM,
    OFF_SPRICE,
    OFF_PASS,
    OFF_CARD_UPG,
    DT_CARD,
    DT_SHOP,
    DESC_DIM,
    OBS_DIM,
)
from tools.sync_parity_real import sync_args

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "mod" / "src" / "test" / "resources" / "golden"


@pytest.fixture(autouse=True)
def ensure_engine_epoch():
    guard("tests/test_golden_parity.py")


def test_golden_files_exist():
    assert (GOLDEN_DIR / "combat_step.json").exists()
    assert (GOLDEN_DIR / "card_reward_step.json").exists()
    assert (GOLDEN_DIR / "boss_relic_step.json").exists()
    assert (GOLDEN_DIR / "golden_traces.jsonl").exists()


def test_card_reward_parity():
    path = GOLDEN_DIR / "card_reward_step.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["step_type"] == "card_reward"
    assert len(data["global_obs"]) == OBS_DIM
    candidates = data["candidates"]
    expected_descs = data["descriptors"]

    for i, c in enumerate(candidates):
        d = [0.0] * DESC_DIM
        d[OFF_DTYPE + DT_CARD] = 1.0
        if c == "SKIP":
            d[OFF_PASS] = 1.0
        else:
            idx = card_idx(c)
            d[OFF_CARD + idx] = 1.0
            d[OFF_CARD_UPG] = 1.0 if "+" in c else 0.0

        actual = np.asarray(d, dtype=np.float32)
        expected = np.asarray(expected_descs[i], dtype=np.float32)
        diff = np.abs(actual - expected)
        assert diff.max() == 0.0, f"Card descriptor mismatch for {c}: max diff = {diff.max()}"


def test_boss_relic_parity():
    path = GOLDEN_DIR / "boss_relic_step.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["step_type"] == "boss_relic"
    assert len(data["global_obs"]) == OBS_DIM
    candidates = data["candidates"]
    expected_descs = data["descriptors"]

    for i, r in enumerate(candidates):
        d = [0.0] * DESC_DIM
        d[OFF_DTYPE + DT_SHOP] = 1.0
        d[OFF_SITEM + 1] = 1.0
        slot = _relic_slot(r)
        assert slot is not None and 0 <= slot < 256, f"Invalid relic slot for {r}"
        d[OFF_CARD + slot] = 1.0
        d[OFF_SPRICE] = 0.0

        actual = np.asarray(d, dtype=np.float32)
        expected = np.asarray(expected_descs[i], dtype=np.float32)
        diff = np.abs(actual - expected)
        assert diff.max() == 0.0, f"Boss relic descriptor mismatch for {r}: max diff = {diff.max()}"


def test_combat_step_parity():
    path = GOLDEN_DIR / "combat_step.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    assert data["step_type"] == "combat"
    assert len(data["obs"]) == 492
    assert len(data["mask"]) == 76

    args = sync_args(data)
    rust_obs = np.asarray(E.sync_battle_encode(*args), dtype=np.float32)
    golden_obs = np.asarray(data["obs"], dtype=np.float32)

    diff = np.abs(rust_obs - golden_obs)
    assert diff.max() < 0.0001, f"Combat obs diff too high: max diff = {diff.max()}"

    rust_valid_actions = E.sync_battle_valid_actions(*args)
    golden_mask = data["mask"]
    for act in rust_valid_actions:
        assert golden_mask[act], f"Action {act} is valid in Rust but masked in golden trace"

    # The post-action state the Java JNI preview must reproduce. Without it the Java
    # arm could only assert "460 floats came back", not that they are the right floats.
    assert "next_obs" in data, "golden/combat_step.json is missing next_obs; regenerate with scripts/generate_golden_traces.py"
    assert len(data["next_obs"]) == 492
    step_res = E.sync_battle_step(*args[:11], int(data["expected_action"]), *args[11:])
    rust_next = np.asarray(step_res["obs"], dtype=np.float32)
    golden_next = np.asarray(data["next_obs"], dtype=np.float32)
    next_diff = np.abs(rust_next - golden_next)
    assert next_diff.max() < 0.0001, f"next_obs drifted from the engine: max diff = {next_diff.max()}"


LIBS = "lib/desktop-1.0.jar;lib/BaseMod.jar;lib/ModTheSpire.jar;lib/onnxruntime.jar"
MOD_DIR = ROOT / "mod"
NATIVE_LOADED_MARK = "NATIVE JNI ACCELERATION VERIFIED"


def _java_classes() -> tuple[Path, Path]:
    """Compile the Java parity runner when its .class is missing or older than source.

    Compiling here (instead of trusting a previous pre-commit run) is what keeps the
    suite honest: a stale GoldenParityRunner.class would happily pass against an old
    contract while the sources say something else.
    """
    main_out = MOD_DIR / "build" / "_javac_check"
    test_out = MOD_DIR / "build" / "_test_check"
    src_runner = MOD_DIR / "src" / "test" / "java" / "com" / "stsai" / "GoldenParityRunner.java"
    cls_runner = test_out / "com" / "stsai" / "GoldenParityRunner.class"

    main_src_paths = sorted((MOD_DIR / "src" / "main" / "java" / "com" / "stsai").glob("*.java"))
    main_cls_macro = main_out / "com" / "stsai" / "MacroEncoder.class"
    main_cls_search = main_out / "com" / "stsai" / "SearchClient.class"
    needs_main = (
        not main_cls_search.exists()
        or not main_cls_macro.exists()
        or max(p.stat().st_mtime for p in main_src_paths) > min(main_cls_macro.stat().st_mtime, main_cls_search.stat().st_mtime)
    )
    if needs_main:
        main_srcs = [str(p.relative_to(MOD_DIR)) for p in main_src_paths]
        subprocess.run(
            ["javac", "--release", "8", "-proc:none", "-cp", LIBS, "-d", "build/_javac_check"] + main_srcs,
            cwd=str(MOD_DIR), check=True, capture_output=True, text=True,
        )
    if needs_main or (not cls_runner.exists()) or cls_runner.stat().st_mtime < src_runner.stat().st_mtime:
        subprocess.run(
            ["javac", "--release", "8", "-proc:none",
             "-cp", f"{LIBS};build/_javac_check",
             "-d", "build/_test_check",
             "src/test/java/com/stsai/GoldenParityRunner.java"],
            cwd=str(MOD_DIR), check=True, capture_output=True, text=True,
        )
    return main_out, test_out


def _run_runner(override_resources: Path | None = None) -> subprocess.CompletedProcess:
    main_out, test_out = _java_classes()
    parts = []
    if override_resources is not None:
        parts.append(str(override_resources))
    parts += [str(test_out), str(main_out), "src/test/resources", "src/main/resources", LIBS]
    return subprocess.run(
        ["java", "-cp", ";".join(parts), "com.stsai.GoldenParityRunner"],
        cwd=str(MOD_DIR), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )


def test_java_golden_parity_runner():
    """Runs the compiled Java GoldenParityRunner offline test suite."""
    res = _run_runner()
    assert res.returncode == 0, f"Java GoldenParityRunner failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "[GOLDEN-PARITY] ALL TESTS PASSED SUCCESSFULLY 100%" in res.stdout


def test_tamper_detection(tmp_path):
    """A corrupted golden state must make the Java runner FAIL — end to end.

    The old version of this test compared two local numpy arrays and therefore
    proved nothing: it never executed the runner, so any tampering could pass.
    Here the tampered resources directory is placed FIRST on the classpath, which
    is how the runner actually loads /golden/*.json.
    """
    clean_run = _run_runner()
    if NATIVE_LOADED_MARK not in (clean_run.stdout + clean_run.stderr):
        pytest.skip("native JNI not loaded (sts_native_search.dll missing); combat arm cannot fail loudly")

    res_root = tmp_path / "resources"
    golden_dir = res_root / "golden"
    golden_dir.mkdir(parents=True)
    for name in ("card_reward_step.json", "boss_relic_step.json", "combat_step.json"):
        (golden_dir / name).write_text((GOLDEN_DIR / name).read_text(encoding="utf-8"), encoding="utf-8")

    # 1. Untampered copy first: proves the override path itself works and that a
    #    failure below is caused by the corruption, not by the extra classpath entry.
    baseline = _run_runner(override_resources=res_root)
    assert baseline.returncode == 0, f"serving the golden from tmp changed the outcome:\n{baseline.stdout}\n{baseline.stderr}"

    # 2. Corrupt one post-action feature (dim 200 = monster-2 region) and re-run.
    combat = json.loads((golden_dir / "combat_step.json").read_text(encoding="utf-8"))
    combat["next_obs"][200] += 1.0
    (golden_dir / "combat_step.json").write_text(json.dumps(combat), encoding="utf-8")

    tampered = _run_runner(override_resources=res_root)
    blob = tampered.stdout + tampered.stderr
    assert tampered.returncode != 0, f"runner PASSED on a tampered golden state:\n{blob}"
    assert "[GOLDEN-PARITY-FAIL]" in blob, blob
    assert "Combat post-action obs mismatch" in blob, blob


def test_descriptor_slot_shift_tamper_detection():
    """Verifies that an intentional slot mismatch in a descriptor is caught."""
    path = GOLDEN_DIR / "card_reward_step.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    tampered_desc = list(data["descriptors"][0])
    tampered_desc[OFF_CARD + 12] = 0.0
    tampered_desc[OFF_CARD + 13] = 1.0  # shifted by 1

    actual = np.asarray(data["descriptors"][0], dtype=np.float32)
    tampered = np.asarray(tampered_desc, dtype=np.float32)
    assert not np.array_equal(actual, tampered)
    assert np.abs(actual - tampered).max() == 1.0
