"""Phase 5 architectural verification: modular trainer, Java split, DirectByteBuffer JNI, and ONNX contract."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import onnx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_train_config_roundtrip_and_preset(tmp_path):
    from slay_next.training.config import TrainConfig, apply_preset, build_parser, save_run_config

    parser = build_parser(root_dir=ROOT)
    args = parser.parse_args(["--games", "32", "--batch", "8", "--preset", "none", "--no-events"])
    applied = apply_preset(parser, args, ["--games", "32", "--batch", "8", "--preset", "none", "--no-events"])
    assert applied == {}

    cfg = TrainConfig.from_args(args)
    assert cfg.games == 32
    assert cfg.batch == 8
    out_path = save_run_config(tmp_path, cfg, extra={"phase": "epoch6-test"})
    assert out_path.exists()
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["games"] == 32
    assert data["batch"] == 8
    assert data["_meta"]["phase"] == "epoch6-test"


def test_modular_trainer_reexports_and_line_budget():
    from slay_next.training import (
        battle_ppo,
        config,
        macro_features,
        macro_ppo,
        rollout_worker,
        train_coevolution as tc,
    )

    # Modular separation keeps the entrypoint compact relative to the 8.7k-line monolith.
    tc_lines = len((ROOT / "slay_next" / "training" / "train_coevolution.py").read_text(encoding="utf-8").splitlines())
    assert tc_lines < 2000

    for attr in (
        "TrainConfig", "build_parser", "save_run_config",
        "OBS_DIM", "DESC_DIM", "INPUT_DIM", "BATTLE_OBS_DIM", "BATTLE_ACTION_DIM",
        "obs_vec", "build_choices", "card_idx", "_DECK_PHI_GATE",
        "sanitize_battle_arrays", "compute_battle_gae", "flatten_battle_traj", "extract_flat_batch",
        "MacroReplayBuffer", "compute_gae", "game_loss", "batch_macro_loss", "gate2_decision",
        "export_macro_onnx", "export_battle_onnx", "export_macro_critic_onnx", "safe_export_models",
        "play_coevolve_game", "daemon_worker_coevolve", "worker_coevolve", "battle_search_decision",
    ):
        assert hasattr(tc, attr), f"train_coevolution missing re-export {attr}"

    # Shared mutable gate dictionary must alias across modules
    assert tc._DECK_PHI_GATE is macro_features._DECK_PHI_GATE
    assert tc._DECK_PHI_GATE is rollout_worker._DECK_PHI_GATE
    assert config.TrainConfig is tc.TrainConfig
    assert battle_ppo.run_battle_ppo_distill_update is tc.run_battle_ppo_distill_update
    assert macro_ppo.run_macro_ppo_update is tc.run_macro_ppo_update


def test_trainer_cli_help_exits_zero():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "slay_next" / "training" / "train_coevolution.py"), "--help"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--games" in proc.stdout
    assert "--macro-is-ratio" in proc.stdout


def test_java_modular_compile_and_direct_jni_parity(tmp_path):
    lib_dir = ROOT / "mod" / "lib"
    cp = os.pathsep.join([
        str(lib_dir / "desktop-1.0.jar"),
        str(lib_dir / "ModTheSpire.jar"),
        str(lib_dir / "BaseMod.jar"),
        str(lib_dir / "onnxruntime.jar"),
    ])
    java_sources = sorted(str(p) for p in (ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai").glob("*.java"))
    golden_runner = str(ROOT / "mod" / "src" / "test" / "java" / "com" / "stsai" / "GoldenParityRunner.java")
    classes_dir = tmp_path / "classes"
    classes_dir.mkdir(parents=True, exist_ok=True)

    c_proc = subprocess.run(
        ["javac", "--release", "8", "-encoding", "UTF-8", "-Xlint:-options", "-proc:none",
         "-cp", cp, "-d", str(classes_dir), *java_sources, golden_runner],
        cwd=str(ROOT),
        capture_output=True,
        timeout=60,
    )
    assert c_proc.returncode == 0, f"javac failed:\n{(c_proc.stderr or b'').decode('utf-8', errors='replace')}"

    pkg_out = classes_dir / "com" / "stsai"
    for cls in (
        "AIBattleController.class",
        "CombatAgentDriver.class",
        "MacroRouteDriver.class",
        "ModLifecycleBridge.class",
        "BossSnapshotBuilder.class",
        "SearchClient.class",
    ):
        assert (pkg_out / cls).is_file(), f"Missing modular Java class {cls}"

    jre_java = Path(r"D:\SteamLibrary\steamapps\common\SlayTheSpire\jre\bin\java.exe")
    java_cmd = str(jre_java) if jre_java.is_file() else "java"
    res_dir = ROOT / "mod" / "src" / "main" / "resources"
    r_proc = subprocess.run(
        [java_cmd, "-Djava.library.path=" + str(ROOT),
         "-cp", f"{classes_dir}{os.pathsep}{res_dir}{os.pathsep}{cp}",
         "com.stsai.GoldenParityRunner"],
        cwd=str(ROOT),
        capture_output=True,
        timeout=60,
    )
    stdout_s = (r_proc.stdout or b"").decode("utf-8", errors="replace")
    stderr_s = (r_proc.stderr or b"").decode("utf-8", errors="replace")
    assert r_proc.returncode == 0, f"GoldenParityRunner failed:\n{stdout_s}\n{stderr_s}"
    assert "DirectByteBuffer Zero-Copy JNI" in stdout_s
    assert "ALL TESTS PASSED SUCCESSFULLY 100%" in stdout_s


def test_safe_export_models_emits_all_three_contract_onnx(tmp_path):
    from scripts.deploy_model import ONNX_INPUT_CONTRACT
    from slay_next.models.entity_transformer import EntityTransformer
    from slay_next.models.macro_scorer import MacroCritic, MacroScorer
    from slay_next.training.macro_ppo import safe_export_models

    macro_net = MacroScorer(input_dim=860, aux_dim=4).eval()
    critic_net = MacroCritic(obs_dim=491, aux_dim=4).eval()
    battle_net = EntityTransformer(obs_dim=492, action_dim=76, d_model=256, n_heads=4, n_layers=4).eval()

    safe_export_models(macro_net, battle_net, tmp_path, best_floor=0.0, allow_production_deploy=False, macro_critic=critic_net)

    import numpy as np
    import onnxruntime as ort

    staging = tmp_path / "staging_onnx"
    for fname, allowed in ONNX_INPUT_CONTRACT.items():
        fpath = staging / fname
        assert fpath.is_file(), f"Missing exported {fname}"
        m = onnx.load(str(fpath))
        dim = int(m.graph.input[0].type.tensor_type.shape.dim[1].dim_value)
        assert dim in allowed, f"{fname} exported dim {dim} not in {allowed}"
        sess = ort.InferenceSession(str(fpath), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        out = sess.run(None, {inp_name: np.zeros((2, dim), dtype=np.float32)})
        assert np.all(np.isfinite(out[0]))
