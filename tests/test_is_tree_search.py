"""Tests for Epoch 8 P2 Closed-Loop Value-Head IS Tree Search (PyO3 + UnifiedNet)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sts_rust_engine as sts  # noqa: E402
from slay_next.models.unified_net import UnifiedConfig, UnifiedNet
from slay_next.search import run_is_tree_batch_rust, search_combat_is_tree, search_combat_is_tree_batch


def _small_net(seed: int = 123) -> UnifiedNet:
    torch.manual_seed(seed)
    cfg = UnifiedConfig(d_model=64, n_heads=4, n_layers=1, d_ff=128)
    net = UnifiedNet(cfg).eval()
    return net


def _reach_first_battle(seed: int = 77):
    env = sts.RustFullRunEnv(seed=seed, shaping_coef=0.0)
    while str(env.phase_str()) != "BATTLE":
        _, _, m_map, _ = env.get_unified_wire(1)
        env.step_macro(m_map[0])
    return env


def test_is_tree_search_with_real_unified_net_and_priv_isolation() -> None:
    env = _reach_first_battle(seed=77)
    net = _small_net(seed=11)
    dev = torch.device("cpu")

    s1 = sts.RustIsTreeSession.from_run_env(env, n_sims=32, seed=20261124, kl_beta=0.06, uncertainty_gate=0.90)
    out1 = search_combat_is_tree(s1, net, dev, max_batch=8)

    valid = set(env.valid_actions())
    assert out1["best_action"] in valid
    pi_sum = float(np.sum(out1["root_pi"]))
    assert abs(pi_sum - 1.0) < 1e-4, f"root_pi sum was {pi_sum}"
    assert np.isfinite(out1["root_q"])
    assert 0 <= out1["sims_executed"] <= 32

    # Determinism on identical seed & network
    s2 = sts.RustIsTreeSession.from_run_env(env, n_sims=32, seed=20261124, kl_beta=0.06, uncertainty_gate=0.90)
    out2 = search_combat_is_tree(s2, net, dev, max_batch=8)
    assert out2["best_action"] == out1["best_action"]
    assert np.allclose(out2["root_pi"], out1["root_pi"], atol=1e-6)
    assert abs(out2["root_q"] - out1["root_q"]) < 1e-6

    # Strict public isolation: perturbing priv_proj must not alter search outcome at all
    with torch.no_grad():
        for p in net.priv_proj.parameters():
            p.add_(42.0)
    s3 = sts.RustIsTreeSession.from_run_env(env, n_sims=32, seed=20261124, kl_beta=0.06, uncertainty_gate=0.90)
    out3 = search_combat_is_tree(s3, net, dev, max_batch=8)
    assert out3["best_action"] == out1["best_action"]
    assert np.allclose(out3["root_pi"], out1["root_pi"], atol=1e-6)


def test_is_tree_uncertainty_gate_skips_when_confident() -> None:
    env = _reach_first_battle(seed=88)
    valid = env.valid_actions()
    assert len(valid) >= 2

    # Tiny uncertainty gate guarantees trigger even on untrained weights
    sess = sts.RustIsTreeSession.from_run_env(env, n_sims=32, seed=55, kl_beta=0.06, uncertainty_gate=0.01)
    net = _small_net(seed=9)
    out = search_combat_is_tree(sess, net, torch.device("cpu"), max_batch=8)
    assert out["gate_skipped"] is True
    assert out["sims_executed"] == 0
    assert out["best_action"] in set(valid)


def test_is_tree_from_snapshot_and_non_battle_error() -> None:
    env = sts.RustFullRunEnv(seed=101, shaping_coef=0.0)
    if str(env.phase_str()) != "BATTLE":
        with pytest.raises(ValueError):
            sts.RustIsTreeSession.from_run_env(env)
        while str(env.phase_str()) != "BATTLE":
            _, _, m_map, _ = env.get_unified_wire(1)
            env.step_macro(m_map[0])

    snap = env.capture_combat_snapshot()
    assert snap is not None
    sess = sts.RustIsTreeSession.from_snapshot(snap, n_sims=16, seed=99, kl_beta=0.06, uncertainty_gate=0.95)
    net = _small_net(seed=5)
    out = search_combat_is_tree(sess, net, torch.device("cpu"), max_batch=4)
    assert out["best_action"] in set(env.valid_actions())
    assert 0 < out["sims_executed"] <= 16


def test_rust_is_tree_batch_matches_python_batch() -> None:
    from slay_next.training.unified_ppo import decode_wire_contiguous

    net = _small_net(seed=17)
    vec = sts.RustVecUnifiedEnv(k_envs=6, base_seed=55500, scaffold_keys=0, ascension_level=0)
    # Advance slots until at least 4 are in combat with >1 valid actions
    for _ in range(30):
        wire_buf, _, dec_types, _, _, _, _, _ = vec.encode_batch(None)
        arr = decode_wire_contiguous(wire_buf, 6)
        cand_counts = (arr["cand_mask"] >= 0.5).sum(axis=1)
        combat_slots = [i for i in range(6) if int(dec_types[i]) == 0 and int(cand_counts[i]) > 1]
        if len(combat_slots) >= 4:
            break
        with torch.inference_mode():
            acts = net({k: torch.from_numpy(v) for k, v in arr.items()}, use_priv=False)["logits"].argmax(-1).tolist()
        vec.step_batch(acts)
    else:
        raise AssertionError("Failed to gather 4 combat slots in RustVecUnifiedEnv")

    wire_buf, _, _, _, _, _, _, _ = vec.encode_batch(None)
    arr = decode_wire_contiguous(wire_buf, 6)
    with torch.inference_mode():
        out = net({k: torch.from_numpy(v) for k, v in arr.items()}, use_priv=False)
        logits_np = out["logits"].numpy()
        v_pub_np = out["v_pub"].numpy()

    seeds = [9001 + i for i in range(len(combat_slots))]
    py_sessions = [
        vec.spawn_is_tree_session(s_i, n_sims=8, seed=sd)
        for s_i, sd in zip(combat_slots, seeds)
    ]
    py_res = search_combat_is_tree_batch(
        py_sessions,
        net,
        torch.device("cpu"),
        max_batch=64,
        precomputed_roots=(logits_np[combat_slots], v_pub_np[combat_slots]),
    )

    tb = sts.RustIsTreeBatch()
    tb.spawn_from_vec(
        vec,
        combat_slots,
        n_sims=8,
        seeds=seeds,
        root_logits_bytes=np.ascontiguousarray(logits_np[combat_slots], dtype=np.float32).tobytes(),
        root_values_bytes=np.ascontiguousarray(v_pub_np[combat_slots], dtype=np.float32).tobytes(),
    )
    assert len(tb) == len(combat_slots)
    pi_mat, best_acts = run_is_tree_batch_rust(tb, net, torch.device("cpu"), max_batch=64)
    assert len(tb) == 0
    assert pi_mat.shape == (len(combat_slots), 76)
    for i, r in enumerate(py_res):
        assert best_acts[i] == r["best_action"]
        assert np.allclose(pi_mat[i], r["root_pi"], atol=1e-5)


def test_is_tree_cpu_eval_forwards_pw_mv_and_batch_isolates_priv() -> None:
    from slay_next.search.is_tree import _eval_wires_public_packed
    from slay_next.training.unified_ppo import decode_wire_contiguous

    net = _small_net(seed=42)
    assert net.use_pw_mv
    env = _reach_first_battle(seed=77)
    sess = sts.RustIsTreeSession.from_run_env(env, n_sims=8, seed=20261202, kl_beta=0.02, uncertainty_gate=0.98)
    wire = sess.root_public_wire()
    arr = decode_wire_contiguous(wire, 1, privs=None, copy=True, int32_indices=False)

    # Confirm the root combat frame has active power/move rows so BindPW/MoveMLP matter
    assert int((arr["pw_ints"][0, :, 1] > 0).sum()) > 0 or int((arr["mv_ints"][0, :, 1] > 0).sum()) > 0

    with torch.no_grad():
        assert net.bind_pw_out is not None and net.move_out is not None
        net.bind_pw_out.weight.fill_(0.25)
        net.move_out.weight.fill_(-0.20)

    logits_packed, val_packed = _eval_wires_public_packed(wire, 1, net, torch.device("cpu"))
    with torch.inference_mode():
        direct = net({k: torch.from_numpy(v) for k, v in arr.items()}, use_priv=False)
    assert np.allclose(logits_packed[0], direct["logits"][0].numpy(), atol=1e-5)
    assert np.allclose(val_packed[0], direct["value"][0].numpy(), atol=1e-5)

    # Batch Rust path must also remain strictly invariant to priv_proj perturbation
    vec = sts.RustVecUnifiedEnv(k_envs=4, base_seed=66600, scaffold_keys=0, ascension_level=0)
    for _ in range(30):
        wire_buf, _, dec_types, _, _, _, _, _ = vec.encode_batch(None)
        b_arr = decode_wire_contiguous(wire_buf, 4)
        c_cnt = (b_arr["cand_mask"] >= 0.5).sum(axis=1)
        slots = [i for i in range(4) if int(dec_types[i]) == 0 and int(c_cnt[i]) > 1]
        if len(slots) >= 2:
            break
        with torch.inference_mode():
            acts = net({k: torch.from_numpy(v) for k, v in b_arr.items()}, use_priv=False)["logits"].argmax(-1).tolist()
        vec.step_batch(acts)
    else:
        raise AssertionError("Failed to gather 2 combat slots")

    wire_buf, _, _, _, _, _, _, _ = vec.encode_batch(None)
    b_arr = decode_wire_contiguous(wire_buf, 4)
    with torch.inference_mode():
        out = net({k: torch.from_numpy(v) for k, v in b_arr.items()}, use_priv=False)
        rl = np.ascontiguousarray(out["logits"].numpy()[slots], dtype=np.float32).tobytes()
        rv = np.ascontiguousarray(out["v_pub"].numpy()[slots], dtype=np.float32).tobytes()

    tb1 = sts.RustIsTreeBatch()
    tb1.spawn_from_vec(vec, slots, n_sims=8, seeds=[101 + i for i in range(len(slots))], root_logits_bytes=rl, root_values_bytes=rv)
    pi1, act1 = run_is_tree_batch_rust(tb1, net, torch.device("cpu"), max_batch=64)

    with torch.no_grad():
        for p in net.priv_proj.parameters():
            p.add_(123.0)
    tb2 = sts.RustIsTreeBatch()
    tb2.spawn_from_vec(vec, slots, n_sims=8, seeds=[101 + i for i in range(len(slots))], root_logits_bytes=rl, root_values_bytes=rv)
    pi2, act2 = run_is_tree_batch_rust(tb2, net, torch.device("cpu"), max_batch=64)

    assert act1 == act2
    assert np.allclose(pi1, pi2, atol=1e-6)
