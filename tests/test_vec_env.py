"""Bit-exact parity & dual-value PPO tests for RustVecUnifiedEnv and zero-join decoding."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sts_rust_engine as sts  # noqa: E402
from slay_next.models.unified_net import UnifiedConfig, UnifiedNet
from slay_next.training.muon import HybridMuonAdam
from slay_next.training.unified_ppo import (
    PRIV_DIM,
    UNIFIED_WIRE_BYTES,
    decode_wire_batch,
    decode_wire_contiguous,
    update_unified_ppo,
)


def test_vec_env_bit_exact_full_run_and_practice_parity() -> None:
    k = 8
    base_seed = 7000
    vec = sts.RustVecUnifiedEnv(k_envs=k, base_seed=base_seed, scaffold_keys=0, ascension_level=0)
    assert len(vec) == k
    singles = [sts.RustFullRunEnv(seed=base_seed + i + 1, shaping_coef=0.0, ascension_level=0, interactive_unified=True) for i in range(k)]

    for step in range(25):
        wire_buf, priv_flat, dec_t, modes, acts, floors, hps, mhps = vec.encode_batch(1)
        assert len(wire_buf) == k * UNIFIED_WIRE_BYTES
        assert len(priv_flat) == k * PRIV_DIM

        decoded_contig = decode_wire_contiguous(wire_buf, k, privs=priv_flat)
        single_wires = []
        single_privs = []
        step_actions = []

        for i in range(k):
            sw, sp, smap, sdec = singles[i].get_unified_wire(1)
            single_wires.append(sw)
            single_privs.append(sp)
            assert int(dec_t[i]) == int(sdec), f"step {step} slot {i}: dec mismatch"
            assert int(acts[i]) == int(singles[i].get_act())
            assert int(floors[i]) == int(singles[i].get_current_floor())
            assert int(hps[i]) == int(singles[i].get_current_hp())
            if smap:
                assert vec.get_slot_macro_map(i) == smap
            # Pick deterministic valid action
            va = singles[i].valid_actions()
            ph_now = str(singles[i].phase_str())
            if ph_now == "BATTLE" and va:
                a_idx = int(va[step % len(va)])
                step_actions.append(a_idx)
            else:
                # Choose candidate index 0 in macro action space (or safe dummy when terminal)
                step_actions.append(0)

        decoded_batch = decode_wire_batch(single_wires, privs=single_privs)
        for key in decoded_batch:
            assert np.array_equal(decoded_contig[key], decoded_batch[key]), f"mismatch on {key} at step {step}"

        # Advance both identically
        vec.step_batch(step_actions)
        for i in range(k):
            ph = str(singles[i].phase_str())
            if ph == "BATTLE":
                singles[i].step_battle_sparse(step_actions[i])
            elif ph not in ("GAME_OVER", "VICTORY"):
                _, _, smap, _ = singles[i].get_unified_wire(1)
                singles[i].step_macro(int(smap[step_actions[i]]))

    # Now test practice slot reset parity against RustCombatPracticeEnv
    battle_env = sts.RustFullRunEnv(seed=77, shaping_coef=0.0)
    while str(battle_env.phase_str()) != "BATTLE":
        _, _, m, _ = battle_env.get_unified_wire(1)
        battle_env.step_macro(m[0])
    snap = battle_env.capture_combat_snapshot()
    assert snap is not None

    vec.reset_slot_practice(0, snap, 12345)
    p_single = sts.RustCombatPracticeEnv(snap, 12345)
    wire_buf, priv_flat, dec_t, modes, _, _, _, _ = vec.encode_batch(None)
    pw, pp, pdec = p_single.get_unified_wire()
    assert int(modes[0]) == 0
    assert int(dec_t[0]) == int(pdec)
    assert memoryview(wire_buf)[:UNIFIED_WIRE_BYTES] == memoryview(pw)
    assert np.allclose(priv_flat[:PRIV_DIM], pp, atol=1e-6)


def test_update_unified_ppo_dual_critic_and_ema_anchor() -> None:
    torch.manual_seed(42)
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, pub_value_mode="blend")
    net = UnifiedNet(cfg)
    ema_net = UnifiedNet(cfg)
    ema_net.load_state_dict(net.state_dict(), strict=True)
    opt = HybridMuonAdam(net, adam_lr=1e-4, muon_lr=5e-4, device="cpu")

    vec = sts.RustVecUnifiedEnv(k_envs=8, base_seed=501)
    wire_buf, priv_flat, _, _, _, _, _, _ = vec.encode_batch(1)
    batch = decode_wire_contiguous(wire_buf, 8, privs=priv_flat)
    rng = np.random.default_rng(7)
    # Pick legal actions from mask
    actions = np.array([int(np.flatnonzero(batch["cand_mask"][i] >= 0.5)[0]) for i in range(8)], dtype=np.int64)
    batch["actions"] = actions
    batch["old_log_probs"] = rng.normal(-1.0, 0.2, size=(8,)).astype(np.float32)
    batch["advantages"] = rng.normal(0.0, 1.0, size=(8,)).astype(np.float32)
    batch["returns"] = rng.normal(0.4, 0.3, size=(8,)).astype(np.float32)
    batch["aux_targets"] = np.ones((8, 2), dtype=np.float32) * 0.5
    batch["fh_targets"] = np.zeros((8, 4), dtype=np.float32)

    stats = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=4,
        grad_accum=2,
        epochs=1,
        use_bf16=False,
        pub_hl_beta=0.5,
        ema_net=ema_net,
        ema_kl_coef=0.01,
    )
    assert stats["skip_nf"] == 0.0
    assert stats["v_pub_rmse"] >= 0.0 and np.isfinite(stats["v_pub_rmse"])
    assert abs(float(net.pub_hl_beta.item()) - 0.5) < 1e-6
    assert stats["ema_kl"] >= 0.0


def test_run_snapshot_fork_and_is_tree_spawn() -> None:
    vec = sts.RustVecUnifiedEnv(k_envs=2, base_seed=808, scaffold_keys=0, ascension_level=0)
    # Advance both slots into Floor 1 battle
    for _ in range(3):
        _, _, decs, _, _, _, _, _ = vec.encode_batch(1)
        if all(int(d) == 0 for d in decs):
            break
        vec.step_batch([0, 0])

    rsnap0 = vec.capture_run_snapshot(0)
    assert rsnap0.act == 1 and rsnap0.floor >= 0
    vec.reset_slot_fork(0, rsnap0, 11111)
    vec.reset_slot_fork(1, rsnap0, 99999)

    w0, _, decs, _, _, _, _, _ = vec.encode_batch(1)
    assert int(decs[0]) == 0 and int(decs[1]) == 0
    assert memoryview(w0)[:UNIFIED_WIRE_BYTES] == memoryview(w0)[UNIFIED_WIRE_BYTES : 2 * UNIFIED_WIRE_BYTES]

    sess0 = vec.spawn_is_tree_session(0, n_sims=8, seed=42)
    sess1 = vec.spawn_is_tree_session(1, n_sims=8, seed=43)
    assert len(sess0.root_public_wire()) == UNIFIED_WIRE_BYTES
    assert len(sess1.root_public_wire()) == UNIFIED_WIRE_BYTES
