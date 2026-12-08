"""Regression and parity tests for the Epoch 9 overhaul Waves 1-4."""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch

from slay_next.export.export_onnx import export_unified_onnx
from slay_next.models.unified_net import (
    StaticGraphInference,
    UnifiedConfig,
    UnifiedNet,
    load_unified_state_dict_compat,
)
from slay_next.training.macro_replay import UnifiedAuxReplayBuffer, run_ppg_auxiliary_phase
from slay_next.training.macro_vine import run_macro_vine_batch
from slay_next.training.muon import HybridMuonAdam
from slay_next.training.unified_ppo import (
    PRIV_DIM,
    UNIFIED_WIRE_BYTES,
    FightEndCenter,
    PinnedBatchUnpacker,
    PinnedWireStaging,
    RunCheckpointReservoir,
    UnifiedRewardConfig,
    compute_dual_chain_gae,
    decode_wire_contiguous,
    update_unified_ppo,
)
from tools.grow_model import _verify_drift, grow_model


def _make_real_batch(k: int = 8, seed: int = 9901, mode_override: int | None = None) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]:
    import sts_rust_engine as sts

    vec = sts.RustVecUnifiedEnv(k_envs=k, base_seed=seed, scaffold_keys=0, ascension_level=0)
    wire_buf, priv_flat, *_ = vec.encode_batch(mode_override)
    priv_mat = np.asarray(priv_flat, dtype=np.float32).reshape(k, PRIV_DIM)
    wire_2d = np.frombuffer(memoryview(wire_buf), dtype=np.uint8).reshape(k, UNIFIED_WIRE_BYTES).copy()
    arr = decode_wire_contiguous(wire_buf, k, privs=priv_mat, copy=True)
    batch = {key: torch.from_numpy(val) for key, val in arr.items()}
    return batch, wire_2d, priv_mat


def test_vec_env_encode_batch_into_ptr_bit_exact() -> None:
    import sts_rust_engine as sts

    k = 12
    vec = sts.RustVecUnifiedEnv(k_envs=k, base_seed=4242, scaffold_keys=0, ascension_level=0)
    # Step a few random valid actions so slots span both combat and macro states
    for _ in range(6):
        wb, *_ = vec.encode_batch(None)
        arr = decode_wire_contiguous(wb, k, copy=True)
        acts = [int(np.flatnonzero(arr["cand_mask"][i] >= 0.5)[0]) for i in range(k)]
        vec.step_batch(acts)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    staging = PinnedWireStaging(k, device, include_priv=True)

    for mode_ov in (None, 0, 1):
        ref_wire, ref_priv, ref_dt, ref_m, ref_a, ref_f, ref_hp, ref_mhp = vec.encode_batch(mode_ov)
        ref_wire_2d = np.frombuffer(memoryview(ref_wire), dtype=np.uint8).reshape(k, UNIFIED_WIRE_BYTES)
        ref_priv_2d = np.asarray(ref_priv, dtype=np.float32).reshape(k, PRIV_DIM)

        batch_t, cand_mask_host, got_wire_2d, got_priv_2d, metas = staging.encode_vec_to_device(vec, k, mode_ov)
        assert np.array_equal(got_wire_2d, ref_wire_2d), f"wire bytes diverged for mode_override={mode_ov}"
        assert np.array_equal(got_priv_2d, ref_priv_2d), f"priv floats diverged for mode_override={mode_ov}"
        assert metas == (ref_dt, ref_m, ref_a, ref_f, ref_hp, ref_mhp)
        ref_arr = decode_wire_contiguous(ref_wire, k, privs=ref_priv_2d, copy=True)
        assert np.array_equal(cand_mask_host, ref_arr["cand_mask"])
        assert torch.equal(batch_t["tok_ints"].cpu().long(), torch.from_numpy(ref_arr["tok_ints"]).long())


def test_synergy_attn_zero_drift_warmstart_onnx_and_grow() -> None:
    torch.manual_seed(7)
    base_cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128, use_synergy_attn=False)
    syn_cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128, use_synergy_attn=True)
    base_net = UnifiedNet(base_cfg).eval()
    syn_net = UnifiedNet(syn_cfg).eval()
    notes = load_unified_state_dict_compat(syn_net, base_net.state_dict())
    assert any("pma_queries" in n for n in notes)
    assert any("cand_cross_q" in n for n in notes)

    batch, _, _ = _make_real_batch(k=8, seed=777)
    with torch.no_grad():
        out_base = base_net(batch, use_priv=False, compute_aux=False)
        out_syn = syn_net(batch, use_priv=False, compute_aux=False)
        assert float((out_syn["logits"] - out_base["logits"]).abs().max().item()) == 0.0
        assert float((out_syn["v_pub"] - out_base["v_pub"]).abs().max().item()) == 0.0

        # Perturb synergy residual projections to simulate trained weights
        assert syn_net.pma_out is not None and syn_net.cand_cross_out is not None
        torch.nn.init.normal_(syn_net.pma_out.weight, std=0.05)
        torch.nn.init.normal_(syn_net.pma_out.bias, std=0.05)
        torch.nn.init.normal_(syn_net.cand_cross_out.weight, std=0.05)
        torch.nn.init.normal_(syn_net.cand_cross_out.bias, std=0.05)

        # Packed forward vs dense forward_static_infer parity
        out_packed = syn_net(batch, use_priv=False, compute_aux=False)
        out_dense = syn_net.forward_static_infer(batch, use_priv=False)
        assert float((out_packed["logits"] - out_dense["logits"]).abs().max().item()) < 1e-4
        assert float((out_packed["v_pub"] - out_dense["v_pub"]).abs().max().item()) < 1e-4

        # Strict privileged isolation
        batch_p1 = {k: v.clone() for k, v in batch.items()}
        batch_p2 = {k: v.clone() for k, v in batch.items()}
        batch_p1["priv_feats"] = torch.full_like(batch["priv_feats"], 99.0)
        batch_p2["priv_feats"] = torch.full_like(batch["priv_feats"], -99.0)
        o1 = syn_net(batch_p1, use_priv=True, compute_aux=False)
        o2 = syn_net(batch_p2, use_priv=True, compute_aux=False)
        assert float((o1["logits"] - o2["logits"]).abs().max().item()) == 0.0
        assert float((o1["v_pub"] - o2["v_pub"]).abs().max().item()) == 0.0

    # ONNX opset 17 export + ORT parity (strictly 9 public inputs, 0 priv)
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = Path(tmpdir) / "syn_test.onnx"
        info = export_unified_onnx(syn_net, onnx_path, opset=17)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_names = [inp.name for inp in sess.get_inputs()]
        assert len(in_names) == 13
        assert all("priv" not in name.lower() for name in in_names)
        assert info["max_diff_logits"] < 1e-4
        assert info["max_diff_value"] < 1e-4

    # Zero-drift width + depth growth with non-zero synergy weights
    grown = grow_model(syn_net, d_new=96, n_layers_new=3, n_heads_new=3, d_ff_new=192)
    dl, dv = _verify_drift(syn_net, grown)
    assert dl < 1e-4, f"grow_model logits drift too high: {dl}"
    assert dv < 1e-4, f"grow_model value drift too high: {dv}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for StaticGraphInference test")
def test_static_graph_inference_parity_and_inplace_weight_sync() -> None:
    device = torch.device("cuda")
    for use_syn in (False, True):
        cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128, use_sdpa=True, use_synergy_attn=use_syn)
        net = UnifiedNet(cfg).to(device).eval()
        if use_syn and net.pma_out is not None and net.cand_cross_out is not None:
            with torch.no_grad():
                torch.nn.init.normal_(net.pma_out.weight, std=0.05)
                torch.nn.init.normal_(net.cand_cross_out.weight, std=0.05)
        runner = StaticGraphInference(net, device, buckets=(32, 64))
        batch_cpu, _, _ = _make_real_batch(k=17, seed=1234)
        batch_gpu = {k: v.to(device) for k, v in batch_cpu.items()}

        for use_priv in (False, True):
            with torch.inference_mode():
                ref = net(batch_gpu, use_priv=use_priv, compute_aux=False)
            got = runner(batch_gpu, use_priv=use_priv, use_bf16=False)
            assert not runner._disabled, "CUDA graph unexpectedly fell back to eager"
            assert float((got["logits"] - ref["logits"]).abs().max().item()) < 1e-4
            assert float((got["value"] - ref["value"]).abs().max().item()) < 1e-4

        # In-place weight update via _foreach_copy_ must reflect in graph replay without recapture
        before = runner(batch_gpu, use_priv=False, use_bf16=False)["logits"].clone()
        src_net = UnifiedNet(cfg).to(device).eval()
        with torch.no_grad():
            torch._foreach_copy_(list(net.parameters()), list(src_net.parameters()))
            ref_after = net(batch_gpu, use_priv=False, compute_aux=False)["logits"]
        after = runner(batch_gpu, use_priv=False, use_bf16=False)["logits"]
        assert float((after - before).abs().max().item()) > 1e-2
        assert float((after - ref_after).abs().max().item()) < 1e-4


def test_combat_pub_target_tactical_alignment_and_ppo_step() -> None:
    _, wire_2d, priv_mat = _make_real_batch(k=6, seed=555)
    # Build two synthetic episodes: mode=1 combat win with 60% HP + macro frame, and mode=1 combat loss
    ep_win = {
        "wires": wire_2d[:3].copy(),
        "privs": priv_mat[:3].copy(),
        "actions": [0, 0, 0],
        "log_probs": [-0.5, -0.5, -0.5],
        "values": [0.1, 0.2, 0.3],
        "rewards": [0.0, 0.05, 0.0],
        "acts": [1, 1, 1],
        "floors": [1.0, 1.0, 2.0],
        "hps": [80.0, 48.0, 48.0],
        "max_hps": [80.0, 80.0, 80.0],
        "mode": 1,
        "is_win": False,
        "last_battle_won": True,
        "final_hp": 48.0,
        "final_max_hp": 80.0,
        "final_floor": 2.0,
    }
    # Force dec_types: [0 (combat), 0 (combat), 5 (macro card reward)] inside wire bytes
    # mode_decision sits at byte offset 16388 (two int32s: mode, decision_type)
    for t_i, dt_val in enumerate((0, 0, 5)):
        ep_win["wires"][t_i, 16388:16396] = np.array([1, dt_val], dtype=np.int32).view(np.uint8)

    ep_loss = {
        "wires": wire_2d[3:5].copy(),
        "privs": priv_mat[3:5].copy(),
        "actions": [0, 0],
        "log_probs": [-0.5, -0.5],
        "values": [0.1, 0.1],
        "rewards": [0.0, 0.0],
        "acts": [1, 1],
        "floors": [1.0, 1.0],
        "hps": [40.0, 0.0],
        "max_hps": [80.0, 80.0],
        "mode": 1,
        "is_win": False,
        "last_battle_won": False,
        "final_hp": 0.0,
        "final_max_hp": 80.0,
        "final_floor": 1.0,
    }
    for t_i in range(2):
        ep_loss["wires"][t_i, 16388:16396] = np.array([1, 0], dtype=np.int32).view(np.uint8)

    fc = FightEndCenter()
    rc = UnifiedRewardConfig()
    batch = compute_dual_chain_gae([ep_win, ep_loss], fight_center=fc, reward_cfg=rc)
    pub_ret = batch["pub_returns"]
    expected_win_pub = 1.0 + rc.practice_hp_weight * (48.0 / 80.0)
    assert np.isclose(pub_ret[0], expected_win_pub, atol=1e-5)
    assert np.isclose(pub_ret[1], expected_win_pub, atol=1e-5)
    # Macro frame keeps full-run return
    assert np.isclose(pub_ret[2], batch["returns"][2], atol=1e-5)
    # Combat loss -> 0.0
    assert np.isclose(pub_ret[3], 0.0, atol=1e-5)
    assert np.isclose(pub_ret[4], 0.0, atol=1e-5)

    # Verify tactical PPO update runs cleanly with finite gradients on pub_value_mlp_combat
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128)
    net = UnifiedNet(cfg)
    opt = HybridMuonAdam(net, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu"))
    stats = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=5,
        epochs=1,
        use_bf16=False,
        combat_pub_target="tactical",
    )
    assert np.isfinite(stats["value_loss"])
    assert np.isfinite(stats["v_pub_rmse"])


def test_macro_vine_gating_elite_horizon_and_ppg_unchoke() -> None:
    import sts_rust_engine as sts

    vec = sts.RustVecUnifiedEnv(k_envs=8, base_seed=3001, scaffold_keys=0, ascension_level=0)
    # Advance until at least one slot hits a multi-candidate macro decision
    vine_batch = sts.RustMacroVineBatch(floor_bonus=0.05, act_clear_bonus=0.5, win_reward=3.0)
    found_slot = -1
    for _ in range(40):
        wb, _, dts, ms, *_ = vec.encode_batch(None)
        arr = decode_wire_contiguous(wb, 8, copy=True)
        for i in range(8):
            if int(ms[i]) == 1 and int(dts[i]) in (1, 2, 3, 5, 7) and int((arr["cand_mask"][i] >= 0.5).sum()) > 1:
                found_slot = i
                break
        if found_slot >= 0:
            break
        acts = [int(np.flatnonzero(arr["cand_mask"][i] >= 0.5)[0]) for i in range(8)]
        vec.step_batch(acts)
    assert found_slot >= 0, "Expected to hit a multi-candidate macro decision within 40 steps"

    cands_list = vine_batch.spawn_from_vec(vec, [found_slot], [7777], 4, True)
    assert len(cands_list) == 1 and len(cands_list[0]) >= 2

    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128)
    net = UnifiedNet(cfg).eval()
    stats_out: dict[str, int] = {}
    root_logits = [np.zeros((76,), dtype=np.float32)]
    pis, valid = run_macro_vine_batch(
        vine_batch,
        net,
        torch.device("cpu"),
        root_logits,
        tau=0.5,
        use_bf16=False,
        sigma_floor=0.025,
        min_spread=0.0,
        stats_out=stats_out,
    )
    assert pis.shape == (1, 76)
    assert len(valid) == 1
    assert int(stats_out.get("n_groups", 0)) == 1
    if valid[0]:
        assert np.isclose(pis[0].sum(), 1.0, atol=1e-4)

    # PPG unchoke teacher test
    replay = UnifiedAuxReplayBuffer(capacity=32)
    batch_cpu, wire_2d, priv_mat = _make_real_batch(k=6, seed=888)
    ep = {
        "wires": wire_2d,
        "privs": priv_mat,
        "actions": [0] * 6,
        "log_probs": [-0.5] * 6,
        "values": [0.1] * 6,
        "rewards": [0.05] * 6,
        "acts": [1] * 6,
        "floors": [1.0] * 6,
        "hps": [70.0] * 6,
        "max_hps": [80.0] * 6,
        "mode": 1,
        "is_win": False,
        "last_battle_won": True,
        "final_hp": 70.0,
        "final_max_hp": 80.0,
        "final_floor": 2.0,
        "tree_pis": [np.eye(76, dtype=np.float32)[0] for _ in range(6)],
        "has_tree_pi": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    }
    tb = compute_dual_chain_gae([ep], fight_center=FightEndCenter(), reward_cfg=UnifiedRewardConfig())
    replay.ingest_episodes([ep], tb, cur_step=10)
    r_batch = replay.sample_batch(6, np.random.default_rng(1), cur_step=12, max_tree_age=8)
    assert float(r_batch["has_tree_pi"].sum()) >= 1.0
    opt = HybridMuonAdam(net, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu"))
    p_stats = run_ppg_auxiliary_phase(
        net,
        opt,
        r_batch,
        device=torch.device("cpu"),
        minibatch=6,
        aux_epochs=1,
        unchoke_teacher_bc=True,
        use_bf16=False,
    )
    assert np.isfinite(p_stats["ppg_v_loss"])
    assert np.isfinite(p_stats["ppg_bc_kl"])


def test_run_checkpoint_reservoir_learnability_and_freshness() -> None:
    class _FakeSnap:
        def __init__(self, act: int, tag: str) -> None:
            self.act = act
            self.tag = tag

    res = RunCheckpointReservoir(cap_per_act=4, max_age_steps=10)
    # Act 4 snapshots are accepted (expanded beyond Act 2/3)
    res.add(_FakeSnap(4, "a4"), cur_step=0)
    assert len(res) == 1
    assert 4 in res.buckets
    res.add(_FakeSnap(2, "easy"), cur_step=10)
    res.add(_FakeSnap(2, "frontier"), cur_step=10)
    res.add(_FakeSnap(2, "stale"), cur_step=0)

    eid_easy = res.buckets[2][0][4]
    eid_frontier = res.buckets[2][1][4]
    eid_stale = res.buckets[2][2][4]

    # Record 20 outcomes: "easy" = 100% win (p=1), "frontier" = 50% win (p=0.5), "stale" = 50% win at age 25
    for i in range(20):
        res.record_outcome(2, eid_easy, True)
        res.record_outcome(2, eid_frontier, (i % 2) == 0)
        res.record_outcome(2, eid_stale, (i % 2) == 0)

    rng = np.random.default_rng(123)
    counts = {eid_easy: 0, eid_frontier: 0, eid_stale: 0}
    for _ in range(1000):
        act, eid, _ = res.sample_with_meta(rng, cur_step=25)
        if act == 2:
            counts[eid] += 1
    # Frontier (p=0.5, fresh) should dominate easy (p=1.0) and stale (age=25 > 10)
    assert counts[eid_frontier] > counts[eid_easy] * 2, f"Expected frontier >> easy, got {counts}"
    assert counts[eid_frontier] > counts[eid_stale], f"Expected fresh frontier > stale frontier, got {counts}"

    # Wraparound eviction must ignore stale entry_id without corrupting replacement snapshot
    res.add(_FakeSnap(2, "slot3"), cur_step=25)
    res.add(_FakeSnap(2, "overwrite_slot0"), cur_step=25)
    assert res.buckets[2][0][0].tag == "overwrite_slot0"
    assert res.buckets[2][0][1] == 0 and res.buckets[2][0][2] == 0
    res.record_outcome(2, eid_easy, True)  # evicted eid_easy must be a safe no-op
    assert res.buckets[2][0][1] == 0 and res.buckets[2][0][2] == 0


def test_encode_batch_into_ptr_validates_alignment_and_overlap() -> None:
    import sts_rust_engine as sts

    k = 4
    vec = sts.RustVecUnifiedEnv(k_envs=k, base_seed=5151, scaffold_keys=0, ascension_level=0)
    wire_buf = torch.empty((k, UNIFIED_WIRE_BYTES), dtype=torch.uint8)
    priv_buf = torch.empty((k, PRIV_DIM), dtype=torch.float32)

    # Misaligned priv_ptr (+1 byte) must raise ValueError
    with pytest.raises(ValueError, match="invalid priv buffer"):
        vec.encode_batch_into_ptr(
            int(wire_buf.data_ptr()),
            k * UNIFIED_WIRE_BYTES,
            int(priv_buf.data_ptr()) + 1,
            k * PRIV_DIM,
            None,
        )

    # Overlapping buffers must raise ValueError
    with pytest.raises(ValueError, match="overlap"):
        vec.encode_batch_into_ptr(
            int(wire_buf.data_ptr()),
            k * UNIFIED_WIRE_BYTES,
            int(wire_buf.data_ptr()),
            k * PRIV_DIM,
            None,
        )


def test_unpack_wire_chunks_into_ptrs_parity_and_validation() -> None:
    import sts_rust_engine as sts

    _, wire_a, priv_a = _make_real_batch(k=7, seed=6101)
    _, wire_b, priv_b = _make_real_batch(k=13, seed=6202)
    _, wire_c, priv_c = _make_real_batch(k=5, seed=6303)
    chunks = [wire_a, wire_b, wire_c]
    privs = [priv_a, priv_b, priv_c]
    total = sum(c.shape[0] for c in chunks)

    ref_wire = np.concatenate(chunks, axis=0)
    ref_priv = np.concatenate(privs, axis=0)
    ref_arr = decode_wire_contiguous(ref_wire, total, privs=ref_priv, copy=True, int32_indices=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unpacker = PinnedBatchUnpacker(max_rows=16, device=device)  # forces dynamic resize to >=25
    np_views, t_views = unpacker.unpack_chunks(chunks, privs)
    for key, ref_val in ref_arr.items():
        assert np.array_equal(np_views[key], ref_val), f"mismatch on {key}"
        assert torch.equal(t_views[key].cpu(), torch.from_numpy(ref_val)), f"tensor mismatch on {key}"

    # Validation: wrong row sum must raise ValueError
    dst_ptrs = [
        (int(unpacker._host_t[k].data_ptr()), int(unpacker._host_t[k].numel() * unpacker._host_t[k].element_size()))
        for k in PinnedBatchUnpacker._WIRE_KEYS
    ]
    with pytest.raises(ValueError, match="total_rows"):
        sts.unpack_wire_chunks_into_ptrs([(int(wire_a.ctypes.data), 7)], dst_ptrs, 8)

    # Validation: misaligned destination pointer (+1 byte) must raise ValueError
    bad_align = list(dst_ptrs)
    bad_align[0] = (bad_align[0][0] + 1, bad_align[0][1])
    with pytest.raises(ValueError, match="align4=false"):
        sts.unpack_wire_chunks_into_ptrs([(int(wire_a.ctypes.data), 7)], bad_align, 7)

    # Validation: overlapping destination buffers must raise ValueError
    bad_overlap = list(dst_ptrs)
    bad_overlap[1] = bad_overlap[0]
    with pytest.raises(ValueError, match="overlap"):
        sts.unpack_wire_chunks_into_ptrs([(int(wire_a.ctypes.data), 7)], bad_overlap, 7)


def test_pinned_unpacker_gae_and_ppo_ema_drop_last_parity() -> None:
    _, wire_a, priv_a = _make_real_batch(k=6, seed=7101)
    _, wire_b, priv_b = _make_real_batch(k=5, seed=7202)

    def _mk_ep(w: np.ndarray, p: np.ndarray) -> dict:
        t_len = int(w.shape[0])
        return {
            "wires": w.copy(),
            "privs": p.copy(),
            "actions": [0] * t_len,
            "log_probs": [-0.5] * t_len,
            "values": [0.1] * t_len,
            "rewards": [0.05] * t_len,
            "acts": [1] * t_len,
            "floors": [1.0] * t_len,
            "hps": [70.0] * t_len,
            "max_hps": [80.0] * t_len,
            "mode": 1,
            "is_win": False,
            "last_battle_won": True,
            "final_hp": 70.0,
            "final_max_hp": 80.0,
            "final_floor": 2.0,
        }

    eps_ref = [_mk_ep(wire_a, priv_a), _mk_ep(wire_b, priv_b)]
    eps_pin = [_mk_ep(wire_a, priv_a), _mk_ep(wire_b, priv_b)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_b = compute_dual_chain_gae(eps_ref, fight_center=FightEndCenter(), reward_cfg=UnifiedRewardConfig(), int32_indices=True)
    unpacker = PinnedBatchUnpacker(max_rows=16, device=device)
    pin_b = compute_dual_chain_gae(
        eps_pin,
        fight_center=FightEndCenter(),
        reward_cfg=UnifiedRewardConfig(),
        int32_indices=True,
        pinned_unpacker=unpacker,
    )
    for key, ref_val in ref_b.items():
        assert np.array_equal(pin_b[key], ref_val), f"GAE batch mismatch on {key}"

    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128)
    net = UnifiedNet(cfg).to(device)
    ema_net = UnifiedNet(cfg).to(device).eval()
    ema_net.load_state_dict(net.state_dict())
    opt = HybridMuonAdam(net, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=device)
    pre_gpu = unpacker.stage_to_gpu(pin_b["_pinned_tensors"]) if device.type == "cuda" else None
    stats = update_unified_ppo(
        net,
        opt,
        pin_b,
        device=device,
        minibatch=4,
        grad_accum=1,
        epochs=2,
        ema_net=ema_net,
        ema_kl_coef=0.05,
        use_bf16=False,
        use_compile=False,
        pre_staged_gpu_obs=pre_gpu,
        drop_last_tail=True,
    )
    # 11 samples, mb=4, drop_last_tail=True -> 2 minibatches/epoch * 2 epochs = 4 optimizer steps
    assert stats["steps"] == 4.0
    assert np.isfinite(stats["policy_loss"])
    assert np.isfinite(stats["ema_kl"])
    assert stats["skip_nf"] == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Jagged FlashAttention-2 parity test")
def test_jagged_flashattn_trunk_and_gradient_parity() -> None:
    device = torch.device("cuda")
    torch.manual_seed(2026)
    cfg = UnifiedConfig(d_model=128, n_heads=4, n_layers=2, d_ff=256, use_sdpa=True, use_synergy_attn=False)
    net = UnifiedNet(cfg).to(device)

    batch_cpu, _, _ = _make_real_batch(k=16, seed=8080)
    batch_gpu = {k: v.to(device) for k, v in batch_cpu.items()}

    # Reference packed-padded forward + backward in bf16
    net.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_pad = net._forward_packed_path(batch_gpu, hl_detach=True, use_priv=True, compute_aux=True, use_jagged=False)
        loss_pad = (
            out_pad["logits"].float().masked_fill(batch_gpu["cand_mask"] < 0.5, 0.0).sum()
            + out_pad["v_priv_scalar"].float().sum()
            + out_pad["v_pub_scalar"].float().sum()
        ) * 1e-3
    loss_pad.backward()
    grads_pad = {k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}

    # Jagged zero-padding FlashAttention-2 forward + backward in bf16
    net.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_jag = net._forward_packed_path(batch_gpu, hl_detach=True, use_priv=True, compute_aux=True, use_jagged=True)
        loss_jag = (
            out_jag["logits"].float().masked_fill(batch_gpu["cand_mask"] < 0.5, 0.0).sum()
            + out_jag["v_priv_scalar"].float().sum()
            + out_jag["v_pub_scalar"].float().sum()
        ) * 1e-3
    loss_jag.backward()
    grads_jag = {k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}

    valid_c = batch_gpu["cand_mask"] >= 0.5
    diff_logits = float((out_jag["logits"][valid_c].float() - out_pad["logits"][valid_c].float()).abs().max().item())
    diff_vpub = float((out_jag["v_pub"].float() - out_pad["v_pub"].float()).abs().max().item())
    diff_vpriv = float((out_jag["v_priv"].float() - out_pad["v_priv"].float()).abs().max().item())
    assert diff_logits < 0.05, f"jagged logits max diff too large: {diff_logits}"
    assert diff_vpub < 0.05, f"jagged v_pub max diff too large: {diff_vpub}"
    assert diff_vpriv < 0.05, f"jagged v_priv max diff too large: {diff_vpriv}"

    assert set(grads_jag.keys()) == set(grads_pad.keys())
    for name, gp in grads_pad.items():
        gj = grads_jag[name]
        if float(gp.float().norm().item()) > 1e-4:
            cos = float(torch.nn.functional.cosine_similarity(gj.float().reshape(1, -1), gp.float().reshape(1, -1)).item())
            assert cos > 0.999, f"gradient mismatch on {name}: cos={cos}"


def test_merged_candidate_nonzero_and_clean_state_dict_parity() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(3031)
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, use_sdpa=True, use_synergy_attn=False)
    net = UnifiedNet(cfg).to(device)
    net.enable_compiled_subgraphs(mode="default", allowed_batch_sizes=(16, 32))
    assert all("_orig_mod." not in k for k in net.state_dict().keys())

    batch_cpu, _, _ = _make_real_batch(k=16, seed=9191)
    batch_gpu = {k: v.to(device) for k, v in batch_cpu.items()}
    # Mix combat (0) and macro (5) decisions in the same batch
    dec = batch_gpu["decision_type"].clone()
    dec[:8] = 0
    dec[8:] = 5
    batch_gpu["decision_type"] = dec
    batch_gpu["mode"][:8] = 0
    batch_gpu["mode"][8:] = 1

    # Packed merged single-nonzero forward + backward (fp32 for exact comparison)
    net._compiled_fns.setdefault("cand_score", net._cand_score_merged)
    net.zero_grad(set_to_none=True)
    out_p = net._forward_packed_path(batch_gpu, hl_detach=True, use_priv=True, compute_aux=True, use_jagged=False)
    valid_c = batch_gpu["cand_mask"] >= 0.5
    assert out_p["fh"] is not None
    assert float(out_p["fh"][8:].abs().max().item()) == 0.0
    loss_p = (
        out_p["logits"][valid_c].sum()
        + out_p["fh"][valid_c].sum()
        + out_p["v_priv_scalar"].sum()
        + out_p["v_pub_scalar"].sum()
    ) * 1e-3
    loss_p.backward()
    grads_p = {k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}

    # Dense force_dense=True reference forward + backward
    net.zero_grad(set_to_none=True)
    _, h_core, g = net.encode_trunk(
        batch_gpu["tok_ints"].long(),
        batch_gpu["tok_feats"].float(),
        batch_gpu["pool_ids"].long(),
        batch_gpu["pool_feats"].float(),
        batch_gpu["pool_counts"].float(),
        batch_gpu["mode"].long().view(-1),
        batch_gpu["decision_type"].long().view(-1),
        force_dense=True,
    )
    logits_d, fh_d = net.score_candidates(
        h_core,
        g,
        batch_gpu["cand_refs"].long(),
        batch_gpu["cand_feats"].float(),
        batch_gpu["cand_mask"].float(),
        batch_gpu["decision_type"].long().view(-1),
        core_active=(batch_gpu["tok_ints"][:, :, 0] != 0),
        force_dense=True,
    )
    v_pub_d, v_pub_s_d, _ = net.pub_value_heads(g, dec.long(), hl_detach=True, compute_hl=True)
    _, v_priv_s_d, _, _ = net.value_heads(g, dec.long(), batch_gpu["priv_feats"], hl_detach=True, use_priv=True, compute_aux=True)
    assert fh_d is not None
    fh_d_masked = torch.where((dec != 0).view(-1, 1, 1), torch.zeros_like(fh_d), fh_d)
    loss_d = (logits_d[valid_c].sum() + fh_d_masked[valid_c].sum() + v_priv_s_d.sum() + v_pub_s_d.sum()) * 1e-3
    loss_d.backward()
    grads_d = {k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}

    assert float((out_p["logits"][valid_c] - logits_d[valid_c]).abs().max().item()) < 1e-4
    valid_cb = valid_c & (dec == 0).unsqueeze(1)
    assert float((out_p["fh"][valid_cb] - fh_d[valid_cb]).abs().max().item()) < 1e-4
    for name, gd in grads_d.items():
        if float(gd.norm().item()) > 1e-5:
            assert torch.allclose(grads_p[name], gd, atol=1e-4, rtol=1e-3), f"grad diff on {name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Jagged SDPA sync check")
def test_jagged_sdpa_zero_item_syncs_and_padded_eval_parity() -> None:
    from slay_next.search.is_tree import _eval_wires_public_packed

    device = torch.device("cuda")
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128, use_sdpa=True)
    net = UnifiedNet(cfg).to(device).eval()

    batch_cpu, wire_2d, _ = _make_real_batch(k=12, seed=4141)
    batch_gpu = {k: v.to(device) for k, v in batch_cpu.items()}

    # Monkey-patch SDPA to assert 0 tensor.item() calls inside SDPA when min_seqlen=5 is passed
    orig_item = torch.Tensor.item
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention
    item_calls_in_sdpa = 0

    def tracked_sdpa(*args, **kwargs):
        nonlocal item_calls_in_sdpa
        def count_item(self_t, *a, **kw):
            nonlocal item_calls_in_sdpa
            if self_t.is_cuda:
                item_calls_in_sdpa += 1
            return orig_item(self_t, *a, **kw)
        torch.Tensor.item = count_item
        try:
            return orig_sdpa(*args, **kwargs)
        finally:
            torch.Tensor.item = orig_item

    torch.nn.functional.scaled_dot_product_attention = tracked_sdpa
    try:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = net._encode_trunk_jagged(
                batch_gpu["tok_ints"],
                batch_gpu["tok_feats"].float(),
                batch_gpu["pool_ids"],
                batch_gpu["pool_feats"].float(),
                batch_gpu["pool_counts"].float(),
                batch_gpu["mode"].long().view(-1),
                batch_gpu["decision_type"].long().view(-1),
            )
    finally:
        torch.nn.functional.scaled_dot_product_attention = orig_sdpa
    assert item_calls_in_sdpa == 0, f"Expected 0 CUDA .item() syncs inside jagged SDPA, got {item_calls_in_sdpa}"

    # Verify stage_to_device(..., pad_to=32) + _eval_wires_public_packed padded parity vs unpadded
    raw_bytes = wire_2d.tobytes()
    ref_logits, ref_vals = _eval_wires_public_packed(raw_bytes, 12, net, device)
    net._compiled_fns["blocks"] = net._run_blocks_and_norm  # simulate compiled bucket selection
    net._compiled_batch_sizes = {32}
    pad_logits, pad_vals = _eval_wires_public_packed(raw_bytes, 12, net, device)
    assert float(np.max(np.abs(ref_logits - pad_logits))) < 5e-3
    assert float(np.max(np.abs(ref_vals - pad_vals))) < 5e-3


def test_muon_foreach_matches_masked_reference() -> None:
    torch.manual_seed(55)
    m_a = torch.nn.Linear(64, 64, bias=False)
    m_b = torch.nn.Linear(64, 64, bias=False)
    m_b.load_state_dict(m_a.state_dict())
    opt_a = HybridMuonAdam(m_a, adam_lr=1e-3, muon_lr=5e-3, min_dim=64, device=torch.device("cpu"))
    opt_b = HybridMuonAdam(m_b, adam_lr=1e-3, muon_lr=5e-3, min_dim=64, device=torch.device("cpu"))

    for _ in range(3):
        x = torch.randn(8, 64)
        m_a(x).sum().backward()
        m_b(x).sum().backward()
        opt_a.step(ok=None)  # _foreach_ fast path
        opt_b.step(ok=torch.ones(()))  # masked reference path
        opt_a.zero_grad(set_to_none=True)
        opt_b.zero_grad(set_to_none=True)
    assert torch.allclose(m_a.weight, m_b.weight, atol=1e-5, rtol=1e-5)
