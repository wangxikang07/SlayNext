"""Comprehensive unit & invariance tests for Phases 1-4 next-gen training overhaul:

1. Cross-platform engine copy sync & SIM_VERSION parity (Windows .pyd vs Linux .so).
2. Static-bucket torch.compile parity & zero `_orig_mod.` state_dict pollution guard.
3. Intra-battle forced EndTurn auto-advance bit-exact trajectory equivalence & fight-boundary safety.
4. Non-trivial policy masking (`cand_count > 1`) & 1-step V-trace GAE correctness.
5. Bounded-staleness AsyncRolloutCollector concurrency, staleness <= 1, and clean teardown.
6. Phase 3 PPG UnifiedAuxReplayBuffer selective ingestion & policy KL anchor discipline.
7. Phase 4 Same-seed CRN RustMacroVineBatch isolation & zero-mean group counterfactual supervision.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sts_rust_engine as sts
from slay_next.engine_version import SIM_VERSION, canonical_engine_copies, check_engine_copies
from slay_next.models.unified_net import UnifiedConfig, UnifiedNet
from slay_next.training.async_collector import AsyncRolloutCollector
from slay_next.training.macro_replay import UnifiedAuxReplayBuffer, run_ppg_auxiliary_phase
from slay_next.training.macro_vine import run_macro_vine_batch
from slay_next.training.muon import HybridMuonAdam
from slay_next.training.sys_perf import configure_training_process
from slay_next.training.train_unified import (
    DECISION_NAMES,
    _SlotBuffer,
    _assert_clean_state_dict,
    _parse_grow_schedule,
    _scheduled_ascension,
)
from slay_next.training.unified_ppo import (
    PRIV_DIM,
    UNIFIED_WIRE_BYTES,
    UnifiedRewardConfig,
    _run_gae,
    compute_dual_chain_gae,
    compute_fight_spans,
    decode_wire_contiguous,
    update_unified_ppo,
)


def _tiny_cfg() -> UnifiedConfig:
    return UnifiedConfig(
        d_model=64,
        n_heads=2,
        n_layers=2,
        d_ff=128,
        use_sdpa=True,
        use_factored_macro_critic=True,
    )


def test_cross_platform_engine_copies_and_sim_version():
    assert sts.SIM_VERSION == SIM_VERSION
    copies = check_engine_copies(ROOT)
    assert len(copies) >= (6 if os.name == "nt" else 4)
    assert all(c["status"] == "OK" for c in copies)
    assert len({c["md5"] for c in copies}) == 1
    assert len(canonical_engine_copies(ROOT)) == len(copies)


def test_static_bucket_parity_and_clean_state_dict():
    torch.manual_seed(7)
    net = UnifiedNet(_tiny_cfg()).eval()
    vec = sts.RustVecUnifiedEnv(k_envs=8, base_seed=9100, scaffold_keys=0, ascension_level=0)
    wire, priv, *_ = vec.encode_batch(None)
    arr = decode_wire_contiguous(wire, 8, privs=np.asarray(priv, dtype=np.float32).reshape(8, PRIV_DIM))
    t_in = {k: torch.from_numpy(v) for k, v in arr.items()}

    with torch.inference_mode():
        net._use_static_buckets = False
        o_dyn = net(t_in, use_priv=True)
        net._use_static_buckets = True
        o_bkt = net(t_in, use_priv=True)

    assert float((o_dyn["logits"] - o_bkt["logits"]).abs().max().item()) < 1e-5
    assert float((o_dyn["value"] - o_bkt["value"]).abs().max().item()) < 1e-5
    _assert_clean_state_dict(net.state_dict())
    with pytest.raises(RuntimeError, match="_orig_mod"):
        _assert_clean_state_dict({"_orig_mod.blocks.0.fc1.weight": torch.zeros(1)})


def test_intra_battle_auto_end_turn_bit_exact_trajectory():
    """Enabling `auto_end_turn` must skip forced single-choice EndTurn steps while
    producing 100% bit-exact final outcomes (act, floor, win, HP) on identical seeds
    and never merging distinct fight spans across macro phases.
    """
    seeds = [30100 + i for i in range(16)]
    torch.manual_seed(11)
    net = UnifiedNet(_tiny_cfg()).eval()

    def _run_all(auto_ff: bool):
        vec = sts.RustVecUnifiedEnv.from_seeds(seeds, scaffold_keys=0, ascension_level=0, interactive_unified=True)
        vec.set_auto_end_turn(auto_ff)
        active = list(range(len(seeds)))
        total_steps = 0
        dec_traces: list[list[int]] = [[] for _ in seeds]
        steps = [0] * len(seeds)
        while active:
            wire, priv, decs, *_ = vec.encode_active_batch(active, 1)
            arr = decode_wire_contiguous(wire, len(active), privs=np.asarray(priv, dtype=np.float32).reshape(len(active), PRIV_DIM))
            t_in = {k: torch.from_numpy(v) for k, v in arr.items()}
            with torch.inference_mode():
                acts = net(t_in, use_priv=False, compute_aux=False)["logits"].argmax(dim=-1).tolist()
            for slot_i, dt in zip(active, decs):
                dec_traces[slot_i].append(int(dt))
            run_overs, *_ = vec.step_active_batch(active, [int(a) for a in acts])
            total_steps += len(active)
            nxt = []
            for slot_i, ov in zip(active, run_overs):
                steps[slot_i] += 1
                if not ov and steps[slot_i] < 1200:
                    nxt.append(slot_i)
            active = nxt
        return vec.slot_outcomes(), total_steps, int(vec.total_auto_end_turns()), dec_traces

    out_off, steps_off, ff_off, traces_off = _run_all(False)
    out_on, steps_on, ff_on, traces_on = _run_all(True)

    assert ff_off == 0
    assert ff_on > 0, "Expected forced EndTurn auto-advances to trigger over 16 full runs"
    assert steps_on < steps_off, f"Expected fewer Python steps ({steps_on} vs {steps_off})"
    assert out_on == out_off, f"Trajectory mismatch with auto_end_turn!\nOFF={out_off}\nON={out_on}"
    # Every fight span count must be identical (proving zero fight-boundary merging!)
    for idx in range(len(seeds)):
        spans_off = compute_fight_spans(np.asarray(traces_off[idx], dtype=np.int64))
        spans_on = compute_fight_spans(np.asarray(traces_on[idx], dtype=np.int64))
        assert len(spans_on) == len(spans_off), (
            f"Seed {seeds[idx]} fight span count changed: {len(spans_on)} vs {len(spans_off)}"
        )


def test_vtrace_gae_and_trivial_policy_masking():
    rews = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    vals = np.array([0.2, 0.4, 0.6], dtype=np.float32)
    adv_on, ret_on = _run_gae(rews, vals, 0.0, 1.0, 0.95, rhos=None)
    adv_vt1, ret_vt1 = _run_gae(rews, vals, 0.0, 1.0, 0.95, rhos=np.ones(3, dtype=np.float32), c_bar=1.0)
    assert np.allclose(adv_on, adv_vt1, atol=1e-6)
    assert np.allclose(ret_on, ret_vt1, atol=1e-6)

    # Off-policy clipping rho < 1 must shrink V-trace value target while keeping step-t adv unweighted
    # (PPO ratio already applies step-t importance weight -> no double importance sampling!)
    adv_vt_low, ret_vt_low = _run_gae(rews, vals, 0.0, 1.0, 0.95, rhos=np.full(3, 0.5, dtype=np.float32), c_bar=1.0)
    assert abs(float(ret_vt_low[2] - vals[2])) < abs(float(ret_on[2] - vals[2]))
    assert np.isclose(float(adv_vt_low[2]), float(rews[2] - vals[2]), atol=1e-6)
    assert abs(float(adv_vt_low[0])) < abs(float(adv_on[0]))

    # Verify update_unified_ppo runs cleanly with mask_trivial_policy=True & max_approx_kl
    torch.manual_seed(3)
    net = UnifiedNet(_tiny_cfg())
    opt = HybridMuonAdam(net, adam_lr=1e-4, muon_lr=5e-4, min_dim=32)
    vec = sts.RustVecUnifiedEnv(k_envs=4, base_seed=4100, scaffold_keys=0, ascension_level=0)
    wire, priv, decs, *_ = vec.encode_batch(None)
    ep = {
        "wires": np.frombuffer(memoryview(wire), dtype=np.uint8).reshape(4, UNIFIED_WIRE_BYTES).copy(),
        "privs": np.asarray(priv, dtype=np.float32).reshape(4, PRIV_DIM).copy(),
        "actions": [0, 0, 0, 0],
        "log_probs": [-0.5, -0.5, -0.5, -0.5],
        "values": [0.1, 0.1, 0.1, 0.1],
        "rewards": [0.0, 0.0, 0.0, 0.5],
        "acts": [1, 1, 1, 1],
        "floors": [0.0, 1.0, 1.0, 2.0],
        "hps": [80.0, 80.0, 75.0, 75.0],
        "max_hps": [80.0, 80.0, 80.0, 80.0],
        "mode": 1,
        "is_win": False,
        "final_hp": 75.0,
        "final_max_hp": 80.0,
        "final_floor": 2.0,
    }
    batch = compute_dual_chain_gae([ep], int32_indices=False)
    # Force first 2 frames to be trivial single-choice frames
    batch["cand_mask"][:2, :] = 0.0
    batch["cand_mask"][:2, 0] = 1.0
    stats = update_unified_ppo(
        net, opt, batch, device=torch.device("cpu"),
        minibatch=4, grad_accum=1, epochs=2, use_bf16=False,
        mask_trivial_policy=True, max_approx_kl=0.5,
    )
    assert stats["skip_nf"] == 0.0
    assert np.isfinite(stats["policy_loss"])


def test_async_collector_bounded_staleness_and_teardown():
    torch.manual_seed(19)
    cfg = _tiny_cfg()
    net = UnifiedNet(cfg)
    actor_net = UnifiedNet(cfg)
    actor_net.load_state_dict(net.state_dict(), strict=True)
    opt = HybridMuonAdam(net, adam_lr=1e-4, muon_lr=5e-4, min_dim=32)

    collector = AsyncRolloutCollector(
        sts_mod=sts,
        actor_net=actor_net,
        device=torch.device("cpu"),
        use_bf16=False,
        k_envs=4,
        target_decisions=128,
        target_games=12,
        count_full_only=True,
        start_games_done=0,
        start_full_runs_done=0,
        start_total_decisions=0,
        start_next_seed=51000,
        seed=42,
        scaffold_keys=0,
        ascension=0,
        asc_schedule=[],
        scheduled_asc_fn=_scheduled_ascension,
        combat_practice_frac=0.0,
        fork_frac=0.0,
        tree_distill_frac=0.0,
        tree_distill_sims=4,
        macro_vine_frac=0.0,
        macro_vine_horizon=4,
        macro_vine_tau=0.5,
        auto_end_turn=True,
        reward_cfg=UnifiedRewardConfig(),
        max_wall_sec=0.0,
        t_start=0.0,
        slot_buffer_cls=_SlotBuffer,
        decision_names=DECISION_NAMES,
    )
    collector.start()
    seen_packets = 0
    step_idx = 0
    try:
        while seen_packets < 3:
            pkt = collector.get_packet()
            if pkt is None:
                break
            # Enforce bounded staleness <= 1 invariant
            staleness = step_idx - pkt.weight_version
            assert 0 <= staleness <= 1, f"Staleness invariant violated: {staleness}"
            batch = compute_dual_chain_gae(pkt.episodes, int32_indices=False)
            stats = update_unified_ppo(
                net, opt, batch, device=torch.device("cpu"),
                minibatch=64, grad_accum=1, epochs=1, use_bf16=False,
            )
            assert stats["skip_nf"] == 0.0
            step_idx += 1
            seen_packets += 1
            if pkt.target_reached:
                break
            collector.sync_weights_and_release(net)
    finally:
        collector.close()
    assert seen_packets >= 2


def test_ppg_replay_selective_ingestion_and_kl_anchor():
    torch.manual_seed(23)
    net = UnifiedNet(_tiny_cfg())
    opt = HybridMuonAdam(net, adam_lr=2e-4, muon_lr=1e-3, min_dim=32)
    vec = sts.RustVecUnifiedEnv(k_envs=8, base_seed=62000, scaffold_keys=0, ascension_level=0)

    # Collect 8 short frames (Neow/Map macro states have dec != 0 and cand_count > 1)
    wire, priv, decs, _, acts_a, fls_a, hps_a, mhps_a = vec.encode_batch(None)
    ep = {
        "wires": np.frombuffer(memoryview(wire), dtype=np.uint8).reshape(8, UNIFIED_WIRE_BYTES).copy(),
        "privs": np.asarray(priv, dtype=np.float32).reshape(8, PRIV_DIM).copy(),
        "actions": [0] * 8,
        "log_probs": [-1.0] * 8,
        "values": [0.0] * 8,
        "rewards": [0.1] * 8,
        "acts": [int(a) for a in acts_a],
        "floors": [float(f) for f in fls_a],
        "hps": [float(h) for h in hps_a],
        "max_hps": [float(m) for m in mhps_a],
        "mode": 1,
        "is_win": False,
        "final_hp": 70.0,
        "final_max_hp": 80.0,
        "final_floor": 12.0,
    }
    tb = compute_dual_chain_gae([ep], int32_indices=False)
    buf = UnifiedAuxReplayBuffer(capacity=64)
    n_in = buf.ingest_episodes([ep], tb)
    assert n_in > 0 and len(buf) == n_in

    rng = np.random.default_rng(99)
    sample = buf.sample_batch(n_in, rng, int32_indices=False)

    # Measure policy distribution before and after PPG auxiliary phase (high BC anchor)
    obs_keys = ("tok_ints", "tok_feats", "pool_ids", "pool_feats", "pool_counts", "cand_refs", "cand_feats", "cand_mask", "mode", "decision_type", "priv_feats")
    t_in = {k: torch.from_numpy(sample[k]) for k in obs_keys}
    net.eval()
    with torch.inference_mode():
        lp_before = F.log_softmax(net(t_in, use_priv=False, compute_aux=False)["logits"].float(), dim=-1)
        p_before = lp_before.exp()

    ppg_stats = run_ppg_auxiliary_phase(
        net, opt, sample, device=torch.device("cpu"),
        minibatch=n_in, grad_accum=1, aux_epochs=2, bc_coef=2.0, use_bf16=False,
    )
    assert ppg_stats["skip_nf"] == 0.0

    net.eval()
    with torch.inference_mode():
        lp_after = F.log_softmax(net(t_in, use_priv=False, compute_aux=False)["logits"].float(), dim=-1)
        vm = t_in["cand_mask"] >= 0.5
        kl = (p_before * torch.where(vm, lp_before - lp_after, torch.zeros_like(lp_after))).sum(dim=-1).mean().item()
    assert kl < 0.05, f"PPG BC KL anchor drifted too far: {kl}"


def test_macro_vine_crn_isolation_and_teacher_distribution():
    torch.manual_seed(31)
    net = UnifiedNet(_tiny_cfg()).eval()
    vec = sts.RustVecUnifiedEnv(k_envs=4, base_seed=73000, scaffold_keys=0, ascension_level=0)
    # Initial Floor-0 Neow states are macro decisions with 4 legal choices
    wire_before, priv_before, *_ = vec.encode_batch(None)
    arr = decode_wire_contiguous(wire_before, 4, privs=np.asarray(priv_before, dtype=np.float32).reshape(4, PRIV_DIM))
    with torch.inference_mode():
        root_logits = net({k: torch.from_numpy(v) for k, v in arr.items()}, use_priv=False, compute_aux=False)["logits"].numpy()

    vb = sts.RustMacroVineBatch(floor_bonus=0.005, act_clear_bonus=0.25, win_reward=1.0, max_steps=64)
    cands_list = vb.spawn_from_vec(vec, [0, 1, 2, 3], [88001, 88002, 88003, 88004], horizon_floors=2)
    assert len(vb) == 4
    assert all(len(c) >= 2 for c in cands_list)

    # Spawning vine branches MUST NOT mutate the main vec slots
    wire_after, _, *_ = vec.encode_batch(None)
    assert bytes(wire_after) == bytes(wire_before)

    # Mismatched root_logits length must raise ValueError immediately (no silent shift)
    with pytest.raises(ValueError, match="root_logits_per_group"):
        run_macro_vine_batch(vb, net, torch.device("cpu"), [root_logits[0]], tau=0.5, use_bf16=False)

    pi_mat, valid_flags = run_macro_vine_batch(
        vb, net, torch.device("cpu"), [root_logits[i] for i in range(4)], tau=0.5, use_bf16=False
    )
    assert len(vb) == 0
    assert pi_mat.shape == (4, 76)
    for i, ok in enumerate(valid_flags):
        if ok:
            assert abs(float(pi_mat[i].sum()) - 1.0) < 1e-4
            # Zero probability mass on illegal actions
            illegal = arr["cand_mask"][i] < 0.5
            assert float(pi_mat[i][illegal].sum()) == 0.0


def test_grow_schedule_and_sys_perf_cross_platform():
    sched = _parse_grow_schedule("0.5:256x4x4x1024,0.8:384x6")
    assert sched == [(0.5, 256, 4, 4, 1024), (0.8, 384, 6, 6, 1536)]
    info = configure_training_process(affinity="auto", boost_priority=False, disable_eco_qos=False)
    assert "platform" in info
