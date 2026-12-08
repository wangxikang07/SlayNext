"""Epoch 10 overhaul unit & integration tests covering Tasks 1-9."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch

from slay_next.export.export_onnx import export_unified_onnx
from slay_next.models.unified_net import (
    UnifiedConfig,
    UnifiedNet,
    load_unified_state_dict_compat,
)
from slay_next.training.async_collector import AsyncRolloutCollector
from slay_next.training.muon import HybridMuonAdam
from slay_next.training.train_unified import (
    DECISION_NAMES,
    _SlotBuffer,
    _parse_ascension_mix,
    _parse_eval_ascensions,
    _sample_ascension,
    _scheduled_ascension,
    resolve_resume_best_floors,
    resolve_resume_model_config,
)
from slay_next.training.unified_ppo import (
    PRIV_DIM,
    UNIFIED_WIRE_BYTES,
    FightEndCenter,
    UnifiedRewardConfig,
    compute_dual_chain_gae,
    compute_full_run_step_reward,
    update_unified_ppo,
)
from tools.eval_is_tree import _run_arm
from tools.grow_model import _verify_drift, grow_model


def _make_real_batch(k: int = 8, seed: int = 9901, mode_override: int | None = None) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]:
    import sts_rust_engine as sts

    vec = sts.RustVecUnifiedEnv(k_envs=k, base_seed=seed, scaffold_keys=0, ascension_level=0)
    wire_buf, priv_flat, *_ = vec.encode_batch(mode_override)
    priv_mat = np.asarray(priv_flat, dtype=np.float32).reshape(k, PRIV_DIM)
    wire_2d = np.frombuffer(memoryview(wire_buf), dtype=np.uint8).reshape(k, UNIFIED_WIRE_BYTES).copy()
    from slay_next.training.unified_ppo import decode_wire_contiguous

    arr = decode_wire_contiguous(wire_buf, k, privs=priv_mat, copy=True)
    batch = {key: torch.from_numpy(val) for key, val in arr.items()}
    return batch, wire_2d, priv_mat


def _make_mixed_ppo_batch(n_combat: int = 4, n_macro: int = 4, seed: int = 1234) -> dict[str, np.ndarray]:
    k = n_combat + n_macro
    _, wire_2d, priv_mat = _make_real_batch(k=k, seed=seed)
    for i in range(n_combat):
        wire_2d[i, 16388:16396] = np.array([1, 0], dtype=np.int32).view(np.uint8)
        # Ensure at least 2 valid candidates so frames are non-trivial
        cm = np.zeros((76,), dtype=np.float32)
        cm[:3] = 1.0
        wire_2d[i, 16084:16388] = cm.view(np.uint8)
    for i in range(n_combat, k):
        wire_2d[i, 16388:16396] = np.array([1, 5], dtype=np.int32).view(np.uint8)
        cm = np.zeros((76,), dtype=np.float32)
        cm[:3] = 1.0
        wire_2d[i, 16084:16388] = cm.view(np.uint8)

    ep = {
        "wires": wire_2d,
        "privs": priv_mat,
        "actions": [0] * k,
        "log_probs": [-0.7] * k,
        "values": [0.2] * k,
        "rewards": [0.05] * (k - 1) + [0.5],
        "acts": [1] * k,
        "floors": [float(i + 1) for i in range(k)],
        "hps": [70.0] * k,
        "max_hps": [80.0] * k,
        "mode": 1,
        "is_win": False,
        "last_battle_won": True,
        "final_hp": 70.0,
        "final_max_hp": 80.0,
        "final_floor": float(k + 1),
    }
    return compute_dual_chain_gae([ep], fight_center=FightEndCenter(), reward_cfg=UnifiedRewardConfig())


# Task 1: Cross-Ascension best_*_floor reset on --resume
def test_cross_ascension_resume_best_floor_reset() -> None:
    blob = {
        "best_pure_floor": 48.0,
        "best_search_floor": 45.0,
        "provenance": {"knobs": {"ascension": 5}},
    }
    # Same ascension, no mix -> keep
    bp, bs, reset = resolve_resume_best_floors(blob, eval_asc=5, ascension_mix="")
    assert (bp, bs, reset) == (48.0, 45.0, False)

    # Different ascension (A5 -> A0 or A10) -> reset
    bp, bs, reset = resolve_resume_best_floors(blob, eval_asc=0, ascension_mix="")
    assert (bp, bs, reset) == (-1.0, -1.0, True)

    bp, bs, reset = resolve_resume_best_floors(blob, eval_asc=10, ascension_mix="")
    assert (bp, bs, reset) == (-1.0, -1.0, True)

    # Ascension mix active -> reset even if target eval_asc happens to match
    bp, bs, reset = resolve_resume_best_floors(blob, eval_asc=5, ascension_mix="0:0.25,5:0.45,10:0.30")
    assert (bp, bs, reset) == (-1.0, -1.0, True)


# Task 2: Per-domain diagnostics in unified_ppo.py
def test_per_domain_diagnostics_keys_and_values() -> None:
    batch = _make_mixed_ppo_batch(n_combat=3, n_macro=5, seed=2001)
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128)
    net = UnifiedNet(cfg)
    opt = HybridMuonAdam(net, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu"))
    stats = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=8,
        epochs=1,
        use_bf16=False,
        mask_trivial_policy=True,
    )
    req_keys = ("pi_combat", "pi_macro", "ent_combat", "ent_macro", "v_combat_rmse", "v_macro_rmse", "macro_frac")
    for k in req_keys:
        assert k in stats, f"Missing diagnostic key {k}"
        assert np.isfinite(stats[k]), f"Non-finite {k}={stats[k]}"
    assert np.isclose(stats["macro_frac"], 5.0 / 8.0, atol=1e-6)
    assert stats["ent_combat"] > 0.0
    assert stats["ent_macro"] > 0.0
    assert stats["v_combat_rmse"] >= 0.0
    assert stats["v_macro_rmse"] >= 0.0


# Task 3: HL-Gauss mode (legacy, off, calibrated)
def test_hl_mode_off_and_calibrated() -> None:
    batch = _make_mixed_ppo_batch(n_combat=4, n_macro=4, seed=2002)

    # 1) off: skips value_hl_* / pub_value_hl_* forward & CE loss completely
    cfg_off = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off", pub_value_mode="blend")
    net_off = UnifiedNet(cfg_off)
    with torch.no_grad():
        net_off.pub_hl_beta.fill_(1.0)
        net_off.hl_beta.fill_(1.0)
    opt_off = HybridMuonAdam(net_off, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu"))
    stats_off = update_unified_ppo(
        net_off,
        opt_off,
        batch,
        device=torch.device("cpu"),
        minibatch=8,
        epochs=1,
        use_bf16=False,
    )
    assert stats_off["hl_loss"] == 0.0

    # Verify zero gradients on all HL head weights when hl_mode="off"
    mb_t = {k: torch.from_numpy(batch[k]) for k in ("tok_ints", "tok_feats", "pool_ids", "pool_feats", "pool_counts", "cand_refs", "cand_feats", "cand_mask", "mode", "decision_type", "priv_feats")}
    net_off.zero_grad(set_to_none=True)
    out_off = net_off(mb_t, hl_detach=False, use_priv=True, compute_aux=True)
    assert out_off["priv_hl_logits"] is None
    assert out_off["pub_hl_logits"] is None
    (out_off["v_priv"].sum() + out_off["v_pub"].sum()).backward()
    for name, p in net_off.named_parameters():
        if "value_hl_" in name:
            assert p.grad is None, f"Unexpected gradient on {name} in hl_mode='off'"

    # 2) calibrated: combat vs macro calibrated ranges & non-zero blend
    cfg_cal = UnifiedConfig(
        d_model=64,
        n_heads=2,
        n_layers=1,
        d_ff=128,
        hl_mode="calibrated",
        pub_value_mode="blend",
    )
    net_cal = UnifiedNet(cfg_cal)
    assert (net_cal.value_hl_combat.v_min, net_cal.value_hl_combat.v_max) == (-1.5, 2.5)
    assert (net_cal.value_hl_macro.v_min, net_cal.value_hl_macro.v_max) == (-0.5, 3.5)
    assert (net_cal.pub_value_hl_combat.v_min, net_cal.pub_value_hl_combat.v_max) == (0.0, 1.5)
    assert (net_cal.pub_value_hl_macro.v_min, net_cal.pub_value_hl_macro.v_max) == (-0.5, 3.5)

    # Verify row-wise expected_value uses distinct combat/macro bin_centers when hl_beta/pub_hl_beta > 0
    with torch.no_grad():
        net_cal.hl_beta.fill_(1.0)
        net_cal.pub_hl_beta.fill_(1.0)
        # Uniform logits -> expected_value = midpoint of [v_min, v_max]
        g = torch.zeros((2, 64))
        dec = torch.tensor([0, 5], dtype=torch.long)
        v_pub, _, _ = net_cal.pub_value_heads(g, dec, hl_detach=True, compute_hl=True)
        assert np.isclose(float(v_pub[0].item()), 0.75, atol=1e-4)  # (0.0 + 1.5)/2
        assert np.isclose(float(v_pub[1].item()), 1.50, atol=1e-4)  # (-0.5 + 3.5)/2

    # Warm-start from legacy checkpoint must preserve calibrated bin_edges/bin_centers
    net_leg = UnifiedNet(UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="legacy"))
    notes = load_unified_state_dict_compat(net_cal, net_leg.state_dict())
    assert any("keep_calibrated_bins:" in n for n in notes)
    assert (float(net_cal.pub_value_hl_combat.bin_edges[0]), float(net_cal.pub_value_hl_combat.bin_edges[-1])) == (0.0, 1.5)

    opt_cal = HybridMuonAdam(net_cal, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu"))
    stats_cal = update_unified_ppo(
        net_cal,
        opt_cal,
        batch,
        device=torch.device("cpu"),
        minibatch=8,
        epochs=1,
        use_bf16=False,
        pub_hl_beta=0.5,
        hl_beta=0.5,
    )
    assert stats_cal["hl_loss"] > 0.0
    assert float(net_cal.hl_beta.item()) == 0.5
    assert float(net_cal.pub_hl_beta.item()) == 0.5

    # Regression check: resuming a checkpoint whose model_config has `pub_hl_combat_max: None`
    # or stale `1.5` under `--hl-mode calibrated --combat-pub-target macro_cont` must override to 3.5,
    # and switching back to tactical must clear stale 3.5 -> None ([0.0, 1.5]).
    raw_none = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128).to_dict()
    assert "pub_hl_combat_max" in raw_none and raw_none["pub_hl_combat_max"] is None
    resumed_mc = resolve_resume_model_config(
        raw_none,
        eff_use_sdpa=False,
        eff_hl_mode="calibrated",
        eff_pub_value_mode="blend",
        eff_pub_hl_c_max=3.5,
        use_factored_macro_critic=False,
        use_synergy_attn=False,
        synergy_scope=None,
    )
    assert resumed_mc.pub_hl_combat_max == 3.5
    net_mc = UnifiedNet(resumed_mc)
    assert (net_mc.pub_value_hl_combat.v_min, net_mc.pub_value_hl_combat.v_max) == (0.0, 3.5)

    resumed_tac = resolve_resume_model_config(
        resumed_mc.to_dict(),
        eff_use_sdpa=False,
        eff_hl_mode="calibrated",
        eff_pub_value_mode="blend",
        eff_pub_hl_c_max=None,
        use_factored_macro_critic=False,
        use_synergy_attn=False,
        synergy_scope=None,
    )
    assert resumed_tac.pub_hl_combat_max is None
    net_tac = UnifiedNet(resumed_tac)
    assert (net_tac.pub_value_hl_combat.v_min, net_tac.pub_value_hl_combat.v_max) == (0.0, 1.5)

    # Regression check (#31): load_unified_state_dict_compat must handle CUDA state_dict -> CPU/CUDA net
    if torch.cuda.is_available():
        cuda_dev = torch.device("cuda")
        net_gpu = UnifiedNet(resumed_tac).to(cuda_dev)
        sd_gpu = {k: v.to(cuda_dev) for k, v in net_leg.state_dict().items()}
        notes_gpu = load_unified_state_dict_compat(net_gpu, sd_gpu)
        assert any("keep_calibrated_bins:" in n for n in notes_gpu)
        sd_cpu = {k: v.cpu() for k, v in net_leg.state_dict().items()}
        notes_mix = load_unified_state_dict_compat(net_gpu, sd_cpu)
        assert any("keep_calibrated_bins:" in n for n in notes_mix)


# Task 4: Macro policy gradient weight (--macro-pi-weight)
def test_macro_pi_weight_bit_exact_default_and_reweighting() -> None:
    batch = _make_mixed_ppo_batch(n_combat=4, n_macro=4, seed=2003)
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128)
    torch.manual_seed(99)
    net_a = UnifiedNet(cfg)
    net_b = UnifiedNet(cfg)
    net_b.load_state_dict(net_a.state_dict())

    opt_a = HybridMuonAdam(net_a, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu"))
    opt_b = HybridMuonAdam(net_b, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu"))
    s_a = update_unified_ppo(net_a, opt_a, batch, device=torch.device("cpu"), minibatch=8, epochs=1, use_bf16=False, seed=7, mask_trivial_policy=True)
    s_b = update_unified_ppo(net_b, opt_b, batch, device=torch.device("cpu"), minibatch=8, epochs=1, use_bf16=False, seed=7, mask_trivial_policy=True, macro_pi_weight=1.0)
    assert s_a["policy_loss"] == s_b["policy_loss"]
    for pa, pb in zip(net_a.parameters(), net_b.parameters()):
        assert torch.equal(pa, pb)

    # Check exact analytical weighting at macro_pi_weight=3.0 (non-trivial 4 combat + 4 macro)
    torch.manual_seed(99)
    net_c = UnifiedNet(cfg)
    net_c.load_state_dict(net_a.state_dict())
    net_d = UnifiedNet(cfg)
    net_d.load_state_dict(net_a.state_dict())
    opt_d = HybridMuonAdam(net_d, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu"))
    # Give macro and combat distinct advantages so pi_combat != pi_macro
    batch2 = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in batch.items()}
    batch2["advantages"][:4] = 1.0
    batch2["advantages"][4:] = -1.0
    s_w1 = update_unified_ppo(
        net_c,
        HybridMuonAdam(net_c, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu")),
        batch2,
        device=torch.device("cpu"),
        minibatch=8,
        epochs=1,
        use_bf16=False,
        seed=7,
        mask_trivial_policy=True,
        macro_pi_weight=1.0,
    )
    s_w3 = update_unified_ppo(
        net_d,
        opt_d,
        batch2,
        device=torch.device("cpu"),
        minibatch=8,
        epochs=1,
        use_bf16=False,
        seed=7,
        mask_trivial_policy=True,
        macro_pi_weight=3.0,
    )
    expected_pi = (4.0 * s_w1["pi_combat"] + 3.0 * 4.0 * s_w1["pi_macro"]) / (4.0 + 3.0 * 4.0)
    assert np.isclose(s_w3["policy_loss"], expected_pi, atol=1e-6)


# Task 5: Act-4 decoupled reward
def test_act4_decoupled_reward_predicates() -> None:
    leg = UnifiedRewardConfig(reward_mode="legacy")
    dec = UnifiedRewardConfig(reward_mode="act4_decoupled")

    # Act 1->2 & Act 2->3 match
    assert np.isclose(
        compute_full_run_step_reward(dec, prev_act=1, prev_floor=16, new_act=2, new_floor=17, is_win=False),
        0.25 + 0.005,
    )
    assert np.isclose(
        compute_full_run_step_reward(dec, prev_act=2, prev_floor=33, new_act=3, new_floor=34, is_win=False),
        0.25 + 0.005,
    )
    # Act 3 Boss clear -> Act 4 entry (3 keys) pays act3_clear_bonus=1.0 immediately
    r_enter_act4 = compute_full_run_step_reward(
        dec, prev_act=3, prev_floor=50, new_act=4, new_floor=51, is_win=False, battle_over=True, battle_won=True
    )
    # Act 3 Boss clear -> Floor 51 Victory (without 3 keys) ALSO pays act3_clear_bonus=1.0
    r_act3_vic = compute_full_run_step_reward(
        dec, prev_act=3, prev_floor=50, new_act=3, new_floor=51, is_win=True, battle_over=True, battle_won=True
    )
    assert np.isclose(r_enter_act4, 1.005)
    assert np.isclose(r_act3_vic, 1.005)
    assert np.isclose(r_enter_act4, r_act3_vic)

    # Shield & Spear clear on Floor 54 pays act4_elite_bonus=0.3
    r_ss = compute_full_run_step_reward(
        dec, prev_act=4, prev_floor=54, new_act=4, new_floor=54, is_win=False, battle_over=True, battle_won=True
    )
    assert np.isclose(r_ss, 0.3)
    # Subsequent card-reward pick on Floor 54 does NOT double-pay
    r_ss_pick = compute_full_run_step_reward(
        dec, prev_act=4, prev_floor=54, new_act=4, new_floor=54, is_win=False, battle_over=False, battle_won=False
    )
    assert np.isclose(r_ss_pick, 0.0)

    # Corrupt Heart kill (is_win and new_act >= 4) pays heart_win_bonus=1.5 (+ floor 55->56)
    r_hrt = compute_full_run_step_reward(
        dec, prev_act=4, prev_floor=55, new_act=4, new_floor=56, is_win=True, battle_over=True, battle_won=True
    )
    assert np.isclose(r_hrt, 1.505)

    # Legacy preserves old behavior bit-identically
    assert np.isclose(
        compute_full_run_step_reward(leg, prev_act=3, prev_floor=50, new_act=4, new_floor=51, is_win=False),
        0.255,
    )
    assert np.isclose(
        compute_full_run_step_reward(leg, prev_act=3, prev_floor=50, new_act=3, new_floor=51, is_win=True),
        1.005,
    )


# Task 6: Multi-ascension mixture & AsyncRolloutCollector integration
def test_multi_ascension_mix_and_async_collector() -> None:
    import sts_rust_engine as sts

    mix = _parse_ascension_mix("0:0.25,5:0.45,10:0.30")
    assert len(mix) == 3
    assert np.isclose(sum(p for _, p in mix), 1.0)
    rng = np.random.default_rng(42)
    counts = {0: 0, 5: 0, 10: 0}
    for _ in range(2000):
        a = _sample_ascension(0, [], mix, 0.0, rng)
        counts[a] += 1
    assert abs(counts[0] / 2000.0 - 0.25) < 0.04
    assert abs(counts[5] / 2000.0 - 0.45) < 0.04
    assert abs(counts[10] / 2000.0 - 0.30) < 0.04

    assert _parse_eval_ascensions("0,5,10,5", 0) == [0, 5, 10]
    assert _parse_eval_ascensions("", 7) == [7]

    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128)
    actor_net = UnifiedNet(cfg)
    collector = AsyncRolloutCollector(
        sts_mod=sts,
        actor_net=actor_net,
        device=torch.device("cpu"),
        use_bf16=False,
        k_envs=2,
        target_decisions=8,
        target_games=2,
        count_full_only=True,
        start_games_done=0,
        start_full_runs_done=0,
        start_total_decisions=0,
        start_next_seed=100,
        seed=7,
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
        reward_cfg=UnifiedRewardConfig(reward_mode="act4_decoupled"),
        max_wall_sec=30.0,
        t_start=0.0,
        slot_buffer_cls=_SlotBuffer,
        decision_names=DECISION_NAMES,
        asc_mix=mix,
    )
    collector._t_start = __import__("time").time()
    collector.start()
    try:
        pkt = collector.get_packet()
        assert pkt is not None and len(pkt.episodes) >= 1
    finally:
        collector.close()


# Task 7: Memory-safe Deck/Relic-only Synergy Attention
def test_deck_relic_synergy_attn_warmstart_pool_isolation_onnx_and_grow() -> None:
    assert UnifiedConfig().synergy_scope == "all"

    # Warm-start zero-drift from real epoch9 checkpoint if present, else synthetic base net
    ckpt_p = Path("checkpoints/epoch9_a5_v1/latest_unified.pt")
    if ckpt_p.exists():
        blob = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        cfg_d = blob.get("model_config") or {}
        base_cfg = UnifiedConfig(**{k: v for k, v in cfg_d.items() if k in UnifiedConfig.__dataclass_fields__})
        base_net = UnifiedNet(base_cfg).eval()
        load_unified_state_dict_compat(base_net, blob["model_state_dict"])
        syn_cfg = UnifiedConfig(**{**base_cfg.to_dict(), "use_synergy_attn": True, "synergy_scope": "deck_relic"})
        syn_net = UnifiedNet(syn_cfg).eval()
        load_unified_state_dict_compat(syn_net, blob["model_state_dict"])
    else:
        base_cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128, use_synergy_attn=False)
        syn_cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128, use_synergy_attn=True, synergy_scope="deck_relic")
        base_net = UnifiedNet(base_cfg).eval()
        syn_net = UnifiedNet(syn_cfg).eval()
        load_unified_state_dict_compat(syn_net, base_net.state_dict())

    batch, _, _ = _make_real_batch(k=6, seed=3031)
    # Populate all 5 pools so pools 0..2 AND 3..4 are non-empty
    batch["pool_ids"][:, :, :4] = torch.randint(1, 50, (6, 5, 4))
    batch["pool_counts"][:, :] = 4.0

    with torch.no_grad():
        ob = base_net(batch, use_priv=False, compute_aux=False)
        os_ = syn_net(batch, use_priv=False, compute_aux=False)
        assert float((os_["logits"] - ob["logits"]).abs().max().item()) < 1e-6
        assert float((os_["v_pub"] - ob["v_pub"]).abs().max().item()) < 1e-6

    # Build compact synergy net to test gradients, packed vs dense parity, ONNX, and grow_model
    torch.manual_seed(11)
    s_cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128, use_sdpa=True, use_synergy_attn=True, synergy_scope="deck_relic")
    net = UnifiedNet(s_cfg)
    assert net.pma_out is not None and net.cand_cross_out is not None
    with torch.no_grad():
        torch.nn.init.normal_(net.pma_out.weight, std=0.05)
        torch.nn.init.normal_(net.pma_out.bias, std=0.05)
        torch.nn.init.normal_(net.cand_cross_out.weight, std=0.05)
        torch.nn.init.normal_(net.cand_cross_out.bias, std=0.05)

    # Verify PMA only reads pools 3:5 (pma_queries[0:3] receives ZERO grad, [3:5] receives non-zero grad)
    net.zero_grad(set_to_none=True)
    out_tr = net(batch, use_priv=True, compute_aux=True)
    (out_tr["logits"].masked_fill(batch["cand_mask"] < 0.5, 0.0).sum() + out_tr["v_pub"].sum()).backward()
    assert net.pma_queries is not None and net.pma_queries.grad is not None
    assert float(net.pma_queries.grad[:3].abs().max().item()) == 0.0
    assert float(net.pma_queries.grad[3:5].abs().max().item()) > 0.0

    # Packed vs dense static parity
    net.eval()
    with torch.no_grad():
        out_p = net(batch, use_priv=False, compute_aux=False)
        out_d = net.forward_static_infer(batch, use_priv=False)
        assert float((out_p["logits"] - out_d["logits"]).abs().max().item()) < 1e-4
        assert float((out_p["v_pub"] - out_d["v_pub"]).abs().max().item()) < 1e-4

    # ONNX opset 17 export + ORT parity (strictly 9 public inputs, 0 priv)
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = Path(tmpdir) / "syn_dr.onnx"
        info = export_unified_onnx(net, onnx_path, opset=17)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_names = [inp.name for inp in sess.get_inputs()]
        assert len(in_names) == 13
        assert all("priv" not in name.lower() for name in in_names)
        assert info["max_diff_logits"] < 1e-4
        assert info["max_diff_value"] < 1e-4

    # grow_model preserves synergy_scope="deck_relic" with < 1e-4 drift
    grown = grow_model(net, d_new=96, n_layers_new=3, n_heads_new=3, d_ff_new=192)
    assert grown.cfg.synergy_scope == "deck_relic"
    dl, dv = _verify_drift(net, grown)
    assert dl < 1e-4 and dv < 1e-4


# Task 8: Post-fight macro continuation leaf target (--combat-pub-target macro_cont)
def test_combat_pub_target_macro_cont_and_practice_isolation() -> None:
    _, wire_2d, priv_mat = _make_real_batch(k=8, seed=4004)
    # Ep 1 (mode=1): 2 combat frames -> macro frame (val[2]=2.0, rew[1]=0.1 => v_post=2.1) -> 2 lost combat frames
    ep_full = {
        "wires": wire_2d[:5].copy(),
        "privs": priv_mat[:5].copy(),
        "actions": [0] * 5,
        "log_probs": [-0.5] * 5,
        "values": [0.1, 0.2, 2.0, 0.1, 0.1],
        "rewards": [0.0, 0.1, 0.0, 0.0, 0.0],
        "acts": [1, 1, 1, 2, 2],
        "floors": [1.0, 1.0, 2.0, 20.0, 20.0],
        "hps": [70.0] * 5,
        "max_hps": [80.0] * 5,
        "mode": 1,
        "is_win": False,
        "last_battle_won": False,
        "final_hp": 0.0,
        "final_max_hp": 80.0,
        "final_floor": 20.0,
    }
    for t_i, dt_v in enumerate((0, 0, 5, 0, 0)):
        ep_full["wires"][t_i, 16388:16396] = np.array([1, dt_v], dtype=np.int32).view(np.uint8)

    # Ep 2 (mode=0): combat practice win (tactical_v = 1.25)
    ep_prac = {
        "wires": wire_2d[5:8].copy(),
        "privs": priv_mat[5:8].copy(),
        "actions": [0] * 3,
        "log_probs": [-0.5] * 3,
        "values": [0.5, 0.5, 0.5],
        "rewards": [0.0, 0.0, 1.25],
        "acts": [1] * 3,
        "floors": [1.0] * 3,
        "hps": [80.0] * 3,
        "max_hps": [80.0] * 3,
        "mode": 0,
        "is_win": True,
        "final_hp": 80.0,
        "final_max_hp": 80.0,
        "final_floor": 1.0,
    }
    for t_i in range(3):
        ep_prac["wires"][t_i, 16388:16396] = np.array([0, 0], dtype=np.int32).view(np.uint8)

    batch = compute_dual_chain_gae(
        [ep_full, ep_prac],
        fight_center=FightEndCenter(),
        reward_cfg=UnifiedRewardConfig(),
        combat_pub_target="macro_cont",
    )
    pub_ret = batch["pub_returns"]
    # Won mode=1 fight targets clip(v_post=2.1, 0.05, 3.49) = 2.1
    assert np.isclose(pub_ret[0], 2.1, atol=1e-5)
    assert np.isclose(pub_ret[1], 2.1, atol=1e-5)
    # Macro frame keeps macro return
    assert np.isclose(pub_ret[2], batch["returns"][2], atol=1e-5)
    # Lost mode=1 fight targets 0.0
    assert np.isclose(pub_ret[3], 0.0, atol=1e-5)
    assert np.isclose(pub_ret[4], 0.0, atol=1e-5)
    # mode=0 practice keeps tactical target untouched in pub_returns
    assert np.isclose(pub_ret[5], 1.25, atol=1e-5)

    # Isolate mode=0 practice from macro_cont v_pub MSE & v_combat_rmse:
    # Perturbing mode=0 pub_returns must NOT change pub_value_mlp_combat gradients or v_combat_rmse!
    batch_b = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in batch.items()}
    batch_b["pub_returns"][5:8] = 999.0

    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128)
    torch.manual_seed(55)
    net_a = UnifiedNet(cfg)
    net_b = UnifiedNet(cfg)
    net_b.load_state_dict(net_a.state_dict())

    s_a = update_unified_ppo(
        net_a,
        HybridMuonAdam(net_a, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu")),
        batch,
        device=torch.device("cpu"),
        minibatch=8,
        epochs=1,
        use_bf16=False,
        seed=9,
        combat_pub_target="macro_cont",
    )
    s_b = update_unified_ppo(
        net_b,
        HybridMuonAdam(net_b, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu")),
        batch_b,
        device=torch.device("cpu"),
        minibatch=8,
        epochs=1,
        use_bf16=False,
        seed=9,
        combat_pub_target="macro_cont",
    )
    assert np.isclose(s_a["v_pub_rmse"], s_b["v_pub_rmse"], atol=1e-6)
    assert np.isclose(s_a["v_combat_rmse"], s_b["v_combat_rmse"], atol=1e-6)
    for (na, pa), (nb, pb) in zip(net_a.named_parameters(), net_b.named_parameters()):
        if "pub_value_mlp_combat" in na or "pub_value_hl_combat" in na:
            assert torch.allclose(pa, pb, atol=1e-6), f"mode=0 leaked into {na}"


# Task 9: eval_is_tree.py extensions & JSON dump structure
def test_eval_is_tree_extensions_and_dump() -> None:
    import sts_rust_engine as sts

    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128)
    net = UnifiedNet(cfg).eval()
    pure_res = _run_arm(
        sts,
        net,
        torch.device("cpu"),
        seeds=[202611, 202612],
        use_search=False,
        sims=0,
        max_batch=8,
        kl_beta=0.06,
        uncertainty_gate=0.90,
        scaffold_keys=3,
    )
    for key in ("avg_floor", "act4_reach", "heart_wins", "heart_win_rate", "key_rates", "death_by_act", "death_by_boss", "death_by_room"):
        assert key in pure_res, f"Missing {key} in _run_arm result"
    assert set(pure_res["key_rates"].keys()) == {"ruby", "emerald", "sapphire", "all_three"}
    assert pure_res["key_rates"]["all_three"] == 1.0

    # Verify CLI --help exposes all new Task 9 flags
    proc = subprocess.run(
        [sys.executable, "tools/eval_is_tree.py", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--hall-sims", "--elite-sims", "--boss-sims", "--max-root-actions", "--scaffold-keys"):
        assert flag in proc.stdout, f"Missing CLI flag {flag} in eval_is_tree.py"

    # Verify end-to-end JSON dump with a saved tiny checkpoint
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_p = Path(tmpdir) / "tiny.pt"
        dump_p = Path(tmpdir) / "out.json"
        torch.save({"model_config": cfg.to_dict(), "model_state_dict": net.state_dict()}, str(ckpt_p))
        run_p = subprocess.run(
            [
                sys.executable,
                "tools/eval_is_tree.py",
                "--ckpt",
                str(ckpt_p),
                "--seeds",
                "1",
                "--sims",
                "4",
                "--max-root-actions",
                "4",
                "--scaffold-keys",
                "3",
                "--device",
                "cpu",
                "--dump",
                str(dump_p),
            ],
            capture_output=True,
            text=True,
        )
        assert run_p.returncode == 0, f"eval_is_tree.py failed: {run_p.stderr}"
        payload = json.loads(dump_p.read_text(encoding="utf-8"))
        assert payload["scaffold_keys"] == 3
        assert payload["max_root_actions"] == 4
        assert "heart_wins" in payload["tree"]
        assert "key_rates" in payload["tree"]
        assert "death_by_act" in payload["tree"]
        assert "death_by_boss" in payload["tree"]


def test_eval_defaults_match_rust_is_tree_config() -> None:
    """Anti-drift check: eval_is_tree and eval_component_benches match Rust IsTreeConfig::default()."""
    import ast
    import inspect
    import re
    from tools.eval_is_tree import build_arg_parser

    repo_root = Path(__file__).resolve().parents[1]
    rust_src = (repo_root / "slay_next" / "rust_engine" / "src" / "is_tree_search.rs").read_text(encoding="utf-8")
    m_impl = re.search(r"impl\s+Default\s+for\s+IsTreeConfig\s*\{.*?fn\s+default\s*\(\)\s*->\s*Self\s*\{(?P<body>.*?)\n\s*\}", rust_src, re.S)
    assert m_impl is not None, "Could not locate impl Default for IsTreeConfig in is_tree_search.rs"
    body = m_impl.group("body")

    def _rust_val(field: str, pattern: str) -> str:
        m = re.search(rf"\b{field}\s*:\s*({pattern})", body)
        assert m is not None, f"Missing {field} in IsTreeConfig::default()"
        return m.group(1)

    rust_defaults = {
        "max_root_actions": int(_rust_val("max_root_actions", r"\d+")),
        "kl_beta": float(_rust_val("kl_beta", r"[0-9.]+")),
        "uncertainty_gate": float(_rust_val("uncertainty_gate", r"[0-9.]+")),
        "auto_end_turn": _rust_val("auto_end_turn", r"true|false") == "true",
    }
    assert rust_defaults == {
        "max_root_actions": 4,
        "kl_beta": 0.02,
        "uncertainty_gate": 0.98,
        "auto_end_turn": True,
    }

    parser = build_arg_parser()
    cli_defaults = parser.parse_args(["--ckpt", "dummy.pt"])
    assert cli_defaults.max_root_actions == rust_defaults["max_root_actions"]
    assert cli_defaults.kl_beta == pytest.approx(rust_defaults["kl_beta"])
    assert cli_defaults.uncertainty_gate == pytest.approx(rust_defaults["uncertainty_gate"])
    assert cli_defaults.auto_end_turn is rust_defaults["auto_end_turn"]
    assert parser.parse_args(["--ckpt", "dummy.pt", "--no-auto-end-turn"]).auto_end_turn is False
    assert parser.parse_args(["--ckpt", "dummy.pt", "--auto-end-turn"]).auto_end_turn is True

    sig = inspect.signature(_run_arm).parameters
    assert sig["max_root_actions"].default == rust_defaults["max_root_actions"]
    assert sig["kl_beta"].default == pytest.approx(rust_defaults["kl_beta"])
    assert sig["uncertainty_gate"].default == pytest.approx(rust_defaults["uncertainty_gate"])
    assert sig["auto_end_turn"].default is rust_defaults["auto_end_turn"]

    bench_src = (repo_root / "tools" / "eval_component_benches.py").read_text(encoding="utf-8")
    tree = ast.parse(bench_src)
    spawn_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "spawn_from_vec"
    ]
    assert spawn_calls, "Expected spawn_from_vec call in tools/eval_component_benches.py"
    for call in spawn_calls:
        kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords if k.arg is not None}
        assert kw["max_root_actions"] == rust_defaults["max_root_actions"]
        assert kw["kl_beta"] == pytest.approx(rust_defaults["kl_beta"])
        assert kw["uncertainty_gate"] == pytest.approx(rust_defaults["uncertainty_gate"])
        assert kw["auto_end_turn"] is rust_defaults["auto_end_turn"]


def test_cross_epoch_resume_best_floor_reset() -> None:
    from slay_next.engine_version import SIM_VERSION, SUPERSEDED_EPOCHS

    assert SIM_VERSION == "epoch16-fidelity-flywheel"
    assert "epoch9-subselect-ascension" in SUPERSEDED_EPOCHS
    assert "epoch10-fidelity-mechanics" in SUPERSEDED_EPOCHS
    assert "epoch11-ascension-fidelity" in SUPERSEDED_EPOCHS
    assert "epoch12-arch-and-potions" in SUPERSEDED_EPOCHS
    assert "epoch12b-preview-fixes" in SUPERSEDED_EPOCHS
    assert "epoch13-powers-and-moves" in SUPERSEDED_EPOCHS
    assert "epoch14-ironclad-content-parity" in SUPERSEDED_EPOCHS
    assert "epoch15-shop-purge-parity" in SUPERSEDED_EPOCHS

    blob_top = {
        "sim_version": "epoch9-subselect-ascension",
        "best_pure_floor": 48.0,
        "best_search_floor": 45.0,
        "provenance": {"knobs": {"ascension": 5}},
    }
    assert resolve_resume_best_floors(blob_top, eval_asc=5, ascension_mix="") == (-1.0, -1.0, True)

    blob_prov = {
        "best_pure_floor": 48.0,
        "best_search_floor": 45.0,
        "provenance": {"sim_version": "epoch9-subselect-ascension", "knobs": {"ascension": 5}},
    }
    assert resolve_resume_best_floors(blob_prov, eval_asc=5, ascension_mix="") == (-1.0, -1.0, True)

    blob_same = {
        "sim_version": SIM_VERSION,
        "best_pure_floor": 48.0,
        "best_search_floor": 45.0,
        "provenance": {"sim_version": SIM_VERSION, "knobs": {"ascension": 5}},
    }
    assert resolve_resume_best_floors(blob_same, eval_asc=5, ascension_mix="") == (48.0, 45.0, False)

    ckpt_p = Path("checkpoints/epoch9_a5_v1/latest_unified.pt")
    if ckpt_p.exists():
        real_blob = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        assert resolve_resume_best_floors(real_blob, eval_asc=5, ascension_mix="") == (-1.0, -1.0, True)


def test_macro_features_shop_actions_10_to_13() -> None:
    from slay_next.training.macro_features import (
        GOLD_MAX,
        OFF_CARD,
        OFF_CARD_UPG,
        OFF_SITEM,
        OFF_SPRICE,
        POTION_INDICES,
        _relic_slot,
        build_choices,
        card_idx,
    )

    class _FakeShopEnv:
        def __init__(self, n_red: int = 5):
            self._n_red = n_red

        def phase_str(self) -> str:
            return "SHOP"

        def valid_actions(self) -> list[int]:
            return self.get_valid_shop_choices()

        def get_valid_shop_choices(self) -> list[int]:
            if self._n_red == 5:
                return [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 99]
            return [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 99]

        def get_current_shop_items(self):
            red = [
                ("Pommel Strike", 50),
                ("Shrug It Off", 55),
                ("Battle Trance+", 110),
                ("Offering", 150),
                ("Feel No Pain+", 95),
            ][: self._n_red]
            colorless = [("Finesse", 80), ("Panacea+", 140)]
            relics = [("Vajra", 160), ("Anchor", 170), ("Clockwork Souvenir", 260)]
            potions = [("FirePotion", 50), ("BlockPotion", 55), ("StrengthPotion", 75)]
            return red + colorless, relics, potions, 75, False

        def get_master_deck(self):
            return ["Strike_R", "Defend_R", "Bash"]

    kind, descs, exec_actions = build_choices(_FakeShopEnv(n_red=5))
    assert kind == "shop"
    by_act = dict(zip(exec_actions, descs))
    assert set(by_act.keys()) == {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 99}

    # Red cards: 0..2 -> red[0..2], 10..11 -> red[3..4]
    for a, cname, price, upg in (
        (0, "Pommel Strike", 50, 0.0),
        (10, "Offering", 150, 0.0),
        (11, "Feel No Pain+", 95, 1.0),
        (3, "Finesse", 80, 0.0),
        (4, "Panacea+", 140, 1.0),
    ):
        d = by_act[a]
        assert d[OFF_SITEM + 0] == 1.0
        assert d[OFF_CARD + card_idx(cname)] == 1.0
        assert d[OFF_CARD_UPG] == upg
        assert np.isclose(d[OFF_SPRICE], price / GOLD_MAX)

    # Relics: 5..6 -> relics[0..1], 12 -> relics[2]
    for a, rname, price in ((5, "Vajra", 160), (6, "Anchor", 170), (12, "Clockwork Souvenir", 260)):
        d = by_act[a]
        assert d[OFF_SITEM + 1] == 1.0
        slot = _relic_slot(rname)
        assert slot is not None and d[OFF_CARD + slot] == 1.0
        assert np.isclose(d[OFF_SPRICE], price / GOLD_MAX)

    # Potions: 8..9 -> potions[0..1], 13 -> potions[2]
    for a, pname, price in ((8, "firepotion", 50), (9, "blockpotion", 55), (13, "strengthpotion", 75)):
        d = by_act[a]
        assert d[OFF_SITEM + 2] == 1.0
        assert d[OFF_CARD + POTION_INDICES[pname]] == 1.0
        assert np.isclose(d[OFF_SPRICE], price / GOLD_MAX)

    # Legacy 3+2 shop layout preserves colorless at indices 3..4
    _, leg_descs, leg_acts = build_choices(_FakeShopEnv(n_red=3))
    leg_by_act = dict(zip(leg_acts, leg_descs))
    assert leg_by_act[3][OFF_CARD + card_idx("Finesse")] == 1.0
    assert leg_by_act[4][OFF_CARD + card_idx("Panacea+")] == 1.0


def test_scaffold_keys_mix_parsing_and_sampling() -> None:
    import sts_rust_engine as sts
    from slay_next.training.train_unified import _parse_scaffold_keys_mix, _sample_scaffold_keys

    assert _parse_scaffold_keys_mix("") == []
    mix = _parse_scaffold_keys_mix("3:0.15,6:0.45,7:0.25,0:0.15")
    assert len(mix) == 4
    assert np.isclose(sum(p for _, p in mix), 1.0)

    with pytest.raises(ValueError):
        _parse_scaffold_keys_mix("8:0.5")

    rng = np.random.default_rng(123)
    counts = {0: 0, 3: 0, 6: 0, 7: 0}
    for _ in range(2000):
        counts[_sample_scaffold_keys(0, mix, rng)] += 1
    assert abs(counts[3] / 2000.0 - 0.15) < 0.04
    assert abs(counts[6] / 2000.0 - 0.45) < 0.04
    assert abs(counts[7] / 2000.0 - 0.25) < 0.04
    assert abs(counts[0] / 2000.0 - 0.15) < 0.04
    assert _sample_scaffold_keys(2, [], rng) == 2

    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")
    actor_net = UnifiedNet(cfg)
    collector = AsyncRolloutCollector(
        sts_mod=sts,
        actor_net=actor_net,
        device=torch.device("cpu"),
        use_bf16=False,
        k_envs=2,
        target_decisions=8,
        target_games=2,
        count_full_only=True,
        start_games_done=0,
        start_full_runs_done=0,
        start_total_decisions=0,
        start_next_seed=500,
        seed=19,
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
        reward_cfg=UnifiedRewardConfig(reward_mode="act4_decoupled", key_shaping_bonus=0.2),
        max_wall_sec=30.0,
        t_start=0.0,
        slot_buffer_cls=_SlotBuffer,
        decision_names=DECISION_NAMES,
        scaffold_keys_mix=mix,
    )
    collector._t_start = __import__("time").time()
    collector.start()
    try:
        pkt = collector.get_packet()
        assert pkt is not None and len(pkt.episodes) >= 1
        assert len(pkt.new_run_key_r) == len(pkt.new_run_floors)
        assert len(pkt.new_run_key_e) == len(pkt.new_run_floors)
        assert len(pkt.new_run_key_s) == len(pkt.new_run_floors)
    finally:
        collector.close()


def test_key_shaping_bonus_opt_in_and_cli() -> None:
    assert UnifiedRewardConfig().key_shaping_bonus == 0.0

    r_default = UnifiedRewardConfig(reward_mode="act4_decoupled")
    r_leg = UnifiedRewardConfig(reward_mode="legacy", key_shaping_bonus=0.25)
    r_on = UnifiedRewardConfig(reward_mode="act4_decoupled", key_shaping_bonus=0.25)

    base = compute_full_run_step_reward(
        r_default,
        prev_act=1,
        prev_floor=5,
        new_act=1,
        new_floor=6,
        is_win=False,
        prev_keys=(False, False, False),
        new_keys=(True, False, False),
    )
    leg = compute_full_run_step_reward(
        r_leg,
        prev_act=1,
        prev_floor=5,
        new_act=1,
        new_floor=6,
        is_win=False,
        prev_keys=(False, False, False),
        new_keys=(True, False, False),
    )
    assert np.isclose(base, 0.005)
    assert np.isclose(leg, 0.005)

    # New key gained in act4_decoupled -> +0.25
    gained1 = compute_full_run_step_reward(
        r_on,
        prev_act=1,
        prev_floor=5,
        new_act=1,
        new_floor=6,
        is_win=False,
        prev_keys=(True, True, False),
        new_keys=(True, True, True),
    )
    assert np.isclose(gained1, 0.005 + 0.25)

    # Pre-existing scaffold keys -> +0.0
    same_keys = compute_full_run_step_reward(
        r_on,
        prev_act=1,
        prev_floor=5,
        new_act=1,
        new_floor=6,
        is_win=False,
        prev_keys=(True, True, False),
        new_keys=(True, True, False),
    )
    assert np.isclose(same_keys, 0.005)

    proc = subprocess.run(
        [sys.executable, "slay_next/training/train_unified.py", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--scaffold-keys-mix" in proc.stdout
    assert "--key-shaping-bonus" in proc.stdout


def test_macro_vine_smoke_epoch10() -> None:
    import sts_rust_engine as sts
    from slay_next.engine_version import SIM_VERSION
    from slay_next.training.macro_vine import run_macro_vine_batch
    from slay_next.training.unified_ppo import decode_wire_contiguous

    assert SIM_VERSION == "epoch16-fidelity-flywheel"
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")
    net = UnifiedNet(cfg).eval()
    reward_cfg = UnifiedRewardConfig(reward_mode="act4_decoupled")
    vec = sts.RustVecUnifiedEnv(k_envs=4, base_seed=202801, scaffold_keys=6, ascension_level=5)
    vine_batch = sts.RustMacroVineBatch(
        floor_bonus=float(reward_cfg.floor_bonus),
        act_clear_bonus=float(reward_cfg.act_clear_bonus),
        win_reward=float(reward_cfg.win_reward),
    )

    macro_slots: list[int] = []
    arr: dict[str, np.ndarray] = {}
    for _ in range(40):
        wb, _, dec_types, modes, *_ = vec.encode_batch(None)
        arr = decode_wire_contiguous(wb, 4, privs=None, copy=True)
        cand_counts = (arr["cand_mask"] >= 0.5).sum(axis=1)
        macro_slots = [
            i for i in range(4) if int(modes[i]) == 1 and int(dec_types[i]) in (1, 2, 3, 5, 7) and int(cand_counts[i]) > 1
        ]
        if macro_slots:
            break
        acts = [int(np.flatnonzero(arr["cand_mask"][i] >= 0.5)[0]) for i in range(4)]
        vec.step_batch(acts)

    assert len(macro_slots) >= 1
    t_in = {k: torch.from_numpy(v) for k, v in arr.items() if k != "priv_feats"}
    with torch.inference_mode():
        logits_np = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)["logits"].numpy()

    cands_g = vine_batch.spawn_from_vec(vec, macro_slots, [9001 + i for i in range(len(macro_slots))], 2, False)
    active_slots = [s for s, cg in zip(macro_slots, cands_g) if len(cg) >= 2]
    assert len(active_slots) >= 1
    root_logits = [logits_np[s].copy() for s, cg in zip(macro_slots, cands_g) if len(cg) >= 2]
    # Only include groups that actually spawned into vine_batch
    assert len(vine_batch) == len(root_logits)

    pis, valid = run_macro_vine_batch(
        vine_batch,
        net,
        torch.device("cpu"),
        root_logits,
        tau=0.5,
        use_bf16=False,
    )
    assert pis.shape == (len(root_logits), 76)
    assert len(valid) == len(root_logits)
    assert np.isfinite(pis).all()
    for row, ok in zip(pis, valid):
        if ok:
            assert np.isclose(float(row.sum()), 1.0, atol=1e-4)
