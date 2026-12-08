"""Wave 3 unit & parity tests: Deep Macro Vine V_macro calibration + KL-anchored Shop & 3-Key Map planners."""
from __future__ import annotations

import numpy as np
import torch

from slay_next.models.unified_net import UnifiedConfig, UnifiedNet
from slay_next.training.macro_vine import run_macro_vine_batch
from slay_next.training.muon import HybridMuonAdam
from slay_next.training.unified_ppo import (
    UNIFIED_WIRE_BYTES,
    _WIRE_DTYPE,
    compute_dual_chain_gae,
    update_unified_ppo,
)
from tools.eval_is_tree import apply_map_key_bonus, select_shop_bundle_kl


class _DummyVineBatch:
    """Minimal mock of `RustMacroVineBatch` covering high-spread, low-spread, and NaN-logit groups."""

    def __len__(self) -> int:
        return 3

    def encode_active(self):
        return b"", [], []

    def encode_bootstrap(self):
        return b"", [], [], [], []

    def finish_summary(self):
        # Group 0: high spread [0.4, 1.2]; Group 1: low spread [0.80, 0.802]; Group 2: NaN root logit (M4)
        gids = [0, 0, 1, 1, 2, 2]
        cands = [0, 1, 0, 1, 0, 1]
        rews = [0.4, 1.2, 0.80, 0.802, 0.5, 1.0]
        terms = [True] * 6
        wons = [False, True, False, False, False, True]
        return gids, cands, rews, terms, wons

    def clear(self) -> None:
        pass


def test_wave3a_macro_vine_v_targets_nan_guard_and_hl_calibration() -> None:
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="calibrated", pub_value_mode="blend")
    net = UnifiedNet(cfg).eval()
    vb = _DummyVineBatch()

    l0 = np.full((76,), -1e9, dtype=np.float32)
    l0[0] = 0.0
    l0[1] = 0.0
    l1 = np.full((76,), -1e9, dtype=np.float32)
    l1[0] = 2.0
    l1[1] = 0.0
    l2 = np.full((76,), -1e9, dtype=np.float32)
    l2[0] = float("nan")
    l2[1] = 0.0

    v_tgt = np.zeros((3,), dtype=np.float32)
    v_val = np.zeros((3,), dtype=np.float32)
    pis, valid = run_macro_vine_batch(
        vb,
        net,
        "cpu",
        [l0, l1, l2],
        tau=0.5,
        min_spread=0.01,
        v_targets_out=v_tgt,
        v_valid_out=v_val,
    )
    assert valid == [True, False, False], "Group 0 high spread, Group 1 low spread, Group 2 NaN guarded (M4)"
    assert pis[0, 1] > pis[0, 0]
    assert v_val[0] == 1.0 and v_val[1] == 1.0 and v_val[2] == 0.0
    assert np.isclose(v_tgt[0], 0.80, atol=1e-4)
    assert np.isclose(v_tgt[1], 0.800238, atol=1e-3)

    # Verify update_unified_ppo wires vine_v_targets into BOTH scalar & HL-Gauss macro heads (Audit H3 + L2)
    w = np.zeros((4,), dtype=_WIRE_DTYPE)
    for i in range(4):
        w[i]["mode_decision"] = [1, 1]  # DEC_MAP macro frames
        w[i]["tok_ints"][0] = [1, 744, 0, 0]
        w[i]["tok_ints"][1] = [2, 0, 0, 0]
        w[i]["tok_ints"][29] = [7, 730, 0, 0]
        w[i]["tok_ints"][30] = [7, 731, 1, 0]
        w[i]["cand_refs"][0] = [0, 29, -1, 730]
        w[i]["cand_refs"][1] = [1, 30, -1, 731]
        w[i]["cand_mask"][0] = 1.0
        w[i]["cand_mask"][1] = 1.0
    ep = {
        "wires": np.frombuffer(w.tobytes(), dtype=np.uint8).reshape(4, UNIFIED_WIRE_BYTES),
        "privs": np.zeros((4, 48), dtype=np.float32),
        "actions": np.array([0, 1, 0, 1], dtype=np.int64),
        "log_probs": np.full(4, -0.693, dtype=np.float32),
        "values": np.zeros(4, dtype=np.float32),
        "rewards": np.array([0.005, 0.005, 0.005, 0.25], dtype=np.float32),
        "acts": np.ones(4, dtype=np.int32),
        "floors": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        "hps": np.full(4, 80.0, dtype=np.float32),
        "max_hps": np.full(4, 80.0, dtype=np.float32),
        "mode": 1,
        "is_win": False,
        "final_hp": 80.0,
        "final_max_hp": 80.0,
        "final_floor": 4.0,
        "vine_v_targets": [1.5, 0.0, 1.8, 0.0],
        "has_vine_v": [1.0, 0.0, 1.0, 0.0],
    }
    batch = compute_dual_chain_gae([ep], combat_pub_target="tactical")
    assert float(batch["has_vine_v"].sum()) == 2.0

    # Compare HL-Gauss macro head update with vf_coef=0, hl_coef=0, vine_v_coef=0.5 so ONLY vine_v_loss drives gradients!
    before_pub_hl = net.pub_value_hl_macro.proj[-1].weight.detach().clone()
    before_pub_s = net.pub_value_mlp_macro[-1].weight.detach().clone()
    opt = HybridMuonAdam(net, adam_lr=1e-2, muon_lr=1e-2, min_dim=64)
    stats = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=4,
        grad_accum=1,
        epochs=1,
        vf_coef=0.0,
        hl_coef=0.0,
        aux_coef=0.0,
        fh_coef=0.0,
        use_bf16=False,
        vine_v_coef=0.5,
    )
    assert stats["skip_nf"] == 0.0
    assert stats["vine_v_loss"] > 0.0, "vine_v_loss telemetry (L2) must be positive"
    assert not torch.allclose(net.pub_value_mlp_macro[-1].weight, before_pub_s), "scalar macro head must receive vine_v grad"
    assert not torch.allclose(net.pub_value_hl_macro.proj[-1].weight, before_pub_hl), "HL-Gauss macro head must receive vine_v grad (H3)"


def test_wave3b_shop_kl_planner_and_map_3key_dp_helpers() -> None:
    logits = np.full((76,), -1e9, dtype=np.float32)
    mask = np.zeros((76,), dtype=np.float32)
    logits[0] = -3.0  # weak card
    logits[1] = -0.5  # strong relic bundle
    logits[2] = 0.0   # LEAVE
    mask[:3] = 1.0

    assert select_shop_bundle_kl(logits, mask, [2, 0], np.array([1.00, 1.02], dtype=np.float32), leave_cand=2, kl_beta=0.15) == 2
    assert select_shop_bundle_kl(logits, mask, [2, 0, 1], np.array([1.00, 1.02, 1.30], dtype=np.float32), leave_cand=2, kl_beta=0.15) == 1
    # kl_beta=0.0 reduces to pure argmax V_post
    assert select_shop_bundle_kl(logits, mask, [2, 0], np.array([1.00, 1.02], dtype=np.float32), leave_cand=2, kl_beta=0.0) == 0

    # Map 3-Key DP (Audit M2):
    m_logits = np.full((76,), -1e9, dtype=np.float32)
    m_mask = np.zeros((76,), dtype=np.float32)
    m_logits[0] = 1.0
    m_logits[1] = 0.0
    m_mask[:2] = 1.0
    # 1) Act 3 missing Emerald Key -> branch 1 reaches Flame Elite
    reaches = [(False, 1, True), (True, 1, True)]
    assert apply_map_key_bonus(m_logits, m_mask, act=3, has_ruby=True, has_emerald=False, has_sapphire=True, reaches=reaches, map_key_bonus=0.0) == 0
    assert apply_map_key_bonus(m_logits, m_mask, act=3, has_ruby=True, has_emerald=False, has_sapphire=True, reaches=reaches, map_key_bonus=1.5) == 1
    assert apply_map_key_bonus(m_logits, m_mask, act=3, has_ruby=True, has_emerald=True, has_sapphire=True, reaches=reaches, map_key_bonus=1.5) == 0
    # 2) Act 1 & Act 4 ignore Emerald bonus
    assert apply_map_key_bonus(m_logits, m_mask, act=1, has_ruby=False, has_emerald=False, has_sapphire=False, reaches=reaches, map_key_bonus=2.0) == 0
    assert apply_map_key_bonus(m_logits, m_mask, act=4, has_ruby=True, has_emerald=False, has_sapphire=True, reaches=reaches, map_key_bonus=2.0) == 0
    # 3) Act 3 missing Ruby Key when BOTH branches reach pre-boss Rest (>=1), branch 1 reaches 2 Rests (Recall + Rest/Smith!)
    reaches_multi_rest = [(False, 1, True), (False, 2, True)]
    assert apply_map_key_bonus(m_logits, m_mask, act=3, has_ruby=False, has_emerald=True, has_sapphire=True, reaches=reaches_multi_rest, map_key_bonus=3.0) == 1
    assert apply_map_key_bonus(m_logits, m_mask, act=3, has_ruby=True, has_emerald=True, has_sapphire=True, reaches=reaches_multi_rest, map_key_bonus=3.0) == 0


def test_wave3_rust_bindings_and_eval_run_arm_end_to_end() -> None:
    """Exercise live Rust bindings (map_key_reach, shop bundles, to_boss vine) and `_run_arm` staging (Audit C1)."""
    import sts_rust_engine as sts
    from tools.eval_is_tree import _run_arm

    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="calibrated", pub_value_mode="blend")
    net = UnifiedNet(cfg).eval()
    device = torch.device("cpu")

    # 1) Map 3-key reachability binding on a fresh full-run slot (step past Neow / any DeckSelect blessing to Act 1 Map)
    vec = sts.RustVecUnifiedEnv.from_seeds([42001, 42002], scaffold_keys=0, ascension_level=0, interactive_unified=True)
    _, _, dec_types, _, _, _, _, _ = vec.encode_active_batch([0, 1], 1)
    for _ in range(8):
        todo = [s for s, dt in enumerate(dec_types) if int(dt) != 1]
        if not todo:
            break
        vec.step_active_batch(todo, [0] * len(todo))
        _, _, dec_types, _, _, _, _, _ = vec.encode_active_batch([0, 1], 1)
    assert int(dec_types[0]) == 1 and int(dec_types[1]) == 1, f"expected DEC_MAP after Neow, got {dec_types}"
    m_info = vec.map_key_reach_for_slots([0, 1])
    assert len(m_info) == 2
    act0, hr0, he0, hs0, reaches0 = m_info[0]
    assert act0 == 1 and not hr0 and not he0 and not hs0
    assert len(reaches0) >= 1
    for can_f, max_r, can_t in reaches0:
        assert isinstance(can_f, bool)
        assert isinstance(max_r, int) and max_r >= 0
        assert isinstance(can_t, bool)

    # 2) Guard: enumerate_shop_bundles_for_slots on non-shop slot returns 0 bundles (Audit M1)
    raw_b, cnts, cands = vec.enumerate_shop_bundles_for_slots([0], 6, 4)
    assert len(raw_b) == 0 and cnts == [0] and cands == []

    # 3) Deep Macro Vine Rust binding (`to_boss=True` + `act4_decoupled` Audit H2)
    vb = sts.RustMacroVineBatch(
        floor_bonus=0.005,
        act_clear_bonus=0.25,
        win_reward=1.0,
        max_steps=40,
        reward_mode="act4_decoupled",
        act3_clear_bonus=1.0,
        act4_elite_bonus=0.3,
        heart_win_bonus=1.5,
        key_shaping_bonus=0.25,
    )
    per_cands = vb.spawn_from_vec(vec, [0], [9991], horizon_floors=2, require_elite_or_boss=False, to_boss=True)
    if len(per_cands[0]) >= 2:
        l_root = np.zeros((76,), dtype=np.float32)
        v_tgt = np.zeros((1,), dtype=np.float32)
        v_val = np.zeros((1,), dtype=np.float32)
        pis, valids = run_macro_vine_batch(
            vb,
            net,
            device,
            [l_root],
            tau=0.5,
            min_spread=0.0,
            v_targets_out=v_tgt,
            v_valid_out=v_val,
        )
        assert pis.shape == (1, 76)
        assert v_val[0] == 1.0 and np.isfinite(v_tgt[0])

    # 4) End-to-end `_run_arm` with both Shop KL beam & Map 3-Key DP active (verifies Audit C1)
    res = _run_arm(
        sts,
        net,
        device,
        seeds=[42001, 42002],
        use_search=True,
        sims=2,
        max_batch=8,
        kl_beta=0.02,
        uncertainty_gate=0.98,
        ascension_level=0,
        interactive_unified=True,
        leaf_mode=1,
        auto_end_turn=True,
        enable_dag=True,
        scaffold_keys=0,
        max_root_actions=2,
        shop_beam_width=4,
        shop_kl_beta=0.15,
        map_key_bonus=1.5,
    )
    assert len(res["floors"]) == 2
    assert "shop_overrides" in res and "map_overrides" in res
    assert float(res["avg_floor"]) >= 1.0

