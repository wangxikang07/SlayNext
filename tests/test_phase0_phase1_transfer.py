"""Comprehensive tests for Phase 0 & Phase 1 transfer work (16,396B wire preserved)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from slay_next.engine_version import SIM_VERSION, assert_engine_matches
from slay_next.export.export_onnx import export_unified_onnx
from slay_next.models.unified_net import (
    FH_DIMS,
    FH_DIMS_HORIZON12,
    N_CANDS,
    PRIV_DIM,
    UnifiedConfig,
    UnifiedNet,
    load_unified_state_dict_compat,
)
from slay_next.training.macro_replay import UnifiedAuxReplayBuffer, run_ppg_auxiliary_phase
from slay_next.training.muon import HybridMuonAdam, _make_adam
from slay_next.training.train_unified import (
    _parse_batch_stage_schedule,
    _rotate_pool_ckpts,
    _scheduled_batch_mult,
)
from slay_next.training.unified_ppo import (
    UNIFIED_WIRE_BYTES,
    EMAModel,
    FightEndCenter,
    _WIRE_DTYPE,
    compute_dual_chain_gae,
    compute_fight_spans,
    decode_wire_contiguous,
    update_unified_ppo,
)
from scripts.check_onnx_contract import check_unified_onnx_contract
from tools.diag_vpriv_interface import analyze_vpriv_interface_gap


def _make_synthetic_wire(
    *,
    dec_type: int = 0,
    act: int = 1,
    monster_hps: tuple[int, ...] = (20,),
    monster_vids: tuple[int, ...] = (701,),
    ascension: int = 0,
) -> np.ndarray:
    buf = np.zeros((1,), dtype=_WIRE_DTYPE)
    buf["mode_decision"][0, 0] = 1
    buf["mode_decision"][0, 1] = int(dec_type)
    buf["tok_ints"][0, 0, 0] = 0
    buf["tok_feats"][0, 0, 25] = float(act) / 4.0
    buf["tok_feats"][0, 1, 16] = float(ascension) / 20.0
    for idx, (m_hp, m_vid) in enumerate(zip(monster_hps, monster_vids)):
        slot = 12 + idx
        if slot >= 17:
            break
        buf["tok_ints"][0, slot, 0] = 4  # KIND_MONSTER
        buf["tok_ints"][0, slot, 1] = int(m_vid)
        buf["tok_feats"][0, slot, 1] = math.log1p(max(0, int(m_hp))) / 7.0
    buf["cand_refs"][0, 0] = [0, 2, -1, 100]
    buf["cand_refs"][0, 75] = [5, -1, -1, 370]
    buf["cand_feats"][0, 0, 0] = 0.5
    buf["cand_feats"][0, 75, 1] = 0.3
    buf["cand_mask"][0, 0] = 1.0
    buf["cand_mask"][0, 75] = 1.0
    return buf.view(np.uint8).reshape(1, UNIFIED_WIRE_BYTES)[0].copy()


def _make_synthetic_episode(
    *,
    decs: list[int],
    battle_ids: list[int],
    acts: list[int],
    hps: list[float],
    max_hps: list[float],
    monster_seq: list[tuple[tuple[int, ...], tuple[int, ...]]],
    rewards: list[float],
    vals: list[float],
    is_win: bool = True,
    last_battle_won: bool = True,
) -> dict:
    t_len = len(decs)
    wires = np.stack(
        [
            _make_synthetic_wire(
                dec_type=decs[t],
                act=acts[t],
                monster_hps=monster_seq[t][0],
                monster_vids=monster_seq[t][1],
            )
            for t in range(t_len)
        ],
        axis=0,
    )
    return {
        "wires": wires,
        "privs": np.zeros((t_len, PRIV_DIM), dtype=np.float32),
        "actions": np.zeros((t_len,), dtype=np.int64),
        "log_probs": np.full((t_len,), -0.5, dtype=np.float32),
        "values": np.asarray(vals, dtype=np.float32),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "acts": np.asarray(acts, dtype=np.int64),
        "floors": np.arange(1, t_len + 1, dtype=np.float32),
        "hps": np.asarray(hps, dtype=np.float32),
        "max_hps": np.asarray(max_hps, dtype=np.float32),
        "battle_ids": np.asarray(battle_ids, dtype=np.int64),
        "mode": 1,
        "is_win": bool(is_win),
        "last_battle_won": bool(last_battle_won),
        "final_hp": float(hps[-1]),
        "final_max_hp": float(max_hps[-1]),
        "final_floor": 51.0,
    }


def _tiny_cfg(*, fh_mode: str = "legacy", use_combat_res_head: bool = False) -> UnifiedConfig:
    return UnifiedConfig(
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_ff=64,
        use_sdpa=False,
        fh_mode=fh_mode,
        fh_horizon=12,
        use_combat_res_head=use_combat_res_head,
    )


def _tiny_batch(n: int = 16, *, acts: list[int] | None = None, fh_dims: int = 5) -> dict[str, np.ndarray]:
    wires = np.stack(
        [
            _make_synthetic_wire(
                dec_type=(0 if i % 4 != 3 else 1),
                act=(acts[i] if acts is not None else (1 if i < n // 2 else 2)),
                monster_hps=(20,),
                monster_vids=(701,),
            )
            for i in range(n)
        ],
        axis=0,
    )
    dec = decode_wire_contiguous(wires, n, privs=np.zeros((n, PRIV_DIM), dtype=np.float32), copy=True)
    dec["actions"] = np.zeros((n,), dtype=np.int64)
    dec["acts"] = np.asarray(acts if acts is not None else [1 if i < n // 2 else 2 for i in range(n)], dtype=np.int64)
    dec["old_log_probs"] = np.full((n,), -0.6, dtype=np.float32)
    dec["advantages"] = np.linspace(-0.5, 0.5, n, dtype=np.float32)
    dec["returns"] = np.linspace(0.2, 1.0, n, dtype=np.float32)
    dec["pub_returns"] = np.linspace(0.2, 1.0, n, dtype=np.float32)
    dec["aux_targets"] = np.zeros((n, 2), dtype=np.float32)
    dec["fh_targets"] = np.linspace(-0.3, 0.7, n * fh_dims, dtype=np.float32).reshape(n, fh_dims)
    dec["fh_masks"] = np.ones((n, fh_dims), dtype=np.float32)
    dec["asc_tiers"] = np.zeros((n,), dtype=np.int32)
    dec["distill_mask"] = np.ones((n,), dtype=np.float32)
    return dec


def test_p0_1_fight_spans_a20_double_boss_and_rust_battle_ids() -> None:
    # A20 Act-3 double Boss transition stays in combat decision types without intervening macro frame
    decs = [0, 0, 0, 0, 1]
    bids = [0, 0, 1, 1, 2]
    assert compute_fight_spans(decs, None) == [(0, 4)]
    assert compute_fight_spans(decs, bids) == [(0, 2), (2, 4)]

    ep = _make_synthetic_episode(
        decs=decs,
        battle_ids=bids,
        acts=[3, 3, 3, 3, 3],
        hps=[70.0, 68.0, 68.0, 62.0, 62.0],
        max_hps=[80.0] * 5,
        monster_seq=[((50,), (750,)), ((25,), (750,)), ((80,), (751,)), ((30,), (751,)), ((), ())],
        rewards=[0.0, 0.1, 0.0, 0.1, 0.0],
        vals=[0.5, 0.6, 0.7, 0.8, 1.2],
    )
    fc = FightEndCenter()
    out_with_bids = compute_dual_chain_gae([ep], fight_center=fc, fh_mode="horizon12")
    assert out_with_bids["fh_targets"].shape == (5, 5)
    assert out_with_bids["fh_masks"].shape == (5, 5)
    # Fight 1 (steps 0..1) terminates on battle_id 0->1 instead of merging into Fight 2
    assert np.all(out_with_bids["fh_masks"][:4, 0] == 1.0)
    assert float(out_with_bids["fh_targets"][0, 3]) == pytest.approx(1.0)  # Fight 1 ends in win before H=12

    assert_engine_matches()
    import sts_rust_engine as sts

    assert sts.SIM_VERSION == SIM_VERSION == "epoch16-fidelity-flywheel"
    vec = sts.RustVecUnifiedEnv(k_envs=2, base_seed=12345, scaffold_keys=0, ascension_level=0)
    bids_init = vec.slot_battle_ids()
    assert isinstance(bids_init, list) and len(bids_init) == 2 and all(isinstance(x, int) for x in bids_init)


def test_p0_1_diag_vpriv_interface_room_types_and_gate() -> None:
    ep = _make_synthetic_episode(
        decs=[0, 0, 5, 1, 0, 5, 7, 1],
        battle_ids=[0, 0, 1, 1, 1, 2, 2, 2],
        acts=[1, 1, 1, 1, 1, 1, 1, 2],
        hps=[70.0, 65.0, 65.0, 65.0, 65.0, 50.0, 50.0, 80.0],
        max_hps=[80.0] * 8,
        monster_seq=[
            ((30,), (701,)),
            ((10,), (701,)),
            ((), ()),
            ((), ()),
            ((90,), (750,)),
            ((), ()),
            ((), ()),
            ((), ()),
        ],
        rewards=[0.0, 0.25, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        vals=[0.8, 0.85, 0.70, 0.76, 1.4, 1.5, 1.6, 1.8],
    )
    ep["decs"] = np.asarray([0, 0, 5, 1, 0, 5, 7, 1], dtype=np.int64)
    ep["v_priv"] = np.asarray([0.8, 0.85, 0.70, 0.76, 1.4, 1.5, 1.6, 1.8], dtype=np.float32)
    ep["v_pub"] = ep["v_priv"].copy()
    ep["v_tactical"] = np.full((8,), 0.5, dtype=np.float32)
    ep["v_res"] = np.zeros((8,), dtype=np.float32)
    ep["final_act"] = 2
    ep["room_types"] = ["Monster", "Monster", "Monster", "Monster", "Boss", "Boss", "Boss", "Map"]

    rep = analyze_vpriv_interface_gap([ep], FightEndCenter(), None)
    fe = rep["fight_exit_interface"]
    assert fe["n_exits"] == 2
    assert fe["jump_vp_card_reward_minus_last_combat"]["n"] == 2
    # Monster: 0.70 - 0.85 = -0.15; Boss: 1.50 - 1.40 = +0.10 => mean = -0.025
    assert fe["jump_vp_card_reward_minus_last_combat"]["mean"] == pytest.approx(-0.025, abs=1e-5)
    assert fe["phase2a_at_map_gate_triggered"] is False
    # Map check stops before BossRelic(7), so only Monster span produces CardReward->Map delta (0.76 - 0.70 = 0.06)
    assert fe["jump_vp_map_minus_last_combat"]["n"] == 1
    assert fe["jump_vp_map_minus_last_combat"]["mean"] == pytest.approx(0.76 - 0.85, abs=1e-5)
    assert fe["card_reward_to_map_delta"]["mean"] == pytest.approx(0.06, abs=1e-5)
    assert "A1_Monster" in rep["per_act_room_type"]
    assert "A1_Boss" in rep["per_act_room_type"]
    assert rep["per_act_room_type"]["A1_Monster"]["card_reward_minus_last_combat"]["mean"] == pytest.approx(-0.15, abs=1e-5)


def test_p0_3_pool_min_gap_spacing(tmp_path: Path) -> None:
    pool_dir = tmp_path / "pool"
    pool_dir.mkdir(parents=True)
    for st in (5, 10, 15, 20, 25, 30):
        (pool_dir / f"step_{st}.pt").write_bytes(b"ok")
    _rotate_pool_ckpts(pool_dir, max_keep=3, min_gap=10)
    kept = sorted(p.name for p in pool_dir.glob("step_*.pt"))
    assert kept == ["step_15.pt", "step_25.pt", "step_30.pt"]


def test_task1a_kickstart_policy_only_act1_mult_and_zero_vpub_grad() -> None:
    torch.manual_seed(7)
    cfg_student = _tiny_cfg(fh_mode="horizon12")
    cfg_teacher = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, use_sdpa=False, fh_mode="legacy")
    student = UnifiedNet(cfg_student)
    teacher = UnifiedNet(cfg_teacher)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    batch = _tiny_batch(16, acts=[1] * 8 + [2] * 8, fh_dims=5)
    batch["advantages"][:] = 0.0  # isolate kickstart KL gradient in update_unified_ppo
    device = torch.device("cpu")

    vpub_before = {
        n: p.detach().clone()
        for n, p in student.named_parameters()
        if "pub_value_head" in n or "pub_value_mlp" in n or "pub_value_hl" in n or "value_mlp" in n or "value_hl" in n
    }
    opt = HybridMuonAdam(student, adam_lr=5e-3, muon_lr=5e-3, min_dim=64, device=device, exclude_adam_prefixes=("fh_pred.",))
    fh_opt = _make_adam(list(student.fh_pred.parameters()), device=device, lr=1e-4)

    def _kl_act(act_val: int) -> float:
        idx = batch["acts"] == act_val
        sub = {k: torch.from_numpy(batch[k][idx]) for k in ("tok_ints", "tok_feats", "pool_ids", "pool_feats", "pool_counts", "cand_refs", "cand_feats", "cand_mask", "mode", "decision_type")}
        with torch.no_grad():
            tp = torch.log_softmax(teacher(sub, hl_detach=True, use_priv=False, compute_aux=False, compute_values=False)["logits"].float(), dim=-1)
            sp = torch.log_softmax(student(sub, hl_detach=True, use_priv=False, compute_aux=False, compute_values=False)["logits"].float(), dim=-1)
            cm = sub["cand_mask"] >= 0.5
            tp_s = torch.where(cm, tp, torch.zeros_like(tp))
            sp_s = torch.where(cm, sp, torch.zeros_like(sp))
            return float((tp_s.exp() * (tp_s - sp_s)).sum(dim=-1).mean().item())

    kl1_before = _kl_act(1)
    assert kl1_before > 1e-4
    # Snapshot initial student weights to compare act1_mult=1.0 vs act1_mult=3.0 cleanly
    student_sd0 = {k: v.clone() for k, v in student.state_dict().items()}
    st0 = update_unified_ppo(
        student,
        opt,
        batch,
        device=device,
        minibatch=16,
        grad_accum=1,
        epochs=3,
        vf_coef=0.0,
        hl_coef=0.0,
        aux_coef=0.0,
        fh_coef=0.0,
        ent_coef_combat=0.0,
        ent_coef_macro=0.0,
        pub_distill_coef=0.0,
        ema_kl_coef=0.0,
        tree_distill_coef=0.0,
        factored_coef=0.0,
        vine_v_coef=0.0,
        combat_res_coef=0.0,
        use_bf16=False,
        fh_opt=fh_opt,
        fh_mode="horizon12",
        kickstart_net=teacher,
        kickstart_coef=1.0,
        kickstart_act1_mult=3.0,
    )
    kl1_after_m3 = _kl_act(1)
    assert st0["kickstart_kl"] > 0.0
    assert kl1_after_m3 < kl1_before
    # Pure kickstart must never touch V_pub / V_priv value heads
    for n, p0 in vpub_before.items():
        assert torch.equal(student.state_dict()[n], p0), f"Kickstart modified value param {n}"
    assert 0.0 < st0["disp_ratio"] <= 1.0 + 1e-6
    assert st0["step_disp"] > 0.0 and st0["sum_step_norms"] >= st0["step_disp"] - 1e-6

    # Check act1_mult=3.0 reduces Act-1 KL more than act1_mult=1.0 from identical initialization
    student_m1 = UnifiedNet(cfg_student)
    student_m1.load_state_dict(student_sd0, strict=True)
    opt_m1 = HybridMuonAdam(student_m1, adam_lr=5e-3, muon_lr=5e-3, min_dim=64, device=device, exclude_adam_prefixes=("fh_pred.",))
    fh_opt_m1 = _make_adam(list(student_m1.fh_pred.parameters()), device=device, lr=1e-4)
    update_unified_ppo(
        student_m1,
        opt_m1,
        batch,
        device=device,
        minibatch=16,
        grad_accum=1,
        epochs=3,
        vf_coef=0.0,
        hl_coef=0.0,
        aux_coef=0.0,
        fh_coef=0.0,
        ent_coef_combat=0.0,
        ent_coef_macro=0.0,
        pub_distill_coef=0.0,
        ema_kl_coef=0.0,
        tree_distill_coef=0.0,
        factored_coef=0.0,
        vine_v_coef=0.0,
        combat_res_coef=0.0,
        use_bf16=False,
        fh_opt=fh_opt_m1,
        fh_mode="horizon12",
        kickstart_net=teacher,
        kickstart_coef=1.0,
        kickstart_act1_mult=1.0,
    )
    sub1 = {k: torch.from_numpy(batch[k][batch["acts"] == 1]) for k in ("tok_ints", "tok_feats", "pool_ids", "pool_feats", "pool_counts", "cand_refs", "cand_feats", "cand_mask", "mode", "decision_type")}
    with torch.no_grad():
        tp = torch.log_softmax(teacher(sub1, hl_detach=True, use_priv=False, compute_aux=False, compute_values=False)["logits"].float(), dim=-1)
        sp = torch.log_softmax(student_m1(sub1, hl_detach=True, use_priv=False, compute_aux=False, compute_values=False)["logits"].float(), dim=-1)
        cm = sub1["cand_mask"] >= 0.5
        tp_s = torch.where(cm, tp, torch.zeros_like(tp))
        sp_s = torch.where(cm, sp, torch.zeros_like(sp))
        kl1_after_m1 = float((tp_s.exp() * (tp_s - sp_s)).sum(dim=-1).mean().item())
    assert kl1_after_m3 < kl1_after_m1


def test_task1b_batch_stage_schedule_helpers() -> None:
    sched = _parse_batch_stage_schedule("0.45:2, 0.75:4")
    assert sched == [(0.45, 2), (0.75, 4)]
    assert _scheduled_batch_mult(sched, 0.0) == 1
    assert _scheduled_batch_mult(sched, 0.449) == 1
    assert _scheduled_batch_mult(sched, 0.45) == 2
    assert _scheduled_batch_mult(sched, 0.749) == 2
    assert _scheduled_batch_mult(sched, 0.75) == 4
    assert _scheduled_batch_mult([], 0.8) == 1


def test_task1c_horizon12_labels_split_mask_running_std_ema_aux_and_onnx(tmp_path: Path) -> None:
    # 1) SlimeBoss split / summon mask check in horizon12 labels
    ep = _make_synthetic_episode(
        decs=[0, 0, 0, 0, 1],
        battle_ids=[0, 0, 0, 0, 1],
        acts=[1, 1, 1, 1, 1],
        hps=[70.0, 68.0, 66.0, 64.0, 64.0],
        max_hps=[80.0] * 5,
        monster_seq=[
            ((100,), (730,)),      # t=0: SlimeBoss HP 100
            ((60,), (730,)),       # t=1: SlimeBoss HP 60
            ((30, 30), (731, 732)),  # t=2: split! n_alive 1->2 & new monster IDs 731,732
            ((10, 15), (731, 732)),  # t=3: no further split
            ((), ()),
        ],
        rewards=[0.0, 0.0, 0.0, 0.25, 0.0],
        vals=[0.5, 0.5, 0.5, 0.5, 1.0],
        is_win=True,
        last_battle_won=True,
    )
    out = compute_dual_chain_gae([ep], combat_gamma=1.0, fight_center=FightEndCenter(), fh_mode="horizon12", fh_horizon=12)
    assert out["fh_targets"].shape == (5, 5)
    assert out["fh_masks"].shape == (5, 5)
    # t=0 and t=1 cross split at u=1->2 => d_enemy_hp mask (col 2) MUST be 0.0!
    assert float(out["fh_masks"][0, 2]) == 0.0
    assert float(out["fh_masks"][1, 2]) == 0.0
    # t=2 and t=3 do NOT cross a split => d_enemy_hp mask (col 2) MUST be 1.0!
    assert float(out["fh_masks"][2, 2]) == 1.0
    assert float(out["fh_masks"][3, 2]) == 1.0
    # Non-split cols (adv_12, d_self_hp, win_12, lose_12) remain active on combat frames
    assert np.all(out["fh_masks"][0:4, [0, 1, 3, 4]] == 1.0)
    # t=3 won next step: d_self_hp = (64 - 64)/80 = 0.0, d_enemy_hp = (0 - (10+15))/100 = -0.25, win=1, lose=0
    assert float(out["fh_targets"][3, 2]) == pytest.approx(-0.25, abs=1e-3)
    assert float(out["fh_targets"][3, 3]) == pytest.approx(1.0)
    assert float(out["fh_targets"][3, 4]) == pytest.approx(0.0)

    # 2) forward() does NOT mutate fh_running_std; update_unified_ppo DOES update it + steps fh_pred separately
    cfg_h12 = _tiny_cfg(fh_mode="horizon12", use_combat_res_head=True)
    assert cfg_h12.fh_dims == FH_DIMS_HORIZON12 == 5
    net = UnifiedNet(cfg_h12)
    net.train()
    batch = _tiny_batch(64, fh_dims=5)
    dec_t = {k: torch.from_numpy(v) for k, v in batch.items()}
    before_std = net.fh_running_std.clone()
    _ = net(dec_t, hl_detach=False, use_priv=True, compute_aux=True)
    assert torch.equal(net.fh_running_std, before_std)

    opt = HybridMuonAdam(net, adam_lr=1e-4, muon_lr=1e-4, min_dim=64, exclude_adam_prefixes=("fh_pred.",))
    fh_opt = _make_adam(list(net.fh_pred.parameters()), device=torch.device("cpu"), lr=1e-4)
    # Confirm fh_pred is NOT inside opt
    opt_pids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert not any(id(p) in opt_pids for p in net.fh_pred.parameters())
    fh_w0 = net.fh_pred[2].weight.detach().clone()
    update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=64,
        grad_accum=1,
        epochs=1,
        use_bf16=False,
        fh_opt=fh_opt,
        fh_max_grad_norm=0.5,
        fh_mode="horizon12",
    )
    assert not torch.equal(net.fh_running_std, before_std)
    assert not torch.equal(net.fh_pred[2].weight, fh_w0)

    # 3) Legacy -> horizon12 warmstart leaves EMA fh_res zero-drift and does not copy stale fh_pred weights
    cfg_leg = _tiny_cfg(fh_mode="legacy", use_combat_res_head=True)
    assert cfg_leg.fh_dims == FH_DIMS == 4
    leg_net = UnifiedNet(cfg_leg)
    with torch.no_grad():
        leg_net.fh_pred[0].weight.fill_(7.5)
        leg_net.fh_res[2].weight.fill_(3.25)
    leg_sd = leg_net.state_dict()
    warm_net = UnifiedNet(_tiny_cfg(fh_mode="horizon12", use_combat_res_head=True))
    notes = load_unified_state_dict_compat(warm_net, leg_sd)
    assert any(n.startswith("reinit_fh:") for n in notes)
    assert torch.all(warm_net.fh_res[2].weight == 0.0)
    assert float(warm_net.fh_pred[0].weight.abs().max()) < 1.0
    ema = EMAModel(warm_net, decay=0.99)
    ema.load_state_dict(leg_sd)
    ema_net = UnifiedNet(_tiny_cfg(fh_mode="horizon12", use_combat_res_head=True))
    ema.sync_to(ema_net)
    assert torch.all(ema_net.fh_res[2].weight == 0.0)
    assert float(ema_net.fh_pred[0].weight.abs().max()) < 1.0

    # 4) UnifiedAuxReplayBuffer + PPG auxiliary phase works cleanly with fh_dims=5
    replay = UnifiedAuxReplayBuffer(capacity=256, fh_dims=5)
    # Build an episode with macro steps (cand_cnt > 1)
    macro_ep = _make_synthetic_episode(
        decs=[1, 1, 0, 1],
        battle_ids=[0, 0, 0, 1],
        acts=[1, 1, 1, 1],
        hps=[70.0] * 4,
        max_hps=[80.0] * 4,
        monster_seq=[((), ()), ((), ()), ((20,), (701,)), ((), ())],
        rewards=[0.0, 0.0, 0.25, 0.0],
        vals=[0.5, 0.6, 0.7, 0.8],
    )
    macro_batch = compute_dual_chain_gae([macro_ep], fight_center=FightEndCenter(), fh_mode="horizon12", fh_dims=5)
    ingested = replay.ingest_episodes([macro_ep], macro_batch, cur_step=0)
    assert ingested >= 1
    ppg_in = replay.sample_batch(32, np.random.default_rng(1), int32_indices=False, cur_step=0)
    ppg_st = run_ppg_auxiliary_phase(
        net,
        opt,
        ppg_in,
        device=torch.device("cpu"),
        minibatch=16,
        grad_accum=1,
        aux_epochs=1,
        use_bf16=False,
    )
    assert ppg_st["ppg_v_loss"] >= 0.0

    # 5) Export horizon12 net to ONNX and verify strict 9-public / 0-priv contract
    onnx_path = tmp_path / "horizon12_public.onnx"
    export_unified_onnx(ema_net, onnx_path, opset=17)
    check_unified_onnx_contract(onnx_path)


def test_phase0_phase1_cli_train_and_resume_smoke(tmp_path: Path) -> None:
    teacher_dir = tmp_path / "teacher"
    student_dir = tmp_path / "student"
    teacher_cmd = [
        sys.executable,
        "slay_next/training/train_unified.py",
        "--ckpt-dir",
        str(teacher_dir),
        "--device",
        "cpu",
        "--compile",
        "off",
        "--cuda-graphs",
        "off",
        "--d-model",
        "32",
        "--n-heads",
        "2",
        "--n-layers",
        "1",
        "--d-ff",
        "64",
        "--k-envs",
        "2",
        "--games",
        "2",
        "--target-decisions",
        "16",
        "--minibatch",
        "16",
        "--epochs",
        "1",
        "--eval-seeds",
        "0",
        "--pool-every",
        "0",
        "--save-every",
        "1",
        "--combat-practice-frac",
        "0.0",
        "--fork-frac",
        "0.0",
        "--tree-distill-frac",
        "0.0",
    ]
    r_t = subprocess.run(teacher_cmd, capture_output=True, text=True, check=True)
    teacher_ckpt = teacher_dir / "latest_unified.pt"
    assert teacher_ckpt.exists(), r_t.stdout + "\n" + r_t.stderr

    # Run student with horizon12, heterogeneous kickstart teacher, batch-stage-schedule, pool-min-gap, and PPG
    student_cmd = [
        sys.executable,
        "slay_next/training/train_unified.py",
        "--ckpt-dir",
        str(student_dir),
        "--device",
        "cpu",
        "--compile",
        "off",
        "--cuda-graphs",
        "off",
        "--d-model",
        "32",
        "--n-heads",
        "2",
        "--n-layers",
        "1",
        "--d-ff",
        "64",
        "--k-envs",
        "2",
        "--games",
        "4",
        "--target-decisions",
        "16",
        "--minibatch",
        "16",
        "--epochs",
        "1",
        "--fh-mode",
        "horizon12",
        "--fh-horizon",
        "12",
        "--fh-lr",
        "1e-4",
        "--kickstart-teacher",
        str(teacher_ckpt),
        "--kickstart-coef",
        "0.2",
        "--kickstart-until-frac",
        "0.9",
        "--kickstart-act1-mult",
        "2.0",
        "--batch-stage-schedule",
        "0.0:2",
        "--ppg-every",
        "1",
        "--ppg-batch",
        "16",
        "--pool-every",
        "1",
        "--pool-min-gap",
        "1",
        "--eval-seeds",
        "0",
        "--save-every",
        "1",
        "--combat-practice-frac",
        "0.0",
        "--fork-frac",
        "0.0",
        "--tree-distill-frac",
        "0.0",
    ]
    r_s = subprocess.run(student_cmd, capture_output=True, text=True, check=True)
    student_ckpt = student_dir / "latest_unified.pt"
    assert student_ckpt.exists(), r_s.stdout + "\n" + r_s.stderr
    blob = torch.load(str(student_ckpt), map_location="cpu", weights_only=False)
    assert blob["model_config"]["fh_mode"] == "horizon12"
    assert blob["model_config"]["fh_dims"] == 5
    assert isinstance(blob.get("fh_optimizer"), dict)
    assert "fh_running_std" in blob["model_state_dict"]

    metrics_lines = [json.loads(line) for line in (student_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows = [m for m in metrics_lines if m.get("event") == "train"]
    assert train_rows
    assert train_rows[-1]["batch_mult"] == 2
    assert "disp_ratio" in train_rows[-1]
    assert "kickstart_kl" in train_rows[-1]

    # Resume from saved horizon12 checkpoint (verifying fh_optimizer restore & continuing cleanly)
    resume_cmd = [
        *student_cmd,
        "--resume",
        str(student_ckpt),
        "--games",
        "6",
    ]
    r_res = subprocess.run(resume_cmd, capture_output=True, text=True, check=True)
    blob_res = torch.load(str(student_ckpt), map_location="cpu", weights_only=False)
    assert blob_res["full_runs_done"] >= 6, r_res.stdout + "\n" + r_res.stderr
