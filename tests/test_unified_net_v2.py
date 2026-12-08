"""Comprehensive test suite for Wave C UnifiedNetV2, Factory, Parity, ONNX, CUDA Graphs, Gradients, RL & 3-Stage Distillation."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sts_rust_engine as sts  # noqa: E402
from scripts.check_onnx_contract import UNIFIED_PUBLIC_INPUT_SPECS, check_unified_onnx_contract  # noqa: E402
from slay_next.engine_version import SIM_VERSION  # noqa: E402
from slay_next.export.export_onnx import UNIFIED_INPUT_NAMES, export_unified_onnx  # noqa: E402
from slay_next.models.factory import (  # noqa: E402
    build_unified_model,
    config_from_dict,
    load_unified_checkpoint,
)
from slay_next.models.unified_net import (  # noqa: E402
    CAND_FEAT_DIM,
    MV_CAP,
    MV_FEAT_DIM,
    N_CANDS,
    N_CORE,
    N_POOLS,
    POOL_CAP,
    POOL_FEAT_DIM,
    PRIV_DIM,
    PW_CAP,
    PW_FEAT_DIM,
    PolicyArgmaxGraphInference,
    StaticGraphInference,
    TOK_FEAT_DIM,
    UnifiedConfig,
    UnifiedNet,
)
from slay_next.models.v2 import UnifiedNetV2, UnifiedV2Config  # noqa: E402
from slay_next.training.macro_replay import UnifiedAuxReplayBuffer, run_ppg_auxiliary_phase  # noqa: E402
from slay_next.training.macro_vine import run_macro_vine_batch  # noqa: E402
from slay_next.training.muon import HybridMuonAdam  # noqa: E402
from slay_next.training.ppo_gae import FightEndCenter, UnifiedRewardConfig, compute_dual_chain_gae  # noqa: E402
from slay_next.training.train_unified import (  # noqa: E402
    build_arg_parser,
    load_and_apply_recipe,
    validate_train_args,
)
from slay_next.training.unified_ppo import decode_wire_contiguous, update_unified_ppo  # noqa: E402
from tools.distill_unified_v2 import (  # noqa: E402
    collect_teacher_distill_shards,
    compute_softened_teacher_probs,
    distill_v2_epoch,
    train_distill_v2,
)


def _make_v2_cfg(
    *,
    d_model: int = 64,
    n_layers: int = 2,
    n_heads: int = 2,
    d_ff: int = 128,
    use_sdpa: bool = False,
) -> UnifiedV2Config:
    kwargs = dict(
        arch_version="v2",
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        use_sdpa=use_sdpa,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_factored_combat_critic=True,
        use_factored_macro_critic=True,
        use_combat_res_head=False,
        use_asc_film=True,
        hl_macro_min=0.0,
        hl_macro_max=4.0,
        pub_hl_macro_min=0.0,
        pub_hl_macro_max=4.0,
        use_pw_mv=True,
    )
    fields = set(UnifiedV2Config.__dataclass_fields__.keys())
    return UnifiedV2Config(**{k: v for k, v in kwargs.items() if k in fields})


def _make_rich_batch(
    n: int,
    *,
    decision_types: list[int],
    modes: list[int] | None = None,
    n_core_active: int = 12,
    n_pool_items: int = 12,
    n_cands_active: int = 6,
    empty_pool_rows: tuple[int, ...] = (),
    seed: int = 17,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    ti = np.zeros((n, N_CORE, 4), dtype=np.int64)
    tf = np.zeros((n, N_CORE, TOK_FEAT_DIM), dtype=np.float32)
    n_core_eff = max(2, min(N_CORE, int(n_core_active)))
    for b in range(n):
        ti[b, 0] = [1, 744, 0, 0]
        ti[b, 1] = [2, 0, 0, 0]
        for s in range(2, n_core_eff):
            if s < 12:
                ti[b, s] = [3, int(rng.integers(1, 120)), s - 2, int(s % 2)]
            elif s < 17:
                ti[b, s] = [4, int(rng.integers(380, 430)), 0, 1]
            elif s < 22:
                ti[b, s] = [5, int(rng.integers(440, 470)), 0, 0]
            else:
                ti[b, s] = [7, int(rng.integers(1, 200)), s - 22, 0]
        tf[b, :n_core_eff] = rng.normal(0.0, 0.35, size=(n_core_eff, TOK_FEAT_DIM)).astype(np.float32)
        tf[b, 0, 0] = 0.75
        tf[b, 1, 16] = 0.5

    pids = np.zeros((n, N_POOLS, POOL_CAP), dtype=np.int64)
    pf = np.zeros((n, N_POOLS, POOL_CAP, POOL_FEAT_DIM), dtype=np.float32)
    pc = np.zeros((n, N_POOLS), dtype=np.float32)
    empty_set = set(empty_pool_rows)
    for b in range(n):
        if b in empty_set or n_pool_items <= 0:
            continue
        rem = int(n_pool_items)
        # Distribute pool items across draw (0), discard (1), master deck (3), relics (4)
        alloc = [0] * N_POOLS
        order = (3, 4, 0, 1, 2)
        idx_o = 0
        while rem > 0:
            p_i = order[idx_o % len(order)]
            if alloc[p_i] < POOL_CAP:
                alloc[p_i] += 1
                rem -= 1
            idx_o += 1
            if sum(alloc) >= N_POOLS * POOL_CAP:
                break
        for p_i, cnt_p in enumerate(alloc):
            if cnt_p > 0:
                lo_id, hi_id = (480, 600) if p_i == 4 else (1, 300)
                pids[b, p_i, :cnt_p] = rng.integers(lo_id, hi_id, size=cnt_p)
                pf[b, p_i, :cnt_p] = rng.uniform(0.05, 0.95, size=(cnt_p, POOL_FEAT_DIM)).astype(np.float32)
                pc[b, p_i] = float(cnt_p)

    cr = np.full((n, N_CANDS, 4), -1, dtype=np.int64)
    cf = np.zeros((n, N_CANDS, CAND_FEAT_DIM), dtype=np.float32)
    cm = np.zeros((n, N_CANDS), dtype=np.float32)
    c_eff = max(1, min(N_CANDS, int(n_cands_active)))
    for b in range(n):
        row_c = max(1, c_eff - (b % min(3, c_eff))) if c_eff > 1 else 1
        if b == 0:
            row_c = c_eff
        for c_i in range(row_c):
            cm[b, c_i] = 1.0
            ref_a = int(2 + (c_i % max(1, min(10, n_core_eff - 2))))
            ref_b = 12 if (n_core_eff > 12 and c_i % 2 == 0) else -1
            ent_id = int(rng.integers(1, 300))
            cr[b, c_i] = [c_i, ref_a, ref_b, ent_id]
            cf[b, c_i] = rng.normal(0.0, 0.3, size=(CAND_FEAT_DIM,)).astype(np.float32)
        if c_eff == N_CANDS:
            cm[b, :] = 1.0
            for c_i in range(N_CANDS):
                cr[b, c_i] = [c_i, 2, -1, int(1 + (c_i % 200))]

    md = np.asarray(modes if modes is not None else [1] * n, dtype=np.int64)
    dt = np.asarray(decision_types, dtype=np.int64)
    pw_i = np.zeros((n, PW_CAP, 2), dtype=np.int64)
    pw_i[:, 0] = [1, 768]
    pw_i[:, 1] = [12, 770]
    pw_f = np.zeros((n, PW_CAP, PW_FEAT_DIM), dtype=np.float32)
    pw_f[:, :2] = rng.uniform(0.1, 1.0, size=(n, 2, PW_FEAT_DIM)).astype(np.float32)
    mv_i = np.zeros((n, MV_CAP, 2), dtype=np.int64)
    mv_i[:, 0] = [12, 1]
    mv_i[:, 1] = [12, 2]
    mv_f = np.zeros((n, MV_CAP, MV_FEAT_DIM), dtype=np.float32)
    mv_f[:, :2] = rng.uniform(0.1, 1.0, size=(n, 2, MV_FEAT_DIM)).astype(np.float32)
    priv = rng.normal(0.0, 0.3, size=(n, PRIV_DIM)).astype(np.float32)

    dev = torch.device(device)
    return {
        "tok_ints": torch.from_numpy(ti).to(dev),
        "tok_feats": torch.from_numpy(tf).to(dev),
        "pool_ids": torch.from_numpy(pids).to(dev),
        "pool_feats": torch.from_numpy(pf).to(dev),
        "pool_counts": torch.from_numpy(pc).to(dev),
        "cand_refs": torch.from_numpy(cr).to(dev),
        "cand_feats": torch.from_numpy(cf).to(dev),
        "cand_mask": torch.from_numpy(cm).to(dev),
        "mode": torch.from_numpy(md).to(dev),
        "decision_type": torch.from_numpy(dt).to(dev),
        "pw_ints": torch.from_numpy(pw_i).to(dev),
        "pw_feats": torch.from_numpy(pw_f).to(dev),
        "mv_ints": torch.from_numpy(mv_i).to(dev),
        "mv_feats": torch.from_numpy(mv_f).to(dev),
        "priv_feats": torch.from_numpy(priv).to(dev),
    }


def _collect_real_env_batch(n: int = 16, seed: int = 4040, steps: int = 12) -> dict[str, torch.Tensor]:
    vec = sts.RustVecUnifiedEnv(k_envs=n, base_seed=seed, scaffold_keys=0, ascension_level=10)
    rng = np.random.default_rng(seed)
    frames_w: list[np.ndarray] = []
    frames_p: list[np.ndarray] = []
    for tick in range(steps):
        wb, priv_flat, *_ = vec.encode_batch(None)
        w2 = np.frombuffer(memoryview(wb), dtype=np.uint8).reshape(n, -1).copy()
        p2 = np.asarray(priv_flat, dtype=np.float32).reshape(n, PRIV_DIM).copy()
        arr = decode_wire_contiguous(wb, n, privs=p2, copy=True)
        if tick in (0, steps // 2, steps - 1):
            frames_w.append(w2)
            frames_p.append(p2)
        acts = [int(rng.choice(np.flatnonzero(arr["cand_mask"][i] >= 0.5))) for i in range(n)]
        vec.step_batch(acts)
    w_all = np.concatenate(frames_w, axis=0)
    p_all = np.concatenate(frames_p, axis=0)
    dec = decode_wire_contiguous(w_all, int(w_all.shape[0]), privs=p_all, copy=True)
    return {k: torch.from_numpy(v) for k, v in dec.items()}


def _wake_residual_gates(net: torch.nn.Module, std: float = 0.05) -> None:
    """Perturb zero-init residual output gates slightly so all pathways contribute in parity/ONNX checks."""
    with torch.no_grad():
        for name, p in net.named_parameters():
            if not p.requires_grad:
                continue
            lname = name.lower()
            if any(
                tag in lname
                for tag in (
                    "bind_pw_out",
                    "move_out",
                    "pma_out",
                    "cand_cross",
                    "cross_attn",
                    "cross_a",
                    "cross_b",
                    "asc_film_mlp.2",
                    "priv_proj.2",
                    "content_proj",
                    "bind_pool_out",
                    "combat_dv_hl.proj.2",
                    "value_hl_macro.proj.2",
                )
            ) and float(p.abs().max().item()) == 0.0:
                p.normal_(0.0, std)


def _dense_forward(net: torch.nn.Module, batch: dict[str, torch.Tensor], *, use_priv: bool) -> dict[str, torch.Tensor | None]:
    if hasattr(net, "forward_dense"):
        return net.forward_dense(batch, hl_detach=True, use_priv=use_priv, compute_aux=False)
    return net.forward_static_infer(batch, use_priv=use_priv, compute_values=True)


def test_v2_factory_arch_logit_cap_and_priv_isolation(tmp_path: Path) -> None:
    # 1. Factory builds both v1 and v2 cleanly
    cfg_v1 = config_from_dict({"arch_version": "v1", "d_model": 64, "n_layers": 2, "n_heads": 2, "d_ff": 128, "use_sdpa": False})
    assert isinstance(cfg_v1, UnifiedConfig)
    net_v1 = build_unified_model(cfg_v1).eval()
    assert isinstance(net_v1, UnifiedNet)

    cfg_v2 = _make_v2_cfg(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False)
    assert isinstance(cfg_v2, UnifiedV2Config)
    assert getattr(cfg_v2, "arch_version", None) == "v2"
    cfg_v2_from_dict = config_from_dict(cfg_v2.to_dict())
    assert isinstance(cfg_v2_from_dict, UnifiedV2Config)
    net_v2 = build_unified_model(cfg_v2).eval()
    assert isinstance(net_v2, UnifiedNetV2)

    # Checkpoint round-trip via load_unified_checkpoint for both v1 and v2
    ckpt_v1 = tmp_path / "model_v1.pt"
    ckpt_v2 = tmp_path / "model_v2.pt"
    torch.save(
        {
            "sim_version": SIM_VERSION,
            "model_config": cfg_v1.to_dict(),
            "model_state_dict": net_v1.state_dict(),
            "ema": net_v1.state_dict(),
        },
        str(ckpt_v1),
    )
    torch.save(
        {
            "sim_version": SIM_VERSION,
            "model_config": cfg_v2.to_dict(),
            "model_state_dict": net_v2.state_dict(),
            "ema": net_v2.state_dict(),
        },
        str(ckpt_v2),
    )
    re_v1, p_v1 = load_unified_checkpoint(ckpt_v1, device="cpu", prefer_ema=True)
    re_v2, p_v2 = load_unified_checkpoint(ckpt_v2, device="cpu", prefer_ema=True)
    assert isinstance(re_v1, UnifiedNet)
    assert isinstance(re_v2, UnifiedNetV2)
    assert p_v1["sim_version"] == SIM_VERSION and p_v2["sim_version"] == SIM_VERSION

    # 2. Architectural audit of UnifiedNetV2 components
    param_names = {n for n, _ in net_v2.named_parameters()}
    mod_names = {n for n, _ in net_v2.named_modules()}

    # Separate q/k/v/o projections (no fused MultiheadAttention in_proj_weight) and QK-RMSNorm
    assert not any("in_proj_weight" in n for n in param_names)
    for proj in ("q", "k", "v", "o"):
        assert any(
            re.search(rf"(^|\.)({proj}|{proj}_proj)\.weight$", n)
            for n in param_names
            if "blocks.0." in n
        ), f"Missing separate {proj} projection in V2 block"
    assert any(re.search(r"q_?norm", n, re.I) for n in mod_names), "Missing Q-RMSNorm in V2"
    assert any(re.search(r"k_?norm", n, re.I) for n in mod_names), "Missing K-RMSNorm in V2"

    # SwiGLU w_gate / w_up / w_down
    for sw_name in ("w_gate", "w_up", "w_down"):
        assert any(sw_name in n for n in param_names), f"Missing SwiGLU param {sw_name}"

    # BindPW, MoveMLP, 2-Query PMA, Cross-Attn A/B, CandCrossAttn
    assert net_v2.bind_pw_in is not None and net_v2.bind_pw_out is not None
    assert net_v2.move_in is not None and net_v2.move_out is not None
    pma_params = [(n, p) for n, p in net_v2.named_parameters() if "pma" in n.lower()]
    assert pma_params, "Missing 2-Query PMA parameters"
    assert net_v2.encoder.pma_queries.shape == (2 * cfg_v2.n_pools, cfg_v2.d_model)
    assert net_v2.encoder.pma_query_pool_idx.tolist() == [i for i in range(cfg_v2.n_pools) for _ in range(2)]
    assert any("cross" in n.lower() and "cand" not in n.lower() for n in mod_names), "Missing Cross-Attn A/B modules"
    assert any("cand" in n.lower() and "cross" in n.lower() for n in mod_names), "Missing CandCrossAttn module"

    # [0.0, 4.0] 51-bin Macro HL + factored_cv Combat heads
    assert net_v2.pub_value_hl_macro.num_bins == 51
    assert float(net_v2.pub_value_hl_macro.v_min) == pytest.approx(0.0)
    assert float(net_v2.pub_value_hl_macro.v_max) == pytest.approx(4.0)
    assert net_v2.value_hl_macro.num_bins == 51
    assert float(net_v2.value_hl_macro.v_min) == pytest.approx(0.0)
    assert float(net_v2.value_hl_macro.v_max) == pytest.approx(4.0)
    assert net_v2.pub_combat_win_head is not None and net_v2.priv_combat_win_head is not None
    assert net_v2.pub_combat_dv_hl is not None and net_v2.priv_combat_dv_hl is not None
    assert net_v2.pub_combat_dv_hl.num_bins == 31
    assert float(net_v2.pub_combat_dv_hl.v_min) == pytest.approx(-0.45)
    assert float(net_v2.pub_combat_dv_hl.v_max) == pytest.approx(0.45)

    # 3. 12*tanh(raw/12) cap BEFORE -1e9 masking & factored_cv value identity & strict priv isolation
    batch = _make_rich_batch(4, decision_types=[0, 1, 8, 5], seed=99)
    with torch.inference_mode():
        o_load = re_v2(batch, hl_detach=True, use_priv=True, compute_aux=True)
        o_orig = net_v2(batch, hl_detach=True, use_priv=True, compute_aux=True)
    assert torch.allclose(o_load["logits"], o_orig["logits"], atol=1e-6)
    assert torch.allclose(o_load["v_pub"], o_orig["v_pub"], atol=1e-6)

    exp_pub_c = torch.sigmoid(o_orig["pub_win_logit"]) * (1.0 + o_orig["pub_dv"])
    exp_priv_c = torch.sigmoid(o_orig["priv_win_logit"]) * (1.0 + o_orig["priv_dv"])
    assert torch.allclose(o_orig["v_pub"][[0, 2]], exp_pub_c[[0, 2]], atol=1e-5)
    assert torch.allclose(o_orig["v_priv"][[0, 2]], exp_priv_c[[0, 2]], atol=1e-5)

    # Strict privileged isolation on public outputs
    b_p1 = {k: v.clone() for k, v in batch.items()}
    b_p2 = {k: v.clone() for k, v in batch.items()}
    b_p1["priv_feats"] = torch.full_like(batch["priv_feats"], 99.0)
    b_p2["priv_feats"] = torch.full_like(batch["priv_feats"], -99.0)
    with torch.inference_mode():
        op1 = net_v2(b_p1, hl_detach=True, use_priv=True, compute_aux=False)
        op2 = net_v2(b_p2, hl_detach=True, use_priv=True, compute_aux=False)
    assert float((op1["logits"] - op2["logits"]).abs().max().item()) == 0.0
    assert float((op1["v_pub"] - op2["v_pub"]).abs().max().item()) == 0.0

    # Amplify candidate head output weights so raw logits exceed 12 -> verify 12*tanh(raw/12) cap + -1e9 mask
    cand_hit = 0
    with torch.no_grad():
        for name, p in net_v2.named_parameters():
            if ("cand_head_combat" in name or "cand_head_macro" in name) and name.endswith(".weight"):
                p.mul_(50.0)
                cand_hit += 1
            if ("cand_head_combat" in name or "cand_head_macro" in name) and name.endswith(".bias"):
                p.add_(25.0)
                cand_hit += 1
    assert cand_hit >= 4, f"Expected candidate head weights & biases, found {cand_hit}"
    with torch.inference_mode():
        o_cap = net_v2(batch, hl_detach=True, use_priv=False, compute_aux=False)
    valid = batch["cand_mask"] >= 0.5
    assert float(o_cap["logits"][valid].abs().max().item()) <= 12.0 + 1e-4
    assert float(o_cap["logits"][valid].max().item()) > 10.0, "Expected saturated candidate logits near cap=12.0"
    assert bool((o_cap["logits"][~valid] <= -1e8).all().item())


def test_v2_packed_vs_dense_parity_and_empty_pools() -> None:
    torch.manual_seed(2026)
    cfg = _make_v2_cfg(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False)
    net = build_unified_model(cfg).eval()
    _wake_residual_gates(net, std=0.05)

    # 1. All-empty pool batch + mixed empty/populated pool rows (NaN guard)
    empty_batch = _make_rich_batch(
        4, decision_types=[0, 1, 8, 5], n_core_active=8, n_pool_items=0, n_cands_active=6, seed=11
    )
    mixed_empty_batch = _make_rich_batch(
        6,
        decision_types=[0, 1, 3, 5, 8, 11],
        n_core_active=14,
        n_pool_items=24,
        n_cands_active=10,
        empty_pool_rows=(0, 3, 5),
        seed=12,
    )
    for label, b_in in (("all_empty_pools", empty_batch), ("mixed_empty_pools", mixed_empty_batch)):
        for use_priv in (False, True):
            with torch.inference_mode():
                o_pk = net(b_in, hl_detach=True, use_priv=use_priv, compute_aux=False)
                o_dn = _dense_forward(net, b_in, use_priv=use_priv)
            assert torch.isfinite(o_pk["logits"]).all(), f"{label} packed logits NaN/Inf"
            assert torch.isfinite(o_dn["logits"]).all(), f"{label} dense logits NaN/Inf"
            assert torch.isfinite(o_pk["v_pub"]).all(), f"{label} packed v_pub NaN/Inf"
            assert float((o_pk["logits"] - o_dn["logits"]).abs().max().item()) < 1e-5, label
            assert float((o_pk["v_pub"] - o_dn["v_pub"]).abs().max().item()) < 1e-5, label
            if use_priv:
                assert float((o_pk["v_priv"] - o_dn["v_priv"]).abs().max().item()) < 1e-5, label

    # 2. Variable-density buckets: M_ent in {32, 64, 96} x C_bucket in {16, 24, 32, 76}
    bucket_cases = (
        (16, 16, 16),  # M_ent = 32, C_bucket = 16
        (24, 40, 24),  # M_ent = 64, C_bucket = 24
        (32, 64, 32),  # M_ent = 96, C_bucket = 32
        (36, 60, 76),  # M_ent = 96, C_bucket = 76
    )
    for n_core_a, n_pool_a, c_bkt in bucket_cases:
        b_bkt = _make_rich_batch(
            6,
            decision_types=[0, 1, 5, 8, 3, 11],
            n_core_active=n_core_a,
            n_pool_items=n_pool_a,
            n_cands_active=c_bkt,
            empty_pool_rows=(5,),
            seed=100 + n_core_a + c_bkt,
        )
        with torch.inference_mode():
            o_pk = net(b_bkt, hl_detach=True, use_priv=True, compute_aux=False)
            o_dn = _dense_forward(net, b_bkt, use_priv=True)
        d_log = float((o_pk["logits"] - o_dn["logits"]).abs().max().item())
        d_vp = float((o_pk["v_pub"] - o_dn["v_pub"]).abs().max().item())
        d_vr = float((o_pk["v_priv"] - o_dn["v_priv"]).abs().max().item())
        assert d_log < 1e-5, f"M_ent={n_core_a + n_pool_a} C={c_bkt} logits diff {d_log}"
        assert d_vp < 1e-5, f"M_ent={n_core_a + n_pool_a} C={c_bkt} v_pub diff {d_vp}"
        assert d_vr < 1e-5, f"M_ent={n_core_a + n_pool_a} C={c_bkt} v_priv diff {d_vr}"

    # 3. Realistic RustVecUnifiedEnv combat + macro frames
    real_batch = _collect_real_env_batch(n=16, seed=4040, steps=12)
    with torch.inference_mode():
        o_pk_r = net(real_batch, hl_detach=True, use_priv=True, compute_aux=False)
        o_dn_r = _dense_forward(net, real_batch, use_priv=True)
    assert float((o_pk_r["logits"] - o_dn_r["logits"]).abs().max().item()) < 1e-5
    assert float((o_pk_r["v_pub"] - o_dn_r["v_pub"]).abs().max().item()) < 1e-5
    assert float((o_pk_r["v_priv"] - o_dn_r["v_priv"]).abs().max().item()) < 1e-5


def test_v2_onnx_contract_and_ort_cpu_parity(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(303)
    cfg = _make_v2_cfg(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False)
    net = build_unified_model(cfg).eval()
    _wake_residual_gates(net, std=0.05)

    onnx_path = tmp_path / "unified_v2.onnx"
    export_unified_onnx(net, str(onnx_path), opset=17)
    n_inputs = check_unified_onnx_contract(str(onnx_path))
    assert n_inputs == len(UNIFIED_PUBLIC_INPUT_SPECS) == 13

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = tuple(inp.name for inp in sess.get_inputs())
    assert in_names == UNIFIED_INPUT_NAMES
    assert all("priv" not in name.lower() for name in in_names)
    outs_meta = sess.get_outputs()
    assert len(outs_meta) == 2

    # Combine realistic RustVecUnifiedEnv frames with a rich empty-pool edge frame
    real_b = _collect_real_env_batch(n=6, seed=5151, steps=6)
    rich_b = _make_rich_batch(
        4, decision_types=[0, 1, 8, 5], modes=[1, 1, 0, 1], empty_pool_rows=(1,), seed=77
    )
    mixed = {k: torch.cat([real_b[k][:4], rich_b[k]], dim=0) for k in real_b}

    with torch.inference_mode():
        pt_out = net(mixed, hl_detach=True, use_priv=False, compute_aux=False)

    feed = {
        "tok_ints": mixed["tok_ints"].numpy().astype(np.int64),
        "tok_feats": mixed["tok_feats"].numpy().astype(np.float32),
        "pool_ids": mixed["pool_ids"].numpy().astype(np.int64),
        "pool_feats": mixed["pool_feats"].numpy().astype(np.float32),
        "pool_counts": mixed["pool_counts"].numpy().astype(np.float32),
        "cand_refs": mixed["cand_refs"].numpy().astype(np.int64),
        "cand_feats": mixed["cand_feats"].numpy().astype(np.float32),
        "cand_mask": mixed["cand_mask"].numpy().astype(np.float32),
        "mode_decision": torch.stack([mixed["mode"], mixed["decision_type"]], dim=-1).numpy().astype(np.int64),
        "pw_ints": mixed["pw_ints"].numpy().astype(np.int64),
        "pw_feats": mixed["pw_feats"].numpy().astype(np.float32),
        "mv_ints": mixed["mv_ints"].numpy().astype(np.int64),
        "mv_feats": mixed["mv_feats"].numpy().astype(np.float32),
    }
    ort_logits, ort_val = sess.run(None, feed)
    B = int(mixed["tok_ints"].shape[0])
    assert ort_logits.shape == (B, N_CANDS)
    assert ort_val.shape == (B, 1)
    assert np.max(np.abs(pt_out["logits"].numpy() - ort_logits)) < 1e-5
    assert np.max(np.abs(pt_out["v_pub"].numpy() - ort_val.reshape(-1))) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph bucket parity test")
def test_v2_cuda_graph_bucket_parity() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(404)
    cfg = _make_v2_cfg(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=True)
    net = build_unified_model(cfg).to(dev).eval()
    _wake_residual_gates(net, std=0.05)

    pool = torch.cuda.graph_pool_handle()
    cap_s = torch.cuda.Stream(device=dev)
    sgi = StaticGraphInference(net, dev, buckets=(4, 8, 16), graph_pool=pool, cap_stream=cap_s)
    pagi = PolicyArgmaxGraphInference(net, dev, buckets=(4, 8, 16), graph_pool=pool, cap_stream=cap_s)

    for b_sz in (3, 4, 7, 8, 13, 16):
        dts = [0 if i % 2 == 0 else (1 if i % 4 == 1 else 5) for i in range(b_sz)]
        batch = _make_rich_batch(b_sz, decision_types=dts, seed=200 + b_sz, device=dev)
        for use_priv in (False, True):
            with torch.inference_mode():
                ref = net(batch, hl_detach=True, use_priv=use_priv, compute_aux=False)
            got = sgi(batch, use_priv=use_priv, use_bf16=False)
            assert not sgi._disabled, f"StaticGraphInference fell back to eager at B={b_sz}"
            assert float((got["logits"] - ref["logits"]).abs().max().item()) < 1e-4
            assert float((got["v_pub"] - ref["v_pub"]).abs().max().item()) < 1e-4
            assert float((got["value"] - ref["value"]).abs().max().item()) < 1e-4
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ref_bf = net(batch, hl_detach=True, use_priv=use_priv, compute_aux=False)
            got_bf = sgi(batch, use_priv=use_priv, use_bf16=True)
            assert not sgi._disabled, f"StaticGraphInference BF16 fell back to eager at B={b_sz}"
            assert float((got_bf["logits"] - ref_bf["logits"]).abs().max().item()) < 2.5e-2
            assert float((got_bf["v_pub"] - ref_bf["v_pub"]).abs().max().item()) < 2.5e-2
        acts_list = pagi.run_argmax_list(batch, use_bf16=False)
        assert not pagi._disabled, f"PolicyArgmaxGraphInference fell back to eager at B={b_sz}"
        assert acts_list == ref["logits"].argmax(dim=-1).cpu().tolist()
        acts_bf = pagi.run_argmax_list(batch, use_bf16=True)
        assert not pagi._disabled, f"PolicyArgmaxGraphInference BF16 fell back to eager at B={b_sz}"
        assert len(acts_bf) == b_sz

    # In-place weight update reflects cleanly on graph replay
    b8 = _make_rich_batch(8, decision_types=[0, 1, 8, 5, 0, 3, 2, 7], seed=999, device=dev)
    before = sgi(b8, use_priv=False, use_bf16=False)["logits"].clone()
    src = build_unified_model(cfg).to(dev).eval()
    _wake_residual_gates(src, std=0.08)
    with torch.no_grad():
        torch._foreach_copy_(list(net.parameters()), list(src.parameters()))
        ref_after = net(b8, hl_detach=True, use_priv=False, compute_aux=False)["logits"]
    after = sgi(b8, use_priv=False, use_bf16=False)["logits"]
    assert float((after - before).abs().max().item()) > 1e-2
    assert float((after - ref_after).abs().max().item()) < 1e-4


def test_v2_full_gradient_flow() -> None:
    torch.manual_seed(505)
    cfg = _make_v2_cfg(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False)
    net = build_unified_model(cfg).train()
    opt = HybridMuonAdam(net, adam_lr=1e-2, muon_lr=1e-2, min_dim=64, device=torch.device("cpu"))

    batch = _make_rich_batch(
        8,
        decision_types=[0, 1, 0, 1, 0, 1, 8, 5],
        modes=[1] * 8,
        n_core_active=18,
        n_pool_items=24,
        n_cands_active=8,
        seed=555,
    )
    valid_m = batch["cand_mask"] >= 0.5
    is_combat = (batch["decision_type"] == 0) | (batch["decision_type"] == 8)
    win_tgt = torch.where(is_combat, torch.tensor(1.0), torch.tensor(0.0))
    dv_tgt = torch.full((8,), 0.15)
    macro_tgt = torch.full((8,), 2.25)
    aux_tgt = torch.full((8, 2), 0.75)
    fact_tgt = torch.tensor([[0.5, 1.0, 0.2]] * 8, dtype=torch.float32)

    # Step 1 wakes any zero-init residual gates; Step 2 checks gradients across every upstream & head parameter
    for step_i in range(2):
        opt.zero_grad(set_to_none=True)
        out = net(batch, hl_detach=False, use_priv=True, compute_aux=True)
        logits_v = torch.where(valid_m, out["logits"], torch.zeros_like(out["logits"]))
        loss = (
            (logits_v ** 2).mean()
            + ((out["v_pub_scalar"] - macro_tgt) ** 2 * (~is_combat).float()).mean()
            + ((out["v_priv_scalar"] - macro_tgt) ** 2 * (~is_combat).float()).mean()
            + net.pub_value_hl_macro.loss(out["pub_hl_logits"], macro_tgt, reduction="mean")
            + net.value_hl_macro.loss(out["priv_hl_logits"], macro_tgt, reduction="mean")
            + torch.nn.functional.binary_cross_entropy_with_logits(out["pub_win_logit"], win_tgt)
            + torch.nn.functional.binary_cross_entropy_with_logits(out["priv_win_logit"], win_tgt)
            + net.pub_combat_dv_hl.loss(out["pub_dv_hl_logits"], dv_tgt, reduction="mean")
            + net.priv_combat_dv_hl.loss(out["priv_dv_hl_logits"], dv_tgt, reduction="mean")
            + torch.nn.functional.smooth_l1_loss(out["aux"], aux_tgt)
        )
        if out.get("factored_macro") is not None:
            loss = loss + torch.nn.functional.smooth_l1_loss(out["factored_macro"], fact_tgt)
        loss.backward()
        if step_i == 0:
            opt.step()

    named_params = dict(net.named_parameters())

    def _assert_group_grads(label: str, matcher) -> None:
        matched = [(n, p) for n, p in named_params.items() if p.requires_grad and matcher(n)]
        assert matched, f"No parameters matched group '{label}'"
        for n, p in matched:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite or missing grad on {n}"
            assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad on {n} ({label})"

    _assert_group_grads("BindPW", lambda n: "bind_pw_" in n or "pw_feat_proj" in n)
    _assert_group_grads("MoveMLP", lambda n: "move_" in n or "mv_feat_proj" in n or "mv_type_emb" in n)
    _assert_group_grads("EntityEncoder", lambda n: any(k in n for k in ("feat_proj", "core_norm", "pool_feat_proj", "bind_pool", "pool_norm")))
    _assert_group_grads("2-Query PMA", lambda n: "pma" in n.lower())
    _assert_group_grads("Cross-Attn A/B", lambda n: "cross" in n.lower() and "cand" not in n.lower())
    _assert_group_grads("CandCrossAttn", lambda n: "cand" in n.lower() and "cross" in n.lower())
    _assert_group_grads("QK-RMSNorm", lambda n: re.search(r"(q_?norm|k_?norm)", n, re.I) is not None)
    _assert_group_grads("SwiGLU", lambda n: any(k in n for k in ("w_gate", "w_up", "w_down")))
    _assert_group_grads("pub_combat_win_head", lambda n: n.startswith("pub_combat_win_head."))
    _assert_group_grads("pub_combat_dv_hl", lambda n: n.startswith("pub_combat_dv_hl."))
    _assert_group_grads("pub_value_hl_macro", lambda n: n.startswith("pub_value_hl_macro."))
    _assert_group_grads("priv heads", lambda n: n.startswith(("priv_proj.", "priv_combat_win_head.", "priv_combat_dv_hl.", "value_hl_macro.", "value_mlp_macro.")))
    _assert_group_grads("value_aux", lambda n: n.startswith("value_aux."))


def test_v2_muon_ppo_ppg_and_macro_vine_smoke() -> None:
    torch.manual_seed(606)
    cfg = _make_v2_cfg(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False)
    net = build_unified_model(cfg)
    opt = HybridMuonAdam(net, adam_lr=1e-4, muon_lr=5e-4, min_dim=64, device=torch.device("cpu"))
    assert any(g.get("role") == "muon" for g in opt.param_groups)
    assert any(g.get("role") == "adam" for g in opt.param_groups)

    real_b = _collect_real_env_batch(n=8, seed=6060, steps=6)
    n = int(real_b["tok_ints"].shape[0])
    decs = real_b["decision_type"].numpy()
    is_c = (decs == 0) | (decs == 8)

    ppo_batch = {
        **{k: v.numpy() for k, v in real_b.items()},
        "actions": np.array(
            [int(np.flatnonzero(real_b["cand_mask"][i].numpy() >= 0.5)[0]) for i in range(n)],
            dtype=np.int64,
        ),
        "old_log_probs": np.full((n,), -1.0, dtype=np.float32),
        "advantages": np.linspace(-0.5, 0.5, n, dtype=np.float32),
        "returns": np.where(is_c, 1.05, 2.3).astype(np.float32),
        "pub_returns": np.where(is_c, 1.05, 2.3).astype(np.float32),
        "aux_targets": np.full((n, 2), 0.7, dtype=np.float32),
        "fh_targets": np.zeros((n, 4), dtype=np.float32),
        "win_targets": np.where(is_c, 1.0, 0.0).astype(np.float32),
        "dv_targets": np.where(is_c, 0.05, 0.0).astype(np.float32),
        "dv_valid": np.where(is_c, 1.0, 0.0).astype(np.float32),
        "factored_targets": np.full((n, 3), 0.5, dtype=np.float32),
        "has_factored": np.where(is_c, 0.0, 1.0).astype(np.float32),
    }
    ppo_stats = update_unified_ppo(
        net,
        opt,
        ppo_batch,
        device=torch.device("cpu"),
        minibatch=8,
        grad_accum=1,
        epochs=1,
        use_bf16=False,
        combat_pub_target="factored_cv",
    )
    assert ppo_stats["skip_nf"] == 0.0
    assert np.isfinite(ppo_stats["policy_loss"]) and np.isfinite(ppo_stats["value_loss"]) and np.isfinite(ppo_stats["hl_loss"])

    # PPG auxiliary phase smoke
    macro_b = _make_rich_batch(6, decision_types=[1, 2, 3, 5, 7, 11], seed=607)
    ppg_batch = {
        **{k: v.numpy() for k, v in macro_b.items()},
        "actions": np.zeros((6,), dtype=np.int64),
        "returns": np.array([1.2, 2.0, 2.8, 3.3, 1.7, 2.5], dtype=np.float32),
        "aux_targets": np.zeros((6, 2), dtype=np.float32),
        "fh_targets": np.zeros((6, 4), dtype=np.float32),
        "factored_targets": np.full((6, 3), 0.4, dtype=np.float32),
        "has_factored": np.ones((6,), dtype=np.float32),
        "tree_pis": np.full((6, N_CANDS), 1.0 / N_CANDS, dtype=np.float32),
        "has_tree_pi": np.zeros((6,), dtype=np.float32),
    }
    ppg_stats = run_ppg_auxiliary_phase(
        net,
        opt,
        ppg_batch,
        device=torch.device("cpu"),
        minibatch=6,
        grad_accum=1,
        aux_epochs=1,
        use_bf16=False,
    )
    assert ppg_stats["skip_nf"] == 0.0
    assert np.isfinite(ppg_stats["ppg_v_loss"]) and np.isfinite(ppg_stats["ppg_bc_kl"])

    # Real RustMacroVineBatch smoke on V2
    vec = sts.RustVecUnifiedEnv(k_envs=4, base_seed=6080, scaffold_keys=0, ascension_level=10)
    vine_batch = sts.RustMacroVineBatch(floor_bonus=0.005, act_clear_bonus=0.25, win_reward=1.0, reward_mode="act4_decoupled")
    found_slot = -1
    for _ in range(30):
        wb, _, dts, ms, *_ = vec.encode_batch(None)
        arr = decode_wire_contiguous(wb, 4, copy=True)
        for s_i in range(4):
            if int(ms[s_i]) == 1 and int(dts[s_i]) not in (0, 8) and int((arr["cand_mask"][s_i] >= 0.5).sum()) >= 2:
                found_slot = s_i
                break
        if found_slot >= 0:
            break
        vec.step_batch([int(np.flatnonzero(arr["cand_mask"][i] >= 0.5)[0]) for i in range(4)])
    assert found_slot >= 0
    cands_list = vine_batch.spawn_from_vec(vec, [found_slot], [777], 2, False, False)
    assert len(cands_list) == 1 and len(cands_list[0]) >= 2
    v_tgts = np.zeros((1,), dtype=np.float32)
    v_val = np.zeros((1,), dtype=np.float32)
    pis, valid_flags = run_macro_vine_batch(
        vine_batch,
        net,
        torch.device("cpu"),
        [np.zeros((N_CANDS,), dtype=np.float32)],
        tau=0.5,
        use_bf16=False,
        fight_center=FightEndCenter(),
        min_spread=0.0,
        v_targets_out=v_tgts,
        v_valid_out=v_val,
    )
    assert pis.shape == (1, N_CANDS) and len(valid_flags) == 1
    assert np.all(np.isfinite(pis))


def test_v2_three_stage_clean_distillation_e2e(tmp_path: Path) -> None:
    # 0. Verify softened teacher distribution helper (T_macro=2.5, T_combat=1.3) + cand_mask masking
    t_logits = torch.tensor(
        [
            [6.0, 2.0, 0.0, 100.0] + [-1e9] * (N_CANDS - 4),  # dec=0 -> combat T=1.3; idx 3 masked!
            [6.0, 2.0, 0.0, 100.0] + [-1e9] * (N_CANDS - 4),  # dec=5 -> macro T=2.5; idx 3 masked!
        ],
        dtype=torch.float32,
    )
    c_mask = torch.zeros((2, N_CANDS), dtype=torch.float32)
    c_mask[:, :3] = 1.0
    decs = torch.tensor([0, 5], dtype=torch.int64)
    p_soft = compute_softened_teacher_probs(t_logits, c_mask, decs, temp_macro=2.5, temp_combat=1.3)
    assert p_soft.shape == (2, N_CANDS)
    assert float(p_soft[0, 3:].sum()) == 0.0 and float(p_soft[1, 3:].sum()) == 0.0
    assert torch.allclose(p_soft.sum(dim=-1), torch.ones((2,)), atol=1e-6)
    assert torch.allclose(p_soft[0, :3], torch.softmax(t_logits[0, :3] / 1.3, dim=-1), atol=1e-6)
    assert torch.allclose(p_soft[1, :3], torch.softmax(t_logits[1, :3] / 2.5, dim=-1), atol=1e-6)
    # Higher T_macro produces higher entropy (flatter distribution) than T_combat for identical logits
    assert float(p_soft[1, 0]) < float(p_soft[0, 0])

    # 1. Stage 0: Create mini v1 teacher and collect rollout shards
    teacher_cfg = UnifiedConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_factored_combat_critic=True,
        use_factored_macro_critic=True,
        use_proto_pool=True,
        use_asc_film=True,
    )
    teacher_v1 = UnifiedNet(teacher_cfg).eval()
    teacher_ckpt = tmp_path / "teacher_v1.pt"
    torch.save(
        {
            "sim_version": SIM_VERSION,
            "model_config": teacher_v1.cfg.to_dict(),
            "model_state_dict": teacher_v1.state_dict(),
            "ema": teacher_v1.state_dict(),
        },
        str(teacher_ckpt),
    )

    shard_dir = tmp_path / "shards"
    manifest = collect_teacher_distill_shards(
        teacher_ckpt,
        shard_dir,
        games=4,
        k_envs=2,
        seed=20261203,
        ascension=10,
        shard_size=128,
        device="cpu",
    )
    assert (shard_dir / "manifest.json").is_file()
    assert manifest["total_episodes"] == 4
    assert manifest["total_decisions"] > 10
    assert len(manifest["shards"]) >= 1
    with np.load(shard_dir / manifest["shards"][0]["file"], allow_pickle=False) as first_shard:
        for req_key in (
            "wires",
            "privs",
            "teacher_logits",
            "macro_returns",
            "win_targets",
            "dv_targets",
            "dv_valid",
            "priv_returns",
            "aux_targets",
            "teacher_v_pub",
            "teacher_v_priv",
        ):
            assert req_key in first_shard, f"Missing shard array {req_key}"
            assert np.all(np.isfinite(first_shard[req_key])), f"Non-finite values in {req_key}"

    # 2. Stage 1: Direct distill_v2_epoch + full train_distill_v2 producing Stage-1 v2 checkpoint
    student_v2 = build_unified_model(_make_v2_cfg(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False))
    opt_s = HybridMuonAdam(student_v2, adam_lr=2e-4, muon_lr=1e-3, min_dim=64, device=torch.device("cpu"))
    ep_stats = distill_v2_epoch(
        student_v2,
        opt_s,
        shard_dir,
        device="cpu",
        minibatch=32,
        temp_macro=2.5,
        temp_combat=1.3,
        mc_weight=0.7,
        use_bf16=False,
    )
    assert ep_stats["skip_nf"] == 0.0
    assert np.isfinite(ep_stats["loss"]) and np.isfinite(ep_stats["pi_kl_c"]) and np.isfinite(ep_stats["pi_kl_m"])

    stage1_ckpt = tmp_path / "stage1_v2.pt"
    tr_res = train_distill_v2(
        shard_dir,
        stage1_ckpt,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        epochs=2,
        minibatch=32,
        grad_accum=1,
        device="cpu",
        use_bf16=False,
    )
    assert stage1_ckpt.is_file()
    for m_k in ("pi_kl_c", "pi_kl_m", "v_macro_rmse", "p_win_bce", "dv_hl_ce"):
        assert np.isfinite(tr_res["val_metrics"][m_k]), f"Non-finite {m_k}"

    reloaded_v2, payload = load_unified_checkpoint(stage1_ckpt, device="cpu", prefer_ema=True)
    assert isinstance(reloaded_v2, UnifiedNetV2)
    assert payload["sim_version"] == SIM_VERSION
    assert payload["model_config"]["arch_version"] == "v2"
    assert "ema" in payload and "fight_center" in payload and "provenance" in payload

    # 3. Stage 2: Recipe validation + validate_train_args against Stage-1 v2 config
    recipe_path = ROOT / "configs" / "recipes" / "epoch16_waveC_v2_rl.json"
    recipe_obj = json.loads(recipe_path.read_text(encoding="utf-8"))
    assert recipe_obj["arch_version"] == "v2"
    assert recipe_obj["resume"] == "checkpoints/epoch16_waveC_v2_distill/stage1_v2.pt"
    assert recipe_obj["kickstart_teacher"] == "checkpoints/epoch16_waveC_v2_distill/stage1_v2.pt"

    ap = build_arg_parser()
    args, info = load_and_apply_recipe(ap, ["--recipe", str(recipe_path)])
    assert len(info["recipe_sha256"]) == 64
    assert args.arch_version == "v2"
    assert args.pw_mv_mode == "owner_scatter"
    assert args.minibatch == 768
    assert args.grad_accum == 3
    assert args.k_envs == 512
    assert args.target_decisions == 8192
    assert args.combat_pub_target == "factored_cv"
    assert args.use_factored_combat_critic is True
    assert args.use_combat_res_head is False
    assert args.unified_vpub_terminal is True
    assert validate_train_args(args, resolved_cfg=reloaded_v2.cfg) == []


def test_v2_vocab_and_decision_expansion_and_ema_compat() -> None:
    """Audit M4 regression: v2 prefixed embeddings expand cleanly in both compat loader and EMAModel."""
    from dataclasses import replace

    from slay_next.models.unified_net import load_unified_state_dict_compat
    from slay_next.training.unified_ppo import EMAModel

    torch.manual_seed(777)
    cfg_old = _make_v2_cfg(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False)
    net_old = build_unified_model(cfg_old).eval()
    ema_old = EMAModel(net_old, decay=0.95)
    ema_old.update(net_old)

    cfg_new = replace(cfg_old, vocab_size=int(cfg_old.vocab_size) + 6, n_decisions=int(cfg_old.n_decisions) + 2)
    net_new = build_unified_model(cfg_new).eval()
    notes = load_unified_state_dict_compat(net_new, net_old.state_dict())
    assert any("pad_id_emb" in n for n in notes)
    assert any("pad_dec_emb" in n for n in notes)

    ema_new = EMAModel(net_new, decay=0.95)
    ema_new.load_state_dict(ema_old.cpu_state_dict())

    for key in ("encoder.id_emb.weight", "encoder.aux_emb.weight", "cand_head.cand_id_emb.weight"):
        old_w = net_old.state_dict()[key]
        assert torch.allclose(net_new.state_dict()[key][: old_w.shape[0]], old_w)
        assert torch.allclose(ema_new.shadow[key][: old_w.shape[0]], ema_old.shadow[key])

    old_dec = net_old.state_dict()["encoder.dec_emb.weight"]
    assert torch.allclose(net_new.state_dict()["encoder.dec_emb.weight"][: old_dec.shape[0]], old_dec)
    assert float(net_new.state_dict()["encoder.dec_emb.weight"][old_dec.shape[0] :].abs().max().item()) == 0.0
    assert torch.allclose(ema_new.shadow["encoder.dec_emb.weight"][: old_dec.shape[0]], ema_old.shadow["encoder.dec_emb.weight"])
    assert float(ema_new.shadow["encoder.dec_emb.weight"][old_dec.shape[0] :].abs().max().item()) == 0.0


def test_v2_resume_preserves_blend_rejects_arch_conflict_and_v2_guards() -> None:
    """Audit H2/L9 regression: unset CLI flags preserve v2 blend mode and reject mismatched arch/flags."""
    from slay_next.models.unified_net import UnifiedConfig
    from slay_next.training.train_unified import (
        build_arg_parser,
        resolve_resume_model_config,
        validate_train_args,
    )

    cfg_v2 = _make_v2_cfg(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False)
    net_v2 = build_unified_model(cfg_v2)

    resumed_cfg = resolve_resume_model_config(
        cfg_v2.to_dict(),
        eff_use_sdpa=False,
        eff_hl_mode="legacy",
        eff_pub_value_mode="mse",
        eff_pub_hl_c_max=None,
        use_factored_macro_critic=False,
        use_synergy_attn=False,
        synergy_scope=None,
        use_proto_pool=False,
        use_asc_film=False,
        use_combat_res_head=False,
        use_factored_combat_critic=False,
        arch_version=None,
        state_dict=net_v2.state_dict(),
        raw_pub_value_mode=None,
        strict_arch=False,
    )
    assert isinstance(resumed_cfg, UnifiedV2Config)
    assert resumed_cfg.pub_value_mode == "blend"
    assert resumed_cfg.hl_mode == "calibrated"

    net_v1 = build_unified_model(UnifiedConfig(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False))
    with pytest.raises(ValueError, match="conflicts with resumed checkpoint architecture"):
        resolve_resume_model_config(
            net_v1.cfg.to_dict(),
            eff_use_sdpa=False,
            eff_hl_mode="legacy",
            eff_pub_value_mode="mse",
            eff_pub_hl_c_max=None,
            use_factored_macro_critic=False,
            use_synergy_attn=False,
            synergy_scope=None,
            arch_version="v2",
            state_dict=net_v1.state_dict(),
            raw_pub_value_mode=None,
            strict_arch=True,
        )

    ap = build_arg_parser()
    assert ap.parse_args([]).arch_version is None
    bad_proto = ap.parse_args(["--arch-version", "v2", "--use-proto-pool"])
    assert validate_train_args(bad_proto)
    bad_syn = ap.parse_args(["--arch-version", "v2", "--use-synergy-attn"])
    assert validate_train_args(bad_syn)
    bad_grow = ap.parse_args(["--arch-version", "v2", "--grow-schedule", "0.5:256"])
    assert validate_train_args(bad_grow)


def test_distill_stage0_dv_alpha_episode_split_and_weighted_val_loss(tmp_path: Path) -> None:
    """Audit H1/M5/M6 regression: dv_alpha > 0, episode_ids val split, and sample-weighted loss reduction."""
    torch.manual_seed(9091)
    from tools.distill_unified_v2 import (
        collect_teacher_distill_shards,
        evaluate_distill_v2,
        load_distill_shards,
        train_distill_v2,
    )

    cfg_t = _make_v2_cfg(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False)
    teacher = build_unified_model(cfg_t).eval()
    teacher_ckpt = tmp_path / "teacher_v2.pt"
    torch.save(
        {
            "sim_version": SIM_VERSION,
            "model_config": cfg_t.to_dict(),
            "model_state_dict": teacher.state_dict(),
            "ema": teacher.state_dict(),
        },
        str(teacher_ckpt),
    )

    shard_dir = tmp_path / "shards_dv"
    manifest = collect_teacher_distill_shards(
        teacher_ckpt,
        shard_dir,
        games=4,
        k_envs=2,
        seed=9091,
        ascension=0,
        shard_size=128,
        device="cpu",
        rollout_temp=1.0,
        dv_alpha=0.5,
        max_ep_decisions=80,
    )
    assert manifest["total_episodes"] == 4
    data, _ = load_distill_shards(shard_dir)
    assert "episode_ids" in data
    assert len(np.unique(data["episode_ids"])) == 4

    # Exact count-weighted metrics & same-regime sample-weighted loss match batch-1 across remainder minibatches.
    student = build_unified_model(cfg_t).eval()
    decs = data["decision_types"].reshape(-1)
    dv_valid = data["dv_valid"].reshape(-1)
    combat_idx = np.flatnonzero(((decs == 0) | (decs == 8)) & (dv_valid > 0.5))[:19]
    assert combat_idx.size >= 5
    m_c1 = evaluate_distill_v2(student, data, device="cpu", minibatch=1, indices=combat_idx)
    m_c16 = evaluate_distill_v2(student, data, device="cpu", minibatch=16, indices=combat_idx)
    assert m_c1["loss"] == pytest.approx(m_c16["loss"], rel=1e-5, abs=1e-5)

    n_sub = min(19, int(data["wires"].shape[0]))
    sub_idx = np.arange(n_sub, dtype=np.int64)
    m_mb1 = evaluate_distill_v2(student, data, device="cpu", minibatch=1, indices=sub_idx)
    m_mb16 = evaluate_distill_v2(student, data, device="cpu", minibatch=16, indices=sub_idx)
    for k_m in ("pi_kl_c", "pi_kl_m", "v_macro_rmse", "p_win_bce", "dv_hl_ce"):
        assert m_mb1[k_m] == pytest.approx(m_mb16[k_m], rel=1e-5, abs=1e-5)

    out_ckpt = tmp_path / "stage1_v2.pt"
    res = train_distill_v2(
        shard_dir,
        out_ckpt,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        epochs=1,
        minibatch=16,
        grad_accum=1,
        val_frac=0.25,
        device="cpu",
        use_bf16=False,
    )
    assert out_ckpt.is_file()
    assert np.isfinite(res["val_metrics"]["loss"])
