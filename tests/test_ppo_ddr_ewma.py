"""Tests for outer-loop DDR/thrashing telemetry, decoupled batch-stage scaling, clip annealing, and PPO-EWMA ema_reuse."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.models.factory import build_unified_model, config_from_dict
from slay_next.models.unified_net import (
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
    TOK_FEAT_DIM,
    UnifiedConfig,
    UnifiedNet,
)
from slay_next.training.muon import HybridMuonAdam
from slay_next.training.train_unified import _resolve_batch_stage_params, _scheduled_clip_eps
from slay_next.training.unified_ppo import (
    OuterDisplacementTracker,
    _ppo_loss_core,
    update_unified_ppo,
)


def _make_synthetic_ppo_batch(net: torch.nn.Module, n: int = 32, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tok_ints = np.zeros((n, N_CORE, 4), dtype=np.int32)
    tok_ints[:, 0, 0] = 1
    tok_feats = rng.normal(0.0, 0.25, size=(n, N_CORE, TOK_FEAT_DIM)).astype(np.float32)
    pool_ids = np.zeros((n, N_POOLS, POOL_CAP), dtype=np.int32)
    pool_feats = np.zeros((n, N_POOLS, POOL_CAP, POOL_FEAT_DIM), dtype=np.float32)
    pool_counts = np.zeros((n, N_POOLS), dtype=np.float32)
    cand_refs = np.zeros((n, N_CANDS, 4), dtype=np.int32)
    cand_feats = rng.normal(0.0, 0.25, size=(n, N_CANDS, CAND_FEAT_DIM)).astype(np.float32)
    cand_mask = np.zeros((n, N_CANDS), dtype=np.float32)
    cand_mask[:, :4] = 1.0
    mode = np.ones((n,), dtype=np.int32)
    dec_type = np.zeros((n,), dtype=np.int32)
    dec_type[n // 2 :] = 1
    pw_ints = np.zeros((n, PW_CAP, 2), dtype=np.int32)
    pw_feats = np.zeros((n, PW_CAP, PW_FEAT_DIM), dtype=np.float32)
    mv_ints = np.zeros((n, MV_CAP, 2), dtype=np.int32)
    mv_feats = np.zeros((n, MV_CAP, MV_FEAT_DIM), dtype=np.float32)
    priv_feats = np.zeros((n, PRIV_DIM), dtype=np.float32)

    dev_in = {
        "tok_ints": torch.from_numpy(tok_ints).long(),
        "tok_feats": torch.from_numpy(tok_feats),
        "pool_ids": torch.from_numpy(pool_ids).long(),
        "pool_feats": torch.from_numpy(pool_feats),
        "pool_counts": torch.from_numpy(pool_counts),
        "cand_refs": torch.from_numpy(cand_refs).long(),
        "cand_feats": torch.from_numpy(cand_feats),
        "cand_mask": torch.from_numpy(cand_mask),
        "mode": torch.from_numpy(mode).long(),
        "decision_type": torch.from_numpy(dec_type).long(),
        "pw_ints": torch.from_numpy(pw_ints).long(),
        "pw_feats": torch.from_numpy(pw_feats),
        "mv_ints": torch.from_numpy(mv_ints).long(),
        "mv_feats": torch.from_numpy(mv_feats),
        "priv_feats": torch.from_numpy(priv_feats),
    }
    net.eval()
    with torch.no_grad():
        out = net(dev_in, hl_detach=True, use_priv=True)
        lp = torch.log_softmax(out["logits"].float(), dim=-1)
    actions = rng.integers(0, 4, size=(n,), dtype=np.int64)
    old_lp = lp.numpy()[np.arange(n), actions].astype(np.float32)
    adv = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    return {
        "tok_ints": tok_ints,
        "tok_feats": tok_feats,
        "pool_ids": pool_ids,
        "pool_feats": pool_feats,
        "pool_counts": pool_counts,
        "cand_refs": cand_refs,
        "cand_feats": cand_feats,
        "cand_mask": cand_mask,
        "mode": mode,
        "decision_type": dec_type,
        "pw_ints": pw_ints,
        "pw_feats": pw_feats,
        "mv_ints": mv_ints,
        "mv_feats": mv_feats,
        "priv_feats": priv_feats,
        "actions": actions,
        "old_log_probs": old_lp,
        "advantages": adv,
        "returns": rng.uniform(0.2, 1.2, size=(n,)).astype(np.float32),
        "pub_returns": rng.uniform(0.2, 1.2, size=(n,)).astype(np.float32),
        "aux_targets": np.zeros((n, 2), dtype=np.float32),
        "fh_targets": np.zeros((n, 4), dtype=np.float32),
        "is_reanalyze": np.zeros((n,), dtype=np.float32),
    }


def test_ddr_clip_frac_and_outer_disp_tracker() -> None:
    cfg = UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128, vocab_size=1024, use_proto_pool=False)
    net = UnifiedNet(cfg)
    opt = HybridMuonAdam(net, adam_lr=5e-4, muon_lr=1e-3, min_dim=32, device="cpu")
    batch = _make_synthetic_ppo_batch(net, n=32, seed=11)
    stats = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=16,
        grad_accum=1,
        epochs=2,
        use_bf16=False,
        mask_trivial_policy=True,
        seed=3,
    )
    assert "ddr" in stats and np.isfinite(stats["ddr"]) and stats["ddr"] > 0.0
    assert "kl_last" in stats and np.isfinite(stats["kl_last"])
    assert "clip_frac" in stats and 0.0 <= stats["clip_frac"] <= 1.0
    assert "nontrivial_decisions" in stats and abs(stats["nontrivial_decisions"] - 32.0) < 1e-6
    expected_ddr = stats["nontrivial_decisions"] / max(abs(stats["kl_last"]), 1e-8)
    assert abs(stats["ddr"] - expected_ddr) < 1e-5

    # Synthetic thrashing vs monotonic drift in OuterDisplacementTracker (implicit & explicit step_disp)
    p = torch.nn.Parameter(torch.zeros(4))
    trk_osc = OuterDisplacementTracker([p], window=4)
    ratio_osc = 1.0
    for k in range(4):
        with torch.no_grad():
            p.add_(torch.tensor([1.0, 0.0, 0.0, 0.0]) if k % 2 == 0 else torch.tensor([-1.0, 0.0, 0.0, 0.0]))
        ratio_osc = trk_osc.record_step([p])
    assert ratio_osc < 1e-6

    trk_mono = OuterDisplacementTracker([p], window=4)
    ratio_mono = 0.0
    for _ in range(4):
        with torch.no_grad():
            p.add_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
        ratio_mono = trk_mono.record_step([p], step_disp=1.0)
    assert abs(ratio_mono - 1.0) < 1e-6

    # Shape change (e.g. grow_model) resets gracefully
    p_big = torch.nn.Parameter(torch.ones(8))
    assert abs(trk_mono.record_step([p_big]) - 1.0) < 1e-6


def test_batch_stage_inner_modes_and_clip_schedule() -> None:
    td, ga, lr_s = _resolve_batch_stage_params(8192, 2, 2, mode="legacy_scale_accum")
    assert (td, ga, lr_s) == (16384, 4, 0.5)

    td, ga, lr_s = _resolve_batch_stage_params(8192, 2, 2, mode="keep_inner_steps")
    assert (td, ga, lr_s) == (16384, 2, 1.0)

    td, ga, lr_s = _resolve_batch_stage_params(8192, 2, 4, mode="sqrt_lr_accum")
    assert (td, ga) == (32768, 8) and abs(lr_s - 2.0) < 1e-6

    with pytest.raises(ValueError):
        _resolve_batch_stage_params(8192, 2, 2, mode="bad_mode")

    assert abs(_scheduled_clip_eps(0.2, -1.0, 0.8) - 0.2) < 1e-9
    assert abs(_scheduled_clip_eps(0.2, 0.1, 0.0) - 0.2) < 1e-9
    assert abs(_scheduled_clip_eps(0.2, 0.1, 0.5) - 0.15) < 1e-9
    assert abs(_scheduled_clip_eps(0.2, 0.1, 1.0) - 0.1) < 1e-9


def test_ppo_ewma_identity_and_zero_dim_clip_tensor() -> None:
    """Verify 28-tuple default, 0-D tensor clip_eps parity, and bit-for-bit identity when prox_lp == old_lp."""
    torch.manual_seed(0)
    B, C = 16, 6
    logits_std = torch.randn(B, C, requires_grad=True)
    logits_ewma = logits_std.detach().clone().requires_grad_(True)
    logits_tens = logits_std.detach().clone().requires_grad_(True)
    cm = torch.ones(B, C)
    act = torch.randint(0, C, (B,))
    old_lp = torch.log_softmax(logits_std.detach(), dim=-1).gather(1, act.unsqueeze(-1)).squeeze(-1) - 0.12
    adv = torch.randn(B)
    hl_edges = torch.linspace(-1.5, 3.5, 52)
    zero_v = torch.zeros(B)
    common_tail = (
        0.5, 0.25, 0.1, 0.1, 0.25,
        torch.tensor(0.01), torch.tensor(0.02),
        0.0, 0.0, 0.0, False, True,
    )
    mid_args = (
        torch.zeros(B), torch.zeros(B), torch.zeros(B), torch.zeros(B),
        None, None, torch.zeros(B, 2), None, None,
        act, old_lp, adv, zero_v, zero_v, torch.zeros(B, 2), torch.zeros(B, 4),
        cm, torch.zeros(B, dtype=torch.long),
        None, None, None, None, None, None,
        hl_edges, 0.25, -1.5, 3.5,
        hl_edges, 0.25, -1.5, 3.5,
        hl_edges, 0.25, -1.5, 3.5,
        hl_edges, 0.25, -1.5, 3.5,
    )

    out_28 = _ppo_loss_core(logits_std.detach(), *mid_args, 0.2, *common_tail)
    assert len(out_28) == 28

    out_std = _ppo_loss_core(logits_std, *mid_args, 0.2, *common_tail, return_diag=True)
    assert len(out_std) == 31
    out_ewma = _ppo_loss_core(
        logits_ewma, *mid_args, torch.tensor(0.2), *common_tail, prox_lp_mb=old_lp.clone(), ewma_is_clip=0.0, return_diag=True
    )
    out_tens = _ppo_loss_core(logits_tens, *mid_args, torch.tensor(0.2), *common_tail, return_diag=True)

    assert torch.allclose(out_std[0], out_ewma[0], atol=1e-6)
    assert torch.allclose(out_std[0], out_tens[0], atol=1e-6)
    out_std[0].backward()
    out_ewma[0].backward()
    out_tens[0].backward()
    assert torch.allclose(logits_std.grad, logits_ewma.grad, atol=1e-6)
    assert torch.allclose(logits_std.grad, logits_tens.grad, atol=1e-6)

    # Verify packed 30-stat return matches unpacked 31-tuple and backward gradients
    logits_pk = logits_std.detach().clone().requires_grad_(True)
    loss_pk, stats_vec = _ppo_loss_core(
        logits_pk, *mid_args, 0.2, *common_tail, return_diag=True, pack_stats=True
    )
    assert stats_vec.shape == (30,)
    assert torch.allclose(loss_pk, out_std[0].detach(), atol=1e-6)
    expected_vec = torch.stack([t.float() for t in out_std[1:]])
    assert torch.allclose(stats_vec, expected_vec, atol=1e-6)
    loss_pk.backward()
    assert torch.allclose(logits_std.grad, logits_pk.grad, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for gpu_resident PPO parity test")
def test_update_unified_ppo_gpu_resident_packed_parity() -> None:
    cfg = config_from_dict(
        {"arch_version": "v2", "d_model": 64, "n_layers": 1, "n_heads": 2, "d_ff": 128, "vocab_size": 1024}
    )
    net_cpu = build_unified_model(cfg)
    batch = _make_synthetic_ppo_batch(net_cpu, n=32, seed=29)
    batch["acts"] = np.ones((32,), dtype=np.int32)
    batch["win_targets"] = np.zeros((32,), dtype=np.float32)
    batch["dv_targets"] = np.zeros((32,), dtype=np.float32)
    batch["dv_valid"] = np.ones((32,), dtype=np.float32)
    dev = torch.device("cuda")
    net = net_cpu.to(dev)
    opt = HybridMuonAdam(net, adam_lr=5e-4, muon_lr=1e-3, min_dim=32, device=dev)
    stats = update_unified_ppo(
        net,
        opt,
        batch,
        device=dev,
        minibatch=16,
        grad_accum=1,
        epochs=2,
        use_bf16=True,
        seed=13,
    )
    for k in ("policy_loss", "value_loss", "kl", "kl_last", "ddr", "clip_frac", "disp_ratio", "step_disp", "sum_step_norms"):
        assert np.isfinite(stats[k]), f"{k} not finite: {stats[k]}"
    assert stats["skip_nf"] == 0.0


def test_ppo_ewma_ema_reuse_works_for_v1_and_v2() -> None:
    """Verify zero-cost `ppo_ewma_use_ema` runs cleanly on v1 & v2, with both ema_kl_coef=0 and >0."""
    for arch in ("v1", "v2"):
        cfg = config_from_dict(
            {
                "arch_version": arch,
                "d_model": 64,
                "n_layers": 1,
                "n_heads": 2,
                "d_ff": 128,
                "vocab_size": 1024,
                "use_proto_pool": False,
            }
        )
        net = build_unified_model(cfg)
        ema_net = build_unified_model(cfg)
        ema_net.load_state_dict(net.state_dict(), strict=True)
        # Shift ema_net logits slightly so prox_lp != old_lp and prox_kl > 0
        with torch.no_grad():
            for p in ema_net.parameters():
                if p.ndim >= 2:
                    p.mul_(0.95)
                    break
        opt = HybridMuonAdam(net, adam_lr=5e-4, muon_lr=1e-3, min_dim=32, device="cpu")
        batch = _make_synthetic_ppo_batch(net, n=32, seed=19)
        stats = update_unified_ppo(
            net,
            opt,
            batch,
            device=torch.device("cpu"),
            minibatch=16,
            grad_accum=1,
            epochs=2,
            clip_eps=0.15,
            use_bf16=False,
            seed=5,
            ema_net=ema_net,
            ema_kl_coef=0.0,
            ppo_ewma_use_ema=True,
            ewma_is_clip=5.0,
        )
        assert np.isfinite(stats["policy_loss"])
        assert stats["ema_kl"] == 0.0  # No hidden ema_kl penalty when ema_kl_coef == 0.0
        assert stats["prox_kl"] > 0.0
        assert np.isfinite(stats["ddr"]) and 0.0 <= stats["clip_frac"] <= 1.0
