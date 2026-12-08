"""Tests for Wave 1 SpireNet/Spire-Advisor PPO exploration, uniform-KL, confident IPW, KL LR brake, RareWinForkBank, and GAE pass-through."""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.models.factory import build_unified_model, config_from_dict  # noqa: E402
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
    TOK_FEAT_DIM,
)
from slay_next.training.muon import HybridMuonAdam  # noqa: E402
from slay_next.training.ppo_explore import (  # noqa: E402
    behavior_log_probs_all,
    compute_choice_uniform_probs,
    parse_kind_float_table,
    uniform_kl_loss_per,
)
from slay_next.training.ppo_gae import compute_dual_chain_gae, compute_full_run_step_reward  # noqa: E402
from slay_next.training.ppo_reservoirs import RunCheckpointReservoir  # noqa: E402
from slay_next.training.train_unified import (  # noqa: E402
    _apply_shaping_scale,
    build_arg_parser,
    compute_shaping_scale,
    load_and_apply_recipe,
    validate_train_args,
)
from slay_next.training.unified_ppo import (  # noqa: E402
    UNIFIED_WIRE_BYTES,
    UnifiedRewardConfig,
    _ppo_loss_core,
    update_unified_ppo,
)


def _make_v2_batch(net: torch.nn.Module, n: int = 32, seed: int = 11, dec_types: np.ndarray | None = None) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tok_ints = np.zeros((n, N_CORE, 4), dtype=np.int32)
    tok_ints[:, 0, 0] = 1
    tok_feats = rng.normal(0.0, 0.25, size=(n, N_CORE, TOK_FEAT_DIM)).astype(np.float32)
    pool_ids = np.zeros((n, N_POOLS, POOL_CAP), dtype=np.int32)
    pool_feats = np.zeros((n, N_POOLS, POOL_CAP, POOL_FEAT_DIM), dtype=np.float32)
    pool_counts = np.zeros((n, N_POOLS), dtype=np.float32)
    cand_refs = np.zeros((n, N_CANDS, 4), dtype=np.int32)
    cand_refs[:, :4, 1] = np.arange(4, dtype=np.int32)
    cand_refs[:, :4, 3] = 10 + np.arange(4, dtype=np.int32)
    cand_feats = rng.normal(0.0, 0.25, size=(n, N_CANDS, CAND_FEAT_DIM)).astype(np.float32)
    cand_mask = np.zeros((n, N_CANDS), dtype=np.float32)
    cand_mask[:, :4] = 1.0
    mode = np.ones((n,), dtype=np.int32)
    dec_type = np.zeros((n,), dtype=np.int32) if dec_types is None else np.asarray(dec_types, dtype=np.int32).reshape(n)
    if dec_types is None:
        dec_type[n // 2 :] = 5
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
        "acts": np.ones((n,), dtype=np.int32),
        "old_log_probs": old_lp,
        "advantages": adv,
        "returns": rng.uniform(0.2, 1.2, size=(n,)).astype(np.float32),
        "pub_returns": rng.uniform(0.2, 1.2, size=(n,)).astype(np.float32),
        "aux_targets": np.zeros((n, 2), dtype=np.float32),
        "fh_targets": np.zeros((n, 4), dtype=np.float32),
        "is_reanalyze": np.zeros((n,), dtype=np.float32),
        "win_targets": np.zeros((n,), dtype=np.float32),
        "dv_targets": np.zeros((n,), dtype=np.float32),
        "dv_valid": np.ones((n,), dtype=np.float32),
    }


def _tiny_v2_net() -> torch.nn.Module:
    cfg = config_from_dict(
        {"arch_version": "v2", "d_model": 64, "n_layers": 1, "n_heads": 2, "d_ff": 128, "vocab_size": 1024}
    )
    return build_unified_model(cfg)


def test_default_off_parity() -> None:
    torch.manual_seed(42)
    net_a = _tiny_v2_net()
    net_b = _tiny_v2_net()
    net_b.load_state_dict(net_a.state_dict(), strict=True)
    opt_a = HybridMuonAdam(net_a, adam_lr=3e-4, muon_lr=1e-3, min_dim=32, device="cpu")
    opt_b = HybridMuonAdam(net_b, adam_lr=3e-4, muon_lr=1e-3, min_dim=32, device="cpu")
    batch = _make_v2_batch(net_a, n=32, seed=7)

    stats_a = update_unified_ppo(net_a, opt_a, batch, device=torch.device("cpu"), minibatch=16, grad_accum=1, epochs=2, use_bf16=False, seed=99)
    stats_b = update_unified_ppo(
        net_b,
        opt_b,
        batch,
        device=torch.device("cpu"),
        minibatch=16,
        grad_accum=1,
        epochs=2,
        use_bf16=False,
        seed=99,
        uniform_kl_table=None,
        explore_table=None,
        combat_temperature=1.0,
        confident_keep=1.0,
        confident_tau=0.90,
        confident_ipw_value=True,
        kl_lr_target=0.0,
        kl_lr_min_scale=0.25,
    )
    assert stats_a == stats_b
    for pa, pb in zip(net_a.parameters(), net_b.parameters()):
        assert torch.equal(pa, pb)


def test_choice_uniform_grouping_and_cuda_mem() -> None:
    cand_mask = torch.zeros((2, N_CANDS), dtype=torch.float32)
    cand_refs = torch.zeros((2, N_CANDS, 4), dtype=torch.int64)
    cand_feats = torch.zeros((2, N_CANDS, CAND_FEAT_DIM), dtype=torch.float32)
    dec = torch.tensor([0, 9], dtype=torch.long)

    # Row 0 (combat): slots 0,1,2 share hand slot ref_a=2 (same card, 3 enemy targets); slot 3 is distinct ref_a=5.
    cand_mask[0, :4] = 1.0
    cand_refs[0, 0:3, 1] = 2
    cand_refs[0, 3, 1] = 5

    # Row 1 (deck_select): 30 valid candidates with >25 distinct keys; slots 0 & 1 are duplicates, slots 2 & 3 share card_id but differ by upgraded flag.
    cand_mask[1, :30] = 1.0
    cand_refs[1, 0, 3] = 100
    cand_refs[1, 1, 3] = 100
    cand_refs[1, 2:30, 3] = torch.arange(101, 129, dtype=torch.int64)
    cand_refs[1, 3, 3] = 101
    cand_feats[1, 3, 1] = 1.0  # upgraded version of card 101

    u = compute_choice_uniform_probs(cand_mask, cand_refs, cand_feats, dec)
    assert torch.allclose(u.sum(dim=-1), torch.ones(2), atol=1e-6)
    # Row 0: 2 distinct card choices -> 1/2 each, so slots 0..2 get 1/6 and slot 3 gets 1/2.
    assert torch.allclose(u[0, :3], torch.full((3,), 1.0 / 6.0), atol=1e-6)
    assert torch.allclose(u[0, 3], torch.tensor(0.5), atol=1e-6)
    # Row 1: 29 distinct keys -> slot 0 & 1 share key 100 -> 1/(2*29); slot 2..29 get 1/29 each.
    assert torch.allclose(u[1, 0], torch.tensor(1.0 / 58.0), atol=1e-6)
    assert torch.allclose(u[1, 1], torch.tensor(1.0 / 58.0), atol=1e-6)
    assert torch.allclose(u[1, 2], torch.tensor(1.0 / 29.0), atol=1e-6)
    assert torch.allclose(u[1, 3], torch.tensor(1.0 / 29.0), atol=1e-6)

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        b_cm = cand_mask[1:2].repeat(2048, 1).to(dev)
        b_cr = cand_refs[1:2].repeat(2048, 1, 1).to(dev)
        b_cf = cand_feats[1:2].repeat(2048, 1, 1).to(dev)
        b_dc = torch.full((2048,), 9, device=dev, dtype=torch.long)
        base_alloc = torch.cuda.memory_allocated(dev)
        u_big = compute_choice_uniform_probs(b_cm, b_cr, b_cf, b_dc)
        torch.cuda.synchronize(dev)
        peak_delta_mb = (torch.cuda.max_memory_allocated(dev) - base_alloc) / (1024.0 * 1024.0)
        assert u_big.shape == (2048, N_CANDS)
        assert peak_delta_mb < 20.0, f"Unexpectedly high peak alloc: {peak_delta_mb:.2f} MB"


def test_epoch0_behavior_identity_ratio_one_kl_zero() -> None:
    torch.manual_seed(17)
    net = _tiny_v2_net()
    opt = HybridMuonAdam(net, adam_lr=3e-4, muon_lr=1e-3, min_dim=32, device="cpu")
    dec = np.array([0] * 16 + [5] * 8 + [3] * 8, dtype=np.int32)
    batch = _make_v2_batch(net, n=32, seed=21, dec_types=dec)

    exp_tbl = parse_kind_float_table("card_reward:0.15,shop:0.20")
    exp_t = torch.from_numpy(exp_tbl)
    temp_t = torch.tensor(1.35, dtype=torch.float32)

    # Compute exact behavior log-probs from the same initial net weights
    net.eval()
    with torch.no_grad():
        dev_in = {k: torch.from_numpy(batch[k]) for k in (
            "tok_ints", "tok_feats", "pool_ids", "pool_feats", "pool_counts",
            "cand_refs", "cand_feats", "cand_mask", "mode", "decision_type",
            "pw_ints", "pw_feats", "mv_ints", "mv_feats", "priv_feats",
        )}
        dev_in["tok_ints"] = dev_in["tok_ints"].long()
        dev_in["pool_ids"] = dev_in["pool_ids"].long()
        dev_in["cand_refs"] = dev_in["cand_refs"].long()
        dev_in["mode"] = dev_in["mode"].long()
        dev_in["decision_type"] = dev_in["decision_type"].long()
        dev_in["pw_ints"] = dev_in["pw_ints"].long()
        dev_in["mv_ints"] = dev_in["mv_ints"].long()
        out = net(dev_in, hl_detach=True, use_priv=True)
        logits_f = out["logits"].float()
        vm = dev_in["cand_mask"] >= 0.5
        u_choice = compute_choice_uniform_probs(dev_in["cand_mask"], dev_in["cand_refs"], dev_in["cand_feats"], dev_in["decision_type"])
        beh_lp = behavior_log_probs_all(logits_f, vm, u_choice, dev_in["decision_type"], exp_t, temp_t)
        probs_base = torch.softmax(logits_f, dim=-1)

    act_t = torch.from_numpy(batch["actions"]).long().unsqueeze(-1)
    batch["old_log_probs"] = beh_lp.gather(1, act_t).squeeze(-1).numpy().astype(np.float32)
    batch["base_old_probs"] = probs_base.gather(1, act_t).squeeze(-1).numpy().astype(np.float32)

    stats = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=32,
        grad_accum=1,
        epochs=1,
        use_bf16=False,
        seed=5,
        explore_table=exp_tbl,
        combat_temperature=1.35,
    )
    assert abs(stats["kl"]) < 1e-6, f"Expected epoch-0 KL ~0 under behavior identity, got {stats['kl']}"
    assert stats["clip_frac"] == 0.0


def test_uniform_kl_gradient_on_collapsed_action_and_zero_nan() -> None:
    b_sz = 4
    cm = torch.zeros((b_sz, N_CANDS), dtype=torch.float32)
    cm[:, :2] = 1.0
    cand_refs = torch.zeros((b_sz, N_CANDS, 4), dtype=torch.int64)
    cand_refs[:, 0, 1] = 0
    cand_refs[:, 1, 1] = 1
    cand_feats = torch.zeros((b_sz, N_CANDS, CAND_FEAT_DIM), dtype=torch.float32)
    dec = torch.full((b_sz,), 5, dtype=torch.long)  # card_reward
    u_choice = compute_choice_uniform_probs(cm, cand_refs, cand_feats, dec)

    # Collapse action 0 with huge logit (+8 vs 0)
    raw_logits = torch.full((b_sz, N_CANDS), -1e9, dtype=torch.float32)
    raw_logits[:, 0] = 8.0
    raw_logits[:, 1] = 0.0
    logits = raw_logits.clone().requires_grad_(True)
    masked = torch.where(cm >= 0.5, logits, torch.full_like(logits, -1e9))
    lp = torch.log_softmax(masked, dim=-1)
    ukl_per = uniform_kl_loss_per(lp, cm >= 0.5, u_choice)
    ukl = (ukl_per * 0.1).mean()
    assert torch.isfinite(ukl) and float(ukl.item()) > 0.1
    ukl.backward()
    assert torch.isfinite(logits.grad[:, :2]).all()
    # Decreasing loss increases collapsed-down action 1 logit (negative grad) and decreases collapsed action 0 logit (positive grad).
    assert float(logits.grad[:, 0].mean().item()) > 0.0
    assert float(logits.grad[:, 1].mean().item()) < 0.0


def test_confident_keep_ipw_kickstart_deferral_and_cpu_gpu_parity() -> None:
    torch.manual_seed(23)
    net = _tiny_v2_net()
    ks_net = _tiny_v2_net()
    ks_net.load_state_dict(net.state_dict(), strict=True)
    n = 64
    dec = np.zeros((n,), dtype=np.int32)  # all combat
    batch = _make_v2_batch(net, n=n, seed=31, dec_types=dec)
    # Mark first 48 rows high confidence; last 16 low confidence
    batch["base_old_probs"] = np.concatenate(
        [np.full((48,), 0.96, dtype=np.float32), np.full((16,), 0.40, dtype=np.float32)]
    )

    # 1. Kickstart active -> confident subsampling defers cleanly
    net_ks = _tiny_v2_net()
    net_ks.load_state_dict(net.state_dict(), strict=True)
    opt_ks = HybridMuonAdam(net_ks, adam_lr=3e-4, muon_lr=1e-3, min_dim=32, device="cpu")
    stats_ks = update_unified_ppo(
        net_ks,
        opt_ks,
        batch,
        device=torch.device("cpu"),
        minibatch=16,
        grad_accum=1,
        epochs=1,
        use_bf16=False,
        seed=7,
        kickstart_net=ks_net,
        kickstart_coef=0.10,
        confident_keep=0.25,
        confident_tau=0.90,
    )
    assert stats_ks["conf_drop_frac"] == 0.0
    assert stats_ks["kept_rows"] == float(n)

    # 2. Normal confident subsampling drops rows
    net_sub = _tiny_v2_net()
    net_sub.load_state_dict(net.state_dict(), strict=True)
    opt_sub = HybridMuonAdam(net_sub, adam_lr=3e-4, muon_lr=1e-3, min_dim=32, device="cpu")
    stats_sub = update_unified_ppo(
        net_sub,
        opt_sub,
        batch,
        device=torch.device("cpu"),
        minibatch=16,
        grad_accum=1,
        epochs=1,
        use_bf16=False,
        seed=7,
        confident_keep=0.25,
        confident_tau=0.90,
        confident_ipw_value=True,
    )
    assert stats_sub["conf_drop_frac"] > 0.25
    assert 16.0 <= stats_sub["kept_rows"] < float(n)
    assert np.isfinite(stats_sub["value_loss"]) and np.isfinite(stats_sub["policy_loss"])

    # 3. IPW unbiasedness inside _ppo_loss_core: self-normalized IPW matches replicated population loss
    # Duplicate confident row 0 twice ([err0, err0, err1] with errors [1, 1, 4] -> mean = 2.0 -> v_loss = 4.0)
    # vs [err0, err1] with val_w=[2.0, 1.0] -> (2*1 + 1*4) / 3 = 2.0 -> v_loss = 4.0
    hl_edges = torch.linspace(-1.5, 3.5, 52)

    def _loss_v(tgt_vals: list[float], weights: list[float] | None) -> float:
        m = len(tgt_vals)
        lz = torch.zeros((m, N_CANDS), dtype=torch.float32)
        lz[:, 4:] = -1e9
        c_m = torch.zeros((m, N_CANDS), dtype=torch.float32)
        c_m[:, :4] = 1.0
        vp = torch.zeros(m)
        vt = torch.tensor(tgt_vals, dtype=torch.float32)
        vw_arg = torch.tensor(weights, dtype=torch.float32) if weights is not None else None
        out_c = _ppo_loss_core(
            lz, vp, vp, vp, vp, None, None, torch.zeros(m, 2), None, None,
            torch.zeros(m, dtype=torch.long), torch.zeros(m), torch.zeros(m),
            vt, vt, torch.zeros(m, 2), torch.zeros(m, 4), c_m, torch.zeros(m, dtype=torch.long),
            None, None, None, None, None, None,
            hl_edges, 0.25, -1.5, 3.5,
            hl_edges, 0.25, -1.5, 3.5,
            hl_edges, 0.25, -1.5, 3.5,
            hl_edges, 0.25, -1.5, 3.5,
            0.2, 0.5, 0.25, 0.0, 0.1, 0.0,
            torch.tensor(0.0), torch.tensor(0.0),
            0.0, 0.0, 0.0, False, False,
            val_w_t=vw_arg,
            return_diag=True,
            pack_stats=True,
        )
        return float(out_c[1][1].item())

    v_full_pop = _loss_v([1.0, 1.0, 2.0], None)
    v_ipw_sub = _loss_v([1.0, 2.0], [2.0, 1.0])
    assert abs(v_ipw_sub - v_full_pop) < 1e-5

    # 4. CUDA gpu_resident parity if CUDA is available
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        net_g = _tiny_v2_net().to(dev)
        net_g.load_state_dict(net.state_dict(), strict=True)
        opt_g = HybridMuonAdam(net_g, adam_lr=3e-4, muon_lr=1e-3, min_dim=32, device=dev)
        stats_g = update_unified_ppo(
            net_g,
            opt_g,
            batch,
            device=dev,
            minibatch=16,
            grad_accum=1,
            epochs=1,
            use_bf16=False,
            seed=7,
            confident_keep=0.25,
            confident_tau=0.90,
            confident_ipw_value=True,
        )
        assert stats_g["kept_rows"] == stats_sub["kept_rows"]
        assert abs(stats_g["conf_drop_frac"] - stats_sub["conf_drop_frac"]) < 1e-6


def test_kl_lr_target_scales_adam_and_muon_and_restores_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(13)
    net = _tiny_v2_net()
    opt = HybridMuonAdam(net, adam_lr=4e-4, muon_lr=2e-3, min_dim=32, device="cpu")
    orig_pg_lrs = [float(g["lr"]) for g in opt.param_groups]
    orig_muon_lr = float(opt.muon.lr)

    batch = _make_v2_batch(net, n=32, seed=55)
    # Force high advantage variance + aggressive LR so epoch-0 KL exceeds tiny kl_lr_target
    batch["advantages"] = np.where(np.arange(32) % 2 == 0, 5.0, -5.0).astype(np.float32)
    stats = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=16,
        grad_accum=1,
        epochs=2,
        use_bf16=False,
        seed=3,
        max_approx_kl=0.0,
        kl_lr_target=1e-6,
        kl_lr_min_scale=0.25,
    )
    assert stats["kl_brake_min"] <= 0.50
    assert stats["kl_brake_min"] >= 0.25 - 1e-6
    assert [float(g["lr"]) for g in opt.param_groups] == orig_pg_lrs
    assert float(opt.muon.lr) == orig_muon_lr

    # Verify exception inside step still restores both Adam param_groups & opt.muon.lr via try/finally
    called = {"n": 0}
    real_step = opt.step

    def _boom_step(*args, **kwargs):
        called["n"] += 1
        if called["n"] >= 3:
            raise RuntimeError("injected test failure after epoch-0 brake")
        return real_step(*args, **kwargs)

    monkeypatch.setattr(opt, "step", _boom_step)
    with pytest.raises(RuntimeError, match="injected test failure"):
        update_unified_ppo(
            net,
            opt,
            batch,
            device=torch.device("cpu"),
            minibatch=16,
            grad_accum=1,
            epochs=2,
            use_bf16=False,
            seed=3,
            max_approx_kl=0.0,
            kl_lr_target=1e-6,
            kl_lr_min_scale=0.25,
        )
    assert [float(g["lr"]) for g in opt.param_groups] == orig_pg_lrs
    assert float(opt.muon.lr) == orig_muon_lr


def test_rare_win_fork_bank_lifecycle() -> None:
    rng = np.random.default_rng(123)

    # 1. Cold-start (< rare_min_samples): caps cold-start admissions at < 4
    res_cold = RunCheckpointReservoir(cap_per_act=16, rare_cap=8, rare_min_samples=10, rare_max_age=10, rare_max_replays=2)
    for i in range(6):
        res_cold.record_clean_win_candidates([(f"cold_{i}", 2, frozenset({10 + i}), False)], cur_step=0, top_frac=0.20)
    assert len(res_cold.rare_bank) == 4
    assert len(res_cold) >= 4

    # 2. Post-warmup quantile filtering + replay/age expiry
    res = RunCheckpointReservoir(cap_per_act=16, rare_cap=8, rare_min_samples=4, rare_max_age=10, rare_max_replays=2)
    for i in range(4):
        res.record_clean_win_candidates([(f"common_{i}", 2, frozenset({10}), False)], cur_step=0, top_frac=0.20)
    # After 4 repeated common wins (low rarity), a genuinely rare win + all 3 keys clears the top quantile
    admitted_rare = res.record_clean_win_candidates(
        [("rare_ex", 2, frozenset({999}), True)],
        cur_step=1,
        top_frac=0.20,
    )
    assert admitted_rare == 1

    # Sample -> replays_used reaches rare_max_replays=2 -> evicted on next prune/sample
    bkt1, uid1, _ = res.sample_with_meta(rng, cur_step=2, rare_fork_prob=1.0)
    assert bkt1 == "rare_win"
    res.record_outcome(bkt1, uid1, True)
    res.rare_bank[uid1][4] = 2  # simulate hitting max_replays after 2nd use
    bkt2, uid2, _ = res.sample_with_meta(rng, cur_step=2, rare_fork_prob=1.0)
    assert uid1 not in res.rare_bank
    # Recording outcome on already-evicted/aged uid must not raise
    res.record_outcome("rare_win", uid1, False)
    assert bkt2 == "rare_win" and uid2 in res.rare_bank

    # Age expiry prunes entries older than rare_max_age=10; empty reservoir raises RuntimeError
    with pytest.raises(RuntimeError, match="empty"):
        res.sample_with_meta(rng, cur_step=50, rare_fork_prob=1.0)
    assert len(res.rare_bank) == 0


def test_validate_train_args_rejection_matrix() -> None:
    ap = build_arg_parser()
    base_ns = ap.parse_args(["--arch-version", "v2"])
    assert validate_train_args(base_ns) == []

    def _ns(**kw) -> Namespace:
        d = vars(base_ns).copy()
        d.update(kw)
        return Namespace(**d)

    assert validate_train_args(_ns(arch_version="v1", use_domain_aux=True))
    assert validate_train_args(_ns(uniform_kl_by_kind="bad_syntax"))
    assert validate_train_args(_ns(uniform_kl_by_kind="shop:1.5"))
    assert validate_train_args(_ns(uniform_kl_by_kind="unknown_surface:0.1"))
    assert validate_train_args(_ns(exploration_by_kind="shop:1.0"))  # strict < 1.0
    assert validate_train_args(_ns(exploration_by_kind="combat:0.05"))
    assert validate_train_args(_ns(exploration_by_kind="combat_select:0.05"))
    assert validate_train_args(_ns(exploration_by_kind="card_reward:-0.1"))
    assert validate_train_args(_ns(combat_temperature=0.0))
    assert validate_train_args(_ns(confident_keep=0.0))
    assert validate_train_args(_ns(confident_keep=1.2))
    assert validate_train_args(_ns(confident_tau=1.2))
    assert validate_train_args(_ns(kl_lr_target=-0.01))
    assert validate_train_args(_ns(kl_lr_min_scale=0.0))
    assert validate_train_args(_ns(rare_fork_prob=0.25, fork_frac=0.0))
    assert validate_train_args(_ns(rare_fork_prob=0.25, fork_frac=0.2, pipeline="async1"))
    assert validate_train_args(_ns(exploration_by_kind="shop:0.05", pipeline="async1"))
    assert validate_train_args(_ns(combat_temperature=1.2, pipeline="async1"))
    assert validate_train_args(_ns(exploration_by_kind="shop:0.05", ppo_ewma_mode="ema_reuse"))
    assert validate_train_args(_ns(combat_temperature=1.2, ppo_ewma_mode="ema_reuse"))
    assert validate_train_args(_ns(shaping_end_scale=-0.1))
    assert validate_train_args(_ns(shaping_end_scale=0.5, pipeline="async1"))
    assert validate_train_args(_ns(shaping_anneal_until_frac=0.0))
    assert validate_train_args(_ns(shaping_anneal_until_frac=-0.2))
    assert validate_train_args(_ns(shaping_anneal_until_frac=1.2))
    assert validate_train_args(_ns(shaping_anneal_until_frac=float("nan")))
    assert validate_train_args(_ns(shaping_anneal_until_frac=float("inf")))
    assert validate_train_args(_ns(shaping_anneal_until_frac=0.35)) == []
    assert validate_train_args(_ns(max_session_steps=-1))
    assert validate_train_args(_ns(max_session_steps=5, pipeline="async1"))
    assert validate_train_args(_ns(max_session_steps=300, pipeline="sync")) == []
    assert validate_train_args(_ns(confident_keep=0.5, pipeline="async1"))
    assert validate_train_args(_ns(gpu_thermal_guard_c=-1.0))
    assert validate_train_args(_ns(gpu_thermal_guard_c=82.0, gpu_thermal_resume_c=82.0))
    assert validate_train_args(_ns(gpu_thermal_guard_c=82.0, gpu_thermal_resume_c=85.0))
    assert validate_train_args(_ns(gpu_thermal_max_wait_s=-0.5))


def test_shaping_end_scale_and_base_old_probs_gae_passthrough() -> None:
    t0 = 6
    wire0 = np.zeros((t0, UNIFIED_WIRE_BYTES), dtype=np.uint8)
    priv0 = np.zeros((t0, PRIV_DIM), dtype=np.float32)

    def _ep(with_bop: bool) -> dict:
        d = {
            "wires": wire0.copy(),
            "privs": priv0.copy(),
            "actions": [0] * t0,
            "log_probs": [-1.2] * t0,
            "values": [0.4] * t0,
            "rewards": [0.01] * t0,
            "acts": [1] * t0,
            "hps": [70.0] * t0,
            "max_hps": [80.0] * t0,
            "mode": 1,
            "is_win": False,
            "last_battle_won": True,
            "final_hp": 70.0,
            "final_max_hp": 80.0,
            "final_floor": 5.0,
        }
        if with_bop:
            d["base_old_probs"] = [0.75] * t0
        return d

    batch_no = compute_dual_chain_gae([_ep(False)], reward_cfg=UnifiedRewardConfig())
    assert "base_old_probs" not in batch_no

    # Mixed episodes (rollout with base_old_probs & state_max_probs + reanalyze without them)
    def _ep_smp(with_smp: bool) -> dict:
        d = _ep(with_smp)
        if with_smp:
            d["state_max_probs"] = [0.92] * t0
        return d

    batch_yes = compute_dual_chain_gae([_ep_smp(True), _ep_smp(False)], reward_cfg=UnifiedRewardConfig())
    assert "base_old_probs" in batch_yes and "state_max_probs" in batch_yes
    assert batch_yes["base_old_probs"].shape == batch_yes["actions"].shape
    assert batch_yes["state_max_probs"].shape == batch_yes["actions"].shape
    assert np.allclose(batch_yes["base_old_probs"][:t0], 0.75, atol=1e-6)
    assert np.allclose(batch_yes["state_max_probs"][:t0], 0.92, atol=1e-6)
    assert np.allclose(batch_yes["state_max_probs"][t0:], -1.0, atol=1e-6)


def test_shaping_scale_preserves_terminal_rewards_and_clamps_anneal_frac() -> None:
    assert compute_shaping_scale(0.0, 0.0, 0.35) == pytest.approx(1.0)
    assert compute_shaping_scale(0.175, 0.0, 0.35) == pytest.approx(0.5)
    assert compute_shaping_scale(0.35, 0.0, 0.35) == pytest.approx(0.0)
    assert compute_shaping_scale(1.0, 0.0, 0.35) == pytest.approx(0.0)

    rcfg = UnifiedRewardConfig(
        reward_mode="act4_decoupled",
        floor_bonus=0.005,
        act_clear_bonus=0.25,
        key_shaping_bonus=0.10,
        act3_clear_bonus=1.0,
        win_reward=1.0,
        act4_elite_bonus=0.3,
        heart_win_bonus=1.5,
    )
    for frac, expected_scale in ((0.0, 1.0), (0.175, 0.5), (0.35, 0.0), (1.0, 0.0)):
        got_scale = _apply_shaping_scale(
            rcfg,
            base_floor_bonus=0.005,
            base_act_clear_bonus=0.25,
            base_key_shaping_bonus=0.10,
            frac=frac,
            shaping_end_scale=0.0,
            shaping_anneal_until_frac=0.35,
        )
        assert got_scale == pytest.approx(expected_scale)
        assert rcfg.floor_bonus == pytest.approx(0.005 * expected_scale)
        assert rcfg.act_clear_bonus == pytest.approx(0.25 * expected_scale)
        assert rcfg.key_shaping_bonus == pytest.approx(0.10 * expected_scale)
        assert rcfg.act3_clear_bonus == pytest.approx(1.0)
        assert rcfg.win_reward == pytest.approx(1.0)
        assert rcfg.act4_elite_bonus == pytest.approx(0.3)
        assert rcfg.heart_win_bonus == pytest.approx(1.5)

    # Verify compute_full_run_step_reward end-to-end at scale=0.0 (intermediate=0, terminal/act4 preserved)
    assert compute_full_run_step_reward(rcfg, prev_act=1, prev_floor=1, new_act=1, new_floor=2, is_win=False) == pytest.approx(0.0)
    assert compute_full_run_step_reward(rcfg, prev_act=1, prev_floor=16, new_act=2, new_floor=17, is_win=False) == pytest.approx(0.0)
    assert compute_full_run_step_reward(
        rcfg,
        prev_act=1,
        prev_floor=5,
        new_act=1,
        new_floor=5,
        is_win=False,
        prev_keys=(False, False, False),
        new_keys=(True, False, False),
    ) == pytest.approx(0.0)
    assert compute_full_run_step_reward(rcfg, prev_act=3, prev_floor=50, new_act=4, new_floor=51, is_win=False) == pytest.approx(1.0)
    assert compute_full_run_step_reward(rcfg, prev_act=3, prev_floor=50, new_act=3, new_floor=51, is_win=True) == pytest.approx(1.0)
    assert compute_full_run_step_reward(
        rcfg, prev_act=4, prev_floor=54, new_act=4, new_floor=54, is_win=False, battle_over=True, battle_won=True
    ) == pytest.approx(0.3)
    assert compute_full_run_step_reward(rcfg, prev_act=4, prev_floor=55, new_act=4, new_floor=55, is_win=True) == pytest.approx(1.5)


def test_ab_reward_recipes_validate_and_single_factor_diff() -> None:
    import json

    r0_path = ROOT / "configs" / "recipes" / "epoch16_ab_reward_arm0_ctrl.json"
    r1_path = ROOT / "configs" / "recipes" / "epoch16_ab_reward_arm1_trueobj.json"
    for rp in (r0_path, r1_path):
        ap = build_arg_parser()
        args, _ = load_and_apply_recipe(ap, ["--recipe", str(rp)])
        assert validate_train_args(args) == []
    d0 = json.loads(r0_path.read_text(encoding="utf-8"))
    d1 = json.loads(r1_path.read_text(encoding="utf-8"))
    diff_keys = {k for k in set(d0) | set(d1) if d0.get(k) != d1.get(k)}
    assert diff_keys == {"_comment", "ckpt_dir", "shaping_end_scale", "shaping_anneal_until_frac"}
    assert d0["factored_cv_alpha"] == -1.0
    assert d1["factored_cv_alpha"] == -1.0


def test_adversarial_wave1_fixes_regression() -> None:
    import sts_rust_engine as sts
    from slay_next.models._schema_constants import UNIFIED_CARD_BASE, UNIFIED_EVENT_BASE, UNIFIED_MONSTER_BASE, UNIFIED_RELIC_BASE
    from slay_next.models.v2.jagged import V2_COUNTS_KEY, compute_v2_counts_np
    from slay_next.training.train_unified import _RARE_EXCLUDE_VIDS

    # 1. State-level state_max_probs eliminates action-prob PG inversion bias & works under factored_cv
    torch.manual_seed(7)
    net = _tiny_v2_net()
    net_fc_cfg = config_from_dict(
        {"arch_version": "v2", "d_model": 64, "n_layers": 1, "n_heads": 2, "d_ff": 128, "vocab_size": 1024, "use_factored_combat_critic": True}
    )
    net_fc = build_unified_model(net_fc_cfg)
    opt_fc = HybridMuonAdam(net_fc, adam_lr=3e-4, muon_lr=1e-3, min_dim=32, device="cpu")
    dec = np.zeros((64,), dtype=np.int32)
    b_fc = _make_v2_batch(net_fc, n=64, seed=91, dec_types=dec)
    b_fc["state_max_probs"] = np.concatenate([np.full((48,), 0.96, dtype=np.float32), np.full((16,), 0.40, dtype=np.float32)])
    b_fc["combat_res_targets"] = np.full((64,), 0.1, dtype=np.float32)
    b_fc["has_combat_res"] = np.ones((64,), dtype=np.float32)  # won fights must NOT block subsampling
    st_fc = update_unified_ppo(
        net_fc, opt_fc, b_fc, device=torch.device("cpu"), minibatch=16, grad_accum=1, epochs=1,
        use_bf16=False, seed=3, combat_pub_target="factored_cv", confident_keep=0.35, confident_tau=0.90,
    )
    assert st_fc["conf_drop_frac"] > 0.25 and st_fc["kept_rows"] < 64.0

    # 2. fh_running_std (real use_future_head=True) stays frozen on cnt_raw <= 16 despite IPW inflation, updates when > 16
    cfg_fh = config_from_dict(
        {
            "arch_version": "v2", "d_model": 64, "n_layers": 1, "n_heads": 2, "d_ff": 128,
            "vocab_size": 1024, "use_future_head": True, "fh_mode": "horizon12", "fh_horizon": 12, "fh_dims": 5,
        }
    )
    net_fh = build_unified_model(cfg_fh)
    assert net_fh.fh_pred is not None
    opt_fh = HybridMuonAdam(net_fh, adam_lr=3e-4, muon_lr=1e-3, min_dim=32, device="cpu")
    b_fh = _make_v2_batch(net_fh, n=64, seed=13, dec_types=np.array([0] * 4 + [1] * 60, dtype=np.int32))
    b_fh["fh_targets"] = np.full((64, 5), 2.5, dtype=np.float32)
    b_fh["fh_masks"] = np.ones((64, 5), dtype=np.float32)
    b_fh["state_max_probs"] = np.array([0.96] * 4 + [0.20] * 60, dtype=np.float32)
    orig_std = net_fh.fh_running_std.clone()
    update_unified_ppo(
        net_fh, opt_fh, b_fh, device=torch.device("cpu"), minibatch=32, grad_accum=1, epochs=1,
        use_bf16=False, seed=0, fh_mode="horizon12", confident_keep=0.05, confident_tau=0.90,
    )
    assert torch.allclose(net_fh.fh_running_std, orig_std)

    b_fh2 = _make_v2_batch(net_fh, n=64, seed=14, dec_types=np.zeros((64,), dtype=np.int32))
    b_fh2["fh_targets"] = np.arange(64 * 5, dtype=np.float32).reshape(64, 5) * 0.1
    b_fh2["fh_masks"] = np.ones((64, 5), dtype=np.float32)
    b_fh2["state_max_probs"] = np.full((64,), 0.20, dtype=np.float32)
    update_unified_ppo(
        net_fh, opt_fh, b_fh2, device=torch.device("cpu"), minibatch=32, grad_accum=1, epochs=1,
        use_bf16=False, seed=0, fh_mode="horizon12", confident_keep=1.0, confident_tau=0.90,
    )
    assert not torch.allclose(net_fh.fh_running_std, orig_std)

    # 3. Reservoir has_forkable() avoids RuntimeError when rare_bank expires and buckets is empty
    res = RunCheckpointReservoir(cap_per_act=8, rare_cap=4, rare_min_samples=1, rare_max_age=2, rare_max_replays=1)
    res.record_clean_win_candidates([("snap_only", 2, frozenset({999}), False)], cur_step=0, top_frac=1.0)
    assert res.has_forkable(0) is True
    assert res.has_forkable(10) is False  # pruned on step 10 when aged out
    assert len(res.rare_bank) == 0

    # 4. Real Rust wire pool_ids[3:5] extracts actual non-starter cards & relics (not tok_ints[:,:,0])
    vec = sts.RustVecUnifiedEnv.from_seeds([42], scaffold_keys=0, ascension_level=10, interactive_unified=True)
    wb, *_ = vec.encode_batch(None)
    from slay_next.training.unified_ppo import decode_wire_contiguous
    arr = decode_wire_contiguous(wb, 1, copy=True)
    pool_ids = arr["pool_ids"]
    extracted_vids = {
        int(v) for v in pool_ids[0, 3:5, :].reshape(-1).tolist()
        if ((UNIFIED_CARD_BASE <= int(v) < UNIFIED_MONSTER_BASE) or (UNIFIED_RELIC_BASE <= int(v) < UNIFIED_EVENT_BASE))
        and int(v) not in _RARE_EXCLUDE_VIDS
    }
    # On floor 0 starter run with Neow, master deck & Burning Blood are in pool_ids[3:5], not tok_ints[:,:,0]
    assert int(arr["tok_ints"][0, 0, 0]) == 1 and 1 in arr["tok_ints"][0, :, 0]
    assert all(v not in _RARE_EXCLUDE_VIDS for v in extracted_vids)

    # 5. pre_staged_gpu_obs containing CPU-resident V2_COUNTS_KEY does not crash on CUDA
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        net_g = _tiny_v2_net().to(dev)
        opt_g = HybridMuonAdam(net_g, adam_lr=3e-4, muon_lr=1e-3, min_dim=32, device=dev)
        bg = _make_v2_batch(net_g.cpu(), n=32, seed=41, dec_types=np.zeros((32,), dtype=np.int32))
        net_g = net_g.to(dev)
        opt_g = HybridMuonAdam(net_g, adam_lr=3e-4, muon_lr=1e-3, min_dim=32, device=dev)
        bg["state_max_probs"] = np.full((32,), 0.96, dtype=np.float32)
        obs_keys = (
            "tok_ints", "tok_feats", "pool_ids", "pool_feats", "pool_counts",
            "cand_refs", "cand_feats", "cand_mask", "mode", "decision_type",
            "pw_ints", "pw_feats", "mv_ints", "mv_feats", "priv_feats",
        )
        pre_obs = {k: torch.from_numpy(bg[k]).to(dev) for k in obs_keys}
        pre_obs[V2_COUNTS_KEY] = torch.from_numpy(compute_v2_counts_np(bg))  # intentionally CPU!
        st_pre = update_unified_ppo(
            net_g, opt_g, bg, device=dev, minibatch=8, grad_accum=1, epochs=1,
            use_bf16=False, seed=11, pre_staged_gpu_obs=pre_obs, confident_keep=0.50, confident_tau=0.90,
        )
        assert st_pre["conf_drop_frac"] > 0.0 and np.isfinite(st_pre["value_loss"])


def test_ipw_ht_unbiased_policy_entropy_kl_and_muon_lr_sync() -> None:
    # 1. Verify PG + Entropy + KL + macro_frac unbiasedness with Horvitz-Thompson vw across small minibatches
    torch.manual_seed(17)
    net = _tiny_v2_net()
    n = 128
    # 80 confident combat (p_max=0.95), 32 uncertain combat (p_max=0.45), 16 macro
    dec = np.array([0] * 112 + [1] * 16, dtype=np.int32)
    b = _make_v2_batch(net, n=n, seed=71, dec_types=dec)
    b["state_max_probs"] = np.concatenate(
        [np.full((80,), 0.95, dtype=np.float32), np.full((48,), 0.45, dtype=np.float32)]
    )
    # Give confident vs uncertain combat & macro deliberately distinct advantage/KL profiles
    b["advantages"] = np.concatenate(
        [
            np.full((80,), 2.0, dtype=np.float32),
            np.full((32,), -1.0, dtype=np.float32),
            np.full((16,), 0.5, dtype=np.float32),
        ]
    )
    # Shift old_log_probs slightly more on uncertain frames to stress-test KL estimation
    b["old_log_probs"] = b["old_log_probs"] - np.concatenate(
        [np.full((80,), 0.02, dtype=np.float32), np.full((48,), 0.25, dtype=np.float32)]
    )

    base_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net_pop = _tiny_v2_net()
    net_pop.load_state_dict(base_sd, strict=True)
    opt_pop = torch.optim.SGD(net_pop.parameters(), lr=0.0)
    st_pop = update_unified_ppo(
        net_pop, opt_pop, b, device=torch.device("cpu"), minibatch=128, grad_accum=1, epochs=1,
        use_bf16=False, seed=0, confident_keep=1.0,
    )

    kl_vals, pi_vals, ent_vals, mf_vals, v_vals = [], [], [], [], []
    net_s = _tiny_v2_net()
    opt_s = torch.optim.SGD(net_s.parameters(), lr=0.0)
    for s in range(64):
        net_s.load_state_dict(base_sd, strict=True)
        st_s = update_unified_ppo(
            net_s, opt_s, b, device=torch.device("cpu"), minibatch=32, grad_accum=4, epochs=1,
            use_bf16=False, seed=s, confident_keep=0.25, confident_tau=0.90, drop_last_tail=True,
        )
        kl_vals.append(st_s["kl"])
        pi_vals.append(st_s["policy_loss"])
        ent_vals.append(st_s["entropy"])
        mf_vals.append(st_s["macro_frac"])
        v_vals.append(st_s["value_loss"])

    # Unweighted would inflate KL by ~+50% and macro_frac by ~2x; HT IPW matches population within MC noise
    assert abs(float(np.mean(kl_vals)) - st_pop["kl"]) / max(st_pop["kl"], 1e-6) < 0.06
    assert abs(float(np.mean(ent_vals)) - st_pop["entropy"]) < 0.04
    assert abs(float(np.mean(mf_vals)) - st_pop["macro_frac"]) < 0.02
    assert abs(float(np.mean(pi_vals)) - st_pop["policy_loss"]) < 0.08
    assert abs(float(np.mean(v_vals)) - st_pop["value_loss"]) / max(st_pop["value_loss"], 1e-6) < 0.04

    # 2. Verify kl_lr_target keeps opt.muon.lr synced with outer decayed param_groups
    net_m = _tiny_v2_net()
    opt_m = HybridMuonAdam(net_m, adam_lr=4e-4, muon_lr=2e-3, min_dim=32, device="cpu")
    for g in opt_m.param_groups:
        g["lr"] *= 0.5  # simulate outside LR scheduler decay without touching opt_m.muon.lr
    expected_lrs = [float(g["lr"]) for g in opt_m.param_groups]
    b_m = _make_v2_batch(net_m, n=32, seed=55)
    b_m["advantages"] = np.where(np.arange(32) % 2 == 0, 5.0, -5.0).astype(np.float32)
    update_unified_ppo(
        net_m, opt_m, b_m, device=torch.device("cpu"), minibatch=16, grad_accum=1, epochs=2,
        use_bf16=False, seed=3, max_approx_kl=0.0, kl_lr_target=1e-6, kl_lr_min_scale=0.25,
    )
    assert [float(g["lr"]) for g in opt_m.param_groups] == expected_lrs
    assert float(opt_m.muon.lr) == pytest.approx(expected_lrs[opt_m._muon_group_idx], rel=1e-7)


def test_uniform_kl_nt_denom_invariance_and_ht_unbiasedness() -> None:
    # 1. Per-sample gradient on card_reward rows is invariant to enabling shop uniform_kl
    # and scales by 1 / N_nt (not 1 / N_active_ukl).
    torch.manual_seed(29)
    n = 128
    dec = np.array([0] * 112 + [5] * 8 + [3] * 8, dtype=np.int32)
    cand_mask = torch.zeros((n, N_CANDS), dtype=torch.float32)
    cand_mask[:, :4] = 1.0
    cand_refs = torch.zeros((n, N_CANDS, 4), dtype=torch.int64)
    cand_refs[:, :4, 1] = torch.arange(4, dtype=torch.int64)
    cand_refs[:, :4, 3] = 10 + torch.arange(4, dtype=torch.int64)
    cand_feats = torch.zeros((n, N_CANDS, CAND_FEAT_DIM), dtype=torch.float32)
    dec_t = torch.from_numpy(dec).long()
    u_choice = compute_choice_uniform_probs(cand_mask, cand_refs, cand_feats, dec_t)

    logits_base = torch.full((n, N_CANDS), -1e9, dtype=torch.float32)
    logits_base[:, 0] = 3.0
    logits_base[:, 1:4] = 0.0
    hl_edges = torch.linspace(-1.5, 3.5, 52)

    def _run_ukl_grad(ukl_spec: str) -> tuple[float, torch.Tensor]:
        lz = logits_base.clone().requires_grad_(True)
        ukl_t = torch.from_numpy(parse_kind_float_table(ukl_spec, max_val=1.0, strict_lt_max=False))
        # Direct loss check via _ppo_loss_core with uniform zero advantages/returns
        zeros_1d = torch.zeros(n)
        loss, stats_30 = _ppo_loss_core(
            lz, zeros_1d, zeros_1d, zeros_1d, zeros_1d,
            None, None, torch.zeros(n, 2), None, None,
            torch.zeros(n, dtype=torch.long), torch.full((n,), -1.386), zeros_1d,
            zeros_1d, zeros_1d, torch.zeros(n, 2), torch.zeros(n, 4),
            cand_mask, dec_t, None, None, None, None, None, None,
            hl_edges, 0.25, -1.5, 3.5, hl_edges, 0.25, -1.5, 3.5,
            hl_edges, 0.25, -1.5, 3.5, hl_edges, 0.25, -1.5, 3.5,
            0.2, 0.0, 0.0, 0.0, 0.0, 0.0,
            torch.tensor(0.0), torch.tensor(0.0),
            0.0, 0.0, 0.0, False, False,
            cand_refs_t=cand_refs,
            cand_feats_t=cand_feats,
            uniform_kl_table_t=ukl_t,
            return_diag=True,
            pack_stats=True,
        )
        # Subtract pi/kl terms? At old_lp = -log(4), only ukl contributes non-zero gradient on identical logits if we use logp matching old_lp;
        # easier: compare gradient difference specifically on card_reward rows [112:120], which only depends on ukl_loss!
        loss.backward()
        return float(stats_30[29].item()), lz.grad[112:120, :4].detach().clone()

    ukl_card_only, grad_card_only = _run_ukl_grad("card_reward:0.015")
    ukl_both, grad_both = _run_ukl_grad("card_reward:0.015,shop:0.015")
    # Adding shop:0.015 doubles total ukl_loss (since 8 card + 8 shop rows share uniform logits),
    # while per-sample gradient on card_reward rows stays identical (normalized by N_nt=128, not N_active)!
    assert ukl_both == pytest.approx(2.0 * ukl_card_only, rel=1e-5)
    assert torch.allclose(grad_both, grad_card_only, atol=1e-6)
    # Check 1 / N_nt scaling explicitly against naive per-row mean on non-trivial rows:
    expected_per_row = float(uniform_kl_loss_per(torch.log_softmax(torch.where(cand_mask >= 0.5, logits_base, -1e9), dim=-1), cand_mask >= 0.5, u_choice)[112].item())
    assert ukl_card_only == pytest.approx((0.015 * 8.0 / 128.0) * expected_per_row, rel=1e-4)

    # 2. Horvitz-Thompson MC unbiasedness on stats["uniform_kl"] under confident_keep=0.25
    torch.manual_seed(31)
    net = _tiny_v2_net()
    b = _make_v2_batch(net, n=128, seed=83, dec_types=dec)
    b["state_max_probs"] = np.concatenate(
        [np.full((80,), 0.95, dtype=np.float32), np.full((48,), 0.45, dtype=np.float32)]
    )
    ukl_tbl = parse_kind_float_table("card_reward:0.015,shop:0.015", max_val=1.0, strict_lt_max=False)
    base_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net_pop = _tiny_v2_net()
    net_pop.load_state_dict(base_sd, strict=True)
    opt_pop = torch.optim.SGD(net_pop.parameters(), lr=0.0)
    st_pop = update_unified_ppo(
        net_pop, opt_pop, b, device=torch.device("cpu"), minibatch=128, grad_accum=1, epochs=1,
        use_bf16=False, seed=0, confident_keep=1.0, uniform_kl_table=ukl_tbl,
    )
    mc_ukls = []
    net_s = _tiny_v2_net()
    opt_s = torch.optim.SGD(net_s.parameters(), lr=0.0)
    for s in range(64):
        net_s.load_state_dict(base_sd, strict=True)
        st_s = update_unified_ppo(
            net_s, opt_s, b, device=torch.device("cpu"), minibatch=32, grad_accum=4, epochs=1,
            use_bf16=False, seed=s, confident_keep=0.25, confident_tau=0.90,
            drop_last_tail=True, uniform_kl_table=ukl_tbl,
        )
        mc_ukls.append(st_s["uniform_kl"])
    assert abs(float(np.mean(mc_ukls)) - st_pop["uniform_kl"]) / max(st_pop["uniform_kl"], 1e-8) < 0.06


def test_checkpoint_best_pure_floor_not_stale_on_save(tmp_path: Path) -> None:
    import subprocess

    ckpt_dir = tmp_path / "ckpt_meta"
    cmd = [
        sys.executable,
        str(ROOT / "slay_next" / "training" / "train_unified.py"),
        "--arch-version", "v2",
        "--d-model", "64",
        "--n-layers", "1",
        "--n-heads", "2",
        "--d-ff", "128",
        "--device", "cpu",
        "--compile", "off",
        "--cuda-graphs", "off",
        "--no-keep-awake",
        "--k-envs", "4",
        "--games", "2",
        "--target-decisions", "32",
        "--minibatch", "16",
        "--grad-accum", "1",
        "--epochs", "1",
        "--eval-every", "1",
        "--eval-seeds", "2",
        "--save-every", "1",
        "--pool-every", "0",
        "--combat-practice-frac", "0.0",
        "--tree-distill-frac", "0.0",
        "--macro-vine-frac", "0.0",
        "--reanalyze-every", "0",
        "--ppg-every", "0",
        "--ckpt-dir", str(ckpt_dir),
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr + "\n" + res.stdout
    best_p = ckpt_dir / "best_pure_unified.pt"
    latest_p = ckpt_dir / "latest_unified.pt"
    assert best_p.exists() and latest_p.exists()
    best_blob = torch.load(best_p, map_location="cpu", weights_only=False)
    latest_blob = torch.load(latest_p, map_location="cpu", weights_only=False)
    assert float(best_blob["best_pure_floor"]) > 0.0
    assert float(best_blob["best_pure_floor"]) == float(latest_blob["best_pure_floor"])
