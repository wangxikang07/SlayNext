"""Parity & invariant tests for the strictly-lossless training speedup changes."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from scripts.gpu_infer_server import GpuInferServer, infer_wire_tcp
from slay_next.models.triton_kernels import (
    TRITON_AVAILABLE,
    triton_pool_csr_mean,
    triton_proto_csr_attn,
)
from slay_next.models.unified_net import (
    UnifiedConfig,
    UnifiedNet,
    UnifiedOnnxWrapper,
)
from slay_next.training.muon import HybridMuonAdam
from slay_next.training.unified_ppo import (
    EMAModel,
    PRIV_DIM,
    UNIFIED_WIRE_BYTES,
    PinnedWireStaging,
    _WIRE_DTYPE,
    _ppo_loss_core,
    decode_wire_contiguous,
    update_unified_ppo,
)


def _make_dummy_tensors(B: int = 8, device: torch.device | str = "cpu", seed: int = 202611) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    tok_ints = np.zeros((B, 36, 4), dtype=np.int64)
    tok_feats = np.zeros((B, 36, 32), dtype=np.float32)
    pool_ids = np.zeros((B, 5, 48), dtype=np.int64)
    pool_feats = np.zeros((B, 5, 48, 4), dtype=np.float32)
    pool_counts = np.zeros((B, 5), dtype=np.float32)
    cand_refs = np.full((B, 76, 4), -1, dtype=np.int64)
    cand_feats = np.zeros((B, 76, 16), dtype=np.float32)
    cand_mask = np.zeros((B, 76), dtype=np.float32)
    mode = np.ones((B,), dtype=np.int64)
    dec = np.array([0 if i % 3 == 0 else (3 if i % 3 == 1 else 5) for i in range(B)], dtype=np.int64)
    priv = rng.normal(0.0, 0.3, size=(B, PRIV_DIM)).astype(np.float32)

    for b in range(B):
        tok_ints[b, 0] = [1, 744, 0, 0]
        tok_ints[b, 1] = [2, 0, 0, 0]
        tok_feats[b, 0, 0] = float(rng.uniform(0.3, 1.0))
        tok_feats[b, 1, 16] = float((b * 3) % 21) / 20.0
        if dec[b] == 0:
            for h in range(5):
                tok_ints[b, 2 + h] = [3, 1 + h, h, 0]
            tok_ints[b, 12] = [4, 400, 0, 1]
            for c in range(6):
                cand_mask[b, c] = 1.0
                cand_refs[b, c] = [c, 2 + min(c, 4), 12, 1 + c]
                cand_feats[b, c, 0] = float(rng.uniform(-0.5, 0.5))
            cand_mask[b, 75] = 1.0
            cand_refs[b, 75] = [75, -1, -1, 760]
        else:
            for i in range(6):
                slot = 29 + i
                tok_ints[b, slot] = [7, 10 + i, i, i % 2]
                tok_feats[b, slot, 0] = 0.15 * (i + 1)
                cand_mask[b, i] = 1.0
                cand_refs[b, i] = [i, slot, -1, 10 + i]
                cand_feats[b, i, 0] = float(rng.uniform(-0.5, 0.5))
        # Boundary pool sizes: 0 (when b % 4 == 3), 1 (b % 4 == 0), 7 (b % 4 == 1), 48 (b % 4 == 2)
        if b % 4 != 3:
            n_deck = 1 if b % 4 == 0 else (7 if b % 4 == 1 else 48)
            pool_ids[b, 3, :n_deck] = rng.integers(1, 200, size=n_deck)
            pool_feats[b, 3, :n_deck, :] = rng.uniform(-0.5, 0.5, size=(n_deck, 4)).astype(np.float32)
            pool_counts[b, 3] = float(n_deck)
            n_rel = 1 + (b % 5)
            pool_ids[b, 4, :n_rel] = rng.integers(480, 560, size=n_rel)
            pool_feats[b, 4, :n_rel, :] = rng.uniform(-0.5, 0.5, size=(n_rel, 4)).astype(np.float32)
            pool_counts[b, 4] = float(n_rel)

    dev = torch.device(device)
    return {
        "tok_ints": torch.from_numpy(tok_ints).to(dev),
        "tok_feats": torch.from_numpy(tok_feats).to(dev),
        "pool_ids": torch.from_numpy(pool_ids).to(dev),
        "pool_feats": torch.from_numpy(pool_feats).to(dev),
        "pool_counts": torch.from_numpy(pool_counts).to(dev),
        "cand_refs": torch.from_numpy(cand_refs).to(dev),
        "cand_feats": torch.from_numpy(cand_feats).to(dev),
        "cand_mask": torch.from_numpy(cand_mask).to(dev),
        "mode": torch.from_numpy(mode).to(dev),
        "decision_type": torch.from_numpy(dec).to(dev),
        "priv_feats": torch.from_numpy(priv).to(dev),
    }


def _make_wires_and_privs(n: int, seed: int = 99) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = np.zeros((n,), dtype=_WIRE_DTYPE)
    for i in range(n):
        w[i]["tok_ints"][0] = [1, 744, 0, 0]
        w[i]["tok_ints"][1] = [2, 0, 0, 0]
        w[i]["tok_ints"][2] = [3, 10 + (i % 5), 0, 0]
        w[i]["tok_ints"][12] = [4, 380, 0, 0]
        w[i]["tok_feats"][0, 0] = float(rng.uniform(0.3, 1.0))
        w[i]["tok_feats"][1, 16] = float((i * 5) % 21) / 20.0
        n_d = 1 + (i % 6)
        w[i]["pool_ids"][3, :n_d] = rng.integers(1, 200, size=n_d)
        w[i]["pool_counts"][3] = float(n_d)
        w[i]["cand_refs"][0] = [0, 2, 12, 10 + (i % 5)]
        w[i]["cand_refs"][75] = [75, 1, -1, 700]
        w[i]["cand_mask"][0] = 1.0
        w[i]["cand_mask"][75] = 1.0
        w[i]["mode_decision"] = [1, 0 if (i % 2 == 0) else 3]
    wires_u8 = w.view(np.uint8).reshape(n, UNIFIED_WIRE_BYTES).copy()
    privs = rng.normal(0.0, 0.25, size=(n, PRIV_DIM)).astype(np.float32)
    return wires_u8, privs


def test_triton_csr_proto_and_pool_mean_fwd_bwd_parity() -> None:
    """Test 1: Triton CSR pool mean & proto attention match PyTorch across int64/int32, D=384/K=2, & partial offsets."""
    if not (TRITON_AVAILABLE and torch.cuda.is_available()):
        pytest.skip("Requires Linux CUDA + Triton")

    dev = torch.device("cuda")
    torch.manual_seed(202611)
    B, n_pools, S, D, K = 32, 5, 48, 384, 2

    # Construct lengths spanning 0, 1, medium, and full 48
    counts = torch.zeros((n_pools, B), dtype=torch.int64, device=dev)
    for pi in range(n_pools):
        for b in range(B):
            if b % 5 == 0 and pi in (1, 2):
                counts[pi, b] = 0
            elif b % 5 == 1:
                counts[pi, b] = 1
            elif b % 5 == 2:
                counts[pi, b] = 48
            else:
                counts[pi, b] = int((b * 7 + pi * 11) % 23) + 2

    flat_cnt = counts.reshape(-1)
    for off_dt in (torch.int64, torch.int32):
        offsets_5b = torch.zeros((n_pools * B + 1,), dtype=off_dt, device=dev)
        offsets_5b[1:] = torch.cumsum(flat_cnt, dim=0).to(off_dt)
        n_tot = int(offsets_5b[-1].item())

        for dt, tol_f, tol_g in ((torch.float32, 1e-5, 1e-5), (torch.bfloat16, 1.6e-2, 2e-2)):
            x_raw = torch.randn((n_tot, D), device=dev, dtype=dt) * 0.5
            x_tr = x_raw.detach().clone().requires_grad_(True)
            x_rf = x_raw.detach().clone().requires_grad_(True)
            w_out = torch.randn((B, n_pools, D), device=dev, dtype=torch.float32)

            out_tr = triton_pool_csr_mean(x_tr, offsets_5b, B, n_pools)
            (out_tr.float() * w_out).sum().backward()

            out_rf = torch.zeros((B, n_pools, D), device=dev, dtype=dt)
            offs_list = offsets_5b.cpu().tolist()
            for pi in range(n_pools):
                for b in range(B):
                    pb = pi * B + b
                    s0, s1 = offs_list[pb], offs_list[pb + 1]
                    if s1 > s0:
                        out_rf[b, pi] = x_rf[s0:s1].float().mean(dim=0).to(dt)
            (out_rf.float() * w_out).sum().backward()

            assert (out_tr.float() - out_rf.float()).abs().max().item() < tol_f
            assert (x_tr.grad.float() - x_rf.grad.float()).abs().max().item() < tol_g

            # Prototype CSR attention test on deck pool subset (pi == 3) + boundary lengths 0, 1, 48
            deck_cnt = counts[3]
            deck_offs = torch.zeros((B + 1,), dtype=off_dt, device=dev)
            deck_offs[1:] = torch.cumsum(deck_cnt, dim=0).to(off_dt)
            n_d = int(deck_offs[-1].item())
            xd_raw = torch.randn((n_d, D), device=dev, dtype=dt) * 0.5
            sc_raw = torch.randn((n_d, K), device=dev, dtype=dt) * 0.5
            wd_out = torch.randn((B, K, D), device=dev, dtype=torch.float32) * 0.5

            xd_tr = xd_raw.detach().clone().requires_grad_(True)
            sc_tr = sc_raw.detach().clone().requires_grad_(True)
            p_tr = triton_proto_csr_attn(xd_tr, sc_tr, deck_offs)
            (p_tr.float() * wd_out).sum().backward()

            xd_rf = xd_raw.detach().clone().requires_grad_(True)
            sc_rf = sc_raw.detach().clone().requires_grad_(True)
            p_rf = torch.zeros((B, K, D), device=dev, dtype=dt)
            do_list = deck_offs.cpu().tolist()
            for b in range(B):
                s0, s1 = do_list[b], do_list[b + 1]
                if s1 > s0:
                    attn = F.softmax(sc_rf[s0:s1].float(), dim=0)
                    p_rf[b] = torch.einsum("nk,nd->kd", attn, xd_rf[s0:s1].float()).to(dt)
            (p_rf.float() * wd_out).sum().backward()

            assert (p_tr.float() - p_rf.float()).abs().max().item() < tol_f
            assert (xd_tr.grad.float() - xd_rf.grad.float()).abs().max().item() < tol_g
            assert (sc_tr.grad.float() - sc_rf.grad.float()).abs().max().item() < tol_g

    # Partial CSR offsets backward must zero-initialize uncovered rows (no NaN / garbage)
    xp_part = torch.randn((6, D), device=dev, dtype=torch.float32, requires_grad=True)
    off_part = torch.tensor([0, 0, 2, 2, 2, 2], dtype=torch.int64, device=dev)
    triton_pool_csr_mean(xp_part, off_part, 1, 5).sum().backward()
    assert xp_part.grad is not None and torch.isfinite(xp_part.grad).all()
    assert torch.all(xp_part.grad[2:] == 0.0)

    xd_part = torch.randn((5, D), device=dev, dtype=torch.float32, requires_grad=True)
    sc_part = torch.randn((5, 4), device=dev, dtype=torch.float32, requires_grad=True)
    off_dpart = torch.tensor([1, 3], dtype=torch.int64, device=dev)
    triton_proto_csr_attn(xd_part, sc_part, off_dpart).sum().backward()
    assert torch.isfinite(xd_part.grad).all() and torch.all(xd_part.grad[[0, 3, 4]] == 0.0)
    assert torch.isfinite(sc_part.grad).all() and torch.all(sc_part.grad[[0, 3, 4]] == 0.0)

    with pytest.raises(ValueError):
        triton_pool_csr_mean(xp_part, torch.tensor([0, 1], dtype=torch.int64, device=dev), 1, 5)
    with pytest.raises(ValueError):
        triton_proto_csr_attn(xd_part, sc_part[:4], torch.tensor([0, 4], dtype=torch.int64, device=dev))


def test_compute_logits_values_only_res_exact_parity() -> None:
    """Test 2: compute_logits=False, compute_values=False, and only_res=True match full forward & backward."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(17)
    cfg = UnifiedConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_proto_pool=True,
        use_combat_res_head=True,
        use_factored_macro_critic=True,
        hl_mode="calibrated",
    )
    net = UnifiedNet(cfg).to(dev)
    net.train()
    batch = _make_dummy_tensors(B=12, device=dev)

    # Full pass (compute both logits & values & pub_hl & aux)
    net.zero_grad(set_to_none=True)
    out_full = net(batch, hl_detach=False, use_priv=True, compute_aux=True, compute_pub_hl=True)
    loss_val_full = (
        out_full["v_pub_scalar"].sum()
        + out_full["v_priv_scalar"].sum()
        + out_full["pub_hl_logits"].sum()
        + out_full["v_res"].sum()
    )
    loss_val_full.backward()
    grads_val_full = {k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}

    # 1) compute_logits=False
    net.zero_grad(set_to_none=True)
    out_nol = net(batch, hl_detach=False, use_priv=True, compute_aux=True, compute_logits=False, compute_pub_hl=True)
    assert out_nol.get("logits") is None
    for k in ("value", "v_pub", "v_tactical", "v_res", "v_priv_scalar", "v_pub_scalar", "priv_hl_logits", "pub_hl_logits", "factored_macro"):
        assert (out_nol[k] - out_full[k]).abs().max().item() < 1e-6, f"mismatch on {k}"
    (
        out_nol["v_pub_scalar"].sum()
        + out_nol["v_priv_scalar"].sum()
        + out_nol["pub_hl_logits"].sum()
        + out_nol["v_res"].sum()
    ).backward()
    for k, p in net.named_parameters():
        if p.grad is not None or k in grads_val_full:
            g1 = p.grad if p.grad is not None else torch.zeros_like(grads_val_full[k])
            g0 = grads_val_full.get(k, torch.zeros_like(g1))
            assert torch.allclose(g1, g0, rtol=1e-5, atol=1e-6), f"val grad mismatch on {k}: max={(g1 - g0).abs().max().item()}"

    # 2) compute_values=False
    net.zero_grad(set_to_none=True)
    out_full2 = net(batch, hl_detach=True, use_priv=False, compute_aux=False)
    out_full2["logits"].sum().backward()
    grads_pi_full = {k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}

    net.zero_grad(set_to_none=True)
    out_nov = net(batch, hl_detach=True, use_priv=False, compute_aux=False, compute_values=False)
    assert out_nov.get("value") is None and out_nov.get("v_pub") is None
    assert (out_nov["logits"] - out_full2["logits"]).abs().max().item() < 1e-6
    out_nov["logits"].sum().backward()
    for k, p in net.named_parameters():
        if p.grad is not None or k in grads_pi_full:
            g1 = p.grad if p.grad is not None else torch.zeros_like(grads_pi_full[k])
            g0 = grads_pi_full.get(k, torch.zeros_like(g1))
            assert torch.allclose(g1, g0, rtol=1e-5, atol=1e-6), f"logits grad mismatch on {k}: max={(g1 - g0).abs().max().item()}"

    # 3) only_res=True, compute_logits=False
    net.zero_grad(set_to_none=True)
    out_full3 = net(batch, hl_detach=True, use_priv=False, compute_aux=False)
    out_full3["v_res"].sum().backward()
    grads_res_full = {k: p.grad.detach().clone() for k, p in net.named_parameters() if p.grad is not None}

    net.zero_grad(set_to_none=True)
    out_res = net(batch, hl_detach=True, use_priv=False, compute_aux=False, compute_logits=False, only_res=True)
    assert (out_res["v_res"] - out_full3["v_res"]).abs().max().item() < 1e-6
    out_res["v_res"].sum().backward()
    for k, p in net.named_parameters():
        if p.grad is not None or k in grads_res_full:
            g1 = p.grad if p.grad is not None else torch.zeros_like(grads_res_full[k])
            g0 = grads_res_full.get(k, torch.zeros_like(g1))
            assert torch.allclose(g1, g0, rtol=1e-5, atol=1e-6), f"only_res grad mismatch on {k}: max={(g1 - g0).abs().max().item()}"


def test_policy_argmax_and_static_graph_parity_after_inplace_step() -> None:
    """Test 3: PolicyArgmaxGraphInference & StaticGraphInference survive Muon/EMA/hl_beta/pub_hl_beta updates."""
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")

    dev = torch.device("cuda")
    torch.manual_seed(2026)
    cfg = UnifiedConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_proto_pool=True,
        use_combat_res_head=True,
        use_factored_macro_critic=True,
        hl_mode="calibrated",
        pub_value_mode="blend",
    )
    net = UnifiedNet(cfg).to(dev)
    with torch.no_grad():
        net.hl_beta.fill_(0.0)
        net.pub_hl_beta.fill_(0.0)
    ema = EMAModel(net, decay=0.9)
    opt = HybridMuonAdam(net, adam_lr=1e-3, muon_lr=2e-3, min_dim=32, device=dev)

    net.eval()
    net.attach_graph_runners(dev, policy_buckets=(4, 8, 16, 32, 64), infer_buckets=(4, 8, 16, 32, 64))
    p_runner = net._policy_graph_runner
    s_runner = net._infer_graph_runner
    assert p_runner is not None and s_runner is not None
    # Both runners must share the same graph_pool and capture stream
    assert p_runner._cap_stream is s_runner._cap_stream

    # Empty batch b=0 fast-return safety
    empty_b = _make_dummy_tensors(B=0, device=dev, seed=1)
    assert p_runner.run_argmax_list(empty_b, use_bf16=True) == []
    assert p_runner(empty_b, use_bf16=False).numel() == 0
    assert s_runner(empty_b, use_priv=True)["v_priv"].numel() == 0

    def _verify_all(use_bf16: bool) -> None:
        tol = 2e-2 if use_bf16 else 1e-5
        with torch.inference_mode():
            for B in (1, 3, 4, 7, 16, 33, 64, 70):
                batch = _make_dummy_tensors(B=B, device=dev, seed=100 + B)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    ref_pub = net(batch, hl_detach=True, use_priv=False, compute_aux=False)
                    ref_priv = net(batch, hl_detach=True, use_priv=True, compute_aux=False)
                out_pub = s_runner(batch, use_priv=False, use_bf16=use_bf16)
                out_priv = s_runner(batch, use_priv=True, use_bf16=use_bf16)
                acts_g = p_runner.run_argmax_list(batch, use_bf16=use_bf16)
                acts_t = p_runner(batch, use_bf16=use_bf16)
                acts_t_list = acts_t.cpu().tolist()
                if B <= 64 or not use_bf16:
                    assert acts_t_list == acts_g

                assert (out_pub["logits"].float() - ref_pub["logits"].float()).abs().max().item() < tol
                assert (out_pub["value"].float() - ref_pub["value"].float()).abs().max().item() < tol
                assert (out_pub["v_pub"].float() - ref_pub["v_pub"].float()).abs().max().item() < tol
                assert (out_pub["v_tactical"].float() - ref_pub["v_tactical"].float()).abs().max().item() < tol
                assert (out_pub["v_res"].float() - ref_pub["v_res"].float()).abs().max().item() < tol
                assert (out_priv["logits"].float() - ref_priv["logits"].float()).abs().max().item() < tol
                assert (out_priv["v_pub"].float() - ref_priv["v_pub"].float()).abs().max().item() < tol
                assert (out_priv["value"].float() - ref_priv["value"].float()).abs().max().item() < tol
                assert (out_priv["v_priv"].float() - ref_priv["v_priv"].float()).abs().max().item() < tol
                rl = ref_pub["logits"].float()
                cm_np = batch["cand_mask"].cpu().numpy()
                for bi, (a_g, a_t) in enumerate(zip(acts_g, acts_t_list)):
                    assert cm_np[bi, a_g] >= 0.5 and cm_np[bi, a_t] >= 0.5
                    if not use_bf16:
                        assert a_g == int(rl[bi].argmax().item()) and a_t == a_g
                    else:
                        assert rl[bi, a_g].item() >= rl[bi].max().item() - tol
                        assert rl[bi, a_t].item() >= rl[bi].max().item() - tol

    _verify_all(use_bf16=False)
    _verify_all(use_bf16=True)
    n_p_graphs = len(p_runner._graphs)
    n_s_graphs = len(s_runner._graphs)
    assert not p_runner._disabled and not s_runner._disabled

    # Real Muon+Adam step, EMA update + sync_to(net), AND in-place hl_beta / pub_hl_beta flip 0.0 -> 1.0
    net.train()
    for step_i in range(3):
        opt.zero_grad(set_to_none=True)
        tb = _make_dummy_tensors(B=16, device=dev, seed=500 + step_i)
        o_tr = net(tb, hl_detach=False, use_priv=True, compute_aux=True)
        loss = (o_tr["logits"] * 0.05).pow(2).mean() + o_tr["v_priv"].pow(2).mean() + o_tr["v_res"].pow(2).mean()
        loss.backward()
        opt.step()
        ema.update(net)
    ema.sync_to(net)
    with torch.no_grad():
        net.hl_beta.fill_(1.0)
        net.pub_hl_beta.fill_(1.0)

    net.eval()
    _verify_all(use_bf16=False)
    _verify_all(use_bf16=True)
    assert len(p_runner._graphs) == n_p_graphs
    assert len(s_runner._graphs) == n_s_graphs


def test_lpair_and_term_res_tight_bucket_grad_parity() -> None:
    """Test 4: Padded L_pair(192) and term_res(128) match unpadded grads with zero padding leak."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(303)
    cfg = UnifiedConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_proto_pool=True,
        use_combat_res_head=True,
        hl_mode="calibrated",
    )
    net_pad = UnifiedNet(cfg).to(dev)
    net_ref = UnifiedNet(cfg).to(dev)
    net_ref.load_state_dict(net_pad.state_dict())
    net_pad.train()
    net_ref.train()

    pair_n = 70  # 2 * pair_n = 140 -> pad_2n = 192
    wa, pa = _make_wires_and_privs(pair_n, seed=11)
    wb, pb = _make_wires_and_privs(pair_n, seed=22)
    dq = np.linspace(-0.3, 0.3, pair_n, dtype=np.float32)

    term_n = 55  # pad_tr = 128
    wt, _ = _make_wires_and_privs(term_n, seed=33)
    tgts = np.linspace(-0.2, 0.2, term_n, dtype=np.float32)

    p_cat = np.concatenate([pa, pb], axis=0)
    if dev.type == "cuda":
        st_p = PinnedWireStaging(192, dev, include_priv=True)
        pair_pad, _ = st_p.stage_chunks_to_device([wa, wb], 2 * pair_n, priv_mat=p_cat, pad_to=192)
        st_r = PinnedWireStaging(128, dev, include_priv=False)
        res_pad, _ = st_r.stage_chunks_to_device([wt], term_n, priv_mat=None, pad_to=128)
    else:
        pair_arr = decode_wire_contiguous(np.concatenate([wa, wb], axis=0), 2 * pair_n, privs=p_cat, copy=True, int32_indices=False)
        pair_pad = {k: torch.cat([torch.from_numpy(v), torch.zeros((192 - 2 * pair_n, *v.shape[1:]), dtype=torch.from_numpy(v).dtype)], dim=0).to(dev) for k, v in pair_arr.items()}
        res_arr = decode_wire_contiguous(wt, term_n, privs=None, copy=True, int32_indices=False)
        res_pad = {k: torch.cat([torch.from_numpy(v), torch.zeros((128 - term_n, *v.shape[1:]), dtype=torch.from_numpy(v).dtype)], dim=0).to(dev) for k, v in res_arr.items() if k != "priv_feats"}

    pair_ref_arr = decode_wire_contiguous(np.concatenate([wa, wb], axis=0), 2 * pair_n, privs=p_cat, copy=True, int32_indices=False)
    pair_ref = {k: torch.from_numpy(v).to(dev) for k, v in pair_ref_arr.items()}
    res_ref_arr = decode_wire_contiguous(wt, term_n, privs=None, copy=True, int32_indices=False)
    res_ref = {k: torch.from_numpy(v).to(dev) for k, v in res_ref_arr.items() if k != "priv_feats"}

    dq_t = torch.from_numpy(dq).to(dev)
    tg_t = torch.from_numpy(tgts).to(dev)

    for net_i, p_in, r_in in ((net_pad, pair_pad, res_pad), (net_ref, pair_ref, res_ref)):
        net_i.zero_grad(set_to_none=True)
        po = net_i(p_in, hl_detach=False, use_priv=True, compute_aux=False, compute_logits=False, compute_pub_hl=True)
        vp = po["v_pub_scalar"].float()
        vr = po["v_priv_scalar"].float()
        phl_p = F.softmax(po["pub_hl_logits"].float(), dim=-1)
        phl_e = (phl_p * net_i.pub_value_hl_macro.bin_centers.float().unsqueeze(0)).sum(dim=-1)
        l_pair = (
            F.smooth_l1_loss(vp[:pair_n] - vp[pair_n : 2 * pair_n], dq_t, beta=0.05)
            + 0.5 * F.smooth_l1_loss(vr[:pair_n] - vr[pair_n : 2 * pair_n], dq_t, beta=0.05)
            + 0.5 * F.smooth_l1_loss(phl_e[:pair_n] - phl_e[pair_n : 2 * pair_n], dq_t, beta=0.05)
        )
        ro = net_i(r_in, hl_detach=True, use_priv=False, compute_aux=False, compute_logits=False, only_res=True)
        l_res = F.smooth_l1_loss(ro["v_res"][:term_n].float(), tg_t, beta=0.05)
        (0.1 * l_pair + 1.0 * l_res).backward()

    for (k, p_pad), (_, p_ref) in zip(net_pad.named_parameters(), net_ref.named_parameters()):
        if p_pad.grad is None and p_ref.grad is None:
            continue
        assert p_pad.grad is not None and p_ref.grad is not None, f"grad presence mismatch on {k}"
        assert (p_pad.grad - p_ref.grad).abs().max().item() < 1e-4, f"padding grad leak on {k}"

    # End-to-end smoke check through update_unified_ppo
    n_tot = 128
    w_all, p_all = _make_wires_and_privs(n_tot, seed=44)
    arr_all = decode_wire_contiguous(w_all, n_tot, privs=p_all, copy=True, int32_indices=(dev.type == "cuda"))
    arr_all["actions"] = np.zeros((n_tot,), dtype=np.int64)
    arr_all["old_log_probs"] = np.full((n_tot,), -0.7, dtype=np.float32)
    arr_all["advantages"] = np.linspace(-0.2, 0.2, n_tot, dtype=np.float32)
    arr_all["returns"] = np.linspace(0.1, 1.0, n_tot, dtype=np.float32)
    arr_all["pub_returns"] = arr_all["returns"].copy()
    arr_all["aux_targets"] = np.zeros((n_tot, 2), dtype=np.float32)
    arr_all["fh_targets"] = np.zeros((n_tot, 4), dtype=np.float32)
    opt = HybridMuonAdam(net_pad, adam_lr=1e-4, muon_lr=1e-4, min_dim=32, device=dev)
    stats = update_unified_ppo(
        net_pad,
        opt,
        arr_all,
        device=dev,
        minibatch=64,
        grad_accum=2,
        epochs=1,
        use_bf16=False,
        macro_pair_batch={"wires_a": wa, "wires_b": wb, "privs_a": pa, "privs_b": pb, "dq": dq},
        macro_vine_pair_coef=0.1,
        combat_res_term_batch={"wires": wt, "targets": tgts},
        combat_res_coef=1.0,
    )
    assert np.isfinite(stats["vine_pair_loss"]) and stats["vine_pair_loss"] > 0.0
    assert np.isfinite(stats["v_res_loss"]) and stats["v_res_loss"] > 0.0


def test_ema_tail_512_and_branchless_res_mask_parity() -> None:
    """Test 5: EMA tail slice padding and branchless v_res_loss match exact unpadded references."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(404)
    cfg = UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128, use_combat_res_head=True)
    net = UnifiedNet(cfg).to(dev)
    ema_net = UnifiedNet(cfg).to(dev).eval()
    ema_net.load_state_dict(net.state_dict())

    # 1) Verify EMA tail window `[n - 512 : n]` tail slice `[512 - cnt :]` == `[s_i : e_i]`
    n = 600
    mb_sz = 512
    tail_bkt = 512
    cnt = n - mb_sz  # 88
    w_all, p_all = _make_wires_and_privs(n, seed=77)
    arr_all = decode_wire_contiguous(w_all, n, privs=p_all, copy=True, int32_indices=(dev.type == "cuda"))
    obs_keys = (
        "tok_ints", "tok_feats", "pool_ids", "pool_feats", "pool_counts",
        "cand_refs", "cand_feats", "cand_mask", "mode", "decision_type", "priv_feats",
    )
    pad_start = n - tail_bkt
    cmb_pad = {k: torch.from_numpy(arr_all[k][pad_start:n]).to(dev) for k in obs_keys}
    cmb_exact = {k: torch.from_numpy(arr_all[k][mb_sz:n]).to(dev) for k in obs_keys}
    with torch.inference_mode():
        l_pad = ema_net(cmb_pad, hl_detach=True, use_priv=False, compute_aux=False, compute_values=False)["logits"][tail_bkt - cnt :]
        l_ref = ema_net(cmb_exact, hl_detach=True, use_priv=False, compute_aux=False, compute_values=False)["logits"]
    assert (l_pad - l_ref).abs().max().item() < 1e-5

    # 2) Verify branchless v_res_loss in _ppo_loss_core for empty, partial, and mode==0 masks
    B = 16
    tb = _make_dummy_tensors(B=B, device=dev, seed=88)
    out = net(tb, hl_detach=True, use_priv=True, compute_aux=True)
    hl_edges = net.value_hl_combat.bin_edges
    common_args = (
        out["logits"],
        out["v_priv_scalar"],
        out["v_priv"].detach(),
        out["v_pub_scalar"],
        out["v_pub"],
        out["priv_hl_logits"],
        out["pub_hl_logits"],
        out["aux"],
        out["fh"],
        None,
        torch.zeros((B,), dtype=torch.long, device=dev),
        torch.zeros((B,), dtype=torch.float32, device=dev),
        torch.ones((B,), dtype=torch.float32, device=dev),
        torch.zeros((B,), dtype=torch.float32, device=dev),
        torch.zeros((B,), dtype=torch.float32, device=dev),
        torch.zeros((B, 2), dtype=torch.float32, device=dev),
        torch.zeros((B, 4), dtype=torch.float32, device=dev),
        tb["cand_mask"],
        tb["decision_type"],
        None,
        None,
        None,
        None,
        None,
        None,
        hl_edges, 0.25, -1.5, 3.5,
        hl_edges, 0.25, -1.5, 3.5,
        hl_edges, 0.25, -1.5, 3.5,
        hl_edges, 0.25, -1.5, 3.5,
        0.2, 0.5, 0.25, 0.1, 0.1, 0.25,
        torch.tensor(0.01, device=dev),
        torch.tensor(0.02, device=dev),
        0.0, 0.0, 0.0,
        False, True,
    )
    mode_mix = torch.ones((B,), dtype=torch.long, device=dev)
    mode_mix[0] = 0  # Combat practice frame must be excluded from v_res_loss
    res_t = torch.linspace(-0.2, 0.2, B, device=dev)

    # All zeros mask (also verify backward produces finite zero v_res grads, no 0/0 NaN)
    res_zero = _ppo_loss_core(
        *common_args,
        mode_t=mode_mix,
        v_res_pred=out["v_res"],
        res_t=res_t,
        has_res_t=torch.zeros((B,), dtype=torch.float32, device=dev),
        combat_res_coef=1.0,
    )
    assert res_zero[-1].item() == 0.0
    net.zero_grad(set_to_none=True)
    res_zero[0].backward()
    for pname, pval in net.named_parameters():
        if pval.grad is not None:
            assert torch.isfinite(pval.grad).all(), f"NaN/Inf grad on {pname} when res_cnt==0"

    # Partial mask: recompute forward + test decision_type==8 included and macro decision_type excluded
    out2 = net(tb, hl_detach=True, use_priv=True, compute_aux=True)
    common_args2 = (
        out2["logits"],
        out2["v_priv_scalar"],
        out2["v_priv"].detach(),
        out2["v_pub_scalar"],
        out2["v_pub"],
        out2["priv_hl_logits"],
        out2["pub_hl_logits"],
        out2["aux"],
        out2["fh"],
        None,
        *common_args[10:],
    )
    has_res = torch.zeros((B,), dtype=torch.float32, device=dev)
    has_res[0] = 1.0  # mode=0, so excluded
    has_res[3] = 1.0  # dec=0, mode=1, included
    has_res[6] = 1.0  # dec=0, mode=1, included
    has_res[1] = 1.0  # dec=3 (macro), mode=1, excluded
    dec_with_sel = tb["decision_type"].clone()
    dec_with_sel[2] = 8  # DEC_COMBAT_SELECT, mode=1, included
    has_res[2] = 1.0
    common_args2_sel = common_args2[:18] + (dec_with_sel,) + common_args2[19:]
    res_part = _ppo_loss_core(
        *common_args2_sel,
        mode_t=mode_mix,
        v_res_pred=out2["v_res"],
        res_t=res_t,
        has_res_t=has_res,
        combat_res_coef=1.0,
    )
    is_c = (dec_with_sel == 0) | (dec_with_sel == 8)
    m_ref = (has_res > 0.5) & (mode_mix == 1) & is_c
    ref_v_res = F.smooth_l1_loss(out2["v_res"][m_ref].float(), res_t[m_ref].float(), beta=0.05)
    assert abs(float(res_part[-1].item()) - float(ref_v_res.item())) < 1e-6


def test_rust_macro_vine_encode_active_into_ptrs_parity() -> None:
    """Test 6: RustMacroVineBatch.encode_active_into_ptrs matches encode_active byte-for-byte over 10 steps."""
    import sts_rust_engine as sts

    k_envs = 12
    vec = sts.RustVecUnifiedEnv(k_envs=k_envs, base_seed=202801, scaffold_keys=0, ascension_level=0)
    vine_slots: list[int] = []
    for _step in range(180):
        wb, _pf, decs, modes, *_ = vec.encode_batch(None)
        dec_arr = decode_wire_contiguous(wb, k_envs, privs=None, copy=False, int32_indices=False)
        cm = dec_arr["cand_mask"]
        found = [
            i for i in range(k_envs)
            if int(modes[i]) == 1 and int(decs[i]) in (1, 2, 3, 5, 7) and int((cm[i] >= 0.5).sum()) > 1
        ]
        if len(found) >= 3:
            vine_slots = found[:4]
            break
        acts = [int(np.flatnonzero(cm[i] >= 0.5)[0]) for i in range(k_envs)]
        vec.step_batch(acts)
    assert len(vine_slots) >= 2, "failed to reach macro decision slots"

    vb = sts.RustMacroVineBatch()
    vb.spawn_from_vec(vec, vine_slots, [1001 + i for i in range(len(vine_slots))], 10, False, False)

    st = PinnedWireStaging(max(64, int(vb.active_count())), torch.device("cpu"), include_priv=True)
    soa_fields = (
        "tok_ints", "tok_feats", "pool_ids", "pool_feats", "pool_counts",
        "cand_refs", "cand_feats", "cand_mask", "mode", "decision_type",
        "pw_ints", "pw_feats", "mv_ints", "mv_feats",
    )

    # Validation checks on invalid pointer inputs
    with pytest.raises(ValueError, match="expected 14 dst_ptrs"):
        vb.encode_active_into_ptrs(st.wire_field_ptrs()[:13])
    bad_ptrs = list(st.wire_field_ptrs())
    bad_ptrs[0] = (0, bad_ptrs[0][1])
    with pytest.raises(ValueError, match="invalid dst buffer"):
        vb.encode_active_into_ptrs(bad_ptrs)
    ov_ptrs = list(st.wire_field_ptrs())
    ov_ptrs[0] = ov_ptrs[1]
    with pytest.raises(ValueError, match="must not overlap"):
        vb.encode_active_into_ptrs(ov_ptrs)

    for step_t in range(10):
        m = int(vb.active_count())
        if m == 0:
            break
        st.ensure_cap(m)
        if step_t == 0:
            priv_ptr = (int(st._raw_priv_t.data_ptr()), int(st._raw_priv_t.numel() * 4))
            wire_ptr = (int(st._raw_wire_t.data_ptr()), int(st._raw_wire_t.numel()))
        else:
            priv_ptr = None
            wire_ptr = None
        bids_soa = vb.encode_active_into_ptrs(st.wire_field_ptrs(), priv_ptr=priv_ptr, raw_wire_ptr=wire_ptr)
        raw_wires, priv_flat, bids_ref = vb.encode_active()
        assert bids_soa == bids_ref
        dec_ref = decode_wire_contiguous(raw_wires, m, privs=priv_flat, copy=True, int32_indices=True)
        for f_name in soa_fields:
            assert np.array_equal(st._host_np[f_name][:m], dec_ref[f_name]), f"SoA mismatch step={step_t} field={f_name}"
        if step_t == 0:
            raw_ref_2d = np.frombuffer(raw_wires, dtype=np.uint8).reshape(m, UNIFIED_WIRE_BYTES)
            assert np.array_equal(st._raw_wire_np[:m], raw_ref_2d)
            priv_ref_2d = np.asarray(priv_flat, dtype=np.float32).reshape(m, PRIV_DIM)
            assert np.array_equal(st._raw_priv_np[:m], priv_ref_2d)
        acts = [int(np.flatnonzero(st._host_np["cand_mask"][r] >= 0.5)[0]) for r in range(m)]
        rem = int(vb.step_active(bids_soa, acts))
        if rem == 0:
            break


def test_gpu_infer_server_cuda_graph_onnx_parity() -> None:
    """Test 7: GpuInferServer StaticGraphInference matches eager PyTorch & ORT across B=1..16."""
    pytest.importorskip("onnxruntime")
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        torch.manual_seed(707)
        cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, use_proto_pool=True, use_combat_res_head=True)
        net = UnifiedNet(cfg).eval()
        ckpt_p = td / "srv.pt"
        torch.save({"model_config": cfg.to_dict(), "model_state_dict": net.state_dict(), "ema": net.state_dict()}, str(ckpt_p))

        w2, _ = _make_wires_and_privs(2, seed=5)
        dec2 = decode_wire_contiguous(w2, 2, privs=None, copy=True, int32_indices=False)
        md2 = torch.from_numpy(np.stack([dec2["mode"], dec2["decision_type"]], axis=-1).astype(np.int64))
        in_names = [
            "tok_ints", "tok_feats", "pool_ids", "pool_feats", "pool_counts",
            "cand_refs", "cand_feats", "cand_mask", "mode_decision",
            "pw_ints", "pw_feats", "mv_ints", "mv_feats",
        ]
        in_t = tuple(
            md2 if nm == "mode_decision" else torch.from_numpy(dec2[nm])
            for nm in in_names
        )
        onnx_p = td / "srv.onnx"
        torch.onnx.export(
            UnifiedOnnxWrapper(net).eval(),
            in_t,
            str(onnx_p),
            input_names=in_names,
            output_names=["logits", "value"],
            dynamic_axes={nm: {0: "batch"} for nm in in_names + ["logits", "value"]},
            opset_version=17,
            dynamo=False,
        )

        modes_to_check = [(False, 1e-4)]
        if dev_str == "cuda":
            modes_to_check.append((True, 5e-3))

        for use_bf16, tol in modes_to_check:
            srv = GpuInferServer(
                ckpt_path=ckpt_p,
                verify_onnx=onnx_p,
                host="127.0.0.1",
                port=0,
                device=dev_str,
                use_bf16=use_bf16,
                window_ms=0.2,
                max_batch=16,
                use_cuda_graphs=True,
            )
            port = srv.start()
            try:
                for b in (1, 4, 5, 8, 12, 16):
                    wb, _ = _make_wires_and_privs(b, seed=800 + b)
                    dec = decode_wire_contiguous(wb, b, privs=None, copy=True, int32_indices=False)
                    t_in = {k: torch.from_numpy(v) for k, v in dec.items() if k != "priv_feats"}
                    with torch.no_grad():
                        ref = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
                    got_l, got_v = infer_wire_tcp("127.0.0.1", port, wb.tobytes(), b, timeout=3.0)
                    ref_l = ref["logits"].numpy()
                    m_val = dec["cand_mask"] >= 0.5
                    assert float(np.max(np.abs(got_l[m_val] - ref_l[m_val]))) < tol
                    assert bool(np.all(got_l[~m_val] < -1e8))
                    assert np.array_equal(got_l.argmax(axis=-1), ref_l.argmax(axis=-1))
                    assert float(np.max(np.abs(got_v - ref["value"].numpy()))) < tol
            finally:
                srv.stop()

        # Non-power-of-two max_batch=12 must capture a 12-row CUDA Graph bucket
        srv12 = GpuInferServer(
            ckpt_path=ckpt_p,
            verify_onnx=onnx_p,
            host="127.0.0.1",
            port=0,
            device=dev_str,
            use_bf16=(dev_str == "cuda"),
            window_ms=0.2,
            max_batch=12,
            use_cuda_graphs=True,
        )
        port12 = srv12.start()
        try:
            if dev_str == "cuda":
                assert srv12._graph_runner is not None
                assert srv12._graph_runner.buckets == (4, 8, 12)
            w12, _ = _make_wires_and_privs(12, seed=812)
            dec12 = decode_wire_contiguous(w12, 12, privs=None, copy=True, int32_indices=False)
            t12 = {k: torch.from_numpy(v) for k, v in dec12.items() if k != "priv_feats"}
            with torch.no_grad():
                ref12 = net(t12, hl_detach=True, use_priv=False, compute_aux=False)
            got_l12, got_v12 = infer_wire_tcp("127.0.0.1", port12, w12.tobytes(), 12, timeout=3.0)
            ref_l12 = ref12["logits"].numpy()
            m12 = dec12["cand_mask"] >= 0.5
            tol12 = 5e-3 if dev_str == "cuda" else 1e-4
            assert float(np.max(np.abs(got_l12[m12] - ref_l12[m12]))) < tol12
            assert float(np.max(np.abs(got_v12 - ref12["value"].numpy()))) < tol12
        finally:
            srv12.stop()


def test_macro_vine_soa_cuda_graph_and_replay_non_aliasing() -> None:
    """Test 8: MacroVine SoA+Graph parity, replay sample_batch non-aliasing & PPG raw_wires, SlotBuffer pool."""
    import sts_rust_engine as sts
    from slay_next.training.macro_replay import UnifiedAuxReplayBuffer, run_ppg_auxiliary_phase
    from slay_next.training.macro_vine import run_macro_vine_batch
    from slay_next.training.train_unified import _SlotBuffer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(808)
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, use_proto_pool=True, use_combat_res_head=True)
    net = UnifiedNet(cfg).to(dev)

    # 1) only_res=True rejects incompatible flags
    b4 = _make_dummy_tensors(B=4, device=dev, seed=606)
    net.eval()
    with pytest.raises(ValueError, match="only_res=True"):
        net(b4, use_priv=True, compute_aux=False, compute_logits=False, only_res=True)
    with pytest.raises(ValueError, match="only_res=True"):
        net(b4, use_priv=False, compute_aux=True, compute_logits=False, only_res=True)

    # 2) _SlotBuffer pool swap preserves taken episode slice and bounds empty-pool replacement cap
    sb = _SlotBuffer(mode=1, prev_act=1, prev_floor=0, prev_hp=80, prev_max_hp=80)
    sb.wire_buf = np.empty((2048, UNIFIED_WIRE_BYTES), dtype=np.uint8)
    sb.priv_buf = np.empty((2048, PRIV_DIM), dtype=np.float32)
    w_row = np.full((UNIFIED_WIRE_BYTES,), 7, dtype=np.uint8)
    p_row = np.full((PRIV_DIM,), 0.25, dtype=np.float32)
    sb.append_frame(w_row, p_row)
    pool: list[tuple[np.ndarray, np.ndarray]] = []
    w_ep, p_ep, pair_ret = sb.take_episode_arrays(1, pool=pool)
    assert pair_ret is not None and sb.wire_buf.shape[0] == 1024
    sb.append_frame(np.zeros((UNIFIED_WIRE_BYTES,), dtype=np.uint8), np.zeros((PRIV_DIM,), dtype=np.float32))
    assert np.all(w_ep == 7) and np.all(p_ep == 0.25)

    # 3) UnifiedAuxReplayBuffer.sample_batch non-aliasing + decode_obs=False vs decode_obs=True PPG parity
    rb = UnifiedAuxReplayBuffer(capacity=256)
    n_rep = 64
    w_m, p_m = _make_wires_and_privs(n_rep, seed=710)
    dec_m = decode_wire_contiguous(w_m, n_rep, privs=p_m, copy=True, int32_indices=False)
    tb_m = {
        **dec_m,
        "actions": np.zeros((n_rep,), dtype=np.int64),
        "returns": np.linspace(0.0, 1.0, n_rep, dtype=np.float32),
        "aux_targets": np.zeros((n_rep, 2), dtype=np.float32),
        "fh_targets": np.zeros((n_rep, 4), dtype=np.float32),
        "factored_targets": np.zeros((n_rep, 3), dtype=np.float32),
        "has_factored": np.zeros((n_rep,), dtype=np.float32),
        "tree_pis": np.full((n_rep, 76), 1.0 / 76.0, dtype=np.float32),
        "has_tree_pi": np.zeros((n_rep,), dtype=np.float32),
    }
    ingested = rb.ingest_episodes([{"wires": w_m}], tb_m, cur_step=5)
    assert ingested == 32
    s1 = rb.sample_batch(24, np.random.default_rng(1), int32_indices=(dev.type == "cuda"), cur_step=5, decode_obs=True)
    s1_tok_snap = s1["tok_ints"].copy()
    s1_priv_snap = s1["priv_feats"].copy()
    _s2 = rb.sample_batch(24, np.random.default_rng(2), int32_indices=(dev.type == "cuda"), cur_step=5, decode_obs=True)
    assert np.array_equal(s1["tok_ints"], s1_tok_snap)
    assert np.array_equal(s1["priv_feats"], s1_priv_snap)

    from slay_next.training.unified_ppo import get_ppo_wire_staging

    s_raw = rb.sample_batch(24, np.random.default_rng(7), int32_indices=(dev.type == "cuda"), cur_step=5, decode_obs=False)
    s_dec = rb.sample_batch(24, np.random.default_rng(7), int32_indices=(dev.type == "cuda"), cur_step=5, decode_obs=True)
    assert "_raw_wires" in s_raw and "_raw_wires" not in s_dec and "_pinned_tensors" not in s_dec
    if dev.type == "cuda":
        st_chk = get_ppo_wire_staging(24, dev, include_priv=True)
        staged_raw, _ = st_chk.stage_chunks_to_device([s_raw["_raw_wires"]], 24, priv_mat=s_raw["priv_feats"])
        for k_s, t_raw in staged_raw.items():
            assert torch.equal(t_raw.cpu(), torch.from_numpy(s_dec[k_s])), f"PPG staged mismatch on {k_s}"
    net_a = UnifiedNet(cfg).to(dev)
    net_b = UnifiedNet(cfg).to(dev)
    net_b.load_state_dict(net_a.state_dict())
    opt_a = HybridMuonAdam(net_a, adam_lr=1e-4, muon_lr=1e-4, min_dim=32, device=dev)
    opt_b = HybridMuonAdam(net_b, adam_lr=1e-4, muon_lr=1e-4, min_dim=32, device=dev)
    st_a = run_ppg_auxiliary_phase(net_a, opt_a, s_raw, dev, minibatch=12, grad_accum=1, aux_epochs=1, use_bf16=False, seed=9)
    st_b = run_ppg_auxiliary_phase(net_b, opt_b, s_dec, dev, minibatch=12, grad_accum=1, aux_epochs=1, use_bf16=False, seed=9)
    assert abs(st_a["ppg_v_loss"] - st_b["ppg_v_loss"]) < 1e-5
    # On Windows CUDA (without Triton), fallback index_add_ atomicAdd rounding under lr=1e-4 causes ~1e-4 run-to-run variance.
    w_tol = 3e-4 if (dev.type == "cuda" and not TRITON_AVAILABLE) else 1e-5
    for (kn, pa_p), (_, pb_p) in zip(net_a.named_parameters(), net_b.named_parameters()):
        assert (pa_p - pb_p).abs().max().item() < w_tol, f"PPG raw vs decoded drift on {kn}"

    # 4) End-to-end run_macro_vine_batch SoA+Graph vs non-SoA eager parity
    class _NoSoaVineProxy:
        def __init__(self, inner) -> None:
            self._inner = inner

        def __len__(self) -> int:
            return len(self._inner)

        def peek_branch_meta(self):
            return self._inner.peek_branch_meta()

        def encode_active(self):
            return self._inner.encode_active()

        def step_active(self, branch_ids, actions):
            return self._inner.step_active(branch_ids, actions)

        def encode_bootstrap(self):
            return self._inner.encode_bootstrap()

        def finish_summary(self):
            return self._inner.finish_summary()

        def clear(self) -> None:
            self._inner.clear()

    vec = sts.RustVecUnifiedEnv(k_envs=12, base_seed=202801, scaffold_keys=0, ascension_level=0)
    vine_slots: list[int] = []
    root_logits: list[np.ndarray] = []
    for _step in range(180):
        wb, _pf, decs, modes, *_ = vec.encode_batch(None)
        dec_arr = decode_wire_contiguous(wb, 12, privs=None, copy=False, int32_indices=False)
        cm = dec_arr["cand_mask"]
        found = [
            i for i in range(12)
            if int(modes[i]) == 1 and int(decs[i]) in (1, 2, 3, 5, 7) and int((cm[i] >= 0.5).sum()) > 1
        ]
        if len(found) >= 3:
            vine_slots = found[:4]
            for s_i in vine_slots:
                rl = np.full((76,), -1e9, dtype=np.float32)
                rl[cm[s_i] >= 0.5] = 0.0
                root_logits.append(rl)
            break
        vec.step_batch([int(np.flatnonzero(cm[i] >= 0.5)[0]) for i in range(12)])
    assert len(vine_slots) >= 2

    vb_soa = sts.RustMacroVineBatch()
    vb_eager = sts.RustMacroVineBatch()
    grp_seeds = [2001 + i for i in range(len(vine_slots))]
    vb_soa.spawn_from_vec(vec, vine_slots, grp_seeds, 6, False, False)
    vb_eager.spawn_from_vec(vec, vine_slots, grp_seeds, 6, False, False)

    net_soa = UnifiedNet(cfg).to(dev).eval()
    net_soa.load_state_dict(net.state_dict())
    if dev.type == "cuda":
        net_soa.attach_graph_runners(dev, policy_buckets=(4, 8, 16, 32, 64), infer_buckets=(4, 8, 16, 32, 64))
    net_eager = UnifiedNet(cfg).to(dev).eval()
    net_eager.load_state_dict(net.state_dict())

    vt_soa = np.zeros((len(vine_slots),), dtype=np.float32)
    vt_eager = np.zeros((len(vine_slots),), dtype=np.float32)
    vv_soa = np.zeros((len(vine_slots),), dtype=np.float32)
    vv_eager = np.zeros((len(vine_slots),), dtype=np.float32)
    po_soa: dict[str, Any] = {}
    po_eager: dict[str, Any] = {}
    pi_soa, ok_soa = run_macro_vine_batch(
        vb_soa, net_soa, dev, root_logits, use_bf16=False, max_batch=64,
        v_targets_out=vt_soa, v_valid_out=vv_soa, pair_out=po_soa,
    )
    pi_eager, ok_eager = run_macro_vine_batch(
        _NoSoaVineProxy(vb_eager), net_eager, dev, root_logits, use_bf16=False, max_batch=64,
        v_targets_out=vt_eager, v_valid_out=vv_eager, pair_out=po_eager,
    )
    assert ok_soa == ok_eager
    assert np.allclose(pi_soa, pi_eager, atol=1e-5)
    assert np.array_equal(vv_soa, vv_eager)
    assert np.allclose(vt_soa, vt_eager, atol=1e-5)
    assert list(po_soa.keys()) == list(po_eager.keys())
    if "dq" in po_soa:
        assert np.allclose(po_soa["dq"], po_eager["dq"], atol=1e-5)
        assert np.array_equal(po_soa["wires_a"], po_eager["wires_a"])
        assert np.array_equal(po_soa["wires_b"], po_eager["wires_b"])


def test_dynamic_blocks_is_tree_unpadded_and_no_cand_score_compile_parity() -> None:
    """Verify dynamic=True blocks/vh_train, unpadded IS-Tree parity, and merged cand_score without cand_score compile."""
    from slay_next.search.is_tree import _eval_wires_public_packed

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = UnifiedConfig(
        d_model=64,
        n_layers=1,
        n_heads=2,
        use_proto_pool=True,
        use_combat_res_head=True,
        use_asc_film=True,
    )
    net_ref = UnifiedNet(cfg).to(dev).eval()
    net_opt = UnifiedNet(cfg).to(dev).eval()
    net_opt.load_state_dict(net_ref.state_dict())

    if dev.type == "cuda":
        net_opt.attach_graph_runners(dev, policy_buckets=(4, 8, 16, 32, 64), infer_buckets=(4, 8, 16, 32, 64))
        _ = net_opt.enable_compiled_subgraphs(mode="default", allowed_batch_sizes=(64, 128))
        assert "cand_score" not in net_opt._compiled_fns

    # Verify packed unpadded IS-Tree inference matches across B=12, 160, 400 (covers graph & dynamic blocks >= 128).
    for n_w in (12, 160, 400):
        wires, _ = _make_wires_and_privs(n_w, seed=210 + n_w)
        raw_b = wires.tobytes()
        lg_ref, v_ref = _eval_wires_public_packed(raw_b, n_w, net_ref, dev)
        lg_opt, v_opt = _eval_wires_public_packed(raw_b, n_w, net_opt, dev)
        assert np.max(np.abs(lg_ref - lg_opt)) < 5e-3
        assert np.max(np.abs(v_ref - v_opt)) < 5e-3

    # Verify train forward + backward with dynamic blocks & vh_train matches uncompiled reference across changing B.
    net_ref.train()
    net_opt.train()
    for b_sz in (128, 160):
        b_tr = _make_dummy_tensors(B=b_sz, device=dev, seed=555 + b_sz)
        net_ref.zero_grad(set_to_none=True)
        net_opt.zero_grad(set_to_none=True)
        o_ref = net_ref(b_tr, use_priv=True, compute_aux=True, compute_values=True)
        o_opt = net_opt(b_tr, use_priv=True, compute_aux=True, compute_values=True)
        for k in ("logits", "v_pub", "v_priv"):
            assert torch.max(torch.abs(o_ref[k] - o_opt[k])).item() < 5e-3
        loss_ref = (
            o_ref["logits"].sum()
            + o_ref["v_pub"].sum()
            + o_ref["v_priv"].sum()
            + (o_ref["aux"].sum() if o_ref.get("aux") is not None else 0.0)
            + (o_ref["factored_macro"].sum() if o_ref.get("factored_macro") is not None else 0.0)
        )
        loss_opt = (
            o_opt["logits"].sum()
            + o_opt["v_pub"].sum()
            + o_opt["v_priv"].sum()
            + (o_opt["aux"].sum() if o_opt.get("aux") is not None else 0.0)
            + (o_opt["factored_macro"].sum() if o_opt.get("factored_macro") is not None else 0.0)
        )
        loss_ref.backward()
        loss_opt.backward()
        for (kn, pr), (_, po) in zip(net_ref.named_parameters(), net_opt.named_parameters()):
            if pr.grad is not None or po.grad is not None:
                g_r = pr.grad if pr.grad is not None else torch.zeros_like(pr)
                g_o = po.grad if po.grad is not None else torch.zeros_like(po)
                assert torch.max(torch.abs(g_r - g_o)).item() < 1e-2, f"grad drift on {kn}"
