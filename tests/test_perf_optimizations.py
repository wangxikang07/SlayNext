"""Tests for Epoch 9 hardware-utilization optimizations and numerical/parity invariants."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sts_rust_engine as sts  # noqa: E402
from slay_next.models.unified_net import (
    CAND_FEAT_DIM,
    N_CANDS,
    N_CORE,
    N_POOLS,
    POOL_CAP,
    POOL_FEAT_DIM,
    PRIV_DIM,
    RMSNorm,
    TOK_FEAT_DIM,
    UnifiedConfig,
    UnifiedNet,
)
from slay_next.training.sys_perf import configure_training_process, format_sys_perf_banner
from slay_next.training.unified_ppo import (
    EMAModel,
    PinnedWireStaging,
    compute_dual_chain_gae,
    decode_wire_batch,
    decode_wire_contiguous,
)


def _synthetic_edge_batch(device: torch.device) -> dict[str, torch.Tensor]:
    torch.manual_seed(77)
    B = 5
    ti = torch.zeros((B, N_CORE, 4), dtype=torch.int64, device=device)
    ti[0:4, 0, 0] = 1
    ti[0:4, 2:6, 0] = 3
    ti[0:4, 2:6, 1] = torch.tensor(
        [[1, 2, 3, 4], [5, 6, 7, 8], [2, 4, 6, 8], [1, 3, 5, 7]],
        device=device,
    )
    # Row 4 intentionally has ALL core tokens as PAD (kind == 0)
    tf = torch.randn((B, N_CORE, TOK_FEAT_DIM), dtype=torch.float32, device=device) * 0.25

    pids = torch.zeros((B, N_POOLS, POOL_CAP), dtype=torch.int64, device=device)
    pids[0, 0, :3] = torch.tensor([1, 5, 9], device=device)
    pids[1, 1, :2] = torch.tensor([2, 7], device=device)
    # Row 2 and Row 4 intentionally leave all pools empty
    pids[3, 4, :4] = torch.tensor([10, 11, 12, 13], device=device)
    pf = torch.randn((B, N_POOLS, POOL_CAP, POOL_FEAT_DIM), dtype=torch.float32, device=device) * 0.1
    pc = torch.tensor(
        [
            [3, 0, 0, 0, 0],
            [0, 2, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 4],
            [0, 0, 0, 0, 0],
        ],
        dtype=torch.float32,
        device=device,
    )

    cr = torch.zeros((B, N_CANDS, 4), dtype=torch.int64, device=device) - 1
    cr[:, :, 0] = torch.arange(N_CANDS, device=device).unsqueeze(0)
    cr[0:4, :3, 1] = 2
    cr[0:4, :3, 3] = torch.tensor(
        [[1, 2, 3], [4, 5, 6], [7, 8, 9], [1, 4, 7]],
        device=device,
    )
    cf = torch.randn((B, N_CANDS, CAND_FEAT_DIM), dtype=torch.float32, device=device) * 0.2
    cm = torch.zeros((B, N_CANDS), dtype=torch.float32, device=device)
    # Row 4: all-PAD core slots, cand 75 has no ref, plus cand 0 pointing to PAD core slot 10
    cr[4, 0, 1] = 10
    cm[0, :3] = 1.0
    cm[0, 75] = 1.0
    cm[1, 0] = 1.0  # single valid candidate
    # Row 2 intentionally all-zero cand_mask
    cm[3, :2] = 1.0
    cm[4, 0] = 1.0
    cm[4, 75] = 1.0  # valid candidate with no core token ref on all-PAD core row

    return {
        "tok_ints": ti,
        "tok_feats": tf,
        "pool_ids": pids,
        "pool_feats": pf,
        "pool_counts": pc,
        "cand_refs": cr,
        "cand_feats": cf,
        "cand_mask": cm,
        "mode": torch.tensor([1, 0, 1, 1, 0], dtype=torch.int64, device=device),
        "decision_type": torch.tensor([0, 8, 1, 5, 0], dtype=torch.int64, device=device),
        "priv_feats": torch.randn((B, PRIV_DIM), dtype=torch.float32, device=device) * 0.1,
    }


def test_packed_unified_net_edge_cases_and_grad_parity() -> None:
    torch.manual_seed(17)
    cfg = UnifiedConfig(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=True)
    net = UnifiedNet(cfg).eval()
    batch = _synthetic_edge_batch(torch.device("cpu"))

    # Compare packed forward/backward vs explicit dense reference via encode_trunk + score_candidates
    orig_is_onnx = torch.onnx.is_in_onnx_export
    out_packed = net(batch, hl_detach=True, use_priv=True, compute_aux=True)

    torch.onnx.is_in_onnx_export = lambda: True
    try:
        out_dense = net(batch, hl_detach=True, use_priv=True, compute_aux=True)
    finally:
        torch.onnx.is_in_onnx_export = orig_is_onnx

    cm = batch["cand_mask"]
    valid_m = cm >= 0.5
    assert torch.allclose(out_packed["logits"][valid_m], out_dense["logits"][valid_m], atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_packed["v_pub"], out_dense["v_pub"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_packed["value"], out_dense["value"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_packed["aux"], out_dense["aux"], atol=1e-5, rtol=1e-5)

    net.zero_grad(set_to_none=True)
    loss_p = (out_packed["logits"] * cm).sum() + out_packed["v_pub"].sum() + out_packed["value"].sum() + out_packed["aux"].sum()
    loss_p.backward()
    grads_p = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}

    net.zero_grad(set_to_none=True)
    torch.onnx.is_in_onnx_export = lambda: True
    try:
        out_dense2 = net(batch, hl_detach=True, use_priv=True, compute_aux=True)
    finally:
        torch.onnx.is_in_onnx_export = orig_is_onnx
    loss_d = (out_dense2["logits"] * cm).sum() + out_dense2["v_pub"].sum() + out_dense2["value"].sum() + out_dense2["aux"].sum()
    loss_d.backward()
    grads_d = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}

    assert set(grads_p.keys()) == set(grads_d.keys())
    for n in grads_p:
        assert torch.allclose(grads_p[n], grads_d[n], atol=1e-4, rtol=1e-4), f"grad mismatch in {n}"


@pytest.mark.parametrize("pub_mode", ["mse", "hl", "blend"])
def test_compute_aux_false_matches_compute_aux_true(pub_mode: str) -> None:
    torch.manual_seed(9)
    cfg = UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128, pub_value_mode=pub_mode, use_sdpa=True)
    net = UnifiedNet(cfg).eval()
    with torch.no_grad():
        net.pub_hl_beta.fill_(0.5)
    batch = _synthetic_edge_batch(torch.device("cpu"))

    for beta_val in (0.0, 0.35):
        with torch.no_grad():
            net.hl_beta.fill_(beta_val)
        o_full = net(batch, hl_detach=True, use_priv=True, compute_aux=True)
        o_fast = net(batch, hl_detach=True, use_priv=True, compute_aux=False)
        assert torch.equal(o_full["logits"], o_fast["logits"])
        assert torch.equal(o_full["value"], o_fast["value"])
        assert torch.equal(o_full["v_pub"], o_fast["v_pub"])
        assert o_fast["aux"] is None


def test_rmsnorm_eps_version_cache_invalidation() -> None:
    norm = RMSNorm(16, eps=1e-6)
    x = torch.randn(2, 4, 16)
    y1 = norm(x)
    assert norm._eps_float == pytest.approx(1e-6)
    with torch.no_grad():
        norm.eps_val.copy_(torch.tensor(1.0))
    y2 = norm(x)
    assert norm._eps_float == pytest.approx(1.0)
    assert not torch.allclose(y1, y2)


def test_ema_sync_to_and_cpu_roundtrip() -> None:
    torch.manual_seed(5)
    cfg = UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = UnifiedNet(cfg).to(dev)
    target = UnifiedNet(cfg).to(dev)
    ema = EMAModel(net, decay=0.95)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(1.0)
    ema.update(net)
    ema.sync_to(target)
    for k, v in target.state_dict().items():
        assert torch.allclose(v.cpu(), ema.cpu_state_dict()[k], atol=1e-6)
    cpu_sd = ema.cpu_state_dict()
    assert all(t.device.type == "cpu" for t in cpu_sd.values())
    ema2 = EMAModel(net, decay=0.95)
    ema2.load_state_dict(cpu_sd)
    for k, v in ema2.cpu_state_dict().items():
        assert torch.equal(v, cpu_sd[k])


def test_vec_env_from_seeds_and_active_batch_parity() -> None:
    seeds = [202701, 202702, 202703, 202704]
    vec = sts.RustVecUnifiedEnv.from_seeds(seeds, scaffold_keys=0, ascension_level=0, interactive_unified=True)
    singles = [
        sts.RustFullRunEnv(seed=s, shaping_coef=0.0, ascension_level=0, interactive_unified=True)
        for s in seeds
    ]
    active = list(range(len(seeds)))
    for step in range(15):
        wb, pf, decs, *_ = vec.encode_active_batch(active, 1)
        s_wires = []
        s_privs = []
        acts = []
        for idx, s_i in enumerate(active):
            sw, sp, smap, sdec = singles[s_i].get_unified_wire(1)
            assert int(decs[idx]) == int(sdec)
            s_wires.append(sw)
            s_privs.append(sp)
            va = singles[s_i].valid_actions()
            ph = str(singles[s_i].phase_str())
            a = int(va[step % len(va)]) if (ph == "BATTLE" and va) else 0
            acts.append(a)
        dc = decode_wire_contiguous(wb, len(active), privs=s_privs)
        db = decode_wire_batch(s_wires, privs=s_privs)
        for k in db:
            assert np.array_equal(dc[k], db[k])

        rov, rwon, *_ = vec.step_active_batch(active, acts)
        next_active = []
        for idx, s_i in enumerate(active):
            ph = str(singles[s_i].phase_str())
            if ph == "BATTLE":
                singles[s_i].step_battle_sparse(acts[idx])
            elif ph not in ("GAME_OVER", "VICTORY"):
                _, _, smap, _ = singles[s_i].get_unified_wire(1)
                singles[s_i].step_macro(int(smap[acts[idx]]))
            over_s = str(singles[s_i].phase_str()) in ("GAME_OVER", "VICTORY")
            assert bool(rov[idx]) == over_s
            if not over_s:
                next_active.append(s_i)
        active = next_active
        if not active:
            break


def test_contiguous_uint8_wires_gae_and_pinned_staging_parity() -> None:
    env = sts.RustFullRunEnv(seed=13, shaping_coef=0.0)
    wires: list[bytes] = []
    privs: list[list[float]] = []
    for _ in range(4):
        w, p, m_map, dt = env.get_unified_wire(1)
        wires.append(w)
        privs.append(p)
        if dt in (0, 8):
            env.step_battle_sparse(int(env.valid_actions()[0]))
        else:
            env.step_macro(int(m_map[0]))

    w_arr = np.vstack([np.frombuffer(w, dtype=np.uint8) for w in wires])
    ep_bytes = {
        "wires": wires,
        "privs": privs,
        "actions": [0, 0, 0, 0],
        "log_probs": [-0.5] * 4,
        "values": [0.2, 0.3, 0.1, 0.4],
        "rewards": [0.005, 0.0, 0.0, 0.0],
        "acts": [1] * 4,
        "floors": [0.0, 1.0, 1.0, 1.0],
        "hps": [80.0] * 4,
        "max_hps": [80.0] * 4,
        "mode": 1,
        "is_win": False,
        "last_battle_won": False,
        "final_hp": 80.0,
        "final_max_hp": 80.0,
        "final_floor": 1.0,
    }
    ep_ndarray = dict(ep_bytes, wires=w_arr, privs=np.asarray(privs, dtype=np.float32))
    b1 = compute_dual_chain_gae([ep_bytes])
    b2 = compute_dual_chain_gae([ep_ndarray])
    for k in b1:
        assert np.allclose(b1[k], b2[k], atol=1e-6), f"GAE mismatch on {k}"

    staging = PinnedWireStaging(8, torch.device("cpu"), include_priv=True)
    t_dev, cm_host = staging.stage_to_device(w_arr, 4, np.asarray(privs, dtype=np.float32))
    assert np.array_equal(cm_host, b1["cand_mask"])
    assert torch.equal(t_dev["tok_ints"].long(), torch.from_numpy(b1["tok_ints"]))


def test_sys_perf_smoke() -> None:
    info = configure_training_process(affinity="all", boost_priority=False, disable_eco_qos=False)
    banner = format_sys_perf_banner(info)
    assert "[SYS-PERF]" in banner
