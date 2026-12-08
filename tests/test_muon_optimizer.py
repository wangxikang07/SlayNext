"""Tests for Hybrid Muon + Adam optimizer and non-finite guarded stepping."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.models.entity_transformer import EntityTransformer
from slay_next.models.macro_scorer import MacroScorer
from slay_next.training.muon import (
    HybridMuonAdam,
    guarded_opt_step,
    orthogonalize,
    select_muon_params,
)


def test_select_muon_params_on_entity_transformer_and_macro_scorer():
    et = EntityTransformer(obs_dim=492, action_dim=76)
    et_items = select_muon_params(et, min_dim=64)
    et_names = {name for name, _, _ in et_items}
    et_chunks = {name: k for name, _, k in et_items}

    # Transformer attention in_proj_weight must be split into Q/K/V (3 chunks)
    assert "transformer.layers.0.self_attn.in_proj_weight" in et_names
    assert et_chunks["transformer.layers.0.self_attn.in_proj_weight"] == 3
    assert "transformer.layers.0.self_attn.out_proj.weight" in et_names
    assert "transformer.layers.0.linear1.weight" in et_names
    assert "transformer.layers.0.linear2.weight" in et_names
    assert "pointer_proj_card.weight" in et_names
    assert "pointer_proj_monster.weight" in et_names

    # Embeddings and small/final Sequential layers must be excluded
    assert "card_emb.weight" not in et_names
    assert "monster_emb.weight" not in et_names
    assert "value_head.4.weight" not in et_names
    assert "potion_head.2.weight" not in et_names

    ms = MacroScorer(obs_dim=491, desc_dim=369)
    ms_items = select_muon_params(ms, min_dim=64)
    ms_names = {name for name, _, _ in ms_items}
    assert "net.0.weight" in ms_names
    assert "net.2.weight" in ms_names
    assert "net.4.weight" not in ms_names
    assert "head_card_pick.0.weight" in ms_names
    assert "head_card_pick.2.weight" not in ms_names
    # min(shape) < 64 excluded
    assert "head_map.0.weight" not in ms_names


def test_orthogonalize_singular_values_near_unit():
    torch.manual_seed(0)
    g = torch.randn(4, 128, 256)
    orth = orthogonalize(g, steps=5).float()
    assert orth.shape == g.shape
    svals = torch.linalg.svdvals(orth)
    # 5-step Newton-Schulz pushes nonzero singular values close to 1.0
    assert float(svals.min()) > 0.65
    assert float(svals.max()) < 1.25


def test_hybrid_muon_adam_convergence_and_checkpoint_roundtrip():
    torch.manual_seed(42)
    net = nn.Sequential(
        nn.Linear(64, 128),
        nn.GELU(),
        nn.Linear(128, 128),
        nn.GELU(),
        nn.Linear(128, 1),
    )
    opt = HybridMuonAdam(net, adam_lr=1e-2, muon_lr=1e-2, min_dim=64)
    assert len(opt.param_groups) == 2

    x = torch.randn(32, 64)
    y = (x[:, :1] * 2.0) - x[:, 1:2]
    loss0 = float(((net(x) - y) ** 2).mean().item())

    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        loss = ((net(x) - y) ** 2).mean()
        loss.backward()
        _gn, skipped = opt.guarded_step(max_norm=5.0)
        assert not skipped

    loss1 = float(((net(x) - y) ** 2).mean().item())
    assert loss1 < loss0 * 0.1

    sd = opt.state_dict()
    opt2 = HybridMuonAdam(net, adam_lr=5e-4, muon_lr=5e-4, min_dim=64)
    opt2.load_state_dict(sd)
    assert abs(opt2.param_groups[0]["lr"] - 1e-2) < 1e-9
    assert abs(opt2.param_groups[1]["lr"] - 1e-2) < 1e-9
    assert abs(opt2.muon.lr - 1e-2) < 1e-9


def test_guarded_step_skips_nan_and_inf_without_corrupting_weights_or_momentum():
    torch.manual_seed(7)
    net = nn.Sequential(
        nn.Linear(64, 64),
        nn.GELU(),
        nn.Linear(64, 1),
    )
    opt = HybridMuonAdam(net, adam_lr=1e-3, muon_lr=2e-3, min_dim=64)

    x = torch.randn(8, 64)
    ((net(x) ** 2).mean()).backward()
    _gn, skipped = opt.guarded_step(max_norm=1.0)
    assert not skipped

    snap_params = [p.detach().clone() for p in net.parameters()]
    snap_muon_buf = {k: v.clone() for k, v in opt.muon.buf.items()}

    # Inject NaN gradient on one Muon weight and Inf on one Adam bias
    opt.zero_grad(set_to_none=True)
    ((net(x) ** 2).mean()).backward()
    net[0].weight.grad[0, 0] = float("nan")
    net[2].bias.grad[0] = float("inf")

    gn, skipped = guarded_opt_step(net, opt, max_norm=1.0)
    assert skipped
    assert not torch.isfinite(torch.tensor(gn))

    for p, p_old in zip(net.parameters(), snap_params):
        assert torch.equal(p.detach(), p_old)
    for k, b_old in snap_muon_buf.items():
        assert torch.equal(opt.muon.buf[k], b_old)


def test_orthogonalize_cpu_fp32_fast_and_cuda_bf16_preserved():
    torch.manual_seed(11)
    g_cpu = torch.randn(2, 64, 128, dtype=torch.float32)
    orth_cpu = orthogonalize(g_cpu, steps=5)
    assert orth_cpu.dtype == torch.float32
    svals = torch.linalg.svdvals(orth_cpu)
    assert float(svals.min()) > 0.65
    assert float(svals.max()) < 1.25

    a, b, c = 3.4445, -4.7750, 2.0315
    x = g_cpu.bfloat16()
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(5):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    assert float((orth_cpu - x.float()).abs().max()) < 3.5e-2
    cos_cpu = float(torch.nn.functional.cosine_similarity(orth_cpu.flatten(), x.float().flatten(), dim=0))
    assert cos_cpu > 0.999

    if torch.cuda.is_available():
        g_cuda = g_cpu.cuda()
        orth_cuda = orthogonalize(g_cuda, steps=5)
        assert orth_cuda.dtype == torch.bfloat16
        assert float((orth_cuda.float().cpu() - orth_cpu).abs().max()) < 3.5e-2
