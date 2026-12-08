"""Tests for tools/pool_distill.py snapshot-ensemble KL distillation."""
from __future__ import annotations

import copy
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slay_next.models.entity_transformer import EntityTransformer
from slay_next.models.macro_scorer import MacroCritic, MacroScorer
from slay_next.training.macro_features import BATTLE_ACTION_DIM, BATTLE_OBS_DIM, INPUT_DIM, OBS_DIM
from tools.pool_distill import (
    distill_battle_pool,
    distill_macro_pool,
    load_battle_snapshots,
    load_macro_snapshots,
)


def _perturbed_copy(mod: torch.nn.Module, std: float, seed: int):
    g = torch.Generator().manual_seed(seed)
    c = copy.deepcopy(mod)
    with torch.no_grad():
        for p in c.parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * std)
    return c


def test_distill_battle_pool_reduces_ensemble_kl(tmp_path: Path):
    torch.manual_seed(10)
    base = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4)
    for idx in range(3):
        t = _perturbed_copy(base, std=0.15, seed=100 + idx)
        torch.save({"model_state_dict": t.state_dict(), "ema": t.state_dict(), "done": idx * 100}, tmp_path / f"battle_u{idx:05d}.pt")

    teachers, last_ckpt = load_battle_snapshots(tmp_path, device="cpu")
    assert len(teachers) == 3

    obs = torch.randn(48, BATTLE_OBS_DIM)
    mask = torch.zeros(48, BATTLE_ACTION_DIM)
    mask[:, :6] = 1.0
    mask[:, 75] = 1.0

    out_path = tmp_path / "distilled_battle.pt"
    _, stats = distill_battle_pool(
        teachers, obs, mask, out_path=out_path, base_ckpt=last_ckpt,
        steps=40, lr=5e-4, batch_size=24, device="cpu",
    )
    assert stats["final_kl"] < stats["init_kl"]
    assert out_path.exists()
    loaded = torch.load(out_path, map_location="cpu", weights_only=False)
    assert loaded["pool_distilled"] == 3
    check = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4)
    check.load_state_dict(loaded["model_state_dict"], strict=True)


def test_distill_macro_pool_reduces_ensemble_kl(tmp_path: Path):
    torch.manual_seed(20)
    actor = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    for idx in range(3):
        a = _perturbed_copy(actor, std=0.25, seed=200 + idx)
        c = _perturbed_copy(critic, std=0.15, seed=300 + idx)
        torch.save({"net": a.state_dict(), "ema": a.state_dict(), "critic": c.state_dict(), "done": idx * 100}, tmp_path / f"macro_u{idx:05d}.pt")

    teachers, last_ckpt = load_macro_snapshots(tmp_path, device="cpu")
    assert len(teachers) == 3

    rng = np.random.default_rng(42)
    desc_dim = INPUT_DIM - OBS_DIM
    items = [
        (
            rng.normal(0.0, 0.3, size=(OBS_DIM,)).astype(np.float32),
            [rng.normal(0.0, 0.3, size=(desc_dim,)).astype(np.float32) for _ in range(4)],
        )
        for _ in range(24)
    ]
    out_path = tmp_path / "distilled_macro.pt"
    _, _, stats = distill_macro_pool(
        teachers, items, out_path=out_path, base_ckpt=last_ckpt,
        steps=40, lr=1e-3, batch_size=12, device="cpu",
    )
    assert stats["final_kl"] < stats["init_kl"]
    assert out_path.exists()
    loaded = torch.load(out_path, map_location="cpu", weights_only=False)
    check_a = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    check_c = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    check_a.load_state_dict(loaded["net"], strict=True)
    check_c.load_state_dict(loaded["critic"], strict=True)
