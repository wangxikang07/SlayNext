"""Numerical and gradient equivalence tests for vectorized W1 macro PPO kernels."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))

from slay_next.models.macro_scorer import MacroCritic, MacroScorer
from slay_next.training.macro_ppo import (
    _compute_macro_policy_and_entropy,
    compute_gae,
    compute_gae_batch,
)


def _reference_macro_policy_and_entropy(all_scores, items, advs, entropy_coef, use_is_ratio, clip_ratio):
    lps = []
    ents = []
    per_step = []
    ratios = []
    clipped = 0
    for idx, item in enumerate(items):
        scores = all_scores[idx]
        probs = torch.softmax(scores, dim=0)
        log_probs = torch.log_softmax(scores, dim=0)
        lp = log_probs[item[2]]
        lps.append(lp)
        ents.append(-(probs * log_probs).sum())
        if use_is_ratio:
            beh = item[8] if len(item) > 8 else None
            if beh is not None and np.isfinite(beh):
                ratio = torch.exp(lp - float(beh))
                adv_i = float(advs[idx])
                unclipped = ratio * adv_i
                clipped_t = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * adv_i
                per_step.append(-torch.min(unclipped, clipped_t))
                r_val = float(ratio.item())
                ratios.append(r_val)
                if r_val > 1.0 + clip_ratio or r_val < 1.0 - clip_ratio:
                    clipped += 1
            else:
                per_step.append(-(lp * float(advs[idx])))
    if per_step:
        p_loss = torch.stack(per_step).sum()
    else:
        adv_t = torch.tensor(advs, dtype=all_scores[0].dtype, device=all_scores[0].device)
        p_loss = -(torch.stack(lps) * adv_t).sum()
    e_loss = -(torch.stack(ents).sum()) * entropy_coef
    diag = {"is_ratio_enabled": bool(ratios)}
    if ratios:
        diag["ratio_mean"] = float(sum(ratios) / len(ratios))
        diag["ratio_min"] = float(min(ratios))
        diag["ratio_max"] = float(max(ratios))
        diag["clip_frac"] = float(clipped) / len(ratios)
    return p_loss + e_loss, diag


def _make_fake_traj(rng: np.random.Generator, obs_dim: int, desc_dim: int, n_steps: int, with_beh: bool = True):
    traj = []
    for t in range(n_steps):
        k = int(rng.integers(1, 9))
        obs = rng.standard_normal(obs_dim).astype(np.float32) * 0.25
        next_obs = rng.standard_normal(obs_dim).astype(np.float32) * 0.25
        descs = (rng.standard_normal((k, desc_dim)).astype(np.float32) * 0.25).tolist()
        chosen = int(rng.integers(0, k))
        rew = float(rng.normal(0.0, 0.5))
        done = 1.0 if t == n_steps - 1 else 0.0
        beh = float(rng.normal(-1.0, 0.4)) if (with_beh and (t % 3 != 1)) else None
        if beh is not None:
            traj.append((obs, descs, chosen, rew, next_obs, done, "MAP", [], beh))
        else:
            traj.append((obs, descs, chosen, rew, next_obs, done, "MAP", []))
    return traj


@pytest.mark.parametrize("use_is_ratio", [False, True])
def test_vectorized_macro_loss_and_grads_match_reference(use_is_ratio):
    torch.manual_seed(7)
    rng = np.random.default_rng(123)
    obs_dim, desc_dim = 491, 369
    net = MacroScorer(obs_dim=obs_dim, desc_dim=desc_dim)
    traj = _make_fake_traj(rng, obs_dim, desc_dim, n_steps=24, with_beh=True)
    items = [(it[0], it[1]) for it in traj]
    advs = rng.standard_normal(len(traj)).astype(np.float32).tolist()

    # Reference scalar path
    net.zero_grad(set_to_none=True)
    ref_scores = net.score_many(items)
    ref_loss, ref_diag = _reference_macro_policy_and_entropy(
        ref_scores, traj, advs, entropy_coef=0.03, use_is_ratio=use_is_ratio, clip_ratio=0.2,
    )
    ref_loss.backward()
    ref_grads = [p.grad.detach().clone() for p in net.parameters() if p.grad is not None]

    # Padded vectorized path
    net.zero_grad(set_to_none=True)
    scores_pad, valid_mask, _lengths = net.score_many_padded(items)
    diag = {}
    vec_loss = _compute_macro_policy_and_entropy(
        (scores_pad, valid_mask), traj, advs, entropy_coef=0.03,
        use_is_ratio=use_is_ratio, clip_ratio=0.2, diag=diag,
        dtype=torch.float32, device=torch.device("cpu"),
    )
    vec_loss.backward()
    vec_grads = [p.grad.detach().clone() for p in net.parameters() if p.grad is not None]

    assert abs(float(vec_loss.item()) - float(ref_loss.item())) < 1e-5
    assert diag["is_ratio_enabled"] == ref_diag["is_ratio_enabled"]
    if ref_diag["is_ratio_enabled"]:
        assert diag["ratio_mean"] == pytest.approx(ref_diag["ratio_mean"], abs=1e-5)
        assert diag["ratio_min"] == pytest.approx(ref_diag["ratio_min"], abs=1e-5)
        assert diag["ratio_max"] == pytest.approx(ref_diag["ratio_max"], abs=1e-5)
        assert diag["clip_frac"] == pytest.approx(ref_diag["clip_frac"], abs=1e-5)

    assert len(vec_grads) == len(ref_grads)
    max_g_diff = max(float((vg - rg).abs().max().item()) for vg, rg in zip(vec_grads, ref_grads))
    assert max_g_diff < 1e-5


def test_compute_gae_batch_matches_single_trajectory_calls():
    torch.manual_seed(11)
    rng = np.random.default_rng(456)
    critic = MacroCritic(obs_dim=491, aux_dim=4)
    critic.eval()
    trajs = [
        _make_fake_traj(rng, 491, 369, n_steps=12),
        [],
        _make_fake_traj(rng, 491, 369, n_steps=19),
    ]
    batched_advs, batched_rets = compute_gae_batch(
        critic, trajs, gamma=0.995, gae_lambda=0.98, alpha_act2=0.7, alpha_act3=0.4, alpha_heart=0.2,
    )
    for tr, ba, br in zip(trajs, batched_advs, batched_rets):
        sa, sr = compute_gae(
            critic, tr, gamma=0.995, gae_lambda=0.98, alpha_act2=0.7, alpha_act3=0.4, alpha_heart=0.2,
        )
        assert len(ba) == len(sa)
        assert len(br) == len(sr)
        if sa:
            assert np.allclose(ba, sa, atol=1e-6)
            assert np.allclose(br, sr, atol=1e-6)


@pytest.mark.parametrize("obs_dim,desc_dim", [(491, 369), (420, 368)])
def test_score_decisions_grouped_matches_forward_values_and_gradients(obs_dim, desc_dim):
    torch.manual_seed(17)
    rng = np.random.default_rng(789)
    net = MacroScorer(obs_dim=obs_dim, desc_dim=desc_dim)
    traj = _make_fake_traj(rng, obs_dim, desc_dim, n_steps=16, with_beh=True)
    items = [(it[0], it[1]) for it in traj]

    # Reference full forward
    net.zero_grad(set_to_none=True)
    ref_list = net.score_many(items)
    ref_flat = torch.cat(ref_list, dim=0)
    (ref_flat ** 2).sum().backward()
    ref_grads = [p.grad.detach().clone() for p in net.parameters() if p.grad is not None]

    # Grouped unique-obs forward
    net.zero_grad(set_to_none=True)
    obs_u = torch.as_tensor(np.stack([it[0] for it in items], axis=0), dtype=torch.float32)
    desc_chunks = []
    row_idx = []
    for i, (_o, descs) in enumerate(items):
        d = np.asarray(descs, dtype=np.float32)
        desc_chunks.append(d)
        row_idx.extend([i] * d.shape[0])
    desc_t = torch.as_tensor(np.concatenate(desc_chunks, axis=0), dtype=torch.float32)
    row_t = torch.as_tensor(row_idx, dtype=torch.long)

    grp_flat, e_deck_u = net.score_decisions_grouped(obs_u, desc_t, row_t, return_deck_embed=True)
    assert torch.allclose(e_deck_u, net.encode_deck(obs_u), atol=1e-6)
    assert torch.allclose(grp_flat, ref_flat, atol=1e-5)
    (grp_flat ** 2).sum().backward()
    grp_grads = [p.grad.detach().clone() for p in net.parameters() if p.grad is not None]

    assert len(grp_grads) == len(ref_grads)
    max_g_diff = max(float((gg - rg).abs().max().item()) for gg, rg in zip(grp_grads, ref_grads))
    assert max_g_diff < 1e-5
