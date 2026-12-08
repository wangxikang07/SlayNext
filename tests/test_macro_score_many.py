"""Batched macro scoring: `score_many` must equal per-decision `score`.

Context (measured 2026-10-18): the macro PPO update cost 7.1-20.3 s per 64-game
batch because `game_loss` called `MacroScorer.score()` once per macro decision
(~3,000 decisions/batch). `score_many` concatenates every candidate row of every
decision into one matrix and forwards once. That is only acceptable if it is the
SAME function, so this test pins equality (and the gradient path through it).
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "slay_next"))

from slay_next.models.macro_scorer import MacroScorer
from slay_next.training.train_coevolution import game_loss, MacroCritic


def _model():
    torch.manual_seed(0)
    net = MacroScorer(input_dim=791, aux_dim=4)
    net.eval()
    return net


def _decisions(rng, n, k_range=(1, 6)):
    items = []
    for _ in range(n):
        o = torch.rand(423, generator=rng).tolist()
        k = int(torch.randint(k_range[0], k_range[1] + 1, (1,), generator=rng).item())
        descs = [torch.rand(368, generator=rng).tolist() for _ in range(k)]
        items.append((o, descs))
    return items


def test_score_many_matches_per_decision_scores():
    net = _model()
    rng = torch.Generator().manual_seed(7)
    items = _decisions(rng, 40)
    batched = net.score_many(items)
    assert len(batched) == len(items)
    for (o, descs), got in zip(items, batched):
        want = net.score(torch.tensor(o), descs)
        assert got.shape == want.shape
        assert torch.allclose(got, want, atol=1e-5, rtol=1e-4)


def test_score_many_handles_empty_candidate_lists():
    net = _model()
    rng = torch.Generator().manual_seed(8)
    items = _decisions(rng, 5)
    items.insert(2, (items[0][0], []))
    out = net.score_many(items)
    assert len(out) == len(items)
    assert out[2].numel() == 0
    assert net.score_many([]) == []


def test_score_many_gradients_reach_the_scorer():
    net = _model()
    rng = torch.Generator().manual_seed(9)
    items = _decisions(rng, 4)
    net.zero_grad()
    total = sum(s.sum() for s in net.score_many(items))
    total.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)


def test_game_loss_uses_one_batched_forward():
    """game_loss must not call score() per decision any more (that was the 7-20 s)."""
    net = _model()
    critic = MacroCritic(obs_dim=423, aux_dim=4)
    critic.eval()
    rng = torch.Generator().manual_seed(11)
    traj = []
    for o, descs in _decisions(rng, 12):
        base = [0.0] * 368
        traj.append((o, descs, 0, 0.0, o, 1.0, False, 3, None))
    calls = {"n": 0}
    orig = net.score

    def counting_score(*a, **kw):
        calls["n"] += 1
        return orig(*a, **kw)

    net.score = counting_score
    loss, _ = game_loss(net, critic, traj, [1.0 / len(traj)] * len(traj), [0.0] * len(traj), entropy_coef=0.0)
    assert calls["n"] == 0, "game_loss still calls score() per decision"
    assert torch.isfinite(loss)
