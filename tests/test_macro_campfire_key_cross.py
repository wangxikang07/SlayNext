"""Unit tests for the campfire x key-state x vitality cross ("Recall channel").

Context: docs/PROJECT_HANDOVER_2026-10-18.md §7 route 1. The base MLP sees the
owned-key bits (obs[420:423]) and the campfire option one-hot (desc[282:289]) as
*additive* inputs, so the score of RECALL cannot depend on which keys are already
owned. These tests pin the three properties the fix must have:

1. zero drift  - a legacy checkpoint's scores are bit-identical (the new head is
   exactly zero at t=0, so no deployed behaviour can change on load);
2. key-conditionality - once trained, the head changes a campfire candidate's
   score when the key bits change, and ONLY campfire candidates are affected;
3. reward parity - `macro_step_rewards` (extracted so counterfactual branches are
   scored with the trainer's own objective) reproduces the legacy inline formula.
"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "slay_next"))

from slay_next.models.macro_scorer import MacroScorer, graft_scorer_state_dict
from slay_next.training.train_coevolution import (
    DT_REST, OFF_DTYPE, OFF_REST, macro_step_rewards, counterfactual_campfire_loss,
)

DESC_OFF_DTYPE = OFF_DTYPE
DESC_OFF_REST = OFF_REST


def _campfire_row(option: int, obs) -> torch.Tensor:
    d = [0.0] * 368
    d[DESC_OFF_DTYPE + DT_REST] = 1.0
    d[DESC_OFF_REST + option] = 1.0
    return torch.tensor(list(obs) + d, dtype=torch.float32)


def _obs(keys, floor=49, hp_ratio=0.83) -> list[float]:
    o = [0.0] * 423
    o[0] = hp_ratio
    o[1] = 1.0
    o[3] = floor / 60.0
    o[420], o[421], o[422] = [1.0 if k else 0.0 for k in keys]
    return o


def test_zero_drift_when_loading_legacy_checkpoint():
    """788 -> 791 graft must leave every score bit-identical (keys are all 0)."""
    torch.manual_seed(0)
    old = MacroScorer(input_dim=788, aux_dim=2)
    old.eval()
    grafted = graft_scorer_state_dict(old.state_dict(), target_obs_dim=423, target_aux_dim=4)
    new = MacroScorer(input_dim=791, aux_dim=4)
    new.load_state_dict(grafted)
    new.eval()

    torch.manual_seed(1)
    x_old = torch.randn(6, 788)
    x_new = torch.zeros(6, 791)
    x_new[:, :420] = x_old[:, :420]
    x_new[:, 420:423] = 0.0
    x_new[:, 423:] = x_old[:, 420:]
    with torch.no_grad():
        a = old(x_old)
        b = new(x_new)
    assert (a - b).abs().max().item() < 1e-6


def test_campfire_head_is_exactly_zero_at_init():
    torch.manual_seed(2)
    net = MacroScorer(input_dim=791, aux_dim=4)
    net.eval()
    x = torch.stack([_campfire_row(o, _obs((False, True, True))) for o in range(6)])
    with torch.no_grad():
        assert net.camp_key_cross[2].weight.abs().max().item() == 0.0
        assert net._campfire_key_score(x).abs().max().item() == 0.0


def test_head_is_key_conditional_and_gated_to_campfire():
    torch.manual_seed(3)
    net = MacroScorer(input_dim=791, aux_dim=4)
    net.eval()
    # Make the head active (as if trained) without touching the base trunk.
    with torch.no_grad():
        net.camp_key_cross[0].weight.normal_(std=0.05)
        net.camp_key_cross[2].weight.normal_(std=0.5)
        net.camp_key_cross[2].bias.zero_()

    recall_row = _campfire_row(2, _obs((False, False, False)))
    row_two_keys = _campfire_row(2, _obs((False, True, True)))
    with torch.no_grad():
        s_zero = net(recall_row.unsqueeze(0)).item()
        s_two = net(row_two_keys.unsqueeze(0)).item()
    assert abs(s_two - s_zero) > 1e-3, "score must react to the owned-key bits"

    # A non-campfire candidate (card reward) must be untouched by the head:
    # the residual is gated on desc[OFF_DTYPE + DT_REST] inside forward(). The
    # proof is "switching the head off does not change this row's score".
    card_d = [0.0] * 368
    card_d[DESC_OFF_DTYPE + 4] = 1.0  # DT_CARD
    card_d[5] = 1.0                   # a card slot
    row_card = torch.tensor(_obs((False, True, True)) + card_d, dtype=torch.float32)
    with torch.no_grad():
        s_active = net(row_card.unsqueeze(0)).item()
        saved = net.camp_key_cross[2].weight.clone()
        net.camp_key_cross[2].weight.zero_()
        s_off = net(row_card.unsqueeze(0)).item()
        net.camp_key_cross[2].weight.copy_(saved)
    assert abs(s_active - s_off) < 1e-6


def test_campfire_head_receives_gradient_at_t0():
    """The output layer is zero-initialised but must be the first thing to learn."""
    torch.manual_seed(4)
    net = MacroScorer(input_dim=791, aux_dim=4)
    opt = torch.optim.Adam(net.camp_key_cross.parameters(), lr=1e-2)
    x = torch.stack([_campfire_row(o, _obs((False, True, True))) for o in range(6)])
    scores = net(x)
    # hinge: RECALL (index 2) should beat the best other candidate by 1.0
    others = torch.cat([scores[0:2], scores[3:]])
    loss = torch.relu(1.0 - (scores[2] - others.max()))
    loss.backward()
    w_before = net.camp_key_cross[2].weight.detach().clone()
    opt.step()
    assert net.camp_key_cross[2].weight.grad is not None
    assert net.camp_key_cross[2].weight.grad.abs().max().item() > 0.0
    assert not torch.equal(w_before, net.camp_key_cross[2].weight)


def test_macro_step_rewards_matches_legacy_formula():
    """Reward parity: extracted function == the inline formula it replaced."""
    records = [
        (None, None, 0, 5, 60, 80, False),
        (None, None, 0, 6, 58, 80, False),
        (None, None, 2, 10, 50, 80, True),
        (None, None, 0, 12, 40, 80, False),
    ]
    final_floor, final_hp, max_hp = 13, 30, 80
    rewards = macro_step_rewards(records, final_floor, final_hp, max_hp, False)

    expected = []
    T = len(records)
    for idx in range(T):
        p_floor, p_hp, p_max_hp = records[idx][3], records[idx][4], records[idx][5]
        if idx + 1 < T:
            n_floor, n_hp, n_max_hp = records[idx + 1][3], records[idx + 1][4], records[idx + 1][5]
            step_win = 0.0
        else:
            n_floor, n_hp, n_max_hp = final_floor, final_hp, max_hp
            step_win = 0.0
        expected.append(
            max(0, n_floor - p_floor) / 55.0
            + 0.08 * (float(n_hp) / max(1, n_max_hp))
            + step_win
        )
    assert rewards == pytest.approx(expected, rel=0, abs=1e-12)

    # Heart win pays the terminal bounty on the last transition only.
    heart = macro_step_rewards(records, 56, 40, 80, True)
    base = macro_step_rewards(records, 56, 40, 80, False)
    assert heart[-1] - base[-1] == pytest.approx(3.0 + 0.5 * (40.0 / 80.0), abs=1e-12)
    assert all(abs(heart[i] - base[i]) < 1e-12 for i in range(T - 1))


def _sample(adv: float, keys=(False, True, True)) -> dict:
    obs = _obs(keys)
    descs = []
    for o in range(6):
        d = [0.0] * 368
        d[DESC_OFF_DTYPE + DT_REST] = 1.0
        d[DESC_OFF_REST + o] = 1.0
        descs.append(d)
    return {"obs": obs, "descs": descs, "target_idx": 2, "adv": adv}


def test_counterfactual_loss_is_gated_on_positive_advantage():
    """The distillation term must never teach an action the simulator scored worse."""
    torch.manual_seed(5)
    net = MacroScorer(input_dim=791, aux_dim=4)
    assert counterfactual_campfire_loss(net, [_sample(-0.5)], weight=1.0) is None
    loss = counterfactual_campfire_loss(net, [_sample(+0.13)], weight=1.0)
    assert loss is not None and loss.item() > 0.0


def test_counterfactual_loss_raises_the_recall_score():
    torch.manual_seed(6)
    net = MacroScorer(input_dim=791, aux_dim=4)
    cfg = [p for n, p in net.named_parameters() if n.startswith("camp_key_cross")]
    opt = torch.optim.Adam(cfg, lr=5e-2)
    sample = _sample(+0.13)
    obs = torch.tensor(sample["obs"], dtype=torch.float32)
    descs = [torch.tensor(d, dtype=torch.float32) for d in sample["descs"]]

    def margin():
        with torch.no_grad():
            s = net.score(obs, descs)
            others = torch.cat([s[:2], s[3:]])
            return (s[2] - others.max()).item()

    before = margin()
    for _ in range(40):
        opt.zero_grad()
        loss = counterfactual_campfire_loss(net, [sample], margin=1.0, weight=1.0)
        loss.backward()
        opt.step()
    after = margin()
    assert after > before + 0.2, f"Recall margin did not improve: {before:.3f} -> {after:.3f}"
