"""Regression tests for Pure PPO updates, grad accumulation, HL-detach, and guarded Muon stepping."""
from __future__ import annotations

import types
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slay_next.models.entity_transformer import EntityTransformer
from slay_next.models.macro_scorer import MacroCritic, MacroScorer
from slay_next.training.battle_ppo import BattleReplayRingBuffer, run_battle_ppo_distill_update
from slay_next.training.macro_features import BATTLE_ACTION_DIM, BATTLE_OBS_DIM, INPUT_DIM, OBS_DIM
from slay_next.training.macro_ppo import EMA, run_macro_ppo_update
from slay_next.training.muon import HybridMuonAdam, guarded_opt_step


def _synthetic_battle_batch(n: int = 64, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    mask = np.zeros((n, BATTLE_ACTION_DIM), dtype=np.float32)
    mask[:, :5] = 1.0
    mask[:, 75] = 1.0
    acts = rng.integers(0, 5, size=n, dtype=np.int64)
    target_pi = mask / mask.sum(axis=-1, keepdims=True)
    return {
        "obs": rng.normal(0.0, 0.25, size=(n, BATTLE_OBS_DIM)).astype(np.float32),
        "mask": mask,
        "action": acts,
        "is_teacher": np.zeros(n, dtype=np.float32),
        "old_log_prob": np.full(n, -1.8, dtype=np.float32),
        "beh_log_prob": np.full(n, -1.8, dtype=np.float32),
        "target_pi": target_pi.astype(np.float32),
        "target_val": rng.uniform(-2.0, 4.0, size=n).astype(np.float32),
        "pred_val": np.zeros(n, dtype=np.float32),
        "gae_adv": rng.normal(0.0, 1.0, size=n).astype(np.float32),
        "target_win": rng.integers(0, 2, size=n).astype(np.float32),
        "target_hp_delta": rng.normal(0.0, 0.1, size=n).astype(np.float32),
        "target_dmg": rng.uniform(0.0, 0.5, size=n).astype(np.float32),
        "is_hard": np.zeros(n, dtype=np.float32),
        "kl_div": np.zeros(n, dtype=np.float32),
        "sims_used": np.zeros(n, dtype=np.float32),
    }


def _synthetic_macro_results(n_games: int = 4, steps_per_game: int = 4, seed: int = 11) -> list[dict]:
    rng = np.random.default_rng(seed)
    desc_dim = INPUT_DIM - OBS_DIM
    out = []
    for g in range(n_games):
        traj = []
        obs_seq = [rng.normal(0.0, 0.2, size=(OBS_DIM,)).astype(np.float32) for _ in range(steps_per_game + 1)]
        for t in range(steps_per_game):
            k = 3
            descs = [rng.normal(0.0, 0.2, size=(desc_dim,)).astype(np.float32) for _ in range(k)]
            chosen = int(t % k)
            done = 1.0 if t == steps_per_game - 1 else 0.0
            rew = float(0.2 + 0.1 * g) if done > 0.5 else 0.02
            traj.append((obs_seq[t], descs, chosen, rew, obs_seq[t + 1], done, 0, 0, -np.log(k)))
        out.append({
            "macro_traj": traj,
            "floor": 18 + g * 5,
            "is_act3_clear": False,
            "is_heart_win": False,
        })
    return out


def test_battle_ppo_grad_accum_and_skip_replay_with_muon():
    torch.manual_seed(0)
    net = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4)
    ema = EMA(net, decay=0.995)
    opt = HybridMuonAdam(net, adam_lr=3e-4, muon_lr=2e-3)
    buf = BattleReplayRingBuffer(capacity=16, obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM)
    # Seed non-empty replay buffer to verify skip_replay=True truly bypasses Track B replay.
    batch = _synthetic_battle_batch(n=64)
    buf.append_batch(
        batch["obs"][:8], batch["mask"][:8], batch["action"][:8], batch["old_log_prob"][:8],
        batch["target_pi"][:8], batch["target_val"][:8], batch["target_win"][:8],
        batch["target_hp_delta"][:8], batch["target_dmg"][:8], np.ones(8, dtype=np.float32),
    )

    res = run_battle_ppo_distill_update(
        net, ema, opt, batch, buf,
        device=torch.device("cpu"), amp_dtype=torch.bfloat16, use_amp=False,
        battle_epochs=1, battle_batch_size=16, value_loss_mode="hl_gauss",
        grad_accum=2, entropy_coef=0.025, hl_detach=True, skip_replay=True,
    )
    assert res["ppo_samples"] == 64
    assert res["distill_samples"] == 0
    assert res["total_steps"] == 4
    assert res["opt_steps"] == 2
    assert res["skipped_nonfinite"] == 0
    assert np.isfinite(res["battle_loss_val"])
    for p in net.parameters():
        assert torch.isfinite(p).all()


def test_macro_ppo_update_with_muon_and_hl_detach():
    torch.manual_seed(1)
    macro_net = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    macro_critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    ema_macro = EMA(macro_net, decay=0.995)
    opt_macro = HybridMuonAdam(macro_net, adam_lr=3e-4, muon_lr=2e-3)
    opt_critic = HybridMuonAdam(macro_critic, adam_lr=6e-4, muon_lr=2e-3)

    args = types.SimpleNamespace(
        macro_grpo_coef=0.0,
        macro_seed_group_size=1,
        macro_epochs=2,
        macro_is_ratio=True,
        macro_clip_ratio=0.2,
        macro_aux_head_coef=0.0,
        aux_act3_target="clear",
        macro_entropy=0.02,
        macro_target_kl=0.0,
        macro_critic_loss="hl_gauss",
        macro_campfire_gauge_coef=0.0,
        macro_card_gauge_coef=0.0,
        campfire_cf_coef=0.0,
        campfire_cf_min_adv=1e-6,
        hl_detach=True,
    )
    results = _synthetic_macro_results()
    out = run_macro_ppo_update(
        macro_net, macro_critic, ema_macro, opt_macro, opt_critic,
        results, alpha_act2=0.5, alpha_act3=0.5, alpha_heart=0.0, args=args, hl_detach=True,
    )
    assert out["macro_has_steps"] is True
    assert out["est_diag"]["epochs_ran"] == 2
    assert out["est_diag"]["skipped_nonfinite"] == 0
    assert torch.isfinite(out["tot_macro_loss"])


def test_hl_detach_blocks_backbone_gradients_and_nan_guard_skips():
    torch.manual_seed(2)
    bnet = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4)
    obs = torch.randn(4, BATTLE_OBS_DIM)
    tgt = torch.tensor([1.0, -2.0, 3.0, 0.5])

    bnet.zero_grad(set_to_none=True)
    _, _, _, _, _, hl_logits_det = bnet(obs, return_aux=True, return_vwin=True, return_hl=True, hl_detach=True)
    bnet.value_hl_head.loss(hl_logits_det, tgt, reduction="mean").backward()
    b_hl_grads = []
    for name, p in bnet.named_parameters():
        if name.startswith("value_hl_head."):
            assert p.grad is not None
            b_hl_grads.append(float(p.grad.abs().max().item()))
        else:
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"leaked grad into {name}"
    assert any(g > 0.0 for g in b_hl_grads)

    bnet.zero_grad(set_to_none=True)
    _, _, _, _, _, hl_logits_att = bnet(obs, return_aux=True, return_vwin=True, return_hl=True, hl_detach=False)
    # Give proj[2] non-zero weights so gradient flows through ReLU -> proj[0] -> backbone in one step.
    with torch.no_grad():
        bnet.value_hl_head.proj[2].weight.normal_(std=0.02)
    bnet.zero_grad(set_to_none=True)
    _, _, _, _, _, hl_logits_att = bnet(obs, return_aux=True, return_vwin=True, return_hl=True, hl_detach=False)
    bnet.value_hl_head.loss(hl_logits_att, tgt, reduction="mean").backward()
    backbone_grads = [
        float(p.grad.abs().max().item())
        for n, p in bnet.named_parameters()
        if not n.startswith("value_hl_head.") and p.grad is not None
    ]
    assert any(g > 0.0 for g in backbone_grads)

    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    mobs = torch.randn(4, OBS_DIM)
    mret = torch.tensor([0.5, 1.0, -0.5, 0.2])
    critic.zero_grad(set_to_none=True)
    _, mhl_det = critic(mobs, return_dist=True, hl_detach=True)
    critic.hl_head.loss(mhl_det, mret, reduction="mean").backward()
    c_hl_grads = []
    for name, p in critic.named_parameters():
        if name.startswith("hl_head."):
            assert p.grad is not None
            c_hl_grads.append(float(p.grad.abs().max().item()))
        else:
            assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"leaked grad into critic {name}"
    assert any(g > 0.0 for g in c_hl_grads)

    # Verify guarded_opt_step polarity: NaN gradient returns skipped=True and leaves weights untouched.
    opt_c = HybridMuonAdam(critic, adam_lr=3e-4, muon_lr=2e-3)
    critic.zero_grad(set_to_none=True)
    before = {n: p.detach().clone() for n, p in critic.named_parameters()}
    first_p = next(critic.parameters())
    first_p.grad = torch.full_like(first_p, float("nan"))
    gnorm, skipped = guarded_opt_step(critic, opt_c, max_norm=1.0)
    assert skipped is True
    assert not np.isfinite(gnorm)
    for n, p in critic.named_parameters():
        assert torch.equal(p, before[n])
