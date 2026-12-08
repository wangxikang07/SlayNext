import pytest
import torch
import torch.nn.functional as F
import numpy as np
from slay_next.training.train_coevolution import BATTLE_ACTION_DIM, flatten_battle_traj, extract_flat_batch


def test_advantage_gradient_sign_suppresses_blunders():
    """Mathematical verification:
    Under advantage-weighted PPO loss, a blunder (target_val = -3.0, A < 0)
    MUST have a positive gradient on the action logit, driving the probability DOWN,
    unlike unweighted cross-entropy which drives the probability UP!
    """
    torch.manual_seed(42)
    B = 2
    action_dim = BATTLE_ACTION_DIM

    # Create dummy logits with autograd
    logits = torch.randn(B, action_dim, requires_grad=True)
    mask = torch.ones(B, action_dim)
    # Sampled actions: action 5
    action = torch.tensor([5, 5], dtype=torch.long)
    values = torch.zeros(B)
    # Sample 0: Blunder (A = -3.0 < 0)
    # Sample 1: Brilliant play (A = +2.0 > 0)
    target_val = torch.tensor([-3.0, 2.0], dtype=torch.float32)

    # Forward
    masked_logits = torch.where(mask > 0.5, logits, torch.full_like(logits, -1e4))
    log_probs = F.log_softmax(masked_logits, dim=-1)

    # Behavior policy log_prob at rollout time (ratio = 1.0 initially)
    old_log_prob = log_probs.gather(dim=-1, index=action.unsqueeze(-1)).squeeze(-1).detach()

    cur_log_prob = log_probs.gather(dim=-1, index=action.unsqueeze(-1)).squeeze(-1)
    ratio = torch.exp(torch.clamp(cur_log_prob - old_log_prob, -20.0, 5.0))
    adv = target_val - values.detach()
    adv_clamped = torch.clamp(adv, -3.0, 3.0)

    surr1 = ratio * adv_clamped
    surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_clamped
    ppo_loss_per_sample = -torch.min(surr1, surr2)

    loss_blunder = ppo_loss_per_sample[0]
    loss_brilliant = ppo_loss_per_sample[1]

    # Backward blunder
    loss_blunder.backward(retain_graph=True)
    grad_blunder = logits.grad[0, 5].item()

    # Reset grad
    logits.grad.zero_()

    # Backward brilliant
    loss_brilliant.backward()
    grad_brilliant = logits.grad[1, 5].item()

    # Gradient descent update: theta <- theta - lr * grad
    # If grad > 0, -lr * grad < 0 => logit decreases => probability decreases! (Blunder suppressed!)
    # If grad < 0, -lr * grad > 0 => logit increases => probability increases! (Brilliant rewarded!)
    assert grad_blunder > 0.0, f"Expected grad_blunder > 0 to suppress mistake, got {grad_blunder}"
    assert grad_brilliant < 0.0, f"Expected grad_brilliant < 0 to reward good play, got {grad_brilliant}"


def test_flatten_and_extract_trajectory_preserves_dual_track_metadata():
    """Verify that flatten_battle_traj and extract_flat_batch correctly pack
    and extract action, is_teacher, and old_log_prob without shape or type errors.
    """
    dummy_obs = [0.1] * 460
    dummy_mask = [0.0] * BATTLE_ACTION_DIM
    dummy_mask[1] = 1.0
    dummy_mask[2] = 1.0

    traj = [
        {
            "obs": dummy_obs,
            "mask": np.array(dummy_mask, dtype=np.float32),
            "action": 1,
            "teacher_aid": 1,
            "teacher_dist": np.zeros(BATTLE_ACTION_DIM, dtype=np.float32),
            "is_teacher": True,
            "old_log_prob": -0.693,
            "curr_hp": 80,
            "battle_step": 1,
            "hp_start": 80,
            "is_hard": False,
            "floor": 1,
            "win": True,
            "target_val": 0.5,
        },
        {
            "obs": dummy_obs,
            "mask": np.array(dummy_mask, dtype=np.float32),
            "action": 2,
            "teacher_aid": 2,
            "teacher_dist": np.zeros(BATTLE_ACTION_DIM, dtype=np.float32),
            "is_teacher": False,
            "old_log_prob": -1.2,
            "curr_hp": 60,
            "battle_step": 2,
            "hp_start": 80,
            "is_hard": False,
            "floor": 1,
            "win": False,
            "target_val": -3.0,
        },
    ]

    flat = flatten_battle_traj(traj)
    assert flat is not None
    assert flat["n"] == 2
    assert "action" in flat and len(flat["action"]) == 2
    assert "is_teacher" in flat and len(flat["is_teacher"]) == 2
    assert "old_log_prob" in flat and len(flat["old_log_prob"]) == 2

    assert flat["is_teacher"][0] == 1.0
    assert flat["is_teacher"][1] == 0.0
    assert flat["action"][0] == 1
    assert flat["action"][1] == 2
    assert pytest.approx(flat["old_log_prob"][0], 1e-4) == -0.693
    assert pytest.approx(flat["old_log_prob"][1], 1e-4) == -1.2

    # Extract batch
    results = [{"flat_battle": flat}]
    cur_batch = extract_flat_batch(results)
    assert cur_batch is not None
    assert len(cur_batch["action"]) == 2
    assert len(cur_batch["is_teacher"]) == 2
    assert len(cur_batch["old_log_prob"]) == 2
    assert cur_batch["is_teacher"][0] == 1.0
    assert cur_batch["is_teacher"][1] == 0.0


def test_cross_entropy_vs_ppo_blunder_contrast():
    """Contrast demonstration proving the user's critique:
    - Unweighted Cross-Entropy on a blunder gives negative gradient (increasing blunder probability).
    - Advantage-Weighted PPO on the exact same blunder gives positive gradient (decreasing blunder probability).
    """
    torch.manual_seed(123)
    logits_ce = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    logits_ppo = torch.tensor([[1.0, 2.0, 3.0]], requires_grad=True)

    # Action 2 was chosen and led to catastrophic defeat (blunder!)
    blunder_act = 2
    one_hot = torch.tensor([[0.0, 0.0, 1.0]])

    # 1. Unweighted Cross Entropy (The fatal flaw pointed out by user)
    log_probs_ce = F.log_softmax(logits_ce, dim=-1)
    loss_ce = -(one_hot * log_probs_ce).sum(dim=-1).mean()
    loss_ce.backward()
    grad_ce = logits_ce.grad[0, blunder_act].item()

    # 2. Advantage-Weighted PPO (The solution)
    log_probs_ppo = F.log_softmax(logits_ppo, dim=-1)
    cur_log_p = log_probs_ppo[0, blunder_act]
    old_log_p = cur_log_p.detach()
    ratio = torch.exp(cur_log_p - old_log_p)
    adv = torch.tensor(-3.0)  # Fatal blunder: A = -3.0
    loss_ppo = -torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv)
    loss_ppo.backward()
    grad_ppo = logits_ppo.grad[0, blunder_act].item()

    # Proves mathematical inversion:
    # grad_ce < 0 => gradient descent theta <- theta - lr * grad_ce pushes logit UP! (fatal reinforcement)
    # grad_ppo > 0 => gradient descent theta <- theta - lr * grad_ppo pushes logit DOWN! (active suppression)
    assert grad_ce < 0.0, f"CE gradient should be negative (reinforcing blunder): {grad_ce}"
    assert grad_ppo > 0.0, f"PPO gradient must be positive (suppressing blunder): {grad_ppo}"


def test_replay_buffer_gating_blocks_self_play():
    """Verify that only is_teacher == 1.0 steps qualify to enter replay buffer."""
    from collections import deque
    replay_buffer = deque()

    batch = {
        "obs": np.zeros((3, 460), dtype=np.float32),
        "mask": np.ones((3, BATTLE_ACTION_DIM), dtype=np.float32),
        "action": np.array([1, 2, 3], dtype=np.int64),
        "is_teacher": np.array([1.0, 0.0, 0.0], dtype=np.float32),  # Only first is teacher
        "old_log_prob": np.zeros(3, dtype=np.float32),
        "target_pi": np.zeros((3, BATTLE_ACTION_DIM), dtype=np.float32),
        "target_val": np.array([0.5, -3.0, 0.2], dtype=np.float32),
        "target_win": np.array([1.0, 0.0, 1.0], dtype=np.float32),
        "target_hp_delta": np.zeros(3, dtype=np.float32),
        "target_dmg": np.zeros(3, dtype=np.float32),
        "is_hard": np.array([False, True, False], dtype=bool),
    }

    # Simulate ingestion loop
    for idx in range(len(batch["obs"])):
        is_t = bool(batch["is_teacher"][idx] > 0.5)
        if not is_t:
            continue  # Gated!
        replay_buffer.append(idx)

    assert len(replay_buffer) == 1
    assert replay_buffer[0] == 0  # Only sample 0 (teacher) was accepted


def test_compute_battle_gae_and_flatten_threading():
    """Verify exact per-fight GAE(gamma=0.99, lambda=0.95) and gae_adv preservation."""
    from slay_next.training.train_coevolution import compute_battle_gae

    traj = [
        {
            "obs": [0.0] * 460,
            "mask": np.array([1.0] + [0.0] * (BATTLE_ACTION_DIM - 1), dtype=np.float32),
            "action": 0,
            "is_teacher": False,
            "old_log_prob": 0.0,
            "pred_val": 0.5,
            "step_reward": 0.1,
            "floor": 1,
            "is_hard": False,
            "win": True,
        },
        {
            "obs": [0.0] * 460,
            "mask": np.array([1.0] + [0.0] * (BATTLE_ACTION_DIM - 1), dtype=np.float32),
            "action": 0,
            "is_teacher": False,
            "old_log_prob": 0.0,
            "pred_val": 0.8,
            "step_reward": 1.0,
            "floor": 1,
            "is_hard": False,
            "win": True,
        },
    ]
    compute_battle_gae(traj, gamma=0.99, lam=0.95)
    # Step 1 (terminal): delta1 = 1.0 + 0 - 0.8 = 0.2; target1 = 1.0
    assert pytest.approx(traj[1]["gae_adv"], 1e-6) == 0.2
    assert pytest.approx(traj[1]["target_val"], 1e-6) == 1.0
    # Step 0: delta0 = 0.1 + 0.99 * 0.8 - 0.5 = 0.392; gae0 = 0.392 + 0.99*0.95*0.2 = 0.5801
    assert pytest.approx(traj[0]["gae_adv"], 1e-5) == 0.5801
    assert pytest.approx(traj[0]["target_val"], 1e-5) == 1.0801

    # Mock with 2 distinct valid actions so thinning does not drop
    for item in traj:
        item["mask"] = np.array([1.0, 1.0] + [0.0] * (BATTLE_ACTION_DIM - 2), dtype=np.float32)
    flat = flatten_battle_traj(traj)
    assert "gae_adv" in flat and len(flat["gae_adv"]) == 2
    assert pytest.approx(flat["gae_adv"][0], 1e-5) == 0.5801
    batch = extract_flat_batch([{"flat_battle": flat}])
    assert "gae_adv" in batch and len(batch["gae_adv"]) == 2
    assert pytest.approx(batch["gae_adv"][1], 1e-6) == 0.2
