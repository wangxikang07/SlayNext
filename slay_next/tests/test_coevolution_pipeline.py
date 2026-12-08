"""Comprehensive verification tests for SlayNext suggestions 1, 2, 3, 4:
1. Streaming Producer-Consumer pipeline with Daemon Workers
2. Straggler elimination via dynamic per-game task streaming
3. Zero-disk shared memory model weight sync
4. MCTS Racing early stopping algorithm
"""
import copy
import multiprocessing as mp
import os
import sys
import time
import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import sts_rust_engine as E
from models.macro_scorer import MacroScorer, MacroCritic
from models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import (
    daemon_worker_coevolve,
    play_coevolve_game,
    compute_gae,
    game_loss,
    INPUT_DIM,
    OBS_DIM,
    DESC_DIM,
    BATTLE_OBS_DIM,
    BATTLE_ACTION_DIM,
    EMA,
)


def test_mcts_racing_algorithm_correctness():
    """Verify that MCTS with racing early stopping produces valid distributions and choices."""
    deck = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"] + ["Cleave"]
    env = E.RustFullRunEnv(seed=42, shaping_coef=0.02)

    # Step to first battle
    while env.phase_str() != "BATTLE":
        choices = env.valid_actions()
        if not choices:
            break
        env.step_macro(choices[0])

    assert env.phase_str() == "BATTLE"

    # Test MCTS racing with various simulation counts
    for sims in [15, 30, 50, 100]:
        best_aid, dist = env.get_battle_mcts(sims)
        assert 0 <= best_aid < BATTLE_ACTION_DIM, f"Invalid best action: {best_aid}"
        valid = env.valid_actions()
        assert best_aid in valid, f"Best action {best_aid} not in valid actions {valid}"
        sum_p = sum(dist)
        assert abs(sum_p - 1.0) < 1e-4, f"Distribution sum {sum_p} not normalized to 1.0"
        # The best action must have max or near-max probability
        assert dist[best_aid] >= max(dist) - 1e-5


def test_play_coevolve_game_training_and_eval():
    """Verify play_coevolve_game returns valid trajectories with soft CE and TD-decayed returns."""
    macro_net = MacroScorer(input_dim=INPUT_DIM).to("cpu")
    macro_net.eval()
    battle_net = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).to("cpu")
    battle_net.eval()

    # Test training game (train=True)
    res_train = play_coevolve_game(seed=123, macro_net=macro_net, battle_net=battle_net, train=True, mcts_sims=20)
    assert "floor" in res_train
    assert "win" in res_train
    assert "macro_traj" in res_train
    assert "battle_traj" in res_train
    assert res_train["floor"] >= 1

    # Check battle trajectory features for soft target CE & TD returns
    for step in res_train["battle_traj"]:
        assert "obs" in step
        assert len(step["obs"]) == BATTLE_OBS_DIM
        assert "mask" in step
        assert len(step["mask"]) == BATTLE_ACTION_DIM
        assert "teacher_aid" in step
        assert "teacher_dist" in step
        assert len(step["teacher_dist"]) == BATTLE_ACTION_DIM
        assert abs(step["teacher_dist"].sum() - 1.0) < 1e-3
        assert "target_val" in step
        assert "target_hp_delta" in step
        assert "target_dmg" in step
        assert "step_reward" in step
        assert "curr_hp" in step

    # Test eval game (train=False)
    res_eval = play_coevolve_game(seed=123, macro_net=macro_net, battle_net=battle_net, train=False, mcts_sims=20)
    assert "floor" in res_eval
    assert res_eval["floor"] >= 1


def test_streaming_daemon_worker_zero_disk():
    """Verify daemon workers receive tasks, execute in-memory weight updates, and stream results."""
    ctx = mp.get_context("spawn")

    shared_macro = MacroScorer(input_dim=INPUT_DIM).to("cpu")
    shared_macro.eval()
    shared_macro.share_memory()

    shared_battle = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).to("cpu")
    shared_battle.eval()
    shared_battle.share_memory()

    shared_macro_eval = MacroScorer(input_dim=INPUT_DIM).to("cpu")
    shared_macro_eval.eval()
    shared_macro_eval.share_memory()

    shared_battle_eval = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).to("cpu")
    shared_battle_eval.eval()
    shared_battle_eval.share_memory()

    shared_version = ctx.Value("i", 0)
    shared_eval_version = ctx.Value("i", 0)
    weight_lock = ctx.Lock()

    task_queue = ctx.Queue()
    result_queue = ctx.Queue()
    stop_event = ctx.Event()

    n_workers = 2
    workers = []
    for i in range(n_workers):
        p = ctx.Process(
            target=daemon_worker_coevolve,
            args=(
                i, task_queue, result_queue,
                shared_macro, shared_battle, shared_version,
                shared_macro_eval, shared_battle_eval, shared_eval_version,
                weight_lock, stop_event,
            ),
            daemon=True,
        )
        p.start()
        workers.append(p)

    try:
        # 1. Send training tasks
        for s in [501, 502, 503, 504]:
            task_queue.put(("TRAIN", s, 15, 0))

        results_train = []
        while len(results_train) < 4:
            msg = result_queue.get(timeout=30.0)
            assert msg[0] == "TRAIN"
            results_train.append(msg[1])

        assert len(results_train) == 4
        for r in results_train:
            assert r["floor"] >= 1

        # 2. Update weights in shared memory (Zero-Disk)
        with weight_lock:
            # Simulate a gradient step by tweaking parameters
            for p in shared_macro.parameters():
                p.data.add_(0.001)
            for p in shared_battle.parameters():
                p.data.add_(0.001)
            shared_version.value += 1

        # 3. Send eval tasks
        for s in [601, 602]:
            task_queue.put(("EVAL", s, 15, 0, "fixed"))

        results_eval = []
        while len(results_eval) < 2:
            msg = result_queue.get(timeout=30.0)
            assert msg[0] == "EVAL"
            assert msg[1] == "fixed"
            results_eval.append(msg[2])

        assert len(results_eval) == 2
        for r in results_eval:
            assert r["floor"] >= 1
            assert len(r["macro_traj"]) == 0  # eval games strip trajectories
            assert len(r["battle_traj"]) == 0

    finally:
        # Clean shutdown
        stop_event.set()
        for _ in range(n_workers):
            try:
                task_queue.put_nowait(("STOP",))
            except Exception:
                pass
        for p in workers:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()


def test_gpu_training_step_compatibility():
    """Verify backward compatibility of soft-CE loss, TD return MSE, and GAE macro loss."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    macro_net = MacroScorer(input_dim=INPUT_DIM).to(device)
    macro_critic = MacroCritic(obs_dim=OBS_DIM).to(device)
    battle_net = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).to(device)

    opt_macro = torch.optim.Adam(macro_net.parameters(), lr=3e-4)
    opt_critic = torch.optim.Adam(macro_critic.parameters(), lr=6e-4)
    opt_battle = torch.optim.AdamW(battle_net.parameters(), lr=1e-4, weight_decay=1e-4)

    # 1. Combat Soft-CE + Value Loss check
    batch_size = 4
    obs = torch.randn(batch_size, BATTLE_OBS_DIM, device=device)
    mask = torch.ones(batch_size, BATTLE_ACTION_DIM, device=device)
    target_pi = F.softmax(torch.randn(batch_size, BATTLE_ACTION_DIM, device=device), dim=-1)
    target_val = torch.tensor([0.5, -3.0, 0.2, -1.5], dtype=torch.float32, device=device)

    opt_battle.zero_grad()
    logits, values = battle_net(obs)
    masked_logits = logits + (mask - 1.0) * 1e9
    log_probs = F.log_softmax(masked_logits, dim=-1)
    safe_log_probs = torch.where(target_pi > 0, log_probs, torch.zeros_like(log_probs))
    ce_loss = -(target_pi * safe_log_probs).sum(dim=-1).mean()
    val_loss = F.mse_loss(values.squeeze(-1), target_val, reduction="mean")
    total_battle_loss = ce_loss + 0.5 * val_loss
    total_battle_loss.backward()
    opt_battle.step()

    assert not torch.isnan(total_battle_loss)
    assert total_battle_loss.item() > 0.0

    # 2. GAE + Macro Actor/Critic loss check
    mock_macro_traj = [
        ([0.1] * OBS_DIM, [[0.1] * DESC_DIM, [0.2] * DESC_DIM], 0, 0.1, [0.12] * OBS_DIM, 0.0, False, 0.0),
        ([0.12] * OBS_DIM, [[0.2] * DESC_DIM, [0.3] * DESC_DIM], 1, 0.5, [0.15] * OBS_DIM, 1.0, False, 0.0),
    ]
    call_count = 0
    orig_forward = macro_critic.forward
    def counted_forward(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_forward(*args, **kwargs)
    macro_critic.forward = counted_forward
    advs, rets = compute_gae(macro_critic, mock_macro_traj, gamma=0.99, gae_lambda=0.95)
    macro_critic.forward = orig_forward
    assert call_count == 1, f"Critic should be called exactly once in compute_gae, got {call_count}"
    assert len(advs) == 2
    assert len(rets) == 2

    opt_macro.zero_grad()
    opt_critic.zero_grad()
    a_l, c_l = game_loss(macro_net, macro_critic, mock_macro_traj, advs, rets)
    assert a_l is not None and c_l is not None
    tot_loss = a_l + 0.5 * c_l
    tot_loss.backward()
    opt_macro.step()
    opt_critic.step()

    assert not torch.isnan(tot_loss)


def test_flatten_battle_ipc_zero_copy():
    """Verify IPC flattening packs trajectories into contiguous numpy arrays and feeds torch zero-copy."""
    from slay_next.training.train_coevolution import flatten_battle_traj, extract_flat_batch

    # Create mock battle trajectory
    mock_steps = [
        {
            "obs": np.random.randn(460).astype(np.float32),
            "mask": np.ones(BATTLE_ACTION_DIM, dtype=np.float32),
            "teacher_aid": 5,
            "teacher_dist": np.full(BATTLE_ACTION_DIM, 1.0 / BATTLE_ACTION_DIM, dtype=np.float32),
            "target_val": 0.45,
            "is_hard": True,
        },
        {
            "obs": np.random.randn(460).astype(np.float32),
            "mask": np.ones(BATTLE_ACTION_DIM, dtype=np.float32),
            "teacher_aid": 12,
            "teacher_dist": np.full(BATTLE_ACTION_DIM, 1.0 / BATTLE_ACTION_DIM, dtype=np.float32),
            "target_val": -0.2,
            "is_hard": False,
        },
    ]

    flat = flatten_battle_traj(mock_steps)
    assert flat is not None
    assert flat["n"] == 2
    assert flat["obs"].shape == (2, 460)
    assert flat["obs"].flags.c_contiguous
    assert flat["mask"].shape == (2, BATTLE_ACTION_DIM)
    assert flat["mask"].flags.c_contiguous
    assert flat["target_pi"].shape == (2, BATTLE_ACTION_DIM)
    assert flat["target_pi"].flags.c_contiguous
    assert flat["target_val"].shape == (2,)
    assert flat["target_val"].flags.c_contiguous
    assert flat["is_hard"].shape == (2,)

    # Test extract_flat_batch combining multiple game results
    results = [
        {"flat_battle": flat},
        {"flat_battle": flat},
    ]
    batch = extract_flat_batch(results)
    assert batch is not None
    assert batch["obs"].shape == (4, 460)
    assert batch["mask"].shape == (4, BATTLE_ACTION_DIM)
    assert batch["target_pi"].shape == (4, BATTLE_ACTION_DIM)
    assert batch["target_val"].shape == (4,)
    assert batch["is_hard"].shape == (4,)
    assert batch["is_hard"].sum() == 2

    # Verify zero-copy torch conversion
    t_obs = torch.from_numpy(batch["obs"])
    assert t_obs.shape == (4, 460)
    assert t_obs.dtype == torch.float32
