"""Comprehensive Benchmark Suite for System & Model Upgrades:
1. CPU Worker Scaling (1, 4, 8, 10, 12 workers)
2. GPU Training & AMP Mixed Precision (Batch sizes 128, 512, 1024, FP32 vs AMP)
3. Model Architecture Upgrade: Standard MLP (800K) vs ResMLP (3.5M, 6 layers + LayerNorm + GELU)
"""
import sys
import os
import time
import copy
import random
import concurrent.futures
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.abspath("src"))

from sts_env.game_context import GameContext
from sts_env.env import StsBattleEnv
from sts_env.full_run_gym import FullRunGymEnv, battle_terminal_value
from training.fullrun_train import RunNet, MetaNet, _play_run_worker
from training.mcts import MCTS, valid_flat, apply_flat_action, ACTION_SPACE


# =========================================================================
# 1. Proposed ResMLP Architecture
# =========================================================================
class ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))


class ResMLPRunNet(nn.Module):
    """6-layer Deep ResMLP with Residual Connections, LayerNorm, and GELU."""
    def __init__(self, obs_dim: int = 512, battle_n: int = 66, hidden: int = 768, num_blocks: int = 3):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(num_blocks)])
        self.battle_head = nn.Linear(hidden, battle_n)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, obs, battle_mask=None):
        h = self.input_layer(obs)
        for block in self.blocks:
            h = block(h)
        battle_logits = self.battle_head(h)
        value = self.value_head(h)
        if battle_mask is not None:
            battle_logits = battle_logits + (battle_mask - 1) * 1e9
        return battle_logits, value


# =========================================================================
# Benchmark Runners
# =========================================================================

def benchmark_cpu_workers():
    print("\n" + "=" * 75)
    print("BENCHMARK 1: CPU WORKER SCALING TEST (i7-13650HX 14-Core / 20-Thread)")
    print("=" * 75)

    meta_net = MetaNet(obs_dim=512)
    battle_net = RunNet(obs_dim=512)
    meta_sd = {k: v.cpu() for k, v in meta_net.state_dict().items()}
    battle_sd = {k: v.cpu() for k, v in battle_net.state_dict().items()}

    n_runs = 8
    worker_configs = [1, 4, 8, 10]
    results = {}

    for workers in worker_configs:
        args_list = [(meta_sd, battle_sd, 0.3, 25, 0.3, 512, 0, 42 + i) for i in range(n_runs)]
        t0 = time.perf_counter()
        if workers == 1:
            runs = [_play_run_worker(args) for args in args_list]
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
                runs = list(executor.map(_play_run_worker, args_list))
        elapsed = time.perf_counter() - t0
        results[workers] = elapsed
        print(f"Workers: {workers:>2} | Total Time for {n_runs} runs: {elapsed:>6.2f} s | Avg per run: {elapsed/n_runs:>5.2f} s")

    base = results[1]
    print("-" * 75)
    for w, t in results.items():
        print(f"Workers: {w:>2} -> Speedup: {base/t:>5.2f}x faster vs single-thread baseline")
    print("=" * 75)


def benchmark_gpu_batching_and_amp():
    print("\n" + "=" * 75)
    print("BENCHMARK 2: GPU TRAINING BATCH SIZE & AMP (RTX 4060 8GB)")
    print("=" * 75)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Testing on device: {device} ({torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'})")

    obs_dim = 512
    action_space = 66
    model = RunNet(obs_dim=obs_dim, battle_n=action_space).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    # Generate synthetic training replay data (10,000 transitions)
    N = 10000
    syn_obs = torch.randn(N, obs_dim, device=device)
    syn_targets = torch.softmax(torch.randn(N, action_space, device=device), dim=-1)
    syn_values = torch.randn(N, device=device)

    batch_sizes = [128, 256, 512, 1024]
    modes = [("FP32 (Standard)", False), ("AMP FP16 (Tensor Cores)", True)]

    for mode_name, use_amp in modes:
        print(f"\n--- Mode: {mode_name} ---")
        for bs in batch_sizes:
            # Run 50 gradient steps
            n_steps = 50
            t0 = time.perf_counter()
            for step in range(n_steps):
                idx = torch.randint(0, N, (bs,), device=device)
                b_obs = syn_obs[idx]
                b_tgt = syn_targets[idx]
                b_val = syn_values[idx]

                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=use_amp and device == "cuda"):
                    logits, pred_val = model(b_obs)
                    log_p = torch.log_softmax(logits, dim=1)
                    ce = -(b_tgt * log_p).sum(dim=1).mean()
                    vloss = nn.functional.smooth_l1_loss(pred_val.squeeze(-1), b_val)
                    loss = ce + vloss

                if use_amp and device == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            throughput = (n_steps * bs) / elapsed
            print(f"Batch Size: {bs:>4} | 50 Steps Time: {elapsed*1000:>6.1f} ms | Throughput: {throughput:>8.0f} samples/sec")

    print("=" * 75)


def benchmark_model_architectures():
    print("\n" + "=" * 75)
    print("BENCHMARK 3: MODEL ARCHITECTURE (Standard MLP vs Deep ResMLP)")
    print("=" * 75)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mlp = RunNet(obs_dim=512, hidden=512).to(device)
    resmlp = ResMLPRunNet(obs_dim=512, hidden=768, num_blocks=3).to(device)

    mlp_params = sum(p.numel() for p in mlp.parameters())
    res_params = sum(p.numel() for p in resmlp.parameters())

    print(f"Standard MLP Parameters: {mlp_params:,} ({mlp_params*4/1e6:.2f} MB)")
    print(f"Deep ResMLP Parameters:  {res_params:,} ({res_params*4/1e6:.2f} MB) -> {res_params/mlp_params:.2f}x Capacity")

    # Latency test on CPU & GPU
    print("\nInference Latency Benchmark (Single Sample & Batch 64):")
    for test_dev in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
        mlp_d = mlp.to(test_dev).eval()
        res_d = resmlp.to(test_dev).eval()

        # Single item
        t_obs_1 = torch.randn(1, 512, device=test_dev)
        t_mask_1 = torch.ones(1, 66, device=test_dev)

        # Warmup
        for _ in range(50):
            _ = mlp_d(t_obs_1, t_mask_1)
            _ = res_d(t_obs_1, t_mask_1)
        if test_dev == "cuda":
            torch.cuda.synchronize()

        n_iter = 1000
        t0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(n_iter):
                _ = mlp_d(t_obs_1, t_mask_1)
        if test_dev == "cuda":
            torch.cuda.synchronize()
        t_mlp_1 = (time.perf_counter() - t0) / n_iter * 1000

        t0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(n_iter):
                _ = res_d(t_obs_1, t_mask_1)
        if test_dev == "cuda":
            torch.cuda.synchronize()
        t_res_1 = (time.perf_counter() - t0) / n_iter * 1000

        # Batch 64
        t_obs_64 = torch.randn(64, 512, device=test_dev)
        t_mask_64 = torch.ones(64, 66, device=test_dev)
        t0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(200):
                _ = mlp_d(t_obs_64, t_mask_64)
        if test_dev == "cuda":
            torch.cuda.synchronize()
        t_mlp_64 = (time.perf_counter() - t0) / 200 * 1000

        t0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(200):
                _ = res_d(t_obs_64, t_mask_64)
        if test_dev == "cuda":
            torch.cuda.synchronize()
        t_res_64 = (time.perf_counter() - t0) / 200 * 1000

        print(f"[{test_dev.upper()}] Single Sample Latency:  MLP: {t_mlp_1:.3f} ms | ResMLP: {t_res_1:.3f} ms")
        print(f"[{test_dev.upper()}] Batch=64 Latency:       MLP: {t_mlp_64:.3f} ms | ResMLP: {t_res_64:.3f} ms")

    # Expressiveness Test: Fitting a complex non-linear feature interaction task (card synergy target)
    print("\nNon-linear Card Synergy Representation Fitting Test (Loss after 100 steps):")
    X_toy = torch.randn(500, 512, device=device)
    # Target: 3-way non-linear interaction + threshold
    y_toy = torch.sin(X_toy[:, 0] * X_toy[:, 10]) + torch.relu(X_toy[:, 20] * X_toy[:, 50]) + (X_toy[:, 100] > 0.5).float()
    y_toy = y_toy.unsqueeze(1)

    opt_mlp = optim.Adam(mlp.parameters(), lr=1e-3)
    opt_res = optim.Adam(resmlp.parameters(), lr=1e-3)

    for _ in range(100):
        opt_mlp.zero_grad()
        _, v_m = mlp(X_toy)
        loss_m = nn.functional.mse_loss(v_m, y_toy)
        loss_m.backward()
        opt_mlp.step()

        opt_res.zero_grad()
        _, v_r = resmlp(X_toy)
        loss_r = nn.functional.mse_loss(v_r, y_toy)
        loss_r.backward()
        opt_res.step()

    print(f"Synergy Fitting MSE Loss (Lower is Better) -> Standard MLP: {loss_m.item():.4f} | Deep ResMLP: {loss_r.item():.4f}")
    print("=" * 75)


def main():
    benchmark_cpu_workers()
    benchmark_gpu_batching_and_amp()
    benchmark_model_architectures()


if __name__ == "__main__":
    main()
