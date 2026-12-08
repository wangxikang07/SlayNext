"""Benchmark and Integration test for SlayTransformer on GPU."""
from __future__ import annotations

import os
import sys
import time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from models.transformer_model import SlayTransformer
from training.fullrun_train import RunNet
import sts_rust_engine


def main():
    print("=" * 70)
    print("[MODEL BENCHMARK] SlayTransformer (GPU/CUDA) vs Legacy ResMLP")
    print(f"CUDA Available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
    print("=" * 70)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 64
    obs = torch.randn(batch_size, 512, device=device)
    mask = torch.ones(batch_size, 66, device=device)

    # 1. Benchmark ResMLP
    mlp = RunNet().to(device)
    mlp.eval()
    # Warmup
    for _ in range(50):
        _ = mlp(obs, mask)

    t0 = time.perf_counter()
    n_iters = 500
    with torch.inference_mode():
        for _ in range(n_iters):
            _ = mlp(obs, mask)
    if device == "cuda":
        torch.cuda.synchronize()
    mlp_time = time.perf_counter() - t0
    mlp_fps = (n_iters * batch_size) / mlp_time
    print(f"1. Legacy ResMLP:       {mlp_fps:9.1f} samples/sec | Latency: {mlp_time/n_iters*1000:5.2f}ms/batch")

    # 2. Benchmark SlayTransformer
    transformer = SlayTransformer(obs_dim=512, action_dim=66, d_model=256, n_heads=4, n_layers=3).to(device)
    transformer.eval()
    # Warmup
    for _ in range(50):
        _ = transformer(obs, mask)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(n_iters):
            _ = transformer(obs, mask)
    if device == "cuda":
        torch.cuda.synchronize()
    trans_time = time.perf_counter() - t0
    trans_fps = (n_iters * batch_size) / trans_time
    print(f"2. SlayTransformer:     {trans_fps:9.1f} samples/sec | Latency: {trans_time/n_iters*1000:5.2f}ms/batch")

    # 3. End-to-End Rust Engine + SlayTransformer loop
    print("\n3. Testing End-to-End Rust Engine + SlayTransformer Loop (100 battles)...")
    deck = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"] * 1
    monsters = ["GremlinNob"]

    t0 = time.perf_counter()
    total_steps = 0
    wins = 0

    for seed in range(100):
        env = sts_rust_engine.RustBattleEnv(deck, monsters, 1.0, seed)
        obs_vec = env.reset()
        while not (env.is_victory() or env.is_defeat()):
            obs_tensor = torch.as_tensor(obs_vec, dtype=torch.float32, device=device).unsqueeze(0)
            valid_acts = env.valid_actions()
            mask_tensor = torch.zeros(1, 66, dtype=torch.float32, device=device)
            for a in valid_acts:
                mask_tensor[0, a] = 1.0
            with torch.inference_mode():
                logits, _ = transformer(obs_tensor, mask_tensor)
                action = int(torch.argmax(logits[0]).item())
            obs_vec, reward, done, won = env.step(action)
            total_steps += 1
            if done:
                if won:
                    wins += 1
                break

    elapsed = time.perf_counter() - t0
    print(f"   End-to-End Throughput: {total_steps/elapsed:8.1f} steps/sec | Time: {elapsed:5.2f}s | Win Rate: {wins}%")
    print("=" * 70)


if __name__ == "__main__":
    main()
