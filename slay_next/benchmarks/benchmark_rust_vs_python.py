"""Comprehensive Benchmark: Python Slay Engine vs Rust Slay Engine.

Measures:
1. Game step simulation throughput (FPS: steps/second).
2. Pure MCTS decision throughput (MCTS rollouts/second).
3. State clone and memory overhead.
"""
from __future__ import annotations

import os
import sys
import time
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from sts_env.env import StsBattleEnv


def benchmark_python_engine(n_battles: int = 100):
    deck = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"] * 1
    monsters = ["GremlinNob"]

    t0 = time.perf_counter()
    total_steps = 0
    wins = 0

    for seed in range(n_battles):
        env = StsBattleEnv(deck, monsters)
        env.reset()
        game = env.game
        while not game.is_terminal() and game.turn < 100:
            acts = game.valid_actions()
            if not acts:
                game.end_player_turn()
                continue
            game.apply_action(acts[0])
            total_steps += 1
            game.check_battle_over()
        if game.victory:
            wins += 1

    elapsed = time.perf_counter() - t0
    fps = total_steps / elapsed
    return fps, elapsed, total_steps, wins


def benchmark_rust_engine(n_battles: int = 100):
    try:
        import sts_rust_engine
    except ImportError:
        print("[WARN] sts_rust_engine not compiled yet.")
        return 0, 0, 0, 0

    deck = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"] * 1
    monsters = ["GremlinNob"]

    t0 = time.perf_counter()
    total_steps = 0
    wins = 0

    for seed in range(n_battles):
        env = sts_rust_engine.RustBattleEnv(deck, monsters, 1.0, seed)
        env.reset()
        while not (env.is_victory() or env.is_defeat()):
            acts = env.valid_actions()
            if not acts:
                break
            obs, reward, done, won = env.step(acts[0])
            total_steps += 1
            if done:
                if won:
                    wins += 1
                break

    elapsed = time.perf_counter() - t0
    fps = total_steps / max(1e-6, elapsed)
    return fps, elapsed, total_steps, wins


def benchmark_mcts(n_battles: int = 30, n_sims: int = 50):
    import sts_rust_engine
    deck = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"] * 1
    monsters = ["GremlinNob"]

    print(f"\n3. Running MCTS Benchmark ({n_battles} full battles, {n_sims} sims/decision)...")
    t0 = time.perf_counter()
    rust_wins = 0
    total_turns = 0
    for seed in range(n_battles):
        env = sts_rust_engine.RustBattleEnv(deck, monsters, 1.0, seed)
        won, hp, turns = env.simulate_full_game(n_sims, seed)
        if won:
            rust_wins += 1
        total_turns += turns
    elapsed = time.perf_counter() - t0
    decisions_per_sec = (total_turns * n_sims) / elapsed
    print(f"   Rust MCTS ({n_sims} sims): {decisions_per_sec:8.1f} MCTS node evals/sec | Time: {elapsed:5.2f}s | Win Rate: {rust_wins/n_battles*100:.1f}%")


def main():
    print("=" * 70)
    print("[ENGINE BENCHMARK] PYTHON STS ENGINE VS RUST STS ENGINE")
    print("=" * 70)

    n_runs = 200
    print(f"\n1. Running Python Engine Benchmark ({n_runs} battles)...")
    py_fps, py_time, py_steps, py_wins = benchmark_python_engine(n_runs)
    print(f"   Python Engine: {py_fps:8.1f} steps/sec | Total Time: {py_time:5.2f}s | Steps: {py_steps}")

    print(f"\n2. Running Rust Engine Benchmark ({n_runs * 10} battles)...")
    rust_fps, rust_time, rust_steps, rust_wins = benchmark_rust_engine(n_runs * 10)
    if rust_fps > 0:
        speedup = rust_fps / max(1e-5, py_fps)
        print(f"   Rust Engine:   {rust_fps:8.1f} steps/sec | Total Time: {rust_time:5.2f}s | Steps: {rust_steps}")
        print(f"\n🔥 SPEEDUP FACTOR: {speedup:.2f}x faster in Rust!")

    benchmark_mcts(50, 50)
    print("=" * 70)


if __name__ == "__main__":
    main()
