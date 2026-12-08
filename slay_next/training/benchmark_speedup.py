"""Quantitative Throughput Benchmark: Old vs New Architecture.

Measures:
1. MCTS Racing Early Stopping vs Full Search (Decision latency & speedup)
2. Old Synchronous pool.map + Disk IO vs New Streaming Pipeline + Zero-Disk Shared Memory
"""
import copy
import multiprocessing as mp
import os
import statistics
import sys
import tempfile
import time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import sts_rust_engine as E
from models.macro_scorer import MacroScorer
from models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import (
    daemon_worker_coevolve,
    play_coevolve_game,
    INPUT_DIM,
)


def run_old_batch_iteration(seeds, w_macro_path, w_battle_path, workers=4, mcts_sims=30):
    """Simulate Old Architecture: pool.map + disk save/load per game."""
    ctx = mp.get_context("spawn")
    from slay_next.training.train_coevolution import worker_coevolve

    t0 = time.perf_counter()
    with ctx.Pool(workers) as pool:
        args_list = [(s, w_macro_path, w_battle_path, mcts_sims, 0, False) for s in seeds]
        results = pool.map(worker_coevolve, args_list)
    dt = time.perf_counter() - t0
    return results, dt


def run_new_streaming_iteration(seeds, shared_macro, shared_battle, shared_version,
                                shared_macro_eval, shared_battle_eval, shared_eval_version,
                                weight_lock, workers=4, mcts_sims=30):
    """Simulate New Architecture: Persistent Daemon Workers + Zero-Disk Shared Memory + Streaming Pipeline."""
    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue()
    result_queue = ctx.Queue()
    stop_event = ctx.Event()

    worker_procs = []
    for i in range(workers):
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
        worker_procs.append(p)

    t0 = time.perf_counter()
    # Feed tasks dynamically
    for s in seeds:
        task_queue.put(("TRAIN", s, mcts_sims, 0))

    results = []
    while len(results) < len(seeds):
        msg = result_queue.get()
        if msg[0] == "TRAIN":
            results.append(msg[1])

    dt = time.perf_counter() - t0

    # Clean shutdown
    stop_event.set()
    for _ in range(workers):
        try:
            task_queue.put_nowait(("STOP",))
        except Exception:
            pass
    try:
        while not task_queue.empty():
            task_queue.get_nowait()
    except Exception:
        pass
    for p in worker_procs:
        p.join(timeout=2.0)
        if p.is_alive():
            p.terminate()

    return results, dt


def main():
    print("=" * 70)
    print(" SLAYNEXT ARCHITECTURE QUANTITATIVE BENCHMARK")
    print("=" * 70)

    # 1. Benchmark MCTS Racing
    print("\n[BENCHMARK 1] MCTS Racing Early Stopping Evaluation:")
    env = E.RustFullRunEnv(seed=42, shaping_coef=0.02)
    while env.phase_str() != "BATTLE":
        choices = env.valid_actions()
        if not choices:
            break
        env.step_macro(choices[0])

    assert env.phase_str() == "BATTLE"

    n_searches = 40
    t0 = time.perf_counter()
    for seed in range(n_searches):
        env.get_battle_mcts(50)
    t_mcts = time.perf_counter() - t0
    print(f"  - 40 MCTS searches (50 sims budget with Racing): {t_mcts:.3f}s ({t_mcts/n_searches*1000:.1f}ms/search)")

    # 2. Benchmark Old vs New End-to-End Game Execution
    test_seeds = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112]
    n_games = len(test_seeds)
    n_workers = 4

    # Setup dummy models
    macro_net = MacroScorer(input_dim=INPUT_DIM).to("cpu")
    macro_net.eval()
    battle_net = EntityTransformer(obs_dim=460, action_dim=66, d_model=256, n_heads=4, n_layers=4).to("cpu")
    battle_net.eval()

    # Old Architecture Run
    w_macro_path = os.path.join(tempfile.gettempdir(), "bench_macro_w.pt")
    w_battle_path = os.path.join(tempfile.gettempdir(), "bench_battle_w.pt")
    torch.save(macro_net.state_dict(), w_macro_path)
    torch.save(battle_net.state_dict(), w_battle_path)

    print(f"\n[BENCHMARK 2] End-to-End Game Throughput ({n_games} full games, {n_workers} workers):")
    print("  Running Old Architecture (pool.map + disk IO)...")
    res_old, dt_old = run_old_batch_iteration(test_seeds, w_macro_path, w_battle_path, workers=n_workers, mcts_sims=30)
    old_gps = n_games / dt_old
    old_gph = old_gps * 3600
    print(f"  -> Old Architecture: {dt_old:.2f}s | {old_gps:.2f} games/s ({old_gph:.0f} games/hour)")

    # New Architecture Run
    ctx = mp.get_context("spawn")
    shared_macro = MacroScorer(input_dim=INPUT_DIM).to("cpu")
    shared_macro.eval()
    shared_macro.share_memory()

    shared_battle = EntityTransformer(obs_dim=460, action_dim=66, d_model=256, n_heads=4, n_layers=4).to("cpu")
    shared_battle.eval()
    shared_battle.share_memory()

    shared_macro_eval = MacroScorer(input_dim=INPUT_DIM).to("cpu")
    shared_macro_eval.eval()
    shared_macro_eval.share_memory()

    shared_battle_eval = EntityTransformer(obs_dim=460, action_dim=66, d_model=256, n_heads=4, n_layers=4).to("cpu")
    shared_battle_eval.eval()
    shared_battle_eval.share_memory()

    shared_version = ctx.Value("i", 0)
    shared_eval_version = ctx.Value("i", 0)
    weight_lock = ctx.Lock()

    print("  Running New Architecture (Streaming Daemon Workers + Zero-Disk Shared Memory)...")
    res_new, dt_new = run_new_streaming_iteration(
        test_seeds, shared_macro, shared_battle, shared_version,
        shared_macro_eval, shared_battle_eval, shared_eval_version,
        weight_lock, workers=n_workers, mcts_sims=30
    )
    new_gps = n_games / dt_new
    new_gph = new_gps * 3600
    speedup = dt_old / dt_new
    print(f"  -> New Architecture: {dt_new:.2f}s | {new_gps:.2f} games/s ({new_gph:.0f} games/hour)")

    print("\n" + "=" * 70)
    print(" SUMMARY OF SPEEDUP RESULTS:")
    print(f"  - Old Architecture : {dt_old:.2f}s ({old_gps:.2f} games/s, {old_gph:.0f} games/hour)")
    print(f"  - New Architecture : {dt_new:.2f}s ({new_gps:.2f} games/s, {new_gph:.0f} games/hour)")
    print(f"  - Throughput Gain  : {speedup:.2f}x ({((speedup - 1) * 100):.1f}% throughput increase)")
    print("=" * 70)


if __name__ == "__main__":
    main()
