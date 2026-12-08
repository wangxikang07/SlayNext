"""Benchmark parallel self-play vs sequential self-play."""
import time
import sys
import os
import torch
import concurrent.futures
sys.path.insert(0, os.path.abspath("src"))

from training.fullrun_train import FullRunTrainer

def run_single_self_play(trainer_args):
    trainer = FullRunTrainer(
        enemy_scale=0.3,
        battle_n_sims=25,
        device="cpu",
    )
    run = trainer.play_run()
    return len(run["transitions"])

def benchmark_parallel():
    trainer = FullRunTrainer(
        enemy_scale=0.3,
        battle_n_sims=25,
        device="cpu",
    )

    print("=" * 65)
    print("PARALLEL SELF-PLAY SPEEDUP BENCHMARK")
    print("=" * 65)

    n_runs = 4

    # 1. Sequential (Current baseline)
    print(f"\n1. Running {n_runs} runs sequentially on 1 core...")
    t0 = time.perf_counter()
    trainer.self_play(num_runs=n_runs)
    t_seq = time.perf_counter() - t0
    print(f"Sequential {n_runs} runs finished in: {t_seq:.2f} s ({t_seq/n_runs:.2f} s/run)")

    # 2. Parallel 4-workers
    print(f"\n2. Running {n_runs} runs in parallel with 4 worker processes...")
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(run_single_self_play, None) for _ in range(n_runs)]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]
    t_par = time.perf_counter() - t0
    print(f"Parallel 4-workers {n_runs} runs finished in: {t_par:.2f} s ({t_par/n_runs:.2f} s/run)")
    print(f"Wall-clock speedup: {t_seq/t_par:.2f}x faster!")
    print("=" * 65)

if __name__ == "__main__":
    benchmark_parallel()
