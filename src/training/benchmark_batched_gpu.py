"""Comprehensive Benchmark: Local CPU Workers vs Batched GPU Server.

Measures:
1. Pure forward inference throughput (FPS: inferences/sec) across worker concurrency (2, 4, 8, 16, 24).
2. End-to-end average inference latency (ms).
3. Memory and IPC overhead.
"""
from __future__ import annotations

import os
import sys
import time
import numpy as np
import torch
import torch.multiprocessing as mp

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from training.fullrun_train import RunNet, MetaNet
from training.batched_inference_server import BatchedInferenceManager, SharedMemoryInferenceClient


def _cpu_worker_task(worker_id: int, model_cls, model_sd, n_requests: int, obs_dim: int, action_dim: int, result_queue: mp.Queue):
    """Worker running local CPU PyTorch model directly."""
    model = model_cls()
    model.load_state_dict(model_sd)
    model.eval()

    obs = torch.randn(1, obs_dim, dtype=torch.float32)
    mask = torch.ones(1, action_dim, dtype=torch.float32)

    latencies = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(n_requests):
            t_start = time.perf_counter()
            logits, val = model(obs, mask)
            latencies.append((time.perf_counter() - t_start) * 1000.0)
    elapsed = time.perf_counter() - t0
    result_queue.put((worker_id, elapsed, np.mean(latencies), np.median(latencies)))


def _gpu_client_worker_task(worker_id: int, request_queue: mp.Queue,
                            shared_obs: torch.Tensor, shared_mask: torch.Tensor,
                            shared_logits: torch.Tensor, shared_values: torch.Tensor,
                            ready_events: list, n_requests: int, obs_dim: int, action_dim: int,
                            result_queue: mp.Queue):
    """Worker submitting requests to Central Batched GPU Server via Shared Memory."""
    client = SharedMemoryInferenceClient(
        slot_id=worker_id,
        request_queue=request_queue,
        shared_obs=shared_obs,
        shared_mask=shared_mask,
        shared_logits=shared_logits,
        shared_values=shared_values,
        ready_events=ready_events
    )

    obs = torch.randn(obs_dim, dtype=torch.float32)
    mask = torch.ones(action_dim, dtype=torch.float32)

    latencies = []
    t0 = time.perf_counter()
    for _ in range(n_requests):
        t_start = time.perf_counter()
        logits, val = client.predict(obs, mask)
        latencies.append((time.perf_counter() - t_start) * 1000.0)
    elapsed = time.perf_counter() - t0
    result_queue.put((worker_id, elapsed, np.mean(latencies), np.median(latencies)))


def run_benchmark(concurrency_list=[2, 4, 8, 16, 24], requests_per_worker=500):
    print("=" * 75)
    print("[BENCHMARK] SLAY THE SPIRE RL: CPU LOCAL INFERENCE VS BATCHED GPU SERVER")
    print(f"CUDA Available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
    print(f"Requests per worker: {requests_per_worker}")
    print("=" * 75)

    model = RunNet()
    model_sd = model.state_dict()
    obs_dim = 512
    action_dim = 66

    results = []

    for n_workers in concurrency_list:
        print(f"\n--- Testing Concurrency: {n_workers} Workers ---")

        # 1. Baseline: Local CPU Workers
        result_queue = mp.Queue()
        procs = [
            mp.Process(target=_cpu_worker_task,
                       args=(i, RunNet, model_sd, requests_per_worker, obs_dim, action_dim, result_queue))
            for i in range(n_workers)
        ]
        t_start_total = time.perf_counter()
        for p in procs:
            p.start()
        cpu_outputs = [result_queue.get() for _ in range(n_workers)]
        for p in procs:
            p.join()
        total_cpu_time = time.perf_counter() - t_start_total

        total_inferences = n_workers * requests_per_worker
        cpu_fps = total_inferences / total_cpu_time
        cpu_mean_lat = np.mean([out[2] for out in cpu_outputs])
        cpu_med_lat = np.mean([out[3] for out in cpu_outputs])

        print(f"  [Baseline: Local CPU]  FPS: {cpu_fps:7.1f} | Wall Time: {total_cpu_time:5.2f}s | Mean Latency: {cpu_mean_lat:5.2f}ms | Median: {cpu_med_lat:5.2f}ms")

        # 2. Batched GPU Server
        manager = BatchedInferenceManager(
            model_cls=RunNet,
            model_state_dict=model_sd,
            max_workers=n_workers,
            obs_dim=obs_dim,
            action_dim=action_dim,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
        time.sleep(0.2)  # warmup

        gpu_res_queue = mp.Queue()
        gpu_procs = [
            mp.Process(target=_gpu_client_worker_task,
                       args=(i, manager.request_queue, manager.shared_obs, manager.shared_mask,
                             manager.shared_logits, manager.shared_values, manager.ready_events,
                             requests_per_worker, obs_dim, action_dim, gpu_res_queue))
            for i in range(n_workers)
        ]
        t_start_gpu = time.perf_counter()
        for p in gpu_procs:
            p.start()
        gpu_outputs = [gpu_res_queue.get() for _ in range(n_workers)]
        for p in gpu_procs:
            p.join()
        total_gpu_time = time.perf_counter() - t_start_gpu
        manager.shutdown()

        gpu_fps = total_inferences / total_gpu_time
        gpu_mean_lat = np.mean([out[2] for out in gpu_outputs])
        gpu_med_lat = np.mean([out[3] for out in gpu_outputs])
        speedup = gpu_fps / max(1e-5, cpu_fps)

        print(f"  [Batched GPU Server]   FPS: {gpu_fps:7.1f} | Wall Time: {total_gpu_time:5.2f}s | Mean Latency: {gpu_mean_lat:5.2f}ms | Median: {gpu_med_lat:5.2f}ms | Speedup: {speedup:5.2f}x")

        results.append({
            "workers": n_workers,
            "cpu_fps": cpu_fps,
            "gpu_fps": gpu_fps,
            "cpu_lat": cpu_mean_lat,
            "gpu_lat": gpu_mean_lat,
            "speedup": speedup
        })

    print("\n" + "=" * 75)
    print(f"{'Workers':^9} | {'CPU FPS':^12} | {'GPU FPS':^12} | {'Speedup':^10} | {'CPU Lat':^10} | {'GPU Lat':^10}")
    print("-" * 75)
    for r in results:
        print(f"{r['workers']:^9} | {r['cpu_fps']:^12.1f} | {r['gpu_fps']:^12.1f} | {r['speedup']:^9.2f}x | {r['cpu_lat']:^8.2f}ms | {r['gpu_lat']:^8.2f}ms")
    print("=" * 75)


if __name__ == "__main__":
    mp.freeze_support()
    # On Windows, PyTorch multiprocessing defaults to 'spawn'
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    run_benchmark(concurrency_list=[2, 4, 8, 12, 16, 24], requests_per_worker=600)
