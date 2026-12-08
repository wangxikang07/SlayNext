"""Batched GPU Inference Server with Shared Memory Zero-Copy IPC.

Designed for high-throughput actor-learner architecture in Slay the Spire RL:
- CPU workers write obs/mask directly into pre-allocated shared memory slots.
- Only lightweight integer slot IDs are sent over IPC queues (zero pickle serialization).
- Central GPU server dynamically batches requests, executes CUDA tensor forward pass,
  and notifies workers via multiprocessing Events.
"""
from __future__ import annotations

import os
import sys
import time
import torch
import torch.multiprocessing as mp
from typing import List, Tuple, Optional


class SharedMemoryInferenceClient:
    """Worker-side client for submitting inference requests to the central GPU server."""

    def __init__(self, slot_id: int, request_queue: mp.Queue,
                 shared_obs: torch.Tensor, shared_mask: torch.Tensor,
                 shared_logits: torch.Tensor, shared_values: torch.Tensor,
                 ready_events: List[mp.Event]):
        self.slot_id = slot_id
        self.request_queue = request_queue
        self.shared_obs = shared_obs
        self.shared_mask = shared_mask
        self.shared_logits = shared_logits
        self.shared_values = shared_values
        self.event = ready_events[slot_id]

    def predict(self, obs: torch.Tensor | list | memoryview,
                mask: Optional[torch.Tensor | list] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Submit state, wait for GPU server batching, and return (logits, value)."""
        # 1. Zero-copy write into assigned shared memory slot
        if isinstance(obs, torch.Tensor):
            self.shared_obs[self.slot_id].copy_(obs)
        else:
            self.shared_obs[self.slot_id].copy_(torch.as_tensor(obs, dtype=torch.float32))

        if mask is not None:
            if isinstance(mask, torch.Tensor):
                self.shared_mask[self.slot_id].copy_(mask)
            else:
                self.shared_mask[self.slot_id].copy_(torch.as_tensor(mask, dtype=torch.float32))
        else:
            self.shared_mask[self.slot_id].fill_(1.0)

        # 2. Reset event and enqueue slot ID
        self.event.clear()
        self.request_queue.put(self.slot_id)

        # 3. Wait for GPU completion signal
        self.event.wait()

        # 4. Read result from shared memory
        logits = self.shared_logits[self.slot_id].clone()
        value = self.shared_values[self.slot_id].clone()
        return logits, value


def gpu_inference_server_loop(model_cls, model_state_dict,
                              request_queue: mp.Queue,
                              stop_event: mp.Event,
                              shared_obs: torch.Tensor,
                              shared_mask: torch.Tensor,
                              shared_logits: torch.Tensor,
                              shared_values: torch.Tensor,
                              ready_events: List[mp.Event],
                              device: str = "cuda",
                              max_batch_size: int = 128,
                              batch_timeout_ms: float = 0.5):
    """Central GPU inference server loop. Batches incoming requests and runs on CUDA."""
    model = model_cls().to(device)
    model.load_state_dict(model_state_dict)
    model.eval()

    timeout_sec = batch_timeout_ms / 1000.0

    while not stop_event.is_set():
        slots = []
        # Wait for first request
        try:
            slot = request_queue.get(timeout=0.02)
            if slot is None or slot < 0:  # Sentinel to stop
                break
            slots.append(slot)
        except Exception:
            continue

        # Dynamic batch aggregation with micro-timeout
        deadline = time.perf_counter() + timeout_sec
        while len(slots) < max_batch_size and time.perf_counter() < deadline:
            try:
                slot = request_queue.get_nowait()
                if slot is None or slot < 0:
                    break
                slots.append(slot)
            except Exception:
                break

        if not slots:
            continue

        # Batch forward pass on GPU
        idx = torch.tensor(slots, dtype=torch.long)
        b_obs = shared_obs[idx].to(device, non_blocking=True)
        b_mask = shared_mask[idx].to(device, non_blocking=True)

        with torch.inference_mode():
            try:
                logits, values = model(b_obs, b_mask)
            except TypeError:
                logits, values = model(b_obs)

            shared_logits[idx] = logits.cpu()
            shared_values[idx] = values.cpu()

        # Signal all waiting workers
        for s in slots:
            ready_events[s].set()


class BatchedInferenceManager:
    """Manages the lifecycle of Shared Memory and GPU Server."""

    def __init__(self, model_cls, model_state_dict, max_workers: int = 32,
                 obs_dim: int = 512, action_dim: int = 200, device: str = "cuda"):
        self.max_workers = max_workers
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device if torch.cuda.is_available() else "cpu"

        # Shared Tensors (allocated in Shared Memory)
        self.shared_obs = torch.zeros((max_workers, obs_dim), dtype=torch.float32).share_memory_()
        self.shared_mask = torch.zeros((max_workers, action_dim), dtype=torch.float32).share_memory_()
        self.shared_logits = torch.zeros((max_workers, action_dim), dtype=torch.float32).share_memory_()
        self.shared_values = torch.zeros((max_workers, 1), dtype=torch.float32).share_memory_()

        self.ready_events = [mp.Event() for _ in range(max_workers)]
        self.request_queue = mp.Queue()
        self.stop_event = mp.Event()

        # Spawn GPU server process
        self.server_process = mp.Process(
            target=gpu_inference_server_loop,
            args=(model_cls, model_state_dict,
                  self.request_queue, self.stop_event,
                  self.shared_obs, self.shared_mask,
                  self.shared_logits, self.shared_values,
                  self.ready_events, self.device)
        )
        self.server_process.daemon = True
        self.server_process.start()

    def get_client(self, worker_id: int) -> SharedMemoryInferenceClient:
        """Create a client for worker with worker_id < max_workers."""
        assert worker_id < self.max_workers, f"worker_id {worker_id} >= max_workers {self.max_workers}"
        return SharedMemoryInferenceClient(
            slot_id=worker_id,
            request_queue=self.request_queue,
            shared_obs=self.shared_obs,
            shared_mask=self.shared_mask,
            shared_logits=self.shared_logits,
            shared_values=self.shared_values,
            ready_events=self.ready_events
        )

    def shutdown(self):
        """Cleanly terminate the server process."""
        self.stop_event.set()
        try:
            self.request_queue.put(-1)
            self.server_process.join(timeout=1.0)
            if self.server_process.is_alive():
                self.server_process.terminate()
        except Exception:
            pass
