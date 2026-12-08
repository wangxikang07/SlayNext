"""Unit tests for train_coevolution pipeline invariants:
Ensuring bounded queue size, zero underflow, no double refill, and exact accounting.
"""
import pytest
import queue


class MockPipeline:
    def __init__(self, total_games=200, batch_size=16, workers=12, double_buffer=True, staleness=1):
        self.games = list(range(1000, 1000 + total_games))
        self.batch_size = batch_size
        self.workers = workers
        self.double_buffer = double_buffer
        self.staleness = staleness
        self.pipeline_depth = max(workers * 2, batch_size) if double_buffer else 0
        self.in_flight_cap = self.pipeline_depth if double_buffer else max(workers * 2, batch_size)

        self.task_queue = queue.Queue()
        self.result_queue = queue.Queue()
        self.pending_train_results = []
        self.outstanding = 0
        self.next_task_idx = 0
        self.done = 0
        self.shared_version = 0

    def enqueue_train_task(self, game_seed: int):
        if self.next_task_idx >= len(self.games):
            return
        self.task_queue.put(("TRAIN", game_seed, self.shared_version))
        self.outstanding += 1

    def maintain_pipeline(self):
        while self.outstanding < self.in_flight_cap and self.next_task_idx < len(self.games):
            self.enqueue_train_task(self.games[self.next_task_idx])
            self.next_task_idx += 1

    def collect_train_result(self, r: dict):
        self.pending_train_results.append(r)

    def pump_train_results(self):
        while not self.result_queue.empty():
            msg = self.result_queue.get_nowait()
            if msg[0] == "TRAIN":
                self.collect_train_result(msg[1])

    def worker_finish_game(self):
        """Simulate a worker completing one game from task_queue."""
        if not self.task_queue.empty():
            _, seed, ver = self.task_queue.get_nowait()
            self.result_queue.put(("TRAIN", {"seed": seed, "floor": 25, "train_version": ver}))
            return True
        return False


def test_pipeline_invariants_normal_training():
    pipe = MockPipeline(total_games=160, batch_size=16, workers=8, double_buffer=True)
    pipe.maintain_pipeline()

    assert pipe.outstanding == pipe.in_flight_cap
    assert pipe.task_queue.qsize() == pipe.in_flight_cap

    # Simulate batches
    while pipe.done < len(pipe.games):
        # Workers finish games
        for _ in range(pipe.batch_size):
            pipe.worker_finish_game()

        # Learner collects batch
        results = []
        while len(results) < pipe.batch_size and (pipe.done + len(results) < len(pipe.games)):
            if pipe.pending_train_results:
                results.append(pipe.pending_train_results.pop(0))
                pipe.outstanding -= 1
                continue
            if not pipe.result_queue.empty():
                msg = pipe.result_queue.get_nowait()
                if msg[0] == "TRAIN":
                    results.append(msg[1])
                    pipe.outstanding -= 1

        # Check invariant before refill
        assert pipe.outstanding >= 0
        assert pipe.outstanding == pipe.next_task_idx - (pipe.done + len(results))

        # Refill
        pipe.maintain_pipeline()
        assert pipe.outstanding <= pipe.in_flight_cap

        # Finish batch
        pipe.done += len(results)
        pipe.shared_version += 1

    assert pipe.done == 160
    assert pipe.next_task_idx == 160
    assert pipe.outstanding == 0
    assert pipe.task_queue.qsize() == 0


def test_pipeline_with_eval_pumping():
    pipe = MockPipeline(total_games=128, batch_size=16, workers=8, double_buffer=True)
    pipe.maintain_pipeline()

    # Step 1: Run 1 batch normally
    for _ in range(pipe.batch_size):
        pipe.worker_finish_game()

    results = []
    while len(results) < pipe.batch_size:
        msg = pipe.result_queue.get_nowait()
        results.append(msg[1])
        pipe.outstanding -= 1
    pipe.done += len(results)
    pipe.maintain_pipeline()

    # Step 2: Trigger EVAL. Workers finish 6 TRAIN games while eval runs.
    for _ in range(6):
        pipe.worker_finish_game()
    pipe.pump_train_results()

    # Verify that pump_train_results did NOT decrement outstanding,
    # and maintain_pipeline did NOT over-refill beyond in_flight_cap!
    assert len(pipe.pending_train_results) == 6
    assert pipe.outstanding == pipe.in_flight_cap
    pipe.maintain_pipeline()
    assert pipe.outstanding <= pipe.in_flight_cap

    # Step 3: Next batch collects from pending_train_results first
    # Complete remaining 10 games from workers
    for _ in range(10):
        pipe.worker_finish_game()

    batch_2_results = []
    while len(batch_2_results) < pipe.batch_size:
        if pipe.pending_train_results:
            batch_2_results.append(pipe.pending_train_results.pop(0))
            pipe.outstanding -= 1
            continue
        msg = pipe.result_queue.get_nowait()
        batch_2_results.append(msg[1])
        pipe.outstanding -= 1

    assert len(batch_2_results) == 16
    assert len(pipe.pending_train_results) == 0
    assert pipe.outstanding >= 0
    assert pipe.outstanding == pipe.next_task_idx - (pipe.done + len(batch_2_results))

    pipe.maintain_pipeline()
    assert pipe.outstanding <= pipe.in_flight_cap
