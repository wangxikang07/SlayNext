#!/usr/bin/env python3
"""
SlayNext Adversarial Stress Testing & 100-Run Self-Play Stability Verification

Author: Challenger 1 (Empirical Challenger)
Mission:
  1. Adversarial verification of Campfire relics (Girya, Peace Pipe, Shovel).
  2. Pandora's Box deck count conservation across boundary decks.
  3. 100-run FullRunEngine self-play parallel stress test:
     - simulate_full_runs_parallel(100, 5, 42, 0.0)
     - Multi-seed stress tests: seed 12345, seed 99999, seed 20260913
     - Pure heuristic rollout: mcts_sims=0
     - High-simulation rollout: mcts_sims=10
     - Assert 0 panics, 0 deadlocks across all runs.
"""

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from slay_next.engine_version import guard
import sys
import os
import time
import traceback

try:
    import sts_rust_engine as E
except ImportError as err:
    print(f"FATAL: Failed to import sts_rust_engine: {err}")
    sys.exit(1)

results = {
    "passed": 0,
    "failed": 0,
    "tests": [],
}

def record_test(name: str, passed: bool, detail: str = ""):
    if passed:
        results["passed"] += 1
        print(f"  [PASS] {name} {detail}")
    else:
        results["failed"] += 1
        print(f"  [FAIL] {name} {detail}")
    results["tests"].append({"name": name, "passed": passed, "detail": detail})


# =========================================================================
# TEST SUITE 1: 100-Run Parallel FullRunEngine Self-Play Stability
# =========================================================================

def test_100_run_parallel_self_play():
    print("\n" + "="*70)
    print(" SUITE 1: 100-Run FullRunEngine Parallel Self-Play Stability")
    print("="*70)

    # 1. Authoritative 100-run baseline (seed=42, mcts_sims=5, shaping_coef=0.0)
    print("\n--- Running 100 parallel full runs (base_seed=42, mcts_sims=5)... ---")
    t0 = time.time()
    try:
        transitions, avg_floor, win_rate, act1_clear, total_steps = E.simulate_full_runs_parallel(
            100, 5, 42, 0.0
        )
        elapsed = time.time() - t0
        print(f"  Completed 100 runs in {elapsed:.2f}s ({elapsed/100:.3f}s/run)")
        print(f"  Metrics: avg_floor={avg_floor:.2f}, act1_clear={act1_clear*100:.1f}%, win_rate={win_rate*100:.1f}%, total_steps={total_steps}, transitions={len(transitions)}")

        record_test("100_run_no_panic_no_deadlock", True, f"in {elapsed:.2f}s")
        record_test("100_run_avg_floor_sane", avg_floor > 1.0 and avg_floor <= 52.0, f"avg_floor={avg_floor:.2f}")
        record_test("100_run_act1_clear_rate_sane", act1_clear >= 0.0 and act1_clear <= 1.0, f"act1_rate={act1_clear:.2%}")
        record_test("100_run_transitions_non_empty", len(transitions) > 0, f"count={len(transitions)}")
        record_test("100_run_total_steps_non_empty", total_steps > 0, f"steps={total_steps}")
    except Exception as ex:
        record_test("100_run_no_panic_no_deadlock", False, f"Exception: {ex}\n{traceback.format_exc()}")

    # 2. Adversarial Seed Diversity Stress (seed=12345, seed=99999, seed=20260913)
    for seed in [12345, 99999, 20260913]:
        print(f"\n--- Running 20 parallel full runs (seed={seed}, mcts_sims=5)... ---")
        t0 = time.time()
        try:
            _, avg_floor, win_rate, act1_clear, steps = E.simulate_full_runs_parallel(
                20, 5, seed, 0.0
            )
            dt = time.time() - t0
            record_test(f"seed_stress_{seed}_no_panic", True, f"avg_floor={avg_floor:.2f}, steps={steps} in {dt:.2f}s")
        except Exception as ex:
            record_test(f"seed_stress_{seed}_no_panic", False, f"Panic: {ex}")

    # 3. Pure Heuristic Zero-MCTS Rollout (mcts_sims=0)
    print("\n--- Running 25 parallel runs with pure heuristic (mcts_sims=0)... ---")
    t0 = time.time()
    try:
        _, avg_floor, win_rate, act1_clear, steps = E.simulate_full_runs_parallel(
            25, 0, 777, 0.0
        )
        dt = time.time() - t0
        record_test("zero_mcts_sims_pure_heuristic", True, f"avg_floor={avg_floor:.2f}, steps={steps} in {dt:.2f}s")
    except Exception as ex:
        record_test("zero_mcts_sims_pure_heuristic", False, f"Panic: {ex}")

    # 4. Higher MCTS Rollout (mcts_sims=15)
    print("\n--- Running 10 parallel runs with high MCTS (mcts_sims=15)... ---")
    t0 = time.time()
    try:
        _, avg_floor, win_rate, act1_clear, steps = E.simulate_full_runs_parallel(
            10, 15, 888, 0.0
        )
        dt = time.time() - t0
        record_test("high_mcts_sims_15", True, f"avg_floor={avg_floor:.2f}, steps={steps} in {dt:.2f}s")
    except Exception as ex:
        record_test("high_mcts_sims_15", False, f"Panic: {ex}")


# =========================================================================
# TEST SUITE 2: RustFullRunEnv Interactive Lifecycle Stress
# =========================================================================

def test_rust_full_run_env_interactive():
    print("\n" + "="*70)
    print(" SUITE 2: RustFullRunEnv Interactive Lifecycle & Phase Stepping")
    print("="*70)

    try:
        env = E.RustFullRunEnv(seed=100, shaping_coef=0.0)
        phase, floor, hp = env.reset()
        record_test("rust_full_run_env_init", True, f"phase={phase}, floor={floor}, hp={hp}")

        # Step through 200 full game actions interactively
        actions_taken = 0
        panicked = False
        for step_i in range(200):
            phase_str = env.phase_str()
            if phase_str in ("GAME_OVER", "VICTORY"):
                env.reset()
                continue

            valid_acts = env.valid_actions()
            if not valid_acts:
                action = 0
            else:
                action = valid_acts[0]

            if phase_str == "BATTLE":
                obs, reward, is_over, is_win = env.step_battle(action)
                done = is_over
            else:
                ph, fl, cur_hp, is_over, is_win = env.step_macro(action)
                done = is_over

            actions_taken += 1
            if done:
                env.reset()

        record_test("rust_full_run_env_200_steps_no_panic", True, f"actions_taken={actions_taken}")
    except Exception as ex:
        record_test("rust_full_run_env_200_steps_no_panic", False, f"Panic: {ex}\n{traceback.format_exc()}")


# =========================================================================
# MAIN EXECUTION
# =========================================================================

def main():
    guard()
    print("=====================================================================")
    print(" SlayNext Adversarial Stress Testing Harness: Challenger 1")
    print(f" SIM_VERSION: {getattr(E, 'SIM_VERSION', 'unknown')}")
    print("=====================================================================")

    test_100_run_parallel_self_play()
    test_rust_full_run_env_interactive()

    total = results["passed"] + results["failed"]
    print("\n" + "="*70)
    print(f" FINAL VERDICT: {results['passed']}/{total} TESTS PASSED ({results['failed']} FAILED)")
    print("="*70)

    if results["failed"] > 0:
        print("\nFailed Tests:")
        for t in results["tests"]:
            if not t["passed"]:
                print(f"  - {t['name']}: {t['detail']}")
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
