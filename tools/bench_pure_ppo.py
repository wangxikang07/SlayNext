#!/usr/bin/env python3
"""Steady-state throughput and VRAM benchmark for `--preset pure_ppo` on RTX 4060.

Measures:
1. Worker + CUDA PolicyServer zero-search streaming rollout throughput (dec/s, g/h)
2. Full 3-epoch Battle PPO (Muon + grad_accum=8 + bf16 + HL-detach) + Macro PPO (Muon + HL-detach) update time
3. Learner Peak CUDA VRAM (`max_memory_allocated`) and total GPU VRAM (`mem_get_info`)
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path
import queue
import random
import subprocess
import sys
import time
import types

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sts_rust_engine as E
from slay_next.engine_version import assert_engine_matches
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.models.macro_scorer import MacroCritic, MacroScorer
from slay_next.training.battle_ppo import BattleReplayRingBuffer, extract_flat_batch, run_battle_ppo_distill_update
from slay_next.training.config import PURE_PPO_PRESET, build_parser, build_reward_opts
from slay_next.training.macro_features import BATTLE_ACTION_DIM, BATTLE_OBS_DIM, INPUT_DIM, OBS_DIM
from slay_next.training.macro_ppo import EMA, run_macro_ppo_update
from slay_next.training.muon import HybridMuonAdam
from slay_next.training.policy_server import PolicyServerHandle
from slay_next.training.rollout_worker import daemon_worker_coevolve


def _gpu_used_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            return float(total_b - free_b) / (1024.0 * 1024.0)
        return 0.0


def _game_decisions(r: dict) -> int:
    fb = r.get("flat_battle")
    b_dec = len(fb["obs"]) if isinstance(fb, dict) and "obs" in fb else len(r.get("battle_traj", []))
    return int(b_dec) + int(len(r.get("macro_traj", [])))


def run_benchmark(
    workers: int,
    envs_per_worker: int,
    warmup_games: int,
    bench_games: int,
    policy_max_batch: int,
    policy_window_ms: float,
    target_learner_decisions: int,
) -> int:
    assert_engine_matches("bench_pure_ppo")
    if not torch.cuda.is_available():
        raise SystemExit("[BENCH][ABORT] CUDA device required.")

    parser = build_parser(root_dir=ROOT)
    args = parser.parse_args(["--preset", "pure_ppo", "--no-events"])
    for k, v in PURE_PPO_PRESET.items():
        setattr(args, k, v)
    args.workers = int(workers)
    args.envs_per_worker = int(envs_per_worker)
    args.policy_max_batch = int(policy_max_batch)
    args.policy_window_ms = float(policy_window_ms)

    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_amp = True

    macro_net = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).to(device)
    macro_critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).to(device)
    battle_net = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).to(device)
    ema_macro = EMA(macro_net, decay=0.995)
    ema_battle = EMA(battle_net, decay=0.995)

    opt_macro = HybridMuonAdam(macro_net, adam_lr=3e-4, muon_lr=2e-3, adam_eps=1e-5, weight_decay=0.0, device=device)
    opt_critic = HybridMuonAdam(macro_critic, adam_lr=6e-4, muon_lr=2e-3, adam_eps=1e-5, weight_decay=0.0, device=device)
    opt_battle = HybridMuonAdam(battle_net, adam_lr=3e-4, muon_lr=2e-3, adam_eps=1e-5, weight_decay=0.0, device=device)
    empty_buf = BattleReplayRingBuffer(capacity=1, obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM)

    ctx = mp.get_context("spawn")
    shared_macro = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).to("cpu"); shared_macro.eval(); shared_macro.share_memory()
    shared_macro_eval = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).to("cpu"); shared_macro_eval.eval(); shared_macro_eval.share_memory()
    shared_critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).to("cpu"); shared_critic.eval(); shared_critic.share_memory()
    shared_critic_eval = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).to("cpu"); shared_critic_eval.eval(); shared_critic_eval.share_memory()
    shared_version = ctx.Value("i", 1)
    shared_eval_version = ctx.Value("i", 1)
    from slay_next.training.playout_coevolve import PlayoutCoEvolver, zero_leaf_value_weights, zero_nnue_weights
    playout_tmp = PlayoutCoEvolver(update_every=999999)
    shared_playout = ctx.Array("f", playout_tmp.active_weights)
    shared_playout_nnue = ctx.Array("f", playout_tmp.active_nnue_weights or zero_nnue_weights())
    shared_playout_leaf = ctx.Array("f", playout_tmp.active_leaf_weights or zero_leaf_value_weights())
    shared_playout_version = ctx.Value("i", 0)
    weight_lock = ctx.Lock()
    with weight_lock:
        shared_macro.load_state_dict({k: v.cpu() for k, v in macro_net.state_dict().items()})
        shared_critic.load_state_dict({k: v.cpu() for k, v in macro_critic.state_dict().items()})

    policy_srv = PolicyServerHandle(
        {k: v.cpu() for k, v in battle_net.state_dict().items()},
        device="cuda",
        max_batch=int(policy_max_batch),
        window_ms=float(policy_window_ms),
        amp_dtype=amp_dtype,
    )
    policy_addr = f"127.0.0.1:{policy_srv.port}"
    reward_opts = build_reward_opts(args)

    task_q, eval_q, res_q, eval_res_q = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Queue()
    stop_ev = ctx.Event()
    procs = []
    t_spawn0 = time.perf_counter()
    for i in range(workers):
        p = ctx.Process(
            target=daemon_worker_coevolve,
            args=(
                i, task_q, res_q,
                shared_macro, None, shared_version,
                shared_macro_eval, None, shared_eval_version,
                weight_lock, stop_ev, eval_res_q, shared_critic, policy_addr,
                shared_playout, shared_playout_version, shared_playout_nnue,
            ),
            kwargs={
                "eval_task_queue": eval_q,
                "shared_critic_eval": shared_critic_eval,
                "shared_playout_leaf": shared_playout_leaf,
                "envs_per_worker": int(envs_per_worker),
            },
            daemon=True,
        )
        p.start()
        procs.append(p)

    def _run_games(n_games: int, base_seed: int) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        for g in range(n_games):
            task_q.put((
                "TRAIN", base_seed + g * 13, 0, 0, None, 1.0, 0.0,
                int(shared_version.value), 0.0, 0, (False, False, False), None, reward_opts, None,
            ))
        out = []
        while len(out) < n_games:
            try:
                msg = res_q.get(timeout=30.0)
            except (queue.Empty, TimeoutError):
                if not any(p.is_alive() for p in procs):
                    raise RuntimeError("Workers terminated during benchmark")
                continue
            if msg[0] == "TRAIN":
                out.append(msg[1])
        return out, time.perf_counter() - t0

    try:
        print(f"[BENCH] PolicyServer={policy_addr} workers={workers} envs_per_worker={envs_per_worker} (slots={workers * envs_per_worker})", flush=True)
        _, warm_s = _run_games(warmup_games, 100000)
        t_ready = time.perf_counter() - t_spawn0
        print(f"[BENCH] Warmup {warmup_games} games done in {warm_s:.2f}s (total startup+warm={t_ready:.2f}s)", flush=True)

        vram_before_mb = _gpu_used_mb()
        results, rollout_s = _run_games(bench_games, 500000)
        total_b_dec = sum(len(r["flat_battle"]["obs"]) for r in results)
        total_m_dec = sum(len(r.get("macro_traj", [])) for r in results)
        total_dec = total_b_dec + total_m_dec
        roll_dec_s = float(total_dec) / max(1e-6, rollout_s)
        roll_gph = 3600.0 * float(bench_games) / max(1e-6, rollout_s)

        # Pad to target_learner_decisions cleanly if early untrained games ran short of 131k
        learner_results = list(results)
        cur_dec = total_dec
        while cur_dec < target_learner_decisions and learner_results:
            extra = results[: max(1, min(len(results), int((target_learner_decisions - cur_dec) // max(1, cur_dec // len(results))) + 1))]
            learner_results.extend(extra)
            cur_dec += sum(_game_decisions(r) for r in extra)

        cur_batch = extract_flat_batch(learner_results, boss_oversample=1)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        t_b0 = time.perf_counter()
        bres = run_battle_ppo_distill_update(
            battle_net, ema_battle, opt_battle, cur_batch, empty_buf,
            device, amp_dtype, use_amp, battle_epochs=3, battle_batch_size=1024,
            target_kl=0.0, value_loss_mode="hl_gauss",
            grad_accum=8, entropy_coef=0.025, hl_detach=True, skip_replay=True,
        )
        torch.cuda.synchronize()
        battle_s = time.perf_counter() - t_b0

        t_m0 = time.perf_counter()
        mres = run_macro_ppo_update(
            macro_net, macro_critic, ema_macro, opt_macro, opt_critic,
            learner_results, 0.5, 0.5, 0.0, args,
            entropy_coef=0.02, hl_detach=True,
        )
        torch.cuda.synchronize()
        macro_s = time.perf_counter() - t_m0

        peak_alloc_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        peak_res_gb = float(torch.cuda.max_memory_reserved(device)) / (1024.0 ** 3)
        vram_after_mb = _gpu_used_mb()
        learner_s = battle_s + macro_s
        learner_scaled_s = learner_s * (float(total_dec) / float(max(1, cur_dec)))
        comb_dec_s = float(total_dec) / max(1e-6, rollout_s + learner_scaled_s)
        comb_gph = 3600.0 * float(bench_games) / max(1e-6, rollout_s + learner_scaled_s)

        print(
            f"[BENCH][ROLLOUT] {bench_games} games in {rollout_s:.2f}s | dec={total_dec} (battle={total_b_dec}, macro={total_m_dec}) | "
            f"{roll_dec_s:,.0f} dec/s | {roll_gph:,.0f} g/h",
            flush=True,
        )
        print(
            f"[BENCH][LEARNER] n_dec={cur_dec} (battle_ppo={bres['ppo_samples']} steps={bres['total_steps']} opt={bres['opt_steps']}) | "
            f"battle={battle_s:.2f}s macro={macro_s:.2f}s total={learner_s:.2f}s | "
            f"skip_nf_b={bres['skipped_nonfinite']} skip_nf_m={mres['est_diag'].get('skipped_nonfinite', 0)}",
            flush=True,
        )
        print(
            f"[BENCH][COMBINED] steady_state={comb_dec_s:,.0f} dec/s ({comb_gph:,.0f} g/h) | "
            f"learner_peak_alloc={peak_alloc_gb:.2f} GB peak_reserved={peak_res_gb:.2f} GB | "
            f"gpu_used={vram_before_mb:.0f}->{vram_after_mb:.0f} MB ({vram_after_mb/1024.0:.2f} GB)",
            flush=True,
        )
        return 0
    finally:
        stop_ev.set()
        for _ in range(workers):
            try:
                task_q.put_nowait(("STOP",))
            except Exception:
                pass
        for p in procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
        policy_srv.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=PURE_PPO_PRESET["workers"])
    ap.add_argument("--envs-per-worker", type=int, default=PURE_PPO_PRESET["envs_per_worker"])
    ap.add_argument("--warmup-games", type=int, default=64)
    ap.add_argument("--bench-games", type=int, default=512)
    ap.add_argument("--policy-max-batch", type=int, default=PURE_PPO_PRESET["policy_max_batch"])
    ap.add_argument("--policy-window-ms", type=float, default=PURE_PPO_PRESET["policy_window_ms"])
    ap.add_argument("--target-learner-decisions", type=int, default=PURE_PPO_PRESET["target_decisions_per_update"])
    cli = ap.parse_args()
    raise SystemExit(
        run_benchmark(
            workers=cli.workers,
            envs_per_worker=cli.envs_per_worker,
            warmup_games=cli.warmup_games,
            bench_games=cli.bench_games,
            policy_max_batch=cli.policy_max_batch,
            policy_window_ms=cli.policy_window_ms,
            target_learner_decisions=cli.target_learner_decisions,
        )
    )
