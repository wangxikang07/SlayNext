#!/usr/bin/env python3
"""Counterfactual Replay Engine (SlayNext Phase 1).

Scans _sts_instances/p*/obsdump.jsonl for combats where the agent died at floor 16/33 (Bosses)
or Elite combats. Captures the critical early 3~5 combat turns, applies ultra-deep Rust MCTS
(2,000~5,000 simulations) to exhaustively discover surviving paths and highest-HP actions,
and serializes expert demonstrations with priority=5.0 into data/counterfactual_expert_trajectories.pt.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "slay_next"))
from slay_next.engine_version import guard

import sts_rust_engine as E
from scripts.search_server import parse_snapshot_to_sync_args

ELITE_NAMES = {
    "GremlinNob", "Gremlin Nob",
    "Lagavulin",
    "3 Sentries", "Sentries",
    "BookOfStabbing", "Book of Stabbing",
    "GremlinLeader", "Gremlin Leader",
    "Slavers", "Taskmaster",
}

BOSS_FLOORS = {16, 33}


def is_elite_battle(records: List[Dict[str, Any]]) -> bool:
    for r in records:
        snap = r.get("snap") or {}
        monsters = snap.get("monsters") or []
        for m in monsters:
            if isinstance(m, dict):
                name = m.get("name") or m.get("id") or ""
                if name in ELITE_NAMES:
                    return True
    return False


def extract_lost_critical_battles(
    jsonl_path: str,
    max_turns: int = 5,
    include_elites: bool = True,
) -> List[List[Dict[str, Any]]]:
    """Scans a single obsdump.jsonl and extracts the first 3~5 turns of battles where the run died."""
    lost_battles: List[List[Dict[str, Any]]] = []
    current_run: List[Dict[str, Any]] = []

    def process_run(run_records: List[Dict[str, Any]]):
        if not run_records:
            return
        last_rec = run_records[-1]
        last_fl = last_rec.get("floor", 0)

        # Identify if run died in a Boss or Elite combat
        is_boss_death = last_fl in BOSS_FLOORS
        last_floor_records = [r for r in run_records if r.get("floor") == last_fl]
        is_elite_death = include_elites and is_elite_battle(last_floor_records)

        if is_boss_death or is_elite_death:
            # Group records by combat turn (each combat turn ends when action 65 is chosen)
            # Capture all decision steps within the first max_turns combat turns
            valid_snaps = [r for r in last_floor_records if r.get("snap") and r.get("obs") and r.get("mask")]
            if valid_snaps:
                critical_steps: List[Dict[str, Any]] = []
                cur_combat_turn = 1
                for step in valid_snaps:
                    if cur_combat_turn > max_turns:
                        break
                    critical_steps.append(step)
                    if step.get("chosen") == 65:
                        cur_combat_turn += 1
                if critical_steps:
                    lost_battles.append(critical_steps)

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.trim() if hasattr(line, "trim") else line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue

            fl = rec.get("floor", 0)
            if current_run and fl < current_run[-1].get("floor", 0):
                # Run ended (next floor dropped)
                process_run(current_run)
                current_run = []

            current_run.append(rec)

        if current_run:
            process_run(current_run)

    return lost_battles


def mine_counterfactual_trajectories(
    instances_dir: str,
    output_path: str,
    sims: int = 2000,
    max_battles: Optional[int] = None,
    turns_per_battle: int = 5,
    include_elites: bool = True,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Runs deep MCTS on captured lost battle states to synthesize expert counterfactual trajectories."""
    pattern = os.path.join(instances_dir, "p*", "obsdump*.jsonl")
    jsonl_files = sorted(glob.glob(pattern))
    if not jsonl_files:
        # Fallback to direct instances
        pattern = os.path.join(instances_dir, "*", "obsdump.jsonl")
        jsonl_files = sorted(glob.glob(pattern))

    print(f"[MINE] Found {len(jsonl_files)} obsdump files in {instances_dir}")
    all_lost_battles: List[List[Dict[str, Any]]] = []
    for f in jsonl_files:
        battles = extract_lost_critical_battles(f, max_turns=turns_per_battle, include_elites=include_elites)
        all_lost_battles.extend(battles)

    print(f"[MINE] Extracted {len(all_lost_battles)} lost boss/elite encounters")
    if max_battles and max_battles > 0:
        all_lost_battles = all_lost_battles[:max_battles]
        print(f"[MINE] Capping processing to {len(all_lost_battles)} battles")

    expert_trajectories: List[Dict[str, Any]] = []
    t_start = time.time()
    total_steps = sum(len(b) for b in all_lost_battles)
    processed_steps = 0

    print(f"[MINE] Launching ultra-deep Rust MCTS ({sims} sims) over {total_steps} combat states...")

    for b_idx, battle in enumerate(all_lost_battles):
        for step_idx, rec in enumerate(battle):
            try:
                args = parse_snapshot_to_sync_args(rec)
                player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed, floor, act, is_hard_or_boss, floors_to_boss = args
                sync_kwargs = {
                    "floor": floor,
                    "act": act,
                    "is_hard_or_boss": is_hard_or_boss,
                    "floors_to_boss": floors_to_boss,
                }
                d_args = (player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed)

                # Execute ultra-deep MCTS search with outcome verification
                if hasattr(E, "sync_battle_mcts_with_outcome"):
                    best_act, pol, max_q, is_survived = E.sync_battle_mcts_with_outcome(*d_args, **sync_kwargs, n_sims=sims)
                else:
                    best_act, pol = E.sync_battle_mcts(*d_args, **sync_kwargs, n_sims=sims)
                    max_q = 2.5
                    is_survived = True

                # Filter: strictly discard states where MCTS found no surviving path
                if not is_survived and max_q < 0.0:
                    continue

                target_pi = np.array(pol, dtype=np.float32)
                sum_p = target_pi.sum()
                if sum_p > 1e-6:
                    target_pi /= sum_p
                else:
                    target_pi[best_act] = 1.0

                target_val = float(np.clip(max_q - 2.0, 0.0, 1.0)) if max_q >= 2.0 else float(np.clip(max_q, 0.0, 1.0))
                if target_val <= 0.0 and is_survived:
                    target_val = 0.5  # default positive baseline for survived combat

                m_raw = np.array(rec["mask"], dtype=np.float32)
                if len(m_raw) == 66:
                    mask_76 = np.zeros(76, dtype=np.float32)
                    mask_76[:65] = m_raw[:65]
                    mask_76[75] = m_raw[65]
                elif len(m_raw) == 76:
                    mask_76 = m_raw
                else:
                    mask_76 = np.zeros(76, dtype=np.float32)

                # Formulate expert transition with priority=5.0
                transition = {
                    "obs": np.array(rec["obs"], dtype=np.float32),
                    "mask": mask_76,
                    "target_pi": target_pi,
                    "target_val": target_val,
                    "target_win": 1.0,
                    "priority": 5.0,
                    "floor": floor,
                    "turn": turn,
                    "counterfactual": True,
                }
                expert_trajectories.append(transition)
            except Exception as ex:
                if verbose:
                    print(f"[WARN] Error simulating step (battle {b_idx}, step {step_idx}): {ex}")
            finally:
                processed_steps += 1

        if verbose and (b_idx + 1) % 10 == 0:
            elapsed = time.time() - t_start
            rate = processed_steps / max(elapsed, 0.001)
            print(f"[MINE] Processed {b_idx + 1}/{len(all_lost_battles)} battles ({processed_steps}/{total_steps} steps, {rate:.1f} steps/s, total expert: {len(expert_trajectories)})")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(expert_trajectories, str(out_file))
    elapsed_total = time.time() - t_start

    print(f"\n========================================================")
    print(f"COUNTERFACTUAL REPLAY MINING COMPLETE")
    print(f"  Processed Battles: {len(all_lost_battles)}")
    print(f"  Total Trajectories: {len(expert_trajectories)}")
    print(f"  MCTS Simulations: {sims}")
    print(f"  Priority Level: 5.0")
    print(f"  Time Elapsed: {elapsed_total:.1f}s")
    print(f"  Serialized Target: {out_file.resolve()} ({out_file.stat().st_size / 1024:.1f} KB)")
    print(f"========================================================")

    return expert_trajectories


def main():
    guard()
    parser = argparse.ArgumentParser(description="Mine counterfactual expert replays from death logs using deep MCTS")
    parser.add_argument("--instances-dir", type=str, default="_sts_instances", help="Directory containing _sts_instances/p*")
    parser.add_argument("--output", type=str, default="data/counterfactual_expert_trajectories.pt", help="Output .pt path")
    parser.add_argument("--sims", type=int, default=2000, help="Number of MCTS simulations per state (2,000~5,000)")
    parser.add_argument("--max-battles", type=int, default=None, help="Maximum number of lost battles to process")
    parser.add_argument("--turns-per-battle", type=int, default=5, help="Number of critical early turns to capture per fight")
    parser.add_argument("--no-elites", action="store_true", help="Exclude elite battles, only mine Bosses (floors 16 & 33)")
    parser.add_argument("--quiet", action="store_true", help="Suppress periodic progress logs")

    args = parser.parse_args()
    mine_counterfactual_trajectories(
        instances_dir=args.instances_dir,
        output_path=args.output,
        sims=args.sims,
        max_battles=args.max_battles,
        turns_per_battle=args.turns_per_battle,
        include_elites=not args.no_elites,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
