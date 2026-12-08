"""Targeted Warmup Runner: Runs 200 games of focused Boss and Elite warm-up and finetunes the battle network."""
import argparse
import os
import sys
import time
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from training.fullrun_train import FullRunTrainer


def main():
    parser = argparse.ArgumentParser(description="Run 200 targeted boss/elite warmups.")
    parser.add_argument("--ckpt", type=str, default="checkpoints/curriculum_winrate_50/final.pt",
                        help="Checkpoint to load and update")
    parser.add_argument("--num-boss-games", type=int, default=120,
                        help="Number of dedicated boss warmup fights")
    parser.add_argument("--num-elite-games", type=int, default=80,
                        help="Number of dedicated elite warmup fights")
    parser.add_argument("--train-steps", type=int, default=50,
                        help="Number of optimization steps on warmup data")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    print(f"=== Starting 200-Game Targeted Warmup Campaign ===", flush=True)
    print(f"Target Checkpoint: {args.ckpt}", flush=True)
    print(f"Boss Fights: {args.num_boss_games}, Elite Fights: {args.num_elite_games}", flush=True)

    trainer = FullRunTrainer(device=args.device, ckpt_dir="checkpoints/curriculum_winrate_50")
    trainer.load(args.ckpt)
    print(f"Successfully loaded model weights from {args.ckpt}", flush=True)

    start_time = time.time()

    # 1. Run Boss Warmup
    print(f"[*] Simulating {args.num_boss_games} high-intensity Boss fights (SlimeBoss, Guardian, Hexaghost)...", flush=True)
    for i in range(args.num_boss_games):
        trainer.boss_warmup(num_games=1)
        if (i + 1) % 30 == 0 or (i + 1) == args.num_boss_games:
            print(f"    Boss Warmup: {i + 1}/{args.num_boss_games} completed (Replay buffer size: {len(trainer.elite_replay)})", flush=True)

    # 2. Run Elite Warmup
    print(f"[*] Simulating {args.num_elite_games} deadly Elite fights (Nob, Lagavulin, Sentries)...", flush=True)
    for i in range(args.num_elite_games):
        trainer.elite_warmup(num_games=1)
        if (i + 1) % 20 == 0 or (i + 1) == args.num_elite_games:
            print(f"    Elite Warmup: {i + 1}/{args.num_elite_games} completed (Replay buffer size: {len(trainer.elite_replay)})", flush=True)

    elapsed_sim = time.time() - start_time
    print(f"[*] All 200 warmup battles simulated in {elapsed_sim:.1f}s. Collected {len(trainer.elite_replay)} decision transitions.", flush=True)

    # 3. Finetune Battle Network on Collected Warmup Replay
    print(f"[*] Executing {args.train_steps} gradient optimization steps on battle net...", flush=True)
    losses = []
    for step in range(args.train_steps):
        l = trainer.elite_train_step(batch_size=1024)
        losses.append(l)
        if (step + 1) % 10 == 0 or (step + 1) == args.train_steps:
            print(f"    Step {step + 1}/{args.train_steps}: Loss = {l:.4f}", flush=True)

    avg_loss = sum(losses) / len(losses) if losses else 0.0
    print(f"[*] Optimization complete. Average Loss: {avg_loss:.4f}", flush=True)

    # 4. Save Updated Checkpoint
    trainer.save(args.ckpt)
    backup_path = "checkpoints/curriculum_winrate_50/warmup_200.pt"
    trainer.save(backup_path)
    print(f"[OK] Successfully saved updated weights to {args.ckpt} and backup {backup_path}", flush=True)
    print(f"=== Targeted Warmup Campaign Finished in {time.time() - start_time:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
