"""Entry point for full-run training.

Usage:
    python -m src.training.run_fullrun --iterations 100 --self-play 8
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))


def main():
    parser = argparse.ArgumentParser(description="Train full-run Slay the Spire policy")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--self-play", type=int, default=4, help="runs per iter")
    parser.add_argument("--train-steps", type=int, default=16, help="meta updates per iter")
    parser.add_argument("--battle-train-steps", type=int, default=8, help="battle updates per iter")
    parser.add_argument("--battle-n-sims", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-runs", type=int, default=10)
    parser.add_argument("--ckpt-dir", default="checkpoints/fullrun_v1")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pretrain", default="checkpoints/battle_warmup/best.pt",
                        help="battle pretrain checkpoint (RunNet-shaped, from warmup)")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--meta-lr", type=float, default=1e-3)
    parser.add_argument("--battle-lr", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=6,
                        help="Number of parallel worker processes for self-play")
    parser.add_argument("--enemy-scale", type=float, default=0.3,
                        help="Initial enemy HP scaling (0.3 = 30% HP, auto levels up when winrate >= 50%)")
    parser.add_argument("--resume", default=None,
                        help="resume from a saved checkpoint (e.g. checkpoints/co_train_v1/iter_280.pt)")
    args = parser.parse_args()

    import random, numpy as np
    import torch
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    from training.fullrun_train import FullRunTrainer

    trainer = FullRunTrainer(seed=args.seed, ascension=args.ascension,
                             battle_n_sims=args.battle_n_sims,
                             device=args.device, ckpt_dir=args.ckpt_dir,
                             meta_lr=args.meta_lr, battle_lr=args.battle_lr,
                             enemy_scale=args.enemy_scale,
                             num_workers=args.num_workers)
    if args.resume and os.path.exists(args.resume):
        trainer.load(args.resume, override_enemy_scale=args.enemy_scale)
        print(f"[fullrun] resumed from {args.resume} (runs={trainer.stats.get('runs')}, enemy_scale={trainer.enemy_scale})", flush=True)
    elif args.pretrain and os.path.exists(args.pretrain):
        trainer.load_battle_pretrain(args.pretrain)

    trainer.run(iterations=args.iterations, self_play=args.self_play,
                train_steps=args.train_steps,
                battle_train_steps=args.battle_train_steps,
                eval_every=args.eval_every, eval_runs=args.eval_runs)


if __name__ == "__main__":
    main()
