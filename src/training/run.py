"""Entry point for battle-policy training.

Usage:
    python -m src.training.run --iterations 100 --self-play 32
    python -m src.training.run --deck Strike_R:4,Defend_R:4,Bash:2 --monster LouseNormal

First batch: small fixed deck vs single weak enemy.
"""
from __future__ import annotations

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))


def parse_deck(s: str):
    """'Strike_R:4,Defend_R:4' -> ['Strike_R']*4 + ..."""
    deck = []
    for part in s.split(","):
        name, _, cnt = part.partition(":")
        cnt = int(cnt) if cnt else 1
        deck.extend([name] * cnt)
    return deck


def main():
    parser = argparse.ArgumentParser(description="Train StS battle policy")
    parser.add_argument("--deck", default="Strike_R:4,Defend_R:4,Bash:2",
                        help="comma-separated cardid:count")
    parser.add_argument("--monster", default="LouseNormal", help="monster id")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--self-play", type=int, default=16, help="games per iter")
    parser.add_argument("--train-steps", type=int, default=32)
    parser.add_argument("--n-sims", type=int, default=30, help="MCTS sims per decision")
    parser.add_argument("--eval-games", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--ckpt-dir", default="checkpoints/trial1")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        import random, numpy as np
        random.seed(args.seed)
        np.random.seed(args.seed)
        import torch
        torch.manual_seed(args.seed)

    from training.train import Trainer
    from training.monitor import Monitor

    deck = parse_deck(args.deck)
    trainer = Trainer(
        deck=deck,
        monster_ids=[args.monster],
        n_sims=args.n_sims,
        ckpt_dir=args.ckpt_dir,
        device=args.device,
    )
    monitor = Monitor(os.path.join("runs", os.path.basename(args.ckpt_dir)))

    def on_log(msg):
        # intercept eval lines to feed the monitor
        if "[iter" in msg and "winrate=" in msg:
            # parse: [iter N] games=X win=... winrate=W best=B loss=L
            try:
                it = int(msg.split("[iter")[1].split("]")[0].strip())
                wr = float(msg.split("winrate=")[1].split()[0])
                monitor.observe(it, trainer.stats, wr)
            except (ValueError, IndexError):
                pass

    trainer.run(
        total_iterations=args.iterations,
        self_play_games=args.self_play,
        train_steps=args.train_steps,
        eval_games=args.eval_games,
        eval_every=args.eval_every,
        save_every=args.save_every,
        log_fn=on_log,
    )

    # final evaluation with more games
    wr = trainer.evaluate(50)
    print(f"\n[final] winrate (50 games, greedy): {wr:.3f}")
    monitor.observe(args.iterations + 1, trainer.stats, wr)


if __name__ == "__main__":
    main()
