"""Baseline evaluation: random policy win rate against various monsters.

Usage:
    python -m src.training.evaluate --monster LouseNormal --games 200
    python -m src.training.evaluate --all --games 200
"""
from __future__ import annotations

import argparse
import random
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from sts_env.env import StsBattleEnv

DEFAULT_DECK = ["Strike_R"] * 4 + ["Defend_R"] * 4 + ["Bash"] * 2
MONSTERS = ["LouseNormal", "LouseDefensive", "Cultist", "JawWorm", "GremlinNob",
            "SlaverBlue", "SlaverRed", "GremlinFat", "GremlinTsundere", "Looter",
            "Sentry", "FungiBeast", "AcidSlime_M", "AcidSlime_S", "SpikeSlime_M",
            "SpikeSlime_S"]


def random_winrate(deck, monster, games, ascension=0, seed=None):
    if seed is not None:
        random.seed(seed)
    wins = 0
    for _ in range(games):
        env = StsBattleEnv(deck, [monster], ascension)
        env.reset()
        done = False
        while not done:
            env.step(env.action_space.sample())
            done = env.game.is_terminal()
        if env.game.victory:
            wins += 1
    return wins / games


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--monster", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deck", default=None,
                        help="comma separated cardid:count, e.g. Strike_R:4,Defend_R:4,Bash:2")
    args = parser.parse_args()

    deck = DEFAULT_DECK
    if args.deck:
        deck = []
        for part in args.deck.split(","):
            name, _, cnt = part.partition(":")
            deck += [name] * (int(cnt) if cnt else 1)

    targets = MONSTERS if args.all or not args.monster else [args.monster]
    print(f"deck={deck}")
    print(f"{'monster':<16}{'random_winrate':>16}")
    for m in targets:
        wr = random_winrate(deck, m, args.games, seed=args.seed)
        print(f"{m:<16}{wr:>16.3f}")


if __name__ == "__main__":
    main()
