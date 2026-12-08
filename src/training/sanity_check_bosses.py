"""Environment sanity check: can a "god deck" beat every boss?

Purpose: distinguish an environment bug from a model weakness. If a player
with absurd strength (100), a huge block buffer, and reloadable energy still
loses or hangs against a boss, the environment itself is broken.

Usage:
    python -m src.training.sanity_check_bosses [--act N] [--boss ID] [--seeds N]
"""
from __future__ import annotations

import argparse
import sys
import os
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from sts_env.env import StsBattleEnv
from sts_env.game_context import GameContext
from sts_env.powers import StrengthPower, DexterityPower


def god_deck():
    """A deck that can output huge damage per turn and block everything."""
    # lots of strikes (for damage) + defends (for block); with huge strength
    # every strike one-shots, every defend is a massive block.
    return ["Strike_R"] * 30 + ["Defend_R"] * 30


def godify(g: GameContext, strength: int = 100, dexterity: int = 100,
           energy: int = 20, hp: int = 500) -> None:
    """Give the player overwhelming stats so only an env bug can kill them."""
    p = g.player
    p.current_hp = hp
    p.max_hp = hp
    p.energy = energy
    p.energy_master = energy
    p.add_power(StrengthPower(p, strength))
    p.add_power(DexterityPower(p, dexterity))


def run_boss(monster_id: str, seeds: int = 8, max_steps: int = 200,
             strength: int = 100, dexterity: int = 100) -> dict:
    """Try to beat a boss with a god deck; return win/loss/hang."""
    wins = 0
    losses = 0
    hangs = 0
    turns_max = 0
    for s in range(seeds):
        random.seed(s)
        env = StsBattleEnv(god_deck(), [monster_id])
        env.reset()
        g = env.game
        godify(g, strength=strength, dexterity=dexterity)
        guard = 0
        while not g.is_terminal() and guard < max_steps:
            guard += 1
            if g.phase != "PLAYER":
                g.run_monster_turn()
                continue
            # greedily play the first playable non-END_TURN action (re-fetch
            # each step: card indices shift as cards leave the hand).
            acted = False
            while g.phase == "PLAYER" and not g.is_terminal():
                act = None
                for a in g.valid_actions():
                    if a[0] != "END_TURN" and a[0] != "POTION":
                        act = a
                        break
                if act is None:
                    break
                g.apply_action(act)
                g.check_battle_over()
                acted = True
            if g.is_terminal():
                break
            if not acted:
                # nothing playable (all too expensive) -> end turn
                g.end_player_turn()
        if g.victory:
            wins += 1
        elif g.is_terminal():
            losses += 1
            if guard >= max_steps:
                hangs += 1
        else:
            hangs += 1
    return {"wins": wins, "losses": losses, "hangs": hangs, "seeds": seeds}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--act", type=int, default=None,
                        help="test all bosses in this act (1/2/3)")
    parser.add_argument("--boss", default=None, help="single boss monster id")
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()

    from sts_env.full_run import FullRunEnv
    ref = FullRunEnv(seed=0)
    bosses = []
    if args.boss:
        bosses = [args.boss]
    else:
        for act in ([args.act] if args.act else [1, 2, 3]):
            bosses += ref.boss_pool[act]

    print(f"=== boss sanity check: {bosses} (seeds={args.seeds}) ===", flush=True)
    all_ok = True
    for bid in bosses:
        r = run_boss(bid, seeds=args.seeds)
        ok = r["wins"] == r["seeds"] and r["hangs"] == 0
        all_ok &= ok
        tag = "OK  " if ok else ("HANG" if r["hangs"] else "FAIL")
        print(f"  [{tag}] {bid:16s} win={r['wins']}/{r['seeds']} "
              f"loss={r['losses']} hang={r['hangs']}", flush=True)
    print(f"=== result: {'ALL BOSSES BEATABLE' if all_ok else 'ENVIRONMENT BUG DETECTED'} ===", flush=True)


if __name__ == "__main__":
    main()
