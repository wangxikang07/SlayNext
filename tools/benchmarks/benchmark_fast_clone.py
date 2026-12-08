"""Test fast state cloning vs copy.deepcopy."""
import time
import copy
import sys
import os
sys.path.insert(0, os.path.abspath("src"))

from sts_env.game_context import GameContext
from sts_env.env import StsBattleEnv

def fast_clone_game(g: GameContext) -> GameContext:
    new_g = GameContext.__new__(GameContext)
    new_g.turn = g.turn
    new_g.phase = g.phase
    new_g.battle_over = g.battle_over
    new_g.victory = g.victory
    new_g.game_over = getattr(g, "game_over", False)
    new_g.ascension = g.ascension

    # Clone player
    p = g.player
    new_p = p.__class__.__new__(p.__class__)
    new_p.max_hp = p.max_hp
    new_p.current_hp = p.current_hp
    new_p.current_block = p.current_block
    new_p.energy = p.energy
    new_p.energy_master = p.energy_master
    new_p.game_hand_size = p.game_hand_size
    new_p.is_player = True
    new_p.is_dead = p.is_dead
    new_p.is_dying = p.is_dying
    new_p.half_dead = p.half_dead
    new_p.is_escaping = p.is_escaping
    new_p.damage_received_this_turn = p.damage_received_this_turn
    new_p.last_damage_taken = p.last_damage_taken
    new_p.stance = p.stance
    new_p.gold = p.gold
    new_p.potions = list(p.potions)
    new_p.relics = list(p.relics)  # shared reference for immutable/read-only relics during combat

    # Clone cards (make shallow stat copies)
    new_p.hand = [c.make_stat_equivalent_copy() for c in p.hand]
    new_p.draw_pile = [c.make_stat_equivalent_copy() for c in p.draw_pile]
    new_p.discard_pile = [c.make_stat_equivalent_copy() for c in p.discard_pile]
    new_p.exhaust_pile = [c.make_stat_equivalent_copy() for c in p.exhaust_pile]
    new_p.powers = [copy.copy(pow) for pow in p.powers]
    for pow in new_p.powers:
        pow.owner = new_p

    new_g.player = new_p

    # Clone monsters
    new_monsters = []
    for m in g.monsters:
        new_m = m.__class__.__new__(m.__class__)
        for k, v in m.__dict__.items():
            if k == "powers":
                new_m.powers = [copy.copy(pow) for pow in m.powers]
                for pow in new_m.powers:
                    pow.owner = new_m
            elif k == "game":
                new_m.game = new_g
            elif isinstance(v, list):
                setattr(new_m, k, list(v))
            else:
                setattr(new_m, k, v)
        new_monsters.append(new_m)
    new_g.monsters = new_monsters

    return new_g

def main():
    deck = ["Strike_R"] * 5 + ["Defend_R"] * 5 + ["Bash"] * 1 + ["ShrugItOff"] * 2
    env = StsBattleEnv(deck, ["TheGuardian"])
    env.reset()
    game = env.game

    n = 1000
    t0 = time.perf_counter()
    for _ in range(n):
        copy.deepcopy(game)
    t_deep = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(n):
        fast_clone_game(game)
    t_fast = time.perf_counter() - t0

    print(f"1000 copy.deepcopy: {t_deep*1000:.2f} ms ({t_deep/n*1000:.3f} ms/copy)")
    print(f"1000 fast_clone:    {t_fast*1000:.2f} ms ({t_fast/n*1000:.3f} ms/copy)")
    print(f"Speedup:            {t_deep/t_fast:.2f}x faster cloning!")

if __name__ == "__main__":
    main()
