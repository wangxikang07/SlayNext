import os
import sys
import torch
import numpy as np

ROOT = r'c:\made_in_AI\slay'
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'slay_next'))
from slay_next.engine_version import guard

import sts_rust_engine as E

def run_slavers_sim(num_trials=5):
    # Deck from real death run 1790945093 at floor 23
    deck = [
        'Strike_R', 'Strike_R', 'Strike_R', 'Strike_R', 'Strike_R',
        'Defend_R', 'Defend_R', 'Defend_R', 'Defend_R',
        'Bash+', 'InfernalBlade', 'Thunderclap+', 'Anger',
        'PanicButton', 'Bludgeon', 'Hemokinesis', 'PerfectedStrike',
        'Uppercut', 'Havoc', 'Corruption', 'SwordBoomerang', 'Impatience'
    ]
    monsters = ["Taskmaster", "SlaverRed", "SlaverBlue"]

    print("============================================================")
    print("Testing Standalone Battle: Slavers vs Real Death Deck")
    print("============================================================")

    dmg_list = []
    turns_list = []
    wins = 0

    for trial in range(num_trials):
        seed = 42 + trial * 1007
        env = E.RustBattleEnv(deck, monsters, hp_scale=1.0, seed=seed)
        obs = env.reset()
        start_hp = env.player_hp()
        step_count = 0
        actions_played = []
        
        while not (env.is_victory() or env.is_defeat()) and step_count < 100:
            step_count += 1
            valids = env.valid_actions()
            if not valids:
                break
            if len(valids) == 1:
                act = valids[0]
            else:
                # Run MCTS
                act, dist = env.run_mcts(80, seed + step_count)
                if act not in valids:
                    act = valids[0]
            
            actions_played.append(act)
            obs, r, done, won = env.step(act)

        end_hp = env.player_hp()
        dmg = max(0, start_hp - end_hp)
        won = env.is_victory()
        if won: wins += 1
        dmg_list.append(dmg)
        turns = actions_played.count(75) + 1
        turns_list.append(turns)
        print(f"Trial {trial+1}: Won={won} | HP: {start_hp} -> {end_hp} (Lost {dmg}) in {turns} turns ({len(actions_played)} actions)")

    print(f"\nSummary over {num_trials} trials:")
    print(f"  Win Rate: {wins/num_trials*100:.1f}%")
    print(f"  Avg Damage Taken: {sum(dmg_list)/len(dmg_list):.1f}")
    print(f"  Avg Turns: {sum(turns_list)/len(turns_list):.1f}")

if __name__ == '__main__':
    guard()
    run_slavers_sim()
