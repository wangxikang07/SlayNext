import os
import sys
import torch

ROOT = r'c:\made_in_AI\slay'
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'slay_next'))
from slay_next.engine_version import guard

import sts_rust_engine as E

def test_jawworm():
    deck = ['Strike_R']*5 + ['Defend_R']*4 + ['Bash']
    monsters = ["JawWorm"]

    dmg_list = []
    turns_list = []

    for trial in range(20):
        seed = 1000 + trial * 37
        env = E.RustBattleEnv(deck, monsters, hp_scale=1.0, seed=seed)
        obs = env.reset()
        start_hp = env.player_hp()
        step_count = 0
        actions = []

        while not (env.is_victory() or env.is_defeat()) and step_count < 50:
            step_count += 1
            valids = env.valid_actions()
            if not valids:
                break
            if len(valids) == 1:
                act = valids[0]
            else:
                act, dist = env.run_mcts(60, seed + step_count)
                if act not in valids:
                    act = valids[0]
            actions.append(act)
            obs, r, done, won = env.step(act)

        end_hp = env.player_hp()
        dmg = max(0, start_hp - end_hp)
        turns = actions.count(75) + 1
        dmg_list.append(dmg)
        turns_list.append(turns)

    print(f"Jaw Worm (Floor 1) 20 Trials in Simulation:")
    print(f"  Avg Damage Taken: {sum(dmg_list)/len(dmg_list):.2f}")
    print(f"  Max Damage Taken: {max(dmg_list)}")
    print(f"  Zero-damage Fights: {dmg_list.count(0)} / {len(dmg_list)} ({dmg_list.count(0)/len(dmg_list)*100:.1f}%)")
    print(f"  Avg Turns: {sum(turns_list)/len(turns_list):.2f}")

if __name__ == '__main__':
    guard()
    test_jawworm()
