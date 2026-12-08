import os
import sys
import torch
from collections import defaultdict

ROOT = r'c:\made_in_AI\slay'
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'slay_next'))
from slay_next.engine_version import guard

import sts_rust_engine as E
from slay_next.models.macro_scorer import MacroScorer
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game

def run_sim_diagnostics(n_games=15):
    macro_path = os.path.join(ROOT, 'checkpoints/coevolution/best_macro.pt')
    battle_path = os.path.join(ROOT, 'checkpoints/coevolution/best_battle.pt')

    ck_m = torch.load(macro_path, map_location='cpu', weights_only=False)
    macro_sd = ck_m['ema'] if 'ema' in ck_m else ck_m['net']
    macro_net = MacroScorer(obs_dim=420, desc_dim=368)
    macro_net.load_state_dict(macro_sd)
    macro_net.eval()

    ck_b = torch.load(battle_path, map_location='cpu', weights_only=False)
    battle_sd = ck_b['ema'] if 'ema' in ck_b else ck_b['model_state_dict']
    battle_net = EntityTransformer(action_dim=76)
    battle_net.load_state_dict(battle_sd)
    battle_net.eval()

    floors = []
    enemy_damage = defaultdict(list)
    enemy_turns = defaultdict(list)
    deaths = defaultdict(int)

    base_seeds = [20261000 + i * 7 for i in range(n_games)]
    
    print(f"Running {n_games} Sim Search games with diagnostic combat tracking...")
    for idx, seed in enumerate(base_seeds):
        # We wrap play_coevolve_game
        # Note: play_coevolve_game does not expose per-battle damage by default, 
        # but let's check its return or we can run with full_run engine
        g = play_coevolve_game(
            seed=seed,
            macro_net=macro_net,
            battle_net=battle_net,
            train=False,
            mcts_sims=50,
            eval_mode='search',
        )
        fl = g['floor']
        floors.append(fl)
        win = g['win']
        hp = g['hp']
        deck_len = len(g['deck_cards'])
        print(f"  Game {idx+1}/{n_games} (seed {seed}): Floor {fl:2d} | Win: {win} | HP: {hp:2d} | Deck: {deck_len}")

    avg_fl = sum(floors) / len(floors)
    print(f"\nSim Avg Floor: {avg_fl:.2f}")

if __name__ == '__main__':
    guard()
    run_sim_diagnostics(10)
