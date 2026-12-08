import os, sys, torch
ROOT = r'c:\made_in_AI\slay'
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'slay_next'))
from slay_next.models.macro_scorer import MacroScorer
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game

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

for seed in [20261001, 20261008, 20261015, 20261022, 20261029]:
    g = play_coevolve_game(seed=seed, macro_net=macro_net, battle_net=battle_net, train=False, mcts_sims=50, eval_mode='search')
    print(f"Seed {seed}: Floor {g['floor']}, Win: {g['win']}, HP: {g['hp']}, Deck ({len(g['deck_cards'])}): {g['deck_cards'][:8]}...")
