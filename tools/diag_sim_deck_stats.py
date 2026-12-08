import os
import sys
import torch
from collections import Counter

ROOT = r'c:\made_in_AI\slay'
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'slay_next'))

from slay_next.models.macro_scorer import MacroScorer
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game

def run_sim_25():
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

    n = 25
    floors = []
    deck_sizes = []
    all_cards = []
    deaths = Counter()
    rests = 0
    smiths = 0

    print(f"Running {n} Sim Search games to gather exact macro and combat stats...")
    for i in range(n):
        seed = 20261000 + i * 17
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
        deck = g['deck_cards']
        deck_sizes.append(len(deck))
        all_cards.extend(deck)
        if not g['win']:
            # Check last combat
            combats = g.get('combat_summary', [])
            last_c = combats[-1] if combats else {}
            ctype = "BOSS" if last_c.get('is_boss') else ("ELITE" if last_c.get('is_elite') else "NORM")
            deaths[f"Floor {fl} ({ctype})"] += 1

    print("\n=== Sim 25-Game Search Summary ===")
    print(f"Avg Floor: {sum(floors)/n:.2f}")
    print(f"Avg Deck Size: {sum(deck_sizes)/n:.1f}")
    print(f"Max Floor: {max(floors)}")
    print(f"Act 1 Clear (>=17): {sum(1 for f in floors if f >= 17)/n*100:.1f}%")
    print(f"Act 2 Clear (>=34): {sum(1 for f in floors if f >= 34)/n*100:.1f}%")
    print(f"Act 3 Clear (>=51): {sum(1 for f in floors if f >= 51)/n*100:.1f}%")
    
    print("\nDeaths by Location:")
    for loc, cnt in deaths.most_common():
        print(f"  {loc:25s}: {cnt}")

    print("\nMost Picked Cards in Sim:")
    c_counts = Counter(all_cards)
    for c, cnt in c_counts.most_common(20):
        print(f"  {c:25s}: {cnt}")

if __name__ == '__main__':
    run_sim_25()
