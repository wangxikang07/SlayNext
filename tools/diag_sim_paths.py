import os
import sys
import torch
from collections import defaultdict, Counter

ROOT = r'c:\made_in_AI\slay'
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'slay_next'))

from slay_next.models.macro_scorer import MacroScorer
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game

def analyze_sim_paths():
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
    print(f"Running {n} Sim Search games to gather Act 1 path, combat damage & campfires...")
    
    act1_combats_dmg = []
    act1_elites_count = []
    act1_rests = 0
    act1_smiths = 0
    act1_encounters = Counter()
    act1_encounters_dmg = defaultdict(list)

    for i in range(n):
        seed = 20261000 + i * 17
        g = play_coevolve_game(
            seed=seed,
            macro_net=macro_net,
            battle_net=battle_net,
            train=False,
            mcts_sims=50,
            eval_mode='search',
            verbose=False,
        )
        combats = g.get('combat_summary', [])
        run_act1_dmg = 0
        run_act1_elites = 0
        for c in combats:
            fl = c.get('floor', 0)
            if fl <= 16:
                dmg = c.get('dmg_lost', 0)
                run_act1_dmg += dmg
                if c.get('is_elite'):
                    run_act1_elites += 1
                raw_m = c.get('monsters', 'Unknown')
                m_str = raw_m if isinstance(raw_m, str) else " + ".join(raw_m)
                act1_encounters[m_str] += 1
                act1_encounters_dmg[m_str].append(dmg)
        act1_combats_dmg.append(run_act1_dmg)
        act1_elites_count.append(run_act1_elites)

    print("\n=== Sim Search Act 1 Damage & Elites Summary (25 runs) ===")
    print(f"  Avg Combat Damage Taken in Act 1: {sum(act1_combats_dmg)/n:.1f} HP (Real: 137.1 HP)")
    print(f"  Avg Elites Fought in Act 1:        {sum(act1_elites_count)/n:.2f} (Real: 1.96)")

    print("\n=== Sim Search Act 1 Encounters & Damage ===")
    for enc, count in act1_encounters.most_common():
        dmgs = act1_encounters_dmg[enc]
        avg_d = sum(dmgs) / len(dmgs)
        print(f"  {enc:40s} | Encounters: {count:2d} | Avg Dmg: {avg_d:.1f}")

if __name__ == '__main__':
    analyze_sim_paths()
