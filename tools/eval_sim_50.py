import os
import sys
import time
import json
import numpy as np
import torch
from collections import Counter
import concurrent.futures

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
from slay_next.engine_version import guard

import sts_rust_engine as E
from slay_next.models.macro_scorer import MacroScorer
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game

def run_single_game(args):
    seed, macro_sd, battle_sd, mode, mcts_sims = args
    macro_net = MacroScorer(obs_dim=420, desc_dim=368)
    macro_net.load_state_dict(macro_sd)
    macro_net.eval()

    battle_net = EntityTransformer(action_dim=76)
    battle_net.load_state_dict(battle_sd)
    battle_net.eval()

    g = play_coevolve_game(
        seed=seed,
        macro_net=macro_net,
        battle_net=battle_net,
        train=False,
        mcts_sims=mcts_sims,
        eval_mode=mode,
    )
    return {
        "seed": seed,
        "floor": g["floor"],
        "win": g["win"],
        "deck_len": len(g["deck_cards"]),
        "deck_cards": g["deck_cards"],
        "hp": g["hp"]
    }

def main():
    guard()
    n_games = 50
    mode = "search"
    mcts_sims = 50
    print(f"Loading weights for simulation evaluation ({n_games} games, mode={mode}, sims={mcts_sims})...")
    
    ck_m = torch.load(os.path.join(ROOT, "checkpoints/coevolution/latest_macro.pt"), map_location="cpu", weights_only=False)
    macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]

    ck_b = torch.load(os.path.join(ROOT, "checkpoints/coevolution/latest_battle.pt"), map_location="cpu", weights_only=False)
    battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]

    tasks = [(1000 + i, macro_sd, battle_sd, mode, mcts_sims) for i in range(n_games)]

    t0 = time.time()
    results = []
    # Use ProcessPoolExecutor with 5 workers (matching the 5 parallel instances)
    with concurrent.futures.ProcessPoolExecutor(max_workers=5) as executor:
        for idx, res in enumerate(executor.map(run_single_game, tasks)):
            results.append(res)
            print(f"[{idx+1:02d}/{n_games}] Seed {res['seed']} -> Floor {res['floor']}, Win: {res['win']}, Deck: {res['deck_len']}, HP: {res['hp']}", flush=True)

    elapsed = time.time() - t0
    floors = [r["floor"] for r in results]
    wins = [r["win"] for r in results]
    act1_clears = [r["floor"] >= 17 for r in results]
    act2_clears = [r["floor"] >= 33 for r in results]
    boss_reaches = [r["floor"] >= 16 for r in results]

    print("\n" + "=" * 70)
    print(f"=== SIMULATION 50-GAME EVALUATION REPORT ({elapsed:.1f}s) ===")
    print("=" * 70)
    print(f"Total Runs:          {n_games}")
    print(f"Average Floor:       {np.mean(floors):.2f} (std: {np.std(floors):.2f})")
    print(f"Median Floor:        {np.median(floors):.1f}")
    print(f"Min / Max Floor:     {min(floors)} / {max(floors)}")
    print(f"Boss Reach Rate:     {np.mean(boss_reaches)*100:.1f}% ({sum(boss_reaches)}/{n_games})")
    print(f"Act 1 Clear Rate:    {np.mean(act1_clears)*100:.1f}% ({sum(act1_clears)}/{n_games})")
    print(f"Act 2 Clear Rate:    {np.mean(act2_clears)*100:.1f}% ({sum(act2_clears)}/{n_games})")
    print(f"Win Rate:            {np.mean(wins)*100:.1f}% ({sum(wins)}/{n_games})")
    print("-" * 70)

    # Card statistics
    card_counts = Counter()
    for r in results:
        for c in r["deck_cards"]:
            card_counts[c] += 1

    print("Top 20 Most Frequent Cards in Simulation Master Decks:")
    for c, cnt in card_counts.most_common(20):
        print(f"  {c:20s}: {cnt:3d} ({cnt/n_games:.2f} per deck)")

    print("\nDefensive Card Tracker across 50 runs:")
    defensive_checks = ["ShrugItOff", "ShrugItOff+", "FlameBarrier", "FlameBarrier+", "Disarm", "Disarm+", "Shockwave", "Shockwave+", "FeelNoPain", "FeelNoPain+", "Impervious", "Impervious+", "TrueGrit", "TrueGrit+", "PowerThrough", "PowerThrough+"]
    for dc in defensive_checks:
        cnt = card_counts.get(dc, 0)
        print(f"  {dc:18s}: {cnt:3d} ({cnt/n_games:.2f} per deck)")
    print("=" * 70)

if __name__ == "__main__":
    main()
