import os
import sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

from slay_next.models.macro_scorer import MacroScorer
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game

macro_path = os.path.join(ROOT, "checkpoints/coevolution/latest_macro.pt")
battle_path = os.path.join(ROOT, "checkpoints/coevolution/latest_battle.pt")

ck_m = torch.load(macro_path, map_location="cpu", weights_only=False)
macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]

ck_b = torch.load(battle_path, map_location="cpu", weights_only=False)
battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]

macro_net = MacroScorer(obs_dim=420, desc_dim=368)
macro_net.load_state_dict(macro_sd)
macro_net.eval()

battle_net = EntityTransformer(action_dim=76)
battle_net.load_state_dict(battle_sd)
battle_net.eval()

print("=== PROFILING 25 PURE SIMULATION RUNS (Act 1 focus) ===")
act1_clears = 0
boss_deaths = {}
boss_wins = {}
floors = []
for i in range(25):
    seed = 20261001 + i * 7
    g = play_coevolve_game(
        seed=seed,
        macro_net=macro_net,
        battle_net=battle_net,
        train=False,
        mcts_sims=50,
        eval_mode="pure",
    )
    fl = g["floor"]
    floors.append(fl)
    deck = g["deck_cards"]
    hp = g["hp"]
    print(f"[{i+1:02d}/25] Seed {seed} -> Floor {fl:2d} | HP: {hp:2d} | Deck len: {len(deck)}: {deck[:5]}...")
    if fl >= 17:
        act1_clears += 1

print(f"\nAvg Floor: {np.mean(floors):.2f}, Act 1 Clear: {act1_clears}/25 ({act1_clears/25*100:.1f}%)")
