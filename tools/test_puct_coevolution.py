import os
import sys
import torch
import numpy as np

ROOT = r"c:\made_in_AI\slay"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
sys.path.insert(0, os.path.join(ROOT, "slay_next", "training"))
from slay_next.engine_version import guard

import sts_rust_engine as E
from models.macro_scorer import MacroScorer
from models.entity_transformer import EntityTransformer
from train_coevolution import play_coevolve_game, INPUT_DIM, BATTLE_ACTION_DIM


def test_puct_coevolution():
    print("Initializing test models...")
    macro_net = MacroScorer(input_dim=INPUT_DIM).to("cpu")
    battle_net = EntityTransformer(obs_dim=460, action_dim=BATTLE_ACTION_DIM, d_model=128, n_heads=4, n_layers=2).to("cpu")
    macro_net.eval()
    battle_net.eval()

    print("Testing play_coevolve_game with PUCT prior (seed=42)...")
    result = play_coevolve_game(
        seed=42,
        macro_net=macro_net,
        battle_net=battle_net,
        train=True,
        mcts_sims=30,
        asc=0,
        max_steps=50,
    )

    print("Game simulation completed successfully!")
    print(f"Floor reached: {result['floor']}")
    print(f"Battle traj length: {len(result['battle_traj'])}")
    if result['battle_traj']:
        first_step = result['battle_traj'][0]
        print(f"First battle step teacher_aid: {first_step['teacher_aid']}")
        print(f"First battle step teacher_dist non-zero count: {np.count_nonzero(first_step['teacher_dist'])}")
    print("PUCT Co-Evolution verification PASSED!")
    assert "floor" in result
    assert result["floor"] >= 1


if __name__ == "__main__":
    guard()
    test_puct_coevolution()
