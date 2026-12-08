"""Unit tests for physical defense reward and evaluation isolation."""
import os
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import sts_rust_engine as E
from models.macro_scorer import MacroScorer
from models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import (
    play_coevolve_game,
    INPUT_DIM,
    BATTLE_ACTION_DIM,
)


def test_physical_defense_reward():
    """Verify that defending against incoming threat yields physical reward without artificial bias,
    and unblocked damage taken is penalized symmetrically without phantom threat prevention on action 75 (End Turn)."""
    env = E.RustFullRunEnv(seed=42, shaping_coef=0.02)
    while env.phase_str() != "BATTLE":
        acts = env.valid_actions()
        if not acts:
            break
        env.step_macro(acts[0])

    assert env.phase_str() == "BATTLE"

    # Turn 0: End turn (action 75)
    hp_start = env.get_current_hp()
    assert hp_start == 80
    obs0, r0, d0, w0 = env.step_battle(75)
    hp_after_turn0 = env.get_current_hp()
    assert hp_after_turn0 == 80
    assert r0 == 0.0, "Turn 0 without incoming attack must have 0 reward"

    # Turn 1: Cultist attacks for 9 damage. End turn without blocking (action 75).
    obs1, r1, d1, w1 = env.step_battle(75)
    hp_after_turn1 = env.get_current_hp()
    # Verified: Cultist hits for 9 damage
    assert hp_after_turn1 == 71, f"Expected 71 HP, got {hp_after_turn1}"
    # Verified: reward on action 75 must be EXACTLY -2.0 * 9 * 0.02 = -0.36
    # No phantom threat_prevented credit across turns!
    assert np.isclose(r1, -2.0 * 9 * 0.02, atol=1e-5), f"Expected -0.36 reward on unblocked hit, got {r1}"


def test_champion_macro_isolation():
    """Verify that champion annealing runs do not pollute MacroScorer trajectories."""
    macro_net = MacroScorer(input_dim=INPUT_DIM).to("cpu")
    macro_net.eval()
    battle_net = EntityTransformer(obs_dim=460, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).to("cpu")
    battle_net.eval()

    champ_deck = ["Strike_R", "Strike_R", "Defend_R", "Defend_R", "Bash+", "Demon Form", "Reaper", "Inflame+"]

    # 1. Champion training run: should collect battle_traj, but macro_traj MUST be empty!
    res_champ = play_coevolve_game(
        seed=123, macro_net=macro_net, battle_net=battle_net,
        train=True, mcts_sims=10, initial_deck=champ_deck
    )
    assert res_champ["is_champion"] is True
    assert len(res_champ["macro_traj"]) == 0, "Champion runs must NOT generate macro training trajectories!"
    assert len(res_champ["battle_traj"]) > 0, "Champion runs MUST generate combat trajectories!"

    # 2. Standard training run: should collect both battle_traj and macro_traj
    res_std = play_coevolve_game(
        seed=123, macro_net=macro_net, battle_net=battle_net,
        train=True, mcts_sims=10, initial_deck=None
    )
    assert res_std["is_champion"] is False
    assert len(res_std["battle_traj"]) > 0

    # 3. Eval run: must always have is_champion=False
    res_eval = play_coevolve_game(
        seed=123, macro_net=macro_net, battle_net=battle_net,
        train=False, mcts_sims=10, initial_deck=None
    )
    assert res_eval["is_champion"] is False
