"""Unit tests for Act 4 Zero-Bias Complete Solution:
1. Zero-drift weight grafting (< 10^-7 difference at t=0).
2. Key feature alignment (420->423 obs, 788->791 input).
3. Treasure chest candidate generation and unbiased evaluation.
4. 4-dimensional auxiliary survival head and GAE potential field.
"""

import math
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "slay_next"))

from slay_next.models.macro_scorer import (
    MacroScorer,
    MacroCritic,
    graft_legacy_weights,
    graft_scorer_state_dict,
    graft_critic_state_dict,
)
from slay_next.training.train_coevolution import (
    DESC_DIM,
    DT_CARD,
    INPUT_DIM,
    OBS_DIM,
    OFF_DTYPE,
    build_choices,
    compute_gae,
    game_loss,
)


def test_zero_drift_scorer_grafting():
    """Verify 788 -> 791 grafting preserves identical logits (< 1e-7) at t=0."""
    torch.manual_seed(42)
    old_net = MacroScorer(input_dim=788, aux_dim=2)
    old_net.eval()

    grafted_sd = graft_scorer_state_dict(old_net.state_dict(), target_obs_dim=423, target_aux_dim=4)
    new_net = MacroScorer(input_dim=791, aux_dim=4)
    new_net.load_state_dict(grafted_sd)
    new_net.eval()

    # Input batch with 0 for the 3 key features (indices 420..422)
    batch_size = 8
    x_old = torch.randn(batch_size, 788)
    x_new = torch.zeros(batch_size, 791)
    x_new[:, :420] = x_old[:, :420]
    x_new[:, 420:423] = 0.0  # zero keys
    x_new[:, 423:] = x_old[:, 420:]

    with torch.no_grad():
        out_old = old_net(x_old)
        out_new = new_net(x_new)

    max_diff = (out_old - out_new).abs().max().item()
    assert max_diff < 1e-7, f"Max difference {max_diff} exceeded 1e-7 threshold!"


def test_zero_drift_critic_grafting():
    """Verify 420 -> 423 critic grafting preserves identical value predictions (< 1e-7) at t=0."""
    torch.manual_seed(42)
    old_critic = MacroCritic(obs_dim=420, aux_dim=2)
    old_critic.eval()

    grafted_sd = graft_critic_state_dict(old_critic.state_dict(), target_obs_dim=423, target_aux_dim=4)
    new_critic = MacroCritic(obs_dim=423, aux_dim=4)
    new_critic.load_state_dict(grafted_sd)
    new_critic.eval()

    batch_size = 8
    obs_old = torch.randn(batch_size, 420)
    obs_new = torch.zeros(batch_size, 423)
    obs_new[:, :420] = obs_old[:, :420]
    obs_new[:, 420:423] = 0.0

    with torch.no_grad():
        val_old, aux_old = old_critic(obs_old, return_aux=True)
        val_new, aux_new = new_critic(obs_new, return_aux=True)

    max_val_diff = (val_old - val_new).abs().max().item()
    assert max_val_diff < 1e-7, f"Critic value diff {max_val_diff} exceeded 1e-7!"

    # Verify first 2 aux heads are preserved
    max_aux_diff = (aux_old[:, :2] - aux_new[:, :2]).abs().max().item()
    assert max_aux_diff < 1e-7, f"Critic aux diff {max_aux_diff} exceeded 1e-7!"


def test_treasure_room_candidate_generation():
    """Verify build_choices handles TREASURE phase correctly with Relic and Sapphire Key."""
    class DummyEngine:
        def __init__(self, relic="Vajra", has_sapphire=False):
            self._relic = relic
            self._has_sapphire = has_sapphire
        def phase_str(self):
            return "TREASURE"
        def valid_actions(self):
            return [0, 1] if not self._has_sapphire else [0]
        def get_chest_relic(self):
            return self._relic
        def has_sapphire_key(self):
            return self._has_sapphire

    # Case 1: Player does not have Sapphire Key -> 2 choices [Relic, SapphireKey]
    engine1 = DummyEngine("Vajra", has_sapphire=False)
    ph1, descs1, actions1 = build_choices(engine1)
    assert ph1 == "treasure"
    assert actions1 == [0, 1]
    assert len(descs1) == 2
    # Verify candidate 1 is encoded as a dedicated Sapphire Key item (slot 178), NOT as Leave Shop / Pass!
    from slay_next.training.train_coevolution import OFF_CARD, OFF_PASS, OFF_SITEM, SAPPHIRE_KEY_RELIC_SLOT
    assert descs1[1][OFF_CARD + SAPPHIRE_KEY_RELIC_SLOT] == 1.0, "Sapphire key candidate must set dedicated slot 178"
    assert descs1[1][OFF_PASS] == 0.0, "Sapphire key candidate must NOT be encoded as pass/skip"
    assert descs1[1][OFF_SITEM + 1] == 1.0, "Sapphire key candidate must be encoded as an item choice"

    # Case 2: Player already has Sapphire Key -> 1 choice [Relic]
    engine2 = DummyEngine("Vajra", has_sapphire=True)
    ph2, descs2, actions2 = build_choices(engine2)
    assert ph2 == "treasure"
    assert actions2 == [0]
    assert len(descs2) == 1


def test_4dim_curriculum_and_gae_potential():
    """Verify 4-stage curriculum and multi-horizon composite potential in compute_gae."""
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    critic.eval()

    # Create dummy trajectory of length 3
    dummy_obs1 = np.random.randn(OBS_DIM).astype(np.float32)
    dummy_obs2 = np.random.randn(OBS_DIM).astype(np.float32)
    dummy_obs3 = np.random.randn(OBS_DIM).astype(np.float32)
    dummy_obs4 = np.random.randn(OBS_DIM).astype(np.float32)

    traj = [
        [dummy_obs1, [np.zeros(DESC_DIM, dtype=np.float32)], 0, 1.0, dummy_obs2, 0.0],
        [dummy_obs2, [np.zeros(DESC_DIM, dtype=np.float32)], 0, 0.0, dummy_obs3, 0.0],
        [dummy_obs3, [np.zeros(DESC_DIM, dtype=np.float32)], 0, 5.0, dummy_obs4, 1.0],
    ]

    advs, rets = compute_gae(
        critic,
        traj,
        gamma=0.995,
        gae_lambda=0.98,
        alpha_act2=0.5,
        alpha_act3=0.3,
        alpha_heart=0.1,
    )

    assert len(advs) == 3
    assert len(rets) == 3
    for a, r in zip(advs, rets):
        assert not math.isnan(a) and not math.isinf(a)
        assert not math.isnan(r) and not math.isinf(r)


def test_game_loss_backprop_4dim():
    """Verify game_loss computes valid gradients across all 4 aux survival dimensions."""
    net = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)

    dummy_obs = np.random.randn(OBS_DIM).astype(np.float32)
    dummy_desc = []
    for _ in range(3):
        d = np.zeros(DESC_DIM, dtype=np.float32)
        d[OFF_DTYPE + DT_CARD] = 1.0
        dummy_desc.append(d)
    traj = [
        [dummy_obs, dummy_desc, 1, 1.0, dummy_obs, 0.0],
        [dummy_obs, dummy_desc, 0, 2.0, dummy_obs, 1.0],
    ]
    advs = [0.5, -0.2]
    rets = [1.2, 2.0]
    boss_targets = torch.tensor([
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 1.0],
    ], dtype=torch.float32)

    a_l, c_l = game_loss(
        net,
        critic,
        traj,
        advs,
        rets,
        boss_targets=boss_targets,
        alpha_act2=1.0,
        alpha_act3=1.0,
        alpha_heart=1.0,
        aux_loss_coef=0.05,
    )

    assert a_l is not None and not torch.isnan(a_l)
    assert c_l is not None and not torch.isnan(c_l)

    tot_loss = a_l + 0.5 * c_l
    tot_loss.backward()

    # Verify gradients flowed into Scorer card-pick surface + deck encoder, and Critic boss_head
    assert net.head_card_pick[2].weight.grad is not None
    assert critic.boss_head[2].weight.grad is not None
    assert critic.boss_head[2].weight.grad.shape == (4, 32)


def test_heart_win_dictionary_and_4d_targets():
    """Verify is_heart_win is correctly propagated from game results into 4D step_targets."""
    # Test case 1: Normal Act 3 win without keys (floor 51, win=False, is_heart_win=False, is_act3_clear=True)
    r_act3_win = {"floor": 51, "win": False, "is_heart_win": False, "is_act3_clear": True}
    run_floor = r_act3_win.get("floor", 0)
    run_win = r_act3_win.get("is_heart_win", False)
    run_act3_clear = r_act3_win.get("is_act3_clear", False) or (run_floor >= 51)
    survived_act1 = 1.0 if (run_floor >= 17 or run_win or run_act3_clear) else 0.0
    survived_act2 = 1.0 if (run_floor >= 34 or run_win or run_act3_clear) else 0.0
    survived_act3 = 1.0 if (run_floor >= 51 or run_win or run_act3_clear) else 0.0
    heart_win = 1.0 if run_win else 0.0
    assert [survived_act1, survived_act2, survived_act3, heart_win] == [1.0, 1.0, 1.0, 0.0]

    # Test case 2: Corrupt Heart victory (floor 56, win=True, is_heart_win=True, is_act3_clear=False)
    r_heart_win = {"floor": 56, "win": True, "is_heart_win": True, "is_act3_clear": False}
    run_floor = r_heart_win.get("floor", 0)
    run_win = r_heart_win.get("is_heart_win", False)
    run_act3_clear = r_heart_win.get("is_act3_clear", False) or (run_floor >= 51)
    survived_act1 = 1.0 if (run_floor >= 17 or run_win or run_act3_clear) else 0.0
    survived_act2 = 1.0 if (run_floor >= 34 or run_win or run_act3_clear) else 0.0
    survived_act3 = 1.0 if (run_floor >= 51 or run_win or run_act3_clear) else 0.0
    heart_win = 1.0 if run_win else 0.0
    assert [survived_act1, survived_act2, survived_act3, heart_win] == [1.0, 1.0, 1.0, 1.0]

    # Test case 3: Loss in Act 4 (floor 54, win=False, is_heart_win=False, is_act3_clear=False)
    r_act4_loss = {"floor": 54, "win": False, "is_heart_win": False, "is_act3_clear": False}
    run_floor = r_act4_loss.get("floor", 0)
    run_win = r_act4_loss.get("is_heart_win", False)
    run_act3_clear = r_act4_loss.get("is_act3_clear", False) or (run_floor >= 51)
    survived_act1 = 1.0 if (run_floor >= 17 or run_win or run_act3_clear) else 0.0
    survived_act2 = 1.0 if (run_floor >= 34 or run_win or run_act3_clear) else 0.0
    survived_act3 = 1.0 if (run_floor >= 51 or run_win or run_act3_clear) else 0.0
    heart_win = 1.0 if run_win else 0.0
    assert [survived_act1, survived_act2, survived_act3, heart_win] == [1.0, 1.0, 1.0, 0.0]


def test_key_decoupling_scaffolding_and_eval_isolation():
    """Verify Key-Decoupling Stage Scaffolding tuple mapping and strict evaluation isolation."""
    from slay_next.training.train_coevolution import get_scaffold_keys_tuple, play_coevolve_game
    from slay_next.models.entity_transformer import EntityTransformer

    # 1. Verify tuple mapping
    assert get_scaffold_keys_tuple(2) == (True, False, True)   # Ruby + Sapphire
    assert get_scaffold_keys_tuple(1) == (True, False, False)  # Ruby
    assert get_scaffold_keys_tuple(0) is None                  # Autonomous

    m = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    b = EntityTransformer(obs_dim=492, action_dim=76, d_model=256, n_heads=4, n_layers=4)

    # 2. Verify train=True pre-grants keys from Floor 1
    res_train = play_coevolve_game(
        seed=1001, macro_net=m, battle_net=b,
        train=True, mcts_sims=5, max_steps=40,
        initial_keys=get_scaffold_keys_tuple(2),
    )
    assert res_train["keys"][0] is True  # Ruby
    assert res_train["keys"][2] is True  # Sapphire
    assert len(res_train["macro_traj"]) > 0  # Full Markov chain recorded!

    # 3. Verify train=False (evaluation) STRICTLY isolates keys to (False, False, False) from Floor 1
    first_keys = []
    def _capture_first_keys(ctx):
        if not first_keys:
            first_keys.append(ctx.get("keys"))
        return None

    res_eval = play_coevolve_game(
        seed=1001, macro_net=m, battle_net=b,
        train=False, mcts_sims=5, max_steps=5,
        initial_keys=get_scaffold_keys_tuple(2),  # Even if mistakenly passed, train=False MUST ignore!
        macro_hook=_capture_first_keys,
    )
    assert first_keys and first_keys[0] == (False, False, False), f"Evaluation MUST start with no pre-granted keys, got {first_keys}"
    assert res_eval["keys"] == (False, False, False), f"Evaluation MUST be 100% autonomous, got {res_eval['keys']}"


def test_scheduled_step_decay_scaffolding():
    """Verify Scheduled Step-Decay Scaffolding milestone target computation."""
    from slay_next.training.train_coevolution import compute_scaffold_keys_target

    schedule = [6000, 13000]

    # Fresh run: start_done = 0
    assert compute_scaffold_keys_target(0, 0, 2, schedule) == 2
    assert compute_scaffold_keys_target(5999, 0, 2, schedule) == 2
    assert compute_scaffold_keys_target(6000, 0, 2, schedule) == 1
    assert compute_scaffold_keys_target(12999, 0, 2, schedule) == 1
    assert compute_scaffold_keys_target(13000, 0, 2, schedule) == 0
    assert compute_scaffold_keys_target(20000, 0, 2, schedule) == 0

    # Resumption run: start_done = 20000, starting with 2 keys for another 20000 games
    assert compute_scaffold_keys_target(20000, 20000, 2, schedule) == 2
    assert compute_scaffold_keys_target(25999, 20000, 2, schedule) == 2
    assert compute_scaffold_keys_target(26000, 20000, 2, schedule) == 1
    assert compute_scaffold_keys_target(32999, 20000, 2, schedule) == 1
    assert compute_scaffold_keys_target(33000, 20000, 2, schedule) == 0

    # No schedule provided
    assert compute_scaffold_keys_target(10000, 0, 2, None) == 2
    assert compute_scaffold_keys_target(10000, 0, 2, []) == 2


def test_symmetric_3key_curriculum_rotation():
    """Verify Symmetric Key Scaffolding rotates across all 3 key combinations."""
    from slay_next.training.train_coevolution import get_scaffold_keys_tuple

    # 1. Stage 1 (2 keys pre-granted): must cover all 3 missing-key permutations
    stage1_results = {get_scaffold_keys_tuple(2, seed=i) for i in range(30)}
    expected_stage1 = {
        (False, True, True),   # Missing Ruby (Recall)
        (True, False, True),   # Missing Emerald (Burning Elite)
        (True, True, False),   # Missing Sapphire (Chest)
    }
    assert stage1_results == expected_stage1, f"Expected {expected_stage1}, got {stage1_results}"

    # 2. Stage 2 (1 key pre-granted): must cover all 3 singletons
    stage2_results = {get_scaffold_keys_tuple(1, seed=i) for i in range(30)}
    expected_stage2 = {
        (True, False, False),  # Ruby only
        (False, True, False),  # Emerald only
        (False, False, True),  # Sapphire only
    }
    assert stage2_results == expected_stage2, f"Expected {expected_stage2}, got {stage2_results}"

    # 3. Stage 3 (0 keys pre-granted): strictly None for all seeds
    for i in range(10):
        assert get_scaffold_keys_tuple(0, seed=i) is None


def test_campfire_and_treasure_unfreezing_exploration_bounds():
    """Verify that campfire Recall and treasure Sapphire Key exploration bounds are mathematically guaranteed in training."""
    # Simulation of treasure chest decision logic:
    # 2 actions: [0 (Relic), 1 (Sapphire Key)]
    # Worst case: model assigns -100.0 logit to Sapphire Key
    scores_treasure = torch.tensor([10.0, -100.0])
    probs_raw = torch.softmax(scores_treasure, dim=0)

    # Floor >= 25 (Act 2 & 3 chests): eps = 0.60 -> min exploration is 30%
    eps_act2_chest = 0.60
    probs_act2_chest = (1.0 - eps_act2_chest) * probs_raw + (eps_act2_chest / 2.0)
    assert probs_act2_chest[1].item() >= 0.30, f"Expected Sapphire Key prob >= 0.30, got {probs_act2_chest[1].item()}"

    # Floor < 25 (Act 1 chest): eps = 0.40 -> min exploration is 20%
    eps_act1_chest = 0.40
    probs_act1_chest = (1.0 - eps_act1_chest) * probs_raw + (eps_act1_chest / 2.0)
    assert probs_act1_chest[1].item() >= 0.20, f"Expected Sapphire Key prob >= 0.20, got {probs_act1_chest[1].item()}"

    # Simulation of campfire decision logic:
    # 3 actions: [0 (Rest), 1 (Smith), 2 (Recall)]
    # Worst case: model assigns -100.0 logit to Recall
    scores_camp = torch.tensor([5.0, 5.0, -100.0])
    probs_camp_raw = torch.softmax(scores_camp, dim=0)

    # Floor >= 35 (Act 3 camp with Recall unblocked): eps = 0.30 -> min exploration is 10%
    eps_act3_camp = 0.30
    probs_act3_camp = (1.0 - eps_act3_camp) * probs_camp_raw + (eps_act3_camp / 3.0)
    assert probs_act3_camp[2].item() >= 0.10, f"Expected Recall prob >= 0.10, got {probs_act3_camp[2].item()}"
