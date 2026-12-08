"""Unit tests for SlayNext Co-evolution Upgrades:
1. Option B: Differentiated Cyclic Cosine Temperature
2. Act-Differentiated Teacher Scaffolding
3. Decaying SGDR with Linear Warmup Guards
4. Double-Gate Champion Verification (30-seed screening -> 100-seed sealed verification)
"""
import math
import os
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from slay_next.training.train_coevolution import (
    compute_cyclic_temperature,
    get_effective_macro_temperature,
    get_act_differentiated_teacher_prob,
    DecayingCosineWarmRestartLR,
)


# ---------------------------------------------------------------------------
# 1. Option B: Differentiated Cyclic Temperature Tests
# ---------------------------------------------------------------------------
def test_cyclic_temperature_oscillation():
    period = 5000
    temp_min = 0.65
    temp_max = 1.05

    # Peak at start of cycle
    t_start = compute_cyclic_temperature(0, period=period, temp_min=temp_min, temp_max=temp_max)
    assert np.isclose(t_start, temp_max, atol=1e-5), f"Expected {temp_max}, got {t_start}"

    # Trough at half-period
    t_mid = compute_cyclic_temperature(2500, period=period, temp_min=temp_min, temp_max=temp_max)
    assert np.isclose(t_mid, temp_min, atol=1e-5), f"Expected {temp_min}, got {t_mid}"

    # Peak at full period
    t_period = compute_cyclic_temperature(5000, period=period, temp_min=temp_min, temp_max=temp_max)
    assert np.isclose(t_period, temp_max, atol=1e-5), f"Expected {temp_max}, got {t_period}"

    # Smoothness across the whole period
    for g in range(0, period, 250):
        t = compute_cyclic_temperature(g, period=period, temp_min=temp_min, temp_max=temp_max)
        assert temp_min - 1e-6 <= t <= temp_max + 1e-6, f"Temp {t} out of range at game {g}"

    # Edge case: max <= min
    assert compute_cyclic_temperature(100, period=period, temp_min=0.8, temp_max=0.5) == 0.8


def test_effective_macro_temperature_differentiation():
    # Base temp oscillating in [0.65, 1.05]
    t_peak = 1.05
    t_trough = 0.65

    # Card Draft / Reward: full cyclic temperature
    assert get_effective_macro_temperature(t_peak, phase="CARD_REWARD", kind="card") == t_peak
    assert get_effective_macro_temperature(t_trough, phase="CARD_REWARD", kind="card") == t_trough

    # Campfire: 0.75x damped and clamped to [0.45, 0.70]
    t_camp_peak = get_effective_macro_temperature(t_peak, phase="CAMPFIRE", kind="rest")
    # 1.05 * 0.75 = 0.7875 -> clamped to 0.70
    assert np.isclose(t_camp_peak, 0.70, atol=1e-5), f"Expected 0.70, got {t_camp_peak}"

    t_camp_trough = get_effective_macro_temperature(t_trough, phase="CAMPFIRE", kind="rest")
    # 0.65 * 0.75 = 0.4875
    assert np.isclose(t_camp_trough, 0.4875, atol=1e-5), f"Expected 0.4875, got {t_camp_trough}"

    # Events: same damped temperature
    t_event = get_effective_macro_temperature(t_peak, phase="EVENT", kind="event")
    assert np.isclose(t_event, 0.70, atol=1e-5)

    # Clamping floor protection for extreme low temperatures
    assert get_effective_macro_temperature(0.2, phase="CAMPFIRE") == 0.45


# ---------------------------------------------------------------------------
# 2. Act-Differentiated Teacher Scaffolding Tests
# ---------------------------------------------------------------------------
def test_act_differentiated_teacher_prob():
    # Early training: base is high (e.g. 0.80)
    assert get_act_differentiated_teacher_prob(0.80, floor=10) == 0.80
    assert get_act_differentiated_teacher_prob(0.80, floor=33) == 0.80
    assert get_act_differentiated_teacher_prob(0.80, floor=34) == 0.80
    assert get_act_differentiated_teacher_prob(0.80, floor=50) == 0.80

    # Late training: base anneals down to 0.20
    # Act 1 & 2 (floor <= 33) must stay at 0.20 (no crutch)
    assert get_act_differentiated_teacher_prob(0.20, floor=1) == 0.20
    assert get_act_differentiated_teacher_prob(0.20, floor=16) == 0.20
    assert get_act_differentiated_teacher_prob(0.20, floor=33) == 0.20

    # Act 3 and beyond (floor >= 34) must dynamically boost to 0.45
    assert get_act_differentiated_teacher_prob(0.20, floor=34) == 0.45
    assert get_act_differentiated_teacher_prob(0.20, floor=45) == 0.45
    assert get_act_differentiated_teacher_prob(0.20, floor=52) == 0.45

    # Boundary test at transition: floor 33 vs floor 34
    assert get_act_differentiated_teacher_prob(0.15, floor=33) == 0.15
    assert get_act_differentiated_teacher_prob(0.15, floor=34) == 0.45


# ---------------------------------------------------------------------------
# 3. Decaying SGDR with Linear Warmup Guard Tests
# ---------------------------------------------------------------------------
def test_decaying_sgdr_scheduler():
    model = torch.nn.Linear(10, 2)
    base_lr = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=base_lr)

    T_cycle = 1000
    warmup_steps = 100
    decay_factor = 0.65
    eta_min_ratio = 0.1
    eta_min = base_lr * eta_min_ratio

    scheduler = DecayingCosineWarmRestartLR(
        optimizer,
        T_cycle=T_cycle,
        warmup_steps=warmup_steps,
        decay_factor=decay_factor,
        eta_min_ratio=eta_min_ratio,
        cycle_decay_schedule=[1.0, 0.65, 0.45],
    )

    # Step 0: at eta_min
    lr_0 = scheduler.get_lr()[0]
    assert np.isclose(lr_0, eta_min, atol=1e-6), f"Step 0 should be {eta_min}, got {lr_0}"

    # Step 50: middle of warmup
    scheduler.last_epoch = 50
    lr_warmup = scheduler.get_lr()[0]
    expected_mid_warmup = eta_min + 0.5 * (base_lr - eta_min)
    assert np.isclose(lr_warmup, expected_mid_warmup, atol=1e-6)

    # Step 100: end of warmup -> Cycle 0 peak (1.0 * base_lr)
    scheduler.last_epoch = 100
    lr_peak0 = scheduler.get_lr()[0]
    assert np.isclose(lr_peak0, base_lr, atol=1e-6), f"Cycle 0 peak should be {base_lr}, got {lr_peak0}"

    # Step 999: end of cycle 0 -> approaches eta_min
    scheduler.last_epoch = 999
    lr_end0 = scheduler.get_lr()[0]
    assert lr_end0 < base_lr * 0.15

    # Step 1000: restart of Cycle 1 -> begins at eta_min smoothly (NO step spike)
    scheduler.last_epoch = 1000
    lr_start1 = scheduler.get_lr()[0]
    assert np.isclose(lr_start1, eta_min, atol=1e-6), f"Cycle 1 start should be {eta_min}, got {lr_start1}"

    # Step 1100: end of warmup for Cycle 1 -> Cycle 1 peak (0.65 * base_lr)
    scheduler.last_epoch = 1100
    lr_peak1 = scheduler.get_lr()[0]
    expected_peak1 = base_lr * 0.65
    assert np.isclose(lr_peak1, expected_peak1, atol=1e-6), f"Cycle 1 peak should be {expected_peak1}, got {lr_peak1}"

    # Step 2100: end of warmup for Cycle 2 -> Cycle 2 peak (0.45 * base_lr)
    scheduler.last_epoch = 2100
    lr_peak2 = scheduler.get_lr()[0]
    expected_peak2 = base_lr * 0.45
    assert np.isclose(lr_peak2, expected_peak2, atol=1e-6), f"Cycle 2 peak should be {expected_peak2}, got {lr_peak2}"

    # Beyond schedule: exponential decay by decay_factor
    scheduler.last_epoch = 3100
    lr_peak3 = scheduler.get_lr()[0]
    expected_peak3 = max(eta_min, base_lr * 0.45 * decay_factor)
    assert np.isclose(lr_peak3, expected_peak3, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Double-Gate Champion Verification Simulation Test
# ---------------------------------------------------------------------------
def test_double_gate_champion_logic():
    # Simulate the double-gate champion decision protocol
    best_score = 34.0
    best_sealed_floor = 33.5
    best_sealed_win_rate = 0.12

    def evaluate_candidate(caliber_avg: float, sealed_avg: float, sealed_win: float):
        # Gate 1: 30-seed Caliber Screening
        improved_g1 = caliber_avg > best_score
        if not improved_g1:
            return "GATE_1_REJECTED", best_score, best_sealed_floor

        # Gate 2: 100-seed Sealed Verification
        is_gate2_passed = (
            (best_sealed_floor <= 0.0) or
            (sealed_avg > best_sealed_floor) or
            (sealed_avg >= best_sealed_floor and sealed_win > best_sealed_win_rate)
        )

        if is_gate2_passed:
            return "CHAMPION_CONFIRMED", caliber_avg, sealed_avg
        else:
            return "WINNERS_CURSE_REJECTED", best_score, best_sealed_floor

    # Case 1: Routine eval that doesn't beat 30-seed caliber (Gate 1 fails, Gate 2 skipped)
    status, cur_score, cur_sealed = evaluate_candidate(caliber_avg=33.2, sealed_avg=35.0, sealed_win=0.15)
    assert status == "GATE_1_REJECTED"
    assert cur_score == 34.0

    # Case 2: Winner's Curse candidate (30-seed is a fluke 36.5, but 100-seed sealed is 32.8 <= 33.5)
    # Must be intercepted by Gate 2!
    status, cur_score, cur_sealed = evaluate_candidate(caliber_avg=36.5, sealed_avg=32.8, sealed_win=0.10)
    assert status == "WINNERS_CURSE_REJECTED"
    assert cur_score == 34.0  # best_score must NOT be polluted by fluke!
    assert cur_sealed == 33.5

    # Case 3: Genuine Champion (30-seed beats 34.0 AND 100-seed sealed beats 33.5)
    status, new_score, new_sealed = evaluate_candidate(caliber_avg=35.2, sealed_avg=35.8, sealed_win=0.16)
    assert status == "CHAMPION_CONFIRMED"
    assert new_score == 35.2
    assert new_sealed == 35.8


def test_play_coevolve_game_integration():
    from models.macro_scorer import MacroScorer
    from models.entity_transformer import EntityTransformer
    from slay_next.training.train_coevolution import play_coevolve_game, INPUT_DIM, BATTLE_ACTION_DIM

    macro_net = MacroScorer(input_dim=INPUT_DIM).to("cpu")
    macro_net.eval()
    battle_net = EntityTransformer(obs_dim=460, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).to("cpu")
    battle_net.eval()

    # Training game with differentiated cyclic temp and act-differentiated teacher scaffolding
    res_train = play_coevolve_game(
        seed=101,
        macro_net=macro_net,
        battle_net=battle_net,
        train=True,
        mcts_sims=15,
        temp=1.05,
        teacher_prob=0.20,
        teacher_prob_act3=0.45,
    )
    assert res_train["floor"] >= 1
    assert "win" in res_train
    assert "macro_traj" in res_train
    assert "battle_traj" in res_train

    # Eval game
    res_eval = play_coevolve_game(
        seed=101,
        macro_net=macro_net,
        battle_net=battle_net,
        train=False,
        mcts_sims=15,
        eval_mode="pure",
    )
    assert res_eval["floor"] >= 1


def test_decaying_sgdr_actual_stepping_and_cycles():
    """Verify that calling scheduler.step() iteratively exhibits:
    1. Warmup from eta_min to peak without step spikes.
    2. Cosine annealing to eta_min.
    3. Smooth cycle restart at eta_min.
    4. Decaying peaks (1.0x -> 0.65x -> 0.45x).
    """
    model = torch.nn.Linear(5, 5)
    base_lr = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=base_lr)
    T_cycle = 200
    warmup_steps = 20
    eta_min_ratio = 0.1
    eta_min = base_lr * eta_min_ratio

    scheduler = DecayingCosineWarmRestartLR(
        optimizer,
        T_cycle=T_cycle,
        warmup_steps=warmup_steps,
        decay_factor=0.65,
        eta_min_ratio=eta_min_ratio,
        cycle_decay_schedule=[1.0, 0.65, 0.45],
    )

    observed_lrs = []
    for _ in range(550):
        observed_lrs.append(optimizer.param_groups[0]["lr"])
        scheduler.step()

    # Step 0: at eta_min
    assert np.isclose(observed_lrs[0], eta_min, atol=1e-7)
    # Step 20: Cycle 0 peak
    assert np.isclose(observed_lrs[20], base_lr, atol=1e-7)
    # Step 199: End of cycle 0 (near eta_min)
    assert observed_lrs[199] < base_lr * 0.12
    # Step 200: Smooth restart of Cycle 1 at eta_min (NO step spike!)
    assert np.isclose(observed_lrs[200], eta_min, atol=1e-7)
    # Step 220: Cycle 1 peak (0.65 * base_lr)
    assert np.isclose(observed_lrs[220], base_lr * 0.65, atol=1e-7)
    # Step 400: Smooth restart of Cycle 2 at eta_min
    assert np.isclose(observed_lrs[400], eta_min, atol=1e-7)
    # Step 420: Cycle 2 peak (0.45 * base_lr)
    assert np.isclose(observed_lrs[420], base_lr * 0.45, atol=1e-7)


def test_decaying_sgdr_resume_and_state_dict_sync():
    """Verify that DecayingCosineWarmRestartLR supports:
    1. Initializing with last_epoch >= 0 on resume without PyTorch initial_lr KeyError.
    2. Restoring from state_dict immediately synchronizes optimizer param_groups lr.
    """
    model = torch.nn.Linear(5, 5)
    base_lr = 1e-3
    opt1 = torch.optim.Adam(model.parameters(), lr=base_lr)

    # 1. Direct creation with last_epoch >= 0 (must not raise KeyError)
    start_step = 250
    sched1 = DecayingCosineWarmRestartLR(
        opt1,
        T_cycle=200,
        warmup_steps=20,
        decay_factor=0.65,
        last_epoch=start_step - 1,
    )
    assert sched1.last_epoch == start_step
    assert opt1.param_groups[0]["lr"] > 0.0

    # 2. State dict round-trip and immediate optimizer lr synchronization
    opt2 = torch.optim.Adam(model.parameters(), lr=base_lr)
    sched2 = DecayingCosineWarmRestartLR(opt2, T_cycle=200, warmup_steps=20)
    for _ in range(85):
        sched2.step()
    target_lr = opt2.param_groups[0]["lr"]
    sd = sched2.state_dict()

    opt3 = torch.optim.Adam(model.parameters(), lr=base_lr)
    sched3 = DecayingCosineWarmRestartLR(opt3, T_cycle=200, warmup_steps=20)
    sched3.load_state_dict(sd)

    assert abs(opt3.param_groups[0]["lr"] - target_lr) < 1e-9
    assert sched3.last_epoch == sched2.last_epoch


def test_combat_trajectory_win_propagation():
    """Verify that when combat ends with is_win=True, trajectory items record item['win'] = True
    and extract_flat_batch correctly outputs target_win = 1.0 rather than 0.0.
    """
    from models.macro_scorer import MacroScorer
    from models.entity_transformer import EntityTransformer
    from slay_next.training.train_coevolution import play_coevolve_game, extract_flat_batch, INPUT_DIM, BATTLE_ACTION_DIM

    macro_net = MacroScorer(input_dim=INPUT_DIM).to("cpu")
    macro_net.eval()
    battle_net = EntityTransformer(obs_dim=460, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).to("cpu")
    battle_net.eval()

    # Run game until at least one combat completes
    res = play_coevolve_game(
        seed=42,
        macro_net=macro_net,
        battle_net=battle_net,
        train=True,
        mcts_sims=20,
        temp=0.8,
        teacher_prob=1.0,
    )
    b_traj = res.get("battle_traj", [])
    if b_traj:
        # At least one step from a won combat should have win == True
        has_won_step = any(item.get("win", False) for item in b_traj)
        # If the player cleared any combat, has_won_step must be True
        combats = res.get("combat_summary", [])
        any_combat_win = any(c.get("win", False) for c in combats)
        if any_combat_win:
            assert has_won_step, "Won combat steps must have item['win'] == True"

        # Check extract_flat_batch target_win
        flat = extract_flat_batch([res])
        if flat is not None and any_combat_win:
            assert np.any(flat["target_win"] > 0.5), "Flat batch must have target_win > 0 for won fights"

