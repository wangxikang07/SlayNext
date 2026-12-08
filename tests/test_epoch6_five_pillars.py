"""Regression & integration suite covering all 5 SlayNext Epoch-6 architecture pillars."""
from __future__ import annotations

import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import guard  # noqa: E402

guard()

import sts_rust_engine as E  # noqa: E402
from slay_next.models.entity_transformer import EntityTransformer  # noqa: E402
from slay_next.models.macro_scorer import MacroCritic, MacroScorer  # noqa: E402
from slay_next.training.adaptive_curriculum import (  # noqa: E402
    AdaptiveCurriculumController,
    PlateauEscapeDetector,
)
from slay_next.training.battle_ppo import _run_battle_track  # noqa: E402
from slay_next.training.config import EPOCH6_PRESET, FAST_PRESET, apply_preset, build_parser  # noqa: E402
from slay_next.training.frontier_pool import FrontierStateReservoir  # noqa: E402
from slay_next.training.macro_features import (  # noqa: E402
    BATTLE_ACTION_DIM,
    BATTLE_OBS_DIM,
    DESC_DIM,
    DT_CARD,
    DT_REST,
    INPUT_DIM,
    OBS_DIM,
    OFF_CARD,
    OFF_DTYPE,
    macro_reward_terms,
)
from slay_next.training.macro_ppo import (  # noqa: E402
    CheckpointSoupAggregator,
    DecayingCosineWarmRestartLR,
    MacroReplayBuffer,
    gate2_two_stage_decision,
    gate2_unbiased_jury_decision,
    load_merged_confirm_seeds,
    run_macro_ppo_update,
)
from slay_next.training.playout_coevolve import (  # noqa: E402
    PLAYOUT_FEAT_DIM,
    PLAYOUT_W_COUNT,
    PlayoutCoEvolver,
    PlayoutTorchMLP,
    upgrade_legacy_playout_weights,
)
from slay_next.training.rollout_worker import (  # noqa: E402
    _sample_battle_explore_action,
    play_coevolve_game,
)
from slay_next.training.watchdog import DriftWatchdog, extract_batch_health_metrics  # noqa: E402


def test_pillar1_playout_coevolve_validates_and_hot_reloads():
    orig_w = list(E.get_playout_weights())
    assert len(orig_w) == PLAYOUT_W_COUNT == 4225
    try:
        coevolver = PlayoutCoEvolver(initial_weights=orig_w, min_samples=40, update_every=64, seed=7)
        rng = np.random.default_rng(123)
        samples = []
        # Create learnable signal on feature 0 -> pick candidate 0 consistently
        for _ in range(100):
            feats = rng.normal(0.0, 0.25, size=(4, PLAYOUT_FEAT_DIM)).astype(np.float32)
            feats[0, 0] = 3.0
            feats[1:, 0] = -2.0
            tgt = np.array([0.97, 0.01, 0.01, 0.01], dtype=np.float32)
            samples.append({"feats": feats, "target_probs": tgt, "is_late": True, "is_boss": True, "act": 3})
        added = coevolver.add_game_samples(samples)
        assert added == 100
        res = coevolver.maybe_refresh(done_games=128, lr=5e-3, epochs=10, anchor_kl=0.05)
        assert res is not None
        assert res["accepted"] is True
        assert res["val_ce_after"] < res["val_ce_before"]
        assert res["version"] == 1
        live_w = list(E.get_playout_weights())
        assert len(live_w) == PLAYOUT_W_COUNT
        assert np.allclose(live_w, coevolver.active_weights, atol=1e-5)

        # Verify PlayoutTorchMLP matches Rust score differences qualitatively on learned direction
        mlp = PlayoutTorchMLP()
        mlp.load_flat(live_w)
        probe_t = torch.tensor([[3.0] + [0.0] * (PLAYOUT_FEAT_DIM - 1), [-2.0] + [0.0] * (PLAYOUT_FEAT_DIM - 1)], dtype=torch.float32)
        with torch.no_grad():
            s = mlp(probe_t)
        assert float(s[0]) > float(s[1])

        # Contradictory corrupted batch should be rejected without overwriting active_weights
        prev_w = list(coevolver.active_weights)
        bad_coevolver = PlayoutCoEvolver(initial_weights=prev_w, min_samples=32, update_every=1, seed=9)
        noise_samples = []
        for _ in range(60):
            feats = np.zeros((3, PLAYOUT_FEAT_DIM), dtype=np.float32)
            tgt = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3], dtype=np.float32)
            noise_samples.append({"feats": feats, "target_probs": tgt, "is_late": False, "is_boss": False, "act": 1})
        bad_coevolver.add_game_samples(noise_samples)
        bad_res = bad_coevolver.maybe_refresh(done_games=200, lr=1e-3, epochs=2, anchor_kl=0.5)
        assert bad_res is not None
        assert bad_res["accepted"] is False
        assert np.allclose(bad_coevolver.active_weights, prev_w, atol=1e-6)
    finally:
        E.set_playout_weights(orig_w)


def test_pillar1_battle_explore_temp_top_p_filters_tail():
    np.random.seed(0)
    mask = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
    mask[:5] = 1.0
    logits = np.full(BATTLE_ACTION_DIM, -1e9, dtype=np.float32)
    logits[:5] = np.array([4.0, 3.0, -5.0, -5.0, -5.0], dtype=np.float32)
    probs = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
    ex = np.exp(logits[:5] - logits[:5].max())
    probs[:5] = ex / ex.sum()
    picks = set()
    for _ in range(60):
        act, lp = _sample_battle_explore_action(logits, probs, mask, temp=0.6, top_p=0.90)
        assert 0 <= act < 5
        assert np.isfinite(lp) and lp <= 0.0
        picks.add(act)
    assert picks.issubset({0, 1})


def test_pillar2_adaptive_curriculum_closed_loop_and_alpha_floor():
    ctrl = AdaptiveCurriculumController(total_games=30000, teacher_init=1.0, teacher_min=0.10,
                                        teacher_decay_games=20000, teacher_act3_init=0.45)
    # Poor deterministic Act-1 clear boosts Act-1 teacher above min and maintains Act-3 >= 0.45
    ctrl.update_from_eval({"n": 30, "act1_clear_rate": 0.55, "act2_clear_rate": 0.25, "act3_clear_rate": 0.05, "avg_floor": 22.0})
    t1, t3 = ctrl.teacher_probs(15000, open_loop_prob=0.15)
    assert t1 > 0.15
    assert t3 >= 0.45

    # Clean eval viability protects alphas even when noisy training EMAs dip to 0
    a2, a3, ah = ctrl.compute_auto_alphas(ema_act1=0.20, ema_act2=0.10, ema_act3=0.0, ema_act4=0.0,
                                          base_a2=1.0, base_a3=1.0, base_ah=1.0)
    assert a2 >= 0.25 and a3 >= 0.25

    # Low-HP rest drop triggers campfire guard multiplier; overdrafting reduces entropy mult
    ctrl.observe_batch_signals(card_pick_rate=0.90, camp_rest15=0.40, camp_rest35=0.50)
    eps, ent, cf_mult = ctrl.effective_explore_and_entropy(5000)
    assert cf_mult > 1.5
    assert ent < 0.03
    assert 0.03 <= eps <= 0.12


def test_pillar3_macro_arch_zero_disruption_replay_kl_and_act_milestones():
    # Epoch-6 32-dim 1-query checkpoint without surface_res (and stale nonzero net.4) -> exact t=0 parity in 64-dim 4-query MacroScorer
    m32 = MacroScorer(input_dim=860, aux_dim=4, embed_dim=32, deck_queries=1)
    for sr in m32.surface_res.values():
        with torch.no_grad():
            sr.weight.zero_()
            sr.bias.zero_()
    with tempfile.TemporaryDirectory():
        sd32 = {k: v.clone() for k, v in m32.state_dict().items() if not k.startswith("surface_res.")}
        sd32["net.4.weight"] = torch.randn_like(m32.net[4].weight)
        sd32["net.4.bias"] = torch.randn_like(m32.net[4].bias)
        m64 = MacroScorer(input_dim=860, aux_dim=4)
        m64.load_state_dict(sd32)
        m32.eval(); m64.eval()
        x = torch.randn(12, INPUT_DIM)
        x[:4, OBS_DIM + DT_CARD] = 1.0
        x[:4, OBS_DIM + OFF_CARD] = 1.0
        x[4:8, OBS_DIM + DT_REST] = 1.0
        x[8:, OBS_DIM] = 1.0
        with torch.no_grad():
            assert float((m64(x) - m32(x)).abs().max()) < 1e-4
            assert float(m64.surface_res["card_pick"].weight.abs().max()) == 0.0

    # Surface_res gradients are isolated between card pick and campfire
    m_grad = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    x_card = torch.randn(4, INPUT_DIM)
    x_card[:, OBS_DIM:] = 0.0
    x_card[:, OBS_DIM + DT_CARD] = 1.0
    x_card[:, OBS_DIM + OFF_CARD + 1] = 1.0
    m_grad(x_card).sum().backward()
    assert m_grad.surface_res["card_pick"].weight.grad is not None
    assert m_grad.surface_res["campfire_macro"].weight.grad is None or float(
        m_grad.surface_res["campfire_macro"].weight.grad.abs().sum()
    ) == 0.0

    # Age-decayed & Act-3 stratified MacroReplayBuffer keeps legacy defaults untouched and decays old entries
    rb = MacroReplayBuffer(max_steps=500, act4_boost=8.0, heart_boost=25.0, seed=11, act3_boost=3.0, age_halflife=1000.0)
    d = np.zeros((2, DESC_DIM), dtype=np.float32)
    d[:, OFF_DTYPE + DT_CARD] = 1.0
    obs0 = np.zeros(OBS_DIM, dtype=np.float32)
    t_old = [(obs0, d, 0, 0.1, obs0, 0.0, False, 10, -0.7)]
    t_act3 = [(obs0, d, 1, 0.2, obs0, 0.0, False, 35, -0.7)]
    rb.add(t_old, reached_act3=False, birth_game=0)
    rb.add(t_act3, reached_act3=True, birth_game=2000)
    assert rb.priorities == pytest.approx([1.0, 4.0])
    sampled = rb.sample(1, current_game=2000)
    assert len(sampled) == 1

    # Act-boss milestone bonus preserves 0.0 default and fires at 16->17 / 33->34 / 50->51
    recs = [
        (obs0, d, 0, 15, 50, 80, False),
        (obs0, d, 0, 17, 80, 80, False),
        (obs0, d, 0, 34, 80, 80, False),
    ]
    r0 = macro_reward_terms(recs, 51, 60, 80, False, hp_mode="delta", act_clear_bonus=0.0)
    r1 = macro_reward_terms(recs, 51, 60, 80, False, hp_mode="delta", act_clear_bonus=0.15)
    assert sum(r1["win"]) == pytest.approx(sum(r0["win"]) + 0.45, abs=1e-6)

    # Battle KL early-stop breaks before running all epochs when KL exceeds threshold
    bnet = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=64, n_heads=2, n_layers=1)
    opt_b = torch.optim.Adam(bnet.parameters(), lr=5e-2)
    diag_b: dict = {}
    n_s = 64
    obs_b = np.random.randn(n_s, BATTLE_OBS_DIM).astype(np.float32)
    mask_b = np.zeros((n_s, BATTLE_ACTION_DIM), dtype=np.float32); mask_b[:, :4] = 1.0
    act_b = np.zeros(n_s, dtype=np.int64)
    olp_b = np.full(n_s, -5.0, dtype=np.float32)  # huge mismatch drives immediate high KL after epoch 0
    pi_b = np.zeros_like(mask_b); pi_b[:, 0] = 1.0
    val_b = np.ones(n_s, dtype=np.float32)
    adv_b = np.ones(n_s, dtype=np.float32)
    zeros = np.zeros(n_s, dtype=np.float32)
    _run_battle_track(bnet, opt_b, torch.device("cpu"), torch.float32, False, 32,
                      obs_b, mask_b, act_b, olp_b, pi_b, val_b, adv_b, zeros, zeros, zeros,
                      mode="ppo", n_epochs=6, target_kl=0.01, diag_out=diag_b)
    assert 1 <= diag_b["epochs_ran"] < 6


def test_pillar4_frontier_reservoir_and_boss_prep_rollout():
    pool = FrontierStateReservoir(max_per_bucket=8)
    fake_res = [{
        "floor": 50,
        "crashed": False,
        "frontier_snapshots": [{
            "entry_kind": "act3_boss_prep",
            "act": 3,
            "floor": 49,
            "boss_name": "TimeEater",
            "deck": ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash", "DemonForm+"],
            "relics": ["BurningBlood", "SneckoEye"],
            "hp": 52,
            "max_hp": 80,
            "gold": 120,
            "potions": ["StrengthPotion", "", "", "", ""],
            "keys": (True, False, False),
        }],
    }]
    assert pool.record_batch(fake_res, done_games=500) == 1
    snap = pool.sample(random.Random(42))
    assert snap is not None and snap["entry_kind"] == "act3_boss_prep"

    mnet = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).eval()
    bnet = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).eval()
    r = play_coevolve_game(
        seed=20261118, macro_net=mnet, battle_net=bnet, train=False, mcts_sims=10,
        eval_mode="pure", loadout=snap,
    )
    assert r["crashed"] is False
    assert r["is_frontier"] is True
    assert r["floor"] >= 50


def test_pillar5_watchdog_preset_and_two_stage_gate2():
    wd = DriftWatchdog(enabled=True, rollback_enabled=True, rollback_margin=2.5,
                       consecutive_drops_trigger=2, min_games_before_rollback=512, cooldown_games=512)
    b1 = wd.observe_batch(card_pick_rate=0.85, macro_kl=0.12, macro_clip_frac=0.35, battle_kl=0.10)
    assert b1["macro_lr_mult"] == 0.5 and b1["battle_lr_mult"] == 0.5
    assert any("macro_kl_high" in a for a in b1["alerts"])

    pick_r, r15, r35 = extract_batch_health_metrics([{
        "card_offers": 10, "card_picks": 9,
        "campfire_ctx": [{"hp_ratio": 0.15, "chose": 1}, {"hp_ratio": 0.18, "chose": 0},
                         {"hp_ratio": 0.35, "chose": 1}],
    }])
    assert pick_r == pytest.approx(0.9) and r15 == pytest.approx(0.5) and r35 == pytest.approx(1.0 / 3.0)

    sd = {"w": torch.tensor([1.0])}
    wd.set_anchor(1024, 42.0, sd, sd, sd, playout_weights=[0.5] * PLAYOUT_W_COUNT)
    e1 = wd.observe_eval(1536, 38.0, sd, sd, sd)
    assert e1["action"] == "warn_drop"
    e2 = wd.observe_eval(2048, 37.5, sd, sd, sd)
    assert e2["action"] == "rollback"
    assert float(e2["macro_sd"]["w"].item()) == 1.0
    assert len(e2["playout"]) == PLAYOUT_W_COUNT

    # Two-stage Gate 2 rejects when confirm fails even if fast 100-seed screen passed
    passed, note, need_c = gate2_two_stage_decision(
        (0.5, 0.4, 100), 42.0, 41.8,
        paired_confirm=(-1.5, 0.3, 150), avg_confirm=39.5, best_confirm_floor=41.0,
    )
    assert need_c is False and passed is False and "CONFIRM" in note

    # Presets stay coherent
    assert FAST_PRESET["workers"] == 48 and FAST_PRESET["eval_every"] == 2048
    assert EPOCH6_PRESET["counterfactual_data"] == "_disabled_"
    p = build_parser()
    a = p.parse_args(["--preset", "epoch6"])
    applied = apply_preset(p, a, argv=["--preset", "epoch6"])
    for k, v in EPOCH6_PRESET.items():
        assert applied[k] == v and getattr(a, k) == v

    # Soft campfire guard multiplier activates camp_loss when campfire_cf_mult > 1.05
    from slay_next.training.macro_ppo import EMA
    m_camp = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    c_camp = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    a.macro_campfire_gauge_coef = 0.0
    a.macro_card_gauge_coef = 0.0
    a.campfire_cf_coef = 0.0
    d_c = np.zeros((2, DESC_DIM), dtype=np.float32)
    d_c[:, OFF_DTYPE + DT_CARD] = 1.0
    d_c[0, OFF_CARD] = 1.0
    o_c = np.zeros(OBS_DIM, dtype=np.float32)
    res_c = [{"macro_traj": [(o_c, d_c, 0, 0.2, o_c, 0.0, False, 5, -0.7)]}]
    out_off = run_macro_ppo_update(
        m_camp, c_camp, EMA(m_camp), torch.optim.Adam(m_camp.parameters(), lr=1e-4),
        torch.optim.Adam(c_camp.parameters(), lr=1e-4), res_c, 0.0, 0.0, 0.0, a, campfire_cf_mult=1.0,
    )
    out_on = run_macro_ppo_update(
        m_camp, c_camp, EMA(m_camp), torch.optim.Adam(m_camp.parameters(), lr=1e-4),
        torch.optim.Adam(c_camp.parameters(), lr=1e-4), res_c, 0.0, 0.0, 0.0, a, campfire_cf_mult=2.5,
    )
    assert float(out_off["camp_loss"].item()) == 0.0
    assert float(out_on["camp_loss"].item()) > 0.0

    # export_final_champion_bundle completes cleanly when best_macro/best_battle exist
    from slay_next.models.entity_transformer import graft_battle_obs_weights
    from tools.graft_battle_actor_76 import graft_battle_state_dict, graft_macro_state_dict
    from slay_next.training.macro_ppo import export_final_champion_bundle
    with tempfile.TemporaryDirectory() as tmp_exp:
        exp_dir = Path(tmp_exp)
        torch.save({"ema": m_camp.state_dict(), "critic": c_camp.state_dict()}, exp_dir / "best_macro.pt")
        b_exp = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4)
        torch.save({"ema": b_exp.state_dict()}, exp_dir / "best_battle.pt")
        export_final_champion_bundle(
            exp_dir, EMA(m_camp), EMA(b_exp), c_camp, 46.39,
            allow_production_deploy=False,
            graft_macro_fn=graft_macro_state_dict,
            graft_battle_fn=graft_battle_state_dict,
            graft_battle_obs_fn=graft_battle_obs_weights,
        )
        for fn in ("ai_model.onnx", "macro_model.onnx", "macro_critic.onnx"):
            assert (exp_dir / "staging_onnx" / fn).exists()


def test_continuous_improvement_playout_lift_swa_jury_plateau_and_encounter_pool(tmp_path):
    # 1. Exact 1601 -> 4225 zero-disruption upgrade parity even when features [48..63] vary
    rng_np = np.random.default_rng(77)
    legacy = rng_np.normal(0.0, 0.2, size=1601).astype(np.float32).tolist()
    upgraded = upgrade_legacy_playout_weights(legacy)
    assert len(upgraded) == 4225
    mlp = PlayoutTorchMLP()
    mlp.load_flat(upgraded)
    base_x = rng_np.normal(0.0, 0.5, size=(5, 48)).astype(np.float32)
    x_zero = np.pad(base_x, ((0, 0), (0, 16)), mode="constant")
    x_extra = np.concatenate([base_x, np.ones((5, 16), dtype=np.float32) * 3.0], axis=1)
    with torch.no_grad():
        assert torch.allclose(mlp(torch.tensor(x_zero)), mlp(torch.tensor(x_extra)), atol=1e-6)

    # 1b. Dead-unit symmetry breaker wakes lifted hidden units 32..63 to learn features [48..63]
    coev_lift = PlayoutCoEvolver(initial_weights=legacy, min_samples=40, update_every=1, seed=19)
    lift_samples = []
    for _ in range(120):
        f = np.zeros((3, PLAYOUT_FEAT_DIM), dtype=np.float32)
        f[0, 49] = 1.0  # Curiosity Power feature (new dim >= 48)
        f[1, 51] = 1.0  # TimeWarp EndTurn feature (new dim >= 48)
        f[2, 57] = 1.0
        lift_samples.append({
            "feats": f,
            "target_probs": np.array([0.02, 0.96, 0.02], dtype=np.float32),
            "is_late": True,
            "is_boss": True,
            "act": 3,
        })
    coev_lift.add_game_samples(lift_samples)
    lift_res = coev_lift.maybe_refresh(done_games=10, lr=5e-3, epochs=12, anchor_kl=0.02)
    assert lift_res is not None and lift_res["accepted"] is True
    assert lift_res["val_ce_after"] < lift_res["val_ce_before"] - 0.1
    # Confirm new hidden layer fc2 weights [32..63] became non-zero
    lifted_mlp = PlayoutTorchMLP()
    lifted_mlp.load_flat(coev_lift.active_weights)
    assert float(lifted_mlp.fc2.weight[0, 32:].abs().sum().item()) > 1e-3

    # 2. Merged 200-seed unbiased confirmation Jury stays disjoint from sealed_eval_seeds_100
    from slay_next.training.macro_ppo import get_or_create_sealed_test_set
    sealed, _ = get_or_create_sealed_test_set(ROOT / "data/sealed_eval_seeds_100.json", total_seeds=100, strata_count=4)
    merged, sha = load_merged_confirm_seeds(ROOT, EPOCH6_PRESET["sealed_confirm_sets"], exclude_set=set(sealed))
    assert len(merged) == 200 and len(sha) == 16
    assert not (set(merged) & set(sealed))

    ok_init, _ = gate2_unbiased_jury_decision(None, 44.5, 0.0)
    assert ok_init is True
    ok_win, _ = gate2_unbiased_jury_decision((+0.45, 0.40, 200), 46.8, 46.4)
    assert ok_win is True
    ok_fail, _ = gate2_unbiased_jury_decision((-0.40, 0.35, 200), 46.0, 46.4)
    assert ok_fail is False

    # 3. Top-K SWA soup averages weights across Macro, Battle, Critic & Playout
    soup = CheckpointSoupAggregator(max_k=3)
    for i in range(3):
        soup.push({"w": torch.tensor([float(i + 1)])}, {"c": torch.tensor([float(i + 1)])},
                  {"b": torch.tensor([float(i + 1)])}, [float(i + 1)] * 4, score=40.0 + i, done=1000 * (i + 1))
    avg = soup.build_soup()
    assert avg is not None and avg["k"] == 3
    assert float(avg["macro_sd"]["w"].item()) == pytest.approx(2.0)
    assert float(avg["battle_sd"]["b"].item()) == pytest.approx(2.0)
    assert avg["playout_w"] == pytest.approx([2.0, 2.0, 2.0, 2.0])

    # 4. PlateauEscapeDetector & soft LR re-warmup break monotonic decay
    p_det = PlateauEscapeDetector(enabled=True, patience=3, escape_batches=8)
    assert p_det.observe_eval(46.0) is False
    assert p_det.observe_eval(45.9) is False
    assert p_det.observe_eval(46.05) is False
    assert p_det.observe_eval(45.8) is True
    assert p_det.is_escaping is True
    mods = p_det.modifiers(0.18)
    assert mods["frontier_prob"] >= 0.28 and mods["boss_sims_mult_add"] == pytest.approx(0.60)
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=3e-4)
    sched = DecayingCosineWarmRestartLR(opt, T_cycle=100, warmup_steps=5, decay_factor=0.5, eta_min_ratio=0.1)
    for _ in range(250):
        sched.step()
    lr_decayed = opt.param_groups[0]["lr"]
    sched.soft_restart(0.65)
    for _ in range(6):
        sched.step()
    assert opt.param_groups[0]["lr"] > lr_decayed

    # 5. Encounter-failure targeted Frontier reservoir tracks killer encounters cleanly
    pool = FrontierStateReservoir(max_per_bucket=8)
    bad_res = [{
        "floor": 50,
        "crashed": False,
        "combat_summary": [{"floor": 50, "monsters": "TimeEater", "is_boss": True, "is_elite": False, "win": False}],
        "frontier_snapshots": [{
            "entry_kind": "act3_boss_prep", "act": 3, "floor": 49, "boss_name": "TimeEater",
            "deck": ["Strike_R"] * 8, "relics": ["BurningBlood"], "hp": 50, "max_hp": 80, "gold": 50,
        }],
    }]
    assert pool.record_batch(bad_res, done_games=2000) == 1
    assert pool.encounter_stats["TimeEater"] == [1, 1]
    s = pool.sample(random.Random(1))
    assert s is not None and s["kill_encounter"] == "TimeEater" and s["died_boss"] is True
