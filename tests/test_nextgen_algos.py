"""Unit & integration tests for the 5-component Next-Gen Algorithm Upgrade:

1. Macro PPO update-step KL separation (`approx_kl` vs exploration `beh_kl`).
2. HL-Gauss categorical distributional value heads on MacroCritic & EntityTransformer
   (zero-disruption legacy checkpoint loading + ONNX scalar contract parity).
3. Rust Gumbel AlphaZero root search + prior temperature calibration (`prior_tau`).
4. Rust + PyTorch Mini-NNUE sparse card/boss/relic residual stacked onto Playout MLP.
5. Counterfactual Deck-Delta (`Delta W`) fast-sim oracle + hinge supervision.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sts_rust_engine as E
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.models.hl_gauss import HLGaussValueHead, hl_gauss_targets
from slay_next.models.macro_scorer import MacroCritic, MacroScorer, graft_critic_state_dict
from slay_next.training.config import EPOCH6_PRESET, apply_preset, build_parser
from slay_next.training.deck_cf_oracle import CounterfactualDeckOracle, counterfactual_deck_loss
from slay_next.training.macro_features import BATTLE_ACTION_DIM, BATTLE_OBS_DIM, DESC_DIM, INPUT_DIM, OBS_DIM
from slay_next.training.macro_ppo import EMA, run_macro_ppo_update
from slay_next.training.playout_coevolve import (
    PLAYOUT_FEAT_DIM,
    PLAYOUT_NNUE_W_COUNT,
    PLAYOUT_W_COUNT,
    PlayoutCoEvolver,
    PlayoutNnueTorch,
)


def test_component1_macro_kl_separates_exploration_beh_kl_from_step_kl():
    """Epoch 0 update-step approx_kl must be ~0 even when beh_logp comes from eps=0.12 exploration."""
    torch.manual_seed(11)
    macro_net = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    macro_critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    ema_macro = EMA(macro_net)
    opt_macro = torch.optim.Adam(macro_net.parameters(), lr=3e-4)
    opt_critic = torch.optim.Adam(macro_critic.parameters(), lr=6e-4)

    rng = np.random.default_rng(7)
    traj = []
    for t in range(12):
        obs = rng.normal(0.0, 0.2, size=(OBS_DIM,)).astype(np.float32)
        descs = [rng.normal(0.0, 0.2, size=(DESC_DIM,)).astype(np.float32) for _ in range(4)]
        # Deliberately feed an exploration-perturbed behavior log-prob far from pi_0
        chosen_idx = t % 4
        beh_logp = -2.5  # huge gap vs uniform -1.386
        done_t = 1.0 if t == 11 else 0.0
        traj.append((obs, descs, chosen_idx, 0.2, obs, done_t, t + 1, False, beh_logp))

    args = SimpleNamespace(
        macro_replay=0,
        macro_epochs=4,
        macro_is_ratio=True,
        macro_clip_ratio=0.2,
        aux_act3_target="clear",
        macro_entropy=0.025,
        macro_target_kl=0.05,
        macro_critic_loss="hl_gauss",
        macro_campfire_gauge_coef=0.0,
        macro_card_gauge_coef=0.0,
        campfire_cf_coef=0.0,
        campfire_cf_min_adv=1e-6,
    )
    res = run_macro_ppo_update(
        macro_net, macro_critic, ema_macro, opt_macro, opt_critic,
        results=[{"macro_traj": traj, "floor": 35, "act": 3, "is_act3_clear": False, "is_heart_win": False}],
        alpha_act2=1.0, alpha_act3=1.0, alpha_heart=1.0, args=args,
    )
    diag = res["est_diag"]
    assert diag["is_ratio_enabled"] is True
    # Must NOT prematurely early-stop on epoch 0 due to behavior exploration gap
    assert diag["epochs_ran"] >= 2
    assert diag["beh_kl"] > 0.15
    assert diag["approx_kl"] < 0.20


def test_component2_hl_gauss_targets_legacy_load_and_onnx_parity(tmp_path):
    """HL-Gauss targets integrate to 1, legacy ckpts load with 0.0 delta, and ONNX outputs stay scalar."""
    head = HLGaussValueHead(in_dim=32, num_bins=51, v_min=-2.0, v_max=14.0)
    targets = torch.tensor([-5.0, 0.0, 5.5, 14.0, 20.0])
    probs = hl_gauss_targets(targets, head.bin_edges, head.sigma)
    assert probs.shape == (5, 51)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(5), atol=1e-5)
    # Interior mean should match target closely
    est = (probs * head.bin_centers).sum(dim=-1)
    assert abs(float(est[2].item()) - 5.5) < 0.05

    # MacroCritic zero-disruption legacy load + scalar output shape
    torch.manual_seed(3)
    crit = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    legacy_sd = {k: v.clone() for k, v in crit.state_dict().items() if not k.startswith("hl_")}
    obs = torch.randn(4, OBS_DIM)
    with torch.no_grad():
        v_before = crit(obs)
    crit2 = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    crit2.load_state_dict(graft_critic_state_dict(legacy_sd, target_obs_dim=OBS_DIM, target_aux_dim=4))
    with torch.no_grad():
        v_after, hl_logits = crit2(obs, return_dist=True)
    assert torch.allclose(v_before, v_after, atol=1e-6)
    assert hl_logits.shape == (4, 51)
    assert crit2.hl_head.loss(hl_logits, torch.tensor([1.0, 3.0, 5.0, 8.0])).item() > 0.0

    # EntityTransformer zero-disruption legacy load + ONNX export numeric parity
    bnet = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4)
    bnet.eval()
    b_legacy = {k: v.clone() for k, v in bnet.state_dict().items() if not k.startswith("value_hl_")}
    b_obs = torch.randn(2, BATTLE_OBS_DIM)
    with torch.no_grad():
        l0, v0 = bnet(b_obs)
    bnet2 = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4)
    bnet2.load_state_dict(b_legacy)
    bnet2.eval()
    with torch.no_grad():
        l1, v1, hl_b = bnet2(b_obs, return_hl=True)
    assert torch.allclose(l0, l1, atol=1e-6)
    assert torch.allclose(v0, v1, atol=1e-6)
    assert hl_b.shape == (2, 51)
    assert float(bnet2.value_hl_head.v_min) <= -25.0 and float(bnet2.value_hl_head.v_max) >= 45.0
    assert float(crit2.hl_head.v_min) >= -1.0 and float(crit2.hl_head.v_max) == pytest.approx(6.0)

    # Export MacroCritic to ONNX with active non-zero hl_res_scale and verify onnxruntime parity
    with torch.no_grad():
        crit2.hl_res_scale.fill_(0.5)
    onnx_p = tmp_path / "macro_critic_hl.onnx"
    torch.onnx.export(
        crit2.eval(), torch.randn(1, OBS_DIM), str(onnx_p),
        input_names=["obs"], output_names=["value"],
        dynamic_axes={"obs": {0: "batch_size"}, "value": {0: "batch_size"}},
        opset_version=11,
    )
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_out = crit2(obs).numpy()
    ort_out = sess.run(None, {"obs": obs.numpy()})[0]
    assert np.max(np.abs(pt_out - ort_out)) < 1e-4


def test_component3_gumbel_root_search_and_prior_tau_python_binding():
    """Rust Gumbel root search & prior_tau switches run cleanly from Python and reset cleanly."""
    env = E.RustFullRunEnv(seed=20261119, shaping_coef=0.02)
    # Step into first combat room
    for _ in range(25):
        ph = env.phase_str()
        if ph == "BATTLE":
            break
        if ph == "MAP":
            env.step_macro(0)
        elif ph == "EVENT":
            env.step_macro(0)
        else:
            env.step_macro(0)
    assert env.phase_str() == "BATTLE"
    mask = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
    mask[env.valid_actions()] = 1.0
    prior = (mask / max(1.0, float(mask.sum()))).tolist()

    try:
        E.set_search_root_mode("gumbel")
        E.set_search_prior_tau(1.6)
        E.set_gumbel_noise(0.0)
        aid, dist = env.get_battle_mcts(40, prior=prior)
        assert 0 <= int(aid) < BATTLE_ACTION_DIM
        assert mask[int(aid)] > 0.5
        assert len(dist) == BATTLE_ACTION_DIM
        assert abs(sum(dist) - 1.0) < 1e-3

        # Extended playout candidate extraction returns matching card/mon/relic sparse metadata
        aids, flat, card_ids, mon_id, relic_mask = env.get_battle_playout_candidates_ex()
        assert len(aids) >= 1
        assert len(flat) == len(aids) * PLAYOUT_FEAT_DIM
        assert len(card_ids) == len(aids)
        assert isinstance(int(mon_id), int)
        assert isinstance(int(relic_mask), int)
    finally:
        E.set_search_root_mode("puct")
        E.set_search_prior_tau(1.0)
        E.set_gumbel_noise(0.0)


def test_component4_playout_mini_nnue_trains_and_roundtrips_to_rust(tmp_path):
    """Mini-NNUE residual distinguishes card+relic synergy when dense features are identical."""
    orig_dense = list(E.get_playout_weights())
    _raw_nnue = E.get_playout_nnue_weights() if hasattr(E, "get_playout_nnue_weights") else None
    orig_nnue = list(_raw_nnue) if _raw_nnue is not None else None
    try:
        coev = PlayoutCoEvolver(
            initial_weights=orig_dense,
            min_samples=48,
            update_every=1,
            seed=23,
            nnue_enabled=True,
        )
        # Identical dense features for 2 candidates; ONLY card_id + relic_mask distinguishes the winner!
        samples = []
        for i in range(120):
            has_branch = (i % 2) == 0
            feats = np.zeros((2, PLAYOUT_FEAT_DIM), dtype=np.float32)
            # Candidate 0 = card_id 42 (Corruption), Candidate 1 = card_id 5 (Strike)
            # When relic_mask bit 0 is set, card 42 wins; otherwise card 5 wins.
            tgt = np.array([0.95, 0.05], dtype=np.float32) if has_branch else np.array([0.05, 0.95], dtype=np.float32)
            samples.append({
                "feats": feats,
                "target_probs": tgt,
                "card_ids": [42, 5],
                "mon_id": 12,
                "relic_mask": (1 if has_branch else 0),
                "is_late": True,
                "is_boss": True,
                "act": 3,
            })
        coev.add_game_samples(samples)
        rep = coev.maybe_refresh(done_games=10, lr=1e-2, epochs=25, batch_size=32, anchor_kl=0.05, force=True)
        assert rep is not None
        assert rep["accepted"] is True
        assert rep["nnue_active"] is True
        assert rep["val_ce_after"] < rep["val_ce_before"] - 0.1
        assert rep["val_acc_after"] >= 0.90
        assert coev.active_nnue_weights is not None
        assert len(coev.active_nnue_weights) == PLAYOUT_NNUE_W_COUNT

        # Rust engine received the exact Mini-NNUE weights & JSON sidecar persists both
        live_nnue = list(E.get_playout_nnue_weights())
        assert len(live_nnue) == PLAYOUT_NNUE_W_COUNT
        assert np.allclose(live_nnue, coev.active_nnue_weights, atol=1e-5)

        out_json = coev.export_json(tmp_path / "playout_weights.json")
        raw = json.loads(out_json.read_text(encoding="utf-8"))
        assert len(raw["weights"]) == PLAYOUT_W_COUNT
        assert len(raw["nnue_weights"]) == PLAYOUT_NNUE_W_COUNT
    finally:
        if orig_nnue is not None and len(orig_nnue) == PLAYOUT_NNUE_W_COUNT:
            E.set_playout_nnue_weights(orig_dense, orig_nnue)
        else:
            E.set_playout_weights(orig_dense)


def test_component5_counterfactual_deck_oracle_and_hinge_loss():
    """CounterfactualDeckOracle runs Rust batch_rollout_scores and produces finite MacroScorer gradients."""
    oracle = CounterfactualDeckOracle(refresh_every=16, n_rollouts_per_boss=4, min_margin=0.0, seed=5)
    rng = np.random.default_rng(19)
    obs = rng.normal(0.0, 0.1, size=(OBS_DIM,)).tolist()
    descs = [rng.normal(0.0, 0.1, size=(DESC_DIM,)).tolist() for _ in range(4)]
    oracle.add_snapshots([{
        "kind": "card",
        "floor": 12,
        "obs": obs,
        "descs": descs,
        "deck": ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"],
        "relics": ["BurningBlood"],
        "offers": ["ShrugItOff", "Clash", "Inflame"],
        "skip_idx": 3,
    }])
    rep = oracle.maybe_refresh(done_games=16, max_items=2, force=True)
    assert rep is not None
    assert rep["evaluated"] == 1
    assert rep["buffer_size"] >= 1

    samples = oracle.sample(4)
    assert len(samples) >= 1
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).to(dev)
    loss = counterfactual_deck_loss(net, samples, weight=0.05)
    assert loss is not None
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in net.parameters())


def test_epoch6_preset_includes_all_nextgen_flags():
    """All Next-Gen keys in EPOCH6_PRESET parse cleanly and respect CLI overrides."""
    parser = build_parser()
    argv = ["--preset", "epoch6"]
    args = parser.parse_args(argv)
    applied = apply_preset(parser, args, argv=argv)
    assert args.macro_critic_loss == "hl_gauss"
    assert args.battle_value_loss == "hl_gauss"
    assert args.macro_act_clear_bonus == pytest.approx(0.30)
    assert args.playout_nnue is True
    assert args.playout_lr == pytest.approx(1.5e-3)
    assert args.playout_anchor_kl == pytest.approx(0.15)
    assert args.deck_cf_coef == pytest.approx(0.03)
    assert args.deck_cf_update_every == 256
    assert args.macro_seed_group_size == 4
    assert args.macro_grpo_coef == pytest.approx(0.5)
    assert args.macro_aux_head_coef == pytest.approx(0.05)
    assert args.heart_curriculum_phase == "off"
    assert args.macro_card_gauge_coef == pytest.approx(0.005)
    assert args.macro_entropy == pytest.approx(0.015)
    assert args.macro_entropy_min == pytest.approx(0.005)
    assert args.macro_campfire_gauge_coef == pytest.approx(0.002)
    assert args.search_root == "puct"
    assert args.search_prior_tau == pytest.approx(1.6)
    assert "playout_nnue" in applied

    argv_ov = ["--preset", "epoch6", "--no-playout-nnue", "--search-root", "gumbel", "--deck-cf-coef", "0.0"]
    args_ov = parser.parse_args(argv_ov)
    apply_preset(parser, args_ov, argv=argv_ov)
    assert args_ov.playout_nnue is False
    assert args_ov.search_root == "gumbel"
    assert args_ov.deck_cf_coef == pytest.approx(0.0)


def test_deck_cf_oracle_paired_z_filter_rejects_noisy_pairs(monkeypatch):
    """CounterfactualDeckOracle rejects high-variance noisy spreads (z < min_z) and accepts clean signal."""
    import sts_rust_engine as E
    from slay_next.training.deck_cf_oracle import CounterfactualDeckOracle

    oracle = CounterfactualDeckOracle(min_margin=10.0, min_z=1.8, n_rollouts_per_boss=4)
    snap_noisy = {
        "obs": np.zeros(423, dtype=np.float32),
        "descs": [[0.0] * 64, [0.0] * 64],
        "deck": ["Strike_R", "Defend_R"],
        "card_offers": ["Injury"],
        "floor": 17,
        "kind": "card",
    }
    snap_clean = {
        "obs": np.zeros(423, dtype=np.float32),
        "descs": [[0.0] * 64, [0.0] * 64],
        "deck": ["Strike_R", "Bash"],
        "card_offers": ["DemonForm+"],
        "floor": 17,
        "kind": "card",
    }

    def _fake_rollout_scores(specs):
        out = []
        for mod_deck, *_ in specs:
            if "DemonForm+" in mod_deck:
                out.append([130.0, 128.0, 132.0, 129.0])
            elif "Bash" in mod_deck:
                out.append([0.0, 0.0, 0.0, 0.0])
            elif "Injury" in mod_deck:
                # High variance flip-flop: mean=70 vs skip mean=50 (spread=20 >= 10), but paired z < 1.8
                out.append([140.0, 0.0, 140.0, 0.0])
            else:
                out.append([0.0, 100.0, 0.0, 100.0])
        return out

    monkeypatch.setattr(E, "batch_rollout_scores", _fake_rollout_scores)
    oracle.add_snapshots([snap_noisy, snap_clean])
    stat = oracle.maybe_refresh(done_games=100, force=True)
    assert stat is not None
    assert stat["evaluated"] == 2
    assert stat["accepted"] == 1
    assert len(oracle.buffer) == 1
    assert oracle.buffer[0]["spread"] > 100.0


def test_watchdog_card_overdraft_cuts_macro_lr_and_caps_plateau_entropy():
    """Sustained card overdraft halves macro_lr_mult and prevents PlateauEscape from boosting entropy."""
    from slay_next.training.watchdog import DriftWatchdog
    from slay_next.training.adaptive_curriculum import AdaptiveCurriculumController, PlateauEscapeDetector

    wd = DriftWatchdog(enabled=True)
    r1 = wd.observe_batch(card_pick_rate=0.79)
    assert r1["macro_lr_mult"] == pytest.approx(1.0)
    r2 = wd.observe_batch(card_pick_rate=0.79)
    assert any("card_overdraft" in str(a) for a in r2["alerts"])
    assert r2["macro_lr_mult"] == pytest.approx(0.5)

    adapt = AdaptiveCurriculumController(total_games=40000)
    adapt.pick_entropy_mult = 0.70
    plateau = PlateauEscapeDetector(enabled=True, patience=2, escape_batches=8)
    plateau.observe_eval(45.0)
    plateau.observe_eval(45.0)
    assert plateau.observe_eval(45.0) is True
    mods = plateau.modifiers(base_frontier_prob=0.18, adaptive_ctrl=adapt)
    assert mods["escaping"] is True
    assert mods["entropy_mult"] <= 1.0
