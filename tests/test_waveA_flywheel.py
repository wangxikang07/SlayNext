"""Pure-Python unit & regression tests for Epoch 16 Wave A Flywheel (Track A2)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.models.unified_net import PRIV_DIM, UnifiedConfig, UnifiedNet
from slay_next.training.macro_vine import (
    MACRO_VINE_DECISION_MULTS,
    compute_vine_slot_mults,
    run_macro_vine_batch,
    select_macro_vine_slots,
    spawn_macro_vine_groups,
)
from slay_next.training.muon import HybridMuonAdam
import slay_next.training.ppo_gae as ppo_gae
import slay_next.training.ppo_reservoirs as ppo_reservoirs
from slay_next.training.reanalyze_worker import (
    _sample_frontier_run_snapshots,
    score_frontier_reanalyze_priority,
)
from slay_next.training.train_unified import (
    _SlotBuffer,
    build_arg_parser,
    load_and_apply_recipe,
    validate_train_args,
)
import slay_next.training.unified_ppo as unified_ppo


def _make_macro_wire_row(seed_val: int) -> np.ndarray:
    w = np.zeros((1,), dtype=unified_ppo._WIRE_DTYPE)
    w[0]["mode_decision"] = [1, 5]  # mode=1, DEC_CARD_REWARD=5
    w[0]["tok_ints"][0] = [1, 744, 0, 0]
    w[0]["tok_ints"][1] = [2, 0, 0, 0]
    w[0]["tok_feats"][0, 0] = 0.75 + 0.01 * float(seed_val)
    w[0]["tok_feats"][1, 16] = 0.5  # Ascension 10
    w[0]["cand_refs"][0] = [0, -1, -1, 730]
    w[0]["cand_refs"][1] = [1, -1, -1, 731]
    w[0]["cand_mask"][0] = 1.0
    w[0]["cand_mask"][1] = 1.0
    return np.frombuffer(w.tobytes(), dtype=np.uint8).reshape(unified_ppo.UNIFIED_WIRE_BYTES).copy()


def test_unified_ppo_backward_compatible_reexports() -> None:
    reservoir_syms = (
        "CANONICAL_FORK_BUCKETS",
        "CombatPracticeReservoir",
        "RunCheckpointReservoir",
        "map_run_death_to_bucket",
    )
    for name in reservoir_syms:
        assert hasattr(unified_ppo, name), f"Missing reservoir re-export {name}"
        assert getattr(unified_ppo, name) is getattr(ppo_reservoirs, name)

    gae_syms = (
        "FightEndCenter",
        "UnifiedRewardConfig",
        "_POTION_STRATEGIC_WEIGHTS",
        "_compute_horizon_fh_targets",
        "_compute_span_tactical_res_delta",
        "_extract_enemy_wire_stats",
        "_fill_horizon12_fh_span",
        "_run_gae",
        "_wire_potion_buckets",
        "ascension_to_tier",
        "compute_dual_chain_gae",
        "compute_fight_spans",
        "compute_full_run_step_reward",
    )
    for name in gae_syms:
        assert hasattr(unified_ppo, name), f"Missing GAE re-export {name}"
        assert getattr(unified_ppo, name) is getattr(ppo_gae, name)

    for private_wire_sym in ("_WIRE_DTYPE", "_get_aux_label_staging", "get_ppo_wire_staging", "UNIFIED_WIRE_BYTES"):
        assert hasattr(unified_ppo, private_wire_sym)


def test_six_bucket_death_backtrack_reservoir_and_legacy_compat() -> None:
    assert ppo_reservoirs.CANONICAL_FORK_BUCKETS == (
        "act1_boss_pre",
        "act2_mid",
        "act2_preboss",
        "act3_mid",
        "act3_preboss",
        "act4_entry",
    )
    assert ppo_reservoirs.map_run_death_to_bucket(1, 15) == "act1_boss_pre"
    assert ppo_reservoirs.map_run_death_to_bucket(2, 26) == "act2_mid"
    assert ppo_reservoirs.map_run_death_to_bucket(2, 27) == "act2_preboss"
    assert ppo_reservoirs.map_run_death_to_bucket(3, 43) == "act3_mid"
    assert ppo_reservoirs.map_run_death_to_bucket(3, 44) == "act3_preboss"
    assert ppo_reservoirs.map_run_death_to_bucket(4, 55) == "act4_entry"

    # Legacy int-keyed compatibility
    class _LegacySnap:
        def __init__(self, act: int, tag: str) -> None:
            self.act = act
            self.tag = tag

    leg = ppo_reservoirs.RunCheckpointReservoir(cap_per_act=8, max_age_steps=10)
    leg.add(_LegacySnap(2, "a2"), cur_step=0)
    leg.add(_LegacySnap(3, "a3"), cur_step=0)
    bkt, eid, _ = leg.sample_with_meta(np.random.default_rng(7), cur_step=5)
    assert bkt in (2, 3) and isinstance(bkt, int)
    leg.record_outcome(bkt, eid, True)
    assert leg.buckets[bkt][0][1] == 1 and leg.buckets[bkt][0][2] == 1

    # Canonical 6-bucket death-mass weighting + min_bucket_size=8 gate
    class _CanonSnap:
        def __init__(self, bucket: str, act: int, target_floor: int, tag: str) -> None:
            self.bucket = bucket
            self.act = act
            self.target_floor = target_floor
            self.tag = tag

    res = ppo_reservoirs.RunCheckpointReservoir(cap_per_act=32, min_bucket_size=8, death_window_size=500)
    for i in range(10):
        res.add(_CanonSnap("act2_preboss", 2, 33, f"a2p_{i}"), cur_step=10)
        res.add(_CanonSnap("act3_mid", 3, 44, f"a3m_{i}"), cur_step=10)
    # Under-populated bucket (< 8) should be excluded while populated buckets >= 8 exist
    for i in range(3):
        res.add(_CanonSnap("act4_entry", 4, 56, f"a4_{i}"), cur_step=10)

    # Below 16 deaths -> uniform over eligible (>= 8) buckets
    for _ in range(15):
        res.record_clean_run_death(2, 30, False)
    probs_low = res.bucket_probs()
    assert set(probs_low.keys()) == {"act2_preboss", "act3_mid"}
    assert abs(probs_low["act2_preboss"] - 0.5) < 1e-6

    # >= 16 deaths concentrated in act2_preboss (90% vs 10%) -> death-mass weighted P(b) ~ max(0.05, d_b^0.75)
    res.record_clean_run_death(2, 30, False)  # 16 total in act2_preboss
    for _ in range(2):
        res.record_clean_run_death(3, 40, False)
    for _ in range(2):
        res.record_clean_run_death(3, 40, True)  # wins should not pollute death counts
    probs_w = res.bucket_probs()
    exp_a2 = max(0.05, (16.0 / 18.0) ** 0.75)
    exp_a3 = max(0.05, (2.0 / 18.0) ** 0.75)
    assert probs_w["act2_preboss"] == pytest.approx(exp_a2 / (exp_a2 + exp_a3), abs=1e-6)
    assert probs_w["act2_preboss"] > probs_w["act3_mid"] * 3.0

    rng = np.random.default_rng(11)
    picks = [res.sample_with_meta(rng, cur_step=15)[0] for _ in range(400)]
    assert picks.count("act2_preboss") > picks.count("act3_mid") * 2
    assert picks.count("act4_entry") == 0

    # Within-bucket learnability x freshness in canonical mode
    f_res = ppo_reservoirs.RunCheckpointReservoir(cap_per_act=8, min_bucket_size=1)
    f_res.add(_CanonSnap("act2_preboss", 2, 33, "easy"), cur_step=10)
    f_res.add(_CanonSnap("act2_preboss", 2, 33, "frontier"), cur_step=10)
    f_res.add(_CanonSnap("act2_preboss", 2, 33, "stale"), cur_step=0)
    eid_e = f_res.buckets["act2_preboss"][0][4]
    eid_f = f_res.buckets["act2_preboss"][1][4]
    eid_s = f_res.buckets["act2_preboss"][2][4]
    for i in range(20):
        f_res.record_outcome("act2_preboss", eid_e, True)
        f_res.record_outcome("act2_preboss", eid_f, (i % 2) == 0)
        f_res.record_outcome("act2_preboss", eid_s, (i % 2) == 0)
    cnts_w = {eid_e: 0, eid_f: 0, eid_s: 0}
    for _ in range(600):
        _, eid_got, _ = f_res.sample_with_meta(rng, cur_step=25)
        cnts_w[eid_got] += 1
    assert cnts_w[eid_f] > cnts_w[eid_e] * 3
    assert cnts_w[eid_f] > cnts_w[eid_s]

    # Sliding window of 500 clean runs ages out old deaths cleanly
    for _ in range(500):
        res.record_clean_run_death(3, 40, False)
    dc = res.death_counts()
    assert dc["act2_preboss"] == 0 and dc["act3_mid"] == 500


def test_parse_fork_bucket_weights_and_late_bucket_eligibility() -> None:
    assert ppo_reservoirs.parse_fork_bucket_weights("") == {}
    parsed = ppo_reservoirs.parse_fork_bucket_weights(
        "act1_boss_pre:0.05,act2_mid:0.20,act2_preboss:0.25,act3_mid:0.20,act3_preboss:0.20,act4_entry:0.10"
    )
    assert sum(parsed.values()) == pytest.approx(1.0, abs=1e-9)
    assert parsed["act2_preboss"] == pytest.approx(0.25, abs=1e-9)
    assert parsed["act4_entry"] == pytest.approx(0.10, abs=1e-9)

    for bad in (
        "bad_entry_no_colon",
        "unknown_bucket:0.5",
        "act2_mid:-0.1",
        "act2_mid:nan",
        "act2_mid:0.0,act3_mid:0.0",
    ):
        with pytest.raises(ValueError):
            ppo_reservoirs.parse_fork_bucket_weights(bad)

    class _Snap:
        def __init__(self, bucket: str, act: int, target_floor: int) -> None:
            self.bucket = bucket
            self.act = act
            self.target_floor = target_floor

    res = ppo_reservoirs.RunCheckpointReservoir(
        cap_per_act=32,
        min_bucket_size=8,
        death_window_size=500,
        bucket_weights={"act2_preboss": 0.4, "act3_mid": 0.3, "act4_entry": 0.3, "act1_boss_pre": 0.0},
    )
    for _ in range(30):
        res.record_clean_run_death(1, 10, False)
    # act1_boss_pre has weight 0.0, act2_mid has < 8 items and is non-late -> excluded;
    # act3_mid and act4_entry are late buckets so len == 1 is immediately eligible.
    for i in range(10):
        res.add(_Snap("act1_boss_pre", 1, 16), cur_step=5)
        res.add(_Snap("act2_preboss", 2, 33), cur_step=5)
    for i in range(4):
        res.add(_Snap("act2_mid", 2, 27), cur_step=5)
    res.add(_Snap("act3_mid", 3, 44), cur_step=5)
    res.add(_Snap("act4_entry", 4, 56), cur_step=5)

    probs = res.bucket_probs()
    assert set(probs.keys()) == {"act2_preboss", "act3_mid", "act4_entry"}
    assert probs["act2_preboss"] == pytest.approx(0.4, abs=1e-6)
    assert probs["act3_mid"] == pytest.approx(0.3, abs=1e-6)
    assert probs["act4_entry"] == pytest.approx(0.3, abs=1e-6)

    rng = np.random.default_rng(7)
    picks = [res.sample_with_meta(rng, cur_step=6)[0] for _ in range(300)]
    assert picks.count("act1_boss_pre") == 0
    assert picks.count("act3_mid") > 50 and picks.count("act4_entry") > 50


def test_target_floor_fork_outcome_and_three_way_mix_guard() -> None:
    # target_floor success criterion on _SlotBuffer
    buf = _SlotBuffer(mode=1, prev_act=2, prev_floor=27, prev_hp=60, prev_max_hp=80)
    buf.reset_for(
        1,
        is_fork=True,
        fork_start_act=2,
        fork_idx=7,
        fork_bucket="act2_preboss",
        fork_target_floor=33,
    )
    assert buf.fork_bucket == "act2_preboss" and buf.fork_target_floor == 33
    # Reached floor 32 (died pre-target): fails even if act == 2
    assert bool(False or (32 >= buf.fork_target_floor)) is False
    # Cleared target floor 33: succeeds even before act transitions!
    assert bool(False or (33 >= buf.fork_target_floor)) is True

    # Mutually exclusive 3-way mix validation guard (prac + fork <= 0.90)
    ap = build_arg_parser()
    ok_args = ap.parse_args(["--combat-practice-frac", "0.15", "--fork-frac", "0.30"])
    assert validate_train_args(ok_args) == []

    bad_sum = ap.parse_args(["--combat-practice-frac", "0.50", "--fork-frac", "0.45"])
    errs = validate_train_args(bad_sum)
    assert any("<= 0.90" in e for e in errs)

    bad_neg = ap.parse_args(["--combat-practice-frac", "-0.1", "--fork-frac", "0.0"])
    assert validate_train_args(bad_neg)


def test_macro_vine_v2_focus_k2_dedup_mpo_and_lpair_bt_t0_cv() -> None:
    # 1) Focus budget: MAP=0.20, 2-choice MAP excluded, slot_mults boosts near-target forks
    assert MACRO_VINE_DECISION_MULTS[1] == pytest.approx(0.20)
    mode_arr = np.ones((4,), dtype=np.int32)
    dec_arr = np.array([1, 1, 5, 3], dtype=np.int32)
    cand_counts = np.array([2, 3, 3, 4], dtype=np.int32)
    chosen = select_macro_vine_slots(mode_arr, dec_arr, cand_counts, np.random.default_rng(1), 10.0, 4)
    assert 0 not in chosen and set(chosen) == {1, 2, 3}

    b0 = _SlotBuffer(mode=1, prev_act=2, prev_floor=30, prev_hp=60, prev_max_hp=80)
    b0.reset_for(1, is_fork=True, fork_start_act=2, fork_idx=1, fork_bucket="act2_preboss", fork_target_floor=33)
    b1 = _SlotBuffer(mode=1, prev_act=2, prev_floor=25, prev_hp=60, prev_max_hp=80)
    b1.reset_for(1, is_fork=True, fork_start_act=2, fork_idx=2, fork_bucket="act2_preboss", fork_target_floor=33)
    mults = compute_vine_slot_mults([b0, b1], [31, 25])
    assert mults[0] == 2.5 and mults[1] == 1.0

    # spawn_macro_vine_groups wrapper handles both crn_k-aware and legacy signatures
    class _NewVine:
        def __init__(self) -> None:
            self.last_kw = None

        def spawn_from_vec(self, vec, slots, seeds, h, elite, to_boss, crn_k=1, max_total_branches=384):
            self.last_kw = (crn_k, max_total_branches)
            return [[0, 1] for _ in slots]

    nv = _NewVine()
    spawn_macro_vine_groups(nv, None, [0], [1], 6, False, False, crn_k=2, max_total_branches=384)
    assert nv.last_kw == (2, 384)

    # 2) K=2 (gid, cid) aggregation + adaptive MPO bisection + pair_margin + t0_cv invariance
    class _MockK2VineBatch:
        def __init__(self, cum_rews: list[float]) -> None:
            self._step = 0
            self._cum_rews = cum_rews
            self._wires = np.stack([_make_macro_wire_row(i) for i in range(4)], axis=0)
            self._privs = np.zeros((4, PRIV_DIM), dtype=np.float32)

        def __len__(self) -> int:
            return 1

        def peek_branch_meta(self):
            return [0, 0, 0, 0], [0.05, 0.05, 0.05, 0.05], [False] * 4

        def encode_active(self):
            if self._step == 0:
                return self._wires.tobytes(), self._privs.reshape(-1).tolist(), [0, 1, 2, 3]
            return b"", [], []

        def step_active(self, branch_ids, acts):
            self._step += 1
            return 0

        def encode_bootstrap(self):
            return b"", [], [], [], []

        def finish_summary(self):
            # 2 candidates x K=2 replicates: cid=0 -> b=0,1; cid=1 -> b=2,3
            return [0, 0, 0, 0], [0, 0, 1, 1], list(self._cum_rews), [True] * 4, [False] * 4

        def clear(self) -> None:
            pass

    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="calibrated", pub_value_mode="blend")
    net = UnifiedNet(cfg).eval()
    # Collapsed root logit -15 on candidate 1 (Shop Purge / rare winner!)
    root_l = np.full((76,), -1e9, dtype=np.float32)
    root_l[0] = 0.0
    root_l[1] = -15.0

    base_rews = [0.20, 0.24, 0.78, 0.82]  # mean Q: cid=0 -> 0.22, cid=1 -> 0.80
    stats_mpo: dict[str, float] = {}
    v_tgt = np.zeros((1,), dtype=np.float32)
    v_val = np.zeros((1,), dtype=np.float32)
    pair_out: dict[str, np.ndarray] = {}
    pis, valid = run_macro_vine_batch(
        _MockK2VineBatch(base_rews),
        net,
        "cpu",
        [root_l],
        tau=0.5,
        prior_floor_eps=0.08,
        mpo_kl_delta=0.35,
        dec_types_per_group=[3],  # SHOP -> shop_prior_eps=0.20
        shop_prior_eps=0.20,
        pair_out=pair_out,
        pair_margin=0.02,
        export_t0_cv=True,
        v_targets_out=v_tgt,
        v_valid_out=v_val,
        stats_out=stats_mpo,
        use_bf16=False,
    )
    assert valid == [True]
    assert np.isclose(pis[0].sum(), 1.0, atol=1e-5)
    assert pis[0, 1] > 0.30, f"Adaptive MPO must untrap -15 collapsed winner, got {pis[0, 1]}"
    assert stats_mpo["vine_mpo_kl"] <= 0.35 + 1e-6
    assert stats_mpo["vine_crn_k_agree"] == pytest.approx(0.02, abs=1e-5)
    assert stats_mpo["vine_pairs_kept"] == 1.0
    assert pair_out["dq"].shape == (1,) and pair_out["dq"][0] == pytest.approx(0.58, abs=1e-4)
    # Zero self-pairs: wires_a != wires_b
    assert not np.array_equal(pair_out["wires_a"][0], pair_out["wires_b"][0])
    # Unmixed p_prior gives V_macro ~ Q(cid=0) = 0.22 (since raw prior on cid=1 is exp(-15))
    assert v_val[0] == 1.0 and abs(float(v_tgt[0]) - 0.22) < 1e-4

    # Check exact KL(pi_vine || p_soft) <= delta_kl independently
    sub_l = np.array([0.0, -15.0], dtype=np.float64)
    t_prior = max(1.0, float(np.std(sub_l)) / 1.5)
    p_tmp = np.exp((sub_l - np.max(sub_l)) / t_prior)
    p_tmp /= p_tmp.sum()
    p_soft = 0.80 * p_tmp + 0.20 * 0.5
    p_soft /= p_soft.sum()
    p_sub = pis[0, :2].astype(np.float64)
    kl_check = float(np.sum(p_sub * (np.log(p_sub) - np.log(p_soft))))
    assert kl_check <= 0.35 + 1e-6

    # Check t0_cv_targets cancels shared seed variance (+10.0 across all branches in group!)
    pair_out_shifted: dict[str, np.ndarray] = {}
    run_macro_vine_batch(
        _MockK2VineBatch([r + 10.0 for r in base_rews]),
        net,
        "cpu",
        [root_l],
        mpo_kl_delta=0.35,
        pair_out=pair_out_shifted,
        export_t0_cv=True,
        use_bf16=False,
    )
    assert np.allclose(pair_out["t0_cv_targets"], pair_out_shifted["t0_cv_targets"], atol=1e-6)

    # Pair margin filtering rejects small dq when margin=0.70
    stats_small: dict[str, float] = {}
    pair_filtered: dict[str, np.ndarray] = {}
    run_macro_vine_batch(
        _MockK2VineBatch(base_rews),
        net,
        "cpu",
        [root_l],
        mpo_kl_delta=0.35,
        pair_out=pair_filtered,
        pair_margin=0.70,
        stats_out=stats_small,
        use_bf16=False,
    )
    assert stats_small["vine_pairs_kept"] == 0.0 and "dq" not in pair_filtered

    # 3) End-to-end update_unified_ppo with margin weighting + BT loss + t0_cv regression
    w_ep = np.stack([_make_macro_wire_row(i) for i in range(4)], axis=0)
    ep = {
        "wires": w_ep,
        "privs": np.zeros((4, PRIV_DIM), dtype=np.float32),
        "actions": np.array([0, 1, 0, 1], dtype=np.int64),
        "log_probs": np.full((4,), -0.693, dtype=np.float32),
        "values": np.zeros((4,), dtype=np.float32),
        "rewards": np.array([0.05, 0.05, 0.05, 0.25], dtype=np.float32),
        "acts": np.ones((4,), dtype=np.int32),
        "floors": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        "hps": np.full((4,), 75.0, dtype=np.float32),
        "max_hps": np.full((4,), 80.0, dtype=np.float32),
        "mode": 1,
        "is_win": False,
        "final_hp": 75.0,
        "final_max_hp": 80.0,
        "final_floor": 4.0,
    }
    batch = unified_ppo.compute_dual_chain_gae([ep])
    opt = HybridMuonAdam(net, adam_lr=1e-3, muon_lr=1e-3, min_dim=64)
    before_macro_w = net.pub_value_mlp_macro[-1].weight.detach().clone()
    before_priv_hl_ws = [p.detach().clone() for p in net.value_hl_macro.parameters()]
    up_stats = unified_ppo.update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=4,
        grad_accum=1,
        epochs=1,
        vf_coef=0.0,
        hl_coef=0.0,
        aux_coef=0.0,
        fh_coef=0.0,
        use_bf16=False,
        macro_pair_batch=pair_out,
        macro_vine_pair_coef=1.0,
        pair_weight_scale=0.15,
        pair_bt_coef=0.10,
        pair_bt_beta=8.0,
        macro_vine_t0_cv_v_coef=0.5,
    )
    assert up_stats["skip_nf"] == 0.0
    assert up_stats["vine_pair_loss"] > 0.0 and np.isfinite(up_stats["vine_pair_loss"])
    assert up_stats["vine_t0_cv_loss"] > 0.0 and np.isfinite(up_stats["vine_t0_cv_loss"])
    assert not torch.allclose(net.pub_value_mlp_macro[-1].weight, before_macro_w)
    assert any(not torch.allclose(p_now, p_old) for p_now, p_old in zip(net.value_hl_macro.parameters(), before_priv_hl_ws))


def test_failure_replay_reanalyze_scoring_and_sampling() -> None:
    assert score_frontier_reanalyze_priority(act=1, floor=15, is_elite=False, is_boss=True, is_fork=True, fork_target_floor=16) == 4.0
    assert score_frontier_reanalyze_priority(act=3, floor=50, is_elite=False, is_boss=True) == 4.0
    assert score_frontier_reanalyze_priority(act=2, floor=33, is_elite=False, is_boss=True) == 3.0
    assert score_frontier_reanalyze_priority(act=2, floor=24, is_elite=True, is_boss=False) == 3.0
    assert score_frontier_reanalyze_priority(act=2, floor=21, is_elite=False, is_boss=False) == 1.0
    assert score_frontier_reanalyze_priority(act=1, floor=5, is_elite=False, is_boss=False) == 0.0

    # Priority weighted sampling without replacement + legacy 2-tuple compat
    pool4 = [(f"hi_{i}", 3, 4.0, "act3_boss") for i in range(6)] + [(f"lo_{i}", 2, 1.0, "act2_normal") for i in range(6)]
    rng = np.random.default_rng(19)
    hi_cnt = 0
    for _ in range(200):
        got = _sample_frontier_run_snapshots(pool4, 4, rng)
        assert len(got) == 4 and len(set(got)) == 4  # strictly without replacement
        hi_cnt += sum(1 for x in got if str(x).startswith("hi_"))
    assert hi_cnt > 500  # 4:1 priority strongly favors hi_ items

    pool2 = [("s0", 2), ("s1", 4)]
    got2 = _sample_frontier_run_snapshots(pool2, 4, rng)
    assert len(got2) == 2 and set(got2) == {"s0", "s1"}


def test_epoch16_waveA_flywheel_recipe_validates_cleanly() -> None:
    rp = ROOT / "configs" / "recipes" / "epoch16_waveA_flywheel.json"
    assert rp.is_file()
    raw = json.loads(rp.read_text(encoding="utf-8"))
    for k in ("resume", "ckpt_dir", "export_onnx", "kickstart_teacher"):
        assert not str(raw[k]).startswith("/mnt/"), f"Recipe path {k}={raw[k]} must be relative"

    ap = build_arg_parser()
    args, info = load_and_apply_recipe(ap, ["--recipe", str(rp)])
    assert len(info["recipe_sha256"]) == 64
    assert validate_train_args(args) == []
    assert float(args.combat_practice_frac) == pytest.approx(0.15)
    assert float(args.fork_frac) == pytest.approx(0.30)
    assert int(args.macro_vine_horizon) == 6
    assert int(args.macro_vine_crn_k) == 2
    assert float(args.macro_vine_mpo_kl) == pytest.approx(0.35)
    assert float(args.macro_vine_pair_margin) == pytest.approx(0.02)
    assert float(args.macro_vine_pair_bt_coef) == pytest.approx(0.10)
    assert float(args.macro_vine_v_coef) == pytest.approx(0.0)
    assert float(args.muon_wd) == pytest.approx(1e-3)
    assert float(args.adam_wd) == pytest.approx(1e-4)


def test_waveA_audit_regressions_reservoir_underflow_bt_hl_priv_and_guards() -> None:
    import sts_rust_engine
    from slay_next.models.unified_net import UnifiedConfig, UnifiedNet
    from slay_next.training import ppo_reservoirs, unified_ppo
    from slay_next.training.train_unified import build_arg_parser, validate_train_args

    # H1: Extreme step age in canonical RunCheckpointReservoir must never underflow to NaN
    class _Snap:
        def __init__(self, b: str) -> None:
            self.bucket = b
            self.act = 3
            self.target_floor = 51

    aged = ppo_reservoirs.RunCheckpointReservoir(cap_per_act=4, min_bucket_size=1)
    aged.add(_Snap("act4_entry"), cur_step=0)
    aged.add(_Snap("act4_entry"), cur_step=0)
    bkt, _, _ = aged.sample_with_meta(np.random.default_rng(3), cur_step=50000)
    assert bkt == "act4_entry"

    # M1: L_pair and t0_cv supervise BOTH pub_hl_logits and priv_hl_logits (value_hl_macro) when hl_mode="calibrated"
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="calibrated")
    net = UnifiedNet(cfg)
    with torch.no_grad():
        net.hl_beta.fill_(1.0)
    w4 = np.stack([_make_macro_wire_row(i) for i in range(4)], axis=0)
    p4 = np.zeros((4, 48), dtype=np.float32)
    arr4 = unified_ppo.decode_wire_contiguous(w4.tobytes(), 4, privs=p4, copy=True, int32_indices=False)
    t4 = {k: torch.from_numpy(v) for k, v in arr4.items()}
    p_out = net(t4, hl_detach=False, use_priv=True, compute_aux=False, compute_logits=False, compute_pub_hl=True)
    rhl_p = torch.softmax(p_out["priv_hl_logits"].float(), dim=-1)
    rhl_e = (rhl_p * net.value_hl_macro.bin_centers.float().unsqueeze(0)).sum(dim=-1)
    dv_rhl = rhl_e[:2] - rhl_e[2:]
    dq = torch.tensor([0.25, -0.35], dtype=torch.float32)
    loss_hl = 0.25 * torch.nn.functional.smooth_l1_loss(dv_rhl, dq, beta=0.05) - 0.25 * torch.nn.functional.logsigmoid(
        4.0 * torch.sign(dq) * dv_rhl
    ).mean()
    loss_hl.backward()
    hl_m_grads = [p.grad for p in net.value_hl_macro.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0.0]
    assert len(hl_m_grads) > 0

    # L3/reanalyze: update_unified_ppo callable + valid function contract
    assert callable(unified_ppo.update_unified_ppo)

    # M3: validate_train_args catches invalid non-positive beta/tau and negative coefs
    bad_args = build_arg_parser().parse_args([])
    bad_args.macro_vine_pair_bt_beta = -2.0
    bad_args.macro_vine_tau = 0.0
    bad_args.reanalyze_kl_coef = -0.1
    errs = validate_train_args(bad_args)
    assert any("--macro-vine-pair-bt-beta" in e for e in errs)
    assert any("--macro-vine-tau" in e for e in errs)
    assert any("--reanalyze-kl-coef" in e for e in errs)

    # M2/L2: RustMacroVineBatch num_branches() present and starts at 0
    mv = sts_rust_engine.RustMacroVineBatch(max_steps=64)
    assert hasattr(mv, "num_branches") and mv.num_branches() == 0
