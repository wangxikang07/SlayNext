"""Regression & unit tests for Epoch 15 Shop, DeckRemove, MacroVine, and Macro Bench fixes."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import SIM_VERSION, assert_engine_matches
from slay_next.models.unified_net import UnifiedConfig, UnifiedNet
from slay_next.training.macro_vine import run_macro_vine_batch, select_macro_vine_slots
from slay_next.training.unified_ppo import UNIFIED_WIRE_BYTES, decode_wire_contiguous
from tools.eval_component_benches import eval_macro_bench


def _find_shop_slot_with_purge(sts_mod, seed_start: int = 202801):
    seeds = [seed_start + i for i in range(64)]
    vec = sts_mod.RustVecUnifiedEnv.from_seeds(seeds, scaffold_keys=0, ascension_level=10, interactive_unified=True)
    active = list(range(len(seeds)))
    rng = np.random.default_rng(12345)
    for _step in range(300):
        wb, _, dts, _, _, _, _, _ = vec.encode_active_batch(active, 1)
        arr = decode_wire_contiguous(wb, len(active), privs=None, copy=False, int32_indices=False)
        acts_out = []
        for pos, s_i in enumerate(active):
            dt = int(dts[pos])
            cm = arr["cand_mask"][pos]
            cr = arr["cand_refs"][pos]
            valid = np.flatnonzero(cm >= 0.5).tolist()
            if dt == 3:
                purge_c = [a for a in valid if int(cr[a, 3]) == 764]
                leave_c = [a for a in valid if int(cr[a, 3]) == 765]
                if purge_c and leave_c:
                    snap = vec.capture_run_snapshot(s_i)
                    return snap, int(purge_c[0]), int(leave_c[0]), arr, pos
            # Bias map choices toward Shop (room vid 733) so we quickly encounter one
            if dt == 1:
                shop_m = [a for a in valid if int(cr[a, 3]) == 733]
                acts_out.append(int(shop_m[0]) if shop_m else int(rng.choice(valid)))
            else:
                acts_out.append(int(valid[0]))
        ro, _, _, _ = vec.step_active_batch(active, acts_out)
        active = [s_i for s_i, done in zip(active, ro) if not done]
    raise AssertionError("Could not find a SHOP state with affordable PURGE within 300 steps")


def test_reset_slot_fork_shop_mapping_and_features() -> None:
    assert_engine_matches("test_shop_purge_overhaul")
    import sts_rust_engine as sts

    snap, purge_act, leave_act, src_arr, src_pos = _find_shop_slot_with_purge(sts)
    # 1) Verify rich Shop features [0..10] on captured frame
    cm = src_arr["cand_mask"][src_pos]
    cr = src_arr["cand_refs"][src_pos]
    cf = src_arr["cand_feats"][src_pos]
    tf = src_arr["tok_feats"][src_pos]
    valid = np.flatnonzero(cm >= 0.5).tolist()
    assert cf[purge_act, 7] == 1.0  # is_purge
    assert cf[leave_act, 1] == 1.0  # is_leave
    for a in valid:
        opt = int(cr[a, 1])
        assert np.allclose(cf[a, 2:11], tf[opt, 2:11], atol=1e-6)
        vid = int(cr[a, 3])
        if 1 <= vid < 370:
            assert cf[a, 4] == 1.0 and cf[a, 5] == 0.0
        elif 440 <= vid < 480:
            assert cf[a, 6] == 1.0 and cf[a, 4] == 0.0
        elif 480 <= vid < 660:
            assert cf[a, 5] == 1.0 and cf[a, 4] == 0.0
        elif vid == 764:
            assert cf[a, 7] == 1.0
        elif vid == 765:
            assert cf[a, 1] == 1.0

    # 2) Fork and IMMEDIATELY step without prior encode_active_batch (VecSlot::new_fork parity)
    bvec = sts.RustVecUnifiedEnv(2, base_seed=7777, ascension_level=10)
    bvec.reset_slot_fork(0, snap, 1001)
    bvec.reset_slot_fork(1, snap, 1001)
    bvec.step_active_batch([0, 1], [purge_act, leave_act])
    _, _, post_dts, _, _, _, _, _ = bvec.encode_active_batch([0, 1], 1)
    assert int(post_dts[0]) == 11, f"PURGE must transition to DEC_DECK_REMOVE=11, got {post_dts[0]}"
    assert int(post_dts[1]) != 3 and int(post_dts[1]) != 11, f"LEAVE must exit shop, got {post_dts[1]}"


class _FakeVineBatch:
    def __init__(self, cands: list[int], q_vals: list[float]) -> None:
        self._cands = cands
        self._qs = q_vals
        self._step = 0

    def __len__(self) -> int:
        return 1

    def encode_active(self):
        return b"", np.zeros((0, 48), dtype=np.float32), []

    def encode_bootstrap(self):
        return b"", np.zeros((0, 48), dtype=np.float32), [], [], []

    def finish_summary(self):
        return (
            [0] * len(self._cands),
            list(self._cands),
            list(self._qs),
            [True] * len(self._cands),
            [False] * len(self._cands),
        )


def test_macro_vine_mixture_prior_untraps_collapsed_winner() -> None:
    cfg = UnifiedConfig(d_model=64, n_layers=2, n_heads=2, d_ff=128)
    net = UnifiedNet(cfg)
    root_logits = np.full((76,), -1e9, dtype=np.float32)
    root_logits[0] = 0.0     # LEAVE collapsed near 1.0
    root_logits[1] = -10.0   # PURGE collapsed to ~4.5e-5

    vb = _FakeVineBatch([0, 1], [0.0, 1.0])

    v_tgt_0 = np.zeros((1,), dtype=np.float32)
    v_val_0 = np.zeros((1,), dtype=np.float32)
    pi_0, valid_0 = run_macro_vine_batch(
        vb,
        net,
        "cpu",
        [root_logits],
        tau=0.5,
        prior_floor_eps=0.0,
        v_targets_out=v_tgt_0,
        v_valid_out=v_val_0,
    )
    assert valid_0[0]
    assert pi_0[0, 1] < 0.01, "Without mixture floor, -10 log_prior remains trapped even with +4.0 clip"

    v_tgt_eps = np.zeros((1,), dtype=np.float32)
    v_val_eps = np.zeros((1,), dtype=np.float32)
    pi_eps, valid_eps = run_macro_vine_batch(
        vb,
        net,
        "cpu",
        [root_logits],
        tau=0.5,
        prior_floor_eps=0.08,
        v_targets_out=v_tgt_eps,
        v_valid_out=v_val_eps,
    )
    assert valid_eps[0]
    assert pi_eps[0, 1] > 0.50, f"Mixture prior floor eps=0.08 should untrap winner, got {pi_eps[0, 1]}"
    assert v_val_eps[0] == 1.0 and abs(float(v_tgt_eps[0])) < 1e-3, "V_macro target must use unmixed p_prior"


def test_select_macro_vine_slots_stratifies_and_prioritizes() -> None:
    mode_arr = np.ones((8,), dtype=np.int32)
    dec_arr = np.array([1, 1, 5, 3, 7, 11, 0, 1], dtype=np.int32)
    cand_counts = np.full((8,), 3, dtype=np.int32)
    rng = np.random.default_rng(7)
    chosen = select_macro_vine_slots(mode_arr, dec_arr, cand_counts, rng, base_frac=1.0, rem_cap=3)
    assert set(chosen) == {5, 4, 3}, f"Expected DECK_REMOVE(11)/BOSS_RELIC(7)/SHOP(3) priority, got {chosen}"


def test_eval_macro_bench_confident_pair_acc_and_sim_version() -> None:
    assert SIM_VERSION == "epoch16-fidelity-flywheel"
    import sts_rust_engine as sts

    cfg = UnifiedConfig(d_model=64, n_layers=2, n_heads=2, d_ff=128)
    net = UnifiedNet(cfg).eval()
    cases = [
        {
            "id": 0,
            "seed": 202801,
            "ascension": 10,
            "decision_type": 1,
            "decision_name": "MAP",
            "cand_actions": [0, 1],
            "action_prefix": [0],
            "q_ref": [0.90, 0.40],
            "q_se": [0.02, 0.02],
        }
    ]
    res = eval_macro_bench(sts, net, torch.device("cpu"), cases)
    assert res["n"] == 1
    assert "top3_agreement" in res
    assert "mean_norm_regret" in res
    assert res["confident_pairs"] == 1
    assert res["by_decision"]["MAP"]["confident_pairs"] == 1
