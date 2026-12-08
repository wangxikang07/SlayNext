"""Unit tests for Wave S1 Track S1-A: CPU `_v2_counts` attachment across PPO, PPG, and Distill data paths."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.models.factory import build_unified_model  # noqa: E402
from slay_next.models.unified_net import N_CANDS, PRIV_DIM, UnifiedConfig, UnifiedNet  # noqa: E402
from slay_next.models.v2 import UnifiedV2Config  # noqa: E402
from slay_next.models.v2.jagged import V2_COUNTS_KEY, compute_v2_counts_np  # noqa: E402
from slay_next.training.macro_replay import UnifiedAuxReplayBuffer, run_ppg_auxiliary_phase  # noqa: E402
from slay_next.training.muon import HybridMuonAdam  # noqa: E402
from slay_next.training.unified_ppo import (  # noqa: E402
    UNIFIED_WIRE_BYTES,
    _WIRE_DTYPE,
    PinnedBatchUnpacker,
    PinnedWireStaging,
    _prepass_policy_dists,
    decode_wire_contiguous,
    update_unified_ppo,
)
from tools import distill_unified_v2  # noqa: E402


def _tiny_v2_cfg() -> UnifiedV2Config:
    return UnifiedV2Config(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_factored_combat_critic=True,
        use_factored_macro_critic=True,
        use_combat_res_head=False,
        use_asc_film=True,
        use_pw_mv=True,
    )


def _tiny_v1_cfg() -> UnifiedConfig:
    return UnifiedConfig(
        d_model=64,
        n_heads=2,
        n_layers=1,
        d_ff=128,
        hl_mode="off",
    )


def _make_sparse_wires_and_privs(n: int, *, seed: int = 20261203) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic wires covering empty pools, valid/invalid pw & mv slots, and varying core/cand counts."""
    rng = np.random.default_rng(seed)
    w = np.zeros((n,), dtype=_WIRE_DTYPE)
    for i in range(n):
        dec_i = 0 if (i % 3 == 0) else (3 if (i % 3 == 1) else 5)
        n_c = 1 if (i % 5 == 0) else (2 + (i % 5))
        # Core tokens (vary count; include kind=0 gaps)
        n_core_toks = 1 + (i % 6)
        w[i]["tok_ints"][0] = [1, 744, 0, 0]
        for t in range(1, n_core_toks):
            w[i]["tok_ints"][t] = [2 + (t % 4), 10 + ((i + t) % 20), 0, 0]
        if i % 4 != 0:
            w[i]["tok_ints"][12] = [4, 380, 0, 0]
        w[i]["tok_feats"][0, 0] = float(rng.uniform(0.3, 1.0))
        w[i]["tok_feats"][0, 25] = float(1 + (i % 4)) / 4.0

        # Pools: every 4th row has ALL pools completely empty; otherwise sparse subset of pools
        if i % 4 != 0:
            for p in range(5):
                if (i + p) % 2 == 0:
                    cnt_p = 1 + ((i + p) % 5)
                    w[i]["pool_ids"][p, :cnt_p] = rng.integers(1, 200, size=cnt_p)
                    w[i]["pool_counts"][p] = float(cnt_p)

        # Power bindings: mix of invalid (owner=0, owner>=36, vid=0) and valid (0 < owner < 36, vid > 0)
        if i % 2 == 0:
            w[i]["pw_ints"][0] = [0, 5]     # invalid owner=0
            w[i]["pw_ints"][1] = [1, 0]     # invalid vid=0
            w[i]["pw_ints"][2] = [36, 9]    # invalid owner==n_core
            w[i]["pw_ints"][3] = [1, 12]    # valid
            if i % 6 == 0:
                w[i]["pw_ints"][4] = [12, 27]  # valid monster power

        # Monster moves: mix of invalid and valid
        if i % 3 == 0:
            w[i]["mv_ints"][0] = [0, 2]     # invalid owner=0
            w[i]["mv_ints"][1] = [12, 0]    # invalid mv_type=0
            w[i]["mv_ints"][2] = [36, 3]    # invalid owner==n_core
            w[i]["mv_ints"][3] = [12, 1]    # valid
            w[i]["mv_ints"][4] = [13, 2]    # valid

        for c in range(n_c):
            w[i]["cand_refs"][c] = [c, 2, 12 if dec_i == 0 else -1, 10 + ((i + c) % 5)]
            w[i]["cand_feats"][c, 0] = float(rng.uniform(-0.5, 0.5))
            w[i]["cand_mask"][c] = 1.0
        w[i]["mode_decision"] = [1, dec_i]

    wires_u8 = w.view(np.uint8).reshape(n, UNIFIED_WIRE_BYTES).copy()
    privs = rng.normal(0.0, 0.25, size=(n, PRIV_DIM)).astype(np.float32)
    return wires_u8, privs


def _make_ppo_batch(n: int, *, seed: int = 20261203) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w, privs = _make_sparse_wires_and_privs(n, seed=seed)
    dec = decode_wire_contiguous(w, n, privs=privs, copy=True, int32_indices=False)

    actions = np.zeros((n,), dtype=np.int64)
    tree_pis = np.zeros((n, N_CANDS), dtype=np.float32)
    for i in range(n):
        valid = np.flatnonzero(dec["cand_mask"][i] >= 0.5)
        actions[i] = int(valid[i % len(valid)]) if valid.size > 0 else 0
        if valid.size > 0:
            tree_pis[i, valid] = rng.dirichlet(np.ones((valid.size,), dtype=np.float64)).astype(np.float32)

    batch: dict[str, Any] = {
        **dec,
        "actions": actions,
        "old_log_probs": rng.uniform(-1.5, -0.2, size=(n,)).astype(np.float32),
        "advantages": rng.normal(0.0, 1.0, size=(n,)).astype(np.float32),
        "returns": rng.uniform(0.1, 1.5, size=(n,)).astype(np.float32),
        "pub_returns": rng.uniform(0.1, 1.5, size=(n,)).astype(np.float32),
        "aux_targets": rng.uniform(0.0, 1.0, size=(n, 2)).astype(np.float32),
        "fh_targets": rng.normal(0.0, 0.2, size=(n, 4)).astype(np.float32),
        "factored_targets": rng.uniform(0.0, 1.0, size=(n, 3)).astype(np.float32),
        "has_factored": np.ones((n,), dtype=np.float32),
        "tree_pis": tree_pis,
        "has_tree_pi": np.array([1.0 if i % 2 == 0 else 0.0 for i in range(n)], dtype=np.float32),
        "is_reanalyze": np.zeros((n,), dtype=np.float32),
        "win_targets": np.array([float(i % 2) for i in range(n)], dtype=np.float32),
        "dv_targets": rng.uniform(-0.2, 0.2, size=(n,)).astype(np.float32),
        "dv_valid": np.ones((n,), dtype=np.float32),
    }
    return batch, w, privs


def _batch_to_cpu_np(mb: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        k: (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v))
        for k, v in mb.items()
        if k in ("tok_ints", "cand_mask", "pw_ints", "mv_ints", "pool_ids")
    }


def _assert_v2_counts_contract(mb: dict[str, Any], expected_rows: int | None = None) -> None:
    assert V2_COUNTS_KEY in mb, f"Expected {V2_COUNTS_KEY} on v2 forward batch"
    cnts = mb[V2_COUNTS_KEY]
    assert isinstance(cnts, torch.Tensor)
    assert cnts.device.type == "cpu", f"{V2_COUNTS_KEY} must be on CPU, got {cnts.device}"
    assert cnts.dtype == torch.int32, f"{V2_COUNTS_KEY} must be int32, got {cnts.dtype}"
    b = int(mb["tok_ints"].shape[0]) if expected_rows is None else int(expected_rows)
    assert cnts.shape == (b, 10)
    expected = torch.from_numpy(compute_v2_counts_np(_batch_to_cpu_np(mb)))
    assert torch.equal(cnts, expected)


class _ForwardSpy(torch.nn.Module):
    """Spy wrapper recording `(training, has_v2_counts, row_check_ok)` for every forward call."""

    def __init__(self, inner: torch.nn.Module, *, expect_v2: bool, force_arch_attr: str | None = None) -> None:
        super().__init__()
        self.inner = inner
        self.cfg = inner.cfg
        if force_arch_attr is not None:
            self.arch_version = force_arch_attr
        elif hasattr(inner, "arch_version"):
            self.arch_version = inner.arch_version
        self.expect_v2 = bool(expect_v2)
        self.calls: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def forward(self, batch: dict[str, torch.Tensor], *args: Any, **kwargs: Any) -> dict[str, torch.Tensor | None]:
        has_key = V2_COUNTS_KEY in batch
        if self.expect_v2:
            _assert_v2_counts_contract(batch)
        else:
            assert not has_key, f"v1 forward must NOT receive {V2_COUNTS_KEY}"
        self.calls.append(
            {
                "training": bool(self.training),
                "has_key": has_key,
                "batch_size": int(batch["tok_ints"].shape[0]),
                "use_priv": kwargs.get("use_priv"),
                "compute_aux": kwargs.get("compute_aux"),
            }
        )
        return self.inner(batch, *args, **kwargs)


# ---------------------------------------------------------------------------
# 1. PinnedWireStaging.v2_counts_cpu + PinnedBatchUnpacker guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev_name", ["cpu", "cuda"])
@pytest.mark.parametrize("include_priv", [True, False])
def test_pinned_wire_staging_v2_counts_cpu_matches_np_bit_for_bit(dev_name: str, include_priv: bool) -> None:
    if dev_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for cuda branch")
    dev = torch.device(dev_name)
    n = 19
    wires, privs = _make_sparse_wires_and_privs(n, seed=101)
    dec = decode_wire_contiguous(wires, n, privs=privs, copy=True, int32_indices=True)
    ref_np = compute_v2_counts_np(dec)
    ref_t = torch.from_numpy(ref_np)

    st = PinnedWireStaging(max_rows=8, device=dev, include_priv=include_priv)
    priv_arg = privs if include_priv else None

    # Default stage_to_device leaves V2_COUNTS_KEY absent; v2_counts_cpu(n) matches bit-for-bit
    dev_t, cand_host = st.stage_to_device(wires, n, priv_mat=priv_arg)
    assert V2_COUNTS_KEY not in dev_t
    assert cand_host.shape == (n, N_CANDS)
    counts = st.v2_counts_cpu(n)
    assert counts.device.type == "cpu"
    assert counts.dtype == torch.int32
    assert counts.shape == (n, 10)
    assert torch.equal(counts, ref_t)
    # Confirm empty-pool row (i % 4 == 0) has all-zero pool counts (cols 4..9)
    assert torch.all(counts[0, 4:10] == 0)

    # Padded staging with include_v2_counts=True sets CPU int32 [pad_to, 10] with zeroed tail
    pad_to = 24
    dev_pad, _ = st.stage_to_device(wires, n, priv_mat=priv_arg, pad_to=pad_to, include_v2_counts=True)
    assert V2_COUNTS_KEY in dev_pad
    pad_cnts = dev_pad[V2_COUNTS_KEY]
    assert pad_cnts.device.type == "cpu"
    assert pad_cnts.dtype == torch.int32
    assert pad_cnts.shape == (pad_to, 10)
    assert torch.equal(pad_cnts[:n], ref_t)
    assert torch.all(pad_cnts[n:] == 0)

    # Chunked staging with include_v2_counts=True
    dev_chunks, _ = st.stage_chunks_to_device([wires[:7], wires[7:]], n, priv_mat=priv_arg, include_v2_counts=True)
    assert dev_chunks[V2_COUNTS_KEY].device.type == "cpu"
    assert torch.equal(dev_chunks[V2_COUNTS_KEY], ref_t)

    # encode_vec_to_device with synthetic vec
    class _FakeVec:
        def encode_batch_into_ptr(self, w_ptr: int, w_bytes: int, p_ptr: int, p_floats: int, mode_override: Any):
            assert w_bytes == n * UNIFIED_WIRE_BYTES
            assert p_floats == n * PRIV_DIM
            w_arr = np.ctypeslib.as_array((np.ctypeslib.ctypes.c_uint8 * w_bytes).from_address(w_ptr)).reshape(
                n, UNIFIED_WIRE_BYTES
            )
            p_arr = np.ctypeslib.as_array((np.ctypeslib.ctypes.c_float * p_floats).from_address(p_ptr)).reshape(
                n, PRIV_DIM
            )
            np.copyto(w_arr, wires)
            np.copyto(p_arr, privs)
            zeros = [0] * n
            return ([0] * n, [1] * n, [1] * n, [1] * n, [80] * n, [80] * n) if n else (zeros,) * 6

    dev_vec_no, _, _, _, _ = st.encode_vec_to_device(_FakeVec(), n, include_v2_counts=False)
    assert V2_COUNTS_KEY not in dev_vec_no
    dev_vec_yes, _, _, _, _ = st.encode_vec_to_device(_FakeVec(), n, include_v2_counts=True)
    assert dev_vec_yes[V2_COUNTS_KEY].device.type == "cpu"
    assert dev_vec_yes[V2_COUNTS_KEY].dtype == torch.int32
    assert torch.equal(dev_vec_yes[V2_COUNTS_KEY], ref_t)

    # Guard: PinnedBatchUnpacker.stage_to_gpu must never move V2_COUNTS_KEY to CUDA
    unpacker = PinnedBatchUnpacker(max_rows=n, device=dev)
    _, t_views = unpacker.unpack_chunks([wires], [privs])
    t_views[V2_COUNTS_KEY] = ref_t.clone()
    staged_gpu = unpacker.stage_to_gpu(t_views)
    assert staged_gpu[V2_COUNTS_KEY].device.type == "cpu"
    assert torch.equal(staged_gpu[V2_COUNTS_KEY], ref_t)


# ---------------------------------------------------------------------------
# 2. update_unified_ppo & _prepass_policy_dists: v2 attaches CPU counts, v1 omits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev_name", ["cpu", "cuda"])
def test_update_unified_ppo_v2_spy_all_forwards_and_v1_omits(dev_name: str) -> None:
    if dev_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for cuda branch")
    dev = torch.device(dev_name)
    n = 16
    batch, wires, privs = _make_ppo_batch(n, seed=202)
    pair_batch = {
        "dq": np.array([0.2, -0.3], dtype=np.float32),
        "wires_a": wires[:2].copy(),
        "wires_b": wires[2:4].copy(),
        "privs_a": privs[:2].copy(),
        "privs_b": privs[2:4].copy(),
        "t0_cv_targets": np.array([0.8, 1.1, 0.5], dtype=np.float32),
        "t0_all_wires": wires[4:7].copy(),
        "t0_all_privs": privs[4:7].copy(),
    }

    # --- V2 net + V2 ema_net + V2 kickstart_net ---
    torch.manual_seed(202)
    net_v2_base = build_unified_model(_tiny_v2_cfg()).to(dev)
    ema_v2_base = build_unified_model(_tiny_v2_cfg()).to(dev).eval()
    ks_v2_base = build_unified_model(_tiny_v2_cfg()).to(dev).eval()

    net_v2 = _ForwardSpy(net_v2_base, expect_v2=True)
    ema_v2 = _ForwardSpy(ema_v2_base, expect_v2=True)
    ks_v2 = _ForwardSpy(ks_v2_base, expect_v2=True)
    if dev.type == "cuda":
        # Force tail bucket padding inside _prepass_policy_dists on CUDA
        ema_v2_base._compiled_fns = {"blocks": ema_v2_base.encoder.run_blocks_and_norm}
        ema_v2_base._compiled_batch_sizes = {32}

    opt_v2 = HybridMuonAdam(net_v2_base, adam_lr=1e-4, muon_lr=1e-4, min_dim=64, device=dev)
    stats_v2 = update_unified_ppo(
        net_v2,  # type: ignore[arg-type]
        opt_v2,
        batch,
        device=dev,
        minibatch=6,
        grad_accum=2,
        epochs=1,
        ema_net=ema_v2,  # type: ignore[arg-type]
        ema_kl_coef=0.2,
        kickstart_net=ks_v2,  # type: ignore[arg-type]
        kickstart_coef=0.2,
        macro_pair_batch=pair_batch,
        macro_vine_pair_coef=0.1,
        macro_vine_t0_cv_v_coef=0.1,
        use_bf16=False,
        seed=202,
    )
    assert stats_v2["skip_nf"] == 0.0
    assert len(net_v2.calls) >= 4  # train minibatches + pair_dev + t0_cv_dev
    assert len(ema_v2.calls) >= 1
    assert len(ks_v2.calls) >= 1
    if dev.type == "cuda":
        assert ema_v2.calls[0]["batch_size"] == 32

    # --- Mixed: V2 net + V1 kickstart_net (common Stage-2 RL with v1 teacher kickstart) ---
    ks_v1_base = UnifiedNet(_tiny_v1_cfg()).to(dev).eval()
    net_v2.calls.clear()
    ks_v1 = _ForwardSpy(ks_v1_base, expect_v2=False)
    stats_mix = update_unified_ppo(
        net_v2,  # type: ignore[arg-type]
        opt_v2,
        batch,
        device=dev,
        minibatch=8,
        grad_accum=1,
        epochs=1,
        kickstart_net=ks_v1,  # type: ignore[arg-type]
        kickstart_coef=0.2,
        use_bf16=False,
        seed=203,
    )
    assert stats_mix["skip_nf"] == 0.0
    assert len(net_v2.calls) == 2
    assert len(ks_v1.calls) >= 1

    # --- V1 net + V1 ema_net + V1 kickstart_net: V2_COUNTS_KEY must be omitted ---
    net_v1_base = UnifiedNet(_tiny_v1_cfg()).to(dev)
    ema_v1_base = UnifiedNet(_tiny_v1_cfg()).to(dev).eval()
    ks_v1_b2 = UnifiedNet(_tiny_v1_cfg()).to(dev).eval()
    net_v1 = _ForwardSpy(net_v1_base, expect_v2=False)
    ema_v1 = _ForwardSpy(ema_v1_base, expect_v2=False)
    ks_v1_s2 = _ForwardSpy(ks_v1_b2, expect_v2=False)
    opt_v1 = HybridMuonAdam(net_v1_base, adam_lr=1e-4, muon_lr=1e-4, min_dim=64, device=dev)
    stats_v1 = update_unified_ppo(
        net_v1,  # type: ignore[arg-type]
        opt_v1,
        batch,
        device=dev,
        minibatch=8,
        grad_accum=1,
        epochs=1,
        ema_net=ema_v1,  # type: ignore[arg-type]
        ema_kl_coef=0.2,
        kickstart_net=ks_v1_s2,  # type: ignore[arg-type]
        kickstart_coef=0.2,
        use_bf16=False,
        seed=204,
    )
    assert stats_v1["skip_nf"] == 0.0
    assert len(net_v1.calls) == 2
    assert len(ema_v1.calls) >= 1
    assert len(ks_v1_s2.calls) >= 1


def test_prepass_policy_dists_gpu_resident_false_and_tail_pad() -> None:
    n = 11
    batch, _, _ = _make_ppo_batch(n, seed=205)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_v2_base = build_unified_model(_tiny_v2_cfg()).to(dev).eval()
    ref_v2 = _ForwardSpy(ref_v2_base, expect_v2=True)
    obs_keys = (
        "tok_ints",
        "tok_feats",
        "pool_ids",
        "pool_feats",
        "pool_counts",
        "cand_refs",
        "cand_feats",
        "cand_mask",
        "mode",
        "decision_type",
        "pw_ints",
        "pw_feats",
        "mv_ints",
        "mv_feats",
        "priv_feats",
    )
    int_keys = {"tok_ints", "pool_ids", "cand_refs", "mode", "decision_type", "pw_ints", "mv_ints"}
    nt_idx = np.array([1, 2, 4, 6, 7, 9, 10], dtype=np.int64)
    v2_cnts_np = compute_v2_counts_np(batch)

    if dev.type == "cuda":
        ref_v2_base._compiled_fns = {"blocks": ref_v2_base.encoder.run_blocks_and_norm}
        ref_v2_base._compiled_batch_sizes = {4, 8}

    p_out, lp_out = _prepass_policy_dists(
        ref_v2,
        batch,
        None,
        False,
        nt_idx,
        n,
        4,
        obs_keys,
        int_keys,
        dev,
        False,
        v2_counts_all_np=v2_cnts_np,
    )
    assert p_out.shape == (n, N_CANDS)
    assert torch.isfinite(lp_out).all()
    if dev.type == "cuda":
        # Chunk 0: 4 rows (exact infer_chunk), Chunk 1: 3 rows -> padded to tail_bkt=4
        assert [c["batch_size"] for c in ref_v2.calls] == [4, 4]
    else:
        assert [c["batch_size"] for c in ref_v2.calls] == [4, 3]


# ---------------------------------------------------------------------------
# 3. run_ppg_auxiliary_phase: v2 attaches CPU counts on anchor & aux minibatches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev_name", ["cpu", "cuda"])
@pytest.mark.parametrize("raw_wires", [False, True])
def test_run_ppg_auxiliary_phase_v2_and_v1_cpu_counts(dev_name: str, raw_wires: bool) -> None:
    if dev_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for cuda branch")
    dev = torch.device(dev_name)
    n = 14
    batch, wires, privs = _make_ppo_batch(n, seed=303)
    if raw_wires:
        buf = UnifiedAuxReplayBuffer(capacity=64)
        ep = {
            "wires": wires,
            "privs": privs,
            "actions": batch["actions"].tolist(),
            "log_probs": batch["old_log_probs"].tolist(),
            "values": [0.1] * n,
            "rewards": [0.05] * n,
            "acts": [1] * n,
            "floors": [2.0] * n,
            "hps": [70.0] * n,
            "max_hps": [80.0] * n,
            "mode": 1,
            "is_win": False,
            "last_battle_won": True,
            "final_hp": 70.0,
            "final_max_hp": 80.0,
            "final_floor": 3.0,
        }
        # Force all frames to be non-trivial macro frames for ingest
        batch_macro = dict(batch)
        batch_macro["decision_type"] = np.full((n,), 3, dtype=np.int32)
        batch_macro["cand_mask"] = batch["cand_mask"].copy()
        batch_macro["cand_mask"][:, :2] = 1.0
        ing = buf.ingest_episodes([ep], batch_macro, cur_step=5)
        assert ing == n
        replay_batch = buf.sample_batch(
            n, np.random.default_rng(303), int32_indices=(dev.type == "cuda"), cur_step=5, decode_obs=False
        )
    else:
        replay_batch = batch

    net_v2_base = build_unified_model(_tiny_v2_cfg()).to(dev)
    net_v2 = _ForwardSpy(net_v2_base, expect_v2=True)
    opt_v2 = HybridMuonAdam(net_v2_base, adam_lr=1e-4, muon_lr=1e-4, min_dim=64, device=dev)
    ppg_v2 = run_ppg_auxiliary_phase(
        net_v2,  # type: ignore[arg-type]
        opt_v2,
        replay_batch,
        dev,
        minibatch=5,
        grad_accum=2,
        aux_epochs=1,
        use_bf16=False,
        seed=303,
    )
    assert ppg_v2["skip_nf"] == 0.0
    anchor_calls = [c for c in net_v2.calls if not c["training"]]
    aux_calls = [c for c in net_v2.calls if c["training"]]
    assert len(anchor_calls) >= 1
    assert len(aux_calls) >= 2

    # V1 omits V2_COUNTS_KEY on both anchor & aux
    net_v1_base = UnifiedNet(_tiny_v1_cfg()).to(dev)
    net_v1 = _ForwardSpy(net_v1_base, expect_v2=False)
    opt_v1 = HybridMuonAdam(net_v1_base, adam_lr=1e-4, muon_lr=1e-4, min_dim=64, device=dev)
    ppg_v1 = run_ppg_auxiliary_phase(
        net_v1,  # type: ignore[arg-type]
        opt_v1,
        replay_batch,
        dev,
        minibatch=5,
        grad_accum=2,
        aux_epochs=1,
        use_bf16=False,
        seed=304,
    )
    assert ppg_v1["skip_nf"] == 0.0
    assert any(not c["training"] for c in net_v1.calls)
    assert any(c["training"] for c in net_v1.calls)


# ---------------------------------------------------------------------------
# 4. tools/distill_unified_v2: Stage 0 & Stage 1 v2 CPU counts + v1 omission
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev_name", ["cpu", "cuda"])
def test_distill_stage0_and_stage1_v2_cpu_counts_and_v1_omits(tmp_path: Path, dev_name: str) -> None:
    if dev_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for cuda branch")
    dev = torch.device(dev_name)

    # Stage 0 with V2 spy teacher (note wrapper without explicit arch_version, relies on cfg.arch_version="v2")
    teacher_v2_base = build_unified_model(_tiny_v2_cfg()).to(dev).eval()
    teacher_v2_spy = _ForwardSpy(teacher_v2_base, expect_v2=True)
    shard_dir_v2 = tmp_path / f"shards_v2_{dev_name}"
    distill_unified_v2.collect_teacher_distill_shards(
        teacher_v2_spy,
        shard_dir_v2,
        games=2,
        k_envs=2,
        seed=4041,
        ascension=0,
        shard_size=256,
        shard_format="pt",
        device=dev,
        rollout_temp=0.0,
        max_ep_decisions=16,
    )
    assert len(teacher_v2_spy.calls) > 0

    # Stage 0 with V1 teacher: must NOT attach V2_COUNTS_KEY
    teacher_v1_base = UnifiedNet(_tiny_v1_cfg()).to(dev).eval()
    teacher_v1_spy = _ForwardSpy(teacher_v1_base, expect_v2=False)
    shard_dir_v1 = tmp_path / f"shards_v1_{dev_name}"
    distill_unified_v2.collect_teacher_distill_shards(
        teacher_v1_spy,
        shard_dir_v1,
        games=2,
        k_envs=2,
        seed=4041,
        ascension=0,
        shard_size=256,
        shard_format="pt",
        device=dev,
        rollout_temp=0.0,
        max_ep_decisions=16,
    )
    assert len(teacher_v1_spy.calls) > 0

    data, _ = distill_unified_v2.load_distill_shards(shard_dir_v2)
    n_rows = int(data["wires"].shape[0])
    assert n_rows >= 4

    # Direct _stage_distill_minibatch check (with and without PinnedWireStaging)
    idx = np.arange(min(6, n_rows), dtype=np.int64)
    st = PinnedWireStaging(len(idx), dev, include_priv=True) if dev.type == "cuda" else None
    mb_off, _ = distill_unified_v2._stage_distill_minibatch(data, idx, dev, st, attach_v2_counts=False)
    assert V2_COUNTS_KEY not in mb_off
    mb_on, _ = distill_unified_v2._stage_distill_minibatch(data, idx, dev, st, attach_v2_counts=True)
    _assert_v2_counts_contract(mb_on, expected_rows=len(idx))

    # Stage 1 distill_v2_epoch & evaluate_distill_v2 on V2 spy student
    student_v2_base = build_unified_model(_tiny_v2_cfg()).to(dev)
    student_v2_spy = _ForwardSpy(student_v2_base, expect_v2=True)
    opt_v2 = HybridMuonAdam(student_v2_base, adam_lr=1e-4, muon_lr=1e-4, min_dim=64, device=dev)
    ep_m = distill_unified_v2.distill_v2_epoch(
        student_v2_spy,
        opt_v2,
        data,
        device=dev,
        minibatch=4,
        grad_accum=2,
        use_bf16=False,
    )
    assert ep_m["skip_nf"] == 0.0
    assert any(c["training"] for c in student_v2_spy.calls)

    student_v2_spy.calls.clear()
    eval_m = distill_unified_v2.evaluate_distill_v2(
        student_v2_spy,
        data,
        device=dev,
        minibatch=4,
        use_bf16=False,
    )
    assert np.isfinite(eval_m["loss"])
    assert any(not c["training"] for c in student_v2_spy.calls)

    # Stage 1 distill_v2_epoch & evaluate_distill_v2 on V1 spy student: must omit V2_COUNTS_KEY
    student_v1_base = UnifiedNet(_tiny_v1_cfg()).to(dev)
    student_v1_spy = _ForwardSpy(student_v1_base, expect_v2=False)
    opt_v1 = HybridMuonAdam(student_v1_base, adam_lr=1e-4, muon_lr=1e-4, min_dim=64, device=dev)
    ep_m_v1 = distill_unified_v2.distill_v2_epoch(
        student_v1_spy,
        opt_v1,
        data,
        device=dev,
        minibatch=4,
        grad_accum=2,
        use_bf16=False,
    )
    assert ep_m_v1["skip_nf"] == 0.0
    assert any(c["training"] for c in student_v1_spy.calls)

    student_v1_spy.calls.clear()
    distill_unified_v2.evaluate_distill_v2(
        student_v1_spy,
        data,
        device=dev,
        minibatch=4,
        use_bf16=False,
    )
    assert any(not c["training"] for c in student_v1_spy.calls)
