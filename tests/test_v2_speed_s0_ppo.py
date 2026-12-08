"""Unit tests for Wave S0 Track S0-A speed & gradient-equivalence optimizations."""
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

from slay_next.models.unified_net import N_CANDS, PRIV_DIM, UnifiedConfig, UnifiedNet  # noqa: E402
from slay_next.training.macro_replay import UnifiedAuxReplayBuffer, run_ppg_auxiliary_phase  # noqa: E402
from slay_next.training.muon import HybridMuonAdam  # noqa: E402
from slay_next.training.unified_ppo import (  # noqa: E402
    UNIFIED_WIRE_BYTES,
    _WIRE_DTYPE,
    _ppo_loss_core,
    _prepass_policy_dists,
    _window_denoms,
    decode_wire_contiguous,
    update_unified_ppo,
)


def _make_wires_and_privs(
    n: int,
    *,
    seed: int = 202612,
    dec_pattern: list[int] | None = None,
    cand_counts: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = np.zeros((n,), dtype=_WIRE_DTYPE)
    for i in range(n):
        dec_i = dec_pattern[i % len(dec_pattern)] if dec_pattern else (0 if i % 3 == 0 else (3 if i % 3 == 1 else 5))
        n_c = cand_counts[i % len(cand_counts)] if cand_counts else (1 if i % 5 == 0 else 3)
        w[i]["tok_ints"][0] = [1, 744, 0, 0]
        w[i]["tok_ints"][1] = [2, 0, 0, 0]
        w[i]["tok_ints"][2] = [3, 10 + (i % 5), 0, 0]
        w[i]["tok_ints"][12] = [4, 380, 0, 0]
        w[i]["tok_feats"][0, 0] = float(rng.uniform(0.3, 1.0))
        w[i]["tok_feats"][0, 25] = float(1 + (i % 4)) / 4.0
        w[i]["tok_feats"][1, 16] = float((i * 5) % 21) / 20.0
        n_d = 1 + (i % 6)
        w[i]["pool_ids"][3, :n_d] = rng.integers(1, 200, size=n_d)
        w[i]["pool_counts"][3] = float(n_d)
        for c in range(n_c):
            w[i]["cand_refs"][c] = [c, 2, 12 if dec_i == 0 else -1, 10 + ((i + c) % 5)]
            w[i]["cand_feats"][c, 0] = float(rng.uniform(-0.5, 0.5))
            w[i]["cand_mask"][c] = 1.0
        w[i]["mode_decision"] = [1, dec_i]
    wires_u8 = w.view(np.uint8).reshape(n, UNIFIED_WIRE_BYTES).copy()
    privs = rng.normal(0.0, 0.25, size=(n, PRIV_DIM)).astype(np.float32)
    return wires_u8, privs


def _make_train_batch(
    n: int,
    *,
    seed: int = 202612,
    dec_pattern: list[int] | None = None,
    cand_counts: list[int] | None = None,
    has_tree_pi: np.ndarray | None = None,
    is_reanalyze: np.ndarray | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    w, privs = _make_wires_and_privs(n, seed=seed, dec_pattern=dec_pattern, cand_counts=cand_counts)
    dec = decode_wire_contiguous(w, n, privs=privs, copy=True, int32_indices=False)

    actions = np.zeros((n,), dtype=np.int64)
    for i in range(n):
        valid = np.flatnonzero(dec["cand_mask"][i] >= 0.5)
        actions[i] = int(valid[i % len(valid)]) if valid.size > 0 else 0

    tree_pis = np.zeros((n, N_CANDS), dtype=np.float32)
    for i in range(n):
        valid = np.flatnonzero(dec["cand_mask"][i] >= 0.5)
        if valid.size > 0:
            p = rng.dirichlet(np.ones((valid.size,), dtype=np.float64)).astype(np.float32)
            tree_pis[i, valid] = p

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
        "has_tree_pi": (
            has_tree_pi.astype(np.float32) if has_tree_pi is not None else np.zeros((n,), dtype=np.float32)
        ),
        "is_reanalyze": (
            is_reanalyze.astype(np.float32) if is_reanalyze is not None else np.zeros((n,), dtype=np.float32)
        ),
    }
    return batch


def _naive_ingest_episodes_ref(
    buf: UnifiedAuxReplayBuffer,
    episodes: list[dict[str, Any]],
    train_batch: dict[str, np.ndarray],
    *,
    cur_step: int = 0,
) -> int:
    raw_wire_chunks: list[np.ndarray] = []
    for ep in episodes:
        w = ep["wires"]
        if isinstance(w, np.ndarray):
            t_len = int(w.shape[0])
            if t_len == 0:
                continue
            raw_wire_chunks.append(np.ascontiguousarray(w, dtype=np.uint8))
        else:
            t_len = len(w)
            if t_len == 0:
                continue
            raw_wire_chunks.append(
                np.frombuffer(b"".join(bytes(x) for x in w), dtype=np.uint8).reshape(t_len, UNIFIED_WIRE_BYTES)
            )
    if not raw_wire_chunks:
        return 0
    wires_all = np.concatenate(raw_wire_chunks, axis=0)
    n = int(wires_all.shape[0])
    if n != len(train_batch["actions"]):
        return 0
    dec = train_batch["decision_type"]
    cand_cnt = (train_batch["cand_mask"] >= 0.5).sum(axis=1)
    sel = np.flatnonzero((dec != 0) & (dec != 8) & (cand_cnt > 1))
    m = int(sel.size)
    if m == 0:
        return 0
    if m >= buf.capacity:
        sel = sel[-buf.capacity :]
        m = buf.capacity
        buf.write_pos = 0
    first = min(m, buf.capacity - buf.write_pos)
    second = m - first
    dst_slices = [(buf.write_pos, buf.write_pos + first, 0, first)]
    if second > 0:
        dst_slices.append((0, second, first, m))
    step_i = int(cur_step)
    for d0, d1, s0, s1 in dst_slices:
        idx = sel[s0:s1]
        buf.wires[d0:d1] = wires_all[idx]
        buf.privs[d0:d1] = train_batch["priv_feats"][idx]
        buf.actions[d0:d1] = train_batch["actions"][idx]
        buf.returns[d0:d1] = train_batch["returns"][idx]
        buf.aux_targets[d0:d1] = train_batch["aux_targets"][idx]
        buf.fh_targets[d0:d1] = train_batch["fh_targets"][idx]
        buf.factored_targets[d0:d1] = train_batch["factored_targets"][idx]
        buf.has_factored[d0:d1] = train_batch["has_factored"][idx]
        buf.tree_pis[d0:d1] = train_batch["tree_pis"][idx]
        buf.has_tree_pi[d0:d1] = train_batch["has_tree_pi"][idx]
        buf.entry_step[d0:d1] = step_i
    buf.write_pos = (buf.write_pos + m) % buf.capacity
    buf.size = min(buf.capacity, buf.size + m)
    buf.total_ingested += m
    return m


# ---------------------------------------------------------------------------
# 1. run_ppg_auxiliary_phase anchor chunk cap: max(minibatch, 512)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "minibatch", "expected_cap"),
    [
        (1024, 256, 512),
        (1500, 768, 768),
    ],
)
def test_ppg_anchor_chunk_respects_max_minibatch_512(n: int, minibatch: int, expected_cap: int) -> None:
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")
    net = UnifiedNet(cfg)
    opt = HybridMuonAdam(net, adam_lr=1e-4, muon_lr=1e-4, min_dim=64, device=torch.device("cpu"))
    batch = _make_train_batch(n, seed=101, dec_pattern=[3, 5], cand_counts=[3, 4])

    anchor_chunks: list[int] = []
    orig_forward = net.forward

    def hooked_forward(mb: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        if not net.training:
            anchor_chunks.append(int(mb["cand_mask"].shape[0]))
        return orig_forward(mb, *args, **kwargs)

    net.forward = hooked_forward  # type: ignore[method-assign]
    run_ppg_auxiliary_phase(
        net,
        opt,
        batch,
        torch.device("cpu"),
        minibatch=minibatch,
        grad_accum=1,
        aux_epochs=1,
        use_bf16=False,
        seed=7,
    )
    assert anchor_chunks, "anchor pass should invoke net.forward in eval mode"
    assert max(anchor_chunks) <= expected_cap
    assert anchor_chunks[0] == expected_cap


# ---------------------------------------------------------------------------
# 2. UnifiedAuxReplayBuffer.ingest_episodes bit-identical & zero unselected copy
# ---------------------------------------------------------------------------


def test_ingest_episodes_bit_identical_and_skips_unselected_frames() -> None:
    buf_new = UnifiedAuxReplayBuffer(capacity=256)
    buf_ref = UnifiedAuxReplayBuffer(capacity=256)

    # First batch: mix of empty episodes, ndarray episodes (non-contiguous slice), and bytes-list episodes
    lens1 = [0, 37, 0, 29, 41, 19]
    total1 = sum(lens1)
    tb1 = _make_train_batch(total1, seed=202, dec_pattern=[0, 1, 3, 8, 5], cand_counts=[1, 2, 1, 4])
    w_raw1, _ = _make_wires_and_privs(total1, seed=202, dec_pattern=[0, 1, 3, 8, 5], cand_counts=[1, 2, 1, 4])

    class _StrictSelectedSeq:
        """Sequence wrapper asserting unselected frame indices are never accessed."""

        def __init__(self, rows: list[bytes], allowed: set[int]) -> None:
            self._rows = rows
            self._allowed = allowed

        def __len__(self) -> int:
            return len(self._rows)

        def __getitem__(self, idx: int) -> bytes:
            assert idx in self._allowed, f"Unselected frame {idx} was accessed!"
            return self._rows[idx]

    dec1 = tb1["decision_type"]
    cc1 = (tb1["cand_mask"] >= 0.5).sum(axis=1)
    sel1_global = set(np.flatnonzero((dec1 != 0) & (dec1 != 8) & (cc1 > 1)).tolist())

    eps_new: list[dict[str, Any]] = []
    eps_ref: list[dict[str, Any]] = []
    offset = 0
    for ei, tl in enumerate(lens1):
        sl = w_raw1[offset : offset + tl]
        if tl == 0:
            eps_new.append({"wires": np.empty((0, UNIFIED_WIRE_BYTES), dtype=np.uint8)})
            eps_ref.append({"wires": []})
        elif ei % 2 == 1:
            # Non-contiguous strided ndarray (tests ndarray indexing without full ascontiguousarray)
            pad_sl = np.empty((tl * 2, UNIFIED_WIRE_BYTES), dtype=np.uint8)
            pad_sl[::2] = sl
            eps_new.append({"wires": pad_sl[::2]})
            eps_ref.append({"wires": sl.copy()})
        else:
            rows_bytes = [bytes(sl[j]) for j in range(tl)]
            allowed_local = {g - offset for g in sel1_global if offset <= g < offset + tl}
            eps_new.append({"wires": _StrictSelectedSeq(rows_bytes, allowed_local)})
            eps_ref.append({"wires": rows_bytes})
        offset += tl

    m_new = buf_new.ingest_episodes(eps_new, tb1, cur_step=11)
    m_ref = _naive_ingest_episodes_ref(buf_ref, eps_ref, tb1, cur_step=11)
    assert m_new == m_ref and m_new > 0

    # Second batch: force wrap-around across capacity=256
    tb2 = _make_train_batch(310, seed=203, dec_pattern=[3, 5, 0], cand_counts=[2, 3, 1])
    w_raw2, _ = _make_wires_and_privs(310, seed=203, dec_pattern=[3, 5, 0], cand_counts=[2, 3, 1])
    ep2_a = {"wires": w_raw2[:170]}
    ep2_b = {"wires": [w_raw2[j].copy() for j in range(170, 310)]}
    m2_new = buf_new.ingest_episodes([ep2_a, ep2_b], tb2, cur_step=22)
    m2_ref = _naive_ingest_episodes_ref(buf_ref, [ep2_a, ep2_b], tb2, cur_step=22)
    assert m2_new == m2_ref and m2_new > 0

    # Third batch: overflow m >= capacity=256 in a single call
    tb3 = _make_train_batch(300, seed=204, dec_pattern=[3, 5], cand_counts=[3, 4])
    w_raw3, _ = _make_wires_and_privs(300, seed=204, dec_pattern=[3, 5], cand_counts=[3, 4])
    m3_new = buf_new.ingest_episodes([{"wires": w_raw3}], tb3, cur_step=33)
    m3_ref = _naive_ingest_episodes_ref(buf_ref, [{"wires": w_raw3}], tb3, cur_step=33)
    assert m3_new == m3_ref == 256

    # Mismatched length & empty episodes guards
    assert buf_new.ingest_episodes([{"wires": np.empty((0, UNIFIED_WIRE_BYTES), dtype=np.uint8)}], tb1) == 0
    assert buf_new.ingest_episodes([{"wires": w_raw1[:5]}], tb1) == 0

    assert buf_new.size == buf_ref.size == 256
    assert buf_new.write_pos == buf_ref.write_pos
    assert buf_new.total_ingested == buf_ref.total_ingested
    for attr in (
        "wires",
        "privs",
        "actions",
        "returns",
        "aux_targets",
        "fh_targets",
        "factored_targets",
        "has_factored",
        "tree_pis",
        "has_tree_pi",
        "entry_step",
    ):
        assert np.array_equal(getattr(buf_new, attr), getattr(buf_ref, attr)), f"Mismatch on {attr}"


# ---------------------------------------------------------------------------
# 3. _window_denoms + Reanalyze & PPG unchoke_teacher_bc gradient equivalence
# ---------------------------------------------------------------------------


def test_window_denoms_handles_drop_last_and_partial_tail() -> None:
    perm = np.arange(10, dtype=np.int64)
    mask = np.array([1, 0, 1, 0, 1, 1, 0, 0, 1, 1], dtype=np.float32) > 0.5
    # drop_last: n=10, mb_size=3 -> n_mbs=3 (uses indices 0..8, drops index 9)
    d_drop = _window_denoms(perm, mb_size=3, accum=2, mask_np=mask, n_mbs=3, floor=2.0)
    # Window 0: indices 0..5 -> mask sum = 4; Window 1: indices 6..8 -> mask sum = 1 -> floored to 2.0
    assert d_drop == [4.0, 2.0]
    # no drop_last: n_mbs=4 -> includes index 9 -> Window 1 indices 6..9 -> mask sum = 2.0
    d_keep = _window_denoms(perm, mb_size=3, accum=2, mask_np=mask, n_mbs=4, floor=2.0)
    assert d_keep == [4.0, 2.0]
    d_keep_zero_floor = _window_denoms(perm, mb_size=3, accum=2, mask_np=mask, n_mbs=4, floor=0.0)
    assert d_keep_zero_floor == [4.0, 2.0]


def test_ppo_reanalyze_window_normalization_gradient_equivalence() -> None:
    n = 64
    # Uneven counts across 8-chunk splits: window 0 has 0 active rows in some chunks, window 1 has 0 active rows total
    has_tree = np.zeros((n,), dtype=np.float32)
    is_re = np.zeros((n,), dtype=np.float32)
    # Place active reanalyze frames sparsely at arbitrary positions
    rng_mask = np.random.default_rng(77)
    perm_expected = rng_mask.permutation(n)
    # Window 0 (rows 0..31 in perm): put 13 active frames unevenly across the 4 chunks of 8
    active_in_w0 = np.concatenate([perm_expected[0:2], perm_expected[8:14], perm_expected[25:30]])
    has_tree[active_in_w0] = 1.0
    is_re[active_in_w0] = 1.0
    # Add some is_reanalyze=1 but has_tree=0 in window 1 to test empty-active window
    is_re[perm_expected[32:40]] = 1.0

    batch = _make_train_batch(
        n,
        seed=301,
        dec_pattern=[0, 3, 5],
        cand_counts=[3, 4],
        has_tree_pi=has_tree,
        is_reanalyze=is_re,
    )
    # Isolate reanalyze_loss only by setting all other loss coefs to 0 and clip_eps=0 / adv=0
    batch["advantages"][:] = 0.0

    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")
    net_full = UnifiedNet(cfg)
    net_split = UnifiedNet(cfg)
    net_split.load_state_dict(net_full.state_dict())

    def _run_and_capture_grads(net: UnifiedNet, mb: int, accum: int) -> list[dict[str, torch.Tensor]]:
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        captured: list[dict[str, torch.Tensor]] = []
        orig_step = opt.step

        def hook_step(*args: Any, **kwargs: Any) -> Any:
            captured.append(
                {
                    name: p.grad.detach().clone()
                    for name, p in net.named_parameters()
                    if p.grad is not None
                }
            )
            return orig_step(*args, **kwargs)

        opt.step = hook_step  # type: ignore[method-assign]
        update_unified_ppo(
            net,
            opt,
            batch,
            device=torch.device("cpu"),
            minibatch=mb,
            grad_accum=accum,
            epochs=1,
            vf_coef=0.0,
            hl_coef=0.0,
            aux_coef=0.0,
            fh_coef=0.0,
            ent_coef_combat=0.0,
            ent_coef_macro=0.0,
            ema_kl_coef=0.0,
            tree_distill_coef=0.0,
            factored_coef=0.0,
            reanalyze_kl_coef=0.5,
            max_grad_norm=1e6,
            use_bf16=False,
            seed=77,
        )
        return captured

    grads_full = _run_and_capture_grads(net_full, mb=32, accum=1)
    grads_split = _run_and_capture_grads(net_split, mb=8, accum=4)
    assert len(grads_full) == len(grads_split) == 2

    # Window 1 had zero active reanalyze frames => zero policy gradients
    for gf, gs in zip(grads_full, grads_split):
        assert set(gf.keys()) == set(gs.keys())
        for name in gf:
            max_diff = (gf[name] - gs[name]).abs().max().item()
            assert max_diff < 1e-5, f"Reanalyze grad mismatch on {name}: max_diff={max_diff}"


def test_ppg_unchoke_teacher_bc_window_normalization_gradient_equivalence() -> None:
    n = 64
    rng_mask = np.random.default_rng(88)
    perm_expected = rng_mask.permutation(n)
    has_tree = np.zeros((n,), dtype=np.float32)
    # Uneven teacher frames across window 0 (11 frames) and window 1 (0 frames)
    active_w0 = np.concatenate([perm_expected[0:1], perm_expected[10:15], perm_expected[24:29]])
    has_tree[active_w0] = 1.0

    batch = _make_train_batch(n, seed=302, dec_pattern=[3, 5], cand_counts=[3, 4], has_tree_pi=has_tree)
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")
    net_full = UnifiedNet(cfg)
    net_split = UnifiedNet(cfg)
    net_split.load_state_dict(net_full.state_dict())

    def _run_ppg_capture(net: UnifiedNet, mb: int, accum: int) -> list[dict[str, torch.Tensor]]:
        opt = torch.optim.SGD(net.parameters(), lr=0.1)
        captured: list[dict[str, torch.Tensor]] = []
        orig_step = opt.step

        def hook_step(*args: Any, **kwargs: Any) -> Any:
            captured.append(
                {
                    name: p.grad.detach().clone()
                    for name, p in net.named_parameters()
                    if p.grad is not None
                }
            )
            return orig_step(*args, **kwargs)

        opt.step = hook_step  # type: ignore[method-assign]
        run_ppg_auxiliary_phase(
            net,
            opt,
            batch,
            torch.device("cpu"),
            minibatch=mb,
            grad_accum=accum,
            aux_epochs=1,
            vf_coef=0.0,
            hl_coef=0.0,
            aux_coef=0.0,
            fh_coef=0.0,
            factored_coef=0.0,
            bc_coef=0.0,
            tree_distill_coef=1.0,
            unchoke_teacher_bc=True,
            max_grad_norm=1e6,
            use_bf16=False,
            seed=88,
        )
        return captured

    grads_full = _run_ppg_capture(net_full, mb=32, accum=1)
    grads_split = _run_ppg_capture(net_split, mb=8, accum=4)
    assert len(grads_full) == len(grads_split) == 2

    for gf, gs in zip(grads_full, grads_split):
        assert set(gf.keys()) == set(gs.keys())
        for name in gf:
            max_diff = (gf[name] - gs[name]).abs().max().item()
            assert max_diff < 1e-5, f"PPG tree_loss grad mismatch on {name}: max_diff={max_diff}"


# ---------------------------------------------------------------------------
# 4. ema_net + kickstart_net skip optimization equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mask_trivial_policy", [True, False])
def test_ema_and_kickstart_skip_equivalence(mask_trivial_policy: bool) -> None:
    n = 24
    # Include cand_count=0, cand_count=1, cand_count=3, and is_reanalyze in {0, 1}
    has_tree = np.array([1.0 if i % 4 == 0 else 0.0 for i in range(n)], dtype=np.float32)
    is_re = np.array([1.0 if i % 3 == 0 else 0.0 for i in range(n)], dtype=np.float32)
    batch = _make_train_batch(
        n,
        seed=401,
        dec_pattern=[0, 3, 5],
        cand_counts=[0, 1, 3, 4],
        has_tree_pi=has_tree,
        is_reanalyze=is_re,
    )

    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")
    torch.manual_seed(401)
    net_a = UnifiedNet(cfg)
    net_b = UnifiedNet(cfg)
    net_b.load_state_dict(net_a.state_dict())
    ema_net = UnifiedNet(cfg)
    ks_net = UnifiedNet(cfg)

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
    pub_obs_keys = tuple(k for k in obs_keys if k != "priv_feats")
    int_keys = {"tok_ints", "pool_ids", "cand_refs", "mode", "decision_type", "pw_ints", "mv_ints"}

    cand_cnt_np = (batch["cand_mask"] >= 0.5).sum(axis=1)
    nt_idx_np = np.flatnonzero((cand_cnt_np > 1) & (is_re < 0.5)).astype(np.int64)
    all_idx_np = np.arange(n, dtype=np.int64)
    dev = torch.device("cpu")

    # Skipped prepass vs full unskipped prepass
    ema_p_skip, ema_lp_skip = _prepass_policy_dists(
        ema_net, batch, None, False, nt_idx_np, n, 8, obs_keys, int_keys, dev, False
    )
    ema_p_full, ema_lp_full = _prepass_policy_dists(
        ema_net, batch, None, False, all_idx_np, n, 8, obs_keys, int_keys, dev, False
    )
    ks_p_skip, ks_lp_skip = _prepass_policy_dists(
        ks_net, batch, None, False, nt_idx_np, n, 8, pub_obs_keys, int_keys, dev, False
    )
    ks_p_full, ks_lp_full = _prepass_policy_dists(
        ks_net, batch, None, False, all_idx_np, n, 8, pub_obs_keys, int_keys, dev, False
    )

    assert torch.isfinite(ema_p_skip).all() and torch.isfinite(ema_lp_skip).all()
    assert torch.isfinite(ks_p_skip).all() and torch.isfinite(ks_lp_skip).all()

    edges = torch.linspace(-1.5, 3.5, 52)
    mb_t = {k: torch.from_numpy(batch[k]) for k in obs_keys}

    def _eval_loss_and_grads(
        net: UnifiedNet,
        ema_p: torch.Tensor,
        ema_lp: torch.Tensor,
        ks_p: torch.Tensor,
        ks_lp: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        net.zero_grad(set_to_none=True)
        out = net(mb_t, hl_detach=True, use_priv=True)
        res = _ppo_loss_core(
            out["logits"],
            out["v_priv_scalar"],
            out["v_priv"].detach(),
            out["v_pub_scalar"],
            out["v_pub"],
            out["priv_hl_logits"],
            out["pub_hl_logits"],
            out["aux"],
            out["fh"],
            out.get("factored_macro"),
            torch.from_numpy(batch["actions"]),
            torch.from_numpy(batch["old_log_probs"]),
            torch.from_numpy(batch["advantages"]),
            torch.from_numpy(batch["returns"]),
            torch.from_numpy(batch["pub_returns"]),
            torch.from_numpy(batch["aux_targets"]),
            torch.from_numpy(batch["fh_targets"]),
            mb_t["cand_mask"],
            mb_t["decision_type"],
            ema_p,
            ema_lp,
            torch.from_numpy(batch["tree_pis"]),
            torch.from_numpy(batch["has_tree_pi"]),
            None,
            None,
            edges, 0.25, -1.5, 3.5,
            edges, 0.25, -1.5, 3.5,
            edges, 0.25, -1.5, 3.5,
            edges, 0.25, -1.5, 3.5,
            0.2, 0.5, 0.0, 0.1, 0.0, 0.25,
            torch.tensor(0.01),
            torch.tensor(0.02),
            0.25,
            0.0,
            0.0,
            mask_trivial_policy,
            True,
            mb_t["mode"],
            ks_p_mb=ks_p,
            ks_lp_mb=ks_lp,
            act_lvl_t=torch.ones((n,), dtype=torch.int32),
            kickstart_coef=0.3,
            kickstart_act1_mult=2.0,
            is_reanalyze_t=torch.from_numpy(is_re),
            reanalyze_kl_coef=0.2,
        )
        loss = res[0]
        loss.backward()
        grads = {name: p.grad.detach().clone() for name, p in net.named_parameters() if p.grad is not None}
        return loss.detach(), grads

    loss_skip, grads_skip = _eval_loss_and_grads(net_a, ema_p_skip, ema_lp_skip, ks_p_skip, ks_lp_skip)
    loss_full, grads_full = _eval_loss_and_grads(net_b, ema_p_full, ema_lp_full, ks_p_full, ks_lp_full)

    assert torch.isfinite(loss_skip)
    assert abs(float(loss_skip.item()) - float(loss_full.item())) < 1e-6
    assert set(grads_skip.keys()) == set(grads_full.keys())
    for name in grads_skip:
        max_diff = (grads_skip[name] - grads_full[name]).abs().max().item()
        assert max_diff < 1e-6, f"Grad mismatch on {name} (mask_trivial={mask_trivial_policy}): {max_diff}"


def test_ema_and_kickstart_100pct_skipped_calls_zero_times() -> None:
    n = 12
    # Every row is either cand_count <= 1 or is_reanalyze == 1
    is_re = np.array([1.0 if i % 2 == 0 else 0.0 for i in range(n)], dtype=np.float32)
    cand_cnts = [3 if i % 2 == 0 else 1 for i in range(n)]
    batch = _make_train_batch(n, seed=402, dec_pattern=[0, 3], cand_counts=cand_cnts, is_reanalyze=is_re)
    # Force exact cand_counts per row (even=3 with is_re=1, odd=1 with is_re=0)
    batch["cand_mask"][:] = 0.0
    for i in range(n):
        c_k = 3 if i % 2 == 0 else 1
        batch["cand_mask"][i, :c_k] = 1.0

    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")
    net = UnifiedNet(cfg)
    ema_net = UnifiedNet(cfg)
    ks_net = UnifiedNet(cfg)

    ema_calls = 0
    ks_calls = 0
    orig_ema = ema_net.forward
    orig_ks = ks_net.forward

    def count_ema(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal ema_calls
        ema_calls += 1
        return orig_ema(*args, **kwargs)

    def count_ks(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal ks_calls
        ks_calls += 1
        return orig_ks(*args, **kwargs)

    ema_net.forward = count_ema  # type: ignore[method-assign]
    ks_net.forward = count_ks  # type: ignore[method-assign]

    opt = HybridMuonAdam(net, adam_lr=1e-4, muon_lr=1e-4, min_dim=64, device=torch.device("cpu"))
    stats = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=6,
        grad_accum=1,
        epochs=1,
        ema_net=ema_net,
        ema_kl_coef=0.25,
        kickstart_net=ks_net,
        kickstart_coef=0.3,
        use_bf16=False,
        seed=402,
    )
    assert ema_calls == 0
    assert ks_calls == 0
    assert np.isfinite(stats["ema_kl"])
    assert np.isfinite(stats["kickstart_kl"])
    assert stats["ema_kl"] == 0.0
    assert stats["kickstart_kl"] == 0.0


def test_ema_and_kickstart_e2e_update_and_cuda_tail_padding() -> None:
    n = 16
    is_re = np.array([1.0 if i % 4 == 0 else 0.0 for i in range(n)], dtype=np.float32)
    batch = _make_train_batch(n, seed=404, dec_pattern=[0, 3], cand_counts=[1, 3, 4], is_reanalyze=is_re)
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")

    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))

    for dev in devs:
        net = UnifiedNet(cfg).to(dev)
        ema_net = UnifiedNet(cfg).to(dev)
        ks_net = UnifiedNet(cfg).to(dev)
        seen_ema_bs: list[int] = []
        orig_ema = ema_net.forward

        def rec_ema(mb: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
            seen_ema_bs.append(int(mb["cand_mask"].shape[0]))
            return orig_ema(mb, *args, **kwargs)

        ema_net.forward = rec_ema  # type: ignore[method-assign]
        if dev.type == "cuda":
            # Simulate compiled bucket padding in _prepass_policy_dists on CUDA
            ema_net._compiled_fns = {"blocks": ema_net._run_blocks_and_norm}  # type: ignore[attr-defined]
            ema_net._compiled_batch_sizes = (512,)  # type: ignore[attr-defined]

        opt = HybridMuonAdam(net, adam_lr=1e-4, muon_lr=1e-4, min_dim=64, device=dev)
        stats = update_unified_ppo(
            net,
            opt,
            batch,
            device=dev,
            minibatch=8,
            grad_accum=1,
            epochs=1,
            ema_net=ema_net,
            ema_kl_coef=0.25,
            kickstart_net=ks_net,
            kickstart_coef=0.3,
            use_bf16=False,
            seed=404,
        )
        assert stats["skip_nf"] == 0.0
        assert np.isfinite(stats["ema_kl"]) and np.isfinite(stats["kickstart_kl"])
        if dev.type == "cuda":
            assert seen_ema_bs == [512]
        else:
            # 16 rows: cand_counts=[1, 3, 4, 1, 3, 4, ...] & is_re=[1,0,0,0, 1,0,0,0, ...]
            assert seen_ema_bs and seen_ema_bs[0] < n


def test_prepass_blocks_ready_tail_padding_and_gpu_resident_false() -> None:
    n = 10
    batch = _make_train_batch(n, seed=403, dec_pattern=[0, 3], cand_counts=[3, 4])
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")
    ref_net = UnifiedNet(cfg)
    seen_batch_sizes: list[int] = []
    orig_fwd = ref_net.forward

    def hook_fwd(mb: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        seen_batch_sizes.append(int(mb["cand_mask"].shape[0]))
        return orig_fwd(mb, *args, **kwargs)

    ref_net.forward = hook_fwd  # type: ignore[method-assign]
    # Simulate compiled blocks metadata on a mock CUDA-like path or direct unit test on CPU?
    # Note blocks_ready checks device.type == "cuda"; test CPU non-padded + CUDA padded if available.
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
    nt_idx = np.array([1, 3, 5, 7, 9], dtype=np.int64)
    p_cpu, lp_cpu = _prepass_policy_dists(
        ref_net, batch, None, False, nt_idx, n, 4, obs_keys, int_keys, torch.device("cpu"), False
    )
    assert seen_batch_sizes == [4, 1]
    assert torch.all(p_cpu[[0, 2, 4, 6, 8]] == 0.0)
    assert torch.all(p_cpu[nt_idx].sum(dim=-1) > 0.999)
    assert torch.isfinite(lp_cpu).all()


# ---------------------------------------------------------------------------
# 5. disp_ratio streaming pinned-CPU implementation vs naive FP32 reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev_name", ["cpu", "cuda"])
def test_disp_ratio_matches_naive_fp32_foreach_sub_reference(dev_name: str) -> None:
    if dev_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for cuda branch")
    n = 32
    batch = _make_train_batch(n, seed=501, dec_pattern=[0, 3, 5], cand_counts=[3, 4])
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")
    dev = torch.device(dev_name)
    net = UnifiedNet(cfg).to(dev)
    opt = HybridMuonAdam(net, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=dev)

    tracked_params = [p for _, p in net.named_parameters() if p.requires_grad]
    ref_init = [p.detach().float().clone() for p in tracked_params]
    ref_prev = [p.detach().float().clone() for p in tracked_params]
    ref_sum_step_norms = 0.0

    orig_step = opt.step

    def record_after_step(*args: Any, **kwargs: Any) -> Any:
        nonlocal ref_sum_step_norms
        out = orig_step(*args, **kwargs)
        with torch.no_grad():
            cur = [p.detach().float() for p in tracked_params]
            diffs = torch._foreach_sub(cur, ref_prev)
            norms = torch._foreach_norm(diffs, 2)
            ref_sum_step_norms += float(torch.linalg.vector_norm(torch.stack(norms)).item())
            for rp, c in zip(ref_prev, cur):
                rp.copy_(c)
        return out

    opt.step = record_after_step  # type: ignore[method-assign]
    stats = update_unified_ppo(
        net,
        opt,
        batch,
        device=dev,
        minibatch=8,
        grad_accum=2,
        epochs=2,
        use_bf16=(dev.type == "cuda"),
        seed=501,
    )
    assert stats["skip_nf"] == 0.0
    assert stats["steps"] == 4.0

    with torch.no_grad():
        init_diffs = torch._foreach_sub(ref_prev, ref_init)
        init_norms = torch._foreach_norm(init_diffs, 2)
        ref_step_disp = float(torch.linalg.vector_norm(torch.stack(init_norms)).item())
    ref_disp_ratio = ref_step_disp / max(1e-12, ref_sum_step_norms)

    assert stats["sum_step_norms"] > 0.0 and stats["step_disp"] > 0.0
    assert abs(stats["sum_step_norms"] - ref_sum_step_norms) / ref_sum_step_norms < 1e-5
    assert abs(stats["step_disp"] - ref_step_disp) / ref_step_disp < 1e-5
    assert abs(stats["disp_ratio"] - ref_disp_ratio) / ref_disp_ratio < 1e-5


def test_compiled_ppo_loss_core_zero_recompiles_with_varying_re_win_scale() -> None:
    """Varying `re_win_scale_t` across windows must NOT cause TorchDynamo recompilations."""
    import slay_next.training.unified_ppo as uppo

    torch._dynamo.reset()
    torch._dynamo.utils.counters.clear()
    compiled_fn = torch.compile(uppo._ppo_loss_core, dynamic=False, backend="eager")

    n = 8
    batch = _make_train_batch(
        n,
        seed=601,
        dec_pattern=[0, 3],
        cand_counts=[3, 4],
        has_tree_pi=np.ones(n, dtype=np.float32),
        is_reanalyze=np.ones(n, dtype=np.float32),
    )
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")
    net = UnifiedNet(cfg)
    mb_t = {
        k: torch.from_numpy(batch[k])
        for k in (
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
    }
    edges = torch.linspace(-1.5, 3.5, 52)
    scales = [0.25, 0.125, 8.0 / 33.0, 8.0 / 41.0, 8.0 / 97.0]
    frames_after_first = None
    for idx_s, sc in enumerate(scales):
        out = net(mb_t, hl_detach=True, use_priv=True)
        res = compiled_fn(
            out["logits"],
            out["v_priv_scalar"],
            out["v_priv"].detach(),
            out["v_pub_scalar"],
            out["v_pub"],
            out["priv_hl_logits"],
            out["pub_hl_logits"],
            out["aux"],
            out["fh"],
            out.get("factored_macro"),
            torch.from_numpy(batch["actions"]),
            torch.from_numpy(batch["old_log_probs"]),
            torch.from_numpy(batch["advantages"]),
            torch.from_numpy(batch["returns"]),
            torch.from_numpy(batch["pub_returns"]),
            torch.from_numpy(batch["aux_targets"]),
            torch.from_numpy(batch["fh_targets"]),
            mb_t["cand_mask"],
            mb_t["decision_type"],
            None,
            None,
            torch.from_numpy(batch["tree_pis"]),
            torch.from_numpy(batch["has_tree_pi"]),
            None,
            None,
            edges, 0.25, -1.5, 3.5,
            edges, 0.25, -1.5, 3.5,
            edges, 0.25, -1.5, 3.5,
            edges, 0.25, -1.5, 3.5,
            0.2, 0.5, 0.0, 0.1, 0.0, 0.25,
            torch.tensor(0.01),
            torch.tensor(0.02),
            0.25,
            0.0,
            0.0,
            True,
            True,
            mb_t["mode"],
            is_reanalyze_t=torch.from_numpy(batch["is_reanalyze"]),
            reanalyze_kl_coef=0.25,
            re_win_scale_t=torch.tensor(sc, dtype=torch.float32),
        )
        assert torch.isfinite(res[0]).item()
        if idx_s == 0:
            frames_after_first = int(torch._dynamo.utils.counters["frames"]["ok"])
    frames_final = int(torch._dynamo.utils.counters["frames"]["ok"])
    assert frames_after_first is not None and frames_after_first >= 1
    assert frames_final == frames_after_first, (
        f"Expected 0 recompiles across varying re_win_scale_t, got {frames_after_first} -> {frames_final}"
    )
