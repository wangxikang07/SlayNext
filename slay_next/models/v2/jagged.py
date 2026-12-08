"""CPU host-side sparse count contract (`_v2_counts`) and Jagged/Packing helpers for `UnifiedNetV2`."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

V2_COUNTS_KEY = "_v2_counts"
V2_COUNTS_COLS = 10


def compute_v2_counts_np(
    batch_np: Mapping[str, Any],
    *,
    n_core: int = 36,
    n_pools: int = 5,
) -> np.ndarray:
    """Compute CPU int32 `[B, 10]` exact sparsity metadata from decoded public arrays.

    Columns:
      0: `core_cnt` (`tok_ints[:, :, 0] != 0`, note encoder clamps kind >= 0 to n_kinds-1, pad=0)
      1: `cand_cnt` (`cand_mask >= 0.5`)
      2: `pw_cnt`   (`(0 < owner < n_core) & (pw_vid > 0)`)
      3: `mv_cnt`   (`(0 < owner < n_core) & (mv_type > 0)`)
      4..8: per-pool nonzero count (`pool_ids[:, p, :] != 0`)
      9: `ent_total` (`sum(cols 4..8)`, never derived from `pool_counts`)
    """
    tok_ints = np.asarray(batch_np["tok_ints"])
    b = int(tok_ints.shape[0])
    out = np.zeros((b, 5 + int(n_pools)), dtype=np.int32)
    if b == 0:
        return out

    # Col 0: core valid count (matches `kind = tok_ints[:, :, 0].clamp(0, n_kinds - 1); kind != 0`)
    out[:, 0] = (tok_ints[:, :, 0] > 0).sum(axis=1, dtype=np.int32)

    # Col 1: candidate valid count (`cand_mask >= 0.5`)
    cand_mask = np.asarray(batch_np["cand_mask"])
    out[:, 1] = (cand_mask >= 0.5).sum(axis=1, dtype=np.int32)

    # Col 2: valid pw slots (`0 < owner < n_core` and `pw_vid > 0`)
    pw_raw = batch_np.get("pw_ints")
    if pw_raw is not None:
        pw_ints = np.asarray(pw_raw)
        pw_owner = pw_ints[:, :, 0]
        pw_vid = pw_ints[:, :, 1]
        out[:, 2] = ((pw_owner > 0) & (pw_owner < int(n_core)) & (pw_vid > 0)).sum(axis=1, dtype=np.int32)

    # Col 3: valid mv slots (`0 < owner < n_core` and `mv_type > 0`)
    mv_raw = batch_np.get("mv_ints")
    if mv_raw is not None:
        mv_ints = np.asarray(mv_raw)
        mv_owner = mv_ints[:, :, 0]
        mv_type = mv_ints[:, :, 1]
        out[:, 3] = ((mv_owner > 0) & (mv_owner < int(n_core)) & (mv_type > 0)).sum(axis=1, dtype=np.int32)

    # Cols 4..8: per-pool valid entity count (`pool_ids != 0`)
    pool_ids = np.asarray(batch_np["pool_ids"])
    per_pool = (pool_ids != 0).sum(axis=2, dtype=np.int32)  # [B, n_pools]
    out[:, 4 : 4 + int(n_pools)] = per_pool
    out[:, 4 + int(n_pools)] = per_pool.sum(axis=1, dtype=np.int32)
    return out


def compute_v2_counts_torch(
    batch: Mapping[str, torch.Tensor | None],
    *,
    n_core: int = 36,
    n_pools: int = 5,
) -> torch.Tensor:
    """Fallback returning CPU int32 `[B, 10]` counts with at most ONE combined `.cpu()` sync."""
    cached = batch.get(V2_COUNTS_KEY)
    if (
        isinstance(cached, torch.Tensor)
        and cached.device.type == "cpu"
        and cached.dtype == torch.int32
        and cached.ndim == 2
        and cached.shape[1] == 5 + int(n_pools)
        and cached.shape[0] == batch["tok_ints"].shape[0]  # type: ignore[index]
    ):
        return cached

    tok_ints = batch["tok_ints"]
    assert tok_ints is not None
    b = int(tok_ints.shape[0])
    if b == 0:
        return torch.zeros((0, 5 + int(n_pools)), dtype=torch.int32, device="cpu")

    cand_mask = batch["cand_mask"]
    pool_ids = batch["pool_ids"]
    assert cand_mask is not None and pool_ids is not None

    core_cnt = (tok_ints[:, :, 0].clamp(0, 7) != 0).sum(dim=1, dtype=torch.int32)
    cand_cnt = (cand_mask >= 0.5).sum(dim=1, dtype=torch.int32)

    pw_ints = batch.get("pw_ints")
    if pw_ints is not None:
        pw_owner = pw_ints[:, :, 0]
        pw_vid = pw_ints[:, :, 1]
        pw_cnt = ((pw_owner > 0) & (pw_owner < int(n_core)) & (pw_vid > 0)).sum(dim=1, dtype=torch.int32)
    else:
        pw_cnt = torch.zeros((b,), dtype=torch.int32, device=tok_ints.device)

    mv_ints = batch.get("mv_ints")
    if mv_ints is not None:
        mv_owner = mv_ints[:, :, 0]
        mv_type = mv_ints[:, :, 1]
        mv_cnt = ((mv_owner > 0) & (mv_owner < int(n_core)) & (mv_type > 0)).sum(dim=1, dtype=torch.int32)
    else:
        mv_cnt = torch.zeros((b,), dtype=torch.int32, device=tok_ints.device)

    per_pool = (pool_ids != 0).sum(dim=2, dtype=torch.int32)  # [B, n_pools]
    ent_tot = per_pool.sum(dim=1, dtype=torch.int32)
    stacked = torch.cat(
        [
            core_cnt.unsqueeze(1),
            cand_cnt.unsqueeze(1),
            pw_cnt.unsqueeze(1),
            mv_cnt.unsqueeze(1),
            per_pool,
            ent_tot.unsqueeze(1),
        ],
        dim=1,
    )
    return stacked.cpu() if stacked.device.type != "cpu" else stacked.to(torch.int32)


def pack_masked_to_bucket(
    mask: torch.Tensor,
    bucket: int,
    *tensors: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Sync-free pack `[B, L, ...]` into `[B, bucket, ...]` via `cumsum` + sentinel scatter.

    Returns `(packed_mask, *packed_tensors)` without calling `.nonzero()` or `.item()`.
    """
    b, l_dim = int(mask.shape[0]), int(mask.shape[1])
    bkt = int(bucket)
    if bkt <= 0:
        out_m = mask.new_zeros((b, 0), dtype=torch.bool)
        outs = [t.new_zeros((b, 0, *t.shape[2:])) for t in tensors]
        return (out_m, *outs)

    pos = (mask.long().cumsum(dim=1) - 1).clamp(0, bkt - 1)
    dst = torch.where(mask, pos, bkt)  # [B, L]
    m_buf = mask.new_zeros((b, bkt + 1), dtype=torch.bool)
    p_valid = m_buf.scatter(1, dst, mask)[:, :bkt]

    packed: list[torch.Tensor] = [p_valid]
    for src in tensors:
        buf = src.new_zeros((b, bkt + 1, *src.shape[2:]))
        if src.ndim == 2:
            out = buf.scatter(1, dst, src)[:, :bkt]
        else:
            tail = src.shape[2:]
            dst_e = dst.view(b, l_dim, *([1] * len(tail))).expand(b, l_dim, *tail)
            out = buf.scatter(1, dst_e, src)[:, :bkt]
        packed.append(out)
    return tuple(packed)


def unpack_bucket_to_dense(
    mask: torch.Tensor,
    *tensors: torch.Tensor,
    fill_values: tuple[float, ...],
) -> tuple[torch.Tensor, ...]:
    """Sync-free reverse-gather unpack `[B, bucket, ...]` back to `[B, L, ...]`."""
    if len(tensors) != len(fill_values):
        raise ValueError("unpack_bucket_to_dense: tensors and fill_values length mismatch")
    if not tensors:
        return ()
    bkt = int(tensors[0].shape[1])
    gather_pos = (mask.long().cumsum(dim=1) - 1).clamp(0, max(0, bkt - 1))
    outs: list[torch.Tensor] = []
    for src, fv in zip(tensors, fill_values):
        if bkt <= 0:
            outs.append(torch.full((*mask.shape, *src.shape[2:]), fv, dtype=src.dtype, device=src.device))
            continue
        if src.ndim == 2:
            gathered = src.gather(1, gather_pos)
            outs.append(torch.where(mask, gathered, src.new_full((), fv)))
        else:
            tail = src.shape[2:]
            g_e = gather_pos.view(*mask.shape, *([1] * len(tail))).expand(*mask.shape, *tail)
            gathered = src.gather(1, g_e)
            m_e = mask.view(*mask.shape, *([1] * len(tail)))
            outs.append(torch.where(m_e, gathered, src.new_full((), fv)))
    return tuple(outs)


def pack_masked_to_flat(
    mask: torch.Tensor,
    row_base: torch.Tensor,
    n_tot: int,
    *tensors: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Sync-free flat jagged pack `[B, L, ...]` -> `[n_tot, ...]` via `cumsum` + sentinel scatter."""
    b, l_dim = mask.shape[0], mask.shape[1]
    is_comp = torch.compiler.is_compiling()
    n = n_tot if is_comp else int(n_tot)
    if (not is_comp) and int(n) <= 0:
        return tuple(t.new_zeros((0, *t.shape[2:])) for t in tensors)

    pos = mask.long().cumsum(dim=1) - 1
    flat_dst = torch.where(mask, row_base.unsqueeze(1) + pos, n).reshape(b * l_dim)
    outs: list[torch.Tensor] = []
    for src in tensors:
        tail = src.shape[2:]
        buf = src.new_zeros((n + 1, *tail))
        src_flat = src.reshape(b * l_dim, *tail)
        if not tail:
            out = buf.scatter(0, flat_dst, src_flat)[:n]
        else:
            dst_e = flat_dst.view(b * l_dim, *([1] * len(tail))).expand(b * l_dim, *tail)
            out = buf.scatter(0, dst_e, src_flat)[:n]
        outs.append(out)
    return tuple(outs)


def unpack_flat_to_dense(
    flat: torch.Tensor,
    mask: torch.Tensor,
    row_base: torch.Tensor,
    n_tot: int | None = None,
    fill_value: float = 0.0,
) -> torch.Tensor:
    """Sync-free flat jagged unpack `[n_tot, ...]` -> `[B, L, ...]` via deterministic gather."""
    is_comp = torch.compiler.is_compiling()
    if n_tot is None:
        n = flat.shape[0]
    else:
        n = n_tot if is_comp else int(n_tot)
    if (not is_comp) and int(n) <= 0:
        return torch.full((*mask.shape, *flat.shape[1:]), fill_value, dtype=flat.dtype, device=flat.device)
    pos = (mask.long().cumsum(dim=1) - 1).clamp(min=0)
    gidx = (row_base.unsqueeze(1) + pos).clamp(0, n - 1)
    m = mask if flat.ndim == 1 else mask.view(*mask.shape, *([1] * (flat.ndim - 1)))
    return torch.where(m, flat[gidx], flat.new_full((), fill_value))


def _pack_h2d_buffers(
    device: torch.device,
    i32_parts: list[np.ndarray],
    i64_parts: list[np.ndarray],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Combine host int32/int64 arrays into at most two H2D copies and slice on `device`."""

    def _xfer(parts: list[np.ndarray], dt: torch.dtype) -> list[torch.Tensor]:
        lens = [int(p.size) for p in parts]
        tot = sum(lens)
        if tot == 0:
            return [torch.empty((0,), dtype=dt, device=device) for _ in parts]
        cat = np.concatenate([p.reshape(-1) for p in parts if p.size > 0])
        gpu = torch.from_numpy(cat).to(device=device, dtype=dt)
        res: list[torch.Tensor] = []
        off = 0
        for ln in lens:
            if ln == 0:
                res.append(gpu[:0])
            else:
                res.append(gpu[off : off + ln])
            off += ln
        return res

    return _xfer(i32_parts, torch.int32), _xfer(i64_parts, torch.int64)


@dataclass
class EncoderJaggedMeta:
    """Precomputed CPU/GPU jagged offsets and indices for one `UnifiedV2Encoder` forward."""

    has_pw_mv: bool
    n_ent_tot: int
    n_trunk_tot: int
    min_trunk: int
    max_trunk: int
    trunk_off: torch.Tensor
    trunk_base: torch.Tensor
    core_cnt_t: torch.Tensor
    bp_row_base: torch.Tensor
    ent_row_base: torch.Tensor
    pma_act_idx: torch.Tensor
    pma_seg_p: torch.Tensor
    pma_q_off: torch.Tensor
    pma_kv_off: torch.Tensor
    min_pma_k: int
    max_pma_k: int
    n_ca_act: int
    n_ca_q: int
    ca_act_rows: torch.Tensor
    ca_q_off: torch.Tensor
    ca_kv_off: torch.Tensor
    ca_q_row_base: torch.Tensor
    ca_kv_gather_idx: torch.Tensor | None
    min_ca_q: int
    max_ca_q: int
    min_ca_k: int
    max_ca_k: int


def build_encoder_jagged_meta(
    v2_counts_np: np.ndarray,
    device: torch.device,
    *,
    n_pools: int = 5,
    n_pma: int = 10,
) -> EncoderJaggedMeta:
    """Build all encoder jagged offsets/indices on CPU from `[B, 10]` counts with combined H2D."""
    b = int(v2_counts_np.shape[0])
    if b == 0:
        empty_i32_gpu = torch.empty((0,), dtype=torch.int32, device=device)
        empty_i64_gpu = torch.empty((0,), dtype=torch.int64, device=device)
        return EncoderJaggedMeta(
            has_pw_mv=False,
            n_ent_tot=0,
            n_trunk_tot=0,
            min_trunk=0,
            max_trunk=0,
            trunk_off=torch.zeros((1,), dtype=torch.int32, device=device),
            trunk_base=empty_i64_gpu,
            core_cnt_t=empty_i64_gpu,
            bp_row_base=empty_i64_gpu,
            ent_row_base=empty_i64_gpu,
            pma_act_idx=empty_i64_gpu,
            pma_seg_p=empty_i64_gpu,
            pma_q_off=empty_i32_gpu,
            pma_kv_off=empty_i32_gpu,
            min_pma_k=1,
            max_pma_k=1,
            n_ca_act=0,
            n_ca_q=0,
            ca_act_rows=empty_i64_gpu,
            ca_q_off=empty_i32_gpu,
            ca_kv_off=empty_i32_gpu,
            ca_q_row_base=empty_i64_gpu,
            ca_kv_gather_idx=None,
            min_ca_q=1,
            max_ca_q=1,
            min_ca_k=1,
            max_ca_k=1,
        )
    core_cnt = v2_counts_np[:, 0].astype(np.int32, copy=False)
    pool_cnts = v2_counts_np[:, 4 : 4 + int(n_pools)].astype(np.int32, copy=False)
    ent_cnt = v2_counts_np[:, 4 + int(n_pools)].astype(np.int32, copy=False)
    has_pw_mv = bool((int(v2_counts_np[:, 2].sum()) + int(v2_counts_np[:, 3].sum())) > 0)
    n_ent_tot = int(ent_cnt.sum())

    trunk_lens = 1 + core_cnt + int(n_pma)
    min_trunk = int(trunk_lens.min())
    max_trunk = int(trunk_lens.max())
    trunk_off = np.zeros((b + 1,), dtype=np.int32)
    np.cumsum(trunk_lens, dtype=np.int32, out=trunk_off[1:])
    n_trunk_tot = int(trunk_off[-1])
    trunk_base = trunk_off[:-1].astype(np.int64)
    core_cnt_i64 = core_cnt.astype(np.int64)

    empty_i32 = np.empty((0,), dtype=np.int32)
    empty_i64 = np.empty((0,), dtype=np.int64)

    bp_row_base = empty_i64
    ent_row_base = empty_i64
    pma_act_idx = empty_i64
    pma_seg_p = empty_i64
    pma_q_off = empty_i32
    pma_kv_off = empty_i32
    min_pma_k = 1
    max_pma_k = 1

    ca_act_rows = empty_i64
    ca_q_off = empty_i32
    ca_kv_off = empty_i32
    ca_q_row_base = empty_i64
    ca_kv_gather = empty_i64
    has_ca_gather = False
    n_ca_act = 0
    n_ca_q = 0
    min_ca_q = 1
    max_ca_q = 1
    min_ca_k = 1
    max_ca_k = 1

    if n_ent_tot > 0:
        bp_cnts = pool_cnts.reshape(-1)
        bp_row_base = np.zeros((b * int(n_pools),), dtype=np.int64)
        if b * int(n_pools) > 1:
            np.cumsum(bp_cnts[:-1], dtype=np.int64, out=bp_row_base[1:])
        pma_act_idx = np.flatnonzero(bp_cnts > 0).astype(np.int64)
        pma_act_cnts = bp_cnts[pma_act_idx]
        min_pma_k = int(pma_act_cnts.min())
        max_pma_k = int(pma_act_cnts.max())
        pma_kv_off = np.zeros((len(pma_act_idx) + 1,), dtype=np.int32)
        np.cumsum(pma_act_cnts, dtype=np.int32, out=pma_kv_off[1:])
        pma_q_off = np.arange(0, (len(pma_act_idx) + 1) * 2, 2, dtype=np.int32)
        pma_seg_p = (pma_act_idx % int(n_pools)).astype(np.int64)

        ent_row_base = np.zeros((b,), dtype=np.int64)
        if b > 1:
            np.cumsum(ent_cnt[:-1], dtype=np.int64, out=ent_row_base[1:])

        ca_act_rows = np.flatnonzero((ent_cnt > 0) & (core_cnt > 0)).astype(np.int64)
        n_ca_act = int(len(ca_act_rows))
        if n_ca_act > 0:
            ca_q_cnts = core_cnt[ca_act_rows]
            ca_k_cnts = ent_cnt[ca_act_rows]
            min_ca_q, max_ca_q = int(ca_q_cnts.min()), int(ca_q_cnts.max())
            min_ca_k, max_ca_k = int(ca_k_cnts.min()), int(ca_k_cnts.max())
            ca_q_off = np.zeros((n_ca_act + 1,), dtype=np.int32)
            np.cumsum(ca_q_cnts, dtype=np.int32, out=ca_q_off[1:])
            ca_kv_off = np.zeros((n_ca_act + 1,), dtype=np.int32)
            np.cumsum(ca_k_cnts, dtype=np.int32, out=ca_kv_off[1:])
            n_ca_q = int(ca_q_off[-1])
            ca_q_row_base = ca_q_off[:-1].astype(np.int64)
            n_ca_k = int(ca_kv_off[-1])
            if n_ca_k < n_ent_tot:
                has_ca_gather = True
                g_i = np.arange(n_ca_k, dtype=np.int64)
                l_off = np.zeros((n_ca_act,), dtype=np.int64)
                if n_ca_act > 1:
                    np.cumsum(ca_k_cnts[:-1], dtype=np.int64, out=l_off[1:])
                ca_kv_gather = g_i + np.repeat(ent_row_base[ca_act_rows] - l_off, ca_k_cnts)

    i32_gpu, i64_gpu = _pack_h2d_buffers(
        device,
        [trunk_off, pma_q_off, pma_kv_off, ca_q_off, ca_kv_off],
        [
            trunk_base,
            core_cnt_i64,
            bp_row_base,
            ent_row_base,
            pma_act_idx,
            pma_seg_p,
            ca_act_rows,
            ca_q_row_base,
            ca_kv_gather,
        ],
    )
    return EncoderJaggedMeta(
        has_pw_mv=has_pw_mv,
        n_ent_tot=n_ent_tot,
        n_trunk_tot=n_trunk_tot,
        min_trunk=min_trunk,
        max_trunk=max_trunk,
        trunk_off=i32_gpu[0],
        trunk_base=i64_gpu[0],
        core_cnt_t=i64_gpu[1],
        bp_row_base=i64_gpu[2],
        ent_row_base=i64_gpu[3],
        pma_act_idx=i64_gpu[4],
        pma_seg_p=i64_gpu[5],
        pma_q_off=i32_gpu[1],
        pma_kv_off=i32_gpu[2],
        min_pma_k=min_pma_k,
        max_pma_k=max_pma_k,
        n_ca_act=n_ca_act,
        n_ca_q=n_ca_q,
        ca_act_rows=i64_gpu[6],
        ca_q_off=i32_gpu[3],
        ca_kv_off=i32_gpu[4],
        ca_q_row_base=i64_gpu[7],
        ca_kv_gather_idx=i64_gpu[8] if has_ca_gather else None,
        min_ca_q=min_ca_q,
        max_ca_q=max_ca_q,
        min_ca_k=min_ca_k,
        max_ca_k=max_ca_k,
    )


@dataclass
class CandJaggedMeta:
    """Precomputed CPU/GPU jagged offsets and indices for `CandCrossAttnHeadV2`."""

    n_cand_tot: int
    cand_row_base: torch.Tensor
    cand_b_idx: torch.Tensor
    n_cc_act: int
    n_cc_q: int
    n_mem_act: int
    n_cc_core: int
    n_cc_ent: int
    ent_src_all: bool
    q_is_all_cand: bool
    cc_act_rows: torch.Tensor
    cc_q_off: torch.Tensor
    cc_k_off: torch.Tensor
    cc_mem_base: torch.Tensor
    cc_q_gather_idx: torch.Tensor | None
    ent_src_idx: torch.Tensor | None
    ent_dst_idx: torch.Tensor | None
    min_cc_q: int
    max_cc_q: int
    min_cc_k: int
    max_cc_k: int


def build_cand_jagged_meta(
    v2_counts_np: np.ndarray,
    device: torch.device,
    *,
    n_pools: int = 5,
) -> CandJaggedMeta:
    """Build candidate cross-attention jagged offsets and gather/scatter maps with combined H2D."""
    b = int(v2_counts_np.shape[0])
    core_cnt = v2_counts_np[:, 0].astype(np.int32, copy=False)
    cand_cnt = v2_counts_np[:, 1].astype(np.int32, copy=False)
    ent_cnt = v2_counts_np[:, 4 + int(n_pools)].astype(np.int32, copy=False)
    n_cand_tot = int(cand_cnt.sum())
    n_ent_tot = int(ent_cnt.sum())

    empty_i32 = np.empty((0,), dtype=np.int32)
    empty_i64 = np.empty((0,), dtype=np.int64)
    if n_cand_tot <= 0:
        empty_t32 = torch.empty((0,), dtype=torch.int32, device=device)
        empty_t64 = torch.empty((0,), dtype=torch.int64, device=device)
        return CandJaggedMeta(
            n_cand_tot=0,
            cand_row_base=empty_t64,
            cand_b_idx=empty_t64,
            n_cc_act=0,
            n_cc_q=0,
            n_mem_act=0,
            n_cc_core=0,
            n_cc_ent=0,
            ent_src_all=True,
            q_is_all_cand=True,
            cc_act_rows=empty_t64,
            cc_q_off=empty_t32,
            cc_k_off=empty_t32,
            cc_mem_base=empty_t64,
            cc_q_gather_idx=None,
            ent_src_idx=None,
            ent_dst_idx=None,
            min_cc_q=1,
            max_cc_q=1,
            min_cc_k=1,
            max_cc_k=1,
        )

    cand_row_base = np.zeros((b,), dtype=np.int64)
    if b > 1:
        np.cumsum(cand_cnt[:-1], dtype=np.int64, out=cand_row_base[1:])
    cand_b_idx = np.repeat(np.arange(b, dtype=np.int64), cand_cnt)

    mem_cnt = core_cnt + ent_cnt
    cc_act_rows = np.flatnonzero((cand_cnt > 0) & (mem_cnt > 0)).astype(np.int64)
    n_cc_act = int(len(cc_act_rows))

    cc_q_off = empty_i32
    cc_k_off = empty_i32
    cc_mem_base = empty_i64
    cc_q_gather = empty_i64
    ent_src_idx = empty_i64
    ent_dst_idx = empty_i64
    has_q_gather = False
    has_ent_src = False
    has_ent_dst = False
    ent_src_all = True
    q_is_all_cand = True
    n_cc_q = 0
    n_mem_act = 0
    n_cc_core = 0
    n_cc_ent = 0
    min_cc_q = 1
    max_cc_q = 1
    min_cc_k = 1
    max_cc_k = 1

    if n_cc_act > 0:
        cc_q_cnts = cand_cnt[cc_act_rows]
        cc_k_cnts = mem_cnt[cc_act_rows]
        min_cc_q, max_cc_q = int(cc_q_cnts.min()), int(cc_q_cnts.max())
        min_cc_k, max_cc_k = int(cc_k_cnts.min()), int(cc_k_cnts.max())
        cc_q_off = np.zeros((n_cc_act + 1,), dtype=np.int32)
        np.cumsum(cc_q_cnts, dtype=np.int32, out=cc_q_off[1:])
        cc_k_off = np.zeros((n_cc_act + 1,), dtype=np.int32)
        np.cumsum(cc_k_cnts, dtype=np.int32, out=cc_k_off[1:])
        n_cc_q = int(cc_q_off[-1])
        n_mem_act = int(cc_k_off[-1])
        cc_mem_base = cc_k_off[:-1].astype(np.int64)

        cc_core_act = core_cnt[cc_act_rows].astype(np.int64)
        cc_ent_act = ent_cnt[cc_act_rows].astype(np.int64)
        n_cc_core = int(cc_core_act.sum())
        n_cc_ent = int(cc_ent_act.sum())

        q_is_all_cand = n_cc_q == n_cand_tot
        if not q_is_all_cand:
            has_q_gather = True
            g_q = np.arange(n_cc_q, dtype=np.int64)
            lq_off = np.zeros((n_cc_act,), dtype=np.int64)
            if n_cc_act > 1:
                np.cumsum(cc_q_cnts[:-1], dtype=np.int64, out=lq_off[1:])
            cc_q_gather = g_q + np.repeat(cand_row_base[cc_act_rows] - lq_off, cc_q_cnts)

        if n_cc_ent > 0:
            has_ent_dst = True
            ent_row_base = np.zeros((b,), dtype=np.int64)
            if b > 1:
                np.cumsum(ent_cnt[:-1], dtype=np.int64, out=ent_row_base[1:])
            nz_mask = cc_ent_act > 0
            nz_lens = cc_ent_act[nz_mask]
            dst_bases = cc_mem_base[nz_mask] + cc_core_act[nz_mask]
            g_e = np.arange(n_cc_ent, dtype=np.int64)
            le_off = np.zeros((len(nz_lens),), dtype=np.int64)
            if len(nz_lens) > 1:
                np.cumsum(nz_lens[:-1], dtype=np.int64, out=le_off[1:])
            ent_dst_idx = g_e + np.repeat(dst_bases - le_off, nz_lens)
            ent_src_all = n_cc_ent == n_ent_tot
            if not ent_src_all:
                has_ent_src = True
                src_bases = ent_row_base[cc_act_rows[nz_mask]]
                ent_src_idx = g_e + np.repeat(src_bases - le_off, nz_lens)

    i32_gpu, i64_gpu = _pack_h2d_buffers(
        device,
        [cc_q_off, cc_k_off],
        [
            cand_row_base,
            cand_b_idx,
            cc_act_rows,
            cc_mem_base,
            cc_q_gather,
            ent_src_idx,
            ent_dst_idx,
        ],
    )
    return CandJaggedMeta(
        n_cand_tot=n_cand_tot,
        cand_row_base=i64_gpu[0],
        cand_b_idx=i64_gpu[1],
        n_cc_act=n_cc_act,
        n_cc_q=n_cc_q,
        n_mem_act=n_mem_act,
        n_cc_core=n_cc_core,
        n_cc_ent=n_cc_ent,
        ent_src_all=ent_src_all,
        q_is_all_cand=q_is_all_cand,
        cc_act_rows=i64_gpu[2],
        cc_q_off=i32_gpu[0],
        cc_k_off=i32_gpu[1],
        cc_mem_base=i64_gpu[3],
        cc_q_gather_idx=i64_gpu[4] if has_q_gather else None,
        ent_src_idx=i64_gpu[5] if has_ent_src else None,
        ent_dst_idx=i64_gpu[6] if has_ent_dst else None,
        min_cc_q=min_cc_q,
        max_cc_q=max_cc_q,
        min_cc_k=min_cc_k,
        max_cc_k=max_cc_k,
    )


__all__ = [
    "CandJaggedMeta",
    "EncoderJaggedMeta",
    "V2_COUNTS_COLS",
    "V2_COUNTS_KEY",
    "build_cand_jagged_meta",
    "build_encoder_jagged_meta",
    "compute_v2_counts_np",
    "compute_v2_counts_torch",
    "pack_masked_to_bucket",
    "pack_masked_to_flat",
    "unpack_bucket_to_dense",
    "unpack_flat_to_dense",
]
