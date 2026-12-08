"""Epoch 8 Unified PPO Engine: Wire Unpacker, Dual-Chain SMDP GAE (re-exported from `ppo_gae`),
Reservoirs (re-exported from `ppo_reservoirs`), and Hybrid Muon+Adam bf16 Updater."""
from __future__ import annotations

import inspect
import math
import threading
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from slay_next.models.unified_net import (
    CAND_FEAT_DIM,
    MV_CAP,
    MV_FEAT_DIM,
    N_CANDS,
    N_CORE,
    N_POOLS,
    POOL_CAP,
    POOL_FEAT_DIM,
    PRIV_DIM,
    PW_CAP,
    PW_FEAT_DIM,
    TOK_FEAT_DIM,
    UnifiedNet,
)
from slay_next.models.v2.jagged import V2_COUNTS_KEY, compute_v2_counts_np
from slay_next.training.muon import guarded_opt_step
from slay_next.training.ppo_explore import (
    behavior_log_probs_all,
    compute_choice_uniform_probs,
    uniform_kl_loss_per,
)


def _is_v2_model(mod: Any) -> bool:
    """Return True iff `mod` (or `mod.cfg`) declares `arch_version == 'v2'`."""
    if mod is None:
        return False
    arch = getattr(mod, "arch_version", None)
    if arch is None:
        cfg = getattr(mod, "cfg", None)
        arch = getattr(cfg, "arch_version", "v1")
    return str(arch or "v1").strip().lower() == "v2"

UNIFIED_WIRE_BYTES = 17804

_WIRE_DTYPE = np.dtype(
    [
        ("tok_ints", "<i4", (N_CORE, 4)),
        ("tok_feats", "<f4", (N_CORE, TOK_FEAT_DIM)),
        ("pool_ids", "<i4", (N_POOLS, POOL_CAP)),
        ("pool_feats", "<f4", (N_POOLS, POOL_CAP, POOL_FEAT_DIM)),
        ("pool_counts", "<f4", (N_POOLS,)),
        ("cand_refs", "<i4", (N_CANDS, 4)),
        ("cand_feats", "<f4", (N_CANDS, CAND_FEAT_DIM)),
        ("cand_mask", "<f4", (N_CANDS,)),
        ("mode_decision", "<i4", (2,)),
        ("pw_ints", "<i4", (PW_CAP, 2)),
        ("pw_feats", "<f4", (PW_CAP, PW_FEAT_DIM)),
        ("mv_ints", "<i4", (MV_CAP, 2)),
        ("mv_feats", "<f4", (MV_CAP, MV_FEAT_DIM)),
    ]
)
assert _WIRE_DTYPE.itemsize == UNIFIED_WIRE_BYTES, f"Wire size mismatch: {_WIRE_DTYPE.itemsize}"


def decode_wire_contiguous(
    raw_bytes: bytes | bytearray | memoryview | np.ndarray,
    n: int,
    privs: Sequence[Sequence[float]] | np.ndarray | Sequence[float] | None = None,
    *,
    copy: bool = True,
    int32_indices: bool = False,
) -> dict[str, np.ndarray]:
    """Zero-join unpack of `n` contiguous 17804-byte Rust `UnifiedFrameRust` frames."""
    n = int(n)
    if n <= 0:
        raise ValueError(f"decode_wire_contiguous expected n > 0, got {n}")
    mv = memoryview(raw_bytes)
    expected = n * UNIFIED_WIRE_BYTES
    if mv.nbytes != expected:
        raise ValueError(f"Expected {expected} wire bytes, got {mv.nbytes}")

    rec = np.frombuffer(mv, dtype=_WIRE_DTYPE, count=n)
    idx_dtype = np.int32 if int32_indices else np.int64
    md = rec["mode_decision"]
    if privs is None:
        priv_arr = np.zeros((n, PRIV_DIM), dtype=np.float32)
    else:
        p_raw = np.asarray(privs, dtype=np.float32).reshape(n, PRIV_DIM)
        priv_arr = p_raw if (not copy and p_raw.flags.c_contiguous and p_raw.flags.writeable) else p_raw.copy()

    if not copy:
        return {
            "tok_ints": rec["tok_ints"] if int32_indices else rec["tok_ints"].astype(np.int64, copy=False),
            "tok_feats": rec["tok_feats"],
            "pool_ids": rec["pool_ids"] if int32_indices else rec["pool_ids"].astype(np.int64, copy=False),
            "pool_feats": rec["pool_feats"],
            "pool_counts": rec["pool_counts"],
            "cand_refs": rec["cand_refs"] if int32_indices else rec["cand_refs"].astype(np.int64, copy=False),
            "cand_feats": rec["cand_feats"],
            "cand_mask": rec["cand_mask"],
            "mode": md[:, 0] if int32_indices else md[:, 0].astype(np.int64, copy=False),
            "decision_type": md[:, 1] if int32_indices else md[:, 1].astype(np.int64, copy=False),
            "pw_ints": rec["pw_ints"] if int32_indices else rec["pw_ints"].astype(np.int64, copy=False),
            "pw_feats": rec["pw_feats"],
            "mv_ints": rec["mv_ints"] if int32_indices else rec["mv_ints"].astype(np.int64, copy=False),
            "mv_feats": rec["mv_feats"],
            "priv_feats": priv_arr,
        }

    return {
        "tok_ints": np.array(rec["tok_ints"], dtype=idx_dtype, copy=True),
        "tok_feats": np.array(rec["tok_feats"], dtype=np.float32, copy=True),
        "pool_ids": np.array(rec["pool_ids"], dtype=idx_dtype, copy=True),
        "pool_feats": np.array(rec["pool_feats"], dtype=np.float32, copy=True),
        "pool_counts": np.array(rec["pool_counts"], dtype=np.float32, copy=True),
        "cand_refs": np.array(rec["cand_refs"], dtype=idx_dtype, copy=True),
        "cand_feats": np.array(rec["cand_feats"], dtype=np.float32, copy=True),
        "cand_mask": np.array(rec["cand_mask"], dtype=np.float32, copy=True),
        "mode": np.array(md[:, 0], dtype=idx_dtype, copy=True),
        "decision_type": np.array(md[:, 1], dtype=idx_dtype, copy=True),
        "pw_ints": np.array(rec["pw_ints"], dtype=idx_dtype, copy=True),
        "pw_feats": np.array(rec["pw_feats"], dtype=np.float32, copy=True),
        "mv_ints": np.array(rec["mv_ints"], dtype=idx_dtype, copy=True),
        "mv_feats": np.array(rec["mv_feats"], dtype=np.float32, copy=True),
        "priv_feats": priv_arr,
    }


def decode_wire_batch(
    wires: Sequence[bytes | bytearray | memoryview] | np.ndarray,
    privs: Sequence[Sequence[float]] | np.ndarray | None = None,
    *,
    copy: bool = True,
    int32_indices: bool = False,
) -> dict[str, np.ndarray]:
    """Unpack `N` serialized 16396-byte Rust `UnifiedFrameRust` buffers cleanly in one pass."""
    if isinstance(wires, np.ndarray):
        n = int(wires.shape[0])
        if n == 0:
            raise ValueError("decode_wire_batch received empty array")
        arr_u8 = np.ascontiguousarray(wires, dtype=np.uint8)
        return decode_wire_contiguous(arr_u8, n, privs=privs, copy=copy, int32_indices=int32_indices)
    n = len(wires)
    if n == 0:
        raise ValueError("decode_wire_batch received empty sequence")
    joined = b"".join(bytes(w) for w in wires)
    return decode_wire_contiguous(joined, n, privs=privs, copy=copy, int32_indices=int32_indices)


class PinnedWireStaging:
    """Reusable pinned-memory host staging buffer for asynchronous H2D DMA transfers."""

    def __init__(self, max_rows: int, device: torch.device, include_priv: bool = True) -> None:
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        self.include_priv = bool(include_priv)
        self._cap = 0
        self._host_t: dict[str, torch.Tensor] = {}
        self._host_np: dict[str, np.ndarray] = {}
        self._dma_event = torch.cuda.Event() if self.use_cuda else None
        self._dma_pending = False
        self._alloc(max(1, int(max_rows)))

    def sync_host_dma(self) -> None:
        """Ensure any prior async H2D DMA from `_host_t` has finished reading host buffers."""
        if self._dma_pending and self._dma_event is not None:
            self._dma_event.synchronize()
            self._dma_pending = False

    def _alloc(self, cap: int) -> None:
        if self._cap > 0 and self.use_cuda:
            self.sync_host_dma()
        pin = self.use_cuda
        specs: list[tuple[str, tuple[int, ...], torch.dtype]] = [
            ("tok_ints", (cap, N_CORE, 4), torch.int32),
            ("tok_feats", (cap, N_CORE, TOK_FEAT_DIM), torch.float32),
            ("pool_ids", (cap, N_POOLS, POOL_CAP), torch.int32),
            ("pool_feats", (cap, N_POOLS, POOL_CAP, POOL_FEAT_DIM), torch.float32),
            ("pool_counts", (cap, N_POOLS), torch.float32),
            ("cand_refs", (cap, N_CANDS, 4), torch.int32),
            ("cand_feats", (cap, N_CANDS, CAND_FEAT_DIM), torch.float32),
            ("cand_mask", (cap, N_CANDS), torch.float32),
            ("mode", (cap,), torch.int32),
            ("decision_type", (cap,), torch.int32),
            ("pw_ints", (cap, PW_CAP, 2), torch.int32),
            ("pw_feats", (cap, PW_CAP, PW_FEAT_DIM), torch.float32),
            ("mv_ints", (cap, MV_CAP, 2), torch.int32),
            ("mv_feats", (cap, MV_CAP, MV_FEAT_DIM), torch.float32),
        ]
        if self.include_priv:
            specs.append(("priv_feats", (cap, PRIV_DIM), torch.float32))
        self._host_t = {}
        self._host_np = {}
        for name, shape, dtype in specs:
            try:
                t = torch.empty(shape, dtype=dtype, pin_memory=pin)
            except RuntimeError:
                t = torch.empty(shape, dtype=dtype, pin_memory=False)
            self._host_t[name] = t
            self._host_np[name] = t.numpy()
        # Reusable raw wire + priv host buffers for zero-alloc `RustVecUnifiedEnv.encode_batch_into_ptr`
        self._raw_wire_t = torch.empty((cap, UNIFIED_WIRE_BYTES), dtype=torch.uint8, pin_memory=False)
        self._raw_wire_np = self._raw_wire_t.numpy()
        self._raw_priv_t = torch.empty((cap, PRIV_DIM), dtype=torch.float32, pin_memory=False)
        self._raw_priv_np = self._raw_priv_t.numpy()
        self._cap = cap

    def ensure_cap(self, n: int) -> None:
        n_i = int(n)
        if n_i > self._cap:
            self._alloc(max(n_i, self._cap * 2))

    def wire_field_ptrs(self) -> list[tuple[int, int]]:
        self.sync_host_dma()
        return [
            (int(self._host_t[k].data_ptr()), int(self._host_t[k].numel() * self._host_t[k].element_size()))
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
            )
        ]

    def v2_counts_cpu(self, n: int) -> torch.Tensor:
        """Compute CPU int32 `[n, 10]` sparse metadata directly from staged `_host_np`."""
        n_i = int(n)
        if n_i < 0 or n_i > self._cap:
            raise ValueError(f"PinnedWireStaging.v2_counts_cpu n={n_i} out of range [0, {self._cap}]")
        counts_np = compute_v2_counts_np(
            {k: self._host_np[k][:n_i] for k in ("tok_ints", "cand_mask", "pw_ints", "mv_ints", "pool_ids")}
        )
        return torch.from_numpy(counts_np)

    def stage_host_to_device(
        self,
        n: int,
        priv_mat: np.ndarray | None = None,
        pad_to: int | None = None,
        include_v2_counts: bool = False,
    ) -> tuple[dict[str, torch.Tensor], np.ndarray]:
        """Finalize `priv_feats` & optional zero-padding on `_host_t` and launch async DMA to device."""
        n = int(n)
        eff_n = max(n, int(pad_to)) if pad_to is not None else n
        if eff_n > self._cap:
            raise ValueError(f"PinnedWireStaging eff_n={eff_n} exceeds allocated cap={self._cap}")
        self.sync_host_dma()
        ht = self._host_t
        hnp = self._host_np
        if self.include_priv:
            if priv_mat is not None:
                np.copyto(hnp["priv_feats"][:n], np.asarray(priv_mat, dtype=np.float32).reshape(n, PRIV_DIM))
            else:
                hnp["priv_feats"][:n].fill(0.0)
        if eff_n > n:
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
            ):
                hnp[k][n:eff_n].fill(0)
            if self.include_priv:
                hnp["priv_feats"][n:eff_n].fill(0.0)
        nb = self.use_cuda
        dev_t = {k: t[:eff_n].to(self.device, non_blocking=nb) for k, t in ht.items()}
        if nb and self._dma_event is not None:
            self._dma_event.record(torch.cuda.current_stream(self.device))
            self._dma_pending = True
        if include_v2_counts:
            dev_t[V2_COUNTS_KEY] = self.v2_counts_cpu(eff_n)
        return dev_t, hnp["cand_mask"][:n]

    def encode_vec_to_device(
        self,
        vec: Any,
        k_envs: int,
        mode_override: int | None = None,
        include_v2_counts: bool = False,
    ) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray, np.ndarray, tuple[Any, ...]]:
        """Encode `vec` directly into pre-allocated buffers (zero Rust Vec/PyBytes alloc) and async-DMA to device."""
        n = int(k_envs)
        self.ensure_cap(n)
        w_view = self._raw_wire_t[:n]
        p_view = self._raw_priv_t[:n]
        metas = vec.encode_batch_into_ptr(
            int(w_view.data_ptr()),
            int(n * UNIFIED_WIRE_BYTES),
            int(p_view.data_ptr()),
            int(n * PRIV_DIM),
            mode_override,
        )
        if len(metas[0]) != n:
            raise ValueError(f"encode_batch_into_ptr row count mismatch: expected {n}, got {len(metas[0])}")
        wire_2d = self._raw_wire_np[:n]
        priv_mat = self._raw_priv_np[:n]
        dev_t, cand_mask_host = self.stage_to_device(
            wire_2d, n, priv_mat=priv_mat, include_v2_counts=include_v2_counts
        )
        return dev_t, cand_mask_host, wire_2d, priv_mat, metas

    def stage_chunks_to_device(
        self,
        wire_chunks: Sequence[np.ndarray],
        n: int,
        priv_mat: np.ndarray | None = None,
        pad_to: int | None = None,
        include_v2_counts: bool = False,
    ) -> tuple[dict[str, torch.Tensor], np.ndarray]:
        """Unpack contiguous uint8 `(R_i, 16396)` chunks into pinned memory via Rust WorkPool and async DMA."""
        n = int(n)
        eff_n = max(n, int(pad_to)) if pad_to is not None else n
        self.ensure_cap(eff_n)
        self.sync_host_dma()
        c_chunks = [np.ascontiguousarray(c, dtype=np.uint8) for c in wire_chunks if c.shape[0] > 0]
        if n > 0:
            used_rust = False
            if self.use_cuda:
                import sts_rust_engine as _sts

                if hasattr(_sts, "unpack_wire_chunks_into_ptrs"):
                    chunk_ptrs = [(int(c.ctypes.data), int(c.shape[0])) for c in c_chunks]
                    _sts.unpack_wire_chunks_into_ptrs(chunk_ptrs, self.wire_field_ptrs(), n)
                    used_rust = True
            if not used_rust:
                hnp = self._host_np
                off = 0
                for c in c_chunks:
                    m = int(c.shape[0])
                    rec = np.frombuffer(memoryview(c), dtype=_WIRE_DTYPE, count=m)
                    for k in (
                        "tok_ints",
                        "tok_feats",
                        "pool_ids",
                        "pool_feats",
                        "pool_counts",
                        "cand_refs",
                        "cand_feats",
                        "cand_mask",
                        "pw_ints",
                        "pw_feats",
                        "mv_ints",
                        "mv_feats",
                    ):
                        np.copyto(hnp[k][off : off + m], rec[k])
                    md = rec["mode_decision"]
                    np.copyto(hnp["mode"][off : off + m], md[:, 0])
                    np.copyto(hnp["decision_type"][off : off + m], md[:, 1])
                    off += m
                if off != n:
                    raise ValueError(f"chunk row sum {off} != total_rows {n}")
        return self.stage_host_to_device(
            n, priv_mat=priv_mat, pad_to=pad_to, include_v2_counts=include_v2_counts
        )

    def stage_to_device(
        self,
        raw_bytes: bytes | bytearray | memoryview | np.ndarray,
        n: int,
        priv_mat: np.ndarray | None = None,
        pad_to: int | None = None,
        include_v2_counts: bool = False,
    ) -> tuple[dict[str, torch.Tensor], np.ndarray]:
        """Copy packed Rust wires into pinned host memory, optionally zero-pad to `pad_to`, and launch async DMA."""
        n = int(n)
        eff_n = max(n, int(pad_to)) if pad_to is not None else n
        self.ensure_cap(eff_n)
        self.sync_host_dma()
        mv = memoryview(raw_bytes)
        expected = n * UNIFIED_WIRE_BYTES
        if mv.nbytes != expected:
            raise ValueError(f"Expected {expected} wire bytes, got {mv.nbytes}")
        hnp = self._host_np
        used_rust = False
        if self.use_cuda and n >= 16:
            import sts_rust_engine as _sts

            if hasattr(_sts, "unpack_wire_chunks_into_ptrs"):
                raw_arr = np.frombuffer(mv, dtype=np.uint8).reshape(n, UNIFIED_WIRE_BYTES)
                if raw_arr.flags.c_contiguous:
                    _sts.unpack_wire_chunks_into_ptrs([(int(raw_arr.ctypes.data), n)], self.wire_field_ptrs(), n)
                    used_rust = True
        if not used_rust:
            rec = np.frombuffer(mv, dtype=_WIRE_DTYPE, count=n)
            np.copyto(hnp["tok_ints"][:n], rec["tok_ints"])
            np.copyto(hnp["tok_feats"][:n], rec["tok_feats"])
            np.copyto(hnp["pool_ids"][:n], rec["pool_ids"])
            np.copyto(hnp["pool_feats"][:n], rec["pool_feats"])
            np.copyto(hnp["pool_counts"][:n], rec["pool_counts"])
            np.copyto(hnp["cand_refs"][:n], rec["cand_refs"])
            np.copyto(hnp["cand_feats"][:n], rec["cand_feats"])
            np.copyto(hnp["cand_mask"][:n], rec["cand_mask"])
            np.copyto(hnp["pw_ints"][:n], rec["pw_ints"])
            np.copyto(hnp["pw_feats"][:n], rec["pw_feats"])
            np.copyto(hnp["mv_ints"][:n], rec["mv_ints"])
            np.copyto(hnp["mv_feats"][:n], rec["mv_feats"])
            md = rec["mode_decision"]
            np.copyto(hnp["mode"][:n], md[:, 0])
            np.copyto(hnp["decision_type"][:n], md[:, 1])
        return self.stage_host_to_device(
            n, priv_mat=priv_mat, pad_to=pad_to, include_v2_counts=include_v2_counts
        )


_PPO_WIRE_STAGING_TLS = threading.local()


def get_ppo_wire_staging(n: int, device: torch.device, include_priv: bool) -> PinnedWireStaging:
    """Thread-local reusable `PinnedWireStaging` keyed by `(device, include_priv)`."""
    cache: dict[str, PinnedWireStaging] | None = getattr(_PPO_WIRE_STAGING_TLS, "wire_cache", None)
    if cache is None:
        cache = {}
        _PPO_WIRE_STAGING_TLS.wire_cache = cache
    key = f"{device.type}:{device.index if device.index is not None else -1}:priv={int(include_priv)}"
    st = cache.get(key)
    if st is None:
        st = PinnedWireStaging(max(256, int(n)), device, include_priv=include_priv)
        cache[key] = st
    else:
        st.ensure_cap(max(1, int(n)))
    return st


class _PinnedAuxLabelStaging:
    """Thread-local CUDA-pinned staging buffers for the 15 PPO label/scalar tensors (~5 MB)."""

    _BASE_SPECS: tuple[tuple[str, tuple[int, ...], torch.dtype], ...] = (
        ("actions", (), torch.int64),
        ("acts", (), torch.int32),
        ("old_log_probs", (), torch.float32),
        ("advantages", (), torch.float32),
        ("returns", (), torch.float32),
        ("pub_returns", (), torch.float32),
        ("aux_targets", (2,), torch.float32),
        ("factored_targets", (3,), torch.float32),
        ("has_factored", (), torch.float32),
        ("tree_pis", (N_CANDS,), torch.float32),
        ("has_tree_pi", (), torch.float32),
        ("vine_v_targets", (), torch.float32),
        ("has_vine_v", (), torch.float32),
        ("combat_res_targets", (), torch.float32),
        ("has_combat_res", (), torch.float32),
        ("is_reanalyze", (), torch.float32),
        ("win_targets", (), torch.float32),
        ("dv_targets", (), torch.float32),
        ("dv_valid", (), torch.float32),
    )

    def __init__(self, max_rows: int, device: torch.device, fh_dims: int = 4) -> None:
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        self.fh_dims = max(1, int(fh_dims))
        self._specs: tuple[tuple[str, tuple[int, ...], torch.dtype], ...] = self._BASE_SPECS + (
            ("fh_targets", (self.fh_dims,), torch.float32),
            ("fh_masks", (self.fh_dims,), torch.float32),
        )
        self._cap = 0
        self._host_t: dict[str, torch.Tensor] = {}
        self._host_np: dict[str, np.ndarray] = {}
        self._dma_events: dict[str, torch.cuda.Event] = {}
        self._dma_pending: dict[str, bool] = {}
        self._alloc(max(256, int(max_rows)))

    def _sync_key_dma(self, key: str) -> None:
        if self._dma_pending.get(key, False):
            ev = self._dma_events.get(key)
            if ev is not None:
                ev.synchronize()
            self._dma_pending[key] = False

    def _alloc(self, cap: int) -> None:
        if self._cap > 0 and self.use_cuda:
            for key in list(self._dma_pending):
                self._sync_key_dma(key)
        pin = self.use_cuda
        self._host_t = {}
        self._host_np = {}
        for name, tail_shape, dtype in self._specs:
            shape = (cap, *tail_shape)
            try:
                t = torch.empty(shape, dtype=dtype, pin_memory=pin)
            except RuntimeError:
                t = torch.empty(shape, dtype=dtype, pin_memory=False)
            self._host_t[name] = t
            self._host_np[name] = t.numpy()
            if self.use_cuda and name not in self._dma_events:
                self._dma_events[name] = torch.cuda.Event()
                self._dma_pending[name] = False
        self._cap = cap

    def ensure_cap(self, n: int) -> None:
        n_i = int(n)
        if n_i > self._cap:
            self._alloc(max(n_i, self._cap * 2))

    def stage_to_device(self, key: str, arr: np.ndarray, n: int) -> torch.Tensor:
        if key not in self._host_np:
            return torch.from_numpy(arr).to(self.device, non_blocking=self.use_cuda)
        self.ensure_cap(n)
        self._sync_key_dma(key)
        np.copyto(self._host_np[key][:n], arr)
        dev_t = self._host_t[key][:n].to(self.device, non_blocking=self.use_cuda)
        if self.use_cuda:
            ev = self._dma_events.get(key)
            if ev is not None:
                ev.record(torch.cuda.current_stream(self.device))
                self._dma_pending[key] = True
        return dev_t


def _get_aux_label_staging(n: int, device: torch.device, fh_dims: int = 4) -> _PinnedAuxLabelStaging:
    cache: dict[str, _PinnedAuxLabelStaging] | None = getattr(_PPO_WIRE_STAGING_TLS, "aux_cache", None)
    if cache is None:
        cache = {}
        _PPO_WIRE_STAGING_TLS.aux_cache = cache
    fh_d = max(1, int(fh_dims))
    key = f"{device.type}:{device.index if device.index is not None else -1}:fh={fh_d}"
    st = cache.get(key)
    if st is None:
        st = _PinnedAuxLabelStaging(max(256, int(n)), device, fh_dims=fh_d)
        cache[key] = st
    else:
        st.ensure_cap(n)
    return st


class PinnedBatchUnpacker:
    """Persistent CUDA-pinned host buffer unpacking variable episode wire chunks via Rust `WorkPool`.

    Eliminates per-step `138 MB` `np.concatenate` + single-threaded numpy field copies +
    synchronous pageable H2D staging inside `compute_dual_chain_gae` and `update_unified_ppo`.
    """

    _WIRE_KEYS = (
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
    )

    def __init__(self, max_rows: int, device: torch.device) -> None:
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        self._cap = 0
        self._host_t: dict[str, torch.Tensor] = {}
        self._host_np: dict[str, np.ndarray] = {}
        self._alloc(max(256, int(max_rows)))

    def _alloc(self, cap: int) -> None:
        pin = self.use_cuda
        specs: list[tuple[str, tuple[int, ...], torch.dtype]] = [
            ("tok_ints", (cap, N_CORE, 4), torch.int32),
            ("tok_feats", (cap, N_CORE, TOK_FEAT_DIM), torch.float32),
            ("pool_ids", (cap, N_POOLS, POOL_CAP), torch.int32),
            ("pool_feats", (cap, N_POOLS, POOL_CAP, POOL_FEAT_DIM), torch.float32),
            ("pool_counts", (cap, N_POOLS), torch.float32),
            ("cand_refs", (cap, N_CANDS, 4), torch.int32),
            ("cand_feats", (cap, N_CANDS, CAND_FEAT_DIM), torch.float32),
            ("cand_mask", (cap, N_CANDS), torch.float32),
            ("mode", (cap,), torch.int32),
            ("decision_type", (cap,), torch.int32),
            ("pw_ints", (cap, PW_CAP, 2), torch.int32),
            ("pw_feats", (cap, PW_CAP, PW_FEAT_DIM), torch.float32),
            ("mv_ints", (cap, MV_CAP, 2), torch.int32),
            ("mv_feats", (cap, MV_CAP, MV_FEAT_DIM), torch.float32),
            ("priv_feats", (cap, PRIV_DIM), torch.float32),
        ]
        self._host_t = {}
        self._host_np = {}
        for name, shape, dtype in specs:
            try:
                t = torch.empty(shape, dtype=dtype, pin_memory=pin)
            except RuntimeError:
                t = torch.empty(shape, dtype=dtype, pin_memory=False)
            self._host_t[name] = t
            self._host_np[name] = t.numpy()
        self._cap = cap

    def unpack_chunks(
        self,
        wire_chunks: Sequence[np.ndarray],
        priv_chunks: Sequence[np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, torch.Tensor]]:
        """Unpack contiguous `(T_i, 16396)` uint8 chunks directly into pinned host buffers."""
        c_chunks = [np.ascontiguousarray(c, dtype=np.uint8) for c in wire_chunks if c.shape[0] > 0]
        total_rows = int(sum(int(c.shape[0]) for c in c_chunks))
        if total_rows <= 0:
            raise ValueError("PinnedBatchUnpacker received 0 total rows")
        if total_rows > self._cap:
            self._alloc(max(total_rows, self._cap * 2))

        import sts_rust_engine as _sts

        if hasattr(_sts, "unpack_wire_chunks_into_ptrs"):
            chunk_ptrs = [(int(c.ctypes.data), int(c.shape[0])) for c in c_chunks]
            dst_ptrs = [
                (int(self._host_t[k].data_ptr()), int(self._host_t[k].numel() * self._host_t[k].element_size()))
                for k in self._WIRE_KEYS
            ]
            _sts.unpack_wire_chunks_into_ptrs(chunk_ptrs, dst_ptrs, total_rows)
        else:
            off = 0
            for c in c_chunks:
                m = int(c.shape[0])
                rec = np.frombuffer(memoryview(c), dtype=_WIRE_DTYPE, count=m)
                for k in self._WIRE_KEYS:
                    if k in ("mode", "decision_type"):
                        continue
                    np.copyto(self._host_np[k][off : off + m], rec[k])
                md = rec["mode_decision"]
                np.copyto(self._host_np["mode"][off : off + m], md[:, 0])
                np.copyto(self._host_np["decision_type"][off : off + m], md[:, 1])
                off += m

        if priv_chunks is not None:
            off_p = 0
            dst_p = self._host_np["priv_feats"]
            for pc in priv_chunks:
                m_p = int(pc.shape[0])
                if m_p > 0:
                    np.copyto(dst_p[off_p : off_p + m_p], np.asarray(pc, dtype=np.float32).reshape(m_p, PRIV_DIM))
                    off_p += m_p
        else:
            self._host_np["priv_feats"][:total_rows].fill(0.0)

        np_views = {k: self._host_np[k][:total_rows] for k in self._host_np}
        t_views = {k: self._host_t[k][:total_rows] for k in self._host_t}
        return np_views, t_views

    def stage_to_gpu(self, t_views: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        nb = self.use_cuda
        return {
            k: (v if k == V2_COUNTS_KEY else v.to(self.device, non_blocking=nb))
            for k, v in t_views.items()
        }


from slay_next.training.ppo_gae import (  # noqa: E402, F401
    _POTION_STRATEGIC_WEIGHTS,
    FightEndCenter,
    UnifiedRewardConfig,
    _compute_horizon_fh_targets,
    _compute_span_tactical_res_delta,
    _extract_enemy_wire_stats,
    _fill_horizon12_fh_span,
    _run_gae,
    _wire_potion_buckets,
    ascension_to_tier,
    compute_dual_chain_gae,
    compute_fight_spans,
    compute_full_run_step_reward,
)
from slay_next.training.ppo_reservoirs import (  # noqa: E402, F401
    CANONICAL_FORK_BUCKETS,
    CombatPracticeReservoir,
    RunCheckpointReservoir,
    map_run_death_to_bucket,
)


class EMAModel:
    """Device-resident exponential moving average of `UnifiedNet` state_dict with decay warmup."""

    def __init__(self, net: UnifiedNet, decay: float = 0.95) -> None:
        self.decay = float(decay)
        self.updates: int = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in net.state_dict().items()
        }
        self._param_names: set[str] = {k for k, _ in net.named_parameters()}
        self._cached_net_id: int | None = None
        self._sh_fp: list[torch.Tensor] = []
        self._net_fp: list[torch.Tensor] = []
        self._sh_buf: list[torch.Tensor] = []
        self._net_buf: list[torch.Tensor] = []

    def _ensure_cache(self, net: UnifiedNet) -> bool:
        if self._cached_net_id == id(net):
            if (not self._net_fp or self._net_fp[0].device == self._sh_fp[0].device) and (
                not self._net_buf or self._net_buf[0].device == self._sh_buf[0].device
            ):
                return True
        net_sd = net.state_dict()
        sh_fp: list[torch.Tensor] = []
        net_fp: list[torch.Tensor] = []
        sh_buf: list[torch.Tensor] = []
        net_buf: list[torch.Tensor] = []
        for k, v in net_sd.items():
            sh_t = self.shadow.get(k)
            if sh_t is None or sh_t.shape != v.shape or sh_t.device != v.device or sh_t.dtype != v.dtype:
                return False
            if k in self._param_names and v.is_floating_point():
                sh_fp.append(sh_t)
                net_fp.append(v.detach())
            else:
                sh_buf.append(sh_t)
                net_buf.append(v.detach())
        self._sh_fp = sh_fp
        self._net_fp = net_fp
        self._sh_buf = sh_buf
        self._net_buf = net_buf
        self._cached_net_id = id(net)
        return True

    @torch.no_grad()
    def update(self, net: UnifiedNet) -> None:
        self.updates += 1
        d = min(self.decay, float(self.updates - 1) / float(self.updates + 2))
        if self._ensure_cache(net):
            if self._sh_fp:
                torch._foreach_mul_(self._sh_fp, d)
                torch._foreach_add_(self._sh_fp, self._net_fp, alpha=1.0 - d)
            if self._sh_buf:
                torch._foreach_copy_(self._sh_buf, self._net_buf)
            return
        self._cached_net_id = None
        param_names = {k for k, _ in net.named_parameters()}
        for k, v in net.state_dict().items():
            v_det = v.detach()
            if k not in self.shadow or self.shadow[k].shape != v_det.shape:
                self.shadow[k] = v_det.clone()
            else:
                sh_t = self.shadow[k]
                v_dev = v_det.to(sh_t.device)
                if k in param_names and sh_t.is_floating_point():
                    sh_t.mul_(d).add_(v_dev, alpha=1.0 - d)
                else:
                    sh_t.copy_(v_dev)

    @torch.no_grad()
    def sync_to(self, target_net: torch.nn.Module) -> None:
        """Copy EMA weights into `target_net` without host roundtrips when devices match."""
        tgt_sd = target_net.state_dict()
        src_list: list[torch.Tensor] = []
        dst_list: list[torch.Tensor] = []
        for k, dst_t in tgt_sd.items():
            src_t = self.shadow.get(k)
            if src_t is None or src_t.shape != dst_t.shape:
                continue
            if src_t.device == dst_t.device and src_t.dtype == dst_t.dtype:
                src_list.append(src_t)
                dst_list.append(dst_t)
            else:
                dst_t.copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
        if dst_list:
            torch._foreach_copy_(dst_list, src_list)

    def cpu_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        from slay_next.models.unified_net import remap_hl_proj_weights_for_shifted_bins

        self._cached_net_id = None
        shifted_hl_prefixes: set[str] = set()
        hl_resized_prefixes: set[str] = set()
        for k, v in sd.items():
            if k.endswith(".bin_centers") and k in self.shadow and self.shadow[k].shape != v.shape:
                hl_resized_prefixes.add(k[: -len(".bin_centers")])
        fh_prefixes = ("fh_pred.", "fh_res.", "fh_running_std")
        fh_shape_mismatch = any(
            (k in self.shadow and self.shadow[k].shape != v.shape)
            for k, v in sd.items()
            if k.startswith(fh_prefixes)
        )
        for k, v in sd.items():
            if (
                hl_resized_prefixes
                and any(k.startswith(f"{pfx}.") for pfx in hl_resized_prefixes)
                and (k not in self.shadow or self.shadow[k].shape != v.shape)
            ):
                continue
            if fh_shape_mismatch and k.startswith(fh_prefixes):
                continue
            if k in self.shadow and self.shadow[k].shape == v.shape:
                if k.endswith((".bin_edges", ".bin_centers")):
                    if not torch.allclose(v.detach().float().cpu(), self.shadow[k].detach().float().cpu()):
                        if k.endswith(".bin_centers"):
                            shifted_hl_prefixes.add(k[: -len(".bin_centers")])
                        continue
                self.shadow[k].copy_(v.to(device=self.shadow[k].device, dtype=self.shadow[k].dtype))
            elif (
                k in self.shadow
                and (
                    k in ("dec_emb.weight", "id_emb.weight", "aux_emb.weight", "cand_id_emb.weight")
                    or k.endswith((".dec_emb.weight", ".id_emb.weight", ".aux_emb.weight", ".cand_id_emb.weight"))
                )
                and v.ndim == 2
                and v.shape[1] == self.shadow[k].shape[1]
                and v.shape[0] < self.shadow[k].shape[0]
            ):
                dst_t = self.shadow[k]
                if k == "dec_emb.weight" or k.endswith(".dec_emb.weight"):
                    dst_t.zero_()
                dst_t[: v.shape[0]].copy_(v.to(device=dst_t.device, dtype=dst_t.dtype))
        for pfx in sorted(shifted_hl_prefixes):
            wk = f"{pfx}.proj.2.weight"
            bk = f"{pfx}.proj.2.bias"
            ck = f"{pfx}.bin_centers"
            if wk in sd and bk in sd and ck in sd and wk in self.shadow and bk in self.shadow and ck in self.shadow:
                remapped = remap_hl_proj_weights_for_shifted_bins(
                    sd[ck],
                    self.shadow[ck],
                    sd[wk],
                    sd[bk],
                )
                if remapped is not None:
                    rw, rb = remapped
                    self.shadow[wk].copy_(rw.to(device=self.shadow[wk].device, dtype=self.shadow[wk].dtype))
                    self.shadow[bk].copy_(rb.to(device=self.shadow[bk].device, dtype=self.shadow[bk].dtype))

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.shadow


class OuterDisplacementTracker:
    """Track net parameter displacement vs cumulative per-outer-step Euclidean path length."""

    def __init__(self, params: Sequence[torch.Tensor], window: int = 20) -> None:
        self.window: int = max(1, int(window))
        self.count: int = 0
        self.sum_outer_disp: float = 0.0
        self.anchor_cpu: list[torch.Tensor] = []
        self.prev_cpu: list[torch.Tensor] = []
        self.reset(params)

    @torch.no_grad()
    def reset(self, params: Sequence[torch.Tensor]) -> None:
        """Reset window anchor and previous snapshot to current `params`."""
        self.count = 0
        self.sum_outer_disp = 0.0
        self.anchor_cpu = [p.detach().float().cpu().clone() for p in params]
        self.prev_cpu = [a.clone() for a in self.anchor_cpu]

    @torch.no_grad()
    def record_step(self, params: Sequence[torch.Tensor], step_disp: float | None = None) -> float:
        """Record one outer step and return `||theta - anchor||_2 / sum(||d_theta||_2)`."""
        cur_list = [p.detach().float().cpu() for p in params]
        if len(cur_list) != len(self.anchor_cpu) or any(
            c.shape != a.shape for c, a in zip(cur_list, self.anchor_cpu)
        ):
            self.reset(cur_list)
            return 1.0

        if step_disp is None:
            step_sq = 0.0
            for cur_t, prev_t in zip(cur_list, self.prev_cpu):
                step_sq += float((cur_t - prev_t).double().pow(2).sum().item())
            cur_step_disp = math.sqrt(max(0.0, step_sq))
        else:
            cur_step_disp = max(0.0, float(step_disp))

        for prev_t, cur_t in zip(self.prev_cpu, cur_list):
            prev_t.copy_(cur_t)

        self.sum_outer_disp += cur_step_disp
        self.count += 1

        net_sq = 0.0
        for cur_t, anc_t in zip(cur_list, self.anchor_cpu):
            net_sq += float((cur_t - anc_t).double().pow(2).sum().item())
        net_disp = math.sqrt(max(0.0, net_sq))
        ratio = (net_disp / self.sum_outer_disp) if self.sum_outer_disp > 1e-12 else 1.0

        if self.count % self.window == 0:
            for anc_t, cur_t in zip(self.anchor_cpu, cur_list):
                anc_t.copy_(cur_t)
            self.sum_outer_disp = 0.0
        return float(ratio)


_IS_TREE_SPAWN_KW_CACHE: dict[type, tuple[bool, set[str]]] = {}


def spawn_is_tree_from_vec(
    tree_batch: Any,
    vec: Any,
    slots: Sequence[int],
    n_sims: int,
    seeds: Sequence[int],
    root_logits_bytes: bytes,
    root_values_bytes: bytes,
    **spawn_kw: Any,
) -> Any:
    """Call `tree_batch.spawn_from_vec(...)`, forwarding optional kwargs only when supported."""
    cls = type(tree_batch)
    cached = _IS_TREE_SPAWN_KW_CACHE.get(cls)
    if cached is None:
        try:
            params = inspect.signature(tree_batch.spawn_from_vec).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            cached = (has_var_kw, set(params.keys()))
        except (TypeError, ValueError):
            cached = (False, set())
        _IS_TREE_SPAWN_KW_CACHE[cls] = cached
    has_var_kw, supported = cached
    if (
        float(spawn_kw.get("vpub_rel_dv_eps", 0.0) or 0.0) > 0.0
        and (not has_var_kw)
        and ("vpub_rel_dv_eps" not in supported)
    ):
        raise RuntimeError(
            "Loaded sts_rust_engine does not support 'vpub_rel_dv_eps'; rebuild and sync via scripts/build_engine.py"
        )
    filtered_kw = spawn_kw if has_var_kw else {k: v for k, v in spawn_kw.items() if k in supported}
    return tree_batch.spawn_from_vec(
        vec,
        list(slots),
        int(n_sims),
        list(seeds),
        root_logits_bytes,
        root_values_bytes,
        **filtered_kw,
    )


_COMPILED_PPO_LOSS_CORE = None


def _window_denoms(
    perm_np: np.ndarray,
    mb_size: int,
    accum: int,
    mask_np: np.ndarray,
    n_mbs: int,
    floor: float = 32.0,
) -> list[float]:
    """Compute per-optimization-window denominator `max(floor, count)` on CPU."""
    n = int(len(perm_np))
    eff_end = min(n, int(n_mbs) * int(mb_size))
    step = int(accum) * int(mb_size)
    n_wins = (int(n_mbs) + int(accum) - 1) // int(accum)
    denoms: list[float] = []
    for w in range(n_wins):
        w_start = w * step
        w_end = min(eff_end, (w + 1) * step)
        cnt = float(mask_np[perm_np[w_start:w_end]].sum())
        denoms.append(max(float(floor), cnt))
    return denoms


def _prepass_policy_dists(
    ref_net: Any,
    batch: dict[str, Any],
    gpu_batch: dict[str, torch.Tensor] | None,
    gpu_resident: bool,
    nt_idx_np: np.ndarray,
    n: int,
    infer_chunk: int,
    keys: Sequence[str],
    int_keys: set[str],
    device: torch.device,
    amp_enabled: bool,
    v2_counts_all_np: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run reference-network forward pass only on active non-trivial online indices."""
    ref_net.eval()
    dt = torch.bfloat16 if amp_enabled else torch.float32
    p_all = torch.zeros((n, N_CANDS), dtype=dt, device=device)
    lp_all = torch.zeros((n, N_CANDS), dtype=dt, device=device)
    nt_n = int(nt_idx_np.size)
    if nt_n == 0:
        return p_all, lp_all

    eff_v2_counts_np: np.ndarray | None = None
    if _is_v2_model(ref_net):
        if v2_counts_all_np is not None:
            eff_v2_counts_np = np.asarray(v2_counts_all_np, dtype=np.int32)
        elif "tok_ints" in batch:
            eff_v2_counts_np = compute_v2_counts_np(batch)

    fns = getattr(ref_net, "_compiled_fns", None)
    sizes = getattr(ref_net, "_compiled_batch_sizes", None)
    blocks_ready = bool(device.type == "cuda" and fns and fns.get("blocks") is not None and sizes)
    nt_idx_dev = (
        torch.from_numpy(nt_idx_np).to(device=device, dtype=torch.long, non_blocking=True)
        if gpu_resident and gpu_batch is not None
        else None
    )

    with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        for s_i in range(0, nt_n, infer_chunk):
            e_i = min(nt_n, s_i + infer_chunk)
            cnt = e_i - s_i
            tail_bkt = (
                min((int(b) for b in sizes if cnt <= int(b) <= infer_chunk), default=cnt)
                if (blocks_ready and cnt < infer_chunk)
                else cnt
            )
            idx_np_chunk = nt_idx_np[s_i:e_i]
            if tail_bkt > cnt:
                pad_np = np.concatenate([idx_np_chunk, np.repeat(idx_np_chunk[-1:], tail_bkt - cnt)])
            else:
                pad_np = idx_np_chunk
            if gpu_resident and gpu_batch is not None and nt_idx_dev is not None:
                idx_dev = nt_idx_dev[s_i:e_i]
                if tail_bkt > cnt:
                    pad_idx = torch.cat([idx_dev, idx_dev[-1:].expand(tail_bkt - cnt)])
                    cmb = {k: gpu_batch[k].index_select(0, pad_idx) for k in keys if k != V2_COUNTS_KEY}
                else:
                    cmb = {k: gpu_batch[k].index_select(0, idx_dev) for k in keys if k != V2_COUNTS_KEY}
            else:
                cmb = {
                    k: (
                        torch.from_numpy(batch[k][pad_np]).to(device=device, dtype=torch.int32)
                        if (k in int_keys and device.type == "cuda")
                        else torch.from_numpy(batch[k][pad_np]).to(device)
                    )
                    for k in keys
                    if k != V2_COUNTS_KEY
                }
                idx_dev = torch.from_numpy(idx_np_chunk).to(device=device, dtype=torch.long)
            if eff_v2_counts_np is not None:
                cmb[V2_COUNTS_KEY] = torch.from_numpy(eff_v2_counts_np[pad_np])

            logits_c = ref_net(
                cmb, hl_detach=True, use_priv=False, compute_aux=False, compute_values=False
            )["logits"][:cnt]
            cm_c = cmb["cand_mask"][:cnt] >= 0.5
            logp_c = F.log_softmax(logits_c.float(), dim=-1)
            p_c = logp_c.exp()
            safe_lp_c = torch.where(cm_c, logp_c, torch.zeros_like(logp_c))
            p_all.index_copy_(0, idx_dev, p_c.to(dt))
            lp_all.index_copy_(0, idx_dev, safe_lp_c.to(dt))
    return p_all, lp_all


def _hl_gauss_ce_per(
    logits: torch.Tensor,
    targets: torch.Tensor,
    bin_edges: torch.Tensor,
    sigma: float,
    v_min: float,
    v_max: float,
) -> torch.Tensor:
    t = targets.float().unsqueeze(-1)
    edges = bin_edges.to(device=t.device, dtype=torch.float32)
    t_clamped = torch.clamp(t, min=v_min, max=v_max)
    denom = max(1e-6, float(sigma) * 1.4142135623730951)
    cdf = 0.5 * (1.0 + torch.erf((edges - t_clamped) / denom))
    probs = torch.clamp(cdf[..., 1:] - cdf[..., :-1], min=0.0)
    probs = probs / torch.clamp(probs.sum(dim=-1, keepdim=True), min=1e-8)
    log_p = F.log_softmax(logits.float(), dim=-1)
    return -(probs * log_p).sum(dim=-1)


def _ppo_loss_core(
    logits: torch.Tensor,
    v_priv_s: torch.Tensor,
    v_priv_full: torch.Tensor,
    v_pub_s: torch.Tensor,
    v_pub_out: torch.Tensor,
    priv_hl_logits: torch.Tensor | None,
    pub_hl_logits: torch.Tensor | None,
    aux_out: torch.Tensor,
    fh_out: torch.Tensor | None,
    factored_out: torch.Tensor | None,
    act_t: torch.Tensor,
    old_lp_t: torch.Tensor,
    adv_t: torch.Tensor,
    ret_t: torch.Tensor,
    pub_ret_t: torch.Tensor,
    aux_t: torch.Tensor,
    fh_t: torch.Tensor,
    cand_mask: torch.Tensor,
    decision_type: torch.Tensor,
    ema_p_mb: torch.Tensor | None,
    ema_lp_mb: torch.Tensor | None,
    tree_pi_t: torch.Tensor | None,
    has_tree_t: torch.Tensor | None,
    fact_t: torch.Tensor | None,
    has_fact_t: torch.Tensor | None,
    hl_c_edges: torch.Tensor,
    hl_c_sigma: float,
    hl_c_vmin: float,
    hl_c_vmax: float,
    hl_m_edges: torch.Tensor,
    hl_m_sigma: float,
    hl_m_vmin: float,
    hl_m_vmax: float,
    phl_c_edges: torch.Tensor,
    phl_c_sigma: float,
    phl_c_vmin: float,
    phl_c_vmax: float,
    phl_m_edges: torch.Tensor,
    phl_m_sigma: float,
    phl_m_vmin: float,
    phl_m_vmax: float,
    clip_eps: float | torch.Tensor,
    vf_coef: float,
    hl_coef: float,
    aux_coef: float,
    fh_coef: float,
    pub_distill_coef: float,
    ent_coef_combat: torch.Tensor,
    ent_coef_macro: torch.Tensor,
    ema_kl_coef: float,
    tree_distill_coef: float,
    factored_coef: float,
    mask_trivial_policy: bool,
    tactical_pub_combat: bool,
    mode_t: torch.Tensor | None = None,
    macro_pi_weight: float = 1.0,
    macro_cont_pub_combat: bool = False,
    vine_v_t: torch.Tensor | None = None,
    has_vine_v_t: torch.Tensor | None = None,
    vine_v_coef: float = 0.0,
    v_res_pred: torch.Tensor | None = None,
    res_t: torch.Tensor | None = None,
    has_res_t: torch.Tensor | None = None,
    combat_res_coef: float = 0.0,
    fh_mask_t: torch.Tensor | None = None,
    fh_sd_t: torch.Tensor | None = None,
    horizon12_fh: bool = False,
    ks_p_mb: torch.Tensor | None = None,
    ks_lp_mb: torch.Tensor | None = None,
    act_lvl_t: torch.Tensor | None = None,
    kickstart_coef: torch.Tensor | float = 0.0,
    kickstart_act1_mult: float = 2.0,
    is_reanalyze_t: torch.Tensor | None = None,
    reanalyze_kl_coef: float = 0.0,
    factored_combat_critic: bool = False,
    pub_win_logit: torch.Tensor | None = None,
    pub_dv_hl_logits: torch.Tensor | None = None,
    priv_win_logit: torch.Tensor | None = None,
    priv_dv_hl_logits: torch.Tensor | None = None,
    win_t: torch.Tensor | None = None,
    dv_t: torch.Tensor | None = None,
    dv_valid_t: torch.Tensor | None = None,
    dv_edges: torch.Tensor | None = None,
    dv_sigma: float = 0.02,
    dv_vmin: float = -0.45,
    dv_vmax: float = 0.45,
    pdv_edges: torch.Tensor | None = None,
    pdv_sigma: float = 0.02,
    pdv_vmin: float = -0.45,
    pdv_vmax: float = 0.45,
    re_win_denom: float | None = None,
    rem_in_window: float = 1.0,
    re_win_scale_t: torch.Tensor | None = None,
    prox_lp_mb: torch.Tensor | None = None,
    ewma_is_clip: float = 0.0,
    cand_refs_t: torch.Tensor | None = None,
    cand_feats_t: torch.Tensor | None = None,
    uniform_kl_table_t: torch.Tensor | None = None,
    explore_table_t: torch.Tensor | None = None,
    combat_temp_t: torch.Tensor | None = None,
    val_w_t: torch.Tensor | None = None,
    ipw_value: bool = True,
    ht_scale_t: torch.Tensor | None = None,
    pair_supervise_pub: bool = True,
    return_diag: bool = False,
    pack_stats: bool = False,
) -> tuple[torch.Tensor, ...]:
    logits_f = logits.float()
    log_probs_all = F.log_softmax(logits_f, dim=-1)
    valid_mask = cand_mask >= 0.5

    u_choice: torch.Tensor | None = None
    if (explore_table_t is not None or uniform_kl_table_t is not None) and (
        cand_refs_t is not None and cand_feats_t is not None
    ):
        u_choice = compute_choice_uniform_probs(cand_mask, cand_refs_t, cand_feats_t, decision_type)

    if explore_table_t is not None or combat_temp_t is not None:
        beh_lp_all = behavior_log_probs_all(
            logits_f, valid_mask, u_choice, decision_type, explore_table_t, combat_temp_t
        )
    else:
        beh_lp_all = log_probs_all
    new_beh_lp = beh_lp_all.gather(1, act_t.unsqueeze(-1)).squeeze(-1)

    if is_reanalyze_t is not None:
        re_f = (is_reanalyze_t >= 0.5).float()
        non_re_f = 1.0 - re_f
    else:
        re_f = None
        non_re_f = None

    if mask_trivial_policy:
        nt_f = (valid_mask.sum(dim=-1) > 1).float()
        if non_re_f is not None:
            nt_f = nt_f * non_re_f
        nt_denom = nt_f.sum().clamp(min=1.0)
    elif non_re_f is not None:
        nt_f = non_re_f
        nt_denom = nt_f.sum().clamp(min=1.0)
    else:
        nt_f = None
        nt_denom = None

    is_combat = (decision_type == 0) | (decision_type == 8)
    c_f = is_combat.float()
    m_f = (~is_combat).float()

    log_ratio = (new_beh_lp - old_lp_t).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    if prox_lp_mb is not None:
        prox_log_ratio = (new_beh_lp - prox_lp_mb.float()).clamp(-20.0, 20.0)
        prox_ratio = torch.exp(prox_log_ratio)
        is_log_ratio = (prox_lp_mb.float() - old_lp_t).clamp(-20.0, 20.0)
        is_weight = torch.exp(is_log_ratio)
        if float(ewma_is_clip) > 0.0:
            is_weight = is_weight.clamp(max=float(ewma_is_clip))
        is_weight = is_weight.detach()
        surr1 = is_weight * prox_ratio * adv_t
        surr2 = is_weight * torch.clamp(prox_ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
        pi_per = -torch.min(surr1, surr2)
        prox_kl_per: torch.Tensor | None = (prox_ratio - 1.0) - prox_log_ratio
        clip_per = ((prox_ratio - 1.0).abs() > clip_eps).float()
    else:
        surr1 = ratio * adv_t
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
        pi_per = -torch.min(surr1, surr2)
        prox_kl_per = None
        clip_per = ((ratio - 1.0).abs() > clip_eps).float()

    vw_all = val_w_t.float() if val_w_t is not None else None
    vw = vw_all if (vw_all is not None and ipw_value) else None
    vw_sum = vw.sum().clamp(min=1.0) if vw is not None else None
    mb_len_f = float(logits.shape[0])

    def _ht_denom(ht_idx: int, raw_sum: torch.Tensor) -> torch.Tensor:
        if ht_scale_t is None:
            return raw_sum.clamp(min=1.0)
        s = ht_scale_t[ht_idx]
        return torch.where(s > 0.0, mb_len_f * s, torch.ones_like(s))

    def _ht_val_denom(ht_idx: int, raw_sum: torch.Tensor) -> torch.Tensor:
        if ht_scale_t is None or (not ipw_value):
            return raw_sum.clamp(min=1.0)
        s = ht_scale_t[ht_idx]
        return torch.where(s > 0.0, mb_len_f * s, torch.ones_like(s))

    nt_mask = nt_f if nt_f is not None else torch.ones_like(pi_per)
    nt_w = (nt_mask * vw_all) if vw_all is not None else nt_mask
    has_nt_weight = (nt_f is not None and nt_denom is not None) or (vw_all is not None)
    nt_w_denom = _ht_denom(1, nt_w.sum()) if has_nt_weight else None
    if float(macro_pi_weight) == 1.0:
        if has_nt_weight and nt_w_denom is not None:
            pi_loss = (pi_per * nt_w).sum() / nt_w_denom
        else:
            pi_loss = pi_per.mean()
    else:
        w_i = torch.where(is_combat, torch.ones_like(pi_per), torch.full_like(pi_per, float(macro_pi_weight)))
        w_nt = w_i * nt_w
        pi_loss = (pi_per * w_nt).sum() / _ht_denom(2, w_nt.sum())

    probs = log_probs_all.exp()
    safe_logp = torch.where(valid_mask, log_probs_all, torch.zeros_like(log_probs_all))
    ent_per = -(probs * safe_logp).sum(dim=-1)
    ent_coef = torch.where(is_combat, ent_coef_combat, ent_coef_macro)
    # Non-negative Schulman k3 KL estimator: E[(r - 1) - log(r)] >= 0 (never cancels across batches)
    kl_per = (ratio - 1.0) - log_ratio
    if has_nt_weight and nt_w_denom is not None:
        ent_loss = -((ent_coef * ent_per) * nt_w).sum() / nt_w_denom
        ent_stat = (ent_per * nt_w).sum() / nt_w_denom
        approx_kl = (kl_per * nt_w).sum() / nt_w_denom
        clip_frac = (clip_per * nt_w).sum() / nt_w_denom
        prox_kl = (
            (prox_kl_per * nt_w).sum() / nt_w_denom
            if prox_kl_per is not None
            else torch.zeros((), device=logits.device, dtype=torch.float32)
        )
    else:
        ent_loss = -(ent_coef * ent_per).mean()
        ent_stat = ent_per.mean()
        approx_kl = kl_per.mean()
        clip_frac = clip_per.mean()
        prox_kl = (
            prox_kl_per.mean()
            if prox_kl_per is not None
            else torch.zeros((), device=logits.device, dtype=torch.float32)
        )

    c_nt = nt_w * c_f
    m_nt = nt_w * m_f
    pi_c_sum = (pi_per * c_nt).sum()
    pi_m_sum = (pi_per * m_nt).sum()
    ent_c_sum = (ent_per * c_nt).sum()
    ent_m_sum = (ent_per * m_nt).sum()
    c_nt_sum = c_nt.sum()
    m_nt_sum = m_nt.sum()

    v_priv_sf = v_priv_s.float()
    v_priv_full_f = v_priv_full.float()
    v_pub_sf = v_pub_s.float()
    v_pub_out_f = v_pub_out.float()
    ret_f = ret_t.float()
    use_pub_ret = tactical_pub_combat or macro_cont_pub_combat or factored_combat_critic
    pub_target_f = pub_ret_t.float() if use_pub_ret else ret_f
    m_cnt_all = (m_f * vw_all).sum() if vw_all is not None else m_f.sum()

    if factored_combat_critic:
        c_loss_m = c_f * non_re_f if non_re_f is not None else c_f
        c_loss_w = c_loss_m * vw if vw is not None else c_loss_m
        m_w = m_f * vw if vw is not None else m_f
        c_loss_denom = _ht_val_denom(3, c_loss_w.sum()) if vw is not None else c_loss_w.sum().clamp(min=1.0)
        m_denom = _ht_val_denom(9, m_w.sum()) if vw is not None else m_w.sum().clamp(min=1.0)
        v_priv_macro_loss = ((v_priv_sf - ret_f).pow(2) * m_w).sum() / m_denom
        v_pub_macro_loss = ((v_pub_sf - pub_target_f).pow(2) * m_w).sum() / m_denom
        win_tgt_f = win_t.float() if win_t is not None else aux_t[:, 0].float()
        if priv_win_logit is not None:
            bce_priv = F.binary_cross_entropy_with_logits(priv_win_logit.float(), win_tgt_f, reduction="none")
            priv_win_bce = (bce_priv * c_loss_w).sum() / c_loss_denom
        else:
            priv_win_bce = torch.zeros((), device=logits.device, dtype=torch.float32)
        if pub_win_logit is not None:
            bce_pub = F.binary_cross_entropy_with_logits(pub_win_logit.float(), win_tgt_f, reduction="none")
            pub_win_bce = (bce_pub * c_loss_w).sum() / c_loss_denom
        else:
            pub_win_bce = torch.zeros((), device=logits.device, dtype=torch.float32)
        v_priv_loss = v_priv_macro_loss + priv_win_bce
        v_pub_loss = v_pub_macro_loss + pub_win_bce
        v_distill_loss = ((v_pub_sf - v_priv_full_f).pow(2) * m_w).sum() / m_denom
        v_loss = v_priv_loss + v_pub_loss + pub_distill_coef * v_distill_loss

        eval_m = c_loss_w + m_w
        v_pub_err_sq = ((v_pub_out_f - pub_target_f) ** 2) * eval_m
        v_pub_sq_sum = v_pub_err_sq.sum()
        v_c_sq_sum = (v_pub_err_sq * c_f).sum()
        v_m_sq_sum = (v_pub_err_sq * m_f).sum()
        v_c_cnt = c_loss_w.sum()
        v_m_cnt = m_w.sum()

        hl_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
        if priv_hl_logits is not None:
            hl_m_all = _hl_gauss_ce_per(priv_hl_logits.float(), ret_f, hl_m_edges, hl_m_sigma, hl_m_vmin, hl_m_vmax)
            hl_loss = hl_loss + (hl_m_all * m_w).sum() / m_denom
        if pub_hl_logits is not None:
            phl_m = _hl_gauss_ce_per(pub_hl_logits.float(), pub_target_f, phl_m_edges, phl_m_sigma, phl_m_vmin, phl_m_vmax)
            hl_loss = hl_loss + (phl_m * m_w).sum() / m_denom

        dv_tgt_f = dv_t.float() if dv_t is not None else torch.zeros_like(ret_f)
        dv_val_f = (dv_valid_t.float() > 0.5).float() if dv_valid_t is not None else torch.zeros_like(ret_f)
        dv_mask = c_loss_m * dv_val_f
        dv_w = dv_mask * vw if vw is not None else dv_mask
        dv_denom = _ht_val_denom(5, dv_w.sum()) if vw is not None else dv_w.sum().clamp(min=1.0)
        if priv_dv_hl_logits is not None and dv_edges is not None:
            dv_ce_priv = _hl_gauss_ce_per(priv_dv_hl_logits.float(), dv_tgt_f, dv_edges, dv_sigma, dv_vmin, dv_vmax)
            hl_loss = hl_loss + (dv_ce_priv * dv_w).sum() / dv_denom
        if pub_dv_hl_logits is not None and pdv_edges is not None:
            dv_ce_pub = _hl_gauss_ce_per(pub_dv_hl_logits.float(), dv_tgt_f, pdv_edges, pdv_sigma, pdv_vmin, pdv_vmax)
            hl_loss = hl_loss + (dv_ce_pub * dv_w).sum() / dv_denom
    elif vw is not None:
        assert vw_sum is not None
        val_row_denom = _ht_val_denom(0, vw_sum)
        v_priv_loss = ((v_priv_sf - ret_f).pow(2) * vw).sum() / val_row_denom
        if macro_cont_pub_combat and mode_t is not None:
            pub_mask = ((mode_t == 1) | (~is_combat)).float()
            pub_w = pub_mask * vw
            pub_denom = _ht_val_denom(4, pub_w.sum())
            v_pub_loss = ((v_pub_sf - pub_target_f).pow(2) * pub_w).sum() / pub_denom
            v_pub_err_sq = ((v_pub_out_f - pub_target_f) ** 2) * pub_w
            v_pub_sq_sum = v_pub_err_sq.sum()
            v_c_sq_sum = (v_pub_err_sq * c_f).sum()
            v_m_sq_sum = (v_pub_err_sq * m_f).sum()
            v_c_cnt = (c_f * pub_w).sum()
            v_m_cnt = (m_f * pub_w).sum()
        else:
            pub_w = None
            v_pub_loss = ((v_pub_sf - pub_target_f).pow(2) * vw).sum() / val_row_denom
            v_pub_err_sq = ((v_pub_out_f - pub_target_f) ** 2) * vw
            v_pub_sq_sum = v_pub_err_sq.sum()
            v_c_sq_sum = (v_pub_err_sq * c_f).sum()
            v_m_sq_sum = (v_pub_err_sq * m_f).sum()
            v_c_cnt = (c_f * vw).sum()
            v_m_cnt = (m_f * vw).sum()

        if use_pub_ret:
            m_w = m_f * vw
            v_distill_loss = ((v_pub_sf - v_priv_full_f).pow(2) * m_w).sum() / _ht_val_denom(9, m_w.sum())
        else:
            v_distill_loss = ((v_pub_sf - v_priv_full_f).pow(2) * vw).sum() / val_row_denom
        v_loss = v_priv_loss + v_pub_loss + pub_distill_coef * v_distill_loss

        if priv_hl_logits is not None:
            priv_hl_f = priv_hl_logits.float()
            hl_c_all = _hl_gauss_ce_per(priv_hl_f, ret_f, hl_c_edges, hl_c_sigma, hl_c_vmin, hl_c_vmax)
            hl_m_all = _hl_gauss_ce_per(priv_hl_f, ret_f, hl_m_edges, hl_m_sigma, hl_m_vmin, hl_m_vmax)
            hl_loss = (torch.where(is_combat, hl_c_all, hl_m_all) * vw).sum() / val_row_denom
        else:
            hl_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

        if pub_hl_logits is not None:
            pub_hl_f = pub_hl_logits.float()
            phl_c = _hl_gauss_ce_per(pub_hl_f, pub_target_f, phl_c_edges, phl_c_sigma, phl_c_vmin, phl_c_vmax)
            phl_m = _hl_gauss_ce_per(pub_hl_f, pub_target_f, phl_m_edges, phl_m_sigma, phl_m_vmin, phl_m_vmax)
            phl_per = torch.where(is_combat, phl_c, phl_m)
            if pub_w is not None:
                hl_loss = hl_loss + (phl_per * pub_w).sum() / _ht_val_denom(4, pub_w.sum())
            else:
                hl_loss = hl_loss + (phl_per * vw).sum() / val_row_denom
    else:
        v_priv_loss = F.mse_loss(v_priv_sf, ret_f)
        if macro_cont_pub_combat and mode_t is not None:
            # Isolate mode==0 combat practice ([0, 1.25]) from mode==1 macro_cont ([0.05, 3.49])
            pub_mask = ((mode_t == 1) | (~is_combat)).float()
            pub_denom = pub_mask.sum().clamp(min=1.0)
            v_pub_loss = ((v_pub_sf - pub_target_f).pow(2) * pub_mask).sum() / pub_denom
            v_pub_err_sq = ((v_pub_out_f - pub_target_f) ** 2) * pub_mask
            v_pub_sq_sum = v_pub_err_sq.sum()
            v_c_sq_sum = (v_pub_err_sq * c_f).sum()
            v_m_sq_sum = (v_pub_err_sq * m_f).sum()
            v_c_cnt = (c_f * pub_mask).sum()
            v_m_cnt = (m_f * pub_mask).sum()
        else:
            pub_mask = None
            v_pub_loss = F.mse_loss(v_pub_sf, pub_target_f)
            v_pub_err_sq = (v_pub_out_f - pub_target_f) ** 2
            v_pub_sq_sum = v_pub_err_sq.sum()
            v_c_sq_sum = (v_pub_err_sq * c_f).sum()
            v_m_sq_sum = (v_pub_err_sq * m_f).sum()
            v_c_cnt = c_f.sum()
            v_m_cnt = m_f.sum()

        if use_pub_ret:
            v_distill_loss = ((v_pub_sf - v_priv_full_f).pow(2) * m_f).sum() / m_f.sum().clamp(min=1.0)
        else:
            v_distill_loss = F.mse_loss(v_pub_sf, v_priv_full_f)
        v_loss = v_priv_loss + v_pub_loss + pub_distill_coef * v_distill_loss

        if priv_hl_logits is not None:
            priv_hl_f = priv_hl_logits.float()
            hl_c_all = _hl_gauss_ce_per(priv_hl_f, ret_f, hl_c_edges, hl_c_sigma, hl_c_vmin, hl_c_vmax)
            hl_m_all = _hl_gauss_ce_per(priv_hl_f, ret_f, hl_m_edges, hl_m_sigma, hl_m_vmin, hl_m_vmax)
            hl_loss = torch.where(is_combat, hl_c_all, hl_m_all).mean()
        else:
            hl_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

        if pub_hl_logits is not None:
            pub_hl_f = pub_hl_logits.float()
            phl_c = _hl_gauss_ce_per(pub_hl_f, pub_target_f, phl_c_edges, phl_c_sigma, phl_c_vmin, phl_c_vmax)
            phl_m = _hl_gauss_ce_per(pub_hl_f, pub_target_f, phl_m_edges, phl_m_sigma, phl_m_vmin, phl_m_vmax)
            phl_per = torch.where(is_combat, phl_c, phl_m)
            if pub_mask is not None:
                hl_loss = hl_loss + (phl_per * pub_mask).sum() / pub_mask.sum().clamp(min=1.0)
            else:
                hl_loss = hl_loss + phl_per.mean()

    if vw is not None:
        assert vw_sum is not None
        aux_per = F.smooth_l1_loss(aux_out.float(), aux_t.float(), reduction="none").mean(dim=-1)
        aux_loss = (aux_per * vw).sum() / _ht_val_denom(0, vw_sum)
    else:
        aux_loss = F.smooth_l1_loss(aux_out.float(), aux_t.float())

    if fh_out is not None:
        fh_pred = fh_out.gather(1, act_t.view(-1, 1, 1).expand(-1, 1, fh_t.shape[1])).squeeze(1).float()
        if horizon12_fh and fh_sd_t is not None:
            fm = (fh_mask_t.float() if fh_mask_t is not None else torch.ones_like(fh_pred)) * c_f.unsqueeze(-1)
            if vw_all is not None:
                fm = fm * vw_all.unsqueeze(-1)
            fh_norm_sq = ((fh_pred - fh_t.float()) / fh_sd_t.float().clamp(min=1e-3).unsqueeze(0)) ** 2
            fh_loss = (fh_norm_sq * fm).sum() / _ht_denom(6, fm.sum())
        else:
            fh_per = F.smooth_l1_loss(fh_pred, fh_t.float(), reduction="none").mean(dim=-1)
            fh_c_f = c_f * (1.0 - re_f) if re_f is not None else c_f
            if vw_all is not None:
                fh_c_f = fh_c_f * vw_all
            fh_loss = (fh_per * fh_c_f).sum() / _ht_denom(3, fh_c_f.sum())
    else:
        fh_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    if ema_p_mb is not None and ema_lp_mb is not None:
        ema_per = (ema_p_mb.float() * (ema_lp_mb.float() - safe_logp)).sum(dim=-1).clamp(min=0.0)
        if has_nt_weight and nt_w_denom is not None:
            ema_kl_loss = (ema_per * nt_w).sum() / nt_w_denom
        else:
            ema_kl_loss = ema_per.mean()
    else:
        ema_kl_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    if ks_p_mb is not None and ks_lp_mb is not None:
        ks_per = (ks_p_mb.float() * (ks_lp_mb.float() - safe_logp)).sum(dim=-1).clamp(min=0.0)
        ks_w = nt_w
        if act_lvl_t is not None and float(kickstart_act1_mult) != 1.0:
            ks_w = ks_w * torch.where(
                act_lvl_t == 1,
                torch.full_like(ks_per, float(kickstart_act1_mult)),
                torch.ones_like(ks_per),
            )
        ks_kl_loss = (ks_per * ks_w).sum() / _ht_denom(1, nt_w.sum())
    else:
        ks_kl_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    row_denom = _ht_denom(0, vw_all.sum()) if vw_all is not None else mb_len_f
    if tree_pi_t is not None and has_tree_t is not None and tree_distill_coef > 0.0:
        t_mask_f = (has_tree_t > 0.5).float()
        if re_f is not None:
            t_mask_f = t_mask_f * (1.0 - re_f)
        if vw_all is not None:
            t_mask_f = t_mask_f * vw_all
        t_ce_per = -(tree_pi_t.float() * safe_logp).sum(dim=-1)
        tree_loss = (t_ce_per * t_mask_f).sum() / row_denom
    else:
        tree_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    if tree_pi_t is not None and has_tree_t is not None and re_f is not None and float(reanalyze_kl_coef) > 0.0:
        re_mask_f = ((has_tree_t > 0.5) & (re_f >= 0.5)).float()
        re_cnt = re_mask_f.sum()
        tree_pi_f = tree_pi_t.float()
        re_lp_t = torch.where(tree_pi_f > 1e-8, torch.log(tree_pi_f.clamp(min=1e-8)), torch.zeros_like(tree_pi_f))
        re_kl_per = (tree_pi_f * (re_lp_t - safe_logp)).sum(dim=-1).clamp(min=0.0)
        if re_win_scale_t is not None:
            reanalyze_loss = torch.where(
                re_cnt > 0.5,
                (re_kl_per * re_mask_f).sum() * re_win_scale_t.float(),
                torch.zeros((), device=logits.device, dtype=torch.float32),
            )
        elif re_win_denom is not None and float(re_win_denom) > 0.0:
            reanalyze_loss = torch.where(
                re_cnt > 0.5,
                (re_kl_per * re_mask_f).sum() * (float(rem_in_window) / float(re_win_denom)),
                torch.zeros((), device=logits.device, dtype=torch.float32),
            )
        else:
            reanalyze_loss = torch.where(
                re_cnt > 0.5,
                (re_kl_per * re_mask_f).sum() / re_cnt.clamp(min=32.0),
                torch.zeros((), device=logits.device, dtype=torch.float32),
            )
    else:
        reanalyze_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    if factored_out is not None and fact_t is not None and has_fact_t is not None and factored_coef > 0.0:
        f_mask_f = (has_fact_t > 0.5).float()
        if vw_all is not None:
            f_mask_f = f_mask_f * vw_all
        f_pred = factored_out.float()
        f_tgt = fact_t.float()
        l_rem = F.smooth_l1_loss(f_pred[:, 0], f_tgt[:, 0], reduction="none")
        l_act = F.binary_cross_entropy_with_logits(f_pred[:, 1], f_tgt[:, 1], reduction="none")
        l_hrt = F.binary_cross_entropy_with_logits(f_pred[:, 2], f_tgt[:, 2], reduction="none")
        fact_loss = ((l_rem + 0.5 * l_act + 0.5 * l_hrt) * f_mask_f).sum() / row_denom
    else:
        fact_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    if has_vine_v_t is not None and vine_v_t is not None and vine_v_coef > 0.0:
        vv_mask = (has_vine_v_t > 0.5).float() * m_f
        vv_cnt = vv_mask.sum()
        vv_tgt = vine_v_t.float()
        if pair_supervise_pub:
            vv_err = (v_pub_sf - vv_tgt).pow(2) + 0.5 * (v_priv_sf - vv_tgt).pow(2)
            # Wave 3 Audit H3: also calibrate HL-Gauss macro heads when active so deployment V_macro improves in hl/blend modes
            if pub_hl_logits is not None:
                vv_err = vv_err + _hl_gauss_ce_per(
                    pub_hl_logits.float(), vv_tgt, phl_m_edges, phl_m_sigma, phl_m_vmin, phl_m_vmax
                )
            if priv_hl_logits is not None:
                vv_err = vv_err + 0.5 * _hl_gauss_ce_per(
                    priv_hl_logits.float(), vv_tgt, hl_m_edges, hl_m_sigma, hl_m_vmin, hl_m_vmax
                )
        else:
            vv_err = (v_priv_sf - vv_tgt).pow(2)
            if priv_hl_logits is not None:
                vv_err = vv_err + _hl_gauss_ce_per(
                    priv_hl_logits.float(), vv_tgt, hl_m_edges, hl_m_sigma, hl_m_vmin, hl_m_vmax
                )
        vine_v_loss = torch.where(
            vv_cnt > 0.5,
            (vv_err * vv_mask).sum() / vv_cnt.clamp(min=1.0),
            torch.zeros((), device=logits.device, dtype=torch.float32),
        )
    else:
        vine_v_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    if (
        (not factored_combat_critic)
        and v_res_pred is not None
        and res_t is not None
        and has_res_t is not None
        and combat_res_coef > 0.0
        and mode_t is not None
    ):
        res_mask_f = ((has_res_t > 0.5) & (mode_t == 1) & is_combat).float()
        if vw is not None:
            res_mask_f = res_mask_f * vw
        res_cnt = res_mask_f.sum()
        res_err = F.smooth_l1_loss(v_res_pred.float(), res_t.float(), beta=0.05, reduction="none")
        res_denom = _ht_val_denom(8, res_cnt) if vw is not None else res_cnt.clamp(min=1.0)
        v_res_loss = torch.where(
            res_cnt > 0.5,
            (res_err * res_mask_f).sum() / res_denom,
            torch.zeros((), device=logits.device, dtype=torch.float32),
        )
    else:
        v_res_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    if uniform_kl_table_t is not None and u_choice is not None:
        ukl_per = uniform_kl_loss_per(log_probs_all, valid_mask, u_choice)
        ukl_w = uniform_kl_table_t[decision_type.long().clamp(0, 11)] * nt_w
        ukl_denom = nt_w_denom if (has_nt_weight and nt_w_denom is not None) else mb_len_f
        ukl_loss = (ukl_per * ukl_w).sum() / ukl_denom
    else:
        ukl_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

    loss = (
        pi_loss
        + ent_loss
        + vf_coef * v_loss
        + hl_coef * hl_loss
        + aux_coef * aux_loss
        + fh_coef * fh_loss
        + ema_kl_coef * ema_kl_loss
        + kickstart_coef * ks_kl_loss
        + tree_distill_coef * tree_loss
        + float(reanalyze_kl_coef) * reanalyze_loss
        + factored_coef * fact_loss
        + vine_v_coef * vine_v_loss
        + combat_res_coef * v_res_loss
        + ukl_loss
    )
    stats_30 = (
        pi_loss.detach(),
        v_loss.detach(),
        v_pub_loss.detach(),
        v_priv_loss.detach(),
        v_pub_sq_sum.detach(),
        hl_loss.detach(),
        fh_loss.detach(),
        ema_kl_loss.detach(),
        tree_loss.detach(),
        fact_loss.detach(),
        ent_stat.detach(),
        approx_kl.detach(),
        pi_c_sum.detach(),
        pi_m_sum.detach(),
        ent_c_sum.detach(),
        ent_m_sum.detach(),
        c_nt_sum.detach(),
        m_nt_sum.detach(),
        v_c_sq_sum.detach(),
        v_m_sq_sum.detach(),
        v_c_cnt.detach(),
        v_m_cnt.detach(),
        m_cnt_all.detach(),
        vine_v_loss.detach(),
        ks_kl_loss.detach(),
        reanalyze_loss.detach(),
        v_res_loss.detach(),
        clip_frac.detach(),
        prox_kl.detach(),
        ukl_loss.detach(),
    )
    if pack_stats:
        return (loss, torch.stack([t.float() for t in stats_30]))
    if return_diag:
        return (loss, *stats_30)
    return (loss, *stats_30[:-3])


def enable_compiled_ppo_loss(mode: str = "default") -> bool:
    """Compile `_ppo_loss_core` with TorchInductor to fuse pointwise/HL-Gauss/KL ops."""
    global _COMPILED_PPO_LOSS_CORE
    if not hasattr(torch, "compile"):
        return False
    try:
        _COMPILED_PPO_LOSS_CORE = torch.compile(_ppo_loss_core, dynamic=False, mode=mode)
        return True
    except Exception:
        _COMPILED_PPO_LOSS_CORE = None
        return False


def disable_compiled_ppo_loss() -> None:
    global _COMPILED_PPO_LOSS_CORE
    _COMPILED_PPO_LOSS_CORE = None


def _stage_aux_wires_for_ppo(
    wire_chunks: Sequence[np.ndarray],
    raw_n: int,
    priv_cat: np.ndarray | None,
    device: torch.device,
    net_blocks_compiled: bool,
    net_sizes: Sequence[int] | None,
    *,
    pad_floor: int = 128,
    attach_v2_counts: bool = False,
) -> dict[str, torch.Tensor]:
    """Stage auxiliary wire chunks (pair / t0_cv / terminal V_res) onto `device` with optional bucket padding."""
    pad_n: int | None = None
    if net_blocks_compiled and net_sizes:
        cand_n = min((int(b) for b in net_sizes if int(b) >= raw_n), default=None)
        if cand_n is not None and cand_n <= max(int(pad_floor), 2 * raw_n):
            pad_n = cand_n
    include_priv = priv_cat is not None
    if device.type == "cuda":
        st = get_ppo_wire_staging(max(raw_n, pad_n or raw_n), device, include_priv=include_priv)
        dev_d, _ = st.stage_chunks_to_device(
            wire_chunks, raw_n, priv_mat=priv_cat, pad_to=pad_n, include_v2_counts=attach_v2_counts
        )
        return dev_d
    w_cat = np.concatenate(list(wire_chunks), axis=0) if len(wire_chunks) > 1 else np.ascontiguousarray(wire_chunks[0], dtype=np.uint8)
    arr = decode_wire_contiguous(w_cat, raw_n, privs=priv_cat, copy=True, int32_indices=False)
    out_d = {
        k: torch.from_numpy(v).to(device)
        for k, v in arr.items()
        if (include_priv or k != "priv_feats")
    }
    if attach_v2_counts:
        out_d[V2_COUNTS_KEY] = torch.from_numpy(compute_v2_counts_np(arr))
    return out_d


def update_unified_ppo(
    net: UnifiedNet,
    opt: torch.optim.Optimizer,
    batch: dict[str, np.ndarray],
    device: torch.device,
    minibatch: int = 512,
    grad_accum: int = 4,
    epochs: int = 2,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    hl_coef: float = 0.25,
    aux_coef: float = 0.10,
    fh_coef: float = 0.10,
    ent_coef_combat: float = 0.01,
    ent_coef_macro: float = 0.02,
    max_grad_norm: float = 1.0,
    use_bf16: bool = True,
    seed: int = 1,
    pub_distill_coef: float = 0.25,
    pub_hl_beta: float | None = None,
    ema_net: UnifiedNet | None = None,
    ema_kl_coef: float = 0.0,
    tree_distill_coef: float = 0.0,
    factored_coef: float = 0.15,
    use_compile: bool = False,
    mask_trivial_policy: bool = False,
    max_approx_kl: float = 0.0,
    combat_pub_target: str = "legacy",
    pre_staged_gpu_obs: dict[str, torch.Tensor] | None = None,
    drop_last_tail: bool | None = None,
    macro_pi_weight: float = 1.0,
    hl_beta: float | None = None,
    vine_v_coef: float = 0.0,
    macro_pair_batch: dict[str, np.ndarray] | None = None,
    macro_vine_pair_coef: float = 0.0,
    combat_res_coef: float = 1.0,
    combat_res_term_batch: dict[str, np.ndarray] | None = None,
    fh_opt: torch.optim.Optimizer | None = None,
    fh_max_grad_norm: float = 0.5,
    fh_mode: str | None = None,
    kickstart_net: UnifiedNet | None = None,
    kickstart_coef: float = 0.0,
    kickstart_act1_mult: float = 2.0,
    reanalyze_kl_coef: float = 0.0,
    pair_weight_scale: float = 0.0,
    pair_bt_coef: float = 0.0,
    pair_bt_beta: float = 8.0,
    macro_vine_t0_cv_v_coef: float = 0.0,
    ppo_ewma_use_ema: bool = False,
    ewma_is_clip: float = 5.0,
    uniform_kl_table: np.ndarray | None = None,
    explore_table: np.ndarray | None = None,
    combat_temperature: float = 1.0,
    confident_keep: float = 1.0,
    confident_tau: float = 0.90,
    confident_ipw_value: bool = True,
    kl_lr_target: float = 0.0,
    kl_lr_min_scale: float = 0.25,
    pair_supervise_pub: bool = True,
    true_pair_batch: dict[str, Any] | None = None,
    true_pair_coef: float = 1.0,
    true_pair_weight_scale: float = 0.08,
    true_pair_bt_coef: float = 0.1,
    true_pair_bt_beta: float = 8.0,
) -> dict[str, float]:
    """Run memory-bounded bf16 + HybridMuonAdam PPO epochs over `batch`."""
    if not math.isfinite(float(combat_temperature)) or float(combat_temperature) <= 0.0:
        raise ValueError(f"combat_temperature must be finite and > 0, got {combat_temperature}")
    n = int(len(batch["actions"]))
    if n == 0:
        return {
            "skip_nf": 0.0,
            "steps": 0.0,
            "pi_combat": 0.0,
            "pi_macro": 0.0,
            "ent_combat": 0.0,
            "ent_macro": 0.0,
            "v_combat_rmse": 0.0,
            "v_macro_rmse": 0.0,
            "v_macro_mc_rmse": 0.0,
            "macro_frac": 0.0,
            "kickstart_kl": 0.0,
            "reanalyze_loss": 0.0,
            "vine_pair_loss": 0.0,
            "true_vine_pair_loss": 0.0,
            "true_vine_pairs_kept": 0.0,
            "vine_t0_cv_loss": 0.0,
            "disp_ratio": 0.0,
            "step_disp": 0.0,
            "sum_step_norms": 0.0,
            "ddr": 0.0,
            "kl_last": 0.0,
            "clip_frac": 0.0,
            "prox_kl": 0.0,
            "nontrivial_decisions": 0.0,
            "uniform_kl": 0.0,
            "conf_drop_frac": 0.0,
            "kept_rows": 0.0,
            "kl_brake_min": 1.0,
        }

    rng = np.random.default_rng(seed)
    raw_n = n
    eff_mb_target = min(max(1, int(minibatch)), raw_n)
    is_reanalyze_raw_np = (
        np.asarray(batch["is_reanalyze"], dtype=np.float32).reshape(raw_n)
        if "is_reanalyze" in batch
        else np.zeros((raw_n,), dtype=np.float32)
    )
    did_conf_drop = False
    ht_scale_t: torch.Tensor | None = None
    if float(confident_keep) < 1.0 and float(kickstart_coef) <= 0.0:
        dec_np = np.asarray(batch["decision_type"], dtype=np.int64).reshape(raw_n)
        is_comb_np = (dec_np == 0) | (dec_np == 8)
        if "state_max_probs" in batch:
            conf_prob_np = np.asarray(batch["state_max_probs"], dtype=np.float32).reshape(raw_n)
        elif "base_old_probs" in batch:
            conf_prob_np = np.asarray(batch["base_old_probs"], dtype=np.float32).reshape(raw_n)
        else:
            conf_prob_np = np.exp(
                np.clip(np.asarray(batch["old_log_probs"], dtype=np.float32).reshape(raw_n), -20.0, 0.0)
            )
        has_tree_np = (
            np.asarray(batch["has_tree_pi"], dtype=np.float32).reshape(raw_n) > 0.5
            if "has_tree_pi" in batch
            else np.zeros((raw_n,), dtype=bool)
        )
        has_vine_np = (
            np.asarray(batch["has_vine_v"], dtype=np.float32).reshape(raw_n) > 0.5
            if "has_vine_v" in batch
            else np.zeros((raw_n,), dtype=bool)
        )
        drop_elig_np = (
            is_comb_np
            & (conf_prob_np >= float(confident_tau))
            & (is_reanalyze_raw_np < 0.5)
            & (~has_tree_np)
            & (~has_vine_np)
        )
        keep_prob = max(0.0, float(confident_keep))
        keep_mask = (~drop_elig_np) | (rng.random(raw_n) < keep_prob)
        kept_idx = np.flatnonzero(keep_mask)
        if len(kept_idx) >= eff_mb_target and len(kept_idx) < raw_n:
            did_conf_drop = True
            kept_f = float(len(kept_idx))
            raw_c_f = is_comb_np.astype(np.float32)
            raw_non_re = (1.0 - is_reanalyze_raw_np) if "is_reanalyze" in batch else np.ones((raw_n,), dtype=np.float32)
            raw_valid_cnt = (np.asarray(batch["cand_mask"], dtype=np.float32).reshape(raw_n, -1) >= 0.5).sum(axis=1)
            raw_nt = ((raw_valid_cnt > 1).astype(np.float32) * raw_non_re) if mask_trivial_policy else raw_non_re
            raw_macro_pi_w = np.where(is_comb_np, 1.0, float(macro_pi_weight)).astype(np.float32) * raw_nt
            raw_mode_np = (
                np.asarray(batch["mode"], dtype=np.int64).reshape(raw_n)
                if "mode" in batch
                else np.zeros((raw_n,), dtype=np.int64)
            )
            raw_pub_mask = ((raw_mode_np == 1) | (~is_comb_np)).astype(np.float32)
            raw_dv_cnt = (
                float((raw_c_f * raw_non_re * (np.asarray(batch["dv_valid"], dtype=np.float32).reshape(raw_n) > 0.5)).sum())
                if ("dv_valid" in batch)
                else 0.0
            )
            if "fh_masks" in batch:
                raw_fh_m = np.asarray(batch["fh_masks"], dtype=np.float32).reshape(raw_n, -1)
                raw_fh_elem = float((raw_fh_m * raw_c_f[:, None]).sum())
            else:
                fh_d_raw = int(batch["fh_targets"].shape[1]) if batch["fh_targets"].ndim == 2 else int(getattr(getattr(net, "cfg", None), "fh_dims", 4))
                raw_fh_elem = float(raw_c_f.sum()) * float(fh_d_raw)
            # Slot 7 preserved for fixed 10-slot ht_scale_t signature; ukl_loss normalizes via slot 1 (nt_w_denom).
            raw_ukl_cnt = float(raw_nt.sum()) if uniform_kl_table is not None else 0.0
            raw_res_cnt = (
                float(((np.asarray(batch["has_combat_res"], dtype=np.float32).reshape(raw_n) > 0.5) & (raw_mode_np == 1) & is_comb_np).sum())
                if ("has_combat_res" in batch and "combat_res_targets" in batch)
                else 0.0
            )
            ht_scale_np = np.array(
                [
                    float(raw_n) / kept_f,
                    float(raw_nt.sum()) / kept_f,
                    float(raw_macro_pi_w.sum()) / kept_f,
                    float((raw_c_f * raw_non_re).sum()) / kept_f,
                    float(raw_pub_mask.sum()) / kept_f,
                    raw_dv_cnt / kept_f,
                    raw_fh_elem / kept_f,
                    raw_ukl_cnt / kept_f,
                    raw_res_cnt / kept_f,
                    float((1.0 - raw_c_f).sum()) / kept_f,
                ],
                dtype=np.float32,
            )
            ht_scale_t = torch.from_numpy(ht_scale_np).to(device=device, dtype=torch.float32)

            val_w_np = np.where(drop_elig_np[kept_idx], 1.0 / max(keep_prob, 1e-6), 1.0).astype(np.float32)
            batch = dict(batch)
            for bk, bv in list(batch.items()):
                if isinstance(bv, np.ndarray) and bv.ndim >= 1 and bv.shape[0] == raw_n:
                    batch[bk] = bv[kept_idx]
            batch.pop("_pinned_tensors", None)
            if pre_staged_gpu_obs is not None:
                kept_idx_dev = torch.from_numpy(kept_idx).to(device=device, dtype=torch.long)
                kept_idx_cpu = torch.from_numpy(kept_idx).to(dtype=torch.long)
                pre_staged_gpu_obs = {
                    pk: pv.index_select(0, kept_idx_cpu if pv.device.type == "cpu" else kept_idx_dev)
                    for pk, pv in pre_staged_gpu_obs.items()
                }
            n = int(len(kept_idx))
        else:
            val_w_np = np.ones((raw_n,), dtype=np.float32)
    else:
        val_w_np = np.ones((raw_n,), dtype=np.float32)
    conf_drop_frac = float(raw_n - n) / float(max(1, raw_n))
    kept_rows = float(n)
    aux_loss_scale = float(n) / float(max(1, raw_n))
    use_ipw_weights = bool(did_conf_drop)
    ipw_value_flag = bool(confident_ipw_value)

    eff_fh_mode = str(fh_mode or getattr(getattr(net, "cfg", None), "fh_mode", "legacy")).strip().lower()
    eff_fh_dims = int(batch["fh_targets"].shape[1]) if batch["fh_targets"].ndim == 2 else int(getattr(getattr(net, "cfg", None), "fh_dims", 4))
    has_fh_masks = "fh_masks" in batch
    has_acts = "acts" in batch
    need_kickstart = bool(kickstart_net is not None and float(kickstart_coef) > 0.0)
    use_ppo_ewma = bool(ema_net is not None and bool(ppo_ewma_use_ema))
    need_ema_prepass = bool(ema_net is not None and (float(ema_kl_coef) > 0.0 or use_ppo_ewma))
    need_ks_prepass = bool(need_kickstart and kickstart_net is not None)
    is_v2_net = _is_v2_model(net)
    is_v2_ema = bool(need_ema_prepass and _is_v2_model(ema_net))
    is_v2_ks = bool(need_ks_prepass and _is_v2_model(kickstart_net))
    v2_counts_all_np: np.ndarray | None = None
    if is_v2_net or is_v2_ema or is_v2_ks:
        if V2_COUNTS_KEY in batch and isinstance(batch[V2_COUNTS_KEY], np.ndarray):
            v2_counts_all_np = np.asarray(batch[V2_COUNTS_KEY], dtype=np.int32)
        elif "tok_ints" in batch:
            v2_counts_all_np = compute_v2_counts_np(batch)
        elif isinstance(batch.get("_pinned_tensors"), dict):
            pt = batch["_pinned_tensors"]
            v2_counts_all_np = compute_v2_counts_np(
                {
                    k: pt[k].detach().cpu().numpy()
                    for k in ("tok_ints", "cand_mask", "pw_ints", "mv_ints", "pool_ids")
                    if k in pt
                }
            )
    v2_counts_net_np: np.ndarray | None = v2_counts_all_np if is_v2_net else None
    v2_counts_all_t: torch.Tensor | None = (
        torch.from_numpy(v2_counts_net_np) if v2_counts_net_np is not None else None
    )

    cpt_norm = str(combat_pub_target).strip().lower()
    use_factored_c = bool(getattr(net, "use_factored_combat_critic", False))
    tactical_pub_combat = (not use_factored_c) and (cpt_norm in ("tactical", "tactical_res"))
    macro_cont_pub_combat = (not use_factored_c) and (cpt_norm == "macro_cont")
    if pub_hl_beta is not None:
        with torch.no_grad():
            net.pub_hl_beta.fill_(float(pub_hl_beta))
    if hl_beta is not None:
        with torch.no_grad():
            net.hl_beta.fill_(float(hl_beta))

    net.train()
    opt.zero_grad(set_to_none=True)
    if fh_opt is not None:
        fh_opt.zero_grad(set_to_none=True)
    tracked_params = [
        p
        for n_p, p in net.named_parameters()
        if p.requires_grad and (fh_opt is None or not n_p.startswith("fh_pred."))
    ]
    p_init_cpu = [
        p.detach().float().cpu().pin_memory() if device.type == "cuda" else p.detach().float().cpu().clone()
        for p in tracked_params
    ]
    p_prev = [p.detach().float().clone() for p in tracked_params]
    amp_enabled = bool(use_bf16 and device.type == "cuda")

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

    has_tree_data = ("has_tree_pi" in batch and "tree_pis" in batch) and (
        float(tree_distill_coef) > 0.0 or float(reanalyze_kl_coef) > 0.0
    )
    is_reanalyze_np = (
        np.asarray(batch["is_reanalyze"], dtype=np.float32).reshape(n)
        if "is_reanalyze" in batch
        else np.zeros((n,), dtype=np.float32)
    )
    has_vine_v_data = "has_vine_v" in batch and "vine_v_targets" in batch and float(vine_v_coef) > 0.0
    has_factored_data = net.factored_macro_head is not None and "factored_targets" in batch and "has_factored" in batch
    has_factored_win_data = use_factored_c and ("win_targets" in batch)
    has_factored_dv_data = use_factored_c and ("dv_targets" in batch) and ("dv_valid" in batch)
    has_combat_res_data = (
        (not use_factored_c)
        and bool(getattr(net, "use_combat_res_head", False))
        and "combat_res_targets" in batch
        and "has_combat_res" in batch
        and float(combat_res_coef) > 0.0
    )
    pub_ret_np = batch["pub_returns"] if "pub_returns" in batch else batch["returns"]
    has_pub_mc_ret = "pub_mc_returns" in batch
    pub_mc_ret_np = batch["pub_mc_returns"] if has_pub_mc_ret else None

    # Stage entire batch on CUDA when n <= 45000 (~150-550 MB) to eliminate per-minibatch H2D overhead
    int_keys = {"tok_ints", "pool_ids", "cand_refs", "mode", "decision_type", "pw_ints", "mv_ints"}
    obs_gather_keys = tuple(k for k in obs_keys if k not in ("mode", "decision_type"))
    gpu_resident = bool(device.type == "cuda" and n <= 45000)
    gpu_batch: dict[str, torch.Tensor] | None = None
    packed_f32_gpu: torch.Tensor | None = None
    packed_i32_gpu: torch.Tensor | None = None
    f32_slices: dict[str, tuple[int, int]] = {}
    if gpu_resident:
        staged: dict[str, torch.Tensor] = {}
        pin_tensors = batch.get("_pinned_tensors")
        if pre_staged_gpu_obs is not None:
            for k in obs_keys:
                t_pre = pre_staged_gpu_obs[k]
                if k in int_keys and t_pre.dtype != torch.int32:
                    staged[k] = t_pre.to(device=device, dtype=torch.int32, non_blocking=True)
                else:
                    staged[k] = t_pre if t_pre.device == device else t_pre.to(device=device, non_blocking=True)
        elif isinstance(pin_tensors, dict):
            for k in obs_keys:
                t_pin = pin_tensors[k]
                if k in int_keys and t_pin.dtype != torch.int32:
                    staged[k] = t_pin.to(device=device, dtype=torch.int32, non_blocking=True)
                else:
                    staged[k] = t_pin.to(device=device, non_blocking=True)
        else:
            for k in obs_keys:
                t_host = torch.from_numpy(batch[k])
                if k in int_keys and t_host.dtype != torch.int32:
                    staged[k] = t_host.to(device=device, dtype=torch.int32, non_blocking=True)
                else:
                    staged[k] = t_host.to(device=device, non_blocking=True)

        # Pack mode + decision_type (+ optional acts) into 1 int32 [N, 2|3] GPU matrix
        if has_acts:
            acts_t = torch.from_numpy(np.asarray(batch["acts"], dtype=np.int32)).to(
                device=device, dtype=torch.int32, non_blocking=True
            )
            packed_i32_gpu = torch.stack([staged["mode"].view(n), staged["decision_type"].view(n), acts_t.view(n)], dim=1)
        else:
            packed_i32_gpu = torch.stack([staged["mode"].view(n), staged["decision_type"].view(n)], dim=1)

        # Pack all active float32 scalar / small-vector labels into 1 [N, K_f32] GPU matrix (1 H2D + 1 gather)
        f32_parts: list[tuple[str, np.ndarray]] = [
            ("old_log_probs", np.asarray(batch["old_log_probs"], dtype=np.float32).reshape(n, 1)),
            ("advantages", np.asarray(batch["advantages"], dtype=np.float32).reshape(n, 1)),
            ("returns", np.asarray(batch["returns"], dtype=np.float32).reshape(n, 1)),
            ("pub_returns", np.asarray(pub_ret_np, dtype=np.float32).reshape(n, 1)),
            ("aux_targets", np.asarray(batch["aux_targets"], dtype=np.float32).reshape(n, 2)),
            ("fh_targets", np.asarray(batch["fh_targets"], dtype=np.float32).reshape(n, eff_fh_dims)),
            ("is_reanalyze", np.asarray(is_reanalyze_np, dtype=np.float32).reshape(n, 1)),
        ]
        if has_fh_masks:
            f32_parts.append(("fh_masks", np.asarray(batch["fh_masks"], dtype=np.float32).reshape(n, eff_fh_dims)))
        if has_tree_data:
            f32_parts.append(("has_tree_pi", np.asarray(batch["has_tree_pi"], dtype=np.float32).reshape(n, 1)))
        if has_vine_v_data:
            f32_parts.append(("vine_v_targets", np.asarray(batch["vine_v_targets"], dtype=np.float32).reshape(n, 1)))
            f32_parts.append(("has_vine_v", np.asarray(batch["has_vine_v"], dtype=np.float32).reshape(n, 1)))
        if has_factored_data:
            f32_parts.append(("factored_targets", np.asarray(batch["factored_targets"], dtype=np.float32).reshape(n, 3)))
            f32_parts.append(("has_factored", np.asarray(batch["has_factored"], dtype=np.float32).reshape(n, 1)))
        if has_combat_res_data:
            f32_parts.append(("combat_res_targets", np.asarray(batch["combat_res_targets"], dtype=np.float32).reshape(n, 1)))
            f32_parts.append(("has_combat_res", np.asarray(batch["has_combat_res"], dtype=np.float32).reshape(n, 1)))
        if has_factored_win_data:
            f32_parts.append(("win_targets", np.asarray(batch["win_targets"], dtype=np.float32).reshape(n, 1)))
        if has_factored_dv_data:
            f32_parts.append(("dv_targets", np.asarray(batch["dv_targets"], dtype=np.float32).reshape(n, 1)))
            f32_parts.append(("dv_valid", np.asarray(batch["dv_valid"], dtype=np.float32).reshape(n, 1)))
        if use_ipw_weights:
            f32_parts.append(("val_w", np.asarray(val_w_np, dtype=np.float32).reshape(n, 1)))
        if has_pub_mc_ret and pub_mc_ret_np is not None:
            f32_parts.append(("pub_mc_returns", np.asarray(pub_mc_ret_np, dtype=np.float32).reshape(n, 1)))

        total_f32_cols = sum(int(arr.shape[1]) for _, arr in f32_parts)
        f32_host = np.empty((n, total_f32_cols), dtype=np.float32)
        col_cur = 0
        for name, arr in f32_parts:
            w = int(arr.shape[1])
            f32_host[:, col_cur : col_cur + w] = arr
            f32_slices[name] = (col_cur, col_cur + w)
            col_cur += w
        packed_f32_gpu = torch.from_numpy(f32_host).to(device=device, non_blocking=True)

        aux_pin = _get_aux_label_staging(n, device, fh_dims=eff_fh_dims)
        staged["actions"] = aux_pin.stage_to_device("actions", batch["actions"], n)
        if has_tree_data:
            staged["tree_pis"] = aux_pin.stage_to_device("tree_pis", batch["tree_pis"], n)
        gpu_batch = staged

    stats_acc = torch.zeros((30,), device=device, dtype=torch.float64)
    total_vine_pair = torch.zeros((), device=device, dtype=torch.float64)
    total_true_vine_pair = torch.zeros((), device=device, dtype=torch.float64)
    total_vine_t0_cv = torch.zeros((), device=device, dtype=torch.float64)
    total_term_v_res = torch.zeros((), device=device, dtype=torch.float64)
    sum_step_norms_t = torch.zeros((), device=device, dtype=torch.float64)
    v_m_mc_sq_sum_t = torch.zeros((), device=device, dtype=torch.float64)
    v_m_mc_cnt_t = torch.zeros((), device=device, dtype=torch.float64)
    prev_kl_tot = 0.0
    total_gn = 0.0
    micro_cnt = 0
    sample_cnt = 0
    pop_sample_cnt = 0.0
    opt_steps = 0
    skip_nf = 0
    pair_steps = 0
    true_pair_steps = 0
    t0_cv_steps = 0

    net_fns = getattr(net, "_compiled_fns", None)
    net_sizes = getattr(net, "_compiled_batch_sizes", None)
    net_blocks_compiled = bool(device.type == "cuda" and net_fns and net_fns.get("blocks") is not None and net_sizes)

    pair_dev: dict[str, torch.Tensor] | None = None
    pair_dq_dev: torch.Tensor | None = None
    pair_n = 0
    if macro_pair_batch is not None and float(macro_vine_pair_coef) > 0.0:
        dq_np = np.asarray(macro_pair_batch.get("dq", ()), dtype=np.float32)
        if dq_np.size > 0:
            pair_n = int(dq_np.size)
            raw_2n = 2 * pair_n
            wa_u8 = np.ascontiguousarray(macro_pair_batch["wires_a"], dtype=np.uint8)
            wb_u8 = np.ascontiguousarray(macro_pair_batch["wires_b"], dtype=np.uint8)
            p_cat = np.concatenate(
                [np.asarray(macro_pair_batch["privs_a"], dtype=np.float32), np.asarray(macro_pair_batch["privs_b"], dtype=np.float32)],
                axis=0,
            )
            pair_dev = _stage_aux_wires_for_ppo(
                [wa_u8, wb_u8],
                raw_2n,
                p_cat,
                device,
                net_blocks_compiled,
                net_sizes,
                pad_floor=256,
                attach_v2_counts=is_v2_net,
            )
            pair_dq_dev = torch.from_numpy(dq_np).to(device, non_blocking=(device.type == "cuda"))

    true_pair_dev: dict[str, torch.Tensor] | None = None
    true_pair_dq_dev: torch.Tensor | None = None
    true_pair_n = 0
    if true_pair_batch is not None and float(true_pair_coef) > 0.0:
        tp_dq_np = np.asarray(true_pair_batch.get("dq", ()), dtype=np.float32)
        if tp_dq_np.size > 0:
            true_pair_n = int(tp_dq_np.size)
            tp_2n = 2 * true_pair_n
            tp_wa_u8 = np.ascontiguousarray(true_pair_batch["wires_a"], dtype=np.uint8)
            tp_wb_u8 = np.ascontiguousarray(true_pair_batch["wires_b"], dtype=np.uint8)
            true_pair_dev = _stage_aux_wires_for_ppo(
                [tp_wa_u8, tp_wb_u8],
                tp_2n,
                None,
                device,
                net_blocks_compiled,
                net_sizes,
                pad_floor=256,
                attach_v2_counts=is_v2_net,
            )
            true_pair_dq_dev = torch.from_numpy(tp_dq_np).to(device, non_blocking=(device.type == "cuda"))

    t0_cv_dev: dict[str, torch.Tensor] | None = None
    t0_cv_tgt_dev: torch.Tensor | None = None
    t0_cv_priv_tgt_dev: torch.Tensor | None = None
    t0_cv_n = 0
    if macro_pair_batch is not None and float(macro_vine_t0_cv_v_coef) > 0.0:
        t0_tgt_np = np.asarray(macro_pair_batch.get("t0_cv_targets", ()), dtype=np.float32)
        if t0_tgt_np.size > 0 and "t0_all_wires" in macro_pair_batch and "t0_all_privs" in macro_pair_batch:
            t0_cv_n = int(t0_tgt_np.size)
            t0_w_u8 = np.ascontiguousarray(macro_pair_batch["t0_all_wires"], dtype=np.uint8)
            t0_p_mat = np.asarray(macro_pair_batch["t0_all_privs"], dtype=np.float32)
            t0_cv_dev = _stage_aux_wires_for_ppo(
                [t0_w_u8],
                t0_cv_n,
                t0_p_mat,
                device,
                net_blocks_compiled,
                net_sizes,
                pad_floor=128,
                attach_v2_counts=is_v2_net,
            )
            t0_cv_tgt_dev = torch.from_numpy(t0_tgt_np).to(device, non_blocking=(device.type == "cuda"))
            if "t0_cv_priv_targets" in macro_pair_batch:
                t0_p_tgt_np = np.asarray(macro_pair_batch["t0_cv_priv_targets"], dtype=np.float32)
                if t0_p_tgt_np.size == t0_cv_n:
                    t0_cv_priv_tgt_dev = torch.from_numpy(t0_p_tgt_np).to(device, non_blocking=(device.type == "cuda"))

    term_res_dev: dict[str, torch.Tensor] | None = None
    term_res_tgt_dev: torch.Tensor | None = None
    term_res_raw_n = 0
    if (
        (not use_factored_c)
        and combat_res_term_batch is not None
        and bool(getattr(net, "use_combat_res_head", False))
        and float(combat_res_coef) > 0.0
    ):
        tr_tgts = np.asarray(combat_res_term_batch.get("targets", ()), dtype=np.float32)
        if tr_tgts.size > 0:
            term_res_raw_n = int(tr_tgts.size)
            tr_w_u8 = np.ascontiguousarray(combat_res_term_batch["wires"], dtype=np.uint8)
            term_res_dev = _stage_aux_wires_for_ppo(
                [tr_w_u8],
                term_res_raw_n,
                None,
                device,
                net_blocks_compiled,
                net_sizes,
                pad_floor=128,
                attach_v2_counts=is_v2_net,
            )
            term_res_tgt_dev = torch.from_numpy(tr_tgts).to(device, non_blocking=(device.type == "cuda"))

    mb_size = min(max(1, int(minibatch)), n)
    accum = max(1, int(grad_accum))

    ema_p_all: torch.Tensor | None = None
    ema_lp_all: torch.Tensor | None = None
    ks_p_all: torch.Tensor | None = None
    ks_lp_all: torch.Tensor | None = None
    if need_ema_prepass or need_ks_prepass:
        cand_cnt_np = (np.asarray(batch["cand_mask"], dtype=np.float32) >= 0.5).sum(axis=1)
        nt_idx_np = np.flatnonzero((cand_cnt_np > 1) & (is_reanalyze_np < 0.5)).astype(np.int64)
        infer_chunk = max(mb_size, 512)
        if need_ema_prepass and ema_net is not None:
            ema_p_all, ema_lp_all = _prepass_policy_dists(
                ema_net,
                batch,
                gpu_batch,
                gpu_resident,
                nt_idx_np,
                n,
                infer_chunk,
                obs_keys,
                int_keys,
                device,
                amp_enabled,
                v2_counts_all_np=(v2_counts_all_np if is_v2_ema else None),
            )
        if need_ks_prepass and kickstart_net is not None:
            pub_obs_keys = tuple(k for k in obs_keys if k != "priv_feats")
            ks_p_all, ks_lp_all = _prepass_policy_dists(
                kickstart_net,
                batch,
                gpu_batch,
                gpu_resident,
                nt_idx_np,
                n,
                infer_chunk,
                pub_obs_keys,
                int_keys,
                device,
                amp_enabled,
                v2_counts_all_np=(v2_counts_all_np if is_v2_ks else None),
            )

    hl_c_edges = net.value_hl_combat.bin_edges
    hl_c_sigma = float(net.value_hl_combat.sigma)
    hl_c_vmin = float(net.value_hl_combat.v_min)
    hl_c_vmax = float(net.value_hl_combat.v_max)
    hl_m_edges = net.value_hl_macro.bin_edges
    hl_m_sigma = float(net.value_hl_macro.sigma)
    hl_m_vmin = float(net.value_hl_macro.v_min)
    hl_m_vmax = float(net.value_hl_macro.v_max)
    phl_c_edges = net.pub_value_hl_combat.bin_edges
    phl_c_sigma = float(net.pub_value_hl_combat.sigma)
    phl_c_vmin = float(net.pub_value_hl_combat.v_min)
    phl_c_vmax = float(net.pub_value_hl_combat.v_max)
    phl_m_edges = net.pub_value_hl_macro.bin_edges
    phl_m_sigma = float(net.pub_value_hl_macro.sigma)
    phl_m_vmin = float(net.pub_value_hl_macro.v_min)
    phl_m_vmax = float(net.pub_value_hl_macro.v_max)
    if (
        use_factored_c
        and getattr(net, "priv_combat_dv_hl", None) is not None
        and getattr(net, "pub_combat_dv_hl", None) is not None
    ):
        dv_edges = net.priv_combat_dv_hl.bin_edges
        dv_sigma = float(net.priv_combat_dv_hl.sigma)
        dv_vmin = float(net.priv_combat_dv_hl.v_min)
        dv_vmax = float(net.priv_combat_dv_hl.v_max)
        pdv_edges = net.pub_combat_dv_hl.bin_edges
        pdv_sigma = float(net.pub_combat_dv_hl.sigma)
        pdv_vmin = float(net.pub_combat_dv_hl.v_min)
        pdv_vmax = float(net.pub_combat_dv_hl.v_max)
    else:
        dv_edges = None
        dv_sigma = 0.02
        dv_vmin = -0.45
        dv_vmax = 0.45
        pdv_edges = None
        pdv_sigma = 0.02
        pdv_vmin = -0.45
        pdv_vmax = 0.45
    ent_c_t = torch.tensor(float(ent_coef_combat), dtype=torch.float32, device=device)
    ent_m_t = torch.tensor(float(ent_coef_macro), dtype=torch.float32, device=device)
    ks_coef_t = torch.tensor(float(kickstart_coef) if need_kickstart else 0.0, dtype=torch.float32, device=device)
    clip_eps_t = torch.tensor(float(clip_eps), dtype=torch.float32, device=device)
    eff_ewma_is_clip = float(ewma_is_clip) if use_ppo_ewma else 0.0
    uniform_kl_table_t: torch.Tensor | None = None
    if uniform_kl_table is not None:
        ukl_arr = np.asarray(uniform_kl_table, dtype=np.float32).reshape(12)
        if np.any(ukl_arr > 0.0):
            uniform_kl_table_t = torch.from_numpy(ukl_arr).to(device=device, dtype=torch.float32)
    explore_table_t: torch.Tensor | None = None
    if explore_table is not None:
        exp_arr = np.asarray(explore_table, dtype=np.float32).reshape(12)
        if np.any(exp_arr > 0.0):
            explore_table_t = torch.from_numpy(exp_arr).to(device=device, dtype=torch.float32)
    combat_temp_t: torch.Tensor | None = (
        torch.tensor(float(combat_temperature), dtype=torch.float32, device=device)
        if float(combat_temperature) != 1.0
        else None
    )
    need_choice_u = bool(uniform_kl_table_t is not None or explore_table_t is not None)

    re_active_mask_np = (
        (np.asarray(batch["has_tree_pi"], dtype=np.float32).reshape(n) > 0.5) & (is_reanalyze_np >= 0.5)
        if (has_tree_data and float(reanalyze_kl_coef) > 0.0)
        else None
    )

    tracked_all_fp32 = bool(tracked_params) and all(p.dtype == torch.float32 for p in tracked_params)

    eff_drop_last = bool(use_compile and n >= mb_size) if drop_last_tail is None else bool(drop_last_tail and n >= mb_size)
    early_stop_kl = False
    ep_ran = 0
    last_ep_kl_val = 0.0
    orig_lrs = [float(g["lr"]) for g in opt.param_groups]
    _m_grp = getattr(opt, "_muon_group_idx", None)
    if _m_grp is not None and 0 <= int(_m_grp) < len(orig_lrs):
        orig_muon_lr = orig_lrs[int(_m_grp)]
        if hasattr(opt, "muon"):
            opt.muon.lr = orig_muon_lr
    else:
        orig_muon_lr = float(opt.muon.lr) if hasattr(opt, "muon") else None
    brake_scale = 1.0
    brake_min = 1.0
    prev_win_kl_tot = 0.0
    try:
      for _ep in range(max(1, int(epochs))):
        if early_stop_kl:
            break
        ep_ran += 1
        ep_mb_cnt = 0
        perm_np = rng.permutation(n)
        perm_t = (
            torch.from_numpy(perm_np).to(device=device, dtype=torch.long, non_blocking=(device.type == "cuda"))
            if gpu_resident
            else None
        )
        n_mbs = (n // mb_size) if eff_drop_last else max(1, (n + mb_size - 1) // mb_size)
        re_win_denoms = (
            _window_denoms(perm_np, mb_size, accum, re_active_mask_np, n_mbs, floor=32.0)
            if re_active_mask_np is not None
            else None
        )
        re_win_scales_t: torch.Tensor | None = None
        if re_win_denoms is not None:
            re_scales_list: list[float] = []
            for w_idx, denom_w in enumerate(re_win_denoms):
                rem_w = min(accum, n_mbs - w_idx * accum)
                re_scales_list.append(float(rem_w) / max(1.0, float(denom_w)))
            re_win_scales_t = torch.tensor(re_scales_list, dtype=torch.float32, device=device)
        for mb_i in range(n_mbs):
            start = mb_i * mb_size
            end = min(n, start + mb_size)
            cur_len = end - start
            rem_in_window = min(accum, n_mbs - (mb_i // accum) * accum)

            if (
                gpu_resident
                and gpu_batch is not None
                and perm_t is not None
                and packed_f32_gpu is not None
                and packed_i32_gpu is not None
            ):
                idx_t = perm_t[start:end]
                mb = {k: gpu_batch[k].index_select(0, idx_t) for k in obs_gather_keys}
                pi_mb = packed_i32_gpu.index_select(0, idx_t)
                mb["mode"] = pi_mb[:, 0]
                mb["decision_type"] = pi_mb[:, 1]
                if v2_counts_all_t is not None and v2_counts_net_np is not None:
                    mb[V2_COUNTS_KEY] = torch.from_numpy(v2_counts_net_np[perm_np[start:end]])
                act_t = gpu_batch["actions"].index_select(0, idx_t)
                pf_mb = packed_f32_gpu.index_select(0, idx_t)

                def _pf_col(name: str, is_vec: bool = False) -> torch.Tensor:
                    c0, c1 = f32_slices[name]
                    return pf_mb[:, c0:c1] if is_vec else pf_mb[:, c0]

                old_lp_t = _pf_col("old_log_probs")
                adv_t = _pf_col("advantages")
                ret_t = _pf_col("returns")
                pub_ret_t = _pf_col("pub_returns")
                aux_t = _pf_col("aux_targets", is_vec=True)
                fh_t = _pf_col("fh_targets", is_vec=True)
                fh_mask_t = _pf_col("fh_masks", is_vec=True) if has_fh_masks else None
                act_lvl_t = (
                    (pi_mb[:, 2] if has_acts else torch.round(mb["tok_feats"][:, 0, 25] * 4.0).to(torch.int32))
                    if need_kickstart
                    else None
                )
                tree_pi_t = gpu_batch["tree_pis"].index_select(0, idx_t) if has_tree_data else None
                has_tree_t = _pf_col("has_tree_pi") if has_tree_data else None
                vine_v_t = _pf_col("vine_v_targets") if has_vine_v_data else None
                has_vine_v_t = _pf_col("has_vine_v") if has_vine_v_data else None
                fact_t = _pf_col("factored_targets", is_vec=True) if has_factored_data else None
                has_fact_t = _pf_col("has_factored") if has_factored_data else None
                res_t = _pf_col("combat_res_targets") if has_combat_res_data else None
                has_res_t = _pf_col("has_combat_res") if has_combat_res_data else None
                win_t = _pf_col("win_targets") if has_factored_win_data else None
                dv_t = _pf_col("dv_targets") if has_factored_dv_data else None
                dv_valid_t = _pf_col("dv_valid") if has_factored_dv_data else None
                is_reanalyze_t = _pf_col("is_reanalyze")
                val_w_t = _pf_col("val_w") if use_ipw_weights else None
                pub_mc_ret_t = _pf_col("pub_mc_returns") if has_pub_mc_ret else None
                ema_p_mb = ema_p_all.index_select(0, idx_t) if ema_p_all is not None else None
                ema_lp_mb = ema_lp_all.index_select(0, idx_t) if ema_lp_all is not None else None
                ks_p_mb = ks_p_all.index_select(0, idx_t) if ks_p_all is not None else None
                ks_lp_mb = ks_lp_all.index_select(0, idx_t) if ks_lp_all is not None else None
            else:
                assert perm_np is not None
                idx = perm_np[start:end]
                mb = {k: torch.from_numpy(batch[k][idx]).to(device) for k in obs_keys}
                if v2_counts_all_t is not None and v2_counts_net_np is not None:
                    mb[V2_COUNTS_KEY] = torch.from_numpy(v2_counts_net_np[idx])
                act_t = torch.from_numpy(batch["actions"][idx]).to(device)
                old_lp_t = torch.from_numpy(batch["old_log_probs"][idx]).to(device)
                adv_t = torch.from_numpy(batch["advantages"][idx]).to(device)
                ret_t = torch.from_numpy(batch["returns"][idx]).to(device)
                pub_ret_t = torch.from_numpy(pub_ret_np[idx]).to(device)
                aux_t = torch.from_numpy(batch["aux_targets"][idx]).to(device)
                fh_t = torch.from_numpy(batch["fh_targets"][idx]).to(device)
                fh_mask_t = torch.from_numpy(batch["fh_masks"][idx]).to(device) if has_fh_masks else None
                act_lvl_t = (
                    (torch.from_numpy(batch["acts"][idx]).to(device) if has_acts else torch.round(mb["tok_feats"][:, 0, 25] * 4.0).to(torch.int32))
                    if need_kickstart
                    else None
                )
                tree_pi_t = torch.from_numpy(batch["tree_pis"][idx]).to(device) if has_tree_data else None
                has_tree_t = torch.from_numpy(batch["has_tree_pi"][idx]).to(device) if has_tree_data else None
                vine_v_t = torch.from_numpy(batch["vine_v_targets"][idx]).to(device) if has_vine_v_data else None
                has_vine_v_t = torch.from_numpy(batch["has_vine_v"][idx]).to(device) if has_vine_v_data else None
                fact_t = torch.from_numpy(batch["factored_targets"][idx]).to(device) if has_factored_data else None
                has_fact_t = torch.from_numpy(batch["has_factored"][idx]).to(device) if has_factored_data else None
                res_t = torch.from_numpy(batch["combat_res_targets"][idx]).to(device) if has_combat_res_data else None
                has_res_t = torch.from_numpy(batch["has_combat_res"][idx]).to(device) if has_combat_res_data else None
                win_t = torch.from_numpy(batch["win_targets"][idx]).to(device) if has_factored_win_data else None
                dv_t = torch.from_numpy(batch["dv_targets"][idx]).to(device) if has_factored_dv_data else None
                dv_valid_t = torch.from_numpy(batch["dv_valid"][idx]).to(device) if has_factored_dv_data else None
                is_reanalyze_t = torch.from_numpy(is_reanalyze_np[idx]).to(device)
                val_w_t = torch.from_numpy(val_w_np[idx]).to(device) if use_ipw_weights else None
                pub_mc_ret_t = (
                    torch.from_numpy(pub_mc_ret_np[idx]).to(device)
                    if (has_pub_mc_ret and pub_mc_ret_np is not None)
                    else None
                )
                idx_t_dev = (
                    torch.as_tensor(idx, dtype=torch.long, device=device)
                    if (ema_p_all is not None or ks_p_all is not None)
                    else None
                )
                if ema_p_all is not None and ema_lp_all is not None and idx_t_dev is not None:
                    ema_p_mb = ema_p_all.index_select(0, idx_t_dev)
                    ema_lp_mb = ema_lp_all.index_select(0, idx_t_dev)
                else:
                    ema_p_mb = None
                    ema_lp_mb = None
                if ks_p_all is not None and ks_lp_all is not None and idx_t_dev is not None:
                    ks_p_mb = ks_p_all.index_select(0, idx_t_dev)
                    ks_lp_mb = ks_lp_all.index_select(0, idx_t_dev)
                else:
                    ks_p_mb = None
                    ks_lp_mb = None

            if eff_fh_mode == "horizon12" and net.fh_pred is not None and hasattr(net, "fh_running_std"):
                with torch.no_grad():
                    is_c_mb = ((mb["decision_type"] == 0) | (mb["decision_type"] == 8)).float().unsqueeze(-1)
                    yf = fh_t.float()
                    raw_fh_m = (fh_mask_t.float() if fh_mask_t is not None else torch.ones_like(yf)) * is_c_mb
                    m_fh = raw_fh_m * val_w_t.float().unsqueeze(-1) if val_w_t is not None else raw_fh_m
                    cnt_raw_d = raw_fh_m.sum(dim=0)
                    cnt_d = m_fh.sum(dim=0)
                    denom_d = cnt_d.clamp(min=1.0)
                    mu_d = (yf * m_fh).sum(dim=0) / denom_d
                    sd_d = (((yf - mu_d.unsqueeze(0)) ** 2 * m_fh).sum(dim=0) / denom_d).sqrt().clamp(min=1e-3)
                    w_d = 0.01 * (cnt_raw_d > 16.0).float()
                    net.fh_running_std.mul_(1.0 - w_d).add_(w_d * sd_d)
                fh_sd_t = net.fh_running_std.detach()
            else:
                fh_sd_t = None

            loss_fn = (
                _COMPILED_PPO_LOSS_CORE
                if (use_compile and _COMPILED_PPO_LOSS_CORE is not None and device.type == "cuda" and cur_len == mb_size)
                else _ppo_loss_core
            )
            prox_lp_mb = (
                ema_lp_mb.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                if (use_ppo_ewma and ema_lp_mb is not None)
                else None
            )
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = net(mb, hl_detach=True, use_priv=True)
                if pub_mc_ret_t is not None:
                    with torch.no_grad():
                        dec_t_mb = mb["decision_type"]
                        m_mc = ((dec_t_mb != 0) & (dec_t_mb != 8)).float()
                        if val_w_t is not None:
                            m_mc = m_mc * val_w_t.float()
                        vp_mc = out["v_pub"].detach().float()
                        v_m_mc_sq_sum_t.add_(((vp_mc - pub_mc_ret_t.float()).pow(2) * m_mc).sum().double())
                        v_m_mc_cnt_t.add_(m_mc.sum().double())
                loss, stats_vec = loss_fn(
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
                    act_t,
                    old_lp_t,
                    adv_t,
                    ret_t,
                    pub_ret_t,
                    aux_t,
                    fh_t,
                    mb["cand_mask"],
                    mb["decision_type"],
                    ema_p_mb if float(ema_kl_coef) > 0.0 else None,
                    ema_lp_mb if float(ema_kl_coef) > 0.0 else None,
                    tree_pi_t,
                    has_tree_t,
                    fact_t,
                    has_fact_t,
                    hl_c_edges,
                    hl_c_sigma,
                    hl_c_vmin,
                    hl_c_vmax,
                    hl_m_edges,
                    hl_m_sigma,
                    hl_m_vmin,
                    hl_m_vmax,
                    phl_c_edges,
                    phl_c_sigma,
                    phl_c_vmin,
                    phl_c_vmax,
                    phl_m_edges,
                    phl_m_sigma,
                    phl_m_vmin,
                    phl_m_vmax,
                    clip_eps_t,
                    float(vf_coef),
                    float(hl_coef),
                    float(aux_coef),
                    float(fh_coef),
                    float(pub_distill_coef),
                    ent_c_t,
                    ent_m_t,
                    float(ema_kl_coef),
                    float(tree_distill_coef),
                    float(factored_coef),
                    bool(mask_trivial_policy),
                    bool(tactical_pub_combat),
                    mb["mode"],
                    float(macro_pi_weight),
                    bool(macro_cont_pub_combat),
                    vine_v_t,
                    has_vine_v_t,
                    float(vine_v_coef),
                    out.get("v_res") if has_combat_res_data else None,
                    res_t if has_combat_res_data else None,
                    has_res_t if has_combat_res_data else None,
                    float(combat_res_coef) if has_combat_res_data else 0.0,
                    fh_mask_t=fh_mask_t,
                    fh_sd_t=fh_sd_t,
                    horizon12_fh=(eff_fh_mode == "horizon12"),
                    ks_p_mb=ks_p_mb,
                    ks_lp_mb=ks_lp_mb,
                    act_lvl_t=act_lvl_t,
                    kickstart_coef=ks_coef_t,
                    kickstart_act1_mult=float(kickstart_act1_mult),
                    is_reanalyze_t=is_reanalyze_t,
                    reanalyze_kl_coef=float(reanalyze_kl_coef),
                    factored_combat_critic=use_factored_c,
                    pub_win_logit=out.get("pub_win_logit") if use_factored_c else None,
                    pub_dv_hl_logits=out.get("pub_dv_hl_logits") if use_factored_c else None,
                    priv_win_logit=out.get("priv_win_logit") if use_factored_c else None,
                    priv_dv_hl_logits=out.get("priv_dv_hl_logits") if use_factored_c else None,
                    win_t=win_t if use_factored_c else None,
                    dv_t=dv_t if use_factored_c else None,
                    dv_valid_t=dv_valid_t if use_factored_c else None,
                    dv_edges=dv_edges,
                    dv_sigma=dv_sigma,
                    dv_vmin=dv_vmin,
                    dv_vmax=dv_vmax,
                    pdv_edges=pdv_edges,
                    pdv_sigma=pdv_sigma,
                    pdv_vmin=pdv_vmin,
                    pdv_vmax=pdv_vmax,
                    re_win_scale_t=(re_win_scales_t[mb_i // accum] if re_win_scales_t is not None else None),
                    prox_lp_mb=prox_lp_mb,
                    ewma_is_clip=eff_ewma_is_clip,
                    cand_refs_t=(mb["cand_refs"] if need_choice_u else None),
                    cand_feats_t=(mb["cand_feats"] if need_choice_u else None),
                    uniform_kl_table_t=uniform_kl_table_t,
                    explore_table_t=explore_table_t,
                    combat_temp_t=combat_temp_t,
                    val_w_t=val_w_t,
                    ipw_value=ipw_value_flag,
                    ht_scale_t=ht_scale_t,
                    pair_supervise_pub=bool(pair_supervise_pub),
                    return_diag=True,
                    pack_stats=True,
                )

            (loss / float(rem_in_window)).backward()

            with torch.no_grad():
                stats_acc.add_(stats_vec.double())
                ep_mb_cnt += 1
                micro_cnt += 1
                sample_cnt += cur_len
                if use_ipw_weights:
                    pop_sample_cnt += float(val_w_np[perm_np[start:end]].sum())
                else:
                    pop_sample_cnt += float(cur_len)

            is_step_boundary = ((mb_i + 1) % accum == 0) or (mb_i + 1 == n_mbs)
            if is_step_boundary:
                if mb_i + 1 == n_mbs:
                    if pair_dev is not None and pair_dq_dev is not None and pair_n > 0:
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                            p_out = net(
                                pair_dev,
                                hl_detach=False,
                                use_priv=True,
                                compute_aux=False,
                                compute_logits=False,
                                compute_pub_hl=bool(pair_supervise_pub),
                            )
                            vr_s = p_out["v_priv_scalar"].float()
                            dv_priv = vr_s[:pair_n] - vr_s[pair_n : 2 * pair_n]
                            w_pair = (
                                (pair_dq_dev.abs() / float(pair_weight_scale)).clamp(max=1.0)
                                if float(pair_weight_scale) > 0.0
                                else None
                            )
                            if pair_supervise_pub:
                                vp_s = p_out["v_pub_scalar"].float()
                                dv_pub = vp_s[:pair_n] - vp_s[pair_n : 2 * pair_n]
                                if w_pair is not None:
                                    p_loss_t = (
                                        (F.smooth_l1_loss(dv_pub, pair_dq_dev, beta=0.05, reduction="none") * w_pair).mean()
                                        + 0.5 * (F.smooth_l1_loss(dv_priv, pair_dq_dev, beta=0.05, reduction="none") * w_pair).mean()
                                    )
                                else:
                                    p_loss_t = (
                                        F.smooth_l1_loss(dv_pub, pair_dq_dev, beta=0.05)
                                        + 0.5 * F.smooth_l1_loss(dv_priv, pair_dq_dev, beta=0.05)
                                    )
                            else:
                                dv_pub = None
                                if w_pair is not None:
                                    p_loss_t = (
                                        F.smooth_l1_loss(dv_priv, pair_dq_dev, beta=0.05, reduction="none") * w_pair
                                    ).mean()
                                else:
                                    p_loss_t = F.smooth_l1_loss(dv_priv, pair_dq_dev, beta=0.05)
                            phl_e: torch.Tensor | None = None
                            rhl_e: torch.Tensor | None = None
                            if str(getattr(net, "hl_mode", "legacy")).lower() != "off":
                                if pair_supervise_pub and p_out.get("pub_hl_logits") is not None:
                                    phl_p = F.softmax(p_out["pub_hl_logits"].float(), dim=-1)
                                    phl_e = (phl_p * net.pub_value_hl_macro.bin_centers.float().unsqueeze(0)).sum(dim=-1)
                                    dv_hl = phl_e[:pair_n] - phl_e[pair_n : 2 * pair_n]
                                    if w_pair is not None:
                                        p_loss_t = p_loss_t + 0.5 * (
                                            F.smooth_l1_loss(dv_hl, pair_dq_dev, beta=0.05, reduction="none") * w_pair
                                        ).mean()
                                    else:
                                        p_loss_t = p_loss_t + 0.5 * F.smooth_l1_loss(dv_hl, pair_dq_dev, beta=0.05)
                                if p_out.get("priv_hl_logits") is not None:
                                    rhl_w = 0.25 if pair_supervise_pub else 0.5
                                    rhl_p = F.softmax(p_out["priv_hl_logits"].float(), dim=-1)
                                    rhl_e = (rhl_p * net.value_hl_macro.bin_centers.float().unsqueeze(0)).sum(dim=-1)
                                    dv_rhl = rhl_e[:pair_n] - rhl_e[pair_n : 2 * pair_n]
                                    if w_pair is not None:
                                        p_loss_t = p_loss_t + rhl_w * (
                                            F.smooth_l1_loss(dv_rhl, pair_dq_dev, beta=0.05, reduction="none") * w_pair
                                        ).mean()
                                    else:
                                        p_loss_t = p_loss_t + rhl_w * F.smooth_l1_loss(dv_rhl, pair_dq_dev, beta=0.05)
                            if float(pair_bt_coef) > 0.0:
                                w_bt = w_pair if w_pair is not None else torch.ones_like(pair_dq_dev)
                                sgn_dq = torch.sign(pair_dq_dev)
                                bt_b = float(pair_bt_beta)
                                if pair_supervise_pub and dv_pub is not None:
                                    bt_loss = -(w_bt * F.logsigmoid(bt_b * sgn_dq * dv_pub)).mean()
                                    bt_loss = bt_loss - 0.5 * (w_bt * F.logsigmoid(bt_b * sgn_dq * dv_priv)).mean()
                                    if phl_e is not None:
                                        dv_hl = phl_e[:pair_n] - phl_e[pair_n : 2 * pair_n]
                                        bt_loss = bt_loss - 0.5 * (w_bt * F.logsigmoid(bt_b * sgn_dq * dv_hl)).mean()
                                    if rhl_e is not None:
                                        dv_rhl = rhl_e[:pair_n] - rhl_e[pair_n : 2 * pair_n]
                                        bt_loss = bt_loss - 0.25 * (w_bt * F.logsigmoid(bt_b * sgn_dq * dv_rhl)).mean()
                                else:
                                    bt_loss = -(w_bt * F.logsigmoid(bt_b * sgn_dq * dv_priv)).mean()
                                    if rhl_e is not None:
                                        dv_rhl = rhl_e[:pair_n] - rhl_e[pair_n : 2 * pair_n]
                                        bt_loss = bt_loss - 0.5 * (w_bt * F.logsigmoid(bt_b * sgn_dq * dv_rhl)).mean()
                                p_loss_t = p_loss_t + float(pair_bt_coef) * bt_loss
                            (float(macro_vine_pair_coef) * aux_loss_scale * p_loss_t).backward()
                        with torch.no_grad():
                            total_vine_pair.add_(p_loss_t.detach().double())
                            pair_steps += 1
                    if true_pair_dev is not None and true_pair_dq_dev is not None and true_pair_n > 0:
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                            tp_out = net(
                                true_pair_dev,
                                hl_detach=False,
                                use_priv=False,
                                compute_aux=False,
                                compute_logits=False,
                                compute_pub_hl=True,
                            )
                            tp_vp_s = tp_out["v_pub_scalar"].float()
                            dv_pub_tp = tp_vp_s[:true_pair_n] - tp_vp_s[true_pair_n : 2 * true_pair_n]
                            w_tp = (
                                (true_pair_dq_dev.abs() / float(true_pair_weight_scale)).clamp(max=1.0)
                                if float(true_pair_weight_scale) > 0.0
                                else None
                            )
                            if w_tp is not None:
                                tp_scalar_loss = (
                                    F.smooth_l1_loss(dv_pub_tp, true_pair_dq_dev, beta=0.05, reduction="none") * w_tp
                                ).mean()
                            else:
                                tp_scalar_loss = F.smooth_l1_loss(dv_pub_tp, true_pair_dq_dev, beta=0.05)
                            dv_hl_tp: torch.Tensor | None = None
                            if (
                                str(getattr(net, "hl_mode", "legacy")).lower() != "off"
                                and tp_out.get("pub_hl_logits") is not None
                            ):
                                phl_p_tp = F.softmax(tp_out["pub_hl_logits"].float(), dim=-1)
                                phl_e_tp = (phl_p_tp * net.pub_value_hl_macro.bin_centers.float().unsqueeze(0)).sum(dim=-1)
                                dv_hl_tp = phl_e_tp[:true_pair_n] - phl_e_tp[true_pair_n : 2 * true_pair_n]
                                if w_tp is not None:
                                    tp_hl_loss = (
                                        F.smooth_l1_loss(dv_hl_tp, true_pair_dq_dev, beta=0.05, reduction="none") * w_tp
                                    ).mean()
                                else:
                                    tp_hl_loss = F.smooth_l1_loss(dv_hl_tp, true_pair_dq_dev, beta=0.05)
                                tp_loss = tp_hl_loss + 0.5 * tp_scalar_loss
                            else:
                                tp_loss = tp_scalar_loss
                            if float(true_pair_bt_coef) > 0.0:
                                w_bt_tp = w_tp if w_tp is not None else torch.ones_like(true_pair_dq_dev)
                                sgn_dq_tp = torch.sign(true_pair_dq_dev)
                                bt_b_tp = float(true_pair_bt_beta)
                                if dv_hl_tp is not None:
                                    bt_tp = -(w_bt_tp * F.logsigmoid(bt_b_tp * sgn_dq_tp * dv_hl_tp)).mean()
                                    bt_tp = bt_tp - 0.5 * (w_bt_tp * F.logsigmoid(bt_b_tp * sgn_dq_tp * dv_pub_tp)).mean()
                                else:
                                    bt_tp = -(w_bt_tp * F.logsigmoid(bt_b_tp * sgn_dq_tp * dv_pub_tp)).mean()
                                tp_loss = tp_loss + float(true_pair_bt_coef) * bt_tp
                            (float(true_pair_coef) * aux_loss_scale * tp_loss).backward()
                        with torch.no_grad():
                            total_true_vine_pair.add_(tp_loss.detach().double())
                            true_pair_steps += 1
                    if t0_cv_dev is not None and t0_cv_tgt_dev is not None and t0_cv_n > 0:
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                            t0_out = net(
                                t0_cv_dev,
                                hl_detach=False,
                                use_priv=True,
                                compute_aux=False,
                                compute_logits=False,
                                compute_pub_hl=bool(pair_supervise_pub),
                            )
                            tvr_s = t0_out["v_priv_scalar"][:t0_cv_n].float()
                            priv_tgt = t0_cv_priv_tgt_dev if t0_cv_priv_tgt_dev is not None else t0_cv_tgt_dev
                            if pair_supervise_pub:
                                tvp_s = t0_out["v_pub_scalar"][:t0_cv_n].float()
                                cv_loss_t = F.mse_loss(tvp_s, t0_cv_tgt_dev) + 0.5 * F.mse_loss(tvr_s, priv_tgt)
                                if str(getattr(net, "hl_mode", "legacy")).lower() != "off":
                                    if t0_out.get("pub_hl_logits") is not None:
                                        cv_loss_t = cv_loss_t + 0.5 * _hl_gauss_ce_per(
                                            t0_out["pub_hl_logits"][:t0_cv_n].float(),
                                            t0_cv_tgt_dev,
                                            phl_m_edges,
                                            phl_m_sigma,
                                            phl_m_vmin,
                                            phl_m_vmax,
                                        ).mean()
                                    if t0_out.get("priv_hl_logits") is not None:
                                        cv_loss_t = cv_loss_t + 0.25 * _hl_gauss_ce_per(
                                            t0_out["priv_hl_logits"][:t0_cv_n].float(),
                                            priv_tgt,
                                            hl_m_edges,
                                            hl_m_sigma,
                                            hl_m_vmin,
                                            hl_m_vmax,
                                        ).mean()
                            else:
                                cv_loss_t = F.mse_loss(tvr_s, priv_tgt)
                                if (
                                    str(getattr(net, "hl_mode", "legacy")).lower() != "off"
                                    and t0_out.get("priv_hl_logits") is not None
                                ):
                                    cv_loss_t = cv_loss_t + 0.5 * _hl_gauss_ce_per(
                                        t0_out["priv_hl_logits"][:t0_cv_n].float(),
                                        priv_tgt,
                                        hl_m_edges,
                                        hl_m_sigma,
                                        hl_m_vmin,
                                        hl_m_vmax,
                                    ).mean()
                            (float(macro_vine_t0_cv_v_coef) * aux_loss_scale * cv_loss_t).backward()
                        with torch.no_grad():
                            total_vine_t0_cv.add_(cv_loss_t.detach().double())
                            t0_cv_steps += 1
                    if term_res_dev is not None and term_res_tgt_dev is not None and term_res_raw_n > 0:
                        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                            tr_out = net(
                                term_res_dev,
                                hl_detach=True,
                                use_priv=False,
                                compute_aux=False,
                                compute_logits=False,
                                only_res=True,
                            )
                            tr_pred = tr_out.get("v_res")
                            if tr_pred is not None:
                                tr_loss = F.smooth_l1_loss(tr_pred[:term_res_raw_n].float(), term_res_tgt_dev, beta=0.05)
                                (float(combat_res_coef) * aux_loss_scale * tr_loss).backward()
                                with torch.no_grad():
                                    total_term_v_res.add_(tr_loss.detach().double())
                if float(kl_lr_target) > 0.0:
                    cur_kl_tot_win = float(stats_acc[11].item())
                    win_kl = (cur_kl_tot_win - prev_win_kl_tot) / float(max(1, rem_in_window))
                    prev_win_kl_tot = cur_kl_tot_win
                    if win_kl > float(kl_lr_target):
                        brake_scale = max(float(kl_lr_min_scale), min(brake_scale, float(kl_lr_target) / win_kl))
                        brake_min = min(brake_min, brake_scale)
                        for g_idx, g in enumerate(opt.param_groups):
                            g["lr"] = orig_lrs[g_idx] * brake_scale
                        if orig_muon_lr is not None and hasattr(opt, "muon"):
                            opt.muon.lr = orig_muon_lr * brake_scale
                if fh_opt is not None and net.fh_pred is not None:
                    gn, skipped = guarded_opt_step(tracked_params, opt, max_norm=max_grad_norm)
                    _, _fh_skipped = guarded_opt_step(net.fh_pred, fh_opt, max_norm=float(fh_max_grad_norm))
                    fh_opt.zero_grad(set_to_none=True)
                else:
                    gn, skipped = guarded_opt_step(net, opt, max_norm=max_grad_norm)
                opt.zero_grad(set_to_none=True)
                opt_steps += 1
                total_gn += float(gn) if np.isfinite(gn) else 0.0
                if skipped:
                    skip_nf += 1
                elif tracked_params:
                    with torch.no_grad():
                        cur_list = (
                            [p.detach() for p in tracked_params]
                            if tracked_all_fp32
                            else [p.detach().float() for p in tracked_params]
                        )
                        torch._foreach_sub_(p_prev, cur_list)
                        norms = torch._foreach_norm(p_prev)
                        step_sq_t = torch.stack(norms).double().pow(2).sum()
                        torch._foreach_copy_(p_prev, cur_list)
                        sum_step_norms_t.add_(torch.sqrt(step_sq_t))
        if ep_mb_cnt > 0:
            cur_kl_tot = float(stats_acc[11].item())
            last_ep_kl_val = (cur_kl_tot - prev_kl_tot) / float(ep_mb_cnt)
            prev_kl_tot = cur_kl_tot
        if float(max_approx_kl) > 0.0 and ep_mb_cnt > 0:
            if abs(last_ep_kl_val) > float(max_approx_kl):
                early_stop_kl = True
    finally:
        for g_idx, g in enumerate(opt.param_groups):
            g["lr"] = orig_lrs[g_idx]
        if orig_muon_lr is not None and hasattr(opt, "muon"):
            opt.muon.lr = orig_muon_lr

    with torch.no_grad():
        if tracked_params:
            init_sq_t = torch.zeros((), device=device, dtype=torch.float64)
            nb_disp = device.type == "cuda"
            for prev_t, init_cpu_t in zip(p_prev, p_init_cpu):
                diff_t = prev_t - init_cpu_t.to(device=device, non_blocking=nb_disp)
                init_sq_t.add_(diff_t.double().pow(2).sum())
            step_disp_t = torch.sqrt(init_sq_t)
        else:
            step_disp_t = torch.zeros((), device=device, dtype=torch.float64)

    denom = float(max(1, micro_cnt))
    stat_vals = torch.cat(
        [
            stats_acc,
            torch.stack(
                [
                    total_vine_pair,
                    total_vine_t0_cv,
                    total_term_v_res,
                    step_disp_t,
                    sum_step_norms_t,
                    total_true_vine_pair,
                    v_m_mc_sq_sum_t,
                    v_m_mc_cnt_t,
                ]
            ),
        ]
    ).cpu().tolist()
    # Indices 0..29 come from `stats_30`; indices 30..37 are boundary/outer accumulators.
    c_nt_tot = float(stat_vals[16])
    m_nt_tot = float(stat_vals[17])
    vc_cnt_tot = float(stat_vals[20])
    vm_cnt_tot = float(stat_vals[21])
    m_all_tot = float(stat_vals[22])
    v_pub_denom = max(1.0, vc_cnt_tot + vm_cnt_tot)
    v_pub_rmse = float(np.sqrt(float(stat_vals[4]) / v_pub_denom))
    v_combat_rmse = float(np.sqrt(float(stat_vals[18]) / vc_cnt_tot)) if vc_cnt_tot > 0.0 else 0.0
    v_macro_rmse = float(np.sqrt(float(stat_vals[19]) / vm_cnt_tot)) if vm_cnt_tot > 0.0 else 0.0
    vm_mc_cnt_tot = float(stat_vals[37])
    v_macro_mc_rmse = float(np.sqrt(float(stat_vals[36]) / vm_mc_cnt_tot)) if vm_mc_cnt_tot > 0.0 else v_macro_rmse
    step_disp_val = float(stat_vals[33])
    sum_step_norms_val = float(stat_vals[34])
    disp_ratio = (step_disp_val / sum_step_norms_val) if sum_step_norms_val > 1e-12 else 0.0
    mean_kl_val = float(stat_vals[11]) / denom
    kl_for_ddr = last_ep_kl_val if abs(last_ep_kl_val) > 1e-12 else mean_kl_val
    nontrivial_decisions = (c_nt_tot + m_nt_tot) / float(max(1, ep_ran))
    ddr_val = nontrivial_decisions / max(abs(kl_for_ddr), 1e-8)
    return {
        "policy_loss": float(stat_vals[0]) / denom,
        "value_loss": float(stat_vals[1]) / denom,
        "v_pub_loss": float(stat_vals[2]) / denom,
        "v_priv_loss": float(stat_vals[3]) / denom,
        "v_pub_rmse": v_pub_rmse,
        "hl_loss": float(stat_vals[5]) / denom,
        "fh_loss": float(stat_vals[6]) / denom,
        "ema_kl": float(stat_vals[7]) / denom,
        "kickstart_kl": float(stat_vals[24]) / denom,
        "reanalyze_loss": float(stat_vals[25]) / denom,
        "tree_loss": float(stat_vals[8]) / denom,
        "vine_v_loss": float(stat_vals[23]) / denom,
        "v_res_loss": (float(stat_vals[26]) + float(stat_vals[32])) / denom,
        "vine_pair_loss": float(stat_vals[30]) / float(max(1, pair_steps)),
        "true_vine_pair_loss": float(stat_vals[35]) / float(max(1, true_pair_steps)),
        "true_vine_pairs_kept": float(true_pair_n),
        "vine_t0_cv_loss": float(stat_vals[31]) / float(max(1, t0_cv_steps)),
        "factored_loss": float(stat_vals[9]) / denom,
        "entropy": float(stat_vals[10]) / denom,
        "kl": mean_kl_val,
        "kl_last": float(last_ep_kl_val),
        "ddr": float(ddr_val),
        "clip_frac": float(stat_vals[27]) / denom,
        "prox_kl": float(stat_vals[28]) / denom,
        "uniform_kl": float(stat_vals[29]) / denom,
        "nontrivial_decisions": float(nontrivial_decisions),
        "pi_combat": (float(stat_vals[12]) / c_nt_tot) if c_nt_tot > 0.0 else 0.0,
        "pi_macro": (float(stat_vals[13]) / m_nt_tot) if m_nt_tot > 0.0 else 0.0,
        "ent_combat": (float(stat_vals[14]) / c_nt_tot) if c_nt_tot > 0.0 else 0.0,
        "ent_macro": (float(stat_vals[15]) / m_nt_tot) if m_nt_tot > 0.0 else 0.0,
        "v_combat_rmse": v_combat_rmse,
        "v_macro_rmse": v_macro_rmse,
        "v_macro_mc_rmse": v_macro_mc_rmse,
        "macro_frac": m_all_tot / float(max(1.0, pop_sample_cnt)),
        "grad_norm": total_gn / float(max(1, opt_steps)),
        "disp_ratio": disp_ratio,
        "step_disp": step_disp_val,
        "sum_step_norms": sum_step_norms_val,
        "skip_nf": float(skip_nf),
        "steps": float(opt_steps),
        "conf_drop_frac": float(conf_drop_frac),
        "kept_rows": float(kept_rows),
        "kl_brake_min": float(brake_min),
    }
