"""Custom Triton CSR reduction & prototype attention kernels for UnifiedNet sparse pools.

Requires pool items to be ordered contiguously by `(pool_idx, batch_idx, slot_idx)` via
`active_p.permute(1, 0, 2).nonzero(as_tuple=True)`, yielding conflict-free CSR segments
of length `<= 48` per `(pool, row)` with zero BF16 atomics and zero intermediate `[B, 2, L, d]`
padding allocations.
"""
from __future__ import annotations

import sys

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = bool(sys.platform.startswith("linux") and torch.cuda.is_available())
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


if triton is not None and tl is not None:

    @triton.jit
    def _pool_csr_mean_fwd_kernel(
        X_ptr,
        OFF_ptr,
        OUT_ptr,
        B: tl.constexpr,
        N_POOLS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pb = tl.program_id(0).to(tl.int64)
        pi = pb // B
        b = pb % B
        start = tl.load(OFF_ptr + pb).to(tl.int64)
        end = tl.load(OFF_ptr + pb + 1).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D
        out_off = (b * N_POOLS + pi) * D + offs_d
        if start >= end:
            tl.store(OUT_ptr + out_off, tl.zeros((BLOCK_D,), dtype=tl.float32), mask=mask_d)
            return
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for idx in range(start, end):
            xv = tl.load(X_ptr + idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            acc += xv
        cnt = (end - start).to(tl.float32)
        tl.store(OUT_ptr + out_off, acc / cnt, mask=mask_d)

    @triton.jit
    def _pool_csr_mean_bwd_kernel(
        OFF_ptr,
        DOUT_ptr,
        DX_ptr,
        B: tl.constexpr,
        N_POOLS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pb = tl.program_id(0).to(tl.int64)
        start = tl.load(OFF_ptr + pb).to(tl.int64)
        end = tl.load(OFF_ptr + pb + 1).to(tl.int64)
        if start >= end:
            return
        pi = pb // B
        b = pb % B
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        mask_d = offs_d < D
        inv_c = 1.0 / (end - start).to(tl.float32)
        g = tl.load(DOUT_ptr + (b * N_POOLS + pi) * D + offs_d, mask=mask_d, other=0.0).to(tl.float32) * inv_c
        for idx in range(start, end):
            tl.store(DX_ptr + idx * D + offs_d, g, mask=mask_d)

    @triton.jit
    def _proto_csr_fwd_kernel(
        X_ptr,
        SC_ptr,
        OFF_ptr,
        OUT_ptr,
        W_ptr,
        D: tl.constexpr,
        K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SAVE_W: tl.constexpr,
    ):
        """2-pass vectorized-K Softmax + weighted CSR reduction (`X` loaded once per row)."""
        b = tl.program_id(0).to(tl.int64)
        start = tl.load(OFF_ptr + b).to(tl.int64)
        end = tl.load(OFF_ptr + b + 1).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mask_d = offs_d < D
        mask_k = offs_k < K
        if start >= end:
            z = tl.zeros((BLOCK_K, BLOCK_D), dtype=tl.float32)
            tl.store(
                OUT_ptr + (b * K + offs_k[:, None]) * D + offs_d[None, :],
                z,
                mask=mask_k[:, None] & mask_d[None, :],
            )
            return
        m = tl.load(SC_ptr + start * K + offs_k, mask=mask_k, other=-1e9).to(tl.float32)
        for idx in range(start + 1, end):
            s = tl.load(SC_ptr + idx * K + offs_k, mask=mask_k, other=-1e9).to(tl.float32)
            m = tl.maximum(m, s)
        denom = tl.zeros((BLOCK_K,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_K, BLOCK_D), dtype=tl.float32)
        for idx in range(start, end):
            s = tl.load(SC_ptr + idx * K + offs_k, mask=mask_k, other=-1e9).to(tl.float32)
            e = tl.where(mask_k, tl.exp(s - m), 0.0)
            denom += e
            xv = tl.load(X_ptr + idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            acc += e[:, None] * xv[None, :]
        inv_d = 1.0 / tl.maximum(denom, 1e-12)
        out = acc * inv_d[:, None]
        tl.store(
            OUT_ptr + (b * K + offs_k[:, None]) * D + offs_d[None, :],
            out,
            mask=mask_k[:, None] & mask_d[None, :],
        )
        if SAVE_W:
            for idx in range(start, end):
                s = tl.load(SC_ptr + idx * K + offs_k, mask=mask_k, other=-1e9).to(tl.float32)
                w_val = tl.where(mask_k, tl.exp(s - m), 0.0) * inv_d
                tl.store(W_ptr + idx * K + offs_k, w_val, mask=mask_k)

    @triton.jit
    def _proto_csr_bwd_kernel(
        X_ptr,
        W_ptr,
        OUT_ptr,
        OFF_ptr,
        DOUT_ptr,
        DX_ptr,
        DSC_ptr,
        D: tl.constexpr,
        K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Single-pass fused backward using `dot_sum_k = <dout_k, out_k>` (`X` loaded 1x)."""
        b = tl.program_id(0).to(tl.int64)
        start = tl.load(OFF_ptr + b).to(tl.int64)
        end = tl.load(OFF_ptr + b + 1).to(tl.int64)
        if start >= end:
            return
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        mask_d = offs_d < D
        mask_k = offs_k < K
        dout = tl.load(
            DOUT_ptr + (b * K + offs_k[:, None]) * D + offs_d[None, :],
            mask=mask_k[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.load(
            OUT_ptr + (b * K + offs_k[:, None]) * D + offs_d[None, :],
            mask=mask_k[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        dot_sum = tl.sum(dout * out, axis=1)
        for idx in range(start, end):
            w = tl.load(W_ptr + idx * K + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            xv = tl.load(X_ptr + idx * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            tl.store(DX_ptr + idx * D + offs_d, tl.sum(w[:, None] * dout, axis=0), mask=mask_d)
            g_w = tl.sum(dout * xv[None, :], axis=1)
            tl.store(DSC_ptr + idx * K + offs_k, w * (g_w - dot_sum), mask=mask_k)

    class _TritonPoolCSRMeanFn(torch.autograd.Function):
        @staticmethod
        def forward(  # type: ignore[override]
            ctx,
            x_p: torch.Tensor,
            offsets_5b: torch.Tensor,
            B: int,
            n_pools: int,
        ) -> torch.Tensor:
            d = int(x_p.shape[1])
            xc = x_p.contiguous()
            oc = offsets_5b.contiguous()
            out = torch.empty((B, n_pools, d), dtype=xc.dtype, device=xc.device)
            if B > 0:
                block_d = int(triton.next_power_of_2(max(16, d)))
                _pool_csr_mean_fwd_kernel[(n_pools * B,)](
                    xc,
                    oc,
                    out,
                    B=int(B),
                    N_POOLS=int(n_pools),
                    D=d,
                    BLOCK_D=block_d,
                )
            need_grad = bool(ctx.needs_input_grad[0])
            if need_grad:
                ctx.save_for_backward(oc)
            ctx.need_grad = need_grad
            ctx.meta = (int(x_p.shape[0]), int(B), int(n_pools), d, x_p.dtype, x_p.device)
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
            if not getattr(ctx, "need_grad", False):
                return None, None, None, None
            (oc,) = ctx.saved_tensors
            n_tot, B, n_pools, d, dt, dev = ctx.meta
            dx = torch.zeros((n_tot, d), dtype=dt, device=dev)
            if B > 0 and n_tot > 0:
                block_d = int(triton.next_power_of_2(max(16, d)))
                _pool_csr_mean_bwd_kernel[(n_pools * B,)](
                    oc,
                    grad_out.contiguous(),
                    dx,
                    B=B,
                    N_POOLS=n_pools,
                    D=d,
                    BLOCK_D=block_d,
                )
            return dx, None, None, None

    class _TritonProtoCSRAttnFn(torch.autograd.Function):
        @staticmethod
        def forward(  # type: ignore[override]
            ctx,
            x: torch.Tensor,
            sc: torch.Tensor,
            offsets: torch.Tensor,
        ) -> torch.Tensor:
            B = int(offsets.shape[0]) - 1
            N, D = int(x.shape[0]), int(x.shape[1])
            K = int(sc.shape[1])
            xc = x.contiguous()
            scc = sc.contiguous()
            oc = offsets.contiguous()
            out = torch.empty((B, K, D), dtype=xc.dtype, device=xc.device)
            # Inside autograd.Function.forward, torch.is_grad_enabled() is always False:
            # ctx.needs_input_grad is the sole reliable signal for backward activation.
            need_grad = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
            w = (
                torch.empty((N, K), dtype=torch.float32, device=xc.device)
                if need_grad
                else torch.empty((0,), dtype=torch.float32, device=xc.device)
            )
            if B > 0 and K > 0:
                block_d = int(triton.next_power_of_2(max(16, D)))
                block_k = int(triton.next_power_of_2(max(2, K)))
                _proto_csr_fwd_kernel[(B,)](
                    xc,
                    scc,
                    oc,
                    out,
                    w,
                    D=D,
                    K=K,
                    BLOCK_D=block_d,
                    BLOCK_K=block_k,
                    SAVE_W=need_grad,
                )
            if need_grad:
                ctx.save_for_backward(xc, w, out, oc)
            ctx.need_grad = need_grad
            ctx.meta = (B, N, D, K, sc.dtype)
            return out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
            if not getattr(ctx, "need_grad", False):
                return None, None, None
            xc, w, out, oc = ctx.saved_tensors
            B, N, D, K, sc_dt = ctx.meta
            dx = torch.zeros((N, D), dtype=xc.dtype, device=xc.device)
            dsc = torch.zeros((N, K), dtype=sc_dt, device=xc.device)
            if B > 0 and N > 0 and K > 0:
                block_d = int(triton.next_power_of_2(max(16, D)))
                block_k = int(triton.next_power_of_2(max(2, K)))
                _proto_csr_bwd_kernel[(B,)](
                    xc,
                    w,
                    out,
                    oc,
                    grad_out.contiguous(),
                    dx,
                    dsc,
                    D=D,
                    K=K,
                    BLOCK_D=block_d,
                    BLOCK_K=block_k,
                )
            return (
                dx if ctx.needs_input_grad[0] else None,
                dsc if ctx.needs_input_grad[1] else None,
                None,
            )


def triton_pool_csr_mean(
    x_p: torch.Tensor,
    offsets_5b: torch.Tensor,
    B: int,
    n_pools: int,
) -> torch.Tensor:
    """Mean-pool `[N, d]` ordered `(pi, b, s)` items into `[B, n_pools, d]` with FP32 accumulation."""
    if not TRITON_AVAILABLE or triton is None or not x_p.is_cuda:
        raise RuntimeError("triton_pool_csr_mean requires CUDA + Triton")
    b_i, np_i = int(B), int(n_pools)
    if x_p.ndim != 2 or offsets_5b.ndim != 1:
        raise ValueError(f"expected x_p 2D and offsets 1D, got {x_p.shape} and {offsets_5b.shape}")
    if b_i < 0 or np_i <= 0:
        raise ValueError(f"invalid B={b_i} or n_pools={np_i}")
    if offsets_5b.numel() != b_i * np_i + 1:
        raise ValueError(f"offsets_5b len {offsets_5b.numel()} != B*n_pools+1 ({b_i * np_i + 1})")
    if offsets_5b.device != x_p.device:
        raise ValueError(f"device mismatch: x_p={x_p.device} vs offsets_5b={offsets_5b.device}")
    return _TritonPoolCSRMeanFn.apply(x_p, offsets_5b, b_i, np_i)


def triton_proto_csr_attn(
    x: torch.Tensor,
    sc: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Softmax prototype attention over CSR-packed `[N, d]` items -> `[B, K, d]`."""
    if not TRITON_AVAILABLE or triton is None or not x.is_cuda:
        raise RuntimeError("triton_proto_csr_attn requires CUDA + Triton")
    if x.ndim != 2 or sc.ndim != 2 or offsets.ndim != 1:
        raise ValueError(f"expected x/sc 2D and offsets 1D, got {x.shape}, {sc.shape}, {offsets.shape}")
    if x.shape[0] != sc.shape[0]:
        raise ValueError(f"row mismatch: x={x.shape[0]} vs sc={sc.shape[0]}")
    if offsets.numel() < 1:
        raise ValueError("offsets must have at least 1 element")
    if sc.device != x.device or offsets.device != x.device:
        raise ValueError(f"device mismatch: x={x.device}, sc={sc.device}, offsets={offsets.device}")
    return _TritonProtoCSRAttnFn.apply(x, sc, offsets)
