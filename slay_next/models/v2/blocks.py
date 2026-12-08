"""Wave C v2 building blocks: version-counter-free RMSNorm, QK-Norm Attention, Dual SDPA/FP32 & Jagged FA2, SwiGLU."""
from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

_FA2_JAGGED_AVAIL: bool | None = None


def _work_dtype(tensor: torch.Tensor) -> torch.dtype:
    """Return active autocast compute dtype when enabled, else `tensor.dtype`."""
    dev_type = tensor.device.type
    if torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return tensor.dtype


def _rms_norm_tensor(x: torch.Tensor, dim: int, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Eager `F.rms_norm` with `.to(x.dtype)` guard; explicit FP32 formula under ONNX export or `torch.compile`."""
    if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * rms).to(x.dtype) * weight.to(x.dtype)
    return F.rms_norm(x, (dim,), weight.to(x.dtype), eps).to(x.dtype)


class RMSNorm(nn.Module):
    """Version-counter-free RMSNorm safe for `torch.inference_mode`, CUDA Graphs, BF16 autocast, and ONNX opset 17."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm_tensor(x, self.dim, self.weight, self.eps)


@torch.compiler.disable
def _probe_flash_attn_jagged() -> bool:
    """Cached runtime probe verifying `SDPBackend.FLASH_ATTENTION` works with BF16 NJT SDPA."""
    global _FA2_JAGGED_AVAIL
    if _FA2_JAGGED_AVAIL is not None:
        return _FA2_JAGGED_AVAIL
    if (
        not torch.cuda.is_available()
        or not hasattr(torch, "nested")
        or not hasattr(torch.nested, "nested_tensor_from_jagged")
    ):
        _FA2_JAGGED_AVAIL = False
        return False
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        dev = torch.device("cuda", torch.cuda.current_device())
        with torch.no_grad():
            q = torch.randn(6, 2, 32, device=dev, dtype=torch.bfloat16)
            k = torch.randn(8, 2, 32, device=dev, dtype=torch.bfloat16)
            v = torch.randn(8, 2, 32, device=dev, dtype=torch.bfloat16)
            q_off = torch.tensor([0, 2, 6], device=dev, dtype=torch.int32)
            k_off = torch.tensor([0, 3, 8], device=dev, dtype=torch.int32)
            nq = torch.nested.nested_tensor_from_jagged(q, offsets=q_off, min_seqlen=2, max_seqlen=4).transpose(1, 2)
            nk = torch.nested.nested_tensor_from_jagged(k, offsets=k_off, min_seqlen=3, max_seqlen=5).transpose(1, 2)
            nv = torch.nested.nested_tensor_from_jagged(v, offsets=k_off, min_seqlen=3, max_seqlen=5).transpose(1, 2)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = F.scaled_dot_product_attention(nq, nk, nv, dropout_p=0.0, is_causal=False)
            vals = out.transpose(1, 2).values()
            ok = bool(vals.shape == (6, 2, 32) and bool(torch.isfinite(vals).all()))
    except Exception:
        ok = False
    _FA2_JAGGED_AVAIL = ok
    return ok


def _jagged_fa2_attention(
    q_flat: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    q_offsets: torch.Tensor,
    kv_offsets: torch.Tensor,
    min_q: int,
    max_q: int,
    min_k: int,
    max_k: int,
) -> torch.Tensor:
    """Strict NJT FlashAttention-2 execution on packed flat `[N, H, hd]` Q/K/V tensors."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q_c = q_flat.contiguous()
    k_c = k_flat.to(q_c.dtype).contiguous()
    v_c = v_flat.to(q_c.dtype).contiguous()
    nq = torch.nested.nested_tensor_from_jagged(
        q_c,
        offsets=q_offsets,
        min_seqlen=int(min_q),
        max_seqlen=int(max_q),
    ).transpose(1, 2)
    nk = torch.nested.nested_tensor_from_jagged(
        k_c,
        offsets=kv_offsets,
        min_seqlen=int(min_k),
        max_seqlen=int(max_k),
    ).transpose(1, 2)
    nv = torch.nested.nested_tensor_from_jagged(
        v_c,
        offsets=kv_offsets,
        min_seqlen=int(min_k),
        max_seqlen=int(max_k),
    ).transpose(1, 2)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = F.scaled_dot_product_attention(nq, nk, nv, dropout_p=0.0, is_causal=False)
    return out.transpose(1, 2).values()


def _jagged_cross_q_fn(
    q_x_flat: torch.Tensor,
    w_nq: torch.Tensor,
    w_q: torch.Tensor,
    w_qn: torch.Tensor,
    n_heads: int,
    head_dim: int,
    eps_nq: float,
    eps_qn: float,
) -> torch.Tensor:
    d = int(w_nq.shape[0])
    hq = _rms_norm_tensor(q_x_flat, d, w_nq, eps_nq)
    q = F.linear(hq, w_q).unflatten(-1, (n_heads, head_dim))
    return _rms_norm_tensor(q, head_dim, w_qn, eps_qn)


def _jagged_cross_kv_fn(
    kv_x_flat: torch.Tensor,
    w_nkv: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_kn: torch.Tensor,
    n_heads: int,
    head_dim: int,
    eps_nkv: float,
    eps_kn: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    d = int(w_nkv.shape[0])
    hkv = _rms_norm_tensor(kv_x_flat, d, w_nkv, eps_nkv)
    k = F.linear(hkv, w_k).unflatten(-1, (n_heads, head_dim))
    v = F.linear(hkv, w_v).unflatten(-1, (n_heads, head_dim))
    k = _rms_norm_tensor(k, head_dim, w_kn, eps_kn)
    return k, v


def _jagged_cross_post_fn(
    q_x_flat: torch.Tensor,
    y_flat: torch.Tensor,
    w_o: torch.Tensor,
) -> torch.Tensor:
    return q_x_flat + F.linear(y_flat.flatten(-2), w_o)


def _jagged_blk_pre_fn(
    x_flat: torch.Tensor,
    w_n1: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_qn: torch.Tensor,
    w_kn: torch.Tensor,
    n_heads: int,
    head_dim: int,
    eps_n1: float,
    eps_qn: float,
    eps_kn: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d = int(w_n1.shape[0])
    h = _rms_norm_tensor(x_flat, d, w_n1, eps_n1)
    q = F.linear(h, w_q).unflatten(-1, (n_heads, head_dim))
    k = F.linear(h, w_k).unflatten(-1, (n_heads, head_dim))
    v = F.linear(h, w_v).unflatten(-1, (n_heads, head_dim))
    q = _rms_norm_tensor(q, head_dim, w_qn, eps_qn)
    k = _rms_norm_tensor(k, head_dim, w_kn, eps_kn)
    return q, k, v


def _jagged_blk_post_fn(
    x_flat: torch.Tensor,
    y_flat: torch.Tensor,
    w_o: torch.Tensor,
    w_n2: torch.Tensor,
    w_g: torch.Tensor,
    w_u: torch.Tensor,
    w_d: torch.Tensor,
    eps_n2: float,
) -> torch.Tensor:
    d = int(w_n2.shape[0])
    x1 = x_flat + F.linear(y_flat.flatten(-2), w_o)
    h2 = _rms_norm_tensor(x1, d, w_n2, eps_n2)
    return x1 + F.linear(F.silu(F.linear(h2, w_g)) * F.linear(h2, w_u), w_d)


def _jagged_blk_post_pre_fn(
    x_flat: torch.Tensor,
    y_flat: torch.Tensor,
    w_o: torch.Tensor,
    w_n2: torch.Tensor,
    w_g: torch.Tensor,
    w_u: torch.Tensor,
    w_d: torch.Tensor,
    eps_n2: float,
    next_w_n1: torch.Tensor,
    next_w_q: torch.Tensor,
    next_w_k: torch.Tensor,
    next_w_v: torch.Tensor,
    next_w_qn: torch.Tensor,
    next_w_kn: torch.Tensor,
    n_heads: int,
    head_dim: int,
    next_eps_n1: float,
    next_eps_qn: float,
    next_eps_kn: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused cross-layer trunk bridge: `blk[i]` post (O + residual + SwiGLU FFN) -> `blk[i+1]` pre (RMSNorm + QKV)."""
    x_next = _jagged_blk_post_fn(x_flat, y_flat, w_o, w_n2, w_g, w_u, w_d, eps_n2)
    q_next, k_next, v_next = _jagged_blk_pre_fn(
        x_next,
        next_w_n1,
        next_w_q,
        next_w_k,
        next_w_v,
        next_w_qn,
        next_w_kn,
        n_heads,
        head_dim,
        next_eps_n1,
        next_eps_qn,
        next_eps_kn,
    )
    return x_next, q_next, k_next, v_next


def _mha_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_mask: torch.Tensor,
    head_dim: int,
    use_sdpa: bool,
) -> torch.Tensor:
    """Scaled multi-head attention with empty-row NaN guard and SDPA/explicit-fp32 dual backend.

    Args:
        q: `[B, H, L_q, hd]`
        k: `[B, H, L_k, hd]`
        v: `[B, H, L_k, hd]`
        key_mask: bool mask of shape `[B, L_k]` or `[B, L_q, L_k]` (`True` = valid key).
        head_dim: static per-head feature dimension `hd`.
        use_sdpa: True uses `F.scaled_dot_product_attention`, False uses explicit fp32 matmul.
    """
    if (not torch.onnx.is_in_onnx_export()) and k.shape[2] == 0:
        return torch.zeros_like(q)

    row_has = key_mask.any(dim=-1, keepdim=True)  # [B, 1] or [B, L_q, 1]
    if key_mask.ndim == 2:
        row_has_bcast = row_has.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, 1]
    else:
        row_has_bcast = row_has.unsqueeze(1)  # [B, 1, L_q, 1]

    if use_sdpa and not torch.onnx.is_in_onnx_export():
        # Guard empty rows so SDPA softmax never receives an all-False (-inf) row -> NaN.
        safe_mask = torch.cat([key_mask[..., :1] | (~row_has), key_mask[..., 1:]], dim=-1)
        attn_mask = safe_mask.unsqueeze(1).unsqueeze(2) if key_mask.ndim == 2 else safe_mask.unsqueeze(1)
        k_c = k.to(q.dtype)
        v_c = v.to(q.dtype)
        try:
            y = F.scaled_dot_product_attention(q, k_c, v_c, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
            return torch.where(row_has_bcast, y, torch.zeros_like(y))
        except RuntimeError:
            pass

    scale = float(head_dim) ** -0.5
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    km = key_mask.unsqueeze(1).unsqueeze(2) if key_mask.ndim == 2 else key_mask.unsqueeze(1)
    scores = scores.masked_fill(~km, -1e9)
    attn = F.softmax(scores, dim=-1)
    y = torch.matmul(attn, v.float()).to(q.dtype)
    return torch.where(row_has_bcast, y, torch.zeros_like(y))


class SwiGLU(nn.Module):
    """Muon-2D-friendly SwiGLU FFN with separate `w_gate`, `w_up`, `w_down` (`bias=False`)."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MHAWithQKNorm(nn.Module):
    """Multi-head attention with separate Q/K/V/O projections and per-head QK-RMSNorm."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        use_sdpa: bool = True,
        kv_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.kv_dim = int(self.d_model if kv_dim is None else kv_dim)
        self.n_heads = int(n_heads)
        if self.d_model <= 0 or self.kv_dim <= 0 or self.n_heads <= 0:
            raise ValueError(
                f"d_model ({self.d_model}), kv_dim ({self.kv_dim}), and n_heads ({self.n_heads}) must be > 0"
            )
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        self.head_dim = self.d_model // self.n_heads
        self.use_sdpa = bool(use_sdpa)

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.kv_dim, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.kv_dim, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        q_x: torch.Tensor | None,
        kv_x: torch.Tensor,
        key_mask: torch.Tensor,
        *,
        precomputed_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if precomputed_q is not None:
            if precomputed_q.ndim != 4:
                raise ValueError(f"precomputed_q must be 4D [1|B, H, L_q, hd], got {tuple(precomputed_q.shape)}")
            q = precomputed_q.expand(kv_x.shape[0], -1, -1, -1)
        else:
            if q_x is None:
                raise ValueError("MHAWithQKNorm.forward requires q_x or precomputed_q")
            q = self.q_proj(q_x).unflatten(-1, (self.n_heads, self.head_dim)).transpose(1, 2)
            q = self.q_norm(q)
        k = self.k_proj(kv_x).unflatten(-1, (self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(kv_x).unflatten(-1, (self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k)
        y = _mha_attention(q, k, v, key_mask, self.head_dim, self.use_sdpa)
        y_flat = y.transpose(1, 2).flatten(-2)
        return self.o_proj(y_flat)

    def forward_jagged(
        self,
        q_x_flat: torch.Tensor | None,
        kv_x_flat: torch.Tensor,
        q_offsets: torch.Tensor,
        kv_offsets: torch.Tensor,
        min_q: int,
        max_q: int,
        min_k: int,
        max_k: int,
        *,
        q_flat_precomputed: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if q_flat_precomputed is not None:
            q = q_flat_precomputed
        else:
            if q_x_flat is None:
                raise ValueError("MHAWithQKNorm.forward_jagged requires q_x_flat or q_flat_precomputed")
            q = self.q_norm(self.q_proj(q_x_flat).unflatten(-1, (self.n_heads, self.head_dim)))
        k = self.k_norm(self.k_proj(kv_x_flat).unflatten(-1, (self.n_heads, self.head_dim)))
        v = self.v_proj(kv_x_flat).unflatten(-1, (self.n_heads, self.head_dim))
        y = _jagged_fa2_attention(q, k, v, q_offsets, kv_offsets, min_q, max_q, min_k, max_k)
        return self.o_proj(y.flatten(-2))


class TransformerBlockV2(nn.Module):
    """Pre-RMSNorm Self-Attention (with QK-Norm) + Pre-RMSNorm SwiGLU FFN block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, use_sdpa: bool = True) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MHAWithQKNorm(d_model, n_heads, use_sdpa=use_sdpa)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    @property
    def use_sdpa(self) -> bool:
        return self.attn.use_sdpa

    @use_sdpa.setter
    def use_sdpa(self, flag: bool) -> None:
        self.attn.use_sdpa = bool(flag)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, key_mask)
        x = x + self.ffn(self.norm2(x))
        return x

    def forward_jagged(
        self,
        x_flat: torch.Tensor,
        offsets: torch.Tensor,
        min_seqlen: int = 11,
        max_seqlen: int = 47,
        *,
        pre_fn: Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
        post_fn: Callable[..., torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if pre_fn is not None and post_fn is not None:
            q, k, v = pre_fn(
                x_flat,
                self.norm1.weight,
                self.attn.q_proj.weight,
                self.attn.k_proj.weight,
                self.attn.v_proj.weight,
                self.attn.q_norm.weight,
                self.attn.k_norm.weight,
                self.attn.n_heads,
                self.attn.head_dim,
                self.norm1.eps,
                self.attn.q_norm.eps,
                self.attn.k_norm.eps,
            )
            y = _jagged_fa2_attention(
                q, k, v, offsets, offsets, min_seqlen, max_seqlen, min_seqlen, max_seqlen
            )
            return post_fn(
                x_flat,
                y,
                self.attn.o_proj.weight,
                self.norm2.weight,
                self.ffn.w_gate.weight,
                self.ffn.w_up.weight,
                self.ffn.w_down.weight,
                self.norm2.eps,
            )
        h = self.norm1(x_flat)
        x1 = x_flat + self.attn.forward_jagged(
            h, h, offsets, offsets, min_seqlen, max_seqlen, min_seqlen, max_seqlen
        )
        return x1 + self.ffn(self.norm2(x1))


class CrossAttnLayerV2(nn.Module):
    """Pre-RMSNorm residual cross-attention layer with per-head QK-Norm and empty-row NaN guard."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        use_sdpa: bool = True,
        kv_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.kv_dim = int(d_model if kv_dim is None else kv_dim)
        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(self.kv_dim)
        self.attn = MHAWithQKNorm(d_model, n_heads, use_sdpa=use_sdpa, kv_dim=self.kv_dim)

    @property
    def use_sdpa(self) -> bool:
        return self.attn.use_sdpa

    @use_sdpa.setter
    def use_sdpa(self, flag: bool) -> None:
        self.attn.use_sdpa = bool(flag)

    def forward(
        self,
        q_x: torch.Tensor,
        kv_x: torch.Tensor,
        key_mask: torch.Tensor,
    ) -> torch.Tensor:
        return q_x + self.attn(self.norm_q(q_x), self.norm_kv(kv_x), key_mask)

    def forward_jagged(
        self,
        q_x_flat: torch.Tensor,
        kv_x_flat: torch.Tensor,
        q_offsets: torch.Tensor,
        kv_offsets: torch.Tensor,
        min_q: int,
        max_q: int,
        min_k: int,
        max_k: int,
        *,
        q_fn: Callable[..., torch.Tensor] | None = None,
        kv_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
        post_fn: Callable[..., torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if q_fn is not None and kv_fn is not None and post_fn is not None:
            q = q_fn(
                q_x_flat,
                self.norm_q.weight,
                self.attn.q_proj.weight,
                self.attn.q_norm.weight,
                self.attn.n_heads,
                self.attn.head_dim,
                self.norm_q.eps,
                self.attn.q_norm.eps,
            )
            k, v = kv_fn(
                kv_x_flat,
                self.norm_kv.weight,
                self.attn.k_proj.weight,
                self.attn.v_proj.weight,
                self.attn.k_norm.weight,
                self.attn.n_heads,
                self.attn.head_dim,
                self.norm_kv.eps,
                self.attn.k_norm.eps,
            )
            y = _jagged_fa2_attention(q, k, v, q_offsets, kv_offsets, min_q, max_q, min_k, max_k)
            return post_fn(q_x_flat, y, self.attn.o_proj.weight)
        return q_x_flat + self.attn.forward_jagged(
            self.norm_q(q_x_flat),
            self.norm_kv(kv_x_flat),
            q_offsets,
            kv_offsets,
            min_q,
            max_q,
            min_k,
            max_k,
        )


__all__ = [
    "CrossAttnLayerV2",
    "MHAWithQKNorm",
    "RMSNorm",
    "SwiGLU",
    "TransformerBlockV2",
    "_jagged_blk_post_fn",
    "_jagged_blk_post_pre_fn",
    "_jagged_blk_pre_fn",
    "_jagged_cross_kv_fn",
    "_jagged_cross_post_fn",
    "_jagged_cross_q_fn",
    "_jagged_fa2_attention",
    "_mha_attention",
    "_probe_flash_attn_jagged",
    "_work_dtype",
]
