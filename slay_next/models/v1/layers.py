"""Core Transformer building blocks and jagged helpers for v1 `UnifiedNet`."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _work_dtype(tensor: torch.Tensor) -> torch.dtype:
    """Return active autocast compute dtype when enabled, else `tensor.dtype`."""
    dev_type = tensor.device.type
    if torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return tensor.dtype


def _jagged_pre_fn(
    xv: torch.Tensor,
    w_n1: torch.Tensor,
    e_n1: torch.Tensor,
    w_qkv: torch.Tensor,
    b_qkv: torch.Tensor,
) -> torch.Tensor:
    xf = xv.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + e_n1.to(xf.dtype))
    hv = (xf * rms).to(xv.dtype) * w_n1.to(xv.dtype)
    return F.linear(hv, w_qkv, b_qkv)


def _jagged_post_fn(
    xv: torch.Tensor,
    yv: torch.Tensor,
    w_out: torch.Tensor,
    b_out: torch.Tensor,
    w_n2: torch.Tensor,
    e_n2: torch.Tensor,
    w_fc1: torch.Tensor,
    b_fc1: torch.Tensor,
    w_fc2: torch.Tensor,
    b_fc2: torch.Tensor,
) -> torch.Tensor:
    xv2 = xv + F.linear(yv, w_out, b_out)
    xf2 = xv2.float()
    rms2 = torch.rsqrt(xf2.pow(2).mean(dim=-1, keepdim=True) + e_n2.to(xf2.dtype))
    h2 = (xf2 * rms2).to(xv2.dtype) * w_n2.to(xv2.dtype)
    return xv2 + F.linear(F.gelu(F.linear(h2, w_fc1, b_fc1)), w_fc2, b_fc2)


def _jagged_final_fn(xv: torch.Tensor, w_f: torch.Tensor, e_f: torch.Tensor) -> torch.Tensor:
    ff = xv.float()
    rms = torch.rsqrt(ff.pow(2).mean(dim=-1, keepdim=True) + e_f.to(ff.dtype))
    return (ff * rms).to(xv.dtype) * w_f.to(xv.dtype)


_COMPILED_JAGGED_CACHE: dict[str, tuple[Any, Any, Any]] = {}


class RMSNorm(nn.Module):
    """Zero-drift-growable RMSNorm with a scaled `eps_val` buffer."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.register_buffer("eps_val", torch.tensor(float(eps), dtype=torch.float32))
        self._eps_key: tuple[int, int] | None = None
        self._eps_float: float = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.onnx.is_in_onnx_export() or torch.compiler.is_compiling():
            x_f = x.float()
            rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps_val.to(x_f.dtype))
            return (x_f * rms).to(x.dtype) * self.weight.to(x.dtype)
        key = (id(self.eps_val), int(self.eps_val._version))
        if key != self._eps_key:
            self._eps_float = float(self.eps_val.item())
            self._eps_key = key
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self._eps_float).to(x.dtype)


class UnifiedTransformerBlock(nn.Module):
    """Pre-LN RMSNorm Transformer block compatible with zero-drift width/depth growth."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, use_sdpa: bool = False) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.use_sdpa = bool(use_sdpa)
        self.norm1 = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=0.0,
            bias=True,
            batch_first=True,
        )
        self.norm2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def _attn_sdpa(
        self,
        h: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, L, D = h.shape
        H = self.n_heads
        hd = D // H
        qkv = F.linear(h, self.attn.in_proj_weight, self.attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(B, L, H, hd).transpose(1, 2)
        k = k.reshape(B, L, H, hd).transpose(1, 2)
        v = v.reshape(B, L, H, hd).transpose(1, 2)
        if attn_mask is not None and not torch.onnx.is_in_onnx_export():
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
        else:
            attn_bias = torch.zeros((B, 1, 1, L), dtype=q.dtype, device=q.device)
            attn_bias = attn_bias.masked_fill(src_key_padding_mask.unsqueeze(1).unsqueeze(2), -1e9)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0, is_causal=False)
        y = y.transpose(1, 2).reshape(B, L, D)
        return F.linear(y, self.attn.out_proj.weight, self.attn.out_proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        if self.use_sdpa:
            attn_out = self._attn_sdpa(h, src_key_padding_mask, attn_mask=attn_mask)
        else:
            attn_out, _ = self.attn(
                h,
                h,
                h,
                key_padding_mask=src_key_padding_mask,
                need_weights=False,
            )
        x = x + attn_out
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x
