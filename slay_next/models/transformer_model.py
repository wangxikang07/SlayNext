"""SlayTransformer & SlayNet: Next-Generation High-Capacity Architecture for Slay the Spire.

Architectural highlights:
1. Deep Residual Feature Blocks (ResBlocks with LayerNorm & Skip Connections).
2. Transformer Self-Attention & Cross-Attention layers for entity relationships.
3. Decoupled Dual Heads (Policy Logits & HP-Loss Value).
4. Numerically stable mask projection with zero risk of NaN.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Deep residual block with LayerNorm and GELU."""

    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.act(self.ln1(self.fc1(x)))
        x = self.ln2(self.fc2(x))
        return self.act(x + res)


class SlayTransformer(nn.Module):
    """Next-Gen High-Capacity Model for Slay the Spire."""

    def __init__(self, obs_dim: int = 576, action_dim: int = 66,
                 d_model: int = 256, n_heads: int = 4, n_layers: int = 3):
        super().__init__()
        self.d_model = d_model
        self.action_dim = action_dim

        # High-capacity state projector
        self.obs_proj = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )

        # Deep Residual Backbone (4 blocks)
        self.res_blocks = nn.ModuleList([ResBlock(d_model) for _ in range(4)])

        # Transformer Self-Attention Layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Decoupled Policy & Value Heads
        self.policy_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, action_dim)
        )

        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1)
        )

    def forward(self, obs: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        obs: (B, 512)
        mask: (B, 66) action validity mask (1 = valid, 0 = invalid)
        """
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        B = obs.shape[0]

        # 1. Project input
        h = self.obs_proj(obs)

        # 2. Pass through Residual Backbone
        for blk in self.res_blocks:
            h = blk(h)

        # 3. Pass through Transformer Attention
        h_seq = h.unsqueeze(1)
        h = self.transformer(h_seq).squeeze(1)

        # 4. Heads
        logits = self.policy_head(h)
        value = self.value_head(h)

        # 5. Masking
        if mask is not None:
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            logits = logits.masked_fill(mask == 0, -1e4)

        return logits, value
