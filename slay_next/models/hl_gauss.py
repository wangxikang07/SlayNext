"""HL-Gauss Categorical Distributional Value Head (Farebrother et al., ICML 2024: Stop Regressing).

Replaces high-variance scalar MSE/Huber value regression on multimodal Slay the Spire returns
(Act 1 death ~16, Act 2 death ~33, Act 3 clear ~51, Heart ~56; or combat win/loss spikes)
with smooth Gaussian-histogram cross-entropy while exposing an exact scalar expectation
`E[V] = sum_k softmax(logits)_k * center_k` compatible with ONNX export and existing Java contracts.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def hl_gauss_targets(
    targets: torch.Tensor,
    bin_edges: torch.Tensor,
    sigma: float,
    v_min: float | None = None,
    v_max: float | None = None,
) -> torch.Tensor:
    """Project continuous scalar targets `(...,)` onto `K` histogram bins via Gaussian CDF (`erf`)."""
    t = targets.float().unsqueeze(-1)
    edges = bin_edges.to(device=t.device, dtype=torch.float32)
    lo = float(v_min) if v_min is not None else float(edges[0].item())
    hi = float(v_max) if v_max is not None else float(edges[-1].item())
    t_clamped = torch.clamp(t, min=lo, max=hi)
    denom = float(sigma) * math.sqrt(2.0)
    cdf = 0.5 * (1.0 + torch.erf((edges - t_clamped) / max(1e-6, denom)))
    probs = cdf[..., 1:] - cdf[..., :-1]
    probs = torch.clamp(probs, min=0.0)
    probs = probs / torch.clamp(probs.sum(dim=-1, keepdim=True), min=1e-8)
    return probs


class HLGaussValueHead(nn.Module):
    """Categorical value head returning logits over `num_bins` and scalar expectation `E[V]`."""

    def __init__(
        self,
        in_dim: int,
        num_bins: int = 51,
        v_min: float = -2.0,
        v_max: float = 14.0,
        sigma_ratio: float = 0.75,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_bins = max(5, int(num_bins))
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.bin_width = (self.v_max - self.v_min) / float(self.num_bins)
        self.sigma = float(sigma_ratio) * self.bin_width

        edges = torch.linspace(self.v_min, self.v_max, self.num_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("bin_edges", edges)
        self.register_buffer("bin_centers", centers)

        self.proj = nn.Sequential(
            nn.Linear(self.in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.num_bins),
        )
        # Zero-init final projection so uniform initial logits give neutral prior;
        # callers pair this with a zero-init mix gate for exact t=0 legacy parity.
        nn.init.normal_(self.proj[0].weight, std=0.02)
        nn.init.zeros_(self.proj[0].bias)
        nn.init.zeros_(self.proj[2].weight)
        nn.init.zeros_(self.proj[2].bias)

    def forward_logits(self, feat: torch.Tensor) -> torch.Tensor:
        return self.proj(feat)

    def expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        centers = self.bin_centers.to(device=logits.device, dtype=torch.float32)
        return (probs * centers).sum(dim=-1).to(dtype=logits.dtype)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward_logits(feat)
        val = self.expected_value(logits)
        return val, logits

    def loss(self, logits: torch.Tensor, targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        tgt_probs = hl_gauss_targets(targets, self.bin_edges, self.sigma, v_min=self.v_min, v_max=self.v_max)
        log_p = F.log_softmax(logits.float(), dim=-1)
        ce = -(tgt_probs * log_p).sum(dim=-1)
        if reduction == "sum":
            return ce.sum()
        if reduction == "none":
            return ce
        return ce.mean()
