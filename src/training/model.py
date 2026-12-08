"""Policy + value network for battle decision-making.

Architecture (fits 8GB GPU easily, <1M params):
  obs -> shared trunk (MLP) -> policy head (logits over actions)
                            -> value head (scalar win probability)

The action space is a flat Discrete over (card_index * max_enemies + target)
plus END_TURN. We mask invalid actions by adding -inf to their logits.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StsNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden, n_actions)
        self.value_head = nn.Linear(hidden, 1)
        # small init for stable value start
        nn.init.constant_(self.value_head.bias, 0.0)

    def forward(self, obs: torch.Tensor, action_mask: torch.Tensor | None = None):
        """Returns (policy_logits, value)."""
        h = self.trunk(obs)
        logits = self.policy_head(h)
        if action_mask is not None:
            # -inf masks out invalid actions
            logits = logits + (action_mask - 1) * 1e9
        value = self.value_head(h)
        return logits, value


def mask_from_valid(valid: list, n_actions: int) -> torch.Tensor:
    """Build a mask tensor (1 = valid) from a list of valid flat actions."""
    mask = torch.zeros(n_actions, dtype=torch.float32)
    for a in valid:
        mask[a] = 1.0
    return mask
