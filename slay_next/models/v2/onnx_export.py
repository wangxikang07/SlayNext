"""Privileged-isolated 13-input ONNX export wrapper for `UnifiedNetV2`."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:
    from slay_next.models.v2.model import UnifiedNetV2


class UnifiedV2OnnxWrapper(nn.Module):
    """ONNX-exportable wrapper enforcing 13 strictly public inputs and `v_pub` ONLY (0 `priv` inputs)."""

    def __init__(self, net: UnifiedNetV2) -> None:
        super().__init__()
        self.net = net

    def forward(
        self,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        pool_counts: torch.Tensor,
        cand_refs: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_mask: torch.Tensor,
        mode_decision: torch.Tensor,
        pw_ints: torch.Tensor,
        pw_feats: torch.Tensor,
        mv_ints: torch.Tensor,
        mv_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = {
            "tok_ints": tok_ints.long(),
            "tok_feats": tok_feats.float(),
            "pool_ids": pool_ids.long(),
            "pool_feats": pool_feats.float(),
            "pool_counts": pool_counts.float(),
            "cand_refs": cand_refs.long(),
            "cand_feats": cand_feats.float(),
            "cand_mask": cand_mask.float(),
            "mode": mode_decision[:, 0].long(),
            "decision_type": mode_decision[:, 1].long(),
            "pw_ints": pw_ints.long(),
            "pw_feats": pw_feats.float(),
            "mv_ints": mv_ints.long(),
            "mv_feats": mv_feats.float(),
        }
        out = self.net.forward_dense(
            batch,
            hl_detach=True,
            use_priv=False,
            compute_aux=False,
            compute_logits=True,
            compute_values=True,
        )
        logits = out["logits"]
        v_pub = out["v_pub"]
        assert logits is not None and v_pub is not None
        if not self.net.use_pw_mv:
            zero_keep = (
                batch["pw_ints"][:, :0, :0].sum().float()
                + batch["pw_feats"][:, :0, :0].sum()
                + batch["mv_ints"][:, :0, :0].sum().float()
                + batch["mv_feats"][:, :0, :0].sum()
            )
            v_pub = v_pub + zero_keep
        return logits, v_pub.unsqueeze(-1)


__all__ = ["UnifiedV2OnnxWrapper"]
