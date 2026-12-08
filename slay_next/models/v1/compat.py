"""Checkpoint compatibility & HL-Gauss bin remapping helpers for UnifiedNet v1 & v2."""
from __future__ import annotations

import torch
import torch.nn as nn


def remap_hl_proj_weights_for_shifted_bins(
    old_centers: torch.Tensor,
    new_centers: torch.Tensor,
    old_w: torch.Tensor,
    old_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Linearly resample a uniformly spaced HL-Gauss projection head onto shifted bin centers."""
    oc = old_centers.detach().float().cpu().view(-1)
    nc = new_centers.detach().float().cpu().view(-1)
    if oc.numel() < 2 or nc.numel() != oc.numel() or old_w.ndim != 2 or old_b.ndim != 1:
        return None
    if old_w.shape[0] != oc.numel() or old_b.shape[0] != oc.numel():
        return None
    span_old = float((oc[-1] - oc[0]).item())
    if (not bool(torch.isfinite(oc).all().item())) or (not bool(torch.isfinite(nc).all().item())) or span_old <= 1e-6:
        return None
    step = span_old / float(oc.numel() - 1)
    ow = old_w.detach().float().cpu()
    ob = old_b.detach().float().cpu()
    pos = (nc - oc[0]) / step
    in_lo = nc < oc[0]
    in_hi = nc > oc[-1]
    pos_clamped = pos.clamp(0.0, float(oc.numel() - 1) - 1e-6)
    i0 = pos_clamped.long()
    i1 = (i0 + 1).clamp(max=oc.numel() - 1)
    alpha = (pos_clamped - i0.float()).clamp(0.0, 1.0)
    nw = (1.0 - alpha.unsqueeze(-1)) * ow[i0] + alpha.unsqueeze(-1) * ow[i1]
    nb = (1.0 - alpha) * ob[i0] + alpha * ob[i1]
    if in_lo.any():
        dist_lo = ((oc[0] - nc[in_lo]) / step).clamp(min=0.0)
        nw[in_lo] = ow[0].unsqueeze(0)
        nb[in_lo] = ob[0] - 3.0 * dist_lo
    if in_hi.any():
        dist_hi = ((nc[in_hi] - oc[-1]) / step).clamp(min=0.0)
        nw[in_hi] = ow[-1].unsqueeze(0)
        nb[in_hi] = ob[-1] - 3.0 * dist_hi
    return nw.to(dtype=old_w.dtype), nb.to(dtype=old_b.dtype)


def load_unified_state_dict_compat(net: nn.Module, state_dict: dict[str, torch.Tensor]) -> list[str]:
    """Load `state_dict` into `net`, safely padding legacy `dec_emb` (8->12) and reinitializing resized heads."""
    cur_sd = net.state_dict()
    adapted: dict[str, torch.Tensor] = {}
    notes: list[str] = []
    shifted_hl_prefixes: set[str] = set()
    hl_resized_prefixes: set[str] = set()
    for k, target_t in cur_sd.items():
        if k.endswith(".bin_centers") and k in state_dict:
            src_c = state_dict[k]
            if src_c.shape != target_t.shape:
                pfx = k[: -len(".bin_centers")]
                hl_resized_prefixes.add(pfx)
                notes.append(f"reinit_hl_bins:{pfx}:{tuple(src_c.shape)}->{tuple(target_t.shape)}")
    fh_prefixes = ("fh_pred.", "fh_res.", "fh_running_std")
    fh_shape_mismatch = any(
        k.startswith(fh_prefixes) and k in state_dict and state_dict[k].shape != target_t.shape
        for k, target_t in cur_sd.items()
    )
    for k, target_t in cur_sd.items():
        if k not in state_dict:
            notes.append(f"init_missing:{k}")
            continue
        src_t = state_dict[k]
        if (
            hl_resized_prefixes
            and any(k.startswith(f"{pfx}.") for pfx in hl_resized_prefixes)
            and src_t.shape != target_t.shape
        ):
            notes.append(f"reinit_hl_resized_key:{k}:{tuple(src_t.shape)}->{tuple(target_t.shape)}")
            continue
        if fh_shape_mismatch and k.startswith(fh_prefixes):
            notes.append(f"reinit_fh:{k}:{tuple(src_t.shape)}->{tuple(target_t.shape)}")
            continue
        if k.endswith((".bin_edges", ".bin_centers")) and src_t.shape == target_t.shape:
            if not torch.allclose(src_t.detach().float().cpu(), target_t.detach().float().cpu()):
                notes.append(f"keep_calibrated_bins:{k}")
                if k.endswith(".bin_centers"):
                    shifted_hl_prefixes.add(k[: -len(".bin_centers")])
                continue
        if src_t.shape == target_t.shape:
            adapted[k] = src_t
        elif (
            (
                k in ("dec_emb.weight", "id_emb.weight", "aux_emb.weight", "cand_id_emb.weight")
                or k.endswith((".dec_emb.weight", ".id_emb.weight", ".aux_emb.weight", ".cand_id_emb.weight"))
            )
            and src_t.ndim == 2
            and src_t.shape[1] == target_t.shape[1]
            and src_t.shape[0] < target_t.shape[0]
        ):
            padded = target_t.clone().zero_() if (k == "dec_emb.weight" or k.endswith(".dec_emb.weight")) else target_t.clone()
            padded[: src_t.shape[0]].copy_(src_t)
            adapted[k] = padded
            note_name = k.rsplit(".", 2)[-2] if "." in k[:-len(".weight")] else k.split(".")[0]
            notes.append(f"pad_{note_name}:{src_t.shape[0]}->{target_t.shape[0]}")
        else:
            raise RuntimeError(f"Incompatible shape for '{k}': checkpoint {tuple(src_t.shape)} vs net {tuple(target_t.shape)}")
    for pfx in sorted(shifted_hl_prefixes):
        wk = f"{pfx}.proj.2.weight"
        bk = f"{pfx}.proj.2.bias"
        ck = f"{pfx}.bin_centers"
        if wk in adapted and bk in adapted and ck in state_dict and ck in cur_sd:
            remapped = remap_hl_proj_weights_for_shifted_bins(
                state_dict[ck],
                cur_sd[ck],
                adapted[wk],
                adapted[bk],
            )
            if remapped is not None:
                adapted[wk], adapted[bk] = remapped
                notes.append(f"remap_calibrated_bins:{pfx}")
    net.load_state_dict(adapted, strict=False)
    return notes
