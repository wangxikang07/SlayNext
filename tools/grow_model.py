"""Zero-drift depth and width progression for Epoch 8 `UnifiedNet` checkpoints.

Operations:
  - `grow_depth(net, n_layers_new)`: appends new `UnifiedTransformerBlock` layers
    with zero-initialized residual projections (`attn.out_proj`, `fc2`), so the
    new layers act as exact identity mappings on arbitrary inputs (`0.0` drift).
  - `grow_width(net, d_new, n_heads_new=None, d_ff_new=None)`: expands `d_model`
    while scaling every `RMSNorm` (`weight[:d_old] *= sqrt(d_old/d_new)` and
    `eps_val *= d_old/d_new`), placing existing attention heads cleanly (scaling Q
    if `head_dim` increases), and packing concatenated multi-vector head inputs
    (`4*d` candidate / `2*d` value) into their aligned channel slices with zeros
    elsewhere, achieving `< 1e-5` bit-accurate invariance on trained checkpoints.

CLI strips stale optimizer states (`optimizer`, `adam`, `muon`) cleanly when saving.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import math
from pathlib import Path
import sys

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.models.factory import (
    UnifiedNet,
    UnifiedNetV2,
    build_unified_model,
    load_unified_checkpoint,
)
from slay_next.models.unified_net import (
    RMSNorm,
    load_unified_state_dict_compat,
)


def _assert_v1_growable(net: object) -> None:
    if isinstance(net, UnifiedNetV2) or str(getattr(net, "arch_version", getattr(getattr(net, "cfg", None), "arch_version", "v1"))).lower() == "v2":
        raise ValueError("grow_model only supports arch_version='v1' (UnifiedNet); arch_version='v2' is not supported")


def _copy_rmsnorm_width(src: RMSNorm, dst: RMSNorm, d_old: int, d_new: int) -> None:
    scale = math.sqrt(float(d_old) / float(d_new))
    with torch.no_grad():
        dst.weight.zero_()
        dst.weight[:d_old].copy_(src.weight.detach() * scale)
        dst.eps_val.copy_(src.eps_val.detach() * (float(d_old) / float(d_new)))


def _copy_linear_slice(src: nn.Linear, dst: nn.Linear) -> None:
    o_r, o_c = src.weight.shape
    with torch.no_grad():
        dst.weight.zero_()
        dst.weight[:o_r, :o_c].copy_(src.weight.detach())
        if src.bias is not None and dst.bias is not None:
            dst.bias.zero_()
            dst.bias[:o_r].copy_(src.bias.detach())


def _copy_concat_linear(src: nn.Linear, dst: nn.Linear, n_blocks: int, d_old: int, d_new: int) -> None:
    o_r = src.weight.shape[0]
    with torch.no_grad():
        dst.weight.zero_()
        for k in range(n_blocks):
            dst.weight[:o_r, k * d_new : k * d_new + d_old].copy_(
                src.weight.detach()[:, k * d_old : (k + 1) * d_old]
            )
        if src.bias is not None and dst.bias is not None:
            dst.bias.zero_()
            dst.bias[:o_r].copy_(src.bias.detach())


def _copy_emb_width(src: nn.Embedding, dst: nn.Embedding, d_old: int) -> None:
    with torch.no_grad():
        dst.weight.zero_()
        dst.weight[:, :d_old].copy_(src.weight.detach())


def _copy_hl_head(src: nn.Module, dst: nn.Module, d_old: int, d_new: int) -> None:
    src_linears = [m for m in src.modules() if isinstance(m, nn.Linear)]
    dst_linears = [m for m in dst.modules() if isinstance(m, nn.Linear)]
    assert len(src_linears) == len(dst_linears) and len(src_linears) >= 1
    with torch.no_grad():
        for idx, (sl, dl) in enumerate(zip(src_linears, dst_linears)):
            if idx == 0 and sl.in_features == 2 * d_old and dl.in_features == 2 * d_new:
                _copy_concat_linear(sl, dl, 2, d_old, d_new)
            else:
                _copy_linear_slice(sl, dl)
        # Copy matching non-Linear parameters and buffers (e.g. bin centers)
        src_sd = src.state_dict()
        dst_sd = dst.state_dict()
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape and not any(
                k.startswith(f"{name}.") for name, _ in dst.named_modules() if isinstance(_, nn.Linear)
            ):
                dst_sd[k].copy_(v)


def grow_depth(net: UnifiedNet, n_layers_new: int) -> UnifiedNet:
    """Return a deeper copy of `net` with zero-initialized new residual blocks (`0.0` drift)."""
    _assert_v1_growable(net)
    n_old = int(net.cfg.n_layers)
    if int(n_layers_new) < n_old:
        raise ValueError(f"n_layers_new ({n_layers_new}) must be >= current n_layers ({n_old})")
    if int(n_layers_new) == n_old:
        new_net = UnifiedNet(replace(net.cfg))
        new_net.load_state_dict(net.state_dict(), strict=True)
        return new_net.eval()

    new_cfg = replace(net.cfg, n_layers=int(n_layers_new))
    new_net = UnifiedNet(new_cfg)
    old_sd = net.state_dict()
    new_sd = new_net.state_dict()
    with torch.no_grad():
        for k, v in old_sd.items():
            if k in new_sd and new_sd[k].shape == v.shape:
                new_sd[k].copy_(v)
        for i in range(n_old, int(n_layers_new)):
            blk = new_net.blocks[i]
            blk.attn.out_proj.weight.zero_()
            if blk.attn.out_proj.bias is not None:
                blk.attn.out_proj.bias.zero_()
            blk.fc2.weight.zero_()
            if blk.fc2.bias is not None:
                blk.fc2.bias.zero_()
    return new_net


def grow_width(
    net: UnifiedNet,
    d_new: int,
    n_heads_new: int | None = None,
    d_ff_new: int | None = None,
) -> UnifiedNet:
    """Return a wider copy of `net` with exact `< 1e-5` zero-drift RMSNorm/QKV/MLP packing."""
    _assert_v1_growable(net)
    d_old = int(net.cfg.d_model)
    h_old = int(net.cfg.n_heads)
    ff_old = int(net.cfg.d_ff)
    d_new = int(d_new)
    if d_new < d_old:
        raise ValueError(f"d_new ({d_new}) must be >= d_old ({d_old})")

    hd_old = d_old // h_old
    if n_heads_new is None:
        if d_new % hd_old == 0 and (d_new // hd_old) >= h_old:
            n_heads_new = d_new // hd_old
        else:
            n_heads_new = h_old
    h_new = int(n_heads_new)
    if d_new % h_new != 0:
        raise ValueError(f"d_new ({d_new}) must be divisible by n_heads_new ({h_new})")
    hd_new = d_new // h_new
    if h_new < h_old or hd_new < hd_old:
        raise ValueError(
            f"Incompatible head resize ({h_old}x{hd_old} -> {h_new}x{hd_new}); both must be non-decreasing"
        )

    ff_new = int(d_ff_new) if d_ff_new is not None else max(ff_old, 4 * d_new)
    if ff_new < ff_old:
        raise ValueError(f"d_ff_new ({ff_new}) must be >= ff_old ({ff_old})")

    if d_new == d_old and h_new == h_old and ff_new == ff_old:
        out = UnifiedNet(replace(net.cfg))
        out.load_state_dict(net.state_dict(), strict=True)
        return out

    new_cfg = replace(net.cfg, d_model=d_new, n_heads=h_new, d_ff=ff_new)
    new_net = UnifiedNet(new_cfg)

    with torch.no_grad():
        # Content prior projection + core token embeddings
        _copy_linear_slice(net.content_proj, new_net.content_proj)
        for name in ("kind_emb", "id_emb", "aux_emb", "slot_emb", "dec_emb", "mode_emb", "act_emb", "cand_id_emb"):
            _copy_emb_width(getattr(net, name), getattr(new_net, name), d_old)
        if net.use_asc_film and new_net.use_asc_film and net.asc_film_mlp is not None and new_net.asc_film_mlp is not None:
            _copy_linear_slice(net.asc_film_mlp[0], new_net.asc_film_mlp[0])
            src_f = net.asc_film_mlp[2]
            dst_f = new_net.asc_film_mlp[2]
            dst_f.weight.zero_()
            dst_f.weight[:d_old, : src_f.in_features].copy_(src_f.weight.detach()[:d_old, :])
            dst_f.weight[d_new : d_new + d_old, : src_f.in_features].copy_(src_f.weight.detach()[d_old : 2 * d_old, :])
            if src_f.bias is not None and dst_f.bias is not None:
                dst_f.bias.zero_()
                dst_f.bias[:d_old].copy_(src_f.bias.detach()[:d_old])
                dst_f.bias[d_new : d_new + d_old].copy_(src_f.bias.detach()[d_old : 2 * d_old])

        # feat_proj & cand_feat_proj: Linear -> RMSNorm -> GELU -> Linear
        for p_name in ("feat_proj", "cand_feat_proj"):
            src_seq = getattr(net, p_name)
            dst_seq = getattr(new_net, p_name)
            _copy_linear_slice(src_seq[0], dst_seq[0])
            _copy_rmsnorm_width(src_seq[1], dst_seq[1], d_old, d_new)
            _copy_linear_slice(src_seq[3], dst_seq[3])

        _copy_rmsnorm_width(net.core_norm, new_net.core_norm, d_old, d_new)
        if net.use_pw_mv and new_net.use_pw_mv:
            assert (
                net.pw_feat_proj is not None and new_net.pw_feat_proj is not None
                and net.bind_pw_in is not None and new_net.bind_pw_in is not None
                and net.bind_pw_out is not None and new_net.bind_pw_out is not None
                and net.mv_type_emb is not None and new_net.mv_type_emb is not None
                and net.mv_feat_proj is not None and new_net.mv_feat_proj is not None
                and net.move_in is not None and new_net.move_in is not None
                and net.move_out is not None and new_net.move_out is not None
            )
            _copy_linear_slice(net.pw_feat_proj, new_net.pw_feat_proj)
            src_bpw = net.bind_pw_in[0]
            dst_bpw = new_net.bind_pw_in[0]
            cd = int(net.cfg.content_dim)
            dpw_old = int(net.pw_feat_proj.out_features)
            o_r = int(src_bpw.weight.shape[0])
            dst_bpw.weight.zero_()
            dst_bpw.weight[:o_r, :d_old].copy_(src_bpw.weight.detach()[:, :d_old])
            dst_bpw.weight[:o_r, d_new : d_new + cd].copy_(src_bpw.weight.detach()[:, d_old : d_old + cd])
            dst_bpw.weight[:o_r, d_new + cd : d_new + cd + dpw_old].copy_(
                src_bpw.weight.detach()[:, d_old + cd : d_old + cd + dpw_old]
            )
            if src_bpw.bias is not None and dst_bpw.bias is not None:
                dst_bpw.bias.zero_()
                dst_bpw.bias[:o_r].copy_(src_bpw.bias.detach())
            _copy_linear_slice(net.bind_pw_out, new_net.bind_pw_out)

            _copy_emb_width(net.mv_type_emb, new_net.mv_type_emb, int(net.mv_type_emb.embedding_dim))
            _copy_linear_slice(net.mv_feat_proj, new_net.mv_feat_proj)
            dmv_old = int(net.mv_feat_proj.out_features)
            dmv_new = int(new_net.mv_feat_proj.out_features)
            _copy_concat_linear(net.move_in[0], new_net.move_in[0], 2, dmv_old, dmv_new)
            _copy_linear_slice(net.move_out, new_net.move_out)

        # Pool projections
        _copy_linear_slice(net.pool_feat_proj, new_net.pool_feat_proj)
        _copy_linear_slice(net.bind_pool_in, new_net.bind_pool_in)
        _copy_linear_slice(net.bind_pool_out, new_net.bind_pool_out)
        new_net.pool_emb.zero_()
        new_net.pool_emb[:, :d_old].copy_(net.pool_emb.detach())
        new_net.pool_n.zero_()
        new_net.pool_n[:, :d_old].copy_(net.pool_n.detach())
        if net.pma_queries is not None and new_net.pma_queries is not None:
            d_scale = math.sqrt(float(d_new) / float(d_old))
            new_net.pma_queries.zero_()
            new_net.pma_queries[:, :, :d_old].copy_(net.pma_queries.detach() * d_scale)
            _copy_linear_slice(net.pma_k, new_net.pma_k)
            _copy_linear_slice(net.pma_v, new_net.pma_v)
            _copy_concat_linear(net.pma_out, new_net.pma_out, int(net.pma_queries.shape[1]), d_old, d_new)
        if net.use_proto_pool and new_net.use_proto_pool:
            assert (
                net.proto_k is not None and new_net.proto_k is not None
                and net.proto_q_deck is not None and new_net.proto_q_deck is not None
                and net.proto_q_relic is not None and new_net.proto_q_relic is not None
                and net.proto_deck_out is not None and new_net.proto_deck_out is not None
                and net.proto_relic_out is not None and new_net.proto_relic_out is not None
                and net.proto_syn_p is not None and new_net.proto_syn_p is not None
                and net.proto_syn_c is not None and new_net.proto_syn_c is not None
                and net.proto_syn_out is not None and new_net.proto_syn_out is not None
            )
            _copy_linear_slice(net.proto_k, new_net.proto_k)
            new_net.proto_q_deck.copy_(net.proto_q_deck.detach())
            new_net.proto_q_relic.copy_(net.proto_q_relic.detach())
            _copy_concat_linear(net.proto_deck_out[1], new_net.proto_deck_out[1], int(net.proto_q_deck.shape[0]), d_old, d_new)
            _copy_concat_linear(net.proto_relic_out[1], new_net.proto_relic_out[1], int(net.proto_q_relic.shape[0]), d_old, d_new)
            _copy_linear_slice(net.proto_syn_p, new_net.proto_syn_p)
            _copy_linear_slice(net.proto_syn_c, new_net.proto_syn_c)
            new_net.proto_syn_out.weight.copy_(net.proto_syn_out.weight.detach())
        _copy_rmsnorm_width(net.pool_norm, new_net.pool_norm, d_old, d_new)

        # Transformer blocks
        q_scale = math.sqrt(float(hd_new) / float(hd_old))
        for sb, db in zip(net.blocks, new_net.blocks):
            _copy_rmsnorm_width(sb.norm1, db.norm1, d_old, d_new)
            _copy_rmsnorm_width(sb.norm2, db.norm2, d_old, d_new)
            _copy_linear_slice(sb.fc1, db.fc1)
            _copy_linear_slice(sb.fc2, db.fc2)

            db.attn.in_proj_weight.zero_()
            db.attn.in_proj_bias.zero_()
            db.attn.out_proj.weight.zero_()
            db.attn.out_proj.bias.zero_()
            for h in range(h_old):
                old_s = slice(h * hd_old, (h + 1) * hd_old)
                new_s = slice(h * hd_new, h * hd_new + hd_old)
                # Q
                db.attn.in_proj_weight[new_s, :d_old].copy_(sb.attn.in_proj_weight.detach()[old_s, :] * q_scale)
                db.attn.in_proj_bias[new_s].copy_(sb.attn.in_proj_bias.detach()[old_s] * q_scale)
                # K
                old_k = slice(d_old + h * hd_old, d_old + (h + 1) * hd_old)
                new_k = slice(d_new + h * hd_new, d_new + h * hd_new + hd_old)
                db.attn.in_proj_weight[new_k, :d_old].copy_(sb.attn.in_proj_weight.detach()[old_k, :])
                db.attn.in_proj_bias[new_k].copy_(sb.attn.in_proj_bias.detach()[old_k])
                # V
                old_v = slice(2 * d_old + h * hd_old, 2 * d_old + (h + 1) * hd_old)
                new_v = slice(2 * d_new + h * hd_new, 2 * d_new + h * hd_new + hd_old)
                db.attn.in_proj_weight[new_v, :d_old].copy_(sb.attn.in_proj_weight.detach()[old_v, :])
                db.attn.in_proj_bias[new_v].copy_(sb.attn.in_proj_bias.detach()[old_v])
                # out_proj
                db.attn.out_proj.weight[:d_old, new_s].copy_(sb.attn.out_proj.weight.detach()[:, old_s])
            db.attn.out_proj.bias[:d_old].copy_(sb.attn.out_proj.bias.detach())

        _copy_rmsnorm_width(net.final_norm, new_net.final_norm, d_old, d_new)

        # Candidate scoring heads (4*d concatenated input)
        new_net.none_ref.zero_()
        new_net.none_ref[:d_old].copy_(net.none_ref.detach())
        if net.cand_cross_q is not None and new_net.cand_cross_q is not None:
            d_scale = math.sqrt(float(d_new) / float(d_old))
            _copy_linear_slice(net.cand_cross_q, new_net.cand_cross_q)
            new_net.cand_cross_q.weight[:d_old, :d_old].mul_(d_scale)
            _copy_linear_slice(net.cand_cross_k, new_net.cand_cross_k)
            _copy_linear_slice(net.cand_cross_v, new_net.cand_cross_v)
            _copy_linear_slice(net.cand_cross_out, new_net.cand_cross_out)
        for h_name in ("cand_mlp_combat", "cand_mlp_macro"):
            sh = getattr(net, h_name)
            dh = getattr(new_net, h_name)
            _copy_concat_linear(sh[0], dh[0], 4, d_old, d_new)
            _copy_linear_slice(sh[2], dh[2])

        if net.fh_pred is not None and new_net.fh_pred is not None:
            _copy_concat_linear(net.fh_pred[0], new_net.fh_pred[0], 4, d_old, d_new)
            _copy_linear_slice(net.fh_pred[2], new_net.fh_pred[2])
        if net.fh_res is not None and new_net.fh_res is not None:
            _copy_linear_slice(net.fh_res[0], new_net.fh_res[0])
            _copy_linear_slice(net.fh_res[2], new_net.fh_res[2])
        if (
            hasattr(net, "fh_running_std")
            and hasattr(new_net, "fh_running_std")
            and net.fh_running_std.shape == new_net.fh_running_std.shape
        ):
            new_net.fh_running_std.copy_(net.fh_running_std.detach())

        # Privileged critic & value heads
        _copy_linear_slice(net.priv_proj[0], new_net.priv_proj[0])
        _copy_linear_slice(net.priv_proj[2], new_net.priv_proj[2])
        for v_name in ("value_mlp_combat", "value_mlp_macro", "value_aux"):
            sv = getattr(net, v_name)
            dv = getattr(new_net, v_name)
            _copy_concat_linear(sv[0], dv[0], 2, d_old, d_new)
            _copy_linear_slice(sv[2], dv[2])

        _copy_hl_head(net.value_hl_combat, new_net.value_hl_combat, d_old, d_new)
        _copy_hl_head(net.value_hl_macro, new_net.value_hl_macro, d_old, d_new)
        new_net.hl_beta.copy_(net.hl_beta.detach())

        # Strictly public value heads & optional factored macro critic (`d` input, not `2*d`)
        for pv_name in ("pub_value_mlp_combat", "pub_value_mlp_macro"):
            sv = getattr(net, pv_name)
            dv = getattr(new_net, pv_name)
            _copy_linear_slice(sv[0], dv[0])
            _copy_linear_slice(sv[2], dv[2])

        _copy_hl_head(net.pub_value_hl_combat, new_net.pub_value_hl_combat, d_old, d_new)
        _copy_hl_head(net.pub_value_hl_macro, new_net.pub_value_hl_macro, d_old, d_new)
        new_net.pub_hl_beta.copy_(net.pub_hl_beta.detach())

        if net.factored_macro_head is not None and new_net.factored_macro_head is not None:
            _copy_linear_slice(net.factored_macro_head[0], new_net.factored_macro_head[0])
            _copy_linear_slice(net.factored_macro_head[2], new_net.factored_macro_head[2])
        if getattr(net, "pub_res_head", None) is not None and getattr(new_net, "pub_res_head", None) is not None:
            _copy_linear_slice(net.pub_res_head[0], new_net.pub_res_head[0])
            _copy_linear_slice(net.pub_res_head[2], new_net.pub_res_head[2])

    return new_net


def grow_model(
    net: UnifiedNet,
    d_new: int | None = None,
    n_layers_new: int | None = None,
    n_heads_new: int | None = None,
    d_ff_new: int | None = None,
) -> UnifiedNet:
    _assert_v1_growable(net)
    cur = net
    if d_new is not None or n_heads_new is not None or d_ff_new is not None:
        cur = grow_width(
            cur,
            d_new=int(d_new if d_new is not None else cur.cfg.d_model),
            n_heads_new=n_heads_new,
            d_ff_new=d_ff_new,
        )
    if n_layers_new is not None:
        cur = grow_depth(cur, n_layers_new=int(n_layers_new))
    return cur


def _verify_drift(old_net: UnifiedNet, new_net: UnifiedNet) -> tuple[float, float]:
    old_net.eval()
    new_net.eval()
    torch.manual_seed(17)
    B = 4
    batch = {
        "tok_ints": torch.cat(
            [
                torch.tensor([[[1, 1, 0, 0]] * B], dtype=torch.int64).transpose(0, 1),
                torch.randint(1, 5, (B, old_net.cfg.n_core - 1, 4), dtype=torch.int64),
            ],
            dim=1,
        ),
        "tok_feats": torch.randn(B, old_net.cfg.n_core, old_net.cfg.tok_feat_dim),
        "pool_ids": torch.randint(0, 80, (B, old_net.cfg.n_pools, old_net.cfg.pool_cap)),
        "pool_feats": torch.randn(B, old_net.cfg.n_pools, old_net.cfg.pool_cap, old_net.cfg.pool_feat_dim),
        "pool_counts": torch.randint(1, 15, (B, old_net.cfg.n_pools)).float(),
        "cand_refs": torch.randint(-1, 8, (B, old_net.cfg.n_cands, 4)),
        "cand_feats": torch.randn(B, old_net.cfg.n_cands, old_net.cfg.cand_feat_dim),
        "cand_mask": (torch.rand(B, old_net.cfg.n_cands) > 0.3).float(),
        "mode": torch.tensor([1, 0, 1, 1], dtype=torch.int64),
        "decision_type": torch.tensor([0, 0, 2, 5], dtype=torch.int64),
        "pw_ints": torch.zeros(B, old_net.cfg.pw_cap, 2, dtype=torch.int64),
        "pw_feats": torch.randn(B, old_net.cfg.pw_cap, old_net.cfg.pw_feat_dim),
        "mv_ints": torch.zeros(B, old_net.cfg.mv_cap, 2, dtype=torch.int64),
        "mv_feats": torch.randn(B, old_net.cfg.mv_cap, old_net.cfg.mv_feat_dim),
        "priv_feats": torch.randn(B, old_net.cfg.priv_dim),
    }
    batch["pw_ints"][:, 0] = torch.tensor([1, 768], dtype=torch.int64)
    batch["pw_ints"][:, 1] = torch.tensor([12, 770], dtype=torch.int64)
    batch["mv_ints"][:, 0] = torch.tensor([12, 1], dtype=torch.int64)
    batch["mv_ints"][:, 1] = torch.tensor([12, 5], dtype=torch.int64)
    batch["tok_ints"][:, -4:, 0] = 0
    batch["cand_refs"][:, :, 0] = torch.arange(old_net.cfg.n_cands).unsqueeze(0)
    batch["cand_refs"][:, :, 3] = batch["cand_refs"][:, :, 3].clamp(0, 80)
    batch["cand_mask"][:, 0] = 1.0
    with torch.inference_mode():
        o1 = old_net(batch, use_priv=True)
        o2 = new_net(batch, use_priv=True)
        p1 = old_net(batch, use_priv=False)
        p2 = new_net(batch, use_priv=False)
    dl = max(
        float((o1["logits"] - o2["logits"]).abs().max().item()),
        float((p1["logits"] - p2["logits"]).abs().max().item()),
    )
    dv = max(
        float((o1["value"] - o2["value"]).abs().max().item()),
        float((p1["value"] - p2["value"]).abs().max().item()),
    )
    return dl, dv


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-drift grow UnifiedNet checkpoint")
    ap.add_argument("--in", dest="in_path", required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--n-heads", type=int, default=None)
    ap.add_argument("--d-ff", type=int, default=None)
    args = ap.parse_args()

    net, blob = load_unified_checkpoint(args.in_path, device="cpu", prefer_ema=False)
    _assert_v1_growable(net)
    assert isinstance(net, UnifiedNet)
    grown = grow_model(net, d_new=args.d_model, n_layers_new=args.n_layers, n_heads_new=args.n_heads, d_ff_new=args.d_ff)
    dl, dv = _verify_drift(net, grown)

    out_blob = {
        k: v
        for k, v in blob.items()
        if k not in ("optimizer", "optimizer_state_dict", "adam_state_dict", "muon_state_dict")
    }
    out_blob["model_config"] = grown.cfg.to_dict()
    out_blob["model_state_dict"] = grown.state_dict()
    if "ema" in blob and isinstance(blob["ema"], dict):
        ema_net = build_unified_model(net.cfg)
        assert isinstance(ema_net, UnifiedNet)
        load_unified_state_dict_compat(ema_net, blob["ema"])
        out_blob["ema"] = grow_model(
            ema_net, d_new=args.d_model, n_layers_new=args.n_layers, n_heads_new=args.n_heads, d_ff_new=args.d_ff
        ).state_dict()

    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_blob, args.out_path)
    print(f"[GROW] {args.in_path} -> {args.out_path} | cfg={grown.cfg.to_dict()} | max|dlogits|={dl:.3e} max|dval|={dv:.3e}")


if __name__ == "__main__":
    main()
