"""Wave C v2 Candidate Cross-Attention Head and Factored/HL-Gauss Value Critics."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from slay_next.models.hl_gauss import HLGaussValueHead
import slay_next.models.v2.blocks as v2_blocks
from slay_next.models.v2.blocks import (
    CrossAttnLayerV2,
    RMSNorm,
    SwiGLU,
    _jagged_cross_kv_fn,
    _jagged_cross_post_fn,
    _jagged_cross_q_fn,
    _probe_flash_attn_jagged,
    _work_dtype,
)
from slay_next.models.v2.config import UnifiedV2Config
from slay_next.models.v2.jagged import (
    CandJaggedMeta,
    build_cand_jagged_meta,
    compute_v2_counts_torch,
    pack_masked_to_bucket,
    pack_masked_to_flat,
    unpack_bucket_to_dense,
    unpack_flat_to_dense,
)


class CandCrossAttnHeadV2(nn.Module):
    """Valid-candidate-packed candidate scorer with `CandCrossAttn`, SwiGLU, and `12*tanh(x/12)` cap."""

    def __init__(self, cfg: UnifiedV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)
        d_cand = int(cfg.eff_d_cand)
        n_heads_cand = int(cfg.eff_n_heads_cand)
        d_ff_cand = int(cfg.eff_d_ff_cand)
        vs = int(cfg.vocab_size)

        self.act_emb = nn.Embedding(int(cfg.n_cands), d_cand)
        self.cand_id_emb = nn.Embedding(vs, d_cand, padding_idx=0)
        self.cand_content_proj: nn.Linear | None = (
            nn.Linear(d, d_cand, bias=False) if d_cand != d else None
        )
        self.cand_feat_proj = nn.Sequential(
            nn.Linear(int(cfg.cand_feat_dim), d_cand),
            RMSNorm(d_cand),
            nn.GELU(),
            nn.Linear(d_cand, d_cand),
        )
        self.none_ref = nn.Parameter(torch.zeros(d))
        self.cand_in_proj = nn.Linear(3 * d + d_cand, d_cand, bias=False)
        self.cand_in_norm = RMSNorm(d_cand)
        self.cand_cross_attn = CrossAttnLayerV2(
            d_cand, n_heads_cand, use_sdpa=bool(cfg.use_sdpa), kv_dim=d
        )
        self.cand_ffn_norm = RMSNorm(d_cand)
        self.cand_ffn = SwiGLU(d_cand, d_ff_cand)
        self.cand_head_combat = nn.Linear(d_cand, 1)
        self.cand_head_macro = nn.Linear(d_cand, 1)

    def set_sdpa_enabled(self, flag: bool) -> None:
        self.cand_cross_attn.use_sdpa = bool(flag)

    def _embed_cand_actions(
        self,
        c_act_id: torch.Tensor,
        c_ent_id: torch.Tensor,
        cand_feats: torch.Tensor,
        content: torch.Tensor,
        dt: torch.dtype,
    ) -> torch.Tensor:
        cand_content = F.embedding(c_ent_id, content)
        if self.cand_content_proj is not None:
            cand_content = F.linear(
                cand_content.to(dt), self.cand_content_proj.weight.to(dt)
            ).to(dt)
        return (
            self.act_emb(c_act_id).to(dt)
            + self.cand_id_emb(c_ent_id).to(dt)
            + cand_content
            + self.cand_feat_proj(cand_feats.to(dt)).to(dt)
        )

    def _score_subset(
        self,
        h_core: torch.Tensor,
        core_valid: torch.Tensor,
        ent_mem: torch.Tensor,
        ent_valid: torch.Tensor,
        g: torch.Tensor,
        cand_refs_sub: torch.Tensor,
        cand_feats_sub: torch.Tensor,
        cand_valid_sub: torch.Tensor,
        decision_type: torch.Tensor,
        content: torch.Tensor,
        *,
        fh_pred_mod: nn.Module | None = None,
        fh_res_mod: nn.Module | None = None,
        fh_detach: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B = h_core.shape[0]
        C_sub = cand_refs_sub.shape[1]
        d = int(self.cfg.d_model)
        n_core = int(self.cfg.n_core)
        dt = _work_dtype(h_core)

        zero_ref = self.none_ref.to(dt).view(1, 1, d).expand(B, C_sub, d)
        ref_a = cand_refs_sub[:, :, 1].long()
        ref_b = cand_refs_sub[:, :, 2].long()
        ra_cl = ref_a.clamp(0, n_core - 1)
        rb_cl = ref_b.clamp(0, n_core - 1)
        ra_ok = (ref_a >= 0) & torch.gather(core_valid, 1, ra_cl)
        rb_ok = (ref_b >= 0) & torch.gather(core_valid, 1, rb_cl)

        ha = torch.where(
            ra_ok.unsqueeze(-1),
            torch.gather(h_core, 1, ra_cl.unsqueeze(-1).expand(B, C_sub, d)).to(dt),
            zero_ref,
        )
        hb = torch.where(
            rb_ok.unsqueeze(-1),
            torch.gather(h_core, 1, rb_cl.unsqueeze(-1).expand(B, C_sub, d)).to(dt),
            zero_ref,
        )

        c_act_id = cand_refs_sub[:, :, 0].long().clamp(0, int(self.cfg.n_cands) - 1)
        c_ent_id = cand_refs_sub[:, :, 3].long().clamp(0, int(self.cfg.vocab_size) - 1)
        act_e = self._embed_cand_actions(c_act_id, c_ent_id, cand_feats_sub, content, dt)
        g_exp = g.to(dt).unsqueeze(1).expand(B, C_sub, d)
        zc = torch.cat([ha, hb, act_e, g_exp], dim=-1)

        c_tok = self.cand_in_norm(self.cand_in_proj(zc)).to(dt)
        mem = torch.cat([h_core.to(dt), ent_mem.to(dt)], dim=1)
        mem_valid = torch.cat([core_valid, ent_valid], dim=1)
        c_tok = self.cand_cross_attn(c_tok, mem, mem_valid)
        c_tok = c_tok + self.cand_ffn(self.cand_ffn_norm(c_tok))

        raw_cb = self.cand_head_combat(c_tok).squeeze(-1)
        raw_mc = self.cand_head_macro(c_tok).squeeze(-1)
        is_macro = ((decision_type != 0) & (decision_type != 8)).unsqueeze(1)
        raw = torch.where(is_macro, raw_mc, raw_cb)

        fh_sub: torch.Tensor | None = None
        if fh_pred_mod is not None and fh_res_mod is not None:
            fh_sub = fh_pred_mod(zc.detach() if fh_detach else zc)
            res_sub = fh_res_mod(fh_sub.detach()).squeeze(-1).to(raw.dtype)
            raw = raw + torch.where(is_macro, torch.zeros_like(res_sub), res_sub)

        cap = float(self.cfg.cand_logit_cap)
        capped = (cap * torch.tanh(raw.float() / cap)).to(raw.dtype)
        logits_sub = capped.masked_fill(~cand_valid_sub, -1e9)
        return logits_sub, fh_sub

    def forward_dense(
        self,
        h_core: torch.Tensor,
        core_valid: torch.Tensor,
        ent_mem: torch.Tensor,
        ent_valid: torch.Tensor,
        g: torch.Tensor,
        cand_refs: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_mask: torch.Tensor,
        decision_type: torch.Tensor,
        content: torch.Tensor,
        *,
        fh_pred_mod: nn.Module | None = None,
        fh_res_mod: nn.Module | None = None,
        fh_detach: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        cand_valid = cand_mask >= 0.5
        return self._score_subset(
            h_core,
            core_valid,
            ent_mem,
            ent_valid,
            g,
            cand_refs,
            cand_feats,
            cand_valid,
            decision_type,
            content,
            fh_pred_mod=fh_pred_mod,
            fh_res_mod=fh_res_mod,
            fh_detach=fh_detach,
        )

    def _pack_score_unpack_bucket(
        self,
        h_core: torch.Tensor,
        core_valid: torch.Tensor,
        ent_mem: torch.Tensor,
        ent_valid: torch.Tensor,
        g: torch.Tensor,
        cand_refs: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_valid: torch.Tensor,
        decision_type: torch.Tensor,
        content: torch.Tensor,
        c_bucket: int,
        *,
        fh_pred_mod: nn.Module | None = None,
        fh_res_mod: nn.Module | None = None,
        fh_detach: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        dt = _work_dtype(h_core)
        p_valid, p_refs, p_feats = pack_masked_to_bucket(
            cand_valid, c_bucket, cand_refs, cand_feats.to(dt)
        )
        logits_p, fh_p = self._score_subset(
            h_core,
            core_valid,
            ent_mem,
            ent_valid,
            g,
            p_refs,
            p_feats,
            p_valid,
            decision_type,
            content,
            fh_pred_mod=fh_pred_mod,
            fh_res_mod=fh_res_mod,
            fh_detach=fh_detach,
        )
        if fh_p is not None:
            logits, fh_out = unpack_bucket_to_dense(
                cand_valid, logits_p, fh_p, fill_values=(-1e9, 0.0)
            )
            return logits, fh_out
        (logits,) = unpack_bucket_to_dense(cand_valid, logits_p, fill_values=(-1e9,))
        return logits, None

    def jagged_cand_pre_forward(
        self,
        h_core: torch.Tensor,
        core_valid: torch.Tensor,
        g: torch.Tensor,
        cand_refs: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_valid: torch.Tensor,
        cand_row_base: torch.Tensor,
        cand_b_idx: torch.Tensor,
        content: torch.Tensor,
        cand_sentinel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dt = _work_dtype(h_core)
        d = int(self.cfg.d_model)
        n_core = int(self.cfg.n_core)
        n_cands = int(self.cfg.n_cands)
        vs = int(self.cfg.vocab_size)
        n_cand_tot = cand_sentinel.shape[0]

        cand_refs_flat, cand_feats_flat = pack_masked_to_flat(
            cand_valid, cand_row_base, n_cand_tot, cand_refs, cand_feats.to(dt)
        )
        zero_ref = self.none_ref.to(dt).view(1, d).expand(n_cand_tot, d)
        ref_a = cand_refs_flat[:, 1].long()
        ref_b = cand_refs_flat[:, 2].long()
        ra_cl = ref_a.clamp(0, n_core - 1)
        rb_cl = ref_b.clamp(0, n_core - 1)
        ra_ok = (ref_a >= 0) & core_valid[cand_b_idx, ra_cl]
        rb_ok = (ref_b >= 0) & core_valid[cand_b_idx, rb_cl]

        ha = torch.where(ra_ok.unsqueeze(-1), h_core[cand_b_idx, ra_cl].to(dt), zero_ref)
        hb = torch.where(rb_ok.unsqueeze(-1), h_core[cand_b_idx, rb_cl].to(dt), zero_ref)
        c_act_id = cand_refs_flat[:, 0].long().clamp(0, n_cands - 1)
        c_ent_id = cand_refs_flat[:, 3].long().clamp(0, vs - 1)
        act_e = self._embed_cand_actions(c_act_id, c_ent_id, cand_feats_flat, content, dt)
        g_exp = g[cand_b_idx].to(dt)
        zc_flat = torch.cat([ha, hb, act_e, g_exp], dim=-1)
        c_tok_flat = self.cand_in_norm(self.cand_in_proj(zc_flat)).to(dt)
        return zc_flat, c_tok_flat

    def _build_cand_mem_flat(
        self,
        h_core: torch.Tensor,
        core_valid: torch.Tensor,
        ent_mem_flat: torch.Tensor,
        meta: CandJaggedMeta,
    ) -> torch.Tensor:
        d = int(self.cfg.d_model)
        dt = _work_dtype(h_core)
        b = int(h_core.shape[0])
        buf = h_core.new_zeros((meta.n_mem_act + 1, d), dtype=dt)
        if meta.n_cc_core > 0:
            h_core_sub = h_core if meta.n_cc_act == b else h_core[meta.cc_act_rows]
            core_valid_sub = core_valid if meta.n_cc_act == b else core_valid[meta.cc_act_rows]
            pos = core_valid_sub.long().cumsum(dim=1) - 1
            core_dst = torch.where(
                core_valid_sub, meta.cc_mem_base.unsqueeze(1) + pos, meta.n_mem_act
            ).reshape(-1)
            buf = buf.scatter(
                0,
                core_dst.unsqueeze(-1).expand(-1, d),
                h_core_sub.to(dt).reshape(-1, d),
            )
        if meta.n_cc_ent > 0 and meta.ent_dst_idx is not None:
            ent_src = ent_mem_flat if meta.ent_src_all else ent_mem_flat[meta.ent_src_idx]
            buf = buf.index_copy(0, meta.ent_dst_idx, ent_src.to(dt))
        return buf[: meta.n_mem_act]

    def jagged_cand_post_forward(
        self,
        zc_flat: torch.Tensor,
        c_tok_flat: torch.Tensor,
        decision_type: torch.Tensor,
        cand_b_idx: torch.Tensor,
        cand_valid: torch.Tensor,
        cand_row_base: torch.Tensor,
        *,
        fh_pred_mod: nn.Module | None = None,
        fh_res_mod: nn.Module | None = None,
        fh_detach: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        c_tok_flat = c_tok_flat + self.cand_ffn(self.cand_ffn_norm(c_tok_flat))
        raw_cb = self.cand_head_combat(c_tok_flat).squeeze(-1)
        raw_mc = self.cand_head_macro(c_tok_flat).squeeze(-1)
        dt_flat = decision_type[cand_b_idx]
        is_macro_flat = (dt_flat != 0) & (dt_flat != 8)
        raw = torch.where(is_macro_flat, raw_mc, raw_cb)

        fh_flat: torch.Tensor | None = None
        if fh_pred_mod is not None and fh_res_mod is not None:
            fh_flat = fh_pred_mod(zc_flat.detach() if fh_detach else zc_flat)
            res_flat = fh_res_mod(fh_flat.detach()).squeeze(-1).to(raw.dtype)
            raw = raw + torch.where(is_macro_flat, torch.zeros_like(res_flat), res_flat)

        cap = float(self.cfg.cand_logit_cap)
        capped_flat = (cap * torch.tanh(raw.float() / cap)).to(raw.dtype)
        logits = unpack_flat_to_dense(capped_flat, cand_valid, cand_row_base, fill_value=-1e9)
        fh_out = (
            unpack_flat_to_dense(fh_flat, cand_valid, cand_row_base, fill_value=0.0)
            if fh_flat is not None
            else None
        )
        return logits, fh_out

    def jagged_cand_pre_and_qkv_forward(
        self,
        h_core: torch.Tensor,
        core_valid: torch.Tensor,
        ent_mem_flat: torch.Tensor,
        g: torch.Tensor,
        cand_refs: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_valid: torch.Tensor,
        cand_row_base: torch.Tensor,
        cand_b_idx: torch.Tensor,
        cc_mem_base: torch.Tensor,
        ent_dst_idx: torch.Tensor,
        content: torch.Tensor,
        cand_sentinel: torch.Tensor,
        mem_sentinel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zc_flat, c_tok_flat = self.jagged_cand_pre_forward(
            h_core,
            core_valid,
            g,
            cand_refs,
            cand_feats,
            cand_valid,
            cand_row_base,
            cand_b_idx,
            content,
            cand_sentinel,
        )
        d = int(self.cfg.d_model)
        dt = _work_dtype(h_core)
        n_mem_act = mem_sentinel.shape[0]
        buf = h_core.new_zeros((n_mem_act + 1, d), dtype=dt)
        pos = core_valid.long().cumsum(dim=1) - 1
        core_dst = torch.where(core_valid, cc_mem_base.unsqueeze(1) + pos, n_mem_act).reshape(-1)
        buf = buf.scatter(0, core_dst.unsqueeze(-1).expand(-1, d), h_core.to(dt).reshape(-1, d))
        buf = buf.index_copy(0, ent_dst_idx, ent_mem_flat.to(dt))
        mem_flat_act = buf[:n_mem_act]
        cca = self.cand_cross_attn
        q_cand = _jagged_cross_q_fn(
            c_tok_flat,
            cca.norm_q.weight,
            cca.attn.q_proj.weight,
            cca.attn.q_norm.weight,
            cca.attn.n_heads,
            cca.attn.head_dim,
            cca.norm_q.eps,
            cca.attn.q_norm.eps,
        )
        k_cand, v_cand = _jagged_cross_kv_fn(
            mem_flat_act,
            cca.norm_kv.weight,
            cca.attn.k_proj.weight,
            cca.attn.v_proj.weight,
            cca.attn.k_norm.weight,
            cca.attn.n_heads,
            cca.attn.head_dim,
            cca.norm_kv.eps,
            cca.attn.k_norm.eps,
        )
        return zc_flat, c_tok_flat, q_cand, k_cand, v_cand

    def jagged_cand_cross_post_and_post_forward(
        self,
        zc_flat: torch.Tensor,
        c_tok_flat: torch.Tensor,
        y_cand: torch.Tensor,
        decision_type: torch.Tensor,
        cand_b_idx: torch.Tensor,
        cand_valid: torch.Tensor,
        cand_row_base: torch.Tensor,
        *,
        fh_pred_mod: nn.Module | None = None,
        fh_res_mod: nn.Module | None = None,
        fh_detach: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        c_tok_out = _jagged_cross_post_fn(c_tok_flat, y_cand, self.cand_cross_attn.attn.o_proj.weight)
        return self.jagged_cand_post_forward(
            zc_flat,
            c_tok_out,
            decision_type,
            cand_b_idx,
            cand_valid,
            cand_row_base,
            fh_pred_mod=fh_pred_mod,
            fh_res_mod=fh_res_mod,
            fh_detach=fh_detach,
        )

    def _forward_jagged_fa2(
        self,
        h_core: torch.Tensor,
        core_valid: torch.Tensor,
        g: torch.Tensor,
        cand_refs: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_valid: torch.Tensor,
        decision_type: torch.Tensor,
        content: torch.Tensor,
        v2_counts: torch.Tensor,
        jagged_ctx: dict[str, Any],
        *,
        fh_pred_mod: nn.Module | None = None,
        fh_res_mod: nn.Module | None = None,
        fh_detach: bool = True,
        compiled_fns: dict[str, Any] | None = None,
        use_compiled_fh: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b = int(cand_refs.shape[0])
        n_cands = int(self.cfg.n_cands)
        dev = cand_refs.device
        dt = _work_dtype(h_core)
        cfns = compiled_fns or {}

        meta = build_cand_jagged_meta(v2_counts.numpy(), dev, n_pools=int(self.cfg.n_pools))
        if meta.n_cand_tot <= 0:
            logits = torch.full((b, n_cands), -1e9, dtype=dt, device=dev)
            fh_out = (
                torch.zeros((b, n_cands, int(self.cfg.fh_dims)), dtype=dt, device=dev)
                if (fh_pred_mod is not None and fh_res_mod is not None)
                else None
            )
            return logits, fh_out

        cand_sentinel = h_core.new_empty((meta.n_cand_tot,), dtype=torch.bool)
        cand_pre_qkv_fn = cfns.get("jagged_cand_pre_and_qkv")
        cand_cross_post_fn = cfns.get("jagged_cand_cross_post_and_post") if use_compiled_fh else None
        fast_all_act = bool(
            meta.n_cc_act == b
            and meta.q_is_all_cand
            and meta.n_cc_core > 0
            and meta.n_cc_ent > 0
            and meta.ent_src_all
            and meta.ent_dst_idx is not None
            and cand_pre_qkv_fn is not None
        )
        if fast_all_act:
            assert meta.ent_dst_idx is not None
            mem_sentinel = h_core.new_empty((meta.n_mem_act,), dtype=torch.bool)
            zc_flat, c_tok_flat, q_cand, k_cand, v_cand = cand_pre_qkv_fn(
                h_core,
                core_valid,
                jagged_ctx["ent_mem_flat"],
                g,
                cand_refs,
                cand_feats,
                cand_valid,
                meta.cand_row_base,
                meta.cand_b_idx,
                meta.cc_mem_base,
                meta.ent_dst_idx,
                content,
                cand_sentinel,
                mem_sentinel,
            )
            y_cand = v2_blocks._jagged_fa2_attention(
                q_cand,
                k_cand,
                v_cand,
                meta.cc_q_off,
                meta.cc_k_off,
                meta.min_cc_q,
                meta.max_cc_q,
                meta.min_cc_k,
                meta.max_cc_k,
            )
            if cand_cross_post_fn is not None:
                return cand_cross_post_fn(
                    zc_flat,
                    c_tok_flat,
                    y_cand,
                    decision_type,
                    meta.cand_b_idx,
                    cand_valid,
                    meta.cand_row_base,
                )
            c_tok_flat = _jagged_cross_post_fn(c_tok_flat, y_cand, self.cand_cross_attn.attn.o_proj.weight)
            return self.jagged_cand_post_forward(
                zc_flat,
                c_tok_flat,
                decision_type,
                meta.cand_b_idx,
                cand_valid,
                meta.cand_row_base,
                fh_pred_mod=fh_pred_mod,
                fh_res_mod=fh_res_mod,
                fh_detach=fh_detach,
            )

        cand_pre_fn = cfns.get("jagged_cand_pre") or self.jagged_cand_pre_forward
        zc_flat, c_tok_flat = cand_pre_fn(
            h_core,
            core_valid,
            g,
            cand_refs,
            cand_feats,
            cand_valid,
            meta.cand_row_base,
            meta.cand_b_idx,
            content,
            cand_sentinel,
        )

        if meta.n_cc_act > 0:
            ent_mem_flat = jagged_ctx["ent_mem_flat"]
            mem_flat_act = self._build_cand_mem_flat(h_core, core_valid, ent_mem_flat, meta)
            if meta.q_is_all_cand:
                q_cand_act = c_tok_flat
            else:
                assert meta.cc_q_gather_idx is not None
                q_cand_act = c_tok_flat[meta.cc_q_gather_idx]
            q_cand_out = self.cand_cross_attn.forward_jagged(
                q_cand_act,
                mem_flat_act,
                meta.cc_q_off,
                meta.cc_k_off,
                meta.min_cc_q,
                meta.max_cc_q,
                meta.min_cc_k,
                meta.max_cc_k,
                q_fn=cfns.get("jagged_cand_cross_q") or cfns.get("jagged_cross_q"),
                kv_fn=cfns.get("jagged_cand_cross_kv") or cfns.get("jagged_cross_kv"),
                post_fn=cfns.get("jagged_cand_cross_post") or cfns.get("jagged_cross_post"),
            )
            if meta.q_is_all_cand:
                c_tok_flat = q_cand_out
            else:
                assert meta.cc_q_gather_idx is not None
                c_tok_flat = c_tok_flat.index_copy(0, meta.cc_q_gather_idx, q_cand_out)

        comp_post = cfns.get("jagged_cand_post") if use_compiled_fh else None
        if comp_post is not None:
            return comp_post(
                zc_flat,
                c_tok_flat,
                decision_type,
                meta.cand_b_idx,
                cand_valid,
                meta.cand_row_base,
            )
        return self.jagged_cand_post_forward(
            zc_flat,
            c_tok_flat,
            decision_type,
            meta.cand_b_idx,
            cand_valid,
            meta.cand_row_base,
            fh_pred_mod=fh_pred_mod,
            fh_res_mod=fh_res_mod,
            fh_detach=fh_detach,
        )

    def forward_packed(
        self,
        h_core: torch.Tensor,
        core_valid: torch.Tensor,
        ent_mem: torch.Tensor,
        ent_valid: torch.Tensor,
        g: torch.Tensor,
        cand_refs: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_mask: torch.Tensor,
        decision_type: torch.Tensor,
        content: torch.Tensor,
        *,
        fh_pred_mod: nn.Module | None = None,
        fh_res_mod: nn.Module | None = None,
        fh_detach: bool = True,
        v2_counts: torch.Tensor | None = None,
        jagged_ctx: dict[str, Any] | None = None,
        compiled_fns: dict[str, Any] | None = None,
        compiled_fh_mods: tuple[nn.Module | None, nn.Module | None, bool] = (None, None, True),
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        cand_valid = cand_mask >= 0.5
        if torch.onnx.is_in_onnx_export():
            return self._score_subset(
                h_core,
                core_valid,
                ent_mem,
                ent_valid,
                g,
                cand_refs,
                cand_feats,
                cand_valid,
                decision_type,
                content,
                fh_pred_mod=fh_pred_mod,
                fh_res_mod=fh_res_mod,
                fh_detach=fh_detach,
            )

        B = int(cand_refs.shape[0])
        n_cands = int(self.cfg.n_cands)
        dev = cand_refs.device
        dt = _work_dtype(h_core)

        if B == 0:
            logits = torch.empty((0, n_cands), dtype=dt, device=dev)
            fh_out = (
                torch.empty((0, n_cands, int(self.cfg.fh_dims)), dtype=dt, device=dev)
                if (fh_pred_mod is not None and fh_res_mod is not None)
                else None
            )
            return logits, fh_out

        if v2_counts is None and jagged_ctx is not None:
            v2_counts = jagged_ctx.get("v2_counts")
        if v2_counts is None:
            if jagged_ctx is not None:
                raise ValueError(
                    "CandCrossAttnHeadV2.forward_packed with jagged_ctx requires v2_counts or jagged_ctx['v2_counts']"
                )
            v2_counts = compute_v2_counts_torch(
                {
                    "tok_ints": cand_refs.new_zeros((B, int(self.cfg.n_core), 4)),
                    "pool_ids": cand_refs.new_zeros((B, int(self.cfg.n_pools), int(self.cfg.pool_cap))),
                    "cand_mask": cand_mask,
                },
                n_core=int(self.cfg.n_core),
                n_pools=int(self.cfg.n_pools),
            )

        use_compiled_fh = (
            fh_pred_mod is compiled_fh_mods[0]
            and fh_res_mod is compiled_fh_mods[1]
            and bool(fh_detach) == bool(compiled_fh_mods[2])
        )

        cand_hd = int(self.cand_cross_attn.attn.head_dim)
        if (
            jagged_ctx is not None
            and h_core.is_cuda
            and B >= 64
            and dt in (torch.bfloat16, torch.float16)
            and bool(self.cfg.use_sdpa)
            and bool(self.cand_cross_attn.use_sdpa)
            and cand_hd % 8 == 0
            and cand_hd <= 256
            and _probe_flash_attn_jagged()
        ):
            return self._forward_jagged_fa2(
                h_core,
                core_valid,
                g,
                cand_refs,
                cand_feats,
                cand_valid,
                decision_type,
                content,
                v2_counts,
                jagged_ctx,
                fh_pred_mod=fh_pred_mod,
                fh_res_mod=fh_res_mod,
                fh_detach=fh_detach,
                compiled_fns=compiled_fns,
                use_compiled_fh=use_compiled_fh,
            )

        c_max = int(v2_counts[:, 1].max())
        if c_max == 0:
            logits = torch.full((B, n_cands), -1e9, dtype=dt, device=dev)
            fh_out = (
                torch.zeros((B, n_cands, int(self.cfg.fh_dims)), dtype=dt, device=dev)
                if (fh_pred_mod is not None and fh_res_mod is not None)
                else None
            )
            return logits, fh_out

        c_bucket = next((bkt for bkt in self.cfg.c_buckets if c_max <= bkt), n_cands)
        if c_bucket >= n_cands:
            return self._score_subset(
                h_core,
                core_valid,
                ent_mem,
                ent_valid,
                g,
                cand_refs,
                cand_feats,
                cand_valid,
                decision_type,
                content,
                fh_pred_mod=fh_pred_mod,
                fh_res_mod=fh_res_mod,
                fh_detach=fh_detach,
            )

        comp_cand = compiled_fns.get("cand_packed") if (compiled_fns and use_compiled_fh) else None
        if comp_cand is not None:
            return comp_cand(
                h_core,
                core_valid,
                ent_mem,
                ent_valid,
                g,
                cand_refs,
                cand_feats,
                cand_valid,
                decision_type,
                content,
                c_bucket,
            )
        return self._pack_score_unpack_bucket(
            h_core,
            core_valid,
            ent_mem,
            ent_valid,
            g,
            cand_refs,
            cand_feats,
            cand_valid,
            decision_type,
            content,
            c_bucket,
            fh_pred_mod=fh_pred_mod,
            fh_res_mod=fh_res_mod,
            fh_detach=fh_detach,
        )


def build_v2_value_heads(cfg: UnifiedV2Config, owner: nn.Module) -> None:
    """Attach Wave B `factored_cv` + `[0, 4]` HL-Gauss Macro + Aux + Public/Priv value heads onto `owner`."""
    d = int(cfg.d_model)
    hl_mode = str(cfg.hl_mode).lower()

    def _hl_range(lo_attr: str, hi_attr: str, cal_lo: float, cal_hi: float) -> tuple[float, float]:
        lo = getattr(cfg, lo_attr, None)
        hi = getattr(cfg, hi_attr, None)
        if lo is not None or hi is not None:
            eff_lo = float(lo) if lo is not None else (float(cal_lo) if hl_mode == "calibrated" else float(cfg.hl_min))
            eff_hi = float(hi) if hi is not None else (float(cal_hi) if hl_mode == "calibrated" else float(cfg.hl_max))
            return eff_lo, eff_hi
        if hl_mode == "calibrated":
            return float(cal_lo), float(cal_hi)
        return float(cfg.hl_min), float(cfg.hl_max)

    hl_c_lo, hl_c_hi = _hl_range("hl_combat_min", "hl_combat_max", -1.5, 2.5)
    hl_m_lo, hl_m_hi = _hl_range("hl_macro_min", "hl_macro_max", 0.0, 4.0)
    phl_c_lo, phl_c_hi = _hl_range("pub_hl_combat_min", "pub_hl_combat_max", 0.0, 1.5)
    phl_m_lo, phl_m_hi = _hl_range("pub_hl_macro_min", "pub_hl_macro_max", 0.0, 4.0)

    owner.priv_proj = nn.Sequential(
        nn.Linear(int(cfg.priv_dim), d),
        nn.GELU(),
        nn.Linear(d, d),
    )
    nn.init.zeros_(owner.priv_proj[-1].weight)
    nn.init.zeros_(owner.priv_proj[-1].bias)

    owner.value_mlp_combat = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
    owner.value_mlp_macro = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
    owner.value_hl_combat = HLGaussValueHead(
        2 * d,
        num_bins=int(cfg.hl_bins),
        v_min=hl_c_lo,
        v_max=hl_c_hi,
        sigma_ratio=float(cfg.hl_sigma),
        hidden_dim=d,
    )
    owner.value_hl_macro = HLGaussValueHead(
        2 * d,
        num_bins=int(cfg.hl_bins),
        v_min=hl_m_lo,
        v_max=hl_m_hi,
        sigma_ratio=float(cfg.hl_sigma),
        hidden_dim=d,
    )
    owner.register_buffer("hl_beta", torch.zeros(()))
    owner.value_aux = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 2))

    owner.pub_value_mlp_combat = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
    owner.pub_value_mlp_macro = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
    owner.pub_value_hl_combat = HLGaussValueHead(
        d,
        num_bins=int(cfg.hl_bins),
        v_min=phl_c_lo,
        v_max=phl_c_hi,
        sigma_ratio=float(cfg.hl_sigma),
        hidden_dim=d,
    )
    eff_phl_m_bins = (
        int(cfg.pub_hl_macro_bins)
        if getattr(cfg, "pub_hl_macro_bins", None) is not None
        else int(cfg.hl_bins)
    )
    owner.pub_value_hl_macro = HLGaussValueHead(
        d,
        num_bins=eff_phl_m_bins,
        v_min=phl_m_lo,
        v_max=phl_m_hi,
        sigma_ratio=float(cfg.hl_sigma),
        hidden_dim=d,
    )
    owner.register_buffer("pub_hl_beta", torch.zeros(()))

    if bool(cfg.use_factored_combat_critic):
        owner.pub_combat_win_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        owner.pub_combat_dv_hl = HLGaussValueHead(
            d,
            num_bins=31,
            v_min=-0.45,
            v_max=0.45,
            sigma_ratio=0.75,
            hidden_dim=d,
        )
        owner.priv_combat_win_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        owner.priv_combat_dv_hl = HLGaussValueHead(
            2 * d,
            num_bins=31,
            v_min=-0.45,
            v_max=0.45,
            sigma_ratio=0.75,
            hidden_dim=d,
        )
    else:
        owner.pub_combat_win_head = None
        owner.pub_combat_dv_hl = None
        owner.priv_combat_win_head = None
        owner.priv_combat_dv_hl = None

    if bool(cfg.use_factored_macro_critic):
        owner.factored_macro_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 3))
    else:
        owner.factored_macro_head = None

    if bool(cfg.use_combat_res_head):
        res_h = max(32, d // 2)
        owner.pub_res_head = nn.Sequential(nn.Linear(d, res_h), nn.GELU(), nn.Linear(res_h, 1))
        nn.init.zeros_(owner.pub_res_head[2].weight)
        nn.init.zeros_(owner.pub_res_head[2].bias)
    else:
        owner.pub_res_head = None


__all__ = ["CandCrossAttnHeadV2", "build_v2_value_heads"]
