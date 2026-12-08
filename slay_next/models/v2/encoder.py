"""Wave C v2 Encoder: Core + BindPW/MoveMLP (Cross-Attn B) + Packed Entities (2-Query PMA & Cross-Attn A) + Trunk + AscFiLM."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from slay_next.models.content_table import load_content_prior
from slay_next.models.v2.blocks import (
    CrossAttnLayerV2,
    MHAWithQKNorm,
    RMSNorm,
    TransformerBlockV2,
    _jagged_blk_post_fn,
    _jagged_blk_post_pre_fn,
    _jagged_blk_pre_fn,
    _jagged_cross_kv_fn,
    _jagged_cross_post_fn,
    _jagged_cross_q_fn,
    _jagged_fa2_attention,
    _probe_flash_attn_jagged,
    _work_dtype,
)
from slay_next.models.v2.config import _ASC_FILM_THRESHOLDS, MV_TYPE_VOCAB, UnifiedV2Config
from slay_next.models.v2.domain_aux import SlayDomainAuxV2
from slay_next.models.v2.jagged import (
    build_encoder_jagged_meta,
    compute_v2_counts_torch,
    pack_masked_to_bucket,
    pack_masked_to_flat,
    unpack_flat_to_dense,
)


class UnifiedV2Encoder(nn.Module):
    """Public-input encoder for `UnifiedNetV2` supporting packed & dense entity paths."""

    def __init__(self, cfg: UnifiedV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self._jagged_min_b_train: int = 384
        self._jagged_min_b_infer: int = 1025
        d = int(cfg.d_model)
        vs = int(cfg.vocab_size)
        n_heads = int(cfg.n_heads)
        use_sdpa = bool(cfg.use_sdpa)

        names, table_np = load_content_prior()
        self.content_names = tuple(names)
        ct_t = torch.from_numpy(table_np)
        if ct_t.shape[0] < vs:
            pad = torch.zeros((vs - ct_t.shape[0], ct_t.shape[1]), dtype=ct_t.dtype)
            ct_t = torch.cat([ct_t, pad], dim=0)
        elif ct_t.shape[0] > vs:
            ct_t = ct_t[:vs]
        self.register_buffer("content_table", ct_t, persistent=False)
        self.content_proj = nn.Linear(int(cfg.content_dim), d, bias=False)
        nn.init.normal_(self.content_proj.weight, std=0.02)

        # Core token embeddings
        self.kind_emb = nn.Embedding(int(cfg.n_kinds), d)
        self.id_emb = nn.Embedding(vs, d, padding_idx=0)
        self.aux_emb = nn.Embedding(vs, d, padding_idx=0)
        self.slot_emb = nn.Embedding(int(cfg.n_core), d)
        self.feat_proj = nn.Sequential(
            nn.Linear(int(cfg.tok_feat_dim), d),
            RMSNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.core_norm = RMSNorm(d)

        # Power binding (BindPW) + Monster move/forecast (MoveMLP) + Cross-Attn B / Owner-Scatter
        self.use_pw_mv = bool(cfg.use_pw_mv)
        self.pw_mv_mode = str(getattr(cfg, "pw_mv_mode", "cross_attn") or "cross_attn").strip().lower()
        if self.pw_mv_mode not in ("cross_attn", "owner_scatter"):
            raise ValueError(
                f"Unsupported pw_mv_mode '{self.pw_mv_mode}'; expected 'cross_attn' or 'owner_scatter'"
            )
        if self.use_pw_mv:
            d_pw = max(64, d // 2)
            d_mv = max(64, d // 2)
            self.pw_feat_proj: nn.Linear | None = nn.Linear(int(cfg.pw_feat_dim), d_pw)
            self.bind_pw_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(2 * d + int(cfg.content_dim) + d_pw, d_pw),
                nn.SiLU(),
                nn.Linear(d_pw, d),
            )
            self.mv_type_emb: nn.Embedding | None = nn.Embedding(MV_TYPE_VOCAB, d_mv, padding_idx=0)
            self.mv_feat_proj: nn.Linear | None = nn.Linear(int(cfg.mv_feat_dim), d_mv)
            self.move_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(d_mv + d + d_mv, d_mv),
                nn.SiLU(),
                nn.Linear(d_mv, d),
            )
            if self.pw_mv_mode == "owner_scatter":
                self.pw_norm: RMSNorm | None = None
                self.mv_norm: RMSNorm | None = None
                self.cross_attn_b: CrossAttnLayerV2 | None = None
                nn.init.zeros_(self.bind_pw_mlp[2].weight)
                nn.init.zeros_(self.bind_pw_mlp[2].bias)
                nn.init.zeros_(self.move_mlp[2].weight)
                nn.init.zeros_(self.move_mlp[2].bias)
            else:
                self.pw_norm = RMSNorm(d)
                self.mv_norm = RMSNorm(d)
                self.cross_attn_b = CrossAttnLayerV2(d, n_heads, use_sdpa=use_sdpa)
        else:
            self.pw_feat_proj = None
            self.bind_pw_mlp = None
            self.pw_norm = None
            self.mv_type_emb = None
            self.mv_feat_proj = None
            self.move_mlp = None
            self.mv_norm = None
            self.cross_attn_b = None

        # Pool entities + 2-Query PMA (5 pools x 2 queries = 10) + Cross-Attn A
        self.pool_idx_emb = nn.Embedding(int(cfg.n_pools), d)
        self.pool_feat_proj = nn.Linear(int(cfg.pool_feat_dim), d, bias=False)
        self.pool_item_norm = RMSNorm(d)

        n_pma = int(cfg.n_pools) * 2
        self.pma_queries = nn.Parameter(torch.randn(n_pma, d) * 0.02)
        self.pma_kv_norm = RMSNorm(d)
        self.pma_attn = MHAWithQKNorm(d, n_heads, use_sdpa=use_sdpa)
        self.pool_emb = nn.Parameter(torch.randn(n_pma, d) * 0.02)
        self.pool_n = nn.Parameter(torch.zeros(n_pma, d))
        self.pma_norm = RMSNorm(d)

        self.cross_attn_a = CrossAttnLayerV2(d, n_heads, use_sdpa=use_sdpa)

        self.register_buffer(
            "flat_pool_idx",
            torch.arange(int(cfg.n_pools), dtype=torch.long).repeat_interleave(int(cfg.pool_cap)),
            persistent=False,
        )
        self.register_buffer(
            "pma_query_pool_idx",
            torch.arange(int(cfg.n_pools), dtype=torch.long).repeat_interleave(2),
            persistent=False,
        )
        self.register_buffer(
            "core_slot_ids",
            torch.arange(int(cfg.n_core), dtype=torch.long).unsqueeze(0),
            persistent=False,
        )

        # CLS/Global token + Pre-RMSNorm Transformer Trunk + Final RMSNorm
        self.cls_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = nn.ModuleList(
            [
                TransformerBlockV2(d, n_heads, int(cfg.d_ff), use_sdpa=use_sdpa)
                for _ in range(int(cfg.n_layers))
            ]
        )
        self.final_norm = RMSNorm(d)

        # Ascension Threshold FiLM on h_core
        self.use_asc_film = bool(cfg.use_asc_film)
        self.register_buffer(
            "asc_thresholds",
            torch.tensor(_ASC_FILM_THRESHOLDS, dtype=torch.float32),
            persistent=False,
        )
        if self.use_asc_film:
            h_asc = max(16, int(cfg.asc_film_hidden))
            self.asc_film_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(16, h_asc),
                nn.GELU(),
                nn.Linear(h_asc, 2 * d),
            )
            nn.init.zeros_(self.asc_film_mlp[2].weight)
            nn.init.zeros_(self.asc_film_mlp[2].bias)
        else:
            self.asc_film_mlp = None

        self.global_norm = RMSNorm(d)
        self.dec_emb = nn.Embedding(int(cfg.n_decisions), d)
        self.mode_emb = nn.Embedding(int(cfg.n_modes), d)
        self.use_domain_aux = bool(getattr(cfg, "use_domain_aux", False))
        self.domain_aux: SlayDomainAuxV2 | None = (
            SlayDomainAuxV2(d, vocab_size=vs, content_table=self.content_table)
            if self.use_domain_aux
            else None
        )

    def content_table_emb(self, dtype: torch.dtype) -> torch.Tensor:
        w = self.content_proj.weight
        tbl = self.content_table.to(device=w.device, dtype=w.dtype)
        return F.linear(tbl, w).to(dtype)

    def set_sdpa_enabled(self, flag: bool) -> None:
        en = bool(flag)
        for blk in self.blocks:
            blk.use_sdpa = en
        self.pma_attn.use_sdpa = en
        self.cross_attn_a.use_sdpa = en
        if self.cross_attn_b is not None:
            self.cross_attn_b.use_sdpa = en

    def _embed_entities(
        self,
        ids: torch.Tensor,
        feats: torch.Tensor,
        pool_idx: torch.Tensor,
        content: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        ent = (
            self.id_emb(ids).to(dtype)
            + F.embedding(ids, content)
            + self.pool_idx_emb(pool_idx).to(dtype)
            + self.pool_feat_proj(feats.to(dtype)).to(dtype)
        )
        return self.pool_item_norm(ent).to(dtype)

    def _encode_pw_raw(
        self,
        pw_ints: torch.Tensor,
        pw_feats: torch.Tensor,
        content_raw: torch.Tensor,
        dt: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self.pw_feat_proj is None or self.bind_pw_mlp is None:
            return None
        n_core = int(self.cfg.n_core)
        vs = int(self.cfg.vocab_size)
        pw_owner = pw_ints[:, :, 0].long()
        pw_vid = pw_ints[:, :, 1].long().clamp(0, vs - 1)
        pw_valid = (pw_owner > 0) & (pw_owner < n_core) & (pw_vid > 0)
        pw_raw = torch.cat(
            [
                self.id_emb(pw_vid).to(dt),
                F.embedding(pw_vid, content_raw).to(dt),
                self.slot_emb(pw_owner.clamp(0, n_core - 1)).to(dt),
                self.pw_feat_proj(pw_feats.to(dt)).to(dt),
            ],
            dim=-1,
        )
        return self.bind_pw_mlp(pw_raw).to(dt), pw_valid, pw_owner

    def _encode_mv_raw(
        self,
        mv_ints: torch.Tensor,
        mv_feats: torch.Tensor,
        dt: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self.mv_type_emb is None or self.mv_feat_proj is None or self.move_mlp is None:
            return None
        n_core = int(self.cfg.n_core)
        mv_owner = mv_ints[:, :, 0].long()
        mv_type = mv_ints[:, :, 1].long().clamp(0, MV_TYPE_VOCAB - 1)
        mv_valid = (mv_owner > 0) & (mv_owner < n_core) & (mv_type > 0)
        mv_raw = torch.cat(
            [
                self.mv_type_emb(mv_type).to(dt),
                self.slot_emb(mv_owner.clamp(0, n_core - 1)).to(dt),
                self.mv_feat_proj(mv_feats.to(dt)).to(dt),
            ],
            dim=-1,
        )
        return self.move_mlp(mv_raw).to(dt), mv_valid, mv_owner

    def _encode_pw_mv_cross(
        self,
        e_core: torch.Tensor,
        pw_ints: torch.Tensor | None,
        pw_feats: torch.Tensor | None,
        mv_ints: torch.Tensor | None,
        mv_feats: torch.Tensor | None,
        content_raw: torch.Tensor,
        dt: torch.dtype,
    ) -> torch.Tensor:
        if not self.use_pw_mv or self.cross_attn_b is None:
            return e_core
        mems: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []

        if pw_ints is not None and pw_feats is not None and self.pw_norm is not None:
            res = self._encode_pw_raw(pw_ints, pw_feats, content_raw, dt)
            if res is not None:
                pw_h, pw_valid, _ = res
                pw_tok = self.pw_norm(pw_h) * pw_valid.to(dt).unsqueeze(-1)
                mems.append(pw_tok)
                masks.append(pw_valid)

        if mv_ints is not None and mv_feats is not None and self.mv_norm is not None:
            res = self._encode_mv_raw(mv_ints, mv_feats, dt)
            if res is not None:
                mv_h, mv_valid, _ = res
                mv_tok = self.mv_norm(mv_h) * mv_valid.to(dt).unsqueeze(-1)
                mems.append(mv_tok)
                masks.append(mv_valid)

        if not mems:
            return e_core
        pm_mem = torch.cat(mems, dim=1) if len(mems) > 1 else mems[0]
        pm_valid = torch.cat(masks, dim=1) if len(masks) > 1 else masks[0]
        return self.cross_attn_b(e_core, pm_mem, pm_valid)

    def _encode_pw_mv_scatter(
        self,
        e_core: torch.Tensor,
        core_valid: torch.Tensor | None,
        pw_ints: torch.Tensor | None,
        pw_feats: torch.Tensor | None,
        mv_ints: torch.Tensor | None,
        mv_feats: torch.Tensor | None,
        content_raw: torch.Tensor,
        dt: torch.dtype,
    ) -> torch.Tensor:
        """Scatter active power & monster-move projections directly onto owner core slots via BMM."""
        if not self.use_pw_mv:
            return e_core
        n_core = int(self.cfg.n_core)
        delta: torch.Tensor | None = None

        if pw_ints is not None and pw_feats is not None:
            res = self._encode_pw_raw(pw_ints, pw_feats, content_raw, dt)
            if res is not None:
                pw_h, pw_valid, pw_owner = res
                pw_tok = pw_h * pw_valid.to(dt).unsqueeze(-1)
                oh_pw = F.one_hot(pw_owner.clamp(0, n_core - 1), n_core).to(dt).transpose(1, 2)
                delta = torch.bmm(oh_pw, pw_tok)

        if mv_ints is not None and mv_feats is not None:
            res = self._encode_mv_raw(mv_ints, mv_feats, dt)
            if res is not None:
                mv_h, mv_valid, mv_owner = res
                mv_tok = mv_h * mv_valid.to(dt).unsqueeze(-1)
                oh_mv = F.one_hot(mv_owner.clamp(0, n_core - 1), n_core).to(dt).transpose(1, 2)
                mv_acc = torch.bmm(oh_mv, mv_tok)
                delta = mv_acc if delta is None else (delta + mv_acc)

        if delta is None:
            return e_core
        if core_valid is not None:
            delta = delta * core_valid.to(dt).unsqueeze(-1)
        return e_core + delta

    def _apply_asc_film(self, h_core: torch.Tensor, tok_feats: torch.Tensor) -> torch.Tensor:
        if not self.use_asc_film or self.asc_film_mlp is None:
            return h_core
        asc_norm = tok_feats[:, 1, 16:17].float().clamp(0.0, 1.0)
        asc_lvl = asc_norm * 20.0
        thr = self.asc_thresholds.to(device=asc_lvl.device, dtype=torch.float32).unsqueeze(0)
        bits = (asc_lvl >= (thr - 0.5)).to(torch.float32)
        asc_x = torch.cat([asc_norm, bits], dim=-1).to(h_core.dtype)
        d_gamma, beta = self.asc_film_mlp(asc_x).to(h_core.dtype).chunk(2, dim=-1)
        return h_core * (1.0 + d_gamma.unsqueeze(1)) + beta.unsqueeze(1)

    def run_blocks_and_norm(self, seq: torch.Tensor, seq_valid: torch.Tensor) -> torch.Tensor:
        x = seq
        for blk in self.blocks:
            x = blk(x, seq_valid)
        return self.final_norm(x)

    def core_embed_forward(
        self,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        content: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dt = _work_dtype(tok_feats)
        vs = int(self.cfg.vocab_size)
        kind = tok_ints[:, :, 0].clamp(0, int(self.cfg.n_kinds) - 1)
        ids = tok_ints[:, :, 1].clamp(0, vs - 1)
        aux = tok_ints[:, :, 3].clamp(0, vs - 1)
        core_valid = kind != 0
        slot_ids = self.core_slot_ids.to(device=tok_ints.device)
        e_core = (
            self.kind_emb(kind).to(dt)
            + self.id_emb(ids).to(dt)
            + self.aux_emb(aux).to(dt)
            + self.slot_emb(slot_ids).to(dt)
            + self.feat_proj(tok_feats.to(dt)).to(dt)
            + F.embedding(ids, content)
        )
        e_core = self.core_norm(e_core).to(dt) * core_valid.to(dt).unsqueeze(-1)
        return e_core, core_valid

    def pw_mv_forward(
        self,
        e_core: torch.Tensor,
        pw_ints: torch.Tensor | None,
        pw_feats: torch.Tensor | None,
        mv_ints: torch.Tensor | None,
        mv_feats: torch.Tensor | None,
        content_raw: torch.Tensor,
        core_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dt = _work_dtype(e_core)
        if not self.use_pw_mv:
            return e_core
        if self.pw_mv_mode == "owner_scatter":
            return self._encode_pw_mv_scatter(
                e_core, core_valid, pw_ints, pw_feats, mv_ints, mv_feats, content_raw, dt
            )
        return self._encode_pw_mv_cross(
            e_core, pw_ints, pw_feats, mv_ints, mv_feats, content_raw, dt
        )

    def _compute_pma_q_pre(self, dt: torch.dtype) -> torch.Tensor:
        h_cnt = int(self.cfg.n_heads)
        hd = int(self.cfg.d_model) // h_cnt
        q_lin = self.pma_attn.q_proj(self.pma_queries.to(dt)).unflatten(-1, (h_cnt, hd)).unsqueeze(0).transpose(1, 2)
        return self.pma_attn.q_norm(q_lin)

    def _pma_tok_from_out(
        self,
        pma_out: torch.Tensor,
        pool_counts: torch.Tensor,
        dt: torch.dtype,
    ) -> torch.Tensor:
        b = pma_out.shape[0]
        n_pools = int(self.cfg.n_pools)
        cnt_exp = pool_counts.clamp(min=0.0).to(dt).unsqueeze(-1).expand(b, n_pools, 2).flatten(1, 2)
        pma_tok = (
            pma_out
            + self.pool_emb.to(dt).unsqueeze(0)
            + torch.log1p(cnt_exp).unsqueeze(-1) * self.pool_n.to(dt).unsqueeze(0)
        )
        return self.pma_norm(pma_tok).to(dt)

    def pma_and_cross_a_packed_forward(
        self,
        e_core: torch.Tensor,
        core_valid: torch.Tensor,
        p_ids_m: torch.Tensor,
        p_feats_m: torch.Tensor,
        p_pool_m: torch.Tensor,
        ent_valid: torch.Tensor,
        pool_counts: torch.Tensor,
        content: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dt = _work_dtype(e_core)
        n_pma = int(self.cfg.n_pools) * 2
        ent_mem = self._embed_entities(p_ids_m, p_feats_m, p_pool_m, content, dt) * ent_valid.to(dt).unsqueeze(-1)
        q_1 = self._compute_pma_q_pre(dt)
        q_pool = self.pma_query_pool_idx.to(e_core.device).view(1, n_pma, 1)
        pma_mask = ent_valid.unsqueeze(1) & (p_pool_m.unsqueeze(1) == q_pool)
        pma_out = self.pma_attn(None, self.pma_kv_norm(ent_mem), pma_mask, precomputed_q=q_1)
        pma_tok = self._pma_tok_from_out(pma_out, pool_counts, dt)
        e_core = self.cross_attn_a(e_core, ent_mem, ent_valid) * core_valid.to(dt).unsqueeze(-1)
        return e_core, ent_mem, pma_tok

    def post_trunk_forward(
        self,
        h_cls: torch.Tensor,
        h_core: torch.Tensor,
        h_pma: torch.Tensor,
        core_valid: torch.Tensor,
        tok_feats: torch.Tensor,
        decision_type: torch.Tensor,
        mode: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_core = self._apply_asc_film(h_core, tok_feats) * core_valid.to(h_core.dtype).unsqueeze(-1)
        core_valid_f = core_valid.to(h_core.dtype).unsqueeze(-1)
        core_mean = (h_core * core_valid_f).sum(dim=1) / core_valid_f.sum(dim=1).clamp(min=1.0)
        pma_mean = h_pma.mean(dim=1)
        g = self.global_norm(h_cls + core_mean + pma_mean).to(h_core.dtype)
        g = (
            g
            + self.dec_emb(decision_type.clamp(0, int(self.cfg.n_decisions) - 1)).to(g.dtype)
            + self.mode_emb(mode.clamp(0, int(self.cfg.n_modes) - 1)).to(g.dtype)
        )
        return h_core, g

    def jagged_ent_embed_forward(
        self,
        ent_ids_flat: torch.Tensor,
        ent_feats_flat: torch.Tensor,
        ent_pool_flat: torch.Tensor,
        content: torch.Tensor,
    ) -> torch.Tensor:
        return self._embed_entities(ent_ids_flat, ent_feats_flat, ent_pool_flat, content, content.dtype)

    def jagged_pma_kv_forward(self, ent_mem_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h_cnt = int(self.cfg.n_heads)
        hd = int(self.cfg.d_model) // h_cnt
        kv = self.pma_kv_norm(ent_mem_flat)
        k = self.pma_attn.k_norm(self.pma_attn.k_proj(kv).unflatten(-1, (h_cnt, hd))).to(kv.dtype)
        v = self.pma_attn.v_proj(kv).unflatten(-1, (h_cnt, hd))
        return k, v

    def jagged_pma_post_forward(
        self,
        y_pma: torch.Tensor,
        pma_act_idx: torch.Tensor,
        pool_counts: torch.Tensor,
    ) -> torch.Tensor:
        dt = y_pma.dtype
        b = int(pool_counts.shape[0])
        n_pools = int(self.cfg.n_pools)
        d = int(self.cfg.d_model)
        y_proj = self.pma_attn.o_proj(y_pma.flatten(-2)).view(-1, 2, d)
        pma_out = y_proj.new_zeros((b * n_pools, 2, d)).index_copy(0, pma_act_idx, y_proj).view(b, n_pools * 2, d)
        return self._pma_tok_from_out(pma_out, pool_counts, dt)

    def jagged_trunk_pack_forward(
        self,
        e_core: torch.Tensor,
        pma_tok: torch.Tensor,
        core_valid: torch.Tensor,
        trunk_base: torch.Tensor,
        core_cnt_t: torch.Tensor,
        trunk_buf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = e_core.shape[0]
        n_core = int(self.cfg.n_core)
        n_pma = int(self.cfg.n_pools) * 2
        d = int(self.cfg.d_model)
        dt = e_core.dtype
        dev = e_core.device
        n_trunk_tot = trunk_buf.shape[0] - 1

        cls_tok = self.cls_token.to(dt).expand(b, 1, d).reshape(b, d)
        cls_dst = trunk_base
        pma_offs = torch.arange(n_pma, device=dev, dtype=torch.long).unsqueeze(0)
        pma_dst = ((trunk_base + 1 + core_cnt_t).unsqueeze(1) + pma_offs).reshape(b * n_pma)
        core_pos = core_valid.long().cumsum(dim=1) - 1
        core_dst = torch.where(core_valid, (trunk_base + 1).unsqueeze(1) + core_pos, n_trunk_tot).reshape(b * n_core)

        buf = trunk_buf.scatter(0, core_dst.unsqueeze(-1).expand(b * n_core, d), e_core.reshape(b * n_core, d))
        buf = buf.index_copy(0, cls_dst, cls_tok)
        buf = buf.index_copy(0, pma_dst, pma_tok.reshape(b * n_pma, d))
        return buf[:n_trunk_tot], cls_dst, pma_dst, core_pos

    def jagged_trunk_unpack_forward(
        self,
        x_flat: torch.Tensor,
        cls_dst: torch.Tensor,
        pma_dst: torch.Tensor,
        core_valid: torch.Tensor,
        trunk_base: torch.Tensor,
        core_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = core_valid.shape[0]
        n_pma = int(self.cfg.n_pools) * 2
        d = int(self.cfg.d_model)
        n_trunk_tot = x_flat.shape[0]
        h_flat = self.final_norm(x_flat)
        h_cls = h_flat[cls_dst]
        h_pma = h_flat[pma_dst].view(b, n_pma, d)
        core_gidx = ((trunk_base + 1).unsqueeze(1) + core_pos.clamp(min=0)).clamp(0, n_trunk_tot - 1)
        h_core = torch.where(core_valid.unsqueeze(-1), h_flat[core_gidx], h_flat.new_zeros(()))
        return h_cls, h_core, h_pma

    def core_and_pw_mv_forward(
        self,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        pw_ints: torch.Tensor | None,
        pw_feats: torch.Tensor | None,
        mv_ints: torch.Tensor | None,
        mv_feats: torch.Tensor | None,
        content: torch.Tensor,
        content_raw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_core, core_valid = self.core_embed_forward(tok_ints, tok_feats, content)
        e_core = self.pw_mv_forward(
            e_core, pw_ints, pw_feats, mv_ints, mv_feats, content_raw, core_valid
        )
        return e_core, core_valid

    def jagged_ent_pma_prep_forward(
        self,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        bp_row_base: torch.Tensor,
        pma_seg_p: torch.Tensor,
        content: torch.Tensor,
        ent_sentinel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = pool_ids.shape[0]
        n_pools = int(self.cfg.n_pools)
        pool_cap = int(self.cfg.pool_cap)
        vs = int(self.cfg.vocab_size)
        dt = content.dtype
        h_cnt = int(self.cfg.n_heads)
        hd = int(self.cfg.d_model) // h_cnt
        n_ent_tot = ent_sentinel.shape[0]

        flat_ids_bp = pool_ids.reshape(b * n_pools, pool_cap).long().clamp(0, vs - 1)
        flat_feats_bp = pool_feats.reshape(b * n_pools, pool_cap, int(self.cfg.pool_feat_dim)).to(dt)
        flat_pool_bp = (
            self.flat_pool_idx.to(pool_ids.device)
            .view(n_pools, pool_cap)
            .unsqueeze(0)
            .expand(b, n_pools, pool_cap)
            .reshape(b * n_pools, pool_cap)
        )
        ent_mask_bp = pool_ids.reshape(b * n_pools, pool_cap) != 0
        ent_ids_flat, ent_feats_flat, ent_pool_flat = pack_masked_to_flat(
            ent_mask_bp, bp_row_base, n_ent_tot, flat_ids_bp, flat_feats_bp, flat_pool_bp
        )
        ent_mem_flat = self.jagged_ent_embed_forward(ent_ids_flat, ent_feats_flat, ent_pool_flat, content)
        q_1 = self._compute_pma_q_pre(dt)
        q_pool_base = q_1.squeeze(0).transpose(0, 1).contiguous().view(n_pools, 2, h_cnt, hd)
        q_pma_act = q_pool_base[pma_seg_p].reshape(-1, h_cnt, hd)
        k_pma, v_pma = self.jagged_pma_kv_forward(ent_mem_flat)
        return ent_mem_flat, q_pma_act, k_pma, v_pma

    def jagged_pma_post_and_ca_pre_forward(
        self,
        y_pma: torch.Tensor,
        pma_act_idx: torch.Tensor,
        pool_counts: torch.Tensor,
        e_core_act: torch.Tensor,
        core_valid_act: torch.Tensor,
        ca_q_row_base: torch.Tensor,
        kv_ent_act: torch.Tensor,
        ca_q_sentinel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pma_tok = self.jagged_pma_post_forward(y_pma, pma_act_idx, pool_counts)
        (q_core_act,) = pack_masked_to_flat(core_valid_act, ca_q_row_base, ca_q_sentinel.shape[0], e_core_act)
        ca = self.cross_attn_a
        q_ca = _jagged_cross_q_fn(
            q_core_act,
            ca.norm_q.weight,
            ca.attn.q_proj.weight,
            ca.attn.q_norm.weight,
            ca.attn.n_heads,
            ca.attn.head_dim,
            ca.norm_q.eps,
            ca.attn.q_norm.eps,
        )
        k_ca, v_ca = _jagged_cross_kv_fn(
            kv_ent_act,
            ca.norm_kv.weight,
            ca.attn.k_proj.weight,
            ca.attn.v_proj.weight,
            ca.attn.k_norm.weight,
            ca.attn.n_heads,
            ca.attn.head_dim,
            ca.norm_kv.eps,
            ca.attn.k_norm.eps,
        )
        return pma_tok, q_core_act, q_ca, k_ca, v_ca

    def jagged_ca_post_and_trunk_enter_forward(
        self,
        q_core_act: torch.Tensor,
        y_ca: torch.Tensor,
        core_valid: torch.Tensor,
        ca_q_row_base: torch.Tensor,
        pma_tok: torch.Tensor,
        trunk_base: torch.Tensor,
        core_cnt_t: torch.Tensor,
        trunk_buf: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        q_core_out = _jagged_cross_post_fn(q_core_act, y_ca, self.cross_attn_a.attn.o_proj.weight)
        e_core = unpack_flat_to_dense(q_core_out, core_valid, ca_q_row_base, fill_value=0.0)
        x_flat, cls_dst, pma_dst, core_pos = self.jagged_trunk_pack_forward(
            e_core, pma_tok, core_valid, trunk_base, core_cnt_t, trunk_buf
        )
        blk0 = self.blocks[0]
        q0, k0, v0 = _jagged_blk_pre_fn(
            x_flat,
            blk0.norm1.weight,
            blk0.attn.q_proj.weight,
            blk0.attn.k_proj.weight,
            blk0.attn.v_proj.weight,
            blk0.attn.q_norm.weight,
            blk0.attn.k_norm.weight,
            blk0.attn.n_heads,
            blk0.attn.head_dim,
            blk0.norm1.eps,
            blk0.attn.q_norm.eps,
            blk0.attn.k_norm.eps,
        )
        return e_core, x_flat, cls_dst, pma_dst, core_pos, q0, k0, v0

    def jagged_blk_last_post_unpack_post_trunk_forward(
        self,
        x_flat: torch.Tensor,
        y_last: torch.Tensor,
        cls_dst: torch.Tensor,
        pma_dst: torch.Tensor,
        core_valid: torch.Tensor,
        trunk_base: torch.Tensor,
        core_pos: torch.Tensor,
        tok_feats: torch.Tensor,
        decision_type: torch.Tensor,
        mode: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        blk_last = self.blocks[-1]
        x_out = _jagged_blk_post_fn(
            x_flat,
            y_last,
            blk_last.attn.o_proj.weight,
            blk_last.norm2.weight,
            blk_last.ffn.w_gate.weight,
            blk_last.ffn.w_up.weight,
            blk_last.ffn.w_down.weight,
            blk_last.norm2.eps,
        )
        h_cls, h_core, h_pma = self.jagged_trunk_unpack_forward(
            x_out, cls_dst, pma_dst, core_valid, trunk_base, core_pos
        )
        return self.post_trunk_forward(h_cls, h_core, h_pma, core_valid, tok_feats, decision_type, mode)

    def _can_use_jagged_fa2(
        self,
        tok_ints: torch.Tensor,
        dt: torch.dtype,
        packed_entities: bool,
    ) -> bool:
        min_b = int(self._jagged_min_b_train if self.training else self._jagged_min_b_infer)
        if (
            not packed_entities
            or not tok_ints.is_cuda
            or torch.onnx.is_in_onnx_export()
            or int(tok_ints.shape[0]) < min_b
            or dt not in (torch.bfloat16, torch.float16)
            or not bool(self.cfg.use_sdpa)
            or not bool(self.pma_attn.use_sdpa)
            or not bool(self.cross_attn_a.use_sdpa)
            or not all(bool(blk.use_sdpa) for blk in self.blocks)
        ):
            return False
        hd = int(self.cfg.d_model) // int(self.cfg.n_heads)
        if hd % 8 != 0 or hd > 256:
            return False
        return _probe_flash_attn_jagged()

    def _forward_jagged_fa2(
        self,
        e_core: torch.Tensor,
        core_valid: torch.Tensor,
        tok_feats: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        pool_counts: torch.Tensor,
        mode: torch.Tensor,
        decision_type: torch.Tensor,
        content: torch.Tensor,
        v2_counts: torch.Tensor,
        dt: torch.dtype,
        compiled_fns: dict[str, Any] | None,
        need_dense_ent_mem: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        b = int(e_core.shape[0])
        dev = e_core.device
        vs = int(self.cfg.vocab_size)
        d = int(self.cfg.d_model)
        h_cnt = int(self.cfg.n_heads)
        hd = d // h_cnt
        n_pools = int(self.cfg.n_pools)
        pool_cap = int(self.cfg.pool_cap)
        n_pma = n_pools * 2
        n_ent_dense = n_pools * pool_cap
        cfns = compiled_fns or {}

        v2_np = v2_counts.numpy()
        meta = build_encoder_jagged_meta(v2_np, dev, n_pools=n_pools, n_pma=n_pma)

        entered_blk0 = False
        q_blk: torch.Tensor | None = None
        k_blk: torch.Tensor | None = None
        v_blk: torch.Tensor | None = None
        x_flat: torch.Tensor | None = None
        cls_dst: torch.Tensor | None = None
        pma_dst: torch.Tensor | None = None
        core_pos: torch.Tensor | None = None

        blk_post_pre_fn = cfns.get("jagged_blk_post_pre")
        blk_last_post_fn = cfns.get("jagged_blk_last_post_unpack_post_trunk")
        ca_post_enter_fn = cfns.get("jagged_ca_post_and_trunk_enter")
        pma_ca_prep_fn = cfns.get("jagged_pma_post_and_ca_pre")
        ent_pma_prep_fn = cfns.get("jagged_ent_pma_prep")

        if meta.n_ent_tot == 0:
            ent_mem_flat = e_core.new_zeros((0, d))
            pma_out = e_core.new_zeros((b, n_pma, d))
            pma_tok = self._pma_tok_from_out(pma_out, pool_counts, dt)
            e_core = e_core * core_valid.to(dt).unsqueeze(-1)
        else:
            if ent_pma_prep_fn is not None:
                ent_sentinel = pool_ids.new_empty((meta.n_ent_tot,), dtype=torch.bool)
                ent_mem_flat, q_pma_act, k_pma, v_pma = ent_pma_prep_fn(
                    pool_ids, pool_feats, meta.bp_row_base, meta.pma_seg_p, content, ent_sentinel
                )
            else:
                flat_ids_bp = pool_ids.reshape(b * n_pools, pool_cap).long().clamp(0, vs - 1)
                flat_feats_bp = pool_feats.reshape(b * n_pools, pool_cap, int(self.cfg.pool_feat_dim)).to(dt)
                flat_pool_bp = (
                    self.flat_pool_idx.to(dev)
                    .view(n_pools, pool_cap)
                    .unsqueeze(0)
                    .expand(b, n_pools, pool_cap)
                    .reshape(b * n_pools, pool_cap)
                )
                ent_mask_bp = pool_ids.reshape(b * n_pools, pool_cap) != 0
                ent_ids_flat, ent_feats_flat, ent_pool_flat = pack_masked_to_flat(
                    ent_mask_bp, meta.bp_row_base, meta.n_ent_tot, flat_ids_bp, flat_feats_bp, flat_pool_bp
                )
                ent_embed_fn = cfns.get("jagged_ent_embed") or self.jagged_ent_embed_forward
                ent_mem_flat = ent_embed_fn(ent_ids_flat, ent_feats_flat, ent_pool_flat, content)

                q_1 = self._compute_pma_q_pre(dt)
                q_pool_base = q_1.squeeze(0).transpose(0, 1).contiguous().view(n_pools, 2, h_cnt, hd)
                q_pma_act = q_pool_base[meta.pma_seg_p].reshape(-1, h_cnt, hd)
                pma_kv_fn = cfns.get("jagged_pma_kv") or self.jagged_pma_kv_forward
                k_pma, v_pma = pma_kv_fn(ent_mem_flat)
            y_pma = _jagged_fa2_attention(
                q_pma_act,
                k_pma,
                v_pma,
                meta.pma_q_off,
                meta.pma_kv_off,
                2,
                2,
                meta.min_pma_k,
                meta.max_pma_k,
            )

            if meta.n_ca_act == 0:
                pma_post_fn = cfns.get("jagged_pma_post") or self.jagged_pma_post_forward
                pma_tok = pma_post_fn(y_pma, meta.pma_act_idx, pool_counts)
                e_core = e_core * core_valid.to(dt).unsqueeze(-1)
            else:
                e_core_act = e_core if meta.n_ca_act == b else e_core[meta.ca_act_rows]
                core_valid_act = core_valid if meta.n_ca_act == b else core_valid[meta.ca_act_rows]
                kv_ent_act = ent_mem_flat if meta.ca_kv_gather_idx is None else ent_mem_flat[meta.ca_kv_gather_idx]
                if pma_ca_prep_fn is not None:
                    ca_q_sentinel = e_core.new_empty((meta.n_ca_q,), dtype=torch.bool)
                    pma_tok, q_core_act, q_ca, k_ca, v_ca = pma_ca_prep_fn(
                        y_pma,
                        meta.pma_act_idx,
                        pool_counts,
                        e_core_act,
                        core_valid_act,
                        meta.ca_q_row_base,
                        kv_ent_act,
                        ca_q_sentinel,
                    )
                    y_ca = _jagged_fa2_attention(
                        q_ca,
                        k_ca,
                        v_ca,
                        meta.ca_q_off,
                        meta.ca_kv_off,
                        meta.min_ca_q,
                        meta.max_ca_q,
                        meta.min_ca_k,
                        meta.max_ca_k,
                    )
                    if (
                        meta.n_ca_act == b
                        and ca_post_enter_fn is not None
                        and blk_post_pre_fn is not None
                        and blk_last_post_fn is not None
                        and len(self.blocks) > 0
                    ):
                        trunk_buf = e_core.new_zeros((meta.n_trunk_tot + 1, d))
                        e_core, x_flat, cls_dst, pma_dst, core_pos, q_blk, k_blk, v_blk = ca_post_enter_fn(
                            q_core_act,
                            y_ca,
                            core_valid,
                            meta.ca_q_row_base,
                            pma_tok,
                            meta.trunk_base,
                            meta.core_cnt_t,
                            trunk_buf,
                        )
                        entered_blk0 = True
                    else:
                        cross_post_fn = cfns.get("jagged_cross_post") or _jagged_cross_post_fn
                        q_core_out = cross_post_fn(q_core_act, y_ca, self.cross_attn_a.attn.o_proj.weight)
                        e_core_act_out = unpack_flat_to_dense(
                            q_core_out, core_valid_act, meta.ca_q_row_base, meta.n_ca_q, fill_value=0.0
                        )
                        if meta.n_ca_act == b:
                            e_core = e_core_act_out
                        else:
                            e_core = (e_core * core_valid.to(dt).unsqueeze(-1)).index_copy(
                                0, meta.ca_act_rows, e_core_act_out
                            )
                else:
                    pma_post_fn = cfns.get("jagged_pma_post") or self.jagged_pma_post_forward
                    pma_tok = pma_post_fn(y_pma, meta.pma_act_idx, pool_counts)
                    (q_core_act,) = pack_masked_to_flat(core_valid_act, meta.ca_q_row_base, meta.n_ca_q, e_core_act)
                    q_core_out = self.cross_attn_a.forward_jagged(
                        q_core_act,
                        kv_ent_act,
                        meta.ca_q_off,
                        meta.ca_kv_off,
                        meta.min_ca_q,
                        meta.max_ca_q,
                        meta.min_ca_k,
                        meta.max_ca_k,
                        q_fn=cfns.get("jagged_cross_q"),
                        kv_fn=cfns.get("jagged_cross_kv"),
                        post_fn=cfns.get("jagged_cross_post"),
                    )
                    e_core_act_out = unpack_flat_to_dense(
                        q_core_out, core_valid_act, meta.ca_q_row_base, meta.n_ca_q, fill_value=0.0
                    )
                    if meta.n_ca_act == b:
                        e_core = e_core_act_out
                    else:
                        e_core = (e_core * core_valid.to(dt).unsqueeze(-1)).index_copy(
                            0, meta.ca_act_rows, e_core_act_out
                        )

        blk_pre_fn = cfns.get("jagged_blk_pre")
        use_fused_trunk = bool(
            blk_post_pre_fn is not None
            and blk_last_post_fn is not None
            and len(self.blocks) > 0
            and (entered_blk0 or blk_pre_fn is not None)
        )
        if not entered_blk0:
            trunk_pack_fn = cfns.get("jagged_trunk_pack") or self.jagged_trunk_pack_forward
            trunk_buf = e_core.new_zeros((meta.n_trunk_tot + 1, d))
            x_flat, cls_dst, pma_dst, core_pos = trunk_pack_fn(
                e_core, pma_tok, core_valid, meta.trunk_base, meta.core_cnt_t, trunk_buf
            )
            if use_fused_trunk:
                assert blk_pre_fn is not None and x_flat is not None
                b0 = self.blocks[0]
                q_blk, k_blk, v_blk = blk_pre_fn(
                    x_flat,
                    b0.norm1.weight,
                    b0.attn.q_proj.weight,
                    b0.attn.k_proj.weight,
                    b0.attn.v_proj.weight,
                    b0.attn.q_norm.weight,
                    b0.attn.k_norm.weight,
                    b0.attn.n_heads,
                    b0.attn.head_dim,
                    b0.norm1.eps,
                    b0.attn.q_norm.eps,
                    b0.attn.k_norm.eps,
                )

        if use_fused_trunk:
            assert x_flat is not None and cls_dst is not None and pma_dst is not None and core_pos is not None
            assert q_blk is not None and k_blk is not None and v_blk is not None
            assert blk_post_pre_fn is not None and blk_last_post_fn is not None
            y_blk = _jagged_fa2_attention(
                q_blk,
                k_blk,
                v_blk,
                meta.trunk_off,
                meta.trunk_off,
                meta.min_trunk,
                meta.max_trunk,
                meta.min_trunk,
                meta.max_trunk,
            )
            for b_idx in range(len(self.blocks) - 1):
                bi = self.blocks[b_idx]
                bn = self.blocks[b_idx + 1]
                x_flat, q_blk, k_blk, v_blk = blk_post_pre_fn(
                    x_flat,
                    y_blk,
                    bi.attn.o_proj.weight,
                    bi.norm2.weight,
                    bi.ffn.w_gate.weight,
                    bi.ffn.w_up.weight,
                    bi.ffn.w_down.weight,
                    bi.norm2.eps,
                    bn.norm1.weight,
                    bn.attn.q_proj.weight,
                    bn.attn.k_proj.weight,
                    bn.attn.v_proj.weight,
                    bn.attn.q_norm.weight,
                    bn.attn.k_norm.weight,
                    bn.attn.n_heads,
                    bn.attn.head_dim,
                    bn.norm1.eps,
                    bn.attn.q_norm.eps,
                    bn.attn.k_norm.eps,
                )
                y_blk = _jagged_fa2_attention(
                    q_blk,
                    k_blk,
                    v_blk,
                    meta.trunk_off,
                    meta.trunk_off,
                    meta.min_trunk,
                    meta.max_trunk,
                    meta.min_trunk,
                    meta.max_trunk,
                )
            h_core, g = blk_last_post_fn(
                x_flat,
                y_blk,
                cls_dst,
                pma_dst,
                core_valid,
                meta.trunk_base,
                core_pos,
                tok_feats,
                decision_type,
                mode,
            )
        else:
            assert x_flat is not None and cls_dst is not None and pma_dst is not None and core_pos is not None
            blk_post_fn = cfns.get("jagged_blk_post")
            for blk in self.blocks:
                x_flat = blk.forward_jagged(
                    x_flat,
                    meta.trunk_off,
                    min_seqlen=meta.min_trunk,
                    max_seqlen=meta.max_trunk,
                    pre_fn=blk_pre_fn,
                    post_fn=blk_post_fn,
                )
            trunk_unpack_fn = cfns.get("jagged_trunk_unpack") or self.jagged_trunk_unpack_forward
            h_cls, h_core, h_pma = trunk_unpack_fn(
                x_flat, cls_dst, pma_dst, core_valid, meta.trunk_base, core_pos
            )
            post_fn = cfns.get("post_trunk") or self.post_trunk_forward
            h_core, g = post_fn(h_cls, h_core, h_pma, core_valid, tok_feats, decision_type, mode)

        if need_dense_ent_mem:
            if meta.n_ent_tot == 0:
                m_ent = self.cfg.m_ent_buckets[0] if self.cfg.m_ent_buckets else n_ent_dense
                ent_mem = e_core.new_zeros((b, m_ent, d))
                ent_valid = core_valid.new_zeros((b, m_ent))
            else:
                max_ent = int(v2_np[:, 4 + n_pools].max())
                m_ent = next((bkt for bkt in self.cfg.m_ent_buckets if max_ent <= bkt), n_ent_dense)
                ent_cnt_t = torch.from_numpy(v2_np[:, 4 + n_pools].astype(np.int64)).to(dev)
                pos_m = torch.arange(m_ent, device=dev, dtype=torch.long).unsqueeze(0)
                ent_valid = pos_m < ent_cnt_t.unsqueeze(1)
                ent_mem = unpack_flat_to_dense(
                    ent_mem_flat, ent_valid, meta.ent_row_base, meta.n_ent_tot, fill_value=0.0
                )
        else:
            ent_mem = e_core.new_zeros((b, 0, d))
            ent_valid = core_valid.new_zeros((b, 0))

        jagged_ctx = {
            "ent_mem_flat": ent_mem_flat,
            "ent_row_base": meta.ent_row_base,
            "v2_counts": v2_counts,
        }
        return e_core, h_core, core_valid, ent_mem, ent_valid, g, jagged_ctx

    def forward_with_jagged_ctx(
        self,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        pool_counts: torch.Tensor,
        mode: torch.Tensor,
        decision_type: torch.Tensor,
        *,
        pw_ints: torch.Tensor | None = None,
        pw_feats: torch.Tensor | None = None,
        mv_ints: torch.Tensor | None = None,
        mv_feats: torch.Tensor | None = None,
        packed_entities: bool = True,
        content: torch.Tensor | None = None,
        blocks_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        v2_counts: torch.Tensor | None = None,
        compiled_fns: dict[str, Any] | None = None,
        need_dense_ent_mem: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, Any] | None,
    ]:
        """Encode public state with zero-sync bucket/jagged FA2 packing and optional `jagged_ctx`."""
        b = tok_ints.shape[0]
        dev = tok_ints.device
        vs = int(self.cfg.vocab_size)
        d = int(self.cfg.d_model)
        n_core = int(self.cfg.n_core)
        n_pools = int(self.cfg.n_pools)
        pool_cap = int(self.cfg.pool_cap)
        n_ent_dense = n_pools * pool_cap
        n_pma = n_pools * 2
        dt = _work_dtype(tok_feats)
        if content is None:
            content = self.content_table_emb(dt)

        cfns = compiled_fns or {}
        is_onnx = torch.onnx.is_in_onnx_export()
        use_packed = bool(packed_entities and not is_onnx)
        b_int = int(b) if not is_onnx else 1
        if use_packed and v2_counts is None and b_int > 0:
            v2_counts = compute_v2_counts_torch(
                {
                    "tok_ints": tok_ints,
                    "pool_ids": pool_ids,
                    "cand_mask": tok_ints.new_zeros((b_int, 1), dtype=torch.float32),
                    "pw_ints": pw_ints,
                    "mv_ints": mv_ints,
                },
                n_core=n_core,
                n_pools=n_pools,
            )

        # 1 + 2. Core token embeddings + optional owner_scatter PW/MV fusion
        if use_packed and v2_counts is not None:
            has_pw_mv = bool((int(v2_counts[:, 2].sum()) + int(v2_counts[:, 3].sum())) > 0) if b_int > 0 else False
        else:
            has_pw_mv = True

        core_pw_fn = cfns.get("core_and_pw_mv")
        if (
            has_pw_mv
            and self.use_pw_mv
            and core_pw_fn is not None
            and pw_ints is not None
            and pw_feats is not None
            and mv_ints is not None
            and mv_feats is not None
        ):
            e_core, core_valid = core_pw_fn(
                tok_ints, tok_feats, pw_ints, pw_feats, mv_ints, mv_feats, content, self.content_table.to(dt)
            )
        else:
            core_embed_fn = cfns.get("core_embed") or self.core_embed_forward
            e_core, core_valid = core_embed_fn(tok_ints, tok_feats, content)

            if has_pw_mv and self.use_pw_mv and (self.cross_attn_b is not None or self.pw_mv_mode == "owner_scatter"):
                pw_mv_fn = cfns.get("pw_mv")
                if (
                    pw_mv_fn is not None
                    and pw_ints is not None
                    and pw_feats is not None
                    and mv_ints is not None
                    and mv_feats is not None
                ):
                    e_core = pw_mv_fn(
                        e_core, pw_ints, pw_feats, mv_ints, mv_feats, self.content_table.to(dt), core_valid
                    )
                elif self.pw_mv_mode == "owner_scatter":
                    e_core = self._encode_pw_mv_scatter(
                        e_core, core_valid, pw_ints, pw_feats, mv_ints, mv_feats, self.content_table.to(dt), dt
                    )
                else:
                    e_core = self._encode_pw_mv_cross(
                        e_core, pw_ints, pw_feats, mv_ints, mv_feats, self.content_table.to(dt), dt
                    )

        if (not is_onnx) and b_int == 0:
            ent_mem = e_core.new_zeros((0, n_ent_dense, d))
            ent_valid = core_valid.new_zeros((0, n_ent_dense))
            g = e_core.new_zeros((0, d))
            h_core = e_core.new_zeros((0, n_core, d))
            return e_core, h_core, core_valid, ent_mem, ent_valid, g, None

        domain_g_delta: torch.Tensor | None = None
        if self.domain_aux is not None:
            can_dom_compile = pw_ints is not None and pw_feats is not None
            dom_core_fn = cfns.get("domain_aux_core") if can_dom_compile else None
            if dom_core_fn is not None:
                e_core = dom_core_fn(
                    e_core, core_valid, tok_ints, tok_feats, pool_ids, pool_feats, pw_ints, pw_feats, decision_type
                )
            else:
                e_core = self.domain_aux.apply_core(
                    e_core, core_valid, tok_ints, tok_feats, pool_ids, pool_feats, pw_ints, pw_feats, decision_type
                )
            dom_global_fn = cfns.get("domain_aux_global") if can_dom_compile else None
            if dom_global_fn is not None:
                domain_g_delta = dom_global_fn(
                    tok_ints, tok_feats, pool_ids, pool_feats, pw_ints, pw_feats, decision_type
                )
            else:
                domain_g_delta = self.domain_aux.compute_global_delta(
                    tok_ints, tok_feats, pool_ids, pool_feats, pw_ints, pw_feats, decision_type
                )

        # 3. Strict Jagged FA2 Path
        if use_packed and v2_counts is not None and self._can_use_jagged_fa2(tok_ints, dt, packed_entities):
            e_core_j, h_core_j, core_valid_j, ent_mem_j, ent_valid_j, g_j, jagged_ctx_j = self._forward_jagged_fa2(
                e_core,
                core_valid,
                tok_feats,
                pool_ids,
                pool_feats,
                pool_counts,
                mode,
                decision_type,
                content,
                v2_counts,
                dt,
                compiled_fns,
                need_dense_ent_mem,
            )
            if domain_g_delta is not None:
                g_j = g_j + domain_g_delta.to(g_j.dtype)
            return e_core_j, h_core_j, core_valid_j, ent_mem_j, ent_valid_j, g_j, jagged_ctx_j

        # 4. Sync-Free Bucket-Packed or Dense Path
        flat_ids = pool_ids.reshape(b, n_ent_dense)
        flat_feats = pool_feats.reshape(b, n_ent_dense, int(self.cfg.pool_feat_dim)).to(dt)
        flat_pool_idx = self.flat_pool_idx.to(dev)
        ent_valid_dense = flat_ids != 0

        if use_packed and v2_counts is not None:
            max_ent = int(v2_counts[:, 4 + n_pools].max())
            if max_ent == 0:
                m_ent = self.cfg.m_ent_buckets[0] if self.cfg.m_ent_buckets else n_ent_dense
                ent_mem = e_core.new_zeros((b_int, m_ent, d))
                ent_valid = core_valid.new_zeros((b_int, m_ent))
                pma_out = e_core.new_zeros((b_int, n_pma, d))
                pma_tok = self._pma_tok_from_out(pma_out, pool_counts, dt)
                e_core = e_core * core_valid.to(dt).unsqueeze(-1)
            else:
                m_ent = next((bkt for bkt in self.cfg.m_ent_buckets if max_ent <= bkt), n_ent_dense)
                flat_ids_cl = flat_ids.long().clamp(0, vs - 1)
                flat_pool_exp = flat_pool_idx.unsqueeze(0).expand(b_int, n_ent_dense)
                if m_ent < n_ent_dense:
                    ent_valid, p_ids_m, p_feats_m, p_pool_m = pack_masked_to_bucket(
                        ent_valid_dense, m_ent, flat_ids_cl, flat_feats, flat_pool_exp
                    )
                else:
                    p_ids_m = flat_ids_cl
                    p_feats_m = flat_feats
                    p_pool_m = flat_pool_exp
                    ent_valid = ent_valid_dense
                pma_ca_fn = cfns.get("pma_and_cross_a") or self.pma_and_cross_a_packed_forward
                e_core, ent_mem, pma_tok = pma_ca_fn(
                    e_core, core_valid, p_ids_m, p_feats_m, p_pool_m, ent_valid, pool_counts, content
                )
        else:
            p_ids_d = flat_ids.long().clamp(0, vs - 1)
            p_pool_m = flat_pool_idx.unsqueeze(0).expand(b, -1)
            ent_valid = ent_valid_dense
            e_core, ent_mem, pma_tok = self.pma_and_cross_a_packed_forward(
                e_core, core_valid, p_ids_d, flat_feats, p_pool_m, ent_valid, pool_counts, content
            )

        # 5. Pre-RMSNorm Transformer Trunk ([CLS, Core(36), PMA(10)])
        cls_tok = self.cls_token.to(dt).expand(b, 1, d)
        seq = torch.cat([cls_tok, e_core, pma_tok], dim=1)
        ones_cls = torch.ones((b, 1), dtype=torch.bool, device=dev)
        ones_pma = torch.ones((b, n_pma), dtype=torch.bool, device=dev)
        seq_valid = torch.cat([ones_cls, core_valid, ones_pma], dim=1)

        eff_blocks_fn = blocks_fn or cfns.get("blocks")
        if eff_blocks_fn is not None and seq.is_cuda and not is_onnx:
            h_seq = eff_blocks_fn(seq, seq_valid)
        else:
            h_seq = self.run_blocks_and_norm(seq, seq_valid)

        h_cls = h_seq[:, 0, :]
        h_core = h_seq[:, 1 : 1 + n_core, :]
        h_pma = h_seq[:, 1 + n_core :, :]

        # 6. Ascension Threshold FiLM on h_core + global summary g
        post_fn = cfns.get("post_trunk") or self.post_trunk_forward
        h_core, g = post_fn(h_cls, h_core, h_pma, core_valid, tok_feats, decision_type, mode)
        if domain_g_delta is not None:
            g = g + domain_g_delta.to(g.dtype)
        return e_core, h_core, core_valid, ent_mem, ent_valid, g, None

    def forward(
        self,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        pool_counts: torch.Tensor,
        mode: torch.Tensor,
        decision_type: torch.Tensor,
        *,
        pw_ints: torch.Tensor | None = None,
        pw_feats: torch.Tensor | None = None,
        mv_ints: torch.Tensor | None = None,
        mv_feats: torch.Tensor | None = None,
        packed_entities: bool = True,
        content: torch.Tensor | None = None,
        blocks_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        v2_counts: torch.Tensor | None = None,
        compiled_fns: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode public state -> `(e_core, h_core, core_valid, ent_mem, ent_valid, g)`."""
        e_core, h_core, core_valid, ent_mem, ent_valid, g, _ = self.forward_with_jagged_ctx(
            tok_ints,
            tok_feats,
            pool_ids,
            pool_feats,
            pool_counts,
            mode,
            decision_type,
            pw_ints=pw_ints,
            pw_feats=pw_feats,
            mv_ints=mv_ints,
            mv_feats=mv_feats,
            packed_entities=packed_entities,
            content=content,
            blocks_fn=blocks_fn,
            v2_counts=v2_counts,
            compiled_fns=compiled_fns,
            need_dense_ent_mem=True,
        )
        return e_core, h_core, core_valid, ent_mem, ent_valid, g


__all__ = ["UnifiedV2Encoder"]
