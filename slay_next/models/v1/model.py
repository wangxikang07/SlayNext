"""Unified Epoch 8 Entity Transformer (`UnifiedNet` v1) + Privileged-Isolated ONNX Wrapper."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from slay_next.models.content_table import load_content_prior
from slay_next.models.hl_gauss import HLGaussValueHead
from slay_next.models.triton_kernels import (
    TRITON_AVAILABLE,
    triton_pool_csr_mean,
    triton_proto_csr_attn,
)
from slay_next.models.v1.config import (
    _ASC_FILM_THRESHOLDS,
    MV_TYPE_VOCAB,
    UnifiedConfig,
)
from slay_next.models.v1.layers import (
    _COMPILED_JAGGED_CACHE,
    RMSNorm,
    UnifiedTransformerBlock,
    _jagged_final_fn,
    _jagged_post_fn,
    _jagged_pre_fn,
    _work_dtype,
)
from slay_next.models.v1.runners import (
    PolicyArgmaxGraphInference,
    StaticGraphInference,
)


class UnifiedNet(nn.Module):
    """Shared Core+Pool Pre-LN Entity Transformer with Dual Combat/Macro Heads and Privileged Critic."""

    def __init__(self, cfg: UnifiedConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or UnifiedConfig()
        self.arch_version: str = "v1"
        self.use_factored_macro_critic: bool = bool(getattr(self.cfg, "use_factored_macro_critic", False))
        d = int(self.cfg.d_model)
        vs = int(self.cfg.vocab_size)

        names, table_np = load_content_prior()
        self.content_names = tuple(names)
        ct_t = torch.from_numpy(table_np)
        if ct_t.shape[0] < vs:
            pad = torch.zeros((vs - ct_t.shape[0], ct_t.shape[1]), dtype=ct_t.dtype)
            ct_t = torch.cat([ct_t, pad], dim=0)
        elif ct_t.shape[0] > vs:
            ct_t = ct_t[:vs]
        self.register_buffer("content_table", ct_t, persistent=False)
        self.content_proj = nn.Linear(self.cfg.content_dim, d, bias=False)
        nn.init.zeros_(self.content_proj.weight)

        # Public token embeddings & scalar encoders
        self.kind_emb = nn.Embedding(self.cfg.n_kinds, d)
        self.id_emb = nn.Embedding(vs, d, padding_idx=0)
        self.aux_emb = nn.Embedding(vs, d, padding_idx=0)
        self.slot_emb = nn.Embedding(self.cfg.n_core, d)
        self.feat_proj = nn.Sequential(
            nn.Linear(self.cfg.tok_feat_dim, d),
            RMSNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.core_norm = RMSNorm(d)

        # Option-2 Epoch 13 Power Binding (`BindPW`) + Monster Move/Intent Projection (`MoveMLP`), zero-init out
        self.use_pw_mv = bool(getattr(self.cfg, "use_pw_mv", False))
        if self.use_pw_mv:
            d_pw = max(64, d // 2)
            d_mv = max(64, d // 2)
            self.pw_feat_proj: nn.Linear | None = nn.Linear(int(self.cfg.pw_feat_dim), d_pw)
            self.bind_pw_in: nn.Sequential | None = nn.Sequential(
                nn.Linear(d + int(self.cfg.content_dim) + d_pw, d_pw),
                nn.SiLU(),
            )
            self.bind_pw_out: nn.Linear | None = nn.Linear(d_pw, d, bias=False)
            nn.init.zeros_(self.bind_pw_out.weight)

            self.mv_type_emb: nn.Embedding | None = nn.Embedding(MV_TYPE_VOCAB, d_mv, padding_idx=0)
            self.mv_feat_proj: nn.Linear | None = nn.Linear(int(self.cfg.mv_feat_dim), d_mv)
            self.move_in: nn.Sequential | None = nn.Sequential(
                nn.Linear(2 * d_mv, d_mv),
                nn.SiLU(),
            )
            self.move_out: nn.Linear | None = nn.Linear(d_mv, d, bias=False)
            nn.init.zeros_(self.move_out.weight)
        else:
            self.pw_feat_proj = None
            self.bind_pw_in = None
            self.bind_pw_out = None
            self.mv_type_emb = None
            self.mv_feat_proj = None
            self.move_in = None
            self.move_out = None

        # Pool encoders (5 order-blind pools: Draw, Discard, Exhaust, MasterDeck, Relics)
        self.pool_feat_proj = nn.Linear(self.cfg.pool_feat_dim, d, bias=False)
        self.bind_pool_in = nn.Linear(d, 2 * d)
        self.bind_pool_out = nn.Linear(2 * d, d)
        nn.init.zeros_(self.bind_pool_out.weight)
        nn.init.zeros_(self.bind_pool_out.bias)
        self.pool_emb = nn.Parameter(torch.randn(self.cfg.n_pools, d) * 0.02)
        self.pool_n = nn.Parameter(torch.zeros(self.cfg.n_pools, d))
        self.pool_norm = RMSNorm(d)

        # Optional Wave 3 Zero-Drift Synergy Attention (PMA pool probes + Candidate-to-Entity Cross-Attention)
        self.use_synergy_attn = bool(getattr(self.cfg, "use_synergy_attn", False))
        self.use_proto_pool = bool(getattr(self.cfg, "use_proto_pool", False))
        if self.use_synergy_attn and self.use_proto_pool:
            raise ValueError("UnifiedNet: use_synergy_attn and use_proto_pool are mutually exclusive")
        self.synergy_scope = str(getattr(self.cfg, "synergy_scope", "all")).lower()
        if self.synergy_scope not in ("all", "deck_relic"):
            raise ValueError(f"Unsupported synergy_scope '{self.synergy_scope}'; expected 'all' or 'deck_relic'")
        self.hl_mode = str(getattr(self.cfg, "hl_mode", "legacy")).lower()
        if self.hl_mode not in ("legacy", "off", "calibrated"):
            raise ValueError(f"Unsupported hl_mode '{self.hl_mode}'; expected 'legacy', 'off', or 'calibrated'")
        if self.use_synergy_attn:
            self.pma_queries: nn.Parameter | None = nn.Parameter(torch.randn(self.cfg.n_pools, 4, d) * 0.02)
            self.pma_k: nn.Linear | None = nn.Linear(d, d, bias=False)
            self.pma_v: nn.Linear | None = nn.Linear(d, d, bias=False)
            self.pma_out: nn.Linear | None = nn.Linear(4 * d, d)
            nn.init.zeros_(self.pma_out.weight)
            nn.init.zeros_(self.pma_out.bias)

            self.cand_cross_q: nn.Linear | None = nn.Linear(d, d, bias=False)
            self.cand_cross_k: nn.Linear | None = nn.Linear(d, d, bias=False)
            self.cand_cross_v: nn.Linear | None = nn.Linear(d, d, bias=False)
            self.cand_cross_out: nn.Linear | None = nn.Linear(d, d)
            nn.init.zeros_(self.cand_cross_out.weight)
            nn.init.zeros_(self.cand_cross_out.bias)
        else:
            self.pma_queries = None
            self.pma_k = None
            self.pma_v = None
            self.pma_out = None
            self.cand_cross_q = None
            self.cand_cross_k = None
            self.cand_cross_v = None
            self.cand_cross_out = None

        # Optional Wave 2B Zero-Drift Lightweight Multi-Prototype Pool + Low-Rank Macro Synergy
        if self.use_proto_pool:
            p_dk = int(getattr(self.cfg, "proto_key_dim", 64))
            p_kd = int(getattr(self.cfg, "proto_deck_k", 4))
            p_kr = int(getattr(self.cfg, "proto_relic_k", 2))
            p_sr = int(getattr(self.cfg, "proto_syn_rank", 32))
            self.proto_k: nn.Linear | None = nn.Linear(d, p_dk, bias=False)
            self.proto_q_deck: nn.Parameter | None = nn.Parameter(torch.randn(p_kd, p_dk) * 0.02)
            self.proto_q_relic: nn.Parameter | None = nn.Parameter(torch.randn(p_kr, p_dk) * 0.02)
            # Final Linear inside nn.Sequential automatically routes zero-init gates to Adam (gentle warmstart).
            self.proto_deck_out: nn.Sequential | None = nn.Sequential(nn.GELU(), nn.Linear(p_kd * d, d, bias=False))
            self.proto_relic_out: nn.Sequential | None = nn.Sequential(nn.GELU(), nn.Linear(p_kr * d, d, bias=False))
            nn.init.zeros_(self.proto_deck_out[1].weight)
            nn.init.zeros_(self.proto_relic_out[1].weight)
            self.proto_syn_p: nn.Linear | None = nn.Linear(d, p_sr, bias=False)
            self.proto_syn_c: nn.Linear | None = nn.Linear(d, p_sr, bias=False)
            self.proto_syn_out: nn.Linear | None = nn.Linear(p_kd + p_kr, 1, bias=False)
            nn.init.zeros_(self.proto_syn_out.weight)
        else:
            self.proto_k = None
            self.proto_q_deck = None
            self.proto_q_relic = None
            self.proto_deck_out = None
            self.proto_relic_out = None
            self.proto_syn_p = None
            self.proto_syn_c = None
            self.proto_syn_out = None

        # Shared Pre-LN RMSNorm Transformer Backbone
        self.blocks = nn.ModuleList(
            [
                UnifiedTransformerBlock(
                    d,
                    self.cfg.n_heads,
                    self.cfg.d_ff,
                    use_sdpa=bool(getattr(self.cfg, "use_sdpa", False)),
                )
                for _ in range(self.cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(d)

        self.dec_emb = nn.Embedding(self.cfg.n_decisions, d)
        self.mode_emb = nn.Embedding(self.cfg.n_modes, d)

        # Optional Wave 4A Zero-Drift Ascension Threshold FiLM on global trunk summary `g`
        self.use_asc_film = bool(getattr(self.cfg, "use_asc_film", False))
        self.register_buffer(
            "asc_thresholds",
            torch.tensor(_ASC_FILM_THRESHOLDS, dtype=torch.float32),
            persistent=False,
        )
        if self.use_asc_film:
            h_asc = max(16, int(getattr(self.cfg, "asc_film_hidden", 48)))
            self.asc_film_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(16, h_asc),
                nn.GELU(),
                nn.Linear(h_asc, 2 * d),
            )
            nn.init.zeros_(self.asc_film_mlp[2].weight)
            nn.init.zeros_(self.asc_film_mlp[2].bias)
        else:
            self.asc_film_mlp = None

        # Candidate scoring heads (combat & macro split)
        self.act_emb = nn.Embedding(self.cfg.n_cands, d)
        self.cand_id_emb = nn.Embedding(vs, d, padding_idx=0)
        self.cand_feat_proj = nn.Sequential(
            nn.Linear(self.cfg.cand_feat_dim, d),
            RMSNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.none_ref = nn.Parameter(torch.zeros(d))
        self.cand_mlp_combat = nn.Sequential(
            nn.Linear(4 * d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, 1),
        )
        self.cand_mlp_macro = nn.Sequential(
            nn.Linear(4 * d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, 1),
        )

        # Candidate Future Outcome Head (`fh_pred` + zero-init residual `fh_res`)
        if self.cfg.use_future_head:
            self.fh_pred = nn.Sequential(
                nn.Linear(4 * d, max(64, d // 2)),
                nn.GELU(),
                nn.Linear(max(64, d // 2), self.cfg.fh_dims),
            )
            self.fh_res = nn.Sequential(
                nn.Linear(self.cfg.fh_dims, 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.fh_res[2].weight)
            nn.init.zeros_(self.fh_res[2].bias)
            self.register_buffer(
                "fh_running_std",
                torch.ones((self.cfg.fh_dims,), dtype=torch.float32),
            )
        else:
            self.fh_pred = None
            self.fh_res = None
            self.register_buffer(
                "fh_running_std",
                torch.ones((self.cfg.fh_dims,), dtype=torch.float32),
            )

        # Privileged Critic Branch — ISOLATED from policy & ONNX
        self.priv_proj = nn.Sequential(
            nn.Linear(self.cfg.priv_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.priv_proj[-1].weight)
        nn.init.zeros_(self.priv_proj[-1].bias)

        self.value_mlp_combat = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )
        self.value_mlp_macro = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )
        def _hl_range(lo_attr: str, hi_attr: str, cal_lo: float, cal_hi: float) -> tuple[float, float]:
            lo = getattr(self.cfg, lo_attr, None)
            hi = getattr(self.cfg, hi_attr, None)
            if lo is not None or hi is not None:
                eff_lo = float(lo) if lo is not None else (float(cal_lo) if self.hl_mode == "calibrated" else float(self.cfg.hl_min))
                eff_hi = float(hi) if hi is not None else (float(cal_hi) if self.hl_mode == "calibrated" else float(self.cfg.hl_max))
                return eff_lo, eff_hi
            if self.hl_mode == "calibrated":
                return float(cal_lo), float(cal_hi)
            return float(self.cfg.hl_min), float(self.cfg.hl_max)

        hl_c_lo, hl_c_hi = _hl_range("hl_combat_min", "hl_combat_max", -1.5, 2.5)
        hl_m_lo, hl_m_hi = _hl_range("hl_macro_min", "hl_macro_max", -0.5, 3.5)
        phl_c_lo, phl_c_hi = _hl_range("pub_hl_combat_min", "pub_hl_combat_max", 0.0, 1.5)
        phl_m_lo, phl_m_hi = _hl_range("pub_hl_macro_min", "pub_hl_macro_max", -0.5, 3.5)

        self.value_hl_combat = HLGaussValueHead(
            2 * d,
            num_bins=self.cfg.hl_bins,
            v_min=hl_c_lo,
            v_max=hl_c_hi,
            sigma_ratio=self.cfg.hl_sigma,
            hidden_dim=d,
        )
        self.value_hl_macro = HLGaussValueHead(
            2 * d,
            num_bins=self.cfg.hl_bins,
            v_min=hl_m_lo,
            v_max=hl_m_hi,
            sigma_ratio=self.cfg.hl_sigma,
            hidden_dim=d,
        )
        self.register_buffer("hl_beta", torch.zeros(()))
        self.value_aux = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, 2),
        )

        # Strictly Public Value Heads (fed ONLY `g` of dim `d`, NEVER `priv_feats`)
        self.pub_value_mlp_combat = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )
        self.pub_value_mlp_macro = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )
        self.pub_value_hl_combat = HLGaussValueHead(
            d,
            num_bins=self.cfg.hl_bins,
            v_min=phl_c_lo,
            v_max=phl_c_hi,
            sigma_ratio=self.cfg.hl_sigma,
            hidden_dim=d,
        )
        self.pub_value_hl_macro = HLGaussValueHead(
            d,
            num_bins=self.cfg.hl_bins,
            v_min=phl_m_lo,
            v_max=phl_m_hi,
            sigma_ratio=self.cfg.hl_sigma,
            hidden_dim=d,
        )
        self.register_buffer("pub_hl_beta", torch.zeros(()))

        # Optional Wave B Factored Combat Critics (separate win_head + 31-bin dv HL [-0.45, +0.45])
        self.use_factored_combat_critic = bool(getattr(self.cfg, "use_factored_combat_critic", False))
        if self.use_factored_combat_critic:
            self.pub_combat_win_head: nn.Sequential | None = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 1),
            )
            self.pub_combat_dv_hl: HLGaussValueHead | None = HLGaussValueHead(
                d,
                num_bins=31,
                v_min=-0.45,
                v_max=0.45,
                sigma_ratio=0.75,
                hidden_dim=d,
            )
            self.priv_combat_win_head: nn.Sequential | None = nn.Sequential(
                nn.Linear(2 * d, d),
                nn.GELU(),
                nn.Linear(d, 1),
            )
            self.priv_combat_dv_hl: HLGaussValueHead | None = HLGaussValueHead(
                2 * d,
                num_bins=31,
                v_min=-0.45,
                v_max=0.45,
                sigma_ratio=0.75,
                hidden_dim=d,
            )
        else:
            self.pub_combat_win_head = None
            self.pub_combat_dv_hl = None
            self.priv_combat_win_head = None
            self.priv_combat_dv_hl = None

        # Optional Factored Macro Critic (`[rem_floors_norm, p_act_clear, p_heart_win]`)
        if bool(getattr(self.cfg, "use_factored_macro_critic", False)):
            self.factored_macro_head: nn.Sequential | None = nn.Sequential(
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 3),
            )
        else:
            self.factored_macro_head = None

        # Zero-init baseline-subtracted combat resource residual head V_res(s) (active on mode==1 combat/combat_select)
        self.use_combat_res_head = bool(getattr(self.cfg, "use_combat_res_head", False))
        if self.use_combat_res_head:
            res_h = max(32, d // 2)
            self.pub_res_head: nn.Sequential | None = nn.Sequential(
                nn.Linear(d, res_h),
                nn.GELU(),
                nn.Linear(res_h, 1),
            )
            nn.init.zeros_(self.pub_res_head[2].weight)
            nn.init.zeros_(self.pub_res_head[2].bias)
        else:
            self.pub_res_head = None

        self._hl_beta_key: tuple[int, int] | None = None
        self._hl_beta_float: float = 0.0
        # Plain dict / transient runners (never nn.Module!) holding optional torch.compile
        # callables and CUDA Graph runners so `state_dict()` NEVER acquires extra keys.
        self._compiled_fns: dict[str, Any] = {}
        self._use_static_buckets: bool = False
        self._compiled_batch_sizes: set[int] | None = None
        self._policy_graph_runner: PolicyArgmaxGraphInference | None = None
        self._infer_graph_runner: StaticGraphInference | None = None

    def _run_blocks_and_norm(
        self,
        seq: torch.Tensor,
        src_pad: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = seq
        for block in self.blocks:
            x = block(x, src_pad, attn_mask=attn_mask)
        return self.final_norm(x)

    def enable_compiled_subgraphs(
        self,
        mode: str = "default",
        allowed_batch_sizes: tuple[int, ...] | None = None,
    ) -> bool:
        """Compile dynamic Transformer blocks and value heads without mutating `state_dict()` keys.

        `allowed_batch_sizes` records preferred padded bucket targets for upstream callers
        (e.g. `PPO` tight-bucket staging and `EMA` tails), while `blocks` and `vh_*`
        compile dynamically across changing batch dimensions (`>= 128` in eval, all train sizes).
        """
        if not hasattr(torch, "compile"):
            return False
        try:
            import importlib.util

            p0 = next(self.parameters(), None)
            if p0 is not None and p0.is_cuda and importlib.util.find_spec("triton") is None:
                return False
            def _blocks_fn(seq: torch.Tensor, src_pad: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
                x = seq
                for block in self.blocks:
                    x = block(x, src_pad, attn_mask=attn_mask)
                return self.final_norm(x)

            def _core_embed_fn(
                nz_k: torch.Tensor,
                nz_id: torch.Tensor,
                nz_aux: torch.Tensor,
                s_c: torch.Tensor,
                nz_tf: torch.Tensor,
                content: torch.Tensor,
            ) -> torch.Tensor:
                dt = content.dtype
                e_act = (
                    self.kind_emb(nz_k).to(dt)
                    + self.id_emb(nz_id).to(dt)
                    + self.aux_emb(nz_aux).to(dt)
                    + self.slot_emb(s_c).to(dt)
                    + self.feat_proj(nz_tf).to(dt)
                    + F.embedding(nz_id, content)
                ).to(dt)
                return self.core_norm(e_act).to(dt)

            def _pool_bind_fn(
                nz_pid: torch.Tensor,
                nz_pf: torch.Tensor,
                content: torch.Tensor,
            ) -> torch.Tensor:
                dt = content.dtype
                x_p = (
                    self.id_emb(nz_pid).to(dt)
                    + F.embedding(nz_pid, content)
                    + self.pool_feat_proj(nz_pf).to(dt)
                ).to(dt)
                return (x_p + self.bind_pool_out(F.gelu(self.bind_pool_in(x_p))).to(dt)).to(dt)

            def _vh_train_fn(
                g: torch.Tensor,
                decision: torch.Tensor,
                priv_feats: torch.Tensor,
                hl_detach: bool,
            ) -> tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
            ]:
                v_pub, v_pub_s, pub_hl, pub_wl, pub_dv_hl, pub_dv = self._pub_value_heads_impl(
                    g, decision, hl_detach=hl_detach, compute_hl=True
                )
                fact = self.factored_macro_head(g) if self.factored_macro_head is not None else None
                v_priv, v_priv_s, priv_hl, aux, priv_wl, priv_dv_hl, priv_dv = self._value_heads_impl(
                    g, decision, priv_feats, hl_detach=hl_detach, use_priv=True, compute_aux=True
                )
                return (
                    v_pub,
                    v_pub_s,
                    pub_hl,
                    fact,
                    v_priv,
                    v_priv_s,
                    priv_hl,
                    aux,
                    pub_wl,
                    pub_dv_hl,
                    pub_dv,
                    priv_wl,
                    priv_dv_hl,
                    priv_dv,
                )

            def _vh_infer_pub_fn(
                g: torch.Tensor,
                decision: torch.Tensor,
            ) -> tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
            ]:
                return self._pub_value_heads_impl(g, decision, hl_detach=True, compute_hl=False)

            def _vh_infer_priv_fn(
                g: torch.Tensor,
                decision: torch.Tensor,
                priv_feats: torch.Tensor,
            ) -> tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
            ]:
                v_pub, v_pub_s, pub_hl, pub_wl, pub_dv_hl, pub_dv = self._pub_value_heads_impl(
                    g, decision, hl_detach=True, compute_hl=False
                )
                v_priv, v_priv_s, priv_hl, aux, priv_wl, priv_dv_hl, priv_dv = self._value_heads_impl(
                    g, decision, priv_feats, hl_detach=True, use_priv=True, compute_aux=False
                )
                return (
                    v_pub,
                    v_pub_s,
                    pub_hl,
                    v_priv,
                    v_priv_s,
                    priv_hl,
                    aux,
                    pub_wl,
                    pub_dv_hl,
                    pub_dv,
                    priv_wl,
                    priv_dv_hl,
                    priv_dv,
                )

            def _pw_mv_fn(
                pw_ints: torch.Tensor,
                pw_feats: torch.Tensor,
                mv_ints: torch.Tensor,
                mv_feats: torch.Tensor,
                content_raw: torch.Tensor,
            ) -> torch.Tensor:
                return self._compute_pw_mv_core_delta_pair(
                    pw_ints, pw_feats, mv_ints, mv_feats, content_raw
                )

            self._compiled_fns["blocks"] = torch.compile(_blocks_fn, dynamic=True, mode=mode)
            self._compiled_fns["core_embed"] = torch.compile(_core_embed_fn, dynamic=True, mode=mode)
            self._compiled_fns["pool_bind"] = torch.compile(_pool_bind_fn, dynamic=True, mode=mode)
            if self.use_pw_mv:
                self._compiled_fns["pw_mv"] = torch.compile(_pw_mv_fn, dynamic=True, mode=mode)
            self._compiled_fns["vh_train"] = torch.compile(_vh_train_fn, dynamic=True, mode=mode)
            self._compiled_fns["vh_infer_pub"] = torch.compile(_vh_infer_pub_fn, dynamic=True, mode=mode)
            self._compiled_fns["vh_infer_priv"] = torch.compile(_vh_infer_priv_fn, dynamic=True, mode=mode)
            if mode not in _COMPILED_JAGGED_CACHE:
                _COMPILED_JAGGED_CACHE[mode] = (
                    torch.compile(_jagged_pre_fn, dynamic=True, mode=mode),
                    torch.compile(_jagged_post_fn, dynamic=True, mode=mode),
                    torch.compile(_jagged_final_fn, dynamic=True, mode=mode),
                )
            jp, jpost, jfin = _COMPILED_JAGGED_CACHE[mode]
            self._compiled_fns["jagged_pre"] = jp
            self._compiled_fns["jagged_post"] = jpost
            self._compiled_fns["jagged_final"] = jfin
            self._use_static_buckets = True
            self._compiled_batch_sizes = set(int(b) for b in allowed_batch_sizes) if allowed_batch_sizes else None
            return True
        except Exception:
            self._compiled_fns.clear()
            self._use_static_buckets = False
            self._compiled_batch_sizes = None
            return False

    def disable_compiled_subgraphs(self) -> None:
        self._compiled_fns.clear()
        self._use_static_buckets = False
        self._compiled_batch_sizes = None
        if self._policy_graph_runner is not None:
            self._policy_graph_runner.invalidate()
            self._policy_graph_runner = None
        if self._infer_graph_runner is not None:
            self._infer_graph_runner.invalidate()
            self._infer_graph_runner = None

    @torch.no_grad()
    def set_hl_beta(self, val: float) -> None:
        self.hl_beta.fill_(float(val))

    @torch.no_grad()
    def set_pub_hl_beta(self, val: float) -> None:
        self.pub_hl_beta.fill_(float(val))

    def set_sdpa_enabled(self, flag: bool) -> None:
        en = bool(flag)
        self.cfg.use_sdpa = en
        for b in self.blocks:
            if hasattr(b, "use_sdpa"):
                b.use_sdpa = en

    def make_onnx_wrapper(self) -> UnifiedOnnxWrapper:
        return UnifiedOnnxWrapper(self)

    def attach_graph_runners(
        self,
        device: torch.device,
        *,
        policy_buckets: tuple[int, ...] | None = (4, 8, 16, 32, 64),
        infer_buckets: tuple[int, ...] | None = (4, 8, 16, 32, 64),
    ) -> None:
        """Attach shared-pool CUDA Graph runners for small eval batches (`<= 64`)."""
        dev = torch.device(device)
        if dev.type != "cuda":
            self._policy_graph_runner = None
            self._infer_graph_runner = None
            return
        pool = torch.cuda.graph_pool_handle()
        cap_stream = torch.cuda.Stream(device=dev)
        if policy_buckets:
            if self._policy_graph_runner is not None:
                self._policy_graph_runner.invalidate()
            self._policy_graph_runner = PolicyArgmaxGraphInference(
                self, dev, buckets=policy_buckets, graph_pool=pool, cap_stream=cap_stream
            )
        elif self._policy_graph_runner is not None:
            self._policy_graph_runner.invalidate()
            self._policy_graph_runner = None
        if infer_buckets:
            if self._infer_graph_runner is not None:
                self._infer_graph_runner.invalidate()
            self._infer_graph_runner = StaticGraphInference(
                self, dev, buckets=infer_buckets, graph_pool=pool, cap_stream=cap_stream
            )
        elif self._infer_graph_runner is not None:
            self._infer_graph_runner.invalidate()
            self._infer_graph_runner = None

    def _hl_beta_is_zero(self) -> bool:
        if torch.compiler.is_compiling():
            return False
        key = (id(self.hl_beta), int(self.hl_beta._version))
        if key != self._hl_beta_key:
            self._hl_beta_float = float(self.hl_beta.item())
            self._hl_beta_key = key
        return abs(self._hl_beta_float) == 0.0

    def _content_table_emb(self, dtype: torch.dtype) -> torch.Tensor:
        w = self.content_proj.weight
        tbl = self.content_table.to(device=w.device, dtype=w.dtype)
        return F.linear(tbl, w).to(dtype)

    def _apply_pma_residual(
        self,
        p_emb: torch.Tensor,
        p_valid_f: torch.Tensor,
        pool_start: int = 0,
    ) -> torch.Tensor:
        """Multi-query Set Attention (PMA) residual over pool items `[B, P_sub, S, d]` -> `[B, P_sub, d]`."""
        assert self.pma_queries is not None and self.pma_k is not None and self.pma_v is not None and self.pma_out is not None
        B = p_emb.shape[0]
        P_sub = int(p_emb.shape[1])
        d = int(self.cfg.d_model)
        dt = p_emb.dtype
        q = self.pma_queries[pool_start : pool_start + P_sub].to(dt).unsqueeze(0)  # [1, P_sub, 4, d]
        k = self.pma_k(p_emb).to(dt)  # [B, P_sub, S, d]
        v = self.pma_v(p_emb).to(dt)  # [B, P_sub, S, d]
        scale = float(d) ** -0.5
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # [B, P_sub, 4, S]
        valid_b = p_valid_f.squeeze(-1) > 0.5  # [B, P_sub, S]
        scores = scores.masked_fill(~valid_b.unsqueeze(-2), -1e4)
        has_any = p_valid_f.squeeze(-1).sum(dim=-1, keepdim=True).clamp(max=1.0).unsqueeze(-2)  # [B, P_sub, 1, 1]
        attn = F.softmax(scores.float(), dim=-1).to(dt) * has_any.to(dt)
        ctx = torch.matmul(attn, v).reshape(B, P_sub, 4 * d)
        return self.pma_out(F.gelu(ctx)).to(dt)

    def _compute_proto_dense(
        self,
        p_emb: torch.Tensor,
        p_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dense ONNX-exportable Multi-Prototype Pool Attention over Deck (pool 3) & Relics (pool 4)."""
        assert self.proto_k is not None and self.proto_q_deck is not None and self.proto_q_relic is not None
        dt = p_emb.dtype
        dk = float(self.proto_k.out_features)
        scale = dk ** -0.5

        def _pool_attn(items: torch.Tensor, valid_b: torch.Tensor, q_param: torch.Tensor) -> torch.Tensor:
            k = self.proto_k(items).to(dt)  # [B, S, dk]
            sc = torch.matmul(k, q_param.to(dt).t()) * scale  # [B, S, K]
            sc = sc.masked_fill(~valid_b.unsqueeze(-1), -1e4)
            has_any = valid_b.to(dt).sum(dim=1, keepdim=True).clamp(max=1.0).unsqueeze(-1)  # [B, 1, 1]
            w = F.softmax(sc.float(), dim=1).to(dt) * has_any  # [B, S, K]
            return torch.matmul(w.transpose(1, 2), items)  # [B, K, d]

        out_d = _pool_attn(p_emb[:, 3, :, :], p_valid[:, 3, :, 0] > 0.5, self.proto_q_deck)
        out_r = _pool_attn(p_emb[:, 4, :, :], p_valid[:, 4, :, 0] > 0.5, self.proto_q_relic)
        return out_d, out_r

    def _compute_proto_sparse(
        self,
        B: int,
        b_p: torch.Tensor,
        pi_p: torch.Tensor,
        x_p: torch.Tensor | None,
        dt: torch.dtype,
        dev: torch.device,
        s_p: torch.Tensor | None = None,
        active_dr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """TensorCore-batched Softmax Multi-Prototype Pool Attention over Deck (3) & Relics (4)."""
        assert self.proto_k is not None and self.proto_q_deck is not None and self.proto_q_relic is not None
        d = int(self.cfg.d_model)
        kd = int(self.proto_q_deck.shape[0])
        kr = int(self.proto_q_relic.shape[0])
        if x_p is None or b_p.numel() == 0:
            return (
                torch.zeros((B, kd, d), dtype=dt, device=dev),
                torch.zeros((B, kr, d), dtype=dt, device=dev),
            )
        scale = float(self.proto_k.out_features) ** -0.5
        if s_p is not None and active_dr is not None:
            dr_sel = pi_p >= 3
            b_dr = b_p[dr_sel]
            if b_dr.numel() == 0:
                return (
                    torch.zeros((B, kd, d), dtype=dt, device=dev),
                    torch.zeros((B, kr, d), dtype=dt, device=dev),
                )
            pi_dr = pi_p[dr_sel] - 3
            s_dr = s_p[dr_sel]
            x_dr = x_p[dr_sel]
            l_dr = min(int(self.cfg.pool_cap), max(1, int(s_dr.max().item()) + 1))
            buf_dr = torch.zeros((B, 2, l_dr, d), dtype=dt, device=dev)
            buf_dr[b_dr, pi_dr, s_dr] = x_dr
            k_dr = self.proto_k(buf_dr).to(dt)  # [B, 2, l_dr, dk]

            def _bmm_pool(
                buf: torch.Tensor,
                k_mat: torch.Tensor,
                valid_b: torch.Tensor,
                q_param: torch.Tensor,
            ) -> torch.Tensor:
                sc = torch.matmul(k_mat, q_param.to(dt).t()) * scale  # [B, l_dr, K]
                sc = sc.masked_fill(~valid_b.unsqueeze(-1), -1e4)
                has_any = valid_b.any(dim=1, keepdim=True).to(dt).unsqueeze(-1)  # [B, 1, 1]
                w = F.softmax(sc.float(), dim=1).to(dt) * has_any  # [B, l_dr, K]
                return torch.bmm(w.transpose(1, 2), buf)  # [B, K, d]

            out_d = _bmm_pool(buf_dr[:, 0], k_dr[:, 0], active_dr[:, 0, :l_dr], self.proto_q_deck)
            out_r = _bmm_pool(buf_dr[:, 1], k_dr[:, 1], active_dr[:, 1, :l_dr], self.proto_q_relic)
            return out_d, out_r

        k_tot = kd + kr
        q_all = torch.cat([self.proto_q_deck, self.proto_q_relic], dim=0).to(dt)  # [K_tot, dk]
        k_all = self.proto_k(x_p).to(dt)  # [N, dk]
        sc_all = torch.matmul(k_all, q_all.t()) * scale  # [N, K_tot]

        is_d = (pi_p == 3).unsqueeze(-1)
        is_r = (pi_p == 4).unsqueeze(-1)
        m_dr = torch.cat([is_d.expand(-1, kd), is_r.expand(-1, kr)], dim=-1)

        # Shift-invariant detached per-row max (-1e9 avoids -inf - (-inf) NaNs when a pool is empty)
        sc_f = sc_all.float().masked_fill(~m_dr, -1e9)
        row_max = torch.full((B, k_tot), -1e9, dtype=torch.float32, device=dev)
        row_max.scatter_reduce_(
            0,
            b_p.unsqueeze(-1).expand(-1, k_tot),
            sc_f.detach(),
            reduce="amax",
            include_self=True,
        )
        exp_w = torch.exp((sc_f - row_max[b_p]).clamp(-60.0, 0.0)) * m_dr.to(torch.float32)
        denom = torch.zeros((B, k_tot), dtype=torch.float32, device=dev)
        denom.index_add_(0, b_p, exp_w)
        w = (exp_w / denom[b_p].clamp(min=1e-12)).to(dt)  # [N, K_tot]

        weighted = (w.unsqueeze(-1) * x_p.unsqueeze(1)).reshape(-1, k_tot * d)
        out_all = torch.zeros((B, k_tot * d), dtype=dt, device=dev)
        out_all.index_add_(0, b_p, weighted)
        out_all = out_all.view(B, k_tot, d)
        return out_all[:, :kd, :], out_all[:, kd:, :]

    def _compute_proto_csr(
        self,
        B: int,
        x_p: torch.Tensor | None,
        off3: int,
        off4: int,
        c3: int,
        c4: int,
        d_off: torch.Tensor | None,
        r_off: torch.Tensor | None,
        b_p: torch.Tensor,
        s_p: torch.Tensor,
        active_dr: torch.Tensor,
        dt: torch.dtype,
        dev: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-extra-sync prototype attention over `(pi, b, s)`-ordered `x_p` via Triton CSR or tight BMM."""
        assert self.proto_k is not None and self.proto_q_deck is not None and self.proto_q_relic is not None
        d = int(self.cfg.d_model)
        kd = int(self.proto_q_deck.shape[0])
        kr = int(self.proto_q_relic.shape[0])
        if x_p is None or (c3 + c4) == 0:
            return (
                torch.zeros((B, kd, d), dtype=dt, device=dev),
                torch.zeros((B, kr, d), dtype=dt, device=dev),
            )
        scale = float(self.proto_k.out_features) ** -0.5
        x_dr = x_p[off3:]
        k_dr = self.proto_k(x_dr).to(dt)
        if x_p.is_cuda and TRITON_AVAILABLE and d_off is not None and r_off is not None:
            if c3 > 0:
                scd = torch.matmul(k_dr[:c3], self.proto_q_deck.to(dt).t()) * scale
                out_d = triton_proto_csr_attn(x_dr[:c3], scd, d_off)
            else:
                out_d = torch.zeros((B, kd, d), dtype=dt, device=dev)
            if c4 > 0:
                scr = torch.matmul(k_dr[c3:], self.proto_q_relic.to(dt).t()) * scale
                out_r = triton_proto_csr_attn(x_dr[c3:], scr, r_off)
            else:
                out_r = torch.zeros((B, kr, d), dtype=dt, device=dev)
            return out_d, out_r

        def _tight_bmm_pool(
            x_sub: torch.Tensor,
            k_sub: torch.Tensor,
            b_sub: torch.Tensor,
            s_sub: torch.Tensor,
            valid_sub: torch.Tensor,
            q_param: torch.Tensor,
            k_cnt: int,
        ) -> torch.Tensor:
            if x_sub.shape[0] == 0:
                return torch.zeros((B, k_cnt, d), dtype=dt, device=dev)
            l_max = min(int(self.cfg.pool_cap), max(1, int(s_sub.max().item()) + 1))
            buf = torch.zeros((B, l_max, d), dtype=dt, device=dev)
            k_buf = torch.zeros((B, l_max, k_sub.shape[1]), dtype=dt, device=dev)
            buf[b_sub, s_sub] = x_sub
            k_buf[b_sub, s_sub] = k_sub
            vb = valid_sub[:, :l_max]
            sc = torch.matmul(k_buf, q_param.to(dt).t()) * scale
            sc = sc.masked_fill(~vb.unsqueeze(-1), -1e4)
            has_any = vb.any(dim=1, keepdim=True).to(dt).unsqueeze(-1)
            w = F.softmax(sc.float(), dim=1).to(dt) * has_any
            return torch.bmm(w.transpose(1, 2), buf)

        out_d = _tight_bmm_pool(
            x_dr[:c3],
            k_dr[:c3],
            b_p[off3:off4],
            s_p[off3:off4],
            active_dr[:, 0, :],
            self.proto_q_deck,
            kd,
        )
        out_r = _tight_bmm_pool(
            x_dr[c3:],
            k_dr[c3:],
            b_p[off4:],
            s_p[off4:],
            active_dr[:, 1, :],
            self.proto_q_relic,
            kr,
        )
        return out_d, out_r

    def _apply_proto_pool(
        self,
        p_mean: torch.Tensor,
        out_d: torch.Tensor,
        out_r: torch.Tensor,
        compute_proto_r: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply zero-init prototype residuals to Deck/Relic pool tokens and optional synergy keys."""
        assert self.proto_deck_out is not None and self.proto_relic_out is not None and self.proto_syn_p is not None
        B = p_mean.shape[0]
        dt = p_mean.dtype
        p_d_res = self.proto_deck_out(out_d.reshape(B, -1)).to(dt)
        p_r_res = self.proto_relic_out(out_r.reshape(B, -1)).to(dt)
        p_mean_new = torch.cat(
            [
                p_mean[:, :3, :],
                (p_mean[:, 3, :] + p_d_res).unsqueeze(1),
                (p_mean[:, 4, :] + p_r_res).unsqueeze(1),
            ],
            dim=1,
        )
        if not compute_proto_r:
            return p_mean_new, None
        protos = torch.cat([out_d, out_r], dim=1)  # [B, K_d + K_r, d]
        proto_r = self.proto_syn_p(protos).to(dt)  # [B, K_d + K_r, r]
        return p_mean_new, proto_r

    def _apply_asc_film(self, g: torch.Tensor, tok_feats: torch.Tensor) -> torch.Tensor:
        """Apply zero-drift 16-dim Ascension threshold FiLM modulation to global summary `g`."""
        if not self.use_asc_film or self.asc_film_mlp is None:
            return g
        asc_norm = tok_feats[:, 1, 16:17].float().clamp(0.0, 1.0)
        asc_lvl = asc_norm * 20.0
        thr = self.asc_thresholds.to(device=asc_lvl.device, dtype=torch.float32).unsqueeze(0)
        bits = (asc_lvl >= (thr - 0.5)).to(torch.float32)
        asc_x = torch.cat([asc_norm, bits], dim=-1).to(g.dtype)
        film = self.asc_film_mlp(asc_x).to(g.dtype)
        d_gamma, beta = film.chunk(2, dim=-1)
        return g * (1.0 + d_gamma) + beta

    def _compute_pw_core_delta(
        self,
        pw_ints: torch.Tensor,
        pw_feats: torch.Tensor,
        content_raw: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Project Power bindings onto `[B, N_CORE, d]`."""
        assert (
            self.pw_feat_proj is not None
            and self.bind_pw_in is not None
            and self.bind_pw_out is not None
        )
        n_core = int(self.cfg.n_core)
        vs = int(self.cfg.vocab_size)
        pw_owner = pw_ints[:, :, 0].long()
        pw_vid = pw_ints[:, :, 1].long().clamp(0, vs - 1)
        pw_valid = ((pw_owner > 0) & (pw_owner < n_core) & (pw_vid > 0)).to(dtype).unsqueeze(-1)
        pw_in = torch.cat(
            [
                self.id_emb(pw_vid).to(dtype),
                F.embedding(pw_vid, content_raw).to(dtype),
                self.pw_feat_proj(pw_feats.to(dtype)).to(dtype),
            ],
            dim=-1,
        )
        pw_msg = self.bind_pw_out(self.bind_pw_in(pw_in)).to(dtype) * pw_valid
        pw_scatter = F.one_hot(pw_owner.clamp(0, n_core - 1), num_classes=n_core).to(dtype).transpose(1, 2)
        return torch.bmm(pw_scatter, pw_msg)

    def _compute_mv_core_delta(
        self,
        mv_ints: torch.Tensor,
        mv_feats: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Project Monster move/forecast bindings onto `[B, N_CORE, d]`."""
        assert (
            self.mv_type_emb is not None
            and self.mv_feat_proj is not None
            and self.move_in is not None
            and self.move_out is not None
        )
        n_core = int(self.cfg.n_core)
        mv_owner = mv_ints[:, :, 0].long()
        mv_type = mv_ints[:, :, 1].long().clamp(0, MV_TYPE_VOCAB - 1)
        mv_valid = ((mv_owner > 0) & (mv_owner < n_core) & (mv_type > 0)).to(dtype).unsqueeze(-1)
        mv_in = torch.cat(
            [
                self.mv_type_emb(mv_type).to(dtype),
                self.mv_feat_proj(mv_feats.to(dtype)).to(dtype),
            ],
            dim=-1,
        )
        mv_msg = self.move_out(self.move_in(mv_in)).to(dtype) * mv_valid
        mv_scatter = F.one_hot(mv_owner.clamp(0, n_core - 1), num_classes=n_core).to(dtype).transpose(1, 2)
        return torch.bmm(mv_scatter, mv_msg)

    def _compute_pw_mv_core_delta_pair(
        self,
        pw_ints: torch.Tensor,
        pw_feats: torch.Tensor,
        mv_ints: torch.Tensor,
        mv_feats: torch.Tensor,
        content_raw: torch.Tensor,
    ) -> torch.Tensor:
        """Branch-free non-None Power/Move residual helper for `torch.compile`."""
        dtype = content_raw.dtype
        return self._compute_pw_core_delta(pw_ints, pw_feats, content_raw, dtype) + self._compute_mv_core_delta(
            mv_ints, mv_feats, dtype
        )

    def _compute_pw_mv_core_delta(
        self,
        pw_ints: torch.Tensor | None,
        pw_feats: torch.Tensor | None,
        mv_ints: torch.Tensor | None,
        mv_feats: torch.Tensor | None,
        content_raw: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Project Power bindings and Monster move/forecast bindings onto `[B, N_CORE, d]`."""
        if not self.use_pw_mv or (pw_ints is None and mv_ints is None):
            return None
        if pw_ints is not None and pw_feats is not None and mv_ints is not None and mv_feats is not None:
            return self._compute_pw_mv_core_delta_pair(
                pw_ints, pw_feats, mv_ints, mv_feats, content_raw.to(dtype)
            )
        ref = pw_ints if pw_ints is not None else mv_ints
        assert ref is not None
        delta = torch.zeros((ref.shape[0], int(self.cfg.n_core), int(self.cfg.d_model)), dtype=dtype, device=ref.device)
        if pw_ints is not None and pw_feats is not None:
            delta = delta + self._compute_pw_core_delta(pw_ints, pw_feats, content_raw, dtype)
        if mv_ints is not None and mv_feats is not None:
            delta = delta + self._compute_mv_core_delta(mv_ints, mv_feats, dtype)
        return delta

    def _eval_pw_mv_sparse(
        self,
        pw_ints: torch.Tensor | None,
        pw_feats: torch.Tensor | None,
        mv_ints: torch.Tensor | None,
        mv_feats: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Evaluate Power/Move residual on sparse CUDA/eager trunk paths (never inside CUDA Graph capture)."""
        if not self.use_pw_mv:
            return None
        content_raw = self.content_table.to(dtype)
        pw_mv_fn = (
            self._compiled_fns.get("pw_mv")
            if (
                pw_ints is not None
                and pw_feats is not None
                and mv_ints is not None
                and mv_feats is not None
                and pw_ints.is_cuda
                and (self.training or int(pw_ints.shape[0]) >= 128)
                and not torch.onnx.is_in_onnx_export()
            )
            else None
        )
        if pw_mv_fn is not None:
            return pw_mv_fn(pw_ints, pw_feats, mv_ints, mv_feats, content_raw)
        return self._compute_pw_mv_core_delta(pw_ints, pw_feats, mv_ints, mv_feats, content_raw, dtype)

    def encode_trunk(
        self,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        pool_counts: torch.Tensor,
        mode: torch.Tensor,
        decision_type: torch.Tensor,
        return_synergy_mem: bool = False,
        return_proto_r: bool = False,
        force_dense: bool = False,
        pw_ints: torch.Tensor | None = None,
        pw_feats: torch.Tensor | None = None,
        mv_ints: torch.Tensor | None = None,
        mv_feats: torch.Tensor | None = None,
    ) -> tuple[Any, ...]:
        """Encode ONLY public inputs -> `(e_core [B,36,d], h_core [B,36,d], g [B,d])` (plus optional synergy/proto)."""
        B = tok_ints.shape[0]
        vs = self.cfg.vocab_size
        d = self.cfg.d_model

        kind = tok_ints[:, :, 0].clamp(0, self.cfg.n_kinds - 1)
        ids = tok_ints[:, :, 1].clamp(0, vs - 1)
        aux = tok_ints[:, :, 3].clamp(0, vs - 1)

        dt = _work_dtype(tok_feats)
        content = self._content_table_emb(dt)
        slot_ids = torch.arange(self.cfg.n_core, device=tok_ints.device).unsqueeze(0)

        e_core = (
            self.kind_emb(kind).to(dt)
            + self.id_emb(ids).to(dt)
            + self.aux_emb(aux).to(dt)
            + self.slot_emb(slot_ids).to(dt)
            + self.feat_proj(tok_feats).to(dt)
            + F.embedding(ids, content)
        )
        e_core = self.core_norm(e_core)
        pw_mv_delta = self._compute_pw_mv_core_delta(
            pw_ints, pw_feats, mv_ints, mv_feats, self.content_table.to(dt), dt
        )
        if pw_mv_delta is not None:
            e_core = e_core + pw_mv_delta * (kind != 0).to(dt).unsqueeze(-1)

        # Pools: [B, 5, 48] -> [B, 5, d]
        p_ids = pool_ids.clamp(0, vs - 1)
        use_dense_pools = force_dense or torch.onnx.is_in_onnx_export() or self.use_synergy_attn or self.use_proto_pool
        proto_r: torch.Tensor | None = None
        if use_dense_pools:
            p_valid = (pool_ids > 0).to(dt).unsqueeze(-1)
            p_emb = (
                self.id_emb(p_ids).to(dt)
                + F.embedding(p_ids, content)
                + self.pool_feat_proj(pool_feats).to(dt)
            )
            p_emb = p_emb + self.bind_pool_out(F.gelu(self.bind_pool_in(p_emb))).to(dt)
            p_emb = p_emb * p_valid
            denom = p_valid.sum(dim=2).clamp(min=1.0)
            p_mean = p_emb.sum(dim=2) / denom
        else:
            p_emb = None
            p_valid = None
            active = pool_ids > 0
            p_sum = torch.zeros((B * self.cfg.n_pools, d), dtype=dt, device=pool_ids.device)
            b_p, pi_p, s_p = active.nonzero(as_tuple=True)
            if b_p.numel() > 0:
                nz_ids = p_ids[b_p, pi_p, s_p]
                nz_f = pool_feats[b_p, pi_p, s_p].to(dt)
                x_p = (
                    self.id_emb(nz_ids).to(dt)
                    + F.embedding(nz_ids, content)
                    + self.pool_feat_proj(nz_f).to(dt)
                ).to(dt)
                x_p = (x_p + self.bind_pool_out(F.gelu(self.bind_pool_in(x_p))).to(dt)).to(dt)
                p_sum.index_add_(0, b_p * self.cfg.n_pools + pi_p, x_p)
            p_mean = p_sum.view(B, self.cfg.n_pools, d) / active.to(dt).sum(dim=2).clamp(min=1.0).unsqueeze(-1)
        if self.use_synergy_attn and p_emb is not None and p_valid is not None:
            if self.synergy_scope == "deck_relic":
                pma_dr = self._apply_pma_residual(p_emb[:, 3:5, :, :], p_valid[:, 3:5, :, :], pool_start=3)
                p_mean = torch.cat([p_mean[:, :3, :], p_mean[:, 3:5, :] + pma_dr], dim=1)
            else:
                p_mean = p_mean + self._apply_pma_residual(p_emb, p_valid, pool_start=0)
        elif self.use_proto_pool and p_emb is not None and p_valid is not None:
            out_d, out_r = self._compute_proto_dense(p_emb, p_valid)
            p_mean, proto_r = self._apply_proto_pool(p_mean, out_d, out_r)
        p_tok = (
            p_mean
            + self.pool_emb.to(p_mean.dtype).unsqueeze(0)
            + torch.log1p(pool_counts.clamp(min=0.0)).to(p_mean.dtype).unsqueeze(-1)
            * self.pool_n.to(p_mean.dtype).unsqueeze(0)
        )
        p_tok = self.pool_norm(p_tok)

        seq = torch.cat([e_core, p_tok], dim=1)  # [B, 41, d]
        core_pad = kind == 0  # PAD token slots
        pool_pad = torch.zeros((B, self.cfg.n_pools), dtype=torch.bool, device=tok_ints.device)
        src_pad = torch.cat([core_pad, pool_pad], dim=1)
        tok_valid = ~src_pad
        attn_mask = tok_valid.unsqueeze(1).unsqueeze(2)

        x = seq
        for block in self.blocks:
            x = block(x, src_pad, attn_mask=attn_mask)
        H = self.final_norm(x)
        valid_f = tok_valid.to(H.dtype).unsqueeze(-1)
        g = (H * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        g = (
            g
            + self.dec_emb(decision_type.clamp(0, self.cfg.n_decisions - 1)).to(g.dtype)
            + self.mode_emb(mode.clamp(0, self.cfg.n_modes - 1)).to(g.dtype)
        )
        g = self._apply_asc_film(g, tok_feats)
        h_core = H[:, : self.cfg.n_core, :]
        if return_proto_r:
            return e_core, h_core, g, proto_r
        if return_synergy_mem:
            if self.use_synergy_attn and p_emb is not None and p_valid is not None:
                dr_emb = p_emb[:, 3:5, :, :].reshape(B, 2 * self.cfg.pool_cap, d).to(H.dtype)
                dr_val = (p_valid[:, 3:5, :, 0] > 0.5).reshape(B, 2 * self.cfg.pool_cap)
                syn_mem = torch.cat([H, dr_emb], dim=1)
                syn_valid = torch.cat([tok_valid, dr_val], dim=1)
            else:
                syn_mem = None
                syn_valid = None
            return e_core, h_core, g, syn_mem, syn_valid
        return e_core, h_core, g

    def _encode_trunk_packed(
        self,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        pool_counts: torch.Tensor,
        mode: torch.Tensor,
        decision_type: torch.Tensor,
        content: torch.Tensor | None = None,
        compute_proto_r: bool = True,
        pw_ints: torch.Tensor | None = None,
        pw_feats: torch.Tensor | None = None,
        mv_ints: torch.Tensor | None = None,
        mv_feats: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Pack active non-PAD core tokens into `[B, L_core + n_pools, d]` -> `(h_core_packed, c_pos, c_act, g, syn_mem, syn_valid, proto_r)`."""
        B = tok_ints.shape[0]
        d = self.cfg.d_model
        vs = self.cfg.vocab_size
        dev = tok_ints.device
        dt = _work_dtype(tok_feats)
        if content is None:
            content = self._content_table_emb(dt)

        kind = tok_ints[:, :, 0].clamp(0, self.cfg.n_kinds - 1)
        c_act = kind != 0
        c_cnt = c_act.sum(dim=1)
        p_ids = pool_ids.clamp(0, vs - 1)
        active_p = pool_ids > 0
        if self.use_proto_pool:
            cnts_pool = active_p.sum(dim=(0, 2), dtype=torch.int64)
            meta_vals = torch.cat([c_cnt.max().view(1), cnts_pool]).tolist()
            L_raw = max(1, int(meta_vals[0]))
            c0, c1, c2, c3, c4 = (int(v) for v in meta_vals[1:])
        else:
            L_raw = max(1, int(c_cnt.max().item()))
            c0 = c1 = c2 = c3 = c4 = 0
        if self._use_static_buckets:
            L_core = 16 if L_raw <= 16 else (24 if L_raw <= 24 else self.cfg.n_core)
        else:
            L_core = L_raw
        L_tot = L_core + self.cfg.n_pools

        seq = torch.zeros((B, L_tot, d), dtype=dt, device=dev)
        c_pos = c_act.cumsum(dim=1) - 1
        b_c, s_c = c_act.nonzero(as_tuple=True)
        core_embed_fn = self._compiled_fns.get("core_embed") if (tok_ints.is_cuda and not torch.onnx.is_in_onnx_export()) else None
        pool_bind_fn = self._compiled_fns.get("pool_bind") if (pool_ids.is_cuda and not torch.onnx.is_in_onnx_export()) else None
        if b_c.numel() > 0:
            nz_k = kind[b_c, s_c]
            nz_id = tok_ints[b_c, s_c, 1].clamp(0, vs - 1)
            nz_aux = tok_ints[b_c, s_c, 3].clamp(0, vs - 1)
            nz_tf = tok_feats[b_c, s_c].to(dt)
            if core_embed_fn is not None:
                e_act = core_embed_fn(nz_k, nz_id, nz_aux, s_c, nz_tf, content)
            else:
                e_act = (
                    self.kind_emb(nz_k).to(dt)
                    + self.id_emb(nz_id).to(dt)
                    + self.aux_emb(nz_aux).to(dt)
                    + self.slot_emb(s_c).to(dt)
                    + self.feat_proj(nz_tf).to(dt)
                    + F.embedding(nz_id, content)
                ).to(dt)
                e_act = self.core_norm(e_act).to(dt)
            pw_mv_delta = self._eval_pw_mv_sparse(pw_ints, pw_feats, mv_ints, mv_feats, dt)
            if pw_mv_delta is not None:
                e_act = e_act + pw_mv_delta[b_c, s_c]
            seq[b_c, c_pos[b_c, s_c]] = e_act

        # Pools: [B, 5, 48] -> [B, 5, d]
        proto_r: torch.Tensor | None = None
        if self.use_synergy_attn:
            p_sum = torch.zeros((B * self.cfg.n_pools, d), dtype=dt, device=dev)
            b_p, pi_p, s_p = active_p.nonzero(as_tuple=True)
            p_dense: torch.Tensor | None = None
            p_valid_dense: torch.Tensor | None = None
            p_dr_dense: torch.Tensor | None = None
            p_dr_valid: torch.Tensor | None = None
            l_p = 1
            l_p_dr = 1
            if b_p.numel() > 0:
                nz_pid = p_ids[b_p, pi_p, s_p]
                nz_pf = pool_feats[b_p, pi_p, s_p].to(dt)
                if pool_bind_fn is not None:
                    x_p = pool_bind_fn(nz_pid, nz_pf, content)
                else:
                    x_p = (
                        self.id_emb(nz_pid).to(dt)
                        + F.embedding(nz_pid, content)
                        + self.pool_feat_proj(nz_pf).to(dt)
                    ).to(dt)
                    x_p = (x_p + self.bind_pool_out(F.gelu(self.bind_pool_in(x_p))).to(dt)).to(dt)
                p_sum.index_add_(0, b_p * self.cfg.n_pools + pi_p, x_p)
                if self.synergy_scope == "deck_relic":
                    dr_sel = pi_p >= 3
                    b_dr = b_p[dr_sel]
                    if b_dr.numel() > 0:
                        pi_dr = pi_p[dr_sel] - 3
                        s_dr = s_p[dr_sel]
                        l_p_dr = min(self.cfg.pool_cap, max(1, int(s_dr.max().item()) + 1))
                        p_dr_dense = torch.zeros((B, 2, l_p_dr, d), dtype=dt, device=dev)
                        p_dr_dense[b_dr, pi_dr, s_dr] = x_p[dr_sel]
                        p_dr_valid = active_p[:, 3:5, :l_p_dr].to(dt).unsqueeze(-1)
                    else:
                        p_dr_dense = torch.zeros((B, 2, 1, d), dtype=dt, device=dev)
                        p_dr_valid = torch.zeros((B, 2, 1, 1), dtype=dt, device=dev)
                else:
                    l_p = min(self.cfg.pool_cap, max(1, int(s_p.max().item()) + 1))
                    p_dense = torch.zeros((B, self.cfg.n_pools, l_p, d), dtype=dt, device=dev)
                    p_dense[b_p, pi_p, s_p] = x_p
                    p_valid_dense = active_p[:, :, :l_p].to(dt).unsqueeze(-1)
            else:
                if self.synergy_scope == "deck_relic":
                    p_dr_dense = torch.zeros((B, 2, 1, d), dtype=dt, device=dev)
                    p_dr_valid = torch.zeros((B, 2, 1, 1), dtype=dt, device=dev)
                else:
                    p_dense = torch.zeros((B, self.cfg.n_pools, 1, d), dtype=dt, device=dev)
                    p_valid_dense = torch.zeros((B, self.cfg.n_pools, 1, 1), dtype=dt, device=dev)
            denom = active_p.to(dt).sum(dim=2).clamp(min=1.0).unsqueeze(-1)
            p_mean = p_sum.view(B, self.cfg.n_pools, d) / denom
            if self.synergy_scope == "deck_relic" and p_dr_dense is not None and p_dr_valid is not None:
                pma_dr = self._apply_pma_residual(p_dr_dense, p_dr_valid, pool_start=3)
                p_mean = torch.cat([p_mean[:, :3, :], p_mean[:, 3:5, :] + pma_dr], dim=1)
            elif p_dense is not None and p_valid_dense is not None:
                p_mean = p_mean + self._apply_pma_residual(p_dense, p_valid_dense, pool_start=0)
        else:
            p_dr_dense = None
            p_dr_valid = None
            p_dense = None
            p_valid_dense = None
            l_p = 1
            l_p_dr = 1
            pi_p, b_p, s_p = active_p.permute(1, 0, 2).nonzero(as_tuple=True)
            x_p_saved: torch.Tensor | None = None
            pool_off: torch.Tensor | None = None
            use_triton_pools = bool(pool_ids.is_cuda and TRITON_AVAILABLE)
            if b_p.numel() > 0:
                nz_pid = p_ids[b_p, pi_p, s_p]
                nz_pf = pool_feats[b_p, pi_p, s_p].to(dt)
                if pool_bind_fn is not None:
                    x_p = pool_bind_fn(nz_pid, nz_pf, content)
                else:
                    x_p = (
                        self.id_emb(nz_pid).to(dt)
                        + F.embedding(nz_pid, content)
                        + self.pool_feat_proj(nz_pf).to(dt)
                    ).to(dt)
                    x_p = (x_p + self.bind_pool_out(F.gelu(self.bind_pool_in(x_p))).to(dt)).to(dt)
                if use_triton_pools:
                    pool_off = torch.zeros((self.cfg.n_pools * B + 1,), dtype=torch.int64, device=dev)
                    pb_cnt = active_p.permute(1, 0, 2).sum(dim=2, dtype=torch.int64).reshape(-1)
                    torch.cumsum(pb_cnt, dim=0, out=pool_off[1:])
                    p_mean = triton_pool_csr_mean(x_p, pool_off, B, self.cfg.n_pools)
                else:
                    p_sum = torch.zeros((B * self.cfg.n_pools, d), dtype=dt, device=dev)
                    p_sum.index_add_(0, b_p * self.cfg.n_pools + pi_p, x_p)
                    denom = active_p.to(dt).sum(dim=2).clamp(min=1.0).unsqueeze(-1)
                    p_mean = p_sum.view(B, self.cfg.n_pools, d) / denom
                if self.use_proto_pool:
                    x_p_saved = x_p
            else:
                p_mean = torch.zeros((B, self.cfg.n_pools, d), dtype=dt, device=dev)
            if self.use_proto_pool:
                off3 = c0 + c1 + c2
                off4 = off3 + c3
                d_off = (pool_off[3 * B : 4 * B + 1] - off3) if pool_off is not None else None
                r_off = (pool_off[4 * B : 5 * B + 1] - off4) if pool_off is not None else None
                out_d, out_r = self._compute_proto_csr(
                    B, x_p_saved, off3, off4, c3, c4, d_off, r_off, b_p, s_p, active_p[:, 3:5, :], dt, dev
                )
                p_mean, proto_r = self._apply_proto_pool(p_mean, out_d, out_r, compute_proto_r=compute_proto_r)
        p_tok = (
            p_mean
            + self.pool_emb.to(dt).unsqueeze(0)
            + torch.log1p(pool_counts.clamp(min=0.0)).to(dt).unsqueeze(-1) * self.pool_n.to(dt).unsqueeze(0)
        )
        seq[:, L_core:, :] = self.pool_norm(p_tok).to(dt)

        core_valid = torch.arange(L_core, device=dev).unsqueeze(0) < c_cnt.unsqueeze(1)
        pool_valid = torch.ones((B, self.cfg.n_pools), dtype=torch.bool, device=dev)
        tok_valid = torch.cat([core_valid, pool_valid], dim=1)
        src_pad = ~tok_valid
        attn_mask = tok_valid.unsqueeze(1).unsqueeze(2)

        blocks_fn = self._compiled_fns.get("blocks")
        can_use_compiled = (
            blocks_fn is not None
            and seq.is_cuda
            and not torch.onnx.is_in_onnx_export()
            and (self.training or int(B) >= 128)
        )
        if can_use_compiled:
            H = blocks_fn(seq, src_pad, attn_mask)
        else:
            H = self._run_blocks_and_norm(seq, src_pad, attn_mask)
        valid_f = tok_valid.to(H.dtype).unsqueeze(-1)
        g = (H * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        g = (
            g
            + self.dec_emb(decision_type.clamp(0, self.cfg.n_decisions - 1)).to(g.dtype)
            + self.mode_emb(mode.clamp(0, self.cfg.n_modes - 1)).to(g.dtype)
        )
        g = self._apply_asc_film(g, tok_feats)
        syn_mem: torch.Tensor | None = None
        syn_valid: torch.Tensor | None = None
        if self.use_synergy_attn:
            if self.synergy_scope == "deck_relic" and p_dr_dense is not None and p_dr_valid is not None:
                dr_emb = p_dr_dense.reshape(B, 2 * l_p_dr, d).to(H.dtype)
                dr_val = (p_dr_valid[:, :, :, 0] > 0.5).reshape(B, 2 * l_p_dr)
                syn_mem = torch.cat([H, dr_emb], dim=1)
                syn_valid = torch.cat([tok_valid, dr_val], dim=1)
            elif p_dense is not None and p_valid_dense is not None:
                dr_emb = p_dense[:, 3:5, :, :].reshape(B, 2 * l_p, d).to(H.dtype)
                dr_val = (p_valid_dense[:, 3:5, :, 0] > 0.5).reshape(B, 2 * l_p)
                syn_mem = torch.cat([H, dr_emb], dim=1)
                syn_valid = torch.cat([tok_valid, dr_val], dim=1)
        return H[:, :L_core, :].contiguous(), c_pos, c_act, g, syn_mem, syn_valid, proto_r

    def _encode_trunk_jagged(
        self,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        pool_counts: torch.Tensor,
        mode: torch.Tensor,
        decision_type: torch.Tensor,
        content: torch.Tensor | None = None,
        compute_proto_r: bool = True,
        pw_ints: torch.Tensor | None = None,
        pw_feats: torch.Tensor | None = None,
        mv_ints: torch.Tensor | None = None,
        mv_feats: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Zero-padding Jagged FlashAttention-2 trunk -> `(H_flat [N_tot, d], core_base [B], c_pos [B,36], c_act [B,36], g [B,d], proto_r)`."""
        B = tok_ints.shape[0]
        d = self.cfg.d_model
        H_heads = self.cfg.n_heads
        hd = d // H_heads
        vs = self.cfg.vocab_size
        dev = tok_ints.device
        dt = _work_dtype(tok_feats)
        if content is None:
            content = self._content_table_emb(dt)

        kind = tok_ints[:, :, 0].clamp(0, self.cfg.n_kinds - 1)
        c_act = kind != 0
        c_cnt = c_act.sum(dim=1, dtype=torch.int64)
        c_pos = c_act.cumsum(dim=1, dtype=torch.int64) - 1

        n_pools = self.cfg.n_pools
        tot_len = c_cnt + n_pools
        offsets = torch.zeros((B + 1,), dtype=torch.int64, device=dev)
        torch.cumsum(tot_len, dim=0, out=offsets[1:])
        core_base = offsets[:-1]
        p_ids = pool_ids.clamp(0, vs - 1)
        active_p = pool_ids > 0
        if self.use_proto_pool:
            cnts_pool = active_p.sum(dim=(0, 2), dtype=torch.int64)
            meta_vals = torch.cat([offsets[-1].view(1), cnts_pool]).tolist()
            n_tot = int(meta_vals[0])
            c0, c1, c2, c3, c4 = (int(v) for v in meta_vals[1:])
        else:
            n_tot = int(offsets[-1].item())
            c0 = c1 = c2 = c3 = c4 = 0

        x_flat = torch.empty((n_tot, d), dtype=dt, device=dev)
        row_ids = torch.empty((n_tot,), dtype=torch.int64, device=dev)
        core_embed_fn = self._compiled_fns.get("core_embed") if (tok_ints.is_cuda and not torch.onnx.is_in_onnx_export()) else None
        pool_bind_fn = self._compiled_fns.get("pool_bind") if (pool_ids.is_cuda and not torch.onnx.is_in_onnx_export()) else None

        b_c, s_c = c_act.nonzero(as_tuple=True)
        if b_c.numel() > 0:
            nz_k = kind[b_c, s_c]
            nz_id = tok_ints[b_c, s_c, 1].clamp(0, vs - 1)
            nz_aux = tok_ints[b_c, s_c, 3].clamp(0, vs - 1)
            nz_tf = tok_feats[b_c, s_c].to(dt)
            if core_embed_fn is not None:
                e_act = core_embed_fn(nz_k, nz_id, nz_aux, s_c, nz_tf, content)
            else:
                e_act = (
                    self.kind_emb(nz_k).to(dt)
                    + self.id_emb(nz_id).to(dt)
                    + self.aux_emb(nz_aux).to(dt)
                    + self.slot_emb(s_c).to(dt)
                    + self.feat_proj(nz_tf).to(dt)
                    + F.embedding(nz_id, content)
                ).to(dt)
                e_act = self.core_norm(e_act).to(dt)
            pw_mv_delta = self._eval_pw_mv_sparse(pw_ints, pw_feats, mv_ints, mv_feats, dt)
            if pw_mv_delta is not None:
                e_act = e_act + pw_mv_delta[b_c, s_c]
            dst_c = core_base[b_c] + c_pos[b_c, s_c]
            x_flat[dst_c] = e_act
            row_ids[dst_c] = b_c

        pi_p, b_p, s_p = active_p.permute(1, 0, 2).nonzero(as_tuple=True)
        x_p_saved: torch.Tensor | None = None
        pool_off: torch.Tensor | None = None
        proto_r: torch.Tensor | None = None
        use_triton_pools = bool(pool_ids.is_cuda and TRITON_AVAILABLE)
        if b_p.numel() > 0:
            nz_pid = p_ids[b_p, pi_p, s_p]
            nz_pf = pool_feats[b_p, pi_p, s_p].to(dt)
            if pool_bind_fn is not None:
                x_p = pool_bind_fn(nz_pid, nz_pf, content)
            else:
                x_p = (
                    self.id_emb(nz_pid).to(dt)
                    + F.embedding(nz_pid, content)
                    + self.pool_feat_proj(nz_pf).to(dt)
                ).to(dt)
                x_p = (x_p + self.bind_pool_out(F.gelu(self.bind_pool_in(x_p))).to(dt)).to(dt)
            if use_triton_pools:
                pool_off = torch.zeros((n_pools * B + 1,), dtype=torch.int64, device=dev)
                pb_cnt = active_p.permute(1, 0, 2).sum(dim=2, dtype=torch.int64).reshape(-1)
                torch.cumsum(pb_cnt, dim=0, out=pool_off[1:])
                p_mean = triton_pool_csr_mean(x_p, pool_off, B, n_pools)
            else:
                p_sum = torch.zeros((B * n_pools, d), dtype=dt, device=dev)
                p_sum.index_add_(0, b_p * n_pools + pi_p, x_p)
                denom = active_p.to(dt).sum(dim=2).clamp(min=1.0).unsqueeze(-1)
                p_mean = p_sum.view(B, n_pools, d) / denom
            if self.use_proto_pool:
                x_p_saved = x_p
        else:
            p_mean = torch.zeros((B, n_pools, d), dtype=dt, device=dev)
        if self.use_proto_pool:
            off3 = c0 + c1 + c2
            off4 = off3 + c3
            d_off = (pool_off[3 * B : 4 * B + 1] - off3) if pool_off is not None else None
            r_off = (pool_off[4 * B : 5 * B + 1] - off4) if pool_off is not None else None
            out_d, out_r = self._compute_proto_csr(
                B, x_p_saved, off3, off4, c3, c4, d_off, r_off, b_p, s_p, active_p[:, 3:5, :], dt, dev
            )
            p_mean, proto_r = self._apply_proto_pool(p_mean, out_d, out_r, compute_proto_r=compute_proto_r)
        p_tok = (
            p_mean
            + self.pool_emb.to(dt).unsqueeze(0)
            + torch.log1p(pool_counts.clamp(min=0.0)).to(dt).unsqueeze(-1) * self.pool_n.to(dt).unsqueeze(0)
        )
        p_tok = self.pool_norm(p_tok).to(dt)

        p_offs = torch.arange(n_pools, device=dev, dtype=torch.int64).unsqueeze(0)
        dst_p = ((core_base + c_cnt).unsqueeze(1) + p_offs).reshape(-1)
        x_flat[dst_p] = p_tok.reshape(B * n_pools, d)
        row_ids[dst_p] = torch.arange(B, device=dev, dtype=torch.int64).unsqueeze(1).expand(B, n_pools).reshape(-1)

        pre_fn = self._compiled_fns.get("jagged_pre") or _jagged_pre_fn
        post_fn = self._compiled_fns.get("jagged_post") or _jagged_post_fn
        final_fn = self._compiled_fns.get("jagged_final") or _jagged_final_fn
        max_seqlen = int(self.cfg.n_core + n_pools)

        xv = x_flat
        for blk in self.blocks:
            qkv = pre_fn(xv, blk.norm1.weight, blk.norm1.eps_val, blk.attn.in_proj_weight, blk.attn.in_proj_bias)
            q_v, k_v, v_v = qkv.chunk(3, dim=-1)
            q_j = torch.nested.nested_tensor_from_jagged(
                q_v.reshape(-1, H_heads, hd), offsets=offsets, min_seqlen=n_pools, max_seqlen=max_seqlen
            ).transpose(1, 2)
            k_j = torch.nested.nested_tensor_from_jagged(
                k_v.reshape(-1, H_heads, hd), offsets=offsets, min_seqlen=n_pools, max_seqlen=max_seqlen
            ).transpose(1, 2)
            v_j = torch.nested.nested_tensor_from_jagged(
                v_v.reshape(-1, H_heads, hd), offsets=offsets, min_seqlen=n_pools, max_seqlen=max_seqlen
            ).transpose(1, 2)
            y_j = F.scaled_dot_product_attention(q_j, k_j, v_j, dropout_p=0.0, is_causal=False)
            yv = y_j.transpose(1, 2).values().reshape(-1, d)
            xv = post_fn(
                xv,
                yv,
                blk.attn.out_proj.weight,
                blk.attn.out_proj.bias,
                blk.norm2.weight,
                blk.norm2.eps_val,
                blk.fc1.weight,
                blk.fc1.bias,
                blk.fc2.weight,
                blk.fc2.bias,
            )
        H_flat = final_fn(xv, self.final_norm.weight, self.final_norm.eps_val)

        g_sum = torch.zeros((B, d), dtype=H_flat.dtype, device=dev)
        g_sum.index_add_(0, row_ids, H_flat)
        g = g_sum / tot_len.to(H_flat.dtype).unsqueeze(-1)
        g = (
            g
            + self.dec_emb(decision_type.clamp(0, self.cfg.n_decisions - 1)).to(g.dtype)
            + self.mode_emb(mode.clamp(0, self.cfg.n_modes - 1)).to(g.dtype)
        )
        g = self._apply_asc_film(g, tok_feats)
        return H_flat, core_base, c_pos, c_act, g, proto_r

    def _apply_cand_cross_dense(
        self,
        act_e: torch.Tensor,
        syn_mem: torch.Tensor,
        syn_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Dense candidate-to-entity synergy cross-attention `[B, C, d]` over `[B, M, d]`."""
        assert (
            self.cand_cross_q is not None
            and self.cand_cross_k is not None
            and self.cand_cross_v is not None
            and self.cand_cross_out is not None
        )
        dt = act_e.dtype
        d = self.cfg.d_model
        q = self.cand_cross_q(act_e).to(dt)  # [B, C, d]
        k = self.cand_cross_k(syn_mem.to(dt)).to(dt)  # [B, M, d]
        v = self.cand_cross_v(syn_mem.to(dt)).to(dt)  # [B, M, d]
        scores = torch.matmul(q, k.transpose(-1, -2)) * (float(d) ** -0.5)  # [B, C, M]
        scores = scores.masked_fill(~syn_valid.unsqueeze(1), -1e4)
        attn = F.softmax(scores.float(), dim=-1).to(dt)
        ctx = torch.matmul(attn, v)  # [B, C, d]
        return act_e + self.cand_cross_out(F.gelu(ctx)).to(dt)

    def _apply_cand_cross_packed(
        self,
        act_e: torch.Tensor,
        b_idx: torch.Tensor,
        c_idx: torch.Tensor,
        valid: torch.Tensor,
        syn_mem: torch.Tensor,
        syn_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Packed valid-only candidate-to-entity synergy cross-attention (bit-exact with dense)."""
        assert (
            self.cand_cross_q is not None
            and self.cand_cross_k is not None
            and self.cand_cross_v is not None
            and self.cand_cross_out is not None
        )
        B = syn_mem.shape[0]
        dt = act_e.dtype
        d = self.cfg.d_model
        c_pos = valid.cumsum(dim=1) - 1
        c_pack = max(1, int(valid.sum(dim=1).max().item()))
        q_flat = self.cand_cross_q(act_e).to(dt)
        q_pack = torch.zeros((B, c_pack, d), dtype=dt, device=act_e.device)
        p_idx = c_pos[b_idx, c_idx]
        q_pack[b_idx, p_idx] = q_flat
        k = self.cand_cross_k(syn_mem.to(dt)).to(dt)  # [B, M, d]
        v = self.cand_cross_v(syn_mem.to(dt)).to(dt)  # [B, M, d]
        if self.cfg.use_sdpa and not torch.onnx.is_in_onnx_export():
            attn_bias = torch.zeros((B, 1, 1, syn_mem.shape[1]), dtype=dt, device=act_e.device)
            attn_bias = attn_bias.masked_fill(~syn_valid.unsqueeze(1).unsqueeze(2), float("-inf"))
            ctx_pack = F.scaled_dot_product_attention(
                q_pack.unsqueeze(1),
                k.unsqueeze(1),
                v.unsqueeze(1),
                attn_mask=attn_bias,
                dropout_p=0.0,
                is_causal=False,
            ).squeeze(1)
        else:
            scores = torch.matmul(q_pack, k.transpose(-1, -2)) * (float(d) ** -0.5)  # [B, C_pack, M]
            scores = scores.masked_fill(~syn_valid.unsqueeze(1), -1e4)
            attn = F.softmax(scores.float(), dim=-1).to(dt)
            ctx_pack = torch.matmul(attn, v)  # [B, C_pack, d]
        ctx = ctx_pack[b_idx, p_idx]
        return act_e + self.cand_cross_out(F.gelu(ctx)).to(dt)

    def _cand_score_merged(
        self,
        zc: torch.Tensor,
        is_m: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Score merged combat + macro candidates for compiled execution."""
        dt = zc.dtype
        sc_cb = self.cand_mlp_combat(zc).squeeze(-1).to(dt)
        sc_mc = self.cand_mlp_macro(zc).squeeze(-1).to(dt)
        if self.fh_pred is not None and self.fh_res is not None:
            fh_c = self.fh_pred(zc.detach() if self.cfg.fh_detach else zc).to(dt)
            sc_cb = sc_cb + self.fh_res(fh_c.detach()).squeeze(-1).to(dt)
            sc = torch.where(is_m, sc_mc, sc_cb)
            fh_out = torch.where(is_m.unsqueeze(-1), torch.zeros_like(fh_c), fh_c)
            return sc, fh_out
        return torch.where(is_m, sc_mc, sc_cb), None

    def _score_candidates_packed(
        self,
        h_core_packed: torch.Tensor,
        c_pos: torch.Tensor,
        c_act: torch.Tensor,
        g: torch.Tensor,
        cand_refs: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_mask: torch.Tensor,
        decision_type: torch.Tensor,
        syn_mem: torch.Tensor | None = None,
        syn_valid: torch.Tensor | None = None,
        content: torch.Tensor | None = None,
        core_base: torch.Tensor | None = None,
        proto_r: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Score valid `[B, 76]` candidates from packed `[B, L_core, d]` or jagged `[N_tot, d]` via `F.embedding`."""
        B, C, _ = cand_refs.shape
        d = self.cfg.d_model
        vs = self.cfg.vocab_size
        dt = _work_dtype(h_core_packed)

        logits = torch.full((B, C), -1e9, dtype=dt, device=h_core_packed.device)
        has_fh = self.fh_pred is not None and self.fh_res is not None
        fh = torch.zeros((B, C, self.cfg.fh_dims), dtype=dt, device=h_core_packed.device) if has_fh else None

        valid = cand_mask >= 0.5
        merged_ok = (not self.use_synergy_attn) and (not torch.onnx.is_in_onnx_export())
        cand_fn = self._compiled_fns.get("cand_score") if merged_ok else None
        if merged_ok:
            b_idx, c_idx = valid.nonzero(as_tuple=True)
            if b_idx.numel() > 0:
                refs = cand_refs[b_idx, c_idx]
                feats = cand_feats[b_idx, c_idx].to(dt)
                ref_a = refs[:, 1]
                ref_b = refs[:, 2]
                ra_cl = ref_a.clamp(0, self.cfg.n_core - 1).long()
                rb_cl = ref_b.clamp(0, self.cfg.n_core - 1).long()
                ra_ok = (ref_a >= 0) & c_act[b_idx, ra_cl]
                rb_ok = (ref_b >= 0) & c_act[b_idx, rb_cl]
                if core_base is not None:
                    H_flat = h_core_packed.to(dt)
                    n_tot = int(H_flat.shape[0])
                    idx_a = (core_base[b_idx] + c_pos[b_idx, ra_cl].clamp(min=0)).clamp(0, max(0, n_tot - 1))
                    idx_b = (core_base[b_idx] + c_pos[b_idx, rb_cl].clamp(min=0)).clamp(0, max(0, n_tot - 1))
                else:
                    L_core = h_core_packed.shape[1]
                    pa = c_pos[b_idx, ra_cl].clamp(0, L_core - 1)
                    pb = c_pos[b_idx, rb_cl].clamp(0, L_core - 1)
                    H_flat = h_core_packed.reshape(B * L_core, d).to(dt)
                    idx_a = b_idx * L_core + pa
                    idx_b = b_idx * L_core + pb
                zero_r = self.none_ref.to(dt).unsqueeze(0).expand(b_idx.numel(), -1)
                ha = torch.where(ra_ok.unsqueeze(-1), F.embedding(idx_a, H_flat), zero_r)
                hb = torch.where(rb_ok.unsqueeze(-1), F.embedding(idx_b, H_flat), zero_r)

                c_act_id = refs[:, 0].clamp(0, C - 1)
                c_ent_id = refs[:, 3].clamp(0, vs - 1)
                if content is None:
                    content = self._content_table_emb(dt)
                act_e = (
                    self.act_emb(c_act_id).to(dt)
                    + self.cand_id_emb(c_ent_id).to(dt)
                    + F.embedding(c_ent_id, content)
                    + self.cand_feat_proj(feats).to(dt)
                )
                zc = torch.cat([ha, hb, act_e, F.embedding(b_idx, g.to(dt))], dim=-1)
                is_m = self._is_macro_decision(decision_type)[b_idx]
                sc, fh_out = (
                    cand_fn(zc, is_m)
                    if (cand_fn is not None and zc.is_cuda)
                    else self._cand_score_merged(zc, is_m)
                )
                if self.use_proto_pool and proto_r is not None and self.proto_syn_c is not None and self.proto_syn_out is not None:
                    cand_r = self.proto_syn_c(act_e).to(dt)  # [N_val, r]
                    syn_k = (proto_r[b_idx].to(dt) * cand_r.unsqueeze(1)).sum(dim=-1) * (float(self.proto_syn_c.out_features) ** -0.5)
                    syn_sc = self.proto_syn_out(syn_k).squeeze(-1).to(dt)
                    sc = sc + torch.where(is_m, syn_sc, torch.zeros_like(syn_sc))
                logits[b_idx, c_idx] = sc
                if fh is not None and fh_out is not None:
                    fh[b_idx, c_idx] = fh_out
            return logits, fh

        is_m_2d = self._is_macro_decision(decision_type).unsqueeze(1)
        cb_b, cb_c = (valid & ~is_m_2d).nonzero(as_tuple=True)
        mc_b, mc_c = (valid & is_m_2d).nonzero(as_tuple=True)
        n_cb = cb_b.numel()
        n_mc = mc_b.numel()
        if n_cb + n_mc > 0:
            b_idx = torch.cat([cb_b, mc_b], dim=0)
            c_idx = torch.cat([cb_c, mc_c], dim=0)
            refs = cand_refs[b_idx, c_idx]
            feats = cand_feats[b_idx, c_idx].to(dt)
            ref_a = refs[:, 1]
            ref_b = refs[:, 2]
            ra_cl = ref_a.clamp(0, self.cfg.n_core - 1).long()
            rb_cl = ref_b.clamp(0, self.cfg.n_core - 1).long()
            ra_ok = (ref_a >= 0) & c_act[b_idx, ra_cl]
            rb_ok = (ref_b >= 0) & c_act[b_idx, rb_cl]
            if core_base is not None:
                H_flat = h_core_packed.to(dt)
                n_tot = int(H_flat.shape[0])
                idx_a = (core_base[b_idx] + c_pos[b_idx, ra_cl].clamp(min=0)).clamp(0, max(0, n_tot - 1))
                idx_b = (core_base[b_idx] + c_pos[b_idx, rb_cl].clamp(min=0)).clamp(0, max(0, n_tot - 1))
            else:
                L_core = h_core_packed.shape[1]
                pa = c_pos[b_idx, ra_cl].clamp(0, L_core - 1)
                pb = c_pos[b_idx, rb_cl].clamp(0, L_core - 1)
                H_flat = h_core_packed.reshape(B * L_core, d).to(dt)
                idx_a = b_idx * L_core + pa
                idx_b = b_idx * L_core + pb
            zero_r = self.none_ref.to(dt).unsqueeze(0).expand(b_idx.numel(), -1)
            ha = torch.where(ra_ok.unsqueeze(-1), F.embedding(idx_a, H_flat), zero_r)
            hb = torch.where(rb_ok.unsqueeze(-1), F.embedding(idx_b, H_flat), zero_r)

            c_act_id = refs[:, 0].clamp(0, C - 1)
            c_ent_id = refs[:, 3].clamp(0, vs - 1)
            if content is None:
                content = self._content_table_emb(dt)
            act_e = (
                self.act_emb(c_act_id).to(dt)
                + self.cand_id_emb(c_ent_id).to(dt)
                + F.embedding(c_ent_id, content)
                + self.cand_feat_proj(feats).to(dt)
            )
            if self.use_synergy_attn and syn_mem is not None and syn_valid is not None:
                act_e = self._apply_cand_cross_packed(act_e, b_idx, c_idx, valid, syn_mem, syn_valid)
            zc = torch.cat([ha, hb, act_e, F.embedding(b_idx, g.to(dt))], dim=-1)
            if n_cb > 0:
                zc_c = zc[:n_cb]
                sc = self.cand_mlp_combat(zc_c).squeeze(-1).to(dt)
                if has_fh and self.fh_pred is not None and self.fh_res is not None and fh is not None:
                    fh_c = self.fh_pred(zc_c.detach() if self.cfg.fh_detach else zc_c).to(dt)
                    sc = sc + self.fh_res(fh_c.detach()).squeeze(-1).to(dt)
                    fh[cb_b, cb_c] = fh_c
                logits[cb_b, cb_c] = sc
            if n_mc > 0:
                sc_mc = self.cand_mlp_macro(zc[n_cb:]).squeeze(-1).to(dt)
                if self.use_proto_pool and proto_r is not None and self.proto_syn_c is not None and self.proto_syn_out is not None:
                    cand_r = self.proto_syn_c(act_e[n_cb:]).to(dt)  # [n_mc, r]
                    syn_k = (proto_r[mc_b].to(dt) * cand_r.unsqueeze(1)).sum(dim=-1) * (float(self.proto_syn_c.out_features) ** -0.5)
                    sc_mc = sc_mc + self.proto_syn_out(syn_k).squeeze(-1).to(dt)
                logits[mc_b, mc_c] = sc_mc
        return logits, fh

    @staticmethod
    def _is_macro_decision(decision_type: torch.Tensor) -> torch.Tensor:
        # Decision 0 = combat play, Decision 8 = combat secondary card selection
        return (decision_type != 0) & (decision_type != 8)

    def score_candidates(
        self,
        h_core: torch.Tensor,
        g: torch.Tensor,
        cand_refs: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_mask: torch.Tensor,
        decision_type: torch.Tensor,
        core_active: torch.Tensor | None = None,
        syn_mem: torch.Tensor | None = None,
        syn_valid: torch.Tensor | None = None,
        force_dense: bool = False,
        proto_r: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Score `[B, 76]` candidates without any privileged dependency."""
        B, C, _ = cand_refs.shape
        d = self.cfg.d_model
        vs = self.cfg.vocab_size
        dt = _work_dtype(h_core)

        if force_dense or torch.onnx.is_in_onnx_export():
            zero_ref = self.none_ref.to(dt).view(1, 1, d).expand(B, C, d)
            ref_a = cand_refs[:, :, 1]
            ref_b = cand_refs[:, :, 2]

            ra_cl = ref_a.clamp(0, self.cfg.n_core - 1)
            rb_cl = ref_b.clamp(0, self.cfg.n_core - 1)
            idx_a = ra_cl.unsqueeze(-1).expand(-1, -1, d)
            idx_b = rb_cl.unsqueeze(-1).expand(-1, -1, d)
            ra_ok = ref_a >= 0
            rb_ok = ref_b >= 0
            if core_active is not None:
                ca_bool = core_active.bool()
                ra_ok = ra_ok & torch.gather(ca_bool, 1, ra_cl)
                rb_ok = rb_ok & torch.gather(ca_bool, 1, rb_cl)
            ha = torch.where(ra_ok.unsqueeze(-1), torch.gather(h_core, 1, idx_a).to(dt), zero_ref)
            hb = torch.where(rb_ok.unsqueeze(-1), torch.gather(h_core, 1, idx_b).to(dt), zero_ref)

            c_act_id = cand_refs[:, :, 0].clamp(0, self.cfg.n_cands - 1)
            c_ent_id = cand_refs[:, :, 3].clamp(0, vs - 1)
            content = self._content_table_emb(dt)

            act_e = (
                self.act_emb(c_act_id).to(dt)
                + self.cand_id_emb(c_ent_id).to(dt)
                + F.embedding(c_ent_id, content)
                + self.cand_feat_proj(cand_feats).to(dt)
            )
            if self.use_synergy_attn and syn_mem is not None and syn_valid is not None:
                act_e = self._apply_cand_cross_dense(act_e, syn_mem, syn_valid)
            g_exp = g.to(dt).unsqueeze(1).expand(-1, C, -1)
            zc = torch.cat([ha, hb, act_e, g_exp], dim=-1)  # [B, C, 4d]

            s_combat = self.cand_mlp_combat(zc).squeeze(-1)
            s_macro = self.cand_mlp_macro(zc).squeeze(-1)
            if self.use_proto_pool and proto_r is not None and self.proto_syn_c is not None and self.proto_syn_out is not None:
                cand_r = self.proto_syn_c(act_e).to(dt)  # [B, C, r]
                syn_k = torch.matmul(cand_r, proto_r.to(dt).transpose(-1, -2)) * (float(self.proto_syn_c.out_features) ** -0.5)
                s_macro = s_macro + self.proto_syn_out(syn_k).squeeze(-1).to(s_macro.dtype)
            is_macro = self._is_macro_decision(decision_type).unsqueeze(1)
            score = torch.where(is_macro, s_macro, s_combat)

            fh = None
            if self.fh_pred is not None and self.fh_res is not None:
                fh = self.fh_pred(zc.detach() if self.cfg.fh_detach else zc)
                res = self.fh_res(fh.detach()).squeeze(-1)
                score = score + torch.where(is_macro, torch.zeros_like(res), res).to(score.dtype)

            logits = score.masked_fill(cand_mask < 0.5, -1e9)
            return logits, fh

        logits = torch.full((B, C), -1e9, dtype=dt, device=h_core.device)
        has_fh = self.fh_pred is not None and self.fh_res is not None
        fh = torch.zeros((B, C, self.cfg.fh_dims), dtype=dt, device=h_core.device) if has_fh else None

        valid = cand_mask >= 0.5
        is_m_2d = self._is_macro_decision(decision_type).unsqueeze(1)
        cb_b, cb_c = (valid & ~is_m_2d).nonzero(as_tuple=True)
        mc_b, mc_c = (valid & is_m_2d).nonzero(as_tuple=True)
        n_cb = cb_b.numel()
        n_mc = mc_b.numel()
        if n_cb + n_mc > 0:
            b_idx = torch.cat([cb_b, mc_b], dim=0)
            c_idx = torch.cat([cb_c, mc_c], dim=0)
            refs = cand_refs[b_idx, c_idx]
            feats = cand_feats[b_idx, c_idx].to(dt)
            ref_a = refs[:, 1]
            ref_b = refs[:, 2]
            ra_cl = ref_a.clamp(0, self.cfg.n_core - 1)
            rb_cl = ref_b.clamp(0, self.cfg.n_core - 1)
            ra_ok = ref_a >= 0
            rb_ok = ref_b >= 0
            if core_active is not None:
                ca_bool = core_active.bool()
                ra_ok = ra_ok & ca_bool[b_idx, ra_cl]
                rb_ok = rb_ok & ca_bool[b_idx, rb_cl]
            zero_r = self.none_ref.to(dt).unsqueeze(0).expand(b_idx.numel(), -1)
            ha = torch.where(ra_ok.unsqueeze(-1), h_core[b_idx, ra_cl].to(dt), zero_r)
            hb = torch.where(rb_ok.unsqueeze(-1), h_core[b_idx, rb_cl].to(dt), zero_r)

            c_act_id = refs[:, 0].clamp(0, C - 1)
            c_ent_id = refs[:, 3].clamp(0, vs - 1)
            content = self._content_table_emb(dt)
            act_e = (
                self.act_emb(c_act_id).to(dt)
                + self.cand_id_emb(c_ent_id).to(dt)
                + F.embedding(c_ent_id, content)
                + self.cand_feat_proj(feats).to(dt)
            )
            if self.use_synergy_attn and syn_mem is not None and syn_valid is not None:
                act_e = self._apply_cand_cross_packed(act_e, b_idx, c_idx, valid, syn_mem, syn_valid)
            zc = torch.cat([ha, hb, act_e, g[b_idx].to(dt)], dim=-1)
            if n_cb > 0:
                zc_c = zc[:n_cb]
                sc = self.cand_mlp_combat(zc_c).squeeze(-1).to(dt)
                if has_fh and self.fh_pred is not None and self.fh_res is not None and fh is not None:
                    fh_c = self.fh_pred(zc_c.detach() if self.cfg.fh_detach else zc_c).to(dt)
                    sc = sc + self.fh_res(fh_c.detach()).squeeze(-1).to(dt)
                    fh[cb_b, cb_c] = fh_c
                logits[cb_b, cb_c] = sc
            if n_mc > 0:
                sc_mc = self.cand_mlp_macro(zc[n_cb:]).squeeze(-1).to(dt)
                if self.use_proto_pool and proto_r is not None and self.proto_syn_c is not None and self.proto_syn_out is not None:
                    cand_r = self.proto_syn_c(act_e[n_cb:]).to(dt)
                    syn_k = (proto_r[mc_b].to(dt) * cand_r.unsqueeze(1)).sum(dim=-1) * (float(self.proto_syn_c.out_features) ** -0.5)
                    sc_mc = sc_mc + self.proto_syn_out(syn_k).squeeze(-1).to(dt)
                logits[mc_b, mc_c] = sc_mc
        return logits, fh

    def pub_res_value(
        self,
        g: torch.Tensor,
        mode: torch.Tensor,
        decision_type: torch.Tensor,
    ) -> torch.Tensor:
        if self.pub_res_head is None:
            return g.new_zeros((g.shape[0],))
        is_combat_run = (mode.to(torch.int64) == 1) & ((decision_type.to(torch.int64) == 0) | (decision_type.to(torch.int64) == 8))
        raw = self.pub_res_head(g).squeeze(-1)
        return 0.5 * torch.tanh(raw.float()).to(g.dtype) * is_combat_run.to(g.dtype)

    def _pub_value_heads_impl(
        self,
        g: torch.Tensor,
        decision_type: torch.Tensor,
        hl_detach: bool = True,
        compute_hl: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Strictly public critic prediction -> `(v_pub, v_pub_scalar, pub_hl_logits, pub_win_logit, pub_dv_hl_logits, pub_dv)`."""
        is_macro = self._is_macro_decision(decision_type)
        mode = str(getattr(self.cfg, "pub_value_mode", "mse")).lower()

        if self.use_factored_combat_critic and self.pub_combat_win_head is not None and self.pub_combat_dv_hl is not None:
            vm = self.pub_value_mlp_macro(g).squeeze(-1)
            need_hl = (self.hl_mode != "off") and (compute_hl or mode in ("hl", "blend"))
            pub_hl_logits: torch.Tensor | None = None
            if need_hl:
                g_hl = g.detach() if hl_detach else g
                hl_m = self.pub_value_hl_macro.forward_logits(g_hl)
                pub_hl_logits = hl_m
                v_pub_hl_m = self.pub_value_hl_macro.expected_value(hl_m).to(vm.dtype)
            else:
                v_pub_hl_m = vm
            if mode == "hl" and self.hl_mode != "off":
                v_pub_macro = v_pub_hl_m
            elif mode == "blend" and self.hl_mode != "off":
                v_pub_macro = vm + self.pub_hl_beta.to(vm.dtype) * (v_pub_hl_m - vm)
            else:
                v_pub_macro = vm

            pub_win_logit = self.pub_combat_win_head(g).squeeze(-1)
            pub_dv_hl_logits = self.pub_combat_dv_hl.forward_logits(g)
            pub_dv = self.pub_combat_dv_hl.expected_value(pub_dv_hl_logits).to(vm.dtype)
            p_win_pub = torch.sigmoid(pub_win_logit.float()).to(vm.dtype)
            v_pub_combat = p_win_pub * (1.0 + pub_dv)

            v_pub = torch.where(is_macro, v_pub_macro, v_pub_combat)
            v_pub_scalar = torch.where(is_macro, vm, v_pub_combat)
            return v_pub, v_pub_scalar, pub_hl_logits, pub_win_logit, pub_dv_hl_logits, pub_dv

        vc = self.pub_value_mlp_combat(g).squeeze(-1)
        vm = self.pub_value_mlp_macro(g).squeeze(-1)
        v_pub_scalar = torch.where(is_macro, vm, vc)

        if self.hl_mode == "off":
            return v_pub_scalar, v_pub_scalar, None, None, None, None

        need_hl = compute_hl or mode in ("hl", "blend")
        pub_hl_logits = None
        if need_hl:
            g_hl = g.detach() if hl_detach else g
            hl_c = self.pub_value_hl_combat.forward_logits(g_hl)
            hl_m = self.pub_value_hl_macro.forward_logits(g_hl)
            pub_hl_logits = torch.where(is_macro.unsqueeze(-1), hl_m, hl_c)
            v_pub_hl_c = self.pub_value_hl_combat.expected_value(hl_c)
            v_pub_hl_m = self.pub_value_hl_macro.expected_value(hl_m)
            v_pub_hl = torch.where(is_macro, v_pub_hl_m, v_pub_hl_c).to(v_pub_scalar.dtype)
        else:
            v_pub_hl = v_pub_scalar

        if mode == "hl":
            v_pub = v_pub_hl
        elif mode == "blend":
            v_pub = v_pub_scalar + self.pub_hl_beta.to(v_pub_scalar.dtype) * (v_pub_hl - v_pub_scalar)
        else:
            v_pub = v_pub_scalar
        return v_pub, v_pub_scalar, pub_hl_logits, None, None, None

    def pub_value_heads(
        self,
        g: torch.Tensor,
        decision_type: torch.Tensor,
        hl_detach: bool = True,
        compute_hl: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Strictly public critic prediction -> `(v_pub, v_pub_scalar, pub_hl_logits)`.

        Consumes ONLY `g` of shape `(B, d)`. Never touches `priv_feats`.
        """
        v_pub, v_pub_scalar, pub_hl_logits, _, _, _ = self._pub_value_heads_impl(
            g, decision_type, hl_detach=hl_detach, compute_hl=compute_hl
        )
        return v_pub, v_pub_scalar, pub_hl_logits

    def _value_heads_impl(
        self,
        g: torch.Tensor,
        decision_type: torch.Tensor,
        priv_feats: torch.Tensor | None = None,
        hl_detach: bool = True,
        use_priv: bool = True,
        compute_aux: bool = True,
        allow_hl_skip: bool = True,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Privileged critic prediction -> `(value, v_scalar, hl_logits, aux, priv_win_logit, priv_dv_hl_logits, priv_dv)`."""
        if use_priv and priv_feats is not None:
            priv = self.priv_proj(priv_feats.to(g.dtype)).to(g.dtype)
        else:
            priv = torch.zeros_like(g)

        x = torch.cat([g, priv], dim=-1)
        is_macro = self._is_macro_decision(decision_type)

        if self.use_factored_combat_critic and self.priv_combat_win_head is not None and self.priv_combat_dv_hl is not None:
            vm = self.value_mlp_macro(x).squeeze(-1)
            if self.hl_mode == "off" or ((not compute_aux) and allow_hl_skip and self._hl_beta_is_zero()):
                hl_logits: torch.Tensor | None = None
                v_priv_macro = vm
            else:
                x_hl = x.detach() if hl_detach else x
                hl_m = self.value_hl_macro.forward_logits(x_hl)
                hl_logits = hl_m
                v_hl_m = self.value_hl_macro.expected_value(hl_m).to(vm.dtype)
                v_priv_macro = vm + self.hl_beta.to(vm.dtype) * (v_hl_m - vm)

            priv_win_logit = self.priv_combat_win_head(x).squeeze(-1)
            priv_dv_hl_logits = self.priv_combat_dv_hl.forward_logits(x)
            priv_dv = self.priv_combat_dv_hl.expected_value(priv_dv_hl_logits).to(vm.dtype)
            p_win_priv = torch.sigmoid(priv_win_logit.float()).to(vm.dtype)
            v_priv_combat = p_win_priv * (1.0 + priv_dv)

            value = torch.where(is_macro, v_priv_macro, v_priv_combat)
            v_scalar = torch.where(is_macro, vm, v_priv_combat)
            aux = self.value_aux(x) if compute_aux else None
            return value, v_scalar, hl_logits, aux, priv_win_logit, priv_dv_hl_logits, priv_dv

        vc = self.value_mlp_combat(x).squeeze(-1)
        vm = self.value_mlp_macro(x).squeeze(-1)
        v_scalar = torch.where(is_macro, vm, vc)

        if self.hl_mode == "off":
            aux = self.value_aux(x) if compute_aux else None
            return v_scalar, v_scalar, None, aux, None, None, None

        if (not compute_aux) and allow_hl_skip and self._hl_beta_is_zero():
            return v_scalar, v_scalar, None, None, None, None, None

        x_hl = x.detach() if hl_detach else x
        hl_c = self.value_hl_combat.forward_logits(x_hl)
        hl_m = self.value_hl_macro.forward_logits(x_hl)
        hl_logits = torch.where(is_macro.unsqueeze(-1), hl_m, hl_c)
        v_hl_c = self.value_hl_combat.expected_value(hl_c)
        v_hl_m = self.value_hl_macro.expected_value(hl_m)
        v_hl = torch.where(is_macro, v_hl_m, v_hl_c).to(v_scalar.dtype)

        value = v_scalar + self.hl_beta.to(v_scalar.dtype) * (v_hl - v_scalar)
        aux = self.value_aux(x) if compute_aux else None
        return value, v_scalar, hl_logits, aux, None, None, None

    def value_heads(
        self,
        g: torch.Tensor,
        decision_type: torch.Tensor,
        priv_feats: torch.Tensor | None = None,
        hl_detach: bool = True,
        use_priv: bool = True,
        compute_aux: bool = True,
        allow_hl_skip: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Privileged critic prediction -> `(value, v_scalar, hl_logits, aux)`.

        Strictly isolates `priv_feats`: if `use_priv=False` or `priv_feats is None`,
        feeds zeros of shape `(B, d)`. Never used in `UnifiedOnnxWrapper`.
        """
        value, v_scalar, hl_logits, aux, _, _, _ = self._value_heads_impl(
            g,
            decision_type,
            priv_feats=priv_feats,
            hl_detach=hl_detach,
            use_priv=use_priv,
            compute_aux=compute_aux,
            allow_hl_skip=allow_hl_skip,
        )
        return value, v_scalar, hl_logits, aux

    def forward_static_infer(
        self,
        batch: dict[str, torch.Tensor],
        use_priv: bool = False,
        compute_values: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Strictly static-shape dense inference path (zero `.nonzero()` / `.item()`) for CUDA Graphs."""
        mode = batch["mode"].long().view(-1)
        decision = batch["decision_type"].long().view(-1)
        pw_ints = batch.get("pw_ints")
        pw_feats = batch.get("pw_feats")
        mv_ints = batch.get("mv_ints")
        mv_feats = batch.get("mv_feats")
        pw_i_l = pw_ints.long() if pw_ints is not None else None
        pw_f_f = pw_feats.float() if pw_feats is not None else None
        mv_i_l = mv_ints.long() if mv_ints is not None else None
        mv_f_f = mv_feats.float() if mv_feats is not None else None
        syn_mem: torch.Tensor | None = None
        syn_valid: torch.Tensor | None = None
        proto_r: torch.Tensor | None = None
        if self.use_synergy_attn:
            _, h_core, g, syn_mem, syn_valid = self.encode_trunk(
                batch["tok_ints"].long(),
                batch["tok_feats"].float(),
                batch["pool_ids"].long(),
                batch["pool_feats"].float(),
                batch["pool_counts"].float(),
                mode,
                decision,
                return_synergy_mem=True,
                force_dense=True,
                pw_ints=pw_i_l,
                pw_feats=pw_f_f,
                mv_ints=mv_i_l,
                mv_feats=mv_f_f,
            )
        elif self.use_proto_pool:
            _, h_core, g, proto_r = self.encode_trunk(
                batch["tok_ints"].long(),
                batch["tok_feats"].float(),
                batch["pool_ids"].long(),
                batch["pool_feats"].float(),
                batch["pool_counts"].float(),
                mode,
                decision,
                return_proto_r=True,
                force_dense=True,
                pw_ints=pw_i_l,
                pw_feats=pw_f_f,
                mv_ints=mv_i_l,
                mv_feats=mv_f_f,
            )
        else:
            _, h_core, g = self.encode_trunk(
                batch["tok_ints"].long(),
                batch["tok_feats"].float(),
                batch["pool_ids"].long(),
                batch["pool_feats"].float(),
                batch["pool_counts"].float(),
                mode,
                decision,
                return_synergy_mem=False,
                force_dense=True,
                pw_ints=pw_i_l,
                pw_feats=pw_f_f,
                mv_ints=mv_i_l,
                mv_feats=mv_f_f,
            )
        logits, _ = self.score_candidates(
            h_core,
            g,
            batch["cand_refs"].long(),
            batch["cand_feats"].float(),
            batch["cand_mask"].float(),
            decision,
            core_active=(batch["tok_ints"][:, :, 0] != 0),
            syn_mem=syn_mem,
            syn_valid=syn_valid,
            force_dense=True,
            proto_r=proto_r,
        )
        if not compute_values:
            return {"logits": logits}
        v_pub_base, _, _, pub_win_logit, pub_dv_hl_logits, pub_dv = self._pub_value_heads_impl(
            g,
            decision,
            hl_detach=True,
            compute_hl=False,
        )
        v_res = self.pub_res_value(g, mode, decision)
        v_pub = v_pub_base + v_res
        if use_priv:
            # Never elide HL-Gauss inside static graph capture: `hl_beta` can anneal from 0 -> 1 in-place.
            v_priv, _, _, _, priv_win_logit, priv_dv_hl_logits, priv_dv = self._value_heads_impl(
                g,
                decision,
                batch.get("priv_feats"),
                hl_detach=True,
                use_priv=True,
                compute_aux=False,
                allow_hl_skip=False,
            )
            out_s: dict[str, torch.Tensor] = {
                "logits": logits,
                "value": v_priv,
                "v_priv": v_priv,
                "v_pub": v_pub,
                "v_tactical": v_pub_base,
                "v_res": v_res,
            }
            if pub_win_logit is not None:
                out_s["pub_win_logit"] = pub_win_logit
            if pub_dv_hl_logits is not None:
                out_s["pub_dv_hl_logits"] = pub_dv_hl_logits
            if pub_dv is not None:
                out_s["pub_dv"] = pub_dv
            if priv_win_logit is not None:
                out_s["priv_win_logit"] = priv_win_logit
            if priv_dv_hl_logits is not None:
                out_s["priv_dv_hl_logits"] = priv_dv_hl_logits
            if priv_dv is not None:
                out_s["priv_dv"] = priv_dv
            return out_s
        out_s = {
            "logits": logits,
            "value": v_pub,
            "v_pub": v_pub,
            "v_tactical": v_pub_base,
            "v_res": v_res,
        }
        if pub_win_logit is not None:
            out_s["pub_win_logit"] = pub_win_logit
        if pub_dv_hl_logits is not None:
            out_s["pub_dv_hl_logits"] = pub_dv_hl_logits
        if pub_dv is not None:
            out_s["pub_dv"] = pub_dv
        return out_s

    def _forward_packed_path(
        self,
        batch: dict[str, torch.Tensor],
        hl_detach: bool = True,
        use_priv: bool = True,
        compute_aux: bool = True,
        use_jagged: bool | None = None,
        compute_logits: bool = True,
        compute_values: bool = True,
        only_res: bool = False,
        compute_pub_hl: bool | None = None,
    ) -> dict[str, torch.Tensor | None]:
        mode = batch["mode"].long().view(-1)
        decision = batch["decision_type"].long().view(-1)
        tok_ints = batch["tok_ints"]
        tok_feats = batch["tok_feats"].float()
        pool_ids = batch["pool_ids"]
        pool_feats = batch["pool_feats"].float()
        pool_counts = batch["pool_counts"].float()
        cand_refs = batch["cand_refs"]
        cand_feats = batch["cand_feats"].float()
        cand_mask = batch["cand_mask"].float()
        pw_ints = batch.get("pw_ints")
        pw_feats = batch.get("pw_feats")
        mv_ints = batch.get("mv_ints")
        mv_feats = batch.get("mv_feats")
        if pw_feats is not None:
            pw_feats = pw_feats.float()
        if mv_feats is not None:
            mv_feats = mv_feats.float()

        w_dt = _work_dtype(tok_feats)
        if use_jagged is None:
            use_jagged = (
                tok_ints.is_cuda
                and bool(self.cfg.use_sdpa)
                and (not self.use_synergy_attn)
                and w_dt in (torch.bfloat16, torch.float16)
                and int(tok_ints.shape[0]) > 1024
            )

        content_e = self._content_table_emb(w_dt)
        if use_jagged:
            h_flat, core_base, c_pos, c_act, g, proto_r = self._encode_trunk_jagged(
                tok_ints,
                tok_feats,
                pool_ids,
                pool_feats,
                pool_counts,
                mode,
                decision,
                content=content_e,
                compute_proto_r=compute_logits,
                pw_ints=pw_ints,
                pw_feats=pw_feats,
                mv_ints=mv_ints,
                mv_feats=mv_feats,
            )
            if compute_logits:
                logits, fh = self._score_candidates_packed(
                    h_flat,
                    c_pos,
                    c_act,
                    g,
                    cand_refs,
                    cand_feats,
                    cand_mask,
                    decision,
                    syn_mem=None,
                    syn_valid=None,
                    content=content_e,
                    core_base=core_base,
                    proto_r=proto_r,
                )
            else:
                logits, fh = None, None
        else:
            h_core_packed, c_pos, c_act, g, syn_mem, syn_valid, proto_r = self._encode_trunk_packed(
                tok_ints,
                tok_feats,
                pool_ids,
                pool_feats,
                pool_counts,
                mode,
                decision,
                content=content_e,
                compute_proto_r=compute_logits,
                pw_ints=pw_ints,
                pw_feats=pw_feats,
                mv_ints=mv_ints,
                mv_feats=mv_feats,
            )
            if compute_logits:
                logits, fh = self._score_candidates_packed(
                    h_core_packed,
                    c_pos,
                    c_act,
                    g,
                    cand_refs,
                    cand_feats,
                    cand_mask,
                    decision,
                    syn_mem=syn_mem,
                    syn_valid=syn_valid,
                    content=content_e,
                    core_base=None,
                    proto_r=proto_r,
                )
            else:
                logits, fh = None, None
        if not compute_values:
            return {
                "logits": logits,
                "value": None,
                "v_scalar": None,
                "hl_logits": None,
                "v_priv": None,
                "v_priv_scalar": None,
                "priv_hl_logits": None,
                "v_pub": None,
                "v_pub_scalar": None,
                "v_tactical": None,
                "v_res": None,
                "pub_hl_logits": None,
                "pub_win_logit": None,
                "pub_dv_hl_logits": None,
                "pub_dv": None,
                "priv_win_logit": None,
                "priv_dv_hl_logits": None,
                "priv_dv": None,
                "factored_macro": None,
                "aux": None,
                "fh": fh,
                "g": g,
                "e_core": None,
            }

        B_cur = int(tok_ints.shape[0])
        can_vh = (
            g.is_cuda
            and bool(self._compiled_fns)
            and (self.training or B_cur >= 128)
        )
        if only_res:
            if use_priv or compute_aux:
                raise ValueError("only_res=True requires use_priv=False and compute_aux=False")
            v_res = self.pub_res_value(g, mode, decision)
            return {
                "logits": logits,
                "value": v_res,
                "v_scalar": None,
                "hl_logits": None,
                "v_priv": None,
                "v_priv_scalar": None,
                "priv_hl_logits": None,
                "v_pub": v_res,
                "v_pub_scalar": None,
                "v_tactical": None,
                "v_res": v_res,
                "pub_hl_logits": None,
                "pub_win_logit": None,
                "pub_dv_hl_logits": None,
                "pub_dv": None,
                "priv_win_logit": None,
                "priv_dv_hl_logits": None,
                "priv_dv": None,
                "factored_macro": None,
                "aux": None,
                "fh": fh,
                "g": g,
                "e_core": None,
            }
        v_res = self.pub_res_value(g, mode, decision)

        need_pub_hl = bool(compute_pub_hl) if compute_pub_hl is not None else bool(use_priv and compute_aux)
        priv_t = batch.get("priv_feats")
        if use_priv and compute_aux:
            vh_tr = self._compiled_fns.get("vh_train") if (can_vh and priv_t is not None) else None
            if vh_tr is not None:
                (
                    v_pub,
                    v_pub_scalar,
                    pub_hl_logits,
                    factored_macro,
                    v_priv,
                    v_priv_scalar,
                    priv_hl_logits,
                    aux,
                    pub_win_logit,
                    pub_dv_hl_logits,
                    pub_dv,
                    priv_win_logit,
                    priv_dv_hl_logits,
                    priv_dv,
                ) = vh_tr(g, decision, priv_t, hl_detach)
            else:
                v_pub, v_pub_scalar, pub_hl_logits, pub_win_logit, pub_dv_hl_logits, pub_dv = self._pub_value_heads_impl(
                    g,
                    decision,
                    hl_detach=hl_detach,
                    compute_hl=True,
                )
                factored_macro = self.factored_macro_head(g) if self.factored_macro_head is not None else None
                v_priv, v_priv_scalar, priv_hl_logits, aux, priv_win_logit, priv_dv_hl_logits, priv_dv = self._value_heads_impl(
                    g,
                    decision,
                    priv_t,
                    hl_detach=hl_detach,
                    use_priv=True,
                    compute_aux=True,
                )
            return {
                "logits": logits,
                "value": v_priv,
                "v_scalar": v_priv_scalar,
                "hl_logits": priv_hl_logits,
                "v_priv": v_priv,
                "v_priv_scalar": v_priv_scalar,
                "priv_hl_logits": priv_hl_logits,
                "v_pub": v_pub,
                "v_pub_scalar": v_pub_scalar,
                "v_tactical": v_pub,
                "v_res": v_res,
                "pub_hl_logits": pub_hl_logits,
                "pub_win_logit": pub_win_logit,
                "pub_dv_hl_logits": pub_dv_hl_logits,
                "pub_dv": pub_dv,
                "priv_win_logit": priv_win_logit,
                "priv_dv_hl_logits": priv_dv_hl_logits,
                "priv_dv": priv_dv,
                "factored_macro": factored_macro,
                "aux": aux,
                "fh": fh,
                "g": g,
                "e_core": None,
            }
        if use_priv:
            vh_ipr = (
                self._compiled_fns.get("vh_infer_priv")
                if (can_vh and priv_t is not None and hl_detach and not need_pub_hl)
                else None
            )
            if vh_ipr is not None:
                (
                    v_pub,
                    v_pub_scalar,
                    pub_hl_logits,
                    v_priv,
                    v_priv_scalar,
                    priv_hl_logits,
                    aux,
                    pub_win_logit,
                    pub_dv_hl_logits,
                    pub_dv,
                    priv_win_logit,
                    priv_dv_hl_logits,
                    priv_dv,
                ) = vh_ipr(g, decision, priv_t)
            else:
                v_pub, v_pub_scalar, pub_hl_logits, pub_win_logit, pub_dv_hl_logits, pub_dv = self._pub_value_heads_impl(
                    g,
                    decision,
                    hl_detach=hl_detach,
                    compute_hl=need_pub_hl,
                )
                v_priv, v_priv_scalar, priv_hl_logits, aux, priv_win_logit, priv_dv_hl_logits, priv_dv = self._value_heads_impl(
                    g,
                    decision,
                    priv_t,
                    hl_detach=hl_detach,
                    use_priv=True,
                    compute_aux=False,
                    allow_hl_skip=hl_detach,
                )
            return {
                "logits": logits,
                "value": v_priv,
                "v_scalar": v_priv_scalar,
                "hl_logits": priv_hl_logits,
                "v_priv": v_priv,
                "v_priv_scalar": v_priv_scalar,
                "priv_hl_logits": priv_hl_logits,
                "v_pub": v_pub + v_res,
                "v_pub_scalar": v_pub_scalar,
                "v_tactical": v_pub,
                "v_res": v_res,
                "pub_hl_logits": pub_hl_logits,
                "pub_win_logit": pub_win_logit,
                "pub_dv_hl_logits": pub_dv_hl_logits,
                "pub_dv": pub_dv,
                "priv_win_logit": priv_win_logit,
                "priv_dv_hl_logits": priv_dv_hl_logits,
                "priv_dv": priv_dv,
                "factored_macro": None,
                "aux": aux,
                "fh": fh,
                "g": g,
                "e_core": None,
            }
        vh_ipu = (
            self._compiled_fns.get("vh_infer_pub")
            if (can_vh and (not compute_aux) and hl_detach and (not need_pub_hl))
            else None
        )
        if vh_ipu is not None:
            v_pub, v_pub_scalar, pub_hl_logits, pub_win_logit, pub_dv_hl_logits, pub_dv = vh_ipu(g, decision)
            factored_macro = None
        else:
            v_pub, v_pub_scalar, pub_hl_logits, pub_win_logit, pub_dv_hl_logits, pub_dv = self._pub_value_heads_impl(
                g,
                decision,
                hl_detach=hl_detach,
                compute_hl=need_pub_hl,
            )
            factored_macro = (
                self.factored_macro_head(g)
                if (self.factored_macro_head is not None and compute_aux)
                else None
            )
        v_pub_tot = v_pub + v_res
        return {
            "logits": logits,
            "value": v_pub_tot,
            "v_scalar": v_pub_scalar,
            "hl_logits": pub_hl_logits,
            "v_priv": None,
            "v_priv_scalar": None,
            "priv_hl_logits": None,
            "v_pub": v_pub_tot,
            "v_pub_scalar": v_pub_scalar,
            "v_tactical": v_pub,
            "v_res": v_res,
            "pub_hl_logits": pub_hl_logits,
            "pub_win_logit": pub_win_logit,
            "pub_dv_hl_logits": pub_dv_hl_logits,
            "pub_dv": pub_dv,
            "priv_win_logit": None,
            "priv_dv_hl_logits": None,
            "priv_dv": None,
            "factored_macro": factored_macro,
            "aux": None,
            "fh": fh,
            "g": g,
            "e_core": None,
        }

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        hl_detach: bool = True,
        use_priv: bool = True,
        compute_aux: bool = True,
        compute_logits: bool = True,
        compute_values: bool = True,
        only_res: bool = False,
        compute_pub_hl: bool | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if not torch.onnx.is_in_onnx_export():
            return self._forward_packed_path(
                batch,
                hl_detach=hl_detach,
                use_priv=use_priv,
                compute_aux=compute_aux,
                use_jagged=None,
                compute_logits=compute_logits,
                compute_values=compute_values,
                only_res=only_res,
                compute_pub_hl=compute_pub_hl,
            )
        mode = batch["mode"].long().view(-1)
        decision = batch["decision_type"].long().view(-1)
        pw_i_l = batch["pw_ints"].long() if ("pw_ints" in batch and batch["pw_ints"] is not None) else None
        pw_f_f = batch["pw_feats"].float() if ("pw_feats" in batch and batch["pw_feats"] is not None) else None
        mv_i_l = batch["mv_ints"].long() if ("mv_ints" in batch and batch["mv_ints"] is not None) else None
        mv_f_f = batch["mv_feats"].float() if ("mv_feats" in batch and batch["mv_feats"] is not None) else None
        syn_mem: torch.Tensor | None = None
        syn_valid: torch.Tensor | None = None
        proto_r: torch.Tensor | None = None
        if self.use_synergy_attn:
            e_core, h_core, g, syn_mem, syn_valid = self.encode_trunk(
                batch["tok_ints"].long(),
                batch["tok_feats"].float(),
                batch["pool_ids"].long(),
                batch["pool_feats"].float(),
                batch["pool_counts"].float(),
                mode,
                decision,
                return_synergy_mem=True,
                pw_ints=pw_i_l,
                pw_feats=pw_f_f,
                mv_ints=mv_i_l,
                mv_feats=mv_f_f,
            )
        elif self.use_proto_pool:
            e_core, h_core, g, proto_r = self.encode_trunk(
                batch["tok_ints"].long(),
                batch["tok_feats"].float(),
                batch["pool_ids"].long(),
                batch["pool_feats"].float(),
                batch["pool_counts"].float(),
                mode,
                decision,
                return_proto_r=True,
                pw_ints=pw_i_l,
                pw_feats=pw_f_f,
                mv_ints=mv_i_l,
                mv_feats=mv_f_f,
            )
        else:
            e_core, h_core, g = self.encode_trunk(
                batch["tok_ints"].long(),
                batch["tok_feats"].float(),
                batch["pool_ids"].long(),
                batch["pool_feats"].float(),
                batch["pool_counts"].float(),
                mode,
                decision,
                return_synergy_mem=False,
                pw_ints=pw_i_l,
                pw_feats=pw_f_f,
                mv_ints=mv_i_l,
                mv_feats=mv_f_f,
            )
        logits, fh = self.score_candidates(
            h_core,
            g,
            batch["cand_refs"].long(),
            batch["cand_feats"].float(),
            batch["cand_mask"].float(),
            decision,
            core_active=(batch["tok_ints"][:, :, 0] != 0),
            syn_mem=syn_mem,
            syn_valid=syn_valid,
            proto_r=proto_r,
        )
        v_pub, v_pub_scalar, pub_hl_logits, pub_win_logit, pub_dv_hl_logits, pub_dv = self._pub_value_heads_impl(
            g,
            decision,
            hl_detach=hl_detach,
            compute_hl=bool(use_priv and compute_aux),
        )
        v_res = self.pub_res_value(g, mode, decision)
        factored_macro = (
            self.factored_macro_head(g)
            if (self.factored_macro_head is not None and compute_aux)
            else None
        )
        if use_priv:
            v_priv, v_priv_scalar, priv_hl_logits, aux, priv_win_logit, priv_dv_hl_logits, priv_dv = self._value_heads_impl(
                g,
                decision,
                batch.get("priv_feats"),
                hl_detach=hl_detach,
                use_priv=True,
                compute_aux=bool(compute_aux),
            )
            return {
                "logits": logits,
                "value": v_priv,
                "v_scalar": v_priv_scalar,
                "hl_logits": priv_hl_logits,
                "v_priv": v_priv,
                "v_priv_scalar": v_priv_scalar,
                "priv_hl_logits": priv_hl_logits,
                "v_pub": v_pub if compute_aux else (v_pub + v_res),
                "v_pub_scalar": v_pub_scalar,
                "v_tactical": v_pub,
                "v_res": v_res,
                "pub_hl_logits": pub_hl_logits,
                "pub_win_logit": pub_win_logit,
                "pub_dv_hl_logits": pub_dv_hl_logits,
                "pub_dv": pub_dv,
                "priv_win_logit": priv_win_logit,
                "priv_dv_hl_logits": priv_dv_hl_logits,
                "priv_dv": priv_dv,
                "factored_macro": factored_macro,
                "aux": aux,
                "fh": fh,
                "g": g,
                "e_core": e_core,
            }
        v_pub_tot = v_pub + v_res
        return {
            "logits": logits,
            "value": v_pub_tot,
            "v_scalar": v_pub_scalar,
            "hl_logits": pub_hl_logits,
            "v_priv": None,
            "v_priv_scalar": None,
            "priv_hl_logits": None,
            "v_pub": v_pub_tot,
            "v_pub_scalar": v_pub_scalar,
            "v_tactical": v_pub,
            "v_res": v_res,
            "pub_hl_logits": pub_hl_logits,
            "pub_win_logit": pub_win_logit,
            "pub_dv_hl_logits": pub_dv_hl_logits,
            "pub_dv": pub_dv,
            "priv_win_logit": None,
            "priv_dv_hl_logits": None,
            "priv_dv": None,
            "factored_macro": factored_macro,
            "aux": None,
            "fh": fh,
            "g": g,
            "e_core": e_core,
        }


class UnifiedOnnxWrapper(nn.Module):
    """ONNX-exportable wrapper enforcing 13 strictly public inputs and `pub_value_heads` (`g` ONLY)."""

    def __init__(self, net: UnifiedNet) -> None:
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
        mode = mode_decision[:, 0].long()
        decision = mode_decision[:, 1].long()
        pw_i_l = pw_ints.long()
        pw_f_f = pw_feats.float()
        mv_i_l = mv_ints.long()
        mv_f_f = mv_feats.float()
        syn_mem: torch.Tensor | None = None
        syn_valid: torch.Tensor | None = None
        proto_r: torch.Tensor | None = None
        if self.net.use_synergy_attn:
            _, h_core, g, syn_mem, syn_valid = self.net.encode_trunk(
                tok_ints.long(),
                tok_feats.float(),
                pool_ids.long(),
                pool_feats.float(),
                pool_counts.float(),
                mode,
                decision,
                return_synergy_mem=True,
                pw_ints=pw_i_l,
                pw_feats=pw_f_f,
                mv_ints=mv_i_l,
                mv_feats=mv_f_f,
            )
        elif self.net.use_proto_pool:
            _, h_core, g, proto_r = self.net.encode_trunk(
                tok_ints.long(),
                tok_feats.float(),
                pool_ids.long(),
                pool_feats.float(),
                pool_counts.float(),
                mode,
                decision,
                return_proto_r=True,
                pw_ints=pw_i_l,
                pw_feats=pw_f_f,
                mv_ints=mv_i_l,
                mv_feats=mv_f_f,
            )
        else:
            _, h_core, g = self.net.encode_trunk(
                tok_ints.long(),
                tok_feats.float(),
                pool_ids.long(),
                pool_feats.float(),
                pool_counts.float(),
                mode,
                decision,
                return_synergy_mem=False,
                pw_ints=pw_i_l,
                pw_feats=pw_f_f,
                mv_ints=mv_i_l,
                mv_feats=mv_f_f,
            )
        logits, _ = self.net.score_candidates(
            h_core,
            g,
            cand_refs.long(),
            cand_feats.float(),
            cand_mask.float(),
            decision,
            core_active=(tok_ints[:, :, 0] != 0),
            syn_mem=syn_mem,
            syn_valid=syn_valid,
            proto_r=proto_r,
        )
        v_pub, _, _ = self.net.pub_value_heads(
            g,
            decision,
            hl_detach=True,
            compute_hl=False,
        )
        v_pub = v_pub + self.net.pub_res_value(g, mode, decision)
        if not self.net.use_pw_mv:
            # Keep 13-input ONNX signature alive if exporting a legacy use_pw_mv=False net.
            zero_keep = (
                pw_i_l[:, :0, :0].sum().float()
                + pw_f_f[:, :0, :0].sum()
                + mv_i_l[:, :0, :0].sum().float()
                + mv_f_f[:, :0, :0].sum()
            )
            v_pub = v_pub + zero_keep
        return logits, v_pub.unsqueeze(-1)

