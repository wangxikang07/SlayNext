"""Wave C `UnifiedNetV2`: QK-RMSNorm + SwiGLU + Packed Entities + 2-Query PMA + Cross-Attn A/B + CandCrossAttn."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from slay_next.models.v1.runners import PolicyArgmaxGraphInference, StaticGraphInference
from slay_next.models.v2.blocks import (
    _jagged_blk_post_fn,
    _jagged_blk_post_pre_fn,
    _jagged_blk_pre_fn,
    _jagged_cross_kv_fn,
    _jagged_cross_post_fn,
    _jagged_cross_q_fn,
    _work_dtype,
)
from slay_next.models.v2.config import UnifiedV2Config
from slay_next.models.v2.encoder import UnifiedV2Encoder
from slay_next.models.v2.heads import CandCrossAttnHeadV2, build_v2_value_heads
from slay_next.models.v2.jagged import compute_v2_counts_torch
from slay_next.models.v2.onnx_export import UnifiedV2OnnxWrapper


class UnifiedNetV2(nn.Module):
    """Unified v2 Entity Transformer with full v1/Wave-B training, IS-Tree, CUDA-Graph & 13-input ONNX compatibility."""

    def __init__(self, cfg: UnifiedV2Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg or UnifiedV2Config()
        self.arch_version: str = "v2"
        d = int(self.cfg.d_model)
        d_cand = int(self.cfg.eff_d_cand)

        self.use_pw_mv: bool = bool(self.cfg.use_pw_mv)
        self.use_combat_res_head: bool = bool(self.cfg.use_combat_res_head)
        self.use_factored_combat_critic: bool = bool(self.cfg.use_factored_combat_critic)
        self.use_factored_macro_critic: bool = bool(self.cfg.use_factored_macro_critic)
        self.use_proto_pool: bool = False
        self.use_synergy_attn: bool = False
        self.use_asc_film: bool = bool(self.cfg.use_asc_film)
        self.use_domain_aux: bool = bool(self.cfg.use_domain_aux)
        self.hl_mode: str = str(self.cfg.hl_mode).lower()

        self.encoder = UnifiedV2Encoder(self.cfg)
        self.cand_head = CandCrossAttnHeadV2(self.cfg)

        if bool(self.cfg.use_future_head):
            self.fh_pred: nn.Sequential | None = nn.Sequential(
                nn.Linear(3 * d + d_cand, max(64, d // 2)),
                nn.GELU(),
                nn.Linear(max(64, d // 2), int(self.cfg.fh_dims)),
            )
            self.fh_res: nn.Sequential | None = nn.Sequential(
                nn.Linear(int(self.cfg.fh_dims), 32),
                nn.GELU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.fh_res[2].weight)
            nn.init.zeros_(self.fh_res[2].bias)
        else:
            self.fh_pred = None
            self.fh_res = None
        self.register_buffer("fh_running_std", torch.ones((int(self.cfg.fh_dims),), dtype=torch.float32))

        build_v2_value_heads(self.cfg, self)

        # Transient runtime caches (never registered in nn.Module state_dict)
        self._compiled_fns: dict[str, Any] = {}
        self._compiled_batch_sizes: set[int] | None = None
        self._compiled_has_triton: bool = False
        self._compiled_fh_mods: tuple[nn.Module | None, nn.Module | None, bool] = (None, None, True)
        self._policy_graph_runner: PolicyArgmaxGraphInference | None = None
        self._infer_graph_runner: StaticGraphInference | None = None

    @property
    def blocks(self) -> nn.ModuleList:
        return self.encoder.blocks

    @property
    def bind_pw_in(self) -> nn.Module | None:
        return self.encoder.bind_pw_mlp[0] if self.encoder.bind_pw_mlp is not None else None

    @property
    def bind_pw_out(self) -> nn.Module | None:
        return self.encoder.bind_pw_mlp[2] if self.encoder.bind_pw_mlp is not None else None

    @property
    def move_in(self) -> nn.Module | None:
        return self.encoder.move_mlp[0] if self.encoder.move_mlp is not None else None

    @property
    def move_out(self) -> nn.Module | None:
        return self.encoder.move_mlp[2] if self.encoder.move_mlp is not None else None

    @staticmethod
    def _is_macro_decision(decision_type: torch.Tensor) -> torch.Tensor:
        return (decision_type != 0) & (decision_type != 8)

    @torch.no_grad()
    def set_hl_beta(self, val: float) -> None:
        self.hl_beta.fill_(float(val))

    @torch.no_grad()
    def set_pub_hl_beta(self, val: float) -> None:
        self.pub_hl_beta.fill_(float(val))

    def set_sdpa_enabled(self, flag: bool) -> None:
        en = bool(flag)
        self.cfg.use_sdpa = en
        self.encoder.set_sdpa_enabled(en)
        self.cand_head.set_sdpa_enabled(en)

    def make_onnx_wrapper(self) -> UnifiedV2OnnxWrapper:
        return UnifiedV2OnnxWrapper(self)

    def enable_compiled_subgraphs(
        self,
        mode: str = "default",
        allowed_batch_sizes: tuple[int, ...] | None = None,
    ) -> bool:
        if not hasattr(torch, "compile"):
            return False
        try:
            import importlib.util

            has_triton = importlib.util.find_spec("triton") is not None
            p0 = next(self.parameters(), None)
            if p0 is not None and p0.is_cuda and not has_triton:
                return False

            fh_p = self.fh_pred
            fh_r = self.fh_res
            fh_det = bool(self.cfg.fh_detach)

            def _core_embed_fn(tok_ints: torch.Tensor, tok_feats: torch.Tensor, content: torch.Tensor):
                return self.encoder.core_embed_forward(tok_ints, tok_feats, content)

            def _pw_mv_fn(
                e_core: torch.Tensor,
                pw_ints: torch.Tensor,
                pw_feats: torch.Tensor,
                mv_ints: torch.Tensor,
                mv_feats: torch.Tensor,
                content_raw: torch.Tensor,
                core_valid: torch.Tensor | None = None,
            ) -> torch.Tensor:
                return self.encoder.pw_mv_forward(
                    e_core, pw_ints, pw_feats, mv_ints, mv_feats, content_raw, core_valid
                )

            def _pma_and_cross_a_fn(
                e_core: torch.Tensor,
                core_valid: torch.Tensor,
                p_ids_m: torch.Tensor,
                p_feats_m: torch.Tensor,
                p_pool_m: torch.Tensor,
                ent_valid: torch.Tensor,
                pool_counts: torch.Tensor,
                content: torch.Tensor,
            ):
                return self.encoder.pma_and_cross_a_packed_forward(
                    e_core, core_valid, p_ids_m, p_feats_m, p_pool_m, ent_valid, pool_counts, content
                )

            def _blocks_fn(seq: torch.Tensor, seq_valid: torch.Tensor) -> torch.Tensor:
                return self.encoder.run_blocks_and_norm(seq, seq_valid)

            def _post_trunk_fn(
                h_cls: torch.Tensor,
                h_core: torch.Tensor,
                h_pma: torch.Tensor,
                core_valid: torch.Tensor,
                tok_feats: torch.Tensor,
                decision_type: torch.Tensor,
                mode_t: torch.Tensor,
            ):
                return self.encoder.post_trunk_forward(
                    h_cls, h_core, h_pma, core_valid, tok_feats, decision_type, mode_t
                )

            def _cand_packed_fn(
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
            ):
                return self.cand_head._pack_score_unpack_bucket(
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
                    fh_pred_mod=fh_p,
                    fh_res_mod=fh_r,
                    fh_detach=fh_det,
                )

            def _jagged_ent_embed_fn(
                ent_ids_flat: torch.Tensor,
                ent_feats_flat: torch.Tensor,
                ent_pool_flat: torch.Tensor,
                content: torch.Tensor,
            ) -> torch.Tensor:
                return self.encoder.jagged_ent_embed_forward(
                    ent_ids_flat, ent_feats_flat, ent_pool_flat, content
                )

            def _jagged_pma_kv_fn(ent_mem_flat: torch.Tensor):
                return self.encoder.jagged_pma_kv_forward(ent_mem_flat)

            def _jagged_pma_post_fn(
                y_pma: torch.Tensor, pma_act_idx: torch.Tensor, pool_counts: torch.Tensor
            ) -> torch.Tensor:
                return self.encoder.jagged_pma_post_forward(y_pma, pma_act_idx, pool_counts)

            def _jagged_trunk_pack_fn(
                e_core: torch.Tensor,
                pma_tok: torch.Tensor,
                core_valid: torch.Tensor,
                trunk_base: torch.Tensor,
                core_cnt_t: torch.Tensor,
                trunk_buf: torch.Tensor,
            ):
                return self.encoder.jagged_trunk_pack_forward(
                    e_core, pma_tok, core_valid, trunk_base, core_cnt_t, trunk_buf
                )

            def _jagged_trunk_unpack_fn(
                x_flat: torch.Tensor,
                cls_dst: torch.Tensor,
                pma_dst: torch.Tensor,
                core_valid: torch.Tensor,
                trunk_base: torch.Tensor,
                core_pos: torch.Tensor,
            ):
                return self.encoder.jagged_trunk_unpack_forward(
                    x_flat, cls_dst, pma_dst, core_valid, trunk_base, core_pos
                )

            def _jagged_cand_pre_fn(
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
            ):
                return self.cand_head.jagged_cand_pre_forward(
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

            def _jagged_cand_post_fn(
                zc_flat: torch.Tensor,
                c_tok_flat: torch.Tensor,
                decision_type: torch.Tensor,
                cand_b_idx: torch.Tensor,
                cand_valid: torch.Tensor,
                cand_row_base: torch.Tensor,
            ):
                return self.cand_head.jagged_cand_post_forward(
                    zc_flat,
                    c_tok_flat,
                    decision_type,
                    cand_b_idx,
                    cand_valid,
                    cand_row_base,
                    fh_pred_mod=fh_p,
                    fh_res_mod=fh_r,
                    fh_detach=fh_det,
                )

            def _core_and_pw_mv_fn(
                tok_ints: torch.Tensor,
                tok_feats: torch.Tensor,
                pw_ints: torch.Tensor,
                pw_feats: torch.Tensor,
                mv_ints: torch.Tensor,
                mv_feats: torch.Tensor,
                content: torch.Tensor,
                content_raw: torch.Tensor,
            ):
                return self.encoder.core_and_pw_mv_forward(
                    tok_ints, tok_feats, pw_ints, pw_feats, mv_ints, mv_feats, content, content_raw
                )

            def _jagged_ent_pma_prep_fn(
                pool_ids: torch.Tensor,
                pool_feats: torch.Tensor,
                bp_row_base: torch.Tensor,
                pma_seg_p: torch.Tensor,
                content: torch.Tensor,
                ent_sentinel: torch.Tensor,
            ):
                return self.encoder.jagged_ent_pma_prep_forward(
                    pool_ids, pool_feats, bp_row_base, pma_seg_p, content, ent_sentinel
                )

            def _jagged_pma_post_and_ca_pre_fn(
                y_pma: torch.Tensor,
                pma_act_idx: torch.Tensor,
                pool_counts: torch.Tensor,
                e_core_act: torch.Tensor,
                core_valid_act: torch.Tensor,
                ca_q_row_base: torch.Tensor,
                kv_ent_act: torch.Tensor,
                ca_q_sentinel: torch.Tensor,
            ):
                return self.encoder.jagged_pma_post_and_ca_pre_forward(
                    y_pma,
                    pma_act_idx,
                    pool_counts,
                    e_core_act,
                    core_valid_act,
                    ca_q_row_base,
                    kv_ent_act,
                    ca_q_sentinel,
                )

            def _jagged_ca_post_and_trunk_enter_fn(
                q_core_act: torch.Tensor,
                y_ca: torch.Tensor,
                core_valid: torch.Tensor,
                ca_q_row_base: torch.Tensor,
                pma_tok: torch.Tensor,
                trunk_base: torch.Tensor,
                core_cnt_t: torch.Tensor,
                trunk_buf: torch.Tensor,
            ):
                return self.encoder.jagged_ca_post_and_trunk_enter_forward(
                    q_core_act,
                    y_ca,
                    core_valid,
                    ca_q_row_base,
                    pma_tok,
                    trunk_base,
                    core_cnt_t,
                    trunk_buf,
                )

            def _jagged_blk_last_post_unpack_post_trunk_fn(
                x_flat: torch.Tensor,
                y_last: torch.Tensor,
                cls_dst: torch.Tensor,
                pma_dst: torch.Tensor,
                core_valid: torch.Tensor,
                trunk_base: torch.Tensor,
                core_pos: torch.Tensor,
                tok_feats: torch.Tensor,
                decision_type: torch.Tensor,
                mode_t: torch.Tensor,
            ):
                return self.encoder.jagged_blk_last_post_unpack_post_trunk_forward(
                    x_flat,
                    y_last,
                    cls_dst,
                    pma_dst,
                    core_valid,
                    trunk_base,
                    core_pos,
                    tok_feats,
                    decision_type,
                    mode_t,
                )

            def _jagged_cand_pre_and_qkv_fn(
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
            ):
                return self.cand_head.jagged_cand_pre_and_qkv_forward(
                    h_core,
                    core_valid,
                    ent_mem_flat,
                    g,
                    cand_refs,
                    cand_feats,
                    cand_valid,
                    cand_row_base,
                    cand_b_idx,
                    cc_mem_base,
                    ent_dst_idx,
                    content,
                    cand_sentinel,
                    mem_sentinel,
                )

            def _jagged_cand_cross_post_and_post_fn(
                zc_flat: torch.Tensor,
                c_tok_flat: torch.Tensor,
                y_cand: torch.Tensor,
                decision_type: torch.Tensor,
                cand_b_idx: torch.Tensor,
                cand_valid: torch.Tensor,
                cand_row_base: torch.Tensor,
            ):
                return self.cand_head.jagged_cand_cross_post_and_post_forward(
                    zc_flat,
                    c_tok_flat,
                    y_cand,
                    decision_type,
                    cand_b_idx,
                    cand_valid,
                    cand_row_base,
                    fh_pred_mod=fh_p,
                    fh_res_mod=fh_r,
                    fh_detach=fh_det,
                )

            def _vh_train_fn(
                g: torch.Tensor,
                decision: torch.Tensor,
                priv_feats: torch.Tensor,
                hl_detach: bool,
            ):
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

            def _vh_infer_pub_fn(g: torch.Tensor, decision: torch.Tensor):
                return self._pub_value_heads_impl(g, decision, hl_detach=True, compute_hl=False)

            def _vh_infer_priv_fn(g: torch.Tensor, decision: torch.Tensor, priv_feats: torch.Tensor):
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

            self._compiled_fns["core_embed"] = torch.compile(_core_embed_fn, dynamic=True, mode=mode)
            if self.use_pw_mv:
                self._compiled_fns["pw_mv"] = torch.compile(_pw_mv_fn, dynamic=True, mode=mode)
            if self.encoder.domain_aux is not None:
                dom_mod = self.encoder.domain_aux

                def _domain_aux_core_fn(
                    e_core: torch.Tensor,
                    core_valid: torch.Tensor,
                    tok_ints: torch.Tensor,
                    tok_feats: torch.Tensor,
                    pool_ids: torch.Tensor,
                    pool_feats: torch.Tensor,
                    pw_ints: torch.Tensor,
                    pw_feats: torch.Tensor,
                    decision_type: torch.Tensor,
                ) -> torch.Tensor:
                    return dom_mod.apply_core(
                        e_core, core_valid, tok_ints, tok_feats, pool_ids, pool_feats, pw_ints, pw_feats, decision_type
                    )

                def _domain_aux_global_fn(
                    tok_ints: torch.Tensor,
                    tok_feats: torch.Tensor,
                    pool_ids: torch.Tensor,
                    pool_feats: torch.Tensor,
                    pw_ints: torch.Tensor,
                    pw_feats: torch.Tensor,
                    decision_type: torch.Tensor,
                ) -> torch.Tensor:
                    return dom_mod.compute_global_delta(
                        tok_ints, tok_feats, pool_ids, pool_feats, pw_ints, pw_feats, decision_type
                    )

                self._compiled_fns["domain_aux_core"] = torch.compile(_domain_aux_core_fn, dynamic=True, mode=mode)
                self._compiled_fns["domain_aux_global"] = torch.compile(_domain_aux_global_fn, dynamic=True, mode=mode)
            self._compiled_fns["pma_and_cross_a"] = torch.compile(_pma_and_cross_a_fn, dynamic=True, mode=mode)
            self._compiled_fns["blocks"] = torch.compile(_blocks_fn, dynamic=True, mode=mode)
            self._compiled_fns["post_trunk"] = torch.compile(_post_trunk_fn, dynamic=True, mode=mode)
            self._compiled_fns["cand_packed"] = torch.compile(_cand_packed_fn, dynamic=True, mode=mode)

            self._compiled_fns["jagged_ent_embed"] = torch.compile(_jagged_ent_embed_fn, dynamic=True, mode=mode)
            self._compiled_fns["jagged_pma_kv"] = torch.compile(_jagged_pma_kv_fn, dynamic=True, mode=mode)
            self._compiled_fns["jagged_pma_post"] = torch.compile(_jagged_pma_post_fn, dynamic=True, mode=mode)
            self._compiled_fns["jagged_cross_q"] = torch.compile(_jagged_cross_q_fn, dynamic=True, mode=mode)
            self._compiled_fns["jagged_cross_kv"] = torch.compile(_jagged_cross_kv_fn, dynamic=True, mode=mode)
            self._compiled_fns["jagged_cross_post"] = torch.compile(_jagged_cross_post_fn, dynamic=True, mode=mode)
            if (
                int(self.cfg.eff_d_cand) != int(self.cfg.d_model)
                or int(self.cfg.eff_n_heads_cand) != int(self.cfg.n_heads)
            ):
                def _jagged_cand_cross_q_fn(*args: Any, **kwargs: Any):
                    return _jagged_cross_q_fn(*args, **kwargs)

                def _jagged_cand_cross_kv_fn(*args: Any, **kwargs: Any):
                    return _jagged_cross_kv_fn(*args, **kwargs)

                def _jagged_cand_cross_post_fn(*args: Any, **kwargs: Any):
                    return _jagged_cross_post_fn(*args, **kwargs)

                self._compiled_fns["jagged_cand_cross_q"] = torch.compile(
                    _jagged_cand_cross_q_fn, dynamic=True, mode=mode
                )
                self._compiled_fns["jagged_cand_cross_kv"] = torch.compile(
                    _jagged_cand_cross_kv_fn, dynamic=True, mode=mode
                )
                self._compiled_fns["jagged_cand_cross_post"] = torch.compile(
                    _jagged_cand_cross_post_fn, dynamic=True, mode=mode
                )
            self._compiled_fns["jagged_blk_pre"] = torch.compile(_jagged_blk_pre_fn, dynamic=True, mode=mode)
            self._compiled_fns["jagged_blk_post"] = torch.compile(_jagged_blk_post_fn, dynamic=True, mode=mode)
            self._compiled_fns["jagged_trunk_pack"] = torch.compile(_jagged_trunk_pack_fn, dynamic=True, mode=mode)
            self._compiled_fns["jagged_trunk_unpack"] = torch.compile(_jagged_trunk_unpack_fn, dynamic=True, mode=mode)
            self._compiled_fns["jagged_cand_pre"] = torch.compile(_jagged_cand_pre_fn, dynamic=True, mode=mode)
            self._compiled_fns["jagged_cand_post"] = torch.compile(_jagged_cand_post_fn, dynamic=True, mode=mode)

            if self.use_pw_mv:
                self._compiled_fns["core_and_pw_mv"] = torch.compile(
                    _core_and_pw_mv_fn, dynamic=True, mode=mode
                )
            self._compiled_fns["jagged_ent_pma_prep"] = torch.compile(
                _jagged_ent_pma_prep_fn, dynamic=True, mode=mode
            )
            self._compiled_fns["jagged_pma_post_and_ca_pre"] = torch.compile(
                _jagged_pma_post_and_ca_pre_fn, dynamic=True, mode=mode
            )
            if len(self.encoder.blocks) > 0:
                self._compiled_fns["jagged_ca_post_and_trunk_enter"] = torch.compile(
                    _jagged_ca_post_and_trunk_enter_fn, dynamic=True, mode=mode
                )
                self._compiled_fns["jagged_blk_post_pre"] = torch.compile(
                    _jagged_blk_post_pre_fn, dynamic=True, mode=mode
                )
                self._compiled_fns["jagged_blk_last_post_unpack_post_trunk"] = torch.compile(
                    _jagged_blk_last_post_unpack_post_trunk_fn, dynamic=True, mode=mode
                )
            self._compiled_fns["jagged_cand_pre_and_qkv"] = torch.compile(
                _jagged_cand_pre_and_qkv_fn, dynamic=True, mode=mode
            )
            self._compiled_fns["jagged_cand_cross_post_and_post"] = torch.compile(
                _jagged_cand_cross_post_and_post_fn, dynamic=True, mode=mode
            )

            self._compiled_fns["vh_train"] = torch.compile(_vh_train_fn, dynamic=True, mode=mode)
            self._compiled_fns["vh_infer_pub"] = torch.compile(_vh_infer_pub_fn, dynamic=True, mode=mode)
            self._compiled_fns["vh_infer_priv"] = torch.compile(_vh_infer_priv_fn, dynamic=True, mode=mode)
            self._compiled_has_triton = bool(has_triton)
            self._compiled_fh_mods = (fh_p, fh_r, fh_det)
            self._compiled_batch_sizes = set(int(b) for b in allowed_batch_sizes) if allowed_batch_sizes else None
            return True
        except Exception:
            self._compiled_fns.clear()
            self._compiled_batch_sizes = None
            self._compiled_has_triton = False
            self._compiled_fh_mods = (None, None, True)
            return False

    def disable_compiled_subgraphs(self) -> None:
        self._compiled_fns.clear()
        self._compiled_batch_sizes = None
        self._compiled_has_triton = False
        self._compiled_fh_mods = (None, None, True)
        if self._policy_graph_runner is not None:
            self._policy_graph_runner.invalidate()
            self._policy_graph_runner = None
        if self._infer_graph_runner is not None:
            self._infer_graph_runner.invalidate()
            self._infer_graph_runner = None

    def attach_graph_runners(
        self,
        device: torch.device,
        *,
        policy_buckets: tuple[int, ...] | None = (4, 8, 16, 32, 64),
        infer_buckets: tuple[int, ...] | None = (4, 8, 16, 32, 64),
    ) -> None:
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

    def pub_res_value(
        self,
        g: torch.Tensor,
        mode: torch.Tensor,
        decision_type: torch.Tensor,
    ) -> torch.Tensor:
        if self.pub_res_head is None:
            return g.new_zeros((g.shape[0],))
        is_combat_run = (mode.to(torch.int64) == 1) & (
            (decision_type.to(torch.int64) == 0) | (decision_type.to(torch.int64) == 8)
        )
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
        is_macro = self._is_macro_decision(decision_type)
        mode = str(self.cfg.pub_value_mode).lower()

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
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if use_priv and priv_feats is not None:
            priv = self.priv_proj(priv_feats.to(g.dtype)).to(g.dtype)
        else:
            priv = torch.zeros_like(g)

        x = torch.cat([g, priv], dim=-1)
        is_macro = self._is_macro_decision(decision_type)

        if self.use_factored_combat_critic and self.priv_combat_win_head is not None and self.priv_combat_dv_hl is not None:
            vm = self.value_mlp_macro(x).squeeze(-1)
            if self.hl_mode == "off":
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        value, v_scalar, hl_logits, aux, _, _, _ = self._value_heads_impl(
            g,
            decision_type,
            priv_feats=priv_feats,
            hl_detach=hl_detach,
            use_priv=use_priv,
            compute_aux=compute_aux,
        )
        return value, v_scalar, hl_logits, aux

    def _forward_impl(
        self,
        batch: dict[str, torch.Tensor],
        *,
        packed: bool,
        hl_detach: bool = True,
        use_priv: bool = True,
        compute_aux: bool = True,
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

        dt = _work_dtype(tok_feats)
        content = self.encoder.content_table_emb(dt)
        is_onnx = torch.onnx.is_in_onnx_export()
        B_cur = int(tok_ints.shape[0]) if (packed and not is_onnx) else 0
        v2_counts = (
            compute_v2_counts_torch(
                batch, n_core=int(self.cfg.n_core), n_pools=int(self.cfg.n_pools)
            )
            if (packed and not is_onnx)
            else None
        )
        can_compile = bool(
            packed
            and tok_ints.is_cuda
            and bool(self._compiled_fns)
            and self._compiled_has_triton
            and (not is_onnx)
            and (self.training or B_cur >= 65)
        )
        active_compiled = self._compiled_fns if can_compile else None
        cand_hd = int(self.cand_head.cand_cross_attn.attn.head_dim)
        jag_min_b = int(self.encoder._jagged_min_b_train if self.training else self.encoder._jagged_min_b_infer)
        cand_jagged_ok = bool(
            packed
            and (not is_onnx)
            and tok_ints.is_cuda
            and B_cur >= jag_min_b
            and dt in (torch.bfloat16, torch.float16)
            and bool(self.cfg.use_sdpa)
            and bool(self.cand_head.cand_cross_attn.use_sdpa)
            and cand_hd % 8 == 0
            and cand_hd <= 256
        )
        need_dense_ent_mem = bool(compute_logits and not cand_jagged_ok)
        e_core, h_core, core_valid, ent_mem, ent_valid, g, jagged_ctx = self.encoder.forward_with_jagged_ctx(
            tok_ints,
            tok_feats,
            pool_ids,
            pool_feats,
            pool_counts,
            mode,
            decision,
            pw_ints=pw_ints,
            pw_feats=pw_feats,
            mv_ints=mv_ints,
            mv_feats=mv_feats,
            packed_entities=packed,
            content=content,
            v2_counts=v2_counts,
            compiled_fns=active_compiled,
            need_dense_ent_mem=need_dense_ent_mem,
        )

        if compute_logits:
            if packed:
                logits, fh = self.cand_head.forward_packed(
                    h_core,
                    core_valid,
                    ent_mem,
                    ent_valid,
                    g,
                    cand_refs,
                    cand_feats,
                    cand_mask,
                    decision,
                    content,
                    fh_pred_mod=self.fh_pred,
                    fh_res_mod=self.fh_res,
                    fh_detach=bool(self.cfg.fh_detach),
                    v2_counts=v2_counts,
                    jagged_ctx=jagged_ctx,
                    compiled_fns=active_compiled,
                    compiled_fh_mods=self._compiled_fh_mods,
                )
            else:
                logits, fh = self.cand_head.forward_dense(
                    h_core,
                    core_valid,
                    ent_mem,
                    ent_valid,
                    g,
                    cand_refs,
                    cand_feats,
                    cand_mask,
                    decision,
                    content,
                    fh_pred_mod=self.fh_pred,
                    fh_res_mod=self.fh_res,
                    fh_detach=bool(self.cfg.fh_detach),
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
                "e_core": e_core,
            }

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
                "e_core": e_core,
            }

        v_res = self.pub_res_value(g, mode, decision)
        need_pub_hl = bool(compute_pub_hl) if compute_pub_hl is not None else bool(use_priv and compute_aux)
        can_vh = bool(can_compile and g.is_cuda)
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
                    g, decision, hl_detach=hl_detach, compute_hl=True
                )
                factored_macro = self.factored_macro_head(g) if self.factored_macro_head is not None else None
                v_priv, v_priv_scalar, priv_hl_logits, aux, priv_win_logit, priv_dv_hl_logits, priv_dv = (
                    self._value_heads_impl(
                        g, decision, priv_t, hl_detach=hl_detach, use_priv=True, compute_aux=True
                    )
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
                "e_core": e_core,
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
                    g, decision, hl_detach=hl_detach, compute_hl=need_pub_hl
                )
                v_priv, v_priv_scalar, priv_hl_logits, aux, priv_win_logit, priv_dv_hl_logits, priv_dv = (
                    self._value_heads_impl(
                        g, decision, priv_t, hl_detach=hl_detach, use_priv=True, compute_aux=False
                    )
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
                "e_core": e_core,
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
                g, decision, hl_detach=hl_detach, compute_hl=need_pub_hl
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
            "e_core": e_core,
        }

    def forward_packed(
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
        return self._forward_impl(
            batch,
            packed=True,
            hl_detach=hl_detach,
            use_priv=use_priv,
            compute_aux=compute_aux,
            compute_logits=compute_logits,
            compute_values=compute_values,
            only_res=only_res,
            compute_pub_hl=compute_pub_hl,
        )

    def forward_dense(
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
        return self._forward_impl(
            batch,
            packed=False,
            hl_detach=hl_detach,
            use_priv=use_priv,
            compute_aux=compute_aux,
            compute_logits=compute_logits,
            compute_values=compute_values,
            only_res=only_res,
            compute_pub_hl=compute_pub_hl,
        )

    def forward_static_infer(
        self,
        batch: dict[str, torch.Tensor],
        use_priv: bool = False,
        compute_values: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Strictly static-shape dense inference path (zero `.nonzero()` / `.item()`, no `None` values) for CUDA Graphs."""
        out = self.forward_dense(
            batch,
            hl_detach=True,
            use_priv=use_priv,
            compute_aux=False,
            compute_logits=True,
            compute_values=compute_values,
        )
        return {k: v for k, v in out.items() if v is not None}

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
        if torch.onnx.is_in_onnx_export():
            return self.forward_dense(
                batch,
                hl_detach=hl_detach,
                use_priv=use_priv,
                compute_aux=compute_aux,
                compute_logits=compute_logits,
                compute_values=compute_values,
                only_res=only_res,
                compute_pub_hl=compute_pub_hl,
            )
        return self.forward_packed(
            batch,
            hl_detach=hl_detach,
            use_priv=use_priv,
            compute_aux=compute_aux,
            compute_logits=compute_logits,
            compute_values=compute_values,
            only_res=only_res,
            compute_pub_hl=compute_pub_hl,
        )


__all__ = ["UnifiedNetV2"]
