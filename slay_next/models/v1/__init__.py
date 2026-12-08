"""Modular v1 `UnifiedNet` package preserving all Wave A & Wave B features verbatim."""
from __future__ import annotations

from slay_next.models.v1.compat import (
    load_unified_state_dict_compat,
    remap_hl_proj_weights_for_shifted_bins,
)
from slay_next.models.v1.config import (
    _ASC_FILM_THRESHOLDS,
    _PUBLIC_INFER_KEYS,
    CAND_FEAT_DIM,
    FH_DIMS,
    FH_DIMS_HORIZON12,
    MV_CAP,
    MV_FEAT_DIM,
    MV_TYPE_VOCAB,
    N_CANDS,
    N_CORE,
    N_POOLS,
    POOL_CAP,
    POOL_FEAT_DIM,
    PRIV_DIM,
    PW_CAP,
    PW_FEAT_DIM,
    TOK_FEAT_DIM,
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
from slay_next.models.v1.model import UnifiedNet, UnifiedOnnxWrapper
from slay_next.models.v1.runners import (
    PolicyArgmaxGraphInference,
    StaticGraphInference,
    _BaseCudaGraphRunner,
)

__all__ = [
    "CAND_FEAT_DIM",
    "FH_DIMS",
    "FH_DIMS_HORIZON12",
    "MV_CAP",
    "MV_FEAT_DIM",
    "MV_TYPE_VOCAB",
    "N_CANDS",
    "N_CORE",
    "N_POOLS",
    "POOL_CAP",
    "POOL_FEAT_DIM",
    "PRIV_DIM",
    "PW_CAP",
    "PW_FEAT_DIM",
    "TOK_FEAT_DIM",
    "PolicyArgmaxGraphInference",
    "RMSNorm",
    "StaticGraphInference",
    "UnifiedConfig",
    "UnifiedNet",
    "UnifiedOnnxWrapper",
    "UnifiedTransformerBlock",
    "_ASC_FILM_THRESHOLDS",
    "_BaseCudaGraphRunner",
    "_COMPILED_JAGGED_CACHE",
    "_PUBLIC_INFER_KEYS",
    "_jagged_final_fn",
    "_jagged_post_fn",
    "_jagged_pre_fn",
    "_work_dtype",
    "load_unified_state_dict_compat",
    "remap_hl_proj_weights_for_shifted_bins",
]
