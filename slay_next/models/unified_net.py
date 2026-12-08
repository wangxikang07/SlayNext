"""Backward-compatible re-export facade for v1 `UnifiedNet` (`slay_next.models.v1`).

Preserves every public and private symbol imported across `slay_next/`, `tools/`,
`scripts/`, and `tests/`. New code should prefer `slay_next.models.factory` or
`slay_next.models.v1` / `slay_next.models.v2` directly.
"""
from __future__ import annotations

from slay_next.models.content_table import CONTENT_DIM, VOCAB_SIZE, load_content_prior
from slay_next.models.hl_gauss import HLGaussValueHead
from slay_next.models.triton_kernels import (
    TRITON_AVAILABLE,
    triton_pool_csr_mean,
    triton_proto_csr_attn,
)
from slay_next.models.v1 import (  # noqa: F401
    _ASC_FILM_THRESHOLDS,
    _COMPILED_JAGGED_CACHE,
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
    PolicyArgmaxGraphInference,
    RMSNorm,
    StaticGraphInference,
    UnifiedConfig,
    UnifiedNet,
    UnifiedOnnxWrapper,
    UnifiedTransformerBlock,
    _BaseCudaGraphRunner,
    _jagged_final_fn,
    _jagged_post_fn,
    _jagged_pre_fn,
    _work_dtype,
    load_unified_state_dict_compat,
    remap_hl_proj_weights_for_shifted_bins,
)
