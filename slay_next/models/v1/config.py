"""Configuration and wire constants for Epoch 8–16 v1 `UnifiedNet`."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from slay_next.models.content_table import CONTENT_DIM, VOCAB_SIZE

N_CORE = 36
N_POOLS = 5
POOL_CAP = 48
N_CANDS = 76
TOK_FEAT_DIM = 32
POOL_FEAT_DIM = 4
CAND_FEAT_DIM = 16
PRIV_DIM = 48
PW_CAP = 32
PW_FEAT_DIM = 4
MV_CAP = 16
MV_FEAT_DIM = 8
MV_TYPE_VOCAB = 16
FH_DIMS = 4
FH_DIMS_HORIZON12 = 5

_ASC_FILM_THRESHOLDS: tuple[float, ...] = (
    1.0, 2.0, 4.0, 5.0, 7.0, 10.0, 11.0, 12.0, 13.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0
)

_PUBLIC_INFER_KEYS: tuple[str, ...] = (
    "tok_ints",
    "tok_feats",
    "pool_ids",
    "pool_feats",
    "pool_counts",
    "cand_refs",
    "cand_feats",
    "cand_mask",
    "mode",
    "decision_type",
    "pw_ints",
    "pw_feats",
    "mv_ints",
    "mv_feats",
)


@dataclass
class UnifiedConfig:
    vocab_size: int = VOCAB_SIZE
    content_dim: int = CONTENT_DIM
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 1024
    n_core: int = N_CORE
    n_pools: int = N_POOLS
    pool_cap: int = POOL_CAP
    n_cands: int = N_CANDS
    tok_feat_dim: int = TOK_FEAT_DIM
    pool_feat_dim: int = POOL_FEAT_DIM
    cand_feat_dim: int = CAND_FEAT_DIM
    priv_dim: int = PRIV_DIM
    hl_bins: int = 51
    hl_min: float = -1.5
    hl_max: float = 3.5
    hl_sigma: float = 0.75
    use_future_head: bool = True
    fh_dims: int = FH_DIMS
    fh_detach: bool = True
    fh_mode: str = "legacy"  # "legacy" | "horizon12"
    fh_horizon: int = 12
    n_kinds: int = 8
    n_decisions: int = 12
    n_modes: int = 2
    pub_value_mode: str = "mse"  # "mse" | "hl" | "blend"
    hl_mode: str = "legacy"  # "legacy" | "off" | "calibrated"
    hl_combat_min: float | None = None
    hl_combat_max: float | None = None
    hl_macro_min: float | None = None
    hl_macro_max: float | None = None
    pub_hl_combat_min: float | None = None
    pub_hl_combat_max: float | None = None
    pub_hl_macro_min: float | None = None
    pub_hl_macro_max: float | None = None
    use_factored_macro_critic: bool = False
    use_factored_combat_critic: bool = False
    use_sdpa: bool = False
    use_synergy_attn: bool = False
    synergy_scope: str = "all"  # "all" | "deck_relic"
    # Wave 2B Zero-Drift Lightweight Multi-Prototype Pool + Low-Rank Macro Synergy
    use_proto_pool: bool = False
    proto_deck_k: int = 4
    proto_relic_k: int = 2
    proto_key_dim: int = 64
    proto_syn_rank: int = 32
    # Wave 4A Zero-Drift Ascension 16-dim Threshold FiLM Conditioning (computed directly from tok_feats[:,1,16])
    use_asc_film: bool = False
    asc_film_hidden: int = 48
    use_combat_res_head: bool = False
    pw_cap: int = PW_CAP
    pw_feat_dim: int = PW_FEAT_DIM
    mv_cap: int = MV_CAP
    mv_feat_dim: int = MV_FEAT_DIM
    use_pw_mv: bool | None = None
    arch_version: str = "v1"

    def __post_init__(self) -> None:
        self.arch_version = str(self.arch_version or "v1").strip().lower()
        if self.use_pw_mv is None:
            self.use_pw_mv = int(self.vocab_size) >= 1024
        else:
            self.use_pw_mv = bool(self.use_pw_mv)
        mode = str(self.fh_mode or "legacy").strip().lower()
        if mode == "horizon12":
            self.fh_mode = "horizon12"
            if int(self.fh_dims) == FH_DIMS:
                self.fh_dims = FH_DIMS_HORIZON12
        else:
            self.fh_mode = "legacy"
        self.fh_horizon = max(1, int(self.fh_horizon))
        self.use_factored_combat_critic = bool(self.use_factored_combat_critic)
        if self.use_factored_combat_critic:
            if self.hl_macro_min is None:
                self.hl_macro_min = 0.0
            if self.hl_macro_max is None:
                self.hl_macro_max = 4.0
            if self.pub_hl_macro_min is None:
                self.pub_hl_macro_min = 0.0
            if self.pub_hl_macro_max is None:
                self.pub_hl_macro_max = 4.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
