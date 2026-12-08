"""Configuration for Wave C `UnifiedNetV2` (`arch_version = "v2"`)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from slay_next.models.v1.config import (
    _ASC_FILM_THRESHOLDS,
    CAND_FEAT_DIM,
    CONTENT_DIM,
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
    VOCAB_SIZE,
)


@dataclass
class UnifiedV2Config:
    arch_version: str = "v2"
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    d_ff: int = 1024
    d_cand: int | None = None
    d_ff_cand: int | None = None
    n_heads_cand: int | None = None
    pw_mv_mode: str = "cross_attn"
    vocab_size: int = VOCAB_SIZE
    content_dim: int = CONTENT_DIM
    n_core: int = N_CORE
    n_pools: int = N_POOLS
    pool_cap: int = POOL_CAP
    n_cands: int = N_CANDS
    tok_feat_dim: int = TOK_FEAT_DIM
    pool_feat_dim: int = POOL_FEAT_DIM
    cand_feat_dim: int = CAND_FEAT_DIM
    priv_dim: int = PRIV_DIM
    pw_cap: int = PW_CAP
    pw_feat_dim: int = PW_FEAT_DIM
    mv_cap: int = MV_CAP
    mv_feat_dim: int = MV_FEAT_DIM
    use_pw_mv: bool = True
    hl_bins: int = 51
    hl_min: float = -1.5
    hl_max: float = 3.5
    hl_sigma: float = 0.75
    hl_mode: str = "calibrated"
    pub_value_mode: str = "blend"
    hl_macro_min: float = 0.0
    hl_macro_max: float = 4.0
    pub_hl_macro_min: float = 0.0
    pub_hl_macro_max: float = 4.0
    pub_hl_macro_bins: int | None = None
    hl_combat_min: float | None = None
    hl_combat_max: float | None = None
    pub_hl_combat_min: float | None = None
    pub_hl_combat_max: float | None = None
    use_factored_combat_critic: bool = True
    use_factored_macro_critic: bool = True
    use_asc_film: bool = True
    asc_film_hidden: int = 48
    use_domain_aux: bool = False
    use_sdpa: bool = True
    use_combat_res_head: bool = False
    use_future_head: bool = False
    fh_dims: int = FH_DIMS
    fh_detach: bool = True
    fh_mode: str = "legacy"
    fh_horizon: int = 12
    use_proto_pool: bool = False
    use_synergy_attn: bool = False
    n_kinds: int = 8
    n_decisions: int = 12
    n_modes: int = 2
    m_ent_buckets: tuple[int, ...] = (32, 64, 96)
    c_buckets: tuple[int, ...] = (16, 24, 32, 76)
    cand_logit_cap: float = 12.0

    @property
    def eff_d_cand(self) -> int:
        return int(self.d_model if self.d_cand is None else self.d_cand)

    @property
    def eff_d_ff_cand(self) -> int:
        return int(self.d_ff if self.d_ff_cand is None else self.d_ff_cand)

    @property
    def eff_n_heads_cand(self) -> int:
        return int(self.n_heads if self.n_heads_cand is None else self.n_heads_cand)

    def __post_init__(self) -> None:
        self.arch_version = "v2"
        if int(self.d_model) <= 0 or int(self.n_heads) <= 0 or int(self.d_ff) <= 0:
            raise ValueError(
                f"UnifiedV2Config: d_model ({self.d_model}), n_heads ({self.n_heads}), and d_ff ({self.d_ff}) must be > 0"
            )
        if int(self.d_model) % int(self.n_heads) != 0:
            raise ValueError(f"UnifiedV2Config: d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        self.d_cand = None if self.d_cand is None else int(self.d_cand)
        self.d_ff_cand = None if self.d_ff_cand is None else int(self.d_ff_cand)
        self.n_heads_cand = None if self.n_heads_cand is None else int(self.n_heads_cand)
        self.pw_mv_mode = str(self.pw_mv_mode or "cross_attn").strip().lower()
        if self.pw_mv_mode not in ("cross_attn", "owner_scatter"):
            raise ValueError(
                f"UnifiedV2Config: unsupported pw_mv_mode '{self.pw_mv_mode}'; expected 'cross_attn' or 'owner_scatter'"
            )
        if self.eff_d_cand <= 0 or self.eff_d_ff_cand <= 0 or self.eff_n_heads_cand <= 0:
            raise ValueError(
                f"UnifiedV2Config: eff_d_cand ({self.eff_d_cand}), eff_d_ff_cand ({self.eff_d_ff_cand}), "
                f"and eff_n_heads_cand ({self.eff_n_heads_cand}) must be > 0"
            )
        if self.eff_d_cand % self.eff_n_heads_cand != 0:
            raise ValueError(
                f"UnifiedV2Config: eff_d_cand ({self.eff_d_cand}) must be divisible by eff_n_heads_cand ({self.eff_n_heads_cand})"
            )
        self.use_pw_mv = bool(self.use_pw_mv)
        self.use_factored_combat_critic = bool(self.use_factored_combat_critic)
        self.use_factored_macro_critic = bool(self.use_factored_macro_critic)
        self.use_asc_film = bool(self.use_asc_film)
        self.use_domain_aux = bool(self.use_domain_aux)
        self.use_sdpa = bool(self.use_sdpa)
        self.use_combat_res_head = bool(self.use_combat_res_head)
        self.use_future_head = bool(self.use_future_head)
        self.use_proto_pool = False
        self.use_synergy_attn = False
        self.hl_mode = str(self.hl_mode or "calibrated").strip().lower()
        if self.hl_mode not in ("legacy", "off", "calibrated"):
            raise ValueError(f"Unsupported hl_mode '{self.hl_mode}'; expected 'legacy', 'off', or 'calibrated'")
        if self.pub_hl_macro_bins is not None:
            self.pub_hl_macro_bins = int(self.pub_hl_macro_bins)
            if self.pub_hl_macro_bins < 5:
                raise ValueError(f"UnifiedV2Config: pub_hl_macro_bins ({self.pub_hl_macro_bins}) must be >= 5")
            if self.pub_hl_macro_bins != int(self.hl_bins) and not self.use_factored_combat_critic:
                raise ValueError(
                    f"UnifiedV2Config: pub_hl_macro_bins ({self.pub_hl_macro_bins}) != hl_bins ({self.hl_bins}) "
                    "requires use_factored_combat_critic=True"
                )
        self.pub_value_mode = str(self.pub_value_mode or "blend").strip().lower()
        if self.pub_value_mode not in ("mse", "hl", "blend"):
            raise ValueError(f"Unsupported pub_value_mode '{self.pub_value_mode}'; expected 'mse', 'hl', or 'blend'")
        mode = str(self.fh_mode or "legacy").strip().lower()
        if mode == "horizon12":
            self.fh_mode = "horizon12"
            if int(self.fh_dims) == FH_DIMS:
                self.fh_dims = FH_DIMS_HORIZON12
        else:
            self.fh_mode = "legacy"
        self.fh_horizon = max(1, int(self.fh_horizon))
        self.m_ent_buckets = tuple(sorted(int(x) for x in self.m_ent_buckets))
        self.c_buckets = tuple(sorted(int(x) for x in self.c_buckets))
        self.cand_logit_cap = max(1e-3, float(self.cand_logit_cap))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "_ASC_FILM_THRESHOLDS",
    "CAND_FEAT_DIM",
    "CONTENT_DIM",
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
    "VOCAB_SIZE",
    "UnifiedV2Config",
]
