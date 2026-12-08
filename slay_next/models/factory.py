"""Unified Model Factory & Checkpoint Loader supporting both v1 (`UnifiedNet`) and v2 (`UnifiedNetV2`)."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from slay_next.models.v1 import (
    UnifiedConfig,
    UnifiedNet,
    load_unified_state_dict_compat,
)
from slay_next.models.v2 import UnifiedNetV2, UnifiedV2Config

UnifiedModel = UnifiedNet | UnifiedNetV2
AnyUnifiedConfig = UnifiedConfig | UnifiedV2Config


def _infer_arch_version(
    cfg_dict: Mapping[str, Any] | None,
    state_dict: Mapping[str, Any] | None = None,
) -> str:
    if cfg_dict is not None:
        raw_arch = cfg_dict.get("arch_version")
        if raw_arch is not None and str(raw_arch).strip():
            return str(raw_arch).strip().lower()
    if state_dict is not None:
        for k in state_dict.keys():
            ks = str(k)
            if ".attn.q_proj." in ks or ".ffn.w_gate." in ks or ks.startswith(("encoder.", "cand_head.")):
                return "v2"
    return "v1"


def config_from_dict(
    cfg_dict: Mapping[str, Any] | None,
    *,
    state_dict: Mapping[str, Any] | None = None,
) -> AnyUnifiedConfig:
    """Construct `UnifiedConfig` (`v1`) or `UnifiedV2Config` (`v2`) from a config dict (+ optional state_dict)."""
    d = dict(cfg_dict or {})
    if state_dict is not None and "use_factored_combat_critic" not in d:
        if "pub_combat_win_head.0.weight" in state_dict:
            d["use_factored_combat_critic"] = True
    if state_dict is not None and "use_domain_aux" not in d:
        if any(str(k).startswith("encoder.domain_aux.") for k in state_dict.keys()):
            d["use_domain_aux"] = True
    arch = _infer_arch_version(d, state_dict=state_dict)
    if arch == "v2":
        if state_dict is not None and d.get("pub_hl_macro_bins") is None:
            bc = state_dict.get("pub_value_hl_macro.bin_centers")
            if isinstance(bc, torch.Tensor):
                n_bc = int(bc.numel())
                base_bins = int(d.get("hl_bins", 51) or 51)
                if n_bc >= 5 and n_bc != base_bins:
                    d["pub_hl_macro_bins"] = n_bc
        filtered = {k: v for k, v in d.items() if k in UnifiedV2Config.__dataclass_fields__}
        return UnifiedV2Config(**filtered)
    if arch == "v1":
        filtered = {k: v for k, v in d.items() if k in UnifiedConfig.__dataclass_fields__}
        return UnifiedConfig(**filtered)
    raise ValueError(f"Unsupported arch_version '{arch}'; expected 'v1' or 'v2'")


def build_unified_model(
    cfg_or_dict: AnyUnifiedConfig | Mapping[str, Any] | None = None,
) -> UnifiedModel:
    """Instantiate `UnifiedNet` (`v1`) or `UnifiedNetV2` (`v2`) from config object or dict."""
    if isinstance(cfg_or_dict, UnifiedV2Config):
        return UnifiedNetV2(cfg_or_dict)
    if isinstance(cfg_or_dict, UnifiedConfig):
        return UnifiedNet(cfg_or_dict)
    if cfg_or_dict is None:
        return UnifiedNet(UnifiedConfig())
    if isinstance(cfg_or_dict, Mapping):
        cfg = config_from_dict(cfg_or_dict)
        return build_unified_model(cfg)
    raise TypeError(f"Unsupported config type for build_unified_model: {type(cfg_or_dict).__name__}")


def load_unified_checkpoint(
    ckpt_or_path: str | Path | Mapping[str, Any],
    *,
    device: torch.device | str = "cpu",
    prefer_ema: bool = True,
) -> tuple[UnifiedModel, dict[str, Any]]:
    """Load a v1 or v2 checkpoint path or payload dict -> `(net_on_device, payload)`."""
    if isinstance(ckpt_or_path, Mapping):
        payload = dict(ckpt_or_path)
    else:
        payload = torch.load(str(ckpt_or_path), map_location="cpu", weights_only=False)
        if not isinstance(payload, dict):
            raise RuntimeError(f"Checkpoint {ckpt_or_path} did not deserialize to a dict")

    ema_sd = payload.get("ema")
    if prefer_ema and isinstance(ema_sd, Mapping) and len(ema_sd) > 0:
        state: Mapping[str, Any] = ema_sd
    else:
        cand_sd = payload.get("model_state_dict")
        if isinstance(cand_sd, Mapping) and len(cand_sd) > 0:
            state = cand_sd
        else:
            cand_sd2 = payload.get("state_dict")
            if isinstance(cand_sd2, Mapping) and len(cand_sd2) > 0:
                state = cand_sd2
            else:
                state = payload

    if not isinstance(state, Mapping) or len(state) == 0:
        raise RuntimeError(f"Checkpoint missing valid model weights (prefer_ema={prefer_ema})")

    cfg_dict = payload.get("model_config") or payload.get("cfg") or {}
    cfg = config_from_dict(cfg_dict if isinstance(cfg_dict, Mapping) else {}, state_dict=state)
    net = build_unified_model(cfg)
    load_unified_state_dict_compat(net, dict(state))
    net = net.to(torch.device(device))
    return net, payload


__all__ = [
    "AnyUnifiedConfig",
    "UnifiedConfig",
    "UnifiedModel",
    "UnifiedNet",
    "UnifiedNetV2",
    "UnifiedV2Config",
    "build_unified_model",
    "config_from_dict",
    "load_unified_checkpoint",
]
