"""Epoch 8+ Unified Training Entrypoint (Shared Core+Pool Transformer, Muon+Adam, bf16, RustVecUnifiedEnv)."""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import SIM_VERSION, assert_engine_matches
from slay_next.export.export_onnx import export_unified_onnx
from slay_next.models.factory import (
    AnyUnifiedConfig,
    UnifiedModel,
    _infer_arch_version,
    build_unified_model,
    config_from_dict,
    load_unified_checkpoint,
)
from slay_next.models._schema_constants import (
    CANONICAL_RELICS,
    UNIFIED_CARD_BASE,
    UNIFIED_EVENT_BASE,
    UNIFIED_MONSTER_BASE,
    UNIFIED_RELIC_BASE,
)
from slay_next.models.unified_net import StaticGraphInference, load_unified_state_dict_compat
from slay_next.models.v2.jagged import V2_COUNTS_KEY, compute_v2_counts_np
from slay_next.training.async_collector import AsyncRolloutCollector
from slay_next.training.macro_replay import UnifiedAuxReplayBuffer, run_ppg_auxiliary_phase
from slay_next.training.macro_vine import (
    compute_vine_slot_mults,
    run_macro_vine_batch,
    select_macro_vine_slots,
    spawn_macro_vine_groups,
)
from slay_next.training.muon import HybridMuonAdam, _make_adam, enable_compiled_orthogonalize
from slay_next.training.ppo_explore import (
    behavior_log_probs_all,
    compute_choice_uniform_probs,
    parse_kind_float_table,
)
from slay_next.training.ppo_reservoirs import parse_fork_bucket_weights
from slay_next.training.reanalyze_worker import (
    run_frontier_reanalyze_step,
    score_frontier_reanalyze_priority,
)
from slay_next.training.sys_perf import (
    GpuPowerWatchdog,
    TrainingKeepAwake,
    configure_training_process,
    format_sys_perf_banner,
    pin_current_thread_to_ecores,
)
from slay_next.training.unified_ppo import (
    PRIV_DIM,
    UNIFIED_WIRE_BYTES,
    _WIRE_DTYPE,
    CombatPracticeReservoir,
    EMAModel,
    FightEndCenter,
    OuterDisplacementTracker,
    PinnedBatchUnpacker,
    PinnedWireStaging,
    RunCheckpointReservoir,
    UnifiedRewardConfig,
    compute_dual_chain_gae,
    compute_full_run_step_reward,
    decode_wire_contiguous,
    enable_compiled_ppo_loss,
    spawn_is_tree_from_vec,
    update_unified_ppo,
)

_ZERO_TREE_PI = np.zeros((76,), dtype=np.float32)
_ZERO_TREE_PI.setflags(write=False)


def _load_rare_exclude_vids() -> frozenset[int]:
    """Resolve starter/bane card and Burning Blood token IDs directly from schema."""
    schema_path = ROOT / "schema" / "unified_schema.json"
    with schema_path.open("r", encoding="utf-8") as fh:
        cards = json.load(fh)["cards"]
    vids = {UNIFIED_CARD_BASE + cards.index(name) for name in ("Strike_R", "Defend_R", "Bash", "AscendersBane")}
    vids.add(UNIFIED_RELIC_BASE + CANONICAL_RELICS.index("burningblood"))
    return frozenset(vids)


_RARE_EXCLUDE_VIDS: frozenset[int] = _load_rare_exclude_vids()

DECISION_NAMES = {
    0: "COMBAT",
    1: "MAP",
    2: "CAMPFIRE",
    3: "SHOP",
    4: "EVENT",
    5: "CARD",
    6: "TREASURE",
    7: "BOSS_RELIC",
    8: "COMBAT_SEL",
    9: "DECK_SEL",
    10: "NEOW",
    11: "DECK_REMOVE",
}


def _collect_provenance(
    args: argparse.Namespace,
    pyd_md5: str,
    recipe_info: dict[str, str] | None = None,
) -> dict[str, Any]:
    git_sha = "unknown"
    git_tree = "unknown"
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(ROOT), text=True).strip()
        git_tree = "dirty" if dirty else "clean"
    except Exception:
        pass
    out: dict[str, Any] = {
        "sim_version": SIM_VERSION,
        "git_sha": git_sha,
        "git_tree": git_tree,
        "pyd_md5": pyd_md5[:16],
        "knobs": {
            "arch_version": str(getattr(args, "arch_version", "v1") or "v1"),
            "k_envs": int(args.k_envs),
            "target_decisions": int(args.target_decisions),
            "minibatch": int(args.minibatch),
            "grad_accum": int(args.grad_accum),
            "epochs": int(args.epochs),
            "pub_value_mode": str(args.pub_value_mode),
            "pub_hl_beta_end": float(args.pub_hl_beta_end),
            "ema_kl_coef": float(args.ema_kl_coef),
            "ema_decay": float(args.ema_decay),
            "use_sdpa": bool(args.use_sdpa),
            "use_factored_macro_critic": bool(args.use_factored_macro_critic),
            "combat_practice_frac": float(args.combat_practice_frac),
            "fork_frac": float(args.fork_frac),
            "tree_distill_frac": float(args.tree_distill_frac),
            "tree_distill_sims": int(args.tree_distill_sims),
            "tree_distill_coef": float(args.tree_distill_coef),
            "max_wall_sec": float(args.max_wall_sec),
            "scaffold_keys": int(args.scaffold_keys),
            "scaffold_keys_mix": str(getattr(args, "scaffold_keys_mix", "")),
            "eval_scaffold_keys": int(getattr(args, "eval_scaffold_keys", 0)),
            "fork_bucket_weights": str(getattr(args, "fork_bucket_weights", "")),
            "key_shaping_bonus": float(getattr(args, "key_shaping_bonus", 0.0)),
            "ascension": int(args.ascension),
            "ascension_schedule": str(args.ascension_schedule),
            "lr": float(args.lr),
            "muon_lr": float(args.muon_lr),
            "muon_wd": float(getattr(args, "muon_wd", 0.0)),
            "adam_wd": float(getattr(args, "adam_wd", 0.0)),
            "lr_schedule": str(args.lr_schedule),
            "warmup_frac": float(args.warmup_frac),
            "min_lr_mult": float(args.min_lr_mult),
            "ent_combat": float(args.ent_combat),
            "ent_macro": float(args.ent_macro),
            "ent_end_mult": float(args.ent_end_mult),
        },
    }
    if recipe_info:
        out["recipe_path"] = recipe_info.get("recipe_path", "")
        out["recipe_sha256"] = recipe_info.get("recipe_sha256", "")
    return out


def _lr_multiplier(frac: float, schedule: str, warmup_frac: float = 0.05, min_mult: float = 0.15) -> float:
    f = max(0.0, min(1.0, float(frac)))
    if str(schedule) == "constant":
        return 1.0
    w = max(0.0, min(0.5, float(warmup_frac)))
    mn = max(0.0, min(1.0, float(min_mult)))
    if w > 0.0 and f < w:
        return 0.1 + 0.9 * (f / w)
    prog = max(0.0, min(1.0, (f - w) / max(1e-8, 1.0 - w)))
    return mn + 0.5 * (1.0 - mn) * (1.0 + float(np.cos(np.pi * prog)))


def _ent_multiplier(frac: float, end_mult: float = 0.5) -> float:
    f = max(0.0, min(1.0, float(frac)))
    em = max(0.0, min(1.0, float(end_mult)))
    return 1.0 + (em - 1.0) * f


def _append_metrics_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _parse_ascension_schedule(spec: str) -> list[tuple[float, int]]:
    out: list[tuple[float, int]] = []
    for part in str(spec or "").split(","):
        s = part.strip()
        if not s or ":" not in s:
            continue
        f_str, a_str = s.split(":", 1)
        out.append((max(0.0, min(1.0, float(f_str.strip()))), max(0, min(20, int(a_str.strip())))))
    out.sort(key=lambda x: x[0])
    return out


def _scheduled_ascension(base_asc: int, schedule: list[tuple[float, int]], frac: float) -> int:
    if not schedule:
        return max(0, min(20, int(base_asc)))
    cur = schedule[0][1]
    for f_th, a_val in schedule:
        if frac >= f_th:
            cur = a_val
    return cur


def _parse_batch_stage_schedule(spec: str) -> list[tuple[float, int]]:
    """Parse batch stage schedule `0.45:2,0.75:4` -> sorted `[(frac_th, mult), ...]`."""
    out: list[tuple[float, int]] = []
    for part in str(spec or "").split(","):
        s = part.strip()
        if not s:
            continue
        if ":" not in s:
            raise ValueError(f"Invalid --batch-stage-schedule entry '{s}'; expected 'frac:mult'")
        f_str, m_str = s.split(":", 1)
        f_val = max(0.0, min(1.0, float(f_str.strip())))
        m_val = int(m_str.strip())
        if m_val < 1:
            raise ValueError(f"--batch-stage-schedule multiplier must be >= 1, got {m_val}")
        out.append((f_val, m_val))
    out.sort(key=lambda x: x[0])
    return out


def _scheduled_batch_mult(schedule: list[tuple[float, int]], frac: float) -> int:
    mult = 1
    for f_th, m_val in schedule:
        if float(frac) >= float(f_th):
            mult = int(m_val)
    return max(1, mult)


def _resolve_batch_stage_params(
    base_target_decisions: int,
    base_grad_accum: int,
    eff_batch_mult: int,
    mode: str = "legacy_scale_accum",
) -> tuple[int, int, float]:
    """Resolve `(eff_target_decisions, eff_grad_accum, batch_lr_scale)` for outer batch multiplier."""
    base_td = max(1, int(base_target_decisions))
    base_ga = max(1, int(base_grad_accum))
    m = max(1, int(eff_batch_mult))
    norm_mode = str(mode or "legacy_scale_accum").strip().lower()
    if norm_mode == "legacy_scale_accum":
        return base_td * m, base_ga * m, 1.0 / float(m)
    if norm_mode == "keep_inner_steps":
        return base_td * m, base_ga, 1.0
    if norm_mode == "sqrt_lr_accum":
        return base_td * m, base_ga * m, math.sqrt(float(m))
    raise ValueError(
        f"Unsupported --batch-stage-inner-mode '{mode}'; expected 'legacy_scale_accum', 'keep_inner_steps', or 'sqrt_lr_accum'"
    )


def _scheduled_clip_eps(clip_start: float, clip_end: float, frac: float) -> float:
    """Linearly anneal PPO clip epsilon from `clip_start` to `clip_end` when `clip_end > 0`."""
    c0 = float(clip_start)
    c1 = float(clip_end)
    if c1 < 0.0:
        return c0
    f = max(0.0, min(1.0, float(frac)))
    return c0 + (c1 - c0) * f


def compute_shaping_scale(frac: float, shaping_end_scale: float, anneal_until_frac: float = 1.0) -> float:
    """Linearly anneal intermediate reward shaping from `1.0` to `shaping_end_scale` by `anneal_until_frac`."""
    u = max(1e-6, float(anneal_until_frac))
    prog = float(np.clip(float(frac) / u, 0.0, 1.0))
    return float(1.0 + (float(shaping_end_scale) - 1.0) * prog)


def _apply_shaping_scale(
    reward_cfg: UnifiedRewardConfig,
    *,
    base_floor_bonus: float,
    base_act_clear_bonus: float,
    base_key_shaping_bonus: float,
    frac: float,
    shaping_end_scale: float,
    shaping_anneal_until_frac: float = 1.0,
) -> float:
    """Scale only intermediate shaping bonuses while preserving terminal victory rewards."""
    scale = compute_shaping_scale(frac, shaping_end_scale, shaping_anneal_until_frac)
    reward_cfg.floor_bonus = float(base_floor_bonus) * scale
    reward_cfg.act_clear_bonus = float(base_act_clear_bonus) * scale
    reward_cfg.key_shaping_bonus = float(base_key_shaping_bonus) * scale
    return float(scale)


def compute_within_act_var(returns: np.ndarray, acts: np.ndarray | None) -> float:
    """Compute pooled within-Act variance E[Var(R | Act)] so between-Act progression cannot inflate R^2."""
    r = np.asarray(returns, dtype=np.float64).reshape(-1)
    if r.size < 2:
        return 0.0
    if acts is None:
        return float(np.var(r))
    a = np.asarray(acts).reshape(-1)
    if a.size != r.size:
        return float(np.var(r))
    tot_ss = 0.0
    tot_n = 0
    for act_val in np.unique(a):
        sub = r[a == act_val]
        if sub.size >= 2:
            tot_ss += float(np.var(sub)) * int(sub.size)
            tot_n += int(sub.size)
    if tot_n >= 2:
        return float(tot_ss / float(tot_n))
    return float(np.var(r))


def compute_vpub_combat_dv(
    v_post: np.ndarray,
    v_ref: np.ndarray,
    *,
    rel_eps: float = 0.0,
    clip_abs: float = 0.45,
) -> np.ndarray:
    """Compute bounded post-combat `dv` aligned with Rust `IsTreeSession` WonTerminal semantics."""
    vp = np.asarray(v_post, dtype=np.float32)
    vr = np.asarray(v_ref, dtype=np.float32)
    eps = float(rel_eps)
    lim = float(clip_abs)
    finite = np.isfinite(vp) & np.isfinite(vr)
    diff = vp - vr
    if eps > 0.0:
        denom = np.maximum(np.where(finite, vr, eps), eps)
        raw = diff / denom
    else:
        raw = diff
    clipped = np.clip(raw, -lim, lim).astype(np.float32, copy=False)
    return np.where(finite, clipped, np.nan).astype(np.float32, copy=False)


def resolve_initial_ema_vmacro_r2(
    blob: Mapping[str, Any] | None,
    *,
    resume: bool,
    best_reset: bool,
    pub_macro_target: str = "shaped",
) -> tuple[float, float]:
    """Return `(ema_vmacro_rmse, ema_vmacro_r2)` at startup, avoiding Step-1 alpha jumps on legacy resumes."""
    blob_d = blob or {}
    blob_cfg = blob_d.get("model_config") or blob_d.get("cfg") or {}
    has_factored_resume = bool(
        resume and (not best_reset) and bool(blob_cfg.get("use_factored_combat_critic", False))
    )
    eff_pmt = str(pub_macro_target or "shaped").strip().lower()
    saved_knobs = ((blob_d.get("provenance") or {}).get("knobs") or {}) if has_factored_resume else {}
    saved_pmt = str(saved_knobs.get("pub_macro_target", "shaped") or "shaped").strip().lower()
    if has_factored_resume and saved_pmt != eff_pmt:
        # Public macro target switched (e.g. shaped -> true_terminal): reset to 0.0 so hp_proxy guards recalibration.
        return 1.0, 0.0
    ema_rmse = float(blob_d.get("ema_vmacro_rmse", 1.0)) if has_factored_resume else 1.0
    raw_saved_r2 = blob_d.get("ema_vmacro_r2", None) if has_factored_resume else None
    if raw_saved_r2 is not None and np.isfinite(float(raw_saved_r2)):
        return ema_rmse, float(raw_saved_r2)
    if has_factored_resume and np.isfinite(ema_rmse) and ema_rmse < 0.50:
        # Start near dirA's ending alpha=0.35 (0.05 + 0.25*0.35 = 0.1375) so EMA adapts smoothly.
        return ema_rmse, 0.1375
    return ema_rmse, 0.0


def compute_factored_cv_alpha(
    alpha_raw: float,
    ema_vmacro_r2: float,
    *,
    pub_macro_target: str = "shaped",
) -> float:
    """Resolve factored combat critic blend alpha from fixed override or scale-invariant macro R^2."""
    a_raw = float(alpha_raw)
    if a_raw >= 0.0:
        return float(np.clip(a_raw, 0.0, 1.0))
    r2 = float(ema_vmacro_r2)
    if not np.isfinite(r2):
        return 0.0
    if str(pub_macro_target or "shaped").strip().lower() == "true_terminal":
        # Pure undiscounted MC outcomes carry irreducible Bernoulli noise (oracle R^2 ~0.12-0.15);
        # map [0.015, 0.080] -> [0.0, 1.0] so true_terminal V_pub unlocks on schedule without bootstrapping.
        return float(np.clip((r2 - 0.015) / 0.065, 0.0, 1.0))
    return float(np.clip((r2 - 0.05) / 0.25, 0.0, 1.0))


def _compute_pub_td_lambda(
    session_steps: int,
    *,
    is_true_pub_macro: bool,
    td_lambda: float,
    mc_steps: int,
    warmup_steps: int,
) -> float:
    """Compute per-step TD(lambda) bootstrap weight for V_pub macro returns."""
    td_tgt = float(td_lambda)
    if (not is_true_pub_macro) or td_tgt >= 1.0 - 1e-6:
        return 1.0
    mc_n = max(0, int(mc_steps))
    if int(session_steps) < mc_n:
        return 1.0
    wu_n = max(0, int(warmup_steps))
    if wu_n > 0 and int(session_steps) < (mc_n + wu_n):
        prog = float(int(session_steps) - mc_n + 1) / float(wu_n)
        return float(1.0 + (td_tgt - 1.0) * prog)
    return float(td_tgt)


def reinit_true_pub_macro_heads(net: torch.nn.Module, prior_v: float = 0.30) -> tuple[str, ...]:
    """Re-initialize public macro value heads to a neutral scalar prior (`prior_v`) without touching trunk/combat."""
    reinit_prefixes: list[str] = []
    with torch.no_grad():
        mlp_m = getattr(net, "pub_value_mlp_macro", None)
        if mlp_m is not None:
            last_lin = next((m for m in reversed(list(mlp_m.modules())) if isinstance(m, torch.nn.Linear)), None)
            if last_lin is not None:
                last_lin.weight.zero_()
                if last_lin.bias is not None:
                    last_lin.bias.fill_(float(prior_v))
                reinit_prefixes.append("pub_value_mlp_macro.")
        hl_m = getattr(net, "pub_value_hl_macro", None)
        if hl_m is not None and hasattr(hl_m, "proj") and hasattr(hl_m, "bin_centers"):
            hl_last = next((m for m in reversed(list(hl_m.proj.modules())) if isinstance(m, torch.nn.Linear)), None)
            if hl_last is not None:
                hl_last.weight.zero_()
                if hl_last.bias is not None:
                    bc = hl_m.bin_centers.detach().to(device=hl_last.bias.device, dtype=torch.float32)
                    bc_lo = float(bc.min().item()) + 1e-4
                    bc_hi = float(bc.max().item()) - 1e-4
                    tgt_v = float(min(max(float(prior_v), bc_lo), bc_hi))
                    lo, hi = -20.0, 20.0
                    for _ in range(50):
                        mid = 0.5 * (lo + hi)
                        e_val = float((torch.softmax(-mid * bc, dim=0) * bc).sum().item())
                        if e_val > tgt_v:
                            lo = mid
                        else:
                            hi = mid
                    alpha = 0.5 * (lo + hi)
                    logits_b = -alpha * bc
                    logits_b = logits_b - logits_b.mean()
                    hl_last.bias.copy_(logits_b.to(device=hl_last.bias.device, dtype=hl_last.bias.dtype))
                reinit_prefixes.append("pub_value_hl_macro.")
    return tuple(reinit_prefixes)


@torch.inference_mode()
def _annotate_episode_pub_macro_values(
    episodes: list[dict[str, Any]],
    ema_net: torch.nn.Module,
    device: torch.device,
    *,
    is_v2: bool,
    use_bf16: bool,
    chunk_size: int = 512,
) -> None:
    """Populate `ep['pub_macro_values']` on mode=1 macro frames using frozen `ema_net` before GAE."""
    wire_parts: list[np.ndarray] = []
    spans: list[tuple[dict[str, Any], int, int]] = []
    cur_off = 0
    for ep in episodes:
        if int(ep.get("mode", 1)) != 1:
            continue
        wires = ep.get("wires")
        if wires is None or len(wires) == 0:
            continue
        if isinstance(wires, np.ndarray):
            w_arr = np.ascontiguousarray(wires, dtype=np.uint8)
        else:
            w_arr = np.ascontiguousarray(np.frombuffer(b"".join(wires), dtype=np.uint8).reshape(len(wires), UNIFIED_WIRE_BYTES))
        t_len = int(w_arr.shape[0])
        w_view = np.frombuffer(w_arr, dtype=_WIRE_DTYPE, count=t_len)
        decs = w_view["mode_decision"][:, 1]
        m_idx = np.flatnonzero((decs != 0) & (decs != 8))
        n_m = int(m_idx.size)
        if n_m == 0:
            ep["pub_macro_values"] = np.zeros((0,), dtype=np.float32)
            continue
        wire_parts.append(w_arr[m_idx])
        spans.append((ep, cur_off, cur_off + n_m))
        cur_off += n_m
    if not wire_parts:
        return
    all_w = np.ascontiguousarray(np.concatenate(wire_parts, axis=0), dtype=np.uint8)
    m_total = int(all_w.shape[0])
    v_preds = np.empty((m_total,), dtype=np.float32)
    step_c = max(64, int(chunk_size))
    was_tr = ema_net.training
    ema_net.eval()
    amp_en = bool(use_bf16 and device.type == "cuda")
    try:
        for s_i in range(0, m_total, step_c):
            e_i = min(m_total, s_i + step_c)
            cnt = e_i - s_i
            arr_m = decode_wire_contiguous(
                all_w[s_i:e_i],
                cnt,
                privs=None,
                copy=True,
                int32_indices=(device.type == "cuda"),
            )
            if is_v2:
                arr_m[V2_COUNTS_KEY] = compute_v2_counts_np(arr_m)
            t_in = {k: torch.from_numpy(v).to(device, non_blocking=(device.type == "cuda")) for k, v in arr_m.items()}
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_en):
                out_m = ema_net(
                    t_in,
                    hl_detach=True,
                    use_priv=False,
                    compute_aux=False,
                    compute_logits=False,
                )
            v_preds[s_i:e_i] = out_m["v_pub"][:cnt].float().cpu().numpy()
    finally:
        if was_tr:
            ema_net.train()
    for ep, s0, s1 in spans:
        ep["pub_macro_values"] = v_preds[s0:s1].copy()


def _tracked_params_for_outer_disp(
    net_mod: torch.nn.Module,
    fh_opt_mod: torch.optim.Optimizer | None,
) -> list[torch.nn.Parameter]:
    return [
        p
        for n_p, p in net_mod.named_parameters()
        if p.requires_grad and (fh_opt_mod is None or not n_p.startswith("fh_pred."))
    ]


def _parse_ascension_mix(spec: str) -> list[tuple[int, float]]:
    """Parse mixture spec like `0:0.25,5:0.45,10:0.30` -> normalized `[(asc, prob), ...]`."""
    raw: list[tuple[int, float]] = []
    for part in str(spec or "").split(","):
        s = part.strip()
        if not s:
            continue
        if ":" not in s:
            raise ValueError(f"Invalid --ascension-mix entry '{s}'; expected 'asc:weight'")
        a_str, w_str = s.split(":", 1)
        asc = max(0, min(20, int(a_str.strip())))
        w = float(w_str.strip())
        if w > 0.0:
            raw.append((asc, w))
    if not raw:
        return []
    tot = sum(w for _, w in raw)
    if tot <= 0.0:
        raise ValueError(f"--ascension-mix weights must sum to > 0, got '{spec}'")
    return [(asc, w / tot) for asc, w in raw]


def _parse_eval_ascensions(spec: str, default_asc: int) -> list[int]:
    """Parse `--eval-ascensions` like `0,5,10` -> deduplicated list of ascensions."""
    out: list[int] = []
    seen: set[int] = set()
    for part in str(spec or "").split(","):
        s = part.strip()
        if not s:
            continue
        a = max(0, min(20, int(s)))
        if a not in seen:
            seen.add(a)
            out.append(a)
    return out if out else [max(0, min(20, int(default_asc)))]


def _sample_ascension(
    base_asc: int,
    schedule: list[tuple[float, int]],
    asc_mix: list[tuple[int, float]],
    frac: float,
    rng: np.random.Generator,
) -> int:
    if asc_mix:
        ascs = [a for a, _ in asc_mix]
        probs = [p for _, p in asc_mix]
        return int(rng.choice(ascs, p=probs))
    return _scheduled_ascension(base_asc, schedule, frac)


def _parse_scaffold_keys_mix(spec: str) -> list[tuple[int, float]]:
    """Parse key-curriculum mixture spec like `3:0.15,6:0.45,7:0.25,0:0.15` -> normalized `[(mode, prob), ...]`."""
    raw: list[tuple[int, float]] = []
    for part in str(spec or "").split(","):
        s = part.strip()
        if not s:
            continue
        if ":" not in s:
            raise ValueError(f"Invalid --scaffold-keys-mix entry '{s}'; expected 'mode:weight'")
        m_str, w_str = s.split(":", 1)
        mode = int(m_str.strip())
        if mode < 0 or mode > 7:
            raise ValueError(f"Invalid --scaffold-keys-mix mode {mode}; expected 0..7")
        w = float(w_str.strip())
        if w > 0.0:
            raw.append((mode, w))
    if not raw:
        return []
    tot = sum(w for _, w in raw)
    if tot <= 0.0:
        raise ValueError(f"--scaffold-keys-mix weights must sum to > 0, got '{spec}'")
    return [(m, w / tot) for m, w in raw]


def _sample_scaffold_keys(
    base_keys: int,
    keys_mix: list[tuple[int, float]],
    rng: np.random.Generator,
) -> int:
    if keys_mix:
        modes = [m for m, _ in keys_mix]
        probs = [p for _, p in keys_mix]
        return int(rng.choice(modes, p=probs))
    return int(base_keys)


def resolve_resume_best_floors(
    blob: dict[str, Any],
    *,
    eval_asc: int,
    ascension_mix: str = "",
    eval_scaffold_keys: int = 0,
    cur_sim_version: str = SIM_VERSION,
) -> tuple[float, float, bool]:
    """Return `(best_pure_floor, best_search_floor, was_reset)` on `--resume`."""
    best_pure = float(blob.get("best_pure_floor", -1.0))
    best_search = float(blob.get("best_search_floor", -1.0))
    if not blob:
        return best_pure, best_search, False
    prov = blob.get("provenance") or {}
    prov_knobs = prov.get("knobs") or {}
    prev_asc = prov_knobs.get("ascension")
    asc_changed = (prev_asc is not None) and (int(prev_asc) != int(eval_asc))
    mix_active = bool(str(ascension_mix or "").strip())
    prev_eval_keys = prov_knobs.get("eval_scaffold_keys")
    keys_changed = int(0 if prev_eval_keys is None else prev_eval_keys) != int(eval_scaffold_keys)
    prev_sim = blob.get("sim_version") or prov.get("sim_version")
    epoch_changed = bool(prev_sim) and (str(prev_sim) != str(cur_sim_version))
    if asc_changed or mix_active or keys_changed or epoch_changed:
        return -1.0, -1.0, True
    return best_pure, best_search, False


def resolve_resume_model_config(
    raw_cfg: dict[str, Any] | None,
    *,
    eff_use_sdpa: bool,
    eff_hl_mode: str,
    eff_pub_value_mode: str,
    eff_pub_hl_c_max: float | None,
    use_factored_macro_critic: bool,
    use_synergy_attn: bool,
    synergy_scope: str | None,
    use_proto_pool: bool = False,
    use_asc_film: bool = False,
    use_combat_res_head: bool = False,
    use_factored_combat_critic: bool = False,
    hl_macro_min: float | None = None,
    hl_macro_max: float | None = None,
    pub_hl_macro_min: float | None = None,
    pub_hl_macro_max: float | None = None,
    pub_hl_macro_bins: int | None = None,
    no_pw_mv: bool = False,
    fh_mode: str | None = None,
    fh_horizon: int | None = None,
    arch_version: str | None = None,
    state_dict: dict[str, Any] | None = None,
    raw_pub_value_mode: str | None = None,
    strict_arch: bool = False,
    d_cand: int | None = None,
    d_ff_cand: int | None = None,
    n_heads_cand: int | None = None,
    pw_mv_mode: str | None = None,
    use_domain_aux: bool = False,
) -> AnyUnifiedConfig:
    """Resolve `UnifiedConfig` (`v1`) or `UnifiedV2Config` (`v2`) on `--resume` without stale `None` or prior HL bounds."""
    cfg_d = dict(raw_cfg or {})
    ckpt_arch = _infer_arch_version(cfg_d, state_dict=state_dict)
    raw_arch = str(cfg_d.get("arch_version") or "").strip().lower()
    cli_arch = str(arch_version or "").strip().lower()
    has_explicit_ckpt_arch = (raw_arch in ("v1", "v2")) or (state_dict is not None)
    if strict_arch and cli_arch in ("v1", "v2") and has_explicit_ckpt_arch and cli_arch != ckpt_arch:
        raise ValueError(f"--arch-version '{cli_arch}' conflicts with resumed checkpoint architecture '{ckpt_arch}'")
    eff_arch = ckpt_arch if has_explicit_ckpt_arch else (cli_arch if cli_arch in ("v1", "v2") else "v1")
    cfg_d["arch_version"] = eff_arch
    cfg_d["use_sdpa"] = bool(eff_use_sdpa)

    if eff_arch != "v2":
        if any(x is not None for x in (d_cand, d_ff_cand, n_heads_cand, pw_mv_mode)):
            raise ValueError(
                "--d-cand/--d-ff-cand/--n-heads-cand/--pw-mv-mode are only supported for arch_version=v2"
            )
        if bool(use_domain_aux):
            raise ValueError("--use-domain-aux is only supported for arch_version=v2")
        if pub_hl_macro_bins is not None and int(pub_hl_macro_bins) != int(cfg_d.get("hl_bins", 51) or 51):
            raise ValueError("--pub-hl-macro-bins != hl_bins is only supported for arch_version=v2")

    if eff_arch == "v2":
        ckpt_d_model = int(cfg_d.get("d_model", 256) or 256)
        ckpt_d_ff = int(cfg_d.get("d_ff", 1024) or 1024)
        ckpt_n_heads = int(cfg_d.get("n_heads", 4) or 4)
        ckpt_d_cand = int(cfg_d.get("d_cand") if cfg_d.get("d_cand") is not None else ckpt_d_model)
        ckpt_d_ff_cand = int(cfg_d.get("d_ff_cand") if cfg_d.get("d_ff_cand") is not None else ckpt_d_ff)
        ckpt_n_heads_cand = int(cfg_d.get("n_heads_cand") if cfg_d.get("n_heads_cand") is not None else ckpt_n_heads)
        ckpt_pw_mv = str(cfg_d.get("pw_mv_mode") or "cross_attn").strip().lower()
        if d_cand is not None:
            if int(d_cand) != ckpt_d_cand:
                raise ValueError(
                    f"--d-cand ({int(d_cand)}) conflicts with resumed checkpoint d_cand ({ckpt_d_cand})"
                )
            if cfg_d.get("d_cand") is not None:
                cfg_d["d_cand"] = int(d_cand)
        if d_ff_cand is not None:
            if int(d_ff_cand) != ckpt_d_ff_cand:
                raise ValueError(
                    f"--d-ff-cand ({int(d_ff_cand)}) conflicts with resumed checkpoint d_ff_cand ({ckpt_d_ff_cand})"
                )
            if cfg_d.get("d_ff_cand") is not None:
                cfg_d["d_ff_cand"] = int(d_ff_cand)
        if n_heads_cand is not None:
            if int(n_heads_cand) != ckpt_n_heads_cand:
                raise ValueError(
                    f"--n-heads-cand ({int(n_heads_cand)}) conflicts with resumed checkpoint n_heads_cand ({ckpt_n_heads_cand})"
                )
            if cfg_d.get("n_heads_cand") is not None:
                cfg_d["n_heads_cand"] = int(n_heads_cand)
        if pw_mv_mode is not None:
            cli_pw_mv = str(pw_mv_mode).strip().lower()
            if cli_pw_mv not in ("cross_attn", "owner_scatter"):
                raise ValueError(
                    f"Unsupported --pw-mv-mode '{pw_mv_mode}'; expected 'cross_attn' or 'owner_scatter'"
                )
            if cli_pw_mv != ckpt_pw_mv:
                raise ValueError(
                    f"--pw-mv-mode '{cli_pw_mv}' conflicts with resumed checkpoint pw_mv_mode '{ckpt_pw_mv}'"
                )
            cfg_d["pw_mv_mode"] = cli_pw_mv
        else:
            cfg_d["pw_mv_mode"] = ckpt_pw_mv
        if eff_hl_mode != "legacy":
            cfg_d["hl_mode"] = eff_hl_mode
        else:
            cfg_d.setdefault("hl_mode", "calibrated")
        if eff_pub_hl_c_max is not None:
            cfg_d["pub_hl_combat_max"] = eff_pub_hl_c_max
        if raw_pub_value_mode is not None:
            cfg_d["pub_value_mode"] = str(raw_pub_value_mode)
        else:
            default_pvm = "blend" if cfg_d["hl_mode"] == "calibrated" else str(eff_pub_value_mode)
            cfg_d.setdefault("pub_value_mode", default_pvm)
        if bool(use_factored_macro_critic):
            cfg_d["use_factored_macro_critic"] = True
        else:
            cfg_d.setdefault("use_factored_macro_critic", True)
        # Never apply v1-only proto_pool / synergy_attn onto v2
        cfg_d["use_synergy_attn"] = False
        cfg_d["use_proto_pool"] = False
        cfg_d.pop("synergy_scope", None)
        if bool(use_asc_film):
            cfg_d["use_asc_film"] = True
        else:
            cfg_d.setdefault("use_asc_film", True)
        if bool(use_combat_res_head):
            cfg_d["use_combat_res_head"] = True
        else:
            cfg_d.setdefault("use_combat_res_head", False)
        if bool(use_factored_combat_critic):
            cfg_d["use_factored_combat_critic"] = True
            if not bool(use_combat_res_head):
                cfg_d["use_combat_res_head"] = False
        else:
            cfg_d.setdefault("use_factored_combat_critic", True)
        cfg_d["hl_macro_min"] = float(hl_macro_min) if hl_macro_min is not None else float(cfg_d.get("hl_macro_min", 0.0) if cfg_d.get("hl_macro_min") is not None else 0.0)
        cfg_d["hl_macro_max"] = float(hl_macro_max) if hl_macro_max is not None else float(cfg_d.get("hl_macro_max", 4.0) if cfg_d.get("hl_macro_max") is not None else 4.0)
        cfg_d["pub_hl_macro_min"] = float(pub_hl_macro_min) if pub_hl_macro_min is not None else float(cfg_d.get("pub_hl_macro_min", 0.0) if cfg_d.get("pub_hl_macro_min") is not None else 0.0)
        cfg_d["pub_hl_macro_max"] = float(pub_hl_macro_max) if pub_hl_macro_max is not None else float(cfg_d.get("pub_hl_macro_max", 4.0) if cfg_d.get("pub_hl_macro_max") is not None else 4.0)
        if pub_hl_macro_bins is not None:
            cfg_d["pub_hl_macro_bins"] = int(pub_hl_macro_bins)
        elif state_dict is not None and cfg_d.get("pub_hl_macro_bins") is None:
            bc = state_dict.get("pub_value_hl_macro.bin_centers")
            if bc is not None and hasattr(bc, "numel"):
                cfg_d["pub_hl_macro_bins"] = int(bc.numel())
        if bool(no_pw_mv):
            cfg_d["use_pw_mv"] = False
        else:
            cfg_d["vocab_size"] = max(1024, int(cfg_d.get("vocab_size", 1024)))
            cfg_d.setdefault("use_pw_mv", True)
        if fh_mode is not None:
            eff_fh = str(fh_mode).strip().lower()
            cfg_d["fh_mode"] = eff_fh
            cfg_d["fh_dims"] = 5 if eff_fh == "horizon12" else 4
        else:
            cfg_d.setdefault("fh_mode", "legacy")
        if fh_horizon is not None:
            cfg_d["fh_horizon"] = max(1, int(fh_horizon))
        else:
            cfg_d.setdefault("fh_horizon", 12)
        if bool(use_domain_aux):
            cfg_d["use_domain_aux"] = True
        else:
            has_domain_aux_sd = bool(
                state_dict and any(str(k).startswith("encoder.domain_aux.") for k in state_dict)
            )
            if "use_domain_aux" not in cfg_d or cfg_d.get("use_domain_aux") is None:
                cfg_d["use_domain_aux"] = has_domain_aux_sd
        return config_from_dict(cfg_d)

    if eff_hl_mode != "legacy":
        cfg_d["hl_mode"] = eff_hl_mode
    else:
        cfg_d.setdefault("hl_mode", "legacy")
    if eff_hl_mode == "calibrated":
        cfg_d["pub_hl_combat_max"] = eff_pub_hl_c_max
        cfg_d["pub_value_mode"] = eff_pub_value_mode
    else:
        if eff_pub_hl_c_max is not None:
            cfg_d["pub_hl_combat_max"] = eff_pub_hl_c_max
        cfg_d.setdefault("pub_value_mode", eff_pub_value_mode)
    if bool(use_factored_macro_critic):
        cfg_d["use_factored_macro_critic"] = True
    else:
        cfg_d.setdefault("use_factored_macro_critic", False)
    if bool(use_synergy_attn) and bool(use_proto_pool):
        raise ValueError("use_synergy_attn and use_proto_pool are mutually exclusive")
    if bool(use_synergy_attn):
        was_syn = bool(cfg_d.get("use_synergy_attn", False))
        cfg_d["use_synergy_attn"] = True
        cfg_d["use_proto_pool"] = False
        if synergy_scope is not None:
            cfg_d["synergy_scope"] = str(synergy_scope)
        elif not was_syn:
            cfg_d["synergy_scope"] = "deck_relic"
        else:
            cfg_d.setdefault("synergy_scope", "all")
    else:
        cfg_d.setdefault("use_synergy_attn", False)
        if synergy_scope is not None:
            cfg_d["synergy_scope"] = str(synergy_scope)
        else:
            cfg_d.setdefault("synergy_scope", "all")
    if bool(use_proto_pool):
        cfg_d["use_proto_pool"] = True
        cfg_d["use_synergy_attn"] = False
    else:
        cfg_d.setdefault("use_proto_pool", False)
    if bool(use_asc_film):
        cfg_d["use_asc_film"] = True
    else:
        cfg_d.setdefault("use_asc_film", False)
    if bool(use_combat_res_head):
        cfg_d["use_combat_res_head"] = True
    else:
        cfg_d.setdefault("use_combat_res_head", False)
    was_factored_c = bool(cfg_d.get("use_factored_combat_critic", False))
    if bool(use_factored_combat_critic):
        cfg_d["use_factored_combat_critic"] = True
        if not bool(use_combat_res_head):
            cfg_d["use_combat_res_head"] = False
    else:
        cfg_d.setdefault("use_factored_combat_critic", False)
    if bool(cfg_d.get("use_factored_combat_critic", False)) and not was_factored_c:
        cfg_d["hl_macro_min"] = 0.0 if hl_macro_min is None else float(hl_macro_min)
        cfg_d["hl_macro_max"] = 4.0 if hl_macro_max is None else float(hl_macro_max)
        cfg_d["pub_hl_macro_min"] = 0.0 if pub_hl_macro_min is None else float(pub_hl_macro_min)
        cfg_d["pub_hl_macro_max"] = 4.0 if pub_hl_macro_max is None else float(pub_hl_macro_max)
    else:
        if hl_macro_min is not None:
            cfg_d["hl_macro_min"] = float(hl_macro_min)
        if hl_macro_max is not None:
            cfg_d["hl_macro_max"] = float(hl_macro_max)
        if pub_hl_macro_min is not None:
            cfg_d["pub_hl_macro_min"] = float(pub_hl_macro_min)
        if pub_hl_macro_max is not None:
            cfg_d["pub_hl_macro_max"] = float(pub_hl_macro_max)
    if bool(no_pw_mv):
        cfg_d["use_pw_mv"] = False
    else:
        cfg_d["vocab_size"] = max(1024, int(cfg_d.get("vocab_size", 1024)))
        cfg_d["use_pw_mv"] = True
    if fh_mode is not None:
        eff_fh = str(fh_mode).strip().lower()
        cfg_d["fh_mode"] = eff_fh
        cfg_d["fh_dims"] = 5 if eff_fh == "horizon12" else 4
    else:
        cfg_d.setdefault("fh_mode", "legacy")
    if fh_horizon is not None:
        cfg_d["fh_horizon"] = max(1, int(fh_horizon))
    else:
        cfg_d.setdefault("fh_horizon", 12)
    return config_from_dict(cfg_d)


@dataclass
class _SlotBuffer:
    mode: int
    prev_act: int
    prev_floor: int
    prev_hp: int
    prev_max_hp: int
    practice_cat: str = ""
    practice_idx: int = -1
    is_fork: bool = False
    fork_start_act: int = 1
    fork_idx: int = -1
    fork_bucket: int | str = 1
    fork_target_floor: int = 0
    ep_uid: int = 0
    last_battle_won: bool = False
    key_r: bool = False
    key_e: bool = False
    key_s: bool = False
    keys_initialized: bool = False
    wire_buf: np.ndarray = field(default_factory=lambda: np.empty((256, UNIFIED_WIRE_BYTES), dtype=np.uint8))
    priv_buf: np.ndarray = field(default_factory=lambda: np.empty((256, PRIV_DIM), dtype=np.float32))
    n_steps: int = 0
    actions: list[int] = field(default_factory=list)
    log_probs: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    true_rewards: list[float] = field(default_factory=list)
    acts: list[int] = field(default_factory=list)
    floors: list[float] = field(default_factory=list)
    hps: list[float] = field(default_factory=list)
    max_hps: list[float] = field(default_factory=list)
    battle_seq: int = 0
    battle_ids: list[int] = field(default_factory=list)
    tree_pis: list[np.ndarray] = field(default_factory=list)
    has_tree_pi: list[float] = field(default_factory=list)
    vine_v_targets: list[float] = field(default_factory=list)
    has_vine_v: list[float] = field(default_factory=list)
    combat_span_start: int = -1
    combat_res_targets: list[float] = field(default_factory=list)
    has_combat_res: list[float] = field(default_factory=list)
    state_max_probs: list[float] = field(default_factory=list)
    base_old_probs: list[float] = field(default_factory=list)
    pending_rare_snaps: list[tuple[Any, int, frozenset[int]]] = field(default_factory=list)

    def append_frame(self, wire_row: np.ndarray, priv_row: np.ndarray) -> None:
        cap = self.wire_buf.shape[0]
        if self.n_steps >= cap:
            new_cap = max(cap * 2, self.n_steps + 64)
            new_w = np.empty((new_cap, UNIFIED_WIRE_BYTES), dtype=np.uint8)
            new_w[:cap] = self.wire_buf
            self.wire_buf = new_w
            new_p = np.empty((new_cap, PRIV_DIM), dtype=np.float32)
            new_p[:cap] = self.priv_buf
            self.priv_buf = new_p
        self.wire_buf[self.n_steps] = wire_row
        self.priv_buf[self.n_steps] = priv_row
        self.n_steps += 1

    def take_episode_arrays(
        self,
        ep_len: int,
        pool: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
        """Return `(wires[:ep_len], privs[:ep_len], pool_pair)`. With `pool`, swap buffers zero-copy."""
        if pool is None:
            return self.wire_buf[:ep_len].copy(), self.priv_buf[:ep_len].copy(), None
        pair = (self.wire_buf, self.priv_buf)
        w_view = self.wire_buf[:ep_len]
        p_view = self.priv_buf[:ep_len]
        if pool:
            self.wire_buf, self.priv_buf = pool.pop()
        else:
            cap = max(256, min(1024, int(self.wire_buf.shape[0])))
            self.wire_buf = np.empty((cap, UNIFIED_WIRE_BYTES), dtype=np.uint8)
            self.priv_buf = np.empty((cap, PRIV_DIM), dtype=np.float32)
        return w_view, p_view, pair

    def reset_for(
        self,
        mode: int,
        practice_cat: str = "",
        practice_idx: int = -1,
        is_fork: bool = False,
        fork_start_act: int = 1,
        fork_idx: int = -1,
        fork_bucket: int | str = 1,
        fork_target_floor: int = 0,
    ) -> None:
        self.ep_uid += 1
        self.mode = mode
        self.prev_act = fork_start_act if is_fork else 1
        self.prev_floor = 0
        self.prev_hp = 80
        self.prev_max_hp = 80
        self.practice_cat = practice_cat
        self.practice_idx = practice_idx
        self.is_fork = is_fork
        self.fork_start_act = int(fork_start_act)
        self.fork_idx = int(fork_idx)
        self.fork_bucket = fork_bucket if isinstance(fork_bucket, str) else int(fork_bucket)
        self.fork_target_floor = int(fork_target_floor)
        self.last_battle_won = False
        self.key_r = False
        self.key_e = False
        self.key_s = False
        self.keys_initialized = False
        self.n_steps = 0
        self.actions.clear()
        self.log_probs.clear()
        self.values.clear()
        self.rewards.clear()
        self.true_rewards.clear()
        self.acts.clear()
        self.floors.clear()
        self.hps.clear()
        self.max_hps.clear()
        self.battle_seq = 0
        self.battle_ids.clear()
        self.tree_pis = []
        self.has_tree_pi = []
        self.vine_v_targets = []
        self.has_vine_v = []
        self.combat_span_start = -1
        self.combat_res_targets = []
        self.has_combat_res = []
        self.state_max_probs.clear()
        self.base_old_probs.clear()
        self.pending_rare_snaps.clear()


def _attach_v2_counts_from_host(
    batch_t: dict[str, torch.Tensor],
    host_np: Mapping[str, np.ndarray],
    n: int,
) -> None:
    """Attach CPU int32 `[n, 10]` `_v2_counts` metadata from host arrays for sync-free v2 inference."""
    sliced = {
        k: host_np[k][:n]
        for k in ("tok_ints", "cand_mask", "pw_ints", "mv_ints", "pool_ids")
        if k in host_np and host_np[k] is not None
    }
    batch_t[V2_COUNTS_KEY] = torch.from_numpy(compute_v2_counts_np(sliced))


def _scan_rollout_tick_cpu_readonly(
    *,
    k_envs: int,
    vec: Any,
    slot_bufs: Sequence[Any],
    cand_mask_host: np.ndarray,
    tf_host: np.ndarray,
    ti_host: np.ndarray,
    dec_types: Sequence[int] | np.ndarray,
    modes: Sequence[int] | np.ndarray,
    cur_acts: Sequence[int] | np.ndarray,
    cur_floors: Sequence[int] | np.ndarray,
    has_reanalyze_merge: bool,
    seen_frontier_turns: Mapping[tuple[int, int, int], Any],
    dec_auto_counts: dict[int, int],
    dec_scored_counts: dict[int, int],
) -> tuple[
    np.ndarray,
    list[int],
    np.ndarray,
    np.ndarray,
    list[bool],
    list[bool],
    list[bool],
    list[tuple[float, int, tuple[int, int, int], int, str]],
]:
    """Perform read-only host rollout scanning & frontier collection while GPU forward runs."""
    cand_counts = (cand_mask_host[:k_envs] >= 0.5).sum(axis=1)
    cc_list = cand_counts.tolist()
    dec_arr = np.asarray(dec_types, dtype=np.int32)
    mode_arr = np.asarray(modes, dtype=np.int32)
    kr_list = (tf_host[:k_envs, 0, 29] >= 0.5).tolist()
    ke_list = (tf_host[:k_envs, 0, 30] >= 0.5).tolist()
    ks_list = (tf_host[:k_envs, 0, 31] >= 0.5).tolist()
    if has_reanalyze_merge and hasattr(vec, "combat_frontier_meta"):
        f_elites, f_bosses, f_turns, f_bseqs = vec.combat_frontier_meta()
    else:
        f_elites = f_bosses = f_turns = f_bseqs = None
    tick_frontier_cands: list[tuple[float, int, tuple[int, int, int], int, str]] = []
    for s_idx in range(k_envs):
        buf = slot_bufs[s_idx]
        dt = int(dec_types[s_idx])
        if (
            has_reanalyze_merge
            and int(modes[s_idx]) == 1
            and dt == 0
            and cc_list[s_idx] >= 2
        ):
            if f_turns is not None and f_elites is not None and f_bosses is not None and f_bseqs is not None:
                turn_i = int(f_turns[s_idx])
                is_elite = bool(f_elites[s_idx])
                is_boss = bool(f_bosses[s_idx])
                bseq_i = int(f_bseqs[s_idx])
            else:
                mon_kinds = ti_host[s_idx, 12:17, 0]
                mon_tiers = ti_host[s_idx, 12:17, 3]
                is_boss = bool(np.any((mon_kinds == 4) & (mon_tiers == 2)))
                is_elite = (not is_boss) and bool(np.any((mon_kinds == 4) & (mon_tiers == 1)))
                turn_i = 1
                bseq_i = int(buf.battle_seq)
            if 1 <= turn_i <= 6:
                act_i = int(cur_acts[s_idx])
                fl_i = int(cur_floors[s_idx])
                prio = score_frontier_reanalyze_priority(
                    act=act_i,
                    floor=fl_i,
                    is_elite=is_elite,
                    is_boss=is_boss,
                    is_fork=bool(buf.is_fork),
                    fork_target_floor=int(buf.fork_target_floor),
                )
                if prio > 0.0:
                    turn_key = (s_idx * 1_000_000 + int(buf.ep_uid), bseq_i, turn_i)
                    if turn_key not in seen_frontier_turns:
                        killer_tag = (
                            str(buf.fork_bucket)
                            if (buf.is_fork and isinstance(buf.fork_bucket, str))
                            else f"act{act_i}_{'boss' if is_boss else ('elite' if is_elite else 'normal')}"
                        )
                        tick_frontier_cands.append((float(prio), s_idx, turn_key, act_i, killer_tag))
        if cc_list[s_idx] <= 1:
            dec_auto_counts[dt] = dec_auto_counts.get(dt, 0) + 1
        else:
            dec_scored_counts[dt] = dec_scored_counts.get(dt, 0) + 1
    return cand_counts, cc_list, dec_arr, mode_arr, kr_list, ke_list, ks_list, tick_frontier_cands


def evaluate_pure_unified(
    sts,
    net: UnifiedNet,
    device: torch.device,
    n_seeds: int = 10,
    seed_base: int = 202601,
    use_bf16: bool = True,
    ascension_level: int = 0,
    interactive_unified: bool = True,
    scaffold_keys: int = 0,
) -> dict[str, float]:
    """Run strictly public batched greedy rollouts across fixed seeds."""
    if n_seeds <= 0:
        return {}
    net.eval()
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    n = int(n_seeds)
    seeds = [int(seed_base + i) for i in range(n)]
    vec = sts.RustVecUnifiedEnv.from_seeds(
        seeds,
        scaffold_keys=int(scaffold_keys),
        ascension_level=int(ascension_level),
        interactive_unified=bool(interactive_unified),
    )
    active_slots = list(range(n))
    steps = [0] * n
    has_r = [False] * n
    has_e = [False] * n
    has_s = [False] * n
    staging = PinnedWireStaging(n, device, include_priv=False) if device.type == "cuda" else None
    runner = getattr(net, "_infer_graph_runner", None) if device.type == "cuda" else None
    is_v2 = getattr(net, "arch_version", "v1") == "v2"

    while active_slots:
        wire_buf, _, dec_types, _, _, _, _, _ = vec.encode_active_batch(active_slots, 1)
        m = len(active_slots)
        use_graph = bool(
            device.type == "cuda"
            and runner is not None
            and not getattr(runner, "_disabled", False)
            and m <= int(runner.buckets[-1])
        )
        if staging is not None:
            t_in, _ = staging.stage_to_device(wire_buf, m, priv_mat=None)
            arr_tf = staging._host_np["tok_feats"][:m]
            if (not use_graph) and is_v2:
                _attach_v2_counts_from_host(t_in, staging._host_np, m)
        else:
            arr = decode_wire_contiguous(wire_buf, m, privs=None, copy=True, int32_indices=False)
            arr_tf = arr["tok_feats"]
            t_in = {k: torch.from_numpy(v).to(device) for k, v in arr.items() if k != "priv_feats"}
            if (not use_graph) and is_v2:
                _attach_v2_counts_from_host(t_in, arr, m)
        if use_graph:
            with torch.inference_mode():
                acts = runner(t_in, use_priv=False, use_bf16=use_bf16)["logits"].argmax(dim=-1).tolist()
        else:
            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                acts = (
                    net(
                        t_in,
                        hl_detach=True,
                        use_priv=False,
                        compute_aux=False,
                        compute_values=False,
                    )["logits"]
                    .argmax(dim=-1)
                    .tolist()
                )
        for b_i, env_i in enumerate(active_slots):
            dt = int(dec_types[b_i])
            if dt not in (0, 8):
                tf0 = arr_tf[b_i, 0]
                has_r[env_i] = bool(tf0[29] >= 0.5)
                has_e[env_i] = bool(tf0[30] >= 0.5)
                has_s[env_i] = bool(tf0[31] >= 0.5)
        acts_int = [int(a) for a in acts]
        run_overs, _, _, _ = vec.step_active_batch(active_slots, acts_int)
        next_active: list[int] = []
        for env_i, r_ov in zip(active_slots, run_overs):
            steps[env_i] += 1
            if not r_ov and steps[env_i] < 2500:
                next_active.append(env_i)
        active_slots = next_active

    floors: list[int] = []
    act1 = act2 = act3 = act4 = wins = heart_wins = 0
    for act, fl, _is_over, won in vec.slot_outcomes():
        floors.append(int(fl))
        if act >= 2 or fl > 16 or won:
            act1 += 1
        if act >= 3 or fl > 33 or won:
            act2 += 1
        if act >= 4 or fl > 50 or won:
            act3 += 1
        if act >= 4:
            act4 += 1
        if won:
            wins += 1
            if act >= 4:
                heart_wins += 1

    denom = float(max(1, n))
    return {
        "eval_avg_floor": float(np.mean(floors)),
        "eval_max_floor": float(np.max(floors)),
        "eval_act1": float(act1) / denom,
        "eval_act2": float(act2) / denom,
        "eval_act3": float(act3) / denom,
        "eval_act4": float(act4) / denom,
        "eval_win": float(wins) / denom,
        "eval_heart_win": float(heart_wins) / denom,
        "eval_ruby_rate": float(sum(has_r)) / denom,
        "eval_emerald_rate": float(sum(has_e)) / denom,
        "eval_sapphire_rate": float(sum(has_s)) / denom,
    }


def _evaluate_across_ascensions(
    sts,
    eval_net: UnifiedNet,
    device: torch.device,
    eval_ascs: list[int],
    n_seeds: int,
    use_bf16: bool,
    scaffold_keys: int = 0,
) -> dict[str, float]:
    """Evaluate across one or more ascension levels, keeping single-ascension keys identical."""
    if n_seeds <= 0 or not eval_ascs:
        return {}
    if len(eval_ascs) == 1:
        return evaluate_pure_unified(
            sts,
            eval_net,
            device,
            n_seeds=n_seeds,
            use_bf16=use_bf16,
            ascension_level=int(eval_ascs[0]),
            interactive_unified=True,
            scaffold_keys=int(scaffold_keys),
        )
    merged: dict[str, float] = {}
    agg_keys = (
        "eval_avg_floor",
        "eval_max_floor",
        "eval_act1",
        "eval_act2",
        "eval_act3",
        "eval_act4",
        "eval_win",
        "eval_heart_win",
        "eval_ruby_rate",
        "eval_emerald_rate",
        "eval_sapphire_rate",
    )
    sums = {k: 0.0 for k in agg_keys}
    for a_lvl in eval_ascs:
        res_a = evaluate_pure_unified(
            sts,
            eval_net,
            device,
            n_seeds=n_seeds,
            use_bf16=use_bf16,
            ascension_level=int(a_lvl),
            interactive_unified=True,
            scaffold_keys=int(scaffold_keys),
        )
        for k, v in res_a.items():
            suffix = k[len("eval_") :] if k.startswith("eval_") else k
            merged[f"eval_A{int(a_lvl)}_{suffix}"] = float(v)
            if k in sums:
                sums[k] += float(v)
    cnt = float(len(eval_ascs))
    for k in agg_keys:
        if k == "eval_max_floor":
            merged[k] = float(max(merged[f"eval_A{int(a)}_max_floor"] for a in eval_ascs))
        else:
            merged[k] = sums[k] / cnt
    return merged


def _eval_is_tree_avg(
    sts,
    net: UnifiedNet,
    device: torch.device,
    n_seeds: int,
    ascension_level: int,
    sims: int = 32,
    leaf_mode: int = 1,
    auto_end_turn: bool = False,
    enable_dag: bool = False,
    vpub_rel_dv_eps: float = 0.0,
    scaffold_keys: int = 0,
) -> float:
    from slay_next.search import run_is_tree_batch_rust

    if n_seeds <= 0:
        return 0.0
    net.eval()
    amp_enabled = device.type == "cuda"
    n = int(n_seeds)
    tree_floors: list[int] = []
    chunk_sz = min(n, 32)
    staging = PinnedWireStaging(chunk_sz, device, include_priv=False) if amp_enabled else None
    tb = sts.RustIsTreeBatch()

    for c_start in range(0, n, chunk_sz):
        c_end = min(n, c_start + chunk_sz)
        m = c_end - c_start
        seeds = [int(202601 + c_start + i) for i in range(m)]
        vec = sts.RustVecUnifiedEnv.from_seeds(
            seeds,
            scaffold_keys=int(scaffold_keys),
            ascension_level=int(ascension_level),
            interactive_unified=True,
        )
        active_slots = list(range(m))
        steps = [0] * m
        while active_slots:
            wire_buf, _, dec_types, _, _, _, _, _ = vec.encode_active_batch(active_slots, 1)
            n_act = len(active_slots)
            if staging is not None:
                t_in, _ = staging.stage_to_device(wire_buf, n_act, priv_mat=None)
            else:
                arr = decode_wire_contiguous(wire_buf, n_act, privs=None, copy=True, int32_indices=False)
                t_in = {k: torch.from_numpy(v).to(device) for k, v in arr.items() if k != "priv_feats"}
            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
                logits_f = out["logits"].float()
                greedy_acts = logits_f.argmax(dim=-1).tolist()
                c_pos = [pos for pos, dt in enumerate(dec_types) if int(dt) == 0]
                if c_pos:
                    root_logits_np = logits_f.cpu().numpy()
                    if int(leaf_mode) == 0:
                        c_slots_m0 = [active_slots[pos] for pos in c_pos]
                        wb_m0, *_ = vec.encode_active_batch(c_slots_m0, 0)
                        if staging is not None:
                            t_m0, _ = staging.stage_to_device(wb_m0, len(c_slots_m0), priv_mat=None)
                        else:
                            arr_m0 = decode_wire_contiguous(wb_m0, len(c_slots_m0), privs=None, copy=True, int32_indices=False)
                            t_m0 = {k: torch.from_numpy(v).to(device) for k, v in arr_m0.items() if k != "priv_feats"}
                        out_m0 = net(t_m0, hl_detach=True, use_priv=False, compute_aux=False)
                        root_vals_c = out_m0["value"].float().cpu().numpy()
                    else:
                        root_vals_c = out["value"].float().cpu().numpy()[c_pos]
            actions_out = [int(a) for a in greedy_acts]
            if c_pos:
                c_slots = [active_slots[pos] for pos in c_pos]
                c_seeds = [int(seeds[s_i] * 10007 + steps[s_i] + 1) for s_i in c_slots]
                tb.clear()
                spawn_is_tree_from_vec(
                    tb,
                    vec,
                    c_slots,
                    int(sims),
                    c_seeds,
                    np.ascontiguousarray(root_logits_np[c_pos], dtype=np.float32).tobytes(),
                    np.ascontiguousarray(root_vals_c, dtype=np.float32).tobytes(),
                    leaf_mode=int(leaf_mode),
                    auto_end_turn=bool(auto_end_turn),
                    enable_dag=bool(enable_dag),
                    pub_res_at_terminal=(
                        bool(getattr(net, "use_combat_res_head", False))
                        and not bool(getattr(net, "use_factored_combat_critic", False))
                    ),
                    unified_vpub_terminal=bool(getattr(net, "use_factored_combat_critic", False)),
                    vpub_rel_dv_eps=float(vpub_rel_dv_eps),
                )
                _, best_acts = run_is_tree_batch_rust(tb, net, device, max_batch=512)
                for pos, b_act in zip(c_pos, best_acts):
                    actions_out[pos] = int(b_act)
            run_overs, _, _, _ = vec.step_active_batch(active_slots, actions_out)
            next_active: list[int] = []
            for s_i, r_ov in zip(active_slots, run_overs):
                steps[s_i] += 1
                if not r_ov and steps[s_i] < 2500:
                    next_active.append(s_i)
            active_slots = next_active
        for _act, fl, _over, _won in vec.slot_outcomes():
            tree_floors.append(int(fl))
    return float(np.mean(tree_floors)) if tree_floors else 0.0


def _pool_step_num(path: Path) -> int:
    stem = path.stem
    if stem.startswith("step_"):
        tail = stem[5:].split("_", 1)[0]
        try:
            return int(tail)
        except ValueError:
            pass
    return -1


def _rotate_pool_ckpts(pool_dir: Path, max_keep: int, min_gap: int = 0) -> None:
    if not pool_dir.exists():
        return
    files = sorted(pool_dir.glob("step_*.pt"), key=lambda p: (_pool_step_num(p), p.stat().st_mtime))
    if not files:
        return
    keep_list = list(files)
    gap = max(0, int(min_gap))
    if gap > 0 and len(keep_list) > 2:
        anchors: list[Path] = [keep_list[0]]
        last_step = _pool_step_num(keep_list[0])
        for p in keep_list[1:-1]:
            st = _pool_step_num(p)
            if last_step < 0 or st < 0 or (st - last_step) >= gap:
                anchors.append(p)
                last_step = st
            else:
                try:
                    p.unlink()
                except OSError:
                    pass
        newest = keep_list[-1]
        if newest not in anchors:
            anchors.append(newest)
        keep_list = anchors
    if max_keep > 0 and len(keep_list) > int(max_keep):
        excess = len(keep_list) - int(max_keep)
        for old_f in keep_list[:excess]:
            try:
                old_f.unlink()
            except OSError:
                pass


def _parse_grow_schedule(spec: str) -> list[tuple[float, int, int, int, int]]:
    """Parse specs like `0.5:256x4x4x1024,0.8:384x6x6x1536` -> `[(frac, d, L, H, ff)]`."""
    out: list[tuple[float, int, int, int, int]] = []
    for part in str(spec or "").split(","):
        s = part.strip()
        if not s or ":" not in s:
            continue
        f_s, dim_s = s.split(":", 1)
        dims = [int(x.strip()) for x in dim_s.lower().split("x") if x.strip()]
        if len(dims) < 2:
            continue
        d_new = dims[0]
        l_new = dims[1]
        h_new = dims[2] if len(dims) >= 3 else max(1, d_new // 64)
        ff_new = dims[3] if len(dims) >= 4 else 4 * d_new
        out.append((max(0.0, min(1.0, float(f_s.strip()))), d_new, l_new, h_new, ff_new))
    out.sort(key=lambda x: x[0])
    return out


def _annotate_vtrace_rhos(
    episodes: list[dict[str, Any]],
    net: UnifiedNet,
    device: torch.device,
    use_bf16: bool,
    vtrace_clip: float,
    *,
    batch_unpacker: PinnedBatchUnpacker | None = None,
    chunk_size: int = 2048,
    use_compile: bool = False,
) -> tuple[tuple[dict[str, np.ndarray], dict[str, torch.Tensor]] | None, dict[str, torch.Tensor] | None]:
    """Compute 1-step clipped importance ratios `min(clip, pi_net(a|s)/mu(a|s))` for async episodes.

    When `batch_unpacker` is provided and all episodes hold ndarray `wires`, unpacks wires ONCE
    via Rust `WorkPool` into pinned host memory, stages `gpu_obs` ONCE, runs Triton-compiled
    `net` at `chunk_size` (padding trailing tail to `chunk_size` when `use_compile=True`) with
    a single D2H sync, and returns `(pre_unpacked_obs, pre_staged_gpu_obs)` for reuse in GAE+PPO.
    """
    if vtrace_clip <= 0.0 or not episodes:
        return None, None
    wire_chunks: list[np.ndarray] = []
    priv_chunks: list[np.ndarray] = []
    act_chunks: list[np.ndarray] = []
    lp_chunks: list[np.ndarray] = []
    lengths: list[int] = []
    all_ndarray = True
    for ep in episodes:
        w = ep["wires"]
        t_len = int(w.shape[0]) if isinstance(w, np.ndarray) else len(w)
        lengths.append(t_len)
        if t_len == 0:
            continue
        if isinstance(w, np.ndarray):
            wire_chunks.append(np.ascontiguousarray(w, dtype=np.uint8))
        else:
            all_ndarray = False
            wire_chunks.append(np.frombuffer(b"".join(bytes(x) for x in w), dtype=np.uint8).reshape(t_len, UNIFIED_WIRE_BYTES))
        priv_chunks.append(np.asarray(ep["privs"], dtype=np.float32))
        act_chunks.append(np.asarray(ep["actions"], dtype=np.int64))
        lp_chunks.append(np.asarray(ep["log_probs"], dtype=np.float32))
    if not wire_chunks:
        return None, None

    acts_all = np.concatenate(act_chunks, axis=0)
    old_lp_all = np.concatenate(lp_chunks, axis=0)
    n = int(acts_all.shape[0])
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    was_training = net.training
    net.eval()
    chunk = max(1, int(chunk_size))
    pre_unpacked: tuple[dict[str, np.ndarray], dict[str, torch.Tensor]] | None = None
    pre_staged_gpu: dict[str, torch.Tensor] | None = None
    try:
        if batch_unpacker is not None and device.type == "cuda" and all_ndarray:
            np_views, t_views = batch_unpacker.unpack_chunks(wire_chunks, priv_chunks)
            gpu_obs = batch_unpacker.stage_to_gpu(t_views)
            pre_unpacked = (np_views, t_views)
            pre_staged_gpu = gpu_obs
            acts_gpu = torch.from_numpy(acts_all).to(device=device, dtype=torch.long, non_blocking=True)
            lp_gpu = torch.empty((n,), dtype=torch.float32, device=device)
            obs_keys_pub = (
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
            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                for s_i in range(0, n, chunk):
                    e_i = min(n, s_i + chunk)
                    cnt = e_i - s_i
                    if use_compile and cnt < chunk and n >= chunk:
                        # Pad tail to exact `chunk` so Triton-compiled `blocks` never drops to eager
                        pad_start = n - chunk
                        t_in = {k: gpu_obs[k][pad_start:n] for k in obs_keys_pub if k in gpu_obs}
                        logits_f = net(
                            t_in,
                            hl_detach=True,
                            use_priv=False,
                            compute_aux=False,
                            compute_values=False,
                        )["logits"][chunk - cnt :].float()
                    else:
                        t_in = {k: gpu_obs[k][s_i:e_i] for k in obs_keys_pub if k in gpu_obs}
                        logits_f = net(
                            t_in,
                            hl_detach=True,
                            use_priv=False,
                            compute_aux=False,
                            compute_values=False,
                        )["logits"].float()
                    lp_all = torch.nn.functional.log_softmax(logits_f, dim=-1)
                    lp_gpu[s_i:e_i] = lp_all.gather(1, acts_gpu[s_i:e_i].unsqueeze(-1)).squeeze(-1)
            target_lps = lp_gpu.cpu().numpy()
        else:
            wires_all = np.concatenate(wire_chunks, axis=0)
            target_lps = np.empty((n,), dtype=np.float32)
            vt_staging = PinnedWireStaging(min(chunk, n), device, include_priv=False) if device.type == "cuda" else None
            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                for s_i in range(0, n, chunk):
                    e_i = min(n, s_i + chunk)
                    cnt = e_i - s_i
                    if vt_staging is not None:
                        t_in, _ = vt_staging.stage_to_device(wires_all[s_i:e_i], cnt, priv_mat=None)
                    else:
                        arr = decode_wire_contiguous(wires_all[s_i:e_i], cnt, privs=None, copy=True, int32_indices=False)
                        t_in = {k: torch.from_numpy(v).to(device) for k, v in arr.items() if k != "priv_feats"}
                    logits_f = net(
                        t_in,
                        hl_detach=True,
                        use_priv=False,
                        compute_aux=False,
                        compute_values=False,
                    )["logits"].float()
                    lp_all = torch.nn.functional.log_softmax(logits_f, dim=-1)
                    a_t = torch.from_numpy(acts_all[s_i:e_i]).to(device=device, dtype=torch.long, non_blocking=(device.type == "cuda"))
                    target_lps[s_i:e_i] = lp_all.gather(1, a_t.unsqueeze(-1)).squeeze(-1).cpu().numpy()
    finally:
        if was_training:
            net.train()
    rhos_all = np.minimum(float(vtrace_clip), np.exp(np.clip(target_lps - old_lp_all, -20.0, 20.0))).astype(np.float32)
    off = 0
    for ep, t_len in zip(episodes, lengths):
        if t_len > 0:
            ep["vtrace_rhos"] = rhos_all[off : off + t_len]
            off += t_len
    return pre_unpacked, pre_staged_gpu


def _assert_clean_state_dict(sd: dict[str, Any]) -> None:
    bad = [k for k in sd.keys() if "_orig_mod." in str(k)]
    if bad:
        raise RuntimeError(f"Refusing to save checkpoint with torch.compile _orig_mod keys: {bad[:4]}")


def _extract_pending_res_eval_arrays(
    pending_res_evals: Sequence[tuple[Any, ...]],
    is_factored_cv: bool,
) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Extract `(aw/bw wire chunks, optional ap/bp priv matrix)` from 10-tuples."""
    both_chunks = [
        np.frombuffer(x[6], dtype=np.uint8).reshape(1, UNIFIED_WIRE_BYTES)
        for x in pending_res_evals
    ] + [
        np.frombuffer(x[8], dtype=np.uint8).reshape(1, UNIFIED_WIRE_BYTES)
        for x in pending_res_evals
    ]
    both_p = (
        None
        if is_factored_cv
        else np.asarray(
            [x[7] for x in pending_res_evals] + [x[9] for x in pending_res_evals],
            dtype=np.float32,
        )
    )
    return both_chunks, both_p


def _maybe_trim_cuda_cache(
    device: torch.device,
    threshold_bytes: int = 3_800_000_000,
) -> tuple[float, float, bool]:
    """Return `(alloc_gb, reserved_gb, trimmed)`, trimming CUDA cache if reserved exceeds WDDM threshold."""
    if device.type != "cuda":
        return 0.0, 0.0, False
    alloc_b = int(torch.cuda.memory_allocated(device))
    res_b = int(torch.cuda.memory_reserved(device))
    trimmed = False
    if threshold_bytes > 0 and res_b > int(threshold_bytes):
        torch.cuda.empty_cache()
        res_b = int(torch.cuda.memory_reserved(device))
        trimmed = True
    gb = 1024.0**3
    return float(alloc_b) / gb, float(res_b) / gb, trimmed


def _configure_torch_compile(
    net: UnifiedNet,
    ema_net: UnifiedNet | None,
    mode_arg: str,
    device: torch.device,
    allowed_batch_sizes: tuple[int, ...],
    eval_net: UnifiedNet | None = None,
    attach_graphs: bool = False,
    kickstart_net: UnifiedModel | None = None,
) -> dict[str, bool]:
    import importlib.util

    req = str(mode_arg or "auto").strip().lower()
    has_triton = importlib.util.find_spec("triton") is not None
    should_enable = (req == "on") or (
        req == "auto" and sys.platform.startswith("linux") and device.type == "cuda" and has_triton
    )
    res = {
        "active": False,
        "blocks": False,
        "ema_blocks": False,
        "eval_blocks": False,
        "kickstart_blocks": False,
        "ppo_loss": False,
        "muon": False,
    }
    if device.type != "cuda":
        return res
    if attach_graphs:
        net.attach_graph_runners(
            device,
            policy_buckets=(4, 8, 16, 32, 64),
            infer_buckets=(4, 8, 16, 32, 64),
        )
        if ema_net is not None:
            ema_net.attach_graph_runners(device, policy_buckets=None, infer_buckets=(4, 8, 16, 32, 64))
        if eval_net is not None and eval_net is not ema_net:
            eval_net.attach_graph_runners(device, policy_buckets=None, infer_buckets=(4, 8, 16, 32, 64))
    if not should_enable:
        return res
    try:
        import torch._dynamo as _dynamo

        _dynamo.config.cache_size_limit = max(128, int(_dynamo.config.cache_size_limit))
    except Exception:
        pass
    res["blocks"] = net.enable_compiled_subgraphs(mode="default", allowed_batch_sizes=allowed_batch_sizes)
    ema_buckets = (
        tuple(sorted({256, 512, 1024, *(int(b) for b in allowed_batch_sizes if int(b) >= 256)}))
        if allowed_batch_sizes
        else (256, 512, 1024)
    )
    if ema_net is not None:
        res["ema_blocks"] = ema_net.enable_compiled_subgraphs(mode="default", allowed_batch_sizes=ema_buckets)
    if eval_net is not None:
        if eval_net is ema_net:
            res["eval_blocks"] = res["ema_blocks"]
        else:
            res["eval_blocks"] = eval_net.enable_compiled_subgraphs(
                mode="default", allowed_batch_sizes=ema_buckets
            )
    if kickstart_net is not None and hasattr(kickstart_net, "enable_compiled_subgraphs"):
        res["kickstart_blocks"] = bool(
            kickstart_net.enable_compiled_subgraphs(mode="default", allowed_batch_sizes=ema_buckets)
        )
    res["ppo_loss"] = enable_compiled_ppo_loss(mode="default")
    res["muon"] = enable_compiled_orthogonalize(mode="default")
    res["active"] = bool(
        res["blocks"]
        or res["ema_blocks"]
        or res["eval_blocks"]
        or res["kickstart_blocks"]
        or res["ppo_loss"]
        or res["muon"]
    )
    return res


def _maybe_release_kickstart(
    kickstart_net: UnifiedModel | None,
    *,
    frac: float,
    ks_until: float,
    ks_coef: float,
    step_idx: int,
    device: torch.device,
    clear_owner_ref: Any = None,
) -> tuple[UnifiedModel | None, float]:
    """Compute current kickstart KL coefficient and free teacher weights once expired."""
    if kickstart_net is None:
        return None, 0.0
    if float(ks_coef) <= 0.0 or float(ks_until) <= 0.0 or float(frac) >= float(ks_until):
        if hasattr(kickstart_net, "disable_compiled_subgraphs"):
            try:
                kickstart_net.disable_compiled_subgraphs()
            except Exception:
                pass
        del kickstart_net
        if clear_owner_ref is not None:
            clear_owner_ref()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[KICKSTART] Freed teacher model after frac={float(frac):.3f} >= until_frac={float(ks_until):.3f} (step={step_idx})",
            flush=True,
        )
        return None, 0.0
    ks_coef_now = float(ks_coef) * max(0.0, 1.0 - float(frac) / float(ks_until))
    return kickstart_net, ks_coef_now


def _save_checkpoint(
    path: Path,
    net: UnifiedNet,
    ema: EMAModel,
    opt: HybridMuonAdam,
    fight_center: FightEndCenter,
    step_idx: int,
    games_done: int,
    provenance: dict[str, Any] | None = None,
    *,
    full_runs_done: int = 0,
    next_seed: int = 0,
    best_pure_floor: float = -1.0,
    best_search_floor: float = -1.0,
    total_decisions: int = 0,
    ema_updates: int = 0,
    ema_vmacro_rmse: float = 1.0,
    ema_vmacro_r2: float = 0.0,
    ema_vmacro_mc_r2: float = 0.0,
    fh_opt: torch.optim.Optimizer | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_sd = net.state_dict()
    _assert_clean_state_dict(model_sd)
    fh_opt_sd = fh_opt.state_dict() if fh_opt is not None else None
    torch.save(
        {
            "sim_version": SIM_VERSION,
            "model_config": net.cfg.to_dict(),
            "model_state_dict": model_sd,
            "ema": ema.cpu_state_dict(),
            "ema_updates": int(ema_updates),
            "ema_vmacro_rmse": float(ema_vmacro_rmse),
            "ema_vmacro_r2": float(ema_vmacro_r2),
            "ema_vmacro_mc_r2": float(ema_vmacro_mc_r2),
            "optimizer": opt.state_dict(),
            "fh_optimizer": fh_opt_sd,
            "fight_center": fight_center.state_dict(),
            "step": int(step_idx),
            "games_done": int(games_done),
            "full_runs_done": int(full_runs_done),
            "next_seed": int(next_seed),
            "best_pure_floor": float(best_pure_floor),
            "best_search_floor": float(best_search_floor),
            "total_decisions": int(total_decisions),
            "provenance": provenance or {"sim_version": SIM_VERSION},
        },
        str(path),
    )


class _AsyncCheckpointSaver:
    """Snapshots state dicts to CPU on the main thread and writes atomically in a background thread."""

    def __init__(self) -> None:
        self._exec = ThreadPoolExecutor(max_workers=1)
        self._exec.submit(pin_current_thread_to_ecores).result()
        self._pending: Future | None = None

    @staticmethod
    def _write_atomic(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, str(tmp_path))
        os.replace(str(tmp_path), str(path))

    def save(
        self,
        path: Path,
        net: UnifiedNet,
        ema: EMAModel,
        opt: HybridMuonAdam,
        fight_center: FightEndCenter,
        step_idx: int,
        games_done: int,
        provenance: dict[str, Any] | None = None,
        *,
        full_runs_done: int = 0,
        next_seed: int = 0,
        best_pure_floor: float = -1.0,
        best_search_floor: float = -1.0,
        total_decisions: int = 0,
        ema_updates: int = 0,
        ema_vmacro_rmse: float = 1.0,
        ema_vmacro_r2: float = 0.0,
        ema_vmacro_mc_r2: float = 0.0,
        fh_opt: torch.optim.Optimizer | None = None,
    ) -> None:
        if self._pending is not None:
            self._pending.result()
        model_sd_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        _assert_clean_state_dict(model_sd_cpu)
        ema_sd_cpu = ema.cpu_state_dict()
        opt_sd_cpu = opt.state_dict()
        if isinstance(opt_sd_cpu.get("adam"), dict):
            adam_sd = opt_sd_cpu["adam"]
            if isinstance(adam_sd.get("state"), dict):
                adam_sd["state"] = {
                    pid: {sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else sv) for sk, sv in st.items()}
                    for pid, st in adam_sd["state"].items()
                }
        fh_opt_sd_cpu = None
        if fh_opt is not None:
            fh_opt_sd_cpu = fh_opt.state_dict()
            if isinstance(fh_opt_sd_cpu.get("state"), dict):
                fh_opt_sd_cpu["state"] = {
                    pid: {sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else sv) for sk, sv in st.items()}
                    for pid, st in fh_opt_sd_cpu["state"].items()
                }
        payload = {
            "sim_version": SIM_VERSION,
            "model_config": net.cfg.to_dict(),
            "model_state_dict": model_sd_cpu,
            "ema": ema_sd_cpu,
            "ema_updates": int(ema_updates),
            "ema_vmacro_rmse": float(ema_vmacro_rmse),
            "ema_vmacro_r2": float(ema_vmacro_r2),
            "ema_vmacro_mc_r2": float(ema_vmacro_mc_r2),
            "optimizer": opt_sd_cpu,
            "fh_optimizer": fh_opt_sd_cpu,
            "fight_center": fight_center.state_dict(),
            "step": int(step_idx),
            "games_done": int(games_done),
            "full_runs_done": int(full_runs_done),
            "next_seed": int(next_seed),
            "best_pure_floor": float(best_pure_floor),
            "best_search_floor": float(best_search_floor),
            "total_decisions": int(total_decisions),
            "provenance": provenance or {"sim_version": SIM_VERSION},
        }
        self._pending = self._exec.submit(self._write_atomic, Path(path), payload)

    def flush(self) -> None:
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    def close(self) -> None:
        self.flush()
        self._exec.shutdown(wait=True)


_AUX_INGEST_BATCH_KEYS: tuple[str, ...] = (
    "actions",
    "decision_type",
    "cand_mask",
    "priv_feats",
    "returns",
    "pub_returns",
    "aux_targets",
    "fh_targets",
    "factored_targets",
    "has_factored",
    "tree_pis",
    "has_tree_pi",
)


class _AsyncAuxIngestor:
    """Single-worker background executor overlapping `aux_replay.ingest_episodes` with GPU PPO."""

    def __init__(self, aux_replay: UnifiedAuxReplayBuffer) -> None:
        self._aux_replay = aux_replay
        self._exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aux-ingest")
        self._pending: Future[int] | None = None

    def flush(self) -> int:
        """Wait for any in-flight ingest future and propagate exceptions loudly."""
        if self._pending is None:
            return 0
        fut = self._pending
        self._pending = None
        return int(fut.result())

    def submit(
        self,
        episodes: Sequence[Mapping[str, Any]],
        train_batch: Mapping[str, Any],
        *,
        cur_step: int,
    ) -> Future[int]:
        """Join any prior ingest, snapshot shallow episode/batch refs, and submit next ingest."""
        self.flush()
        ep_snap = [{"wires": ep["wires"]} for ep in episodes]
        batch_snap = {k: train_batch[k] for k in _AUX_INGEST_BATCH_KEYS if k in train_batch}
        self._pending = self._exec.submit(
            self._aux_replay.ingest_episodes,
            ep_snap,
            batch_snap,
            cur_step=int(cur_step),
        )
        return self._pending

    def close(self) -> None:
        """Join any pending ingest (propagating errors) and shut down the executor."""
        try:
            self.flush()
        finally:
            self._exec.shutdown(wait=True)


def validate_train_args(
    args: argparse.Namespace,
    *,
    resolved_cfg: AnyUnifiedConfig | None = None,
) -> list[str]:
    """Fail-fast validation for incompatible `train_unified.py` flag combinations."""
    errs: list[str] = []
    if bool(getattr(args, "use_synergy_attn", False)) and bool(getattr(args, "use_proto_pool", False)):
        errs.append("--use-synergy-attn and --use-proto-pool are mutually exclusive")
    eff_arch = str(
        getattr(resolved_cfg, "arch_version", "")
        or getattr(args, "arch_version", "v1")
        or "v1"
    ).strip().lower()
    if eff_arch == "v2" and str(getattr(args, "grow_schedule", "") or "").strip():
        errs.append("--grow-schedule is only supported for arch_version=v1")
    if eff_arch == "v2" and (bool(getattr(args, "use_proto_pool", False)) or bool(getattr(args, "use_synergy_attn", False))):
        errs.append("--use-proto-pool and --use-synergy-attn are v1-only options and incompatible with arch_version=v2")

    has_resume = bool(str(getattr(args, "resume", "") or "").strip())
    cli_arch_explicit = getattr(args, "arch_version", None) is not None
    cli_d_cand = getattr(args, "d_cand", None)
    cli_d_ff_cand = getattr(args, "d_ff_cand", None)
    cli_n_heads_cand = getattr(args, "n_heads_cand", None)
    cli_pw_mv_mode = getattr(args, "pw_mv_mode", None)
    has_any_v2_cand_flag = any(
        x is not None for x in (cli_d_cand, cli_d_ff_cand, cli_n_heads_cand, cli_pw_mv_mode)
    )
    if eff_arch == "v1" and has_any_v2_cand_flag and (resolved_cfg is not None or not has_resume or cli_arch_explicit):
        errs.append("--d-cand/--d-ff-cand/--n-heads-cand/--pw-mv-mode are only supported for arch_version=v2")
    if cli_pw_mv_mode is not None and str(cli_pw_mv_mode).strip().lower() not in ("cross_attn", "owner_scatter"):
        errs.append(f"Unsupported --pw-mv-mode '{cli_pw_mv_mode}'; expected 'cross_attn' or 'owner_scatter'")
    if eff_arch == "v2":
        d_model_raw = getattr(args, "d_model", None)
        n_heads_raw = getattr(args, "n_heads", None)
        d_ff_raw = getattr(args, "d_ff", None)
        if resolved_cfg is not None:
            base_d_model = int(getattr(resolved_cfg, "d_model", 256))
            base_n_heads = int(getattr(resolved_cfg, "n_heads", 4))
            base_d_ff = int(getattr(resolved_cfg, "d_ff", 1024))
            cfg_d_cand = getattr(resolved_cfg, "d_cand", None)
            cfg_n_heads_cand = getattr(resolved_cfg, "n_heads_cand", None)
            cfg_d_ff_cand = getattr(resolved_cfg, "d_ff_cand", None)
        else:
            base_d_model = 256 if d_model_raw is None else int(d_model_raw)
            base_n_heads = 4 if n_heads_raw is None else int(n_heads_raw)
            base_d_ff = 1024 if d_ff_raw is None else int(d_ff_raw)
            cfg_d_cand = None
            cfg_n_heads_cand = None
            cfg_d_ff_cand = None
        eff_d_cand = int(cli_d_cand) if cli_d_cand is not None else int(cfg_d_cand if cfg_d_cand is not None else base_d_model)
        eff_n_heads_cand = (
            int(cli_n_heads_cand)
            if cli_n_heads_cand is not None
            else int(cfg_n_heads_cand if cfg_n_heads_cand is not None else base_n_heads)
        )
        eff_d_ff_cand = (
            int(cli_d_ff_cand)
            if cli_d_ff_cand is not None
            else int(cfg_d_ff_cand if cfg_d_ff_cand is not None else base_d_ff)
        )
        if base_d_model <= 0 or base_n_heads <= 0 or base_d_ff <= 0:
            errs.append("--d-model, --n-heads, and --d-ff must be > 0 for arch_version=v2")
        elif base_d_model % base_n_heads != 0:
            errs.append(f"--d-model ({base_d_model}) must be divisible by --n-heads ({base_n_heads}) for arch_version=v2")
        if eff_d_cand <= 0 or eff_n_heads_cand <= 0 or eff_d_ff_cand <= 0:
            errs.append("--d-cand, --n-heads-cand, and --d-ff-cand must be > 0")
        elif eff_d_cand % eff_n_heads_cand != 0:
            errs.append(f"--d-cand ({eff_d_cand}) must be divisible by --n-heads-cand ({eff_n_heads_cand})")
    elif has_any_v2_cand_flag:
        if (
            (cli_d_cand is not None and int(cli_d_cand) <= 0)
            or (cli_n_heads_cand is not None and int(cli_n_heads_cand) <= 0)
            or (cli_d_ff_cand is not None and int(cli_d_ff_cand) <= 0)
        ):
            errs.append("--d-cand, --n-heads-cand, and --d-ff-cand must be > 0")

    pipeline = str(getattr(args, "pipeline", "sync")).strip().lower()
    re_every = int(getattr(args, "reanalyze_every", 0) or 0)
    cpt = str(getattr(args, "combat_pub_target", "tactical") or "tactical").strip().lower()
    use_res_head = bool(getattr(args, "use_combat_res_head", False)) or bool(
        resolved_cfg is not None and getattr(resolved_cfg, "use_combat_res_head", False)
    )
    use_factored_c = bool(getattr(args, "use_factored_combat_critic", False)) or bool(
        resolved_cfg is not None and getattr(resolved_cfg, "use_factored_combat_critic", False)
    )
    pair_coef = float(getattr(args, "macro_vine_pair_coef", 0.0) or 0.0)

    has_resume = bool(str(getattr(args, "resume", "") or "").strip())
    if cpt == "factored_cv" and not use_factored_c and (resolved_cfg is not None or not has_resume):
        errs.append("--combat-pub-target factored_cv requires --use-factored-combat-critic")
    if (use_factored_c or cpt == "factored_cv") and use_res_head:
        errs.append("--use-factored-combat-critic / --combat-pub-target factored_cv is mutually exclusive with --use-combat-res-head")
    fcv_alpha_raw = getattr(args, "factored_cv_alpha", -1.0)
    if fcv_alpha_raw is not None:
        fcv_alpha = float(fcv_alpha_raw)
        if (not np.isfinite(fcv_alpha)) or fcv_alpha > 1.0:
            errs.append("--factored-cv-alpha must be <= 1.0 (< 0 enables auto ramp)")
    rel_dv_eps_raw = getattr(args, "vpub_rel_dv_eps", 0.0)
    rel_dv_eps = float(0.0 if rel_dv_eps_raw is None else rel_dv_eps_raw)
    if (not np.isfinite(rel_dv_eps)) or rel_dv_eps < 0.0 or rel_dv_eps > 2.0:
        errs.append("--vpub-rel-dv-eps must be finite and in [0.0, 2.0]")
    pmt_raw = str(getattr(args, "pub_macro_target", "shaped") or "shaped").strip().lower()
    if pmt_raw not in ("shaped", "true_terminal"):
        errs.append("--pub-macro-target must be one of: shaped, true_terminal")
    phl_bins_raw = getattr(args, "pub_hl_macro_bins", None)
    if phl_bins_raw is not None:
        phl_bins_i = int(phl_bins_raw)
        if phl_bins_i < 5:
            errs.append("--pub-hl-macro-bins must be >= 5")
        base_hl_bins = int(getattr(resolved_cfg, "hl_bins", 51) if resolved_cfg is not None else 51)
        if phl_bins_i != base_hl_bins:
            if eff_arch != "v2":
                errs.append("--pub-hl-macro-bins != hl_bins is only supported for arch_version=v2")
            elif not use_factored_c and (resolved_cfg is not None or not has_resume):
                errs.append("--pub-hl-macro-bins != hl_bins requires --use-factored-combat-critic")
    ptd_lam_raw = getattr(args, "pub_td_lambda", 1.0)
    ptd_lam = float(1.0 if ptd_lam_raw is None else ptd_lam_raw)
    if (not np.isfinite(ptd_lam)) or ptd_lam < 0.0 or ptd_lam > 1.0:
        errs.append("--pub-td-lambda must be finite and in [0.0, 1.0]")
    if int(getattr(args, "pub_td_mc_steps", 0) or 0) < 0:
        errs.append("--pub-td-mc-steps must be >= 0")
    if int(getattr(args, "pub_td_warmup_steps", 0) or 0) < 0:
        errs.append("--pub-td-warmup-steps must be >= 0")
    if float(getattr(args, "macro_vine_true_pair_margin", 0.012) or 0.0) < 0.0:
        errs.append("--macro-vine-true-pair-margin must be >= 0.0")
    if float(getattr(args, "macro_vine_true_pair_weight_scale", 0.08) or 0.0) < 0.0:
        errs.append("--macro-vine-true-pair-weight-scale must be >= 0.0")
    pm_hlr_raw = getattr(args, "pub_macro_head_lr_mult", 1.0)
    pm_hlr = float(1.0 if pm_hlr_raw is None else pm_hlr_raw)
    if (not np.isfinite(pm_hlr)) or pm_hlr <= 0.0:
        errs.append("--pub-macro-head-lr-mult must be finite and > 0.0")

    if pipeline == "async1":
        if re_every > 0:
            errs.append("--pipeline async1 does not support --reanalyze-every > 0 (frontier snaps unsupported and V-trace drops re_ep)")
        if use_res_head:
            errs.append("--pipeline async1 does not support --use-combat-res-head (AsyncRolloutCollector omits post-combat V_res targets)")
        if use_factored_c or cpt == "factored_cv":
            errs.append("--pipeline async1 does not support --use-factored-combat-critic / --combat-pub-target factored_cv")
        if pmt_raw == "true_terminal":
            errs.append("--pipeline async1 does not support --pub-macro-target true_terminal")
        if pair_coef > 0.0:
            errs.append("--pipeline async1 does not support --macro-vine-pair-coef > 0 (AsyncRolloutCollector omits MacroVine CRN pairs)")
        if float(getattr(args, "macro_vine_t0_cv_v_coef", 0.0) or 0.0) > 0.0:
            errs.append("--pipeline async1 does not support --macro-vine-t0-cv-v-coef > 0 (AsyncRolloutCollector omits t0 CV pairs)")
        if bool(getattr(args, "macro_vine_per_floor_crn", False)):
            errs.append("--pipeline async1 does not support --macro-vine-per-floor-crn (AsyncRolloutCollector omits per-floor CRN)")

    prac_f = float(getattr(args, "combat_practice_frac", 0.0) or 0.0)
    fork_f = float(getattr(args, "fork_frac", 0.0) or 0.0)
    if prac_f < 0.0 or fork_f < 0.0:
        errs.append("--combat-practice-frac and --fork-frac must be >= 0.0")
    if (prac_f + fork_f) > 0.90 + 1e-9:
        errs.append("--combat-practice-frac + --fork-frac must be <= 0.90 (always guarantee >= 10% clean full runs)")

    if int(getattr(args, "macro_vine_crn_k", 1) or 1) < 1:
        errs.append("--macro-vine-crn-k must be >= 1")
    if int(getattr(args, "macro_vine_max_branches", 384) or 384) < 1:
        errs.append("--macro-vine-max-branches must be >= 1")
    if float(getattr(args, "macro_vine_mpo_kl", 0.0) or 0.0) < 0.0:
        errs.append("--macro-vine-mpo-kl must be >= 0.0")
    shop_eps = float(getattr(args, "macro_vine_shop_eps", 0.20) or 0.0)
    if shop_eps < 0.0 or shop_eps > 0.5:
        errs.append("--macro-vine-shop-eps must be in [0.0, 0.5]")
    if float(getattr(args, "macro_vine_pair_margin", 0.002) or 0.0) < 0.0:
        errs.append("--macro-vine-pair-margin must be >= 0.0")
    if float(getattr(args, "macro_vine_pair_weight_scale", 0.0) or 0.0) < 0.0:
        errs.append("--macro-vine-pair-weight-scale must be >= 0.0")
    if float(getattr(args, "macro_vine_pair_bt_coef", 0.0) or 0.0) < 0.0:
        errs.append("--macro-vine-pair-bt-coef must be >= 0.0")
    if float(getattr(args, "macro_vine_t0_cv_v_coef", 0.0) or 0.0) < 0.0:
        errs.append("--macro-vine-t0-cv-v-coef must be >= 0.0")
    bt_beta_raw = getattr(args, "macro_vine_pair_bt_beta", 4.0)
    if bt_beta_raw is not None and float(bt_beta_raw) <= 0.0:
        errs.append("--macro-vine-pair-bt-beta must be > 0.0")
    mv_tau_raw = getattr(args, "macro_vine_tau", 0.25)
    if mv_tau_raw is not None and float(mv_tau_raw) <= 0.0:
        errs.append("--macro-vine-tau must be > 0.0")
    mv_sigma_raw = getattr(args, "macro_vine_sigma_floor", 0.025)
    if mv_sigma_raw is not None and float(mv_sigma_raw) <= 0.0:
        errs.append("--macro-vine-sigma-floor must be > 0.0")
    mv_spread_raw = getattr(args, "macro_vine_min_spread", 0.0)
    if mv_spread_raw is not None and float(mv_spread_raw) < 0.0:
        errs.append("--macro-vine-min-spread must be >= 0.0")
    re_kl_raw = getattr(args, "reanalyze_kl_coef", 0.0)
    if re_kl_raw is not None and float(re_kl_raw) < 0.0:
        errs.append("--reanalyze-kl-coef must be >= 0.0")
    c_res_raw = getattr(args, "combat_res_coef", 0.0)
    if c_res_raw is not None and float(c_res_raw) < 0.0:
        errs.append("--combat-res-coef must be >= 0.0")

    if pair_coef > 0.0 and float(getattr(args, "macro_vine_frac", 0.0) or 0.0) <= 0.0:
        errs.append("--macro-vine-pair-coef > 0 requires --macro-vine-frac > 0")
    if float(getattr(args, "macro_vine_t0_cv_v_coef", 0.0) or 0.0) > 0.0 and float(getattr(args, "macro_vine_frac", 0.0) or 0.0) <= 0.0:
        errs.append("--macro-vine-t0-cv-v-coef > 0 requires --macro-vine-frac > 0")

    prior_eps = float(getattr(args, "macro_vine_prior_eps", 0.08) or 0.0)
    if prior_eps < 0.0 or prior_eps > 0.5:
        errs.append("--macro-vine-prior-eps must be in [0.0, 0.5]")

    if re_every > 0:
        if str(getattr(args, "combat_pub_target", "")).strip().lower() == "macro_cont":
            errs.append("--reanalyze-every > 0 is incompatible with --combat-pub-target macro_cont")
        if int(getattr(args, "reanalyze_batch", 0) or 0) <= 0 or int(getattr(args, "reanalyze_sims", 0) or 0) <= 0:
            errs.append("--reanalyze-every > 0 requires positive --reanalyze-batch and --reanalyze-sims")
        if (
            str(getattr(args, "reanalyze_mode", "isolated")).strip().lower() == "isolated"
            and float(getattr(args, "combat_practice_frac", 0.0) or 0.0) <= 0.0
        ):
            errs.append("--reanalyze-mode isolated requires --combat-practice-frac > 0 (otherwise reservoir is empty)")

    if bool(getattr(args, "schedule_by_wall", False)) and float(getattr(args, "max_wall_sec", 0.0) or 0.0) <= 0.0:
        errs.append("--schedule-by-wall requires --max-wall-sec > 0")

    if str(getattr(args, "kickstart_teacher", "") or "").strip():
        if float(getattr(args, "kickstart_coef", 0.0) or 0.0) <= 0.0 or float(getattr(args, "kickstart_until_frac", 0.0) or 0.0) <= 0.0:
            errs.append("--kickstart-teacher requires positive --kickstart-coef and --kickstart-until-frac")

    if float(getattr(args, "muon_wd", 0.0) or 0.0) < 0.0 or float(getattr(args, "adam_wd", 0.0) or 0.0) < 0.0:
        errs.append("--muon-wd and --adam-wd must be >= 0.0")

    inner_mode = str(getattr(args, "batch_stage_inner_mode", "legacy_scale_accum") or "legacy_scale_accum").strip().lower()
    if inner_mode not in ("legacy_scale_accum", "keep_inner_steps", "sqrt_lr_accum"):
        errs.append(
            f"Unsupported --batch-stage-inner-mode '{inner_mode}'; expected 'legacy_scale_accum', 'keep_inner_steps', or 'sqrt_lr_accum'"
        )
    clip_eps_val = float(getattr(args, "clip_eps", 0.2) if getattr(args, "clip_eps", None) is not None else 0.2)
    clip_eps_end_val = float(
        getattr(args, "clip_eps_end", -1.0) if getattr(args, "clip_eps_end", None) is not None else -1.0
    )
    if (not np.isfinite(clip_eps_val)) or clip_eps_val <= 0.0:
        errs.append("--clip-eps must be > 0.0")
    if (not np.isfinite(clip_eps_end_val)) or (clip_eps_end_val >= 0.0 and (clip_eps_end_val <= 0.0 or clip_eps_end_val > clip_eps_val)):
        errs.append("--clip-eps-end must be < 0 (off) or in (0.0, --clip-eps]")

    ewma_mode = str(getattr(args, "ppo_ewma_mode", "off") or "off").strip().lower()
    if ewma_mode not in ("off", "ema_reuse"):
        errs.append(f"Unsupported --ppo-ewma-mode '{ewma_mode}'; expected 'off' or 'ema_reuse'")
    if pipeline == "async1" and ewma_mode != "off":
        errs.append("--pipeline async1 does not support --ppo-ewma-mode ema_reuse")
    ewma_is_clip_val = float(
        getattr(args, "ppo_ewma_is_clip", 5.0) if getattr(args, "ppo_ewma_is_clip", None) is not None else 5.0
    )
    if (not np.isfinite(ewma_is_clip_val)) or ewma_is_clip_val < 0.0:
        errs.append("--ppo-ewma-is-clip must be >= 0.0")
    if int(getattr(args, "outer_disp_window", 20) or 0) < 1:
        errs.append("--outer-disp-window must be >= 1")

    eff_use_domain_aux = bool(getattr(args, "use_domain_aux", False)) or bool(
        resolved_cfg is not None and getattr(resolved_cfg, "use_domain_aux", False)
    )
    if eff_arch != "v2" and eff_use_domain_aux and (resolved_cfg is not None or not has_resume or cli_arch_explicit):
        errs.append("--use-domain-aux is only supported for arch_version=v2")

    ukl_spec = str(getattr(args, "uniform_kl_by_kind", "") or "")
    if ukl_spec.strip():
        try:
            parse_kind_float_table(ukl_spec, max_val=1.0, strict_lt_max=False)
        except ValueError as exc:
            errs.append(f"Invalid --uniform-kl-by-kind: {exc}")

    exp_spec = str(getattr(args, "exploration_by_kind", "") or "")
    has_explore = False
    if exp_spec.strip():
        try:
            exp_tbl = parse_kind_float_table(exp_spec, max_val=1.0, strict_lt_max=True)
            if float(exp_tbl[0]) > 0.0 or float(exp_tbl[8]) > 0.0:
                errs.append(
                    "--exploration-by-kind does not apply to combat decisions ('combat'/'0'/'combat_select'/'8'); use --combat-temperature instead"
                )
            has_explore = bool(np.any(exp_tbl > 0.0))
        except ValueError as exc:
            errs.append(f"Invalid --exploration-by-kind: {exc}")

    raw_ctemp = getattr(args, "combat_temperature", 1.0)
    combat_temp = float(1.0 if raw_ctemp is None else raw_ctemp)
    if (not np.isfinite(combat_temp)) or combat_temp <= 0.0:
        errs.append("--combat-temperature must be > 0.0")

    raw_ckeep = getattr(args, "confident_keep", 1.0)
    conf_keep = float(1.0 if raw_ckeep is None else raw_ckeep)
    if (not np.isfinite(conf_keep)) or conf_keep <= 0.0 or conf_keep > 1.0:
        errs.append("--confident-keep must be in (0.0, 1.0]")

    raw_ctau = getattr(args, "confident_tau", 0.90)
    conf_tau = float(0.90 if raw_ctau is None else raw_ctau)
    if (not np.isfinite(conf_tau)) or conf_tau < 0.0 or conf_tau > 1.0:
        errs.append("--confident-tau must be in [0.0, 1.0]")

    raw_klt = getattr(args, "kl_lr_target", 0.0)
    kl_lr_tgt = float(0.0 if raw_klt is None else raw_klt)
    if (not np.isfinite(kl_lr_tgt)) or kl_lr_tgt < 0.0:
        errs.append("--kl-lr-target must be >= 0.0")

    raw_klms = getattr(args, "kl_lr_min_scale", 0.25)
    kl_lr_min = float(0.25 if raw_klms is None else raw_klms)
    if (not np.isfinite(kl_lr_min)) or kl_lr_min <= 0.0 or kl_lr_min > 1.0:
        errs.append("--kl-lr-min-scale must be in (0.0, 1.0]")

    raw_rfp = getattr(args, "rare_fork_prob", 0.0)
    rare_p = float(0.0 if raw_rfp is None else raw_rfp)
    if (not np.isfinite(rare_p)) or rare_p < 0.0 or rare_p > 1.0:
        errs.append("--rare-fork-prob must be in [0.0, 1.0]")
    if rare_p > 0.0 and fork_f <= 0.0:
        errs.append("--rare-fork-prob > 0 requires --fork-frac > 0")

    raw_rft = getattr(args, "rare_fork_top_frac", 0.20)
    rare_top = float(0.20 if raw_rft is None else raw_rft)
    if (not np.isfinite(rare_top)) or rare_top <= 0.0 or rare_top > 1.0:
        errs.append("--rare-fork-top-frac must be in (0.0, 1.0]")

    raw_rfm = getattr(args, "rare_fork_max_replays", 4)
    rare_max_rep = int(4 if raw_rfm is None else raw_rfm)
    if rare_max_rep < 1:
        errs.append("--rare-fork-max-replays must be >= 1")

    raw_sh_end = getattr(args, "shaping_end_scale", 1.0)
    shaping_end = float(1.0 if raw_sh_end is None else raw_sh_end)
    if (not np.isfinite(shaping_end)) or shaping_end < 0.0 or shaping_end > 1.0:
        errs.append("--shaping-end-scale must be in [0.0, 1.0]")

    raw_sh_until = getattr(args, "shaping_anneal_until_frac", 1.0)
    shaping_until = float(1.0 if raw_sh_until is None else raw_sh_until)
    if (not np.isfinite(shaping_until)) or shaping_until <= 0.0 or shaping_until > 1.0:
        errs.append("--shaping-anneal-until-frac must be in (0.0, 1.0]")

    raw_max_ss = getattr(args, "max_session_steps", 0)
    max_ss = int(0 if raw_max_ss is None else raw_max_ss)
    if max_ss < 0:
        errs.append("--max-session-steps must be >= 0")

    raw_tg = getattr(args, "gpu_thermal_guard_c", 82.0)
    tg_c = float(82.0 if raw_tg is None else raw_tg)
    if (not np.isfinite(tg_c)) or tg_c < 0.0:
        errs.append("--gpu-thermal-guard-c must be >= 0.0")
    raw_tr = getattr(args, "gpu_thermal_resume_c", 77.0)
    tr_c = float(77.0 if raw_tr is None else raw_tr)
    if tg_c > 0.0 and ((not np.isfinite(tr_c)) or tr_c >= tg_c):
        errs.append("--gpu-thermal-resume-c must be finite and < --gpu-thermal-guard-c")
    raw_tmw = getattr(args, "gpu_thermal_max_wait_s", 25.0)
    tmw_s = float(25.0 if raw_tmw is None else raw_tmw)
    if (not np.isfinite(tmw_s)) or tmw_s < 0.0:
        errs.append("--gpu-thermal-max-wait-s must be >= 0.0")

    combat_temp_active = np.isfinite(combat_temp) and abs(combat_temp - 1.0) > 1e-6
    if (has_explore or combat_temp_active) and pipeline == "async1":
        errs.append("--pipeline async1 does not support --exploration-by-kind or --combat-temperature != 1.0")
    if (has_explore or combat_temp_active) and ewma_mode != "off":
        errs.append("--ppo-ewma-mode ema_reuse is incompatible with --exploration-by-kind or --combat-temperature != 1.0")
    if pipeline == "async1" and rare_p > 0.0:
        errs.append("--pipeline async1 does not support --rare-fork-prob > 0")
    if pipeline == "async1" and np.isfinite(conf_keep) and conf_keep < 1.0:
        errs.append("--pipeline async1 does not support --confident-keep < 1.0 (requires state_max_probs)")
    if pipeline == "async1" and np.isfinite(shaping_end) and abs(shaping_end - 1.0) > 1e-6:
        errs.append("--pipeline async1 does not support --shaping-end-scale != 1.0")
    if pipeline == "async1" and max_ss > 0:
        errs.append("--pipeline async1 does not support --max-session-steps > 0")

    raw_eval_sk = getattr(args, "eval_scaffold_keys", 0)
    eval_sk = int(0 if raw_eval_sk is None else raw_eval_sk)
    if eval_sk < 0 or eval_sk > 7:
        errs.append("--eval-scaffold-keys must be in [0, 7]")

    fbw_spec = str(getattr(args, "fork_bucket_weights", "") or "")
    if fbw_spec.strip():
        try:
            parse_fork_bucket_weights(fbw_spec)
        except ValueError as exc:
            errs.append(f"Invalid --fork-bucket-weights: {exc}")

    return errs


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Epoch 8+ Unified Entity Transformer PPO Trainer")
    ap.add_argument("--recipe", type=str, default="", help="Optional JSON recipe setting CLI defaults (explicit CLI flags override)")
    ap.add_argument("--games", type=int, default=256)
    ap.add_argument("--k-envs", type=int, default=128)
    ap.add_argument("--target-decisions", type=int, default=8192)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--muon-lr", type=float, default=1e-3)
    ap.add_argument("--muon-wd", type=float, default=0.0, help="Decoupled weight decay for Muon hidden matrices (0.0=off)")
    ap.add_argument("--adam-wd", type=float, default=0.0, help="Decoupled AdamW weight decay for linear non-Muon weights (0.0=off)")
    ap.add_argument("--lr-schedule", type=str, default="cosine", choices=["constant", "cosine"])
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--min-lr-mult", type=float, default=0.15)
    ap.add_argument("--ent-combat", type=float, default=0.01)
    ap.add_argument("--ent-macro", type=float, default=0.02)
    ap.add_argument("--ent-end-mult", type=float, default=0.5)
    ap.add_argument("--arch-version", type=str, default=None, choices=["v1", "v2"], help="Unified model architecture version (v1 or v2; defaults to checkpoint arch on --resume, else v1)")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--d-cand", type=int, default=None, help="Optional v2 candidate-head width (default: d_model)")
    ap.add_argument("--d-ff-cand", type=int, default=None, help="Optional v2 candidate-head SwiGLU width (default: d_ff)")
    ap.add_argument("--n-heads-cand", type=int, default=None, help="Optional v2 candidate-head attention heads (default: n_heads)")
    ap.add_argument(
        "--pw-mv-mode",
        type=str,
        default=None,
        choices=["cross_attn", "owner_scatter"],
        help="Optional v2 PW/MV trunk fusion mode (default: cross_attn)",
    )
    ap.add_argument("--use-sdpa", dest="use_sdpa", action="store_true", default=None, help="Use F.scaled_dot_product_attention (default on CUDA)")
    ap.add_argument("--no-sdpa", dest="use_sdpa", action="store_false", help="Disable SDPA attention path")
    ap.add_argument("--pub-value-mode", type=str, default=None, choices=["mse", "hl", "blend"])
    ap.add_argument("--pub-hl-beta-end", type=float, default=1.0)
    ap.add_argument("--hl-mode", type=str, default="legacy", choices=["legacy", "off", "calibrated"])
    ap.add_argument("--hl-beta-end", type=float, default=None)
    ap.add_argument("--macro-pi-weight", type=float, default=1.0)
    ap.add_argument("--reward-mode", type=str, default="legacy", choices=["legacy", "act4_decoupled"])
    ap.add_argument("--ema-kl-coef", type=float, default=0.01)
    ap.add_argument("--ema-decay", type=float, default=0.95)
    ap.add_argument("--use-factored-macro-critic", action="store_true")
    ap.add_argument("--combat-practice-frac", type=float, default=0.5)
    ap.add_argument("--fork-frac", type=float, default=0.0)
    ap.add_argument("--tree-distill-frac", type=float, default=0.15)
    ap.add_argument("--tree-distill-sims", type=int, default=8)
    ap.add_argument("--tree-distill-coef", type=float, default=0.10)
    ap.add_argument("--max-wall-sec", type=float, default=0.0)
    ap.add_argument("--max-session-steps", type=int, default=0, help="Exact number of outer PPO updates for this session (0=off; drives schedule frac when >0, sync pipeline only)")
    ap.add_argument("--schedule-by-wall", action="store_true", help="Drive LR/entropy/HL-beta schedule frac from elapsed/max_wall_sec (prevents warmup-pinning on time-boxed resumes)")
    ap.add_argument("--scaffold-keys", type=int, default=0)
    ap.add_argument("--scaffold-keys-mix", type=str, default="", help="Curriculum key-mode mixture e.g. 3:0.15,6:0.45,7:0.25,0:0.15")
    ap.add_argument("--key-shaping-bonus", type=float, default=0.0, help="Opt-in shaping bonus per newly acquired key in act4_decoupled mode")
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--ascension-schedule", type=str, default="", help="Curriculum schedule frac:asc,...")
    ap.add_argument("--ascension-mix", type=str, default="", help="Multi-ascension mixture e.g. 0:0.25,5:0.45,10:0.30")
    ap.add_argument("--eval-ascensions", type=str, default="", help="Comma-separated evaluation ascensions e.g. 0,5,10")
    ap.add_argument("--ckpt-dir", type=str, default="checkpoints/unified")
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--export-onnx", type=str, default="")
    ap.add_argument("--eval-seeds", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-is-tree-seeds", type=int, default=0)
    ap.add_argument("--eval-is-tree-every", type=int, default=0, help="Run periodic IS-Tree eval every N pure evals (0=final only)")
    ap.add_argument("--preflight-surfaces", type=str, default="warn", choices=["warn", "abort", "off"])
    ap.add_argument("--pool-every", type=int, default=5)
    ap.add_argument("--pool-min-gap", type=int, default=0, help="Minimum step spacing between retained pool checkpoints (0=FIFO)")
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--save-at-steps", type=str, default="", help="Comma-separated exact step indices to save step_<K>_iso.pt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--cpu-affinity", type=str, default="auto", choices=["auto", "phys14", "pcores", "all"])
    ap.add_argument(
        "--no-keep-awake",
        action="store_true",
        default=False,
        help="Disable Windows/WSL2 SetThreadExecutionState keep-awake guard against Modern Standby throttling",
    )
    ap.add_argument(
        "--gpu-thermal-guard-c",
        type=float,
        default=82.0,
        help="Pause briefly between outer steps if GPU temp >= threshold C (0=off, prevents 85C->29W latch)",
    )
    ap.add_argument(
        "--gpu-thermal-resume-c",
        type=float,
        default=77.0,
        help="Target GPU cooldown temperature C during thermal guard pause",
    )
    ap.add_argument(
        "--gpu-thermal-max-wait-s",
        type=float,
        default=25.0,
        help="Maximum seconds to pause per outer step when thermal guard triggers (0=off)",
    )
    ap.add_argument("--compile", type=str, default="auto", choices=["auto", "on", "off"], help="TorchInductor/Triton subgraph fusion (auto enables on Linux+CUDA+Triton)")
    ap.add_argument("--max-pool-ckpts", type=int, default=20, help="Keep at most N pool snapshots (0=unlimited)")
    # Phase 2: Forced EndTurn fast-forward + macro trivial masking + 1-step async Actor-Learner
    ap.add_argument("--pipeline", type=str, default="sync", choices=["sync", "async1"], help="sync or bounded-staleness 1-step overlapped async Actor-Learner")
    ap.add_argument("--auto-end-turn", dest="auto_end_turn", action="store_true", default=True, help="Fast-forward intra-battle forced single-choice EndTurn inside Rust")
    ap.add_argument("--no-auto-end-turn", dest="auto_end_turn", action="store_false", help="Disable intra-battle forced EndTurn fast-forward")
    ap.add_argument("--mask-trivial-policy", dest="mask_trivial_policy", action="store_true", default=True, help="Exclude cand_count<=1 forced frames from policy/entropy/KL denominators")
    ap.add_argument("--no-mask-trivial-policy", dest="mask_trivial_policy", action="store_false", help="Include cand_count<=1 frames in policy loss denominators")
    ap.add_argument("--vtrace-clip", type=float, default=1.0, help="1-step V-trace rho/c clip in async1 mode (0=off)")
    ap.add_argument("--max-approx-kl", type=float, default=0.04, help="Early-stop remaining PPO epochs when epoch KL exceeds threshold (0=off)")
    # Phase 3: PPG dual-timescale macro/distill auxiliary replay + progressive growing
    ap.add_argument("--ppg-every", type=int, default=0, help="Run PPG auxiliary phase every N PPO steps (0=off)")
    ap.add_argument("--ppg-epochs", type=int, default=2, help="Auxiliary epochs per PPG phase")
    ap.add_argument("--ppg-batch", type=int, default=4096, help="Samples drawn from UnifiedAuxReplayBuffer per PPG phase")
    ap.add_argument("--ppg-bc-coef", type=float, default=1.0, help="KL policy anchor weight during PPG auxiliary phase")
    ap.add_argument("--ppg-cap", type=int, default=32768, help="Capacity of UnifiedAuxReplayBuffer")
    ap.add_argument("--grow-schedule", type=str, default="", help="Optional progressive growth spec e.g. 0.5:256x4x4x1024")
    # Phase 4: Same-seed CRN macro group counterfactual rollouts (VinePPO)
    ap.add_argument("--macro-vine-frac", type=float, default=0.0, help="Fraction of macro decisions evaluated via same-seed CRN group rollouts (0=off)")
    ap.add_argument("--macro-vine-horizon", type=int, default=6, help="Floor horizon for CRN macro counterfactual rollouts")
    ap.add_argument("--macro-vine-tau", type=float, default=0.5, help="Advantage temperature for CRN soft teacher distribution")
    ap.add_argument("--macro-vine-sigma-floor", type=float, default=0.025, help="Minimum Q-std floor preventing micro-noise amplification in MacroVine")
    ap.add_argument("--macro-vine-min-spread", type=float, default=0.01, help="Minimum Q-spread required to emit a MacroVine teacher distribution")
    ap.add_argument("--macro-vine-prior-eps", type=float, default=0.08, help="Uniform mixture prior floor preventing collapsed MacroVine logits from -inf trapping")
    ap.add_argument("--macro-vine-elite-horizon", action="store_true", help="Extend MacroVine branches up to +4 floors until an Elite/Boss finishes")
    ap.add_argument("--macro-vine-to-boss", action="store_true", help="Wave 3A: Extend MacroVine CRN branches until current Act Boss completes (or 12 floors)")
    ap.add_argument("--macro-vine-per-floor-crn", action="store_true", help="Retest R6: Reseed MacroVine CRN per map floor to avoid draw/encounter decoherence")
    ap.add_argument("--macro-vine-v-coef", type=float, default=0.0, help="Wave 3A: Low-variance CRN expected value calibration weight for V_macro (0=off)")
    ap.add_argument("--macro-vine-pair-coef", type=float, default=0.0, help="Mechanism 1: CRN pairwise rank SmoothL1 loss weight on post-choice macro states (0=off)")
    ap.add_argument("--macro-vine-crn-k", type=int, default=1, help="MacroVine v2: Number of CRN rollout seeds per (group, candidate)")
    ap.add_argument("--macro-vine-max-branches", type=int, default=384, help="MacroVine v2: Maximum total active CRN branches across groups")
    ap.add_argument("--macro-vine-mpo-kl", type=float, default=0.0, help="MacroVine v2: Exact KL trust-region delta for adaptive MPO teacher (0=legacy tilt)")
    ap.add_argument("--macro-vine-shop-eps", type=float, default=0.20, help="MacroVine v2: Uniform mixture prior floor for Shop/DeckRemove under MPO")
    ap.add_argument("--macro-vine-pair-margin", type=float, default=0.002, help="MacroVine v2: Minimum |dq| margin to retain a CRN pair")
    ap.add_argument("--macro-vine-pair-weight-scale", type=float, default=0.0, help="MacroVine v2: Margin weighting scale clamp(|dq|/scale, max=1.0) for L_pair (0=unweighted)")
    ap.add_argument("--macro-vine-pair-bt-coef", type=float, default=0.0, help="MacroVine v2: Bradley-Terry pairwise logistic loss weight on CRN pairs (0=off)")
    ap.add_argument("--macro-vine-pair-bt-beta", type=float, default=8.0, help="MacroVine v2: Inverse temperature beta for Bradley-Terry pairwise loss")
    ap.add_argument("--macro-vine-t0-cv-v-coef", type=float, default=0.0, help="MacroVine v2: Zero-variance t0 control-variate value regression weight (0=off)")
    # Wave 2/3/4 & Epoch 10/12 Risk-Gated Overhaul switches
    ap.add_argument("--combat-pub-target", type=str, default="tactical", choices=["legacy", "tactical", "tactical_res", "macro_cont", "factored_cv"], help="Public combat value head target (tactical=[0,1.25], tactical_res=tactical+res_delta, macro_cont=clip(v_post,0.05,3.49), factored_cv=p_win*(1+dv))")
    ap.add_argument("--combat-res-scale", type=float, default=0.5, help="Resource delta scale when --combat-pub-target tactical_res is enabled")
    ap.add_argument("--use-combat-res-head", action="store_true", help="Mechanism 2: Zero-init baseline-subtracted counterfactual resource residual head V_res(s)")
    ap.add_argument("--combat-res-coef", type=float, default=1.0, help="Mechanism 2: SmoothL1 weight for V_res counterfactual residual supervision")
    ap.add_argument("--use-factored-combat-critic", action="store_true", help="Wave B: Enable factored combat value heads V_combat = p_win * (1 + dv)")
    ap.add_argument("--factored-cv-alpha", type=float, default=-1.0, help="Wave B: Cold-start blend alpha for factored_cv (-1.0 = auto ramp from scale-invariant ema_vmacro_r2, [0,1] = fixed)")
    ap.add_argument("--unified-vpub-terminal", action="store_true", help="Wave B: Forward unified_vpub_terminal=True to Rust IS-Tree search")
    ap.add_argument("--hl-macro-min", type=float, default=None, help="Optional HL-Gauss min bound for privileged macro value head")
    ap.add_argument("--hl-macro-max", type=float, default=None, help="Optional HL-Gauss max bound for privileged macro value head")
    ap.add_argument("--pub-hl-macro-min", type=float, default=None, help="Optional HL-Gauss min bound for public macro value head")
    ap.add_argument("--pub-hl-macro-max", type=float, default=None, help="Optional HL-Gauss max bound for public macro value head")
    ap.add_argument("--ppg-max-tree-age", type=int, default=8, help="Max step staleness for replaying search/vine teacher policies in PPG")
    ap.add_argument("--ppg-unchoke-teacher", dest="ppg_unchoke_teacher", action="store_true", default=True, help="Reduce BC KL anchor on fresh teacher frames in PPG")
    ap.add_argument("--no-ppg-unchoke-teacher", dest="ppg_unchoke_teacher", action="store_false", help="Apply full BC KL anchor even on fresh teacher frames in PPG")
    ap.add_argument("--tree-leaf-mode", type=int, default=1, choices=[0, 1], help="IS-Tree leaf wire encoding mode during distillation/eval")
    ap.add_argument("--tree-auto-end-turn", action="store_true", help="Enable forced EndTurn fast-forward inside IS-Tree")
    ap.add_argument("--tree-enable-dag", action="store_true", help="Enable PublicSig DAG transposition table inside IS-Tree")
    ap.add_argument("--use-synergy-attn", action="store_true", help="Enable zero-init PMA pool attention + candidate-to-entity cross-attention in UnifiedNet")
    ap.add_argument("--synergy-scope", type=str, default=None, choices=["all", "deck_relic"], help="Synergy PMA scope (defaults to 'deck_relic' when --use-synergy-attn is set, else 'all')")
    ap.add_argument("--use-proto-pool", action="store_true", help="Enable Wave 2B zero-drift lightweight Multi-Prototype Pool (4 Deck + 2 Relic queries) + rank-32 bilinear macro synergy")
    ap.add_argument("--use-asc-film", action="store_true", help="Wave 4A: Enable zero-drift 16-dim Ascension threshold FiLM modulation on UnifiedNet global summary")
    ap.add_argument("--asc-bucket-norm", action="store_true", help="Wave 4A: Stratify FightEndCenter and PPO advantage normalization by Ascension difficulty tier")
    ap.add_argument("--reanalyze-every", type=int, default=0, help="Wave 4B: Run offline Frontier IS-Tree Reanalyze distillation every N PPO steps (0=off)")
    ap.add_argument("--reanalyze-sims", type=int, default=64, help="Wave 4B: Deep IS-Tree simulation budget per reanalyzed frontier state")
    ap.add_argument("--reanalyze-batch", type=int, default=32, help="Wave 4B: Number of frontier combat snapshots reanalyzed per cycle")
    ap.add_argument("--reanalyze-kl-coef", type=float, default=0.25, help="Wave 4B: KL policy distillation weight for reanalyzed frontier states")
    ap.add_argument("--reanalyze-mode", type=str, default="isolated", choices=["isolated", "merge_batch"], help="Retest R5: 'isolated' runs separate optimizer.step(); 'merge_batch' mixes mode=1 frontier IS-Tree targets into main PPO minibatches")
    ap.add_argument("--reanalyze-leaf-mode", type=int, default=1, choices=[0, 1], help="Retest R5: IS-Tree leaf encoding mode during Reanalyze (default 1 = match Run mode)")
    ap.add_argument("--reanalyze-enable-dag", action="store_true", help="Retest R5: Enable PublicSig DAG transposition table in Reanalyze (default False)")
    ap.add_argument("--cuda-graphs", type=str, default="auto", choices=["off", "auto", "on"], help="Enable static-bucket CUDA Graph inference for rollout/search waves")
    ap.add_argument("--no-pw-mv", action="store_true", help="Disable Epoch 13 BindPW/MoveMLP Option-2 trunk residual blocks")
    # Epoch 12/13 Risk-Gated Transfer (Phase 1A/1B/1C)
    ap.add_argument("--fh-mode", type=str, default=None, choices=["legacy", "horizon12"], help="Aux future-outcome head mode ('horizon12' = H=12 causal 5-dim)")
    ap.add_argument("--fh-horizon", type=int, default=None, help="Causal future horizon turns for fh_mode='horizon12'")
    ap.add_argument("--fh-lr", type=float, default=1e-4, help="Constant Adam LR for separate fh_pred optimizer in fh_mode='horizon12'")
    ap.add_argument("--fh-max-grad-norm", type=float, default=0.5, help="Gradient clip norm for separate fh_pred optimizer")
    ap.add_argument("--kickstart-teacher", type=str, default="", help="Optional public-policy-only teacher checkpoint path for KL Kickstarting")
    ap.add_argument("--kickstart-coef", type=float, default=0.15, help="Initial public forward-KL coefficient against kickstart teacher")
    ap.add_argument("--kickstart-until-frac", type=float, default=0.35, help="Linearly anneal kickstart KL weight to 0 by this run fraction")
    ap.add_argument("--kickstart-act1-mult", type=float, default=2.0, help="Relative weight multiplier on Act-1 kickstart KL frames")
    ap.add_argument("--batch-stage-schedule", type=str, default="", help="Dynamic batch scaling schedule e.g. '0.45:2,0.75:4' (scales target_decisions & inner scaling mode)")
    ap.add_argument(
        "--batch-stage-inner-mode",
        type=str,
        default="legacy_scale_accum",
        choices=["legacy_scale_accum", "keep_inner_steps", "sqrt_lr_accum"],
        help="Inner-loop scaling when batch_mult > 1 (legacy_scale_accum=default, keep_inner_steps=fixed accum & 1.0x LR preferred with Muon, sqrt_lr_accum=accum*M & sqrt(M)*LR)",
    )
    ap.add_argument("--clip-eps", type=float, default=0.2, help="Initial PPO clip epsilon (default: 0.2)")
    ap.add_argument("--clip-eps-end", type=float, default=-1.0, help="Final PPO clip epsilon at frac=1.0 (< 0 disables annealing)")
    ap.add_argument(
        "--ppo-ewma-mode",
        type=str,
        default="off",
        choices=["off", "ema_reuse"],
        help="Optional PPO-EWMA proximal anchor mode ('ema_reuse' reuses ema_lp_all with 0 extra forward passes)",
    )
    ap.add_argument("--ppo-ewma-is-clip", type=float, default=5.0, help="Upper IS ratio cap pi_prox/pi_old for PPO-EWMA (0=unclipped)")
    ap.add_argument("--outer-disp-window", type=int, default=20, help="Window length (outer steps) for outer displacement ratio telemetry")
    # SpireNet / Spire-Advisor adaptations (Waves 1 & 2, 100% opt-in default-OFF)
    ap.add_argument("--use-domain-aux", action="store_true", help="Enable Wave 2 SlayDomainAuxV2 zero-init structural features (arch_version=v2 only)")
    ap.add_argument("--uniform-kl-by-kind", type=str, default="", help="Per-decision-kind KL(u_choice||pi) weights normalized over non-trivial rows & annealed with --ent-end-mult e.g. 'card_reward:0.015,shop:0.015,map:0.008'")
    ap.add_argument("--exploration-by-kind", type=str, default="", help="Per-decision-kind macro epsilon-uniform mixing e.g. 'card_reward:0.05,shop:0.05'")
    ap.add_argument("--combat-temperature", type=float, default=1.0, help="Combat decision (dec 0,8) rollout sampling temperature (>0, 1.0=off)")
    ap.add_argument("--confident-keep", type=float, default=1.0, help="Subsample keep rate in (0,1] for confident combat frames max(pi)>=tau (1.0=off)")
    ap.add_argument("--confident-tau", type=float, default=0.90, help="Probability threshold max(pi) for confident combat frame subsampling")
    ap.add_argument("--no-confident-ipw-value", dest="confident_ipw_value", action="store_false", default=True, help="Disable 1/keep IPW weight on kept confident combat frames")
    ap.add_argument("--kl-lr-target", type=float, default=0.0, help="Soft KL brake threshold reducing Adam/Muon LR on remaining epochs (0=off)")
    ap.add_argument("--kl-lr-min-scale", type=float, default=0.25, help="Minimum LR multiplier applied by soft KL brake in (0,1]")
    ap.add_argument("--rare-fork-prob", type=float, default=0.0, help="Probability within --fork-frac slots to sample rare-win snapshots (0=off)")
    ap.add_argument("--rare-fork-top-frac", type=float, default=0.20, help="Top item-rarity quantile admitted to RareWinForkBank")
    ap.add_argument("--rare-fork-max-replays", type=int, default=4, help="Maximum replays per rare-win snapshot before expiry")
    ap.add_argument("--shaping-end-scale", type=float, default=1.0, help="Final multiplier for intermediate floor/act/key shaping bonuses (1.0=off; preserves terminal act3/heart/win rewards)")
    ap.add_argument("--shaping-anneal-until-frac", type=float, default=1.0, help="Session fraction in (0, 1] at which shaping reaches --shaping-end-scale (default: 1.0)")
    ap.add_argument(
        "--pub-macro-target",
        type=str,
        default="shaped",
        choices=["shaped", "true_terminal"],
        help="Target for V_pub macro head: 'shaped' (default, matches v_priv GAE) or 'true_terminal' (Route A undiscounted true terminal MC return, decoupled from shaping/v_priv)",
    )
    ap.add_argument(
        "--vpub-rel-dv-eps",
        type=float,
        default=0.0,
        help="Route A: denominator floor for multiplicative Bellman relative combat dv=(V_post-V_ref)/max(V_ref, eps) in [0, 2.0] (0.0=additive)",
    )
    ap.add_argument(
        "--pub-hl-macro-bins",
        type=int,
        default=None,
        help="Route A Level 1.5: optional independent HL-Gauss bin count for pub_value_hl_macro (e.g. 101, >=5, v2 only)",
    )
    ap.add_argument(
        "--pub-td-lambda",
        type=float,
        default=1.0,
        help="Route A Level 1.5: EMA-bootstrapped TD(lambda) on true_rewards for pub_macro_target='true_terminal' (1.0=pure MC)",
    )
    ap.add_argument(
        "--pub-td-mc-steps",
        type=int,
        default=0,
        help="Route A Level 1.5: initial MC-only steps (lambda=1.0) before snapping macro heads into EMA and starting TD warmup",
    )
    ap.add_argument(
        "--pub-td-warmup-steps",
        type=int,
        default=0,
        help="Route A Level 1.5: linear warmup steps from lambda=1.0 to --pub-td-lambda after --pub-td-mc-steps",
    )
    ap.add_argument(
        "--macro-vine-true-pair-margin",
        type=float,
        default=0.012,
        help="Route A Level 1.5: minimum |dq_true| margin to retain a MacroVine CRN true-value pair",
    )
    ap.add_argument(
        "--macro-vine-true-pair-weight-scale",
        type=float,
        default=0.08,
        help="Route A Level 1.5: margin weighting scale clamp(|dq_true|/scale, max=1.0) for V_pub CRN pair loss",
    )
    ap.add_argument(
        "--pub-macro-head-lr-mult",
        type=float,
        default=1.0,
        help="Route A Level 1.5: Adam LR multiplier for pub_value_mlp_macro and pub_value_hl_macro when pub_macro_target='true_terminal'",
    )
    ap.add_argument(
        "--fork-bucket-weights",
        type=str,
        default="",
        help="Opt-in canonical fork-bucket sampling weights e.g. act1_boss_pre:0.05,act2_mid:0.20,act2_preboss:0.25,act3_mid:0.20,act3_preboss:0.20,act4_entry:0.10",
    )
    ap.add_argument(
        "--eval-scaffold-keys",
        type=int,
        default=0,
        help="Scaffold key mode (0..7) used by periodic/final evaluate_pure_unified and eval_is_tree probes",
    )
    return ap


def load_and_apply_recipe(
    ap: argparse.ArgumentParser,
    argv: list[str] | None = None,
) -> tuple[argparse.Namespace, dict[str, str]]:
    """Apply `--recipe <json>` defaults before full CLI parsing (CLI overrides recipe)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--recipe", type=str, default="")
    pre_ns, _ = pre.parse_known_args(argv)
    recipe_raw = str(getattr(pre_ns, "recipe", "") or "").strip()
    recipe_info: dict[str, str] = {}
    if recipe_raw:
        rp = Path(recipe_raw)
        if not rp.exists() and not rp.is_absolute():
            alt = ROOT / rp
            if alt.exists():
                rp = alt
        if not rp.is_file():
            ap.error(f"Recipe file not found: {recipe_raw}")
        try:
            obj = json.loads(rp.read_text(encoding="utf-8"))
        except Exception as e:
            ap.error(f"Failed to parse recipe JSON {rp}: {e}")
        if not isinstance(obj, dict):
            ap.error(f"Recipe JSON {rp} must be an object mapping CLI dest -> value")
        valid_dests = {a.dest for a in ap._actions if a.dest != "help"}
        filtered: dict[str, Any] = {}
        unknown_keys: list[str] = []
        for k, v in obj.items():
            if str(k).startswith("_") or str(k) in ("comment", "description"):
                continue
            if str(k) not in valid_dests:
                unknown_keys.append(str(k))
            else:
                filtered[str(k)] = v
        if unknown_keys:
            ap.error(f"Unknown recipe key(s) in {rp}: {', '.join(sorted(unknown_keys))}")
        canonical_bytes = json.dumps(filtered, sort_keys=True, separators=(",", ":")).encode("utf-8")
        recipe_info = {
            "recipe_path": rp.as_posix(),
            "recipe_sha256": hashlib.sha256(canonical_bytes).hexdigest(),
        }
        ap.set_defaults(**filtered)
    args = ap.parse_args(argv)
    return args, recipe_info


def _build_fresh_model_config_dict(
    args: argparse.Namespace,
    *,
    eff_arch_fresh: str,
    eff_use_sdpa: bool,
    eff_pub_value_mode: str,
    eff_hl_mode: str,
    eff_pub_hl_c_max: float | None,
    eff_synergy_scope: str,
) -> dict[str, Any]:
    """Assemble model config dict for fresh (non-resumed) initialization."""
    eff_fh_mode_fresh = str(getattr(args, "fh_mode", None) or "legacy")
    raw_fh_horizon = getattr(args, "fh_horizon", None)
    eff_fh_horizon_fresh = 12 if raw_fh_horizon is None else max(1, int(raw_fh_horizon))
    eff_fc_fresh = bool(getattr(args, "use_factored_combat_critic", False)) or (
        str(getattr(args, "combat_pub_target", "tactical")).strip().lower() == "factored_cv"
    )
    cfg_d_fresh: dict[str, Any] = {
        "arch_version": eff_arch_fresh,
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "d_ff": args.d_ff,
        "use_sdpa": bool(eff_use_sdpa),
        "pub_value_mode": eff_pub_value_mode,
        "hl_mode": eff_hl_mode,
        "pub_hl_combat_max": eff_pub_hl_c_max,
        "use_factored_macro_critic": bool(getattr(args, "use_factored_macro_critic", False)),
        "use_synergy_attn": bool(getattr(args, "use_synergy_attn", False)),
        "synergy_scope": eff_synergy_scope,
        "use_proto_pool": bool(getattr(args, "use_proto_pool", False)),
        "use_asc_film": bool(getattr(args, "use_asc_film", False)),
        "use_combat_res_head": bool(getattr(args, "use_combat_res_head", False)),
        "use_factored_combat_critic": eff_fc_fresh,
        "hl_macro_min": getattr(args, "hl_macro_min", None),
        "hl_macro_max": getattr(args, "hl_macro_max", None),
        "pub_hl_macro_min": getattr(args, "pub_hl_macro_min", None),
        "pub_hl_macro_max": getattr(args, "pub_hl_macro_max", None),
        "pub_hl_macro_bins": getattr(args, "pub_hl_macro_bins", None),
        "use_pw_mv": (not bool(getattr(args, "no_pw_mv", False))),
        "fh_mode": eff_fh_mode_fresh,
        "fh_horizon": eff_fh_horizon_fresh,
    }
    if eff_arch_fresh == "v2":
        cfg_d_fresh["use_synergy_attn"] = False
        cfg_d_fresh["use_proto_pool"] = False
        if cfg_d_fresh["hl_macro_min"] is None:
            cfg_d_fresh["hl_macro_min"] = 0.0
        if cfg_d_fresh["hl_macro_max"] is None:
            cfg_d_fresh["hl_macro_max"] = 4.0
        if cfg_d_fresh["pub_hl_macro_min"] is None:
            cfg_d_fresh["pub_hl_macro_min"] = 0.0
        if cfg_d_fresh["pub_hl_macro_max"] is None:
            cfg_d_fresh["pub_hl_macro_max"] = 4.0
        if cfg_d_fresh["pub_hl_macro_bins"] is not None:
            cfg_d_fresh["pub_hl_macro_bins"] = int(cfg_d_fresh["pub_hl_macro_bins"])
        if getattr(args, "d_cand", None) is not None:
            cfg_d_fresh["d_cand"] = int(args.d_cand)
        if getattr(args, "d_ff_cand", None) is not None:
            cfg_d_fresh["d_ff_cand"] = int(args.d_ff_cand)
        if getattr(args, "n_heads_cand", None) is not None:
            cfg_d_fresh["n_heads_cand"] = int(args.n_heads_cand)
        raw_pw_mv = getattr(args, "pw_mv_mode", None)
        cfg_d_fresh["pw_mv_mode"] = str(raw_pw_mv).strip().lower() if raw_pw_mv is not None else "cross_attn"
        cfg_d_fresh["use_domain_aux"] = bool(getattr(args, "use_domain_aux", False))
    return cfg_d_fresh


def main() -> None:
    pyd_md5 = assert_engine_matches("train_unified")
    import sts_rust_engine as sts  # noqa: E402

    ap = build_arg_parser()
    args, recipe_info = load_and_apply_recipe(ap)
    arg_errs = validate_train_args(args)
    if arg_errs:
        ap.error("; ".join(arg_errs))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_bf16 = device.type == "cuda"
    eff_use_sdpa = (device.type == "cuda") if args.use_sdpa is None else bool(args.use_sdpa)
    args.use_sdpa = eff_use_sdpa
    eff_hl_mode = str(args.hl_mode)
    raw_pub_value_mode = args.pub_value_mode
    cli_arch_version = getattr(args, "arch_version", None)
    eff_pub_value_mode = (
        str(raw_pub_value_mode)
        if raw_pub_value_mode is not None
        else ("blend" if eff_hl_mode == "calibrated" else "mse")
    )
    args.pub_value_mode = eff_pub_value_mode
    save_at_steps_set = {
        int(tok.strip())
        for tok in str(getattr(args, "save_at_steps", "")).split(",")
        if tok.strip()
    }
    eff_hl_beta_end = (
        float(args.hl_beta_end)
        if args.hl_beta_end is not None
        else (1.0 if eff_hl_mode == "calibrated" else 0.0)
    )
    eff_synergy_scope = (
        str(args.synergy_scope)
        if args.synergy_scope is not None
        else ("deck_relic" if bool(args.use_synergy_attn) else "all")
    )
    eff_pub_hl_c_max = (
        3.5 if (eff_hl_mode == "calibrated" and str(args.combat_pub_target) == "macro_cont") else None
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)

    sys_perf_info = configure_training_process(
        affinity=str(args.cpu_affinity),
        boost_priority=True,
        disable_eco_qos=True,
    )
    keep_awake = TrainingKeepAwake(enabled=(not bool(getattr(args, "no_keep_awake", False))))
    keep_awake.start()
    sys_perf_info["keep_awake"] = keep_awake.mode
    gpu_watchdog = (
        GpuPowerWatchdog(
            interval_s=30.0,
            thermal_guard_c=float(args.gpu_thermal_guard_c),
            thermal_resume_c=float(args.gpu_thermal_resume_c),
            thermal_max_wait_s=float(args.gpu_thermal_max_wait_s),
        )
        if device.type == "cuda"
        else None
    )
    print(format_sys_perf_banner(sys_perf_info), flush=True)

    resume_path = str(args.resume or "").strip()
    if resume_path:
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")
        blob = torch.load(resume_path, map_location="cpu", weights_only=False)
        try:
            cfg = resolve_resume_model_config(
                blob.get("model_config") or blob.get("cfg") or {},
                eff_use_sdpa=bool(eff_use_sdpa),
                eff_hl_mode=eff_hl_mode,
                eff_pub_value_mode=eff_pub_value_mode,
                eff_pub_hl_c_max=eff_pub_hl_c_max,
                use_factored_macro_critic=bool(args.use_factored_macro_critic),
                use_synergy_attn=bool(args.use_synergy_attn),
                synergy_scope=args.synergy_scope,
                use_proto_pool=bool(args.use_proto_pool),
                use_asc_film=bool(args.use_asc_film),
                use_combat_res_head=bool(args.use_combat_res_head),
                use_factored_combat_critic=bool(args.use_factored_combat_critic),
                hl_macro_min=args.hl_macro_min,
                hl_macro_max=args.hl_macro_max,
                pub_hl_macro_min=args.pub_hl_macro_min,
                pub_hl_macro_max=args.pub_hl_macro_max,
                pub_hl_macro_bins=args.pub_hl_macro_bins,
                no_pw_mv=bool(args.no_pw_mv),
                fh_mode=args.fh_mode,
                fh_horizon=args.fh_horizon,
                arch_version=cli_arch_version,
                state_dict=blob.get("model_state_dict"),
                raw_pub_value_mode=raw_pub_value_mode,
                strict_arch=(cli_arch_version is not None),
                d_cand=args.d_cand,
                d_ff_cand=args.d_ff_cand,
                n_heads_cand=args.n_heads_cand,
                pw_mv_mode=args.pw_mv_mode,
                use_domain_aux=bool(args.use_domain_aux),
            )
        except ValueError as exc:
            ap.error(str(exc))
        resume_errs = validate_train_args(args, resolved_cfg=cfg)
        if resume_errs:
            ap.error("; ".join(resume_errs))
        net = build_unified_model(cfg).to(device)
        load_unified_state_dict_compat(net, blob["model_state_dict"])
    else:
        eff_arch_fresh = str(cli_arch_version or "v1").strip().lower()
        cfg_d_fresh = _build_fresh_model_config_dict(
            args,
            eff_arch_fresh=eff_arch_fresh,
            eff_use_sdpa=bool(eff_use_sdpa),
            eff_pub_value_mode=eff_pub_value_mode,
            eff_hl_mode=eff_hl_mode,
            eff_pub_hl_c_max=eff_pub_hl_c_max,
            eff_synergy_scope=eff_synergy_scope,
        )
        cfg = config_from_dict(cfg_d_fresh)
        net = build_unified_model(cfg).to(device)
        blob = {}

    args.arch_version = str(getattr(cfg, "arch_version", "v1"))
    args.pub_value_mode = str(getattr(cfg, "pub_value_mode", args.pub_value_mode))
    provenance = _collect_provenance(args, pyd_md5, recipe_info=recipe_info)
    provenance["knobs"]["cpu_affinity"] = str(args.cpu_affinity)

    eff_pub_macro_target = str(getattr(args, "pub_macro_target", "shaped") or "shaped").strip().lower()
    is_true_pub_macro = eff_pub_macro_target == "true_terminal"
    eff_vpub_rel_dv_eps = float(getattr(args, "vpub_rel_dv_eps", 0.0) or 0.0)
    eff_pub_distill_coef = 0.0 if is_true_pub_macro else 0.25
    eff_pair_supervise_pub = not is_true_pub_macro
    eff_pub_macro_head_lr_mult = float(getattr(args, "pub_macro_head_lr_mult", 1.0) or 1.0)
    eff_head_lr_prefixes = (
        ("pub_value_mlp_macro.", "pub_value_hl_macro.")
        if (is_true_pub_macro and abs(eff_pub_macro_head_lr_mult - 1.0) > 1e-6)
        else ()
    )

    use_sep_fh_opt = (str(cfg.fh_mode).lower() == "horizon12") and (net.fh_pred is not None)
    opt = HybridMuonAdam(
        net,
        adam_lr=float(args.lr),
        muon_lr=float(args.muon_lr),
        min_dim=64,
        adam_eps=1e-5,
        weight_decay=float(args.adam_wd),
        muon_wd=float(args.muon_wd),
        device=device,
        exclude_adam_prefixes=(("fh_pred.",) if use_sep_fh_opt else ()),
        head_lr_scale_prefixes=eff_head_lr_prefixes,
        head_lr_scale=eff_pub_macro_head_lr_mult,
    )
    if args.resume and isinstance(blob.get("optimizer"), dict):
        try:
            opt.load_state_dict(blob["optimizer"])
        except Exception as exc:
            if bool(getattr(cfg, "use_domain_aux", False)):
                print(f"[RESUME] Optimizer state reset for domain_aux warm-start ({exc})", flush=True)
    fh_opt = (
        _make_adam(list(net.fh_pred.parameters()), device=device, lr=float(args.fh_lr), eps=1e-5, weight_decay=0.0)
        if use_sep_fh_opt
        else None
    )
    if fh_opt is not None and args.resume and isinstance(blob.get("fh_optimizer"), dict):
        try:
            fh_opt.load_state_dict(blob["fh_optimizer"])
            for g in fh_opt.param_groups:
                g["lr"] = float(args.fh_lr)
        except Exception:
            pass

    kickstart_net: UnifiedModel | None = None
    ks_path = str(args.kickstart_teacher or "").strip()
    if ks_path:
        if not os.path.exists(ks_path):
            raise FileNotFoundError(f"--kickstart-teacher not found: {ks_path}")
        kickstart_net, _ = load_unified_checkpoint(ks_path, device=device, prefer_ema=True)
        ks_cfg = kickstart_net.cfg
        kickstart_net.eval()
        for p in kickstart_net.parameters():
            p.requires_grad_(False)
        print(
            f"[KICKSTART] Loaded teacher {ks_path} "
            f"(arch={getattr(ks_cfg, 'arch_version', 'v1')}, d={ks_cfg.d_model}, L={ks_cfg.n_layers}, H={ks_cfg.n_heads}, "
            f"coef={float(args.kickstart_coef):.3f}, until_frac={float(args.kickstart_until_frac):.2f}, "
            f"act1_mult={float(args.kickstart_act1_mult):.2f})",
            flush=True,
        )

    use_ppo_ewma_ema_reuse = str(getattr(args, "ppo_ewma_mode", "off") or "off").strip().lower() == "ema_reuse"
    ema = EMAModel(net, decay=float(args.ema_decay))
    if args.resume and isinstance(blob.get("ema"), dict):
        ema.load_state_dict(blob["ema"])
        ema.updates = int(blob.get("ema_updates", blob.get("step", 0)))
    ema_net = (
        build_unified_model(cfg).to(device)
        if (float(args.ema_kl_coef) > 0.0 or use_ppo_ewma_ema_reuse or is_true_pub_macro)
        else None
    )
    eval_net = ema_net if ema_net is not None else build_unified_model(cfg).to(device)

    saved_pmt_chk = (
        str((((blob.get("provenance") or {}).get("knobs") or {}).get("pub_macro_target", "shaped") or "shaped"))
        .strip()
        .lower()
        if args.resume and blob
        else "shaped"
    )
    saved_sd_chk = (blob.get("model_state_dict") or {}) if args.resume and blob else {}
    saved_phl_bc = saved_sd_chk.get("pub_value_hl_macro.bin_centers")
    saved_phl_bins = int(saved_phl_bc.numel()) if (saved_phl_bc is not None and hasattr(saved_phl_bc, "numel")) else None
    cur_phl_mod = getattr(net, "pub_value_hl_macro", None)
    cur_phl_bins = int(cur_phl_mod.num_bins) if cur_phl_mod is not None else None
    pub_hl_resized = bool(saved_phl_bins is not None and cur_phl_bins is not None and saved_phl_bins != cur_phl_bins)
    need_pub_macro_reinit = bool(
        is_true_pub_macro and ((not args.resume) or (saved_pmt_chk != eff_pub_macro_target) or pub_hl_resized)
    )
    if need_pub_macro_reinit:
        reinit_pfxs = reinit_true_pub_macro_heads(net, prior_v=0.30)
        if reinit_pfxs:
            opt.reset_params_by_prefix(reinit_pfxs)
            with torch.no_grad():
                for k_n, v_n in net.state_dict().items():
                    if any(k_n.startswith(pfx) for pfx in reinit_pfxs) and k_n in ema.shadow:
                        ema.shadow[k_n].copy_(v_n.detach().to(device=ema.shadow[k_n].device, dtype=ema.shadow[k_n].dtype))
            print(
                f"[ROUTE-A1.5] Re-initialized {reinit_pfxs} to neutral prior 0.30 "
                f"(saved_pmt={saved_pmt_chk}, pub_hl_resized={pub_hl_resized}, "
                f"bins={saved_phl_bins}->{cur_phl_bins})",
                flush=True,
            )
    if ema_net is not None and ema.updates > 0:
        ema.sync_to(ema_net)

    fight_center = FightEndCenter(decay=0.98)
    if args.resume and isinstance(blob.get("fight_center"), dict):
        fight_center.load_state_dict(blob["fight_center"])

    reward_cfg = UnifiedRewardConfig(
        scaffold_keys=int(args.scaffold_keys),
        reward_mode=str(args.reward_mode),
        key_shaping_bonus=float(args.key_shaping_bonus),
    )
    true_reward_cfg = replace(
        reward_cfg,
        floor_bonus=0.0,
        act_clear_bonus=0.0,
        key_shaping_bonus=0.0,
    )
    fork_bucket_weights = parse_fork_bucket_weights(str(getattr(args, "fork_bucket_weights", "") or "")) or None
    reservoir = CombatPracticeReservoir(cap_per_cat=256)
    run_reservoir = RunCheckpointReservoir(
        cap_per_act=128,
        rare_max_replays=int(args.rare_fork_max_replays),
        bucket_weights=fork_bucket_weights,
    )

    games_done = int(blob.get("games_done", 0))
    full_runs_done = int(blob.get("full_runs_done", games_done))
    step_idx = int(blob.get("step", 0))
    total_decisions = int(blob.get("total_decisions", 0))
    session_decisions = 0
    session_steps = 0
    max_session_steps = max(0, int(getattr(args, "max_session_steps", 0) or 0))
    count_full_only = float(args.combat_practice_frac) < 1.0
    target_games = max(1, int(args.games))
    if max_session_steps > 0 or (bool(getattr(args, "schedule_by_wall", False)) and float(args.max_wall_sec) > 0.0):
        init_frac = 0.0
    else:
        init_frac = min(1.0, float(full_runs_done if count_full_only else games_done) / float(target_games))

    asc_schedule = _parse_ascension_schedule(args.ascension_schedule)
    asc_mix = _parse_ascension_mix(args.ascension_mix)
    scaffold_keys_mix = _parse_scaffold_keys_mix(args.scaffold_keys_mix)
    target_eval_asc = int(asc_schedule[-1][1]) if asc_schedule else int(args.ascension)
    eval_ascs = _parse_eval_ascensions(args.eval_ascensions, target_eval_asc)
    init_asc = _scheduled_ascension(int(args.ascension), asc_schedule, init_frac)
    best_pure_floor, best_search_floor, best_reset = resolve_resume_best_floors(
        blob,
        eval_asc=target_eval_asc,
        ascension_mix=args.ascension_mix,
        eval_scaffold_keys=int(getattr(args, "eval_scaffold_keys", 0) or 0),
    )
    prev_sim_ver = (
        (blob.get("sim_version") or (blob.get("provenance") or {}).get("sim_version") or "")
        if args.resume and blob
        else ""
    )
    if prev_sim_ver and str(prev_sim_ver) != str(SIM_VERSION):
        print(
            f"[RESUME] Cross-epoch warm-start: ckpt sim_version={prev_sim_ver!r} -> current SIM_VERSION={SIM_VERSION!r}",
            flush=True,
        )
    if best_reset:
        print(
            f"[RESUME] Reset best_pure_floor & best_search_floor to -1.0 "
            f"(target_eval_asc={target_eval_asc}, ascension_mix='{args.ascension_mix}', sim_version='{SIM_VERSION}')",
            flush=True,
        )

    k_envs = max(1, min(int(args.k_envs), int(args.games)))
    compile_buckets = tuple(sorted({128, 192, k_envs, 512, 1024, int(args.minibatch)}))
    compile_info = _configure_torch_compile(
        net,
        ema_net,
        str(args.compile),
        device,
        allowed_batch_sizes=compile_buckets,
        eval_net=eval_net,
        attach_graphs=(str(args.cuda_graphs) in ("on", "auto")),
        kickstart_net=kickstart_net,
    )
    print(
        f"[COMPILE] mode={args.compile} active={int(compile_info['active'])} "
        f"blocks={int(compile_info['blocks'])} ema_blocks={int(compile_info['ema_blocks'])} "
        f"eval_blocks={int(compile_info['eval_blocks'])} "
        f"ks_blocks={int(compile_info.get('kickstart_blocks', False))} "
        f"ppo_loss={int(compile_info['ppo_loss'])} muon={int(compile_info['muon'])}",
        flush=True,
    )
    provenance["knobs"].update(
        {
            "compile": str(args.compile),
            "compile_active": bool(compile_info["active"]),
            "pipeline": str(args.pipeline),
            "auto_end_turn": bool(args.auto_end_turn),
            "mask_trivial_policy": bool(args.mask_trivial_policy),
            "vtrace_clip": float(args.vtrace_clip),
            "max_approx_kl": float(args.max_approx_kl),
            "ppg_every": int(args.ppg_every),
            "ppg_epochs": int(args.ppg_epochs),
            "ppg_bc_coef": float(args.ppg_bc_coef),
            "grow_schedule": str(args.grow_schedule),
            "macro_vine_frac": float(args.macro_vine_frac),
            "macro_vine_horizon": int(args.macro_vine_horizon),
            "macro_vine_tau": float(args.macro_vine_tau),
            "macro_vine_sigma_floor": float(args.macro_vine_sigma_floor),
            "macro_vine_min_spread": float(args.macro_vine_min_spread),
            "macro_vine_prior_eps": float(args.macro_vine_prior_eps),
            "macro_vine_elite_horizon": bool(args.macro_vine_elite_horizon),
            "macro_vine_to_boss": bool(args.macro_vine_to_boss),
            "macro_vine_v_coef": float(args.macro_vine_v_coef),
            "macro_vine_crn_k": int(args.macro_vine_crn_k),
            "macro_vine_max_branches": int(args.macro_vine_max_branches),
            "macro_vine_mpo_kl": float(args.macro_vine_mpo_kl),
            "macro_vine_shop_eps": float(args.macro_vine_shop_eps),
            "macro_vine_pair_margin": float(args.macro_vine_pair_margin),
            "macro_vine_pair_weight_scale": float(args.macro_vine_pair_weight_scale),
            "macro_vine_pair_bt_coef": float(args.macro_vine_pair_bt_coef),
            "macro_vine_pair_bt_beta": float(args.macro_vine_pair_bt_beta),
            "macro_vine_t0_cv_v_coef": float(args.macro_vine_t0_cv_v_coef),
            "combat_pub_target": str(args.combat_pub_target),
            "combat_res_scale": float(args.combat_res_scale),
            "hl_mode": str(cfg.hl_mode),
            "hl_beta_end": float(eff_hl_beta_end),
            "macro_pi_weight": float(args.macro_pi_weight),
            "reward_mode": str(args.reward_mode),
            "ascension_mix": str(args.ascension_mix),
            "eval_ascensions": str(args.eval_ascensions),
            "ppg_max_tree_age": int(args.ppg_max_tree_age),
            "ppg_unchoke_teacher": bool(args.ppg_unchoke_teacher),
            "tree_leaf_mode": int(args.tree_leaf_mode),
            "tree_auto_end_turn": bool(args.tree_auto_end_turn),
            "tree_enable_dag": bool(args.tree_enable_dag),
            "use_synergy_attn": bool(cfg.use_synergy_attn),
            "synergy_scope": str(getattr(cfg, "synergy_scope", "all")),
            "use_proto_pool": bool(cfg.use_proto_pool),
            "use_asc_film": bool(cfg.use_asc_film),
            "use_combat_res_head": bool(cfg.use_combat_res_head),
            "combat_res_coef": float(args.combat_res_coef),
            "use_factored_combat_critic": bool(cfg.use_factored_combat_critic),
            "factored_cv_alpha": float(args.factored_cv_alpha),
            "unified_vpub_terminal": bool(args.unified_vpub_terminal),
            "hl_macro_min": cfg.hl_macro_min,
            "hl_macro_max": cfg.hl_macro_max,
            "pub_hl_macro_min": cfg.pub_hl_macro_min,
            "pub_hl_macro_max": cfg.pub_hl_macro_max,
            "macro_vine_pair_coef": float(args.macro_vine_pair_coef),
            "asc_bucket_norm": bool(args.asc_bucket_norm),
            "reanalyze_every": int(args.reanalyze_every),
            "reanalyze_sims": int(args.reanalyze_sims),
            "reanalyze_batch": int(args.reanalyze_batch),
            "reanalyze_kl_coef": float(args.reanalyze_kl_coef),
            "cuda_graphs": str(args.cuda_graphs),
            "pool_min_gap": int(args.pool_min_gap),
            "fh_mode": str(cfg.fh_mode),
            "fh_horizon": int(cfg.fh_horizon),
            "d_model": int(cfg.d_model),
            "n_layers": int(cfg.n_layers),
            "n_heads": int(cfg.n_heads),
            "d_ff": int(cfg.d_ff),
            "d_cand": getattr(cfg, "d_cand", None),
            "d_ff_cand": getattr(cfg, "d_ff_cand", None),
            "n_heads_cand": getattr(cfg, "n_heads_cand", None),
            "pw_mv_mode": getattr(cfg, "pw_mv_mode", None),
            "fh_lr": float(args.fh_lr),
            "fh_max_grad_norm": float(args.fh_max_grad_norm),
            "kickstart_teacher": str(args.kickstart_teacher),
            "kickstart_coef": float(args.kickstart_coef),
            "kickstart_until_frac": float(args.kickstart_until_frac),
            "kickstart_act1_mult": float(args.kickstart_act1_mult),
            "batch_stage_schedule": str(args.batch_stage_schedule),
            "batch_stage_inner_mode": str(args.batch_stage_inner_mode),
            "clip_eps": float(args.clip_eps),
            "clip_eps_end": float(args.clip_eps_end),
            "ppo_ewma_mode": str(args.ppo_ewma_mode),
            "ppo_ewma_is_clip": float(args.ppo_ewma_is_clip),
            "outer_disp_window": int(args.outer_disp_window),
            "use_domain_aux": bool(getattr(cfg, "use_domain_aux", False)),
            "uniform_kl_by_kind": str(args.uniform_kl_by_kind),
            "exploration_by_kind": str(args.exploration_by_kind),
            "combat_temperature": float(args.combat_temperature),
            "confident_keep": float(args.confident_keep),
            "confident_tau": float(args.confident_tau),
            "confident_ipw_value": bool(args.confident_ipw_value),
            "kl_lr_target": float(args.kl_lr_target),
            "kl_lr_min_scale": float(args.kl_lr_min_scale),
            "rare_fork_prob": float(args.rare_fork_prob),
            "rare_fork_top_frac": float(args.rare_fork_top_frac),
            "rare_fork_max_replays": int(args.rare_fork_max_replays),
            "shaping_end_scale": float(args.shaping_end_scale),
            "shaping_anneal_until_frac": float(args.shaping_anneal_until_frac),
            "pub_macro_target": str(args.pub_macro_target),
            "vpub_rel_dv_eps": float(args.vpub_rel_dv_eps),
            "pub_hl_macro_bins": int(getattr(cfg, "pub_hl_macro_bins", None) or getattr(cfg, "hl_bins", 51) or 51),
            "pub_td_lambda": float(args.pub_td_lambda),
            "pub_td_mc_steps": int(args.pub_td_mc_steps),
            "pub_td_warmup_steps": int(args.pub_td_warmup_steps),
            "macro_vine_true_pair_margin": float(args.macro_vine_true_pair_margin),
            "macro_vine_true_pair_weight_scale": float(args.macro_vine_true_pair_weight_scale),
            "pub_macro_head_lr_mult": float(args.pub_macro_head_lr_mult),
            "fork_bucket_weights": str(getattr(args, "fork_bucket_weights", "")),
            "eval_scaffold_keys": int(getattr(args, "eval_scaffold_keys", 0)),
            "max_session_steps": int(max_session_steps),
            "gpu_thermal_guard_c": float(args.gpu_thermal_guard_c),
            "gpu_thermal_resume_c": float(args.gpu_thermal_resume_c),
            "gpu_thermal_max_wait_s": float(args.gpu_thermal_max_wait_s),
        }
    )

    ukl_table_parsed = parse_kind_float_table(str(args.uniform_kl_by_kind or ""), max_val=1.0, strict_lt_max=False)
    ukl_table_np = ukl_table_parsed if bool(np.any(ukl_table_parsed > 0.0)) else None
    explore_table_parsed = parse_kind_float_table(str(args.exploration_by_kind or ""), max_val=1.0, strict_lt_max=True)
    explore_table_np = explore_table_parsed if bool(np.any(explore_table_parsed > 0.0)) else None
    explore_table_dev = (
        torch.from_numpy(explore_table_np).to(device=device, dtype=torch.float32)
        if explore_table_np is not None
        else None
    )
    eff_combat_temp = float(args.combat_temperature)
    combat_temp_active = abs(eff_combat_temp - 1.0) > 1e-6
    behavior_explore_active = (explore_table_dev is not None) or combat_temp_active
    combat_temp_dev = (
        torch.tensor(eff_combat_temp, device=device, dtype=torch.float32)
        if combat_temp_active
        else None
    )
    shaping_end_scale = float(args.shaping_end_scale)
    shaping_anneal_until_frac = float(getattr(args, "shaping_anneal_until_frac", 1.0))
    shaping_decay_active = abs(shaping_end_scale - 1.0) > 1e-6
    base_floor_bonus = float(reward_cfg.floor_bonus)
    base_act_clear_bonus = float(reward_cfg.act_clear_bonus)
    base_key_shaping_bonus = float(reward_cfg.key_shaping_bonus)
    shaping_scale_cur = 1.0
    if shaping_decay_active:
        shaping_scale_cur = _apply_shaping_scale(
            reward_cfg,
            base_floor_bonus=base_floor_bonus,
            base_act_clear_bonus=base_act_clear_bonus,
            base_key_shaping_bonus=base_key_shaping_bonus,
            frac=init_frac,
            shaping_end_scale=shaping_end_scale,
            shaping_anneal_until_frac=shaping_anneal_until_frac,
        )

    default_seed = args.seed * 1000 + 1 + games_done * 2
    saved_next_seed = int(blob.get("next_seed", 0))
    next_seed = saved_next_seed if saved_next_seed > 0 else default_seed

    grow_milestones = _parse_grow_schedule(args.grow_schedule)
    prev_dims = (int(net.cfg.d_model), int(net.cfg.n_layers), int(net.cfg.n_heads), int(net.cfg.d_ff))
    for _gf, gd, gl, gh, gff in grow_milestones:
        if gd < prev_dims[0] or gl < prev_dims[1] or gh < prev_dims[2] or gff < prev_dims[3]:
            raise ValueError(f"Non-monotonic grow-schedule milestone {(gd, gl, gh, gff)} after {prev_dims}")
        prev_dims = (gd, gl, gh, gff)
    next_grow_idx = 0
    while next_grow_idx < len(grow_milestones):
        _gf, gd, gl, gh, gff = grow_milestones[next_grow_idx]
        if (
            net.cfg.d_model >= gd
            and net.cfg.n_layers >= gl
            and net.cfg.n_heads >= gh
            and net.cfg.d_ff >= gff
        ):
            next_grow_idx += 1
        else:
            break

    aux_replay = (
        UnifiedAuxReplayBuffer(capacity=int(args.ppg_cap), fh_dims=int(cfg.fh_dims))
        if int(args.ppg_every) > 0
        else None
    )
    batch_stage_schedule = _parse_batch_stage_schedule(args.batch_stage_schedule)
    max_batch_mult = max([1, *(m for _, m in batch_stage_schedule)])
    eff_batch_mult = _scheduled_batch_mult(batch_stage_schedule, init_frac)
    base_target_decisions = max(1, int(args.target_decisions))
    base_grad_accum = max(1, int(args.grad_accum))
    eff_target_decisions, eff_grad_accum, _ = _resolve_batch_stage_params(
        base_target_decisions,
        base_grad_accum,
        eff_batch_mult,
        mode=str(args.batch_stage_inner_mode),
    )
    has_distill = float(args.tree_distill_frac) > 0.0
    has_reanalyze_merge = int(args.reanalyze_every) > 0 and str(args.reanalyze_mode) == "merge_batch"
    has_vine = float(args.macro_vine_frac) > 0.0 and hasattr(sts, "RustMacroVineBatch")
    need_tree_arrays = has_distill or has_vine or has_reanalyze_merge
    eff_tree_coef = (
        (float(args.tree_distill_coef) if float(args.tree_distill_coef) > 0.0 else 0.10)
        if need_tree_arrays
        else 0.0
    )

    total_skip_nf = 0
    run_floors: list[int] = []
    run_act1: list[int] = []
    run_act2: list[int] = []
    run_act3: list[int] = []
    run_act4: list[int] = []
    run_heart_wins: list[int] = []
    run_key_counts: list[int] = []
    run_key_r: list[int] = []
    run_key_e: list[int] = []
    run_key_s: list[int] = []
    run_wins = 0
    practice_games = 0
    practice_wins = 0
    eval_count = 0
    preflight_printed = False
    ema_vmacro_rmse, ema_vmacro_r2 = resolve_initial_ema_vmacro_r2(
        blob,
        resume=bool(args.resume),
        best_reset=bool(best_reset),
        pub_macro_target=eff_pub_macro_target,
    )
    _saved_mc_r2_raw = (
        blob.get("ema_vmacro_mc_r2", None)
        if (args.resume and blob and not best_reset and saved_pmt_chk == eff_pub_macro_target)
        else None
    )
    ema_vmacro_mc_r2 = (
        float(_saved_mc_r2_raw)
        if (_saved_mc_r2_raw is not None and np.isfinite(float(_saved_mc_r2_raw)))
        else float(ema_vmacro_r2)
    )

    def _compute_factored_cv_alpha(cur_r2: float) -> float:
        return compute_factored_cv_alpha(
            float(getattr(args, "factored_cv_alpha", -1.0)),
            float(cur_r2),
            pub_macro_target=eff_pub_macro_target,
        )
    from collections import deque

    frontier_run_snaps_hi: deque[tuple[Any, int, float, str]] = deque(maxlen=128)
    frontier_run_snaps_lo: deque[tuple[Any, int, float, str]] = deque(maxlen=128)
    seen_frontier_turns: dict[tuple[int, int, int], None] = {}
    dec_scored_counts: dict[int, int] = {k: 0 for k in DECISION_NAMES}
    dec_auto_counts: dict[int, int] = {k: 0 for k in DECISION_NAMES}

    t_start = time.time()
    t_last_step = t_start
    max_ep_decisions = 2500
    ckpt_root = Path(args.ckpt_dir)
    metrics_path = ckpt_root / "metrics.jsonl"
    ckpt_saver = _AsyncCheckpointSaver()
    aux_ingestor = _AsyncAuxIngestor(aux_replay) if aux_replay is not None else None
    batch_unpacker = (
        PinnedBatchUnpacker(max(12288, base_target_decisions * max_batch_mult + k_envs * 8), device)
        if device.type == "cuda"
        else None
    )
    outer_disp_tracker = OuterDisplacementTracker(
        _tracked_params_for_outer_disp(net, fh_opt),
        window=int(args.outer_disp_window),
    )

    def _run_learner_step(
        episodes: list[dict[str, Any]],
        *,
        roll_ms: float,
        dist_ms: float,
        vine_ms: float,
        ff_delta: int,
        vine_groups: int,
        target_reached: bool,
        wall_expired: bool,
        is_async_stale: bool,
        res_eval_ms: float = 0.0,
        macro_pair_batch: dict[str, np.ndarray] | None = None,
        true_pair_batch: dict[str, np.ndarray] | None = None,
        combat_res_term_batch: dict[str, np.ndarray] | None = None,
        vine_stats: dict[str, float] | None = None,
    ) -> bool:
        nonlocal net, opt, fh_opt, ema, ema_net, eval_net, kickstart_net, cfg, compile_info
        nonlocal eff_batch_mult, eff_target_decisions, eff_grad_accum
        nonlocal step_idx, session_steps, best_pure_floor, best_search_floor, total_skip_nf
        nonlocal eval_count, preflight_printed, t_last_step, next_grow_idx, ema_vmacro_rmse, ema_vmacro_r2, ema_vmacro_mc_r2, shaping_scale_cur

        if not preflight_printed and args.preflight_surfaces != "off":
            n_runs_pref = max(1, len(run_floors))
            scored_s = " ".join(
                f"{DECISION_NAMES[k]}={dec_scored_counts.get(k, 0) / n_runs_pref:.1f}"
                for k in sorted(DECISION_NAMES)
            )
            auto_s = " ".join(
                f"{DECISION_NAMES[k]}={dec_auto_counts.get(k, 0) / n_runs_pref:.1f}"
                for k in sorted(DECISION_NAMES)
            )
            print(f"[PREFLIGHT] policy-scored per run: {scored_s}")
            print(f"[PREFLIGHT] auto-solved per run:   {auto_s}")
            missing_surf = [DECISION_NAMES[k] for k in (0, 1, 2, 5) if (dec_scored_counts.get(k, 0) + dec_auto_counts.get(k, 0)) == 0]
            if missing_surf:
                msg = f"[PREFLIGHT][SURFACE-MISSING] core surfaces absent: {missing_surf}"
                if args.preflight_surfaces == "abort":
                    raise RuntimeError(msg)
                print(msg)
            preflight_printed = True

        t_ema0 = time.perf_counter()
        if ema_net is not None and ema.updates > 0:
            ema.sync_to(ema_net)
        ema_sync_ms = (time.perf_counter() - t_ema0) * 1000.0

        if max_session_steps > 0:
            frac = min(1.0, max(0.0, float(session_steps) / float(max_session_steps)))
        elif bool(getattr(args, "schedule_by_wall", False)) and float(args.max_wall_sec) > 0.0:
            frac = min(1.0, max(0.0, (time.time() - t_start) / float(args.max_wall_sec)))
        else:
            frac = min(1.0, float(full_runs_done if count_full_only else games_done) / float(target_games))
        lr_mult = _lr_multiplier(frac, args.lr_schedule, args.warmup_frac, args.min_lr_mult)
        ent_mult = _ent_multiplier(frac, args.ent_end_mult)
        eff_batch_mult = _scheduled_batch_mult(batch_stage_schedule, frac)
        eff_target_decisions, eff_grad_accum, batch_lr_scale = _resolve_batch_stage_params(
            base_target_decisions,
            base_grad_accum,
            eff_batch_mult,
            mode=str(args.batch_stage_inner_mode),
        )
        clip_eps_now = _scheduled_clip_eps(float(args.clip_eps), float(args.clip_eps_end), frac)
        for g in opt.param_groups:
            base_lr = float(args.muon_lr) if g.get("role") == "muon" else float(args.lr)
            g["lr"] = base_lr * lr_mult * batch_lr_scale * float(g.get("lr_scale", 1.0))
        ks_until = float(args.kickstart_until_frac)

        def _clear_kickstart_ref() -> None:
            nonlocal kickstart_net
            kickstart_net = None

        kickstart_net, ks_coef_now = _maybe_release_kickstart(
            kickstart_net,
            frac=frac,
            ks_until=ks_until,
            ks_coef=float(args.kickstart_coef),
            step_idx=step_idx,
            device=device,
            clear_owner_ref=_clear_kickstart_ref,
        )
        cur_phl_b = float(net.pub_hl_beta.item()) if hasattr(net, "pub_hl_beta") else 0.0
        pub_hl_beta_now = (
            max(cur_phl_b, float(args.pub_hl_beta_end) * frac)
            if eff_pub_value_mode == "blend"
            else float(args.pub_hl_beta_end)
        )
        cur_hl_b = float(net.hl_beta.item()) if hasattr(net, "hl_beta") else 0.0
        hl_beta_now = (
            (max(cur_hl_b, float(eff_hl_beta_end) * frac) if eff_hl_mode == "calibrated" else float(eff_hl_beta_end))
            if (args.hl_beta_end is not None or eff_hl_mode == "calibrated")
            else None
        )

        reanalyze_ms = 0.0
        reanalyze_stats: dict[str, float] | None = None
        episodes_for_gae = episodes
        if (
            has_reanalyze_merge
            and (step_idx + 1) % int(args.reanalyze_every) == 0
            and ((len(frontier_run_snaps_hi) + len(frontier_run_snaps_lo)) >= 4 or len(reservoir) >= 8)
        ):
            cpt_re = str(args.combat_pub_target).strip().lower()
            if cpt_re != "macro_cont":
                from slay_next.training.reanalyze_worker import collect_frontier_reanalyze_episode

                t_re0 = time.perf_counter()
                if ema.updates > 0:
                    ema.sync_to(eval_net)
                    teacher_for_re = eval_net
                else:
                    teacher_for_re = net
                re_ep, reanalyze_stats = collect_frontier_reanalyze_episode(
                    sts,
                    teacher_for_re,
                    list(frontier_run_snaps_hi) + list(frontier_run_snaps_lo),
                    reservoir,
                    device,
                    n_samples=int(args.reanalyze_batch),
                    sims=int(args.reanalyze_sims),
                    res_delta_scale=(float(args.combat_res_scale) if cpt_re == "tactical_res" else 0.0),
                    max_root_actions=4,
                    leaf_mode=int(args.reanalyze_leaf_mode),
                    auto_end_turn=bool(args.tree_auto_end_turn or args.auto_end_turn),
                    enable_dag=bool(args.reanalyze_enable_dag),
                    use_bf16=use_bf16,
                    seed=int(args.seed) + (step_idx + 1) * 97,
                    rng=rng,
                    vpub_rel_dv_eps=eff_vpub_rel_dv_eps,
                )
                if re_ep is not None:
                    episodes_for_gae = [*episodes, re_ep]
                reanalyze_ms = (time.perf_counter() - t_re0) * 1000.0

        if aux_ingestor is not None:
            aux_ingestor.flush()

        t_gae0 = time.perf_counter()
        pre_unpacked = None
        pre_staged_gpu = None
        if is_async_stale and float(args.vtrace_clip) > 0.0:
            pre_unpacked, pre_staged_gpu = _annotate_vtrace_rhos(
                episodes,
                net,
                device,
                use_bf16,
                float(args.vtrace_clip),
                batch_unpacker=batch_unpacker,
                chunk_size=int(args.minibatch),
                use_compile=bool(compile_info["blocks"]),
            )
            if episodes_for_gae is not episodes:
                episodes_for_gae = episodes
        pub_td_lam_now = _compute_pub_td_lambda(
            session_steps,
            is_true_pub_macro=is_true_pub_macro,
            td_lambda=float(args.pub_td_lambda),
            mc_steps=int(args.pub_td_mc_steps),
            warmup_steps=int(args.pub_td_warmup_steps),
        )
        if is_true_pub_macro and pub_td_lam_now < 1.0 - 1e-6 and ema_net is not None:
            _annotate_episode_pub_macro_values(
                episodes_for_gae,
                ema_net,
                device,
                is_v2=(str(getattr(cfg, "arch_version", "v1")) == "v2"),
                use_bf16=use_bf16,
            )
        factored_cv_alpha_now = _compute_factored_cv_alpha(ema_vmacro_mc_r2 if is_true_pub_macro else ema_vmacro_r2)
        train_batch = compute_dual_chain_gae(
            episodes_for_gae,
            fight_center=fight_center,
            reward_cfg=reward_cfg,
            int32_indices=(device.type == "cuda"),
            vtrace_c_bar=(float(args.vtrace_clip) if float(args.vtrace_clip) > 0.0 else 1.0),
            pinned_unpacker=batch_unpacker,
            pre_unpacked_obs=pre_unpacked,
            combat_pub_target=str(args.combat_pub_target),
            combat_res_scale=float(args.combat_res_scale),
            asc_bucket_norm=bool(args.asc_bucket_norm),
            fh_mode=str(cfg.fh_mode),
            fh_horizon=int(cfg.fh_horizon),
            fh_dims=int(cfg.fh_dims),
            factored_cv_alpha=factored_cv_alpha_now,
            pub_macro_target=eff_pub_macro_target,
            pub_td_lam=pub_td_lam_now,
        )
        gae_ms = (time.perf_counter() - t_gae0) * 1000.0

        if aux_ingestor is not None:
            aux_ingestor.submit(episodes_for_gae, train_batch, cur_step=step_idx)

        t_ppo0 = time.perf_counter()
        stats = update_unified_ppo(
            net,
            opt,
            train_batch,
            device=device,
            minibatch=int(args.minibatch),
            grad_accum=eff_grad_accum,
            epochs=int(args.epochs),
            clip_eps=clip_eps_now,
            ent_coef_combat=float(args.ent_combat) * ent_mult,
            ent_coef_macro=float(args.ent_macro) * ent_mult,
            use_bf16=use_bf16,
            seed=args.seed + step_idx,
            pub_distill_coef=eff_pub_distill_coef,
            pub_hl_beta=pub_hl_beta_now,
            hl_beta=hl_beta_now,
            ema_net=(ema_net if (ema_net is not None and ema.updates > 0) else None),
            ema_kl_coef=float(args.ema_kl_coef),
            tree_distill_coef=eff_tree_coef,
            factored_coef=(0.15 if args.use_factored_macro_critic else 0.0),
            use_compile=bool(compile_info["ppo_loss"]),
            mask_trivial_policy=bool(args.mask_trivial_policy),
            max_approx_kl=float(args.max_approx_kl),
            combat_pub_target=str(args.combat_pub_target),
            pre_staged_gpu_obs=pre_staged_gpu,
            macro_pi_weight=float(args.macro_pi_weight),
            vine_v_coef=float(args.macro_vine_v_coef),
            macro_pair_batch=macro_pair_batch,
            macro_vine_pair_coef=float(args.macro_vine_pair_coef),
            combat_res_coef=float(args.combat_res_coef),
            combat_res_term_batch=combat_res_term_batch,
            fh_opt=fh_opt,
            fh_max_grad_norm=float(args.fh_max_grad_norm),
            fh_mode=str(cfg.fh_mode),
            kickstart_net=kickstart_net,
            kickstart_coef=ks_coef_now,
            kickstart_act1_mult=float(args.kickstart_act1_mult),
            reanalyze_kl_coef=float(args.reanalyze_kl_coef),
            pair_weight_scale=float(args.macro_vine_pair_weight_scale),
            pair_bt_coef=float(args.macro_vine_pair_bt_coef),
            pair_bt_beta=float(args.macro_vine_pair_bt_beta),
            macro_vine_t0_cv_v_coef=float(args.macro_vine_t0_cv_v_coef),
            ppo_ewma_use_ema=use_ppo_ewma_ema_reuse,
            ewma_is_clip=float(args.ppo_ewma_is_clip),
            uniform_kl_table=(
                (ukl_table_np * max(1e-7, float(ent_mult))).astype(np.float32, copy=False)
                if ukl_table_np is not None
                else None
            ),
            explore_table=explore_table_np,
            combat_temperature=eff_combat_temp,
            confident_keep=float(args.confident_keep),
            confident_tau=float(args.confident_tau),
            confident_ipw_value=bool(args.confident_ipw_value),
            kl_lr_target=float(args.kl_lr_target),
            kl_lr_min_scale=float(args.kl_lr_min_scale),
            pair_supervise_pub=eff_pair_supervise_pub,
            true_pair_batch=true_pair_batch,
            true_pair_coef=(1.0 if is_true_pub_macro else 0.0),
            true_pair_weight_scale=float(args.macro_vine_true_pair_weight_scale),
            true_pair_bt_coef=0.1,
            true_pair_bt_beta=8.0,
        )
        ppo_ms = (time.perf_counter() - t_ppo0) * 1000.0
        vm_rmse_step = float(stats.get("v_macro_rmse", 0.0))
        vm_r2_step = float("nan")
        vm_mc_rmse_step = float(stats.get("v_macro_mc_rmse", 0.0))
        vm_mc_r2_step = float("nan")
        if (vm_rmse_step > 0.0 and np.isfinite(vm_rmse_step)) or (vm_mc_rmse_step > 0.0 and np.isfinite(vm_mc_rmse_step)):
            if vm_rmse_step > 0.0 and np.isfinite(vm_rmse_step):
                ema_vmacro_rmse = 0.9 * float(ema_vmacro_rmse) + 0.1 * vm_rmse_step
            n_b = int(len(train_batch["actions"]))
            dec_np = np.asarray(train_batch["decision_type"]).reshape(-1)[:n_b]
            acts_np = np.asarray(train_batch["acts"]).reshape(-1)[:n_b] if "acts" in train_batch else None
            ret_np = np.asarray(
                train_batch["pub_returns"] if "pub_returns" in train_batch else train_batch["returns"],
                dtype=np.float32,
            ).reshape(-1)[:n_b]
            m_mask = (dec_np != 0) & (dec_np != 8)
            if int(m_mask.sum()) >= 8:
                r2_lo = -0.10 if is_true_pub_macro else -1.0
                acts_m = acts_np[m_mask] if acts_np is not None else None
                if vm_rmse_step > 0.0 and np.isfinite(vm_rmse_step):
                    m_var = compute_within_act_var(ret_np[m_mask], acts_m)
                    if np.isfinite(m_var) and m_var > 1e-4:
                        vm_r2_step = float(np.clip(1.0 - (vm_rmse_step * vm_rmse_step) / m_var, r2_lo, 1.0))
                        ema_vmacro_r2 = 0.9 * float(ema_vmacro_r2) + 0.1 * vm_r2_step
                if vm_mc_rmse_step > 0.0 and np.isfinite(vm_mc_rmse_step):
                    mc_ret_np = np.asarray(
                        train_batch.get("pub_mc_returns", ret_np),
                        dtype=np.float32,
                    ).reshape(-1)[:n_b]
                    m_mc_var = compute_within_act_var(mc_ret_np[m_mask], acts_m)
                    if np.isfinite(m_mc_var) and m_mc_var > 1e-4:
                        vm_mc_r2_step = float(np.clip(1.0 - (vm_mc_rmse_step * vm_mc_rmse_step) / m_mc_var, r2_lo, 1.0))
                        ema_vmacro_mc_r2 = 0.9 * float(ema_vmacro_mc_r2) + 0.1 * vm_mc_r2_step

        ppg_ms = 0.0
        ppg_stats: dict[str, float] | None = None
        if (
            aux_replay is not None
            and int(args.ppg_every) > 0
            and (step_idx + 1) % int(args.ppg_every) == 0
        ):
            if aux_ingestor is not None:
                aux_ingestor.flush()
            if len(aux_replay) >= max(128, min(int(args.minibatch), int(args.ppg_batch))):
                t_ppg0 = time.perf_counter()
                r_batch = aux_replay.sample_batch(
                    int(args.ppg_batch),
                    rng,
                    int32_indices=(device.type == "cuda"),
                    cur_step=step_idx,
                    max_tree_age=int(args.ppg_max_tree_age),
                    decode_obs=False,
                )
                ppg_stats = run_ppg_auxiliary_phase(
                    net,
                    opt,
                    r_batch,
                    device=device,
                    minibatch=int(args.minibatch),
                    grad_accum=int(args.grad_accum),
                    aux_epochs=int(args.ppg_epochs),
                    pub_distill_coef=eff_pub_distill_coef,
                    bc_coef=float(args.ppg_bc_coef),
                    tree_distill_coef=eff_tree_coef,
                    factored_coef=(0.15 if args.use_factored_macro_critic else 0.0),
                    unchoke_teacher_bc=bool(args.ppg_unchoke_teacher),
                    use_bf16=use_bf16,
                    seed=args.seed + (step_idx + 1) * 31,
                )
                total_skip_nf += int(ppg_stats.get("skip_nf", 0.0))
                if fh_opt is not None:
                    fh_opt.zero_grad(set_to_none=True)
                ppg_ms = (time.perf_counter() - t_ppg0) * 1000.0

        if (
            not has_reanalyze_merge
            and int(args.reanalyze_every) > 0
            and (step_idx + 1) % int(args.reanalyze_every) == 0
            and len(reservoir) >= 8
        ):
            cpt_re = str(args.combat_pub_target).strip().lower()
            if cpt_re == "macro_cont" or float(args.combat_practice_frac) <= 0.0:
                if step_idx < int(args.reanalyze_every):
                    print(
                        f"[REANALYZE][SKIP] incompatible with combat_pub_target={cpt_re} or combat_practice_frac={args.combat_practice_frac}",
                        flush=True,
                    )
            else:
                t_re0 = time.perf_counter()
                if ema.updates > 0:
                    ema.sync_to(eval_net)
                    teacher_for_re = eval_net
                else:
                    teacher_for_re = net
                reanalyze_stats = run_frontier_reanalyze_step(
                    sts,
                    net,
                    teacher_for_re,
                    opt,
                    reservoir,
                    device,
                    n_samples=int(args.reanalyze_batch),
                    sims=int(args.reanalyze_sims),
                    kl_coef=float(args.reanalyze_kl_coef),
                    res_delta_scale=(float(args.combat_res_scale) if cpt_re == "tactical_res" else 0.0),
                    auto_end_turn=bool(args.tree_auto_end_turn or args.auto_end_turn),
                    enable_dag=bool(args.reanalyze_enable_dag or args.tree_enable_dag),
                    leaf_mode=int(args.reanalyze_leaf_mode),
                    use_bf16=use_bf16,
                    seed=int(args.seed) + (step_idx + 1) * 97,
                    rng=rng,
                    vpub_rel_dv_eps=eff_vpub_rel_dv_eps,
                )
                total_skip_nf += int(reanalyze_stats.get("reanalyze_skip_nf", 0.0))
                if fh_opt is not None:
                    fh_opt.zero_grad(set_to_none=True)
                reanalyze_ms = (time.perf_counter() - t_re0) * 1000.0

        t_emau0 = time.perf_counter()
        ema.update(net)
        ema_ms = ema_sync_ms + (time.perf_counter() - t_emau0) * 1000.0
        outer_disp_ratio = outer_disp_tracker.record_step(_tracked_params_for_outer_disp(net, fh_opt))
        vram_alloc_gb, vram_res_gb, vram_trimmed = _maybe_trim_cuda_cache(device)

        step_idx += 1
        session_steps += 1
        if is_true_pub_macro and int(args.pub_td_mc_steps) > 0 and session_steps == int(args.pub_td_mc_steps):
            _snap_pfxs = ("pub_value_mlp_macro.", "pub_value_hl_macro.")
            with torch.no_grad():
                for k_s, v_s in net.state_dict().items():
                    if k_s.startswith(_snap_pfxs) and k_s in ema.shadow:
                        ema.shadow[k_s].copy_(
                            v_s.detach().to(device=ema.shadow[k_s].device, dtype=ema.shadow[k_s].dtype)
                        )
            print(
                f"[ROUTE-A1.5][step={step_idx}] Snapped MC-trained pub_value_*_macro heads into EMA shadow "
                f"at session_steps={session_steps}",
                flush=True,
            )
        if ema_net is not None and ema.updates > 0 and is_true_pub_macro:
            ema.sync_to(ema_net)
        shaping_scale_used = float(shaping_scale_cur)
        if shaping_decay_active:
            if max_session_steps > 0:
                next_frac = min(1.0, max(0.0, float(session_steps) / float(max_session_steps)))
            elif bool(getattr(args, "schedule_by_wall", False)) and float(args.max_wall_sec) > 0.0:
                next_frac = min(1.0, max(0.0, (time.time() - t_start) / float(args.max_wall_sec)))
            else:
                next_frac = min(1.0, float(full_runs_done if count_full_only else games_done) / float(target_games))
            shaping_scale_cur = _apply_shaping_scale(
                reward_cfg,
                base_floor_bonus=base_floor_bonus,
                base_act_clear_bonus=base_act_clear_bonus,
                base_key_shaping_bonus=base_key_shaping_bonus,
                frac=next_frac,
                shaping_end_scale=shaping_end_scale,
                shaping_anneal_until_frac=shaping_anneal_until_frac,
            )
        step_dt = max(1e-6, time.time() - t_last_step)
        t_last_step = time.time()
        dec_per_sec = float(len(train_batch["actions"])) / step_dt
        total_skip_nf += int(stats.get("skip_nf", 0.0))
        avg_fl = float(np.mean(run_floors[-50:])) if run_floors else 0.0
        a1_r = float(np.mean(run_act1[-50:])) if run_act1 else 0.0
        a2_r = float(np.mean(run_act2[-50:])) if run_act2 else 0.0
        a3_r = float(np.mean(run_act3[-50:])) if run_act3 else 0.0
        a4_r = float(np.mean(run_act4[-50:])) if run_act4 else 0.0
        hrt_cnt = int(sum(run_heart_wins))
        hrt_r = float(np.mean(run_heart_wins[-50:])) if run_heart_wins else 0.0
        key_avg = float(np.mean(run_key_counts[-50:])) if run_key_counts else 0.0
        ruby_r = float(np.mean(run_key_r[-50:])) if run_key_r else 0.0
        emerald_r = float(np.mean(run_key_e[-50:])) if run_key_e else 0.0
        sapphire_r = float(np.mean(run_key_s[-50:])) if run_key_s else 0.0
        all3_r = (
            float(
                np.mean(
                    [
                        int(bool(kr) and bool(ke) and bool(ks))
                        for kr, ke, ks in zip(run_key_r[-50:], run_key_e[-50:], run_key_s[-50:])
                    ]
                )
            )
            if run_key_r
            else 0.0
        )
        perf_dict = {
            "roll_ms": round(roll_ms, 1),
            "dist_ms": round(dist_ms, 1),
            "vine_ms": round(vine_ms, 1),
            "res_eval_ms": round(res_eval_ms, 1),
            "gae_ms": round(gae_ms, 1),
            "ppo_ms": round(ppo_ms, 1),
            "ppg_ms": round(ppg_ms, 1),
            "reanalyze_ms": round(reanalyze_ms, 1),
            "ema_ms": round(ema_ms, 1),
            "ff_turns": int(ff_delta),
            "vine_groups": int(vine_groups),
        }
        ppg_msg = (
            f" ppg_v={ppg_stats['ppg_v_loss']:.4f} ppg_kl={ppg_stats['ppg_bc_kl']:.4f}"
            if ppg_stats is not None
            else ""
        )
        re_msg = (
            f" re_n={int(reanalyze_stats['reanalyze_n'])} re_kl={reanalyze_stats['reanalyze_kl']:.4f}"
            if reanalyze_stats is not None
            else ""
        )
        ks_msg = f" ks_kl={stats.get('kickstart_kl', 0.0):.4f}" if ks_coef_now > 0.0 else ""
        pkl_msg = f" pkl={stats.get('prox_kl', 0.0):.4f}" if use_ppo_ewma_ema_reuse else ""
        ukl_val = float(stats.get("uniform_kl", 0.0))
        drop_val = float(stats.get("conf_drop_frac", 0.0))
        klb_val = float(stats.get("kl_brake_min", 1.0))
        exp_msg = ""
        if ukl_val > 0.0 or ukl_table_np is not None:
            exp_msg += f" ukl={ukl_val:.4f}"
        if drop_val > 0.0 or float(args.confident_keep) < 1.0:
            exp_msg += f" drop={drop_val:.2f}"
        if klb_val < 0.999 or float(args.kl_lr_target) > 0.0:
            exp_msg += f" klb={klb_val:.2f}"
        print(
            f"[UNIFIED][step={step_idx}] full={full_runs_done}/{args.games} eps={games_done} "
            f"batch={len(train_batch['actions'])} ({dec_per_sec:.0f} dec/s) bm={eff_batch_mult} lr_m={lr_mult:.2f} "
            f"pi={stats['policy_loss']:.4f} (c={stats['pi_combat']:.4f} m={stats['pi_macro']:.4f}) "
            f"v={stats['value_loss']:.4f} vpub_rmse={stats['v_pub_rmse']:.4f} "
            f"(vc={stats['v_combat_rmse']:.3f} vm={stats['v_macro_rmse']:.3f} "
            f"vres={stats.get('v_res_loss', 0.0):.4f} lpair={stats.get('vine_pair_loss', 0.0):.4f}) "
            f"fh={stats['fh_loss']:.4f} ent={stats['entropy']:.3f} (c={stats['ent_combat']:.3f} m={stats['ent_macro']:.3f}) "
            f"mfrac={stats['macro_frac']:.2f} kl={stats['kl']:.4f} ema_kl={stats['ema_kl']:.4f}{pkl_msg}{ks_msg}{exp_msg} "
            f"ddr={stats.get('ddr', 0.0):.0f} cf={stats.get('clip_frac', 0.0):.3f} odr={outer_disp_ratio:.3f} "
            f"gn={stats['grad_norm']:.2f} dr={stats.get('disp_ratio', 0.0):.3f} skip_nf={int(stats['skip_nf'])} "
            f"run_fl={avg_fl:.2f} a1={a1_r:.2f} a2={a2_r:.2f} a3={a3_r:.2f} "
            f"keys={ruby_r:.2f}/{emerald_r:.2f}/{sapphire_r:.2f}/{all3_r:.2f} "
            f"hrt={hrt_cnt}({hrt_r:.2f}) "
            f"prac={practice_wins}/{max(1, practice_games)}{ppg_msg}{re_msg}"
        )
        gpu_tag = ""
        gpu_tel = None
        if gpu_watchdog is not None:
            gpu_tel = gpu_watchdog.maybe_sample()
            gpu_tag = gpu_watchdog.format_perf_tag()
        print(
            f"[PERF][step={step_idx}] roll={perf_dict['roll_ms']:.0f}ms "
            f"dist={perf_dict['dist_ms']:.0f}ms vine={perf_dict['vine_ms']:.0f}ms "
            f"res={perf_dict['res_eval_ms']:.0f}ms "
            f"gae={perf_dict['gae_ms']:.0f}ms ppo={perf_dict['ppo_ms']:.0f}ms "
            f"ppg={perf_dict['ppg_ms']:.0f}ms re={perf_dict['reanalyze_ms']:.0f}ms ema={perf_dict['ema_ms']:.0f}ms "
            f"ff={ff_delta} vg={vine_groups} vram={vram_alloc_gb:.2f}/{vram_res_gb:.2f}G{'*' if vram_trimmed else ''}{gpu_tag}",
            flush=True,
        )
        if gpu_tel is not None and gpu_tel.get("throttled"):
            print(
                f"[POWER-WARN][step={step_idx}] GPU power clamped to {gpu_tel['power_w']:.1f}W "
                f"(util={gpu_tel.get('util_pct', 0.0):.0f}%, temp={gpu_tel['temp_c']:.0f}C, "
                f"keep_awake={keep_awake.mode}); check AC adapter / AWCC Performance mode / cooling.",
                flush=True,
            )
        if gpu_tel is not None and keep_awake.ensure_alive():
            print(f"[KEEP-AWAKE][step={step_idx}] restarted {keep_awake.mode} sidecar", flush=True)
        thermal_wait_s = 0.0
        cooled_c: float | None = None
        if gpu_watchdog is not None and gpu_tel is not None:
            thermal_wait_s, cooled_c = gpu_watchdog.maybe_cooldown(
                gpu_tel,
                sync_fn=lambda: torch.cuda.synchronize(device),
            )
            if thermal_wait_s > 0.0:
                c_txt = f"{cooled_c:.0f}C" if cooled_c is not None else "n/a"
                print(
                    f"[THERMAL-GUARD][step={step_idx}] GPU hit {gpu_tel['temp_c']:.0f}C "
                    f">= {gpu_watchdog.thermal_guard_c:.0f}C; paused {thermal_wait_s:.1f}s -> {c_txt}",
                    flush=True,
                )
        _append_metrics_jsonl(
            metrics_path,
            {
                "event": "train",
                "step": int(step_idx),
                "full_runs": int(full_runs_done),
                "total_episodes": int(games_done),
                "decisions": int(total_decisions),
                "batch_size": int(len(train_batch["actions"])),
                "dec_per_sec": round(dec_per_sec, 1),
                "lr_mult": round(lr_mult, 4),
                "ent_mult": round(ent_mult, 4),
                "policy_loss": round(float(stats["policy_loss"]), 5),
                "pi_combat": round(float(stats["pi_combat"]), 5),
                "pi_macro": round(float(stats["pi_macro"]), 5),
                "value_loss": round(float(stats["value_loss"]), 5),
                "v_pub_rmse": round(float(stats["v_pub_rmse"]), 5),
                "v_combat_rmse": round(float(stats["v_combat_rmse"]), 5),
                "v_macro_rmse": round(float(stats["v_macro_rmse"]), 5),
                "ema_vmacro_rmse": round(float(ema_vmacro_rmse), 5),
                "v_macro_r2": (round(float(vm_r2_step), 5) if np.isfinite(vm_r2_step) else None),
                "ema_vmacro_r2": round(float(ema_vmacro_r2), 5),
                "v_macro_mc_rmse": round(float(vm_mc_rmse_step), 5),
                "v_macro_mc_r2": (round(float(vm_mc_r2_step), 5) if np.isfinite(vm_mc_r2_step) else None),
                "ema_vmacro_mc_r2": round(float(ema_vmacro_mc_r2), 5),
                "pub_td_lam": round(float(pub_td_lam_now), 4),
                "factored_cv_alpha": round(float(factored_cv_alpha_now), 4),
                "shaping_scale": round(float(shaping_scale_used), 4),
                "v_res_loss": round(float(stats.get("v_res_loss", 0.0)), 5),
                "vine_pair_loss": round(float(stats.get("vine_pair_loss", 0.0)), 5),
                "true_vine_pair_loss": round(float(stats.get("true_vine_pair_loss", 0.0)), 5),
                "true_vine_pairs_kept": float((vine_stats or {}).get("true_vine_pairs_kept", stats.get("true_vine_pairs_kept", 0.0))),
                "true_vine_dq_p50": round(float((vine_stats or {}).get("true_vine_dq_p50", 0.0)), 5),
                "vine_t0_cv_loss": round(float(stats.get("vine_t0_cv_loss", 0.0)), 5),
                "vine_pairs_kept": float((vine_stats or {}).get("vine_pairs_kept", 0.0)),
                "vine_crn_k_agree": round(float((vine_stats or {}).get("vine_crn_k_agree", 0.0)), 5),
                "vine_mpo_kl": round(float((vine_stats or {}).get("vine_mpo_kl", 0.0)), 5),
                "hl_loss": round(float(stats["hl_loss"]), 5),
                "fh_loss": round(float(stats["fh_loss"]), 5),
                "reanalyze_n": float(reanalyze_stats["reanalyze_n"]) if reanalyze_stats is not None else 0.0,
                "reanalyze_kl": round(float(reanalyze_stats["reanalyze_kl"]), 5) if reanalyze_stats is not None else 0.0,
                "reanalyze_ms": round(reanalyze_ms, 1),
                "entropy": round(float(stats["entropy"]), 5),
                "ent_combat": round(float(stats["ent_combat"]), 5),
                "ent_macro": round(float(stats["ent_macro"]), 5),
                "macro_frac": round(float(stats["macro_frac"]), 4),
                "kl": round(float(stats["kl"]), 5),
                "kl_last": round(float(stats.get("kl_last", stats["kl"])), 5),
                "ddr": round(float(stats.get("ddr", 0.0)), 1),
                "clip_frac": round(float(stats.get("clip_frac", 0.0)), 5),
                "prox_kl": round(float(stats.get("prox_kl", 0.0)), 5),
                "uniform_kl": round(float(stats.get("uniform_kl", 0.0)), 5),
                "conf_drop_frac": round(float(stats.get("conf_drop_frac", 0.0)), 4),
                "kl_brake_min": round(float(stats.get("kl_brake_min", 1.0)), 4),
                "clip_eps": round(float(clip_eps_now), 5),
                "outer_disp_ratio": round(float(outer_disp_ratio), 5),
                "nontrivial_decisions": round(float(stats.get("nontrivial_decisions", 0.0)), 1),
                "ema_kl": round(float(stats["ema_kl"]), 5),
                "kickstart_kl": round(float(stats.get("kickstart_kl", 0.0)), 5),
                "kickstart_coef": round(float(ks_coef_now), 5),
                "batch_mult": int(eff_batch_mult),
                "vram_alloc_gb": round(vram_alloc_gb, 3),
                "vram_res_gb": round(vram_res_gb, 3),
                "vram_trimmed": int(vram_trimmed),
                **(
                    {
                        "gpu_power_w": round(float(gpu_watchdog.last["power_w"]), 1),
                        "gpu_temp_c": round(float(gpu_watchdog.last["temp_c"]), 1),
                        **(
                            {"thermal_wait_s": round(float(thermal_wait_s), 2)}
                            if thermal_wait_s > 0.0
                            else {}
                        ),
                    }
                    if (gpu_watchdog is not None and gpu_watchdog.last is not None)
                    else {}
                ),
                "disp_ratio": round(float(stats.get("disp_ratio", 0.0)), 5),
                "grad_norm": round(float(stats["grad_norm"]), 4),
                "skip_nf": int(stats["skip_nf"]),
                "run_avg_floor": round(avg_fl, 3),
                "act1_rate": round(a1_r, 4),
                "act2_rate": round(a2_r, 4),
                "act3_rate": round(a3_r, 4),
                "act4_rate": round(a4_r, 4),
                "heart_wins": hrt_cnt,
                "heart_win_rate": round(hrt_r, 4),
                "avg_keys": round(key_avg, 3),
                "ruby_rate": round(ruby_r, 4),
                "emerald_rate": round(emerald_r, 4),
                "sapphire_rate": round(sapphire_r, 4),
                "all_three_rate": round(all3_r, 4),
                "practice_wins": int(practice_wins),
                "practice_games": int(practice_games),
                "perf_ms": perf_dict,
            },
        )
        save_kw = dict(
            full_runs_done=full_runs_done,
            next_seed=next_seed,
            best_pure_floor=best_pure_floor,
            best_search_floor=best_search_floor,
            total_decisions=total_decisions,
            ema_updates=ema.updates,
            ema_vmacro_rmse=ema_vmacro_rmse,
            ema_vmacro_r2=ema_vmacro_r2,
            ema_vmacro_mc_r2=ema_vmacro_mc_r2,
            fh_opt=fh_opt,
        )
        did_pool = int(args.pool_every) > 0 and step_idx % int(args.pool_every) == 0
        if did_pool:
            if aux_ingestor is not None:
                aux_ingestor.flush()
            ckpt_saver.save(
                ckpt_root / "pool" / f"step_{step_idx}.pt",
                net,
                ema,
                opt,
                fight_center,
                step_idx,
                games_done,
                provenance=provenance,
                **save_kw,
            )
            _rotate_pool_ckpts(ckpt_root / "pool", int(args.max_pool_ckpts), int(args.pool_min_gap))

        did_eval = False
        if args.eval_every > 0 and step_idx % int(args.eval_every) == 0 and args.eval_seeds > 0:
            did_eval = True
            t_ev0 = time.perf_counter()
            ema.sync_to(eval_net)
            em = _evaluate_across_ascensions(
                sts,
                eval_net,
                device,
                eval_ascs,
                int(args.eval_seeds),
                use_bf16,
                scaffold_keys=int(getattr(args, "eval_scaffold_keys", 0) or 0),
            )
            pure_fl = em.get("eval_avg_floor", 0.0)
            eval_count += 1
            tree_fl_periodic: float | None = None
            if int(args.eval_is_tree_every) > 0 and int(args.eval_is_tree_seeds) > 0 and (eval_count % int(args.eval_is_tree_every) == 0):
                if len(eval_ascs) == 1:
                    tree_fl_periodic = _eval_is_tree_avg(
                        sts,
                        eval_net,
                        device,
                        int(args.eval_is_tree_seeds),
                        eval_ascs[0],
                        sims=32,
                        leaf_mode=int(args.tree_leaf_mode),
                        auto_end_turn=bool(args.tree_auto_end_turn),
                        enable_dag=bool(args.tree_enable_dag),
                        vpub_rel_dv_eps=eff_vpub_rel_dv_eps,
                        scaffold_keys=int(getattr(args, "eval_scaffold_keys", 0) or 0),
                    )
                else:
                    t_vals = []
                    for a_lvl in eval_ascs:
                        tv = _eval_is_tree_avg(
                            sts,
                            eval_net,
                            device,
                            int(args.eval_is_tree_seeds),
                            a_lvl,
                            sims=32,
                            leaf_mode=int(args.tree_leaf_mode),
                            auto_end_turn=bool(args.tree_auto_end_turn),
                            enable_dag=bool(args.tree_enable_dag),
                            vpub_rel_dv_eps=eff_vpub_rel_dv_eps,
                            scaffold_keys=int(getattr(args, "eval_scaffold_keys", 0) or 0),
                        )
                        em[f"eval_is_tree_A{a_lvl}_avg_floor"] = tv
                        t_vals.append(tv)
                    tree_fl_periodic = float(np.mean(t_vals))
                em["eval_is_tree_avg_floor"] = tree_fl_periodic
                if tree_fl_periodic > best_search_floor:
                    best_search_floor = float(tree_fl_periodic)
                    save_kw["best_search_floor"] = best_search_floor
                    if aux_ingestor is not None:
                        aux_ingestor.flush()
                    ckpt_saver.save(
                        ckpt_root / "best_search_unified.pt",
                        net,
                        ema,
                        opt,
                        fight_center,
                        step_idx,
                        games_done,
                        provenance=provenance,
                        **save_kw,
                    )
            eval_ms = (time.perf_counter() - t_ev0) * 1000.0
            tree_msg = f" is_tree={tree_fl_periodic:.2f}" if tree_fl_periodic is not None else ""
            print(
                f"[EVAL][step={step_idx}] pure_avg_floor={pure_fl:.2f} "
                f"act1={em.get('eval_act1', 0.0):.2f} act2={em.get('eval_act2', 0.0):.2f} "
                f"act3={em.get('eval_act3', 0.0):.2f} hrt={em.get('eval_heart_win', 0.0):.2f} "
                f"a4={em.get('eval_act4', 0.0):.2f} "
                f"keys={em.get('eval_ruby_rate', 0.0):.2f}/{em.get('eval_emerald_rate', 0.0):.2f}/{em.get('eval_sapphire_rate', 0.0):.2f}"
                f"{tree_msg} ({eval_ms:.0f}ms)"
            )
            _append_metrics_jsonl(
                metrics_path,
                {
                    "event": "eval",
                    "step": int(step_idx),
                    "full_runs": int(full_runs_done),
                    "eval_ms": round(eval_ms, 1),
                    **{k: round(float(v), 4) for k, v in em.items()},
                },
            )
            if pure_fl > best_pure_floor:
                best_pure_floor = pure_fl
                save_kw["best_pure_floor"] = best_pure_floor
                if aux_ingestor is not None:
                    aux_ingestor.flush()
                ckpt_saver.save(
                    ckpt_root / "best_pure_unified.pt",
                    net,
                    ema,
                    opt,
                    fight_center,
                    step_idx,
                    games_done,
                    provenance=provenance,
                    **save_kw,
                )
            _maybe_trim_cuda_cache(device)
            t_last_step = time.time()

        if step_idx % max(1, int(args.save_every)) == 0 or did_eval or did_pool or target_reached or wall_expired:
            if aux_ingestor is not None:
                aux_ingestor.flush()
            ckpt_saver.save(
                ckpt_root / "latest_unified.pt",
                net,
                ema,
                opt,
                fight_center,
                step_idx,
                games_done,
                provenance=provenance,
                **save_kw,
            )
        if session_steps in save_at_steps_set:
            iso_path = ckpt_root / f"step_{session_steps}_iso.pt"
            if aux_ingestor is not None:
                aux_ingestor.flush()
            ckpt_saver.save(
                iso_path,
                net,
                ema,
                opt,
                fight_center,
                step_idx,
                games_done,
                provenance=provenance,
                **save_kw,
            )
            print(f"[ISO-STEP] Queued async snapshot {iso_path} (session_steps={session_steps}, global_step={step_idx}, games={games_done})", flush=True)

        # Phase 3: Optional zero-drift progressive model growth at scheduled fraction
        did_grow = False
        if next_grow_idx < len(grow_milestones) and not (target_reached or wall_expired):
            g_frac, d_new, l_new, h_new, ff_new = grow_milestones[next_grow_idx]
            if frac >= g_frac:
                from tools.grow_model import _verify_drift, grow_model

                if aux_ingestor is not None:
                    aux_ingestor.flush()
                ckpt_saver.flush()
                old_ema_updates = ema.updates
                net.disable_compiled_subgraphs()
                if ema_net is not None:
                    ema_net.disable_compiled_subgraphs()
                if eval_net is not None and eval_net is not ema_net:
                    eval_net.disable_compiled_subgraphs()
                old_cpu = build_unified_model(cfg)
                old_cpu.load_state_dict({k: v.detach().cpu() for k, v in net.state_dict().items()}, strict=True)
                grown_cpu = grow_model(old_cpu, d_new=d_new, n_layers_new=l_new, n_heads_new=h_new, d_ff_new=ff_new)
                dl, dv = _verify_drift(old_cpu, grown_cpu)
                if dl >= 1e-3 or dv >= 1e-3:
                    raise RuntimeError(f"Progressive growth drift exceeded 1e-3: dl={dl:.3e}, dv={dv:.3e}")

                ema_old_cpu = build_unified_model(cfg)
                ema_old_cpu.load_state_dict(ema.cpu_state_dict(), strict=True)
                ema_grown_cpu = grow_model(ema_old_cpu, d_new=d_new, n_layers_new=l_new, n_heads_new=h_new, d_ff_new=ff_new)

                cfg = grown_cpu.cfg
                net = grown_cpu.to(device)
                opt = HybridMuonAdam(
                    net,
                    adam_lr=float(args.lr) * lr_mult * batch_lr_scale,
                    muon_lr=float(args.muon_lr) * lr_mult * batch_lr_scale,
                    min_dim=64,
                    adam_eps=1e-5,
                    weight_decay=float(args.adam_wd),
                    muon_wd=float(args.muon_wd),
                    device=device,
                    exclude_adam_prefixes=(("fh_pred.",) if use_sep_fh_opt else ()),
                    head_lr_scale_prefixes=eff_head_lr_prefixes,
                    head_lr_scale=eff_pub_macro_head_lr_mult,
                )
                fh_opt = (
                    _make_adam(list(net.fh_pred.parameters()), device=device, lr=float(args.fh_lr), eps=1e-5, weight_decay=0.0)
                    if (use_sep_fh_opt and net.fh_pred is not None)
                    else None
                )
                ema = EMAModel(net, decay=float(args.ema_decay))
                ema.load_state_dict(ema_grown_cpu.state_dict())
                ema.updates = old_ema_updates
                ema_net = build_unified_model(cfg).to(device) if (float(args.ema_kl_coef) > 0.0 or use_ppo_ewma_ema_reuse or is_true_pub_macro) else None
                eval_net = ema_net if ema_net is not None else build_unified_model(cfg).to(device)
                if ema_net is not None and ema.updates > 0:
                    ema.sync_to(ema_net)
                outer_disp_tracker.reset(_tracked_params_for_outer_disp(net, fh_opt))
                compile_info = _configure_torch_compile(
                    net,
                    ema_net,
                    str(args.compile),
                    device,
                    allowed_batch_sizes=compile_buckets,
                    eval_net=eval_net,
                    attach_graphs=(str(args.cuda_graphs) in ("on", "auto")),
                    kickstart_net=kickstart_net,
                )
                next_grow_idx += 1
                did_grow = True
                print(
                    f"[GROW][step={step_idx}] -> d={cfg.d_model} L={cfg.n_layers} H={cfg.n_heads} ff={cfg.d_ff} "
                    f"max|dlogits|={dl:.3e} max|dval|={dv:.3e}",
                    flush=True,
                )
                t_last_step = time.time()
        if thermal_wait_s > 0.0:
            t_last_step = time.time()
        return did_grow

    collector: AsyncRolloutCollector | None = None
    try:
        if str(args.pipeline) == "async1":
            def _make_collector(
                cur_res: CombatPracticeReservoir | None = None,
                cur_run_res: RunCheckpointReservoir | None = None,
            ) -> AsyncRolloutCollector:
                a_net = build_unified_model(cfg).to(device)
                a_net.load_state_dict(net.state_dict(), strict=True)
                # Keep worker `actor_net` eager so TorchDynamo never traces concurrently across
                # Actor & Learner threads (Learner retains full Triton compile fusion).
                init_ready_ev = None
                if device.type == "cuda":
                    init_ready_ev = torch.cuda.Event()
                    init_ready_ev.record(torch.cuda.current_stream(device))
                c = AsyncRolloutCollector(
                    sts_mod=sts,
                    actor_net=a_net,
                    device=device,
                    use_bf16=use_bf16,
                    k_envs=k_envs,
                    target_decisions=eff_target_decisions,
                    target_games=target_games,
                    count_full_only=count_full_only,
                    start_games_done=games_done,
                    start_full_runs_done=full_runs_done,
                    start_total_decisions=total_decisions,
                    start_next_seed=next_seed,
                    seed=int(args.seed),
                    scaffold_keys=int(args.scaffold_keys),
                    ascension=int(args.ascension),
                    asc_schedule=asc_schedule,
                    scheduled_asc_fn=_scheduled_ascension,
                    combat_practice_frac=float(args.combat_practice_frac),
                    fork_frac=float(args.fork_frac),
                    tree_distill_frac=float(args.tree_distill_frac),
                    tree_distill_sims=int(args.tree_distill_sims),
                    macro_vine_frac=float(args.macro_vine_frac),
                    macro_vine_horizon=int(args.macro_vine_horizon),
                    macro_vine_tau=float(args.macro_vine_tau),
                    macro_vine_sigma_floor=float(args.macro_vine_sigma_floor),
                    macro_vine_min_spread=float(args.macro_vine_min_spread),
                    macro_vine_prior_eps=float(args.macro_vine_prior_eps),
                    macro_vine_elite_horizon=bool(args.macro_vine_elite_horizon),
                    macro_vine_to_boss=bool(args.macro_vine_to_boss),
                    tree_leaf_mode=int(args.tree_leaf_mode),
                    tree_auto_end_turn=bool(args.tree_auto_end_turn),
                    tree_enable_dag=bool(args.tree_enable_dag),
                    use_cuda_graphs=(str(args.cuda_graphs) in ("on", "auto")),
                    asc_mix=asc_mix,
                    scaffold_keys_mix=scaffold_keys_mix,
                    macro_vine_crn_k=int(args.macro_vine_crn_k),
                    macro_vine_max_branches=int(args.macro_vine_max_branches),
                    macro_vine_mpo_kl=float(args.macro_vine_mpo_kl),
                    macro_vine_shop_eps=float(args.macro_vine_shop_eps),
                    auto_end_turn=bool(args.auto_end_turn),
                    reward_cfg=reward_cfg,
                    max_wall_sec=float(args.max_wall_sec),
                    t_start=t_start,
                    slot_buffer_cls=_SlotBuffer,
                    decision_names=DECISION_NAMES,
                    start_weight_version=step_idx,
                    start_session_decisions=session_decisions,
                    init_ready_ev=init_ready_ev,
                    reservoir=(cur_res if cur_res is not None else reservoir),
                    run_reservoir=(cur_run_res if cur_run_res is not None else run_reservoir),
                    fight_center=fight_center,
                )
                c.start()
                return c

            collector = _make_collector(reservoir, run_reservoir)
            while True:
                pkt = collector.get_packet()
                if pkt is None:
                    break
                games_done = pkt.games_done
                full_runs_done = pkt.full_runs_done
                total_decisions = pkt.total_decisions
                session_decisions = pkt.session_decisions
                next_seed = pkt.next_seed
                run_wins += pkt.run_wins
                practice_games += pkt.practice_games
                practice_wins += pkt.practice_wins
                run_floors.extend(pkt.new_run_floors)
                run_act1.extend(pkt.new_run_act1)
                run_act2.extend(pkt.new_run_act2)
                run_act3.extend(pkt.new_run_act3)
                run_act4.extend(pkt.new_run_act4)
                run_heart_wins.extend(pkt.new_run_heart_wins)
                run_key_counts.extend(pkt.new_run_key_counts)
                run_key_r.extend(pkt.new_run_key_r)
                run_key_e.extend(pkt.new_run_key_e)
                run_key_s.extend(pkt.new_run_key_s)
                for dk, dv in pkt.dec_scored_counts.items():
                    dec_scored_counts[dk] = dec_scored_counts.get(dk, 0) + dv
                for dk, dv in pkt.dec_auto_counts.items():
                    dec_auto_counts[dk] = dec_auto_counts.get(dk, 0) + dv

                is_stale = pkt.weight_version < step_idx
                did_grow = _run_learner_step(
                    pkt.episodes,
                    roll_ms=pkt.roll_ms,
                    dist_ms=pkt.dist_ms,
                    vine_ms=pkt.vine_ms,
                    ff_delta=pkt.auto_end_turns_delta,
                    vine_groups=pkt.vine_groups_done,
                    target_reached=pkt.target_reached,
                    wall_expired=pkt.wall_expired,
                    is_async_stale=is_stale,
                )
                if pkt.target_reached or pkt.wall_expired:
                    break
                if did_grow:
                    collector.close()
                    reservoir = collector.reservoir
                    run_reservoir = collector.run_reservoir
                    collector = _make_collector(reservoir, run_reservoir)
                else:
                    collector.sync_weights_and_release(net, target_decisions=eff_target_decisions)
        else:
            base_s = next_seed
            vec = sts.RustVecUnifiedEnv(
                k_envs=k_envs,
                base_seed=base_s,
                scaffold_keys=int(args.scaffold_keys),
                ascension_level=int(init_asc),
            )
            if asc_mix or scaffold_keys_mix:
                for s_idx in range(k_envs):
                    vec.reset_slot_full(
                        s_idx,
                        base_s + s_idx + 1,
                        _sample_scaffold_keys(int(args.scaffold_keys), scaffold_keys_mix, rng),
                        _sample_ascension(int(args.ascension), asc_schedule, asc_mix, init_frac, rng),
                    )
            if bool(args.auto_end_turn) and hasattr(vec, "set_auto_end_turn"):
                vec.set_auto_end_turn(True)
            is_factored_cv = (str(args.combat_pub_target).strip().lower() == "factored_cv") or bool(
                getattr(cfg, "use_factored_combat_critic", False)
            )
            if is_factored_cv and hasattr(vec, "set_canonical_res_ref"):
                vec.set_canonical_res_ref(True)
            next_seed += k_envs
            slot_bufs = [
                _SlotBuffer(mode=1, prev_act=1, prev_floor=0, prev_hp=80, prev_max_hp=80)
                for _ in range(k_envs)
            ]
            completed_episodes: list[dict[str, Any]] = []
            buffered_decisions = 0
            pending_tree_batch = sts.RustIsTreeBatch()
            pending_tree_targets: list[tuple[list[np.ndarray], list[float], int]] = []
            pending_vine_batch = (
                sts.RustMacroVineBatch(
                    floor_bonus=float(reward_cfg.floor_bonus),
                    act_clear_bonus=float(reward_cfg.act_clear_bonus),
                    win_reward=float(reward_cfg.win_reward),
                    reward_mode=str(reward_cfg.reward_mode),
                    act3_clear_bonus=float(reward_cfg.act3_clear_bonus),
                    act4_elite_bonus=float(reward_cfg.act4_elite_bonus),
                    heart_win_bonus=float(reward_cfg.heart_win_bonus),
                    key_shaping_bonus=float(reward_cfg.key_shaping_bonus),
                    per_floor_crn=bool(args.macro_vine_per_floor_crn),
                )
                if has_vine
                else None
            )
            pending_vine_targets: list[tuple[list[np.ndarray], list[float], list[float], list[float], int, np.ndarray, int]] = []
            rollout_staging = PinnedWireStaging(k_envs, device, include_priv=True) if device.type == "cuda" else None
            need_res_eval = (
                (bool(args.use_combat_res_head) and (not is_factored_cv) and hasattr(vec, "drain_combat_res_pairs"))
                or (
                    is_factored_cv
                    and hasattr(vec, "set_canonical_res_ref")
                    and hasattr(vec, "drain_combat_res_pairs")
                )
            )
            res_eval_staging = (
                PinnedWireStaging(512, device, include_priv=(not is_factored_cv))
                if (need_res_eval and device.type == "cuda")
                else None
            )
            sync_buf_pool: list[tuple[np.ndarray, np.ndarray]] = []
            pending_res_evals: list[
                tuple[list[float], list[float], int, int, bytes, list[float], bytes, list[float], bytes, list[float]]
            ] = []
            sync_graph_runner = (
                (getattr(net, "_infer_graph_runner", None) or StaticGraphInference(net, device))
                if (str(args.cuda_graphs) in ("on", "auto") and device.type == "cuda")
                else None
            )
            rollout_ms_acc = 0.0
            prev_ff_total = 0

            def _reset_sync_slot(s_idx_r: int, buf_r: _SlotBuffer) -> None:
                eff_prac_p = float(args.combat_practice_frac) if len(reservoir) >= 8 else 0.0
                eff_fork_p = float(args.fork_frac) if run_reservoir.has_forkable(step_idx) else 0.0
                u = float(rng.random())
                if u < eff_prac_p:
                    cat, idx, snap = reservoir.sample(rng)
                    vec.reset_slot_practice(s_idx_r, snap, next_seed)
                    buf_r.reset_for(0, cat, idx)
                elif u < eff_prac_p + eff_fork_p:
                    try:
                        f_bkt, f_idx, rsnap = run_reservoir.sample_with_meta(
                            rng,
                            cur_step=step_idx,
                            rare_fork_prob=float(args.rare_fork_prob),
                        )
                    except RuntimeError:
                        f_bkt = f_idx = rsnap = None
                    if rsnap is None:
                        prog = (
                            min(1.0, float(session_steps) / float(max_session_steps))
                            if max_session_steps > 0
                            else float(full_runs_done if count_full_only else games_done) / float(target_games)
                        )
                        asc_now = (
                            _sample_ascension(int(args.ascension), asc_schedule, asc_mix, prog, rng)
                            if asc_mix
                            else _scheduled_ascension(int(args.ascension), asc_schedule, prog)
                        )
                        keys_now = _sample_scaffold_keys(int(args.scaffold_keys), scaffold_keys_mix, rng)
                        vec.reset_slot_full(s_idx_r, next_seed, int(keys_now), int(asc_now))
                        buf_r.reset_for(1)
                    else:
                        f_act = int(getattr(rsnap, "act", f_bkt if isinstance(f_bkt, int) else 2))
                        f_tgt_fl = int(getattr(rsnap, "target_floor", 0))
                        vec.reset_slot_fork(s_idx_r, rsnap, next_seed)
                        buf_r.reset_for(
                            1,
                            is_fork=True,
                            fork_start_act=f_act,
                            fork_idx=f_idx,
                            fork_bucket=f_bkt,
                            fork_target_floor=f_tgt_fl,
                        )
                else:
                    prog = (
                        min(1.0, float(session_steps) / float(max_session_steps))
                        if max_session_steps > 0
                        else float(full_runs_done if count_full_only else games_done) / float(target_games)
                    )
                    asc_now = (
                        _sample_ascension(int(args.ascension), asc_schedule, asc_mix, prog, rng)
                        if asc_mix
                        else _scheduled_ascension(int(args.ascension), asc_schedule, prog)
                    )
                    keys_now = _sample_scaffold_keys(int(args.scaffold_keys), scaffold_keys_mix, rng)
                    vec.reset_slot_full(s_idx_r, next_seed, int(keys_now), int(asc_now))
                    buf_r.reset_for(1)

            while (full_runs_done if count_full_only else games_done) < int(args.games) and (
                max_session_steps <= 0 or session_steps < max_session_steps
            ):
                t_tick0 = time.perf_counter()
                # 1) Vectorized Rust parallel encoding + pinned DMA H2D (zero-alloc direct write when supported)
                if rollout_staging is not None and hasattr(vec, "encode_batch_into_ptr"):
                    batch_t, cand_mask_host, wire_2d, priv_mat, metas = rollout_staging.encode_vec_to_device(
                        vec, k_envs, None
                    )
                    dec_types, modes, cur_acts, cur_floors, cur_hps, cur_max_hps = metas
                    tf_host = rollout_staging._host_np["tok_feats"]
                    ti_host = rollout_staging._host_np["tok_ints"]
                    pool_host = rollout_staging._host_np["pool_ids"]
                elif rollout_staging is not None:
                    wire_buf, priv_flat, dec_types, modes, cur_acts, cur_floors, cur_hps, cur_max_hps = vec.encode_batch(None)
                    priv_mat = np.asarray(priv_flat, dtype=np.float32).reshape(k_envs, PRIV_DIM)
                    wire_2d = np.frombuffer(memoryview(wire_buf), dtype=np.uint8).reshape(k_envs, UNIFIED_WIRE_BYTES)
                    batch_t, cand_mask_host = rollout_staging.stage_to_device(wire_buf, k_envs, priv_mat=priv_mat)
                    tf_host = rollout_staging._host_np["tok_feats"]
                    ti_host = rollout_staging._host_np["tok_ints"]
                    pool_host = rollout_staging._host_np["pool_ids"]
                else:
                    wire_buf, priv_flat, dec_types, modes, cur_acts, cur_floors, cur_hps, cur_max_hps = vec.encode_batch(None)
                    priv_mat = np.asarray(priv_flat, dtype=np.float32).reshape(k_envs, PRIV_DIM)
                    wire_2d = np.frombuffer(memoryview(wire_buf), dtype=np.uint8).reshape(k_envs, UNIFIED_WIRE_BYTES)
                    batch_arr = decode_wire_contiguous(wire_buf, k_envs, privs=priv_mat, copy=True)
                    batch_t = {k: torch.from_numpy(v).to(device) for k, v in batch_arr.items()}
                    cand_mask_host = batch_arr["cand_mask"]
                    tf_host = batch_arr["tok_feats"]
                    ti_host = batch_arr["tok_ints"]
                    pool_host = batch_arr["pool_ids"]
                cur_battle_ids = vec.slot_battle_ids() if hasattr(vec, "slot_battle_ids") else None
                will_use_sync_graph = bool(
                    sync_graph_runner is not None
                    and not getattr(sync_graph_runner, "_disabled", False)
                    and k_envs <= int(sync_graph_runner.buckets[-1])
                )
                if (not will_use_sync_graph) and getattr(net, "arch_version", "v1") == "v2":
                    if rollout_staging is not None:
                        _attach_v2_counts_from_host(batch_t, rollout_staging._host_np, k_envs)
                    else:
                        _attach_v2_counts_from_host(batch_t, batch_arr, k_envs)

                # 2) Single batched GPU forward pass + sampling + async D2H queue
                net.eval()
                with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if will_use_sync_graph and sync_graph_runner is not None:
                        out = sync_graph_runner(batch_t, use_priv=True, use_bf16=use_bf16)
                    else:
                        out = net(batch_t, hl_detach=True, use_priv=True, compute_aux=False)
                    logits_f = out["logits"].float()
                    lp_all = torch.nn.functional.log_softmax(logits_f, dim=-1)
                    probs_all = lp_all.exp()
                    val_t = out["value"].float()
                    collect_state_max_prob = float(args.confident_keep) < 1.0
                    need_max_prob_col = has_distill or collect_state_max_prob
                    if behavior_explore_active:
                        u_choice_roll = (
                            compute_choice_uniform_probs(
                                batch_t["cand_mask"],
                                batch_t["cand_refs"],
                                batch_t["cand_feats"],
                                batch_t["decision_type"],
                            )
                            if explore_table_dev is not None
                            else None
                        )
                        beh_lp_all = behavior_log_probs_all(
                            logits_f,
                            batch_t["cand_mask"] >= 0.5,
                            u_choice_roll,
                            batch_t["decision_type"],
                            explore_table_dev,
                            combat_temp_dev,
                        )
                        beh_probs_all = beh_lp_all.exp()
                        act_t = torch.multinomial(beh_probs_all, num_samples=1).squeeze(-1)
                        logp_t = beh_lp_all.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                    else:
                        act_t = torch.multinomial(probs_all, num_samples=1).squeeze(-1)
                        logp_t = lp_all.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                    if need_max_prob_col:
                        max_prob_t = probs_all.max(dim=-1).values
                        meta_t = torch.stack([act_t.float(), logp_t, val_t, max_prob_t], dim=-1)
                    else:
                        meta_t = torch.stack([act_t.float(), logp_t, val_t], dim=-1)

                # Overlap read-only CPU scanning with queued GPU forward + sampling before blocking on D2H
                (
                    cand_counts,
                    _cc_list,
                    dec_arr,
                    mode_arr,
                    kr_list,
                    ke_list,
                    ks_list,
                    tick_frontier_cands,
                ) = _scan_rollout_tick_cpu_readonly(
                    k_envs=k_envs,
                    vec=vec,
                    slot_bufs=slot_bufs,
                    cand_mask_host=cand_mask_host,
                    tf_host=tf_host,
                    ti_host=ti_host,
                    dec_types=dec_types,
                    modes=modes,
                    cur_acts=cur_acts,
                    cur_floors=cur_floors,
                    has_reanalyze_merge=has_reanalyze_merge,
                    seen_frontier_turns=seen_frontier_turns,
                    dec_auto_counts=dec_auto_counts,
                    dec_scored_counts=dec_scored_counts,
                )

                meta_np = meta_t.cpu().numpy()
                acts_np = meta_np[:, 0].astype(np.int64)
                distill_slots: list[int] = []
                if has_distill:
                    d_mask = (
                        (dec_arr == 0)
                        & (cand_counts > 1)
                        & ((mode_arr == 0) | (meta_np[:, 3] < 0.70))
                        & (rng.random(k_envs) < float(args.tree_distill_frac))
                    )
                    distill_slots = np.flatnonzero(d_mask).tolist()

                vine_slots: list[int] = []
                if (
                    has_vine
                    and pending_vine_batch is not None
                    and len(pending_vine_targets) < 40
                    and pending_vine_batch.num_branches() < int(args.macro_vine_max_branches)
                ):
                    vine_slots = select_macro_vine_slots(
                        mode_arr,
                        dec_arr,
                        cand_counts,
                        rng,
                        float(args.macro_vine_frac),
                        40 - len(pending_vine_targets),
                        slot_mults=compute_vine_slot_mults(slot_bufs, cur_floors),
                    )

                logits_d = v_pub_d = logits_v = None
                if distill_slots or vine_slots:
                    n_d = len(distill_slots)
                    comb_idx_t = torch.tensor(distill_slots + vine_slots, device=device, dtype=torch.long)
                    packed_dv = (
                        torch.cat([logits_f, out["v_pub"].float().unsqueeze(-1)], dim=-1)
                        .index_select(0, comb_idx_t)
                        .cpu()
                        .numpy()
                    )
                    if n_d > 0:
                        logits_d = np.ascontiguousarray(packed_dv[:n_d, :76], dtype=np.float32)
                        v_pub_d = np.ascontiguousarray(packed_dv[:n_d, 76], dtype=np.float32)
                    if vine_slots:
                        logits_v = packed_dv[n_d:, :76]

                distill_set: set[int] = set()
                if distill_slots and logits_d is not None and v_pub_d is not None:
                    seeds_d = [
                        int(args.seed * 1000003 + total_decisions + step_idx * 1024 + len(pending_tree_targets) + j)
                        for j in range(len(distill_slots))
                    ]
                    if int(args.tree_leaf_mode) == 0:
                        m1_pos = [j for j, s_i in enumerate(distill_slots) if int(modes[s_i]) == 1]
                        if m1_pos:
                            m1_slots = [distill_slots[j] for j in m1_pos]
                            wb_m0, *_ = vec.encode_active_batch(m1_slots, 0)
                            arr_m0 = decode_wire_contiguous(wb_m0, len(m1_slots), privs=None, copy=True, int32_indices=False)
                            t_m0 = {k: torch.from_numpy(v).to(device) for k, v in arr_m0.items() if k != "priv_feats"}
                            if getattr(net, "arch_version", "v1") == "v2":
                                _attach_v2_counts_from_host(t_m0, arr_m0, len(m1_slots))
                            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                vp0 = net(
                                    t_m0,
                                    hl_detach=True,
                                    use_priv=False,
                                    compute_aux=False,
                                    compute_logits=False,
                                )["value"].float().cpu().numpy()
                            for j, val0 in zip(m1_pos, vp0):
                                v_pub_d[j] = float(val0)
                    spawn_is_tree_from_vec(
                        pending_tree_batch,
                        vec,
                        distill_slots,
                        int(args.tree_distill_sims),
                        seeds_d,
                        logits_d.tobytes(),
                        v_pub_d.tobytes(),
                        leaf_mode=int(args.tree_leaf_mode),
                        auto_end_turn=bool(args.tree_auto_end_turn),
                        enable_dag=bool(args.tree_enable_dag),
                        pub_res_at_terminal=(bool(getattr(net, "use_combat_res_head", False)) and (not is_factored_cv)),
                        unified_vpub_terminal=(bool(getattr(args, "unified_vpub_terminal", False)) or is_factored_cv),
                        vpub_rel_dv_eps=eff_vpub_rel_dv_eps,
                    )
                    distill_set = set(distill_slots)

                vine_map: dict[int, tuple[np.ndarray, int]] = {}
                if vine_slots and logits_v is not None and pending_vine_batch is not None:
                    v_seeds = [
                        int(args.seed * 2000003 + total_decisions + step_idx * 4096 + len(pending_vine_targets) + j + 17)
                        for j in range(len(vine_slots))
                    ]
                    cands_per_group = spawn_macro_vine_groups(
                        pending_vine_batch,
                        vec,
                        vine_slots,
                        v_seeds,
                        int(args.macro_vine_horizon),
                        bool(args.macro_vine_elite_horizon),
                        bool(args.macro_vine_to_boss),
                        crn_k=int(args.macro_vine_crn_k),
                        max_total_branches=int(args.macro_vine_max_branches),
                    )
                    for pos_v, (s_i, cands_g) in enumerate(zip(vine_slots, cands_per_group)):
                        if len(cands_g) >= 2:
                            vine_map[s_i] = (logits_v[pos_v].copy(), int(dec_arr[s_i]))

                # 3) Record pre-step frames & telemetry, then step all K environments in parallel
                acts_list = acts_np.tolist()
                logp_list = meta_np[:, 1].tolist()
                vals_list = meta_np[:, 2].tolist()
                state_max_list = meta_np[:, 3].tolist() if collect_state_max_prob else None
                for s_idx in range(k_envs):
                    buf = slot_bufs[s_idx]
                    dt = int(dec_types[s_idx])

                    buf.append_frame(wire_2d[s_idx], priv_mat[s_idx])
                    buf.actions.append(int(acts_list[s_idx]))
                    buf.log_probs.append(float(logp_list[s_idx]))
                    if state_max_list is not None:
                        buf.state_max_probs.append(float(state_max_list[s_idx]))
                    buf.values.append(float(vals_list[s_idx]))
                    buf.combat_res_targets.append(0.0)
                    buf.has_combat_res.append(0.0)
                    if int(modes[s_idx]) == 1 and dt in (0, 8) and buf.combat_span_start < 0:
                        buf.combat_span_start = len(buf.combat_res_targets) - 1
                    if need_tree_arrays:
                        buf.tree_pis.append(_ZERO_TREE_PI)
                        buf.has_tree_pi.append(0.0)
                        buf.vine_v_targets.append(0.0)
                        buf.has_vine_v.append(0.0)
                        if s_idx in distill_set:
                            pending_tree_targets.append((buf.tree_pis, buf.has_tree_pi, len(buf.tree_pis) - 1))
                        if s_idx in vine_map:
                            v_log, v_dt = vine_map[s_idx]
                            pending_vine_targets.append(
                                (buf.tree_pis, buf.has_tree_pi, buf.vine_v_targets, buf.has_vine_v, len(buf.tree_pis) - 1, v_log, v_dt)
                            )
                    if (
                        float(args.rare_fork_prob) > 0.0
                        and (not buf.is_fork)
                        and int(modes[s_idx]) == 1
                        and int(cur_acts[s_idx]) > int(buf.prev_act)
                        and int(cur_acts[s_idx]) in (2, 3)
                    ):
                        item_ids_s = frozenset(
                            int(v)
                            for v in pool_host[s_idx, 3:5, :].reshape(-1).tolist()
                            if (
                                (UNIFIED_CARD_BASE <= int(v) < UNIFIED_MONSTER_BASE)
                                or (UNIFIED_RELIC_BASE <= int(v) < UNIFIED_EVENT_BASE)
                            )
                            and int(v) not in _RARE_EXCLUDE_VIDS
                        )
                        buf.pending_rare_snaps.append(
                            (vec.capture_run_snapshot(s_idx), int(cur_acts[s_idx]), item_ids_s)
                        )
                    buf.prev_act = int(cur_acts[s_idx])
                    buf.prev_floor = int(cur_floors[s_idx])
                    buf.prev_hp = int(cur_hps[s_idx])
                    buf.prev_max_hp = int(cur_max_hps[s_idx])
                    if int(modes[s_idx]) == 1 and dt not in (0, 8):
                        kr = bool(kr_list[s_idx])
                        ke = bool(ke_list[s_idx])
                        ks = bool(ks_list[s_idx])
                        if not getattr(buf, "keys_initialized", False):
                            buf.key_r, buf.key_e, buf.key_s = kr, ke, ks
                            buf.keys_initialized = True
                        else:
                            gained = int(kr and not buf.key_r) + int(ke and not buf.key_e) + int(ks and not buf.key_s)
                            if (
                                gained > 0
                                and buf.rewards
                                and str(getattr(reward_cfg, "reward_mode", "legacy")) == "act4_decoupled"
                                and float(getattr(reward_cfg, "key_shaping_bonus", 0.0)) > 0.0
                            ):
                                buf.rewards[-1] += float(gained) * float(reward_cfg.key_shaping_bonus)
                            buf.key_r, buf.key_e, buf.key_s = kr, ke, ks
                    buf.acts.append(buf.prev_act)
                    buf.floors.append(float(buf.prev_floor))
                    buf.hps.append(float(buf.prev_hp))
                    buf.max_hps.append(float(buf.prev_max_hp))
                    buf.battle_ids.append(int(cur_battle_ids[s_idx]) if cur_battle_ids is not None else int(buf.battle_seq))
                if tick_frontier_cands:
                    tick_frontier_cands.sort(key=lambda item: (-item[0], item[1]))
                    for prio, s_idx, turn_key, act_i, killer_tag in tick_frontier_cands[:4]:
                        seen_frontier_turns[turn_key] = None
                        if len(seen_frontier_turns) > 4096:
                            seen_frontier_turns.pop(next(iter(seen_frontier_turns)))
                        snap_item = (vec.capture_run_snapshot(s_idx), act_i, float(prio), killer_tag)
                        if prio >= 3.0:
                            frontier_run_snaps_hi.append(snap_item)
                        else:
                            frontier_run_snaps_lo.append(snap_item)

                (
                    _is_battle_steps,
                    battle_overs,
                    battle_wons,
                    run_overs,
                    run_wons,
                    new_acts,
                    new_floors,
                    hps_after,
                    max_hps_after,
                    last_battle_wons,
                    captured_snaps,
                ) = vec.step_batch(acts_list)

                for _, snap in captured_snaps:
                    reservoir.add(snap)
                if float(args.fork_frac) > 0.0:
                    for rsnap in vec.drain_run_snapshots():
                        run_reservoir.add(rsnap, cur_step=step_idx)

                # 4) Assign rewards & collect completed trajectories
                won_spans_step: dict[int, tuple[list[float], list[float], int, int]] = {}
                for s_idx in range(k_envs):
                    buf = slot_bufs[s_idx]
                    mode_val = int(modes[s_idx])
                    is_over = bool(run_overs[s_idx])
                    is_win = bool(run_wons[s_idx])
                    hp_after = int(hps_after[s_idx])
                    max_hp_after = max(1, int(max_hps_after[s_idx]))
                    new_act = int(new_acts[s_idx])
                    new_floor = int(new_floors[s_idx])

                    if mode_val == 0:
                        rew = 0.0
                        if is_over and is_win:
                            rew = 1.0 + reward_cfg.practice_hp_weight * (float(hp_after) / float(max_hp_after))
                        buf.rewards.append(float(rew))
                        if is_over or buf.n_steps >= max_ep_decisions:
                            reservoir.record_outcome(buf.practice_cat, buf.practice_idx, is_win)
                            practice_games += 1
                            if is_win:
                                practice_wins += 1
                            ep_len = buf.n_steps
                            ep_w, ep_p, ep_pair = buf.take_episode_arrays(ep_len, sync_buf_pool)
                            ep_d = {
                                "wires": ep_w,
                                "privs": ep_p,
                                "actions": list(buf.actions),
                                "log_probs": list(buf.log_probs),
                                "values": list(buf.values),
                                "rewards": list(buf.rewards),
                                "acts": list(buf.acts),
                                "floors": list(buf.floors),
                                "hps": list(buf.hps),
                                "max_hps": list(buf.max_hps),
                                "battle_ids": list(buf.battle_ids),
                                "mode": 0,
                                "is_win": bool(is_win),
                                "final_hp": float(hp_after),
                                "final_max_hp": float(max_hp_after),
                                "final_floor": float(buf.prev_floor),
                            }
                            if ep_pair is not None:
                                ep_d["_buf_pair"] = ep_pair
                            if buf.tree_pis:
                                ep_d["tree_pis"] = buf.tree_pis
                                ep_d["has_tree_pi"] = buf.has_tree_pi
                            if buf.state_max_probs:
                                ep_d["state_max_probs"] = list(buf.state_max_probs)
                            if buf.base_old_probs:
                                ep_d["base_old_probs"] = list(buf.base_old_probs)
                            completed_episodes.append(ep_d)
                            buffered_decisions += ep_len
                            total_decisions += ep_len
                            session_decisions += ep_len
                            games_done += 1
                            next_seed += 1
                            _reset_sync_slot(s_idx, buf)
                        continue

                    if bool(battle_overs[s_idx]):
                        buf.last_battle_won = bool(battle_wons[s_idx])
                        buf.battle_seq += 1
                        if need_res_eval and bool(battle_wons[s_idx]) and buf.combat_span_start >= 0:
                            s0_r = buf.combat_span_start
                            s1_r = len(buf.has_combat_res)
                            if not is_factored_cv:
                                for k_r in range(s0_r, s1_r):
                                    buf.has_combat_res[k_r] = 1.0
                            won_spans_step[s_idx] = (buf.combat_res_targets, buf.has_combat_res, s0_r, s1_r)
                        buf.combat_span_start = -1
                    else:
                        buf.last_battle_won = bool(last_battle_wons[s_idx])

                    rew = compute_full_run_step_reward(
                        reward_cfg,
                        prev_act=buf.prev_act,
                        prev_floor=buf.prev_floor,
                        new_act=new_act,
                        new_floor=new_floor,
                        is_win=is_win,
                        battle_over=bool(battle_overs[s_idx]),
                        battle_won=bool(battle_wons[s_idx]),
                    )
                    buf.rewards.append(float(rew))
                    if is_true_pub_macro:
                        t_rew = compute_full_run_step_reward(
                            true_reward_cfg,
                            prev_act=buf.prev_act,
                            prev_floor=buf.prev_floor,
                            new_act=new_act,
                            new_floor=new_floor,
                            is_win=is_win,
                            battle_over=bool(battle_overs[s_idx]),
                            battle_won=bool(battle_wons[s_idx]),
                        )
                        buf.true_rewards.append(float(t_rew))

                    if is_over or buf.n_steps >= max_ep_decisions:
                        ep_len = buf.n_steps
                        ep_w, ep_p, ep_pair = buf.take_episode_arrays(ep_len, sync_buf_pool)
                        ep_d = {
                            "wires": ep_w,
                            "privs": ep_p,
                            "actions": list(buf.actions),
                            "log_probs": list(buf.log_probs),
                            "values": list(buf.values),
                            "rewards": list(buf.rewards),
                            "acts": list(buf.acts),
                            "floors": list(buf.floors),
                            "hps": list(buf.hps),
                            "max_hps": list(buf.max_hps),
                            "battle_ids": list(buf.battle_ids),
                            "mode": 1,
                            "is_win": bool(is_win),
                            "last_battle_won": bool(buf.last_battle_won),
                            "final_hp": float(hp_after),
                            "final_max_hp": float(max_hp_after),
                            "final_floor": float(new_floor),
                        }
                        if is_true_pub_macro:
                            ep_d["true_rewards"] = list(buf.true_rewards)
                        if ep_pair is not None:
                            ep_d["_buf_pair"] = ep_pair
                        if buf.tree_pis:
                            ep_d["tree_pis"] = buf.tree_pis
                            ep_d["has_tree_pi"] = buf.has_tree_pi
                            ep_d["vine_v_targets"] = buf.vine_v_targets
                            ep_d["has_vine_v"] = buf.has_vine_v
                        if buf.has_combat_res:
                            ep_d["combat_res_targets"] = buf.combat_res_targets
                            ep_d["has_combat_res"] = buf.has_combat_res
                        if buf.state_max_probs:
                            ep_d["state_max_probs"] = list(buf.state_max_probs)
                        if buf.base_old_probs:
                            ep_d["base_old_probs"] = list(buf.base_old_probs)
                        completed_episodes.append(ep_d)
                        if buf.is_fork:
                            if buf.fork_target_floor > 0:
                                fork_cleared = bool(is_win or (new_floor >= buf.fork_target_floor))
                            else:
                                fork_cleared = bool(is_win or (new_act > buf.fork_start_act))
                            run_reservoir.record_outcome(
                                buf.fork_bucket,
                                buf.fork_idx,
                                fork_cleared,
                            )
                        else:
                            full_runs_done += 1
                            run_reservoir.record_clean_run_death(new_act, new_floor, is_win)
                            if float(args.rare_fork_prob) > 0.0 and is_win and buf.pending_rare_snaps:
                                all_3_keys_win = bool(buf.key_r and buf.key_e and buf.key_s)
                                run_reservoir.record_clean_win_candidates(
                                    [
                                        (snap, act_i, items_i, all_3_keys_win)
                                        for snap, act_i, items_i in buf.pending_rare_snaps
                                    ],
                                    cur_step=step_idx,
                                    top_frac=float(args.rare_fork_top_frac),
                                )
                            run_floors.append(int(new_floor))
                            run_act1.append(int(new_act >= 2 or new_floor > 16 or is_win))
                            run_act2.append(int(new_act >= 3 or new_floor > 33 or is_win))
                            run_act3.append(int(new_act >= 4 or new_floor > 50 or is_win))
                            run_act4.append(int(new_act >= 4))
                            run_heart_wins.append(int(is_win and new_act >= 4))
                            run_key_counts.append(int(buf.key_r) + int(buf.key_e) + int(buf.key_s))
                            run_key_r.append(int(buf.key_r))
                            run_key_e.append(int(buf.key_e))
                            run_key_s.append(int(buf.key_s))
                        if is_win:
                            run_wins += 1
                        buffered_decisions += ep_len
                        total_decisions += ep_len
                        session_decisions += ep_len
                        games_done += 1
                        next_seed += 1
                        _reset_sync_slot(s_idx, buf)

                if need_res_eval:
                    for p_slot, tw, tp, aw, ap, bw, bp in vec.drain_combat_res_pairs():
                        span_info = won_spans_step.get(int(p_slot))
                        if span_info is not None:
                            pending_res_evals.append(
                                (span_info[0], span_info[1], span_info[2], span_info[3], tw, tp, aw, ap, bw, bp)
                            )

                rollout_ms_acc += (time.perf_counter() - t_tick0) * 1000.0

                # 5) PPO Update when buffer full OR all target games / wallclock budget reached
                wall_expired = float(args.max_wall_sec) > 0.0 and (time.time() - t_start) >= float(args.max_wall_sec)
                target_reached = (full_runs_done if count_full_only else games_done) >= int(args.games)
                step_limit_reached = max_session_steps > 0 and (session_steps + 1) >= max_session_steps
                if (buffered_decisions >= eff_target_decisions or target_reached or wall_expired) and completed_episodes:
                    t_dist0 = time.perf_counter()
                    if pending_tree_targets and len(pending_tree_batch) > 0:
                        from slay_next.search import run_is_tree_batch_rust

                        pis_mat, _ = run_is_tree_batch_rust(pending_tree_batch, net, device, max_batch=1024)
                        for t_i, (t_pis, t_has, t_pos) in enumerate(pending_tree_targets):
                            t_pis[t_pos] = pis_mat[t_i]
                            t_has[t_pos] = 1.0
                        pending_tree_targets.clear()
                    distill_ms = (time.perf_counter() - t_dist0) * 1000.0

                    t_vine0 = time.perf_counter()
                    vine_groups_done = 0
                    vine_stats_step: dict[str, float] = {}
                    macro_pair_out: dict[str, np.ndarray] | None = (
                        {}
                        if (float(args.macro_vine_pair_coef) > 0.0 or float(args.macro_vine_t0_cv_v_coef) > 0.0)
                        else None
                    )
                    macro_true_pair_out: dict[str, np.ndarray] | None = (
                        {}
                        if (is_true_pub_macro and session_steps >= max(int(args.pub_td_mc_steps), 15))
                        else None
                    )
                    if pending_vine_targets and pending_vine_batch is not None and len(pending_vine_batch) > 0:
                        if len(pending_vine_targets) != len(pending_vine_batch):
                            raise RuntimeError(
                                f"Macro vine target count ({len(pending_vine_targets)}) != batch groups ({len(pending_vine_batch)})"
                            )
                        root_logits_v = [item[5] for item in pending_vine_targets]
                        dec_types_v = [item[6] for item in pending_vine_targets]
                        vine_v_arr = np.zeros((len(pending_vine_targets),), dtype=np.float32)
                        vine_v_val = np.zeros((len(pending_vine_targets),), dtype=np.float32)
                        vine_pis, vine_valid = run_macro_vine_batch(
                            pending_vine_batch,
                            net,
                            device,
                            root_logits_v,
                            tau=float(args.macro_vine_tau),
                            use_bf16=use_bf16,
                            fight_center=fight_center,
                            sigma_floor=float(args.macro_vine_sigma_floor),
                            min_spread=float(args.macro_vine_min_spread),
                            prior_floor_eps=float(args.macro_vine_prior_eps),
                            stats_out=vine_stats_step,
                            v_targets_out=vine_v_arr,
                            v_valid_out=vine_v_val,
                            pair_out=macro_pair_out,
                            mpo_kl_delta=float(args.macro_vine_mpo_kl),
                            dec_types_per_group=dec_types_v,
                            shop_prior_eps=float(args.macro_vine_shop_eps),
                            pair_margin=float(args.macro_vine_pair_margin),
                            export_t0_cv=(float(args.macro_vine_t0_cv_v_coef) > 0.0),
                            true_pair_out=macro_true_pair_out,
                            pub_boot_net=(ema_net if (macro_true_pair_out is not None and ema_net is not None and ema.updates > 0) else None),
                            true_pair_margin=float(args.macro_vine_true_pair_margin),
                        )
                        if macro_pair_out is not None and not macro_pair_out:
                            macro_pair_out = None
                        if macro_true_pair_out is not None and not macro_true_pair_out:
                            macro_true_pair_out = None
                        for v_i, (v_pis, v_has, vv_tgt, vv_has, v_pos, _, _) in enumerate(pending_vine_targets):
                            if v_i < len(vine_v_val) and vine_v_val[v_i] > 0.5:
                                vv_tgt[v_pos] = float(vine_v_arr[v_i])
                                vv_has[v_pos] = 1.0
                            if v_i < len(vine_valid) and vine_valid[v_i]:
                                v_pis[v_pos] = vine_pis[v_i]
                                v_has[v_pos] = 1.0
                                vine_groups_done += 1
                        pending_vine_targets.clear()
                    vine_ms = (time.perf_counter() - t_vine0) * 1000.0

                    t_res0 = time.perf_counter()
                    combat_res_term_batch: dict[str, np.ndarray] | None = None
                    if need_res_eval and pending_res_evals:
                        alpha_res_cur = _compute_factored_cv_alpha(ema_vmacro_mc_r2 if is_true_pub_macro else ema_vmacro_r2) if is_factored_cv else 1.0
                        if is_factored_cv and alpha_res_cur <= 0.0:
                            pending_res_evals.clear()
                        else:
                            n_res = len(pending_res_evals)
                            both_chunks, both_p = _extract_pending_res_eval_arrays(
                                pending_res_evals, is_factored_cv
                            )
                            is_v2_res = str(getattr(cfg, "arch_version", "v1")) == "v2"
                            m2 = 2 * n_res
                            res_chunk = 1024
                            vp_list: list[np.ndarray] = []
                            vpu_list: list[np.ndarray] = []
                            infer_runner = (
                                getattr(net, "_infer_graph_runner", None)
                                if (device.type == "cuda" and not is_factored_cv)
                                else None
                            )
                            was_tr_net = net.training
                            net.eval()
                            try:
                                with torch.inference_mode():
                                    for r0 in range(0, m2, res_chunk):
                                        r1 = min(m2, r0 + res_chunk)
                                        cnt_r = r1 - r0
                                        if res_eval_staging is not None:
                                            tr_in, _ = res_eval_staging.stage_chunks_to_device(
                                                both_chunks[r0:r1],
                                                cnt_r,
                                                priv_mat=(None if both_p is None else both_p[r0:r1]),
                                                include_v2_counts=is_v2_res,
                                            )
                                        else:
                                            w_cat = np.concatenate(both_chunks[r0:r1], axis=0)
                                            arr_r = decode_wire_contiguous(
                                                w_cat,
                                                cnt_r,
                                                privs=(None if both_p is None else both_p[r0:r1]),
                                                copy=True,
                                                int32_indices=False,
                                            )
                                            if is_v2_res:
                                                arr_r[V2_COUNTS_KEY] = compute_v2_counts_np(arr_r)
                                            tr_in = {
                                                k: torch.from_numpy(v).to(device)
                                                for k, v in arr_r.items()
                                                if (not is_factored_cv or k != "priv_feats")
                                            }
                                        if (
                                            infer_runner is not None
                                            and not getattr(infer_runner, "_disabled", False)
                                            and cnt_r <= int(infer_runner.buckets[-1])
                                        ):
                                            out_r = infer_runner(tr_in, use_priv=(not is_factored_cv), use_bf16=use_bf16)
                                        else:
                                            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                                                out_r = net(
                                                    tr_in,
                                                    hl_detach=True,
                                                    use_priv=(not is_factored_cv),
                                                    compute_aux=False,
                                                    compute_logits=False,
                                                )
                                        if not is_factored_cv:
                                            vp_list.append(out_r["v_priv"][:cnt_r].float().cpu().numpy())
                                        vpu_list.append(out_r["v_pub"][:cnt_r].float().cpu().numpy())
                            finally:
                                if was_tr_net:
                                    net.train()
                            vpu_cat = np.concatenate(vpu_list, axis=0) if len(vpu_list) > 1 else vpu_list[0]
                            if is_factored_cv:
                                deltas = compute_vpub_combat_dv(
                                    vpu_cat[:n_res],
                                    vpu_cat[n_res:],
                                    rel_eps=eff_vpub_rel_dv_eps,
                                )
                            else:
                                vp_cat = np.concatenate(vp_list, axis=0) if len(vp_list) > 1 else vp_list[0]
                                deltas = np.clip(
                                    0.5 * ((vp_cat[:n_res] - vp_cat[n_res:]) + (vpu_cat[:n_res] - vpu_cat[n_res:])),
                                    -0.5,
                                    0.5,
                                ).astype(np.float32)
                            for d_i, (tgt_lst, has_lst, s0_r, s1_r, *_rest) in enumerate(pending_res_evals):
                                dv = float(deltas[d_i])
                                if np.isfinite(dv):
                                    for k_r in range(s0_r, s1_r):
                                        tgt_lst[k_r] = dv
                                        if is_factored_cv:
                                            has_lst[k_r] = 1.0
                            if not is_factored_cv:
                                cap_tr = min(128, n_res)
                                sel_idx = (
                                    np.linspace(0, n_res - 1, cap_tr, dtype=np.int64)
                                    if n_res > cap_tr
                                    else np.arange(n_res, dtype=np.int64)
                                )
                                combat_res_term_batch = {
                                    "wires": np.stack([np.frombuffer(pending_res_evals[int(idx)][4], dtype=np.uint8) for idx in sel_idx], axis=0),
                                    "privs": np.asarray([pending_res_evals[int(idx)][5] for idx in sel_idx], dtype=np.float32),
                                    "targets": deltas[sel_idx].astype(np.float32, copy=False),
                                }
                            pending_res_evals.clear()
                    res_eval_ms = (time.perf_counter() - t_res0) * 1000.0

                    ff_now = int(vec.total_auto_end_turns()) if hasattr(vec, "total_auto_end_turns") else 0
                    ff_delta = ff_now - prev_ff_total
                    prev_ff_total = ff_now

                    did_grow_sync = _run_learner_step(
                        completed_episodes,
                        roll_ms=rollout_ms_acc,
                        dist_ms=distill_ms,
                        vine_ms=vine_ms,
                        res_eval_ms=res_eval_ms,
                        ff_delta=ff_delta,
                        vine_groups=vine_groups_done,
                        target_reached=(target_reached or step_limit_reached),
                        wall_expired=wall_expired,
                        is_async_stale=False,
                        macro_pair_batch=macro_pair_out,
                        true_pair_batch=macro_true_pair_out,
                        combat_res_term_batch=combat_res_term_batch,
                        vine_stats=vine_stats_step,
                    )
                    if did_grow_sync and sync_graph_runner is not None:
                        sync_graph_runner = getattr(net, "_infer_graph_runner", None) or StaticGraphInference(net, device)
                    rollout_ms_acc = 0.0
                    if aux_ingestor is not None:
                        aux_ingestor.flush()
                    for ep_d in completed_episodes:
                        pair = ep_d.pop("_buf_pair", None)
                        if (
                            pair is not None
                            and int(pair[0].shape[0]) <= 1024
                            and len(sync_buf_pool) < k_envs * 2
                        ):
                            sync_buf_pool.append(pair)
                    completed_episodes.clear()
                    buffered_decisions = 0
                    if shaping_decay_active and pending_vine_batch is not None and len(pending_vine_batch) == 0:
                        pending_vine_batch = sts.RustMacroVineBatch(
                            floor_bonus=float(reward_cfg.floor_bonus),
                            act_clear_bonus=float(reward_cfg.act_clear_bonus),
                            win_reward=float(reward_cfg.win_reward),
                            reward_mode=str(reward_cfg.reward_mode),
                            act3_clear_bonus=float(reward_cfg.act3_clear_bonus),
                            act4_elite_bonus=float(reward_cfg.act4_elite_bonus),
                            heart_win_bonus=float(reward_cfg.heart_win_bonus),
                            key_shaping_bonus=float(reward_cfg.key_shaping_bonus),
                            per_floor_crn=bool(args.macro_vine_per_floor_crn),
                        )
                if wall_expired or (max_session_steps > 0 and session_steps >= max_session_steps):
                    break

        if aux_ingestor is not None:
            aux_ingestor.flush()
        latest_path = ckpt_root / "latest_unified.pt"
        ema.sync_to(eval_net)
        ema_net_final = eval_net
        eval_metrics = _evaluate_across_ascensions(
            sts,
            ema_net_final,
            device,
            eval_ascs,
            int(args.eval_seeds),
            use_bf16,
            scaffold_keys=int(getattr(args, "eval_scaffold_keys", 0) or 0),
        )
        if eval_metrics.get("eval_avg_floor", -1.0) > best_pure_floor:
            best_pure_floor = float(eval_metrics["eval_avg_floor"])
            ckpt_saver.save(
                ckpt_root / "best_pure_unified.pt",
                net,
                ema,
                opt,
                fight_center,
                step_idx,
                games_done,
                provenance=provenance,
                full_runs_done=full_runs_done,
                next_seed=next_seed,
                best_pure_floor=best_pure_floor,
                best_search_floor=best_search_floor,
                total_decisions=total_decisions,
                ema_updates=ema.updates,
                fh_opt=fh_opt,
                ema_vmacro_rmse=ema_vmacro_rmse,
                ema_vmacro_r2=ema_vmacro_r2,
                ema_vmacro_mc_r2=ema_vmacro_mc_r2,
            )

        if int(args.eval_is_tree_seeds) > 0:
            if len(eval_ascs) == 1:
                eval_metrics["eval_is_tree_avg_floor"] = _eval_is_tree_avg(
                    sts,
                    ema_net_final,
                    device,
                    int(args.eval_is_tree_seeds),
                    eval_ascs[0],
                    sims=32,
                    leaf_mode=int(args.tree_leaf_mode),
                    auto_end_turn=bool(args.tree_auto_end_turn),
                    enable_dag=bool(args.tree_enable_dag),
                    vpub_rel_dv_eps=eff_vpub_rel_dv_eps,
                    scaffold_keys=int(getattr(args, "eval_scaffold_keys", 0) or 0),
                )
            else:
                t_vals_f = []
                for a_lvl in eval_ascs:
                    tv = _eval_is_tree_avg(
                        sts,
                        ema_net_final,
                        device,
                        int(args.eval_is_tree_seeds),
                        a_lvl,
                        sims=32,
                        leaf_mode=int(args.tree_leaf_mode),
                        auto_end_turn=bool(args.tree_auto_end_turn),
                        enable_dag=bool(args.tree_enable_dag),
                        vpub_rel_dv_eps=eff_vpub_rel_dv_eps,
                        scaffold_keys=int(getattr(args, "eval_scaffold_keys", 0) or 0),
                    )
                    eval_metrics[f"eval_is_tree_A{a_lvl}_avg_floor"] = tv
                    t_vals_f.append(tv)
                eval_metrics["eval_is_tree_avg_floor"] = float(np.mean(t_vals_f))
            if eval_metrics["eval_is_tree_avg_floor"] > best_search_floor:
                best_search_floor = float(eval_metrics["eval_is_tree_avg_floor"])
                ckpt_saver.save(
                    ckpt_root / "best_search_unified.pt",
                    net,
                    ema,
                    opt,
                    fight_center,
                    step_idx,
                    games_done,
                    provenance=provenance,
                    full_runs_done=full_runs_done,
                    next_seed=next_seed,
                    best_pure_floor=best_pure_floor,
                    best_search_floor=best_search_floor,
                    total_decisions=total_decisions,
                    ema_updates=ema.updates,
                    ema_vmacro_rmse=ema_vmacro_rmse,
                    ema_vmacro_r2=ema_vmacro_r2,
                    ema_vmacro_mc_r2=ema_vmacro_mc_r2,
                    fh_opt=fh_opt,
                )

        ckpt_saver.save(
            latest_path,
            net,
            ema,
            opt,
            fight_center,
            step_idx,
            games_done,
            provenance=provenance,
            full_runs_done=full_runs_done,
            next_seed=next_seed,
            best_pure_floor=best_pure_floor,
            best_search_floor=best_search_floor,
            total_decisions=total_decisions,
            ema_updates=ema.updates,
            ema_vmacro_rmse=ema_vmacro_rmse,
            ema_vmacro_r2=ema_vmacro_r2,
            ema_vmacro_mc_r2=ema_vmacro_mc_r2,
            fh_opt=fh_opt,
        )
        ckpt_saver.flush()
    finally:
        try:
            if collector is not None:
                collector.close()
        finally:
            try:
                if aux_ingestor is not None:
                    aux_ingestor.close()
            finally:
                try:
                    ckpt_saver.close()
                finally:
                    keep_awake.stop()

    if args.export_onnx:
        export_unified_onnx(ema_net_final, args.export_onnx, opset=17)

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0**3) if device.type == "cuda" else 0.0
    )
    elapsed = max(1e-6, time.time() - t_start)
    summary = {
        "event": "done",
        "sim_version": SIM_VERSION,
        "games": full_runs_done,
        "full_runs": full_runs_done,
        "total_episodes": games_done,
        "decisions": total_decisions,
        "session_decisions": session_decisions,
        "steps": step_idx,
        "session_steps": int(session_steps),
        "max_session_steps": int(max_session_steps),
        "shaping_scale": round(float(shaping_scale_cur), 4),
        "ema_vmacro_r2": round(float(ema_vmacro_r2), 5),
        "ema_vmacro_mc_r2": round(float(ema_vmacro_mc_r2), 5),
        "dec_per_sec": round(float(total_decisions) / elapsed, 1),
        "session_dec_per_sec": round(float(session_decisions) / elapsed, 1),
        "skip_nf": total_skip_nf,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "elapsed_s": round(elapsed, 2),
        "run_avg_floor": round(float(np.mean(run_floors)) if run_floors else 0.0, 2),
        "run_avg_floor_recent": round(float(np.mean(run_floors[-50:])) if run_floors else 0.0, 2),
        "act1_rate": round(float(np.mean(run_act1)) if run_act1 else 0.0, 4),
        "act2_rate": round(float(np.mean(run_act2)) if run_act2 else 0.0, 4),
        "act3_rate": round(float(np.mean(run_act3)) if run_act3 else 0.0, 4),
        "act4_rate": round(float(np.mean(run_act4)) if run_act4 else 0.0, 4),
        "heart_wins": int(sum(run_heart_wins)),
        "heart_win_rate": round(float(np.mean(run_heart_wins)) if run_heart_wins else 0.0, 4),
        "ruby_rate": round(float(np.mean(run_key_r)) if run_key_r else 0.0, 4),
        "emerald_rate": round(float(np.mean(run_key_e)) if run_key_e else 0.0, 4),
        "sapphire_rate": round(float(np.mean(run_key_s)) if run_key_s else 0.0, 4),
        "all_three_rate": round(
            float(
                np.mean(
                    [int(bool(kr) and bool(ke) and bool(ks)) for kr, ke, ks in zip(run_key_r, run_key_e, run_key_s)]
                )
            )
            if run_key_r
            else 0.0,
            4,
        ),
        "run_wins": run_wins,
        "practice_games": practice_games,
        "practice_wins": practice_wins,
        "best_pure_floor": round(best_pure_floor, 3),
        "best_search_floor": round(best_search_floor, 3),
        **{k: round(v, 4) for k, v in eval_metrics.items()},
    }
    _append_metrics_jsonl(metrics_path, summary)
    print(f"[UNIFIED][DONE] {json.dumps(summary)}")
    keep_awake.stop()


if __name__ == "__main__":
    main()
