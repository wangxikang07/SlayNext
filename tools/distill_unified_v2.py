#!/usr/bin/env python3
"""3-Stage Clean Distillation Workflow: Wave A/B/E14 Teacher -> Stage 1 UnifiedNetV2 -> Stage 2 RL.

Stage 0 (`--stage rollout` or `--stage all`):
  - Loads any `v1` or `v2` teacher via `slay_next.models.factory.load_unified_checkpoint`.
  - Collects vectorized full-run trajectories on `sts_rust_engine.RustVecUnifiedEnv`.
  - Evaluates teacher frames (`use_priv=True` for `v_priv` & `aux`, public for logits & `v_pub`)
    and computes empirical Monte-Carlo episodic returns matching Wave B `[0, 4]` Macro HL &
    `factored_cv` combat targets (`macro_returns`, `win_targets`, `dv_targets`, `dv_valid`,
    `priv_returns`, `aux_targets`, `factored_targets`, `has_factored`).
  - Writes compressed `.npz` (or `.pt`) shards + `manifest.json` cleanly into `--shard-dir`.

Stage 1 (`--stage train` or `--stage all`):
  - Builds student `UnifiedV2Config(arch_version="v2", ...)` via `build_unified_model`.
  - Trains all heads jointly with `HybridMuonAdam` + cosine LR + `guarded_opt_step` + `EMAModel`:
      * Policy KL against temperature-softened teacher (`T_macro=2.5`, `T_combat=1.3`) masked to `cand_mask >= 0.5`
      * Macro value (`~is_combat`): 51-bin HL-Gauss CE `[0.0, 4.0]` + scalar MSE + `factored_macro`
      * Combat value (`is_combat`): `win_logit` BCE + 31-bin `dv` HL-Gauss CE `[-0.45, +0.45]` + `value_aux` SmoothL1
  - Logs held-out validation metrics (`pi_kl_c`, `pi_kl_m`, `v_macro_rmse`, `p_win_bce`, `dv_hl_ce`)
    and saves a Stage-1 `v2` checkpoint directly resumable by Stage 2 RL (`configs/recipes/epoch16_waveC_v2_rl.json`).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import SIM_VERSION, assert_engine_matches  # noqa: E402
from slay_next.models.unified_net import N_CANDS, PRIV_DIM  # noqa: E402
from slay_next.models.v2.jagged import V2_COUNTS_KEY, compute_v2_counts_np  # noqa: E402
from slay_next.training.muon import (  # noqa: E402
    HybridMuonAdam,
    enable_compiled_orthogonalize,
    guarded_opt_step,
)
from slay_next.training.ppo_gae import (  # noqa: E402
    FightEndCenter,
    UnifiedRewardConfig,
    compute_dual_chain_gae,
    compute_full_run_step_reward,
)
from slay_next.training.train_unified import (  # noqa: E402
    _SlotBuffer,
    _assert_clean_state_dict,
    _lr_multiplier,
    _parse_scaffold_keys_mix,
    _sample_scaffold_keys,
)
from slay_next.training.unified_ppo import (  # noqa: E402
    UNIFIED_WIRE_BYTES,
    EMAModel,
    PinnedWireStaging,
    _is_v2_model,
    decode_wire_contiguous,
)

SHARD_ARRAY_KEYS: tuple[str, ...] = (
    "wires",
    "privs",
    "teacher_logits",
    "teacher_v_pub",
    "teacher_v_priv",
    "teacher_p_win",
    "teacher_dv",
    "macro_returns",
    "priv_returns",
    "win_targets",
    "dv_targets",
    "dv_valid",
    "aux_targets",
    "factored_targets",
    "has_factored",
    "decision_types",
    "episode_ids",
)


def compute_softened_teacher_probs(
    teacher_logits: torch.Tensor | np.ndarray,
    cand_mask: torch.Tensor | np.ndarray,
    decision_type: torch.Tensor | np.ndarray,
    *,
    temp_macro: float = 2.5,
    temp_combat: float = 1.3,
) -> torch.Tensor | np.ndarray:
    """Compute temperature-softened teacher probabilities masked cleanly to `cand_mask >= 0.5`.

    Applies `temp_combat` (default `1.3`) on combat decisions (`dec in (0, 8)`) and
    `temp_macro` (default `2.5`) on all macro decisions (`dec not in (0, 8)`).
    Preserves numpy vs torch return type matching `teacher_logits`.
    """
    is_np = isinstance(teacher_logits, np.ndarray)
    tl_t = torch.as_tensor(teacher_logits, dtype=torch.float32)
    cm_t = torch.as_tensor(cand_mask, dtype=torch.float32, device=tl_t.device)
    dt_t = torch.as_tensor(decision_type, dtype=torch.int64, device=tl_t.device).reshape(-1)

    valid = cm_t >= 0.5
    is_combat = (dt_t == 0) | (dt_t == 8)
    t_c = max(1e-3, float(temp_combat))
    t_m = max(1e-3, float(temp_macro))
    temps = torch.where(
        is_combat,
        torch.full_like(dt_t, t_c, dtype=torch.float32),
        torch.full_like(dt_t, t_m, dtype=torch.float32),
    ).unsqueeze(-1)

    scaled = tl_t.float() / temps
    masked = torch.where(valid, scaled, torch.full_like(scaled, -1e9))
    probs = F.softmax(masked, dim=-1) * valid.float()
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    if is_np:
        return probs.detach().cpu().numpy().astype(np.float32, copy=False)
    return probs


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    s = str(device or "auto").strip().lower()
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


@contextmanager
def _cuda_perf_scope(dev: torch.device):
    """Enable TF32 on CUDA for the duration of a distillation stage, restoring prior flags on exit."""
    if dev.type != "cuda":
        yield
        return
    prev_mm = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def _should_enable_compile(compile_mode: str, dev: torch.device) -> bool:
    import importlib.util

    req = str(compile_mode or "off").strip().lower()
    if req == "off":
        return False
    if req not in ("auto", "on"):
        raise ValueError(f"Unsupported compile mode '{compile_mode}'; expected 'off', 'auto', or 'on'")
    if dev.type != "cuda":
        return req == "on" and hasattr(torch, "compile")
    has_triton = importlib.util.find_spec("triton") is not None
    return (req == "on") or (sys.platform.startswith("linux") and has_triton)


def _maybe_enable_compile_subgraphs(mod: torch.nn.Module, compile_mode: str, dev: torch.device) -> bool:
    if not _should_enable_compile(compile_mode, dev) or not hasattr(mod, "enable_compiled_subgraphs"):
        return False
    try:
        import torch._dynamo as _dynamo

        _dynamo.config.cache_size_limit = max(128, int(_dynamo.config.cache_size_limit))
    except Exception:
        pass
    return bool(mod.enable_compiled_subgraphs(mode="default"))


def _create_rollout_vec(
    sts_mod: Any,
    *,
    k_envs: int,
    base_seed: int,
    scaffold_keys: int,
    ascension_level: int,
    interactive_unified: bool = True,
) -> Any:
    """Create `RustVecUnifiedEnv` with `interactive_unified=True` cleanly across binding versions."""
    try:
        return sts_mod.RustVecUnifiedEnv(
            k_envs=int(k_envs),
            base_seed=int(base_seed),
            scaffold_keys=int(scaffold_keys),
            ascension_level=int(ascension_level),
            interactive_unified=bool(interactive_unified),
        )
    except TypeError:
        if hasattr(sts_mod.RustVecUnifiedEnv, "from_seeds"):
            seeds_init = [int(base_seed) + i + 1 for i in range(int(k_envs))]
            return sts_mod.RustVecUnifiedEnv.from_seeds(
                seeds_init,
                scaffold_keys=int(scaffold_keys),
                ascension_level=int(ascension_level),
                interactive_unified=bool(interactive_unified),
            )
        return sts_mod.RustVecUnifiedEnv(
            k_envs=int(k_envs),
            base_seed=int(base_seed),
            scaffold_keys=int(scaffold_keys),
            ascension_level=int(ascension_level),
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_shard_file(
    shard_path: Path,
    arrays: dict[str, np.ndarray],
    shard_format: str,
) -> dict[str, Any]:
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = str(shard_format).strip().lower()
    if fmt == "pt":
        pt_payload = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in arrays.items()}
        torch.save(pt_payload, str(shard_path))
    else:
        np.savez_compressed(str(shard_path), **arrays)
    n_rows = int(arrays["wires"].shape[0])
    return {
        "file": shard_path.name,
        "num_decisions": n_rows,
        "sha256": _sha256_file(shard_path),
    }


def _flush_episode_chunk_to_shard(
    chunk_eps: list[dict[str, Any]],
    chunk_teacher: list[dict[str, np.ndarray]],
    shard_dir: Path,
    shard_idx: int,
    shard_format: str,
    reward_cfg: UnifiedRewardConfig,
    dv_alpha: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute empirical Wave-B targets on `chunk_eps` and write one compressed shard."""
    gae = compute_dual_chain_gae(
        chunk_eps,
        combat_gamma=1.0,
        combat_lam=1.0,
        macro_gamma=1.0,
        macro_lam=1.0,
        fight_center=None,
        reward_cfg=reward_cfg,
        int32_indices=False,
        combat_pub_target="factored_cv",
        asc_bucket_norm=False,
        factored_cv_alpha=float(dv_alpha),
    )
    wires_cat = np.concatenate([np.ascontiguousarray(ep["wires"], dtype=np.uint8) for ep in chunk_eps], axis=0)
    privs_cat = np.concatenate([np.asarray(ep["privs"], dtype=np.float32) for ep in chunk_eps], axis=0)
    t_logits = np.concatenate([t["logits"] for t in chunk_teacher], axis=0).astype(np.float32, copy=False)
    t_vp = np.concatenate([t["v_pub"] for t in chunk_teacher], axis=0).astype(np.float32, copy=False)
    t_vr = np.concatenate([t["v_priv"] for t in chunk_teacher], axis=0).astype(np.float32, copy=False)
    t_pw = np.concatenate([t["p_win"] for t in chunk_teacher], axis=0).astype(np.float32, copy=False)
    t_dv = np.concatenate([t["dv"] for t in chunk_teacher], axis=0).astype(np.float32, copy=False)

    decs = gae["decision_type"].astype(np.int32, copy=False)
    is_combat = (decs == 0) | (decs == 8)
    macro_returns = np.where(~is_combat, gae["pub_returns"], 0.0).astype(np.float32, copy=False)
    ep_ids_cat = np.concatenate(
        [np.full(len(ep["actions"]), int(ep.get("episode_id", i)), dtype=np.int64) for i, ep in enumerate(chunk_eps)],
        axis=0,
    )

    arrays: dict[str, np.ndarray] = {
        "wires": wires_cat,
        "privs": privs_cat,
        "teacher_logits": t_logits,
        "teacher_v_pub": t_vp,
        "teacher_v_priv": t_vr,
        "teacher_p_win": t_pw,
        "teacher_dv": t_dv,
        "macro_returns": macro_returns,
        "priv_returns": gae["returns"].astype(np.float32, copy=False),
        "win_targets": gae["win_targets"].astype(np.float32, copy=False),
        "dv_targets": gae["dv_targets"].astype(np.float32, copy=False),
        "dv_valid": gae["dv_valid"].astype(np.float32, copy=False),
        "aux_targets": gae["aux_targets"].astype(np.float32, copy=False),
        "factored_targets": gae["factored_targets"].astype(np.float32, copy=False),
        "has_factored": gae["has_factored"].astype(np.float32, copy=False),
        "decision_types": decs,
        "episode_ids": ep_ids_cat,
    }
    ext = "pt" if str(shard_format).strip().lower() == "pt" else "npz"
    shard_path = shard_dir / f"shard_{shard_idx:05d}.{ext}"
    meta = _write_shard_file(shard_path, arrays, shard_format)
    stats = {
        "n_decisions": int(wires_cat.shape[0]),
        "n_combat": int(is_combat.sum()),
        "n_macro": int((~is_combat).sum()),
    }
    return meta, stats


def collect_teacher_distill_shards(
    teacher_ckpt: str | Path | torch.nn.Module,
    shard_dir: str | Path,
    *,
    games: int = 256,
    k_envs: int = 64,
    seed: int = 20261203,
    ascension: int = 10,
    scaffold_keys: int = 0,
    scaffold_keys_mix: str = "",
    shard_size: int = 65536,
    shard_format: str = "npz",
    device: str | torch.device = "auto",
    rollout_temp: float = 1.0,
    dv_alpha: float = 0.0,
    auto_end_turn: bool = True,
    prefer_ema: bool = True,
    use_bf16: bool | None = None,
    max_ep_decisions: int = 3000,
    compile_mode: str = "off",
) -> dict[str, Any]:
    """Stage 0: Collect teacher rollout trajectories & empirical Wave-B targets into compressed shards."""
    dev = _resolve_device(device)
    with _cuda_perf_scope(dev):
        return _collect_teacher_distill_shards_impl(
            teacher_ckpt=teacher_ckpt,
            shard_dir=shard_dir,
            games=games,
            k_envs=k_envs,
            seed=seed,
            ascension=ascension,
            scaffold_keys=scaffold_keys,
            scaffold_keys_mix=scaffold_keys_mix,
            shard_size=shard_size,
            shard_format=shard_format,
            device=dev,
            rollout_temp=rollout_temp,
            dv_alpha=dv_alpha,
            auto_end_turn=auto_end_turn,
            prefer_ema=prefer_ema,
            use_bf16=use_bf16,
            max_ep_decisions=max_ep_decisions,
            compile_mode=compile_mode,
        )


def _collect_teacher_distill_shards_impl(
    *,
    teacher_ckpt: str | Path | torch.nn.Module,
    shard_dir: str | Path,
    games: int,
    k_envs: int,
    seed: int,
    ascension: int,
    scaffold_keys: int,
    scaffold_keys_mix: str,
    shard_size: int,
    shard_format: str,
    device: torch.device,
    rollout_temp: float,
    dv_alpha: float,
    auto_end_turn: bool,
    prefer_ema: bool,
    use_bf16: bool | None,
    max_ep_decisions: int,
    compile_mode: str,
) -> dict[str, Any]:
    assert_engine_matches("distill_unified_v2")
    import sts_rust_engine as sts
    from slay_next.models.factory import load_unified_checkpoint

    dev = device
    amp_enabled = (dev.type == "cuda") if use_bf16 is None else bool(use_bf16 and dev.type == "cuda")
    target_games = max(1, int(games))
    eff_k = min(max(1, int(k_envs)), target_games)

    if isinstance(teacher_ckpt, torch.nn.Module):
        teacher = teacher_ckpt.to(dev)
        teacher_label = f"<module:{type(teacher_ckpt).__name__}>"
    else:
        teacher, _ = load_unified_checkpoint(str(teacher_ckpt), device=dev, prefer_ema=prefer_ema)
        teacher_label = str(teacher_ckpt)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher_is_v2 = _is_v2_model(teacher)
    req_compile = str(compile_mode or "off").strip().lower()
    if req_compile in ("auto", "on"):
        _maybe_enable_compile_subgraphs(teacher, req_compile, dev)
        if dev.type == "cuda" and eff_k <= 64 and hasattr(teacher, "attach_graph_runners"):
            teacher.attach_graph_runners(dev, policy_buckets=None, infer_buckets=(4, 8, 16, 32, 64))
    teacher_graph_runner = (
        getattr(teacher, "_infer_graph_runner", None) if (dev.type == "cuda" and eff_k <= 64) else None
    )

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    sk_mix = _parse_scaffold_keys_mix(scaffold_keys_mix)
    reward_cfg = UnifiedRewardConfig(
        scaffold_keys=int(scaffold_keys),
        reward_mode="act4_decoupled",
        key_shaping_bonus=0.0,
    )

    out_dir = Path(shard_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_expected = "pt" if str(shard_format).strip().lower() == "pt" else "npz"
    for old_f in list(out_dir.glob("shard_*.npz")) + list(out_dir.glob("shard_*.pt")):
        old_f.unlink()

    vec = _create_rollout_vec(
        sts,
        k_envs=eff_k,
        base_seed=int(seed),
        scaffold_keys=int(scaffold_keys),
        ascension_level=int(ascension),
        interactive_unified=True,
    )
    if sk_mix:
        for s_idx in range(eff_k):
            vec.reset_slot_full(
                s_idx,
                int(seed) + s_idx + 1,
                _sample_scaffold_keys(int(scaffold_keys), sk_mix, rng),
                int(ascension),
            )
    if auto_end_turn and hasattr(vec, "set_auto_end_turn"):
        vec.set_auto_end_turn(True)
    if hasattr(vec, "set_canonical_res_ref"):
        vec.set_canonical_res_ref(True)

    staging = PinnedWireStaging(eff_k, dev, include_priv=True) if dev.type == "cuda" else None
    slot_bufs = [_SlotBuffer(mode=1, prev_act=1, prev_floor=0, prev_hp=80, prev_max_hp=80) for _ in range(eff_k)]
    slot_t_logits: list[list[np.ndarray]] = [[] for _ in range(eff_k)]
    slot_t_vp: list[list[float]] = [[] for _ in range(eff_k)]
    slot_t_vr: list[list[float]] = [[] for _ in range(eff_k)]
    slot_t_pw: list[list[float]] = [[] for _ in range(eff_k)]
    slot_t_dv: list[list[float]] = [[] for _ in range(eff_k)]
    slot_active = [True] * eff_k
    slot_launch_idx = list(range(eff_k))
    dispatched_games = eff_k
    next_seed = int(seed) + eff_k + 1

    completed_records: list[tuple[int, dict[str, Any], dict[str, np.ndarray]]] = []
    pending_res_evals: list[tuple[list[float], list[float], int, int, bytes, bytes]] = []
    run_floors: list[int] = []
    run_wins = 0
    heart_wins = 0
    shard_metas: list[dict[str, Any]] = []
    total_decisions = 0
    total_combat = 0
    total_macro = 0
    eff_shard_size = max(1, int(shard_size))
    need_res_eval = float(dv_alpha) > 0.0 and hasattr(vec, "drain_combat_res_pairs")
    t0 = time.perf_counter()

    def _resolve_pending_res_evals() -> None:
        if not pending_res_evals:
            return
        n_res = len(pending_res_evals)
        aw_chunks = [np.frombuffer(x[4], dtype=np.uint8).reshape(1, UNIFIED_WIRE_BYTES) for x in pending_res_evals]
        bw_chunks = [np.frombuffer(x[5], dtype=np.uint8).reshape(1, UNIFIED_WIRE_BYTES) for x in pending_res_evals]
        both_w = np.concatenate(aw_chunks + bw_chunks, axis=0)
        m2 = 2 * n_res
        vpu_list: list[np.ndarray] = []
        chunk_r = 512
        with torch.inference_mode():
            for r0 in range(0, m2, chunk_r):
                r1 = min(m2, r0 + chunk_r)
                cnt_r = r1 - r0
                arr_r = decode_wire_contiguous(both_w[r0:r1], cnt_r, privs=None, copy=True, int32_indices=(dev.type == "cuda"))
                tr_in = {k: torch.from_numpy(v).to(dev) for k, v in arr_r.items() if k != "priv_feats"}
                if teacher_is_v2:
                    tr_in[V2_COUNTS_KEY] = torch.from_numpy(compute_v2_counts_np(arr_r))
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    out_r = teacher(tr_in, hl_detach=True, use_priv=False, compute_aux=False, compute_logits=False)
                if out_r.get("v_tactical") is not None and out_r.get("v_res") is not None:
                    vp_r = (out_r["v_tactical"] + out_r["v_res"]).float()
                elif out_r.get("v_pub") is not None:
                    vp_r = out_r["v_pub"].float()
                else:
                    vp_r = out_r["value"].float()
                vpu_list.append(vp_r[:cnt_r].cpu().numpy())
        vpu_cat = np.concatenate(vpu_list, axis=0) if len(vpu_list) > 1 else vpu_list[0]
        deltas = np.clip(vpu_cat[:n_res] - vpu_cat[n_res:], -0.45, 0.45).astype(np.float32)
        for d_i, (tgt_lst, has_lst, s0_r, s1_r, _aw, _bw) in enumerate(pending_res_evals):
            dv_v = float(deltas[d_i])
            if np.isfinite(dv_v):
                for k_r in range(s0_r, s1_r):
                    tgt_lst[k_r] = dv_v
                    has_lst[k_r] = 1.0
        pending_res_evals.clear()

    def _flush_ready(force: bool = False) -> None:
        nonlocal completed_records, total_decisions, total_combat, total_macro
        buffered = sum(int(ep["wires"].shape[0]) for _, ep, _ in completed_records)
        if not completed_records or (not force and buffered < eff_shard_size):
            return
        _resolve_pending_res_evals()
        completed_records.sort(key=lambda item: item[0])
        meta, st = _flush_episode_chunk_to_shard(
            [item[1] for item in completed_records],
            [item[2] for item in completed_records],
            out_dir,
            len(shard_metas),
            ext_expected,
            reward_cfg,
            float(dv_alpha),
        )
        shard_metas.append(meta)
        total_decisions += st["n_decisions"]
        total_combat += st["n_combat"]
        total_macro += st["n_macro"]
        completed_records = []

    while any(slot_active):
        will_use_teacher_graph = bool(
            teacher_graph_runner is not None
            and not getattr(teacher_graph_runner, "_disabled", False)
            and eff_k <= int(teacher_graph_runner.buckets[-1])
        )
        if staging is not None and hasattr(vec, "encode_batch_into_ptr"):
            batch_t, cand_mask_host, wire_2d, priv_mat, metas = staging.encode_vec_to_device(vec, eff_k, None)
            if teacher_is_v2 and not will_use_teacher_graph:
                batch_t[V2_COUNTS_KEY] = staging.v2_counts_cpu(eff_k)
            dec_types, _modes, cur_acts, cur_floors, cur_hps, cur_max_hps = metas
        elif staging is not None:
            wire_buf, priv_flat, dec_types, _modes, cur_acts, cur_floors, cur_hps, cur_max_hps = vec.encode_batch(None)
            priv_mat = np.asarray(priv_flat, dtype=np.float32).reshape(eff_k, PRIV_DIM)
            wire_2d = np.frombuffer(memoryview(wire_buf), dtype=np.uint8).reshape(eff_k, UNIFIED_WIRE_BYTES)
            batch_t, cand_mask_host = staging.stage_to_device(wire_buf, eff_k, priv_mat=priv_mat)
            if teacher_is_v2 and not will_use_teacher_graph:
                batch_t[V2_COUNTS_KEY] = staging.v2_counts_cpu(eff_k)
        else:
            wire_buf, priv_flat, dec_types, _modes, cur_acts, cur_floors, cur_hps, cur_max_hps = vec.encode_batch(None)
            priv_mat = np.asarray(priv_flat, dtype=np.float32).reshape(eff_k, PRIV_DIM)
            wire_2d = np.frombuffer(memoryview(wire_buf), dtype=np.uint8).reshape(eff_k, UNIFIED_WIRE_BYTES)
            batch_arr = decode_wire_contiguous(wire_buf, eff_k, privs=priv_mat, copy=True)
            batch_t = {k: torch.from_numpy(v).to(dev) for k, v in batch_arr.items()}
            if teacher_is_v2 and not will_use_teacher_graph:
                batch_t[V2_COUNTS_KEY] = torch.from_numpy(compute_v2_counts_np(batch_arr))
            cand_mask_host = batch_arr["cand_mask"]

        cur_battle_ids = vec.slot_battle_ids() if hasattr(vec, "slot_battle_ids") else None

        with torch.inference_mode(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            if will_use_teacher_graph and teacher_graph_runner is not None:
                out = teacher_graph_runner(batch_t, use_priv=True, use_bf16=amp_enabled)
            else:
                out = teacher(batch_t, hl_detach=True, use_priv=True, compute_aux=False)
            logits_f = out["logits"].float()
            if out.get("v_tactical") is not None and out.get("v_res") is not None:
                v_pub_f = (out["v_tactical"] + out["v_res"]).float()
            elif out.get("v_pub") is not None:
                v_pub_f = out["v_pub"].float()
            else:
                v_pub_f = out["value"].float()
            v_priv_f = (out["v_priv"] if out.get("v_priv") is not None else out["value"]).float()
            if out.get("pub_win_logit") is not None and out.get("pub_dv") is not None:
                p_win_f = torch.sigmoid(out["pub_win_logit"].float())
                dv_f = out["pub_dv"].float()
            else:
                p_win_f = torch.full_like(v_pub_f, -1.0)
                dv_f = torch.zeros_like(v_pub_f)

            valid_t = batch_t["cand_mask"] >= 0.5
            if float(rollout_temp) <= 0.0:
                acts_t = torch.where(valid_t, logits_f, torch.full_like(logits_f, -1e9)).argmax(dim=-1)
            else:
                scaled_l = logits_f / max(1e-3, float(rollout_temp))
                masked_l = torch.where(valid_t, scaled_l, torch.full_like(scaled_l, -1e9))
                probs = F.softmax(masked_l, dim=-1) * valid_t.float()
                probs_sum = probs.sum(dim=-1, keepdim=True)
                has_any = valid_t.any(dim=-1, keepdim=True) & (probs_sum > 0.0)
                fallback = F.one_hot(
                    torch.zeros((probs.shape[0],), dtype=torch.long, device=probs.device),
                    num_classes=probs.shape[-1],
                ).float()
                probs = torch.where(has_any, probs / probs_sum.clamp(min=1e-12), fallback)
                acts_t = torch.multinomial(probs, num_samples=1).squeeze(-1)

            packed_out = (
                torch.cat(
                    [
                        acts_t.float().unsqueeze(-1),
                        logits_f,
                        v_pub_f.unsqueeze(-1),
                        v_priv_f.unsqueeze(-1),
                        p_win_f.unsqueeze(-1),
                        dv_f.unsqueeze(-1),
                    ],
                    dim=-1,
                )
                .cpu()
                .numpy()
                .astype(np.float32, copy=False)
            )

        n_cands_out = int(logits_f.shape[-1])
        acts_np = packed_out[:, 0].astype(np.int64)
        logits_np = packed_out[:, 1 : 1 + n_cands_out]
        vp_np = packed_out[:, 1 + n_cands_out]
        vr_np = packed_out[:, 2 + n_cands_out]
        pw_np = packed_out[:, 3 + n_cands_out]
        dv_np = packed_out[:, 4 + n_cands_out]

        acts_list: list[int] = []
        for s_idx in range(eff_k):
            if not slot_active[s_idx]:
                valid_c = np.flatnonzero(cand_mask_host[s_idx] >= 0.5)
                acts_list.append(int(valid_c[0]) if valid_c.size > 0 else 0)
                continue
            buf = slot_bufs[s_idx]
            a_chosen = int(acts_np[s_idx])
            if cand_mask_host[s_idx, a_chosen] < 0.5:
                valid_c = np.flatnonzero(cand_mask_host[s_idx] >= 0.5)
                a_chosen = int(valid_c[0]) if valid_c.size > 0 else 0
            acts_list.append(a_chosen)

            buf.append_frame(wire_2d[s_idx], priv_mat[s_idx])
            buf.actions.append(a_chosen)
            buf.log_probs.append(0.0)
            buf.values.append(0.0)
            buf.combat_res_targets.append(0.0)
            buf.has_combat_res.append(0.0)
            if int(dec_types[s_idx]) in (0, 8) and buf.combat_span_start < 0:
                buf.combat_span_start = len(buf.combat_res_targets) - 1
            buf.acts.append(int(cur_acts[s_idx]))
            buf.floors.append(float(cur_floors[s_idx]))
            buf.hps.append(float(cur_hps[s_idx]))
            buf.max_hps.append(float(cur_max_hps[s_idx]))
            buf.battle_ids.append(int(cur_battle_ids[s_idx]) if cur_battle_ids is not None else int(buf.battle_seq))
            buf.prev_act = int(cur_acts[s_idx])
            buf.prev_floor = int(cur_floors[s_idx])
            buf.prev_hp = int(cur_hps[s_idx])
            buf.prev_max_hp = int(cur_max_hps[s_idx])

            slot_t_logits[s_idx].append(logits_np[s_idx].copy())
            slot_t_vp[s_idx].append(float(vp_np[s_idx]))
            slot_t_vr[s_idx].append(float(vr_np[s_idx]))
            slot_t_pw[s_idx].append(float(pw_np[s_idx]))
            slot_t_dv[s_idx].append(float(dv_np[s_idx]))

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
            _captured_snaps,
        ) = vec.step_batch(acts_list)

        if hasattr(vec, "drain_run_snapshots"):
            vec.drain_run_snapshots()
        res_pairs_step = vec.drain_combat_res_pairs() if (need_res_eval and hasattr(vec, "drain_combat_res_pairs")) else []

        won_spans_step: dict[int, tuple[list[float], list[float], int, int]] = {}
        for s_idx in range(eff_k):
            if not slot_active[s_idx]:
                continue
            buf = slot_bufs[s_idx]
            is_over = bool(run_overs[s_idx])
            is_win = bool(run_wons[s_idx])
            hp_after = int(hps_after[s_idx])
            max_hp_after = max(1, int(max_hps_after[s_idx]))
            new_act = int(new_acts[s_idx])
            new_floor = int(new_floors[s_idx])

            if bool(battle_overs[s_idx]):
                buf.last_battle_won = bool(battle_wons[s_idx])
                buf.battle_seq += 1
                if need_res_eval and bool(battle_wons[s_idx]) and buf.combat_span_start >= 0:
                    won_spans_step[s_idx] = (
                        buf.combat_res_targets,
                        buf.has_combat_res,
                        buf.combat_span_start,
                        len(buf.has_combat_res),
                    )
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

            if is_over or buf.n_steps >= int(max_ep_decisions):
                ep_len = buf.n_steps
                ep_w, ep_p, _ = buf.take_episode_arrays(ep_len, None)
                # Transfer live res-target list ownership so unresolved V_res deltas still land in ep_d.
                ep_crt = buf.combat_res_targets
                ep_hcr = buf.has_combat_res
                buf.combat_res_targets = []
                buf.has_combat_res = []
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
                    "combat_res_targets": ep_crt,
                    "has_combat_res": ep_hcr,
                    "episode_id": int(slot_launch_idx[s_idx]),
                    "mode": 1,
                    "is_win": bool(is_win),
                    "last_battle_won": bool(buf.last_battle_won),
                    "final_hp": float(hp_after),
                    "final_max_hp": float(max_hp_after),
                    "final_floor": float(new_floor),
                }
                t_d = {
                    "logits": np.stack(slot_t_logits[s_idx], axis=0).astype(np.float32, copy=False),
                    "v_pub": np.asarray(slot_t_vp[s_idx], dtype=np.float32),
                    "v_priv": np.asarray(slot_t_vr[s_idx], dtype=np.float32),
                    "p_win": np.asarray(slot_t_pw[s_idx], dtype=np.float32),
                    "dv": np.asarray(slot_t_dv[s_idx], dtype=np.float32),
                }
                completed_records.append((slot_launch_idx[s_idx], ep_d, t_d))
                run_floors.append(int(new_floor))
                if is_win:
                    run_wins += 1
                    if new_act >= 4 or new_floor >= 52:
                        heart_wins += 1

                slot_t_logits[s_idx].clear()
                slot_t_vp[s_idx].clear()
                slot_t_vr[s_idx].clear()
                slot_t_pw[s_idx].clear()
                slot_t_dv[s_idx].clear()

                if dispatched_games < target_games:
                    keys_now = _sample_scaffold_keys(int(scaffold_keys), sk_mix, rng)
                    vec.reset_slot_full(s_idx, next_seed, int(keys_now), int(ascension))
                    buf.reset_for(1)
                    slot_launch_idx[s_idx] = dispatched_games
                    dispatched_games += 1
                    next_seed += 1
                else:
                    slot_active[s_idx] = False

        if need_res_eval and res_pairs_step:
            for p_slot, _tw, _tp, aw, _ap, bw, _bp in res_pairs_step:
                span_info = won_spans_step.get(int(p_slot))
                if span_info is not None:
                    pending_res_evals.append((span_info[0], span_info[1], span_info[2], span_info[3], aw, bw))

        _flush_ready(force=False)

    _flush_ready(force=True)
    elapsed_s = time.perf_counter() - t0
    n_eps = len(run_floors)
    manifest = {
        "sim_version": SIM_VERSION,
        "wire_bytes": UNIFIED_WIRE_BYTES,
        "priv_dim": PRIV_DIM,
        "n_cands": N_CANDS,
        "teacher_ckpt": teacher_label,
        "teacher_arch": str(getattr(teacher.cfg, "arch_version", "v1")),
        "ascension": int(ascension),
        "scaffold_keys": int(scaffold_keys),
        "scaffold_keys_mix": str(scaffold_keys_mix),
        "games": int(n_eps),
        "seed": int(seed),
        "rollout_temp": float(rollout_temp),
        "dv_alpha": float(dv_alpha),
        "shard_format": ext_expected,
        "shard_size": int(eff_shard_size),
        "total_decisions": int(total_decisions),
        "total_episodes": int(n_eps),
        "shards": shard_metas,
        "stats": {
            "avg_floor": float(np.mean(run_floors)) if run_floors else 0.0,
            "win_rate": float(run_wins) / float(max(1, n_eps)),
            "heart_wins": int(heart_wins),
            "combat_frac": float(total_combat) / float(max(1, total_decisions)),
            "macro_frac": float(total_macro) / float(max(1, total_decisions)),
            "elapsed_sec": round(elapsed_s, 2),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[DISTILL-STAGE0] games={n_eps} decisions={total_decisions} shards={len(shard_metas)} "
        f"avg_floor={manifest['stats']['avg_floor']:.2f} win={manifest['stats']['win_rate']:.3f} "
        f"hrt={heart_wins} ({elapsed_s:.1f}s) -> {out_dir}",
        flush=True,
    )
    return manifest


def load_distill_shards(shard_dir: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load Stage 0 shards and `manifest.json` from `shard_dir` into contiguous arrays."""
    s_dir = Path(shard_dir)
    manifest_path = s_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Distill manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shard_entries = manifest.get("shards") or []
    if not shard_entries:
        raise ValueError(f"Manifest {manifest_path} lists 0 shards")

    buckets: dict[str, list[np.ndarray]] = {k: [] for k in SHARD_ARRAY_KEYS}
    for entry in shard_entries:
        sp = s_dir / str(entry["file"])
        if not sp.is_file():
            raise FileNotFoundError(f"Missing shard file: {sp}")
        if sp.suffix.lower() == ".pt":
            raw = torch.load(str(sp), map_location="cpu", weights_only=False)
            for k in SHARD_ARRAY_KEYS:
                if k in raw:
                    v = raw[k]
                    buckets[k].append(v.numpy() if isinstance(v, torch.Tensor) else np.asarray(v))
        else:
            with np.load(str(sp), allow_pickle=False) as z:
                for k in SHARD_ARRAY_KEYS:
                    if k in z:
                        buckets[k].append(z[k])

    merged: dict[str, np.ndarray] = {}
    for k, parts in buckets.items():
        if parts:
            merged[k] = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    return merged, manifest


def compute_distill_losses(
    net: torch.nn.Module,
    out: dict[str, torch.Tensor | None],
    mb: dict[str, torch.Tensor],
    *,
    teacher_logits: torch.Tensor,
    teacher_v_pub: torch.Tensor,
    teacher_v_priv: torch.Tensor,
    macro_returns: torch.Tensor,
    priv_returns: torch.Tensor,
    win_targets: torch.Tensor,
    dv_targets: torch.Tensor,
    dv_valid: torch.Tensor,
    aux_targets: torch.Tensor,
    factored_targets: torch.Tensor | None = None,
    has_factored: torch.Tensor | None = None,
    teacher_p_win: torch.Tensor | None = None,
    teacher_dv: torch.Tensor | None = None,
    temp_macro: float = 2.5,
    temp_combat: float = 1.3,
    mc_weight: float = 0.7,
    macro_pi_weight: float = 1.0,
    vf_coef: float = 0.5,
    hl_coef: float = 0.5,
    win_coef: float = 1.0,
    dv_coef: float = 1.0,
    aux_coef: float = 0.1,
    factored_coef: float = 0.15,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute multi-head Stage 1 supervised distillation loss and unreduced diagnostic sums."""
    logits_raw = out["logits"]
    assert logits_raw is not None
    logits_f = logits_raw.float()
    dev = logits_f.device
    valid = mb["cand_mask"] >= 0.5
    decision = mb["decision_type"].long()
    is_combat = (decision == 0) | (decision == 8)
    c_f = is_combat.float()
    m_f = (~is_combat).float()

    # 1) Policy KL against temperature-softened teacher distribution masked to cand_mask >= 0.5
    p_soft = compute_softened_teacher_probs(
        teacher_logits,
        mb["cand_mask"],
        decision,
        temp_macro=float(temp_macro),
        temp_combat=float(temp_combat),
    )
    assert isinstance(p_soft, torch.Tensor)
    masked_s = torch.where(valid, logits_f, torch.full_like(logits_f, -1e9))
    s_logp = F.log_softmax(masked_s, dim=-1)
    safe_s_lp = torch.where(valid, s_logp, torch.zeros_like(s_logp))
    safe_t_lp = torch.where(valid & (p_soft > 1e-12), torch.log(p_soft.clamp(min=1e-12)), torch.zeros_like(p_soft))
    kl_per = torch.where(valid, p_soft * (safe_t_lp - safe_s_lp), torch.zeros_like(p_soft)).sum(dim=-1).clamp(min=0.0)

    nt_f = (valid.sum(dim=-1) > 1).float()
    c_nt = nt_f * c_f
    m_nt = nt_f * m_f
    w_pi = torch.where(is_combat, torch.ones_like(kl_per), torch.full_like(kl_per, float(macro_pi_weight))) * nt_f
    w_pi_sum = w_pi.sum()
    pi_loss = torch.where(w_pi_sum > 0.5, (kl_per * w_pi).sum() / w_pi_sum.clamp(min=1.0), kl_per.sum() * 0.0)

    # 2) Macro value supervision (~is_combat): 51-bin HL-Gauss CE [0, 4] + scalar MSE + factored_macro
    mc_w = max(0.0, min(1.0, float(mc_weight)))
    tgt_m_pub = mc_w * macro_returns.float().clamp(0.0, 4.0) + (1.0 - mc_w) * teacher_v_pub.float().clamp(0.0, 4.0)
    tgt_m_priv = mc_w * priv_returns.float().clamp(0.0, 4.0) + (1.0 - mc_w) * teacher_v_priv.float().clamp(0.0, 4.0)

    m_cnt = m_f.sum()
    m_active = (m_cnt > 0.5).float()
    m_denom = m_cnt.clamp(min=1.0)
    v_pub_s = (out["v_pub_scalar"] if out.get("v_pub_scalar") is not None else out["v_pub"]).float()
    v_priv_s = (out["v_priv_scalar"] if out.get("v_priv_scalar") is not None else out["v_priv"]).float()
    v_m_mse = m_active * (((v_pub_s - tgt_m_pub).pow(2) + (v_priv_s - tgt_m_priv).pow(2)) * m_f).sum() / m_denom

    hl_m_loss = torch.zeros((), device=dev, dtype=torch.float32)
    pub_hl_logits = out.get("pub_hl_logits")
    priv_hl_logits = out.get("priv_hl_logits")
    if pub_hl_logits is not None and getattr(net, "pub_value_hl_macro", None) is not None:
        phl_ce = net.pub_value_hl_macro.loss(pub_hl_logits.float(), tgt_m_pub, reduction="none")
        hl_m_loss = hl_m_loss + m_active * (phl_ce * m_f).sum() / m_denom
    if priv_hl_logits is not None and getattr(net, "value_hl_macro", None) is not None:
        rhl_ce = net.value_hl_macro.loss(priv_hl_logits.float(), tgt_m_priv, reduction="none")
        hl_m_loss = hl_m_loss + m_active * (rhl_ce * m_f).sum() / m_denom

    fact_loss = torch.zeros((), device=dev, dtype=torch.float32)
    fact_out = out.get("factored_macro")
    if fact_out is not None and factored_targets is not None and has_factored is not None and float(factored_coef) > 0.0:
        fm = m_f * (has_factored.float() > 0.5).float()
        fm_cnt = fm.sum()
        fp = fact_out.float()
        ft = factored_targets.float()
        l_rem = F.smooth_l1_loss(fp[:, 0], ft[:, 0], reduction="none")
        l_act = F.binary_cross_entropy_with_logits(fp[:, 1], ft[:, 1], reduction="none")
        l_hrt = F.binary_cross_entropy_with_logits(fp[:, 2], ft[:, 2], reduction="none")
        fact_loss = (fm_cnt > 0.5).float() * ((l_rem + 0.5 * l_act + 0.5 * l_hrt) * fm).sum() / fm_cnt.clamp(min=1.0)

    v_pub_out = (out["v_pub"] if out.get("v_pub") is not None else v_pub_s).float()
    v_macro_sq_sum = (((v_pub_out - tgt_m_pub) ** 2) * m_f).sum()

    # 3) Combat value supervision (is_combat): win BCE + 31-bin dv HL-Gauss CE [-0.45, +0.45] + value_aux
    c_cnt = c_f.sum()
    c_active = (c_cnt > 0.5).float()
    c_denom = c_cnt.clamp(min=1.0)
    win_tgt = win_targets.float().clamp(0.0, 1.0)
    dv_tgt = dv_targets.float().clamp(-0.45, 0.45)
    if teacher_p_win is not None:
        has_tpw = (teacher_p_win >= 0.0).float()
        win_tgt = torch.where(
            has_tpw > 0.5,
            mc_w * win_tgt + (1.0 - mc_w) * teacher_p_win.float().clamp(0.0, 1.0),
            win_tgt,
        )
        if teacher_dv is not None:
            dv_tgt = torch.where(
                has_tpw > 0.5,
                mc_w * dv_tgt + (1.0 - mc_w) * teacher_dv.float().clamp(-0.45, 0.45),
                dv_tgt,
            )

    pub_win_l = out.get("pub_win_logit")
    priv_win_l = out.get("priv_win_logit")
    pub_win_bce_sum = torch.zeros((), device=dev, dtype=torch.float32)
    win_loss = torch.zeros((), device=dev, dtype=torch.float32)
    if pub_win_l is not None:
        pub_win_bce_per = F.binary_cross_entropy_with_logits(pub_win_l.float(), win_tgt, reduction="none")
        pub_win_bce_sum = (pub_win_bce_per * c_f).sum()
        win_loss = win_loss + c_active * pub_win_bce_sum / c_denom
    if priv_win_l is not None:
        priv_win_bce_per = F.binary_cross_entropy_with_logits(priv_win_l.float(), win_tgt, reduction="none")
        win_loss = win_loss + c_active * (priv_win_bce_per * c_f).sum() / c_denom

    dv_mask = c_f * (dv_valid.float() > 0.5).float()
    dv_cnt = dv_mask.sum()
    dv_active = (dv_cnt > 0.5).float()
    dv_denom = dv_cnt.clamp(min=1.0)
    pub_dv_hl_l = out.get("pub_dv_hl_logits")
    priv_dv_hl_l = out.get("priv_dv_hl_logits")
    pub_dv_ce_sum = torch.zeros((), device=dev, dtype=torch.float32)
    dv_loss = torch.zeros((), device=dev, dtype=torch.float32)
    if pub_dv_hl_l is not None and getattr(net, "pub_combat_dv_hl", None) is not None:
        pub_dv_ce_per = net.pub_combat_dv_hl.loss(pub_dv_hl_l.float(), dv_tgt, reduction="none")
        pub_dv_ce_sum = (pub_dv_ce_per * dv_mask).sum()
        dv_loss = dv_loss + dv_active * pub_dv_ce_sum / dv_denom
    if priv_dv_hl_l is not None and getattr(net, "priv_combat_dv_hl", None) is not None:
        priv_dv_ce_per = net.priv_combat_dv_hl.loss(priv_dv_hl_l.float(), dv_tgt, reduction="none")
        dv_loss = dv_loss + dv_active * (priv_dv_ce_per * dv_mask).sum() / dv_denom

    aux_out = out.get("aux")
    if aux_out is not None:
        aux_loss = F.smooth_l1_loss(aux_out.float(), aux_targets.float())
    else:
        aux_loss = torch.zeros((), device=dev, dtype=torch.float32)

    total_loss = (
        pi_loss
        + float(vf_coef) * v_m_mse
        + float(hl_coef) * hl_m_loss
        + float(win_coef) * win_loss
        + float(dv_coef) * dv_loss
        + float(aux_coef) * aux_loss
        + float(factored_coef) * fact_loss
    )
    diag = {
        "loss": total_loss.detach(),
        "batch_n": logits_f.new_tensor(float(logits_f.shape[0])),
        "pi_kl_c_sum": (kl_per * c_nt).sum().detach(),
        "pi_kl_m_sum": (kl_per * m_nt).sum().detach(),
        "c_nt_cnt": c_nt.sum().detach(),
        "m_nt_cnt": m_nt.sum().detach(),
        "v_macro_sq_sum": v_macro_sq_sum.detach(),
        "m_cnt": m_cnt.detach(),
        "p_win_bce_sum": pub_win_bce_sum.detach(),
        "c_cnt": c_cnt.detach(),
        "dv_hl_ce_sum": pub_dv_ce_sum.detach(),
        "dv_cnt": dv_cnt.detach(),
    }
    return total_loss, diag


_DISTILL_LABEL_KEYS: tuple[str, ...] = (
    "teacher_logits",
    "teacher_v_pub",
    "teacher_v_priv",
    "teacher_p_win",
    "teacher_dv",
    "macro_returns",
    "priv_returns",
    "win_targets",
    "dv_targets",
    "dv_valid",
    "aux_targets",
    "factored_targets",
    "has_factored",
)

_DIAG_ACCUM_KEYS: tuple[str, ...] = (
    "pi_kl_c_sum",
    "pi_kl_m_sum",
    "c_nt_cnt",
    "m_nt_cnt",
    "v_macro_sq_sum",
    "m_cnt",
    "p_win_bce_sum",
    "c_cnt",
    "dv_hl_ce_sum",
    "dv_cnt",
)


class _DistillLabelStaging:
    """Reusable CUDA pinned-memory host staging buffer for Stage-1 label tensors."""

    def __init__(
        self,
        max_rows: int,
        device: torch.device,
        shards: dict[str, np.ndarray] | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"
        self._cap = max(1, int(max_rows))
        self._host_t: dict[str, torch.Tensor] = {}
        self._host_np: dict[str, np.ndarray] = {}
        self._dma_event = torch.cuda.Event() if self.use_cuda else None
        self._dma_pending = False
        if shards is not None:
            self._ensure_keys(shards, self._cap)

    def sync_host_dma(self) -> None:
        if self._dma_pending and self._dma_event is not None:
            self._dma_event.synchronize()
            self._dma_pending = False

    def _alloc_key(self, key: str, shape_tail: tuple[int, ...], cap: int) -> None:
        shape = (cap, *shape_tail)
        try:
            t = torch.empty(shape, dtype=torch.float32, pin_memory=self.use_cuda)
        except RuntimeError:
            t = torch.empty(shape, dtype=torch.float32, pin_memory=False)
        self._host_t[key] = t
        self._host_np[key] = t.numpy()

    def _ensure_keys(self, shards: dict[str, np.ndarray], n: int) -> None:
        if n > self._cap:
            new_cap = max(n, self._cap * 2)
            if self._host_t:
                self.sync_host_dma()
                old_tails = {k: tuple(t.shape[1:]) for k, t in self._host_t.items()}
                self._host_t.clear()
                self._host_np.clear()
                for k, tail in old_tails.items():
                    self._alloc_key(k, tail, new_cap)
            self._cap = new_cap
        for k in _DISTILL_LABEL_KEYS:
            if k in shards:
                tail = tuple(int(d) for d in shards[k].shape[1:])
                cur_t = self._host_t.get(k)
                if cur_t is None or tuple(cur_t.shape[1:]) != tail:
                    self.sync_host_dma()
                    self._alloc_key(k, tail, self._cap)

    def stage_to_device(
        self,
        shards: dict[str, np.ndarray],
        idx: np.ndarray,
    ) -> dict[str, torch.Tensor]:
        n = int(len(idx))
        self._ensure_keys(shards, max(1, n))
        self.sync_host_dma()
        nb = self.use_cuda
        labels: dict[str, torch.Tensor] = {}
        for k in _DISTILL_LABEL_KEYS:
            if k not in shards:
                continue
            src = shards[k]
            dst_np = self._host_np[k][:n]
            if src.dtype == np.float32:
                np.take(src, idx, axis=0, out=dst_np)
            else:
                np.copyto(dst_np, np.asarray(src[idx], dtype=np.float32))
            labels[k] = self._host_t[k][:n].to(self.device, non_blocking=nb)
        if nb and self._dma_event is not None:
            self._dma_event.record(torch.cuda.current_stream(self.device))
            self._dma_pending = True
        return labels


def _stage_distill_minibatch(
    shards: dict[str, np.ndarray],
    idx: np.ndarray,
    device: torch.device,
    staging: PinnedWireStaging | None,
    label_staging: _DistillLabelStaging | None = None,
    *,
    attach_v2_counts: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    wires_sub = np.ascontiguousarray(shards["wires"][idx], dtype=np.uint8)
    privs_sub = np.asarray(shards["privs"][idx], dtype=np.float32)
    n = int(len(idx))
    if staging is not None:
        mb, _ = staging.stage_to_device(wires_sub, n, priv_mat=privs_sub)
        if attach_v2_counts:
            mb[V2_COUNTS_KEY] = staging.v2_counts_cpu(n)
    else:
        arr = decode_wire_contiguous(wires_sub, n, privs=privs_sub, copy=True, int32_indices=(device.type == "cuda"))
        mb = {k: torch.from_numpy(v).to(device) for k, v in arr.items()}
        if attach_v2_counts:
            mb[V2_COUNTS_KEY] = torch.from_numpy(compute_v2_counts_np(arr))

    if label_staging is not None:
        return mb, label_staging.stage_to_device(shards, idx)

    nb = device.type == "cuda"
    labels: dict[str, torch.Tensor] = {}
    for k in _DISTILL_LABEL_KEYS:
        if k in shards:
            labels[k] = torch.from_numpy(np.ascontiguousarray(shards[k][idx], dtype=np.float32)).to(
                device, non_blocking=nb
            )
    return mb, labels


def _reduce_diag_metrics(accum: dict[str, float], weighted_loss_sum: float, total_samples: float) -> dict[str, float]:
    c_nt = max(1.0, accum["c_nt_cnt"])
    m_nt = max(1.0, accum["m_nt_cnt"])
    m_cnt = accum["m_cnt"]
    c_cnt = max(1.0, accum["c_cnt"])
    dv_cnt = max(1.0, accum["dv_cnt"])
    return {
        "loss": weighted_loss_sum / float(max(1.0, total_samples)),
        "pi_kl_c": (accum["pi_kl_c_sum"] / c_nt) if accum["c_nt_cnt"] > 0.0 else 0.0,
        "pi_kl_m": (accum["pi_kl_m_sum"] / m_nt) if accum["m_nt_cnt"] > 0.0 else 0.0,
        "v_macro_rmse": math.sqrt(accum["v_macro_sq_sum"] / m_cnt) if m_cnt > 0.0 else 0.0,
        "p_win_bce": (accum["p_win_bce_sum"] / c_cnt) if accum["c_cnt"] > 0.0 else 0.0,
        "dv_hl_ce": (accum["dv_hl_ce_sum"] / dv_cnt) if accum["dv_cnt"] > 0.0 else 0.0,
    }


def _sync_diag_tensors(
    total_loss_sum_t: torch.Tensor,
    total_samples_t: torch.Tensor,
    diag_accum_t: dict[str, torch.Tensor],
) -> tuple[dict[str, float], float, float]:
    packed = (
        torch.stack([total_loss_sum_t, total_samples_t, *(diag_accum_t[k] for k in _DIAG_ACCUM_KEYS)])
        .cpu()
        .tolist()
    )
    total_loss_sum = float(packed[0])
    total_samples = float(packed[1])
    diag_accum = {k: float(packed[2 + i]) for i, k in enumerate(_DIAG_ACCUM_KEYS)}
    return _reduce_diag_metrics(diag_accum, total_loss_sum, total_samples), total_loss_sum, total_samples


def distill_v2_epoch(
    net: torch.nn.Module,
    opt: torch.optim.Optimizer,
    shards: dict[str, np.ndarray] | str | Path,
    device: str | torch.device = "cpu",
    *,
    ema: EMAModel | None = None,
    minibatch: int = 512,
    grad_accum: int = 1,
    temp_macro: float = 2.5,
    temp_combat: float = 1.3,
    mc_weight: float = 0.7,
    macro_pi_weight: float = 1.0,
    vf_coef: float = 0.5,
    hl_coef: float = 0.5,
    win_coef: float = 1.0,
    dv_coef: float = 1.0,
    aux_coef: float = 0.1,
    factored_coef: float = 0.15,
    max_grad_norm: float = 1.0,
    use_bf16: bool = False,
    seed: int = 42,
    indices: np.ndarray | None = None,
    step_lr_fn: Callable[[int], None] | None = None,
    opt_step_offset: int = 0,
    staging: PinnedWireStaging | None = None,
    label_staging: _DistillLabelStaging | None = None,
    max_steps: int = 0,
    max_wall_sec: float = 0.0,
    deadline_t: float | None = None,
) -> dict[str, float]:
    """Run one shuffled supervised distillation epoch over `shards` (or `shards[indices]`)."""
    dev = _resolve_device(device)
    with _cuda_perf_scope(dev):
        return _distill_v2_epoch_impl(
            net=net,
            opt=opt,
            shards=shards,
            device=dev,
            ema=ema,
            minibatch=minibatch,
            grad_accum=grad_accum,
            temp_macro=temp_macro,
            temp_combat=temp_combat,
            mc_weight=mc_weight,
            macro_pi_weight=macro_pi_weight,
            vf_coef=vf_coef,
            hl_coef=hl_coef,
            win_coef=win_coef,
            dv_coef=dv_coef,
            aux_coef=aux_coef,
            factored_coef=factored_coef,
            max_grad_norm=max_grad_norm,
            use_bf16=use_bf16,
            seed=seed,
            indices=indices,
            step_lr_fn=step_lr_fn,
            opt_step_offset=opt_step_offset,
            staging=staging,
            label_staging=label_staging,
            max_steps=max_steps,
            max_wall_sec=max_wall_sec,
            deadline_t=deadline_t,
        )


def _distill_v2_epoch_impl(
    *,
    net: torch.nn.Module,
    opt: torch.optim.Optimizer,
    shards: dict[str, np.ndarray] | str | Path,
    device: torch.device,
    ema: EMAModel | None,
    minibatch: int,
    grad_accum: int,
    temp_macro: float,
    temp_combat: float,
    mc_weight: float,
    macro_pi_weight: float,
    vf_coef: float,
    hl_coef: float,
    win_coef: float,
    dv_coef: float,
    aux_coef: float,
    factored_coef: float,
    max_grad_norm: float,
    use_bf16: bool,
    seed: int,
    indices: np.ndarray | None,
    step_lr_fn: Callable[[int], None] | None,
    opt_step_offset: int,
    staging: PinnedWireStaging | None,
    label_staging: _DistillLabelStaging | None,
    max_steps: int,
    max_wall_sec: float,
    deadline_t: float | None,
) -> dict[str, float]:
    data = load_distill_shards(shards)[0] if isinstance(shards, (str, Path)) else shards
    n_total = int(data["wires"].shape[0])
    sel_idx = np.arange(n_total, dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    n = int(sel_idx.shape[0])
    if n == 0:
        return {
            "loss": 0.0,
            "pi_kl_c": 0.0,
            "pi_kl_m": 0.0,
            "v_macro_rmse": 0.0,
            "p_win_bce": 0.0,
            "dv_hl_ce": 0.0,
            "grad_norm": 0.0,
            "skip_nf": 0.0,
            "steps": 0.0,
            "samples": 0.0,
        }

    dev = device
    amp_enabled = bool(use_bf16 and dev.type == "cuda")
    mb_size = min(max(1, int(minibatch)), n)
    accum = max(1, int(grad_accum))
    if staging is None and dev.type == "cuda":
        staging = PinnedWireStaging(mb_size, dev, include_priv=True)
    if label_staging is None and dev.type == "cuda":
        label_staging = _DistillLabelStaging(mb_size, dev, shards=data)

    eff_deadline = deadline_t
    if eff_deadline is None and float(max_wall_sec) > 0.0:
        eff_deadline = time.perf_counter() + float(max_wall_sec)
    eff_max_steps = int(max_steps)

    rng = np.random.default_rng(int(seed))
    perm = sel_idx[rng.permutation(n)]
    n_mbs = max(1, (n + mb_size - 1) // mb_size)

    attach_v2_counts = _is_v2_model(net)
    net.train()
    opt.zero_grad(set_to_none=True)

    diag_accum_t = {k: torch.zeros((), device=dev, dtype=torch.float64) for k in _DIAG_ACCUM_KEYS}
    total_loss_sum_t = torch.zeros((), device=dev, dtype=torch.float64)
    total_samples_t = torch.zeros((), device=dev, dtype=torch.float64)
    total_gn = 0.0
    opt_steps = 0
    skip_nf = 0

    for mb_i in range(n_mbs):
        if mb_i % accum == 0:
            if (eff_max_steps > 0 and (int(opt_step_offset) + opt_steps) >= eff_max_steps) or (
                eff_deadline is not None and time.perf_counter() >= eff_deadline
            ):
                break
        start = mb_i * mb_size
        end = min(n, start + mb_size)
        rem_in_window = min(accum, n_mbs - (mb_i // accum) * accum)
        idx = perm[start:end]

        mb, lbl = _stage_distill_minibatch(
            data, idx, dev, staging, label_staging=label_staging, attach_v2_counts=attach_v2_counts
        )
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = net(mb, hl_detach=False, use_priv=True, compute_aux=True)
            loss, diag = compute_distill_losses(
                net,
                out,
                mb,
                teacher_logits=lbl["teacher_logits"],
                teacher_v_pub=lbl["teacher_v_pub"],
                teacher_v_priv=lbl["teacher_v_priv"],
                macro_returns=lbl["macro_returns"],
                priv_returns=lbl["priv_returns"],
                win_targets=lbl["win_targets"],
                dv_targets=lbl["dv_targets"],
                dv_valid=lbl["dv_valid"],
                aux_targets=lbl["aux_targets"],
                factored_targets=lbl.get("factored_targets"),
                has_factored=lbl.get("has_factored"),
                teacher_p_win=lbl.get("teacher_p_win"),
                teacher_dv=lbl.get("teacher_dv"),
                temp_macro=float(temp_macro),
                temp_combat=float(temp_combat),
                mc_weight=float(mc_weight),
                macro_pi_weight=float(macro_pi_weight),
                vf_coef=float(vf_coef),
                hl_coef=float(hl_coef),
                win_coef=float(win_coef),
                dv_coef=float(dv_coef),
                aux_coef=float(aux_coef),
                factored_coef=float(factored_coef),
            )

        (loss / float(rem_in_window)).backward()
        with torch.no_grad():
            cur_bn_t = diag["batch_n"].to(torch.float64)
            total_loss_sum_t.add_(diag["loss"].to(torch.float64) * cur_bn_t)
            total_samples_t.add_(cur_bn_t)
            for k in _DIAG_ACCUM_KEYS:
                diag_accum_t[k].add_(diag[k].to(torch.float64))

        if ((mb_i + 1) % accum == 0) or (mb_i + 1 == n_mbs):
            if step_lr_fn is not None:
                step_lr_fn(opt_step_offset + opt_steps)
            gn, skipped = guarded_opt_step(net, opt, max_norm=float(max_grad_norm))
            opt.zero_grad(set_to_none=True)
            opt_steps += 1
            if np.isfinite(gn):
                total_gn += float(gn)
            if skipped:
                skip_nf += 1
            elif ema is not None:
                ema.update(net)
            if (eff_max_steps > 0 and (int(opt_step_offset) + opt_steps) >= eff_max_steps) or (
                eff_deadline is not None and time.perf_counter() >= eff_deadline
            ):
                break

    metrics, _, total_samples = _sync_diag_tensors(total_loss_sum_t, total_samples_t, diag_accum_t)
    metrics["grad_norm"] = total_gn / float(max(1, opt_steps))
    metrics["skip_nf"] = float(skip_nf)
    metrics["steps"] = float(opt_steps)
    metrics["samples"] = float(total_samples)
    return metrics


def evaluate_distill_v2(
    net: torch.nn.Module,
    shards: dict[str, np.ndarray] | str | Path,
    device: str | torch.device = "cpu",
    *,
    minibatch: int = 512,
    temp_macro: float = 2.5,
    temp_combat: float = 1.3,
    mc_weight: float = 0.7,
    macro_pi_weight: float = 1.0,
    vf_coef: float = 0.5,
    hl_coef: float = 0.5,
    win_coef: float = 1.0,
    dv_coef: float = 1.0,
    aux_coef: float = 0.1,
    factored_coef: float = 0.15,
    use_bf16: bool = False,
    indices: np.ndarray | None = None,
    staging: PinnedWireStaging | None = None,
    label_staging: _DistillLabelStaging | None = None,
) -> dict[str, float]:
    """Evaluate distillation metrics (`pi_kl_c`, `pi_kl_m`, `v_macro_rmse`, `p_win_bce`, `dv_hl_ce`) on held-out rows."""
    dev = _resolve_device(device)
    with _cuda_perf_scope(dev):
        return _evaluate_distill_v2_impl(
            net=net,
            shards=shards,
            device=dev,
            minibatch=minibatch,
            temp_macro=temp_macro,
            temp_combat=temp_combat,
            mc_weight=mc_weight,
            macro_pi_weight=macro_pi_weight,
            vf_coef=vf_coef,
            hl_coef=hl_coef,
            win_coef=win_coef,
            dv_coef=dv_coef,
            aux_coef=aux_coef,
            factored_coef=factored_coef,
            use_bf16=use_bf16,
            indices=indices,
            staging=staging,
            label_staging=label_staging,
        )


def _evaluate_distill_v2_impl(
    *,
    net: torch.nn.Module,
    shards: dict[str, np.ndarray] | str | Path,
    device: torch.device,
    minibatch: int,
    temp_macro: float,
    temp_combat: float,
    mc_weight: float,
    macro_pi_weight: float,
    vf_coef: float,
    hl_coef: float,
    win_coef: float,
    dv_coef: float,
    aux_coef: float,
    factored_coef: float,
    use_bf16: bool,
    indices: np.ndarray | None,
    staging: PinnedWireStaging | None,
    label_staging: _DistillLabelStaging | None,
) -> dict[str, float]:
    data = load_distill_shards(shards)[0] if isinstance(shards, (str, Path)) else shards
    n_total = int(data["wires"].shape[0])
    sel_idx = np.arange(n_total, dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    n = int(sel_idx.shape[0])
    if n == 0:
        return {"loss": 0.0, "pi_kl_c": 0.0, "pi_kl_m": 0.0, "v_macro_rmse": 0.0, "p_win_bce": 0.0, "dv_hl_ce": 0.0}

    dev = device
    amp_enabled = bool(use_bf16 and dev.type == "cuda")
    mb_size = min(max(1, int(minibatch)), n)
    if staging is None and dev.type == "cuda":
        staging = PinnedWireStaging(mb_size, dev, include_priv=True)
    if label_staging is None and dev.type == "cuda":
        label_staging = _DistillLabelStaging(mb_size, dev, shards=data)

    attach_v2_counts = _is_v2_model(net)
    was_training = net.training
    net.eval()
    diag_accum_t = {k: torch.zeros((), device=dev, dtype=torch.float64) for k in _DIAG_ACCUM_KEYS}
    total_loss_sum_t = torch.zeros((), device=dev, dtype=torch.float64)
    total_samples_t = torch.zeros((), device=dev, dtype=torch.float64)
    try:
        with torch.inference_mode():
            for start in range(0, n, mb_size):
                end = min(n, start + mb_size)
                mb, lbl = _stage_distill_minibatch(
                    data,
                    sel_idx[start:end],
                    dev,
                    staging,
                    label_staging=label_staging,
                    attach_v2_counts=attach_v2_counts,
                )
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    out = net(mb, hl_detach=True, use_priv=True, compute_aux=True)
                    _loss, diag = compute_distill_losses(
                        net,
                        out,
                        mb,
                        teacher_logits=lbl["teacher_logits"],
                        teacher_v_pub=lbl["teacher_v_pub"],
                        teacher_v_priv=lbl["teacher_v_priv"],
                        macro_returns=lbl["macro_returns"],
                        priv_returns=lbl["priv_returns"],
                        win_targets=lbl["win_targets"],
                        dv_targets=lbl["dv_targets"],
                        dv_valid=lbl["dv_valid"],
                        aux_targets=lbl["aux_targets"],
                        factored_targets=lbl.get("factored_targets"),
                        has_factored=lbl.get("has_factored"),
                        teacher_p_win=lbl.get("teacher_p_win"),
                        teacher_dv=lbl.get("teacher_dv"),
                        temp_macro=float(temp_macro),
                        temp_combat=float(temp_combat),
                        mc_weight=float(mc_weight),
                        macro_pi_weight=float(macro_pi_weight),
                        vf_coef=float(vf_coef),
                        hl_coef=float(hl_coef),
                        win_coef=float(win_coef),
                        dv_coef=float(dv_coef),
                        aux_coef=float(aux_coef),
                        factored_coef=float(factored_coef),
                    )
                cur_bn_t = diag["batch_n"].to(torch.float64)
                total_loss_sum_t.add_(diag["loss"].to(torch.float64) * cur_bn_t)
                total_samples_t.add_(cur_bn_t)
                for k in _DIAG_ACCUM_KEYS:
                    diag_accum_t[k].add_(diag[k].to(torch.float64))
    finally:
        if was_training:
            net.train()
    metrics, _, _ = _sync_diag_tensors(total_loss_sum_t, total_samples_t, diag_accum_t)
    return metrics


def _build_student_v2_model(
    *,
    d_model: int,
    n_layers: int,
    n_heads: int,
    d_ff: int,
    use_sdpa: bool,
    fh_mode: str = "legacy",
    fh_horizon: int = 12,
    d_cand: int | None = None,
    d_ff_cand: int | None = None,
    n_heads_cand: int | None = None,
    pw_mv_mode: str | None = None,
    device: torch.device,
) -> torch.nn.Module:
    from slay_next.models.factory import build_unified_model
    from slay_next.models.v2 import UnifiedV2Config

    raw_cfg: dict[str, Any] = {
        "arch_version": "v2",
        "d_model": int(d_model),
        "n_layers": int(n_layers),
        "n_heads": int(n_heads),
        "d_ff": int(d_ff),
        "use_sdpa": bool(use_sdpa),
        "hl_mode": "calibrated",
        "pub_value_mode": "blend",
        "use_factored_combat_critic": True,
        "use_factored_macro_critic": True,
        "use_combat_res_head": False,
        "use_asc_film": True,
        "hl_macro_min": 0.0,
        "hl_macro_max": 4.0,
        "pub_hl_macro_min": 0.0,
        "pub_hl_macro_max": 4.0,
        "use_pw_mv": True,
        "fh_mode": str(fh_mode),
        "fh_horizon": int(fh_horizon),
    }
    if d_cand is not None:
        raw_cfg["d_cand"] = int(d_cand)
    if d_ff_cand is not None:
        raw_cfg["d_ff_cand"] = int(d_ff_cand)
    if n_heads_cand is not None:
        raw_cfg["n_heads_cand"] = int(n_heads_cand)
    if pw_mv_mode is not None:
        raw_cfg["pw_mv_mode"] = str(pw_mv_mode)
    valid_fields = set(UnifiedV2Config.__dataclass_fields__.keys())
    cfg = UnifiedV2Config(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
    net = build_unified_model(cfg).to(device)
    with torch.no_grad():
        if hasattr(net, "pub_hl_beta"):
            net.pub_hl_beta.fill_(1.0)
        if hasattr(net, "hl_beta"):
            net.hl_beta.fill_(1.0)
    return net


def _collect_git_provenance() -> tuple[str, str]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(ROOT), text=True).strip()
        return sha, ("dirty" if dirty else "clean")
    except Exception:
        return "unknown", "unknown"


def _eval_with_ema(
    net: torch.nn.Module,
    ema: EMAModel,
    data: dict[str, np.ndarray],
    *,
    dev: torch.device,
    eff_mb: int,
    temp_macro: float,
    temp_combat: float,
    mc_weight: float,
    macro_pi_weight: float,
    vf_coef: float,
    hl_coef: float,
    win_coef: float,
    dv_coef: float,
    aux_coef: float,
    factored_coef: float,
    amp_enabled: bool,
    val_idx: np.ndarray,
    shared_staging: PinnedWireStaging | None,
    shared_label_staging: _DistillLabelStaging | None,
) -> dict[str, float]:
    # Swap EMA shadow onto `net` via CPU backup instead of holding a second 20M-param GPU model.
    cpu_backup: dict[str, torch.Tensor] | None = None
    if ema.updates > 0:
        cpu_backup = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        ema.sync_to(net)
    try:
        return evaluate_distill_v2(
            net,
            data,
            device=dev,
            minibatch=eff_mb,
            temp_macro=float(temp_macro),
            temp_combat=float(temp_combat),
            mc_weight=float(mc_weight),
            macro_pi_weight=float(macro_pi_weight),
            vf_coef=float(vf_coef),
            hl_coef=float(hl_coef),
            win_coef=float(win_coef),
            dv_coef=float(dv_coef),
            aux_coef=float(aux_coef),
            factored_coef=float(factored_coef),
            use_bf16=amp_enabled,
            indices=val_idx,
            staging=shared_staging,
            label_staging=shared_label_staging,
        )
    finally:
        if cpu_backup is not None:
            net.load_state_dict(cpu_backup, strict=True)
            del cpu_backup


def train_distill_v2(
    shard_dir: str | Path,
    out_ckpt: str | Path,
    *,
    d_model: int = 384,
    n_layers: int = 6,
    n_heads: int = 6,
    d_ff: int = 1024,
    use_sdpa: bool | None = None,
    fh_mode: str = "legacy",
    fh_horizon: int = 12,
    d_cand: int | None = None,
    d_ff_cand: int | None = None,
    n_heads_cand: int | None = None,
    pw_mv_mode: str | None = None,
    epochs: int = 4,
    minibatch: int = 256,
    grad_accum: int = 4,
    lr: float = 3e-4,
    muon_lr: float = 1.5e-3,
    adam_wd: float = 1e-4,
    muon_wd: float = 1e-3,
    warmup_frac: float = 0.05,
    min_lr_mult: float = 0.1,
    ema_decay: float = 0.95,
    temp_macro: float = 2.5,
    temp_combat: float = 1.3,
    mc_weight: float = 0.7,
    macro_pi_weight: float = 1.0,
    vf_coef: float = 0.5,
    hl_coef: float = 0.5,
    win_coef: float = 1.0,
    dv_coef: float = 1.0,
    aux_coef: float = 0.1,
    factored_coef: float = 0.15,
    max_grad_norm: float = 1.0,
    val_frac: float = 0.05,
    seed: int = 20261203,
    device: str | torch.device = "auto",
    use_bf16: bool | None = None,
    compile_mode: str = "off",
    max_wall_sec: float = 0.0,
    max_steps: int = 0,
    json_out: str | Path = "",
    save_ckpt: bool = True,
) -> dict[str, Any]:
    """Stage 1: Supervised multi-head distillation from shards into a Stage-1 `UnifiedNetV2` checkpoint."""
    dev = _resolve_device(device)
    with _cuda_perf_scope(dev):
        return _train_distill_v2_impl(
            shard_dir=shard_dir,
            out_ckpt=out_ckpt,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            use_sdpa=use_sdpa,
            fh_mode=fh_mode,
            fh_horizon=fh_horizon,
            d_cand=d_cand,
            d_ff_cand=d_ff_cand,
            n_heads_cand=n_heads_cand,
            pw_mv_mode=pw_mv_mode,
            epochs=epochs,
            minibatch=minibatch,
            grad_accum=grad_accum,
            lr=lr,
            muon_lr=muon_lr,
            adam_wd=adam_wd,
            muon_wd=muon_wd,
            warmup_frac=warmup_frac,
            min_lr_mult=min_lr_mult,
            ema_decay=ema_decay,
            temp_macro=temp_macro,
            temp_combat=temp_combat,
            mc_weight=mc_weight,
            macro_pi_weight=macro_pi_weight,
            vf_coef=vf_coef,
            hl_coef=hl_coef,
            win_coef=win_coef,
            dv_coef=dv_coef,
            aux_coef=aux_coef,
            factored_coef=factored_coef,
            max_grad_norm=max_grad_norm,
            val_frac=val_frac,
            seed=seed,
            device=dev,
            use_bf16=use_bf16,
            compile_mode=compile_mode,
            max_wall_sec=max_wall_sec,
            max_steps=max_steps,
            json_out=json_out,
            save_ckpt=save_ckpt,
        )


def _train_distill_v2_impl(
    *,
    shard_dir: str | Path,
    out_ckpt: str | Path,
    d_model: int,
    n_layers: int,
    n_heads: int,
    d_ff: int,
    use_sdpa: bool | None,
    fh_mode: str,
    fh_horizon: int,
    d_cand: int | None,
    d_ff_cand: int | None,
    n_heads_cand: int | None,
    pw_mv_mode: str | None,
    epochs: int,
    minibatch: int,
    grad_accum: int,
    lr: float,
    muon_lr: float,
    adam_wd: float,
    muon_wd: float,
    warmup_frac: float,
    min_lr_mult: float,
    ema_decay: float,
    temp_macro: float,
    temp_combat: float,
    mc_weight: float,
    macro_pi_weight: float,
    vf_coef: float,
    hl_coef: float,
    win_coef: float,
    dv_coef: float,
    aux_coef: float,
    factored_coef: float,
    max_grad_norm: float,
    val_frac: float,
    seed: int,
    device: torch.device,
    use_bf16: bool | None,
    compile_mode: str,
    max_wall_sec: float,
    max_steps: int,
    json_out: str | Path,
    save_ckpt: bool,
) -> dict[str, Any]:
    dev = device
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    amp_enabled = (dev.type == "cuda") if use_bf16 is None else bool(use_bf16 and dev.type == "cuda")
    eff_sdpa = (dev.type == "cuda") if use_sdpa is None else bool(use_sdpa)

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    data, manifest = load_distill_shards(shard_dir)
    n_total = int(data["wires"].shape[0])
    if n_total == 0:
        raise ValueError(f"Shard directory {shard_dir} contains 0 rows")

    rng_split = np.random.default_rng(int(seed))
    ep_ids_arr = data.get("episode_ids")
    if ep_ids_arr is not None and float(val_frac) > 0.0:
        uniq_eps = np.unique(ep_ids_arr)
        if uniq_eps.shape[0] >= 2:
            perm_eps = rng_split.permutation(uniq_eps)
            n_val_eps = min(max(1, int(round(uniq_eps.shape[0] * float(val_frac)))), uniq_eps.shape[0] - 1)
            val_ep_mask = np.isin(ep_ids_arr, perm_eps[:n_val_eps])
            val_idx = np.flatnonzero(val_ep_mask).astype(np.int64, copy=False)
            train_idx = np.flatnonzero(~val_ep_mask).astype(np.int64, copy=False)
        else:
            perm_all = rng_split.permutation(n_total)
            n_val = min(max(1, int(round(n_total * float(val_frac)))), n_total - 1) if n_total >= 4 else 0
            val_idx = perm_all[:n_val] if n_val > 0 else perm_all
            train_idx = perm_all[n_val:] if n_val > 0 else perm_all
    else:
        perm_all = rng_split.permutation(n_total)
        n_val = min(max(1, int(round(n_total * float(val_frac)))), n_total - 1) if (float(val_frac) > 0.0 and n_total >= 4) else 0
        val_idx = perm_all[:n_val] if n_val > 0 else perm_all
        train_idx = perm_all[n_val:] if n_val > 0 else perm_all

    net = _build_student_v2_model(
        d_model=int(d_model),
        n_layers=int(n_layers),
        n_heads=int(n_heads),
        d_ff=int(d_ff),
        use_sdpa=eff_sdpa,
        fh_mode=str(fh_mode),
        fh_horizon=int(fh_horizon),
        d_cand=d_cand,
        d_ff_cand=d_ff_cand,
        n_heads_cand=n_heads_cand,
        pw_mv_mode=pw_mv_mode,
        device=dev,
    )
    opt = HybridMuonAdam(
        net,
        adam_lr=float(lr),
        muon_lr=float(muon_lr),
        min_dim=64,
        adam_eps=1e-5,
        weight_decay=float(adam_wd),
        muon_wd=float(muon_wd),
        device=dev,
    )
    if _should_enable_compile(compile_mode, dev):
        _maybe_enable_compile_subgraphs(net, compile_mode, dev)
        if hasattr(opt, "enable_compiled_orthogonalize"):
            opt.enable_compiled_orthogonalize(mode="default")
        elif dev.type == "cuda":
            import importlib.util

            if importlib.util.find_spec("triton") is not None:
                enable_compiled_orthogonalize(mode="default")
    ema = EMAModel(net, decay=float(ema_decay))

    n_train = int(train_idx.shape[0])
    eff_mb = min(max(1, int(minibatch)), n_train)
    eff_accum = max(1, int(grad_accum))
    shared_staging = PinnedWireStaging(eff_mb, dev, include_priv=True) if dev.type == "cuda" else None
    shared_label_staging = _DistillLabelStaging(eff_mb, dev, shards=data) if dev.type == "cuda" else None
    mbs_per_ep = max(1, (n_train + eff_mb - 1) // eff_mb)
    steps_per_ep = max(1, (mbs_per_ep + eff_accum - 1) // eff_accum)
    n_epochs = max(1, int(epochs))
    total_opt_steps = max(1, steps_per_ep * n_epochs)

    def _update_lr(cur_opt_step: int) -> None:
        frac = min(1.0, float(cur_opt_step) / float(total_opt_steps))
        mult = _lr_multiplier(frac, "cosine", warmup_frac=float(warmup_frac), min_mult=float(min_lr_mult))
        for g in opt.param_groups:
            base = float(muon_lr) if g.get("role") == "muon" else float(lr)
            g["lr"] = base * mult

    opt_step_cursor = 0
    total_samples_processed = 0
    val_metrics: dict[str, float] = {}
    last_train_metrics: dict[str, float] = {}
    eff_max_steps = int(max_steps)
    t0 = time.perf_counter()
    deadline_t = (t0 + float(max_wall_sec)) if float(max_wall_sec) > 0.0 else None

    for ep_i in range(n_epochs):
        if (eff_max_steps > 0 and opt_step_cursor >= eff_max_steps) or (
            deadline_t is not None and time.perf_counter() >= deadline_t
        ):
            break
        tr_m = distill_v2_epoch(
            net,
            opt,
            data,
            device=dev,
            ema=ema,
            minibatch=eff_mb,
            grad_accum=eff_accum,
            temp_macro=float(temp_macro),
            temp_combat=float(temp_combat),
            mc_weight=float(mc_weight),
            macro_pi_weight=float(macro_pi_weight),
            vf_coef=float(vf_coef),
            hl_coef=float(hl_coef),
            win_coef=float(win_coef),
            dv_coef=float(dv_coef),
            aux_coef=float(aux_coef),
            factored_coef=float(factored_coef),
            max_grad_norm=float(max_grad_norm),
            use_bf16=amp_enabled,
            seed=int(seed) + ep_i * 131,
            indices=train_idx,
            step_lr_fn=_update_lr,
            opt_step_offset=opt_step_cursor,
            staging=shared_staging,
            label_staging=shared_label_staging,
            max_steps=eff_max_steps,
            deadline_t=deadline_t,
        )
        opt_step_cursor += int(tr_m["steps"])
        total_samples_processed += int(round(tr_m.get("samples", 0.0)))
        last_train_metrics = tr_m

        val_metrics = _eval_with_ema(
            net,
            ema,
            data,
            dev=dev,
            eff_mb=eff_mb,
            temp_macro=float(temp_macro),
            temp_combat=float(temp_combat),
            mc_weight=float(mc_weight),
            macro_pi_weight=float(macro_pi_weight),
            vf_coef=float(vf_coef),
            hl_coef=float(hl_coef),
            win_coef=float(win_coef),
            dv_coef=float(dv_coef),
            aux_coef=float(aux_coef),
            factored_coef=float(factored_coef),
            amp_enabled=amp_enabled,
            val_idx=val_idx,
            shared_staging=shared_staging,
            shared_label_staging=shared_label_staging,
        )
        print(
            f"[DISTILL-STAGE1][ep={ep_i + 1}/{n_epochs}] "
            f"tr_loss={tr_m['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"pi_kl_c={val_metrics['pi_kl_c']:.4f} pi_kl_m={val_metrics['pi_kl_m']:.4f} "
            f"v_macro_rmse={val_metrics['v_macro_rmse']:.4f} "
            f"p_win_bce={val_metrics['p_win_bce']:.4f} dv_hl_ce={val_metrics['dv_hl_ce']:.4f} "
            f"skip_nf={int(tr_m['skip_nf'])}",
            flush=True,
        )
        if (eff_max_steps > 0 and opt_step_cursor >= eff_max_steps) or (
            deadline_t is not None and time.perf_counter() >= deadline_t
        ):
            break

    if not val_metrics:
        val_metrics = _eval_with_ema(
            net,
            ema,
            data,
            dev=dev,
            eff_mb=eff_mb,
            temp_macro=float(temp_macro),
            temp_combat=float(temp_combat),
            mc_weight=float(mc_weight),
            macro_pi_weight=float(macro_pi_weight),
            vf_coef=float(vf_coef),
            hl_coef=float(hl_coef),
            win_coef=float(win_coef),
            dv_coef=float(dv_coef),
            aux_coef=float(aux_coef),
            factored_coef=float(factored_coef),
            amp_enabled=amp_enabled,
            val_idx=val_idx,
            shared_staging=shared_staging,
            shared_label_staging=shared_label_staging,
        )

    cfg_dict = net.cfg.to_dict() if hasattr(net.cfg, "to_dict") else dict(vars(net.cfg))
    cfg_dict["arch_version"] = "v2"
    elapsed_s = time.perf_counter() - t0
    dec_per_sec = float(total_samples_processed) / max(1e-6, elapsed_s)
    peak_vram_gb = (float(torch.cuda.max_memory_allocated(dev)) / (1024.0**3)) if dev.type == "cuda" else 0.0

    saved_ckpt_str = ""
    if bool(save_ckpt):
        out_path = Path(out_ckpt)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        model_sd_cpu = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        _assert_clean_state_dict(model_sd_cpu)
        git_sha, git_tree = _collect_git_provenance()
        games_done = int(manifest.get("total_episodes", manifest.get("games", 0)))
        total_decisions = int(manifest.get("total_decisions", n_total))
        base_seed = int(manifest.get("seed", seed))
        knobs_d: dict[str, Any] = {
            "ascension": int(manifest.get("ascension", 10)),
            "d_model": int(d_model),
            "n_layers": int(n_layers),
            "n_heads": int(n_heads),
            "d_ff": int(d_ff),
            "epochs": int(n_epochs),
            "minibatch": int(eff_mb),
            "grad_accum": int(eff_accum),
            "lr": float(lr),
            "muon_lr": float(muon_lr),
        }
        if d_cand is not None:
            knobs_d["d_cand"] = int(d_cand)
        if d_ff_cand is not None:
            knobs_d["d_ff_cand"] = int(d_ff_cand)
        if n_heads_cand is not None:
            knobs_d["n_heads_cand"] = int(n_heads_cand)
        if pw_mv_mode is not None:
            knobs_d["pw_mv_mode"] = str(pw_mv_mode)

        payload = {
            "sim_version": SIM_VERSION,
            "model_config": cfg_dict,
            "model_state_dict": model_sd_cpu,
            "ema": ema.cpu_state_dict(),
            "ema_updates": int(ema.updates),
            "ema_vmacro_rmse": float(val_metrics.get("v_macro_rmse", 0.25)),
            "fight_center": FightEndCenter(decay=0.98).state_dict(),
            "step": int(opt_step_cursor),
            "games_done": int(games_done),
            "full_runs_done": int(games_done),
            "next_seed": int(base_seed + games_done + 1000),
            "best_pure_floor": -1.0,
            "best_search_floor": -1.0,
            "total_decisions": int(total_decisions),
            "provenance": {
                "sim_version": SIM_VERSION,
                "git_sha": git_sha,
                "git_tree": git_tree,
                "stage": "stage1_v2_distill",
                "arch_version": "v2",
                "teacher_ckpt": str(manifest.get("teacher_ckpt", "")),
                "shard_dir": str(Path(shard_dir)),
                "ascension": int(manifest.get("ascension", 10)),
                "temp_macro": float(temp_macro),
                "temp_combat": float(temp_combat),
                "mc_weight": float(mc_weight),
                "val_metrics": val_metrics,
                "train_metrics": last_train_metrics,
                "knobs": knobs_d,
            },
        }
        torch.save(payload, str(out_path))
        saved_ckpt_str = str(out_path)
        print(f"[DISTILL-STAGE1] Saved Stage-1 v2 checkpoint -> {out_path} ({elapsed_s:.1f}s)", flush=True)
    else:
        print(
            f"[DISTILL-STAGE1] Skipped checkpoint save (--no-save-ckpt) "
            f"steps={opt_step_cursor} samples={total_samples_processed} ({elapsed_s:.1f}s)",
            flush=True,
        )

    summary = {
        "elapsed_s": round(float(elapsed_s), 4),
        "dec_per_sec": round(float(dec_per_sec), 2),
        "peak_vram_gb": round(float(peak_vram_gb), 4),
        "opt_steps": int(opt_step_cursor),
        "total_samples": int(total_samples_processed),
        "val_metrics": val_metrics,
        "model_config": cfg_dict,
    }
    if str(json_out or "").strip():
        jp = Path(json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "out_ckpt": saved_ckpt_str,
        "step": int(opt_step_cursor),
        "opt_steps": int(opt_step_cursor),
        "total_samples": int(total_samples_processed),
        "elapsed_s": summary["elapsed_s"],
        "dec_per_sec": summary["dec_per_sec"],
        "peak_vram_gb": summary["peak_vram_gb"],
        "val_metrics": val_metrics,
        "train_metrics": last_train_metrics,
        "model_config": cfg_dict,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Wave C 3-Stage Clean Distillation (Teacher -> Stage-1 V2 -> Stage-2 RL)")
    ap.add_argument("--stage", type=str, default="all", choices=["rollout", "train", "all"])
    ap.add_argument("--teacher-ckpt", type=str, default="", help="Path to teacher checkpoint (v1 or v2)")
    ap.add_argument("--shard-dir", type=str, default="checkpoints/epoch16_waveC_v2_distill/shards")
    ap.add_argument("--shard-format", type=str, default="npz", choices=["npz", "pt"])
    ap.add_argument("--shard-size", type=int, default=65536)
    ap.add_argument("--out-ckpt", type=str, default="checkpoints/epoch16_waveC_v2_distill/stage1_v2.pt")
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--k-envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--scaffold-keys", type=int, default=0)
    ap.add_argument("--scaffold-keys-mix", type=str, default="")
    ap.add_argument("--rollout-temp", type=float, default=1.0)
    ap.add_argument("--dv-alpha", type=float, default=0.0)
    ap.add_argument("--no-teacher-ema", action="store_true")
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--d-cand", type=int, default=None)
    ap.add_argument("--d-ff-cand", type=int, default=None)
    ap.add_argument("--n-heads-cand", type=int, default=None)
    ap.add_argument("--pw-mv-mode", type=str, default=None, choices=["cross_attn", "owner_scatter"])
    ap.add_argument("--use-sdpa", dest="use_sdpa", action="store_true", default=None)
    ap.add_argument("--no-sdpa", dest="use_sdpa", action="store_false")
    ap.add_argument("--fh-mode", type=str, default="legacy", choices=["legacy", "horizon12"])
    ap.add_argument("--fh-horizon", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--muon-lr", type=float, default=1.5e-3)
    ap.add_argument("--adam-wd", type=float, default=1e-4)
    ap.add_argument("--muon-wd", type=float, default=1e-3)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--min-lr-mult", type=float, default=0.1)
    ap.add_argument("--ema-decay", type=float, default=0.95)
    ap.add_argument("--temp-macro", type=float, default=2.5)
    ap.add_argument("--temp-combat", type=float, default=1.3)
    ap.add_argument("--mc-weight", type=float, default=0.7)
    ap.add_argument("--macro-pi-weight", type=float, default=1.0)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--hl-coef", type=float, default=0.5)
    ap.add_argument("--win-coef", type=float, default=1.0)
    ap.add_argument("--dv-coef", type=float, default=1.0)
    ap.add_argument("--aux-coef", type=float, default=0.1)
    ap.add_argument("--factored-coef", type=float, default=0.15)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--bf16", dest="bf16", action="store_true", default=None)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--compile", type=str, default="off", choices=["auto", "on", "off"])
    ap.add_argument("--max-wall-sec", type=float, default=0.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--json-out", type=str, default="")
    ap.add_argument("--no-save-ckpt", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    assert_engine_matches("distill_unified_v2")
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.stage in ("rollout", "all"):
        if not str(args.teacher_ckpt or "").strip():
            ap.error("--teacher-ckpt is required when --stage is 'rollout' or 'all'")
        collect_teacher_distill_shards(
            args.teacher_ckpt,
            args.shard_dir,
            games=int(args.games),
            k_envs=int(args.k_envs),
            seed=int(args.seed),
            ascension=int(args.ascension),
            scaffold_keys=int(args.scaffold_keys),
            scaffold_keys_mix=str(args.scaffold_keys_mix),
            shard_size=int(args.shard_size),
            shard_format=str(args.shard_format),
            device=args.device,
            rollout_temp=float(args.rollout_temp),
            dv_alpha=float(args.dv_alpha),
            prefer_ema=(not bool(args.no_teacher_ema)),
            use_bf16=args.bf16,
            compile_mode=str(args.compile),
        )

    if args.stage in ("train", "all"):
        train_distill_v2(
            args.shard_dir,
            args.out_ckpt,
            d_model=int(args.d_model),
            n_layers=int(args.n_layers),
            n_heads=int(args.n_heads),
            d_ff=int(args.d_ff),
            use_sdpa=args.use_sdpa,
            fh_mode=str(args.fh_mode),
            fh_horizon=int(args.fh_horizon),
            d_cand=args.d_cand,
            d_ff_cand=args.d_ff_cand,
            n_heads_cand=args.n_heads_cand,
            pw_mv_mode=args.pw_mv_mode,
            epochs=int(args.epochs),
            minibatch=int(args.minibatch),
            grad_accum=int(args.grad_accum),
            lr=float(args.lr),
            muon_lr=float(args.muon_lr),
            adam_wd=float(args.adam_wd),
            muon_wd=float(args.muon_wd),
            warmup_frac=float(args.warmup_frac),
            min_lr_mult=float(args.min_lr_mult),
            ema_decay=float(args.ema_decay),
            temp_macro=float(args.temp_macro),
            temp_combat=float(args.temp_combat),
            mc_weight=float(args.mc_weight),
            macro_pi_weight=float(args.macro_pi_weight),
            vf_coef=float(args.vf_coef),
            hl_coef=float(args.hl_coef),
            win_coef=float(args.win_coef),
            dv_coef=float(args.dv_coef),
            aux_coef=float(args.aux_coef),
            factored_coef=float(args.factored_coef),
            max_grad_norm=float(args.max_grad_norm),
            val_frac=float(args.val_frac),
            seed=int(args.seed),
            device=args.device,
            use_bf16=args.bf16,
            compile_mode=str(args.compile),
            max_wall_sec=float(args.max_wall_sec),
            max_steps=int(args.max_steps),
            json_out=str(args.json_out),
            save_ckpt=(not bool(args.no_save_ckpt)),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
