"""Wave 4B: Offline Frontier IS-Tree Reanalyze Worker (Expert Iteration for A5–A20 & Heart).

Samples high-leverage Act-2/3/4 Elite/Boss/Heart combat snapshots from the thread-safe
`CombatPracticeReservoir`, re-evaluates them with deeper closed-loop `IS-Tree(sims=64..128)`
using the latest EMA teacher weights, and applies a gentle LR-scaled, BC-anchored KL policy
distillation + `v_pub` value calibration step to the online `UnifiedNet`.
"""
from __future__ import annotations

from collections.abc import Mapping
import threading
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from slay_next.models.unified_net import PRIV_DIM, UnifiedNet
from slay_next.models.v2.jagged import V2_COUNTS_KEY, compute_v2_counts_np
from slay_next.search import run_is_tree_batch_rust_stats
from slay_next.training.unified_ppo import (
    CombatPracticeReservoir,
    PinnedWireStaging,
    UNIFIED_WIRE_BYTES,
    decode_wire_contiguous,
    spawn_is_tree_from_vec,
)

_REANALYZE_STAGING_TLS = threading.local()


def _get_reanalyze_staging(n: int, device: torch.device) -> PinnedWireStaging:
    cache: dict[str, PinnedWireStaging] | None = getattr(_REANALYZE_STAGING_TLS, "cache", None)
    if cache is None:
        cache = {}
        _REANALYZE_STAGING_TLS.cache = cache
    key = f"{device.type}:{device.index if device.index is not None else -1}"
    st = cache.get(key)
    if st is None:
        st = PinnedWireStaging(max(64, int(n)), device, include_priv=True)
        cache[key] = st
    else:
        st.ensure_cap(int(n))
    return st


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


def _category_frontier_weight(cat: str) -> float:
    """Prioritize Act-4 (Shield/Spear & Heart) highest, followed by Act-3/Act-2 Boss & Elite."""
    c = str(cat).lower()
    # Rust `capture_combat_snapshot_from_engine` labels all Act-4 fights as `"act4"` (Audit M2).
    if "act4" in c or "heart" in c or "shield" in c or "spear" in c:
        return 8.0
    w = 1.0
    if "act3" in c:
        w *= 2.5
    elif "act2" in c:
        w *= 1.8
    if "boss" in c:
        w *= 2.5
    elif "elite" in c:
        w *= 1.6
    return w


def sample_frontier_snapshots(
    reservoir: CombatPracticeReservoir,
    n_samples: int,
    rng: np.random.Generator,
) -> list[Any]:
    """Thread-safely sample up to `n_samples` frontier snapshots with `[p(1-p)]^2 + 0.02` weighting."""
    snap_buckets = reservoir.snapshot_buckets()
    cats = list(snap_buckets.keys())
    if not cats or n_samples <= 0:
        return []
    cat_w = np.asarray([_category_frontier_weight(c) for c in cats], dtype=np.float64)
    cat_p = cat_w / float(cat_w.sum())

    picked: list[Any] = []
    for _ in range(int(n_samples)):
        c_idx = int(rng.choice(len(cats), p=cat_p))
        buf = snap_buckets[cats[c_idx]]
        ew = np.empty(len(buf), dtype=np.float64)
        for i, (_, wins, attempts) in enumerate(buf):
            p_hat = float(wins + 1) / float(max(attempts, wins) + 2)
            ew[i] = (p_hat * (1.0 - p_hat)) ** 2 + 0.02
        ep = ew / float(ew.sum())
        idx = int(rng.choice(len(buf), p=ep))
        picked.append(buf[idx][0])
    return picked


def run_frontier_reanalyze_step(
    sts_mod: Any,
    net: UnifiedNet,
    teacher_net: UnifiedNet,
    optimizer: Any,
    reservoir: CombatPracticeReservoir,
    device: torch.device | str,
    *,
    n_samples: int = 32,
    sims: int = 64,
    kl_coef: float = 0.25,
    bc_coef: float = 0.25,
    v_coef: float = 0.15,
    lr_scale: float = 0.25,
    res_delta_scale: float = 0.0,
    kl_beta: float = 0.02,
    uncertainty_gate: float = 0.98,
    max_root_actions: int = 6,
    auto_end_turn: bool = True,
    enable_dag: bool = False,
    leaf_mode: int = 0,
    max_grad_norm: float = 1.0,
    use_bf16: bool = True,
    seed: int = 42,
    rng: np.random.Generator | None = None,
    vpub_rel_dv_eps: float = 0.0,
) -> dict[str, float]:
    """Run one gentle, BC-anchored deep IS-Tree Reanalyze step over frontier combat snapshots."""
    if len(reservoir) < 4 or int(n_samples) <= 0 or float(kl_coef) <= 0.0:
        return {"reanalyze_n": 0.0, "reanalyze_kl": 0.0, "reanalyze_v_loss": 0.0, "reanalyze_skip_nf": 0.0}

    dev = torch.device(device)
    gen = rng if rng is not None else np.random.default_rng(int(seed))
    snaps = sample_frontier_snapshots(reservoir, int(n_samples), gen)
    m = len(snaps)
    if m == 0:
        return {"reanalyze_n": 0.0, "reanalyze_kl": 0.0, "reanalyze_v_loss": 0.0, "reanalyze_skip_nf": 0.0}

    vec = sts_mod.RustVecUnifiedEnv(k_envs=m, base_seed=int(seed) + 17, scaffold_keys=0, ascension_level=0)
    if auto_end_turn and hasattr(vec, "set_auto_end_turn"):
        vec.set_auto_end_turn(True)
    for i, snap in enumerate(snaps):
        vec.reset_slot_practice(i, snap, int(seed) + 1009 * (i + 1))

    slots = list(range(m))
    raw_wires, _, dec_types, _, _, _, _, _ = vec.encode_active_batch(slots, 0)
    arr = decode_wire_contiguous(raw_wires, m, privs=None, copy=True, int32_indices=(dev.type == "cuda"))

    # Keep only non-trivial combat roots (`dec == 0` with >= 2 legal actions)
    cand_cnts = (arr["cand_mask"] >= 0.5).sum(axis=1)
    valid_pos = [i for i in range(m) if int(dec_types[i]) == 0 and int(cand_cnts[i]) >= 2]
    if not valid_pos:
        return {"reanalyze_n": 0.0, "reanalyze_kl": 0.0, "reanalyze_v_loss": 0.0, "reanalyze_skip_nf": 0.0}

    amp_enabled = bool(use_bf16 and dev.type == "cuda")
    t_in = {k: torch.from_numpy(v).to(dev) for k, v in arr.items() if k != "priv_feats"}

    was_teacher_train = teacher_net.training
    teacher_net.eval()
    try:
        with torch.inference_mode(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            t_out = teacher_net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
            root_logits = t_out["logits"].float().cpu().numpy()
            root_vals = t_out["value"].float().cpu().numpy()

        tb = sts_mod.RustIsTreeBatch()
        v_slots = [slots[i] for i in valid_pos]
        v_seeds = [int(seed) * 131 + i * 17 + 3 for i in valid_pos]
        is_factored_c = bool(getattr(teacher_net, "use_factored_combat_critic", False))
        spawn_kw: dict[str, Any] = {
            "kl_beta": float(kl_beta),
            "uncertainty_gate": float(uncertainty_gate),
            "leaf_mode": int(leaf_mode),
            "auto_end_turn": bool(auto_end_turn),
            "enable_dag": bool(enable_dag),
            "max_root_actions": int(max_root_actions),
            "pub_res_at_terminal": bool(getattr(teacher_net, "use_combat_res_head", False)) and (not is_factored_c),
            "unified_vpub_terminal": bool(is_factored_c),
        }
        if float(vpub_rel_dv_eps) > 0.0:
            spawn_kw["vpub_rel_dv_eps"] = float(vpub_rel_dv_eps)
        if float(res_delta_scale) > 0.0:
            spawn_kw["res_delta_scale"] = float(res_delta_scale)
        spawn_is_tree_from_vec(
            tb,
            vec,
            v_slots,
            int(sims),
            v_seeds,
            np.ascontiguousarray(root_logits[valid_pos], dtype=np.float32).tobytes(),
            np.ascontiguousarray(root_vals[valid_pos], dtype=np.float32).tobytes(),
            **spawn_kw,
        )
        pi_mat, _, root_qs, sims_exec, gate_skips = run_is_tree_batch_rust_stats(
            tb, teacher_net, dev, max_batch=min(1024, max(64, len(valid_pos) * 8))
        )
    finally:
        if was_teacher_train:
            teacher_net.train()

    # Keep only roots where deep search actually executed and produced a valid finite distribution
    keep_local = [
        j
        for j in range(len(valid_pos))
        if (not bool(gate_skips[j]))
        and int(sims_exec[j]) > 0
        and np.all(np.isfinite(pi_mat[j]))
        and float(pi_mat[j].sum()) > 0.5
    ]
    if not keep_local:
        return {"reanalyze_n": 0.0, "reanalyze_kl": 0.0, "reanalyze_v_loss": 0.0, "reanalyze_skip_nf": 0.0}

    sel_idx = np.asarray([valid_pos[j] for j in keep_local], dtype=np.int64)
    pi_t = torch.from_numpy(np.ascontiguousarray(pi_mat[keep_local], dtype=np.float32)).to(dev)
    t_logits_t = torch.from_numpy(np.ascontiguousarray(root_logits[sel_idx], dtype=np.float32)).to(dev)
    q_arr = np.asarray([float(root_qs[j]) for j in keep_local], dtype=np.float32)
    q_valid = np.isfinite(q_arr) & (q_arr >= -0.05) & (q_arr <= 1.55)
    q_t = torch.from_numpy(np.clip(np.where(q_valid, q_arr, 0.0), 0.0, 1.49)).to(dev)
    q_mask_t = torch.from_numpy(q_valid.astype(np.float32)).to(dev)

    sub_in = {k: torch.from_numpy(np.ascontiguousarray(v[sel_idx])).to(dev) for k, v in arr.items() if k != "priv_feats"}
    cm_t = sub_in["cand_mask"].float()
    legal = cm_t >= 0.5

    was_train = net.training
    net.train()
    skip_nf = 0.0
    kl_val = 0.0
    v_val = 0.0

    # Temporarily scale optimizer LR (including Muon!) to prevent unanchored full-step backbone shock (Audit H2)
    eff_lr_scale = max(0.05, min(1.0, float(lr_scale)))
    saved_lrs: list[float] = []
    saved_muon_lr: float | None = None
    if hasattr(optimizer, "param_groups"):
        for g in optimizer.param_groups:
            saved_lrs.append(float(g["lr"]))
            g["lr"] = float(g["lr"]) * eff_lr_scale
    if hasattr(optimizer, "muon") and getattr(optimizer, "muon", None) is not None:
        saved_muon_lr = float(optimizer.muon.lr)
        optimizer.muon.lr = saved_muon_lr * eff_lr_scale

    try:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = net(sub_in, hl_detach=True, use_priv=False, compute_aux=False)
            logits = out["logits"].float()
            v_pub_scalar = out["v_pub_scalar"].float()

        # Safe masked forward KL: sum pi_search * (log pi_search - log pi_net) (Audit L1)
        masked_logits = logits.masked_fill(~legal, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        safe_logp = torch.where(legal, log_probs, torch.zeros_like(log_probs))
        pi_norm = torch.where(legal, pi_t.clamp(min=0.0), torch.zeros_like(pi_t))
        pi_norm = pi_norm / pi_norm.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        log_pi = torch.where(pi_norm > 1e-8, torch.log(pi_norm.clamp(min=1e-8)), torch.zeros_like(pi_norm))
        kl_per = (pi_norm * (log_pi - safe_logp)).sum(dim=-1).clamp(min=0.0)
        kl_loss = kl_per.mean()

        # Behavior-cloning KL anchor to teacher policy prevents small-batch drift (Audit H2)
        bc_loss = torch.zeros((), dtype=torch.float32, device=dev)
        if float(bc_coef) > 0.0:
            t_masked = t_logits_t.masked_fill(~legal, -1e9)
            t_logp = F.log_softmax(t_masked, dim=-1)
            t_p = torch.where(legal, torch.exp(t_logp), torch.zeros_like(t_logp))
            t_safe_logp = torch.where(legal, t_logp, torch.zeros_like(t_logp))
            bc_loss = (t_p * (t_safe_logp - safe_logp)).sum(dim=-1).clamp(min=0.0).mean()

        # Value calibration on finite IS-Tree root_qs (Audit M3)
        v_loss = torch.zeros((), dtype=torch.float32, device=dev)
        if float(v_coef) > 0.0 and float(q_mask_t.sum().item()) > 0.5:
            v_loss = ((v_pub_scalar - q_t).pow(2) * q_mask_t).sum() / q_mask_t.sum().clamp(min=1.0)

        total_loss = float(kl_coef) * kl_loss + float(bc_coef) * bc_loss + float(v_coef) * v_loss
        if not torch.isfinite(total_loss):
            skip_nf = 1.0
        else:
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), float(max_grad_norm))
            if not torch.isfinite(grad_norm):
                skip_nf = 1.0
            else:
                optimizer.step()
                kl_val = float(kl_loss.detach().item())
                v_val = float(v_loss.detach().item())
    finally:
        optimizer.zero_grad(set_to_none=True)
        if saved_lrs and hasattr(optimizer, "param_groups"):
            for g, old_lr in zip(optimizer.param_groups, saved_lrs):
                g["lr"] = old_lr
        if saved_muon_lr is not None and hasattr(optimizer, "muon") and getattr(optimizer, "muon", None) is not None:
            optimizer.muon.lr = saved_muon_lr
        if not was_train:
            net.eval()

    return {
        "reanalyze_n": float(len(keep_local)),
        "reanalyze_kl": kl_val,
        "reanalyze_v_loss": v_val,
        "reanalyze_skip_nf": skip_nf,
    }


def score_frontier_reanalyze_priority(
    *,
    act: int,
    floor: int,
    is_elite: bool,
    is_boss: bool,
    is_fork: bool = False,
    fork_target_floor: int = 0,
) -> float:
    """Score frontier combat snapshot priority for Failure-Replay Reanalyze (0.0 = skip)."""
    is_fork_approaching = bool(
        is_fork and int(fork_target_floor) > 0 and int(floor) >= (int(fork_target_floor) - 1)
    )
    if is_fork_approaching or (int(act) >= 3 and bool(is_boss)):
        return 4.0
    if (int(act) == 2 and bool(is_boss)) or (int(act) >= 2 and bool(is_elite)):
        return 3.0
    if int(act) >= 2:
        return 1.0
    return 0.0


def _sample_frontier_run_snapshots(
    run_snapshots: Any,
    n_samples: int,
    rng: np.random.Generator,
) -> list[Any]:
    """Sample up to `n_samples` frontier snapshots proportional to `prio` without replacement."""
    pool = list(run_snapshots) if run_snapshots else []
    if not pool or int(n_samples) <= 0:
        return []
    weights: list[float] = []
    for item in pool:
        if len(item) >= 3:
            weights.append(max(1e-6, float(item[2])))
        else:
            act = int(item[1])
            weights.append(8.0 if act >= 4 else (3.0 if act == 3 else 1.5))
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    probs = (w / w_sum) if (w_sum > 0.0 and np.isfinite(w_sum)) else None
    k = min(len(pool), int(n_samples))
    idxs = rng.choice(len(pool), size=k, replace=False, p=probs)
    return [pool[int(i)][0] for i in idxs]


def collect_frontier_reanalyze_episode(
    sts_mod: Any,
    teacher_net: UnifiedNet,
    run_snapshots: Any,
    reservoir: CombatPracticeReservoir | None,
    device: torch.device | str,
    *,
    n_samples: int = 64,
    sims: int = 64,
    res_delta_scale: float = 0.0,
    kl_beta: float = 0.02,
    uncertainty_gate: float = 0.98,
    max_root_actions: int = 4,
    leaf_mode: int = 1,
    auto_end_turn: bool = True,
    enable_dag: bool = False,
    use_bf16: bool = True,
    seed: int = 42,
    rng: np.random.Generator | None = None,
    vpub_rel_dv_eps: float = 0.0,
) -> tuple[dict[str, Any] | None, dict[str, float]]:
    """Collect deep IS-Tree Reanalyze targets as a `distill_only` episode for main PPO minibatch merging.

    Fixes all 3 Wave 4B flaws:
      1) Uses real full-run `RunSnapshot`s (`mode=1`, `leaf_mode=1`, real Ascension & `CombatRunContext`) when available;
      2) Disables lossy `enable_dag` transposition by default;
      3) Returns targets to merge seamlessly into main PPO minibatches (no isolated `optimizer.step()` Muon shock).
    """
    gen = rng if rng is not None else np.random.default_rng(int(seed))
    has_res = reservoir is not None and len(reservoir) >= 4
    use_run_snaps = bool(run_snapshots) and (len(run_snapshots) >= 4 or (not has_res and len(run_snapshots) > 0))
    if use_run_snaps:
        snaps = _sample_frontier_run_snapshots(run_snapshots, int(n_samples), gen)
        enc_mode = 1
        eff_leaf_mode = int(leaf_mode)
    elif has_res:
        snaps = sample_frontier_snapshots(reservoir, int(n_samples), gen)
        enc_mode = 0
        eff_leaf_mode = 0
    else:
        return None, {"reanalyze_n": 0.0, "reanalyze_kl": 0.0, "reanalyze_v_loss": 0.0, "reanalyze_skip_nf": 0.0}

    m = len(snaps)
    if m == 0:
        return None, {"reanalyze_n": 0.0, "reanalyze_kl": 0.0, "reanalyze_v_loss": 0.0, "reanalyze_skip_nf": 0.0}

    dev = torch.device(device)
    vec = sts_mod.RustVecUnifiedEnv(k_envs=m, base_seed=int(seed) + 17, scaffold_keys=0, ascension_level=0)
    if auto_end_turn and hasattr(vec, "set_auto_end_turn"):
        vec.set_auto_end_turn(True)
    for i, snap in enumerate(snaps):
        s_i = int(seed) + 1009 * (i + 1)
        if use_run_snaps:
            vec.reset_slot_fork(i, snap, s_i)
        else:
            vec.reset_slot_practice(i, snap, s_i)

    slots = list(range(m))
    raw_wires, priv_flat, dec_types, _, cur_acts, cur_floors, cur_hps, cur_max_hps = vec.encode_active_batch(slots, enc_mode)
    wire_2d = np.frombuffer(memoryview(raw_wires), dtype=np.uint8).reshape(m, UNIFIED_WIRE_BYTES).copy()
    priv_mat = np.asarray(priv_flat, dtype=np.float32).reshape(m, PRIV_DIM).copy()
    amp_enabled = bool(use_bf16 and dev.type == "cuda")
    is_v2 = getattr(teacher_net, "arch_version", "v1") == "v2"
    re_runner = getattr(teacher_net, "_infer_graph_runner", None) if dev.type == "cuda" else None
    # StaticGraphInference skips `aux` (`compute_aux=False`) and v1 omits `g`/`fh`;
    # on v2 `forward_static_infer` returns `g` and `fh`, so exact `aux` is computed from `g`.
    use_graph = bool(
        dev.type == "cuda"
        and is_v2
        and re_runner is not None
        and not getattr(re_runner, "_disabled", False)
        and m <= int(re_runner.buckets[-1])
    )

    if dev.type == "cuda":
        st = _get_reanalyze_staging(m, dev)
        t_in_priv, cm_view = st.stage_to_device(raw_wires, m, priv_mat=priv_mat)
        cand_mask_host = np.ascontiguousarray(cm_view, dtype=np.float32)
        if (not use_graph) and is_v2:
            _attach_v2_counts_from_host(t_in_priv, st._host_np, m)
    else:
        arr = decode_wire_contiguous(raw_wires, m, privs=priv_mat, copy=True, int32_indices=False)
        cand_mask_host = arr["cand_mask"]
        t_in_priv = {k: torch.from_numpy(v).to(dev) for k, v in arr.items()}
        if (not use_graph) and is_v2:
            _attach_v2_counts_from_host(t_in_priv, arr, m)

    cand_cnts = (cand_mask_host >= 0.5).sum(axis=1)
    valid_pos = [i for i in range(m) if int(dec_types[i]) == 0 and int(cand_cnts[i]) >= 2]
    if not valid_pos:
        return None, {"reanalyze_n": 0.0, "reanalyze_kl": 0.0, "reanalyze_v_loss": 0.0, "reanalyze_skip_nf": 0.0}

    was_teacher_train = teacher_net.training
    teacher_net.eval()
    try:
        with torch.inference_mode():
            if use_graph:
                t_out = re_runner(t_in_priv, use_priv=True, use_bf16=amp_enabled)
                if (
                    t_out.get("aux") is None
                    and t_out.get("g") is not None
                    and getattr(teacher_net, "priv_proj", None) is not None
                    and getattr(teacher_net, "value_aux", None) is not None
                ):
                    with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        g_t = t_out["g"]
                        priv_emb = teacher_net.priv_proj(t_in_priv["priv_feats"].to(g_t.dtype)).to(g_t.dtype)
                        aux_t = teacher_net.value_aux(torch.cat([g_t, priv_emb], dim=-1))
                else:
                    aux_t = t_out.get("aux")
            else:
                with torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    t_out = teacher_net(t_in_priv, hl_detach=True, use_priv=True, compute_aux=True)
                aux_t = t_out.get("aux")
            root_logits = t_out["logits"].float().cpu().numpy()
            v_pub_base_t = t_out["v_tactical"] if t_out.get("v_tactical") is not None else t_out["v_pub"]
            root_pub_vals = v_pub_base_t.float().cpu().numpy()
            is_factored_c = bool(getattr(teacher_net, "use_factored_combat_critic", False))
            root_res_vals = (
                t_out["v_res"].float().cpu().numpy()
                if ((not is_factored_c) and bool(getattr(teacher_net, "use_combat_res_head", False)) and t_out.get("v_res") is not None)
                else np.zeros_like(root_pub_vals)
            )
            root_pub_search = root_pub_vals + root_res_vals
            root_priv_vals = t_out["value"].float().cpu().numpy()
            aux_pred = aux_t.float().cpu().numpy() if aux_t is not None else np.zeros((m, 2), dtype=np.float32)
            fh_dims_model = int(getattr(getattr(teacher_net, "cfg", None), "fh_dims", 4))
            fh_raw = t_out["fh"].float().cpu().numpy() if t_out.get("fh") is not None else np.zeros((m, 76, fh_dims_model), dtype=np.float32)

        tb = sts_mod.RustIsTreeBatch()
        v_slots = [slots[i] for i in valid_pos]
        v_seeds = [int(seed) * 131 + i * 17 + 3 for i in valid_pos]
        spawn_kw: dict[str, Any] = {
            "kl_beta": float(kl_beta),
            "uncertainty_gate": float(uncertainty_gate),
            "leaf_mode": int(eff_leaf_mode),
            "auto_end_turn": bool(auto_end_turn),
            "enable_dag": bool(enable_dag),
            "max_root_actions": int(max_root_actions),
            "pub_res_at_terminal": bool(getattr(teacher_net, "use_combat_res_head", False)) and (not is_factored_c),
            "unified_vpub_terminal": bool(is_factored_c),
        }
        if float(vpub_rel_dv_eps) > 0.0:
            spawn_kw["vpub_rel_dv_eps"] = float(vpub_rel_dv_eps)
        if float(res_delta_scale) > 0.0:
            spawn_kw["res_delta_scale"] = float(res_delta_scale)
        spawn_is_tree_from_vec(
            tb,
            vec,
            v_slots,
            int(sims),
            v_seeds,
            np.ascontiguousarray(root_logits[valid_pos], dtype=np.float32).tobytes(),
            np.ascontiguousarray(root_pub_search[valid_pos], dtype=np.float32).tobytes(),
            **spawn_kw,
        )
        pi_mat, _, root_qs, sims_exec, gate_skips = run_is_tree_batch_rust_stats(
            tb, teacher_net, dev, max_batch=min(1024, max(64, len(valid_pos) * 8))
        )
    finally:
        if was_teacher_train:
            teacher_net.train()

    keep_local = [
        j
        for j in range(len(valid_pos))
        if (not bool(gate_skips[j]))
        and int(sims_exec[j]) > 0
        and np.all(np.isfinite(pi_mat[j]))
        and float(pi_mat[j].sum()) > 0.5
    ]
    if not keep_local:
        return None, {"reanalyze_n": 0.0, "reanalyze_kl": 0.0, "reanalyze_v_loss": 0.0, "reanalyze_skip_nf": 0.0}

    sel_idx = np.asarray([valid_pos[j] for j in keep_local], dtype=np.int64)
    pi_keep = np.ascontiguousarray(pi_mat[keep_local], dtype=np.float32)
    sel_acts = np.argmax(pi_keep, axis=-1).astype(np.int64)
    logits_sel = root_logits[sel_idx]
    cm_sel = cand_mask_host[sel_idx] >= 0.5
    masked_sel = np.where(cm_sel, logits_sel, -1e9)
    lse = np.log(np.sum(np.exp(masked_sel - np.max(masked_sel, axis=-1, keepdims=True)), axis=-1, keepdims=True)) + np.max(masked_sel, axis=-1, keepdims=True)
    logp_all = masked_sel - lse
    sel_logp = logp_all[np.arange(len(sel_idx)), sel_acts].astype(np.float32)
    kl_per = np.sum(
        np.where(pi_keep > 1e-8, pi_keep * (np.log(np.maximum(pi_keep, 1e-8)) - logp_all), 0.0),
        axis=-1,
    )

    q_arr = np.asarray([float(root_qs[j]) for j in keep_local], dtype=np.float32) - root_res_vals[sel_idx]
    q_valid = np.isfinite(q_arr) & (q_arr >= -0.05) & (q_arr <= 1.55)
    pub_ret_sel = np.where(q_valid, np.clip(q_arr, 0.0, 1.49), np.clip(root_pub_vals[sel_idx], 0.0, 1.49)).astype(np.float32)
    ret_sel = (
        np.clip(root_priv_vals[sel_idx], 0.0, 1.49).astype(np.float32)
        if is_factored_c
        else np.clip(root_priv_vals[sel_idx], -1.49, 3.49).astype(np.float32)
    )

    fh_sel = fh_raw[sel_idx, sel_acts] if fh_raw.ndim == 3 else fh_raw[sel_idx]
    ep = {
        "distill_only": True,
        "is_reanalyze": True,
        "mode": enc_mode,
        "is_win": False,
        "final_hp": float(cur_hps[sel_idx[0]]),
        "final_max_hp": float(cur_max_hps[sel_idx[0]]),
        "final_floor": float(cur_floors[sel_idx[0]]),
        "wires": wire_2d[sel_idx],
        "privs": priv_mat[sel_idx],
        "actions": sel_acts,
        "log_probs": sel_logp,
        "values": root_priv_vals[sel_idx].astype(np.float32),
        "rewards": np.zeros((len(sel_idx),), dtype=np.float32),
        "returns": ret_sel,
        "pub_returns": pub_ret_sel,
        "aux_targets": aux_pred[sel_idx].astype(np.float32),
        "fh_targets": fh_sel.astype(np.float32),
        "acts": np.asarray([int(cur_acts[i]) for i in sel_idx], dtype=np.int32),
        "floors": np.asarray([float(cur_floors[i]) for i in sel_idx], dtype=np.float32),
        "hps": np.asarray([float(cur_hps[i]) for i in sel_idx], dtype=np.float32),
        "max_hps": np.asarray([float(cur_max_hps[i]) for i in sel_idx], dtype=np.float32),
        "tree_pis": pi_keep,
        "has_tree_pi": np.ones((len(sel_idx),), dtype=np.float32),
    }
    stats = {
        "reanalyze_n": float(len(sel_idx)),
        "reanalyze_kl": float(np.mean(np.maximum(kl_per, 0.0))),
        "reanalyze_v_loss": float(np.mean((pub_ret_sel - root_pub_vals[sel_idx]) ** 2)),
        "reanalyze_skip_nf": 0.0,
    }
    return ep, stats
