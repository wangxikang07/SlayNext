"""Paired Fixed-Seed Evaluation: Pure UnifiedNet Policy vs 32-Sim Closed-Loop IS Tree Search."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import assert_engine_matches
from slay_next.models.factory import UnifiedModel, load_unified_checkpoint
from slay_next.models.v2.jagged import V2_COUNTS_KEY, compute_v2_counts_np
from slay_next.search import run_is_tree_batch_rust_stats
from slay_next.training.sys_perf import configure_training_process
from slay_next.training.unified_ppo import (
    PinnedWireStaging,
    UNIFIED_WIRE_BYTES,
    decode_wire_contiguous,
    spawn_is_tree_from_vec,
)


_CANONICAL_BOSSES = (
    "TheGuardian",
    "Hexaghost",
    "SlimeBoss",
    "Champ",
    "BronzeAutomaton",
    "TheCollector",
    "TimeEater",
    "AwakenedOne",
    "Donu",
    "CorruptHeart",
)


def _load_net(ckpt_path: Path, device: torch.device, prefer_ema: bool = True) -> UnifiedModel:
    net, payload = load_unified_checkpoint(ckpt_path, device=device, prefer_ema=prefer_ema)
    net.eval()
    try:
        setattr(net, "_ckpt_provenance_knobs", dict(((payload.get("provenance") or {}).get("knobs") or {})))
    except Exception:
        pass
    return net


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


def _configure_eval_compile(
    net: UnifiedModel,
    device: torch.device,
    compile_mode: str,
) -> dict[str, bool]:
    """Configure optional torch.compile subgraphs and CUDA Graph inference runners for eval."""
    req = str(compile_mode or "auto").strip().lower()
    info = {"compiled": False, "graphs": False}
    if device.type != "cuda" or req == "off":
        return info
    has_triton = importlib.util.find_spec("triton") is not None
    should_compile = (req == "on") or (
        req == "auto" and sys.platform.startswith("linux") and has_triton
    )
    if should_compile and hasattr(net, "enable_compiled_subgraphs"):
        info["compiled"] = bool(net.enable_compiled_subgraphs(mode="default"))
    if hasattr(net, "attach_graph_runners"):
        net.attach_graph_runners(device, policy_buckets=None, infer_buckets=(4, 8, 16, 32, 64))
        info["graphs"] = getattr(net, "_infer_graph_runner", None) is not None
    return info


def select_shop_bundle_kl(
    root_logits: np.ndarray,
    cand_mask: np.ndarray,
    bundle_cands: list[int],
    bundle_vals: np.ndarray,
    leave_cand: int,
    kl_beta: float = 0.15,
) -> int:
    """Wave 3B-1: KL-anchored Shop Knapsack choice matching Java `MacroRouteDriver.handleShop` 1:1."""
    valid_idx = np.flatnonzero(cand_mask >= 0.5)
    if valid_idx.size == 0 or len(bundle_cands) == 0:
        return int(leave_cand)
    sub_l = root_logits[valid_idx].astype(np.float64)
    max_l = float(np.max(sub_l))
    log_z = max_l + float(np.log(max(1e-12, float(np.sum(np.exp(sub_l - max_l))))))
    log_pi_leave = float(root_logits[leave_cand]) - log_z

    best_cand = int(leave_cand)
    best_score = -1e18
    beta = max(0.0, float(kl_beta))
    for b_i, (c_idx, v_post) in enumerate(zip(bundle_cands, bundle_vals)):
        prior_delta = 0.0 if int(c_idx) == int(leave_cand) else (float(root_logits[int(c_idx)]) - log_z - log_pi_leave)
        sc = float(v_post) + beta * prior_delta
        if b_i == 0 or sc > best_score:
            best_score = sc
            best_cand = int(c_idx)
    return best_cand


def apply_map_key_bonus(
    root_logits: np.ndarray,
    cand_mask: np.ndarray,
    act: int,
    has_ruby: bool,
    has_emerald: bool,
    has_sapphire: bool,
    reaches: list[tuple[bool, int, bool]],
    map_key_bonus: float,
) -> int:
    """Wave 3B-2 (Audit M2): Act-level 3-key reachability DP tie-breaker matching Java 1:1.
    `reaches[i] = (can_reach_flame_elite, max_rests_on_path, can_reach_treasure)`.
    """
    k = min(7, len(reaches))
    if k <= 1 or float(map_key_bonus) <= 0.0:
        masked = np.where(cand_mask >= 0.5, root_logits, -1e9)
        return int(np.argmax(masked))
    bonus = np.zeros((k,), dtype=np.float64)
    any_flame = any(bool(r[0]) for r in reaches[:k])
    all_flame = all(bool(r[0]) for r in reaches[:k])
    rest_cnts = [int(r[1]) for r in reaches[:k]]
    any_rest1 = any(c >= 1 for c in rest_cnts)
    all_rest1 = all(c >= 1 for c in rest_cnts)
    any_rest2 = any(c >= 2 for c in rest_cnts)
    all_rest2 = all(c >= 2 for c in rest_cnts)
    kb = float(map_key_bonus)
    if (not has_emerald) and any_flame and (not all_flame):
        w_em = (1.5 * kb) if int(act) == 3 else ((0.5 * kb) if int(act) == 2 else 0.0)
        if w_em > 0.0:
            for i in range(k):
                if reaches[i][0]:
                    bonus[i] += w_em
    if (not has_ruby) and int(act) == 3:
        if any_rest1 and (not all_rest1):
            for i in range(k):
                if rest_cnts[i] >= 1:
                    bonus[i] += kb
        elif any_rest2 and (not all_rest2):
            # All branches reach pre-boss Rest; steer toward >=2 Rest sites so Recall does not forfeit healing/smithing
            for i in range(k):
                if rest_cnts[i] >= 2:
                    bonus[i] += 0.5 * kb
    best_i = 0
    best_s = -1e18
    for i in range(k):
        if cand_mask[i] >= 0.5:
            sc = float(root_logits[i]) + float(bonus[i])
            if sc > best_s:
                best_s = sc
                best_i = i
    return int(best_i)


def _run_arm(
    sts,
    net: UnifiedModel,
    device: torch.device,
    seeds: list[int],
    use_search: bool,
    sims: int,
    max_batch: int,
    kl_beta: float = 0.02,
    uncertainty_gate: float = 0.98,
    ascension_level: int = 0,
    interactive_unified: bool = True,
    leaf_mode: int = 1,
    auto_end_turn: bool = True,
    enable_dag: bool = False,
    scaffold_keys: int = 0,
    hall_sims: int | None = None,
    elite_sims: int | None = None,
    boss_sims: int | None = None,
    max_root_actions: int = 4,
    res_delta_scale: float = 0.0,
    reuse_tree: bool = False,
    reuse_mode: int = 1,
    chunk_size: int = 0,
    shop_beam_width: int = 0,
    shop_kl_beta: float = 0.15,
    map_key_bonus: float = 0.0,
    pub_res_at_terminal: bool = False,
    unified_vpub_terminal: bool = False,
    vpub_rel_dv_eps: float = 0.0,
    gate_temp: float = 1.0,
) -> dict[str, object]:
    n_seeds = len(seeds)
    floors: list[int] = []
    wins = 0
    heart_wins = 0
    act1 = 0
    act2 = 0
    act3 = 0
    act4 = 0
    ruby_cnt = 0
    emerald_cnt = 0
    sapphire_cnt = 0
    all_keys_cnt = 0
    death_by_act: dict[str, int] = {}
    death_by_boss: dict[str, int] = {}
    death_by_room: dict[str, int] = {}
    combat_decisions = 0
    gate_skips = 0
    total_sims = 0
    reuse_hits = 0
    shop_overrides = 0
    map_overrides = 0
    combat_search_sec = 0.0

    net.eval()
    amp_enabled = device.type == "cuda"
    infer_runner = (
        getattr(net, "_infer_graph_runner", None)
        if (amp_enabled and not net.training)
        else None
    )
    is_v2 = getattr(net, "arch_version", "v1") == "v2"
    if int(chunk_size) > 0:
        chunk_sz = min(n_seeds, int(chunk_size))
    elif use_search:
        # On CUDA, process up to 256 runs in one parallel wave so GPU utilization stays high
        # instead of serializing 100-200 seeds into small 32-run tail-starved chunks.
        chunk_sz = min(n_seeds, 256 if amp_enabled else 32)
    else:
        chunk_sz = max(1, n_seeds)
    staging = PinnedWireStaging(chunk_sz, device, include_priv=False) if amp_enabled else None
    shop_staging = (
        PinnedWireStaging(min(512, max(64, chunk_sz)), device, include_priv=False)
        if (amp_enabled and use_search and int(shop_beam_width) > 0)
        else None
    )
    if amp_enabled:
        batch_tree_lim = min(2048, max(512, int(max_batch) * chunk_sz)) if int(max_batch) <= 16 else max(256, int(max_batch))
    else:
        batch_tree_lim = max(128, int(max_batch) * chunk_sz) if int(max_batch) <= 16 else max(64, int(max_batch))

    for c_start in range(0, n_seeds, chunk_sz):
        chunk_seeds = [int(s) for s in seeds[c_start : c_start + chunk_sz]]
        m = len(chunk_seeds)
        vec = sts.RustVecUnifiedEnv.from_seeds(
            chunk_seeds,
            scaffold_keys=int(scaffold_keys),
            ascension_level=int(ascension_level),
            interactive_unified=bool(interactive_unified),
        )
        has_slot_details = hasattr(vec, "slot_details")
        active_slots = list(range(m))
        steps = [0] * m
        last_boss = [""] * m
        last_room = ["Unknown"] * m
        has_r = [False] * m
        has_e = [False] * m
        has_s = [False] * m
        tb = sts.RustIsTreeBatch() if use_search else None

        while active_slots:
            wire_buf, _, dec_types, _, _, _, _, _ = vec.encode_active_batch(active_slots, 1)
            n_act = len(active_slots)
            use_graph_root = bool(
                infer_runner is not None
                and not getattr(infer_runner, "_disabled", False)
                and n_act <= int(infer_runner.buckets[-1])
            )
            if staging is not None:
                t_in, cm_view = staging.stage_to_device(wire_buf, n_act, priv_mat=None)
                ti_host = staging._host_np["tok_ints"][:n_act]
                tf_host = staging._host_np["tok_feats"][:n_act]
                # Wave 3 Audit C1: copy root cand_mask BEFORE any Shop/Search staging can touch host buffers
                cm_root = cm_view.copy() if (use_search and (int(shop_beam_width) > 0 or float(map_key_bonus) > 0.0)) else None
                if (not use_graph_root) and is_v2:
                    _attach_v2_counts_from_host(t_in, staging._host_np, n_act)
            else:
                arr = decode_wire_contiguous(wire_buf, n_act, privs=None, copy=True, int32_indices=False)
                ti_host = arr["tok_ints"]
                tf_host = arr["tok_feats"]
                cm_root = arr["cand_mask"]
                t_in = {k: torch.from_numpy(v).to(device) for k, v in arr.items() if k != "priv_feats"}
                if (not use_graph_root) and is_v2:
                    _attach_v2_counts_from_host(t_in, arr, n_act)

            if not has_slot_details:
                for b_i, s_i in enumerate(active_slots):
                    dt_v = int(dec_types[b_i])
                    b_idx = int(ti_host[b_i, 0, 1]) - 740
                    if 0 <= b_idx < len(_CANONICAL_BOSSES):
                        last_boss[s_i] = _CANONICAL_BOSSES[b_idx]
                    if dt_v in (0, 8):
                        m_flags = ti_host[b_i, 12:17, 3]
                        if int(m_flags.max()) >= 2:
                            last_room[s_i] = "Boss"
                        elif int(m_flags.max()) == 1:
                            last_room[s_i] = "Elite"
                        else:
                            last_room[s_i] = "Monster"
                    else:
                        tf0 = tf_host[b_i, 0]
                        has_r[s_i] = bool(tf0[29] >= 0.5)
                        has_e[s_i] = bool(tf0[30] >= 0.5)
                        has_s[s_i] = bool(tf0[31] >= 0.5)
                        last_room[s_i] = "Macro"

            if use_graph_root:
                with torch.inference_mode():
                    out = infer_runner(t_in, use_priv=False, use_bf16=amp_enabled)
                    logits_t = out["logits"].float()
                    greedy_acts = logits_t.argmax(dim=-1).tolist()
                    if use_search:
                        root_logits_np = logits_t.cpu().numpy()
                        root_vals_np = out["value"].float().cpu().numpy()
            else:
                with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    out = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
                    logits_t = out["logits"].float()
                    greedy_acts = logits_t.argmax(dim=-1).tolist()
                    if use_search:
                        root_logits_np = logits_t.cpu().numpy()
                        root_vals_np = out["value"].float().cpu().numpy()

            actions_out = [int(a) for a in greedy_acts]
            if use_search and int(shop_beam_width) > 0 and hasattr(vec, "enumerate_shop_bundles_for_slots"):
                s_pos = [pos for pos, dt in enumerate(dec_types) if int(dt) == 3]
                if s_pos:
                    s_slots = [active_slots[pos] for pos in s_pos]
                    raw_b, b_cnts, b_cands = vec.enumerate_shop_bundles_for_slots(
                        s_slots, int(shop_beam_width), 4
                    )
                    n_b = len(b_cands)
                    if n_b > 0:
                        b_vals_chunks: list[np.ndarray] = []
                        mv_b = memoryview(raw_b)
                        for b0 in range(0, n_b, batch_tree_lim):
                            b1 = min(n_b, b0 + batch_tree_lim)
                            bc = b1 - b0
                            sub_mv = mv_b[b0 * UNIFIED_WIRE_BYTES : b1 * UNIFIED_WIRE_BYTES]
                            use_graph_shop = bool(
                                infer_runner is not None
                                and not getattr(infer_runner, "_disabled", False)
                                and bc <= int(infer_runner.buckets[-1])
                            )
                            if shop_staging is not None:
                                bt_in, _ = shop_staging.stage_to_device(sub_mv, bc, priv_mat=None)
                                if (not use_graph_shop) and is_v2:
                                    _attach_v2_counts_from_host(bt_in, shop_staging._host_np, bc)
                            else:
                                ba = decode_wire_contiguous(sub_mv, bc, privs=None, copy=True, int32_indices=False)
                                bt_in = {k: torch.from_numpy(v).to(device) for k, v in ba.items() if k != "priv_feats"}
                                if (not use_graph_shop) and is_v2:
                                    _attach_v2_counts_from_host(bt_in, ba, bc)
                            if use_graph_shop:
                                with torch.inference_mode():
                                    b_vals_chunks.append(
                                        infer_runner(bt_in, use_priv=False, use_bf16=amp_enabled)["value"].float().cpu().numpy()
                                    )
                            else:
                                with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                                    b_vals_chunks.append(
                                        net(bt_in, hl_detach=True, use_priv=False, compute_aux=False)["value"].float().cpu().numpy()
                                    )
                        b_vals = np.concatenate(b_vals_chunks, axis=0) if len(b_vals_chunks) > 1 else b_vals_chunks[0]
                        assert cm_root is not None
                        off_b = 0
                        for pos, cnt_b in zip(s_pos, b_cnts):
                            if cnt_b > 1:
                                c_slice = b_cands[off_b : off_b + cnt_b]
                                v_slice = b_vals[off_b : off_b + cnt_b]
                                # Bundle 0 is always LEAVE (99) per shop_search::enumerate_shop_bundles
                                picked = select_shop_bundle_kl(
                                    root_logits_np[pos],
                                    cm_root[pos],
                                    c_slice,
                                    v_slice,
                                    c_slice[0],
                                    kl_beta=float(shop_kl_beta),
                                )
                                if picked != actions_out[pos]:
                                    shop_overrides += 1
                                actions_out[pos] = picked
                            off_b += cnt_b

            if use_search and float(map_key_bonus) > 0.0 and hasattr(vec, "map_key_reach_for_slots"):
                m_pos = [pos for pos, dt in enumerate(dec_types) if int(dt) == 1]
                if m_pos:
                    m_slots = [active_slots[pos] for pos in m_pos]
                    m_info = vec.map_key_reach_for_slots(m_slots)
                    assert cm_root is not None
                    for pos, (m_act, hr, he, hs, reaches) in zip(m_pos, m_info):
                        if len(reaches) > 1:
                            picked = apply_map_key_bonus(
                                root_logits_np[pos],
                                cm_root[pos],
                                int(m_act),
                                bool(hr),
                                bool(he),
                                bool(hs),
                                reaches,
                                float(map_key_bonus),
                            )
                            if picked != actions_out[pos]:
                                map_overrides += 1
                            actions_out[pos] = picked
            if use_search and tb is not None:
                c_pos = [pos for pos, dt in enumerate(dec_types) if int(dt) == 0]
                if c_pos:
                    t0 = time.perf_counter()
                    c_slots = [active_slots[pos] for pos in c_pos]
                    c_seeds = [int(chunk_seeds[s_i] * 10007 + steps[s_i] + 1) for s_i in c_slots]
                    if int(leaf_mode) == 0:
                        w0, _, _, _, _, _, _, _ = vec.encode_active_batch(c_slots, 0)
                        n_c = len(c_slots)
                        use_graph_m0 = bool(
                            infer_runner is not None
                            and not getattr(infer_runner, "_disabled", False)
                            and n_c <= int(infer_runner.buckets[-1])
                        )
                        if staging is not None:
                            t0_in, _ = staging.stage_to_device(w0, n_c, priv_mat=None)
                            if (not use_graph_m0) and is_v2:
                                _attach_v2_counts_from_host(t0_in, staging._host_np, n_c)
                        else:
                            a0 = decode_wire_contiguous(w0, n_c, privs=None, copy=True, int32_indices=False)
                            t0_in = {k: torch.from_numpy(v).to(device) for k, v in a0.items() if k != "priv_feats"}
                            if (not use_graph_m0) and is_v2:
                                _attach_v2_counts_from_host(t0_in, a0, n_c)
                        if use_graph_m0:
                            with torch.inference_mode():
                                root_vals_c = infer_runner(t0_in, use_priv=False, use_bf16=amp_enabled)["value"].float().cpu().numpy()
                        else:
                            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                                root_vals_c = net(t0_in, hl_detach=True, use_priv=False, compute_aux=False)["value"].float().cpu().numpy()
                    else:
                        root_vals_c = root_vals_np[c_pos]
                    tb.clear()
                    spawn_kw: dict[str, object] = {
                        "kl_beta": float(kl_beta),
                        "uncertainty_gate": float(uncertainty_gate),
                        "leaf_mode": int(leaf_mode),
                        "auto_end_turn": bool(auto_end_turn),
                        "enable_dag": bool(enable_dag),
                        "max_root_actions": int(max_root_actions),
                    }
                    if hall_sims is not None:
                        spawn_kw["hall_sims"] = int(hall_sims)
                    if elite_sims is not None:
                        spawn_kw["elite_sims"] = int(elite_sims)
                    if boss_sims is not None:
                        spawn_kw["boss_sims"] = int(boss_sims)
                    if float(res_delta_scale) > 0.0:
                        spawn_kw["res_delta_scale"] = float(res_delta_scale)
                    if bool(reuse_tree):
                        spawn_kw["reuse_tree"] = True
                        spawn_kw["reuse_mode"] = int(reuse_mode)
                    if bool(pub_res_at_terminal) and not bool(unified_vpub_terminal):
                        spawn_kw["pub_res_at_terminal"] = True
                    if bool(unified_vpub_terminal):
                        spawn_kw["unified_vpub_terminal"] = True
                    if float(vpub_rel_dv_eps) > 0.0:
                        spawn_kw["vpub_rel_dv_eps"] = float(vpub_rel_dv_eps)
                    if float(gate_temp) != 1.0:
                        spawn_kw["gate_temp"] = float(gate_temp)
                    spawn_is_tree_from_vec(
                        tb,
                        vec,
                        c_slots,
                        int(sims),
                        c_seeds,
                        np.ascontiguousarray(root_logits_np[c_pos], dtype=np.float32).tobytes(),
                        np.ascontiguousarray(root_vals_c, dtype=np.float32).tobytes(),
                        **spawn_kw,
                    )
                    if bool(reuse_tree) and hasattr(tb, "last_reuse_hits"):
                        reuse_hits += int(tb.last_reuse_hits())
                    _, best_acts, _, sims_exec, gate_skips_b = run_is_tree_batch_rust_stats(
                        tb, net, device, max_batch=batch_tree_lim
                    )
                    combat_search_sec += time.perf_counter() - t0
                    for pos, b_act, s_ex, g_sk in zip(c_pos, best_acts, sims_exec, gate_skips_b):
                        actions_out[pos] = int(b_act)
                        combat_decisions += 1
                        if g_sk:
                            gate_skips += 1
                        total_sims += int(s_ex)
            else:
                combat_decisions += sum(1 for dt in dec_types if int(dt) == 0)

            run_overs, _, _, _ = vec.step_active_batch(active_slots, actions_out)
            next_active: list[int] = []
            for s_i, r_ov in zip(active_slots, run_overs):
                steps[s_i] += 1
                if not r_ov and steps[s_i] < 2500:
                    next_active.append(s_i)
            active_slots = next_active

        if hasattr(vec, "slot_details"):
            details = vec.slot_details()
            for s_i, row in enumerate(details):
                a, fl, _is_over, won, kr, ke, ks, boss_or_enc, rtype = row
                floors.append(int(fl))
                if a >= 2 or fl > 16 or won:
                    act1 += 1
                if a >= 3 or fl > 33 or won:
                    act2 += 1
                if a >= 4 or fl > 50 or won:
                    act3 += 1
                if a >= 4:
                    act4 += 1
                if kr:
                    ruby_cnt += 1
                if ke:
                    emerald_cnt += 1
                if ks:
                    sapphire_cnt += 1
                if kr and ke and ks:
                    all_keys_cnt += 1
                if won:
                    wins += 1
                    if a >= 4:
                        heart_wins += 1
                else:
                    ak = f"act{int(a)}"
                    death_by_act[ak] = death_by_act.get(ak, 0) + 1
                    rt = str(rtype or last_room[s_i])
                    death_by_room[rt] = death_by_room.get(rt, 0) + 1
                    if rt == "Boss":
                        bn = str(boss_or_enc or last_boss[s_i] or "Unknown")
                        death_by_boss[bn] = death_by_boss.get(bn, 0) + 1
        else:
            for s_i, (a, fl, _is_over, won) in enumerate(vec.slot_outcomes()):
                floors.append(int(fl))
                if a >= 2 or fl > 16 or won:
                    act1 += 1
                if a >= 3 or fl > 33 or won:
                    act2 += 1
                if a >= 4 or fl > 50 or won:
                    act3 += 1
                if a >= 4:
                    act4 += 1
                kr, ke, ks = has_r[s_i], has_e[s_i], has_s[s_i]
                if kr:
                    ruby_cnt += 1
                if ke:
                    emerald_cnt += 1
                if ks:
                    sapphire_cnt += 1
                if kr and ke and ks:
                    all_keys_cnt += 1
                if won:
                    wins += 1
                    if a >= 4:
                        heart_wins += 1
                else:
                    ak = f"act{int(a)}"
                    death_by_act[ak] = death_by_act.get(ak, 0) + 1
                    rt = last_room[s_i]
                    death_by_room[rt] = death_by_room.get(rt, 0) + 1
                    if rt == "Boss":
                        bn = last_boss[s_i] or "Unknown"
                        death_by_boss[bn] = death_by_boss.get(bn, 0) + 1

    n = float(max(1, n_seeds))
    cd = float(max(1, combat_decisions))
    return {
        "avg_floor": float(np.mean(floors)),
        "max_floor": float(np.max(floors)),
        "act1_clear": float(act1) / n,
        "act2_clear": float(act2) / n,
        "act3_clear": float(act3) / n,
        "act4_reach": float(act4) / n,
        "win_rate": float(wins) / n,
        "heart_wins": int(heart_wins),
        "heart_win_rate": float(heart_wins) / n,
        "key_rates": {
            "ruby": float(ruby_cnt) / n,
            "emerald": float(emerald_cnt) / n,
            "sapphire": float(sapphire_cnt) / n,
            "all_three": float(all_keys_cnt) / n,
        },
        "death_by_act": dict(sorted(death_by_act.items())),
        "death_by_boss": dict(sorted(death_by_boss.items(), key=lambda kv: (-kv[1], kv[0]))),
        "death_by_room": dict(sorted(death_by_room.items(), key=lambda kv: (-kv[1], kv[0]))),
        "combat_decisions": float(combat_decisions),
        "gate_skip_rate": float(gate_skips) / cd,
        "avg_sims": float(total_sims) / cd,
        "reuse_hits": int(reuse_hits),
        "reuse_hit_rate": float(reuse_hits) / cd,
        "shop_overrides": int(shop_overrides),
        "map_overrides": int(map_overrides),
        "ms_per_decision": (1000.0 * combat_search_sec / cd) if use_search else 0.0,
        "floors": [int(x) for x in floors],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Evaluate Closed-Loop Value-Head IS Tree Search")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to UnifiedNet checkpoint (.pt)")
    ap.add_argument("--seeds", type=int, default=10, help="Number of fixed seeds to evaluate")
    ap.add_argument("--seed-base", type=int, default=202611, help="First seed")
    ap.add_argument("--seed-offset", type=int, default=0, help="Start offset into --seeds-file (or added to --seed-base)")
    ap.add_argument("--seeds-file", type=str, default="", help="Optional JSON seed panel (sliced by --seed-offset and --seeds)")
    ap.add_argument("--sims", type=int, default=32, help="IS-Tree simulation budget per combat turn")
    ap.add_argument("--hall-sims", type=int, default=None, help="Optional IS-Tree sims override for normal hallway fights")
    ap.add_argument("--elite-sims", type=int, default=None, help="Optional IS-Tree sims override for Elite fights")
    ap.add_argument("--boss-sims", type=int, default=None, help="Optional IS-Tree sims override for Boss fights")
    ap.add_argument("--max-root-actions", type=int, default=4, help="Max root candidate actions considered by Sequential Halving")
    ap.add_argument("--scaffold-keys", type=int, default=0, help="Grant 0..3 keys at run start (3=guaranteed Act 4 entry after Act 3 Boss)")
    ap.add_argument("--max-batch", type=int, default=8, help="Max leaf batch size")
    ap.add_argument("--kl-beta", type=float, default=0.02, help="KL root regularization weight")
    ap.add_argument("--uncertainty-gate", type=float, default=0.98, help="Root confidence skip threshold")
    ap.add_argument("--no-ema", action="store_true", help="Load online model_state_dict instead of EMA weights")
    ap.add_argument("--ascension", type=int, default=0, help="Ascension level 0..20")
    ap.add_argument("--no-interactive-unified", action="store_true", help="Disable interactive Neow/DeckSelect/CombatSelect")
    ap.add_argument("--leaf-mode", type=int, default=1, choices=[0, 1], help="IS-Tree leaf encoding mode (0=practice [0,1.25], 1=full-run)")
    ap.add_argument("--auto-end-turn", dest="auto_end_turn", action="store_true", default=True, help="Fast-forward forced single-action EndTurn inside IS-Tree (default: on)")
    ap.add_argument("--no-auto-end-turn", dest="auto_end_turn", action="store_false", help="Disable fast-forwarding forced single-action EndTurn inside IS-Tree")
    ap.add_argument("--enable-dag", action="store_true", help="Enable session-global PublicSig DAG transposition table")
    ap.add_argument("--res-delta-scale", type=float, default=0.0, help="Wave 1B resource-delta scale (0.0=off)")
    ap.add_argument("--reuse-tree", action="store_true", help="Wave 1C intra-turn subtree persistence / re-rooting")
    ap.add_argument("--reuse-mode", type=int, default=1, choices=[0, 1, 2], help="Subtree reuse mode when --reuse-tree: 1=legacy_carry, 2=struct_only (zeroes root/node Q stats)")
    ap.add_argument("--skip-pure", action="store_true", help="Skip pure arm (only run IS-Tree arm)")
    ap.add_argument("--chunk-size", type=int, default=0, help="Parallel run wave size (0=auto: 256 on CUDA, 32 on CPU)")
    ap.add_argument("--shop-beam-width", type=int, default=0, help="Wave 3B-1: KL-anchored Shop Knapsack beam width (0=off)")
    ap.add_argument("--shop-kl-beta", type=float, default=0.15, help="Wave 3B-1: KL prior anchor weight for Shop Knapsack")
    ap.add_argument("--map-key-bonus", type=float, default=0.0, help="Wave 3B-2: Act-level 3-key reachability DP logit tie-break bonus (0=off)")
    ap.add_argument("--no-pub-res-at-terminal", action="store_true", help="Disable V_res residual evaluation at won combat terminals")
    ap.add_argument("--vpub-rel-dv-eps", type=float, default=None, help="Override Route A relative dv floor eps (default: auto from checkpoint provenance, else 0.0)")
    ap.add_argument("--gate-temp", type=float, default=1.0, help="Wave B: Soft uncertainty-gate temperature scale for IS-Tree")
    ap.add_argument("--compile", type=str, default="auto", choices=["off", "auto", "on"], help="Enable torch.compile subgraphs & CUDA Graph inference runners on CUDA")
    ap.add_argument("--dump", type=str, default="", help="Optional JSON dump path for paired statistics")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return ap


def main(argv: list[str] | None = None) -> int:
    assert_engine_matches("eval_is_tree")
    import sts_rust_engine as sts  # noqa: E402
    configure_training_process(affinity="auto", boost_priority=True, disable_eco_qos=True)

    ap = build_arg_parser()
    args = ap.parse_args(argv)

    ckpt_path = Path(args.ckpt)
    device = torch.device(args.device)
    net = _load_net(ckpt_path, device, prefer_ema=not args.no_ema)
    _configure_eval_compile(net, device, args.compile)
    saved_knobs = getattr(net, "_ckpt_provenance_knobs", None) or {}
    eff_vpub_rel_dv_eps = (
        float(args.vpub_rel_dv_eps)
        if args.vpub_rel_dv_eps is not None
        else float(saved_knobs.get("vpub_rel_dv_eps", 0.0) or 0.0)
    )
    if eff_vpub_rel_dv_eps < 0.0 or eff_vpub_rel_dv_eps > 2.0:
        raise ValueError(f"vpub_rel_dv_eps must be in [0.0, 2.0], got {eff_vpub_rel_dv_eps}")
    seed_offset = int(args.seed_offset)
    if seed_offset < 0:
        raise ValueError(f"--seed-offset must be >= 0, got {seed_offset}")
    if args.seeds_file:
        panel_obj = json.loads(Path(args.seeds_file).read_text(encoding="utf-8"))
        raw_seeds = panel_obj["seeds"] if isinstance(panel_obj, dict) else panel_obj
        n_req = int(args.seeds)
        if seed_offset + n_req > len(raw_seeds):
            raise ValueError(
                f"--seed-offset ({seed_offset}) + --seeds ({n_req}) = {seed_offset + n_req} "
                f"exceeds seeds file length {len(raw_seeds)}"
            )
        seeds = [int(s) for s in raw_seeds[seed_offset : seed_offset + n_req]]
    else:
        seeds = [args.seed_base + seed_offset + i for i in range(args.seeds)]
    inter_u = not bool(args.no_interactive_unified)

    pure = None
    if not args.skip_pure:
        pure = _run_arm(
            sts, net, device, seeds,
            use_search=False, sims=0, max_batch=args.max_batch,
            kl_beta=args.kl_beta, uncertainty_gate=args.uncertainty_gate,
            ascension_level=int(args.ascension), interactive_unified=inter_u,
            scaffold_keys=int(args.scaffold_keys),
            chunk_size=int(args.chunk_size),
        )
    eff_unified_vpub_term = bool(getattr(net, "use_factored_combat_critic", False))
    eff_pub_res_term = (
        bool(getattr(net, "use_combat_res_head", False))
        and (not bool(args.no_pub_res_at_terminal))
        and (not eff_unified_vpub_term)
    )
    tree = _run_arm(
        sts, net, device, seeds,
        use_search=True, sims=args.sims, max_batch=args.max_batch,
        kl_beta=args.kl_beta, uncertainty_gate=args.uncertainty_gate,
        ascension_level=int(args.ascension), interactive_unified=inter_u,
        leaf_mode=int(args.leaf_mode),
        auto_end_turn=bool(args.auto_end_turn),
        enable_dag=bool(args.enable_dag),
        scaffold_keys=int(args.scaffold_keys),
        hall_sims=args.hall_sims,
        elite_sims=args.elite_sims,
        boss_sims=args.boss_sims,
        max_root_actions=int(args.max_root_actions),
        res_delta_scale=float(args.res_delta_scale),
        reuse_tree=bool(args.reuse_tree),
        reuse_mode=int(args.reuse_mode),
        chunk_size=int(args.chunk_size),
        shop_beam_width=int(args.shop_beam_width),
        shop_kl_beta=float(args.shop_kl_beta),
        map_key_bonus=float(args.map_key_bonus),
        pub_res_at_terminal=eff_pub_res_term,
        unified_vpub_terminal=eff_unified_vpub_term,
        vpub_rel_dv_eps=eff_vpub_rel_dv_eps,
        gate_temp=float(args.gate_temp),
    )

    print("============================================================")
    print(
        f"[IS-TREE EVAL] ckpt={ckpt_path} seeds={len(seeds)} offset={seed_offset} asc={args.ascension} sims={args.sims} "
        f"(hall={args.hall_sims},elite={args.elite_sims},boss={args.boss_sims},root={args.max_root_actions}) "
        f"keys={args.scaffold_keys} device={device} leaf_mode={args.leaf_mode} "
        f"auto_end_turn={int(args.auto_end_turn)} dag={int(args.enable_dag)} "
        f"res_scale={args.res_delta_scale:.2f} vpub_eps={eff_vpub_rel_dv_eps:.2f} reuse={int(args.reuse_tree)}(m{int(args.reuse_mode)}) "
        f"shop_beam={int(args.shop_beam_width)} shop_kl={args.shop_kl_beta:.2f} map_kb={args.map_key_bonus:.2f}"
    )
    if pure is not None:
        print(
            f"  PURE    | avg_floor={pure['avg_floor']:.2f} max={pure['max_floor']:.0f} "
            f"act1={pure['act1_clear']:.2f} act2={pure['act2_clear']:.2f} act3={pure['act3_clear']:.2f} "
            f"win={pure['win_rate']:.2f} hrt={pure['heart_wins']}"
        )
    print(
        f"  IS-TREE | avg_floor={tree['avg_floor']:.2f} max={tree['max_floor']:.0f} "
        f"act1={tree['act1_clear']:.2f} act2={tree['act2_clear']:.2f} act3={tree['act3_clear']:.2f} "
        f"win={tree['win_rate']:.2f} hrt={tree['heart_wins']} | gate_skip={tree['gate_skip_rate']*100:.1f}% "
        f"avg_sims={tree['avg_sims']:.2f} reuse={tree['reuse_hit_rate']*100:.1f}% "
        f"shop_ov={tree['shop_overrides']} map_ov={tree['map_overrides']} ms/dec={tree['ms_per_decision']:.2f}"
    )
    if tree.get("death_by_boss"):
        print(f"  BOSS DEATHS (IS-TREE): {tree['death_by_boss']}")
    if pure is not None:
        diffs = np.asarray(tree["floors"], dtype=np.float64) - np.asarray(pure["floors"], dtype=np.float64)
        se = float(diffs.std(ddof=1) / np.sqrt(max(1, len(diffs)))) if len(diffs) > 1 else 0.0
        wins_p = int((diffs > 0).sum())
        loss_p = int((diffs < 0).sum())
        ties_p = int((diffs == 0).sum())
        print(f"  DELTA   | dFloor={float(diffs.mean()):+.2f} +/- {se:.2f} (W/L/T={wins_p}/{loss_p}/{ties_p})")
    print("============================================================")
    if args.dump:
        p_out = Path(args.dump)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        with open(p_out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "ckpt": str(ckpt_path),
                    "seeds": seeds,
                    "seed_offset": seed_offset,
                    "ascension": int(args.ascension),
                    "scaffold_keys": int(args.scaffold_keys),
                    "sims": int(args.sims),
                    "hall_sims": args.hall_sims,
                    "elite_sims": args.elite_sims,
                    "boss_sims": args.boss_sims,
                    "max_root_actions": int(args.max_root_actions),
                    "kl_beta": float(args.kl_beta),
                    "uncertainty_gate": float(args.uncertainty_gate),
                    "leaf_mode": int(args.leaf_mode),
                    "auto_end_turn": bool(args.auto_end_turn),
                    "enable_dag": bool(args.enable_dag),
                    "res_delta_scale": float(args.res_delta_scale),
                    "reuse_tree": bool(args.reuse_tree),
                    "reuse_mode": int(args.reuse_mode),
                    "shop_beam_width": int(args.shop_beam_width),
                    "shop_kl_beta": float(args.shop_kl_beta),
                    "map_key_bonus": float(args.map_key_bonus),
                    "gate_temp": float(args.gate_temp),
                    "unified_vpub_terminal": bool(eff_unified_vpub_term),
                    "vpub_rel_dv_eps": float(eff_vpub_rel_dv_eps),
                    "no_ema": bool(args.no_ema),
                    "pure": pure,
                    "tree": tree,
                },
                fh,
                indent=2,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
