"""Read-only diagnostic measuring V_priv vs V_pub interface gaps and fight-boundary continuity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import SIM_VERSION, assert_engine_matches
from slay_next.models.factory import UnifiedModel, load_unified_checkpoint
from slay_next.models.unified_net import PRIV_DIM
from slay_next.training.unified_ppo import (
    UNIFIED_WIRE_BYTES,
    FightEndCenter,
    PinnedWireStaging,
    UnifiedRewardConfig,
    compute_dual_chain_gae,
    compute_fight_spans,
    compute_full_run_step_reward,
    decode_wire_contiguous,
)


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return float("nan")
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx < 1e-8 or sy < 1e-8:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _explained_var(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return float("nan")
    var_y = float(np.var(y_true))
    if var_y < 1e-8:
        return float("nan")
    return float(1.0 - np.var(y_true - y_pred) / var_y)


def _load_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    prefer_ema: bool = True,
) -> tuple[UnifiedModel, FightEndCenter | None, UnifiedRewardConfig, dict[str, Any]]:
    net, payload = load_unified_checkpoint(ckpt_path, device=device, prefer_ema=prefer_ema)
    net.eval()

    fc: FightEndCenter | None = None
    fc_state = payload.get("fight_center")
    if isinstance(fc_state, dict):
        fc = FightEndCenter()
        fc.load_state_dict(fc_state)

    rcfg_dict = payload.get("reward_config")
    if isinstance(rcfg_dict, dict):
        rcfg = UnifiedRewardConfig(**{k: v for k, v in rcfg_dict.items() if k in UnifiedRewardConfig.__dataclass_fields__})
    else:
        knobs = (payload.get("provenance") or {}).get("knobs") or {}
        rcfg_kw = {k: knobs[k] for k in UnifiedRewardConfig.__dataclass_fields__ if k in knobs}
        rcfg = UnifiedRewardConfig(**rcfg_kw)
    return net, fc, rcfg, payload


def collect_episodes_and_values(
    sts: Any,
    net: UnifiedModel,
    reward_cfg: UnifiedRewardConfig,
    device: torch.device,
    *,
    games: int = 500,
    batch_envs: int = 100,
    seed_base: int = 202901,
    ascension: int = 0,
    scaffold_keys: int = 0,
    use_bf16: bool = True,
) -> list[dict[str, Any]]:
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    episodes: list[dict[str, Any]] = []
    seed_cursor = int(seed_base)
    remaining = int(games)
    while remaining > 0:
        b = min(int(batch_envs), remaining)
        seeds = [seed_cursor + i for i in range(b)]
        seed_cursor += b
        remaining -= b

        vec = sts.RustVecUnifiedEnv.from_seeds(
            seeds,
            scaffold_keys=int(scaffold_keys),
            ascension_level=int(ascension),
            interactive_unified=True,
        )
        staging = PinnedWireStaging(b, device, include_priv=True) if device.type == "cuda" else None
        done = [False] * b
        steps = [0] * b
        prev_act = [1] * b
        prev_floor = [0] * b
        last_b_won = [False] * b
        battle_seq = [0] * b
        kr_state = [False] * b
        ke_state = [False] * b
        ks_state = [False] * b
        keys_init = [False] * b

        ep_wires: list[list[np.ndarray]] = [[] for _ in range(b)]
        ep_privs: list[list[np.ndarray]] = [[] for _ in range(b)]
        ep_decs: list[list[int]] = [[] for _ in range(b)]
        ep_acts_chosen: list[list[int]] = [[] for _ in range(b)]
        ep_rews: list[list[float]] = [[] for _ in range(b)]
        ep_v_priv: list[list[float]] = [[] for _ in range(b)]
        ep_v_pub: list[list[float]] = [[] for _ in range(b)]
        ep_v_tac: list[list[float]] = [[] for _ in range(b)]
        ep_v_res: list[list[float]] = [[] for _ in range(b)]
        ep_acts: list[list[int]] = [[] for _ in range(b)]
        ep_floors: list[list[float]] = [[] for _ in range(b)]
        ep_hps: list[list[float]] = [[] for _ in range(b)]
        ep_mhps: list[list[float]] = [[] for _ in range(b)]
        ep_bids: list[list[int]] = [[] for _ in range(b)]
        ep_rtypes: list[list[str]] = [[] for _ in range(b)]
        final_hp = [0.0] * b
        final_mhp = [1.0] * b
        final_floor = [0.0] * b
        final_win = [False] * b
        final_act = [1] * b

        while not all(done):
            if staging is not None and hasattr(vec, "encode_batch_into_ptr"):
                batch_t, _, wire_2d, priv_mat, metas = staging.encode_vec_to_device(vec, b, 1)
                dec_types, _modes, cur_acts, cur_floors, cur_hps, cur_max_hps = metas
                tf_host = staging._host_np["tok_feats"]
            else:
                wire_buf, priv_flat, dec_types, _modes, cur_acts, cur_floors, cur_hps, cur_max_hps = vec.encode_batch(1)
                priv_mat = np.asarray(priv_flat, dtype=np.float32).reshape(b, PRIV_DIM)
                wire_2d = np.frombuffer(memoryview(wire_buf), dtype=np.uint8).reshape(b, UNIFIED_WIRE_BYTES)
                if staging is not None:
                    batch_t, _ = staging.stage_to_device(wire_buf, b, priv_mat=priv_mat)
                    tf_host = staging._host_np["tok_feats"]
                else:
                    arr = decode_wire_contiguous(wire_buf, b, privs=priv_mat, copy=True)
                    batch_t = {k: torch.from_numpy(v).to(device) for k, v in arr.items()}
                    tf_host = arr["tok_feats"]

            rust_bids = vec.slot_battle_ids() if hasattr(vec, "slot_battle_ids") else None
            slot_det = vec.slot_details() if hasattr(vec, "slot_details") else None
            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = net(batch_t, hl_detach=True, use_priv=True, compute_aux=True)
                acts_list = out["logits"].argmax(dim=-1).tolist()
                vp_list = out["v_priv"].float().cpu().tolist()
                vtac_list = out["v_tactical"].float().cpu().tolist()
                vres_list = out["v_res"].float().cpu().tolist()
                vpub_list = out["v_pub"].float().cpu().tolist()

            for i in range(b):
                if done[i]:
                    continue
                dt = int(dec_types[i])
                prev_act[i] = int(cur_acts[i])
                prev_floor[i] = int(cur_floors[i])
                if dt not in (0, 8):
                    tf0 = tf_host[i, 0]
                    kr = bool(tf0[29] >= 0.5)
                    ke = bool(tf0[30] >= 0.5)
                    ks = bool(tf0[31] >= 0.5)
                    if not keys_init[i]:
                        kr_state[i], ke_state[i], ks_state[i] = kr, ke, ks
                        keys_init[i] = True
                    else:
                        gained = int(kr and not kr_state[i]) + int(ke and not ke_state[i]) + int(ks and not ks_state[i])
                        if (
                            gained > 0
                            and ep_rews[i]
                            and str(getattr(reward_cfg, "reward_mode", "legacy")) == "act4_decoupled"
                            and float(getattr(reward_cfg, "key_shaping_bonus", 0.0)) > 0.0
                        ):
                            ep_rews[i][-1] += float(gained) * float(reward_cfg.key_shaping_bonus)
                        kr_state[i], ke_state[i], ks_state[i] = kr, ke, ks

                ep_wires[i].append(wire_2d[i].copy())
                ep_privs[i].append(priv_mat[i].copy())
                ep_decs[i].append(dt)
                ep_acts_chosen[i].append(int(acts_list[i]))
                ep_v_priv[i].append(float(vp_list[i]))
                ep_v_pub[i].append(float(vpub_list[i]))
                ep_v_tac[i].append(float(vtac_list[i]))
                ep_v_res[i].append(float(vres_list[i]))
                ep_acts[i].append(int(cur_acts[i]))
                ep_floors[i].append(float(cur_floors[i]))
                ep_hps[i].append(float(cur_hps[i]))
                ep_mhps[i].append(float(max(1, int(cur_max_hps[i]))))
                ep_bids[i].append(int(rust_bids[i]) if rust_bids is not None else int(battle_seq[i]))
                ep_rtypes[i].append(str(slot_det[i][8]) if slot_det is not None else "Unknown")

            (
                _is_battle,
                battle_overs,
                battle_wons,
                run_overs,
                run_wons,
                new_acts,
                new_floors,
                hps_after,
                max_hps_after,
                lbw,
                _snaps,
            ) = vec.step_batch([int(a) for a in acts_list])

            for i in range(b):
                if done[i]:
                    continue
                if bool(battle_overs[i]):
                    last_b_won[i] = bool(battle_wons[i])
                    battle_seq[i] += 1
                else:
                    last_b_won[i] = bool(lbw[i])
                rew = compute_full_run_step_reward(
                    reward_cfg,
                    prev_act=prev_act[i],
                    prev_floor=prev_floor[i],
                    new_act=int(new_acts[i]),
                    new_floor=int(new_floors[i]),
                    is_win=bool(run_wons[i]),
                    battle_over=bool(battle_overs[i]),
                    battle_won=bool(battle_wons[i]),
                )
                ep_rews[i].append(float(rew))
                steps[i] += 1
                if bool(run_overs[i]) or steps[i] >= 2500:
                    done[i] = True
                    final_hp[i] = float(hps_after[i])
                    final_mhp[i] = float(max(1, int(max_hps_after[i])))
                    final_floor[i] = float(new_floors[i])
                    final_win[i] = bool(run_wons[i])
                    final_act[i] = int(new_acts[i])

        for i in range(b):
            t_len = len(ep_acts_chosen[i])
            if t_len == 0:
                continue
            episodes.append(
                {
                    "wires": np.stack(ep_wires[i], axis=0),
                    "privs": np.stack(ep_privs[i], axis=0),
                    "decs": np.asarray(ep_decs[i], dtype=np.int64),
                    "actions": np.asarray(ep_acts_chosen[i], dtype=np.int64),
                    "log_probs": np.zeros((t_len,), dtype=np.float32),
                    "values": np.asarray(ep_v_priv[i], dtype=np.float32),
                    "v_priv": np.asarray(ep_v_priv[i], dtype=np.float32),
                    "v_pub": np.asarray(ep_v_pub[i], dtype=np.float32),
                    "v_tactical": np.asarray(ep_v_tac[i], dtype=np.float32),
                    "v_res": np.asarray(ep_v_res[i], dtype=np.float32),
                    "rewards": np.asarray(ep_rews[i], dtype=np.float32),
                    "acts": np.asarray(ep_acts[i], dtype=np.int64),
                    "floors": np.asarray(ep_floors[i], dtype=np.float32),
                    "hps": np.asarray(ep_hps[i], dtype=np.float32),
                    "max_hps": np.asarray(ep_mhps[i], dtype=np.float32),
                    "battle_ids": np.asarray(ep_bids[i], dtype=np.int64),
                    "room_types": list(ep_rtypes[i]),
                    "mode": 1,
                    "is_win": bool(final_win[i]),
                    "last_battle_won": bool(last_b_won[i]),
                    "final_hp": float(final_hp[i]),
                    "final_max_hp": float(final_mhp[i]),
                    "final_floor": float(final_floor[i]),
                    "final_act": int(final_act[i]),
                }
            )
    return episodes


def _summary_stats(vals: list[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "mean": None, "std": None, "var": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "var": float(np.var(arr)),
    }


def analyze_vpriv_interface_gap(
    episodes: list[dict[str, Any]],
    fight_center: FightEndCenter | None,
    reward_cfg: UnifiedRewardConfig,
    *,
    combat_pub_target: str = "tactical",
    combat_res_scale: float = 0.5,
) -> dict[str, Any]:
    fc_dict = {int(k): float(v) for k, v in fight_center.ema.items()} if fight_center is not None else {}
    fc_eval: FightEndCenter | None = None
    if fight_center is not None:
        fc_eval = FightEndCenter(decay=fight_center.decay)
        fc_eval.load_state_dict(fight_center.state_dict())
    batch = compute_dual_chain_gae(
        episodes,
        combat_gamma=1.0,
        combat_lam=0.95,
        macro_gamma=1.0,
        macro_lam=0.98,
        fight_center=fc_eval,
        combat_pub_target=str(combat_pub_target),
        combat_res_scale=float(combat_res_scale),
        reward_cfg=reward_cfg,
    )
    all_vp = np.concatenate([ep["v_priv"] for ep in episodes])
    all_vpub = np.concatenate([ep["v_pub"] for ep in episodes])
    all_vtac = np.concatenate([ep["v_tactical"] for ep in episodes])
    all_vres = np.concatenate([ep["v_res"] for ep in episodes])
    all_decs = np.concatenate([ep["decs"] for ep in episodes])
    all_acts = np.concatenate([ep["acts"] for ep in episodes])
    ret = batch["returns"]
    pub_ret = batch["pub_returns"]

    is_combat = (all_decs == 0) | (all_decs == 8)
    is_macro = ~is_combat

    # Boundary jump & continuation audit across fight exits
    boundary_deltas: list[float] = []
    cr_deltas: list[float] = []
    cr_centered_deltas: list[float] = []
    map_deltas: list[float] = []
    map_centered_deltas: list[float] = []
    cr_to_map_deltas: list[float] = []
    vpost_list: list[float] = []
    emp_macro_after_list: list[float] = []
    boundary_acts: list[int] = []
    per_art_buckets: dict[tuple[int, str], dict[str, list[float]]] = {}
    double_boss_splits = 0
    for ep in episodes:
        decs = ep["decs"]
        bids = ep["battle_ids"]
        rtypes = ep.get("room_types") or ["Unknown"] * len(decs)
        spans = compute_fight_spans(decs, bids)
        spans_no_bid = compute_fight_spans(decs, None)
        if len(spans) > len(spans_no_bid):
            double_boss_splits += len(spans) - len(spans_no_bid)
        vp = ep["v_priv"]
        rews = ep["rewards"]
        acts = ep["acts"]
        t_len = len(decs)
        for s, e in spans:
            if e < t_len:
                v_last_combat = float(vp[e - 1])
                v_post = float(vp[e]) + float(rews[e - 1])
                act_s = int(acts[s])
                fc_act = fc_dict.get(act_s, 0.0)
                rt_s = str(rtypes[s]) if s < len(rtypes) else "Unknown"
                bkt = per_art_buckets.setdefault(
                    (act_s, rt_s),
                    {"exit": [], "card_reward": [], "card_reward_centered": [], "map": [], "cr_to_map": []},
                )
                # Empirical undiscounted macro continuation from exit index `e` (matching macro_gamma=1.0)
                m_idx = np.flatnonzero((np.arange(t_len) >= e) & ((decs != 0) & (decs != 8)))
                g_disc = 0.0
                if m_idx.size > 0:
                    for j in range(m_idx.size):
                        p0 = int(m_idx[j])
                        p1 = int(m_idx[j + 1]) if j + 1 < m_idx.size else t_len
                        g_disc += float(np.sum(rews[p0:p1]))
                    if m_idx[0] > e:
                        # Add intermediate combat rewards before first macro step after e (e.g. A20 Boss #2)
                        g_disc += float(np.sum(rews[e : int(m_idx[0])]))
                else:
                    g_disc = float(np.sum(rews[e:t_len]))

                d_exit = float(vp[e] - v_last_combat)
                boundary_deltas.append(d_exit)
                bkt["exit"].append(d_exit)
                vpost_list.append(v_post)
                emp_macro_after_list.append(g_disc + float(rews[e - 1]))
                boundary_acts.append(act_s)

                k_cr: int | None = None
                k_map: int | None = None
                k = e
                while k < t_len:
                    dk = int(decs[k])
                    if dk in (0, 8, 7):
                        break
                    if dk == 5 and k_cr is None:
                        k_cr = k
                    elif dk == 1 and k_map is None:
                        k_map = k
                        break
                    k += 1
                if k_cr is not None:
                    d_cr = float(vp[k_cr] - v_last_combat)
                    cr_deltas.append(d_cr)
                    bkt["card_reward"].append(d_cr)
                    if act_s in fc_dict:
                        d_cr_cen = float(vp[k_cr] + float(rews[e - 1]) - fc_act - v_last_combat)
                        cr_centered_deltas.append(d_cr_cen)
                        bkt["card_reward_centered"].append(d_cr_cen)
                if k_map is not None:
                    d_map = float(vp[k_map] - v_last_combat)
                    map_deltas.append(d_map)
                    bkt["map"].append(d_map)
                    if act_s in fc_dict:
                        d_map_cen = float(vp[k_map] + float(rews[e - 1]) - fc_act - v_last_combat)
                        map_centered_deltas.append(d_map_cen)
                if k_cr is not None and k_map is not None:
                    d_crm = float(vp[k_map] - vp[k_cr])
                    cr_to_map_deltas.append(d_crm)
                    bkt["cr_to_map"].append(d_crm)

    bd_arr = np.asarray(boundary_deltas, dtype=np.float64)
    vpost_arr = np.asarray(vpost_list, dtype=np.float64)
    empm_arr = np.asarray(emp_macro_after_list, dtype=np.float64)
    bact_arr = np.asarray(boundary_acts, dtype=np.int64)

    per_act: dict[str, Any] = {}
    for act in sorted(set(all_acts.tolist())):
        mc = is_combat & (all_acts == act)
        mm = is_macro & (all_acts == act)
        mb = bact_arr == act
        per_act[str(act)] = {
            "n_combat": int(mc.sum()),
            "n_macro": int(mm.sum()),
            "v_priv_combat_mean": float(np.mean(all_vp[mc])) if mc.any() else None,
            "v_priv_combat_std": float(np.std(all_vp[mc])) if mc.any() else None,
            "v_priv_combat_ev": _explained_var(ret[mc], all_vp[mc]) if mc.any() else None,
            "v_priv_macro_mean": float(np.mean(all_vp[mm])) if mm.any() else None,
            "v_priv_macro_ev": _explained_var(ret[mm], all_vp[mm]) if mm.any() else None,
            "v_pub_macro_ev": _explained_var(pub_ret[mm], all_vpub[mm]) if mm.any() else None,
            "v_post_mean": float(np.mean(vpost_arr[mb])) if mb.any() else None,
            "emp_macro_cont_mean": float(np.mean(empm_arr[mb])) if mb.any() else None,
            "fight_center_ckpt": fc_dict.get(int(act)),
            "implied_center_gap": (
                float(np.mean(vpost_arr[mb]) - fc_dict[int(act)])
                if (mb.any() and int(act) in fc_dict)
                else None
            ),
        }

    floors = [float(ep["final_floor"]) for ep in episodes]
    wins = [int(ep["is_win"]) for ep in episodes]
    heart_wins = [int(ep["is_win"] and ep["final_act"] >= 4) for ep in episodes]

    cr_stats = _summary_stats(cr_deltas)
    cr_cen_stats = _summary_stats(cr_centered_deltas)
    map_stats = _summary_stats(map_deltas)
    map_cen_stats = _summary_stats(map_centered_deltas)
    cr_map_stats = _summary_stats(cr_to_map_deltas)
    per_act_room_type = {
        f"A{act}_{rt}": {
            "act": int(act),
            "room_type": str(rt),
            "exit_minus_last_combat": _summary_stats(d["exit"]),
            "card_reward_minus_last_combat": _summary_stats(d["card_reward"]),
            "card_reward_centered_minus_last_combat": _summary_stats(d["card_reward_centered"]),
            "map_minus_last_combat": _summary_stats(d["map"]),
            "card_reward_to_map": _summary_stats(d["cr_to_map"]),
        }
        for (act, rt), d in sorted(per_art_buckets.items())
    }

    return {
        "sim_version": SIM_VERSION,
        "games": len(episodes),
        "avg_floor": float(np.mean(floors)),
        "max_floor": float(np.max(floors)),
        "win_rate": float(np.mean(wins)),
        "heart_win_rate": float(np.mean(heart_wins)),
        "double_boss_span_splits": int(double_boss_splits),
        "combat_steps": int(is_combat.sum()),
        "macro_steps": int(is_macro.sum()),
        "combat_v_priv": {
            "mean": float(np.mean(all_vp[is_combat])) if is_combat.any() else None,
            "std": float(np.std(all_vp[is_combat])) if is_combat.any() else None,
            "ev_vs_centered_ret": _explained_var(ret[is_combat], all_vp[is_combat]) if is_combat.any() else None,
            "mae_vs_centered_ret": float(np.mean(np.abs(ret[is_combat] - all_vp[is_combat]))) if is_combat.any() else None,
            "corr_vs_v_pub": _safe_corr(all_vp[is_combat], all_vpub[is_combat]) if is_combat.any() else None,
            "v_pub_ev_vs_tactical": _explained_var(pub_ret[is_combat], all_vtac[is_combat]) if is_combat.any() else None,
            "v_res_mean": float(np.mean(all_vres[is_combat])) if is_combat.any() else None,
        },
        "macro_v_priv": {
            "mean": float(np.mean(all_vp[is_macro])) if is_macro.any() else None,
            "std": float(np.std(all_vp[is_macro])) if is_macro.any() else None,
            "ev_vs_macro_ret": _explained_var(ret[is_macro], all_vp[is_macro]) if is_macro.any() else None,
            "mae_vs_macro_ret": float(np.mean(np.abs(ret[is_macro] - all_vp[is_macro]))) if is_macro.any() else None,
            "v_pub_ev_vs_macro_ret": _explained_var(pub_ret[is_macro], all_vpub[is_macro]) if is_macro.any() else None,
            "corr_v_priv_vs_v_pub": _safe_corr(all_vp[is_macro], all_vpub[is_macro]) if is_macro.any() else None,
            "mae_v_priv_minus_v_pub": float(np.mean(np.abs(all_vp[is_macro] - all_vpub[is_macro]))) if is_macro.any() else None,
            "bias_v_priv_minus_v_pub": float(np.mean(all_vp[is_macro] - all_vpub[is_macro])) if is_macro.any() else None,
        },
        "fight_exit_interface": {
            "n_exits": int(bd_arr.size),
            "jump_vp_exit_minus_last_combat_mean": float(np.mean(bd_arr)) if bd_arr.size else None,
            "jump_vp_exit_minus_last_combat_std": float(np.std(bd_arr)) if bd_arr.size else None,
            "jump_vp_card_reward_minus_last_combat": cr_stats,
            "jump_vp_card_reward_centered_minus_last_combat": cr_cen_stats,
            "jump_vp_map_minus_last_combat": map_stats,
            "jump_vp_map_centered_minus_last_combat": map_cen_stats,
            "card_reward_to_map_delta": cr_map_stats,
            "phase2a_at_map_gate_triggered": (
                bool(cr_stats["mean"] is not None and float(cr_stats["mean"]) < -0.04)
            ),
            "phase2a_centered_gate_triggered": (
                bool(cr_cen_stats["mean"] is not None and float(cr_cen_stats["mean"]) < -0.04)
            ),
            "v_post_corr_emp_cont": _safe_corr(vpost_arr, empm_arr) if vpost_arr.size else None,
            "v_post_ev_emp_cont": _explained_var(empm_arr, vpost_arr) if vpost_arr.size else None,
            "v_post_bias_minus_emp": float(np.mean(vpost_arr - empm_arr)) if vpost_arr.size else None,
        },
        "per_act": per_act,
        "per_act_room_type": per_act_room_type,
    }


def main() -> None:
    assert_engine_matches()
    ap = argparse.ArgumentParser(description="Read-only V_priv vs V_pub interface gap diagnostic")
    ap.add_argument(
        "--ckpt",
        default="checkpoints/epoch12_retest_winner/latest_unified.pt",
        help="Path to checkpoint .pt",
    )
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--batch-envs", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=202901)
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--scaffold-keys", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    import sts_rust_engine as sts

    device = torch.device(args.device)
    ckpt_path = Path(args.ckpt)
    net, fc, rcfg, payload = _load_checkpoint(ckpt_path, device, prefer_ema=(not args.no_ema))
    knobs = (payload.get("provenance") or {}).get("knobs") or {}
    eps = collect_episodes_and_values(
        sts,
        net,
        rcfg,
        device,
        games=int(args.games),
        batch_envs=int(args.batch_envs),
        seed_base=int(args.seed_base),
        ascension=int(args.ascension),
        scaffold_keys=int(args.scaffold_keys),
    )
    report = analyze_vpriv_interface_gap(
        eps,
        fc,
        rcfg,
        combat_pub_target=str(knobs.get("combat_pub_target", "tactical")),
        combat_res_scale=float(knobs.get("combat_res_scale", 0.5)),
    )
    report["ckpt"] = str(ckpt_path)
    report["ckpt_sim_version"] = (payload.get("provenance") or {}).get("sim_version")
    report["ascension"] = int(args.ascension)
    txt = json.dumps(report, indent=2)
    print(txt)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
