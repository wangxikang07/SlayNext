"""Build low-variance Combat Bench & Macro Bench datasets via native RustVecUnifiedEnv."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import SIM_VERSION, assert_engine_matches  # noqa: E402
from slay_next.training.unified_ppo import PinnedWireStaging, UNIFIED_WIRE_BYTES, decode_wire_contiguous  # noqa: E402
from tools.eval_is_tree import _load_net  # noqa: E402


MACRO_DT_NAMES = {
    2: "CAMPFIRE",
    3: "SHOP",
    5: "CARD_REWARD",
    7: "BOSS_RELIC",
    11: "DECK_REMOVE",
}


def _macro_dt_act_quotas(n_macro: int) -> dict[tuple[int, int], int]:
    base = {
        (5, 1): 10, (5, 2): 10, (5, 3): 8,
        (3, 1): 10, (3, 2): 12, (3, 3): 8,
        (2, 1): 8, (2, 2): 8, (2, 3): 8,
        (7, 1): 5, (7, 2): 5,
        (11, 1): 3, (11, 2): 3, (11, 3): 2,
    }
    if int(n_macro) == 100:
        return dict(base)
    quotas = {k: max(0, int(round(v * float(n_macro) / 100.0))) for k, v in base.items()}
    diff = int(n_macro) - sum(quotas.values())
    order = [(3, 2), (5, 1), (5, 2), (2, 1), (3, 1), (2, 2), (5, 3), (3, 3), (2, 3), (7, 1), (7, 2), (11, 1), (11, 2), (11, 3)]
    idx = 0
    while diff != 0 and idx < 1000:
        k = order[idx % len(order)]
        if diff > 0:
            quotas[k] += 1
            diff -= 1
        elif quotas[k] > 0:
            quotas[k] -= 1
            diff += 1
        idx += 1
    return quotas


def _spearman_np(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    if rx.std() <= 1e-12 or ry.std() <= 1e-12:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _classify_combat_tier(act: int, m_flags: np.ndarray) -> str:
    rank = int(np.max(m_flags)) if m_flags.size > 0 else 0
    if int(act) >= 4:
        return "act4"
    if rank >= 2:
        return f"act{int(act)}_boss"
    if rank == 1:
        return f"act{int(act)}_elite"
    return f"act{int(act)}_hallway"


def _forward_greedy_chunked(
    net: Any,
    device: torch.device,
    wire_buf: bytes,
    n_act: int,
    staging: PinnedWireStaging | None,
    chunk_lim: int = 512,
) -> list[int]:
    amp_enabled = device.type == "cuda"
    actions: list[int] = []
    mv = memoryview(wire_buf)
    for start in range(0, n_act, chunk_lim):
        end = min(n_act, start + chunk_lim)
        bc = end - start
        sub_mv = mv[start * UNIFIED_WIRE_BYTES : end * UNIFIED_WIRE_BYTES]
        if staging is not None and bc <= staging._cap:
            t_in, _ = staging.stage_to_device(sub_mv, bc, priv_mat=None)
        else:
            arr = decode_wire_contiguous(sub_mv, bc, privs=None, copy=True, int32_indices=False)
            t_in = {k: torch.from_numpy(v).to(device) for k, v in arr.items() if k != "priv_feats"}
        with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
            actions.extend(int(a) for a in out["logits"].argmax(dim=-1).tolist())
    return actions


def build_benches(
    ckpt_path: Path,
    *,
    ascension: int = 10,
    seed_base: int = 301000,
    max_runs: int = 128,
    n_combat: int = 100,
    n_macro: int = 100,
    k_rollouts: int = 16,
    shop_k_rollouts: int = 16,
    device_str: str = "auto",
) -> tuple[dict[str, Any], dict[str, Any]]:
    import sts_rust_engine as sts  # noqa: WPS433

    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    net = _load_net(ckpt_path, device, prefer_ema=True)
    amp_enabled = device.type == "cuda"

    seeds = [int(seed_base + i) for i in range(int(max_runs))]
    vec = sts.RustVecUnifiedEnv.from_seeds(
        seeds,
        scaffold_keys=0,
        ascension_level=int(ascension),
        interactive_unified=True,
    )
    staging = PinnedWireStaging(max(256, min(512, max_runs)), device, include_priv=False) if amp_enabled else None

    combat_cases: list[dict[str, Any]] = []
    macro_pending: list[dict[str, Any]] = []
    macro_overflow: list[dict[str, Any]] = []
    tier_counts: dict[str, int] = {}
    dt_counts: dict[int, int] = {}
    dt_act_counts: dict[tuple[int, int], int] = {}

    # Balanced quotas across tiers / (decision_type, act)
    non_hallway_cap = max(2, n_combat // 7)
    hallway_cap = max(2, n_combat // 4)
    macro_quotas = _macro_dt_act_quotas(n_macro)

    active_slots = list(range(len(seeds)))
    prefixes: list[list[int]] = [[] for _ in seeds]
    last_bseq: list[int] = [-1 for _ in seeds]
    seen_macro_floor: list[tuple[int, int, int] | None] = [None for _ in seeds]

    step_guard = 0
    while active_slots and (len(combat_cases) < n_combat or len(macro_pending) < n_macro) and step_guard < 1600:
        step_guard += 1
        wire_buf, _, dec_types, _, acts, floors, hps, max_hps = vec.encode_active_batch(active_slots, 1)
        n_act = len(active_slots)
        bseqs = vec.slot_battle_ids()

        arr_host = decode_wire_contiguous(wire_buf, n_act, privs=None, copy=False, int32_indices=False)
        ti_host = arr_host["tok_ints"]
        cm_host = arr_host["cand_mask"]

        for pos, s_i in enumerate(active_slots):
            dt = int(dec_types[pos])
            act_num = int(acts[pos])
            fl_num = int(floors[pos])
            hp_v = int(hps[pos])
            mhp_v = int(max_hps[pos])

            if dt == 0 and len(combat_cases) < n_combat:
                cur_bseq = int(bseqs[s_i])
                if cur_bseq != last_bseq[s_i]:
                    last_bseq[s_i] = cur_bseq
                    tier = _classify_combat_tier(act_num, ti_host[pos, 12:17, 3])
                    cap = hallway_cap if tier.endswith("_hallway") else non_hallway_cap
                    if tier_counts.get(tier, 0) < cap:
                        tier_counts[tier] = tier_counts.get(tier, 0) + 1
                        combat_cases.append({
                            "id": len(combat_cases),
                            "seed": int(seeds[s_i]),
                            "ascension": int(ascension),
                            "act": act_num,
                            "floor": fl_num,
                            "hp": hp_v,
                            "max_hp": mhp_v,
                            "tier": tier,
                            "battle_seq": cur_bseq,
                            "crn_seed": int(seeds[s_i] * 131 + fl_num + 7),
                            "action_prefix": list(prefixes[s_i]),
                        })
            elif dt in MACRO_DT_NAMES and len(macro_pending) < n_macro:
                valid_cands = [int(a) for a in np.flatnonzero(cm_host[pos] >= 0.5).tolist()]
                key = (act_num, fl_num, dt)
                if len(valid_cands) >= 2 and seen_macro_floor[s_i] != key:
                    seen_macro_floor[s_i] = key
                    da_key = (dt, act_num)
                    da_cap = macro_quotas.get(da_key, 0)
                    cand_item = {
                        "id": len(macro_pending),
                        "seed": int(seeds[s_i]),
                        "ascension": int(ascension),
                        "act": act_num,
                        "floor": fl_num,
                        "hp": hp_v,
                        "max_hp": mhp_v,
                        "decision_type": dt,
                        "decision_name": MACRO_DT_NAMES[dt],
                        "cand_actions": valid_cands,
                        "action_prefix": list(prefixes[s_i]),
                        "snap": vec.capture_run_snapshot(s_i),
                    }
                    if dt_act_counts.get(da_key, 0) < da_cap:
                        dt_act_counts[da_key] = dt_act_counts.get(da_key, 0) + 1
                        dt_counts[dt] = dt_counts.get(dt, 0) + 1
                        macro_pending.append(cand_item)
                    elif act_num in (1, 2, 3) and len(macro_overflow) < max(32, n_macro):
                        macro_overflow.append(cand_item)

        actions_out = _forward_greedy_chunked(net, device, wire_buf, n_act, staging)
        for s_i, act in zip(active_slots, actions_out):
            prefixes[s_i].append(int(act))

        run_overs, _, _, _ = vec.step_active_batch(active_slots, actions_out)
        active_slots = [s_i for s_i, done in zip(active_slots, run_overs) if not done]

    if len(macro_pending) < n_macro and macro_overflow:
        macro_overflow.sort(key=lambda it: (dt_counts.get(int(it["decision_type"]), 0), -int(it["act"])))
        for item in macro_overflow:
            if len(macro_pending) >= n_macro:
                break
            dt = int(item["decision_type"])
            dt_counts[dt] = dt_counts.get(dt, 0) + 1
            item["id"] = len(macro_pending)
            macro_pending.append(item)

    # Compute k-rollout Q_ref(a) & Q_se(a) for every legal candidate across all captured Macro Bench states in parallel
    macro_cases: list[dict[str, Any]] = []
    oracle_split_half: dict[str, Any] = {}
    branch_meta: list[tuple[int, int, int]] = []  # (case_idx, cand_pos, k_idx)
    branch_first_act: list[int] = []
    if macro_pending:
        case_k = [
            max(2, int(shop_k_rollouts) if int(item["decision_type"]) == 3 else int(k_rollouts))
            for item in macro_pending
        ]
        total_branches = sum(len(item["cand_actions"]) * k_c for item, k_c in zip(macro_pending, case_k))
        b_vec = sts.RustVecUnifiedEnv(max(1, total_branches), base_seed=seed_base + 99999, ascension_level=int(ascension))
        b_idx = 0
        for c_idx, (item, k_c) in enumerate(zip(macro_pending, case_k)):
            snap = item["snap"]
            for cand_pos, c_act in enumerate(item["cand_actions"]):
                for k_i in range(k_c):
                    crn_s = int(item["seed"] * 1009 + item["floor"] * 37 + k_i * 7919 + 13)
                    b_vec.reset_slot_fork(b_idx, snap, crn_s)
                    branch_meta.append((c_idx, cand_pos, k_i))
                    branch_first_act.append(int(c_act))
                    b_idx += 1

        # Populate last_macro_map before stepping candidate actions (defense-in-depth alongside VecSlot::new_fork)
        b_active = list(range(total_branches))
        b_vec.encode_active_batch(b_active, 1)
        run_overs, _, _, _ = b_vec.step_active_batch(b_active, branch_first_act)
        b_active = [s_i for s_i, done in zip(b_active, run_overs) if not done]

        b_staging = PinnedWireStaging(min(512, max(64, total_branches)), device, include_priv=False) if amp_enabled else None
        b_steps = 0
        while b_active and b_steps < 700:
            b_steps += 1
            w_b, _, _, _, _, _, _, _ = b_vec.encode_active_batch(b_active, 1)
            acts_b = _forward_greedy_chunked(net, device, w_b, len(b_active), b_staging)
            ro_b, _, _, _ = b_vec.step_active_batch(b_active, acts_b)
            b_active = [s_i for s_i, done in zip(b_active, ro_b) if not done]

        outcomes = b_vec.slot_outcomes()  # (act, floor, is_over, victory)
        details = b_vec.slot_details() if hasattr(b_vec, "slot_details") else None
        q_acc: dict[tuple[int, int], list[tuple[int, float]]] = {}
        for slot_i, (c_idx, cand_pos, k_i) in enumerate(branch_meta):
            _act, fl, _ov, won = outcomes[slot_i]
            score = float(fl) / 56.0 + (0.25 if won else 0.0)
            if details is not None:
                _a, _f, _o, won_d, kr, ke, ks, _b, _rt = details[slot_i]
                if won_d and int(fl) >= 56 and kr and ke and ks:
                    score += 0.25
            q_acc.setdefault((c_idx, cand_pos), []).append((k_i, score))

        split_buckets: dict[str, dict[str, Any]] = {}
        for c_idx, item in enumerate(macro_pending):
            q_refs: list[float] = []
            q_ses: list[float] = []
            q_even: list[float] = []
            q_odd: list[float] = []
            se_even: list[float] = []
            for cp in range(len(item["cand_actions"])):
                pairs = sorted(q_acc.get((c_idx, cp), [(0, 0.0)]), key=lambda x: x[0])
                sc = np.asarray([v for _, v in pairs], dtype=np.float64)
                q_refs.append(float(np.mean(sc)))
                q_ses.append(float(np.std(sc, ddof=1) / math.sqrt(len(sc))) if len(sc) > 1 else 0.0)
                ev = sc[0::2]
                od = sc[1::2] if len(sc) > 1 else sc
                q_even.append(float(np.mean(ev)))
                q_odd.append(float(np.mean(od)))
                se_even.append(float(np.std(ev, ddof=1) / math.sqrt(len(ev))) if len(ev) > 1 else 0.0)

            dname = str(item["decision_name"])
            sb = split_buckets.setdefault(dname, {"hits": [], "regs": [], "rhos": [], "chits": 0, "cpairs": 0})
            ev_a = np.asarray(q_even, dtype=np.float64)
            od_a = np.asarray(q_odd, dtype=np.float64)
            pa = int(np.argmax(ev_a))
            pb = int(np.argmax(od_a))
            sb["hits"].append(1.0 if pa == pb else 0.0)
            sb["regs"].append(float(od_a.max() - od_a[pa]))
            sb["rhos"].append(_spearman_np(ev_a, od_a))
            for a_i in range(len(q_even)):
                for b_i in range(a_i + 1, len(q_even)):
                    dq_ev = ev_a[a_i] - ev_a[b_i]
                    se_ev = math.sqrt(se_even[a_i] ** 2 + se_even[b_i] ** 2)
                    if abs(dq_ev) >= 1.5 * se_ev and abs(dq_ev) > 1e-9:
                        dq_od = od_a[a_i] - od_a[b_i]
                        if abs(dq_od) > 1e-12:
                            sb["cpairs"] += 1
                            if (dq_ev > 0.0 and dq_od > 0.0) or (dq_ev < 0.0 and dq_od < 0.0):
                                sb["chits"] += 1

            macro_cases.append({
                "id": item["id"],
                "seed": item["seed"],
                "ascension": item["ascension"],
                "act": item["act"],
                "floor": item["floor"],
                "hp": item["hp"],
                "max_hp": item["max_hp"],
                "decision_type": item["decision_type"],
                "decision_name": dname,
                "cand_actions": item["cand_actions"],
                "action_prefix": item["action_prefix"],
                "q_ref": q_refs,
                "q_se": q_ses,
            })

        for dname, sb in split_buckets.items():
            oracle_split_half[dname] = {
                "n": len(sb["hits"]),
                "top1": float(np.mean(sb["hits"])),
                "regret": float(np.mean(sb["regs"])),
                "spearman_rho": float(np.mean(sb["rhos"])),
                "confident_pairs": int(sb["cpairs"]),
                "confident_pair_acc": (float(sb["chits"]) / float(sb["cpairs"])) if sb["cpairs"] > 0 else None,
            }

    meta = {
        "sim_version": SIM_VERSION,
        "ascension": int(ascension),
        "ref_ckpt": ckpt_path.as_posix(),
        "seed_base": int(seed_base),
    }
    combat_doc = {**meta, "kind": "combat_bench", "tier_counts": tier_counts, "cases": combat_cases}
    macro_doc = {
        **meta,
        "kind": "macro_bench",
        "k_rollouts": int(k_rollouts),
        "shop_k_rollouts": int(shop_k_rollouts),
        "decision_counts": {MACRO_DT_NAMES[k]: v for k, v in dt_counts.items()},
        "decision_act_counts": {f"{MACRO_DT_NAMES[dt]}_act{act}": v for (dt, act), v in sorted(dt_act_counts.items())},
        "oracle_split_half": oracle_split_half,
        "cases": macro_cases,
    }
    return combat_doc, macro_doc


def main() -> int:
    assert_engine_matches("build_component_benches")

    ap = argparse.ArgumentParser(description="Build low-variance Combat Bench & Macro Bench datasets.")
    ap.add_argument("--ckpt", type=str, required=True, help="Reference UnifiedNet checkpoint (.pt)")
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--seed-base", type=int, default=301000)
    ap.add_argument("--max-runs", type=int, default=128)
    ap.add_argument("--n-combat", type=int, default=100)
    ap.add_argument("--n-macro", type=int, default=100)
    ap.add_argument("--k-rollouts", type=int, default=16)
    ap.add_argument("--shop-k-rollouts", type=int, default=16)
    ap.add_argument("--out-combat", type=str, default="data/benches/combat_bench_a10.json")
    ap.add_argument("--out-macro", type=str, default="data/benches/macro_bench_a10.json")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    t0 = time.perf_counter()
    combat_doc, macro_doc = build_benches(
        Path(args.ckpt),
        ascension=int(args.ascension),
        seed_base=int(args.seed_base),
        max_runs=int(args.max_runs),
        n_combat=int(args.n_combat),
        n_macro=int(args.n_macro),
        k_rollouts=int(args.k_rollouts),
        shop_k_rollouts=int(args.shop_k_rollouts),
        device_str=str(args.device),
    )

    out_c = Path(args.out_combat)
    if not out_c.is_absolute():
        out_c = ROOT / out_c
    out_c.parent.mkdir(parents=True, exist_ok=True)
    out_c.write_text(json.dumps(combat_doc, indent=2), encoding="utf-8")

    out_m = Path(args.out_macro)
    if not out_m.is_absolute():
        out_m = ROOT / out_m
    out_m.parent.mkdir(parents=True, exist_ok=True)
    out_m.write_text(json.dumps(macro_doc, indent=2), encoding="utf-8")

    print(
        f"[BENCH-BUILD] elapsed={time.perf_counter()-t0:.1f}s "
        f"combat={len(combat_doc['cases'])} tiers={combat_doc['tier_counts']} -> {out_c.relative_to(ROOT)} | "
        f"macro={len(macro_doc['cases'])} dts={macro_doc['decision_counts']} -> {out_m.relative_to(ROOT)}"
    )
    print(f"[BENCH-ORACLE-SPLIT-HALF] {json.dumps(macro_doc.get('oracle_split_half', {}))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
