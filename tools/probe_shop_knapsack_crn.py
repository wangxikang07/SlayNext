"""Stage 1 Diagnostic Probe (R1): High-SNR CRN Evaluation of Shop Knapsack Planning vs Greedy Policy.

Collects real non-trivial Shop decision snapshots from `epoch12_champ` runs (A0 and A5),
computes sequential full-path prior log-probs for all candidate bundles (`enumerate_shop_bundles_with_seq`),
and rolls out paired per-floor CRN futures (2 seeds per Shop snapshot, including split-half Oracle
to measure theoretical Shop optimization ceiling without selection-max optimism bias).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import assert_engine_matches
from slay_next.models.unified_net import UnifiedNet
from slay_next.training.sys_perf import configure_training_process
from slay_next.training.unified_ppo import PinnedWireStaging, UNIFIED_WIRE_BYTES
from tools.eval_is_tree import _load_net, select_shop_bundle_kl


def _splitmix64(x: int) -> int:
    x = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def _batched_eval_wires(
    net: UnifiedNet,
    device: torch.device,
    staging: PinnedWireStaging,
    raw_bytes: bytes | bytearray | memoryview,
    n: int,
    max_batch: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    amp_enabled = device.type == "cuda"
    logits_l: list[np.ndarray] = []
    vals_l: list[np.ndarray] = []
    cm_l: list[np.ndarray] = []
    mv = memoryview(raw_bytes)
    for s0 in range(0, n, max_batch):
        s1 = min(n, s0 + max_batch)
        cnt = s1 - s0
        t_in, cm_host = staging.stage_to_device(mv[s0 * UNIFIED_WIRE_BYTES : s1 * UNIFIED_WIRE_BYTES], cnt, priv_mat=None)
        with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
        logits_l.append(out["logits"].float().cpu().numpy())
        vals_l.append(out["value"].float().cpu().numpy())
        cm_l.append(cm_host[:cnt].copy())
    return (
        np.concatenate(logits_l, axis=0) if len(logits_l) > 1 else logits_l[0],
        np.concatenate(vals_l, axis=0) if len(vals_l) > 1 else vals_l[0],
        np.concatenate(cm_l, axis=0) if len(cm_l) > 1 else cm_l[0],
    )


def _greedy_action(logits: np.ndarray, cand_mask: np.ndarray) -> int:
    masked = np.where(cand_mask >= 0.5, logits, -1e9)
    return int(np.argmax(masked))


def _masked_log_probs(logits: np.ndarray, cand_mask: np.ndarray) -> np.ndarray:
    valid = cand_mask >= 0.5
    sub = np.where(valid, logits.astype(np.float64), -1e9)
    m = float(np.max(sub))
    ex = np.where(valid, np.exp(sub - m), 0.0)
    s = float(np.sum(ex))
    lp = sub - (m + np.log(max(1e-12, s)))
    return np.where(valid, lp, -30.0)


def _collect_shop_snapshots(
    sts: Any,
    net: UnifiedNet,
    device: torch.device,
    staging: PinnedWireStaging,
    *,
    ascension: int,
    target_shops: int,
    seed_start: int,
) -> list[dict[str, Any]]:
    """Run greedy `epoch12_champ` batches to harvest `target_shops` non-trivial Shop snapshots."""
    snapshots: list[dict[str, Any]] = []
    batch_sz = 128
    next_seed = seed_start
    max_batches = 12

    for _b in range(max_batches):
        if len(snapshots) >= target_shops:
            break
        seeds = list(range(next_seed, next_seed + batch_sz))
        next_seed += batch_sz
        vec = sts.RustVecUnifiedEnv.from_seeds(
            seeds, scaffold_keys=0, ascension_level=int(ascension), interactive_unified=True
        )
        active = list(range(batch_sz))
        steps = [0] * batch_sz
        captured_in_run = [0] * batch_sz

        while active and len(snapshots) < target_shops:
            raw_w, _, dec_types, _, acts, floors, _, _ = vec.encode_active_batch(active, 1)
            logits, vals, cm = _batched_eval_wires(net, device, staging, raw_w, len(active))
            actions_out = [_greedy_action(logits[i], cm[i]) for i in range(len(active))]

            s_pos = [pos for pos, dt in enumerate(dec_types) if int(dt) == 3]
            if s_pos:
                s_slots = [active[pos] for pos in s_pos]
                raw_b, b_cnts, b_cands, b_seqs = vec.enumerate_shop_bundles_with_seq_for_slots(s_slots, 6, 4)
                n_b = len(b_cands)
                if n_b > 0:
                    _, b_vals, _ = _batched_eval_wires(net, device, staging, raw_b, n_b)
                    off = 0
                    for pos, slot_i, cnt_b in zip(s_pos, s_slots, b_cnts):
                        if cnt_b > 1 and captured_in_run[slot_i] < 2:
                            c_slice = b_cands[off : off + cnt_b]
                            v_slice = b_vals[off : off + cnt_b]
                            seq_slice = b_seqs[off : off + cnt_b]
                            k1_cand = select_shop_bundle_kl(
                                logits[pos], cm[pos], c_slice, v_slice, c_slice[0], kl_beta=0.15
                            )
                            mmap = vec.get_slot_macro_map(slot_i)
                            rsnap = vec.capture_run_snapshot(slot_i)
                            snapshots.append(
                                {
                                    "snapshot": rsnap,
                                    "ascension": int(ascension),
                                    "act": int(acts[pos]),
                                    "floor": int(floors[pos]),
                                    "root_logits": logits[pos].copy(),
                                    "root_cm": cm[pos].copy(),
                                    "root_val": float(vals[pos]),
                                    "greedy_cand": int(actions_out[pos]),
                                    "k1_cand": int(k1_cand),
                                    "k1_diverged": int(k1_cand) != int(actions_out[pos]),
                                    "macro_map": list(mmap),
                                    "bundle_first_cands": list(c_slice),
                                    "bundle_v_post": v_slice.copy(),
                                    "bundle_seqs": [list(sq) for sq in seq_slice],
                                }
                            )
                            captured_in_run[slot_i] += 1
                            if len(snapshots) >= target_shops:
                                break
                        off += cnt_b

            run_overs, _, _, _ = vec.step_active_batch(active, actions_out)
            next_active: list[int] = []
            for s_i, ro in zip(active, run_overs):
                steps[s_i] += 1
                if not ro and steps[s_i] < 2200:
                    next_active.append(s_i)
            active = next_active

    return snapshots[:target_shops]


def _score_bundle_paths(
    sts: Any,
    net: UnifiedNet,
    device: torch.device,
    staging: PinnedWireStaging,
    items: list[dict[str, Any]],
) -> None:
    """Compute exact full-path sequential log-prior `sum_t log pi(a_t | s_t)` AND greedy shop path for each item."""
    # Batch replay across items via parallel VecEnv slots: 1 slot per (item, bundle) + 1 greedy tracker
    flat_jobs: list[tuple[int, int, list[int]]] = []
    for it_idx, it in enumerate(items):
        for b_idx, seq in enumerate(it["bundle_seqs"]):
            flat_jobs.append((it_idx, b_idx, seq))

    m = len(flat_jobs)
    vec = sts.RustVecUnifiedEnv(k_envs=m, base_seed=123, scaffold_keys=0, ascension_level=0)
    for j, (it_idx, _b_idx, _seq) in enumerate(flat_jobs):
        vec.reset_slot_fork(j, items[it_idx]["snapshot"], 99999 + it_idx)

    seq_logp = [0.0] * m
    active = list(range(m))
    step_t = 0
    while active and step_t < 8:
        raw_w, _, dec_types, _, _, _, _, _ = vec.encode_active_batch(active, 1)
        logits, _, cm = _batched_eval_wires(net, device, staging, raw_w, len(active))
        acts_step: list[int] = []
        next_active: list[int] = []
        next_acts: list[int] = []
        for pos, job_idx in enumerate(active):
            seq = flat_jobs[job_idx][2]
            if step_t >= len(seq):
                continue
            target_native = int(seq[step_t])
            mmap = vec.get_slot_macro_map(job_idx)
            dt = int(dec_types[pos])
            if dt == 9:
                # DeckSelect triggered by interactive Purge inside full policy replay -> score best candidate
                c_idx = _greedy_action(logits[pos], cm[pos])
                lps = _masked_log_probs(logits[pos], cm[pos])
                seq_logp[job_idx] += float(lps[c_idx])
                acts_step.append(c_idx)
                next_active.append(job_idx)
                next_acts.append(c_idx)
                # Note: extra DeckSelect step inserts 1 action before remaining seq!
                flat_jobs[job_idx] = (
                    flat_jobs[job_idx][0],
                    flat_jobs[job_idx][1],
                    seq[:step_t] + [target_native] + seq[step_t:],
                )
            elif dt == 3 and target_native in mmap:
                c_idx = mmap.index(target_native)
                lps = _masked_log_probs(logits[pos], cm[pos])
                seq_logp[job_idx] += float(lps[c_idx])
                acts_step.append(c_idx)
                if step_t + 1 < len(seq):
                    next_active.append(job_idx)
                    next_acts.append(c_idx)
            else:
                # Fallback leave
                c_idx = 0
                acts_step.append(c_idx)
        if not active:
            break
        vec.step_active_batch(active, acts_step)
        # Keep only slots that still have remaining steps in their shop bundle
        active = next_active
        step_t += 1

    # Also compute exact full Greedy policy sequence & dynamic K1 sequence for each Shop snapshot
    for it_idx, it in enumerate(items):
        nb = len(it["bundle_seqs"])
        it["bundle_seq_logp"] = np.zeros((nb,), dtype=np.float64)
    for j, (it_idx, b_idx, _seq) in enumerate(flat_jobs):
        items[it_idx]["bundle_seq_logp"][b_idx] = float(seq_logp[j])


def _rollout_policies_crn(
    sts: Any,
    net: UnifiedNet,
    device: torch.device,
    staging: PinnedWireStaging,
    items: list[dict[str, Any]],
    crn_seeds: list[int],
) -> dict[str, Any]:
    """Roll out Greedy, K1 (live step-by-step), V2 variants, and distinct top-8 bundles under per-floor CRN."""
    policy_names = [
        "greedy",
        "k1_live",
        "k2_full_b015",
        "k2_top6_b030",
        "k2_top6_b060",
        "k2_top6_b100",
    ]
    # Prepare candidate selections on each item
    for it in items:
        v_post = np.asarray(it["bundle_v_post"], dtype=np.float64)
        lp_seq = np.asarray(it["bundle_seq_logp"], dtype=np.float64)
        lp_leave = float(lp_seq[0])
        # Sort indices by sequential prior descending (excluding leave if wanted, always keep bundle 0 = LEAVE)
        order = sorted(range(len(v_post)), key=lambda i: (-lp_seq[i], i))
        top6 = sorted(set([0] + order[:6]))

        def _pick_fullkl(cands_idx: list[int], beta: float) -> list[int]:
            best_i = cands_idx[0]
            best_s = -1e18
            for ci in cands_idx:
                sc = float(v_post[ci]) + float(beta) * float(lp_seq[ci] - lp_leave)
                if sc > best_s:
                    best_s = sc
                    best_i = ci
            return list(it["bundle_seqs"][best_i])

        it["plan_k2_full_b015"] = _pick_fullkl(list(range(len(v_post))), 0.15)
        it["plan_k2_top6_b030"] = _pick_fullkl(top6, 0.30)
        it["plan_k2_top6_b060"] = _pick_fullkl(top6, 0.60)
        it["plan_k2_top6_b100"] = _pick_fullkl(top6, 1.00)
        # Candidate pool for split-half Oracle (leave + top-8 distinct first/full sequences by V_post or seq_logp)
        v_ord = sorted(range(len(v_post)), key=lambda i: (-v_post[i], i))
        orc_idx = sorted(set([0] + order[:5] + v_ord[:4]))[:9]
        it["oracle_idx"] = orc_idx
        it["oracle_seqs"] = [list(it["bundle_seqs"][ci]) for ci in orc_idx]
        it["oracle_vposts"] = [float(v_post[ci]) for ci in orc_idx]

    def _run_jobs(job_specs: list[tuple[int, str, list[int] | None, int, int]]) -> np.ndarray:
        """job_specs: list of `(item_idx, mode_str, fixed_shop_seq, asc, crn_seed)` -> floors `[len(job_specs)]`."""
        total = len(job_specs)
        floors_out = np.zeros((total,), dtype=np.float64)
        chunk = 512
        for c0 in range(0, total, chunk):
            c1 = min(total, c0 + chunk)
            sub = job_specs[c0:c1]
            m = len(sub)
            vec = sts.RustVecUnifiedEnv(k_envs=m, base_seed=777, scaffold_keys=0, ascension_level=0)
            for s_i, (it_idx, _mstr, _fseq, _asc, cseed) in enumerate(sub):
                vec.reset_slot_fork(s_i, items[it_idx]["snapshot"], int(cseed))
            seq_cursors = [0] * m
            in_shop_phase = [True] * m
            last_reseed_key: list[tuple[int, int]] = [(-1, -1)] * m
            active = list(range(m))
            steps = [0] * m

            while active:
                raw_w, _, dec_types, _, acts, fls, _, _ = vec.encode_active_batch(active, 1)
                logits, _, cm = _batched_eval_wires(net, device, staging, raw_w, len(active))
                acts_out = [_greedy_action(logits[p], cm[p]) for p in range(len(active))]

                # Per-floor CRN sync whenever entering Map on a new (act, floor)
                k1_pos: list[int] = []
                k1_slots: list[int] = []
                for pos, s_i in enumerate(active):
                    dt = int(dec_types[pos])
                    _, mstr, fseq, _, cseed = sub[s_i]
                    if dt == 1:
                        in_shop_phase[s_i] = False
                        k = (int(acts[pos]), int(fls[pos]))
                        if k != last_reseed_key[s_i]:
                            last_reseed_key[s_i] = k
                            vec.reseed_slot_crn(s_i, _splitmix64(int(cseed) ^ (k[0] << 32) ^ k[1]))
                    elif in_shop_phase[s_i]:
                        if dt == 3:
                            if mstr == "k1_live":
                                k1_pos.append(pos)
                                k1_slots.append(s_i)
                            elif fseq is not None:
                                cur = seq_cursors[s_i]
                                if cur < len(fseq):
                                    nat = int(fseq[cur])
                                    mmap = vec.get_slot_macro_map(s_i)
                                    if nat in mmap:
                                        acts_out[pos] = mmap.index(nat)
                                    seq_cursors[s_i] = cur + 1
                                else:
                                    in_shop_phase[s_i] = False
                        elif dt == 9:
                            # Interactive Purge DeckSelect inside shop; keep in_shop_phase=True
                            pass
                        else:
                            in_shop_phase[s_i] = False

                if k1_pos:
                    raw_b, b_cnts, b_cands = vec.enumerate_shop_bundles_for_slots(k1_slots, 6, 4)
                    if len(b_cands) > 0:
                        _, b_vals, _ = _batched_eval_wires(net, device, staging, raw_b, len(b_cands))
                        off = 0
                        for pos, cnt_b in zip(k1_pos, b_cnts):
                            if cnt_b > 1:
                                acts_out[pos] = select_shop_bundle_kl(
                                    logits[pos], cm[pos], b_cands[off : off + cnt_b], b_vals[off : off + cnt_b], b_cands[off], kl_beta=0.15
                                )
                            off += cnt_b

                run_overs, _, _, _ = vec.step_active_batch(active, acts_out)
                next_active: list[int] = []
                for s_i, ro in zip(active, run_overs):
                    steps[s_i] += 1
                    if not ro and steps[s_i] < 2200:
                        next_active.append(s_i)
                active = next_active

            details = vec.slot_details()
            for s_i, row in enumerate(details):
                floors_out[c0 + s_i] = float(row[1])
        return floors_out

    # 1) Run the 6 Shop policies over all items x len(crn_seeds)
    jobs_pol: list[tuple[int, str, list[int] | None, int, int]] = []
    for it_idx, it in enumerate(items):
        for cseed in crn_seeds:
            base_cseed = int(cseed) * 10007 + it_idx * 131
            jobs_pol.append((it_idx, "greedy", None, it["ascension"], base_cseed))
            jobs_pol.append((it_idx, "k1_live", None, it["ascension"], base_cseed))
            jobs_pol.append((it_idx, "fixed", it["plan_k2_full_b015"], it["ascension"], base_cseed))
            jobs_pol.append((it_idx, "fixed", it["plan_k2_top6_b030"], it["ascension"], base_cseed))
            jobs_pol.append((it_idx, "fixed", it["plan_k2_top6_b060"], it["ascension"], base_cseed))
            jobs_pol.append((it_idx, "fixed", it["plan_k2_top6_b100"], it["ascension"], base_cseed))

    res_pol = _run_jobs(jobs_pol).reshape(len(items), len(crn_seeds), len(policy_names))
    mean_per_item = res_pol.mean(axis=1)  # [N, 6]

    # 2) Run Oracle candidate bundles over items x len(crn_seeds) for Split-Half Oracle + V_pub correlation
    jobs_orc: list[tuple[int, str, list[int] | None, int, int]] = []
    orc_offsets: list[tuple[int, int]] = []
    for it_idx, it in enumerate(items):
        start_o = len(jobs_orc)
        for o_seq in it["oracle_seqs"]:
            for cseed in crn_seeds:
                base_cseed = int(cseed) * 10007 + it_idx * 131
                jobs_orc.append((it_idx, "fixed", o_seq, it["ascension"], base_cseed))
        orc_offsets.append((start_o, len(it["oracle_seqs"])))
    res_orc = _run_jobs(jobs_orc)

    # Split-half unbiased Oracle: pick best bundle on seed 0 -> evaluate on seed 1 (and vice versa if >=2 seeds)
    orc_split_floors: list[float] = []
    greedy_split_floors: list[float] = []
    v_diffs: list[float] = []
    q_diffs: list[float] = []
    ns = len(crn_seeds)
    for it_idx, it in enumerate(items):
        st_o, n_o = orc_offsets[it_idx]
        mat = res_orc[st_o : st_o + n_o * ns].reshape(n_o, ns)  # [n_o, ns]
        v_arr = np.asarray(it["oracle_vposts"], dtype=np.float64)
        q_mean = mat.mean(axis=1)
        for k in range(1, n_o):
            v_diffs.append(float(v_arr[k] - v_arr[0]))
            q_diffs.append(float(q_mean[k] - q_mean[0]))
        if ns >= 2:
            b0 = int(np.argmax(mat[:, 0]))
            b1 = int(np.argmax(mat[:, 1]))
            orc_split_floors.append(0.5 * (float(mat[b0, 1]) + float(mat[b1, 0])))
            greedy_split_floors.append(float(mean_per_item[it_idx, 0]))
        else:
            orc_split_floors.append(float(np.max(mat[:, 0])))
            greedy_split_floors.append(float(mean_per_item[it_idx, 0]))

    # Summarize all metrics (All shops + Divergent-only subset for K1)
    div_mask = np.asarray([bool(it["k1_diverged"]) for it in items], dtype=bool)
    out_summary: dict[str, Any] = {
        "n_shops": len(items),
        "n_k1_diverged": int(div_mask.sum()),
        "n_crn_seeds": ns,
        "policies": {},
        "split_half_oracle": {},
        "v_pub_signal": {},
    }
    greedy_all = mean_per_item[:, 0]
    for p_i, pname in enumerate(policy_names):
        arr = mean_per_item[:, p_i]
        diff = arr - greedy_all
        se = float(diff.std(ddof=1) / np.sqrt(max(1, len(diff))))
        div_d = diff[div_mask] if np.any(div_mask) else np.zeros((1,), dtype=np.float64)
        div_se = float(div_d.std(ddof=1) / np.sqrt(max(1, len(div_d)))) if len(div_d) > 1 else 0.0
        out_summary["policies"][pname] = {
            "mean_floor": round(float(arr.mean()), 4),
            "dFloor_vs_greedy": round(float(diff.mean()), 4),
            "se_vs_greedy": round(se, 4),
            "wlt": [int((diff > 1e-6).sum()), int((diff < -1e-6).sum()), int((np.abs(diff) <= 1e-6).sum())],
            "k1_div_dFloor": round(float(div_d.mean()), 4),
            "k1_div_se": round(div_se, 4),
            "k1_div_wlt": [
                int((div_d > 1e-6).sum()),
                int((div_d < -1e-6).sum()),
                int((np.abs(div_d) <= 1e-6).sum()),
            ],
        }

    orc_diff = np.asarray(orc_split_floors) - np.asarray(greedy_split_floors)
    orc_se = float(orc_diff.std(ddof=1) / np.sqrt(max(1, len(orc_diff)))) if len(orc_diff) > 1 else 0.0
    out_summary["split_half_oracle"] = {
        "oracle_floor": round(float(np.mean(orc_split_floors)), 4),
        "greedy_floor": round(float(np.mean(greedy_split_floors)), 4),
        "ceiling_dFloor": round(float(orc_diff.mean()), 4),
        "se": round(orc_se, 4),
    }
    vd = np.asarray(v_diffs, dtype=np.float64)
    qd = np.asarray(q_diffs, dtype=np.float64)
    corr = float(np.corrcoef(vd, qd)[0, 1]) if (len(vd) > 2 and vd.std() > 1e-9 and qd.std() > 1e-9) else 0.0
    # Spearman rank corr
    vr = np.argsort(np.argsort(vd)).astype(np.float64)
    qr = np.argsort(np.argsort(qd)).astype(np.float64)
    spearman = float(np.corrcoef(vr, qr)[0, 1]) if len(vd) > 2 else 0.0
    sign_agree = float(np.mean((vd > 0) == (qd > 0))) if len(vd) > 0 else 0.0
    out_summary["v_pub_signal"] = {
        "n_bundle_pairs_vs_leave": int(len(vd)),
        "pearson_dV_vs_dFloor": round(corr, 4),
        "spearman_dV_vs_dFloor": round(spearman, 4),
        "sign_agree_pct": round(sign_agree * 100.0, 2),
        "mean_abs_dV": round(float(np.mean(np.abs(vd))), 5) if len(vd) else 0.0,
        "mean_abs_dFloor": round(float(np.mean(np.abs(qd))), 3) if len(qd) else 0.0,
    }
    return out_summary


def main() -> int:
    assert_engine_matches("probe_shop_knapsack_crn")
    import sts_rust_engine as sts  # noqa: E402

    configure_training_process(affinity="auto", boost_priority=True, disable_eco_qos=True)
    ap = argparse.ArgumentParser(description="R1 CRN Shop Knapsack Diagnostic Probe")
    ap.add_argument("--ckpt", type=str, default="checkpoints/epoch12_champ/latest_unified.pt")
    ap.add_argument("--per-tier", type=int, default=100, help="Shop states per Ascension tier (A0 + A5)")
    ap.add_argument("--seed-start", type=int, default=402001)
    ap.add_argument("--out", type=str, default="scratch/probe_shop_knapsack_crn.json")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    net = _load_net(Path(args.ckpt), dev, prefer_ema=True)
    staging = PinnedWireStaging(512, dev, include_priv=False)

    items: list[dict[str, Any]] = []
    for idx, asc in enumerate((0, 5)):
        snaps = _collect_shop_snapshots(
            sts, net, dev, staging, ascension=asc, target_shops=int(args.per_tier), seed_start=int(args.seed_start) + idx * 5000
        )
        print(f"[R1-PROBE] Collected {len(snaps)} non-trivial Shop states at A{asc}", flush=True)
        items.extend(snaps)

    _score_bundle_paths(sts, net, dev, staging, items)
    res = _rollout_policies_crn(sts, net, dev, staging, items, crn_seeds=[90001, 90002])
    res["elapsed_s"] = round(time.perf_counter() - t0, 2)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    print("\n================ [R1 SHOP KNAPSACK CRN PROBE] ================", flush=True)
    print(f"Shops={res['n_shops']} | K1_diverged={res['n_k1_diverged']} | CRN seeds={res['n_crn_seeds']} | wall={res['elapsed_s']}s")
    for pname, ps in res["policies"].items():
        print(
            f"  {pname:14s}: floor={ps['mean_floor']:5.2f} dF={ps['dFloor_vs_greedy']:+6.3f}+/-{ps['se_vs_greedy']:.3f} "
            f"W/L/T={ps['wlt']} | K1-div dF={ps['k1_div_dFloor']:+6.3f}+/-{ps['k1_div_se']:.3f} {ps['k1_div_wlt']}"
        )
    orc = res["split_half_oracle"]
    vp = res["v_pub_signal"]
    print(f"  Split-Half Oracle Ceiling: {orc['oracle_floor']:.2f} vs Greedy {orc['greedy_floor']:.2f} => {orc['ceiling_dFloor']:+.3f}+/-{orc['se']:.3f}")
    print(
        f"  V_pub Signal (n={vp['n_bundle_pairs_vs_leave']}): Pearson={vp['pearson_dV_vs_dFloor']:+.4f} "
        f"Spearman={vp['spearman_dV_vs_dFloor']:+.4f} SignAgree={vp['sign_agree_pct']:.1f}% mean|dV|={vp['mean_abs_dV']:.4f}"
    )
    print("==============================================================\n", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
