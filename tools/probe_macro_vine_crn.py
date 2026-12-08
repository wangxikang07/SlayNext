"""Stage 2 Diagnostic Probe (R6): MacroVine CRN Horizon Coherence & Per-Floor Reseeding.

Captures 100 real non-trivial macro states from `epoch12_champ` and evaluates each group
under TWO independent CRN `vine_seed`s across `horizon_floors in {3, 6, 9, 12}` for both
`per_floor_crn=False` (legacy single root seed) and `per_floor_crn=True`.
Reports cross-seed Kendall tau, Top-1 agreement %, group Q spread, and throughput.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import assert_engine_matches
from slay_next.models.unified_net import N_CANDS
from slay_next.training.sys_perf import configure_training_process
from slay_next.training.unified_ppo import PinnedWireStaging, UNIFIED_WIRE_BYTES, decode_wire_contiguous
from slay_next.training.macro_vine import run_macro_vine_batch
from tools.eval_is_tree import _load_net


def _kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return 1.0
    conc = 0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = float(x[i] - x[j])
            dy = float(y[i] - y[j])
            if abs(dx) < 1e-7 or abs(dy) < 1e-7:
                continue
            if dx * dy > 0:
                conc += 1
            else:
                disc += 1
    tot = conc + disc
    return float(conc - disc) / float(tot) if tot > 0 else 0.0


def _collect_macro_snapshots(
    sts: Any,
    net: Any,
    device: torch.device,
    staging: PinnedWireStaging,
    target_groups: int = 100,
    seed_start: int = 408001,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    batch = 96
    vec = sts.RustVecUnifiedEnv.from_seeds(
        list(range(seed_start, seed_start + batch)),
        scaffold_keys=0,
        ascension_level=5,
        interactive_unified=True,
    )
    active = list(range(batch))
    steps = [0] * batch
    while active and len(items) < target_groups:
        raw_w, _, dec_types, _, acts, floors, _, _ = vec.encode_active_batch(active, 1)
        mv = memoryview(raw_w)
        t_in, cm = staging.stage_to_device(mv, len(active), priv_mat=None)
        with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)["logits"].float().cpu().numpy()
        cm_c = cm[: len(active)].copy()
        acts_out = [int(np.argmax(np.where(cm_c[p] >= 0.5, logits[p], -1e9))) for p in range(len(active))]

        for pos, s_i in enumerate(active):
            dt = int(dec_types[pos])
            n_legal = int((cm_c[pos] >= 0.5).sum())
            if dt in (1, 2, 3, 5, 7) and n_legal >= 2 and (steps[s_i] % 7 == 0):
                items.append(
                    {
                        "snapshot": vec.capture_run_snapshot(s_i),
                        "dec_type": dt,
                        "act": int(acts[pos]),
                        "floor": int(floors[pos]),
                        "root_logits": logits[pos].copy(),
                        "root_cm": cm_c[pos].copy(),
                    }
                )
                if len(items) >= target_groups:
                    break
        ro, _, _, _ = vec.step_active_batch(active, acts_out)
        next_active = []
        for s_i, r in zip(active, ro):
            steps[s_i] += 1
            if not r and steps[s_i] < 2000:
                next_active.append(s_i)
        active = next_active
    return items[:target_groups]


def _eval_vine_horizon(
    sts: Any,
    net: Any,
    device: torch.device,
    items: list[dict[str, Any]],
    horizon: int,
    per_floor_crn: bool,
    seed_offset: int,
) -> tuple[list[list[float]], float, float]:
    n = len(items)
    vec = sts.RustVecUnifiedEnv(k_envs=n, base_seed=1, scaffold_keys=0, ascension_level=5)
    for i, it in enumerate(items):
        vec.reset_slot_fork(i, it["snapshot"], 500000 + i)
    vec.encode_batch(1)  # initialize last_macro_map and last_dec_type on slots
    vb = sts.RustMacroVineBatch(
        floor_bonus=0.005,
        act_clear_bonus=0.25,
        win_reward=1.0,
        max_steps=max(160, horizon * 30),
        reward_mode="act4_decoupled",
        per_floor_crn=bool(per_floor_crn),
    )
    t0 = time.perf_counter()
    vb.spawn_from_vec(
        vec,
        list(range(n)),
        [seed_offset + i * 7919 for i in range(n)],
        horizon_floors=int(horizon),
        require_elite_or_boss=False,
        to_boss=False,
    )
    # Run lockstep rollout + bootstrap exact Q per branch
    from collections import defaultdict

    amp_enabled = device.type == "cuda"
    while True:
        raw_w, _, branch_ids = vb.encode_active()
        m = len(branch_ids)
        if m == 0:
            break
        acts_out: list[int] = []
        for s0 in range(0, m, 512):
            s1 = min(m, s0 + 512)
            arr = decode_wire_contiguous(memoryview(raw_w)[s0 * UNIFIED_WIRE_BYTES : s1 * UNIFIED_WIRE_BYTES], s1 - s0, privs=None, copy=True, int32_indices=False)
            t_in = {k: torch.from_numpy(v).to(device) for k, v in arr.items() if k != "priv_feats"}
            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                acts_chunk = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)["logits"].float().argmax(dim=-1).tolist()
            acts_out.extend(int(a) for a in acts_chunk)
        if int(vb.step_active(branch_ids, acts_out)) == 0:
            break

    boot_vals: dict[int, float] = {}
    b_wires, b_priv_flat, b_ids, _, _ = vb.encode_bootstrap()
    mb = len(b_ids)
    if mb > 0:
        b_priv = np.asarray(b_priv_flat, dtype=np.float32).reshape(mb, 48)
        vals_all: list[float] = []
        for s0 in range(0, mb, 512):
            s1 = min(mb, s0 + 512)
            arr = decode_wire_contiguous(memoryview(b_wires)[s0 * UNIFIED_WIRE_BYTES : s1 * UNIFIED_WIRE_BYTES], s1 - s0, privs=b_priv[s0:s1], copy=True, int32_indices=False)
            t_in = {k: torch.from_numpy(v).to(device) for k, v in arr.items()}
            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                vals_all.extend(net(t_in, hl_detach=True, use_priv=True, compute_aux=False)["value"].float().cpu().tolist())
        for bid, v in zip(b_ids, vals_all):
            boot_vals[int(bid)] = float(v)

    gids, _cands, rews, terms, _wons = vb.finish_summary()
    grouped: dict[int, list[float]] = defaultdict(list)
    for b_idx, (gid, rew, is_term) in enumerate(zip(gids, rews, terms)):
        q = float(rew) + (0.0 if bool(is_term) else boot_vals.get(b_idx, 0.0))
        grouped[int(gid)].append(q)
    dt = time.perf_counter() - t0
    q_lists = [grouped[i] for i in range(n) if i in grouped and len(grouped[i]) >= 2]
    spreads = [float(max(qs) - min(qs)) for qs in q_lists]
    return q_lists, float(np.median(spreads)) if spreads else 0.0, dt * 1000.0 / max(1, len(q_lists))


def main() -> int:
    assert_engine_matches("probe_macro_vine_crn")
    import sts_rust_engine as sts  # noqa: E402

    configure_training_process(affinity="auto", boost_priority=True, disable_eco_qos=True)
    ap = argparse.ArgumentParser(description="R6 MacroVine CRN Horizon Coherence Probe")
    ap.add_argument("--ckpt", type=str, default="checkpoints/epoch12_champ/latest_unified.pt")
    ap.add_argument("--n-states", type=int, default=100)
    ap.add_argument("--out", type=str, default="scratch/probe_macro_vine_crn.json")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dev = torch.device(args.device)
    net = _load_net(Path(args.ckpt), dev, prefer_ema=True)
    staging = PinnedWireStaging(256, dev, include_priv=False)
    items = _collect_macro_snapshots(sts, net, dev, staging, target_groups=int(args.n_states))
    print(f"\n[R6-PROBE] Collected {len(items)} macro states", flush=True)

    report: dict[str, Any] = {"n_states": len(items), "results": {}}
    print("\n================ [R6 MACRO VINE CRN COHERENCE] ================", flush=True)
    for per_floor in (False, True):
        lbl = "per_floor_crn" if per_floor else "single_root_rng"
        report["results"][lbl] = {}
        for h in (3, 6, 9, 12):
            qa, spr_a, ms_a = _eval_vine_horizon(sts, net, dev, items, h, per_floor, seed_offset=700001)
            qb, spr_b, ms_b = _eval_vine_horizon(sts, net, dev, items, h, per_floor, seed_offset=900001)
            taus = []
            top1 = []
            for a_i, b_i in zip(qa, qb):
                if len(a_i) == len(b_i) and len(a_i) >= 2:
                    xa = np.asarray(a_i, dtype=np.float64)
                    xb = np.asarray(b_i, dtype=np.float64)
                    taus.append(_kendall_tau(xa, xb))
                    top1.append(1.0 if int(np.argmax(xa)) == int(np.argmax(xb)) else 0.0)
            row = {
                "mean_tau": round(float(np.mean(taus)), 4),
                "top1_agree_pct": round(float(np.mean(top1)) * 100.0, 1),
                "median_spread": round(0.5 * (spr_a + spr_b), 4),
                "ms_per_group": round(0.5 * (ms_a + ms_b), 2),
            }
            report["results"][lbl][f"h{h}"] = row
            print(
                f"  {lbl:15s} h={h:2d} | Kendall_tau={row['mean_tau']:+.4f} | Top1_agree={row['top1_agree_pct']:5.1f}% | "
                f"spread_p50={row['median_spread']:.4f} | {row['ms_per_group']:.1f}ms/grp",
                flush=True,
            )
    print("==============================================================\n", flush=True)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
