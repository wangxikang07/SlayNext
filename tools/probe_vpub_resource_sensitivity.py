"""Stage 1 Diagnostic Probe (R4): Counterfactual `V_pub` Sensitivity to Cross-Combat Resources.

Harvests 200 diverse combat frames from `epoch12_champ` across Act 1-4 (A0 & A5),
uses Rust `probe_mutate_combat_wire` for exact schema-preserving perturbations
(`FairyInABottle`, `BloodPotion`, `StrengthPotion`, `+4 MaxHP`, `+25 Gold`, `PenNib=9`),
and checks whether `mode=1` `V_pub` ALREADY prices those resources implicitly.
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
from slay_next.training.sys_perf import configure_training_process
from slay_next.training.unified_ppo import PinnedWireStaging, UNIFIED_WIRE_BYTES
from tools.eval_is_tree import _load_net


def _greedy_action(logits: np.ndarray, cm: np.ndarray) -> int:
    return int(np.argmax(np.where(cm >= 0.5, logits, -1e9)))


def _eval_wire_vals(
    net: Any,
    device: torch.device,
    staging: PinnedWireStaging,
    wires: list[bytes],
    batch_sz: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vals: list[np.ndarray] = []
    vtacs: list[np.ndarray] = []
    vress: list[np.ndarray] = []
    amp = device.type == "cuda"
    for i0 in range(0, len(wires), batch_sz):
        chunk = wires[i0 : i0 + batch_sz]
        raw = b"".join(chunk)
        t_in, _ = staging.stage_to_device(raw, len(chunk), priv_mat=None)
        with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
        v_tot = out["value"].float().cpu().numpy()
        v_tac = out.get("v_tactical")
        v_res = out.get("v_res")
        vals.append(v_tot)
        vtacs.append(v_tac.float().cpu().numpy() if v_tac is not None else v_tot)
        vress.append(v_res.float().cpu().numpy() if v_res is not None else np.zeros_like(v_tot))
    cat = lambda xs: np.concatenate(xs, axis=0) if len(xs) > 1 else xs[0]
    return cat(vals), cat(vtacs), cat(vress)


def main() -> int:
    assert_engine_matches("probe_vpub_resource_sensitivity")
    import sts_rust_engine as sts  # noqa: E402

    configure_training_process(affinity="auto", boost_priority=True, disable_eco_qos=True)
    ap = argparse.ArgumentParser(description="R4 V_pub Cross-Combat Resource Sensitivity Probe")
    ap.add_argument("--ckpt", type=str, default="checkpoints/epoch12_champ/latest_unified.pt")
    ap.add_argument("--target-combats", type=int, default=200)
    ap.add_argument("--seed-start", type=int, default=405001)
    ap.add_argument("--out", type=str, default="scratch/probe_vpub_resources.json")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device(args.device)
    net = _load_net(Path(args.ckpt), dev, prefer_ema=True)
    staging = PinnedWireStaging(512, dev, include_priv=False)

    mutations = [
        ("base", "none", 0, 0, False),
        ("fairy", "set_fairy", 0, 0, False),
        ("blood", "set_blood", 0, 0, False),
        ("strength_pot", "set_strength", 0, 0, False),
        ("max_hp_p4", "none", 4, 0, False),
        ("gold_p25", "none", 0, 25, False),
        ("pen_nib9", "none", 0, 0, True),
    ]
    collected_wires_m1: dict[str, list[bytes]] = {m[0]: [] for m in mutations}
    collected_wires_m0: dict[str, list[bytes]] = {m[0]: [] for m in mutations}
    target = int(args.target_combats)

    for tier_i, asc in enumerate((0, 5)):
        tier_tgt = (target // 2) * (tier_i + 1)
        vec = sts.RustVecUnifiedEnv.from_seeds(
            list(range(args.seed_start + tier_i * 500, args.seed_start + tier_i * 500 + 96)),
            scaffold_keys=3,  # include Act 1..4 combats
            ascension_level=asc,
            interactive_unified=True,
        )
        active = list(range(96))
        steps = [0] * 96
        seen_keys: set[tuple[int, int, int]] = set()
        while active and len(collected_wires_m1["base"]) < tier_tgt:
            raw_w, _, dec_types, _, acts, floors, _, _ = vec.encode_active_batch(active, 1)
            mv = memoryview(raw_w)
            logits_l = []
            cm_l = []
            for s0 in range(0, len(active), 256):
                s1 = min(len(active), s0 + 256)
                t_in, cm_h = staging.stage_to_device(mv[s0 * UNIFIED_WIRE_BYTES : s1 * UNIFIED_WIRE_BYTES], s1 - s0, priv_mat=None)
                with torch.inference_mode(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    out = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
                logits_l.append(out["logits"].float().cpu().numpy())
                cm_l.append(cm_h[: s1 - s0].copy())
            logits = np.concatenate(logits_l, axis=0)
            cm = np.concatenate(cm_l, axis=0)
            acts_out = [_greedy_action(logits[i], cm[i]) for i in range(len(active))]

            for pos, s_i in enumerate(active):
                if int(dec_types[pos]) == 0 and (steps[s_i] % 3 == 1):
                    key = (s_i, int(acts[pos]), int(floors[pos]))
                    if key not in seen_keys and int(floors[pos]) >= 2:
                        seen_keys.add(key)
                        for m_name, pop, d_hp, d_gold, pen9 in mutations:
                            w1, w0 = vec.probe_mutate_combat_wire(s_i, pop, d_hp, d_gold, pen9)
                            collected_wires_m1[m_name].append(bytes(w1))
                            collected_wires_m0[m_name].append(bytes(w0))
                        if len(collected_wires_m1["base"]) >= tier_tgt:
                            break

            ro, _, _, _ = vec.step_active_batch(active, acts_out)
            next_active = []
            for s_i, r in zip(active, ro):
                steps[s_i] += 1
                if not r and steps[s_i] < 2000:
                    next_active.append(s_i)
            active = next_active

    n_got = len(collected_wires_m1["base"])
    eval_m1 = {m[0]: _eval_wire_vals(net, dev, staging, collected_wires_m1[m[0]]) for m in mutations}
    eval_m0 = {m[0]: _eval_wire_vals(net, dev, staging, collected_wires_m0[m[0]]) for m in mutations}
    vals_m1 = {k: v[0] for k, v in eval_m1.items()}
    vtac_m1 = {k: v[1] for k, v in eval_m1.items()}
    vres_m1 = {k: v[2] for k, v in eval_m1.items()}
    vals_m0 = {k: v[0] for k, v in eval_m0.items()}

    rust_ref = {
        "fairy": 0.160,
        "blood": 0.056,
        "strength_pot": 0.050,
        "max_hp_p4": 0.048,
        "gold_p25": 0.030,
        "pen_nib9": 0.012,
    }
    has_res_head = bool(getattr(net, "use_combat_res_head", False))
    report: dict[str, Any] = {
        "n_combats": n_got,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "has_combat_res_head": has_res_head,
        "mutations": {},
    }
    base1 = vals_m1["base"]
    base1_tac = vtac_m1["base"]
    base1_res = vres_m1["base"]
    base0 = vals_m0["base"]
    print("\n================ [R4 V_PUB RESOURCE SENSITIVITY PROBE] ================", flush=True)
    print(
        f"Combats={n_got} | base_V(mode=1)={base1.mean():.4f} (tac={base1_tac.mean():.4f}, res={base1_res.mean():.4f}) "
        f"| base_V(mode=0)={base0.mean():.4f}"
    )
    for m_name, *_ in mutations[1:]:
        d1 = vals_m1[m_name] - base1
        dtac1 = vtac_m1[m_name] - base1_tac
        dres1 = vres_m1[m_name] - base1_res
        d0 = vals_m0[m_name] - base0
        se1 = float(d1.std(ddof=1) / np.sqrt(max(1, len(d1))))
        seres1 = float(dres1.std(ddof=1) / np.sqrt(max(1, len(dres1))))
        se0 = float(d0.std(ddof=1) / np.sqrt(max(1, len(d0))))
        pos1 = float(np.mean(d1 > 1e-4)) * 100.0
        posres1 = float(np.mean(dres1 > 1e-4)) * 100.0
        pos0 = float(np.mean(d0 > 1e-4)) * 100.0
        report["mutations"][m_name] = {
            "rust_ref": rust_ref.get(m_name, 0.0),
            "m1_mean_dV": round(float(d1.mean()), 5),
            "m1_se": round(se1, 5),
            "m1_p50_dV": round(float(np.median(d1)), 5),
            "m1_pos_pct": round(pos1, 1),
            "m1_tac_dV": round(float(dtac1.mean()), 5),
            "m1_res_dV": round(float(dres1.mean()), 5),
            "m1_res_se": round(seres1, 5),
            "m1_res_pos_pct": round(posres1, 1),
            "m0_mean_dV": round(float(d0.mean()), 5),
            "m0_se": round(se0, 5),
            "m0_pos_pct": round(pos0, 1),
        }
        res_msg = f" [tac={dtac1.mean():+.4f} res={dres1.mean():+.4f}+/-{seres1:.4f}({posres1:4.1f}%)]" if has_res_head else ""
        print(
            f"  {m_name:13s} (Rust~{rust_ref[m_name]:.3f}) | mode=1 dV={d1.mean():+.4f}+/-{se1:.4f} (pos {pos1:4.1f}%){res_msg} | "
            f"mode=0 dV={d0.mean():+.4f}+/-{se0:.4f} (pos {pos0:4.1f}%)",
            flush=True,
        )
    print("=======================================================================\n", flush=True)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
