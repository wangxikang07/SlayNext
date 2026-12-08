"""Evaluate UnifiedNet checkpoints on low-variance Combat Bench & Macro Bench."""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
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
from slay_next.search import run_is_tree_batch_rust_stats  # noqa: E402
from slay_next.training.unified_ppo import PinnedWireStaging, UNIFIED_WIRE_BYTES, decode_wire_contiguous  # noqa: E402
from tools.eval_is_tree import _load_net  # noqa: E402


def _kendall_tau(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    conc = 0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0.0 or dy == 0.0:
                continue
            if (dx > 0.0 and dy > 0.0) or (dx < 0.0 and dy < 0.0):
                conc += 1
            else:
                disc += 1
    denom = conc + disc
    return float((conc - disc) / denom) if denom > 0 else 0.0


def _compute_vpub_tau_by_act(
    acts: Sequence[int],
    v_pubs: Sequence[float],
    q_maxs: Sequence[float],
) -> tuple[float | None, dict[str, dict[str, Any]]]:
    """Compute within-Act weighted mean Kendall's tau and per-Act breakdown for `v_pub` vs `q_max`."""
    by_act: dict[int, tuple[list[float], list[float]]] = {}
    for a, vp, qm in zip(acts, v_pubs, q_maxs):
        a_i = int(a)
        if a_i <= 0:
            continue
        vs, qs = by_act.setdefault(a_i, ([], []))
        vs.append(float(vp))
        qs.append(float(qm))
    tau_by_act: dict[str, dict[str, Any]] = {}
    w_sum = 0.0
    n_sum = 0
    for a_i, (vs, qs) in sorted(by_act.items()):
        t_val = _kendall_tau(vs, qs)
        tau_by_act[f"act{a_i}"] = {"n": len(vs), "tau": t_val}
        if len(vs) >= 2:
            w_sum += t_val * len(vs)
            n_sum += len(vs)
    within_tau = (w_sum / float(n_sum)) if n_sum > 0 else None
    return within_tau, tau_by_act


def _replay_prefixes(sts_mod: Any, cases: list[dict[str, Any]]) -> Any:
    """Create `RustVecUnifiedEnv` from case seeds and replay each `action_prefix` cleanly."""
    seeds = [int(c["seed"]) for c in cases]
    asc = int(cases[0]["ascension"]) if cases else 10
    vec = sts_mod.RustVecUnifiedEnv.from_seeds(
        seeds,
        scaffold_keys=0,
        ascension_level=asc,
        interactive_unified=True,
    )
    max_len = max((len(c["action_prefix"]) for c in cases), default=0)
    for t in range(max_len):
        step_slots = [i for i, c in enumerate(cases) if t < len(c["action_prefix"])]
        step_acts = [int(cases[i]["action_prefix"][t]) for i in step_slots]
        vec.encode_active_batch(step_slots, 1)
        vec.step_active_batch(step_slots, step_acts)
    return vec


def eval_combat_bench(
    sts_mod: Any,
    net: Any,
    device: torch.device,
    cases: list[dict[str, Any]],
    *,
    sims: int = 32,
    skip_search: bool = False,
    vpub_rel_dv_eps: float = 0.0,
) -> dict[str, Any]:
    if not cases:
        return {"n": 0}
    amp_enabled = device.type == "cuda"

    def _run_arm(use_search: bool) -> list[dict[str, Any]]:
        vec = _replay_prefixes(sts_mod, cases)
        n = len(cases)
        staging = PinnedWireStaging(max(64, min(256, n)), device, include_priv=False) if amp_enabled else None
        tb = sts_mod.RustIsTreeBatch() if use_search else None
        entry_bseqs = vec.slot_battle_ids()
        for s_i, c in enumerate(cases):
            vec.reseed_slot_crn(s_i, int(c["crn_seed"]))

        entry_hps: dict[int, int] = {}
        active = list(range(n))
        outcomes: dict[int, dict[str, Any]] = {}
        steps = 0
        while active and steps < 250:
            steps += 1
            wire_buf, _, dec_types, _, _, _, hps, _ = vec.encode_active_batch(active, 1)
            n_act = len(active)
            for pos, s_i in enumerate(active):
                if s_i not in entry_hps:
                    entry_hps[s_i] = int(hps[pos])

            if staging is not None and n_act <= staging._cap:
                t_in, _ = staging.stage_to_device(wire_buf, n_act, priv_mat=None)
            else:
                arr = decode_wire_contiguous(wire_buf, n_act, privs=None, copy=True, int32_indices=False)
                t_in = {k: torch.from_numpy(v).to(device) for k, v in arr.items() if k != "priv_feats"}
            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
                logits_t = out["logits"].float()
                vals_np = out["value"].float().cpu().numpy()
                logits_np = logits_t.cpu().numpy()
                acts = [int(a) for a in logits_t.argmax(dim=-1).tolist()]

            if use_search and tb is not None:
                c_pos = [pos for pos, dt in enumerate(dec_types) if int(dt) == 0]
                if c_pos:
                    c_slots = [active[pos] for pos in c_pos]
                    c_seeds = [int(cases[s_i]["crn_seed"] + steps * 97 + s_i) for s_i in c_slots]
                    tb.clear()
                    is_factored_c = bool(getattr(net, "use_factored_combat_critic", False))
                    dyn_kw: dict[str, Any] = {
                        "pub_res_at_terminal": bool(getattr(net, "use_combat_res_head", False)) and (not is_factored_c),
                        "unified_vpub_terminal": bool(is_factored_c),
                    }
                    if float(vpub_rel_dv_eps) > 0.0:
                        dyn_kw["vpub_rel_dv_eps"] = float(vpub_rel_dv_eps)
                    tb.spawn_from_vec(
                        vec,
                        c_slots,
                        int(sims),
                        c_seeds,
                        np.ascontiguousarray(logits_np[c_pos], dtype=np.float32).tobytes(),
                        np.ascontiguousarray(vals_np[c_pos], dtype=np.float32).tobytes(),
                        kl_beta=0.02,
                        uncertainty_gate=0.98,
                        leaf_mode=1,
                        auto_end_turn=True,
                        enable_dag=False,
                        max_root_actions=4,
                        **dyn_kw,
                    )
                    _, best_acts, _, _, _ = run_is_tree_batch_rust_stats(tb, net, device, max_batch=512)
                    for pos, b_act in zip(c_pos, best_acts):
                        acts[pos] = int(b_act)

            run_overs, run_wons, _, _ = vec.step_active_batch(active, acts)
            new_bseqs = vec.slot_battle_ids()
            next_active: list[int] = []
            ended_won_slots: list[int] = []
            ended_lost: dict[int, int] = {}
            for pos, (s_i, r_ov, r_won) in enumerate(zip(active, run_overs, run_wons)):
                cur_bseq = int(new_bseqs[s_i])
                if r_ov or cur_bseq != int(entry_bseqs[s_i]):
                    won = bool(r_won) if r_ov else True
                    ehp = entry_hps.get(s_i, int(cases[s_i]["hp"]))
                    if won and not r_ov:
                        ended_won_slots.append(s_i)
                    elif won and r_ov:
                        ended_won_slots.append(s_i)
                    else:
                        ended_lost[s_i] = ehp
                else:
                    next_active.append(s_i)
            for s_i, ehp in ended_lost.items():
                outcomes[s_i] = {"won": False, "hp_rem": 0, "hp_lost": ehp, "entry_hp": ehp}
            if ended_won_slots:
                _, _, _, _, _, _, post_hps, _ = vec.encode_active_batch(ended_won_slots, 1)
                for s_i, post_hp in zip(ended_won_slots, post_hps):
                    ehp = entry_hps.get(s_i, int(cases[s_i]["hp"]))
                    hp_rem = max(0, int(post_hp))
                    hp_lost = max(0, ehp - hp_rem)
                    outcomes[s_i] = {"won": True, "hp_rem": hp_rem, "hp_lost": hp_lost, "entry_hp": ehp}
            active = next_active

        for s_i in active:
            ehp = entry_hps.get(s_i, int(cases[s_i]["hp"]))
            outcomes[s_i] = {"won": False, "hp_rem": 0, "hp_lost": ehp, "entry_hp": ehp}
        return [outcomes[i] for i in range(n)]

    pure_rows = _run_arm(False)
    pure_win = float(np.mean([1.0 if r["won"] else 0.0 for r in pure_rows]))
    pure_hp_lost = float(np.mean([r["hp_lost"] for r in pure_rows]))
    res: dict[str, Any] = {
        "n": len(cases),
        "pure": {"win_rate": pure_win, "mean_hp_lost": pure_hp_lost},
    }
    if not skip_search:
        tree_rows = _run_arm(True)
        tree_win = float(np.mean([1.0 if r["won"] else 0.0 for r in tree_rows]))
        tree_hp_lost = float(np.mean([r["hp_lost"] for r in tree_rows]))
        hp_diff = np.array([tr["hp_rem"] - pr["hp_rem"] for tr, pr in zip(tree_rows, pure_rows)], dtype=np.float64)
        mean_d = float(np.mean(hp_diff))
        se_d = float(np.std(hp_diff, ddof=1) / math.sqrt(len(cases))) if len(cases) > 1 else 0.0
        z_d = mean_d / se_d if se_d > 1e-12 else 0.0
        res["is_tree"] = {"win_rate": tree_win, "mean_hp_lost": tree_hp_lost}
        res["paired_hp_saved"] = {"delta": mean_d, "se": se_d, "z": z_d}
    return res


def eval_macro_bench(
    sts_mod: Any,
    net: Any,
    device: torch.device,
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    if not cases:
        return {"n": 0}
    amp_enabled = device.type == "cuda"
    vec = _replay_prefixes(sts_mod, cases)
    slots = list(range(len(cases)))
    wire_buf, _, _, _, _, _, _, _ = vec.encode_active_batch(slots, 1)
    arr = decode_wire_contiguous(wire_buf, len(slots), privs=None, copy=True, int32_indices=False)
    t_in = {k: torch.from_numpy(v).to(device) for k, v in arr.items() if k != "priv_feats"}
    with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        out = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
        logits_np = out["logits"].float().cpu().numpy()
        v_pubs = out["value"].float().cpu().numpy().tolist()

    top1_hits: list[float] = []
    top3_hits: list[float] = []
    regrets: list[float] = []
    norm_regrets: list[float] = []
    conf_hits_tot = 0
    conf_pairs_tot = 0
    q_max_list: list[float] = []
    v_pub_list: list[float] = []
    case_acts: list[int] = []
    by_dt: dict[str, dict[str, Any]] = {}

    for i, c in enumerate(cases):
        cands = [int(a) for a in c["cand_actions"]]
        q_ref = [float(q) for q in c["q_ref"]]
        q_se = [float(s) for s in c["q_se"]] if isinstance(c.get("q_se"), list) and len(c["q_se"]) == len(q_ref) else None
        if len(cands) < 2 or len(cands) != len(q_ref):
            continue
        sub_logits = [float(logits_np[i, a]) for a in cands]
        pred_pos = int(np.argmax(sub_logits))
        best_q = float(max(q_ref))
        worst_q = float(min(q_ref))
        spread_q = max(1e-6, best_q - worst_q)
        ref_pos = int(np.argmax(q_ref))
        order_q = np.argsort(-np.array(q_ref, dtype=np.float64))
        rank = int(np.where(order_q == pred_pos)[0][0]) + 1
        hit = 1.0 if pred_pos == ref_pos else 0.0
        hit3 = 1.0 if rank <= min(3, len(cands)) else 0.0
        reg = max(0.0, best_q - q_ref[pred_pos])
        nreg = reg / spread_q

        c_hits = 0
        c_pairs = 0
        if q_se is not None:
            for a_i in range(len(cands)):
                for b_i in range(a_i + 1, len(cands)):
                    dq = q_ref[a_i] - q_ref[b_i]
                    se_ab = math.sqrt(q_se[a_i] ** 2 + q_se[b_i] ** 2)
                    if abs(dq) >= 1.5 * se_ab and abs(dq) > 1e-9:
                        c_pairs += 1
                        dl = sub_logits[a_i] - sub_logits[b_i]
                        if (dl > 0.0 and dq > 0.0) or (dl < 0.0 and dq < 0.0):
                            c_hits += 1

        top1_hits.append(hit)
        top3_hits.append(hit3)
        regrets.append(reg)
        norm_regrets.append(nreg)
        conf_hits_tot += c_hits
        conf_pairs_tot += c_pairs
        q_max_list.append(best_q)
        v_pub_list.append(float(v_pubs[i]))
        case_acts.append(int(c.get("act", 0)))
        dname = str(c.get("decision_name", c.get("decision_type")))
        bucket = by_dt.setdefault(dname, {"hits": [], "hits3": [], "regrets": [], "norm_regrets": [], "conf_hits": 0, "conf_pairs": 0})
        bucket["hits"].append(hit)
        bucket["hits3"].append(hit3)
        bucket["regrets"].append(reg)
        bucket["norm_regrets"].append(nreg)
        bucket["conf_hits"] += c_hits
        bucket["conf_pairs"] += c_pairs

    within_tau, tau_by_act = _compute_vpub_tau_by_act(case_acts, v_pub_list, q_max_list)
    v_pub_by_act: dict[str, dict[str, Any]] = {}
    for a_i in sorted({int(a) for a in case_acts if int(a) > 0}):
        vals_a = np.asarray([vp for a, vp in zip(case_acts, v_pub_list) if int(a) == a_i], dtype=np.float64)
        v_pub_by_act[f"act{a_i}"] = {
            "n": int(vals_a.size),
            "mean": float(np.mean(vals_a)),
            "std": float(np.std(vals_a)),
            "min": float(np.min(vals_a)),
            "max": float(np.max(vals_a)),
        }
    return {
        "n": len(top1_hits),
        "top1_agreement": float(np.mean(top1_hits)) if top1_hits else 0.0,
        "top3_agreement": float(np.mean(top3_hits)) if top3_hits else 0.0,
        "mean_regret": float(np.mean(regrets)) if regrets else 0.0,
        "mean_norm_regret": float(np.mean(norm_regrets)) if norm_regrets else 0.0,
        "confident_pairs": int(conf_pairs_tot),
        "confident_pair_acc": (float(conf_hits_tot) / float(conf_pairs_tot)) if conf_pairs_tot > 0 else None,
        "v_pub_kendall_tau": _kendall_tau(v_pub_list, q_max_list),
        "v_pub_kendall_tau_within_act": within_tau,
        "v_pub_kendall_tau_by_act": tau_by_act,
        "v_pub_by_act": v_pub_by_act,
        "by_decision": {
            k: {
                "n": len(v["hits"]),
                "top1": float(np.mean(v["hits"])),
                "top3": float(np.mean(v["hits3"])),
                "regret": float(np.mean(v["regrets"])),
                "norm_regret": float(np.mean(v["norm_regrets"])),
                "confident_pairs": int(v["conf_pairs"]),
                "confident_pair_acc": (float(v["conf_hits"]) / float(v["conf_pairs"])) if v["conf_pairs"] > 0 else None,
            }
            for k, v in by_dt.items()
        },
    }


def main() -> int:
    assert_engine_matches("eval_component_benches")
    import sts_rust_engine as sts  # noqa: E402

    ap = argparse.ArgumentParser(description="Evaluate UnifiedNet checkpoint on Combat & Macro Benches.")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--combat-bench", type=str, default="data/benches/combat_bench_a10.json")
    ap.add_argument("--macro-bench", type=str, default="data/benches/macro_bench_a10.json")
    ap.add_argument("--sims", type=int, default=32)
    ap.add_argument("--skip-search", action="store_true")
    ap.add_argument("--skip-combat", action="store_true")
    ap.add_argument("--skip-macro", action="store_true")
    ap.add_argument("--vpub-rel-dv-eps", type=float, default=None, help="Override Route A relative dv floor eps (default: auto from checkpoint provenance, else 0.0)")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    net = _load_net(Path(args.ckpt), device, prefer_ema=(not args.no_ema))
    saved_knobs = getattr(net, "_ckpt_provenance_knobs", None) or {}
    eff_vpub_rel_dv_eps = (
        float(args.vpub_rel_dv_eps)
        if args.vpub_rel_dv_eps is not None
        else float(saved_knobs.get("vpub_rel_dv_eps", 0.0) or 0.0)
    )

    def _load_cases(p_str: str) -> list[dict[str, Any]]:
        p = Path(p_str)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            return []
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("sim_version") and doc["sim_version"] != SIM_VERSION:
            raise ValueError(f"Bench {p} sim_version={doc['sim_version']!r} != current {SIM_VERSION!r}")
        return list(doc.get("cases") or [])

    c_cases = [] if bool(args.skip_combat) else _load_cases(args.combat_bench)
    m_cases = [] if bool(args.skip_macro) else _load_cases(args.macro_bench)

    c_res = eval_combat_bench(
        sts,
        net,
        device,
        c_cases,
        sims=int(args.sims),
        skip_search=bool(args.skip_search),
        vpub_rel_dv_eps=eff_vpub_rel_dv_eps,
    )
    m_res = eval_macro_bench(sts, net, device, m_cases)
    report = {
        "sim_version": SIM_VERSION,
        "ckpt": Path(args.ckpt).as_posix(),
        "vpub_rel_dv_eps": eff_vpub_rel_dv_eps,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "combat_bench": c_res,
        "macro_bench": m_res,
    }

    print(f"[BENCH-EVAL] Combat: {json.dumps(c_res)}")
    print(f"[BENCH-EVAL] Macro : {json.dumps(m_res)}")
    if args.out:
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = ROOT / out_p
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
