"""Phase 2 Gate Runner: Gate 4 (Shop Beam), Gate 5 (IS-Tree Distill), Gate 6 (Fork + Factored Critic)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import SIM_VERSION, assert_engine_matches  # noqa: E402
from slay_next.training.unified_ppo import decode_wire_batch, decode_wire_contiguous  # noqa: E402
from tools.eval_is_tree import _load_net, _run_arm  # noqa: E402
from tools.run_overhaul_gates_p1 import paired_stats, run_train_arm  # noqa: E402


def _eval_shop_arm(
    sts,
    net,
    device: torch.device,
    seeds: list[int],
    shop_beam: int,
    max_depth: int = 4,
) -> dict:
    net.eval()
    floors: list[int] = []
    shop_decisions = 0
    shop_visits = 0
    shop_buys = 0
    shop_sec = 0.0
    act1 = 0
    wins = 0

    for seed in seeds:
        env = sts.RustFullRunEnv(seed=int(seed), shaping_coef=0.0)
        steps = 0
        seen_shop = False
        while steps < 2500:
            ph = str(env.phase_str())
            if ph in ("GAME_OVER", "VICTORY"):
                break
            if ph == "SHOP":
                seen_shop = True
                shop_decisions += 1
                if shop_beam > 0:
                    t0 = time.perf_counter()
                    first_acts, packed_wires = env.shop_beam_candidates(width=shop_beam, max_depth=max_depth)
                    k = len(first_acts)
                    if k > 0:
                        arr = decode_wire_contiguous(packed_wires, k)
                        t_in = {kn: torch.from_numpy(kv).to(device) for kn, kv in arr.items() if kn != "priv_feats"}
                        with torch.inference_mode():
                            out = net(t_in, hl_detach=True, use_priv=False)
                            vals = out["v_pub"].detach().cpu().numpy()
                        best_idx = int(np.argmax(vals))
                        chosen_native = int(first_acts[best_idx])
                    else:
                        chosen_native = 99
                    shop_sec += time.perf_counter() - t0
                    if chosen_native != 99:
                        shop_buys += 1
                    env.step_macro(chosen_native)
                    steps += 1
                    continue

            wire, _, m_map, dec_t = env.get_unified_wire(1)
            arr = decode_wire_batch([wire], privs=None)
            t_in = {k: torch.from_numpy(v).to(device) for k, v in arr.items() if k != "priv_feats"}
            with torch.inference_mode():
                out = net(t_in, hl_detach=True, use_priv=False)
                act = int(out["logits"][0].argmax().item())
            if dec_t in (0, 8):
                env.step_battle_sparse(act)
            else:
                native = int(m_map[act]) if act < len(m_map) else int(m_map[0])
                if ph == "SHOP" and native != 99:
                    shop_buys += 1
                env.step_macro(native)
            steps += 1

        if seen_shop:
            shop_visits += 1
        fl = int(env.get_current_floor())
        a = int(env.get_act())
        won = str(env.phase_str()) == "VICTORY"
        floors.append(fl)
        if a >= 2 or fl > 16 or won:
            act1 += 1
        if won:
            wins += 1

    n = float(max(1, len(seeds)))
    return {
        "avg_floor": round(float(np.mean(floors)), 4),
        "max_floor": int(np.max(floors)),
        "act1_clear": round(float(act1) / n, 4),
        "win_rate": round(float(wins) / n, 4),
        "runs_with_shop": int(shop_visits),
        "shop_decisions": int(shop_decisions),
        "shop_buys": int(shop_buys),
        "shop_ms_per_dec": round(1000.0 * shop_sec / float(max(1, shop_decisions)), 4) if shop_beam > 0 else 0.0,
        "floors": floors,
    }


def run_gate4(sts, device: torch.device, out_dir: Path, games: int, eval_seeds: int) -> int:
    warmup_dir = out_dir / "g4_shop_warmup"
    ckpt = warmup_dir / "latest_unified.pt"
    if not ckpt.exists():
        ckpt, _ = run_train_arm(
            warmup_dir,
            ["--pub-value-mode", "mse", "--ema-kl-coef", "0.01", "--eval-every", "1024"],
            games=games,
            seed=404,
        )
    net = _load_net(ckpt, device, prefer_ema=True)
    seeds = [202641 + i for i in range(eval_seeds)]
    arm0 = _eval_shop_arm(sts, net, device, seeds, shop_beam=0)
    arm6 = _eval_shop_arm(sts, net, device, seeds, shop_beam=6)
    p = paired_stats(arm0["floors"], arm6["floors"])
    passes = (
        p["delta"] > 0.0
        and p["ci95_lo"] > -abs(p["ci95_hi"])
        and arm6["shop_ms_per_dec"] < 10.0
        and arm0["shop_decisions"] > 0
    )
    dec = "default_shop_beam=6" if passes else "default_shop_beam=0_opt_in"
    report = {
        "gate": "Gate 4",
        "sim_version": SIM_VERSION,
        "ckpt": str(ckpt),
        "eval_seeds": eval_seeds,
        "arm_beam0": {k: v for k, v in arm0.items() if k != "floors"},
        "arm_beam6": {k: v for k, v in arm6.items() if k != "floors"},
        "paired": p,
        "passes_gate": bool(passes),
        "decision": dec,
    }
    (out_dir / "gate4_shop_beam.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[GATE 4]", json.dumps(report, indent=2))
    return 0


def run_gate5(
    sts, device: torch.device, out_dir: Path, wall_sec: float, eval_seeds: int, eval_only: bool = False
) -> int:
    seeds = [202651 + i for i in range(eval_seeds)]
    arms_cfg = {
        "baseline": [
            "--pub-value-mode", "mse",
            "--ema-kl-coef", "0.01",
            "--max-wall-sec", str(wall_sec),
            "--tree-distill-frac", "0.0",
        ],
        "distill": [
            "--pub-value-mode", "mse",
            "--ema-kl-coef", "0.01",
            "--max-wall-sec", str(wall_sec),
            "--tree-distill-frac", "0.15",
            "--tree-distill-sims", "8",
            "--tree-distill-coef", "0.10",
        ],
    }
    results = {}
    for name, flags in arms_cfg.items():
        arm_dir = out_dir / f"g5_{name}"
        latest = arm_dir / "latest_unified.pt"
        if eval_only and latest.exists():
            ckpt = latest
            blob = torch.load(str(ckpt), map_location="cpu", weights_only=False)
            train_summary = {"reused_ckpt": True, "games": int(blob.get("games_done", 0)), "steps": int(blob.get("step", 0))}
        else:
            ckpt, train_summary = run_train_arm(arm_dir, flags, games=100000, seed=505)
        net = _load_net(ckpt, device, prefer_ema=True)
        pure = _run_arm(sts, net, device, seeds, use_search=False, sims=0, max_batch=64, kl_beta=0.06, uncertainty_gate=0.90)
        tree = _run_arm(sts, net, device, seeds, use_search=True, sims=32, max_batch=64, kl_beta=0.06, uncertainty_gate=0.90)
        results[name] = {
            "train_summary": train_summary,
            "pure": {k: v for k, v in pure.items() if k != "floors"},
            "tree": {k: v for k, v in tree.items() if k != "floors"},
            "pure_floors": pure["floors"],
            "tree_floors": tree["floors"],
        }

    p_pure = paired_stats(results["baseline"]["pure_floors"], results["distill"]["pure_floors"])
    p_tree = paired_stats(results["baseline"]["tree_floors"], results["distill"]["tree_floors"])
    passes = p_pure["delta"] > 0.0 and p_tree["delta"] > 0.0
    dec = "default_tree_distill_frac=0.15" if passes else "default_tree_distill_frac=0.0_opt_in"
    report = {
        "gate": "Gate 5",
        "sim_version": SIM_VERSION,
        "wall_sec_per_arm": wall_sec,
        "eval_seeds": eval_seeds,
        "arms": {k: {ak: av for ak, av in v.items() if not ak.endswith("_floors")} for k, v in results.items()},
        "paired_pure": p_pure,
        "paired_tree": p_tree,
        "passes_gate": bool(passes),
        "decision": dec,
    }
    (out_dir / "gate5_tree_distill.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[GATE 5]", json.dumps(report, indent=2))
    return 0


def run_gate6(sts, device: torch.device, out_dir: Path, games: int, eval_seeds: int) -> int:
    seeds = [202661 + i for i in range(eval_seeds)]
    arms_cfg = {
        "baseline": [
            "--pub-value-mode", "mse",
            "--ema-kl-coef", "0.01",
            "--tree-distill-frac", "0.15",
            "--fork-frac", "0.0",
        ],
        "fork25": [
            "--pub-value-mode", "mse",
            "--ema-kl-coef", "0.01",
            "--tree-distill-frac", "0.15",
            "--fork-frac", "0.25",
        ],
        "factored": [
            "--pub-value-mode", "mse",
            "--ema-kl-coef", "0.01",
            "--tree-distill-frac", "0.15",
            "--fork-frac", "0.0",
            "--use-factored-macro-critic",
        ],
    }
    results = {}
    for name, flags in arms_cfg.items():
        arm_dir = out_dir / f"g6_{name}"
        ckpt, train_summary = run_train_arm(arm_dir, flags, games=games, seed=606)
        net = _load_net(ckpt, device, prefer_ema=True)
        pure = _run_arm(sts, net, device, seeds, use_search=False, sims=0, max_batch=64, kl_beta=0.06, uncertainty_gate=0.90)
        tree = _run_arm(sts, net, device, seeds, use_search=True, sims=32, max_batch=64, kl_beta=0.06, uncertainty_gate=0.90)
        results[name] = {
            "train_summary": train_summary,
            "pure": {k: v for k, v in pure.items() if k != "floors"},
            "tree": {k: v for k, v in tree.items() if k != "floors"},
            "pure_floors": pure["floors"],
            "tree_floors": tree["floors"],
        }

    base = results["baseline"]
    comp = {}
    decisions = {}
    for cand in ("fork25", "factored"):
        p_pure = paired_stats(base["pure_floors"], results[cand]["pure_floors"])
        p_tree = paired_stats(base["tree_floors"], results[cand]["tree_floors"])
        passes = p_pure["delta"] > 0.0 and p_tree["delta"] >= 0.0
        comp[f"{cand}_vs_baseline"] = {"paired_pure": p_pure, "paired_tree": p_tree, "passes_gate": passes}
        decisions[cand] = passes

    dec_fork = "default_fork_frac=0.25" if decisions["fork25"] else "default_fork_frac=0.0_opt_in"
    dec_fact = "default_use_factored_macro_critic=true" if decisions["factored"] else "default_use_factored_macro_critic=false_opt_in"
    report = {
        "gate": "Gate 6",
        "sim_version": SIM_VERSION,
        "games_per_arm": games,
        "eval_seeds": eval_seeds,
        "arms": {k: {ak: av for ak, av in v.items() if not ak.endswith("_floors")} for k, v in results.items()},
        "comparisons": comp,
        "decision_fork": dec_fork,
        "decision_factored": dec_fact,
    }
    (out_dir / "gate6_fork_factored.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[GATE 6]", json.dumps(report, indent=2))
    return 0


def main() -> int:
    assert_engine_matches("run_overhaul_gates_p2")
    import sts_rust_engine as sts  # noqa: E402

    ap = argparse.ArgumentParser(description="Phase 2 Overhaul Gates (Gate 4..6)")
    ap.add_argument("--gate", type=int, required=True, choices=[4, 5, 6])
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--wall-sec", type=float, default=180.0)
    ap.add_argument("--eval-seeds", type=int, default=100)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "scratch" / "overhaul_gates"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.gate == 4:
        return run_gate4(sts, device, out_dir, games=args.games, eval_seeds=args.eval_seeds)
    if args.gate == 5:
        return run_gate5(
            sts, device, out_dir, wall_sec=args.wall_sec, eval_seeds=args.eval_seeds, eval_only=args.eval_only
        )
    return run_gate6(sts, device, out_dir, games=args.games, eval_seeds=args.eval_seeds)


if __name__ == "__main__":
    raise SystemExit(main())
