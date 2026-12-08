"""Phase 1 Gate Runner: Gate 2 (v_pub MSE vs HL-Gauss/Blend) & Gate 3 (EMA KL Anchor)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import SIM_VERSION, assert_engine_matches
from slay_next.export.export_onnx import UNIFIED_INPUT_NAMES, export_unified_onnx
from slay_next.models.factory import UnifiedModel
from slay_next.models.unified_net import (
    CAND_FEAT_DIM,
    N_CANDS,
    N_CORE,
    N_POOLS,
    POOL_CAP,
    POOL_FEAT_DIM,
    TOK_FEAT_DIM,
)
from slay_next.training.unified_ppo import decode_wire_batch
from tools.eval_is_tree import _load_net, _run_arm


def paired_stats(a: list[int], b: list[int]) -> dict[str, float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_b - arr_a
    mean_d = float(np.mean(diff))
    se_d = float(np.std(diff, ddof=1) / np.sqrt(max(1, len(diff)))) if len(diff) > 1 else 0.0
    ci_lo = mean_d - 1.96 * se_d
    ci_hi = mean_d + 1.96 * se_d
    return {
        "n": int(len(diff)),
        "mean_a": round(float(np.mean(arr_a)), 4),
        "mean_b": round(float(np.mean(arr_b)), 4),
        "delta": round(mean_d, 4),
        "se": round(se_d, 4),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "wins_b": int(np.sum(diff > 0)),
        "losses_b": int(np.sum(diff < 0)),
        "ties": int(np.sum(diff == 0)),
    }


def measure_ort_latency_ms(net: UnifiedModel, n_iters: int = 80, batch_size: int = 8) -> float:
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as tmp:
        onnx_p = str(Path(tmp) / "gate_tmp.onnx")
        export_unified_onnx(net, onnx_p, opset=17)
        sess = ort.InferenceSession(onnx_p, providers=["CPUExecutionProvider"])
        feed = {
            "tok_ints": np.zeros((batch_size, N_CORE, 4), dtype=np.int64),
            "tok_feats": np.zeros((batch_size, N_CORE, TOK_FEAT_DIM), dtype=np.float32),
            "pool_ids": np.zeros((batch_size, N_POOLS, POOL_CAP), dtype=np.int64),
            "pool_feats": np.zeros((batch_size, N_POOLS, POOL_CAP, POOL_FEAT_DIM), dtype=np.float32),
            "pool_counts": np.ones((batch_size, N_POOLS), dtype=np.float32),
            "cand_refs": np.zeros((batch_size, N_CANDS, 4), dtype=np.int64),
            "cand_feats": np.zeros((batch_size, N_CANDS, CAND_FEAT_DIM), dtype=np.float32),
            "cand_mask": np.ones((batch_size, N_CANDS), dtype=np.float32),
            "mode_decision": np.zeros((batch_size, 2), dtype=np.int64),
            "pw_ints": np.zeros((batch_size, 32, 2), dtype=np.int64),
            "pw_feats": np.zeros((batch_size, 32, 4), dtype=np.float32),
            "mv_ints": np.zeros((batch_size, 16, 2), dtype=np.int64),
            "mv_feats": np.zeros((batch_size, 16, 8), dtype=np.float32),
        }
        for _ in range(15):
            sess.run(None, feed)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            sess.run(None, feed)
        return round((time.perf_counter() - t0) * 1000.0 / float(n_iters), 4)


def measure_vpub_calibration_rmse(sts, net: UnifiedModel, device: torch.device, seeds: list[int]) -> float:
    net.eval()
    sq_errs: list[float] = []
    for s in seeds[:20]:
        env = sts.RustFullRunEnv(seed=int(s), shaping_coef=0.0)
        traj_preds: list[float] = []
        traj_rews: list[float] = []
        steps = 0
        while steps < 2500:
            ph = str(env.phase_str())
            if ph in ("GAME_OVER", "VICTORY"):
                break
            wire, _, m_map, dec_t = env.get_unified_wire(1)
            arr = decode_wire_batch([wire], privs=None)
            t_in = {k: torch.from_numpy(v).to(device) for k, v in arr.items() if k != "priv_feats"}
            with torch.inference_mode():
                out = net(t_in, hl_detach=True, use_priv=False)
                act = int(out["logits"][0].argmax().item())
                vp = float(out["v_pub"][0].item())
            cur_fl = int(env.get_current_floor())
            cur_act = int(env.get_act())
            if dec_t in (0, 8):
                env.step_battle_sparse(act)
            else:
                env.step_macro(int(m_map[act]) if act < len(m_map) else int(m_map[0]))
            new_fl = int(env.get_current_floor())
            new_act = int(env.get_act())
            won = str(env.phase_str()) == "VICTORY"
            rew = max(0, new_fl - cur_fl) * 0.005 + (0.25 if new_act > cur_act else 0.0) + (1.0 if won else 0.0)
            traj_preds.append(vp)
            traj_rews.append(rew)
            steps += 1
        # Monte Carlo return-to-go calibration RMSE on v_pub
        g = 0.0
        for p, r in zip(reversed(traj_preds), reversed(traj_rews)):
            g += r
            sq_errs.append((p - g) ** 2)
    return round(float(np.sqrt(np.mean(sq_errs))) if sq_errs else 0.0, 4)


def run_train_arm(ckpt_dir: Path, extra_flags: list[str], games: int = 512, seed: int = 42) -> tuple[Path, dict]:
    cmd = [
        sys.executable,
        str(ROOT / "slay_next" / "training" / "train_unified.py"),
        "--games", str(games),
        "--k-envs", "64",
        "--target-decisions", "2048",
        "--minibatch", "512",
        "--grad-accum", "2",
        "--epochs", "4",
        "--eval-seeds", "10",
        "--eval-every", "0",
        "--seed", str(seed),
        "--ckpt-dir", str(ckpt_dir),
    ] + extra_flags
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Arm {ckpt_dir} failed:\n{proc.stdout}\n{proc.stderr}")
    done_line = ""
    for line in proc.stdout.splitlines():
        if line.startswith("[UNIFIED][DONE]"):
            done_line = line[len("[UNIFIED][DONE]"):].strip()
    return ckpt_dir / "latest_unified.pt", (json.loads(done_line) if done_line else {})


def main() -> int:
    assert_engine_matches("run_overhaul_gates_p1")
    import sts_rust_engine as sts  # noqa: E402

    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--eval-seeds", type=int, default=50)
    ap.add_argument("--eval-only", action="store_true", help="Re-evaluate existing checkpoints under EMA without retraining")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [202611 + i for i in range(int(args.eval_seeds))]
    out_dir = ROOT / "scratch" / "overhaul_gates"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- GATE 2: v_pub MSE vs HL-Gauss vs Blend ----------------
    g2_arms = {}
    for mode in ("mse", "hl", "blend"):
        arm_dir = out_dir / f"g2_{mode}"
        flags = ["--pub-value-mode", mode, "--pub-hl-beta-end", "1.0"]
        if args.eval_only and (arm_dir / "latest_unified.pt").exists():
            ckpt = arm_dir / "latest_unified.pt"
            train_summary = {"reused_ckpt": True}
        else:
            ckpt, train_summary = run_train_arm(arm_dir, flags, games=args.games, seed=101)
        net = _load_net(ckpt, device, prefer_ema=True)
        if mode == "blend":
            with torch.no_grad():
                net.pub_hl_beta.fill_(1.0)
        pure = _run_arm(sts, net, device, seeds, use_search=False, sims=0, max_batch=8, kl_beta=0.06, uncertainty_gate=0.90)
        tree = _run_arm(sts, net, device, seeds, use_search=True, sims=32, max_batch=8, kl_beta=0.06, uncertainty_gate=0.90)
        cal_rmse = measure_vpub_calibration_rmse(sts, net, device, seeds)
        ort_ms = measure_ort_latency_ms(net)
        g2_arms[mode] = {
            "train_summary": train_summary,
            "cal_rmse": cal_rmse,
            "ort_ms": ort_ms,
            "pure": {k: v for k, v in pure.items() if k != "floors"},
            "tree": {k: v for k, v in tree.items() if k != "floors"},
            "tree_floors": tree["floors"],
            "pure_floors": pure["floors"],
        }

    mse_arm = g2_arms["mse"]
    g2_comp = {}
    best_g2_mode = "mse"
    for cand in ("hl", "blend"):
        c_arm = g2_arms[cand]
        p_tree = paired_stats(mse_arm["tree_floors"], c_arm["tree_floors"])
        ort_ratio = c_arm["ort_ms"] / max(1e-6, mse_arm["ort_ms"])
        passes = (
            c_arm["cal_rmse"] < mse_arm["cal_rmse"]
            and p_tree["ci95_lo"] >= -1.5
            and p_tree["delta"] >= 0.0
            and ort_ratio < 1.08
        )
        g2_comp[f"{cand}_vs_mse"] = {
            "paired_tree": p_tree,
            "cal_rmse_delta": round(c_arm["cal_rmse"] - mse_arm["cal_rmse"], 4),
            "ort_ratio": round(ort_ratio, 4),
            "passes_gate": passes,
        }
        if passes:
            best_g2_mode = cand

    g2_report = {
        "gate": "Gate 2",
        "sim_version": SIM_VERSION,
        "games_per_arm": args.games,
        "eval_seeds": args.eval_seeds,
        "arms": {k: {ak: av for ak, av in v.items() if not ak.endswith("_floors")} for k, v in g2_arms.items()},
        "comparisons": g2_comp,
        "decision": f"default_pub_value_mode={best_g2_mode}",
        "default_pub_value_mode": best_g2_mode,
    }
    (out_dir / "gate2_hl_vpub.json").write_text(json.dumps(g2_report, indent=2), encoding="utf-8")
    print("[GATE 2]", json.dumps(g2_report, indent=2))

    # ---------------- GATE 3: EMA KL Anchor Sweep ----------------
    g3_arms = {}
    for coef in (0.0, 0.01, 0.03):
        tag = f"kl_{str(coef).replace('.', '_')}"
        arm_dir = out_dir / f"g3_{tag}"
        flags = ["--pub-value-mode", best_g2_mode, "--ema-kl-coef", str(coef)]
        if args.eval_only and (arm_dir / "latest_unified.pt").exists():
            ckpt = arm_dir / "latest_unified.pt"
            train_summary = {"reused_ckpt": True}
        else:
            ckpt, train_summary = run_train_arm(arm_dir, flags, games=args.games, seed=202)
        net = _load_net(ckpt, device, prefer_ema=True)
        pure = _run_arm(sts, net, device, seeds, use_search=False, sims=0, max_batch=8, kl_beta=0.06, uncertainty_gate=0.90)
        tree = _run_arm(sts, net, device, seeds, use_search=True, sims=32, max_batch=8, kl_beta=0.06, uncertainty_gate=0.90)
        g3_arms[str(coef)] = {
            "train_summary": train_summary,
            "pure": {k: v for k, v in pure.items() if k != "floors"},
            "tree": {k: v for k, v in tree.items() if k != "floors"},
            "pure_floors": pure["floors"],
            "tree_floors": tree["floors"],
        }

    base_g3 = g3_arms["0.0"]
    g3_comp = {}
    best_ema_coef = 0.0
    best_delta = -1e9
    for coef_s in ("0.01", "0.03"):
        c_arm = g3_arms[coef_s]
        p_pure = paired_stats(base_g3["pure_floors"], c_arm["pure_floors"])
        p_tree = paired_stats(base_g3["tree_floors"], c_arm["tree_floors"])
        passes = p_pure["delta"] >= 0.0 and p_tree["delta"] >= 0.0
        g3_comp[f"{coef_s}_vs_0.0"] = {"paired_pure": p_pure, "paired_tree": p_tree, "passes_gate": passes}
        if passes and (p_pure["delta"] + p_tree["delta"]) > best_delta:
            best_delta = p_pure["delta"] + p_tree["delta"]
            best_ema_coef = float(coef_s)

    g3_report = {
        "gate": "Gate 3",
        "sim_version": SIM_VERSION,
        "games_per_arm": args.games,
        "eval_seeds": args.eval_seeds,
        "pub_value_mode": best_g2_mode,
        "arms": {k: {ak: av for ak, av in v.items() if not ak.endswith("_floors")} for k, v in g3_arms.items()},
        "comparisons": g3_comp,
        "decision": f"default_ema_kl_coef={best_ema_coef}",
        "default_ema_kl_coef": best_ema_coef,
    }
    (out_dir / "gate3_ema_kl.json").write_text(json.dumps(g3_report, indent=2), encoding="utf-8")
    print("[GATE 3]", json.dumps(g3_report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
