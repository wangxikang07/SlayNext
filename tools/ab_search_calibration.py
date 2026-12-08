"""Paired 200-seed ablation & search calibration over Rust MCTS parameters.

Compares combinations of `(search_root, gumbel_noise, search_prior, prior_tau, leaf_value_blend)`
on identical dungeon seeds and checkpoints so panel variance cancels out via pairing.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))

from slay_next.engine_version import assert_engine_matches
import sts_rust_engine as E
import torch

import copy
from slay_next.models.entity_transformer import EntityTransformer, graft_battle_obs_weights
from slay_next.models.macro_scorer import MacroCritic, MacroScorer, graft_critic_state_dict, graft_scorer_state_dict
from slay_next.training.macro_ppo import BATTLE_ACTION_DIM, BATTLE_OBS_DIM, INPUT_DIM, OBS_DIM
from slay_next.training.playout_coevolve import LEAF_VALUE_W_COUNT
from slay_next.training.rollout_worker import play_coevolve_game


@dataclass(frozen=True)
class CalibrationArm:
    name: str
    search_root: str = "puct"
    gumbel_noise: float = 0.0
    search_prior: bool = False
    prior_tau: float = 1.0
    leaf_value_blend: float = 0.0
    leaf_truncate_turns: int = 6


DEFAULT_CALIBRATION_ARMS: tuple[CalibrationArm, ...] = (
    CalibrationArm("puct_noprior_ref", "puct", 0.0, False, 1.0, 0.0),
    CalibrationArm("puct_prior_tau10", "puct", 0.0, True, 1.0, 0.0),
    CalibrationArm("puct_prior_tau16", "puct", 0.0, True, 1.6, 0.0),
    CalibrationArm("gumbel_noprior", "gumbel", 0.0, False, 1.0, 0.0),
    CalibrationArm("gumbel_prior_tau16", "gumbel", 0.5, True, 1.6, 0.0),
    CalibrationArm("puct_leaf_blend03", "puct", 0.0, True, 1.6, 0.3),
    CalibrationArm("gumbel_leaf_blend03", "gumbel", 0.0, True, 1.6, 0.3),
)

_CAL_STATE: dict = {}


def _graft_macro_col416(sd_macro: dict) -> dict:
    sd = copy.deepcopy(sd_macro)
    w = sd.get("net.0.weight")
    if isinstance(w, torch.Tensor) and w.dim() == 2 and w.shape[1] >= 420:
        with torch.no_grad():
            sd["net.0.weight"][:, 416] = 0.0
    return sd


def _graft_battle_potions_76(sd_66: dict) -> dict:
    sd_76 = copy.deepcopy(sd_66)
    w_old = sd_66["potion_head.2.weight"]
    b_old = sd_66["potion_head.2.bias"]
    w_new = torch.zeros(25, w_old.shape[1], dtype=w_old.dtype, device=w_old.device)
    b_new = torch.zeros(25, dtype=b_old.dtype, device=b_old.device)
    w_new[0:15] = w_old[0:15]
    b_new[0:15] = b_old[0:15]
    for slot in (3, 4):
        for target in range(5):
            idx = slot * 5 + target
            refs = [s * 5 + target for s in range(3)]
            w_new[idx] = w_old[refs].mean(dim=0)
            b_new[idx] = b_old[refs].mean()
    sd_76["potion_head.2.weight"] = w_new
    sd_76["potion_head.2.bias"] = b_new
    return sd_76


def _load_models(macro_ckpt: str | None, battle_ckpt: str | None, untrained: bool) -> tuple[MacroScorer, MacroCritic, EntityTransformer]:
    macro_net = None
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).eval()
    battle_net = EntityTransformer(
        obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4,
    ).eval()
    if untrained:
        return MacroScorer(input_dim=INPUT_DIM, aux_dim=4).eval(), critic, battle_net

    m_path = Path(macro_ckpt or (ROOT / "checkpoints" / "coevolution" / "best_macro.pt"))
    if not m_path.exists():
        m_path = ROOT / "checkpoints" / "coevolution" / "latest_macro.pt"
    if m_path.exists():
        m_blob = torch.load(m_path, map_location="cpu", weights_only=False)
        m_sd = m_blob.get("ema") or m_blob.get("net") or m_blob
        exp_in_dim = int(m_sd["net.0.weight"].shape[1]) if isinstance(m_sd.get("net.0.weight"), torch.Tensor) else 0
        if exp_in_dim in (780, 788, 791) and not str(m_blob.get("sim_version", "") if isinstance(m_blob, dict) else "").endswith("epoch2"):
            m_sd = _graft_macro_col416(m_sd)
        inferred_e = int(m_sd["cand_embed.weight"].shape[0]) if isinstance(m_sd.get("cand_embed.weight"), torch.Tensor) else 32
        q_t = m_sd.get("deck_embed.query")
        inferred_q = (1 if q_t.dim() == 1 else int(q_t.shape[0])) if isinstance(q_t, torch.Tensor) else None
        deck_mode = "tokens" if "deck_embed.slot" in m_sd else ("mlp" if "deck_embed.0.weight" in m_sd else None)
        m_sd = graft_scorer_state_dict(
            m_sd, target_obs_dim=OBS_DIM, embed_dim=inferred_e, target_aux_dim=4,
            deck_mode=deck_mode, target_deck_queries=inferred_q,
        )
        macro_net = MacroScorer(
            input_dim=INPUT_DIM, aux_dim=4, embed_dim=inferred_e,
            deck_mode=deck_mode, deck_queries=inferred_q,
        ).eval()
        macro_net.load_state_dict(m_sd, strict=False)
        if isinstance(m_blob, dict) and m_blob.get("critic") is not None:
            critic.load_state_dict(graft_critic_state_dict(m_blob["critic"], target_obs_dim=OBS_DIM, target_aux_dim=4), strict=False)
    if macro_net is None:
        macro_net = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).eval()

    b_path = Path(battle_ckpt or (ROOT / "checkpoints" / "coevolution" / "best_battle.pt"))
    if not b_path.exists():
        b_path = ROOT / "checkpoints" / "coevolution" / "latest_battle.pt"
    if b_path.exists():
        b_blob = torch.load(b_path, map_location="cpu", weights_only=False)
        b_sd = b_blob.get("ema") or b_blob.get("model_state_dict") or b_blob
        if isinstance(b_sd.get("potion_head.2.weight"), torch.Tensor) and b_sd["potion_head.2.weight"].shape[0] == 15:
            b_sd = _graft_battle_potions_76(b_sd)
        battle_net.load_state_dict(graft_battle_obs_weights(b_sd, target_obs_dim=BATTLE_OBS_DIM), strict=False)

    return macro_net, critic, battle_net


def _parse_optional_float_vec(raw, field: str) -> list[float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Playout sidecar field {field!r} must be a list or null, got {type(raw).__name__}")
    out: list[float] = []
    for x in raw:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError(f"Playout sidecar field {field!r} contains non-numeric entry {x!r}")
        out.append(float(x))
    return out


def _playout_sidecar_has_leaf(playout_path: str | None) -> bool:
    if not playout_path:
        return False
    p = Path(playout_path)
    if not p.exists():
        return False
    try:
        blob = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(blob, dict):
            return False
        leaf = blob.get("leaf_value_weights")
        return (
            isinstance(leaf, list)
            and len(leaf) == LEAF_VALUE_W_COUNT
            and all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x)) for x in leaf)
        )
    except Exception:
        return False


def _apply_playout_sidecar(playout_path: str | None) -> None:
    if not playout_path:
        if hasattr(E, "set_leaf_value_weights"):
            E.set_leaf_value_weights(None)
        return
    p = Path(playout_path)
    if not p.exists():
        if hasattr(E, "set_leaf_value_weights"):
            E.set_leaf_value_weights(None)
        return
    blob = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(blob, dict):
        raise ValueError("Playout sidecar JSON must be an object")
    w = _parse_optional_float_vec(blob.get("weights"), "weights")
    nnue = _parse_optional_float_vec(blob.get("nnue_weights"), "nnue_weights")
    leaf = _parse_optional_float_vec(blob.get("leaf_value_weights"), "leaf_value_weights")
    if w is not None:
        E.set_playout_nnue_weights(w, nnue, leaf)
        if leaf is None and hasattr(E, "set_leaf_value_weights"):
            E.set_leaf_value_weights(None)
    elif leaf is not None:
        E.set_leaf_value_weights(leaf)
    elif hasattr(E, "set_leaf_value_weights"):
        E.set_leaf_value_weights(None)


def _apply_arm_config(arm: CalibrationArm) -> tuple[float, int]:
    E.set_search_root_mode(arm.search_root)
    E.set_gumbel_noise(float(arm.gumbel_noise))
    E.set_search_prior_tau(float(arm.prior_tau))
    E.set_leaf_value_blend(float(arm.leaf_value_blend))
    E.set_leaf_truncate_turns(int(arm.leaf_truncate_turns))
    return float(arm.leaf_value_blend), int(arm.leaf_truncate_turns)


def _reset_search_defaults() -> None:
    E.set_search_root_mode("puct")
    E.set_gumbel_noise(0.0)
    E.set_search_prior_tau(1.0)
    E.set_leaf_value_blend(0.0)
    E.set_leaf_truncate_turns(6)
    if hasattr(E, "set_leaf_value_weights"):
        E.set_leaf_value_weights(None)


def _init_cal_worker(macro_ckpt: str | None, battle_ckpt: str | None, playout_path: str | None, untrained: bool) -> None:
    torch.set_num_threads(1)
    assert_engine_matches("ab_search_calibration_worker")
    m_net, critic, b_net = _load_models(macro_ckpt, battle_ckpt, untrained)
    _apply_playout_sidecar(playout_path)
    _CAL_STATE["macro"] = m_net
    _CAL_STATE["critic"] = critic
    _CAL_STATE["battle"] = b_net


def _eval_cal_task(task: tuple) -> dict:
    seed, mcts_sims, arm_dict = task
    arm = CalibrationArm(**arm_dict)
    _apply_arm_config(arm)
    r = play_coevolve_game(
        int(seed),
        _CAL_STATE["macro"],
        _CAL_STATE["battle"],
        macro_critic=_CAL_STATE["critic"],
        train=False,
        mcts_sims=int(mcts_sims),
        eval_mode="search",
        eval_search_prior=bool(arm.search_prior),
    )
    return {
        "seed": int(seed),
        "floor": int(r.get("floor", 0)),
        "act1_clear": bool(r.get("floor", 0) >= 17 or r.get("win", False)),
        "act2_clear": bool(r.get("floor", 0) >= 34 or r.get("win", False)),
        "act3_clear": bool(r.get("floor", 0) >= 51 or r.get("win", False) or r.get("is_act3_clear", False)),
        "win": bool(r.get("win", False)),
    }


def _summarize_arm(rows: list[dict], ref_rows: list[dict] | None) -> dict:
    n = max(1, len(rows))
    floors = [float(r["floor"]) for r in rows]
    avg_f = statistics.mean(floors) if floors else 0.0
    sd_f = statistics.stdev(floors) if len(floors) > 1 else 0.0
    out = {
        "n": len(rows),
        "avg_floor": round(avg_f, 4),
        "se": round(sd_f / math.sqrt(n), 4),
        "act1_clear": round(sum(1 for r in rows if r["act1_clear"]) / n, 4),
        "act2_clear": round(sum(1 for r in rows if r["act2_clear"]) / n, 4),
        "act3_clear": round(sum(1 for r in rows if r["act3_clear"]) / n, 4),
        "heart_win": round(sum(1 for r in rows if r["win"]) / n, 4),
    }
    if ref_rows is not None and len(ref_rows) == len(rows):
        ref_map = {int(r["seed"]): float(r["floor"]) for r in ref_rows}
        diffs = [float(r["floor"]) - ref_map[int(r["seed"])] for r in rows if int(r["seed"]) in ref_map]
        if diffs:
            md = statistics.mean(diffs)
            se_d = (statistics.stdev(diffs) / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
            out.update({
                "paired_delta": round(md, 4),
                "paired_se": round(se_d, 4),
                "paired_ci95": [round(md - 1.96 * se_d, 4), round(md + 1.96 * se_d, 4)],
                "wins": sum(1 for d in diffs if d > 0.0),
                "ties": sum(1 for d in diffs if d == 0.0),
                "losses": sum(1 for d in diffs if d < 0.0),
            })
    return out


def resolve_seeds(count: int, seed_panel: str | None = None, seed_base: int = 20261122) -> list[int]:
    if seed_panel:
        raw = json.loads(Path(seed_panel).read_text(encoding="utf-8"))
        seeds = raw["seeds"] if isinstance(raw, dict) and "seeds" in raw else list(raw)
        return [int(s) for s in seeds[:count]]
    rng = random.Random(int(seed_base))
    seen: set[int] = set()
    out: list[int] = []
    while len(out) < count:
        s = rng.randint(1, 10**9)
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def run_calibration(
    arms: list[CalibrationArm],
    seeds: list[int],
    *,
    mcts_sims: int = 50,
    workers: int = 1,
    macro_ckpt: str | None = None,
    battle_ckpt: str | None = None,
    playout_path: str | None = None,
    untrained: bool = False,
) -> dict:
    assert_engine_matches("ab_search_calibration")
    leaf_arms = [a.name for a in arms if float(a.leaf_value_blend) > 0.0]
    if leaf_arms and not _playout_sidecar_has_leaf(playout_path):
        print(
            f"[AB-CAL][WARN] leaf_value_blend>0 requested by arms {leaf_arms}, "
            f"but no leaf_value_weights found (leaf_weights={playout_path!r}); those arms will fall back to full rollout.",
            flush=True,
        )
    results_by_arm: dict[str, dict] = {}
    ref_rows: list[dict] | None = None

    try:
        if workers <= 1:
            _init_cal_worker(macro_ckpt, battle_ckpt, playout_path, untrained)
            for arm in arms:
                t0 = time.perf_counter()
                rows = [_eval_cal_task((s, mcts_sims, asdict(arm))) for s in seeds]
                elapsed = time.perf_counter() - t0
                if ref_rows is None:
                    ref_rows = rows
                stats = _summarize_arm(rows, None if rows is ref_rows else ref_rows)
                stats["wall_s"] = round(elapsed, 2)
                results_by_arm[arm.name] = {"arm": asdict(arm), "stats": stats, "rows": rows}
        else:
            with ProcessPoolExecutor(
                max_workers=int(workers),
                initializer=_init_cal_worker,
                initargs=(macro_ckpt, battle_ckpt, playout_path, untrained),
            ) as pool:
                for arm in arms:
                    t0 = time.perf_counter()
                    ad = asdict(arm)
                    rows = list(pool.map(_eval_cal_task, [(s, mcts_sims, ad) for s in seeds]))
                    elapsed = time.perf_counter() - t0
                    if ref_rows is None:
                        ref_rows = rows
                    stats = _summarize_arm(rows, None if rows is ref_rows else ref_rows)
                    stats["wall_s"] = round(elapsed, 2)
                    results_by_arm[arm.name] = {"arm": ad, "stats": stats, "rows": rows}
    finally:
        _reset_search_defaults()
        _CAL_STATE.clear()

    return {
        "n_seeds": len(seeds),
        "mcts_sims": int(mcts_sims),
        "arms": {k: {"arm": v["arm"], "stats": v["stats"]} for k, v in results_by_arm.items()},
    }


def main(argv: list[str] | None = None) -> dict:
    assert_engine_matches("ab_search_calibration")
    ap = argparse.ArgumentParser(description="Paired MCTS search calibration over root, Gumbel, prior, tau, and LeafValueNnue blend")
    ap.add_argument("--seeds", type=int, default=200, help="Number of paired seeds (default 200)")
    ap.add_argument("--seed-panel", type=str, default="", help="Optional JSON file containing seed list or {'seeds': [...]}")
    ap.add_argument("--seed-base", type=int, default=20261122, help="Base PRNG seed when generating seeds")
    ap.add_argument("--mcts-sims", type=int, default=50, help="MCTS simulations per turn")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker processes (1 runs inline)")
    ap.add_argument("--macro-ckpt", type=str, default="", help="Macro checkpoint path")
    ap.add_argument("--battle-ckpt", type=str, default="", help="Battle checkpoint path")
    ap.add_argument("--leaf-weights", type=str, default="", help="Optional playout_weights.json sidecar with leaf_value_weights")
    ap.add_argument("--untrained", action="store_true", help="Use freshly initialized weights (fast smoke testing)")
    ap.add_argument("--arms", type=str, default="all", help="Comma-separated arm names or 'all'")
    ap.add_argument("--out-json", type=str, default="", help="Optional output JSON report path")
    args = ap.parse_args(argv)

    if args.arms.strip().lower() == "all":
        arms = list(DEFAULT_CALIBRATION_ARMS)
    else:
        wanted = {x.strip() for x in args.arms.split(",") if x.strip()}
        arms = [a for a in DEFAULT_CALIBRATION_ARMS if a.name in wanted]
        if not arms:
            ap.error(f"No matching arms in {sorted(wanted)}; available={[a.name for a in DEFAULT_CALIBRATION_ARMS]}")

    seeds = resolve_seeds(int(args.seeds), seed_panel=(args.seed_panel or None), seed_base=int(args.seed_base))
    report = run_calibration(
        arms,
        seeds,
        mcts_sims=int(args.mcts_sims),
        workers=int(args.workers),
        macro_ckpt=(args.macro_ckpt or None),
        battle_ckpt=(args.battle_ckpt or None),
        playout_path=(args.leaf_weights or None),
        untrained=bool(args.untrained),
    )

    print(f"[AB-CAL] Paired Search Calibration ({report['n_seeds']} seeds, sims={report['mcts_sims']})", flush=True)
    for name, entry in report["arms"].items():
        st = entry["stats"]
        delta_s = (
            f" delta={st['paired_delta']:+.2f}+/-{st['paired_se']:.2f} (W/T/L={st['wins']}/{st['ties']}/{st['losses']})"
            if "paired_delta" in st else " [REF]"
        )
        print(
            f"  {name:22s} | floor={st['avg_floor']:.2f}+/-{st['se']:.2f}{delta_s} | "
            f"A1={st['act1_clear']:.1%} A2={st['act2_clear']:.1%} A3={st['act3_clear']:.1%} Heart={st['heart_win']:.1%} ({st['wall_s']:.1f}s)",
            flush=True,
        )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
