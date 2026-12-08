#!/usr/bin/env python3
"""Unified Co-Evolution Training Orchestrator (SlayNext Pure Rust Engine).

Coordinates:
  - Parallel CPU rollout workers (`rollout_worker`) + optional CUDA PolicyServer
  - Track A (on-policy PPO) + Track B (MCTS KL distillation + PER) via `battle_ppo`
  - Macro Actor-Critic GAE updates, schedules, and Gate-1/Gate-2 promotion via `macro_ppo`
  - Rich candidate/state encoders & PBRS shaping via `macro_features`
  - Typed CLI & provenance configuration via `config`
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import statistics
import subprocess
import sys
import time
import warnings
import zlib

warnings.filterwarnings("ignore")

_INIT_T0 = time.time()
_INIT_MARKS: list[tuple[str, float]] = []


def init_mark(label: str) -> None:
    """Print one start-up milestone with total and since-previous seconds."""
    now = time.time()
    prev = _INIT_MARKS[-1][1] if _INIT_MARKS else _INIT_T0
    _INIT_MARKS.append((label, now))
    print(f"[INIT] +{now - _INIT_T0:6.1f}s  (+{now - prev:5.1f}s)  {label}", flush=True)


class DualLogger:
    """Tee stdout/stderr to a UTF-8 log file alongside the live terminal."""

    def __init__(self, filepath):
        self.terminal = sys.stdout
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        self.log = open(filepath, "a", encoding="utf-8", buffering=1)

    def write(self, message):
        if self.terminal:
            try:
                self.terminal.write(message)
            except Exception:
                pass
        try:
            self.log.write(message)
        except Exception:
            pass

    def flush(self):
        if self.terminal:
            try:
                self.terminal.flush()
            except Exception:
                pass
        try:
            self.log.flush()
        except Exception:
            pass

    @property
    def encoding(self):
        return getattr(self.terminal, "encoding", "utf-8")

    def isatty(self):
        return getattr(self.terminal, "isatty", lambda: False)()

    def close(self):
        try:
            self.log.close()
        except Exception:
            pass


_EVENTS_PATH: "Path | None" = None
_EVENTS_DISABLED = False
_EVENTS_WARNED = False


def configure_events(log_file: str, explicit: str = "", disabled: bool = False) -> "Path | None":
    """Pick the events file (explicit, else next to the log) and initialize it."""
    global _EVENTS_PATH, _EVENTS_DISABLED
    _EVENTS_DISABLED = bool(disabled)
    if _EVENTS_DISABLED:
        _EVENTS_PATH = None
        return None
    _EVENTS_PATH = Path(explicit) if explicit else Path(log_file).with_suffix(".events.jsonl")
    try:
        _EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        _EVENTS_PATH.write_text("", encoding="utf-8")
    except OSError as exc:
        print(f"[EVENTS][WARN] cannot write {_EVENTS_PATH}: {exc}; falling back to log-only", flush=True)
        _EVENTS_PATH = None
    return _EVENTS_PATH


def emit_event(kind: str, **fields) -> None:
    """Append one structured telemetry JSON line. Never raises."""
    global _EVENTS_WARNED
    if _EVENTS_PATH is None or _EVENTS_DISABLED:
        return
    rec = {"kind": kind, "t": round(time.time(), 3)}
    rec.update(fields)
    try:
        with _EVENTS_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, separators=(",", ":"), default=float) + "\n")
    except OSError as exc:
        if not _EVENTS_WARNED:
            _EVENTS_WARNED = True
            print(f"[EVENTS][WARN] write failed ({exc}); continuing log-only", flush=True)


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

import sts_rust_engine as E

from models.entity_transformer import EntityTransformer, graft_battle_obs_weights
from models.macro_scorer import (
    MacroCritic,
    MacroScorer,
    compute_deck_vicreg_loss,
    deck_embed_mode,
    graft_legacy_weights,
)
from slay_next.engine_version import SIM_VERSION, assert_engine_matches
from slay_next.training.champion_deck_pool import ChampionDeckPool
from slay_next.training.policy_server import PolicyServerHandle
from tools.graft_battle_actor_76 import graft_battle_state_dict, graft_macro_state_dict

# --- Modular training submodules + explicit backwards-compatible re-exports ---
from slay_next.training.config import (
    EPOCH6_PRESET,
    FAST_PRESET,
    MACRO_HP_MODES,
    MACRO_REWARD_MODES,
    PURE_PPO_PRESET,
    TrainConfig,
    _flag_given,
    apply_preset,
    build_parser,
    build_reward_opts,
    non_default_knobs,
    save_run_config,
    validate_grpo_batch_config,
)
from slay_next.training.muon import HybridMuonAdam, build_training_optimizers, reset_optimizer_state
from slay_next.training.macro_features import (
    BASE_OBS_DIM,
    BATTLE_ACTION_DIM,
    BATTLE_OBS_DIM,
    BOSS_FLOORS,
    CANONICAL_EVENTS,
    CANONICAL_POTIONS,
    CARDS_JSON,
    DECK_PHI_CARD_OFF,
    DECK_PHI_RELIC_OFF,
    DECK_PHI_RELIC_SLOTS,
    DESC_DIM,
    DT_CARD,
    DT_EVENT,
    DT_MAP,
    DT_REST,
    DT_SHOP,
    EOPT_CAP,
    EVENT_CAP,
    EVENT_INDICES,
    EVENT_NAME_ALIASES,
    GOLD_MAX,
    INPUT_DIM,
    KEY_DIM,
    MACRO_SURFACES,
    NON_REMOVABLE_CURSES,
    OBS_CARD_CAP,
    OBS_DIM,
    OFF_CARD,
    OFF_CARD_UPG,
    OFF_DTYPE,
    OFF_EOPT,
    OFF_EVID,
    OFF_MLA1,
    OFF_MLA2,
    OFF_MROOM,
    OFF_PASS,
    OFF_REST,
    OFF_SITEM,
    OFF_SPRICE,
    POTION_INDICES,
    RAISE_ON_UNKNOWN_EVENT,
    RELICS_JSON,
    RELIC_BASE,
    ROLE_DIM,
    ROOM_BOSS,
    ROOM_ELITE,
    ROOM_EVENT,
    ROOM_MONSTER,
    ROOM_REST,
    ROOM_SHOP,
    ROOM_TREASURE,
    SAPPHIRE_KEY_RELIC_SLOT,
    SCAFFOLD_KEY_ORDER,
    SHOP_UPGRADE_RELICS,
    STATS_DIM,
    UNKNOWN_EVENT_NAMES,
    VOCAB_CAP,
    VOCAB_PATH,
    W_CARD,
    W_CARD_UPG,
    W_DTYPE,
    W_EOPT,
    W_EVID,
    W_MLA1,
    W_MLA2,
    W_MROOM,
    W_PASS,
    W_REST,
    W_SITEM,
    W_SPRICE,
    _DECK_PHI_GATE,
    _EVENT_KEY_STRIP,
    _EVENT_LEAVE_RE,
    _MONSTER_NAMES,
    _best_purge_card_name,
    _blank,
    _cv_scores,
    _deck_phi_card_names,
    _event_lookup_key,
    _fit_logistic,
    _norm_card_key,
    _obs_cards,
    _obs_cards_norm,
    _obs_relics,
    _obs_relics_norm,
    _recalibrate_intercept,
    _relic_slot,
    _vocab,
    _vocab_norm,
    _warn_unknown_deck_cards,
    append_deck_log,
    apply_heart_potential,
    best_purge_card_index,
    boss_relic_act,
    build_choices,
    card_idx,
    compute_scaffold_keys_target,
    deck_card_types,
    deck_curse_stats,
    deck_heart_prob,
    deck_obs_block,
    deck_phi_gate_update,
    deck_starter_and_curse_count,
    event_leave_options,
    fit_deck_potential_from_rows,
    get_scaffold_keys_tuple,
    key_phi_values,
    load_champion_pool_rows,
    load_deck_potential,
    macro_return_from,
    macro_reward_summary,
    macro_reward_terms,
    macro_step_rewards,
    obs_vec,
    option_is_leave,
    rank_auc,
    resolve_act3_entry_loadout,
    resolve_act4_entry_loadout,
    resolve_event_index,
    unknown_event_names,
)
from slay_next.training.battle_ppo import (
    DEFAULT_BATTLE_DATA_FIELDS,
    _BOSS_OVERSAMPLE,
    BattleReplayRingBuffer,
    _normalize_battle_entry,
    align_battle_obs_dim,
    compute_battle_gae,
    extract_flat_batch,
    flatten_battle_traj,
    init_battle_replay_buffer,
    run_battle_ppo_distill_update,
    sanitize_battle_arrays,
)
from slay_next.training.macro_ppo import (
    EMA,
    GATE2_INFERIORITY_MARGIN,
    PIPELINE_EPOCH,
    SEALED_PROMOTION_MARGIN,
    DecayingCosineWarmRestartLR,
    MacroReplayBuffer,
    RollingSeedStream,
    _format_eval_summary,
    _read_buildinfo_props,
    _report_full_run_funnel as _report_full_run_funnel_impl,
    _report_reward_mix as _report_reward_mix_impl,
    _sha256_of,
    _summarize_eval_batch,
    batch_macro_loss,
    build_async_eval_job,
    build_battle_checkpoint_payload,
    build_grouped_train_seeds,
    build_macro_checkpoint_payload,
    caliber_instrument_mismatch,
    caliber_needs_explicit_baseline,
    check_campfire_all_options,
    check_campfire_profile,
    collect_decision_batch,
    collect_grpo_batch,
    compute_campfire_gauge_loss,
    compute_card_draft_gauge_loss,
    compute_cyclic_temperature,
    compute_gae,
    compute_gae_batch,
    compute_paired_stats,
    counterfactual_campfire_loss,
    export_battle_onnx,
    export_final_champion_bundle,
    export_macro_critic_onnx,
    export_macro_onnx,
    AsyncCheckpointSaver,
    CheckpointSoupAggregator,
    evaluate_stage2_jury_and_swa,
    game_decision_count,
    game_loss,
    gate2_decision,
    get_act_differentiated_teacher_prob,
    get_effective_macro_temperature,
    get_or_create_sealed_test_set,
    load_merged_confirm_seeds,
    make_fused_adam,
    parse_eval_task,
    reset_campfire_action_bias,
    resolve_watchdog_anchor_playout,
    run_macro_ppo_update,
    safe_export_models,
    save_champion_playout_sidecar,
    save_playout_sidecar_file,
    save_snapshot_champion,
    sealed_baseline_reset,
    summarize_eval_tracks,
    try_production_deploy,
    wilson_score_interval,
)
from slay_next.training.adaptive_curriculum import AdaptiveCurriculumController, PlateauEscapeDetector
from slay_next.training.deck_cf_oracle import CounterfactualDeckOracle
from slay_next.training.frontier_pool import FrontierStateReservoir
from slay_next.training.playout_coevolve import PlayoutCoEvolver, zero_leaf_value_weights, zero_nnue_weights
from slay_next.training.watchdog import (
    DriftWatchdog,
    _acquire_train_lock,
    _heavy_process_report,
    _safe_qsize,
    extract_batch_health_metrics,
)
from slay_next.training.sys_perf import configure_training_process, format_sys_perf_banner
from slay_next.training.rollout_worker import (
    _DUMP_FINAL_OBS,
    _WORKER_RUN_VALUE,
    _worker_run_value_fn,
    async_eval_loop,
    battle_search_decision,
    daemon_worker_coevolve,
    elite_reweight,
    load_run_value_model,
    macro_explore_eps,
    play_coevolve_game,
    ucb_logit_bonus,
    worker_coevolve,
)

_PROVENANCE_STATIC = None
_ARGS_KNOBS = None
_PRESET_APPLIED = None


def training_provenance(args, done: int) -> dict:
    """Which code, which rule set, and which knobs produced this checkpoint."""
    global _PROVENANCE_STATIC
    if _PROVENANCE_STATIC is None:
        try:
            sha = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(ROOT), capture_output=True, text=True, timeout=10,
            ).stdout.strip() or "UNKNOWN"
        except Exception:
            sha = "UNKNOWN"
        try:
            dirty_out = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=str(ROOT), capture_output=True, text=True, timeout=10,
            ).stdout.strip()
            dirty = "clean" if not dirty_out else "dirty"
        except Exception:
            dirty = "?"
        pyd = "UNKNOWN"
        try:
            pyd_path = Path(getattr(E, "__file__", "") or "")
            if pyd_path.is_file():
                pyd = hashlib.md5(pyd_path.read_bytes()).hexdigest()[:16]
        except Exception:
            pass
        _PROVENANCE_STATIC = {
            "git_sha": sha,
            "git_tree": dirty,
            "pyd_md5": pyd,
            "deck_embed": deck_embed_mode(),
            "pyd_path": str(getattr(E, "__file__", "") or ""),
            "sim_version": str(SIM_VERSION),
        }
    p = dict(_PROVENANCE_STATIC)
    p["done"] = int(done)
    p["mcts_sims"] = int(getattr(args, "mcts_sims", 0) or 0)
    p["search"] = {
        k: getattr(args, k, None) for k in (
            "battle_search_value", "battle_search_horizon_turns",
            "battle_search_horizon_steps", "battle_search_dets", "macro_is_ratio",
            "macro_hp_mode", "macro_reward", "scaffold_keys", "scaffold_key_mode",
            "macro_epochs",
        )
        if hasattr(args, k)
    }
    p["search"]["grad_clip"] = 1.0
    p["knobs"] = dict(_ARGS_KNOBS or {})
    p["preset"] = dict(_PRESET_APPLIED or {})
    return p


def _load_macro_and_battle_checkpoints(
    load_m: str,
    load_b: str,
    macro_net: MacroScorer,
    macro_critic: MacroCritic,
    ema_macro: EMA,
    battle_net: EntityTransformer,
    ema_battle: EMA,
    device: torch.device,
    ckdir: Path,
    args,
) -> dict:
    """Load and auto-graft macro & battle checkpoints, guarding caliber and sealed baselines."""
    state = {
        "start_done": 0,
        "best_floor": 0.0,
        "best_fixed": 0.0,
        "best_score": 0.0,
        "best_score_epoch": "",
        "best_sealed_floor": float(args.best_sealed_floor or 0.0),
        "best_sealed_win_rate": 0.0,
        "best_sealed_per_seed": {},
        "best_confirm_floor": 0.0,
        "best_confirm_per_seed": {},
        "cross_epoch_reset": False,
        "loaded_caliber_seeds": None,
        "loaded_caliber_instrument": "",
        "promotion_disabled_reason": "",
        "loaded_lifetime": 0,
        "parent_checkpoint": None,
        "ema_act1_rate": None,
        "ema_act2_rate": None,
        "ema_act3_rate": None,
        "alpha_act2": 0.0,
        "alpha_act3": 0.0,
        "alpha_heart": 0.0,
        "m_ckpt": None,
    }
    if os.path.exists(load_m):
        m_ckpt = torch.load(load_m, map_location=device, weights_only=False)
        state["m_ckpt"] = m_ckpt
        net_sd = m_ckpt.get("net", m_ckpt)
        raw_in_dim = int(net_sd["net.0.weight"].shape[1]) if "net.0.weight" in net_sd else 0
        needs_graft = (
            raw_in_dim < INPUT_DIM
            or (macro_net.deck_embed_mode == "tokens" and "deck_embed.slot" not in net_sd)
            or ("synergy_mlp.0.weight" in net_sd and net_sd["synergy_mlp.0.weight"].shape[1] < 224)
            or any(k not in net_sd for k in ("relic_embed.weight", "relic_cand_embed.weight", "context_embed.weight"))
            or (macro_net.is_multihead and "head_card_pick.0.weight" not in net_sd)
        )
        _ckpt_sim = str(m_ckpt.get("sim_version", "") or "")
        _has_col416_already = (
            any(tag in _ckpt_sim for tag in ("epoch2", "epoch3", "epoch4", "epoch5", "epoch6", "epoch7"))
            or _ckpt_sim in ("fidelity23-epoch2", "fidelity24-epoch2", "fidelity25-move-tables")
        )
        if raw_in_dim in (780, 788, 791) and not _has_col416_already:
            print("[GRAFT] Applying Zero-Bias column init on legacy col 416 (starter_curse_ratio)...")
            if "net" in m_ckpt:
                m_ckpt["net"] = graft_macro_state_dict(m_ckpt["net"])
            if "ema" in m_ckpt:
                m_ckpt["ema"] = graft_macro_state_dict(m_ckpt["ema"])
            if isinstance(m_ckpt, dict) and "net.0.weight" in m_ckpt:
                m_ckpt = graft_macro_state_dict(m_ckpt)
        if needs_graft:
            print(f"[GRAFT] Auto-grafting legacy Macro checkpoint to {INPUT_DIM}-dim ({OBS_DIM} obs, {DESC_DIM} desc)...")
            m_ckpt = graft_legacy_weights(m_ckpt, target_obs_dim=OBS_DIM, target_aux_dim=4)
            state["m_ckpt"] = m_ckpt

        macro_net.load_state_dict(m_ckpt.get("net", m_ckpt))
        if "critic" in m_ckpt:
            macro_critic.load_state_dict(m_ckpt["critic"])
        ema_macro.shadow.load_state_dict(m_ckpt.get("ema", macro_net.state_dict()))

        if getattr(args, "reset_campfire_action_bias", ""):
            tgt = str(args.reset_campfire_action_bias)
            n_reset = reset_campfire_action_bias(macro_net, target=tgt)
            reset_campfire_action_bias(ema_macro.shadow, target=tgt)
            print(f"[BIAS-RESET] target={tgt}: zeroed {n_reset} first-layer weights.", flush=True)

        bf = float(m_ckpt.get("best_floor", 0.0) or 0.0)
        bfx = float(m_ckpt.get("best_fixed", 0.0) or 0.0)
        if bf == 0.0 and (ckdir / "best_macro.pt").exists():
            try:
                b_data = torch.load(ckdir / "best_macro.pt", map_location="cpu", weights_only=False)
                bf = float(b_data.get("best_floor", 0.0) or 0.0)
                bfx = float(b_data.get("best_fixed", 0.0) or 0.0)
            except Exception:
                pass
        if bfx == 0.0 and bf > 0:
            bfx = min(bf, 30.73)
        state["best_floor"] = bf
        state["best_fixed"] = bfx
        if args.resume:
            state["start_done"] = m_ckpt.get("done", 0)
            if "scaffold_keys" in m_ckpt and not any(arg.startswith("--scaffold-keys") for arg in sys.argv):
                args.scaffold_keys = int(m_ckpt["scaffold_keys"])

        state["loaded_lifetime"] = int(m_ckpt.get("lifetime_games", m_ckpt.get("done", state["start_done"])) or 0)
        state["parent_checkpoint"] = str(load_m)
        best_score = float(args.best_score) if args.best_score is not None else float(m_ckpt.get("best_score", 0.0) or 0.0)
        best_score_epoch = str(m_ckpt.get("best_score_epoch", "") or "")
        if m_ckpt.get("best_sealed_floor") is not None:
            state["best_sealed_floor"] = float(m_ckpt["best_sealed_floor"])
        if m_ckpt.get("best_sealed_win_rate") is not None:
            state["best_sealed_win_rate"] = float(m_ckpt["best_sealed_win_rate"])
        ps = m_ckpt.get("best_sealed_per_seed")
        if isinstance(ps, dict) and len(ps) >= 10:
            state["best_sealed_per_seed"] = {int(k): int(v) for k, v in ps.items()}
        if args.best_sealed_floor > 0.0:
            state["best_sealed_floor"] = max(state["best_sealed_floor"], float(args.best_sealed_floor))

        bsf, bswr, sealed_reason = sealed_baseline_reset(
            state["best_sealed_floor"], state["best_sealed_win_rate"],
            str(m_ckpt.get("best_sealed_epoch", "") or ""), SIM_VERSION,
            ck_sealed_search_value=str(m_ckpt.get("best_sealed_search_value", "rollout") or "rollout"),
            search_value=str(args.battle_search_value or "rollout"),
        )
        state["best_sealed_floor"] = bsf
        state["best_sealed_win_rate"] = bswr
        if sealed_reason:
            print(f"[EVAL-CALIBER] {sealed_reason}", flush=True)
            state["best_sealed_per_seed"] = {}

        cs = m_ckpt.get("eval_caliber_seeds")
        if isinstance(cs, (list, tuple)) and len(cs) >= 10:
            state["loaded_caliber_seeds"] = [int(x) for x in cs]
        state["loaded_caliber_instrument"] = str(m_ckpt.get("eval_caliber_instrument", "") or "")

        _prov_epoch = str((m_ckpt.get("provenance") or {}).get("sim_version", "") or "")
        _ckpt_epoch_for_score = best_score_epoch or str(m_ckpt.get("sim_version", "") or "") or _prov_epoch
        _cross_epoch = bool(
            (_ckpt_epoch_for_score and _ckpt_epoch_for_score != SIM_VERSION)
            or (_ckpt_sim and _ckpt_sim != SIM_VERSION)
            or (m_ckpt.get("best_sealed_epoch") and str(m_ckpt.get("best_sealed_epoch") or "") != SIM_VERSION)
        )
        state["cross_epoch_reset"] = _cross_epoch
        raw_cf_ps = m_ckpt.get("best_confirm_per_seed")
        state["best_confirm_floor"] = float(m_ckpt.get("best_confirm_floor", 0.0) or 0.0)
        state["best_confirm_per_seed"] = {int(k): int(v) for k, v in raw_cf_ps.items()} if isinstance(raw_cf_ps, dict) else {}
        if sealed_reason or _cross_epoch:
            if state["best_confirm_floor"] > 0.0 or state["best_confirm_per_seed"] or (_cross_epoch and state["best_floor"] > 0.0):
                print(
                    f"[EVAL-CALIBER] cross-epoch/searcher reset: best_floor={state['best_floor']:.2f}->0.00, "
                    f"best_confirm={state['best_confirm_floor']:.2f} ({len(state['best_confirm_per_seed'])} seeds)->0.00",
                    flush=True,
                )
            state["best_sealed_per_seed"] = {}
            state["best_confirm_floor"] = 0.0
            state["best_confirm_per_seed"] = {}
            if _cross_epoch:
                state["best_floor"] = 0.0
                state["best_fixed"] = 0.0
        if _ckpt_epoch_for_score and _ckpt_epoch_for_score != SIM_VERSION and args.best_score is None:
            if best_score > 0.0:
                print(f"[EVAL-CALIBER] best_score {best_score:.2f} measured under '{_ckpt_epoch_for_score}', resetting to 0.0")
            best_score = 0.0

        run_caliber_sims = int(getattr(args, "eval_caliber_sims", 0) or 0) or int(args.mcts_sims)
        caliber_instrument_note = caliber_instrument_mismatch(
            m_ckpt.get("eval_caliber_sims"), run_caliber_sims,
            explicit_best_score=(args.best_score is not None or (best_score <= 0.0 and state["best_sealed_floor"] <= 0.0)),
        )
        if caliber_instrument_note:
            promotion_disabled_reason = caliber_instrument_note
            state["promotion_disabled_reason"] = promotion_disabled_reason
            print(f"[EVAL-CALIBER][WARN] {caliber_instrument_note} -> promotion DISABLED this run.", flush=True)
        state["best_score"] = best_score
        state["best_score_epoch"] = best_score_epoch
        for k in ("ema_act1_rate", "ema_act2_rate", "ema_act3_rate", "alpha_act2", "alpha_act3", "alpha_heart"):
            if m_ckpt.get(k) is not None:
                state[k] = float(m_ckpt[k])
        print(f"[LOAD] Macro: {load_m} (step {state['start_done']}, best_floor={state['best_floor']:.2f}, "
              f"best_score={state['best_score']:.2f}, sealed_best={state['best_sealed_floor']:.2f})")

    if os.path.exists(load_b):
        b_ckpt = torch.load(load_b, map_location=device, weights_only=False)
        b_sd = b_ckpt.get("model_state_dict", b_ckpt)
        if "potion_head.2.weight" in b_sd and b_sd["potion_head.2.weight"].shape[0] == 15:
            print("[GRAFT] Auto-grafting Combat checkpoint from 66 to 76 actions...")
            b_sd = graft_battle_state_dict(b_sd)
            if "ema" in b_ckpt:
                b_ckpt["ema"] = graft_battle_state_dict(b_ckpt["ema"])
        if "global_mlp.0.weight" in b_sd and b_sd["global_mlp.0.weight"].shape[1] == 100 and BATTLE_OBS_DIM >= 492:
            print("[GRAFT] Auto-grafting Combat checkpoint from 460 to 492 obs dims...")
            b_sd = graft_battle_obs_weights(b_sd, target_obs_dim=BATTLE_OBS_DIM)
            if "ema" in b_ckpt:
                b_ckpt["ema"] = graft_battle_obs_weights(b_ckpt["ema"], target_obs_dim=BATTLE_OBS_DIM)
        battle_net.load_state_dict(b_sd)
        ema_battle.shadow.load_state_dict(b_ckpt.get("ema", battle_net.state_dict()))
        print(f"[LOAD] Combat: {load_b}")

    return state


def _report_reward_mix(done: int, total_games: int, results: list[dict], macro_res: dict, args) -> None:
    """Emit [REWARD ...] objective mix + IS ratio + potential magnitude telemetry."""
    return _report_reward_mix_impl(done, total_games, results, macro_res, args, emit_event_fn=emit_event)


def _report_full_run_funnel(
    done: int,
    total_games: int,
    batch_index: int,
    results: list[dict],
    cum: dict,
    aux_hist: list[tuple[float, float]],
    reward_opts: dict,
    args,
) -> None:
    """Emit [A4], [RUN], [PREFLIGHT], [RUN-CUM], and [PHI/...] funnel telemetry."""
    return _report_full_run_funnel_impl(
        done, total_games, batch_index, results, cum, aux_hist, reward_opts, args,
        emit_event_fn=emit_event,
    )


def main():
    assert_engine_matches("train_coevolution")
    parser = build_parser(root_dir=ROOT)
    args = parser.parse_args()

    global _PRESET_APPLIED, _ARGS_KNOBS
    preset_applied = apply_preset(parser, args, sys.argv[1:])
    _PRESET_APPLIED = {"name": str(args.preset), "applied": dict(preset_applied)}

    if args.caliber_seeds == "independent" or args.battle_search_value != "rollout":
        if caliber_needs_explicit_baseline(args.caliber_seeds, args.best_score, args.load_macro, search_value=args.battle_search_value):
            parser.error("--caliber-seeds independent / non-rollout search requires --best-score.")
    if args.staleness < 0:
        parser.error("--staleness must be >= 0")
    if int(getattr(args, "macro_epochs", 1)) > 1 and not getattr(args, "macro_is_ratio", False):
        parser.error("--macro-epochs > 1 requires --macro-is-ratio.")
    if not args.double_buffer and args.staleness != 0:
        print(f"[PIPELINE] --no-double-buffer forces strictly on-policy scheduling: --staleness {args.staleness} -> 0", flush=True)
        args.staleness = 0
    try:
        validate_grpo_batch_config(args)
    except ValueError as exc:
        parser.error(str(exc))

    pipeline_depth = (args.staleness * args.batch) if args.double_buffer else 0
    _ARGS_KNOBS = non_default_knobs(parser, args)

    if not args.log_file:
        log_dir = ROOT / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        args.log_file = str(log_dir / f"coevolution_{args.games}_{time.strftime('%Y%m%d_%H%M%S')}.log")

    logger = DualLogger(args.log_file)
    sys.stdout = logger
    sys.stderr = logger
    events_path = configure_events(args.log_file, args.events_file, args.no_events)
    if events_path is not None:
        print(f"[EVENTS] structured telemetry -> {events_path}", flush=True)

    device = torch.device(args.device)
    use_amp = bool(args.battle_amp) and device.type == "cuda"
    _req_bf16 = str(getattr(args, "battle_amp_dtype", "bf16")) == "bf16"
    if _req_bf16 and (device.type != "cuda" or torch.cuda.is_bf16_supported()):
        amp_dtype = torch.bfloat16
    else:
        if _req_bf16 and device.type == "cuda":
            print("[AMP][WARN] CUDA bf16 unsupported on this GPU; falling back to fp16 + GradScaler", flush=True)
        amp_dtype = torch.float16
    init_mark("args parsed, preset applied")
    sys_perf_info = configure_training_process(affinity="all", boost_priority=True, disable_eco_qos=True)
    print(format_sys_perf_banner(sys_perf_info), flush=True)
    print(f"[CO-TRAIN] Device={device} workers={args.workers} mcts_sims={args.mcts_sims} SIM_VERSION={E.SIM_VERSION}", flush=True)

    macro_net = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).to(device)
    macro_critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).to(device)
    battle_net = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).to(device)
    ema_decay = float(getattr(args, "ema_decay", 0.98) or 0.98)
    ema_macro = EMA(macro_net, decay=ema_decay)
    ema_battle = EMA(battle_net, decay=ema_decay)

    ckdir = Path(args.ckpt_dir) if args.ckpt_dir else (ROOT / "checkpoints" / "coevolution")
    if not ckdir.is_absolute():
        ckdir = ROOT / ckdir
    ckdir.mkdir(parents=True, exist_ok=True)

    load_m, load_b = args.load_macro, args.load_battle
    if args.resume and (ckdir / "latest_macro.pt").exists() and (ckdir / "latest_battle.pt").exists():
        load_m, load_b = str(ckdir / "latest_macro.pt"), str(ckdir / "latest_battle.pt")
        print("[RESUME] Resuming from latest checkpoints!", flush=True)

    loaded = _load_macro_and_battle_checkpoints(
        load_m, load_b, macro_net, macro_critic, ema_macro, battle_net, ema_battle, device, ckdir, args,
    )
    start_done = loaded["start_done"]
    best_floor = loaded["best_floor"]
    best_fixed = loaded["best_fixed"]
    best_score = loaded["best_score"]
    best_sealed_floor = loaded["best_sealed_floor"]
    best_sealed_win_rate = loaded["best_sealed_win_rate"]
    best_sealed_per_seed = loaded["best_sealed_per_seed"]
    loaded_caliber_seeds = loaded["loaded_caliber_seeds"]
    loaded_caliber_instrument = loaded["loaded_caliber_instrument"]
    promotion_disabled_reason = loaded["promotion_disabled_reason"]
    loaded_lifetime = loaded["loaded_lifetime"]
    parent_checkpoint = loaded["parent_checkpoint"]
    ema_act1_rate = loaded["ema_act1_rate"]
    ema_act2_rate = loaded["ema_act2_rate"]
    ema_act3_rate = loaded["ema_act3_rate"]
    alpha_act2 = loaded["alpha_act2"]
    alpha_act3 = loaded["alpha_act3"]
    alpha_heart = loaded["alpha_heart"]
    m_ckpt = loaded["m_ckpt"]

    pure_track = {"fixed": 0.0, "done": -1}
    run_best_caliber, run_best_fixed, run_best_sealed, run_eval_count = 0.0, 0.0, 0.0, 0

    run_cfg = TrainConfig.from_args(args)
    save_run_config(ckdir, run_cfg, extra=training_provenance(args, start_done))

    champion_pool = ChampionDeckPool(save_path=ckdir / "champion_decks.json", max_size=150, champion_prob=0.20)
    act3_loadout_pool: list[dict] = []
    if getattr(args, "act3_loadout_pool", ""):
        try:
            raw = torch.load(args.act3_loadout_pool, map_location="cpu", weights_only=False)
            act3_loadout_pool = [x for x in (list(raw.get("loadouts", raw)) if isinstance(raw, dict) else list(raw)) if isinstance(x, dict)]
        except Exception as exc:
            print(f"[ACT4 LOADOUT POOL][WARN] could not load: {exc}")

    act3_entry_pool: list[dict] = []
    if getattr(args, "act3_entry_pool", ""):
        try:
            raw = torch.load(args.act3_entry_pool, map_location="cpu", weights_only=False)
            act3_entry_pool = [x for x in (list(raw.get("loadouts", raw)) if isinstance(raw, dict) else list(raw)) if isinstance(x, dict)]
        except Exception as exc:
            print(f"[ACT3 ENTRY POOL][WARN] could not load: {exc}")
    if args.scaffold_act3_prob > 0.0 and not act3_entry_pool:
        raise SystemExit("--scaffold-act3-prob needs --act3-entry-pool")

    reward_opts = build_reward_opts(args, deck_phi_gate_on=bool(_DECK_PHI_GATE["on"]))
    _sr = str(getattr(args, "search_root", "puct") or "puct")
    _stau = float(getattr(args, "search_prior_tau", 1.0) or 1.0)
    _sgnoise = float(getattr(args, "gumbel_noise", 0.0) or 0.0)
    _lvblend = float(getattr(args, "leaf_value_blend", 0.0) or 0.0)
    _lvturns = int(getattr(args, "leaf_truncate_turns", 6) or 6)
    os.environ["STS_MCTS_ROOT"], os.environ["STS_MCTS_PRIOR_TAU"], os.environ["STS_MCTS_GUMBEL_NOISE"] = _sr, str(_stau), str(_sgnoise)
    os.environ["STS_LEAF_VALUE_BLEND"], os.environ["STS_LEAF_TRUNCATE_TURNS"] = str(_lvblend), str(_lvturns)
    if hasattr(E, "set_search_root_mode"):
        E.set_search_root_mode(_sr); E.set_search_prior_tau(_stau); E.set_gumbel_noise(_sgnoise)
    if hasattr(E, "set_leaf_value_blend"):
        E.set_leaf_value_blend(_lvblend); E.set_leaf_truncate_turns(_lvturns)
    if getattr(args, "macro_deck_potential", ""):
        reward_opts["deck_potential"] = load_deck_potential(args.macro_deck_potential)

    _eval_bsv = str(getattr(args, "battle_search_value", "rollout") or "rollout")
    _eval_rv_path = str(getattr(args, "run_value_path", "") or "")
    _eval_h_turns = int(getattr(args, "battle_search_horizon_turns", 2))
    _eval_h_steps = int(getattr(args, "battle_search_horizon_steps", 12))
    _eval_dets = int(getattr(args, "battle_search_dets", 3))
    _eval_search_prior = (str(getattr(args, "eval_search_prior", "off")) == "on")
    if _eval_bsv == "rollout_flat" and _eval_h_steps < 50:
        raise SystemExit(f"--battle-search-value rollout_flat needs --battle-search-horizon-steps >= 50 (got {_eval_h_steps})")
    if _eval_bsv == "run_value":
        if not _eval_rv_path:
            raise SystemExit("--battle-search-value run_value requires --run-value-path")
        load_run_value_model(_eval_rv_path)

    campfire_cf_samples: list[dict] = []
    if getattr(args, "campfire_cf_data", ""):
        try:
            raw_cf = torch.load(args.campfire_cf_data, map_location="cpu", weights_only=False)
            campfire_cf_samples = list(raw_cf.get("samples", raw_cf)) if isinstance(raw_cf, dict) else list(raw_cf)
        except Exception as exc:
            print(f"[CAMPFIRE CF][WARN] could not load: {exc}")

    replay_buffer, replay_buffer_path, skip_battle_replay = init_battle_replay_buffer(args, ckdir, start_done, ROOT)
    init_mark("checkpoints + replay buffer loaded")
    opt_macro, opt_critic, opt_battle = build_training_optimizers(
        macro_net, macro_critic, battle_net, args, device, make_fused_adam,
    )
    replay_saver = AsyncCheckpointSaver()
    eval_replay_count = 0

    macro_replay = None
    if int(getattr(args, "macro_replay", 0)) > 0:
        if not bool(getattr(args, "macro_is_ratio", False)):
            print("[MACRO-REPLAY][WARN] --macro-replay requires --macro-is-ratio (a replayed "
                  "trajectory was produced by an older policy); replay stays OFF.", flush=True)
        else:
            macro_replay = MacroReplayBuffer(
                max_steps=int(getattr(args, "macro_replay_steps", 20000)),
                act4_boost=float(getattr(args, "macro_replay_act4_boost", 8.0)),
                heart_boost=float(getattr(args, "macro_replay_heart_boost", 25.0)),
                seed=int(getattr(args, "seed", 0) or 0) + 977,
                act3_boost=float(getattr(args, "macro_replay_act3_boost", 0.0)),
                age_halflife=float(getattr(args, "macro_replay_age_halflife", 0.0)),
            )

    playout_coevolver = PlayoutCoEvolver(
        update_every=int(getattr(args, "playout_update_every", 512)),
        seed=int(getattr(args, "seed", 0) or 0) + 511,
        nnue_enabled=bool(getattr(args, "playout_nnue", False)),
    )
    heart_phase = str(getattr(args, "heart_curriculum_phase", "off") or "off")
    deck_cf_oracle = CounterfactualDeckOracle(
        refresh_every=int(getattr(args, "deck_cf_update_every", 128)),
        seed=int(getattr(args, "seed", 0) or 0) + 733,
        include_heart=(heart_phase in ("build", "anneal")),
    )
    curriculum = AdaptiveCurriculumController(
        total_games=max(1, int(args.games)),
        teacher_init=(0.0 if int(args.mcts_sims) <= 0 else 1.0),
        teacher_min=float(args.teacher_prob_min),
        teacher_decay_games=max(1, int(args.games)),
        teacher_act3_init=float(args.teacher_prob_act3),
        explore_init=float(args.macro_explore_eps),
        explore_min=float(getattr(args, "macro_explore_min", 0.03)),
        entropy_init=float(getattr(args, "macro_entropy", 0.03)),
        entropy_min=float(getattr(args, "macro_entropy_min", 0.008)),
        enabled=bool(getattr(args, "adaptive_curriculum", False)),
    )
    frontier_reservoir = FrontierStateReservoir(max_per_bucket=int(getattr(args, "frontier_capacity", 64)))
    rng_frontier = random.Random(int(getattr(args, "seed", 0) or 0) + 2026)
    soup_agg = CheckpointSoupAggregator(max_k=int(getattr(args, "swa_top_k", 0) or 0))
    plateau_detector = PlateauEscapeDetector(enabled=bool(getattr(args, "plateau_escape", False)))
    watchdog = DriftWatchdog(
        enabled=bool(getattr(args, "watchdog", False)),
        rollback_enabled=bool(getattr(args, "watchdog_rollback", False)),
        rollback_margin=float(getattr(args, "watchdog_margin", 2.5)),
    )
    if isinstance(m_ckpt, dict):
        if m_ckpt.get("playout_state"):
            playout_coevolver.load_state_dict(m_ckpt["playout_state"])
            if not args.resume:
                playout_coevolver.last_update_done = 0
        if m_ckpt.get("curriculum_state"):
            curriculum.load_state_dict(m_ckpt["curriculum_state"])
        if m_ckpt.get("frontier_state"):
            frontier_reservoir.load_state_dict(m_ckpt["frontier_state"])
        if m_ckpt.get("plateau_state") and not loaded.get("cross_epoch_reset", False):
            plateau_detector.load_state_dict(m_ckpt["plateau_state"])
    _wd_anchor = best_score if best_score > 0.0 else best_sealed_floor
    if _wd_anchor > 0.0 and watchdog.enabled:
        watchdog.set_anchor(
            start_done, _wd_anchor, ema_macro.shadow.state_dict(), macro_critic.state_dict(),
            ema_battle.shadow.state_dict(), playout_coevolver.active_weights,
            playout_nnue_weights=playout_coevolver.active_nnue_weights,
            playout_leaf_weights=playout_coevolver.active_leaf_weights,
        )

    _fixed_eval_rng = random.Random(42)
    fixed_eval_seeds = [_fixed_eval_rng.randint(1, 10**9) for _ in range(30)]
    fixed_set = set(fixed_eval_seeds)
    sealed_eval_seeds, sealed_sha = get_or_create_sealed_test_set(ROOT / args.sealed_test_set, total_seeds=100, strata_count=4)
    sealed_set = set(sealed_eval_seeds)
    confirm_spec = getattr(args, "sealed_confirm_sets", "") or getattr(args, "sealed_confirm_set", "")
    confirm_sealed_seeds, confirm_sha = load_merged_confirm_seeds(ROOT, confirm_spec, exclude_set=sealed_set)
    best_confirm_floor = float(loaded.get("best_confirm_floor", 0.0) or 0.0)
    best_confirm_per_seed = dict(loaded.get("best_confirm_per_seed") or {})
    if confirm_sealed_seeds and best_confirm_per_seed:
        # Invalidate partial/older confirm baseline if fewer than 90% of current jury seeds were scored
        if len(set(confirm_sealed_seeds) & set(best_confirm_per_seed)) < int(0.9 * len(confirm_sealed_seeds)):
            best_confirm_floor, best_confirm_per_seed = 0.0, {}
    rolling_eval_stream = RollingSeedStream(start_seed=777000, reserved_sets=[sealed_set, fixed_set, set(confirm_sealed_seeds)])

    eval_caliber_sims = int(getattr(args, "eval_caliber_sims", 0) or 0) or int(args.mcts_sims)
    if args.caliber_seeds == "independent":
        caliber_eval_seeds = [int(args.caliber_seed_base) + i * int(args.caliber_seed_step) for i in range(int(args.caliber_seed_count))]
    elif loaded_caliber_seeds is not None:
        caliber_eval_seeds = list(loaded_caliber_seeds)
    else:
        caliber_eval_seeds = list(fixed_eval_seeds)
    caliber_sha = hashlib.sha256(json.dumps(sorted(int(s) for s in caliber_eval_seeds)).encode("utf-8")).hexdigest()[:16]
    caliber_instrument = "independent" if (args.caliber_seeds == "independent" or loaded_caliber_instrument == "independent") else "checkpoint"
    eval_rng = random.Random(20260907)

    if args.resume:
        args.games = start_done + args.games
    curriculum.total_games = max(1, int(args.games))
    curriculum.teacher_decay_games = max(1, int(args.games))
    total_batch_updates = max(1, (args.games - start_done) // args.batch)
    start_step = start_done // args.batch if start_done > 0 else 0
    initial_last_epoch = (start_step - 1) if start_step > 0 else -1
    sgdr_min_ratio = float(getattr(args, "sgdr_min_ratio", 0.1))

    if args.lr_cosine and args.lr_scheduler == "sgdr":
        sched_macro = DecayingCosineWarmRestartLR(opt_macro, T_cycle=args.sgdr_period, warmup_steps=args.sgdr_warmup, decay_factor=args.sgdr_decay, eta_min_ratio=sgdr_min_ratio, last_epoch=initial_last_epoch)
        sched_critic = DecayingCosineWarmRestartLR(opt_critic, T_cycle=args.sgdr_period, warmup_steps=args.sgdr_warmup, decay_factor=args.sgdr_decay, eta_min_ratio=sgdr_min_ratio, last_epoch=initial_last_epoch)
        sched_battle = DecayingCosineWarmRestartLR(opt_battle, T_cycle=args.sgdr_period, warmup_steps=args.sgdr_warmup, decay_factor=args.sgdr_decay, eta_min_ratio=sgdr_min_ratio, last_epoch=initial_last_epoch)
        if args.resume and m_ckpt is not None and m_ckpt.get("sched_macro") is not None:
            try:
                sched_macro.load_state_dict(m_ckpt["sched_macro"])
                if m_ckpt.get("sched_critic") is not None:
                    sched_critic.load_state_dict(m_ckpt["sched_critic"])
                if m_ckpt.get("sched_battle") is not None:
                    sched_battle.load_state_dict(m_ckpt["sched_battle"])
            except Exception as e:
                print(f"[SCHEDULER] Could not restore scheduler state ({e})")
    elif args.lr_cosine and args.lr_scheduler == "cosine":
        sched_macro = torch.optim.lr_scheduler.CosineAnnealingLR(opt_macro, T_max=total_batch_updates, eta_min=args.macro_lr * 0.2)
        sched_critic = torch.optim.lr_scheduler.CosineAnnealingLR(opt_critic, T_max=total_batch_updates, eta_min=args.macro_lr * 2.0 * 0.2)
        sched_battle = torch.optim.lr_scheduler.CosineAnnealingLR(opt_battle, T_max=total_batch_updates, eta_min=args.battle_lr * 0.2)
    else:
        sched_macro = sched_critic = sched_battle = None

    done = start_done
    current_scaffold_keys = 3 if heart_phase == "build" else int(args.scaffold_keys)
    last_scaffold_step_down = start_done
    ema_act4_reach = None
    target_dec_per_update = int(getattr(args, "target_decisions_per_update", 0) or 0)
    use_dec_batching = (target_dec_per_update > 0) and (not args.double_buffer)
    cumulative_decisions = int(m_ckpt.get("cumulative_decisions", 0) or 0) if (args.resume and isinstance(m_ckpt, dict)) else 0
    est_dec_per_game = 250.0

    def _build_extra_state() -> dict:
        return {
            "playout_state": playout_coevolver.state_dict(),
            "curriculum_state": curriculum.state_dict(),
            "frontier_state": frontier_reservoir.state_dict(),
            "plateau_state": plateau_detector.state_dict(),
            "best_confirm_floor": float(best_confirm_floor),
            "best_confirm_per_seed": dict(best_confirm_per_seed),
            "cumulative_decisions": int(cumulative_decisions),
        }

    def _save_pair(macro_path: Path, battle_path: Path, done_now: int) -> None:
        prov = training_provenance(args, done_now)
        life = int(loaded_lifetime + (done - start_done))
        torch.save(build_macro_checkpoint_payload(
            macro_net, macro_critic, ema_macro, done_now, best_floor, best_fixed, best_score,
            best_sealed_floor, best_sealed_per_seed, best_sealed_win_rate, prov, _eval_bsv,
            life, parent_checkpoint, eval_caliber_sims, caliber_eval_seeds, caliber_instrument,
            sealed_sha, sched_macro, sched_critic, sched_battle,
            ema_act1_rate, ema_act2_rate, ema_act3_rate, alpha_act2, alpha_act3, alpha_heart,
            current_scaffold_keys, ema_act4_reach, extra_state=_build_extra_state(),
        ), macro_path)
        torch.save(build_battle_checkpoint_payload(
            battle_net, ema_battle, done_now, best_floor, best_sealed_floor,
            best_sealed_per_seed, best_sealed_win_rate, prov, _eval_bsv, life, parent_checkpoint,
        ), battle_path)
        if playout_coevolver.accepted_updates > 0 or playout_coevolver.leaf_accepted_updates > 0:
            try:
                playout_coevolver.export_json(macro_path.parent / "playout_weights.json")
            except Exception:
                pass

    def save_latest(done_now: int) -> None:
        _save_pair(ckdir / "latest_macro.pt", ckdir / "latest_battle.pt", done_now)

    seed_group_size = max(1, int(getattr(args, "macro_seed_group_size", 1) or 1))
    games = build_grouped_train_seeds(
        args.games,
        seed_group_size,
        start_done=start_done,
        fixed_set=fixed_set,
        sealed_set=sealed_set,
        seen_seeds=rolling_eval_stream.seen_seeds,
    )
    rolling_eval_stream.reserved_sets.append(set(games))

    t0 = time.time()
    init_mark("seed sets + pools ready")
    ctx = mp.get_context("spawn")
    train_lock = Path(args.ckpt_dir or "checkpoints/coevolution") / "TRAINING_ACTIVE.lock"
    _acquire_train_lock(train_lock)
    import atexit as _atexit
    _atexit.register(lambda: train_lock.unlink() if train_lock.exists() else None)

    shared_macro = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).to("cpu"); shared_macro.eval(); shared_macro.share_memory()
    shared_macro_eval = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).to("cpu"); shared_macro_eval.eval(); shared_macro_eval.share_memory()
    shared_critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).to("cpu"); shared_critic.eval(); shared_critic.share_memory()
    shared_critic_eval = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).to("cpu"); shared_critic_eval.eval(); shared_critic_eval.share_memory()

    use_policy_srv = getattr(args, "policy_server", "off") != "off"
    if use_policy_srv:
        shared_battle = None
        shared_battle_eval = None
    else:
        shared_battle = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).to("cpu"); shared_battle.eval(); shared_battle.share_memory()
        shared_battle_eval = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).to("cpu"); shared_battle_eval.eval(); shared_battle_eval.share_memory()

    shared_version = ctx.Value("i", 0)
    shared_eval_version = ctx.Value("i", 0)
    shared_playout = ctx.Array("f", playout_coevolver.active_weights)
    shared_playout_nnue = ctx.Array("f", playout_coevolver.active_nnue_weights or zero_nnue_weights())
    shared_playout_leaf = ctx.Array("f", playout_coevolver.active_leaf_weights or zero_leaf_value_weights())
    shared_playout_version = ctx.Value("i", int(playout_coevolver.version))
    weight_lock = ctx.Lock()
    def _sync_shared_playout() -> None:
        with weight_lock:
            shared_playout[:] = playout_coevolver.active_weights
            shared_playout_nnue[:] = playout_coevolver.active_nnue_weights if playout_coevolver.active_nnue_weights is not None else zero_nnue_weights()
            shared_playout_leaf[:] = playout_coevolver.active_leaf_weights if playout_coevolver.active_leaf_weights is not None else zero_leaf_value_weights()
            shared_playout_version.value = int(playout_coevolver.version)
    with weight_lock:
        shared_macro.load_state_dict({k: v.cpu() for k, v in macro_net.state_dict().items()})
        shared_macro_eval.load_state_dict({k: v.cpu() for k, v in ema_macro.shadow.state_dict().items()})
        shared_critic.load_state_dict({k: v.cpu() for k, v in macro_critic.state_dict().items()})
        shared_critic_eval.load_state_dict({k: v.cpu() for k, v in macro_critic.state_dict().items()})
        if shared_battle is not None:
            shared_battle.load_state_dict({k: v.cpu() for k, v in battle_net.state_dict().items()})
        if shared_battle_eval is not None:
            shared_battle_eval.load_state_dict({k: v.cpu() for k, v in ema_battle.shadow.state_dict().items()})

    policy_srv, policy_addr = None, None
    if use_policy_srv:
        ps_dev = "cuda" if args.policy_server == "cuda" else "cpu"
        policy_srv = PolicyServerHandle(
            {k: v.cpu() for k, v in battle_net.state_dict().items()},
            device=ps_dev, max_batch=int(getattr(args, "policy_max_batch", 48)),
            window_ms=float(getattr(args, "policy_window_ms", 2.0)),
            eval_state_dict={k: v.cpu() for k, v in ema_battle.shadow.state_dict().items()},
            amp_dtype=amp_dtype,
            compile_model=bool(getattr(args, "policy_compile", False)),
        )
        policy_addr = f"127.0.0.1:{policy_srv.port}"
        print(f"[POLICY-SERVER] batched inference on {policy_srv.device}, {policy_addr}", flush=True)
        _atexit.register(lambda: policy_srv is not None and policy_srv.stop())

    task_queue, eval_task_queue, result_queue, eval_result_queue = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Queue()
    stop_event = ctx.Event()
    _prev_omp = os.environ.get("OMP_NUM_THREADS")
    _prev_mkl = os.environ.get("MKL_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    workers = []
    try:
        for i in range(args.workers):
            p = ctx.Process(
                target=daemon_worker_coevolve,
                args=(
                    i, task_queue, result_queue,
                    shared_macro, shared_battle, shared_version,
                    shared_macro_eval, shared_battle_eval, shared_eval_version,
                    weight_lock, stop_event, eval_result_queue, shared_critic, policy_addr,
                    shared_playout, shared_playout_version, shared_playout_nnue,
                ),
                kwargs={
                    "eval_task_queue": eval_task_queue,
                    "shared_critic_eval": shared_critic_eval,
                    "shared_playout_leaf": shared_playout_leaf,
                    "envs_per_worker": int(getattr(args, "envs_per_worker", 1) or 1),
                },
                daemon=True,
            )
            p.start()
            workers.append(p)
    finally:
        if _prev_omp is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = _prev_omp
        if _prev_mkl is None:
            os.environ.pop("MKL_NUM_THREADS", None)
        else:
            os.environ["MKL_NUM_THREADS"] = _prev_mkl

    init_mark("workers spawned")
    next_task_idx = start_done
    pending_train_results: list[dict] = []
    outstanding = 0
    batch_index = 0
    staleness_violations = 0
    cum = {
        "n": 0, "floor": 0.0, "act3": 0, "act4": 0, "heart": 0, "keys": [0, 0, 0],
        "card_offers": 0, "card_picks": 0, "treasure_steps": 0, "chest_offers": 0,
        "key_offers": 0, "key_takes": 0, "campfire_steps": 0, "recall_takes": 0,
        "boss_relics": 0, "boss_relic_picks": {}, "boss_relic_picks_act": {},
        "shop_buys": {}, "dec": {}, "auto": {}, "crashed": 0,
    }
    aux_hist: list[tuple[float, float]] = []
    last_deck_phi_refit = start_done
    deck_log_warned = False
    in_flight_cap = pipeline_depth if args.double_buffer else max(args.batch, 1)
    if (not use_dec_batching) and (not args.double_buffer) and int(args.workers) > int(in_flight_cap):
        print(
            f"[PIPELINE][WARN] workers={args.workers} > in_flight_cap={in_flight_cap} without "
            f"--double-buffer; excess workers will idle waiting on task queue.",
            flush=True,
        )

    def get_current_temperature(current_game: int) -> float:
        return compute_cyclic_temperature(current_game, period=args.macro_temp_period, temp_min=args.macro_temp_min, temp_max=args.macro_temp_max)

    def get_current_teacher_prob(current_game: int) -> float:
        if int(args.mcts_sims) <= 0:
            return 0.0
        if not args.teacher_anneal:
            return 0.0 if (float(args.teacher_prob_min) <= 0.0 and float(args.teacher_prob_act3) <= 0.0) else 1.0
        progress = min(1.0, max(0.0, float(current_game) / float(args.games)))
        return args.teacher_prob_min + (1.0 - args.teacher_prob_min) * 0.5 * (1.0 + math.cos(math.pi * progress))

    def enqueue_train_task(game_seed: int):
        nonlocal outstanding
        if next_task_idx >= len(games):
            return
        _grp_idx = (next_task_idx - start_done) // seed_group_size
        _grp_rng = random.Random(int(game_seed) ^ (_grp_idx * 0x9E3779B9)) if seed_group_size > 1 else random
        is_act4 = bool(champion_pool.size() > 0 and _grp_rng.random() < args.scaffold_act4_prob)
        loadout, d, jump_act3, jump_act4 = None, None, False, False
        if (not is_act4) and act3_entry_pool and _grp_rng.random() < args.scaffold_act3_prob:
            jump_act3 = True
            loadout = resolve_act3_entry_loadout(dict(_grp_rng.choice(act3_entry_pool)))
            d = list(loadout["deck"]) if loadout.get("deck") else None
        elif is_act4:
            jump_act4 = True
            d = champion_pool.sample_deck(rng=(_grp_rng if seed_group_size > 1 else None))
            if act3_loadout_pool:
                loadout = resolve_act4_entry_loadout(dict(_grp_rng.choice(act3_loadout_pool)), args.act4_entry_hp)
                if loadout.get("deck"):
                    d = list(loadout["deck"])
        elif len(frontier_reservoir) > 0 and _grp_rng.random() < float(reward_opts.get("dynamic_frontier_prob", getattr(args, "frontier_prob", 0.0))):
            loadout = frontier_reservoir.sample(rng_frontier if seed_group_size <= 1 else _grp_rng)
            d = list(loadout["deck"]) if loadout and loadout.get("deck") else None
        else:
            _cp_rng = _grp_rng if seed_group_size > 1 else None
            entry = champion_pool.sample_entry(rng=_cp_rng) if champion_pool.should_use_champion(train=True, rng=_cp_rng) else None
            d = list(entry["deck"]) if entry else None
            if entry is not None and args.champion_loadout != "none":
                relics = list(entry.get("relics", []) or [])
                if relics:
                    loadout = {"relics": relics}
                    if args.champion_loadout == "full":
                        loadout.update({k: entry.get(k) for k in ("max_hp", "hp", "gold")})
                    else:
                        loadout.update({"max_hp": None, "hp": None, "gold": None})
        temp = get_current_temperature(next_task_idx)
        teacher_prob, teacher_prob_act3 = curriculum.teacher_probs(next_task_idx, get_current_teacher_prob(next_task_idx))
        missing_key = None if args.scaffold_key_mode == "rotate" else args.scaffold_key_mode[len("no-"):]
        doping = float(getattr(args, "scaffold_key_rotate_prob", 0.0) or 0.0)
        if missing_key is not None and doping > 0.0 and (int(game_seed) % 1000) < int(round(doping * 1000)):
            missing_key = None
        initial_keys = None if (loadout and loadout.get("entry_kind")) else get_scaffold_keys_tuple(current_scaffold_keys, seed=game_seed, missing=missing_key)
        _sg_id = (
            (_grp_idx, int(game_seed), 4 if jump_act4 else (3 if jump_act3 else (1 if d is not None else 0)), int(zlib.crc32(repr((d, loadout)).encode()) & 0xFFFFFFFF))
            if seed_group_size > 1 else None
        )
        task_queue.put((
            "TRAIN", game_seed, args.mcts_sims, 0, d, temp, teacher_prob,
            int(shared_version.value), float(teacher_prob_act3),
            (4 if jump_act4 else (3 if jump_act3 else 0)),
            initial_keys, loadout, reward_opts, _sg_id,
        ))
        outstanding += 1

    def maintain_pipeline():
        nonlocal next_task_idx
        while outstanding < in_flight_cap and next_task_idx < len(games):
            enqueue_train_task(games[next_task_idx])
            next_task_idx += 1

    def wait_pipeline_dequeued(timeout_s: float = 900.0):
        if not args.double_buffer or pipeline_depth <= 0:
            return
        t_start = time.time()
        while True:
            try:
                qsz = task_queue.qsize()
            except (NotImplementedError, OSError, ValueError):
                time.sleep(0.05)
                qsz = None
            if qsz == 0 or task_queue.empty():
                return
            if time.time() - t_start > timeout_s or not any(p.is_alive() for p in workers):
                return
            time.sleep(0.001)

    def _pump_train_results():
        for _ in range(4096):
            try:
                msg = result_queue.get_nowait()
            except (queue.Empty, TimeoutError):
                break
            if msg[0] == "TRAIN":
                pending_train_results.append(msg[1])

    def drain_eval_results(n: int, return_tagged: bool = False):
        got, by_tag, idle = [], {}, 0
        while len(got) < n:
            try:
                msg = eval_result_queue.get(timeout=0.25)
            except (queue.Empty, TimeoutError):
                idle += 1
                if not any(p.is_alive() for p in workers):
                    raise RuntimeError("[CO-TRAIN] All worker processes terminated unexpectedly during eval!")
                if idle > 4:
                    _pump_train_results()
                continue
            idle = 0
            if msg[0] == "EVAL":
                got.append(msg[2])
                by_tag.setdefault(str(msg[1]), []).append(msg[2])
            _pump_train_results()
        return by_tag if return_tagged else got

    def run_eval(cur_best_joint: float, cur_best_fixed: float, current_done: int = 0):
        ema_battle_cpu = {k: v.cpu() for k, v in ema_battle.shadow.state_dict().items()}
        if policy_srv is not None:
            policy_srv.update_weights(ema_battle_cpu, slot="eval")
        with weight_lock:
            shared_macro_eval.load_state_dict({k: v.cpu() for k, v in ema_macro.shadow.state_dict().items()})
            shared_critic_eval.load_state_dict({k: v.cpu() for k, v in macro_critic.state_dict().items()})
            if shared_battle_eval is not None:
                shared_battle_eval.load_state_dict(ema_battle_cpu)
            shared_eval_version.value += 1

        pure_eval_mode = "pure_lookahead" if args.eval_lookahead else "pure"
        track1_seeds = rolling_eval_stream.next_batch(len(fixed_eval_seeds)) if args.eval_rolling_seeds else fixed_eval_seeds
        for s in track1_seeds:
            eval_task_queue.put(("EVAL", s, 0, 0, "track1", pure_eval_mode, _eval_bsv, _eval_rv_path,
                                 _eval_h_turns, _eval_h_steps, _eval_dets, False))
        for s in caliber_eval_seeds:
            eval_task_queue.put(("EVAL", s, eval_caliber_sims, 0, "caliber", "search", _eval_bsv, _eval_rv_path,
                                 _eval_h_turns, _eval_h_steps, _eval_dets, _eval_search_prior))
        ev_buckets = drain_eval_results(len(track1_seeds) + len(caliber_eval_seeds), return_tagged=True)
        eval_fixed = ev_buckets.get("track1", [])
        eval_caliber = ev_buckets.get("caliber", [])
        stat_fixed = _summarize_eval_batch(eval_fixed)
        avg_fixed = stat_fixed["avg_floor"]

        # Pure-caliber progress the sealed gate cannot see.
        if avg_fixed > pure_track["fixed"] + 0.05:
            pure_track["fixed"] = float(avg_fixed)
            pure_track["done"] = int(current_done)
            pure_path = os.path.join(str(getattr(args, "ckpt_dir", ".") or "."), "pure_best_macro.pt")
            try:
                torch.save({
                    "net": macro_net.state_dict(),
                    "critic": macro_critic.state_dict(),
                    "ema": ema_macro.shadow.state_dict(),
                    "done": current_done,
                    "best_fixed": float(avg_fixed),
                    "eval_caliber_mode": "pure",
                    "eval_caliber_seeds": list(track1_seeds),
                    "provenance": training_provenance(args, current_done),
                }, pure_path)
                print(f"[PURE-TRACK] {avg_fixed:.2f} floors at done={current_done} -> saved {pure_path}", flush=True)
            except Exception as pure_e:
                print(f"[PURE-TRACK][WARN] could not save {pure_path}: {type(pure_e).__name__}: {pure_e}", flush=True)

        base_gate = 16.5
        gate = max(base_gate, cur_best_fixed - 2.5) if cur_best_fixed > 0 else base_gate
        passed_gate = (avg_fixed >= gate) or (current_done > 0 and current_done % 2048 == 0 and avg_fixed >= 15.0)
        stat_caliber = _summarize_eval_batch(eval_caliber)
        avg_caliber = stat_caliber["avg_floor"]

        avg_dyn, wins_dyn, boss_dyn = 0.0, 0, 0
        stat_dyn = _summarize_eval_batch([])
        if args.eval_dynamic_search and passed_gate:
            dynamic_seeds: list[int] = []
            while len(dynamic_seeds) < 30:
                ds = eval_rng.randint(1, 10**9)
                if ds not in fixed_set and ds not in dynamic_seeds and ds not in sealed_set:
                    dynamic_seeds.append(ds)
            for s in dynamic_seeds:
                eval_task_queue.put(("EVAL", s, args.mcts_sims, 0, "dyn", "search", _eval_bsv, _eval_rv_path,
                                     _eval_h_turns, _eval_h_steps, _eval_dets, _eval_search_prior))
            eval_dyn = drain_eval_results(len(dynamic_seeds))
            stat_dyn = _summarize_eval_batch(eval_dyn)
            avg_dyn, wins_dyn, boss_dyn = stat_dyn["avg_floor"], stat_dyn["wins"], stat_dyn["act1_reach"]

        joint_floor = 0.4 * avg_fixed + 0.6 * (avg_dyn if (args.eval_dynamic_search and passed_gate) else avg_caliber)
        return {
            "avg_fixed": avg_fixed, "wins_fixed": stat_fixed["wins"], "boss_fixed": stat_fixed["act1_reach"],
            "stat_fixed": stat_fixed, "stat_dyn": stat_dyn, "stat_caliber": stat_caliber,
            "avg_dyn": avg_dyn, "wins_dyn": wins_dyn, "boss_dyn": boss_dyn,
            "joint_floor": joint_floor, "passed_gate": passed_gate, "gate": gate,
            "avg_caliber": avg_caliber, "wins_caliber": stat_caliber["wins"],
            "boss_caliber": stat_caliber["act1_reach"], "caliber_ran": True,
            "caliber_seeds": list(caliber_eval_seeds), "track1_seeds": list(track1_seeds),
        }

    def run_sealed_eval(seeds: list[int], mcts_sims: int) -> dict:
        for s in seeds:
            eval_task_queue.put(("EVAL", s, mcts_sims, 0, "sealed", "search", _eval_bsv, _eval_rv_path,
                                 _eval_h_turns, _eval_h_steps, _eval_dets, _eval_search_prior))
        eval_sealed = drain_eval_results(len(seeds))
        st = _summarize_eval_batch(eval_sealed)
        try:
            st["per_seed"] = {int(r["seed"]): int(r["floor"]) for r in eval_sealed}
        except Exception:
            st["per_seed"] = {}
        return st

    last_eval_future_busy = False
    async_eval_proc = None
    async_eval_job_q = None
    async_eval_out_q = None
    if bool(getattr(args, "async_eval", False)):
        async_eval_job_q = ctx.Queue()
        async_eval_out_q = ctx.Queue()
        _ae_workers = int(getattr(args, "async_eval_workers", 0) or 0) or max(2, min(6, args.workers // 4 or 2))
        # Non-daemon so async_eval_loop can spawn a ProcessPoolExecutor safely; cleaned up in finally/atexit.
        async_eval_proc = ctx.Process(
            target=async_eval_loop,
            args=(async_eval_job_q, async_eval_out_q, policy_addr, _ae_workers),
            kwargs={"stop_event": stop_event},
            daemon=False,
        )
        async_eval_proc.start()
        _atexit.register(lambda: async_eval_proc is not None and async_eval_proc.is_alive() and async_eval_proc.terminate())

    def _record_eval_and_promote(ev_res: dict, current_done: int,
                                 snap_macro_sd=None, snap_critic_sd=None, snap_battle_sd=None,
                                 precomputed_gate: dict | None = None,
                                 snap_playout: tuple | None = None) -> None:
        nonlocal best_score, best_sealed_floor, best_sealed_win_rate, best_sealed_per_seed
        nonlocal best_confirm_floor, best_confirm_per_seed, eval_replay_count
        nonlocal best_floor, best_fixed, run_eval_count, run_best_caliber, run_best_fixed, run_best_sealed

        avg_fixed = float(ev_res["avg_fixed"])
        track1_seeds = ev_res["track1_seeds"]
        curriculum.update_from_eval(ev_res.get("stat_fixed"), ev_res.get("stat_caliber"))
        if avg_fixed > pure_track["fixed"] + 0.05:
            pure_track["fixed"] = float(avg_fixed)
            pure_track["done"] = int(current_done)
            pure_path = os.path.join(str(getattr(args, "ckpt_dir", ".") or "."), "pure_best_macro.pt")
            try:
                torch.save({
                    "net": macro_net.state_dict() if snap_macro_sd is None else snap_macro_sd,
                    "critic": macro_critic.state_dict() if snap_critic_sd is None else snap_critic_sd,
                    "ema": ema_macro.shadow.state_dict() if snap_macro_sd is None else snap_macro_sd,
                    "done": current_done,
                    "best_fixed": avg_fixed,
                    "eval_caliber_mode": "pure",
                    "eval_caliber_seeds": list(track1_seeds),
                    "provenance": training_provenance(args, current_done),
                }, pure_path)
                print(f"[PURE-TRACK] {avg_fixed:.2f} floors at done={current_done} -> saved {pure_path}", flush=True)
            except Exception as pure_e:
                print(f"[PURE-TRACK][WARN] could not save {pure_path}: {type(pure_e).__name__}: {pure_e}", flush=True)

        elapsed = time.time() - t0
        star = ""
        is_new_champ = False
        if ev_res["caliber_ran"]:
            run_eval_count += 1
            run_best_caliber = max(run_best_caliber, float(ev_res["avg_caliber"]))
            run_best_fixed = max(run_best_fixed, float(ev_res["avg_fixed"]))
            def _swap_eval(m_sd, b_sd, c_sd=None):
                if b_sd is not None and policy_srv is not None:
                    policy_srv.update_weights(b_sd, slot="eval")
                if m_sd is not None or c_sd is not None:
                    with weight_lock:
                        if m_sd is not None:
                            shared_macro_eval.load_state_dict(m_sd)
                        if c_sd is not None:
                            shared_critic_eval.load_state_dict(c_sd)
                        if shared_battle_eval is not None and b_sd is not None:
                            shared_battle_eval.load_state_dict(b_sd)
                        shared_eval_version.value += 1
            _s2 = None
            gate2_passed = False
            if precomputed_gate is not None and precomputed_gate.get("ran"):
                improved_g1 = bool(precomputed_gate.get("improved_g1", False))
                if improved_g1:
                    stat_sealed = precomputed_gate["stat_sealed"]
                    avg_sealed = float(precomputed_gate["avg_sealed"])
                    win_rate_sealed = float(precomputed_gate["win_rate_sealed"])
                    per_seed = dict(precomputed_gate.get("per_seed") or {})
                    run_best_sealed = max(run_best_sealed, avg_sealed)
                    if precomputed_gate.get("gate2_note"):
                        print(f"[GATE 2 PAIRED] {precomputed_gate['gate2_note']}", flush=True)
                    gate2_passed = bool(precomputed_gate["gate2_passed"])
                    _s2 = precomputed_gate.get("s2")
                    if _s2:
                        best_confirm_floor = float(_s2["new_confirm_floor"])
                        best_confirm_per_seed = dict(_s2["new_confirm_per_seed"])
                        if _s2["selected_kind"] == "swa":
                            snap_macro_sd, snap_critic_sd, snap_battle_sd = _s2["macro_sd"], _s2["critic_sd"], _s2["battle_sd"]
            else:
                improved_g1 = (
                    (ev_res["avg_caliber"] > best_score)
                    or (best_sealed_floor <= 0.0 and ev_res["avg_caliber"] >= 35.0)
                    or (best_sealed_floor > 0.0 and ev_res["avg_caliber"] >= (best_sealed_floor - 1.5))
                    or (best_confirm_floor > 0.0 and ev_res["avg_caliber"] >= (best_confirm_floor - 1.5))
                )
                if promotion_disabled_reason:
                    improved_g1 = False
                if improved_g1:
                    _ev_m = {k: v.cpu() for k, v in ema_macro.shadow.state_dict().items()} if snap_macro_sd is None else snap_macro_sd
                    _ev_c = {k: v.cpu() for k, v in macro_critic.state_dict().items()} if snap_critic_sd is None else snap_critic_sd
                    _ev_b = {k: v.cpu() for k, v in ema_battle.shadow.state_dict().items()} if snap_battle_sd is None else snap_battle_sd
                    _swap_eval(snap_macro_sd, snap_battle_sd, c_sd=snap_critic_sd)
                    stat_sealed = run_sealed_eval(sealed_eval_seeds, eval_caliber_sims)
                    avg_sealed, win_rate_sealed = stat_sealed["avg_floor"], stat_sealed["win_rate"]
                    run_best_sealed = max(run_best_sealed, float(avg_sealed))
                    per_seed = stat_sealed.get("per_seed") or {}
                    paired = compute_paired_stats(per_seed, best_sealed_per_seed)
                    _s1_margin = 3.00 if confirm_sealed_seeds else GATE2_INFERIORITY_MARGIN
                    if best_sealed_floor <= 0.0:
                        gate2_passed = True
                    elif paired is not None:
                        gate2_passed, _gate2_note = gate2_decision(paired, avg_sealed, best_sealed_floor, margin=_s1_margin)
                        print(f"[GATE 2 PAIRED] {_gate2_note}", flush=True)
                    else:
                        gate2_passed = avg_sealed >= (best_sealed_floor + SEALED_PROMOTION_MARGIN) or (
                            avg_sealed >= best_sealed_floor and win_rate_sealed > best_sealed_win_rate + 0.02
                        )
                    if gate2_passed and confirm_sealed_seeds:
                        def _swap_playout(pw, pnnue, pleaf=None):
                            with weight_lock:
                                if pw is not None:
                                    shared_playout[:] = list(pw)
                                if shared_playout_nnue is not None:
                                    shared_playout_nnue[:] = list(pnnue) if pnnue is not None else zero_nnue_weights()
                                if shared_playout_leaf is not None:
                                    shared_playout_leaf[:] = list(pleaf) if pleaf is not None else zero_leaf_value_weights()
                                shared_playout_version.value += 1
                        _s2 = evaluate_stage2_jury_and_swa(
                            stage1_ok=bool(gate2_passed), confirm_seeds=confirm_sealed_seeds,
                            best_confirm_floor=best_confirm_floor, best_confirm_per_seed=best_confirm_per_seed,
                            snap_macro_sd=_ev_m, snap_critic_sd=_ev_c, snap_battle_sd=_ev_b,
                            avg_sealed=avg_sealed, current_done=current_done, eval_caliber_sims=eval_caliber_sims,
                            soup_agg=soup_agg, active_playout_w=playout_coevolver.active_weights,
                            ckdir=ckdir, run_sealed_eval_fn=run_sealed_eval, swap_eval_weights_fn=_swap_eval,
                            active_playout_nnue_w=playout_coevolver.active_nnue_weights,
                            active_playout_leaf_w=playout_coevolver.active_leaf_weights,
                            swap_playout_fn=_swap_playout,
                        )
                        gate2_passed = bool(_s2["gate2_passed"])
                        best_confirm_floor = float(_s2["new_confirm_floor"])
                        best_confirm_per_seed = dict(_s2["new_confirm_per_seed"])
                        if _s2["selected_kind"] == "swa":
                            snap_macro_sd, snap_critic_sd, snap_battle_sd = _s2["macro_sd"], _s2["critic_sd"], _s2["battle_sd"]

            if gate2_passed:
                    is_new_champ = True
                    best_score = float(ev_res["avg_caliber"])
                    best_sealed_floor, best_sealed_win_rate = float(avg_sealed), float(win_rate_sealed)
                    best_sealed_per_seed = dict(per_seed)
                    best_floor = float(best_confirm_floor if (confirm_sealed_seeds and best_confirm_floor > 0.0) else avg_sealed)
                    best_fixed = float(ev_res["avg_fixed"])
                    _ckind = _s2["selected_kind"].upper() if _s2 else "DOUBLE-GATE"
                    star = f" *NEW CHAMPION ({_ckind} Verified)!"
                    if snap_macro_sd is None:
                        _save_pair(ckdir / "best_macro.pt", ckdir / "best_battle.pt", current_done)
                        safe_export_models(ema_macro.shadow, ema_battle.shadow, ckdir, best_floor,
                                           allow_production_deploy=(not args.no_export), macro_critic=macro_critic)
                    else:
                        save_snapshot_champion(
                            ckdir, snap_macro_sd, snap_critic_sd, snap_battle_sd, current_done, best_floor, best_fixed,
                            best_score, best_sealed_floor, best_sealed_per_seed, best_sealed_win_rate,
                            training_provenance(args, current_done), _eval_bsv,
                            int(loaded_lifetime + (current_done - start_done)), parent_checkpoint,
                            eval_caliber_sims, caliber_eval_seeds, caliber_instrument,
                            sealed_sha, sched_macro, sched_critic, sched_battle,
                            ema_act1_rate, ema_act2_rate, ema_act3_rate, alpha_act2, alpha_act3, alpha_heart,
                            current_scaffold_keys, ema_act4_reach, allow_production_deploy=(not args.no_export),
                            extra_state=_build_extra_state(),
                        )
                    save_champion_playout_sidecar(playout_coevolver, ckdir / "best_playout_weights.json", snap_playout=snap_playout, s2=_s2)

        save_latest(done)
        eval_replay_count += 1
        _rs_every = max(1, int(getattr(args, "replay_save_every_evals", 2) or 1))
        if (not skip_battle_replay) and eval_replay_count % _rs_every == 0:
            replay_saver.submit_torch_save(replay_buffer.state_dict(), replay_buffer_path)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        track1_name = "Rolling Pure" if args.eval_rolling_seeds else "Fixed Pure"
        if not ev_res["passed_gate"]:
            eval_summary = f"{_format_eval_summary(track1_name, ev_res['stat_fixed'])} | Dynamic Search: SKIPPED"
        elif args.eval_dynamic_search:
            eval_summary = f"{_format_eval_summary(track1_name, ev_res['stat_fixed'])} | {_format_eval_summary('Dynamic Search', ev_res['stat_dyn'])}"
        else:
            eval_summary = f"{_format_eval_summary(track1_name, ev_res['stat_fixed'])} | {_format_eval_summary('Fixed Search Caliber', ev_res['stat_caliber'])}"
        print(f"[EVAL-CALIBER] this={ev_res['avg_caliber']:.2f} best_score={best_score:.2f} "
              f"{'(NEW CHAMPION) ' if is_new_champ else ''}| sealed_best={best_sealed_floor:.2f}", flush=True)
        print(f"[{current_done}/{args.games}] Eval -> {eval_summary} | Camp: {check_campfire_profile(ema_macro.shadow)} | {elapsed:.0f}s{star}", flush=True)

        if ev_res["caliber_ran"]:
            _m_snap = ema_macro.shadow.state_dict() if snap_macro_sd is None else snap_macro_sd
            _c_snap = macro_critic.state_dict() if snap_critic_sd is None else snap_critic_sd
            _b_snap = ema_battle.shadow.state_dict() if snap_battle_sd is None else snap_battle_sd
            _wd_cal = float(ev_res["avg_caliber"])
            _sp_wd = resolve_watchdog_anchor_playout(playout_coevolver, snap_playout=snap_playout)
            if is_new_champ:
                _po_w, _po_nn, _po_lf = resolve_watchdog_anchor_playout(playout_coevolver, snap_playout=snap_playout, s2=_s2)
                watchdog.set_anchor(
                    current_done, _wd_cal, _m_snap, _c_snap, _b_snap,
                    _po_w, playout_nnue_weights=_po_nn, playout_leaf_weights=_po_lf,
                )
                _wd_ev = {"action": "anchor_updated", "anchor_score": float(watchdog.anchor_score)}
            else:
                _wd_ev = watchdog.observe_eval(
                    current_done, _wd_cal, _m_snap, _c_snap, _b_snap,
                    _sp_wd[0], playout_nnue_weights=_sp_wd[1], playout_leaf_weights=_sp_wd[2],
                )
            if _wd_ev.get("action") == "rollback":
                    macro_net.load_state_dict(_wd_ev["macro_sd"])
                    ema_macro.shadow.load_state_dict(_wd_ev["macro_sd"])
                    macro_critic.load_state_dict(_wd_ev["critic_sd"])
                    battle_net.load_state_dict(_wd_ev["battle_sd"])
                    ema_battle.shadow.load_state_dict(_wd_ev["battle_sd"])
                    for _opt_rst in (opt_macro, opt_critic, opt_battle):
                        reset_optimizer_state(_opt_rst)
                    if _wd_ev.get("playout") and playout_coevolver.set_weights(
                        _wd_ev["playout"], bump_version=True,
                        nnue_weights=_wd_ev.get("playout_nnue"),
                        leaf_value_weights=_wd_ev.get("playout_leaf"),
                    ):
                        _sync_shared_playout()
                    with weight_lock:
                        shared_macro.load_state_dict({k: v.cpu() for k, v in macro_net.state_dict().items()})
                        if shared_battle is not None:
                            shared_battle.load_state_dict({k: v.cpu() for k, v in battle_net.state_dict().items()})
                        shared_critic.load_state_dict({k: v.cpu() for k, v in macro_critic.state_dict().items()})
                        shared_version.value += 1
                    if policy_srv is not None:
                        policy_srv.update_weights({k: v.cpu() for k, v in battle_net.state_dict().items()})
                    print(f"[WATCHDOG][ROLLBACK] cal={_wd_ev['current_score']:.2f} dropped >{watchdog.rollback_margin:.2f} "
                          f"below anchor={_wd_ev['anchor_score']:.2f} (done={_wd_ev['anchor_done']}); restored + 0.5x LR cooldown", flush=True)
                    emit_event("watchdog_rollback", done=int(current_done), anchor=float(_wd_ev["anchor_score"]),
                               current=float(_wd_ev["current_score"]), rollbacks=int(_wd_ev["rollbacks"]))
            _pl_m = float(_s2["confirm_stat"]["avg_floor"]) if (_s2 and _s2.get("confirm_stat")) else float(ev_res["avg_caliber"])
            if _wd_ev.get("action") != "rollback" and plateau_detector.observe_eval(_pl_m):
                for _sc in (sched_macro, sched_critic, sched_battle):
                    if _sc is not None and hasattr(_sc, "soft_restart"):
                        _sc.soft_restart(0.65)
                if getattr(args, "playout_coevolve", False):
                    _pf = playout_coevolver.maybe_refresh(current_done, lr=float(getattr(args, "playout_lr", 2e-3)), anchor_kl=float(getattr(args, "playout_anchor_kl", 0.15)), force=True)
                    if _pf and _pf.get("accepted"):
                        _sync_shared_playout()
                        save_playout_sidecar_file(playout_coevolver, ckdir / "playout_weights.json")
                print(f"[PLATEAU-ESCAPE] done={current_done} metric={_pl_m:.2f} cycle={plateau_detector.escape_cycles_triggered} -> soft LR restart (0.65x), Boss MCTS+entropy pulse", flush=True)

    def _drain_async_eval(wait: bool = False) -> None:
        nonlocal last_eval_future_busy
        if not last_eval_future_busy or async_eval_out_q is None:
            return
        try:
            payload = async_eval_out_q.get(timeout=3600.0) if wait else async_eval_out_q.get_nowait()
        except (queue.Empty, TimeoutError):
            return
        last_eval_future_busy = False
        ev_res = summarize_eval_tracks(
            _summarize_eval_batch,
            payload["eval_fixed"], payload["eval_caliber"], payload["eval_dyn"],
            payload["track1_seeds"], payload["caliber_seeds"], best_fixed, args.eval_dynamic_search,
        )
        _record_eval_and_promote(
            ev_res, payload["done"],
            snap_macro_sd=payload["macro_sd"],
            snap_critic_sd=payload["critic_sd"],
            snap_battle_sd=payload["battle_sd"],
            precomputed_gate=payload.get("bg_promotion"),
            snap_playout=(
                payload.get("playout_weights"),
                payload.get("playout_nnue_weights"),
                payload.get("playout_leaf_weights"),
            ),
        )

    if not use_dec_batching:
        maintain_pipeline()
    print(f"[INITIAL PROFILE] {check_campfire_profile(macro_net)}", flush=True)
    allowed_lag = args.staleness if args.double_buffer else 1
    allowed_spread = (0 if args.staleness <= 1 else 1) if args.double_buffer else 1
    init_mark("ready: first batch starts")
    print(f"[CO-TRAIN] Starting streaming co-training for {args.games} games (from {start_done})...", flush=True)
    next_eval = ((done // args.eval_every) + 1) * args.eval_every if args.eval_every > 0 else (args.games + 1)

    def _next_train_result():
        while True:
            try:
                msg = result_queue.get(timeout=60.0)
            except (queue.Empty, TimeoutError):
                if not any(p.is_alive() for p in workers):
                    raise RuntimeError("[CO-TRAIN] All worker processes terminated unexpectedly!")
                continue
            if msg[0] == "TRAIN":
                return msg[1]

    try:
        while done < len(games):
            batch_t0 = time.perf_counter()
            if use_dec_batching:
                slot_cap = max(int(args.batch), int(args.workers) * max(1, int(args.envs_per_worker or 1)))
                results, batch_decisions, outstanding, next_task_idx, est_dec_per_game = collect_decision_batch(
                    _next_train_result, enqueue_train_task, target_dec_per_update,
                    slot_cap, done, len(games), outstanding, next_task_idx, games, est_dec_per_game,
                )
                if not results:
                    break
            else:
                target_batch_n = min(int(args.batch), max(0, len(games) - done))
                results = collect_grpo_batch(
                    pending_train_results,
                    _next_train_result,
                    target_n=target_batch_n,
                    seed_group_size=seed_group_size,
                    total_games=max(0, len(games) - start_done),
                )
                outstanding -= len(results)
                if not results:
                    break
                maintain_pipeline()
                batch_decisions = sum(game_decision_count(r) for r in results)
            cumulative_decisions += int(batch_decisions)
            t_collected = time.perf_counter()
            if outstanding < 0:
                outstanding = max(0, next_task_idx - (done + len(results)))

            batch_index += 1
            gen_versions = [int(r.get("train_version", shared_version.value)) for r in results]
            observed_lag = int(shared_version.value) - max(gen_versions)
            gen_spread = max(gen_versions) - min(gen_versions)
            if observed_lag > allowed_lag or gen_spread > allowed_spread or any(r.get("epoch_mismatch") for r in results):
                staleness_violations += 1

            for r in results:
                done += 1
                if r.get("playout_samples") and getattr(args, "playout_coevolve", False):
                    playout_coevolver.add_game_samples(r["playout_samples"])
                if r.get("leaf_samples") and getattr(args, "playout_coevolve", False):
                    playout_coevolver.add_leaf_samples(r["leaf_samples"])
                if r.get("deck_cf_snapshots") and float(getattr(args, "deck_cf_coef", 0.0)) > 0.0:
                    deck_cf_oracle.add_snapshots(r["deck_cf_snapshots"])
                if (r.get("floor", 0) >= 35 or r.get("win", False)) and not r.get("is_champion", False) and not r.get("is_frontier", False):
                    champion_pool.register_deck(r.get("deck_cards", []), r["floor"], r["win"], loadout=r.get("loadout"))
                    if args.deck_log and int(r.get("floor", 0) or 0) >= 52:
                        try:
                            append_deck_log(args.deck_log, r)
                        except Exception as e:
                            if not deck_log_warned:
                                print(f"[DECK-LOG][WARN] {e}", flush=True)
                                deck_log_warned = True
            if float(reward_opts.get("dynamic_frontier_prob", getattr(args, "frontier_prob", 0.0))) > 0.0:
                frontier_reservoir.record_batch(results, done_games=done)
            if float(getattr(args, "deck_cf_coef", 0.0)) > 0.0:
                dcf_rep = deck_cf_oracle.poll_refresh()
                if dcf_rep is not None:
                    print(f"[DECK-CF] eval={dcf_rep['evaluated']} added={dcf_rep['accepted']} buf={dcf_rep['buffer_size']} ({dcf_rep.get('elapsed_s', 0.0):.2f}s)", flush=True)
                deck_cf_oracle.submit_refresh_async(done)

            cur_batch = extract_flat_batch(results, boss_oversample=int(getattr(args, "battle_boss_oversample", 1)))
            t_battle_start = time.perf_counter()
            battle_res = run_battle_ppo_distill_update(
                battle_net, ema_battle, opt_battle, cur_batch, replay_buffer,
                device, amp_dtype, use_amp, args.battle_epochs, args.battle_batch_size,
                current_game=done, per_age_halflife=float(getattr(args, "per_age_halflife", 0.0)),
                target_kl=float(getattr(args, "battle_target_kl", 0.0)),
                value_loss_mode=str(getattr(args, "battle_value_loss", "mse")),
                value_clip=float(getattr(args, "battle_value_clip", 0.0) or 0.0),
                grad_accum=int(getattr(args, "battle_grad_accum", 1) or 1),
                entropy_coef=float(getattr(args, "battle_entropy", 0.01)),
                hl_detach=bool(getattr(args, "hl_detach", False)),
                skip_replay=skip_battle_replay,
            )
            battle_loss_val = float(battle_res["battle_loss_val"])
            if battle_res["total_steps"] > 0:
                print(f"[BATTLE] update ppo={battle_res['ppo_samples']} distill={battle_res['distill_samples']} | "
                      f"{battle_res['total_steps']} steps in {battle_res['total_bt']:.1f}s | kl={battle_res.get('ppo_kl', 0.0):.4f} "
                      f"ev={battle_res.get('val_expl_var', 0.0):.2f} amp={int(use_amp)} skip_nf={int(battle_res.get('skipped_nonfinite', 0))}", flush=True)
                emit_event("battle", samples=int(battle_res["tot_samples"]), mb=int(battle_res["mb_size"]),
                           epochs=int(battle_res.get("ppo_epochs_ran") or args.battle_epochs), steps=int(battle_res["total_steps"]),
                           secs=round(float(battle_res["total_bt"]), 3), amp=int(bool(use_amp)),
                           kl=round(float(battle_res.get("ppo_kl", 0.0)), 5), ev=round(float(battle_res.get("val_expl_var", 0.0)), 4),
                           skip_nf=int(battle_res.get("skipped_nonfinite", 0)))

            ema_pool = [r for r in results if not (r.get("is_act4_branch") or r.get("is_act3_entry") or r.get("is_anneal") or r.get("is_frontier"))] or results
            r1 = sum(1 for r in ema_pool if r.get("floor", 0) >= 17 or r.get("win", False)) / max(1, len(ema_pool))
            r2 = sum(1 for r in ema_pool if r.get("floor", 0) >= 34 or r.get("win", False)) / max(1, len(ema_pool))
            r3 = sum(1 for r in ema_pool if r.get("floor", 0) >= 51 or r.get("win", False)) / max(1, len(ema_pool))
            r4 = sum(1 for r in ema_pool if r.get("floor", 0) >= 52) / max(1, len(ema_pool))
            ema_act1_rate = r1 if ema_act1_rate is None else 0.95 * ema_act1_rate + 0.05 * r1
            ema_act2_rate = r2 if ema_act2_rate is None else 0.95 * ema_act2_rate + 0.05 * r2
            ema_act3_rate = r3 if ema_act3_rate is None else 0.95 * ema_act3_rate + 0.05 * r3
            ema_act4_reach = r4 if ema_act4_reach is None else 0.95 * ema_act4_reach + 0.05 * r4

            if heart_phase == "build":
                current_scaffold_keys = 3
            else:
                target_sched = compute_scaffold_keys_target(done=done, start_done=start_done, initial_keys=int(args.scaffold_keys), decay_steps=args.scaffold_keys_decay_steps)
                if target_sched < current_scaffold_keys:
                    current_scaffold_keys, last_scaffold_step_down = target_sched, done
                elif args.scaffold_keys_gate is not None and current_scaffold_keys > 0 and (done - last_scaffold_step_down) >= args.scaffold_keys_min_games:
                    if ema_act4_reach >= args.scaffold_keys_gate:
                        current_scaffold_keys -= 1
                        last_scaffold_step_down = done

            alpha_act2, alpha_act3, alpha_heart = curriculum.compute_auto_alphas(ema_act1_rate, ema_act2_rate, ema_act3_rate, ema_act4_reach, 1.0, 1.0, 1.0)
            if heart_phase == "build":
                alpha_heart = max(alpha_heart, 0.25)
            pick_r, rest15, rest35 = extract_batch_health_metrics(results)
            curriculum.observe_batch_signals(card_pick_rate=pick_r, camp_rest15=rest15, camp_rest35=rest35)
            eff_eps, eff_ent, cf_mult = curriculum.effective_explore_and_entropy(done)
            plateau_detector.step_batch()
            p_mods = plateau_detector.modifiers(float(getattr(args, "frontier_prob", 0.0)), adaptive_ctrl=curriculum)
            eff_ent *= float(p_mods["entropy_mult"])
            reward_opts["explore_eps"] = float(eff_eps)
            reward_opts["dynamic_frontier_prob"] = float(p_mods["frontier_prob"])
            reward_opts["capture_frontier"] = float(p_mods["frontier_prob"]) > 0.0
            reward_opts["bottleneck_a1_clr"] = float(curriculum.eval_act1_clear)
            reward_opts["bottleneck_a2_clr"] = float(curriculum.eval_act2_clear)
            reward_opts["plateau_sims_mult_add"] = float(p_mods["boss_sims_mult_add"])

            t_macro_start = time.perf_counter()
            _dcf_coef = float(getattr(args, "deck_cf_coef", 0.0))
            macro_res = run_macro_ppo_update(
                macro_net, macro_critic, ema_macro, opt_macro, opt_critic, results,
                alpha_act2, alpha_act3, alpha_heart, args, macro_replay=macro_replay,
                campfire_cf_samples=campfire_cf_samples, entropy_coef=eff_ent, current_game=done, campfire_cf_mult=cf_mult,
                deck_cf_samples=(deck_cf_oracle.sample(24) if _dcf_coef > 0.0 else None),
                deck_cf_coef=_dcf_coef,
                hl_detach=bool(getattr(args, "hl_detach", False)),
            )
            _ed = macro_res.get("est_diag") or {}
            wd_b = watchdog.observe_batch(
                card_pick_rate=pick_r, camp_rest15=rest15, macro_clip_frac=_ed.get("clip_frac"),
                macro_kl=_ed.get("approx_kl"), critic_ev=_ed.get("critic_ev"), battle_kl=battle_res.get("ppo_kl"),
            )
            if wd_b["alerts"]:
                print(f"[WATCHDOG][DRIFT] done={done} {' '.join(wd_b['alerts'])} | lr_mult=({wd_b['macro_lr_mult']:.2f},{wd_b['battle_lr_mult']:.2f})", flush=True)
            for _sc in (sched_macro, sched_critic, sched_battle):
                if _sc is not None:
                    _sc.step()
            _lrb = float(p_mods.get("lr_boost_mult", 1.0))
            for _opt, _sc, _lrm in (
                (opt_macro, sched_macro, wd_b["macro_lr_mult"]),
                (opt_critic, sched_critic, wd_b["macro_lr_mult"]),
                (opt_battle, sched_battle, wd_b["battle_lr_mult"]),
            ):
                _eff_mult = float(_lrm) * _lrb
                for _g in _opt.param_groups:
                    _base_lr = float(_g["lr"] if _sc is not None else _g.setdefault("initial_lr", _g["lr"]))
                    _g["lr"] = _base_lr * _eff_mult

            if getattr(args, "playout_coevolve", False):
                pl_res = playout_coevolver.maybe_refresh(done, lr=float(getattr(args, "playout_lr", 2e-3)), anchor_kl=float(getattr(args, "playout_anchor_kl", 0.15)))
                if pl_res is not None:
                    _bv = f" boss_ce={pl_res['val_boss_ce_before']:.3f}->{pl_res['val_boss_ce_after']:.3f}" if pl_res.get("n_boss_val", 0) >= 16 else ""
                    _nv = " nnue=on" if pl_res.get("nnue_active") else ""
                    _lv = pl_res.get("leaf_val")
                    _lvs = f" leaf={_lv['val_loss_before']:.4f}->{_lv['val_loss_after']:.4f}({'+' if _lv['accepted'] else '-'})" if _lv else ""
                    print(f"[PLAYOUT] accepted={pl_res['accepted']} v={pl_res['version']} val_ce={pl_res['val_ce_before']:.4f}->{pl_res['val_ce_after']:.4f} acc={pl_res['val_acc_after']:.1%}{_bv}{_nv}{_lvs} n={pl_res['n_train']}", flush=True)
                    if pl_res["accepted"]:
                        _sync_shared_playout()
                        save_playout_sidecar_file(playout_coevolver, ckdir / "playout_weights.json")

            wait_pipeline_dequeued()
            with weight_lock:
                shared_macro.load_state_dict({k: v.cpu() for k, v in macro_net.state_dict().items()})
                if shared_battle is not None:
                    shared_battle.load_state_dict({k: v.cpu() for k, v in battle_net.state_dict().items()})
                shared_critic.load_state_dict({k: v.cpu() for k, v in macro_critic.state_dict().items()})
                shared_version.value += 1
            if policy_srv is not None:
                policy_srv.update_weights({k: v.cpu() for k, v in battle_net.state_dict().items()})
            t_published = time.perf_counter()

            std_results = [r for r in results if not r.get("is_champion", False) and not r.get("is_frontier", False)]
            std_avg_f = statistics.mean(r["floor"] for r in std_results) if std_results else 0.0
            m_l_val = macro_res["tot_macro_loss"].item() if macro_res["tot_macro_loss"] is not None else 0.0
            curr_temp = get_current_temperature(done)
            curr_b_lr = opt_battle.param_groups[0]["lr"]
            gph = max(0, done - start_done) / max(1e-6, (time.time() - t0) / 3600.0)
            roll_s = t_collected - batch_t0
            upd_s = t_published - t_collected
            tb_s = t_macro_start - t_battle_start
            tm_s = t_published - t_macro_start
            batch_dt = max(1e-6, t_published - batch_t0)
            batch_dec_s = float(batch_decisions) / batch_dt
            print(f"[STEP {done}/{args.games}] Standard Floor: {std_avg_f:.2f} | Combat loss: {battle_loss_val:.4f} "
                  f"(buf: {len(replay_buffer)}) | Macro loss: {m_l_val:.4f} | Act EMA: [{ema_act1_rate:.1%}, "
                  f"{ema_act2_rate:.1%}, {ema_act3_rate:.1%}] | Temp: {curr_temp:.2f} | bLR: {curr_b_lr:.1e} | "
                  f"dec={batch_decisions} cum_dec={cumulative_decisions} ({batch_dec_s:.0f} dec/s) | "
                  f"{gph:.0f} g/h | batch {batch_dt:.1f}s = rollout {roll_s:.1f}s + learner {upd_s:.1f}s",
                  flush=True)
            emit_event("step", done=int(done), total=int(args.games), floor=round(float(std_avg_f), 4),
                       act1=round(100.0 * float(ema_act1_rate), 4), act2=round(100.0 * float(ema_act2_rate), 4),
                       act3=round(100.0 * float(ema_act3_rate), 4), a4=round(100.0 * float(ema_act4_reach), 4),
                       gph=round(float(gph), 1), dec=int(batch_decisions), cum_dec=int(cumulative_decisions),
                       dec_s=round(float(batch_dec_s), 1), batch=round(float(batch_dt), 3),
                       rollout=round(float(roll_s), 3), learner=round(float(upd_s), 3),
                       battle_s=round(float(tb_s), 3), macro_s=round(float(tm_s), 3),
                       combat_loss=round(float(battle_loss_val), 6), macro_loss=round(float(m_l_val), 6),
                       buffer=int(len(replay_buffer)), temp=round(float(curr_temp), 5),
                       b_lr=float(curr_b_lr), scaffolding=int(current_scaffold_keys))

            _rr_step = batch_index if use_dec_batching else (done // max(1, len(results)))
            if args.reward_report_every > 0 and (_rr_step % args.reward_report_every == 0):
                _report_reward_mix(done, args.games, results, macro_res, args)

            _report_full_run_funnel(done, args.games, batch_index, results, cum, aux_hist, reward_opts, args)

            if args.macro_deck_potential_refit_every and reward_opts.get("deck_potential") is not None and (done - last_deck_phi_refit) >= args.macro_deck_potential_refit_every:
                last_deck_phi_refit = done
                try:
                    rows = load_champion_pool_rows([str(ckdir / "champion_decks.json")] + list(args.macro_deck_potential_pool or []))
                    if len(rows) >= 40:
                        spec = fit_deck_potential_from_rows(rows, l2=float(args.macro_deck_potential_l2))
                        spec.pop("_diag", {})
                        with open(ckdir / "deck_potential.json", "w", encoding="utf-8") as fh:
                            json.dump(spec, fh, indent=1)
                        reward_opts["deck_potential"] = spec
                except Exception as exc:
                    print(f"[DECK-PHI][WARN] refit failed: {exc}", flush=True)

            if args.ckpt_every and batch_index % args.ckpt_every == 0:
                save_latest(done)

            prev_done = done - len(results)
            if (done // 10000) > (prev_done // 10000) and done > 0:
                m_step = (done // 10000) * 10000
                milestones_dir = ckdir / "milestones"
                milestones_dir.mkdir(parents=True, exist_ok=True)
                _save_pair(milestones_dir / f"macro_game_{m_step}.pt", milestones_dir / f"battle_game_{m_step}.pt", done)

            snap_pool_every = int(getattr(args, "snapshot_pool_every", 0) or 0)
            if snap_pool_every > 0 and batch_index % snap_pool_every == 0:
                pool_dir = ckdir / "pool"
                pool_dir.mkdir(parents=True, exist_ok=True)
                _save_pair(pool_dir / f"macro_u{batch_index:05d}.pt", pool_dir / f"battle_u{batch_index:05d}.pt", done)

            _drain_async_eval(wait=False)
            if done >= next_eval:
                if async_eval_job_q is not None:
                    if last_eval_future_busy:
                        _drain_async_eval(wait=True)
                    ema_battle_cpu = {k: v.cpu() for k, v in ema_battle.shadow.state_dict().items()}
                    if policy_srv is not None:
                        policy_srv.update_weights(ema_battle_cpu, slot="eval")
                    t1_seeds = rolling_eval_stream.next_batch(len(fixed_eval_seeds)) if args.eval_rolling_seeds else list(fixed_eval_seeds)
                    dyn_seeds: list[int] = []
                    if args.eval_dynamic_search:
                        while len(dyn_seeds) < 30:
                            ds = eval_rng.randint(1, 10**9)
                            if ds not in fixed_set and ds not in dyn_seeds and ds not in sealed_set:
                                dyn_seeds.append(ds)
                    async_eval_job_q.put(build_async_eval_job(
                        done, ema_macro, macro_critic, ema_battle_cpu, t1_seeds, caliber_eval_seeds, dyn_seeds,
                        args, eval_caliber_sims, _eval_bsv, _eval_rv_path, _eval_h_turns, _eval_h_steps,
                        _eval_dets, _eval_search_prior, playout_coevolver, best_fixed, sealed_eval_seeds,
                        confirm_sealed_seeds, best_score, best_sealed_floor, best_sealed_win_rate,
                        best_sealed_per_seed, best_confirm_floor, best_confirm_per_seed,
                        promotion_disabled_reason, ckdir,
                    ))
                    last_eval_future_busy = True
                    while next_eval <= done:
                        next_eval += args.eval_every
                else:
                    ev_res = run_eval(best_floor, best_fixed, current_done=done)
                    _record_eval_and_promote(ev_res, done)
                    while next_eval <= done:
                        next_eval += args.eval_every
    except (KeyboardInterrupt, SystemExit):
        stop_event.set()
        replay_saver.wait()
        save_latest(done)
        if not skip_battle_replay:
            torch.save(replay_buffer.state_dict(), replay_buffer_path)
        print(f"[INTERRUPT] Saved emergency checkpoints at step {done} to {ckdir}", flush=True)
        raise
    finally:
        if not stop_event.is_set():
            _drain_async_eval(wait=True)
        replay_saver.wait()
        deck_cf_oracle.close()
        stop_event.set()
        if async_eval_job_q is not None:
            try:
                async_eval_job_q.put_nowait({"type": "STOP"})
            except Exception:
                pass
        if async_eval_proc is not None:
            async_eval_proc.join(timeout=2.0)
            if async_eval_proc.is_alive():
                async_eval_proc.terminate()
        for _ in range(args.workers):
            try:
                task_queue.put_nowait(("STOP",))
            except Exception:
                pass
        try:
            while not task_queue.empty():
                task_queue.get_nowait()
        except Exception:
            pass
        for p in workers:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()

    replay_saver.wait()
    save_latest(done)
    if not skip_battle_replay:
        torch.save(replay_buffer.state_dict(), replay_buffer_path)
    export_final_champion_bundle(
        ckdir, ema_macro, ema_battle, macro_critic, best_floor,
        allow_production_deploy=(not args.no_export),
        graft_macro_fn=graft_macro_state_dict,
        graft_battle_fn=graft_battle_state_dict,
        graft_battle_obs_fn=graft_battle_obs_weights,
    )

    print(f"\n[DONE] Co-evolution training finished! Best Eval Floor: {best_floor:.2f} | "
          f"best_score={best_score:.2f} (caliber sha={caliber_sha}) | "
          f"this run caliber={run_best_caliber:.2f}, track1_fixed={run_best_fixed:.2f}", flush=True)


if __name__ == "__main__":
    main()
