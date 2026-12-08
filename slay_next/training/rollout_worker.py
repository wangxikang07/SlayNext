"""Single-game rollout engine, battle search wrapper, and parallel daemon/fallback workers."""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import random
import sys
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sts_rust_engine as E

from models.entity_transformer import EntityTransformer
from models.macro_scorer import MacroCritic, MacroScorer
from slay_next.training.playout_coevolve import PLAYOUT_FEAT_DIM
from slay_next.training.battle_ppo import (
    _BOSS_OVERSAMPLE as _DEFAULT_BOSS_OVERSAMPLE,
    compute_battle_gae,
    flatten_battle_traj,
)
from slay_next.training.macro_features import (
    _DECK_PHI_GATE,
    _MONSTER_NAMES,
    BATTLE_ACTION_DIM,
    BATTLE_OBS_DIM,
    INPUT_DIM,
    MACRO_HP_MODES,
    OBS_DIM,
    OFF_MROOM,
    _warn_unknown_deck_cards,
    _best_purge_card_name,
    apply_heart_potential,
    best_purge_card_index,
    boss_relic_act,
    build_choices,
    deck_heart_prob,
    key_phi_values,
    macro_reward_terms,
    obs_vec,
)
from slay_next.training.macro_ppo import (
    get_act_differentiated_teacher_prob,
    get_effective_macro_temperature,
    parse_eval_task,
)
from slay_next.training.policy_server import RemoteBattleNet
from slay_next.training.search_value import (
    CTX_DIM,
    RunValueNet,
    leaf_decision,
    make_run_value_fn,
)

_DUMP_FINAL_OBS = False
_BOSS_OVERSAMPLE = _DEFAULT_BOSS_OVERSAMPLE
_WORKER_RUN_VALUE: dict[str, object] = {}


def _effective_dump_final_obs(override: bool | None) -> bool:
    if override is not None:
        return bool(override)
    if _DUMP_FINAL_OBS:
        return True
    for mod_name in ("slay_next.training.train_coevolution", "train_coevolution"):
        mod = sys.modules.get(mod_name)
        if mod is not None and getattr(mod, "_DUMP_FINAL_OBS", False):
            return True
    return False


def ucb_logit_bonus(phase: str, actions: list[int], counts: dict, beta: float) -> list[float]:
    """Count-based (UCB) bonus for under-tried macro actions."""
    if beta <= 0.0 or len(actions) <= 1:
        return [0.0] * len(actions)
    return [float(beta) / math.sqrt(1.0 + float(counts.get((phase, int(a)), 0)))
            for a in actions]


def elite_reweight(probs, descs: list, elite_prob: float, draw: float):
    """Divert a fraction of MAP samples onto elite nodes (training scaffold)."""
    if elite_prob <= 0.0 or draw >= elite_prob:
        return probs, 0
    idx = [i for i, d in enumerate(descs)
           if int(max(range(7), key=lambda k: d[OFF_MROOM + k])) == 1]
    if not idx:
        return probs, 0
    out = probs * (1.0 - elite_prob)
    out[idx] += elite_prob / float(len(idx))
    return out, len(idx)


def macro_explore_eps(mode: str, phase: str, exec_actions: list[int], floor: int,
                      eps: float, rare_floor: float = 0.0) -> float:
    """Exploration epsilon for one macro decision."""
    if mode == "none":
        return 0.0
    if mode == "symmetric":
        if phase in ("CAMPFIRE", "TREASURE") and len(exec_actions) > 1:
            return float(eps)
    elif phase == "CAMPFIRE" and len(exec_actions) > 1:
        if 2 in exec_actions:
            return 0.30 if floor >= 35 else 0.15
        return 0.06
    elif phase == "TREASURE" and len(exec_actions) > 1:
        return 0.60 if floor >= 25 else 0.40
    if rare_floor > 0.0 and phase in ("BOSS_RELIC", "CARD_REWARD", "SHOP", "EVENT") and len(exec_actions) > 1:
        return float(rare_floor)
    return 0.0


def load_run_value_model(path: str):
    """Load a fitted RunValueNet payload (`tools/fit_run_value.py --save`)."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    sd = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
    obs_dim = int(blob.get("obs_dim", 460)) if isinstance(blob, dict) else 460
    ctx_dim = int(blob.get("ctx_dim", CTX_DIM)) if isinstance(blob, dict) else CTX_DIM
    hidden = int(blob.get("hidden", 128)) if isinstance(blob, dict) else 128
    has_heart = "heart_head.weight" in sd
    net = RunValueNet(obs_dim=obs_dim, ctx_dim=ctx_dim, hidden=hidden, dual_head=has_heart)
    mapped_sd = {}
    for k, v in sd.items():
        if k.startswith("head."):
            mapped_sd[k.replace("head.", "floor_head.")] = v
            mapped_sd[k] = v
        else:
            mapped_sd[k] = v
    net.load_state_dict(mapped_sd, strict=False)
    net.eval()
    return net, blob


def _worker_run_value_fn(path: str):
    """Per-process cached value fn (workers are long-lived)."""
    if not path:
        raise RuntimeError("--battle-search-value run_value requires --run-value-path")
    fn = _WORKER_RUN_VALUE.get(path)
    if fn is None:
        net, _blob = load_run_value_model(path)
        fn = make_run_value_fn(net, device="cpu")
        _WORKER_RUN_VALUE[path] = fn
    return fn


def battle_search_decision(
    env,
    battle_net,
    n_sims: int,
    policy_prior,
    search_value: str = "rollout",
    run_value_fn=None,
    stats: dict | None = None,
    temp: float = 0.05,
    horizon_turns: int = 2,
    horizon_steps: int = 12,
    n_dets: int = 3,
    use_prior: bool | None = None,
):
    """Battle move from the search, honouring the selected leaf value."""
    eff_use_prior = (
        (os.environ.get("STSAI_SEARCH_PRIOR", "1") != "0")
        if use_prior is None
        else bool(use_prior)
    )
    if not eff_use_prior:
        policy_prior = None
    if search_value in ("run_value", "rollout_flat"):
        prefer_terminal = search_value == "rollout_flat"
        if not prefer_terminal and run_value_fn is None:
            raise RuntimeError("battle_search_decision: search_value='run_value' needs a value fn")
        out = leaf_decision(
            env, None if prefer_terminal else run_value_fn, n_sims,
            horizon_turns=horizon_turns, horizon_steps=horizon_steps,
            n_dets=n_dets, temp=temp, stats=stats, prefer_terminal=prefer_terminal,
        )
        if out is not None:
            return out
    return env.get_battle_mcts(int(n_sims), prior=policy_prior)


def _compute_eval_battle_sims(
    obs: np.ndarray,
    valid_actions: list[int],
    floor: int,
    is_boss: bool,
    is_elite: bool,
    search_scale: float,
    eval_sims_cap: int = 0,
) -> int:
    """Java AIBattleController-aligned simulation schedule during eval search."""
    incoming = 0
    for m_idx in range(4):
        base = 256 + m_idx * 50
        if obs[base + 1] > 0.5:
            m_dmg = obs[base + 44] * 50.0
            m_hits = max(1.0, obs[base + 45] * 5.0)
            incoming += int(round(m_dmg * m_hits))
    player_blk = int(round(obs[2] * 100.0))
    unblocked_threat = max(0, incoming - player_blk)

    if is_boss or is_elite:
        curr_sims = 80 if floor <= 16 else (150 if floor <= 33 else 200)
    elif unblocked_threat > 0:
        curr_sims = 60 if floor <= 16 else (120 if floor <= 33 else 140)
    else:
        curr_sims = 40 if floor <= 16 else (80 if floor <= 33 else 100)

    curr_energy = int(round(obs[1] * 5.0))
    if curr_energy == 0 and len(valid_actions) <= 2:
        curr_sims = min(curr_sims, 30)
    if search_scale != 1.0:
        curr_sims = max(10, int(round(curr_sims * search_scale)))
    if int(eval_sims_cap) > 0:
        curr_sims = min(curr_sims, int(eval_sims_cap))
    return max(1, curr_sims)


def _eval_bellman_lookahead(env, battle_net, mask: np.ndarray, logits_np: np.ndarray, top1: int, b_dev) -> int:
    """1-step Bellman lookahead matching Java AIBattleController pure/lookahead mode."""
    valid_acts = [a for a in range(BATTLE_ACTION_DIM) if mask[a] > 0.5]
    if len(valid_acts) <= 1:
        return top1
    valid_acts.sort(key=lambda a: logits_np[a], reverse=True)
    k = min(3, len(valid_acts))
    if logits_np[valid_acts[0]] - logits_np[valid_acts[1]] >= 6.0:
        return top1
    candidates = valid_acts[:k]
    previews = env.preview_battle_actions(candidates)
    if len(previews) != k:
        return top1
    with torch.inference_mode():
        succ_obs = torch.as_tensor(np.asarray([p[0] for p in previews], dtype=np.float32), device=b_dev)
        _, succ_values = battle_net(succ_obs)
        succ_vals_np = succ_values.squeeze(-1).cpu().numpy()

    wr, gamma = 0.25, 0.99
    best_q = -1e9
    best_cand = candidates[0]
    card_has_positive = any(candidates[i] < 75 and previews[i][1] > 0.0 for i in range(k))
    for i in range(k):
        _prev_obs, prev_r, prev_term, prev_win = previews[i]
        q = (max(25.0, float(prev_r)) if prev_win else -25.0) if prev_term else (wr * float(prev_r) + gamma * float(succ_vals_np[i]))
        if candidates[i] == 75 and card_has_positive:
            q -= 0.5
        if q > best_q:
            best_q = q
            best_cand = candidates[i]
    return best_cand


def _fill_deferred_battle_values(seg: list[dict], battle_net) -> None:
    """Batch-fill deferred pred_val entries from forced single-action steps in one forward."""
    idxs = [i for i, item in enumerate(seg) if item.get("pred_val") is None]
    if not idxs:
        return
    obs_arr = np.asarray([seg[i]["obs"] for i in idxs], dtype=np.float32)
    with torch.inference_mode():
        b_dev = next(battle_net.parameters()).device
        obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=b_dev)
        _, val_t = battle_net(obs_t)
        vals = val_t.reshape(-1).detach().cpu().numpy()
    for k, idx in enumerate(idxs):
        seg[idx]["pred_val"] = float(vals[k])


def _masked_policy_probs(battle_net, obs: np.ndarray, mask: np.ndarray, need_val: bool = True):
    """Run battle_net once on `obs` and return `(logits_np, masked_logits, probs, policy_prior, pred_val, b_dev)`."""
    with torch.inference_mode():
        b_dev = next(battle_net.parameters()).device
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=b_dev).unsqueeze(0)
        logits, val_t = battle_net(obs_t)
        pred_val = float(val_t.reshape(-1)[0].item()) if need_val else 0.0
        logits_np = logits.squeeze(0).cpu().numpy()
        masked_logits = np.where(mask > 0.5, logits_np, -1e4)
        max_l = np.max(masked_logits)
        exp_l = np.exp(np.clip(masked_logits - max_l, -30.0, 0.0)) * mask
        denom = float(np.sum(exp_l))
        if denom > 1e-6:
            probs = (exp_l / denom).astype(np.float32)
            policy_prior = probs.tolist()
        else:
            probs = (mask / max(1.0, float(mask.sum()))).astype(np.float32)
            policy_prior = None
    return logits_np, masked_logits, probs, policy_prior, pred_val, b_dev


def _masked_batch_policy_probs(battle_net, obs_list: list, masks_list: list, need_val: bool = True):
    """Run one batched `battle_net` forward over `[M, 492]` obs and decode per-slot masked probs."""
    if not obs_list:
        return []
    with torch.inference_mode():
        b_dev = next(battle_net.parameters()).device
        obs_t = torch.as_tensor(np.asarray(obs_list, dtype=np.float32), device=b_dev)
        logits_t, vals_t = battle_net(obs_t)
        logits_mat = logits_t.detach().cpu().numpy()
        vals_vec = vals_t.reshape(-1).detach().cpu().numpy() if need_val else None
    out = []
    for i, mask in enumerate(masks_list):
        logits_np = logits_mat[i]
        pred_val = float(vals_vec[i]) if vals_vec is not None else 0.0
        masked_logits = np.where(mask > 0.5, logits_np, -1e4)
        max_l = np.max(masked_logits)
        exp_l = np.exp(np.clip(masked_logits - max_l, -30.0, 0.0)) * mask
        denom = float(np.sum(exp_l))
        if denom > 1e-6:
            probs = (exp_l / denom).astype(np.float32)
            policy_prior = probs.tolist()
        else:
            probs = (mask / max(1.0, float(mask.sum()))).astype(np.float32)
            policy_prior = None
        out.append((logits_np, masked_logits, probs, policy_prior, pred_val, b_dev))
    return out


def _compute_train_battle_sims(
    floor: int,
    is_boss: bool,
    is_elite: bool,
    mcts_sims: int,
    boss_sims_mult: float = 1.0,
    bottleneck_a1_clr: float = 0.0,
    plateau_sims_mult_add: float = 0.0,
) -> int:
    scale = mcts_sims / 50.0
    a1_mastered = float(bottleneck_a1_clr) >= 0.92
    eff_boss_mult = max(1.0, float(boss_sims_mult) + max(0.0, float(plateau_sims_mult_add)))
    if is_boss:
        if floor <= 16:
            curr_sims = int(round((40 if a1_mastered else 55) * scale))
        elif floor <= 33:
            curr_sims = max(180, int(round(140 * scale * eff_boss_mult)))
        else:
            curr_sims = max(220, int(round(200 * scale * eff_boss_mult)))
    elif is_elite:
        if floor <= 16:
            curr_sims = int(round((35 if a1_mastered else 50) * scale))
        elif floor <= 33:
            curr_sims = int(round(120 * scale * (0.5 * (eff_boss_mult - 1.0) + 1.0)))
        else:
            curr_sims = max(160, int(round(160 * scale * (0.5 * (eff_boss_mult - 1.0) + 1.0))))
    else:
        if floor <= 16:
            curr_sims = max(16, int(round(0.45 * mcts_sims))) if a1_mastered else int(round(30 * scale))
        elif floor <= 33:
            curr_sims = int(round(55 * scale))
        else:
            curr_sims = int(round(85 * scale))
    return max(10, curr_sims)


def _teacher_kl_div(tgt_pi: np.ndarray, stu_probs: np.ndarray) -> float:
    nz = tgt_pi > 1e-8
    if not bool(np.any(nz)):
        return 0.0
    kl_v = float(np.sum(tgt_pi[nz] * (np.log(np.maximum(1e-8, tgt_pi[nz])) - np.log(np.maximum(1e-8, stu_probs[nz])))))
    return max(0.0, kl_v) if math.isfinite(kl_v) else 0.0


def _init_coevolve_env(
    seed: int,
    initial_deck: list[str] | None,
    train: bool,
    initial_keys: tuple[bool, bool, bool] | None,
    grant_keys: bool,
    loadout: dict | None,
    jump_act4: bool,
    jump_act3: bool,
):
    env = E.RustFullRunEnv(seed=seed, shaping_coef=0.02)
    is_frontier = bool(loadout and loadout.get("entry_kind"))
    if initial_deck:
        env.set_master_deck(initial_deck)
    if train and initial_keys:
        env.set_keys(*initial_keys)
    if grant_keys:
        env.set_keys(True, True, True)
    if is_frontier:
        if loadout.get("deck"):
            env.set_master_deck(list(loadout["deck"]))
        env.set_player_loadout(
            list(loadout.get("relics", []) or []),
            int(loadout["max_hp"]) if loadout.get("max_hp") else None,
            int(loadout["hp"]) if loadout.get("hp") else None,
            int(loadout["gold"]) if loadout.get("gold") is not None else None,
        )
        if loadout.get("keys") and hasattr(env, "set_keys"):
            ks = tuple(bool(k) for k in loadout["keys"])[:3]
            if len(ks) == 3:
                env.set_keys(*ks)
        if loadout.get("potions") and hasattr(env, "set_potions"):
            env.set_potions([str(p or "") for p in loadout["potions"][:5]])
        ek = str(loadout.get("entry_kind", ""))
        f_act = int(loadout.get("act", 2))
        if ek.endswith("_boss_prep") and hasattr(env, "jump_to_boss"):
            bname = str(loadout.get("boss_name", "") or "").strip() or None
            env.jump_to_boss(f_act, bname)
        else:
            env.jump_to_act(f_act)
    elif jump_act4:
        env.jump_to_act4()
    elif jump_act3:
        env.jump_to_act(3)
    elif loadout:
        if loadout.get("deck"):
            env.set_master_deck(list(loadout["deck"]))
        env.set_player_loadout(
            list(loadout.get("relics", []) or []),
            int(loadout["max_hp"]) if loadout.get("max_hp") else None,
            int(loadout["hp"]) if loadout.get("hp") else None,
            int(loadout["gold"]) if loadout.get("gold") is not None else None,
        )
    return env, is_frontier


def _finalize_coevolve_result(
    *,
    env,
    seed: int,
    train: bool,
    initial_deck,
    jump_act4: bool,
    jump_act3: bool,
    is_frontier: bool,
    start_loadout,
    raw_macro_records: list,
    reward_opts: dict | None,
    macro_critic=None,
    battle_traj: list,
    combat_summary: list,
    playout_samples: list,
    leaf_samples: list,
    frontier_snapshots: list,
    deck_cf_snapshots: list,
    campfire_ids: list,
    campfire_ctx: list,
    shop_buys: list,
    elite_diverts: int,
    potion_legal_steps: int,
    potion_uses: int,
    card_offers: int,
    card_picks: int,
    treasure_steps: int,
    chest_offers: int,
    key_offers: int,
    key_takes: int,
    boss_relics: int,
    boss_relic_picks: list,
    boss_relic_offers: list,
    boss_relic_picks_act: list,
    dec_counts: dict,
    auto_solved: dict,
    potion_legal_by_act: dict,
    potion_uses_by_act: dict,
) -> dict:
    floor = env.get_current_floor()
    is_heart = bool(env.is_heart_win() if hasattr(env, "is_heart_win") else (env.phase_str() == "VICTORY" and floor >= 55))
    is_act3_clear = bool(env.phase_str() == "VICTORY" and floor <= 51)
    win = is_heart
    act = 1 if floor <= 16 else (2 if floor <= 33 else (3 if floor <= 51 else 4))
    macro_traj = []
    reward_terms = None
    reward_terms_alt = None
    _heart_p_at_act4 = None
    _phis = None
    if train and raw_macro_records:
        final_floor = floor
        final_hp = env.get_current_hp()
        max_hp = max(1, env.get_player_max_hp())
        T = len(raw_macro_records)
        term_o = obs_vec(env)
        _ropt = reward_opts or {}
        reward_terms = macro_reward_terms(
            raw_macro_records, final_floor, final_hp, max_hp, is_heart,
            hp_mode=str(_ropt.get("hp_mode", "level")),
            hp_coef=float(_ropt.get("hp_coef", 0.08)),
            reward_mode=str(_ropt.get("reward_mode", "telescope")),
            act_clear_bonus=float(_ropt.get("act_clear_bonus", 0.0)),
        )
        step_rewards = [
            f + h + w
            for f, h, w in zip(reward_terms["floor"], reward_terms["hp"], reward_terms["win"])
        ]
        _phi_coef = float(_ropt.get("heart_potential", 0.0))
        _deck_phi = _ropt.get("deck_potential")
        _deck_phi_applied = False
        if T > 0 and _deck_phi is not None:
            try:
                _obs_batch = torch.tensor(
                    [rec[0] for rec in raw_macro_records], dtype=torch.float32)
                with torch.no_grad():
                    _p_list = [float(v) for v in
                               deck_heart_prob(_obs_batch, _deck_phi).tolist()]
                if "deck_phi_gate_on" in _ropt:
                    _DECK_PHI_GATE["on"] = bool(_ropt["deck_phi_gate_on"])
                _deck_phi_applied = bool(_phi_coef > 0.0 and _DECK_PHI_GATE["on"])
                if _deck_phi_applied:
                    _phis = [_phi_coef * v for v in _p_list]
                for _i, _rec in enumerate(raw_macro_records):
                    if int(_rec[3]) >= 52:
                        _heart_p_at_act4 = _p_list[_i]
                        break
            except Exception as _e:
                print(f"[PBRS][WARN] deck potential disabled for this rollout: {_e}", flush=True)
        elif T > 0 and macro_critic is not None:
            try:
                _obs_batch = torch.tensor(
                    [rec[0] for rec in raw_macro_records], dtype=torch.float32,
                    device=next(macro_critic.parameters()).device,
                )
                with torch.no_grad():
                    _aux = macro_critic.predict_boss_survival(_obs_batch)
                _p_heart = _aux[:, 3] if (_aux.dim() == 2 and _aux.shape[1] > 3) else _aux
                _p_list = [float(v) for v in _p_heart.detach().cpu().tolist()]
                if _phi_coef > 0.0:
                    _phis = [_phi_coef * v for v in _p_list]
                for _i, _rec in enumerate(raw_macro_records):
                    if int(_rec[3]) >= 52:
                        _heart_p_at_act4 = _p_list[_i]
                        break
            except Exception as _e:
                print(f"[PBRS][WARN] heart potential disabled for this rollout: {_e}", flush=True)

        _key_pot = float(_ropt.get("key_potential", 0.0))
        _phi_parts: list[str] = []
        if _key_pot > 0.0 and T > 0:
            try:
                _kphi = key_phi_values([rec[0] for rec in raw_macro_records], _key_pot)
                _phis = _kphi if _phis is None else [a + b for a, b in zip(_phis, _kphi)]
                if _phis is not None and T > 0 and len(_phis) == T:
                    _phi_parts.append("key")
            except Exception as _e:
                print(f"[PBRS][WARN] key potential disabled for this rollout: {_e}", flush=True)

        if _phis is not None and T > 0 and len(_phis) == T:
            _heart_term = 3.0 if is_heart else 0.0
            _extra_win = [float(w) for w in reward_terms["win"][:-1]] + [float(reward_terms["win"][-1]) - _heart_term]
            step_rewards = apply_heart_potential(
                reward_terms["floor"], reward_terms["hp"], _phis, _heart_term,
                extra_win_terms=_extra_win,
            )
            reward_terms["heart_phi"] = _phis
            reward_terms["phi_coef"] = float(_phi_coef)
            _src = []
            if _deck_phi is not None and _phi_coef > 0.0 and _deck_phi_applied:
                _src.append("deck")
            elif macro_critic is not None and _phi_coef > 0.0:
                _src.append("aux")
            _src.extend(_phi_parts)
            reward_terms["phi_source"] = "+".join(_src) if _src else "key"

        reward_terms_alt = None
        if _ropt.get("report_alt"):
            reward_terms_alt = {}
            for _mode in MACRO_HP_MODES:
                if _mode == str(_ropt.get("hp_mode", "level")):
                    continue
                reward_terms_alt[_mode] = macro_reward_terms(
                    raw_macro_records, final_floor, final_hp, max_hp, is_heart,
                    hp_mode=_mode, hp_coef=float(_ropt.get("hp_coef", 0.08)),
                )
        for idx in range(T):
            p_o, p_descs, p_a, p_floor, p_hp, p_max_hp, p_is_camp = raw_macro_records[idx][:7]
            p_logp = float(raw_macro_records[idx][7]) if len(raw_macro_records[idx]) > 7 else None
            if idx + 1 < T:
                next_o = raw_macro_records[idx + 1][0]
                done = 0.0
            else:
                next_o = term_o
                done = 1.0
            p_desc_arr = np.asarray(p_descs, dtype=np.float32)
            macro_traj.append((
                p_o, p_desc_arr, p_a, step_rewards[idx], next_o, done, p_is_camp, p_floor,
                p_logp,
            ))

    return {
        "seed": seed, "floor": floor, "act": act,
        "win": win, "is_heart_win": is_heart, "is_act3_clear": is_act3_clear,
        "hp": env.get_current_hp(),
        "loadout": (
            dict(zip(("relics", "max_hp", "hp", "gold"), env.get_player_loadout()))
            if hasattr(env, "get_player_loadout") else None
        ),
        "start_loadout": start_loadout,
        "phase": env.phase_str(),
        "deck": len(env.get_master_deck()),
        "upgraded": sum(1 for _c in env.get_master_deck() if "+" in _c),
        "deck_cards": env.get_master_deck(),
        "is_champion": bool(train and (initial_deck or jump_act4)),
        "is_act4_branch": bool(train and jump_act4),
        "is_act3_entry": bool(train and jump_act3),
        "is_frontier": bool(is_frontier),
        "is_anneal": bool(train and initial_deck and not jump_act4 and not is_frontier),
        "playout_samples": playout_samples if train else [],
        "leaf_samples": leaf_samples if train else [],
        "frontier_snapshots": frontier_snapshots if train else [],
        "deck_cf_snapshots": deck_cf_snapshots if train else [],
        "campfire_ids": list(campfire_ids),
        "campfire_ctx": list(campfire_ctx),
        "shop_buys": list(shop_buys),
        "elite_diverts": int(elite_diverts),
        "potion_legal_steps": int(potion_legal_steps),
        "potion_uses": int(potion_uses),
        "card_offers": int(card_offers),
        "card_picks": int(card_picks),
        "treasure_steps": int(treasure_steps),
        "chest_offers": int(chest_offers),
        "key_offers": int(key_offers),
        "key_takes": int(key_takes),
        "boss_relics": int(boss_relics),
        "boss_relic_picks": list(boss_relic_picks),
        "boss_relic_offers": list(boss_relic_offers),
        "boss_relic_picks_act": list(boss_relic_picks_act),
        "dec_counts": dict(dec_counts),
        "auto_solved": dict(auto_solved),
        "crashed": False,
        "potion_legal_by_act": dict(potion_legal_by_act),
        "potion_uses_by_act": dict(potion_uses_by_act),
        "heart_p_act4": _heart_p_at_act4,
        "keys": env.has_keys() if hasattr(env, "has_keys") else (False, False, False),
        "macro_traj": macro_traj,
        "battle_traj": battle_traj,
        "reward_terms": reward_terms if train else None,
        "reward_terms_alt": reward_terms_alt,
        "combat_summary": combat_summary,
    }


def _sample_battle_explore_action(
    logits_np: np.ndarray,
    probs: np.ndarray,
    mask: np.ndarray,
    temp: float = 1.0,
    top_p: float = 1.0,
) -> tuple[int, float]:
    """Sample non-teacher combat exploration with optional temperature + top-p nucleus filtering."""
    t = float(temp)
    tp = float(top_p)
    if t >= 0.999 and tp >= 0.999:
        p_sum = float(probs.sum())
        p_norm = (probs / p_sum) if p_sum > 1e-8 else (mask / max(1.0, float(mask.sum())))
        act = int(np.random.choice(len(p_norm), p=p_norm))
        return act, float(np.log(max(1e-8, float(p_norm[act]))))

    t = max(0.05, t)
    masked = np.where(mask > 0.5, logits_np / t, -1e9).astype(np.float64)
    masked -= float(np.max(masked))
    exp_p = np.where(mask > 0.5, np.exp(np.clip(masked, -40.0, 0.0)), 0.0)
    s_exp = float(exp_p.sum())
    p_norm = (exp_p / s_exp) if s_exp > 1e-12 else (mask / max(1.0, float(mask.sum())))

    if 0.0 < tp < 0.999:
        order = np.argsort(-p_norm)
        cum = np.cumsum(p_norm[order])
        keep = cum <= tp
        keep[0] = True  # Always retain highest-probability legal action
        if len(order) > 1:
            first_exceed = int(np.argmax(~keep)) if np.any(~keep) else len(order)
            if first_exceed < len(order):
                keep[first_exceed] = True
        filtered = np.zeros_like(p_norm)
        filtered[order[keep]] = p_norm[order[keep]]
        f_sum = float(filtered.sum())
        if f_sum > 1e-12:
            p_norm = filtered / f_sum

    p_sum = float(p_norm.sum())
    if p_sum <= 1e-8 or not np.all(np.isfinite(p_norm)):
        p_norm = mask.astype(np.float64) / max(1.0, float(mask.sum()))
    else:
        p_norm = p_norm / p_sum
    act = int(np.random.choice(len(p_norm), p=p_norm))
    return act, float(np.log(max(1e-8, float(p_norm[act]))))


def _run_battle_phase(
    env,
    battle_net: EntityTransformer,
    train: bool,
    eval_mode: str,
    mcts_sims: int,
    teacher_prob: float,
    teacher_prob_act3: float,
    verbose: bool,
    search_scale: float,
    battle_search_value: str,
    run_value_fn,
    search_value_stats: dict | None,
    search_temp: float,
    battle_search_horizon_turns: int,
    battle_search_horizon_steps: int,
    battle_search_dets: int,
    dump_final: bool,
    battle_traj: list,
    combat_summary: list,
    potion_legal_by_act: dict[int, int],
    potion_uses_by_act: dict[int, int],
    battle_explore_temp: float = 1.0,
    battle_explore_top_p: float = 1.0,
    boss_sims_mult: float = 1.0,
    collect_playout: bool = False,
    playout_samples_out: list | None = None,
    bottleneck_a1_clr: float = 0.0,
    bottleneck_a2_clr: float = 0.0,
    plateau_sims_mult_add: float = 0.0,
    dagger_uncertain_prob: float = 0.0,
    seed: int = 0,
    train_use_prior: bool | None = None,
    eval_use_prior: bool | None = None,
    eval_sims_cap: int = 0,
    leaf_samples_out: list | None = None,
) -> tuple[int, int, bool]:
    """Execute one complete combat room in Rust and append battle trajectories + telemetry."""
    hp_start = env.get_current_hp()
    battle_steps = 0
    traj_battle_start = len(battle_traj)
    floor = env.get_current_floor()
    is_boss = env.is_boss()
    is_hard = env.is_elite_or_boss() or floor >= 17
    is_elite = is_hard and not is_boss and env.is_elite_or_boss()
    should_search = True if train else (eval_mode == "search")
    _po_act = 1 if floor <= 16 else (2 if floor <= 33 else 3)
    _po_norm_cap = 15 if _po_act == 1 else (25 if _po_act == 2 else 40)
    _leaf_pending_snaps: list[tuple] = []

    def _teacher_kl_div(tgt_pi: np.ndarray, stu_probs: np.ndarray) -> float:
        nz = tgt_pi > 1e-8
        if not bool(np.any(nz)):
            return 0.0
        kl_v = float(np.sum(tgt_pi[nz] * (np.log(np.maximum(1e-8, tgt_pi[nz])) - np.log(np.maximum(1e-8, stu_probs[nz])))))
        return max(0.0, kl_v) if math.isfinite(kl_v) else 0.0

    def _playout_can_collect() -> bool:
        if (not collect_playout) or (playout_samples_out is None):
            return False
        if not (is_boss or is_elite or floor >= 17):
            return False
        if is_boss:
            return sum(1 for x in playout_samples_out if int(x.get("act", 1)) == _po_act and bool(x.get("is_boss", False))) < 20
        return sum(1 for x in playout_samples_out if int(x.get("act", 1)) == _po_act and not bool(x.get("is_boss", False))) < _po_norm_cap

    first_obs = env.get_battle_obs()
    m_list = []
    for m_i in range(4):
        base = 256 + m_i * 50
        if first_obs[base + 1] > 0.5:
            mid = int(round(first_obs[base] * 64.0))
            m_list.append(_MONSTER_NAMES.get(mid, f"M_{mid}"))
    m_names_str = " + ".join(m_list) if m_list else "Unknown"

    if verbose:
        b_boss = env.get_act_boss_name() if is_boss else ""
        ctype = f"BOSS ({b_boss})" if is_boss else ("ELITE" if is_elite else "NORMAL")
        print(f"  [Floor {floor:2d} START COMBAT: {ctype:20s}] Monsters: {m_names_str} | HP: {hp_start}")

    potion_fight = 0
    potion_legal_inc = 0
    potion_uses_inc = 0

    if train and int(mcts_sims) <= 0:
        curr_sims = 0
        should_search = False
        is_teacher_fight = False
        dagger_uncertain_prob = 0.0
    else:
        scale = mcts_sims / 50.0
        a1_mastered = float(bottleneck_a1_clr) >= 0.92
        eff_boss_mult = max(1.0, float(boss_sims_mult) + max(0.0, float(plateau_sims_mult_add)))
        if is_boss:
            if floor <= 16:
                curr_sims = int(round((40 if a1_mastered else 55) * scale))
            elif floor <= 33:
                curr_sims = max(180, int(round(140 * scale * eff_boss_mult)))
            else:
                curr_sims = max(220, int(round(200 * scale * eff_boss_mult)))
        elif is_elite:
            if floor <= 16:
                curr_sims = int(round((35 if a1_mastered else 50) * scale))
            elif floor <= 33:
                curr_sims = int(round(120 * scale * (0.5 * (eff_boss_mult - 1.0) + 1.0)))
            else:
                curr_sims = max(160, int(round(160 * scale * (0.5 * (eff_boss_mult - 1.0) + 1.0))))
        else:
            if floor <= 16:
                curr_sims = max(16, int(round(0.45 * mcts_sims))) if a1_mastered else int(round(30 * scale))
            elif floor <= 33:
                curr_sims = int(round(55 * scale))
            else:
                curr_sims = int(round(85 * scale))
        curr_sims = max(10, curr_sims)

        effective_teacher_prob = (
            get_act_differentiated_teacher_prob(teacher_prob, floor, act3_teacher_prob=teacher_prob_act3)
            if train else 0.0
        )
        is_teacher_fight = bool(train and (random.random() < effective_teacher_prob))

    while env.phase_str() == "BATTLE" and battle_steps < 150:
        battle_steps += 1
        valid_actions = env.valid_actions()
        if not valid_actions:
            break

        obs = env.get_battle_obs()
        mask = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
        mask[valid_actions] = 1.0

        if not train and should_search:
            curr_sims = _compute_eval_battle_sims(
                obs, valid_actions, floor, is_boss, is_elite, search_scale, eval_sims_cap=eval_sims_cap,
            )

        if len(valid_actions) == 1:
            only_aid = valid_actions[0]
            if train:
                one_hot = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
                one_hot[only_aid] = 1.0
                battle_traj.append({
                    "obs": obs, "mask": mask, "action": only_aid, "teacher_aid": only_aid,
                    "teacher_dist": one_hot, "is_teacher": is_teacher_fight,
                    "old_log_prob": 0.0, "pred_val": None, "kl_div": 0.0,
                    "sims_used": float(curr_sims), "curr_hp": env.get_current_hp(),
                    "battle_step": battle_steps, "hp_start": hp_start,
                    "is_hard": is_hard, "floor": floor, "win": False,
                })
            action_to_play = only_aid
        elif train:
            if (
                collect_playout
                and leaf_samples_out is not None
                and len(_leaf_pending_snaps) < 3
                and (battle_steps == 1 or battle_steps % 4 == 1)
                and hasattr(env, "get_battle_leaf_snapshot")
            ):
                _snap = env.get_battle_leaf_snapshot()
                if _snap and _snap[0]:
                    _leaf_pending_snaps.append(_snap)
            logits_np, masked_logits, probs, policy_prior, pred_val, _ = _masked_policy_probs(
                battle_net, obs, mask, need_val=True,
            )
            pure_act = int(np.argmax(masked_logits))

            if is_teacher_fight:
                _p_cands = None
                _p_cands_ex = None
                if _playout_can_collect():
                    try:
                        if hasattr(env, "get_battle_playout_candidates_ex"):
                            _p_cands_ex = env.get_battle_playout_candidates_ex()
                        elif hasattr(env, "get_battle_playout_candidates"):
                            _p_cands = env.get_battle_playout_candidates()
                    except Exception:
                        _p_cands = None
                        _p_cands_ex = None
                teacher_aid, teacher_dist = battle_search_decision(
                    env, battle_net, curr_sims, policy_prior,
                    search_value=battle_search_value, run_value_fn=run_value_fn,
                    stats=search_value_stats, temp=search_temp,
                    horizon_turns=battle_search_horizon_turns,
                    horizon_steps=battle_search_horizon_steps, n_dets=battle_search_dets,
                    use_prior=train_use_prior,
                )
                if 0 <= teacher_aid < BATTLE_ACTION_DIM and mask[teacher_aid] > 0.5:
                    clean_dist = np.array(teacher_dist, dtype=np.float32) * mask
                    dist_sum = float(clean_dist.sum())
                    clean_dist = (clean_dist / dist_sum) if dist_sum > 1e-6 else (mask / max(1.0, float(mask.sum())))
                    if _p_cands_ex is not None or _p_cands is not None:
                        if _p_cands_ex is not None:
                            _caids, _cflat, _ccards, _cmon, _crelics = _p_cands_ex
                        else:
                            _caids, _cflat = _p_cands
                            _ccards, _cmon, _crelics = None, 0, 0
                        if len(_caids) >= 2 and len(_cflat) == len(_caids) * PLAYOUT_FEAT_DIM:
                            _tp = np.asarray(
                                [float(clean_dist[a]) if 0 <= int(a) < BATTLE_ACTION_DIM else 0.0 for a in _caids],
                                dtype=np.float32,
                            )
                            _tsum = float(_tp.sum())
                            if _tsum > 1e-6:
                                _psamp = {
                                    "feats": np.asarray(_cflat, dtype=np.float32).reshape(len(_caids), PLAYOUT_FEAT_DIM),
                                    "target_probs": _tp / _tsum,
                                    "is_late": bool(floor >= 17),
                                    "is_boss": bool(is_boss),
                                    "is_elite": bool(is_elite),
                                    "act": int(_po_act),
                                    "game_seed": int(seed),
                                }
                                if _ccards is not None and len(_ccards) == len(_caids):
                                    _psamp["card_ids"] = list(_ccards)
                                    _psamp["mon_id"] = int(_cmon)
                                    _psamp["relic_mask"] = int(_crelics)
                                playout_samples_out.append(_psamp)
                    battle_traj.append({
                        "obs": obs, "mask": mask, "action": teacher_aid,
                        "teacher_aid": teacher_aid, "teacher_dist": clean_dist,
                        "is_teacher": True,
                        "old_log_prob": float(np.log(max(1e-8, float(probs[teacher_aid])))),
                        "pred_val": pred_val,
                        "kl_div": _teacher_kl_div(clean_dist, probs),
                        "sims_used": float(curr_sims),
                        "curr_hp": env.get_current_hp(),
                        "battle_step": battle_steps, "hp_start": hp_start,
                        "is_hard": is_hard, "floor": floor, "win": False,
                    })
                    action_to_play = teacher_aid
                else:
                    action_to_play = pure_act
            else:
                dagger_triggered = False
                if (
                    float(dagger_uncertain_prob) > 0.0
                    and floor >= 17
                    and float(np.max(probs * mask)) < 0.55
                    and random.random() < float(dagger_uncertain_prob)
                ):
                    _d_sims = max(32, curr_sims // 2)
                    d_aid, d_dist = battle_search_decision(
                        env, battle_net, _d_sims, policy_prior,
                        search_value=battle_search_value, run_value_fn=run_value_fn,
                        stats=search_value_stats, temp=search_temp,
                        horizon_turns=battle_search_horizon_turns,
                        horizon_steps=battle_search_horizon_steps, n_dets=battle_search_dets,
                        use_prior=train_use_prior,
                    )
                    if 0 <= d_aid < BATTLE_ACTION_DIM and mask[d_aid] > 0.5:
                        d_clean = np.array(d_dist, dtype=np.float32) * mask
                        d_sum = float(d_clean.sum())
                        d_clean = (d_clean / d_sum) if d_sum > 1e-6 else (mask / max(1.0, float(mask.sum())))
                        battle_traj.append({
                            "obs": obs, "mask": mask, "action": d_aid,
                            "teacher_aid": d_aid, "teacher_dist": d_clean,
                            "is_teacher": True, "is_dagger": True,
                            "old_log_prob": float(np.log(max(1e-8, float(probs[d_aid])))),
                            "pred_val": pred_val,
                            "kl_div": _teacher_kl_div(d_clean, probs),
                            "sims_used": float(_d_sims),
                            "curr_hp": env.get_current_hp(),
                            "battle_step": battle_steps, "hp_start": hp_start,
                            "is_hard": True, "floor": floor, "win": False,
                        })
                        action_to_play = d_aid
                        dagger_triggered = True
                if not dagger_triggered:
                    sampled_act, beh_logp_b = _sample_battle_explore_action(
                        logits_np, probs, mask, temp=battle_explore_temp, top_p=battle_explore_top_p,
                    )
                    one_hot = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
                    one_hot[sampled_act] = 1.0
                    battle_traj.append({
                        "obs": obs, "mask": mask, "action": sampled_act,
                        "teacher_aid": sampled_act, "teacher_dist": one_hot,
                        "is_teacher": False,
                        "old_log_prob": float(np.log(max(1e-8, float(probs[sampled_act])))),
                        "beh_log_prob": float(beh_logp_b),
                        "pred_val": pred_val, "curr_hp": env.get_current_hp(),
                        "battle_step": battle_steps, "hp_start": hp_start,
                        "is_hard": is_hard, "floor": floor, "win": False,
                    })
                    action_to_play = sampled_act
        else:
            action_to_play = None
            logits_np = masked_logits = policy_prior = b_dev = None
            eff_eval_prior = (
                (os.environ.get("STSAI_SEARCH_PRIOR", "1") != "0")
                if eval_use_prior is None
                else bool(eval_use_prior)
            )
            if (not should_search) or eff_eval_prior:
                logits_np, masked_logits, _probs, policy_prior, _pv, b_dev = _masked_policy_probs(
                    battle_net, obs, mask, need_val=False,
                )
            if should_search:
                mcts_aid, _ = battle_search_decision(
                    env, battle_net, curr_sims, policy_prior,
                    search_value=battle_search_value, run_value_fn=run_value_fn,
                    stats=search_value_stats, temp=search_temp,
                    horizon_turns=battle_search_horizon_turns,
                    horizon_steps=battle_search_horizon_steps, n_dets=battle_search_dets,
                    use_prior=eff_eval_prior,
                )
                if 0 <= mcts_aid < BATTLE_ACTION_DIM and mask[mcts_aid] > 0.5:
                    action_to_play = mcts_aid
            if action_to_play is None:
                if logits_np is None:
                    logits_np, masked_logits, _probs, _pp, _pv, b_dev = _masked_policy_probs(
                        battle_net, obs, mask, need_val=False,
                    )
                top1 = int(np.argmax(masked_logits))
                action_to_play = top1
                if "lookahead" in eval_mode:
                    action_to_play = _eval_bellman_lookahead(env, battle_net, mask, logits_np, top1, b_dev)

        hp_before = env.get_current_hp()
        pot_legal = bool(np.any(mask[50:75] > 0.5)) if len(mask) >= 75 else False
        pact = 1 if floor <= 16 else (2 if floor <= 33 else (3 if floor <= 50 else 4))
        if pot_legal:
            potion_legal_inc += 1
            potion_legal_by_act[pact] = potion_legal_by_act.get(pact, 0) + 1
        if isinstance(action_to_play, (int, np.integer)) and 50 <= int(action_to_play) < 75:
            potion_uses_inc += 1
            potion_uses_by_act[pact] = potion_uses_by_act.get(pact, 0) + 1
            potion_fight += 1

        next_obs, reward, is_over, is_win = env.step_battle(action_to_play)
        hp_after = env.get_current_hp()
        if train and battle_traj and len(battle_traj) > traj_battle_start:
            battle_traj[-1]["target_hp_delta"] = float(hp_after - hp_before) / 100.0
            battle_traj[-1]["target_dmg"] = float(max(0, hp_before - hp_after)) / 50.0
            battle_traj[-1]["step_reward"] = float(reward)
        if is_over:
            final_hp = env.get_current_hp()
            if dump_final and battle_traj and len(battle_traj) > traj_battle_start:
                battle_traj[-1]["final_obs"] = np.asarray(next_obs, dtype=np.float32)
                battle_traj[-1]["final_win"] = bool(is_win)
            if train and len(battle_traj) > traj_battle_start:
                _fill_deferred_battle_values(battle_traj[traj_battle_start:], battle_net)
            compute_battle_gae(battle_traj[traj_battle_start:], gamma=0.99, lam=0.95)
            for item in battle_traj[traj_battle_start:]:
                item["hp_lost"] = max(0, item.get("curr_hp", hp_start) - final_hp)
                item["win"] = bool(is_win)
            if train and _leaf_pending_snaps and leaf_samples_out is not None and hasattr(env, "compute_last_battle_leaf_target"):
                for _sdense, _smid, _srm, _shp, _smhp, _smonhp, _spots, _sturn, _srd, _sgold, _sboss in _leaf_pending_snaps:
                    _tv = float(env.compute_last_battle_leaf_target(
                        int(_shp), int(_smhp), int(_smonhp), int(_spots), int(_sturn), int(_srd), int(_sgold), bool(_sboss),
                    ))
                    leaf_samples_out.append({
                        "dense": np.asarray(_sdense, dtype=np.float32),
                        "mon_id": int(_smid),
                        "relic_mask": int(_srm),
                        "terminal_value": _tv,
                        "act": int(_po_act),
                        "is_boss": bool(is_boss),
                        "is_elite": bool(is_elite),
                        "game_seed": int(seed),
                    })
                _leaf_pending_snaps.clear()
            dmg_taken = (
                env.get_last_combat_damage_taken()
                if hasattr(env, "get_last_combat_damage_taken")
                else max(0, hp_start - final_hp)
            )
            combat_summary.append({
                "floor": floor, "monsters": m_names_str, "hp_start": hp_start,
                "hp_end": final_hp, "dmg_lost": dmg_taken, "actions": battle_steps,
                "is_boss": is_boss, "is_elite": is_elite, "win": is_win,
                "potions": int(potion_fight),
            })
            if verbose:
                print(f"  [Floor {floor:2d} END COMBAT] Final HP: {final_hp} (Damage Taken: {dmg_taken}) in {battle_steps} acts | win={is_win}")
            break

    if env.phase_str() == "BATTLE":
        final_hp = env.get_current_hp()
        if train and _leaf_pending_snaps and leaf_samples_out is not None and hasattr(env, "compute_last_battle_leaf_target"):
            for _sdense, _smid, _srm, _shp, _smhp, _smonhp, _spots, _sturn, _srd, _sgold, _sboss in _leaf_pending_snaps:
                _tv = float(env.compute_last_battle_leaf_target(
                    int(_shp), int(_smhp), int(_smonhp), int(_spots), int(_sturn), int(_srd), int(_sgold), bool(_sboss),
                ))
                leaf_samples_out.append({
                    "dense": np.asarray(_sdense, dtype=np.float32),
                    "mon_id": int(_smid),
                    "relic_mask": int(_srm),
                    "terminal_value": _tv,
                    "act": int(_po_act),
                    "is_boss": bool(is_boss),
                    "is_elite": bool(is_elite),
                    "game_seed": int(seed),
                })
            _leaf_pending_snaps.clear()
        if verbose:
            print(f"  [Floor {floor:2d} DEADLOCK/EXIT] Final HP: {final_hp} (Lost: {max(0, hp_start - final_hp)}) in {battle_steps} acts")
        combat_summary.append({
            "floor": floor, "monsters": m_names_str, "hp_start": hp_start,
            "hp_end": final_hp, "dmg_lost": max(0, hp_start - final_hp), "actions": battle_steps,
            "is_boss": is_boss, "is_elite": is_elite, "win": False,
            "potions": int(potion_fight),
        })
        cum_hp_lost = max(0, hp_start - final_hp)
        if train and len(battle_traj) > traj_battle_start:
            # Apply a terminal combat-loss penalty on deadlock, then run compute_battle_gae so
            # gae_adv stays properly baselined against pred_val instead of leaking raw -cum_hp_lost.
            deadlock_pen = max(2.0, float(cum_hp_lost) / 25.0)
            battle_traj[-1]["step_reward"] = float(battle_traj[-1].get("step_reward", 0.0)) - deadlock_pen
            _fill_deferred_battle_values(battle_traj[traj_battle_start:], battle_net)
            compute_battle_gae(battle_traj[traj_battle_start:], gamma=0.99, lam=0.95)
            for item in battle_traj[traj_battle_start:]:
                item["hp_lost"] = max(0, item.get("curr_hp", hp_start) - final_hp)
                item["win"] = False
        return potion_legal_inc, potion_uses_inc, True
    return potion_legal_inc, potion_uses_inc, False


def _sample_macro_choice(
    env,
    macro_net: MacroScorer,
    o: list[float],
    descs: list,
    exec_actions: list[int],
    ph: str,
    kind: str,
    floor: int,
    train: bool,
    temp: float,
    explore_mode: str,
    explore_eps: float,
    explore_ucb_beta: float,
    explore_counts: dict,
    elite_prob: float,
    initial_deck,
    jump_act4: bool,
    is_frontier: bool = False,
) -> tuple[int, torch.Tensor, torch.Tensor, int, tuple | None]:
    """Score candidate descriptors and sample (train) or argmax (eval) a macro choice."""
    elite_divert_inc = 0
    raw_rec = None
    with torch.no_grad():
        scores = macro_net.score(torch.tensor(o, dtype=torch.float32), descs)
        if train:
            eff_temp = get_effective_macro_temperature(temp, phase=ph, kind=kind)
            scaled_scores = scores / max(0.1, eff_temp)
            if explore_ucb_beta > 0.0:
                bonus = ucb_logit_bonus(ph, exec_actions, explore_counts, explore_ucb_beta)
                scaled_scores = scaled_scores + torch.tensor(
                    bonus, dtype=scaled_scores.dtype, device=scaled_scores.device,
                )
            probs = torch.softmax(scaled_scores, dim=0)
            eps = macro_explore_eps(explore_mode, ph, exec_actions, floor, explore_eps, rare_floor=0.02)
            if eps > 0.0:
                probs = (1.0 - eps) * probs + (eps / float(len(exec_actions)))
            if ph == "MAP" and elite_prob > 0.0:
                probs, n_el = elite_reweight(probs, descs, elite_prob, float(torch.rand(1).item()))
                if n_el:
                    elite_divert_inc = 1
            chosen_idx = torch.multinomial(probs, 1).item()
            if explore_ucb_beta > 0.0:
                key = (ph, int(exec_actions[chosen_idx]))
                explore_counts[key] = explore_counts.get(key, 0) + 1
            is_valid_macro_step = (
                (not initial_deck and not jump_act4)
                or bool(is_frontier)
                or (jump_act4 and floor >= 51 and ph in ("CAMPFIRE", "SHOP"))
            )
            if is_valid_macro_step:
                beh_logp = float(torch.log(probs[chosen_idx].clamp_min(1e-12)).item())
                raw_rec = (
                    o, descs, chosen_idx, env.get_current_floor(),
                    env.get_current_hp(), max(1, env.get_player_max_hp()),
                    kind == "rest", beh_logp,
                )
        else:
            probs = torch.softmax(scores, dim=0)
            chosen_idx = int(torch.argmax(probs).item())
    return chosen_idx, scores, probs, elite_divert_inc, raw_rec


def play_coevolve_game(
    seed: int,
    macro_net: MacroScorer,
    battle_net: EntityTransformer,
    macro_critic: MacroCritic | None = None,
    train: bool = True,
    mcts_sims: int = 50,
    asc: int = 0,
    max_steps: int = 600,
    eval_mode: str = "pure",
    initial_deck: list[str] | None = None,
    temp: float = 1.0,
    teacher_prob: float = 1.0,
    teacher_prob_act3: float = 0.45,
    verbose: bool = False,
    jump_act4: bool = False,
    jump_act3: bool = False,
    initial_keys: tuple[bool, bool, bool] | None = None,
    macro_hook=None,
    loadout: dict | None = None,
    reward_opts: dict | None = None,
    grant_keys: bool = False,
    explore_mode: str = "legacy",
    explore_eps: float = 0.15,
    explore_ucb_beta: float = 0.0,
    explore_counts: dict | None = None,
    elite_prob: float = 0.0,
    search_sims_scale: float = 1.0,
    battle_search_value: str = "rollout",
    run_value_fn=None,
    search_value_stats: dict | None = None,
    battle_search_temp: float = 0.0,
    battle_search_horizon_turns: int = 2,
    battle_search_horizon_steps: int = 12,
    battle_search_dets: int = 3,
    dump_final_obs: bool | None = None,
    battle_explore_temp: float = 1.0,
    battle_explore_top_p: float = 1.0,
    boss_sims_mult: float = 1.0,
    collect_playout: bool = False,
    capture_frontier: bool = False,
    eval_search_prior: bool | None = None,
) -> dict:
    if explore_counts is None:
        explore_counts = {}
    elite_diverts = 0
    potion_legal_steps = 0
    potion_uses = 0
    potion_legal_by_act: dict[int, int] = {}
    potion_uses_by_act: dict[int, int] = {}
    card_offers = 0
    card_picks = 0
    treasure_steps = 0
    chest_offers = 0
    key_offers = 0
    key_takes = 0
    boss_relics = 0
    boss_relic_picks: list[str] = []
    boss_relic_offers: list[str] = []
    boss_relic_picks_act: list[str] = []
    dec_counts: dict[str, int] = {}
    auto_solved: dict[str, int] = {}
    search_scale = float(search_sims_scale or 1.0)
    if battle_search_temp and battle_search_temp > 0:
        search_temp = float(battle_search_temp)
    else:
        search_temp = 0.05 if battle_search_value == "run_value" else 0.5
    dump_final = _effective_dump_final_obs(dump_final_obs)

    env, is_frontier = _init_coevolve_env(
        seed, initial_deck, train, initial_keys, grant_keys, loadout, jump_act4, jump_act3,
    )

    macro_traj = []
    raw_macro_records = []
    battle_traj = []
    playout_samples: list[dict] = []
    leaf_samples: list[dict] = []
    frontier_snapshots: list[dict] = []
    deck_cf_snapshots: list[dict] = []
    _dcf_acts: set[int] = set()
    _captured_kinds: set[str] = set()
    campfire_ids: list[int] = []
    campfire_ctx: list[dict] = []
    shop_buys: list[str] = []
    start_loadout = (
        dict(zip(("relics", "max_hp", "hp", "gold"), env.get_player_loadout()))
        if hasattr(env, "get_player_loadout") else None
    )
    steps = 0
    consecutive_shop_steps = 0
    warned_unknown: set = set()
    combat_summary = []

    while steps < max_steps:
        steps += 1
        ph = env.phase_str()
        floor = env.get_current_floor()
        if ph in ("GAME_OVER", "VICTORY"):
            break

        if (
            train
            and capture_frontier
            and not is_frontier
            and not initial_deck
            and not jump_act4
            and not jump_act3
            and floor in (17, 32, 34, 49)
        ):
            _fkind = {17: "act2_entry", 32: "act2_boss_prep", 34: "act3_entry", 49: "act3_boss_prep"}[int(floor)]
            if _fkind not in _captured_kinds and hasattr(env, "get_player_loadout"):
                _captured_kinds.add(_fkind)
                _lr, _lmhp, _lhp, _lgold = env.get_player_loadout()
                frontier_snapshots.append({
                    "entry_kind": _fkind,
                    "act": 2 if floor <= 33 else 3,
                    "floor": int(floor),
                    "boss_name": str(env.get_act_boss_name()) if hasattr(env, "get_act_boss_name") else "",
                    "deck": list(env.get_master_deck()),
                    "relics": list(_lr),
                    "max_hp": int(_lmhp),
                    "hp": int(_lhp),
                    "gold": int(_lgold),
                    "potions": list(env.get_potions()) if hasattr(env, "get_potions") else ["", "", "", "", ""],
                    "keys": env.has_keys() if hasattr(env, "has_keys") else (False, False, False),
                })

        if ph == "BATTLE":
            _ropt_b = reward_opts or {}
            _tr_prior_raw = _ropt_b.get("train_search_prior", None)
            _tr_prior = None if _tr_prior_raw is None else bool(_tr_prior_raw)
            pl_inc, pu_inc, hit_deadlock = _run_battle_phase(
                env, battle_net, train, eval_mode, mcts_sims, teacher_prob,
                teacher_prob_act3, verbose, search_scale, battle_search_value,
                run_value_fn, search_value_stats, search_temp,
                battle_search_horizon_turns, battle_search_horizon_steps,
                battle_search_dets, dump_final, battle_traj, combat_summary,
                potion_legal_by_act, potion_uses_by_act,
                battle_explore_temp=battle_explore_temp,
                battle_explore_top_p=battle_explore_top_p,
                boss_sims_mult=boss_sims_mult,
                collect_playout=collect_playout,
                playout_samples_out=playout_samples,
                leaf_samples_out=leaf_samples,
                bottleneck_a1_clr=float(_ropt_b.get("bottleneck_a1_clr", 0.0)),
                bottleneck_a2_clr=float(_ropt_b.get("bottleneck_a2_clr", 0.0)),
                plateau_sims_mult_add=float(_ropt_b.get("plateau_sims_mult_add", 0.0)),
                dagger_uncertain_prob=float(_ropt_b.get("dagger_uncertain_prob", 0.0)),
                seed=seed,
                train_use_prior=_tr_prior,
                eval_use_prior=eval_search_prior,
                eval_sims_cap=(int(mcts_sims) if (not train and 0 < int(mcts_sims) < 50) else 0),
            )
            potion_legal_steps += pl_inc
            potion_uses += pu_inc
            if hit_deadlock:
                break
            continue

        if ph == "SHOP":
            consecutive_shop_steps += 1
            if consecutive_shop_steps > 10:
                env.step_macro(99)
                consecutive_shop_steps = 0
                continue
        else:
            consecutive_shop_steps = 0

        _warn_unknown_deck_cards(env, ph, warned_unknown)

        kind, descs, exec_actions = build_choices(env, battle_net, macro_critic)
        if not descs:
            if ph in ("CARD_REWARD", "SHOP", "CAMPFIRE"):
                auto_solved[ph] = auto_solved.get(ph, 0) + 1
            if ph == "CARD_REWARD":
                env.step_macro(10)
            elif ph == "SHOP":
                env.step_macro(99)
            elif ph == "CAMPFIRE":
                env.step_macro(0)
            else:
                break
            continue

        def _execute_macro_choice(act: int):
            purge_pos = (
                best_purge_card_index(env, battle_net=battle_net, critic=macro_critic)
                if (ph == "SHOP" and act == 7)
                else None
            )
            env.step_macro(act, card_pos=purge_pos)

        if len(descs) == 1:
            auto_solved[ph] = auto_solved.get(ph, 0) + 1
            _execute_macro_choice(exec_actions[0])
            continue

        o = obs_vec(env)
        chosen_idx, scores, probs, el_inc, raw_rec = _sample_macro_choice(
            env, macro_net, o, descs, exec_actions, ph, kind, floor, train, temp,
            explore_mode, explore_eps, explore_ucb_beta, explore_counts,
            elite_prob, initial_deck, jump_act4, is_frontier=is_frontier,
        )
        elite_diverts += el_inc
        if raw_rec is not None:
            raw_macro_records.append(raw_rec)

        _relic_offers_now: list[str] = []
        _relic_act_now = 0
        _card_offers_now: list[str] = []
        if ph == "CARD_REWARD":
            try:
                _card_offers_now = [str(x) for x in env.get_card_rewards()]
            except Exception:
                _card_offers_now = []
        _shop_relics_now: list[str] = []
        if ph == "BOSS_RELIC":
            try:
                _relic_offers_now = [str(x) for x in env.get_boss_relic_choices()]
            except Exception:
                _relic_offers_now = []
            _relic_act_now = boss_relic_act(floor)

        if macro_hook is not None:
            _override = macro_hook({
                "phase": ph,
                "kind": kind,
                "floor": floor,
                "act": env.get_act() if hasattr(env, "get_act") else 0,
                "hp": env.get_current_hp(),
                "max_hp": max(1, env.get_player_max_hp()),
                "keys": env.has_keys() if hasattr(env, "has_keys") else (False, False, False),
                "descs": descs,
                "obs": o,
                "exec_actions": exec_actions,
                "boss_relics": list(_relic_offers_now),
                "card_rewards": list(_card_offers_now),
                "shop_relics": list(_shop_relics_now),
                "scores": scores.detach().cpu().numpy().tolist() if hasattr(scores, "detach") else list(scores),
                "chosen_idx": int(chosen_idx),
                "probs": probs.detach().cpu().numpy().tolist() if hasattr(probs, "detach") else list(probs),
                "deck": list(env.get_master_deck()),
                "loadout": (
                    dict(zip(("relics", "max_hp", "hp", "gold"), env.get_player_loadout()))
                    if hasattr(env, "get_player_loadout") else None
                ),
            })
            if _override is not None:
                chosen_idx = int(_override)

        _cardrew_path = os.environ.get("STS_DUMP_CARDREW", "")
        if ph == "CARD_REWARD" and _cardrew_path:
            try:
                with open(_cardrew_path, "a", encoding="utf-8") as _cardrew_fh:
                    _cardrew_fh.write(json.dumps({
                        "deck": [str(_c) for _c in env.get_master_deck()],
                        "cands": [str(_x) for _x in env.get_card_rewards()],
                        "scores": [round(float(_s), 6) for _s in scores.detach().cpu().numpy().tolist()],
                        "chosen": int(chosen_idx),
                        "obs": [round(float(_v), 4) for _v in o],
                    }) + "\n")
            except Exception:
                pass

        dec_counts[ph] = dec_counts.get(ph, 0) + 1

        _camp_ctx = None
        if ph == "CAMPFIRE":
            try:
                _cdeck = list(env.get_master_deck())
            except Exception:
                _cdeck = []
            try:
                _chp = int(env.get_current_hp())
                _cmax = max(1, int(env.get_player_max_hp()))
            except Exception:
                _chp, _cmax = 0, 1
            _camp_ctx = {
                "act": int(env.get_act()) if hasattr(env, "get_act") else 0,
                "floor": int(floor),
                "hp_ratio": round(_chp / _cmax, 3),
                "deck": len(_cdeck),
                "upg": sum(1 for _c in _cdeck if "+" in _c),
                "offers": len(exec_actions),
                "chose": -1,
            }
            try:
                _camp_ctx["chose"] = int(exec_actions[chosen_idx])
            except (TypeError, ValueError, IndexError):
                pass

        _shop_label = None
        _pcost = 75.0
        if ph == "SHOP":
            try:
                _scards, _srelics, _spotions, _pcost, _pused = env.get_current_shop_items()
            except Exception:
                _scards, _srelics, _pcost = [], [], 75.0
            try:
                _shop_relics_now = [str(_r[0]) for _r in _srelics]
            except Exception:
                _shop_relics_now = []
            try:
                _sa = int(exec_actions[chosen_idx])
            except (TypeError, ValueError, IndexError):
                _sa = 99
            try:
                if _sa in (0, 1, 2, 3, 4) and _sa < len(_scards):
                    _shop_label = "card:" + str(_scards[_sa][0])
                elif _sa in (5, 6) and (_sa - 5) < len(_srelics):
                    _shop_label = "relic:" + str(_srelics[_sa - 5][0])
                elif _sa == 7:
                    _shop_label = "purge"
            except Exception:
                _shop_label = None

        _snap_act = 1 if floor <= 16 else (2 if floor <= 33 else 3)
        if (
            train
            and len(deck_cf_snapshots) < 5
            and floor >= 4
            and bool((reward_opts or {}).get("collect_deck_cf", False))
        ):
            if ph == "CARD_REWARD" and ("card", _snap_act) not in _dcf_acts and _card_offers_now and 10 in exec_actions and len(_card_offers_now) + 1 == len(descs):
                try:
                    _dlr = env.get_player_loadout()[0] if hasattr(env, "get_player_loadout") else []
                    _hp_r = float(env.get_current_hp()) / float(max(1, env.get_player_max_hp()))
                    deck_cf_snapshots.append({
                        "kind": "card",
                        "floor": int(floor),
                        "obs": list(o),
                        "descs": [list(d) for d in descs],
                        "deck": list(env.get_master_deck()),
                        "relics": list(_dlr),
                        "offers": list(_card_offers_now),
                        "skip_idx": int(exec_actions.index(10)),
                        "hp_ratio": _hp_r,
                    })
                    _dcf_acts.add(("card", _snap_act))
                except Exception:
                    pass
            elif ph == "SHOP" and ("shop_purge", _snap_act) not in _dcf_acts and 7 in exec_actions and 99 in exec_actions:
                try:
                    _dlr = env.get_player_loadout()[0] if hasattr(env, "get_player_loadout") else []
                    _purge_nm = _best_purge_card_name(env, battle_net=battle_net, critic=macro_critic)
                    _hp_r = float(env.get_current_hp()) / float(max(1, env.get_player_max_hp()))
                    deck_cf_snapshots.append({
                        "kind": "shop_purge",
                        "floor": int(floor),
                        "obs": list(o),
                        "descs": [list(d) for d in descs],
                        "deck": list(env.get_master_deck()),
                        "relics": list(_dlr),
                        "purge_idx": int(exec_actions.index(7)),
                        "leave_idx": int(exec_actions.index(99)),
                        "purge_card_name": _purge_nm,
                        "purge_gold_cost": float(_pcost),
                        "hp_ratio": _hp_r,
                    })
                    _dcf_acts.add(("shop_purge", _snap_act))
                except Exception:
                    pass
            elif ph == "BOSS_RELIC" and ("boss_relic", int(floor)) not in _dcf_acts and len(_relic_offers_now) >= 2 and len(_relic_offers_now) == len(descs):
                try:
                    _dlr = env.get_player_loadout()[0] if hasattr(env, "get_player_loadout") else []
                    _hp_r = float(env.get_current_hp()) / float(max(1, env.get_player_max_hp()))
                    deck_cf_snapshots.append({
                        "kind": "boss_relic",
                        "floor": int(floor),
                        "obs": list(o),
                        "descs": [list(d) for d in descs],
                        "deck": list(env.get_master_deck()),
                        "relics": list(_dlr),
                        "offers": list(_relic_offers_now),
                        "hp_ratio": _hp_r,
                    })
                    _dcf_acts.add(("boss_relic", int(floor)))
                except Exception:
                    pass
            elif ph == "CAMPFIRE" and ("campfire_smith", _snap_act) not in _dcf_acts and 0 in exec_actions and 1 in exec_actions:
                try:
                    _dlr = env.get_player_loadout()[0] if hasattr(env, "get_player_loadout") else []
                    _chp_c = int(env.get_current_hp())
                    _cmax_c = max(1, int(env.get_player_max_hp()))
                    _heal_amt = float(min(max(0, _cmax_c - _chp_c), int(round(0.30 * _cmax_c))))
                    deck_cf_snapshots.append({
                        "kind": "campfire_smith",
                        "floor": int(floor),
                        "obs": list(o),
                        "descs": [list(d) for d in descs],
                        "deck": list(env.get_master_deck()),
                        "relics": list(_dlr),
                        "rest_idx": int(exec_actions.index(0)),
                        "smith_idx": int(exec_actions.index(1)),
                        "heal_amount": _heal_amt,
                        "hp_ratio": float(_chp_c) / float(_cmax_c),
                    })
                    _dcf_acts.add(("campfire_smith", _snap_act))
                except Exception:
                    pass

        _execute_macro_choice(exec_actions[chosen_idx])
        if _shop_label:
            shop_buys.append(_shop_label)
        if ph == "CAMPFIRE":
            if _camp_ctx is not None:
                campfire_ctx.append(_camp_ctx)
            try:
                campfire_ids.append(int(exec_actions[chosen_idx]))
            except (TypeError, ValueError, IndexError):
                pass
        if ph == "CARD_REWARD":
            card_offers += 1
            try:
                if int(exec_actions[chosen_idx]) != 10:
                    card_picks += 1
            except (TypeError, ValueError, IndexError):
                pass
        if ph == "TREASURE":
            treasure_steps += 1
            try:
                _t_acts = [int(a) for a in exec_actions]
            except (TypeError, ValueError):
                _t_acts = []
            if _t_acts:
                chest_offers += 1
            if 1 in _t_acts:
                key_offers += 1
                try:
                    if int(exec_actions[chosen_idx]) == 1:
                        key_takes += 1
                except (TypeError, ValueError, IndexError):
                    pass
        if ph == "BOSS_RELIC":
            boss_relics += 1
            if _relic_offers_now:
                boss_relic_offers.extend(_relic_offers_now)
                try:
                    _picked_now = str(_relic_offers_now[int(exec_actions[chosen_idx])])
                    boss_relic_picks.append(_picked_now)
                    if _relic_act_now:
                        boss_relic_picks_act.append(f"a{_relic_act_now}:{_picked_now}")
                except (TypeError, ValueError, IndexError):
                    pass
        if verbose and ph == "CAMPFIRE":
            chosen_act = exec_actions[chosen_idx]
            act_str = "REST (+HP)" if chosen_act == 0 else ("SMITH (Upgrade)" if chosen_act == 1 else f"CAMP_ACT_{chosen_act}")
            print(f"  [Floor {floor:2d} CAMPFIRE] {act_str} | End HP: {env.get_current_hp()}/{env.get_player_max_hp()}")

    return _finalize_coevolve_result(
        env=env, seed=seed, train=train, initial_deck=initial_deck,
        jump_act4=jump_act4, jump_act3=jump_act3, is_frontier=is_frontier,
        start_loadout=start_loadout, raw_macro_records=raw_macro_records,
        reward_opts=reward_opts, macro_critic=macro_critic,
        battle_traj=battle_traj, combat_summary=combat_summary,
        playout_samples=playout_samples, leaf_samples=leaf_samples,
        frontier_snapshots=frontier_snapshots, deck_cf_snapshots=deck_cf_snapshots,
        campfire_ids=campfire_ids, campfire_ctx=campfire_ctx, shop_buys=shop_buys,
        elite_diverts=elite_diverts, potion_legal_steps=potion_legal_steps,
        potion_uses=potion_uses, card_offers=card_offers, card_picks=card_picks,
        treasure_steps=treasure_steps, chest_offers=chest_offers,
        key_offers=key_offers, key_takes=key_takes,
        boss_relics=boss_relics, boss_relic_picks=boss_relic_picks,
        boss_relic_offers=boss_relic_offers, boss_relic_picks_act=boss_relic_picks_act,
        dec_counts=dec_counts, auto_solved=auto_solved,
        potion_legal_by_act=potion_legal_by_act, potion_uses_by_act=potion_uses_by_act,
    )


class _GameSlot:
    """State machine for one RustFullRunEnv inside `BatchedGameRunner`."""

    def __init__(self, idx: int, spec: dict, macro_net: MacroScorer, macro_critic: MacroCritic | None):
        self.idx = int(idx)
        self.seed = int(spec["seed"])
        self.macro_net = macro_net
        self.macro_critic = spec.get("macro_critic", macro_critic)
        self.train = bool(spec.get("train", True))
        self.mcts_sims = int(spec.get("mcts_sims", 50))
        self.max_steps = int(spec.get("max_steps", 600))
        self.eval_mode = str(spec.get("eval_mode", "pure"))
        self.initial_deck = spec.get("initial_deck")
        self.temp = float(spec.get("temp", 1.0))
        self.teacher_prob = float(spec.get("teacher_prob", 1.0))
        self.teacher_prob_act3 = float(spec.get("teacher_prob_act3", 0.45))
        self.jump_act4 = bool(spec.get("jump_act4", False))
        self.jump_act3 = bool(spec.get("jump_act3", False))
        self.initial_keys = spec.get("initial_keys")
        self.loadout = spec.get("loadout")
        self.reward_opts = spec.get("reward_opts")
        self.grant_keys = bool(spec.get("grant_keys", False))
        self.explore_mode = str(spec.get("explore_mode", "legacy"))
        self.explore_eps = float(spec.get("explore_eps", 0.15))
        self.explore_ucb_beta = float(spec.get("explore_ucb_beta", 0.0))
        self.explore_counts = spec.get("explore_counts") if spec.get("explore_counts") is not None else {}
        self.elite_prob = float(spec.get("elite_prob", 0.0))
        self.search_scale = float(spec.get("search_sims_scale", 1.0) or 1.0)
        self.battle_search_value = str(spec.get("battle_search_value", "rollout"))
        self.run_value_fn = spec.get("run_value_fn")
        self.search_value_stats = spec.get("search_value_stats")
        bst = spec.get("battle_search_temp", 0.0)
        self.search_temp = float(bst) if bst and float(bst) > 0 else (0.05 if self.battle_search_value == "run_value" else 0.5)
        self.battle_search_horizon_turns = int(spec.get("battle_search_horizon_turns", 2))
        self.battle_search_horizon_steps = int(spec.get("battle_search_horizon_steps", 12))
        self.battle_search_dets = int(spec.get("battle_search_dets", 3))
        self.dump_final = _effective_dump_final_obs(spec.get("dump_final_obs"))
        self.battle_explore_temp = float(spec.get("battle_explore_temp", 1.0))
        self.battle_explore_top_p = float(spec.get("battle_explore_top_p", 1.0))
        self.boss_sims_mult = float(spec.get("boss_sims_mult", 1.0))
        self.collect_playout = bool(spec.get("collect_playout", False))
        self.capture_frontier = bool(spec.get("capture_frontier", False))
        self.eval_search_prior = spec.get("eval_search_prior")
        self.macro_hook = spec.get("macro_hook")

        self.env, self.is_frontier = _init_coevolve_env(
            self.seed, self.initial_deck, self.train, self.initial_keys,
            self.grant_keys, self.loadout, self.jump_act4, self.jump_act3,
        )
        self.elite_diverts = 0
        self.potion_legal_steps = 0
        self.potion_uses = 0
        self.potion_legal_by_act: dict[int, int] = {}
        self.potion_uses_by_act: dict[int, int] = {}
        self.card_offers = 0
        self.card_picks = 0
        self.treasure_steps = 0
        self.chest_offers = 0
        self.key_offers = 0
        self.key_takes = 0
        self.boss_relics = 0
        self.boss_relic_picks: list[str] = []
        self.boss_relic_offers: list[str] = []
        self.boss_relic_picks_act: list[str] = []
        self.dec_counts: dict[str, int] = {}
        self.auto_solved: dict[str, int] = {}
        self.frontier_snapshots: list[dict] = []
        self._captured_kinds: set[str] = set()
        self.deck_cf_snapshots: list[dict] = []
        self._dcf_acts: set[tuple] = set()
        self.campfire_ids: list[int] = []
        self.campfire_ctx: list[dict] = []
        self.shop_buys: list[str] = []
        self.start_loadout = (
            dict(zip(("relics", "max_hp", "hp", "gold"), self.env.get_player_loadout()))
            if hasattr(self.env, "get_player_loadout") else None
        )
        self.steps = 0
        self.consecutive_shop_steps = 0
        self.warned_unknown: set = set()
        self.combat_summary: list[dict] = []
        self.raw_macro_records: list = []
        self.battle_traj: list[dict] = []
        self.playout_samples: list[dict] = []
        self.leaf_samples: list[dict] = []

        self.in_battle = False
        self.done = False
        self.crashed_res: dict | None = None
        self.pending_obs: np.ndarray | None = None
        self.pending_mask: np.ndarray | None = None
        self.pending_need_val = False
        self.pending_eff_eval_prior = False
        self.pending_should_search = False
        self._b: dict = {}

    def _begin_battle(self) -> None:
        env = self.env
        floor = env.get_current_floor()
        is_boss = env.is_boss()
        is_hard = env.is_elite_or_boss() or floor >= 17
        is_elite = is_hard and not is_boss and env.is_elite_or_boss()
        ropt_b = self.reward_opts or {}
        first_obs = env.get_battle_obs()
        m_list = []
        for m_i in range(4):
            base = 256 + m_i * 50
            if first_obs[base + 1] > 0.5:
                mid = int(round(first_obs[base] * 64.0))
                m_list.append(_MONSTER_NAMES.get(mid, f"M_{mid}"))
        if self.train and int(self.mcts_sims) <= 0:
            curr_sims = 0
            should_search = False
            is_teacher_fight = False
            dagger_prob = 0.0
        else:
            curr_sims = _compute_train_battle_sims(
                floor, is_boss, is_elite, self.mcts_sims,
                boss_sims_mult=self.boss_sims_mult,
                bottleneck_a1_clr=float(ropt_b.get("bottleneck_a1_clr", 0.0)),
                plateau_sims_mult_add=float(ropt_b.get("plateau_sims_mult_add", 0.0)),
            )
            eff_tp = (
                get_act_differentiated_teacher_prob(self.teacher_prob, floor, act3_teacher_prob=self.teacher_prob_act3)
                if self.train else 0.0
            )
            should_search = True if self.train else (self.eval_mode == "search")
            is_teacher_fight = bool(self.train and (random.random() < eff_tp))
            dagger_prob = float(ropt_b.get("dagger_uncertain_prob", 0.0))
        _tr_prior_raw = ropt_b.get("train_search_prior", None)
        self._b = {
            "hp_start": env.get_current_hp(),
            "battle_steps": 0,
            "traj_battle_start": len(self.battle_traj),
            "floor": floor,
            "is_boss": is_boss,
            "is_hard": is_hard,
            "is_elite": is_elite,
            "should_search": should_search,
            "po_act": 1 if floor <= 16 else (2 if floor <= 33 else 3),
            "m_names_str": " + ".join(m_list) if m_list else "Unknown",
            "potion_fight": 0,
            "curr_sims": curr_sims,
            "eval_sims_cap": (int(self.mcts_sims) if (not self.train and 0 < int(self.mcts_sims) < 50) else 0),
            "is_teacher_fight": is_teacher_fight,
            "dagger_prob": dagger_prob,
            "train_use_prior": None if _tr_prior_raw is None else bool(_tr_prior_raw),
            "leaf_pending": [],
        }
        self._b["po_norm_cap"] = 15 if self._b["po_act"] == 1 else (25 if self._b["po_act"] == 2 else 40)
        self.in_battle = True

    def _playout_can_collect(self) -> bool:
        b = self._b
        if (not self.collect_playout) or (not (b["is_boss"] or b["is_elite"] or b["floor"] >= 17)):
            return False
        po_act = b["po_act"]
        if b["is_boss"]:
            return sum(1 for x in self.playout_samples if int(x.get("act", 1)) == po_act and bool(x.get("is_boss", False))) < 20
        return sum(1 for x in self.playout_samples if int(x.get("act", 1)) == po_act and not bool(x.get("is_boss", False))) < b["po_norm_cap"]

    def _flush_leaf_pending(self) -> None:
        b = self._b
        snaps = b.get("leaf_pending") or []
        if self.train and snaps and hasattr(self.env, "compute_last_battle_leaf_target"):
            for _sdense, _smid, _srm, _shp, _smhp, _smonhp, _spots, _sturn, _srd, _sgold, _sboss in snaps:
                _tv = float(self.env.compute_last_battle_leaf_target(
                    int(_shp), int(_smhp), int(_smonhp), int(_spots), int(_sturn), int(_srd), int(_sgold), bool(_sboss),
                ))
                self.leaf_samples.append({
                    "dense": np.asarray(_sdense, dtype=np.float32),
                    "mon_id": int(_smid),
                    "relic_mask": int(_srm),
                    "terminal_value": _tv,
                    "act": int(b["po_act"]),
                    "is_boss": bool(b["is_boss"]),
                    "is_elite": bool(b["is_elite"]),
                    "game_seed": int(self.seed),
                })
            snaps.clear()

    def _exit_battle_deadlock(self, battle_net) -> None:
        b = self._b
        final_hp = self.env.get_current_hp()
        self._flush_leaf_pending()
        self.combat_summary.append({
            "floor": b["floor"], "monsters": b["m_names_str"], "hp_start": b["hp_start"],
            "hp_end": final_hp, "dmg_lost": max(0, b["hp_start"] - final_hp), "actions": b["battle_steps"],
            "is_boss": b["is_boss"], "is_elite": b["is_elite"], "win": False,
            "potions": int(b["potion_fight"]),
        })
        cum_hp_lost = max(0, b["hp_start"] - final_hp)
        if self.train and len(self.battle_traj) > b["traj_battle_start"]:
            deadlock_pen = max(2.0, float(cum_hp_lost) / 25.0)
            self.battle_traj[-1]["step_reward"] = float(self.battle_traj[-1].get("step_reward", 0.0)) - deadlock_pen
            _fill_deferred_battle_values(self.battle_traj[b["traj_battle_start"]:], battle_net)
            compute_battle_gae(self.battle_traj[b["traj_battle_start"]:], gamma=0.99, lam=0.95)
            for item in self.battle_traj[b["traj_battle_start"]:]:
                item["hp_lost"] = max(0, item.get("curr_hp", b["hp_start"]) - final_hp)
                item["win"] = False
        self.in_battle = False
        self.done = True

    def _step_battle_action(self, action_to_play: int, mask: np.ndarray, battle_net) -> None:
        b = self._b
        env = self.env
        floor = b["floor"]
        hp_before = env.get_current_hp()
        pot_legal = bool(np.any(mask[50:75] > 0.5)) if len(mask) >= 75 else False
        pact = 1 if floor <= 16 else (2 if floor <= 33 else (3 if floor <= 50 else 4))
        if pot_legal:
            self.potion_legal_steps += 1
            self.potion_legal_by_act[pact] = self.potion_legal_by_act.get(pact, 0) + 1
        if isinstance(action_to_play, (int, np.integer)) and 50 <= int(action_to_play) < 75:
            self.potion_uses += 1
            self.potion_uses_by_act[pact] = self.potion_uses_by_act.get(pact, 0) + 1
            b["potion_fight"] += 1

        next_obs, reward, is_over, is_win = env.step_battle(action_to_play)
        hp_after = env.get_current_hp()
        if self.train and self.battle_traj and len(self.battle_traj) > b["traj_battle_start"]:
            self.battle_traj[-1]["target_hp_delta"] = float(hp_after - hp_before) / 100.0
            self.battle_traj[-1]["target_dmg"] = float(max(0, hp_before - hp_after)) / 50.0
            self.battle_traj[-1]["step_reward"] = float(reward)
        if is_over:
            final_hp = env.get_current_hp()
            if self.dump_final and self.battle_traj and len(self.battle_traj) > b["traj_battle_start"]:
                self.battle_traj[-1]["final_obs"] = np.asarray(next_obs, dtype=np.float32)
                self.battle_traj[-1]["final_win"] = bool(is_win)
            if self.train and len(self.battle_traj) > b["traj_battle_start"]:
                _fill_deferred_battle_values(self.battle_traj[b["traj_battle_start"]:], battle_net)
            compute_battle_gae(self.battle_traj[b["traj_battle_start"]:], gamma=0.99, lam=0.95)
            for item in self.battle_traj[b["traj_battle_start"]:]:
                item["hp_lost"] = max(0, item.get("curr_hp", b["hp_start"]) - final_hp)
                item["win"] = bool(is_win)
            self._flush_leaf_pending()
            dmg_taken = (
                env.get_last_combat_damage_taken()
                if hasattr(env, "get_last_combat_damage_taken")
                else max(0, b["hp_start"] - final_hp)
            )
            self.combat_summary.append({
                "floor": floor, "monsters": b["m_names_str"], "hp_start": b["hp_start"],
                "hp_end": final_hp, "dmg_lost": dmg_taken, "actions": b["battle_steps"],
                "is_boss": b["is_boss"], "is_elite": b["is_elite"], "win": is_win,
                "potions": int(b["potion_fight"]),
            })
            self.in_battle = False

    def _run_macro_step(self, battle_net) -> None:
        env = self.env
        ph = env.phase_str()
        floor = env.get_current_floor()
        if ph == "SHOP":
            self.consecutive_shop_steps += 1
            if self.consecutive_shop_steps > 10:
                env.step_macro(99)
                self.consecutive_shop_steps = 0
                return
        else:
            self.consecutive_shop_steps = 0

        _warn_unknown_deck_cards(env, ph, self.warned_unknown)
        kind, descs, exec_actions = build_choices(env, battle_net, self.macro_critic)
        if not descs:
            if ph in ("CARD_REWARD", "SHOP", "CAMPFIRE"):
                self.auto_solved[ph] = self.auto_solved.get(ph, 0) + 1
            if ph == "CARD_REWARD":
                env.step_macro(10)
            elif ph == "SHOP":
                env.step_macro(99)
            elif ph == "CAMPFIRE":
                env.step_macro(0)
            else:
                self.done = True
            return

        def _exec(act: int):
            purge_pos = (
                best_purge_card_index(env, battle_net=battle_net, critic=self.macro_critic)
                if (ph == "SHOP" and act == 7) else None
            )
            env.step_macro(act, card_pos=purge_pos)

        if len(descs) == 1:
            self.auto_solved[ph] = self.auto_solved.get(ph, 0) + 1
            _exec(exec_actions[0])
            return

        o = obs_vec(env)
        chosen_idx, scores, probs, el_inc, raw_rec = _sample_macro_choice(
            env, self.macro_net, o, descs, exec_actions, ph, kind, floor, self.train, self.temp,
            self.explore_mode, self.explore_eps, self.explore_ucb_beta, self.explore_counts,
            self.elite_prob, self.initial_deck, self.jump_act4, is_frontier=self.is_frontier,
        )
        self.elite_diverts += el_inc
        if raw_rec is not None:
            self.raw_macro_records.append(raw_rec)

        _relic_offers_now: list[str] = []
        _relic_act_now = 0
        _card_offers_now: list[str] = []
        if ph == "CARD_REWARD":
            try:
                _card_offers_now = [str(x) for x in env.get_card_rewards()]
            except Exception:
                _card_offers_now = []
        _shop_relics_now: list[str] = []
        if ph == "BOSS_RELIC":
            try:
                _relic_offers_now = [str(x) for x in env.get_boss_relic_choices()]
            except Exception:
                _relic_offers_now = []
            _relic_act_now = boss_relic_act(floor)

        if self.macro_hook is not None:
            _override = self.macro_hook({
                "phase": ph, "kind": kind, "floor": floor,
                "act": env.get_act() if hasattr(env, "get_act") else 0,
                "hp": env.get_current_hp(), "max_hp": max(1, env.get_player_max_hp()),
                "keys": env.has_keys() if hasattr(env, "has_keys") else (False, False, False),
                "descs": descs, "obs": o, "exec_actions": exec_actions,
                "boss_relics": list(_relic_offers_now), "card_rewards": list(_card_offers_now),
                "shop_relics": list(_shop_relics_now),
                "scores": scores.detach().cpu().numpy().tolist() if hasattr(scores, "detach") else list(scores),
                "chosen_idx": int(chosen_idx),
                "probs": probs.detach().cpu().numpy().tolist() if hasattr(probs, "detach") else list(probs),
                "deck": list(env.get_master_deck()),
                "loadout": dict(zip(("relics", "max_hp", "hp", "gold"), env.get_player_loadout())) if hasattr(env, "get_player_loadout") else None,
            })
            if _override is not None:
                chosen_idx = int(_override)

        self.dec_counts[ph] = self.dec_counts.get(ph, 0) + 1
        _camp_ctx = None
        if ph == "CAMPFIRE":
            try:
                _cdeck = list(env.get_master_deck())
                _chp, _cmax = int(env.get_current_hp()), max(1, int(env.get_player_max_hp()))
            except Exception:
                _cdeck, _chp, _cmax = [], 0, 1
            _camp_ctx = {
                "act": int(env.get_act()) if hasattr(env, "get_act") else 0,
                "floor": int(floor), "hp_ratio": round(_chp / _cmax, 3),
                "deck": len(_cdeck), "upg": sum(1 for _c in _cdeck if "+" in _c),
                "offers": len(exec_actions), "chose": -1,
            }
            try:
                _camp_ctx["chose"] = int(exec_actions[chosen_idx])
            except (TypeError, ValueError, IndexError):
                pass

        _shop_label, _pcost = None, 75.0
        if ph == "SHOP":
            try:
                _scards, _srelics, _spotions, _pcost, _pused = env.get_current_shop_items()
                _sa = int(exec_actions[chosen_idx])
                if _sa in (0, 1, 2, 3, 4) and _sa < len(_scards):
                    _shop_label = "card:" + str(_scards[_sa][0])
                elif _sa in (5, 6) and (_sa - 5) < len(_srelics):
                    _shop_label = "relic:" + str(_srelics[_sa - 5][0])
                elif _sa == 7:
                    _shop_label = "purge"
            except Exception:
                _shop_label = None

        _snap_act = 1 if floor <= 16 else (2 if floor <= 33 else 3)
        if self.train and len(self.deck_cf_snapshots) < 5 and floor >= 4 and bool((self.reward_opts or {}).get("collect_deck_cf", False)):
            if ph == "CARD_REWARD" and ("card", _snap_act) not in self._dcf_acts and _card_offers_now and 10 in exec_actions and len(_card_offers_now) + 1 == len(descs):
                try:
                    _dlr = env.get_player_loadout()[0] if hasattr(env, "get_player_loadout") else []
                    self.deck_cf_snapshots.append({
                        "kind": "card", "floor": int(floor), "obs": list(o), "descs": [list(d) for d in descs],
                        "deck": list(env.get_master_deck()), "relics": list(_dlr),
                        "offers": list(_card_offers_now), "skip_idx": int(exec_actions.index(10)),
                        "hp_ratio": float(env.get_current_hp()) / float(max(1, env.get_player_max_hp())),
                    })
                    self._dcf_acts.add(("card", _snap_act))
                except Exception:
                    pass
            elif ph == "SHOP" and ("shop_purge", _snap_act) not in self._dcf_acts and 7 in exec_actions and 99 in exec_actions:
                try:
                    _dlr = env.get_player_loadout()[0] if hasattr(env, "get_player_loadout") else []
                    _purge_nm = _best_purge_card_name(env, battle_net=battle_net, critic=self.macro_critic)
                    self.deck_cf_snapshots.append({
                        "kind": "shop_purge", "floor": int(floor), "obs": list(o), "descs": [list(d) for d in descs],
                        "deck": list(env.get_master_deck()), "relics": list(_dlr),
                        "purge_idx": int(exec_actions.index(7)), "leave_idx": int(exec_actions.index(99)),
                        "purge_card_name": _purge_nm, "purge_gold_cost": float(_pcost),
                        "hp_ratio": float(env.get_current_hp()) / float(max(1, env.get_player_max_hp())),
                    })
                    self._dcf_acts.add(("shop_purge", _snap_act))
                except Exception:
                    pass
            elif ph == "BOSS_RELIC" and ("boss_relic", int(floor)) not in self._dcf_acts and len(_relic_offers_now) >= 2 and len(_relic_offers_now) == len(descs):
                try:
                    _dlr = env.get_player_loadout()[0] if hasattr(env, "get_player_loadout") else []
                    self.deck_cf_snapshots.append({
                        "kind": "boss_relic", "floor": int(floor), "obs": list(o), "descs": [list(d) for d in descs],
                        "deck": list(env.get_master_deck()), "relics": list(_dlr), "offers": list(_relic_offers_now),
                        "hp_ratio": float(env.get_current_hp()) / float(max(1, env.get_player_max_hp())),
                    })
                    self._dcf_acts.add(("boss_relic", int(floor)))
                except Exception:
                    pass
            elif ph == "CAMPFIRE" and ("campfire_smith", _snap_act) not in self._dcf_acts and 0 in exec_actions and 1 in exec_actions:
                try:
                    _dlr = env.get_player_loadout()[0] if hasattr(env, "get_player_loadout") else []
                    _chp_c, _cmax_c = int(env.get_current_hp()), max(1, int(env.get_player_max_hp()))
                    self.deck_cf_snapshots.append({
                        "kind": "campfire_smith", "floor": int(floor), "obs": list(o), "descs": [list(d) for d in descs],
                        "deck": list(env.get_master_deck()), "relics": list(_dlr),
                        "rest_idx": int(exec_actions.index(0)), "smith_idx": int(exec_actions.index(1)),
                        "heal_amount": float(min(max(0, _cmax_c - _chp_c), int(round(0.30 * _cmax_c)))),
                        "hp_ratio": float(_chp_c) / float(_cmax_c),
                    })
                    self._dcf_acts.add(("campfire_smith", _snap_act))
                except Exception:
                    pass

        _exec(exec_actions[chosen_idx])
        if _shop_label:
            self.shop_buys.append(_shop_label)
        if ph == "CAMPFIRE":
            if _camp_ctx is not None:
                self.campfire_ctx.append(_camp_ctx)
            try:
                self.campfire_ids.append(int(exec_actions[chosen_idx]))
            except (TypeError, ValueError, IndexError):
                pass
        if ph == "CARD_REWARD":
            self.card_offers += 1
            try:
                if int(exec_actions[chosen_idx]) != 10:
                    self.card_picks += 1
            except (TypeError, ValueError, IndexError):
                pass
        if ph == "TREASURE":
            self.treasure_steps += 1
            try:
                _t_acts = [int(a) for a in exec_actions]
            except (TypeError, ValueError):
                _t_acts = []
            if _t_acts:
                self.chest_offers += 1
            if 1 in _t_acts:
                self.key_offers += 1
                try:
                    if int(exec_actions[chosen_idx]) == 1:
                        self.key_takes += 1
                except (TypeError, ValueError, IndexError):
                    pass
        if ph == "BOSS_RELIC":
            self.boss_relics += 1
            if _relic_offers_now:
                self.boss_relic_offers.extend(_relic_offers_now)
                try:
                    _picked_now = str(_relic_offers_now[int(exec_actions[chosen_idx])])
                    self.boss_relic_picks.append(_picked_now)
                    if _relic_act_now:
                        self.boss_relic_picks_act.append(f"a{_relic_act_now}:{_picked_now}")
                except (TypeError, ValueError, IndexError):
                    pass

    def advance_until_battle_fwd(self, battle_net) -> bool:
        """Advance slot until done OR awaiting batched battle_net forward; returns True if needing fwd."""
        while not self.done:
            if not self.in_battle:
                if self.steps >= self.max_steps:
                    self.done = True
                    return False
                self.steps += 1
                ph = self.env.phase_str()
                floor = self.env.get_current_floor()
                if ph in ("GAME_OVER", "VICTORY"):
                    self.done = True
                    return False
                if (
                    self.train and self.capture_frontier and not self.is_frontier
                    and not self.initial_deck and not self.jump_act4 and not self.jump_act3
                    and floor in (17, 32, 34, 49)
                ):
                    _fkind = {17: "act2_entry", 32: "act2_boss_prep", 34: "act3_entry", 49: "act3_boss_prep"}[int(floor)]
                    if _fkind not in self._captured_kinds and hasattr(self.env, "get_player_loadout"):
                        self._captured_kinds.add(_fkind)
                        _lr, _lmhp, _lhp, _lgold = self.env.get_player_loadout()
                        self.frontier_snapshots.append({
                            "entry_kind": _fkind, "act": 2 if floor <= 33 else 3, "floor": int(floor),
                            "boss_name": str(self.env.get_act_boss_name()) if hasattr(self.env, "get_act_boss_name") else "",
                            "deck": list(self.env.get_master_deck()), "relics": list(_lr),
                            "max_hp": int(_lmhp), "hp": int(_lhp), "gold": int(_lgold),
                            "potions": list(self.env.get_potions()) if hasattr(self.env, "get_potions") else ["", "", "", "", ""],
                            "keys": self.env.has_keys() if hasattr(self.env, "has_keys") else (False, False, False),
                        })
                if ph == "BATTLE":
                    self._begin_battle()
                else:
                    self._run_macro_step(battle_net)
                    continue

            b = self._b
            while self.in_battle:
                if self.env.phase_str() != "BATTLE" or b["battle_steps"] >= 150:
                    if self.env.phase_str() == "BATTLE":
                        self._exit_battle_deadlock(battle_net)
                        return False
                    self.in_battle = False
                    break
                valid_actions = self.env.valid_actions()
                if not valid_actions:
                    if self.env.phase_str() == "BATTLE":
                        self._exit_battle_deadlock(battle_net)
                        return False
                    self.in_battle = False
                    break
                b["battle_steps"] += 1
                obs = self.env.get_battle_obs()
                mask = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
                mask[valid_actions] = 1.0
                if not self.train and b["should_search"]:
                    b["curr_sims"] = _compute_eval_battle_sims(
                        obs, valid_actions, b["floor"], b["is_boss"], b["is_elite"],
                        self.search_scale, eval_sims_cap=b["eval_sims_cap"],
                    )
                if len(valid_actions) == 1:
                    only_aid = valid_actions[0]
                    if self.train:
                        one_hot = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
                        one_hot[only_aid] = 1.0
                        self.battle_traj.append({
                            "obs": obs, "mask": mask, "action": only_aid, "teacher_aid": only_aid,
                            "teacher_dist": one_hot, "is_teacher": b["is_teacher_fight"],
                            "old_log_prob": 0.0, "pred_val": None, "kl_div": 0.0,
                            "sims_used": float(b["curr_sims"]), "curr_hp": self.env.get_current_hp(),
                            "battle_step": b["battle_steps"], "hp_start": b["hp_start"],
                            "is_hard": b["is_hard"], "floor": b["floor"], "win": False,
                        })
                    self._step_battle_action(only_aid, mask, battle_net)
                    continue

                if self.train:
                    if (
                        self.collect_playout
                        and len(b["leaf_pending"]) < 3
                        and (b["battle_steps"] == 1 or b["battle_steps"] % 4 == 1)
                        and hasattr(self.env, "get_battle_leaf_snapshot")
                    ):
                        _snap = self.env.get_battle_leaf_snapshot()
                        if _snap and _snap[0]:
                            b["leaf_pending"].append(_snap)
                    self.pending_obs = obs
                    self.pending_mask = mask
                    self.pending_need_val = True
                    return True

                eff_eval_prior = (
                    (os.environ.get("STSAI_SEARCH_PRIOR", "1") != "0")
                    if self.eval_search_prior is None else bool(self.eval_search_prior)
                )
                if (not b["should_search"]) or eff_eval_prior:
                    self.pending_obs = obs
                    self.pending_mask = mask
                    self.pending_need_val = False
                    self.pending_eff_eval_prior = eff_eval_prior
                    self.pending_should_search = b["should_search"]
                    return True
                mcts_aid, _ = battle_search_decision(
                    self.env, battle_net, b["curr_sims"], None,
                    search_value=self.battle_search_value, run_value_fn=self.run_value_fn,
                    stats=self.search_value_stats, temp=self.search_temp,
                    horizon_turns=self.battle_search_horizon_turns,
                    horizon_steps=self.battle_search_horizon_steps, n_dets=self.battle_search_dets,
                    use_prior=False,
                )
                if 0 <= mcts_aid < BATTLE_ACTION_DIM and mask[mcts_aid] > 0.5:
                    self._step_battle_action(mcts_aid, mask, battle_net)
                    continue
                self.pending_obs = obs
                self.pending_mask = mask
                self.pending_need_val = False
                self.pending_eff_eval_prior = False
                self.pending_should_search = False
                return True
        return False

    def step_after_battle_fwd(self, logits_np, masked_logits, probs, policy_prior, pred_val: float, b_dev, battle_net) -> None:
        b = self._b
        obs = self.pending_obs
        mask = self.pending_mask
        env = self.env
        self.pending_obs = None
        self.pending_mask = None

        if self.train:
            pure_act = int(np.argmax(masked_logits))
            if b["is_teacher_fight"]:
                _p_cands, _p_cands_ex = None, None
                if self._playout_can_collect():
                    try:
                        if hasattr(env, "get_battle_playout_candidates_ex"):
                            _p_cands_ex = env.get_battle_playout_candidates_ex()
                        elif hasattr(env, "get_battle_playout_candidates"):
                            _p_cands = env.get_battle_playout_candidates()
                    except Exception:
                        _p_cands = _p_cands_ex = None
                teacher_aid, teacher_dist = battle_search_decision(
                    env, battle_net, b["curr_sims"], policy_prior,
                    search_value=self.battle_search_value, run_value_fn=self.run_value_fn,
                    stats=self.search_value_stats, temp=self.search_temp,
                    horizon_turns=self.battle_search_horizon_turns,
                    horizon_steps=self.battle_search_horizon_steps, n_dets=self.battle_search_dets,
                    use_prior=b["train_use_prior"],
                )
                if 0 <= teacher_aid < BATTLE_ACTION_DIM and mask[teacher_aid] > 0.5:
                    clean_dist = np.array(teacher_dist, dtype=np.float32) * mask
                    dist_sum = float(clean_dist.sum())
                    clean_dist = (clean_dist / dist_sum) if dist_sum > 1e-6 else (mask / max(1.0, float(mask.sum())))
                    if _p_cands_ex is not None or _p_cands is not None:
                        if _p_cands_ex is not None:
                            _caids, _cflat, _ccards, _cmon, _crelics = _p_cands_ex
                        else:
                            _caids, _cflat = _p_cands
                            _ccards, _cmon, _crelics = None, 0, 0
                        if len(_caids) >= 2 and len(_cflat) == len(_caids) * PLAYOUT_FEAT_DIM:
                            _tp = np.asarray(
                                [float(clean_dist[a]) if 0 <= int(a) < BATTLE_ACTION_DIM else 0.0 for a in _caids],
                                dtype=np.float32,
                            )
                            _tsum = float(_tp.sum())
                            if _tsum > 1e-6:
                                _psamp = {
                                    "feats": np.asarray(_cflat, dtype=np.float32).reshape(len(_caids), PLAYOUT_FEAT_DIM),
                                    "target_probs": _tp / _tsum, "is_late": bool(b["floor"] >= 17),
                                    "is_boss": bool(b["is_boss"]), "is_elite": bool(b["is_elite"]),
                                    "act": int(b["po_act"]), "game_seed": int(self.seed),
                                }
                                if _ccards is not None and len(_ccards) == len(_caids):
                                    _psamp["card_ids"] = list(_ccards)
                                    _psamp["mon_id"] = int(_cmon)
                                    _psamp["relic_mask"] = int(_crelics)
                                self.playout_samples.append(_psamp)
                    self.battle_traj.append({
                        "obs": obs, "mask": mask, "action": teacher_aid,
                        "teacher_aid": teacher_aid, "teacher_dist": clean_dist,
                        "is_teacher": True,
                        "old_log_prob": float(np.log(max(1e-8, float(probs[teacher_aid])))),
                        "pred_val": pred_val,
                        "kl_div": _teacher_kl_div(clean_dist, probs),
                        "sims_used": float(b["curr_sims"]),
                        "curr_hp": env.get_current_hp(),
                        "battle_step": b["battle_steps"], "hp_start": b["hp_start"],
                        "is_hard": b["is_hard"], "floor": b["floor"], "win": False,
                    })
                    action_to_play = teacher_aid
                else:
                    action_to_play = pure_act
            else:
                dagger_triggered = False
                if (
                    b["dagger_prob"] > 0.0 and b["floor"] >= 17
                    and float(np.max(probs * mask)) < 0.55
                    and random.random() < b["dagger_prob"]
                ):
                    _d_sims = max(32, b["curr_sims"] // 2)
                    d_aid, d_dist = battle_search_decision(
                        env, battle_net, _d_sims, policy_prior,
                        search_value=self.battle_search_value, run_value_fn=self.run_value_fn,
                        stats=self.search_value_stats, temp=self.search_temp,
                        horizon_turns=self.battle_search_horizon_turns,
                        horizon_steps=self.battle_search_horizon_steps, n_dets=self.battle_search_dets,
                        use_prior=b["train_use_prior"],
                    )
                    if 0 <= d_aid < BATTLE_ACTION_DIM and mask[d_aid] > 0.5:
                        d_clean = np.array(d_dist, dtype=np.float32) * mask
                        d_sum = float(d_clean.sum())
                        d_clean = (d_clean / d_sum) if d_sum > 1e-6 else (mask / max(1.0, float(mask.sum())))
                        self.battle_traj.append({
                            "obs": obs, "mask": mask, "action": d_aid,
                            "teacher_aid": d_aid, "teacher_dist": d_clean,
                            "is_teacher": True, "is_dagger": True,
                            "old_log_prob": float(np.log(max(1e-8, float(probs[d_aid])))),
                            "pred_val": pred_val, "kl_div": _teacher_kl_div(d_clean, probs),
                            "sims_used": float(_d_sims), "curr_hp": env.get_current_hp(),
                            "battle_step": b["battle_steps"], "hp_start": b["hp_start"],
                            "is_hard": True, "floor": b["floor"], "win": False,
                        })
                        action_to_play = d_aid
                        dagger_triggered = True
                if not dagger_triggered:
                    sampled_act, beh_logp_b = _sample_battle_explore_action(
                        logits_np, probs, mask, temp=self.battle_explore_temp, top_p=self.battle_explore_top_p,
                    )
                    one_hot = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
                    one_hot[sampled_act] = 1.0
                    self.battle_traj.append({
                        "obs": obs, "mask": mask, "action": sampled_act,
                        "teacher_aid": sampled_act, "teacher_dist": one_hot,
                        "is_teacher": False,
                        "old_log_prob": float(np.log(max(1e-8, float(probs[sampled_act])))),
                        "beh_log_prob": float(beh_logp_b),
                        "pred_val": pred_val, "curr_hp": env.get_current_hp(),
                        "battle_step": b["battle_steps"], "hp_start": b["hp_start"],
                        "is_hard": b["is_hard"], "floor": b["floor"], "win": False,
                    })
                    action_to_play = sampled_act
        else:
            action_to_play = None
            if self.pending_should_search:
                mcts_aid, _ = battle_search_decision(
                    env, battle_net, b["curr_sims"], policy_prior,
                    search_value=self.battle_search_value, run_value_fn=self.run_value_fn,
                    stats=self.search_value_stats, temp=self.search_temp,
                    horizon_turns=self.battle_search_horizon_turns,
                    horizon_steps=self.battle_search_horizon_steps, n_dets=self.battle_search_dets,
                    use_prior=self.pending_eff_eval_prior,
                )
                if 0 <= mcts_aid < BATTLE_ACTION_DIM and mask[mcts_aid] > 0.5:
                    action_to_play = mcts_aid
            if action_to_play is None:
                top1 = int(np.argmax(masked_logits))
                action_to_play = top1
                if "lookahead" in self.eval_mode:
                    action_to_play = _eval_bellman_lookahead(env, battle_net, mask, logits_np, top1, b_dev)
        self._step_battle_action(action_to_play, mask, battle_net)

    def finalize(self) -> dict:
        if self.crashed_res is not None:
            return self.crashed_res
        return _finalize_coevolve_result(
            env=self.env, seed=self.seed, train=self.train, initial_deck=self.initial_deck,
            jump_act4=self.jump_act4, jump_act3=self.jump_act3, is_frontier=self.is_frontier,
            start_loadout=self.start_loadout, raw_macro_records=self.raw_macro_records,
            reward_opts=self.reward_opts, macro_critic=self.macro_critic, battle_traj=self.battle_traj,
            combat_summary=self.combat_summary, playout_samples=self.playout_samples,
            leaf_samples=self.leaf_samples, frontier_snapshots=self.frontier_snapshots,
            deck_cf_snapshots=self.deck_cf_snapshots, campfire_ids=self.campfire_ids,
            campfire_ctx=self.campfire_ctx, shop_buys=self.shop_buys,
            elite_diverts=self.elite_diverts, potion_legal_steps=self.potion_legal_steps,
            potion_uses=self.potion_uses, card_offers=self.card_offers, card_picks=self.card_picks,
            treasure_steps=self.treasure_steps, chest_offers=self.chest_offers,
            key_offers=self.key_offers, key_takes=self.key_takes,
            boss_relics=self.boss_relics, boss_relic_picks=self.boss_relic_picks,
            boss_relic_offers=self.boss_relic_offers, boss_relic_picks_act=self.boss_relic_picks_act,
            dec_counts=self.dec_counts, auto_solved=self.auto_solved,
            potion_legal_by_act=self.potion_legal_by_act, potion_uses_by_act=self.potion_uses_by_act,
        )


def _make_crash_result(seed: int, exc: Exception) -> dict:
    print(f"[WORKER ERROR] Game failed on seed {seed}: {exc}", file=sys.stderr)
    traceback.print_exc()
    return {
        "seed": int(seed), "floor": 0, "act": 1, "win": False, "hp": 0, "deck": 0,
        "macro_traj": [], "battle_traj": [], "crashed": True,
        "crash_error": f"{type(exc).__name__}: {exc}",
    }


def _build_worker_train_spec(bt: dict, local_critic, explore_counts: dict) -> dict:
    _rw = bt["ropt_w"]
    return {
        "seed": bt["seed"],
        "mcts_sims": bt["mcts_sims"],
        "train": True,
        "initial_deck": bt["initial_deck"],
        "temp": bt["temp"],
        "teacher_prob": bt["teacher_prob"],
        "teacher_prob_act3": bt["teacher_prob_act3"],
        "jump_act4": bt["jump_act4"],
        "jump_act3": bt["jump_act3"],
        "initial_keys": bt["initial_keys"],
        "loadout": bt["loadout"],
        "reward_opts": bt["reward_opts"],
        "macro_critic": local_critic,
        "explore_mode": str(_rw.get("explore_mode", "legacy")),
        "explore_eps": float(_rw.get("explore_eps", 0.15)),
        "explore_ucb_beta": float(_rw.get("explore_ucb_beta", 0.0)),
        "explore_counts": explore_counts,
        "elite_prob": float(_rw.get("elite_prob", 0.0)),
        "battle_search_value": bt["sv"],
        "run_value_fn": bt["rv_fn"],
        "battle_search_temp": float(_rw.get("battle_search_temp", 0.0)),
        "battle_search_horizon_turns": int(_rw.get("battle_search_horizon_turns", 2)),
        "battle_search_horizon_steps": int(_rw.get("battle_search_horizon_steps", 12)),
        "battle_search_dets": int(_rw.get("battle_search_dets", 3)),
        "dump_final_obs": bt["dump_final"],
        "battle_explore_temp": float(_rw.get("battle_explore_temp", 1.0)),
        "battle_explore_top_p": float(_rw.get("battle_explore_top_p", 1.0)),
        "boss_sims_mult": float(_rw.get("boss_sims_mult", 1.0)),
        "collect_playout": bool(_rw.get("collect_playout", False)),
        "capture_frontier": bool(_rw.get("capture_frontier", False)),
    }


class BatchedGameRunner:
    """Vectorized runner stepping K concurrent RustFullRunEnv instances and batching battle obs per PolicyServer call."""

    @staticmethod
    def run_games(
        game_specs: list[dict],
        macro_net: MacroScorer,
        battle_net: EntityTransformer,
        macro_critic: MacroCritic | None = None,
    ) -> list[dict]:
        if not game_specs:
            return []
        slots: list[_GameSlot] = []
        for idx, spec in enumerate(game_specs):
            try:
                slots.append(_GameSlot(idx, spec, macro_net, macro_critic))
            except Exception as exc:
                slot = _GameSlot.__new__(_GameSlot)
                slot.idx = idx
                slot.seed = int(spec.get("seed", 0))
                slot.done = True
                slot.crashed_res = _make_crash_result(slot.seed, exc)
                slots.append(slot)

        while True:
            need_fwd: list[_GameSlot] = []
            for slot in slots:
                if slot.done:
                    continue
                try:
                    if slot.advance_until_battle_fwd(battle_net):
                        need_fwd.append(slot)
                except Exception as exc:
                    slot.done = True
                    slot.crashed_res = _make_crash_result(slot.seed, exc)
            if not need_fwd:
                if all(s.done for s in slots):
                    break
                continue
            need_val = any(s.pending_need_val for s in need_fwd)
            decoded = _masked_batch_policy_probs(
                battle_net,
                [s.pending_obs for s in need_fwd],
                [s.pending_mask for s in need_fwd],
                need_val=need_val,
            )
            for slot, dec in zip(need_fwd, decoded):
                try:
                    slot.step_after_battle_fwd(*dec, battle_net)
                except Exception as exc:
                    slot.done = True
                    slot.crashed_res = _make_crash_result(slot.seed, exc)
        return [s.finalize() for s in slots]

    @staticmethod
    def run_streaming(
        initial_tasks: list[dict],
        try_pop_task_fn,
        on_result_fn,
        k_envs: int,
        macro_net: MacroScorer,
        battle_net: EntityTransformer,
        macro_critic: MacroCritic,
        explore_counts: dict,
    ):
        """Run up to `k_envs` slots concurrently, refilling finished slots immediately until queue/epoch drains."""
        eff_k = max(1, int(k_envs))
        seeded_idx = 0
        active: list[tuple[dict, _GameSlot]] = []
        refill_allowed = True
        deferred_task = None
        slot_seq = 0

        def _spawn_and_advance(bt: dict) -> tuple[_GameSlot | None, bool]:
            nonlocal slot_seq
            idx = slot_seq
            slot_seq += 1
            spec = _build_worker_train_spec(bt, macro_critic, explore_counts)
            try:
                slot = _GameSlot(idx, spec, macro_net, macro_critic)
                wants = slot.advance_until_battle_fwd(battle_net)
            except Exception as exc:
                on_result_fn(bt, _make_crash_result(bt["seed"], exc))
                return None, False
            if slot.done:
                on_result_fn(bt, slot.finalize())
                return None, False
            return slot, bool(wants)

        while True:
            need_fwd: list[tuple[dict, _GameSlot]] = []
            next_active: list[tuple[dict, _GameSlot]] = []
            for bt, slot in active:
                if slot.done:
                    on_result_fn(bt, slot.finalize())
                    continue
                try:
                    wants = slot.advance_until_battle_fwd(battle_net)
                except Exception as exc:
                    on_result_fn(bt, _make_crash_result(slot.seed, exc))
                    continue
                if slot.done:
                    on_result_fn(bt, slot.finalize())
                    continue
                next_active.append((bt, slot))
                if wants:
                    need_fwd.append((bt, slot))
            active = next_active

            while len(active) < eff_k:
                nxt_bt = None
                if seeded_idx < len(initial_tasks):
                    nxt_bt = initial_tasks[seeded_idx]
                    seeded_idx += 1
                elif refill_allowed:
                    nxt_bt, d_task, stop_refill = try_pop_task_fn()
                    if d_task is not None:
                        deferred_task = d_task
                    if stop_refill:
                        refill_allowed = False
                if nxt_bt is None:
                    break
                slot, wants = _spawn_and_advance(nxt_bt)
                if slot is not None:
                    active.append((nxt_bt, slot))
                    if wants:
                        need_fwd.append((nxt_bt, slot))

            if not active:
                break
            if not need_fwd:
                continue

            need_val = any(s.pending_need_val for _, s in need_fwd)
            decoded = _masked_batch_policy_probs(
                battle_net,
                [s.pending_obs for _, s in need_fwd],
                [s.pending_mask for _, s in need_fwd],
                need_val=need_val,
            )
            for (_bt, slot), dec in zip(need_fwd, decoded):
                try:
                    slot.step_after_battle_fwd(*dec, battle_net)
                except Exception as exc:
                    slot.done = True
                    slot.crashed_res = _make_crash_result(slot.seed, exc)
        return deferred_task


def daemon_worker_coevolve(
    worker_id: int,
    task_queue: mp.Queue,
    result_queue: mp.Queue,
    shared_macro: MacroScorer,
    shared_battle: EntityTransformer,
    shared_version: mp.Value,
    shared_macro_eval: MacroScorer,
    shared_battle_eval: EntityTransformer,
    shared_eval_version: mp.Value,
    weight_lock: mp.Lock,
    stop_event: mp.Event | None = None,
    eval_result_queue: mp.Queue | None = None,
    shared_critic: MacroCritic | None = None,
    policy_addr: str | None = None,
    shared_playout=None,
    shared_playout_version: mp.Value | None = None,
    shared_playout_nnue=None,
    eval_task_queue: mp.Queue | None = None,
    shared_critic_eval: MacroCritic | None = None,
    shared_playout_leaf=None,
    envs_per_worker: int = 1,
):
    """Persistent Daemon Worker (Zero-Disk IPC, Streaming Task Pipeline)."""
    import time

    _t_worker_init0 = time.time()
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    macro_net = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).to("cpu")
    macro_net.eval()
    macro_eval_net = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).to("cpu")
    macro_eval_net.eval()
    if policy_addr:
        _p_host, _p_port = policy_addr.rsplit(":", 1)
        battle_net = RemoteBattleNet((_p_host, int(_p_port)), slot="train")
        battle_eval_net = RemoteBattleNet((_p_host, int(_p_port)), slot="eval")
    else:
        battle_net = EntityTransformer(
            obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4,
        ).to("cpu")
        battle_net.eval()
        battle_eval_net = EntityTransformer(
            obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4,
        ).to("cpu")
        battle_eval_net.eval()
    local_critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).to("cpu")
    local_critic.eval()
    eval_critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).to("cpu")
    eval_critic.eval()
    _worker_init_s = time.time() - _t_worker_init0

    local_train_version = -1
    local_eval_version = -1
    local_playout_version = 0
    _explore_counts: dict = {}

    def _sync_playout_if_needed() -> None:
        nonlocal local_playout_version
        if shared_playout is None or shared_playout_version is None:
            return
        cur_pv = int(shared_playout_version.value)
        if local_playout_version != cur_pv:
            with weight_lock:
                _pw = list(shared_playout[:])
                _pnw = list(shared_playout_nnue[:]) if shared_playout_nnue is not None else None
                _plw = list(shared_playout_leaf[:]) if shared_playout_leaf is not None else None
                local_playout_version = int(shared_playout_version.value)
            _use_leaf = _plw is not None and any(abs(v) > 1e-12 for v in _plw)
            _use_nnue = _pnw is not None and any(abs(v) > 1e-12 for v in _pnw)
            if _use_nnue and hasattr(E, "set_playout_nnue_weights"):
                E.set_playout_nnue_weights(_pw, _pnw, (_plw if _use_leaf else None))
                if not _use_leaf and hasattr(E, "set_leaf_value_weights"):
                    E.set_leaf_value_weights(None)
            else:
                E.set_playout_weights(_pw)
                if hasattr(E, "set_leaf_value_weights"):
                    E.set_leaf_value_weights(_plw if _use_leaf else None)

    k_envs = max(1, int(envs_per_worker or 1))
    deferred_task = None
    while True:
        if stop_event is not None and stop_event.is_set():
            break
        task = None
        if deferred_task is not None:
            task = deferred_task
            deferred_task = None
        if task is None and eval_task_queue is not None:
            try:
                task = eval_task_queue.get_nowait()
            except (queue.Empty, TimeoutError):
                task = None
            except (EOFError, BrokenPipeError, KeyboardInterrupt):
                break
        if task is None:
            try:
                task = task_queue.get(timeout=0.05 if eval_task_queue is not None else 0.2)
            except (queue.Empty, TimeoutError):
                continue
            except (EOFError, BrokenPipeError, KeyboardInterrupt):
                break
        if task is None or task[0] == "STOP" or (stop_event is not None and stop_event.is_set()):
            break

        task_type = task[0]

        if task_type == "TRAIN":
            def _parse_train_task(t):
                _ropt_w = (t[12] if len(t) > 12 else None) or {}
                _jump = t[9] if len(t) > 9 and t[9] is not None else 0
                _jump = int(_jump) if not isinstance(_jump, bool) else (4 if _jump else 0)
                _sv = str(_ropt_w.get("battle_search_value", "rollout") or "rollout")
                _rv_fn = _worker_run_value_fn(str(_ropt_w.get("run_value_path", "") or "")) if _sv == "run_value" else None
                return {
                    "seed": t[1],
                    "mcts_sims": t[2],
                    "asc": t[3],
                    "initial_deck": t[4] if len(t) > 4 else None,
                    "temp": float(t[5]) if len(t) > 5 else 1.0,
                    "teacher_prob": float(t[6]) if len(t) > 6 else 1.0,
                    "task_epoch": int(t[7]) if len(t) > 7 and t[7] is not None else None,
                    "teacher_prob_act3": float(t[8]) if len(t) > 8 and t[8] is not None else 0.45,
                    "jump_act4": (_jump == 4),
                    "jump_act3": (_jump == 3),
                    "initial_keys": t[10] if len(t) > 10 else None,
                    "loadout": t[11] if len(t) > 11 else None,
                    "reward_opts": t[12] if len(t) > 12 else None,
                    "seed_group_id": t[13] if len(t) > 13 else None,
                    "ropt_w": _ropt_w,
                    "sv": _sv,
                    "rv_fn": _rv_fn,
                    "dump_final": bool(_ropt_w.get("dump_final_obs", False)),
                    "boss_os": int(_ropt_w.get("battle_boss_oversample", 1)),
                }

            batch_tasks = [_parse_train_task(task)]
            while len(batch_tasks) < k_envs and (eval_task_queue is None or eval_task_queue.empty()):
                try:
                    nxt = task_queue.get_nowait()
                except (queue.Empty, TimeoutError):
                    break
                except (EOFError, BrokenPipeError, KeyboardInterrupt):
                    nxt = ("STOP",)
                if nxt is None or nxt[0] != "TRAIN":
                    deferred_task = nxt
                    break
                nxt_bt = _parse_train_task(nxt)
                if nxt_bt["task_epoch"] != batch_tasks[0]["task_epoch"]:
                    deferred_task = nxt
                    break
                batch_tasks.append(nxt_bt)

            if local_train_version != shared_version.value:
                with weight_lock:
                    macro_net.load_state_dict(shared_macro.state_dict())
                    if shared_battle is not None:
                        battle_net.load_state_dict(shared_battle.state_dict())
                    if shared_critic is not None:
                        local_critic.load_state_dict(shared_critic.state_dict())
                    local_train_version = shared_version.value
            _sync_playout_if_needed()

            if k_envs > 1:
                _ropt_0 = batch_tasks[0]["ropt_w"]
                globals()["_DUMP_FINAL_OBS"] = bool(_ropt_0.get("dump_final_obs", False))
                globals()["_BOSS_OVERSAMPLE"] = int(_ropt_0.get("battle_boss_oversample", 1))

                def _try_pop_stream_task():
                    if deferred_task is not None or (stop_event is not None and stop_event.is_set()):
                        return None, None, True
                    if eval_task_queue is not None:
                        try:
                            if not eval_task_queue.empty():
                                return None, None, True
                        except Exception:
                            pass
                    try:
                        nxt_raw = task_queue.get_nowait()
                    except (queue.Empty, TimeoutError):
                        return None, None, False
                    except (EOFError, BrokenPipeError, KeyboardInterrupt):
                        return None, ("STOP",), True
                    if nxt_raw is None or nxt_raw[0] != "TRAIN":
                        return None, nxt_raw, True
                    nxt_bt = _parse_train_task(nxt_raw)
                    if nxt_bt["task_epoch"] is not None and int(nxt_bt["task_epoch"]) != int(local_train_version):
                        return None, nxt_raw, True
                    return nxt_bt, None, False

                def _emit_stream_result(bt_item: dict, res: dict) -> None:
                    res["worker_init_s"] = float(_worker_init_s)
                    res["train_version"] = int(local_train_version)
                    res["epoch_mismatch"] = bool(
                        bt_item["task_epoch"] is not None and int(bt_item["task_epoch"]) != int(local_train_version)
                    )
                    res["seed_group_id"] = bt_item["seed_group_id"]
                    res["flat_battle"] = flatten_battle_traj(res.get("battle_traj", []), bt_item["boss_os"])
                    res["battle_traj"] = []
                    result_queue.put(("TRAIN", res))

                stream_deferred = BatchedGameRunner.run_streaming(
                    batch_tasks,
                    _try_pop_stream_task,
                    _emit_stream_result,
                    k_envs=k_envs,
                    macro_net=macro_net,
                    battle_net=battle_net,
                    macro_critic=local_critic,
                    explore_counts=_explore_counts,
                )
                if stream_deferred is not None and deferred_task is None:
                    deferred_task = stream_deferred
                continue

            bt = batch_tasks[0]
            seed = bt["seed"]
            mcts_sims = bt["mcts_sims"]
            asc = bt["asc"]
            initial_deck = bt["initial_deck"]
            temp = bt["temp"]
            teacher_prob = bt["teacher_prob"]
            task_epoch = bt["task_epoch"]
            teacher_prob_act3 = bt["teacher_prob_act3"]
            jump_act4 = bt["jump_act4"]
            jump_act3 = bt["jump_act3"]
            initial_keys = bt["initial_keys"]
            loadout = bt["loadout"]
            reward_opts = bt["reward_opts"]
            seed_group_id = bt["seed_group_id"]

            try:
                _ropt_w = bt["ropt_w"]
                _sv = bt["sv"]
                _rv_fn = bt["rv_fn"]
                _dump_final = bt["dump_final"]
                _boss_os = bt["boss_os"]
                globals()["_DUMP_FINAL_OBS"] = _dump_final
                globals()["_BOSS_OVERSAMPLE"] = _boss_os
                r = play_coevolve_game(
                    seed, macro_net, battle_net,
                    train=True, mcts_sims=mcts_sims, asc=asc,
                    initial_deck=initial_deck, temp=temp, teacher_prob=teacher_prob,
                    teacher_prob_act3=teacher_prob_act3,
                    jump_act4=jump_act4, jump_act3=jump_act3,
                    initial_keys=initial_keys, loadout=loadout, reward_opts=reward_opts,
                    macro_critic=local_critic,
                    explore_mode=str(_ropt_w.get("explore_mode", "legacy")),
                    explore_eps=float(_ropt_w.get("explore_eps", 0.15)),
                    explore_ucb_beta=float(_ropt_w.get("explore_ucb_beta", 0.0)),
                    explore_counts=_explore_counts,
                    elite_prob=float(_ropt_w.get("elite_prob", 0.0)),
                    battle_search_value=_sv, run_value_fn=_rv_fn,
                    battle_search_temp=float(_ropt_w.get("battle_search_temp", 0.0)),
                    battle_search_horizon_turns=int(_ropt_w.get("battle_search_horizon_turns", 2)),
                    battle_search_horizon_steps=int(_ropt_w.get("battle_search_horizon_steps", 12)),
                    battle_search_dets=int(_ropt_w.get("battle_search_dets", 3)),
                    dump_final_obs=_dump_final,
                    battle_explore_temp=float(_ropt_w.get("battle_explore_temp", 1.0)),
                    battle_explore_top_p=float(_ropt_w.get("battle_explore_top_p", 1.0)),
                    boss_sims_mult=float(_ropt_w.get("boss_sims_mult", 1.0)),
                    collect_playout=bool(_ropt_w.get("collect_playout", False)),
                    capture_frontier=bool(_ropt_w.get("capture_frontier", False)),
                )
            except Exception as e:
                print(f"[WORKER ERROR] Game failed on seed {seed}: {e}", file=sys.stderr)
                traceback.print_exc()
                _boss_os = 1
                r = {
                    "seed": seed, "floor": 0, "act": 1,
                    "win": False, "hp": 0, "deck": 0,
                    "macro_traj": [], "battle_traj": [],
                    "crashed": True,
                    "crash_error": "%s: %s" % (type(e).__name__, e),
                }
            r["worker_init_s"] = float(_worker_init_s)
            r["train_version"] = int(local_train_version)
            r["epoch_mismatch"] = bool(task_epoch is not None and int(task_epoch) != int(local_train_version))
            r["seed_group_id"] = seed_group_id
            r["flat_battle"] = flatten_battle_traj(r.get("battle_traj", []), _boss_os)
            r["battle_traj"] = []
            result_queue.put(("TRAIN", r))

        elif task_type == "EVAL":
            _ev = parse_eval_task(task)
            seed = _ev["seed"]
            mcts_sims = _ev["mcts_sims"]
            asc = _ev["asc"]
            tag = _ev["tag"]
            eval_mode = _ev["eval_mode"]
            _eval_bsv = _ev["search_value"]
            _eval_rv_path = _ev["run_value_path"]
            _eval_h_turns = _ev["horizon_turns"]
            _eval_h_steps = _ev["horizon_steps"]
            _eval_dets = _ev["dets"]

            if local_eval_version != shared_eval_version.value:
                with weight_lock:
                    macro_eval_net.load_state_dict(shared_macro_eval.state_dict())
                    if shared_battle_eval is not None:
                        battle_eval_net.load_state_dict(shared_battle_eval.state_dict())
                    _src_ev_c = shared_critic_eval if shared_critic_eval is not None else shared_critic
                    if _src_ev_c is not None:
                        eval_critic.load_state_dict(_src_ev_c.state_dict())
                    local_eval_version = shared_eval_version.value
            _sync_playout_if_needed()

            try:
                _eval_rv_fn = _worker_run_value_fn(_eval_rv_path) if _eval_bsv == "run_value" else None
                r = play_coevolve_game(
                    seed, macro_eval_net, battle_eval_net,
                    macro_critic=eval_critic,
                    train=False, mcts_sims=mcts_sims, asc=asc,
                    eval_mode=eval_mode,
                    battle_search_value=_eval_bsv, run_value_fn=_eval_rv_fn,
                    battle_search_horizon_turns=_eval_h_turns,
                    battle_search_horizon_steps=_eval_h_steps,
                    battle_search_dets=_eval_dets,
                    eval_search_prior=_ev.get("search_prior"),
                )
            except Exception as e:
                print(f"[WORKER ERROR] Eval game failed on seed {seed}: {e}", file=sys.stderr)
                traceback.print_exc()
                r = {
                    "seed": seed, "floor": 0, "act": 1,
                    "win": False, "hp": 0, "deck": 0,
                    "macro_traj": [], "battle_traj": [],
                    "crashed": True,
                    "crash_error": "%s: %s" % (type(e).__name__, e),
                }
            r["macro_traj"] = []
            r["battle_traj"] = []
            r["playout_samples"] = []
            r["leaf_samples"] = []
            r["frontier_snapshots"] = []
            r["deck_cf_snapshots"] = []
            if eval_result_queue is not None:
                eval_result_queue.put(("EVAL", tag, r))
            else:
                result_queue.put(("EVAL", tag, r))


def worker_coevolve(args):
    """Backward-compatible fallback worker function."""
    try:
        seed, w_macro, w_battle, mcts_sims, asc, greedy = args
        macro_net = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
        macro_net.load_state_dict(torch.load(w_macro, map_location="cpu", weights_only=True))
        macro_net.eval()

        battle_net = EntityTransformer(
            obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4,
        )
        battle_net.load_state_dict(torch.load(w_battle, map_location="cpu", weights_only=True))
        battle_net.eval()

        r = play_coevolve_game(seed, macro_net, battle_net, train=not greedy, mcts_sims=mcts_sims, asc=asc)
        if greedy:
            r["macro_traj"] = []
            r["battle_traj"] = []
        else:
            r["flat_battle"] = flatten_battle_traj(r.get("battle_traj", []), _BOSS_OVERSAMPLE)
            r["battle_traj"] = []
        return r
    except Exception as e:
        print(f"[WORKER ERROR] Game failed on seed {args[0] if args else 'unknown'}: {e}", file=sys.stderr)
        traceback.print_exc()
        return {
            "seed": args[0] if args else 0, "floor": 0, "act": 1,
            "win": False, "hp": 0, "deck": 0,
            "macro_traj": [], "battle_traj": [],
        }


_ASYNC_EVAL_SUBSTATE: dict = {}


def _init_eval_subworker(policy_addr: str | None) -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _ASYNC_EVAL_SUBSTATE.clear()
    _ASYNC_EVAL_SUBSTATE["policy_addr"] = policy_addr
    _ASYNC_EVAL_SUBSTATE["ver"] = None
    _ASYNC_EVAL_SUBSTATE["macro_net"] = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).to("cpu").eval()
    _ASYNC_EVAL_SUBSTATE["critic"] = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).to("cpu").eval()
    _ASYNC_EVAL_SUBSTATE["battle_local"] = None
    _ASYNC_EVAL_SUBSTATE["remotes"] = {}


def _run_eval_subworker_task(task: tuple) -> dict:
    (
        seed, mcts_sims, eval_mode, snap_path, snap_ver, eval_slot,
        bsv, rv_path, h_turns, h_steps, dets, eval_search_prior,
    ) = task
    state = _ASYNC_EVAL_SUBSTATE
    if state.get("ver") != snap_ver:
        snap = torch.load(snap_path, map_location="cpu", weights_only=False)
        state["macro_net"].load_state_dict(snap["macro_sd"], strict=False)
        state["macro_net"].eval()
        if snap.get("critic_sd") is not None:
            state["critic"].load_state_dict(snap["critic_sd"], strict=False)
            state["critic"].eval()
        if not state.get("policy_addr") and snap.get("battle_sd") is not None:
            if state.get("battle_local") is None:
                state["battle_local"] = EntityTransformer(
                    obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM,
                    d_model=256, n_heads=4, n_layers=4,
                ).to("cpu")
            state["battle_local"].load_state_dict(snap["battle_sd"], strict=False)
            state["battle_local"].eval()
        pw = snap.get("playout_weights")
        pnn = snap.get("playout_nnue_weights")
        plw = snap.get("playout_leaf_weights")
        _use_leaf = bool(plw) and any(abs(v) > 1e-12 for v in plw)
        _use_nnue = bool(pnn) and any(abs(v) > 1e-12 for v in pnn)
        if pw:
            try:
                if _use_nnue and hasattr(E, "set_playout_nnue_weights"):
                    E.set_playout_nnue_weights(list(pw), list(pnn), (list(plw) if _use_leaf else None))
                    if not _use_leaf and hasattr(E, "set_leaf_value_weights"):
                        E.set_leaf_value_weights(None)
                else:
                    E.set_playout_weights(list(pw))
                    if hasattr(E, "set_leaf_value_weights"):
                        E.set_leaf_value_weights(list(plw) if _use_leaf else None)
            except Exception:
                pass
        elif hasattr(E, "set_leaf_value_weights"):
            try:
                E.set_leaf_value_weights(list(plw) if _use_leaf else None)
            except Exception:
                pass
        state["ver"] = snap_ver

    paddr = state.get("policy_addr")
    if paddr:
        slot_key = str(eval_slot or "eval")
        bn = state["remotes"].get(slot_key)
        if bn is None:
            h, p = paddr.rsplit(":", 1)
            bn = RemoteBattleNet((h, int(p)), slot=slot_key)
            state["remotes"][slot_key] = bn
    else:
        bn = state["battle_local"]

    r = play_coevolve_game(
        int(seed), state["macro_net"], bn,
        macro_critic=state["critic"],
        train=False, mcts_sims=int(mcts_sims), asc=0,
        eval_mode=eval_mode,
        battle_search_value=bsv,
        run_value_fn=_worker_run_value_fn(rv_path) if bsv == "run_value" else None,
        battle_search_horizon_turns=int(h_turns),
        battle_search_horizon_steps=int(h_steps),
        battle_search_dets=int(dets),
        eval_search_prior=eval_search_prior,
    )
    r["macro_traj"] = []
    r["battle_traj"] = []
    r["playout_samples"] = []
    r["frontier_snapshots"] = []
    return r


def async_eval_loop(
    job_queue: mp.Queue,
    out_queue: mp.Queue,
    policy_addr: str | None = None,
    n_threads: int = 6,
    stop_event=None,
) -> None:
    """Background daemon process running non-blocking eval + Stage-1/Stage-2/SWA via ProcessPoolExecutor."""
    from concurrent.futures import ProcessPoolExecutor, wait as futures_wait
    import tempfile
    from slay_next.training.macro_ppo import (
        GATE2_INFERIORITY_MARGIN,
        SEALED_PROMOTION_MARGIN,
        CheckpointSoupAggregator,
        _summarize_eval_batch,
        compute_paired_stats,
        evaluate_stage2_jury_and_swa,
        gate2_decision,
    )
    from slay_next.training.policy_server import PolicyClient

    class _EvalStoppedError(Exception):
        pass

    def _stop_requested() -> bool:
        return bool(stop_event is not None and stop_event.is_set())

    snap_dir = tempfile.TemporaryDirectory(prefix="async_eval_snap_")
    snap_path = os.path.join(snap_dir.name, "eval_snap.pt")
    snap_tmp = snap_path + ".tmp"
    snap_ver = 0

    ctrl_client = None
    if policy_addr:
        try:
            h, p = policy_addr.rsplit(":", 1)
            ctrl_client = PolicyClient((h, int(p)))
        except Exception:
            ctrl_client = None

    soup_agg: CheckpointSoupAggregator | None = None
    soup_k_cur = 0
    ctx = mp.get_context("spawn")
    if getattr(mp.current_process(), "daemon", False):
        raise RuntimeError("async_eval_loop requires daemon=False to spawn ProcessPoolExecutor workers")
    used_process_pool = True
    pool = ProcessPoolExecutor(
        max_workers=max(1, int(n_threads)),
        mp_context=ctx,
        initializer=_init_eval_subworker,
        initargs=(policy_addr,),
    )
    aborted = False
    try:
        while not _stop_requested():
            try:
                job = job_queue.get(timeout=0.25) if stop_event is not None else job_queue.get()
            except queue.Empty:
                continue
            except (EOFError, BrokenPipeError, OSError, KeyboardInterrupt):
                aborted = True
                break
            if job is None or job.get("type") == "STOP" or _stop_requested():
                break

            base_m_sd = job["macro_sd"]
            base_c_sd = job.get("critic_sd")
            base_b_sd = job.get("battle_sd")
            cur_snap = {
                "macro_sd": base_m_sd,
                "critic_sd": base_c_sd,
                "battle_sd": base_b_sd,
                "playout_weights": list(job["playout_weights"]) if job.get("playout_weights") else None,
                "playout_nnue_weights": (
                    list(job["playout_nnue_weights"]) if job.get("playout_nnue_weights") else None
                ),
                "playout_leaf_weights": (
                    list(job["playout_leaf_weights"]) if job.get("playout_leaf_weights") else None
                ),
            }
            active_eval_slot = "eval"

            def _publish_snap() -> int:
                nonlocal snap_ver
                snap_ver += 1
                torch.save(cur_snap, snap_tmp)
                os.replace(snap_tmp, snap_path)
                return snap_ver

            _publish_snap()

            def _run_batch(seeds, mcts_sims, eval_mode, prior_override=None):
                if not seeds or _stop_requested():
                    return []
                ep = job.get("eval_search_prior") if prior_override is None else prior_override
                tasks = [
                    (
                        int(s), int(mcts_sims), eval_mode, snap_path, snap_ver, active_eval_slot,
                        job["bsv"], job["rv_path"], int(job["h_turns"]), int(job["h_steps"]),
                        int(job["dets"]), ep,
                    )
                    for s in seeds
                ]
                futs = [pool.submit(_run_eval_subworker_task, t) for t in tasks]
                if stop_event is None:
                    return [f.result() for f in futs]
                pending = set(futs)
                while pending:
                    if _stop_requested():
                        for f in pending:
                            f.cancel()
                        raise _EvalStoppedError()
                    _, pending = futures_wait(pending, timeout=0.25)
                return [f.result() for f in futs]

            eval_fixed = _run_batch(job["track1_seeds"], 0, job["pure_mode"], prior_override=False)
            eval_caliber = _run_batch(job["caliber_seeds"], job["eval_caliber_sims"], "search")

            stat_fixed = _summarize_eval_batch(eval_fixed)
            avg_fixed = float(stat_fixed["avg_floor"])
            cur_best_fixed = float(job.get("cur_best_fixed", 0.0) or 0.0)
            gate = max(16.5, cur_best_fixed - 2.5) if cur_best_fixed > 0 else 16.5
            passed_gate = (avg_fixed >= gate) or (int(job["done"]) > 0 and int(job["done"]) % 2048 == 0 and avg_fixed >= 15.0)
            eval_dyn = (
                _run_batch(job["dyn_seeds"], job["mcts_sims"], "search")
                if (job.get("dyn_seeds") and passed_gate) else []
            )

            bg_promotion = None
            sealed_seeds = list(job.get("sealed_eval_seeds") or [])
            if sealed_seeds:
                stat_caliber = _summarize_eval_batch(eval_caliber)
                avg_caliber = float(stat_caliber["avg_floor"])
                best_score = float(job.get("best_score", 0.0) or 0.0)
                best_sealed_floor = float(job.get("best_sealed_floor", 0.0) or 0.0)
                best_sealed_win_rate = float(job.get("best_sealed_win_rate", 0.0) or 0.0)
                best_sealed_per_seed = dict(job.get("best_sealed_per_seed") or {})
                best_confirm_floor = float(job.get("best_confirm_floor", 0.0) or 0.0)
                best_confirm_per_seed = dict(job.get("best_confirm_per_seed") or {})
                confirm_seeds = list(job.get("confirm_sealed_seeds") or [])
                promotion_disabled_reason = str(job.get("promotion_disabled_reason") or "")
                swa_k = int(job.get("swa_top_k", 0) or 0)
                if swa_k > 0 and (soup_agg is None or soup_k_cur != swa_k):
                    soup_agg = CheckpointSoupAggregator(max_k=swa_k)
                    soup_k_cur = swa_k
                elif swa_k <= 0:
                    soup_agg = None
                    soup_k_cur = 0

                improved_g1 = (
                    (avg_caliber > best_score)
                    or (best_sealed_floor <= 0.0 and avg_caliber >= 35.0)
                    or (best_sealed_floor > 0.0 and avg_caliber >= (best_sealed_floor - 1.5))
                    or (best_confirm_floor > 0.0 and avg_caliber >= (best_confirm_floor - 1.5))
                )
                if promotion_disabled_reason:
                    improved_g1 = False

                def _bg_run_sealed(seeds: list[int], sims: int) -> dict:
                    ev_s = _run_batch(seeds, sims, "search")
                    st = _summarize_eval_batch(ev_s)
                    try:
                        st["per_seed"] = {int(r["seed"]): int(r["floor"]) for r in ev_s}
                    except Exception:
                        st["per_seed"] = {}
                    return st

                def _bg_swap_eval(m_sd, b_sd, c_sd=None):
                    nonlocal active_eval_slot
                    is_swa_cand = (b_sd is not None and b_sd is not base_b_sd)
                    if policy_addr and b_sd is not None and is_swa_cand and ctrl_client is not None:
                        ctrl_client.update_slot_weights(b_sd, slot="eval_swa")
                        active_eval_slot = "eval_swa"
                    else:
                        active_eval_slot = "eval"
                    cur_snap["macro_sd"] = m_sd if m_sd is not None else base_m_sd
                    cur_snap["critic_sd"] = c_sd if c_sd is not None else base_c_sd
                    cur_snap["battle_sd"] = b_sd if b_sd is not None else base_b_sd
                    _publish_snap()

                def _bg_swap_playout(pw, pnnue, pleaf=None):
                    cur_snap["playout_weights"] = list(pw) if pw is not None else cur_snap["playout_weights"]
                    cur_snap["playout_nnue_weights"] = list(pnnue) if pnnue is not None else None
                    cur_snap["playout_leaf_weights"] = list(pleaf) if pleaf is not None else None
                    _publish_snap()

                if improved_g1:
                    stat_sealed = _bg_run_sealed(sealed_seeds, int(job["eval_caliber_sims"]))
                    avg_sealed = float(stat_sealed["avg_floor"])
                    win_rate_sealed = float(stat_sealed["win_rate"])
                    per_seed = dict(stat_sealed.get("per_seed") or {})
                    paired = compute_paired_stats(per_seed, best_sealed_per_seed)
                    s1_margin = 3.00 if confirm_seeds else GATE2_INFERIORITY_MARGIN
                    if best_sealed_floor <= 0.0:
                        gate2_passed = True
                        gate2_note = None
                    elif paired is not None:
                        gate2_passed, gate2_note = gate2_decision(paired, avg_sealed, best_sealed_floor, margin=s1_margin)
                    else:
                        gate2_passed = avg_sealed >= (best_sealed_floor + SEALED_PROMOTION_MARGIN) or (
                            avg_sealed >= best_sealed_floor and win_rate_sealed > best_sealed_win_rate + 0.02
                        )
                        gate2_note = None
                    s2 = None
                    if gate2_passed and confirm_seeds:
                        ck_p = Path(job["ckdir"]) if job.get("ckdir") else Path(snap_dir.name)
                        s2 = evaluate_stage2_jury_and_swa(
                            stage1_ok=bool(gate2_passed),
                            confirm_seeds=confirm_seeds,
                            best_confirm_floor=best_confirm_floor,
                            best_confirm_per_seed=best_confirm_per_seed,
                            snap_macro_sd=base_m_sd,
                            snap_critic_sd=base_c_sd,
                            snap_battle_sd=base_b_sd,
                            avg_sealed=avg_sealed,
                            current_done=int(job["done"]),
                            eval_caliber_sims=int(job["eval_caliber_sims"]),
                            soup_agg=soup_agg,
                            active_playout_w=cur_snap.get("playout_weights"),
                            ckdir=ck_p,
                            run_sealed_eval_fn=_bg_run_sealed,
                            swap_eval_weights_fn=_bg_swap_eval,
                            active_playout_nnue_w=cur_snap.get("playout_nnue_weights"),
                            active_playout_leaf_w=cur_snap.get("playout_leaf_weights"),
                            swap_playout_fn=_bg_swap_playout,
                        )
                        gate2_passed = bool(s2["gate2_passed"])
                    bg_promotion = {
                        "ran": True,
                        "improved_g1": True,
                        "stat_sealed": stat_sealed,
                        "avg_sealed": avg_sealed,
                        "win_rate_sealed": win_rate_sealed,
                        "per_seed": per_seed,
                        "gate2_note": gate2_note,
                        "gate2_passed": bool(gate2_passed),
                        "s2": s2,
                    }
                else:
                    bg_promotion = {"ran": True, "improved_g1": False}

            out_queue.put({
                "done": job["done"],
                "macro_sd": base_m_sd,
                "critic_sd": base_c_sd,
                "battle_sd": base_b_sd,
                "playout_weights": cur_snap.get("playout_weights"),
                "playout_nnue_weights": cur_snap.get("playout_nnue_weights"),
                "playout_leaf_weights": cur_snap.get("playout_leaf_weights"),
                "track1_seeds": job["track1_seeds"],
                "caliber_seeds": job["caliber_seeds"],
                "eval_fixed": eval_fixed,
                "eval_caliber": eval_caliber,
                "eval_dyn": eval_dyn,
                "bg_promotion": bg_promotion,
            })
    except (_EvalStoppedError, KeyboardInterrupt):
        aborted = True
    finally:
        if ctrl_client is not None:
            try:
                ctrl_client.close()
            except Exception:
                pass
        if aborted or _stop_requested():
            procs = getattr(pool, "_processes", None)
            if isinstance(procs, dict):
                for proc in list(procs.values()):
                    try:
                        if proc.is_alive():
                            proc.terminate()
                    except Exception:
                        pass
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                pool.shutdown(wait=False)
        else:
            pool.shutdown(wait=True)
        try:
            snap_dir.cleanup()
        except Exception:
            pass
