"""Combat trajectory preparation, GAE, data sanitization, and decoupled Track A/B updates."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from slay_next.training.macro_features import BATTLE_ACTION_DIM, BATTLE_OBS_DIM, BOSS_FLOORS
from slay_next.training.muon import guarded_opt_step

_BOSS_OVERSAMPLE = 1

DEFAULT_BATTLE_DATA_FIELDS = (
    "obs", "mask", "target_pi", "target_val", "target_win", "target_hp_delta", "target_dmg",
)


def align_battle_obs_dim(obs, target_obs_dim: int) -> np.ndarray:
    """Pad or truncate a single battle observation vector to `target_obs_dim`."""
    o = np.asarray(obs, dtype=np.float32)
    if len(o) < target_obs_dim:
        pad = np.zeros(target_obs_dim, dtype=np.float32)
        pad[:len(o)] = o
        return pad
    if len(o) > target_obs_dim:
        return o[:target_obs_dim]
    return o


def align_battle_obs_matrix(obs_2d: np.ndarray, target_obs_dim: int) -> np.ndarray:
    """Pad or slice a 2D `(N, D)` combat obs batch in one contiguous operation."""
    arr = np.asarray(obs_2d, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    d = int(arr.shape[1])
    if d == target_obs_dim:
        return arr
    if d < target_obs_dim:
        out = np.zeros((arr.shape[0], target_obs_dim), dtype=np.float32)
        out[:, :d] = arr
        return out
    return arr[:, :target_obs_dim]


class BattleReplayRingBuffer:
    """Contiguous NumPy PER ring buffer eliminating per-step dict allocation and copy overhead."""

    def __init__(self, capacity: int = 25000, obs_dim: int = BATTLE_OBS_DIM,
                 action_dim: int = BATTLE_ACTION_DIM, seed: int = 42):
        cap = max(1, int(capacity))
        self.capacity = cap
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.obs = np.empty((cap, self.obs_dim), dtype=np.float32)
        self.mask = np.empty((cap, self.action_dim), dtype=np.float32)
        self.action = np.empty(cap, dtype=np.int64)
        self.old_log_prob = np.empty(cap, dtype=np.float32)
        self.target_pi = np.empty((cap, self.action_dim), dtype=np.float32)
        self.target_val = np.empty(cap, dtype=np.float32)
        self.target_win = np.empty(cap, dtype=np.float32)
        self.target_hp_delta = np.empty(cap, dtype=np.float32)
        self.target_dmg = np.empty(cap, dtype=np.float32)
        self.priority = np.empty(cap, dtype=np.float32)
        self.pred_val = np.zeros(cap, dtype=np.float32)
        self.kl_div = np.zeros(cap, dtype=np.float32)
        self.sims_used = np.full(cap, 50.0, dtype=np.float32)
        self.birth_game = np.zeros(cap, dtype=np.int32)
        self.is_cf = np.zeros(cap, dtype=np.uint8)
        self._size = 0
        self._write_pos = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def _write_slice(self, dest_slice: slice, src_slice: slice,
                     obs, mask, action, old_log_prob, target_pi, target_val,
                     target_win, target_hp_delta, target_dmg, priority,
                     birth_game_arr, is_cf_val: int,
                     pred_val=None, kl_div=None, sims_used=None) -> None:
        self.obs[dest_slice] = obs[src_slice]
        self.mask[dest_slice] = mask[src_slice]
        self.action[dest_slice] = action[src_slice]
        self.old_log_prob[dest_slice] = old_log_prob[src_slice]
        self.target_pi[dest_slice] = target_pi[src_slice]
        self.target_val[dest_slice] = target_val[src_slice]
        self.target_win[dest_slice] = target_win[src_slice]
        self.target_hp_delta[dest_slice] = target_hp_delta[src_slice]
        self.target_dmg[dest_slice] = target_dmg[src_slice]
        self.priority[dest_slice] = priority[src_slice]
        self.pred_val[dest_slice] = target_val[src_slice] if pred_val is None else pred_val[src_slice]
        self.kl_div[dest_slice] = 0.0 if kl_div is None else kl_div[src_slice]
        self.sims_used[dest_slice] = 50.0 if sims_used is None else sims_used[src_slice]
        self.birth_game[dest_slice] = birth_game_arr[src_slice]
        self.is_cf[dest_slice] = is_cf_val

    def append_batch(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        action: np.ndarray,
        old_log_prob: np.ndarray,
        target_pi: np.ndarray,
        target_val: np.ndarray,
        target_win: np.ndarray,
        target_hp_delta: np.ndarray,
        target_dmg: np.ndarray,
        priority: np.ndarray,
        birth_game: int | np.ndarray = 0,
        is_cf: bool = False,
        pred_val: np.ndarray | None = None,
        kl_div: np.ndarray | None = None,
        sims_used: np.ndarray | None = None,
    ) -> int:
        n = int(len(obs))
        if n <= 0:
            return 0
        obs = align_battle_obs_matrix(obs, self.obs_dim)
        obs, mask, target_pi, target_val, target_win, target_hp_delta, target_dmg, _ = sanitize_battle_arrays(
            obs, mask, target_pi, target_val, target_win, target_hp_delta, target_dmg,
        )
        act_a = np.asarray(action, dtype=np.int64)
        olp_a = np.nan_to_num(np.asarray(old_log_prob, dtype=np.float32), nan=0.0, posinf=0.0, neginf=-10.0)
        pri_a = np.maximum(0.1, np.nan_to_num(np.asarray(priority, dtype=np.float32), nan=1.0, posinf=10.0, neginf=0.1))
        pv_a = (
            target_val
            if pred_val is None
            else np.nan_to_num(np.asarray(pred_val, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        )
        kl_a = (
            np.zeros(n, dtype=np.float32)
            if kl_div is None
            else np.maximum(0.0, np.nan_to_num(np.asarray(kl_div, dtype=np.float32), nan=0.0, posinf=10.0, neginf=0.0))
        )
        su_a = (
            np.full(n, 50.0, dtype=np.float32)
            if sims_used is None
            else np.maximum(1.0, np.nan_to_num(np.asarray(sims_used, dtype=np.float32), nan=50.0, posinf=1000.0, neginf=1.0))
        )
        if isinstance(birth_game, np.ndarray):
            bg_a = birth_game.astype(np.int32, copy=False)
        else:
            bg_a = np.full(n, int(birth_game), dtype=np.int32)
        cf_val = 1 if is_cf else 0

        if n >= self.capacity:
            tail = slice(n - self.capacity, n)
            self._write_slice(
                slice(0, self.capacity), tail,
                obs, mask, act_a, olp_a, target_pi, target_val, target_win,
                target_hp_delta, target_dmg, pri_a, bg_a, cf_val,
                pred_val=pv_a, kl_div=kl_a, sims_used=su_a,
            )
            self._size = self.capacity
            self._write_pos = 0
            return self.capacity

        first = min(n, self.capacity - self._write_pos)
        self._write_slice(
            slice(self._write_pos, self._write_pos + first), slice(0, first),
            obs, mask, act_a, olp_a, target_pi, target_val, target_win,
            target_hp_delta, target_dmg, pri_a, bg_a, cf_val,
            pred_val=pv_a, kl_div=kl_a, sims_used=su_a,
        )
        rem = n - first
        if rem > 0:
            self._write_slice(
                slice(0, rem), slice(first, n),
                obs, mask, act_a, olp_a, target_pi, target_val, target_win,
                target_hp_delta, target_dmg, pri_a, bg_a, cf_val,
                pred_val=pv_a, kl_div=kl_a, sims_used=su_a,
            )
        self._write_pos = (self._write_pos + n) % self.capacity
        self._size = min(self.capacity, self._size + n)
        return n

    def append_dicts(self, items: list[dict], birth_game: int = 0,
                     is_cf: bool = False, priority_override: float | None = None) -> int:
        if not items:
            return 0
        obs_l, mask_l, act_l, olp_l, pi_l, val_l, win_l, hpd_l, dmg_l, pri_l = (
            [], [], [], [], [], [], [], [], [], [],
        )
        pv_l, kl_l, su_l = [], [], []
        for s in items:
            o = align_battle_obs_dim(s["obs"], self.obs_dim)
            obs_l.append(o)
            mask_l.append(np.asarray(s["mask"], dtype=np.float32))
            act_l.append(int(s.get("action", s.get("teacher_aid", 0))))
            olp_l.append(float(s.get("old_log_prob", 0.0)))
            pi_l.append(np.asarray(s.get("target_pi", s.get("teacher_dist")), dtype=np.float32))
            v = float(s["target_val"])
            val_l.append(v)
            win_l.append(float(s.get("target_win", 1.0 if v > -1.0 else 0.0)))
            hpd_l.append(float(s.get("target_hp_delta", 0.0)))
            dmg_l.append(float(s.get("target_dmg", 0.0)))
            pri_l.append(float(priority_override if priority_override is not None else s.get("priority", 1.0)))
            pv_raw = s.get("pred_val")
            pv_l.append(float(v if pv_raw is None else pv_raw))
            kl_l.append(float(s.get("kl_div", 0.0)))
            su_l.append(float(s.get("sims_used", 50.0)))
        return self.append_batch(
            np.asarray(obs_l, dtype=np.float32),
            np.asarray(mask_l, dtype=np.float32),
            np.asarray(act_l, dtype=np.int64),
            np.asarray(olp_l, dtype=np.float32),
            np.asarray(pi_l, dtype=np.float32),
            np.asarray(val_l, dtype=np.float32),
            np.asarray(win_l, dtype=np.float32),
            np.asarray(hpd_l, dtype=np.float32),
            np.asarray(dmg_l, dtype=np.float32),
            np.asarray(pri_l, dtype=np.float32),
            birth_game=birth_game,
            is_cf=is_cf,
            pred_val=np.asarray(pv_l, dtype=np.float32),
            kl_div=np.asarray(kl_l, dtype=np.float32),
            sims_used=np.asarray(su_l, dtype=np.float32),
        )

    def sample_batch(self, n: int, current_game: int = 0,
                     age_halflife: float = 0.0, target_obs_dim: int | None = None) -> dict | None:
        if self._size <= 0 or n <= 0:
            return None
        w = self.priority[: self._size].astype(np.float64, copy=True)
        if age_halflife > 0.0 and current_game > 0:
            ages = np.maximum(0.0, float(current_game) - self.birth_game[: self._size].astype(np.float64))
            w *= np.exp2(-ages / float(age_halflife))
        probs = np.power(np.maximum(1e-8, w), 0.6)
        prob_sum = float(probs.sum())
        if prob_sum > 1e-12 and np.isfinite(prob_sum):
            probs /= prob_sum
        else:
            probs = np.full(self._size, 1.0 / self._size, dtype=np.float64)
        idx = self._rng.choice(self._size, size=n, replace=(self._size < n), p=probs)
        p_sel = np.maximum(1e-12, probs[idx])
        is_w = np.power(float(self._size) * p_sel, -0.4)
        max_w = float(is_w.max()) if is_w.size else 1.0
        is_w = (is_w / max(1e-8, max_w)).astype(np.float32)
        obs_out = self.obs[idx]
        if target_obs_dim is not None and int(target_obs_dim) != self.obs_dim:
            obs_out = align_battle_obs_matrix(obs_out, int(target_obs_dim))
        return {
            "obs": obs_out,
            "mask": self.mask[idx],
            "action": self.action[idx],
            "old_log_prob": self.old_log_prob[idx],
            "target_pi": self.target_pi[idx],
            "target_val": self.target_val[idx],
            "target_win": self.target_win[idx],
            "target_hp_delta": self.target_hp_delta[idx],
            "target_dmg": self.target_dmg[idx],
            "pred_val": self.pred_val[idx],
            "kl_div": self.kl_div[idx],
            "sims_used": self.sims_used[idx],
            "is_weight": is_w,
        }

    def state_dict(self) -> dict:
        n = self._size
        return {
            "_ring_v1": True,
            "capacity": self.capacity,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "size": n,
            "write_pos": self._write_pos,
            "obs": self.obs[:n].copy(),
            "mask": self.mask[:n].copy(),
            "action": self.action[:n].copy(),
            "old_log_prob": self.old_log_prob[:n].copy(),
            "target_pi": self.target_pi[:n].copy(),
            "target_val": self.target_val[:n].copy(),
            "target_win": self.target_win[:n].copy(),
            "target_hp_delta": self.target_hp_delta[:n].copy(),
            "target_dmg": self.target_dmg[:n].copy(),
            "priority": self.priority[:n].copy(),
            "pred_val": self.pred_val[:n].copy(),
            "kl_div": self.kl_div[:n].copy(),
            "sims_used": self.sims_used[:n].copy(),
            "birth_game": self.birth_game[:n].copy(),
            "is_cf": self.is_cf[:n].copy(),
        }

    def load_state_dict(self, raw) -> int:
        if isinstance(raw, dict) and raw.get("_ring_v1"):
            n = int(raw.get("size", 0))
            if n <= 0:
                self._size = 0
                self._write_pos = 0
                return 0
            obs = align_battle_obs_matrix(raw["obs"][:n], self.obs_dim)
            keep = min(n, self.capacity)
            start = n - keep
            sl_src = slice(start, n)
            sl_dst = slice(0, keep)
            self._write_slice(
                sl_dst, sl_src,
                obs, raw["mask"], raw["action"], raw["old_log_prob"],
                raw["target_pi"], raw["target_val"], raw["target_win"],
                raw["target_hp_delta"], raw["target_dmg"], raw["priority"],
                raw.get("birth_game", np.zeros(n, dtype=np.int32)), 0,
                pred_val=raw.get("pred_val"),
                kl_div=raw.get("kl_div"),
                sims_used=raw.get("sims_used"),
            )
            if "is_cf" in raw:
                self.is_cf[sl_dst] = raw["is_cf"][sl_src]
            self._size = keep
            self._write_pos = int(raw.get("write_pos", keep % self.capacity)) % self.capacity if n <= self.capacity else 0
            return keep
        if isinstance(raw, (list, tuple, deque)):
            return self.append_dicts(list(raw), birth_game=0, is_cf=False)
        return 0


def sanitize_battle_arrays(obs, mask, target_pi, target_val, target_win,
                           target_hp_delta, target_dmg):
    """Repair non-finite battle training data and clamp [0, 1] BCE targets."""
    arrays = [obs, mask, target_pi, target_val, target_win, target_hp_delta, target_dmg]
    parts = []
    out = []
    for name, arr in zip(DEFAULT_BATTLE_DATA_FIELDS, arrays):
        a = np.asarray(arr, dtype=np.float32)
        finite = np.isfinite(a)
        n_bad = int(a.size - int(finite.sum()))
        if n_bad:
            peak = float(np.max(np.abs(np.where(finite, a, 0.0)))) if a.size else 0.0
            parts.append("%s: %d/%d non-finite (peak finite |x|=%.3g)" % (name, n_bad, a.size, peak))
            a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        if name in ("target_pi", "target_win") and a.size:
            lo = float(a.min())
            hi = float(a.max())
            if lo < 0.0 or hi > 1.0:
                parts.append("%s: range [%.3g, %.3g] clamped to [0, 1]" % (name, lo, hi))
                a = np.clip(a, 0.0, 1.0)
        out.append(a)
    return (*out, "; ".join(parts))


def compute_battle_gae(
    battle_slice: list[dict],
    gamma: float = 0.99,
    lam: float = 0.95,
) -> None:
    """Compute per-fight GAE advantages and TD(lambda) targets in-place."""
    gae = 0.0
    next_val = 0.0
    running_ret = 0.0
    next_is_teacher = False
    for item in reversed(battle_slice):
        curr_is_teacher = bool(item.get("is_teacher", False))
        if (not curr_is_teacher) and next_is_teacher:
            gae = 0.0
        r_step = float(item.get("step_reward", 0.0))
        pred_v = float(item.get("pred_val", 0.0))
        if not np.isfinite(pred_v):
            pred_v = 0.0
        delta = r_step + gamma * next_val - pred_v
        gae = delta + gamma * lam * gae
        next_val = pred_v
        next_is_teacher = curr_is_teacher
        running_ret = r_step + gamma * running_ret
        item["gae_adv"] = float(gae)
        item["target_val"] = float(gae + pred_v)
        item["future_reward"] = float(running_ret)


def flatten_battle_traj(battle_traj: list[dict], boss_oversample: int = 1) -> dict | None:
    """Flatten battle trajectory into contiguous numpy arrays for zero-copy IPC."""
    if not battle_traj:
        return None
    valid = []
    for s in battle_traj:
        act = s.get("action", s.get("teacher_aid", -1))
        if not (0 <= act < BATTLE_ACTION_DIM and s["mask"][act] > 0.5):
            continue
        if s["mask"].sum() <= 1.05 and random.random() < 0.80:
            continue
        valid.append(s)
    if boss_oversample > 1:
        extra = [s for s in valid if int(s.get("floor", -1)) in BOSS_FLOORS]
        for _ in range(boss_oversample - 1):
            valid.extend(extra)

    if not valid:
        return None

    obs_list = [s["obs"] for s in valid]
    mask_list = [s["mask"] for s in valid]
    action_list = [int(s.get("action", s.get("teacher_aid", 0))) for s in valid]
    is_teacher_list = [1.0 if s.get("is_teacher", True) else 0.0 for s in valid]
    old_log_prob_list = [float(s.get("old_log_prob", 0.0)) for s in valid]
    beh_log_prob_list = [float(s.get("beh_log_prob", s.get("old_log_prob", 0.0))) for s in valid]

    target_pi_list = []
    for s in valid:
        m = s["mask"]
        if "teacher_dist" in s and s["teacher_dist"] is not None:
            clean_pi = np.array(s["teacher_dist"], dtype=np.float32) * m
            pi_sum = float(clean_pi.sum())
            if pi_sum > 1e-6:
                clean_pi /= pi_sum
            else:
                clean_pi = m / max(1.0, float(m.sum()))
            target_pi_list.append(clean_pi)
        else:
            one_hot = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
            act = s.get("action", s.get("teacher_aid", -1))
            if 0 <= act < BATTLE_ACTION_DIM and m[act] > 0.5:
                one_hot[act] = 1.0
            else:
                one_hot = m / max(1.0, float(m.sum()))
            target_pi_list.append(one_hot)

    target_val_list = []
    gae_adv_list = []
    for s in valid:
        if "target_val" in s:
            tv = float(s["target_val"])
        elif "future_reward" in s:
            tv = float(s["future_reward"])
        elif "step_reward" in s:
            tv = float(s["step_reward"])
        else:
            hp_lost = float(s.get("hp_lost", 0.0))
            win = bool(s.get("win", False))
            tv = -hp_lost if not win else 0.0
        target_val_list.append(tv)
        gae_adv_list.append(float(s.get("gae_adv", tv)))

    target_win_list = [1.0 if s.get("win", False) else 0.0 for s in valid]
    target_hp_delta_list = [float(s.get("target_hp_delta", 0.0)) for s in valid]
    target_dmg_list = [float(s.get("target_dmg", 0.0)) for s in valid]
    pred_val_list = [float(tv if s.get("pred_val") is None else s["pred_val"]) for s, tv in zip(valid, target_val_list)]
    kl_div_list = [max(0.0, float(s.get("kl_div", 0.0))) for s in valid]
    sims_used_list = [max(1.0, float(s.get("sims_used", 50.0))) for s in valid]
    is_hard_list = [bool(s.get("is_hard", False)) for s in valid]

    return {
        "n": len(valid),
        "obs": np.ascontiguousarray(obs_list, dtype=np.float32),
        "mask": np.ascontiguousarray(mask_list, dtype=np.float32),
        "action": np.ascontiguousarray(action_list, dtype=np.int64),
        "is_teacher": np.ascontiguousarray(is_teacher_list, dtype=np.float32),
        "old_log_prob": np.ascontiguousarray(old_log_prob_list, dtype=np.float32),
        "beh_log_prob": np.ascontiguousarray(beh_log_prob_list, dtype=np.float32),
        "target_pi": np.ascontiguousarray(target_pi_list, dtype=np.float32),
        "target_val": np.ascontiguousarray(target_val_list, dtype=np.float32),
        "gae_adv": np.ascontiguousarray(gae_adv_list, dtype=np.float32),
        "target_win": np.ascontiguousarray(target_win_list, dtype=np.float32),
        "target_hp_delta": np.ascontiguousarray(target_hp_delta_list, dtype=np.float32),
        "target_dmg": np.ascontiguousarray(target_dmg_list, dtype=np.float32),
        "pred_val": np.ascontiguousarray(pred_val_list, dtype=np.float32),
        "kl_div": np.ascontiguousarray(kl_div_list, dtype=np.float32),
        "sims_used": np.ascontiguousarray(sims_used_list, dtype=np.float32),
        "is_hard": np.ascontiguousarray(is_hard_list, dtype=bool),
    }


def extract_flat_batch(results: list[dict], boss_oversample: int | None = None):
    """Extract contiguous numpy arrays from batch rollout results."""
    eff_oversample = _BOSS_OVERSAMPLE if boss_oversample is None else int(boss_oversample)
    batch_obs, batch_mask, batch_action = [], [], []
    batch_is_teacher, batch_old_log_prob, batch_beh_log_prob = [], [], []
    batch_target_pi, batch_target_val, batch_gae_adv = [], [], []
    batch_target_win, batch_target_hp_delta, batch_target_dmg = [], [], []
    batch_pred_val, batch_kl_div, batch_sims_used = [], [], []
    batch_is_hard = []

    for r in results:
        fb = r.get("flat_battle")
        if fb is None and r.get("battle_traj"):
            fb = flatten_battle_traj(r["battle_traj"], eff_oversample)
        if fb is not None and fb.get("n", 0) > 0:
            n = fb["n"]
            batch_obs.append(fb["obs"])
            batch_mask.append(fb["mask"])
            batch_action.append(fb.get("action", np.zeros(n, dtype=np.int64)))
            batch_is_teacher.append(fb.get("is_teacher", np.ones(n, dtype=np.float32)))
            olp_arr = fb.get("old_log_prob", np.zeros(n, dtype=np.float32))
            batch_old_log_prob.append(olp_arr)
            batch_beh_log_prob.append(fb.get("beh_log_prob", olp_arr))
            batch_target_pi.append(fb["target_pi"])
            batch_target_val.append(fb["target_val"])
            batch_gae_adv.append(fb.get("gae_adv", fb["target_val"]))
            batch_target_win.append(fb.get("target_win", np.zeros(n, dtype=np.float32)))
            batch_target_hp_delta.append(fb.get("target_hp_delta", np.zeros(n, dtype=np.float32)))
            batch_target_dmg.append(fb.get("target_dmg", np.zeros(n, dtype=np.float32)))
            batch_pred_val.append(fb.get("pred_val", fb["target_val"]))
            batch_kl_div.append(fb.get("kl_div", np.zeros(n, dtype=np.float32)))
            batch_sims_used.append(fb.get("sims_used", np.full(n, 50.0, dtype=np.float32)))
            batch_is_hard.append(fb["is_hard"])

    if not batch_obs:
        return None

    return {
        "obs": np.concatenate(batch_obs, axis=0),
        "mask": np.concatenate(batch_mask, axis=0),
        "action": np.concatenate(batch_action, axis=0),
        "is_teacher": np.concatenate(batch_is_teacher, axis=0),
        "old_log_prob": np.concatenate(batch_old_log_prob, axis=0),
        "beh_log_prob": np.concatenate(batch_beh_log_prob, axis=0),
        "target_pi": np.concatenate(batch_target_pi, axis=0),
        "target_val": np.concatenate(batch_target_val, axis=0),
        "gae_adv": np.concatenate(batch_gae_adv, axis=0),
        "target_win": np.concatenate(batch_target_win, axis=0),
        "target_hp_delta": np.concatenate(batch_target_hp_delta, axis=0),
        "target_dmg": np.concatenate(batch_target_dmg, axis=0),
        "pred_val": np.concatenate(batch_pred_val, axis=0),
        "kl_div": np.concatenate(batch_kl_div, axis=0),
        "sims_used": np.concatenate(batch_sims_used, axis=0),
        "is_hard": np.concatenate(batch_is_hard, axis=0),
    }


def _run_battle_track(
    battle_net,
    opt_battle,
    device: torch.device,
    amp_dtype,
    use_amp: bool,
    battle_batch_size: int,
    t_obs, t_mask, t_act, t_olp, t_pi, t_val, t_adv,
    t_win, t_hpd, t_dmg, mode: str, n_epochs: int,
    target_kl: float = 0.0,
    diag_out: dict | None = None,
    value_loss_mode: str = "mse",
    t_beh=None,
    t_is_w=None,
    t_distill_w=None,
    t_old_val=None,
    value_clip: float = 0.0,
    grad_accum: int = 1,
    entropy_coef: float = 0.01,
    hl_detach: bool = False,
    max_grad_norm: float = 1.0,
) -> tuple[float, int, float]:
    n_s = len(t_obs)
    if n_s == 0 or n_epochs <= 0:
        return 0.0, 0, 0.0
    (t_obs, t_mask, t_pi, t_val, t_win, t_hpd, t_dmg, _b_rep) = sanitize_battle_arrays(
        t_obs, t_mask, t_pi, t_val, t_win, t_hpd, t_dmg)
    t_act_raw = np.asarray(t_act, dtype=np.int64)
    oob_act = int(((t_act_raw < 0) | (t_act_raw >= BATTLE_ACTION_DIM)).sum())
    if oob_act:
        _b_rep = (f"{_b_rep}; " if _b_rep else "") + f"action: {oob_act}/{len(t_act_raw)} out-of-range clamped to [0, {BATTLE_ACTION_DIM - 1}]"
    if _b_rep:
        print(f"[BATTLE-DATA][WARN][{mode}] {_b_rep}", flush=True)
    t_act = np.clip(t_act_raw, 0, BATTLE_ACTION_DIM - 1)
    t_olp = np.nan_to_num(np.asarray(t_olp, dtype=np.float32), nan=0.0, posinf=0.0, neginf=-10.0)
    t_beh_arr = (
        t_olp
        if t_beh is None
        else np.nan_to_num(np.asarray(t_beh, dtype=np.float32), nan=0.0, posinf=0.0, neginf=-10.0)
    )
    t_isw_arr = (
        np.ones(n_s, dtype=np.float32)
        if t_is_w is None
        else np.clip(np.nan_to_num(np.asarray(t_is_w, dtype=np.float32), nan=1.0, posinf=1.0, neginf=1.0), 0.0, 10.0)
    )
    t_dw_arr = (
        np.ones(n_s, dtype=np.float32)
        if t_distill_w is None
        else np.clip(np.nan_to_num(np.asarray(t_distill_w, dtype=np.float32), nan=1.0, posinf=4.0, neginf=0.25), 0.1, 4.0)
    )
    t_ov_arr = (
        np.asarray(t_val, dtype=np.float32)
        if t_old_val is None
        else np.nan_to_num(np.asarray(t_old_val, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    )
    t_adv = np.nan_to_num(np.asarray(t_adv, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    mb_sz = max(16, min(battle_batch_size, n_s))

    if device.type == "cuda":
        obs_d = torch.from_numpy(np.ascontiguousarray(t_obs)).to(device)
        mask_d = torch.from_numpy(np.ascontiguousarray(t_mask)).to(device)
        act_d = torch.from_numpy(np.ascontiguousarray(t_act)).to(device)
        olp_d = torch.from_numpy(np.ascontiguousarray(t_olp)).to(device)
        beh_d = torch.from_numpy(np.ascontiguousarray(t_beh_arr)).to(device)
        isw_d = torch.from_numpy(np.ascontiguousarray(t_isw_arr)).to(device)
        dw_d = torch.from_numpy(np.ascontiguousarray(t_dw_arr)).to(device)
        ov_d = torch.from_numpy(np.ascontiguousarray(t_ov_arr)).to(device)
        tpi_d = torch.from_numpy(np.ascontiguousarray(t_pi)).to(device)
        tval_d = torch.from_numpy(np.ascontiguousarray(t_val)).to(device)
        adv_d = torch.from_numpy(np.ascontiguousarray(t_adv)).to(device)
        twin_d = torch.from_numpy(np.ascontiguousarray(t_win)).to(device)
        thpd_d = torch.from_numpy(np.ascontiguousarray(t_hpd)).to(device)
        tdmg_d = torch.from_numpy(np.ascontiguousarray(t_dmg)).to(device)
    else:
        obs_d = mask_d = act_d = olp_d = beh_d = isw_d = dw_d = ov_d = tpi_d = tval_d = adv_d = twin_d = thpd_d = tdmg_d = None

    scaler = (
        torch.amp.GradScaler("cuda", enabled=True)
        if (use_amp and amp_dtype == torch.float16 and device.type == "cuda")
        else None
    )

    t_st = time.time()
    acc_l_t = torch.zeros((), device=device, dtype=torch.float32)
    steps = 0
    opt_steps = 0
    skipped_nonfinite = 0
    last_grad_norm = 0.0
    epochs_ran = 0
    last_epoch_kl = 0.0
    last_val_var_res = 0.0
    last_val_var_tgt = 0.0
    last_vwin_correct = 0.0
    last_n = 0
    eff_accum = max(1, int(grad_accum))
    use_hl_detach = bool(hl_detach)
    mb_ranges = list(range(0, n_s, mb_sz))
    n_mb = len(mb_ranges)
    for ep_i in range(n_epochs):
        if ep_i > 0 and mode == "ppo" and target_kl > 0.0 and last_epoch_kl > 1.5 * float(target_kl):
            break
        epochs_ran += 1
        ep_kl_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        ep_mb_n = 0
        res_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        tgt_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        vwin_ok_t = torch.zeros((), device=device, dtype=torch.float32)
        last_n = 0
        perm = torch.randperm(n_s, device=device) if obs_d is not None else np.random.permutation(n_s)
        for mb_i, s_i in enumerate(mb_ranges):
            group_idx = mb_i // eff_accum
            group_end = min(n_mb, (group_idx + 1) * eff_accum)
            cur_accum = max(1, group_end - group_idx * eff_accum)
            if (mb_i % eff_accum) == 0:
                opt_battle.zero_grad(set_to_none=True)
            mb_idx = perm[s_i:s_i + mb_sz]
            if len(mb_idx) == 0:
                if (mb_i + 1) == group_end:
                    gnorm, skipped = guarded_opt_step(battle_net, opt_battle, max_norm=max_grad_norm, scaler=scaler)
                    last_grad_norm = float(gnorm)
                    if skipped:
                        skipped_nonfinite += 1
                    else:
                        opt_steps += 1
                continue
            if obs_d is not None:
                obs_b, mask_b, act_b, olp_b = obs_d[mb_idx], mask_d[mb_idx], act_d[mb_idx], olp_d[mb_idx]
                beh_b, isw_b, dw_b, ov_b = beh_d[mb_idx], isw_d[mb_idx], dw_d[mb_idx], ov_d[mb_idx]
                target_pi, target_val, adv_b = tpi_d[mb_idx], tval_d[mb_idx], adv_d[mb_idx]
                target_win, target_hp_delta, target_dmg = twin_d[mb_idx], thpd_d[mb_idx], tdmg_d[mb_idx]
            else:
                obs_b = torch.from_numpy(t_obs[mb_idx]).to(device)
                mask_b = torch.from_numpy(t_mask[mb_idx]).to(device)
                act_b = torch.from_numpy(t_act[mb_idx]).to(device)
                olp_b = torch.from_numpy(t_olp[mb_idx]).to(device)
                beh_b = torch.from_numpy(t_beh_arr[mb_idx]).to(device)
                isw_b = torch.from_numpy(t_isw_arr[mb_idx]).to(device)
                dw_b = torch.from_numpy(t_dw_arr[mb_idx]).to(device)
                ov_b = torch.from_numpy(t_ov_arr[mb_idx]).to(device)
                target_pi = torch.from_numpy(t_pi[mb_idx]).to(device)
                target_val = torch.from_numpy(t_val[mb_idx]).to(device)
                adv_b = torch.from_numpy(t_adv[mb_idx]).to(device)
                target_win = torch.from_numpy(t_win[mb_idx]).to(device)
                target_hp_delta = torch.from_numpy(t_hpd[mb_idx]).to(device)
                target_dmg = torch.from_numpy(t_dmg[mb_idx]).to(device)
            steps += 1
            use_hl = (value_loss_mode == "hl_gauss") and hasattr(battle_net, "value_hl_head")
            hl_kw = {"hl_detach": True} if use_hl_detach else {}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if use_hl:
                    logits, values, pred_hp_delta, pred_dmg, vwin, hl_logits = battle_net(
                        obs_b, return_aux=True, return_vwin=True, return_hl=True, **hl_kw
                    )
                else:
                    logits, values, pred_hp_delta, pred_dmg, vwin = battle_net(
                        obs_b, return_aux=True, return_vwin=True, **hl_kw
                    )
                    hl_logits = None
            logits = logits.float()
            values = values.float()
            pred_hp_delta = pred_hp_delta.float()
            pred_dmg = pred_dmg.float()
            vwin = vwin.float()

            masked_logits = torch.where(mask_b > 0.5, logits, torch.full_like(logits, -1e4))
            log_probs = F.log_softmax(masked_logits, dim=-1)
            mb_len = int(len(mb_idx))

            if mode == "distill":
                mask_sum = mask_b.sum(dim=-1, keepdim=True).clamp(min=1.0)
                target_pi_smooth = 0.999 * target_pi + 0.001 * (mask_b / mask_sum)
                safe_lp = torch.where(
                    (target_pi_smooth > 0) & (mask_b > 0.5), log_probs, torch.zeros_like(log_probs)
                )
                policy_loss = (-(target_pi_smooth * safe_lp).sum(dim=-1) * dw_b).mean()
                entropy_loss = torch.zeros((), device=device, dtype=logits.dtype)
            else:
                cur_lp = log_probs.gather(dim=-1, index=act_b.unsqueeze(-1)).squeeze(-1)
                log_r = torch.clamp(cur_lp - olp_b, -20.0, 5.0)
                ratio = torch.exp(log_r)
                is_beh = torch.clamp(torch.exp(torch.clamp(olp_b - beh_b, -3.0, 1.5)), 0.25, 2.0).detach()
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 0.8, 1.2) * adv_b
                policy_loss = -(torch.min(surr1, surr2) * is_beh).mean()
                probs = F.softmax(masked_logits, dim=-1)
                entropy = -(probs * torch.where(mask_b > 0.5, log_probs, torch.zeros_like(log_probs))).sum(dim=-1).mean()
                entropy_loss = -float(entropy_coef) * entropy
                with torch.no_grad():
                    kl_est_t = ((ratio - 1.0) - log_r).mean().clamp(min=0.0)
                    ep_kl_sum_t = ep_kl_sum_t + kl_est_t.detach() * float(mb_len)
                    ep_mb_n += mb_len

            v_pred = values.squeeze(-1)
            if mode == "ppo" and float(value_clip) > 0.0:
                vc = float(value_clip)
                v_clipped = ov_b + torch.clamp(v_pred - ov_b, -vc, vc)
                raw_val_mse = torch.max((v_pred - target_val) ** 2, (v_clipped - target_val) ** 2) * (1.0 / 625.0)
            else:
                raw_val_mse = ((v_pred - target_val) ** 2) * (1.0 / 625.0)
            val_mse = (raw_val_mse * isw_b).mean() if mode == "distill" else raw_val_mse.mean()
            if use_hl and hl_logits is not None:
                # Scale MSE by 1/625 so scalar V(s) gradients stay balanced against policy loss without shrinking V(s) magnitude.
                if mode == "distill":
                    hl_loss = (battle_net.value_hl_head.loss(hl_logits.float(), target_val, reduction="none") * isw_b).mean()
                else:
                    hl_loss = battle_net.value_hl_head.loss(hl_logits.float(), target_val, reduction="mean")
                val_loss = val_mse + 0.5 * hl_loss
            else:
                val_loss = val_mse
            vwin_clamped = torch.clamp(
                torch.nan_to_num(vwin.squeeze(-1), nan=0.5, posinf=1.0 - 1e-6, neginf=1e-6),
                1e-6, 1.0 - 1e-6,
            )
            vwin_tgt = torch.clamp(target_win.float(), 0.0, 1.0)
            raw_vwin = F.binary_cross_entropy(vwin_clamped, vwin_tgt, reduction="none")
            vwin_loss = (raw_vwin * isw_b).mean() if mode == "distill" else raw_vwin.mean()
            aux_loss = 0.05 * (
                F.smooth_l1_loss(pred_hp_delta.squeeze(-1), target_hp_delta, reduction="mean")
                + F.smooth_l1_loss(pred_dmg.squeeze(-1), target_dmg, reduction="mean")
            )

            with torch.no_grad():
                last_n += mb_len
                res_sum_t = res_sum_t + ((target_val - v_pred) ** 2).sum()
                tgt_sum_t = tgt_sum_t + ((target_val - target_val.mean()) ** 2).sum()
                vwin_ok_t = vwin_ok_t + ((vwin_clamped >= 0.5) == (vwin_tgt >= 0.5)).to(torch.float32).sum()

            mb_loss = policy_loss + 0.5 * val_loss + 0.5 * vwin_loss + aux_loss + entropy_loss
            scaled_loss = mb_loss / float(cur_accum)
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            acc_l_t += mb_loss.detach()
            if (mb_i + 1) == group_end:
                gnorm, skipped = guarded_opt_step(battle_net, opt_battle, max_norm=max_grad_norm, scaler=scaler)
                last_grad_norm = float(gnorm)
                if skipped:
                    skipped_nonfinite += 1
                else:
                    opt_steps += 1
                    if hasattr(battle_net, "value_hl_scale") and battle_net.value_hl_scale is not None:
                        battle_net.value_hl_scale.data.clamp_(min=0.0)
        if ep_mb_n > 0:
            last_epoch_kl = float(ep_kl_sum_t.item()) / ep_mb_n
        if last_n > 0:
            last_val_var_res, last_val_var_tgt, last_vwin_correct = (
                torch.stack([res_sum_t, tgt_sum_t, vwin_ok_t]).detach().cpu().tolist()
            )

    if diag_out is not None:
        diag_out["epochs_ran"] = int(epochs_ran)
        diag_out["ppo_kl"] = float(last_epoch_kl)
        diag_out["opt_steps"] = int(opt_steps)
        diag_out["skipped_nonfinite"] = int(skipped_nonfinite)
        diag_out["grad_norm"] = float(last_grad_norm)
        if last_n > 0:
            diag_out["val_expl_var"] = float(max(-5.0, min(1.0, 1.0 - last_val_var_res / max(1e-6, last_val_var_tgt))))
            diag_out["vwin_acc"] = float(last_vwin_correct / last_n)
    acc_l = float(acc_l_t.item())
    del obs_d, mask_d, act_d, olp_d, beh_d, isw_d, dw_d, ov_d, tpi_d, tval_d, adv_d, twin_d, thpd_d, tdmg_d
    return acc_l, steps, time.time() - t_st


def run_battle_ppo_distill_update(
    battle_net,
    ema_battle,
    opt_battle,
    cur_batch: dict,
    replay_buffer,
    device: torch.device,
    amp_dtype,
    use_amp: bool,
    battle_epochs: int,
    battle_batch_size: int,
    current_game: int = 0,
    per_age_halflife: float = 0.0,
    target_kl: float = 0.0,
    value_loss_mode: str = "mse",
    value_clip: float = 0.0,
    grad_accum: int = 1,
    entropy_coef: float = 0.01,
    hl_detach: bool = False,
    skip_replay: bool = False,
) -> dict:
    """Execute decoupled Track A (KL-guarded on-policy PPO) + Track B (MCTS KL + PER replay) update."""
    cur_is_t = cur_batch["is_teacher"]
    sp_idx = np.where(cur_is_t < 0.5)[0]
    t_idx = np.where(cur_is_t > 0.5)[0]

    total_acc_loss = 0.0
    total_steps = 0
    total_bt = 0.0
    diag_ppo: dict = {}
    diag_distill: dict = {}

    # Track A: Pure On-Policy PPO FIRST
    if len(sp_idx) > 0:
        sp_adv = np.nan_to_num(
            cur_batch.get("gae_adv", cur_batch["target_val"])[sp_idx],
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        if len(sp_adv) > 1:
            sp_std = float(np.std(sp_adv))
            sp_mean = float(np.mean(sp_adv))
            sp_adv_norm = (sp_adv - sp_mean) / (sp_std if sp_std > 1e-6 else 1.0)
        else:
            sp_adv_norm = np.zeros_like(sp_adv)
        sp_adv_norm = np.clip(sp_adv_norm, -3.0, 3.0).astype(np.float32)

        sp_beh = cur_batch.get("beh_log_prob", cur_batch["old_log_prob"])[sp_idx]
        sp_ov = cur_batch.get("pred_val", cur_batch["target_val"])[sp_idx]
        la, sa, ta = _run_battle_track(
            battle_net, opt_battle, device, amp_dtype, use_amp, battle_batch_size,
            cur_batch["obs"][sp_idx], cur_batch["mask"][sp_idx],
            cur_batch["action"][sp_idx], cur_batch["old_log_prob"][sp_idx],
            cur_batch["target_pi"][sp_idx], cur_batch["target_val"][sp_idx],
            sp_adv_norm,
            cur_batch["target_win"][sp_idx], cur_batch["target_hp_delta"][sp_idx],
            cur_batch["target_dmg"][sp_idx],
            mode="ppo", n_epochs=battle_epochs, target_kl=float(target_kl), diag_out=diag_ppo,
            value_loss_mode=value_loss_mode, t_beh=sp_beh, t_old_val=sp_ov,
            value_clip=float(value_clip),
            grad_accum=int(grad_accum), entropy_coef=float(entropy_coef), hl_detach=bool(hl_detach),
        )
        total_acc_loss += la
        total_steps += sa
        total_bt += ta

    # Track B: Pure MCTS Teacher KL Distillation + PER Replay
    t_obs_parts = [cur_batch["obs"][t_idx]] if len(t_idx) > 0 else []
    t_mask_parts = [cur_batch["mask"][t_idx]] if len(t_idx) > 0 else []
    t_act_parts = [cur_batch["action"][t_idx]] if len(t_idx) > 0 else []
    t_olp_parts = [cur_batch["old_log_prob"][t_idx]] if len(t_idx) > 0 else []
    t_pi_parts = [cur_batch["target_pi"][t_idx]] if len(t_idx) > 0 else []
    t_val_parts = [cur_batch["target_val"][t_idx]] if len(t_idx) > 0 else []
    t_win_parts = [cur_batch["target_win"][t_idx]] if len(t_idx) > 0 else []
    t_hpd_parts = [cur_batch["target_hp_delta"][t_idx]] if len(t_idx) > 0 else []
    t_dmg_parts = [cur_batch["target_dmg"][t_idx]] if len(t_idx) > 0 else []
    t_sims_parts = (
        [cur_batch.get("sims_used", np.full(len(cur_batch["obs"]), 50.0, dtype=np.float32))[t_idx]]
        if len(t_idx) > 0 else []
    )
    t_isw_parts = [np.ones(len(t_idx), dtype=np.float32)] if len(t_idx) > 0 else []

    if (not skip_replay) and len(replay_buffer) > 0:
        n_replay = min(len(cur_batch["obs"]), len(replay_buffer))
        target_obs_dim = int(cur_batch["obs"].shape[1])
        if hasattr(replay_buffer, "sample_batch"):
            rp = replay_buffer.sample_batch(
                n_replay, current_game=current_game,
                age_halflife=per_age_halflife, target_obs_dim=target_obs_dim,
            )
            if rp is not None:
                t_obs_parts.append(rp["obs"])
                t_mask_parts.append(rp["mask"])
                t_act_parts.append(rp["action"])
                t_olp_parts.append(rp["old_log_prob"])
                t_pi_parts.append(rp["target_pi"])
                t_val_parts.append(rp["target_val"])
                t_win_parts.append(rp["target_win"])
                t_hpd_parts.append(rp["target_hp_delta"])
                t_dmg_parts.append(rp["target_dmg"])
                t_sims_parts.append(rp.get("sims_used", np.full(len(rp["obs"]), 50.0, dtype=np.float32)))
                t_isw_parts.append(rp.get("is_weight", np.ones(len(rp["obs"]), dtype=np.float32)))
        else:
            priorities = np.array([s.get("priority", 1.0) for s in replay_buffer], dtype=np.float32)
            probs = priorities ** 0.6
            prob_sum = probs.sum()
            probs = (probs / prob_sum) if prob_sum > 1e-8 else (np.ones_like(probs) / len(probs))
            sampled_indices = np.random.choice(
                len(replay_buffer), size=n_replay, replace=(len(replay_buffer) < n_replay), p=probs,
            )
            replay_samples = [replay_buffer[i] for i in sampled_indices]
            t_obs_parts.append(np.asarray([align_battle_obs_dim(s["obs"], target_obs_dim) for s in replay_samples], dtype=np.float32))
            t_mask_parts.append(np.array([s["mask"] for s in replay_samples], dtype=np.float32))
            t_act_parts.append(np.array([int(s.get("action", s.get("teacher_aid", 0))) for s in replay_samples], dtype=np.int64))
            t_olp_parts.append(np.array([float(s.get("old_log_prob", 0.0)) for s in replay_samples], dtype=np.float32))
            t_pi_parts.append(np.array([s.get("target_pi", s.get("teacher_dist")) for s in replay_samples], dtype=np.float32))
            t_val_parts.append(np.array([s["target_val"] for s in replay_samples], dtype=np.float32))
            t_win_parts.append(np.array([s.get("target_win", 1.0 if float(s.get("target_val", 0.0)) > -1.0 else 0.0) for s in replay_samples], dtype=np.float32))
            t_hpd_parts.append(np.array([s.get("target_hp_delta", 0.0) for s in replay_samples], dtype=np.float32))
            t_dmg_parts.append(np.array([s.get("target_dmg", 0.0) for s in replay_samples], dtype=np.float32))
            t_sims_parts.append(np.array([float(s.get("sims_used", 50.0)) for s in replay_samples], dtype=np.float32))
            t_isw_parts.append(np.ones(n_replay, dtype=np.float32))

    distill_count = 0
    if t_obs_parts:
        d_obs = np.concatenate(t_obs_parts, axis=0)
        distill_count = len(d_obs)
        d_epochs = battle_epochs if len(sp_idx) == 0 else max(1, (battle_epochs + 1) // 2)
        d_sims = np.concatenate(t_sims_parts, axis=0) if t_sims_parts else np.full(distill_count, 50.0, dtype=np.float32)
        raw_sw = np.clip(np.sqrt(np.maximum(1.0, np.nan_to_num(d_sims, nan=50.0, posinf=1000.0, neginf=1.0)) / 50.0), 0.5, 2.0)
        sw_mean = float(raw_sw.mean()) if len(raw_sw) > 0 else 1.0
        t_distill_w = (raw_sw / max(1e-6, sw_mean)).astype(np.float32)
        lb, sb, tb = _run_battle_track(
            battle_net, opt_battle, device, amp_dtype, use_amp, battle_batch_size,
            d_obs,
            np.concatenate(t_mask_parts, axis=0),
            np.concatenate(t_act_parts, axis=0),
            np.concatenate(t_olp_parts, axis=0),
            np.concatenate(t_pi_parts, axis=0),
            np.concatenate(t_val_parts, axis=0),
            np.zeros(distill_count, dtype=np.float32),
            np.concatenate(t_win_parts, axis=0),
            np.concatenate(t_hpd_parts, axis=0),
            np.concatenate(t_dmg_parts, axis=0),
            mode="distill", n_epochs=d_epochs, diag_out=diag_distill,
            value_loss_mode=value_loss_mode,
            t_is_w=np.concatenate(t_isw_parts, axis=0),
            t_distill_w=t_distill_w,
            grad_accum=int(grad_accum), entropy_coef=float(entropy_coef), hl_detach=bool(hl_detach),
        )
        total_acc_loss += lb
        total_steps += sb
        total_bt += tb

    ema_battle.update(battle_net)
    battle_loss_val = (total_acc_loss / total_steps) if total_steps > 0 else 0.0
    tot_samples = len(sp_idx) + distill_count
    mb_size = max(16, min(battle_batch_size, max(1, tot_samples)))

    # PER ingestion: ONLY teacher steps enter replay buffer (KL + TD error + loss priority)
    if (not skip_replay) and len(t_idx) > 0:
        is_h_arr = cur_batch["is_hard"][t_idx].astype(np.float32)
        kl_arr = np.maximum(0.0, np.nan_to_num(
            cur_batch.get("kl_div", np.zeros(len(cur_batch["obs"]), dtype=np.float32))[t_idx],
            nan=0.0, posinf=3.0, neginf=0.0,
        ))
        pred_v_arr = np.nan_to_num(
            cur_batch.get("pred_val", cur_batch["target_val"])[t_idx],
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        tval_arr = np.nan_to_num(cur_batch["target_val"][t_idx], nan=0.0, posinf=0.0, neginf=0.0)
        sims_arr = np.maximum(1.0, np.nan_to_num(
            cur_batch.get("sims_used", np.full(len(cur_batch["obs"]), 50.0, dtype=np.float32))[t_idx],
            nan=50.0, posinf=1000.0, neginf=1.0,
        ))
        win_arr = cur_batch["target_win"][t_idx].astype(np.float32)
        loss_arr = np.where(win_arr < 0.5, 1.0, 0.0).astype(np.float32)
        scores = (
            is_h_arr
            + 2.0 * np.minimum(3.0, kl_arr)
            + 0.5 * np.minimum(4.0, np.abs(tval_arr - pred_v_arr))
            + 1.5 * loss_arr
        )
        keep_sub = (scores >= 1.0) | (np.random.random(len(t_idx)) < 0.10)
        keep_idx = t_idx[keep_sub]
        if len(keep_idx) > 0:
            if hasattr(replay_buffer, "append_batch"):
                replay_buffer.append_batch(
                    cur_batch["obs"][keep_idx],
                    cur_batch["mask"][keep_idx],
                    cur_batch["action"][keep_idx],
                    cur_batch["old_log_prob"][keep_idx],
                    cur_batch["target_pi"][keep_idx],
                    cur_batch["target_val"][keep_idx],
                    cur_batch["target_win"][keep_idx],
                    cur_batch["target_hp_delta"][keep_idx],
                    cur_batch["target_dmg"][keep_idx],
                    np.maximum(0.1, scores[keep_sub] + 0.5).astype(np.float32),
                    birth_game=current_game,
                    is_cf=False,
                    pred_val=pred_v_arr[keep_sub],
                    kl_div=kl_arr[keep_sub],
                    sims_used=sims_arr[keep_sub],
                )
            else:
                for sub_pos, idx in enumerate(keep_idx):
                    replay_buffer.append({
                        "obs": cur_batch["obs"][idx].copy(),
                        "mask": cur_batch["mask"][idx].copy(),
                        "action": int(cur_batch["action"][idx]),
                        "is_teacher": 1.0,
                        "old_log_prob": float(cur_batch["old_log_prob"][idx]),
                        "target_pi": cur_batch["target_pi"][idx].copy(),
                        "target_val": float(cur_batch["target_val"][idx]),
                        "target_win": float(cur_batch["target_win"][idx]),
                        "target_hp_delta": float(cur_batch["target_hp_delta"][idx]),
                        "target_dmg": float(cur_batch["target_dmg"][idx]),
                        "pred_val": float(pred_v_arr[keep_sub][sub_pos]),
                        "kl_div": float(kl_arr[keep_sub][sub_pos]),
                        "sims_used": float(sims_arr[keep_sub][sub_pos]),
                        "priority": max(0.1, float(scores[keep_sub][sub_pos]) + 0.5),
                    })

    return {
        "battle_loss_val": battle_loss_val,
        "ppo_samples": len(sp_idx),
        "distill_samples": distill_count,
        "tot_samples": tot_samples,
        "total_steps": total_steps,
        "total_bt": total_bt,
        "mb_size": mb_size,
        "ppo_kl": float(diag_ppo.get("ppo_kl", 0.0)),
        "ppo_epochs_ran": int(diag_ppo.get("epochs_ran", 0)),
        "val_expl_var": float(diag_distill.get("val_expl_var", diag_ppo.get("val_expl_var", 0.0))),
        "vwin_acc": float(diag_distill.get("vwin_acc", diag_ppo.get("vwin_acc", 0.0))),
        "opt_steps": int(diag_ppo.get("opt_steps", 0)) + int(diag_distill.get("opt_steps", 0)),
        "skipped_nonfinite": int(diag_ppo.get("skipped_nonfinite", 0)) + int(diag_distill.get("skipped_nonfinite", 0)),
        "grad_norm": float(diag_ppo.get("grad_norm", diag_distill.get("grad_norm", 0.0))),
    }


def _normalize_battle_entry(item: dict) -> dict:
    """Normalize a PER/counterfactual combat sample to Epoch 6 dims (obs=BATTLE_OBS_DIM, act=76)."""
    entry = dict(item)
    if "obs" in entry:
        entry["obs"] = align_battle_obs_dim(entry["obs"], BATTLE_OBS_DIM)

    if "mask" in entry:
        m = np.asarray(entry["mask"], dtype=np.float32)
        if len(m) == 66:
            m76 = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
            m76[:65] = m[:65]
            m76[75] = m[65]
            entry["mask"] = m76
        elif len(m) == BATTLE_ACTION_DIM:
            entry["mask"] = m
    else:
        entry["mask"] = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)

    target_pi = entry.get("target_pi", entry.get("teacher_dist"))
    if target_pi is not None:
        pi = np.asarray(target_pi, dtype=np.float32)
        if len(pi) == 66:
            pi76 = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
            pi76[:65] = pi[:65]
            pi76[75] = pi[65]
            entry["target_pi"] = pi76
        elif len(pi) == BATTLE_ACTION_DIM:
            entry["target_pi"] = pi
    elif "teacher_aid" in entry:
        aid = 75 if int(entry["teacher_aid"]) == 65 else int(entry["teacher_aid"])
        entry["teacher_aid"] = aid
        pi = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
        if 0 <= aid < BATTLE_ACTION_DIM:
            pi[aid] = 1.0
        entry["target_pi"] = pi
    else:
        entry["target_pi"] = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)

    m = entry["mask"]
    if m.sum() > 0:
        entry["target_pi"] = entry["target_pi"] * m
        pi_sum = float(entry["target_pi"].sum())
        entry["target_pi"] = (entry["target_pi"] / pi_sum) if pi_sum > 1e-6 else (m / float(m.sum()))

    if "target_val" in entry:
        entry["target_val"] = float(entry["target_val"])
    entry.setdefault("target_win", 1.0 if float(entry.get("target_val", 0.0)) > -1.0 else 0.0)
    entry.setdefault("priority", 1.0)
    entry.setdefault("is_teacher", 1.0)
    entry.setdefault("action", int(entry.get("teacher_aid", 0)))
    entry.setdefault("old_log_prob", 0.0)
    return entry


def init_battle_replay_buffer(args, ckdir: Path, start_done: int, root_dir: Path) -> tuple[BattleReplayRingBuffer, Path, bool]:
    """Initialize PER replay ring buffer and optionally preload resume + counterfactual trajectories."""
    skip_replay = (int(getattr(args, "replay_buffer_size", 25000) or 0) <= 0)
    buf = BattleReplayRingBuffer(
        capacity=max(1, int(args.replay_buffer_size)),
        obs_dim=BATTLE_OBS_DIM,
        action_dim=BATTLE_ACTION_DIM,
        seed=int(getattr(args, "seed", 0) or 0) + 313,
    )
    buf_path = Path(ckdir) / "replay_buffer.pt"
    if (not skip_replay) and getattr(args, "resume", False) and buf_path.exists():
        try:
            raw_rb = torch.load(buf_path, weights_only=False)
            if isinstance(raw_rb, dict) and raw_rb.get("_ring_v1"):
                loaded_n = buf.load_state_dict(raw_rb)
            else:
                loaded_n = buf.append_dicts(
                    [_normalize_battle_entry(item) for item in raw_rb], birth_game=start_done, is_cf=False,
                )
            print(f"[LOAD] Loaded {loaded_n} replay steps", flush=True)
        except Exception as e:
            print(f"[LOAD WARNING] Could not load replay buffer: {e}")

    if not skip_replay:
        cf_data_path = Path(args.counterfactual_data)
        if not cf_data_path.is_absolute():
            cf_data_path = Path(root_dir) / cf_data_path
        if cf_data_path.exists():
            try:
                cf_pri = float(getattr(args, "cf_priority", 5.0))
                cf_items = [_normalize_battle_entry(item) for item in torch.load(cf_data_path, weights_only=False)]
                buf.append_dicts(cf_items, birth_game=0, is_cf=True, priority_override=cf_pri)
            except Exception as e:
                print(f"[COUNTERFACTUAL WARNING] Failed to load: {e}")
    return buf, buf_path, skip_replay
