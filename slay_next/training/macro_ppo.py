"""Macro PPO losses, GAE, schedules, replay buffer, Gate-2 promotion, and ONNX export."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from slay_next.engine_version import SIM_VERSION
from slay_next.export.export_onnx import export_onnx
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.models.macro_scorer import MacroCritic, MacroScorer, compute_deck_vicreg_loss
from slay_next.training.muon import guarded_opt_step
from slay_next.training.macro_features import (
    BASE_OBS_DIM,
    BATTLE_ACTION_DIM,
    BATTLE_OBS_DIM,
    DT_CARD,
    DT_REST,
    INPUT_DIM,
    MACRO_SURFACES,
    OBS_DIM,
    OFF_CARD,
    OFF_DTYPE,
    OFF_PASS,
    OFF_REST,
    OFF_SPRICE,
    RELIC_BASE,
    STATS_DIM,
    W_REST,
    _DECK_PHI_GATE,
    _blank,
    card_idx,
    deck_phi_gate_update,
    rank_auc,
)

PIPELINE_EPOCH = SIM_VERSION
SEALED_PROMOTION_MARGIN = 1.0
GATE2_INFERIORITY_MARGIN = 0.5


def gate2_decision(paired, avg_sealed, best_sealed_floor, margin=GATE2_INFERIORITY_MARGIN):
    """Decide whether a sealed evaluation may promote a new champion.

    ``paired`` is ``(mean_diff, se, n)`` of candidate minus champion over the same
    sealed seeds, or None when the incumbent has no per-seed record.

    Returns ``(passed, note)``; the note is printed as the [GATE 2 PAIRED] line.
    """
    if best_sealed_floor <= 0.0:
        return True, "no sealed baseline yet"
    if paired is None:
        return False, "unpaired"
    mean_diff, se, n = paired
    lower = mean_diff - 1.645 * se
    passed = lower > -margin
    note = ("%d common sealed seeds: mean diff %+.2f floors, SE %.2f -> lower 95%% "
            "bound %+.2f vs -%.2f non-inferiority margin -> %s"
            % (n, mean_diff, se, lower, margin, "PASS" if passed else "REJECT"))
    if passed and avg_sealed < (best_sealed_floor - margin):
        note += (" | absolute guard: candidate %.2f is below champion %.2f - %.2f"
                 % (avg_sealed, best_sealed_floor, margin))
        return False, note
    return passed, note


def gate2_two_stage_decision(
    paired_fast,
    avg_fast: float,
    best_fast_floor: float,
    paired_confirm=None,
    avg_confirm: float | None = None,
    best_confirm_floor: float | None = None,
    margin: float = GATE2_INFERIORITY_MARGIN,
) -> tuple[bool, str, bool]:
    """Two-stage sealed gate: 100-seed fast screen followed by optional extra confirm seeds.

    Returns ``(passed_final, note, need_confirm)``.
    """
    p1, n1 = gate2_decision(paired_fast, avg_fast, best_fast_floor, margin=margin)
    if not p1:
        return False, n1, False
    if paired_confirm is None:
        return True, n1, True
    ref_confirm = float(best_confirm_floor) if (best_confirm_floor is not None and best_confirm_floor > 0.0) else float(best_fast_floor)
    c_avg = float(avg_confirm if avg_confirm is not None else avg_fast)
    p2, n2 = gate2_decision(paired_confirm, c_avg, ref_confirm, margin=margin)
    return bool(p2), f"{n1} || CONFIRM: {n2}", False


def wilson_score_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Calculate the Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0
    k = float(successes)
    n = float(total)
    try:
        z = statistics.NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    except Exception:
        z = 1.959964
    z2 = z * z
    p_hat = k / n
    denominator = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denominator
    spread = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)) / denominator
    lower = max(0.0, center - spread)
    upper = min(1.0, center + spread)
    return lower, upper


class RollingSeedStream:
    """Dynamic rolling non-repeating pseudo-random seed stream for routine evaluation."""

    def __init__(self, start_seed: int = 777000, reserved_sets: list[set[int]] | None = None):
        self.rng = random.Random(start_seed)
        self.seen_seeds: set[int] = set()
        self.reserved_sets: list[set[int]] = reserved_sets or []

    def next_batch(self, count: int = 30) -> list[int]:
        batch: list[int] = []
        while len(batch) < count:
            s = self.rng.randint(1, 10**9)
            if s in self.seen_seeds:
                continue
            if any(s in r_set for r_set in self.reserved_sets):
                continue
            self.seen_seeds.add(s)
            batch.append(s)
        return batch


def get_or_create_sealed_test_set(
    filepath: Path | str,
    total_seeds: int = 100,
    strata_count: int = 4,
    base_salt: int = 20261013,
) -> tuple[list[int], str]:
    """Loads or generates an independently sealed stratified evaluation test set."""
    filepath = Path(filepath)
    if filepath.exists():
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            seeds = [int(s) for s in data["seeds"]]
            sha = str(data.get("sha256", ""))
            computed_sha = hashlib.sha256(json.dumps(sorted(seeds)).encode("utf-8")).hexdigest()[:16]
            if sha and sha != computed_sha:
                print(f"[SEALED TEST SET WARNING] SHA mismatch for {filepath}: {sha} vs {computed_sha}. Using computed SHA.")
                sha = computed_sha
            return seeds, sha
        except Exception as e:
            print(f"[SEALED TEST SET WARNING] Failed reading {filepath} ({e}), regenerating...")

    seeds_per_stratum = total_seeds // strata_count
    stratified_seeds: list[int] = []
    used: set[int] = set()
    for stratum_idx in range(strata_count):
        stratum_rng = random.Random(base_salt + stratum_idx * 10007)
        stratum_batch: list[int] = []
        while len(stratum_batch) < seeds_per_stratum:
            s = stratum_rng.randint(1, 10**9)
            if s not in used:
                used.add(s)
                stratum_batch.append(s)
        stratified_seeds.extend(stratum_batch)

    rem_rng = random.Random(base_salt + 99999)
    while len(stratified_seeds) < total_seeds:
        s = rem_rng.randint(1, 10**9)
        if s not in used:
            used.add(s)
            stratified_seeds.append(s)

    computed_sha = hashlib.sha256(json.dumps(sorted(stratified_seeds)).encode("utf-8")).hexdigest()[:16]
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump({
            "seeds": stratified_seeds,
            "sha256": computed_sha,
            "total_seeds": len(stratified_seeds),
            "strata_count": strata_count,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2)

    return stratified_seeds, computed_sha


def compute_cyclic_temperature(
    current_game: int,
    period: int = 5000,
    temp_min: float = 0.65,
    temp_max: float = 1.05,
) -> float:
    """Option B: Differentiated Cyclic Cosine Exploration Temperature."""
    if temp_max <= temp_min:
        return float(temp_min)
    period = max(1, period)
    cycle_progress = float(current_game % period) / float(period)
    cosine_factor = 0.5 * (1.0 + math.cos(2.0 * math.pi * cycle_progress))
    return float(temp_min + (temp_max - temp_min) * cosine_factor)


def get_effective_macro_temperature(
    base_temp: float,
    phase: str = "",
    kind: str = "",
) -> float:
    """Determine scene-differentiated temperature."""
    if phase in ("CAMPFIRE", "EVENT") or kind in ("rest", "event"):
        return float(np.clip(base_temp * 0.75, 0.45, 0.70))
    return float(base_temp)


def get_act_differentiated_teacher_prob(
    base_teacher_prob: float,
    floor: int,
    act3_teacher_prob: float = 0.45,
) -> float:
    """Act-Differentiated Teacher Scaffolding."""
    if floor >= 34:
        return float(max(base_teacher_prob, act3_teacher_prob))
    return float(base_teacher_prob)


class DecayingCosineWarmRestartLR(torch.optim.lr_scheduler._LRScheduler):
    """Cosine Annealing with Decaying Warm Restarts (Decaying SGDR) and Linear Warmup Guards."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        T_cycle: int = 7000,
        warmup_steps: int = 250,
        decay_factor: float = 0.65,
        eta_min_ratio: float = 0.1,
        last_epoch: int = -1,
        cycle_decay_schedule: list[float] | None = None,
    ):
        self.T_cycle = max(1, int(T_cycle))
        self.warmup_steps = min(self.T_cycle // 2, max(0, int(warmup_steps)))
        self.decay_factor = float(decay_factor)
        self.eta_min_ratio = float(eta_min_ratio)
        self.cycle_decay_schedule = cycle_decay_schedule or [1.0, 0.65, 0.45]
        self._soft_reset_step: int | None = None
        self._soft_peak_ratio: float | None = None
        self._soft_warmup_steps: int | None = None
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        super().__init__(optimizer, last_epoch)

    def soft_restart(self, peak_ratio: float = 0.65, warmup_steps: int = 8) -> None:
        """Reset cosine cycle anchored at current step with bounded peak ratio (breaks SGDR exhaustion)."""
        self._soft_reset_step = max(0, int(self.last_epoch))
        self._soft_peak_ratio = max(self.eta_min_ratio, float(peak_ratio))
        if self.warmup_steps > 0:
            self._soft_warmup_steps = max(0, min(int(warmup_steps), self.warmup_steps, max(1, self.T_cycle // 4)))
        else:
            self._soft_warmup_steps = 0
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group["lr"] = lr

    def load_state_dict(self, state_dict: dict):
        """Restore scheduler state and immediately synchronize optimizer param group learning rates."""
        super().load_state_dict(state_dict)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group["lr"] = lr

    def get_lr(self):
        step = self.last_epoch
        if step < 0:
            return [group["lr"] for group in self.optimizer.param_groups]

        if self._soft_reset_step is not None and self._soft_peak_ratio is not None:
            rel = max(0, step - self._soft_reset_step)
            cycle = rel // self.T_cycle
            step_in_cycle = rel % self.T_cycle
            cycle_mult = self._soft_peak_ratio * (self.decay_factor ** cycle)
            eff_warmup = self._soft_warmup_steps if self._soft_warmup_steps is not None else self.warmup_steps
        else:
            cycle = step // self.T_cycle
            step_in_cycle = step % self.T_cycle
            if cycle < len(self.cycle_decay_schedule):
                cycle_mult = self.cycle_decay_schedule[cycle]
            else:
                extra = cycle - len(self.cycle_decay_schedule) + 1
                cycle_mult = self.cycle_decay_schedule[-1] * (self.decay_factor ** extra)
            eff_warmup = self.warmup_steps

        lrs = []
        for base_lr in self.base_lrs:
            eta_min = base_lr * self.eta_min_ratio
            peak_lr = max(eta_min, base_lr * cycle_mult)

            if eff_warmup > 0 and step_in_cycle < eff_warmup:
                alpha = float(step_in_cycle) / float(eff_warmup)
                lr = eta_min + alpha * (peak_lr - eta_min)
            else:
                anneal_steps = self.T_cycle - eff_warmup
                if anneal_steps <= 0:
                    lr = peak_lr
                else:
                    anneal_progress = float(step_in_cycle - eff_warmup) / float(anneal_steps)
                    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * anneal_progress))
                    lr = eta_min + (peak_lr - eta_min) * cosine_factor
            lrs.append(max(eta_min, lr))
        return lrs


class MacroReplayBuffer:
    """Priority-weighted, optionally Act-3 stratified & age-decayed store of past macro trajectories."""

    def __init__(
        self,
        max_steps=20000,
        act4_boost=8.0,
        heart_boost=25.0,
        seed=0,
        act3_boost=0.0,
        age_halflife=0.0,
    ):
        self.max_steps = max(1, int(max_steps))
        self.act3_boost = float(act3_boost)
        self.act4_boost = float(act4_boost)
        self.heart_boost = float(heart_boost)
        self.age_halflife = float(age_halflife)
        self.rng = np.random.default_rng(int(seed))
        self.trajs = []
        self.priorities = []
        self.steps = []
        self.tags = []
        self.ages = []
        self.outcomes: list[dict] = []
        self._total_steps = 0

    def __len__(self):
        return len(self.trajs)

    @property
    def total_steps(self):
        return self._total_steps

    @property
    def act4_runs(self):
        return sum(1 for t in self.tags if t[0])

    @property
    def heart_runs(self):
        return sum(1 for t in self.tags if t[1])

    def add(
        self,
        traj,
        reached_act4=False,
        heart_win=False,
        reached_act3=False,
        birth_game: int = 0,
        floor: int | None = None,
        is_act3_clear: bool | None = None,
    ):
        """Store one run's macro trajectory. Empty trajectories are ignored."""
        if not traj:
            return False
        reached_act4 = bool(reached_act4)
        heart_win = bool(heart_win)
        reached_act3 = bool(reached_act3)
        eff_floor = (
            int(floor)
            if floor is not None
            else (56 if heart_win else (52 if reached_act4 else (34 if reached_act3 else 0)))
        )
        eff_a3_clr = (
            bool(is_act3_clear)
            if is_act3_clear is not None
            else bool(reached_act4 or heart_win or eff_floor >= 51)
        )
        self.trajs.append(list(traj))
        self.steps.append(len(traj))
        self.tags.append((reached_act4, heart_win, reached_act3))
        self.ages.append(int(birth_game))
        self.outcomes.append({
            "floor": int(eff_floor),
            "is_act3_clear": bool(eff_a3_clr),
            "is_heart_win": bool(heart_win),
        })
        self.priorities.append(
            1.0
            + self.act3_boost * float(reached_act3)
            + self.act4_boost * float(reached_act4)
            + self.heart_boost * float(heart_win)
        )
        self._total_steps += len(traj)
        while len(self.trajs) > 1 and self._total_steps > self.max_steps:
            self._total_steps -= self.steps.pop(0)
            self.trajs.pop(0)
            self.priorities.pop(0)
            self.tags.pop(0)
            self.ages.pop(0)
            if self.outcomes:
                self.outcomes.pop(0)
        return True

    def sample(self, k, current_game: int = 0, return_meta: bool = False):
        """Draw k distinct trajectories, weighted by rarity priority and optional age decay."""
        n = len(self.trajs)
        k = min(int(k), n)
        if k <= 0:
            return []
        w = np.asarray(self.priorities, dtype=np.float64).copy()
        if self.age_halflife > 0.0 and current_game > 0 and len(self.ages) == n:
            ages = np.maximum(0.0, float(current_game) - np.asarray(self.ages, dtype=np.float64))
            w *= np.exp2(-ages / self.age_halflife)
        w = np.maximum(1e-8, w)
        w = w / w.sum()
        idx = self.rng.choice(n, size=k, replace=False, p=w)
        if return_meta:
            out = []
            for i in idx:
                ii = int(i)
                meta = self.outcomes[ii] if ii < len(self.outcomes) else {"floor": 0, "is_act3_clear": False, "is_heart_win": False}
                out.append({"macro_traj": self.trajs[ii], **meta})
            return out
        return [self.trajs[int(i)] for i in idx]

    def describe(self):
        n = len(self.trajs)
        if not n:
            return "empty"
        return ("%d trajs / %d steps | act4 %.0f%% | heart %.0f%%" % (
            n, self._total_steps, 100.0 * self.act4_runs / n, 100.0 * self.heart_runs / n))


def _phi_from_boss_logits(
    boss_logits: torch.Tensor,
    alpha_act2: float,
    alpha_act3: float,
    alpha_heart: float,
) -> torch.Tensor:
    """Compute potential-based shaping phi from MacroCritic auxiliary survival logits."""
    if boss_logits.dim() > 1 and boss_logits.shape[-1] >= 4:
        w_heart = 0.4 * max(0.0, min(1.0, float(alpha_heart)))
        w_act3 = 0.3 * max(0.0, min(1.0, float(alpha_act3)))
        w_act2 = 0.2 * max(0.0, min(1.0, float(alpha_act2)))
        w_act1 = max(0.1, 1.0 - (w_heart + w_act3 + w_act2))
        total_w = w_act1 + w_act2 + w_act3 + w_heart
        probs = (
            w_act1 * torch.sigmoid(boss_logits[:, 0])
            + w_act2 * torch.sigmoid(boss_logits[:, 1])
            + w_act3 * torch.sigmoid(boss_logits[:, 2])
            + w_heart * torch.sigmoid(boss_logits[:, 3])
        ) / total_w
        return 0.2 * probs
    if boss_logits.dim() > 1 and boss_logits.shape[-1] >= 2:
        w2 = 0.4 * max(0.0, min(1.0, float(alpha_act2)))
        w1 = 1.0 - w2
        phi_probs = w1 * torch.sigmoid(boss_logits[:, 0]) + w2 * torch.sigmoid(boss_logits[:, 1])
        return 0.2 * phi_probs
    return 0.2 * torch.sigmoid(boss_logits.reshape(-1))


def compute_gae_batch(
    critic: MacroCritic,
    trajs: list[list],
    gamma: float = 0.995,
    gae_lambda: float = 0.98,
    alpha_act2: float = 1.0,
    alpha_act3: float = 1.0,
    alpha_heart: float = 1.0,
    unshaped_returns: bool = False,
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute GAE + TD returns across many trajectories in ONE batched critic forward."""
    if not trajs:
        return [], []
    non_empty = [i for i, tr in enumerate(trajs) if tr]
    out_advs: list[list[float]] = [[] for _ in trajs]
    out_rets: list[list[float]] = [[] for _ in trajs]
    if not non_empty:
        return out_advs, out_rets

    p = next(critic.parameters())
    device = p.device

    obs_chunks: list[np.ndarray] = []
    slices: list[tuple[int, int, int]] = []
    offset = 0
    for idx in non_empty:
        tr = trajs[idx]
        t_len = len(tr)
        for item in tr:
            obs_chunks.append(np.asarray(item[0], dtype=np.float32))
        obs_chunks.append(np.asarray(tr[-1][4], dtype=np.float32))
        slices.append((idx, offset, t_len))
        offset += t_len + 1

    with torch.no_grad():
        all_obs_t = torch.as_tensor(np.stack(obs_chunks, axis=0), dtype=torch.float32, device=device)
        pred_v, boss_logits = critic(all_obs_t, return_aux=True)
        all_v = pred_v.reshape(-1)
        phi = _phi_from_boss_logits(boss_logits, alpha_act2, alpha_act3, alpha_heart)
        all_v_cpu = all_v.detach().cpu().tolist()
        phi_cpu = phi.detach().cpu().tolist()

    for idx, start, t_len in slices:
        tr = trajs[idx]
        advantages = [0.0] * t_len
        returns = [0.0] * t_len
        gae = 0.0
        raw_gae = 0.0
        for t in reversed(range(t_len)):
            done_t = float(tr[t][5])
            not_done = done_t < 0.5
            v_curr = all_v_cpu[start + t]
            v_next = all_v_cpu[start + t + 1] if not_done else 0.0
            p_curr = phi_cpu[start + t]
            p_next = phi_cpu[start + t + 1] if not_done else 0.0
            shaping_r = gamma * p_next - p_curr

            delta = (float(tr[t][3]) + shaping_r) + gamma * v_next - v_curr
            gae = delta + gamma * gae_lambda * (1.0 - done_t) * gae
            advantages[t] = gae
            if unshaped_returns:
                raw_delta = float(tr[t][3]) + gamma * v_next - v_curr
                raw_gae = raw_delta + gamma * gae_lambda * (1.0 - done_t) * raw_gae
                returns[t] = raw_gae + v_curr
            else:
                returns[t] = gae + v_curr
        out_advs[idx] = advantages
        out_rets[idx] = returns

    return out_advs, out_rets


def compute_gae(
    critic: MacroCritic,
    traj: list,
    gamma: float = 0.995,
    gae_lambda: float = 0.98,
    alpha_act2: float = 1.0,
    alpha_act3: float = 1.0,
    alpha_heart: float = 1.0,
    unshaped_returns: bool = False,
):
    """Compute Generalized Advantage Estimation (GAE) and TD returns for strategic macro trajectory."""
    if not traj:
        return [], []
    advs_list, rets_list = compute_gae_batch(
        critic,
        [traj],
        gamma=gamma,
        gae_lambda=gae_lambda,
        alpha_act2=alpha_act2,
        alpha_act3=alpha_act3,
        alpha_heart=alpha_heart,
        unshaped_returns=unshaped_returns,
    )
    return advs_list[0], rets_list[0]


def _compute_critic_loss_terms(
    critic: MacroCritic,
    obs_t: torch.Tensor,
    ret_t: torch.Tensor,
    boss_targets: torch.Tensor | None,
    alpha_act2: float,
    alpha_act3: float,
    alpha_heart: float,
    aux_loss_coef: float,
    n_items: int,
    critic_loss_mode: str = "mse",
    diag: dict | None = None,
    hl_detach: bool = False,
) -> torch.Tensor:
    """Shared value + auxiliary boss survival BCE loss for both game_loss and batch_macro_loss."""
    dtype = obs_t.dtype if obs_t.is_floating_point() else torch.float32
    device = obs_t.device
    use_hl = (critic_loss_mode == "hl_gauss") and hasattr(critic, "hl_head")
    use_bf16 = (device.type == "cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    hl_kw = {"hl_detach": True} if hl_detach else {}
    if boss_targets is None:
        if use_hl:
            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred_v, hl_logits = critic(obs_t, return_dist=True, **hl_kw)
            else:
                pred_v, hl_logits = critic(obs_t, return_dist=True, **hl_kw)
            pred_v, hl_logits = pred_v.float(), hl_logits.float()
            return critic.hl_head.loss(hl_logits, ret_t.float(), reduction="sum") + 0.5 * F.smooth_l1_loss(
                pred_v, ret_t.float(), reduction="sum", beta=1.0
            )
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_v = critic(obs_t)
        else:
            pred_v = critic(obs_t)
        pred_v = pred_v.float()
        if critic_loss_mode == "huber":
            return F.smooth_l1_loss(pred_v, ret_t.float(), reduction="sum", beta=1.0)
        return 0.5 * ((pred_v - ret_t.float()) ** 2).sum()

    if use_hl:
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_v, boss_logit, hl_logits = critic(obs_t, return_aux=True, return_dist=True, **hl_kw)
        else:
            pred_v, boss_logit, hl_logits = critic(obs_t, return_aux=True, return_dist=True, **hl_kw)
        pred_v, boss_logit, hl_logits = pred_v.float(), boss_logit.float(), hl_logits.float()
        critic_val_loss = critic.hl_head.loss(hl_logits, ret_t.float(), reduction="sum") + 0.5 * F.smooth_l1_loss(
            pred_v, ret_t.float(), reduction="sum", beta=1.0
        )
    else:
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred_v, boss_logit = critic(obs_t, return_aux=True)
        else:
            pred_v, boss_logit = critic(obs_t, return_aux=True)
        pred_v, boss_logit = pred_v.float(), boss_logit.float()
        if critic_loss_mode == "huber":
            critic_val_loss = F.smooth_l1_loss(pred_v, ret_t.float(), reduction="sum", beta=1.0)
        else:
            critic_val_loss = 0.5 * ((pred_v - ret_t.float()) ** 2).sum()
    if diag is not None and ret_t.numel() >= 4:
        with torch.no_grad():
            rv = torch.var(ret_t.float(), unbiased=False)
            if float(rv.item()) > 1e-8:
                ev = 1.0 - float(torch.var((ret_t - pred_v).float(), unbiased=False).item()) / float(rv.item())
                diag["critic_ev"] = float(max(-5.0, min(1.0, ev)))

    if boss_targets.dim() == 1:
        if n_items == 1 and boss_targets.numel() in (2, 4):
            boss_targets = boss_targets.unsqueeze(0)
        else:
            boss_targets = boss_targets.unsqueeze(-1)
    if boss_logit.dim() == 1:
        if n_items == 1 and boss_logit.numel() in (2, 4):
            boss_logit = boss_logit.unsqueeze(0)
        else:
            boss_logit = boss_logit.unsqueeze(-1)

    target_aux_dim = boss_targets.shape[-1]
    critic_aux_dim = boss_logit.shape[-1]
    active_critic_aux = min(target_aux_dim, critic_aux_dim)
    if active_critic_aux >= 4:
        c_pos_weight = torch.tensor([1.0, 3.0, 4.0, 6.0], dtype=dtype, device=device)
        c_dim_weights = torch.tensor([1.0, alpha_act2, alpha_act3, alpha_heart], dtype=dtype, device=device)
    elif active_critic_aux == 2:
        c_pos_weight = torch.tensor([1.0, 4.0], dtype=dtype, device=device)
        c_dim_weights = torch.tensor([1.0, alpha_act2], dtype=dtype, device=device)
    else:
        c_pos_weight = torch.tensor([1.0], dtype=dtype, device=device)
        c_dim_weights = torch.tensor([1.0], dtype=dtype, device=device)

    raw_critic_bce = F.binary_cross_entropy_with_logits(
        boss_logit[:, :active_critic_aux],
        boss_targets[:, :active_critic_aux],
        pos_weight=c_pos_weight,
        reduction="none",
    )
    critic_boss_bce = (raw_critic_bce * c_dim_weights).sum()
    return critic_val_loss + aux_loss_coef * critic_boss_bce


def _compute_macro_policy_and_entropy(
    all_scores: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor],
    items: list,
    advs: list[float],
    entropy_coef: float,
    use_is_ratio: bool,
    clip_ratio: float,
    diag: dict | None,
    dtype: torch.dtype,
    device: torch.device,
    ref_log_probs: tuple[torch.Tensor, torch.Tensor] | None = None,
    ref_out: list | None = None,
    log_r_bounds: tuple[float, float] | None = None,
    dual_clip_coef: float | None = None,
) -> torch.Tensor:
    """Vectorized actor surrogate + entropy computation over padded decision tensors."""
    if not items:
        if diag is not None:
            diag["is_ratio_enabled"] = False
        return torch.zeros((), dtype=dtype, device=device)

    if isinstance(all_scores, tuple):
        scores_pad, valid_mask = all_scores[0], all_scores[1]
    else:
        lengths_np = np.asarray([int(s.numel()) for s in all_scores], dtype=np.int64)
        max_k = int(lengths_np.max()) if lengths_np.size else 0
        if max_k == 0:
            if diag is not None:
                diag["is_ratio_enabled"] = False
            return torch.zeros((), dtype=dtype, device=device)
        scores_pad = torch.nn.utils.rnn.pad_sequence(all_scores, batch_first=True)
        len_t = torch.as_tensor(lengths_np, dtype=torch.long, device=scores_pad.device)
        col_t = torch.arange(max_k, dtype=torch.long, device=scores_pad.device)
        valid_mask = col_t.unsqueeze(0) < len_t.unsqueeze(1)

    masked_scores = scores_pad.masked_fill(~valid_mask, -float("inf"))
    log_probs = F.log_softmax(masked_scores, dim=-1)
    probs = torch.softmax(masked_scores, dim=-1)
    safe_log_probs = torch.where(valid_mask, log_probs, torch.zeros_like(log_probs))
    if ref_out is not None:
        ref_out.append((safe_log_probs.detach(), probs.detach()))

    chosen_np = np.asarray([int(item[2]) for item in items], dtype=np.int64)
    chosen_t = torch.as_tensor(chosen_np, dtype=torch.long, device=device)
    chosen_lp = log_probs.gather(1, chosen_t.unsqueeze(1)).squeeze(1)

    adv_t = torch.as_tensor(advs, dtype=dtype, device=device)
    pg_step = -(chosen_lp * adv_t)

    n_ratio = 0
    ratio = None
    has_beh_t = None
    if use_is_ratio:
        n_items = len(items)
        beh_vals = np.zeros(n_items, dtype=np.float32)
        has_beh = np.zeros(n_items, dtype=bool)
        for idx, item in enumerate(items):
            if len(item) > 8 and item[8] is not None and np.isfinite(item[8]):
                beh_vals[idx] = float(item[8])
                has_beh[idx] = True
        n_ratio = int(np.count_nonzero(has_beh))
        if n_ratio > 0:
            beh_t = torch.as_tensor(beh_vals, dtype=dtype, device=device)
            has_beh_t = torch.as_tensor(has_beh, dtype=torch.bool, device=device)
            log_diff = chosen_lp - beh_t
            if log_r_bounds is not None:
                log_diff = torch.clamp(log_diff, float(log_r_bounds[0]), float(log_r_bounds[1]))
            ratio = torch.exp(log_diff)
            unclipped = ratio * adv_t
            clipped_t = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * adv_t
            ppo_obj = torch.min(unclipped, clipped_t)
            if dual_clip_coef is not None and float(dual_clip_coef) > 0.0:
                dual_clipped = torch.max(ppo_obj, float(dual_clip_coef) * adv_t)
                ppo_obj = torch.where(adv_t < 0.0, dual_clipped, ppo_obj)
            per_step = torch.where(has_beh_t, -ppo_obj, pg_step)
        else:
            per_step = pg_step
    else:
        per_step = pg_step

    policy_loss = per_step.sum()
    entropy = -(probs * safe_log_probs).sum()
    entropy_loss = -entropy * entropy_coef

    if diag is not None:
        diag["is_ratio_enabled"] = bool(n_ratio > 0)
        # Update-step KL is measured strictly against epoch-0 un-explored pi_0, never against
        # exploration-perturbed behavior log-probs (which include temp=1.05 + eps=0.12 + replay drift).
        if ref_log_probs is not None:
            ref_lp, ref_p = ref_log_probs
            step_kl = (ref_p * (ref_lp - safe_log_probs.detach())).masked_fill(~valid_mask, 0.0).sum(dim=-1)
            diag["approx_kl"] = float(step_kl.clamp(min=0.0).mean().item())
        else:
            diag["approx_kl"] = 0.0
        if n_ratio > 0 and ratio is not None and has_beh_t is not None:
            r_valid = ratio[has_beh_t].detach()
            clip_t = ((r_valid > (1.0 + clip_ratio)) | (r_valid < (1.0 - clip_ratio))).to(torch.float32).mean()
            r_mean, r_min, r_max, c_frac = torch.stack(
                [r_valid.mean().to(torch.float32), r_valid.min().to(torch.float32), r_valid.max().to(torch.float32), clip_t]
            ).cpu().tolist()
            beh_kl = 0.5 * ((chosen_lp[has_beh_t] - beh_t[has_beh_t]).detach().float() ** 2).mean().item()
            diag["ratio_mean"] = float(r_mean)
            diag["ratio_min"] = float(r_min)
            diag["ratio_max"] = float(r_max)
            diag["clip_frac"] = float(c_frac)
            diag["beh_kl"] = float(beh_kl)

    return policy_loss + entropy_loss


def _score_items_for_policy(net: MacroScorer, items: list[tuple]):
    """Prefer padded tensor path when available, keeping mock-scorer compatibility."""
    if hasattr(net, "score_many_padded"):
        scores_pad, valid_mask, _lengths = net.score_many_padded(items)
        return (scores_pad, valid_mask)
    return net.score_many(items)


def game_loss(
    net: MacroScorer,
    critic: MacroCritic,
    traj: list,
    advs: list[float],
    rets: list[float],
    entropy_coef: float = 0.03,
    boss_targets: torch.Tensor | None = None,
    alpha_act2: float = 0.0,
    alpha_act3: float = 0.0,
    alpha_heart: float = 0.0,
    aux_loss_coef: float = 0.05,
    use_is_ratio: bool = False,
    clip_ratio: float = 0.2,
    diag: dict | None = None,
):
    """Compute Actor policy loss, Critic value loss, and auxiliary Boss survival prediction loss."""
    if not traj or not advs:
        return None, None
    p = next(net.parameters())
    device = p.device
    dtype = p.dtype

    all_scores = _score_items_for_policy(net, [(item[0], item[1]) for item in traj])
    actor_loss = _compute_macro_policy_and_entropy(
        all_scores, traj, advs, entropy_coef, use_is_ratio, clip_ratio, diag, dtype, device,
    )
    obs_t = torch.as_tensor(np.asarray([item[0] for item in traj], dtype=np.float32), device=device)
    ret_t = torch.as_tensor(rets, dtype=dtype, device=device)
    critic_loss = _compute_critic_loss_terms(
        critic, obs_t, ret_t, boss_targets, alpha_act2, alpha_act3, alpha_heart, aux_loss_coef, len(traj),
    )

    if getattr(net, "is_multihead", False) and hasattr(net, "encode_deck"):
        actor_loss = actor_loss + 0.02 * compute_deck_vicreg_loss(net.encode_deck(obs_t))

    return actor_loss, critic_loss


def prepare_macro_chunks(
    results: list,
    batch_advs: list[list[float]],
    batch_rets: list[list[float]],
    adv_mean: float,
    adv_std: float,
    aux_act3_target: str,
    use_is_ratio: bool,
    device: torch.device,
    dtype: torch.dtype,
    max_chunk_cands: int = 6144,
) -> tuple[list[dict], int]:
    """Split a macro batch into VRAM-safe candidate chunks (single chunk when `<= max_chunk_cands`)."""
    all_items: list[tuple] = []
    all_traj: list = []
    all_advs: list[float] = []
    all_rets: list[float] = []
    all_boss: list[list[float]] = []
    all_floors: list[float] = []

    for r, adv_list, ret_list in zip(results, batch_advs, batch_rets):
        traj = r.get("macro_traj", [])
        if not traj or not adv_list:
            continue
        run_floor = r.get("floor", 0)
        run_win = r.get("is_heart_win", False)
        run_act3_clear = r.get("is_act3_clear", False) or (run_floor >= 51)
        survived_act1 = 1.0 if (run_floor >= 17 or run_win or run_act3_clear) else 0.0
        survived_act2 = 1.0 if (run_floor >= 34 or run_win or run_act3_clear) else 0.0
        if aux_act3_target == "act4":
            survived_act3 = 1.0 if (run_floor >= 52 or run_win) else 0.0
        else:
            survived_act3 = 1.0 if (run_floor >= 51 or run_win or run_act3_clear) else 0.0
        heart_win = 1.0 if run_win else 0.0
        step_target = [survived_act1, survived_act2, survived_act3, heart_win]
        floor_norm = min(1.5, max(0.0, float(run_floor) / 55.0))

        for idx, item in enumerate(traj):
            all_items.append((item[0], item[1]))
            all_traj.append(item)
            all_advs.append((adv_list[idx] - adv_mean) / adv_std)
            all_rets.append(ret_list[idx])
            all_boss.append(step_target)
            all_floors.append(floor_norm)

    total_dec = len(all_traj)
    if total_dec == 0:
        return [], 0

    def _pack_slice(s_i: int, e_i: int) -> dict:
        sl_items = all_items[s_i:e_i]
        sl_traj = all_traj[s_i:e_i]
        sl_advs = all_advs[s_i:e_i]
        sl_rets = all_rets[s_i:e_i]
        sl_boss = all_boss[s_i:e_i]
        sl_floors = all_floors[s_i:e_i]
        lengths = [len(descs) for _obs, descs in sl_items]
        n_dec = len(lengths)
        max_k = max(lengths) if lengths else 0
        total_cands = sum(lengths)

        first_desc = None
        for (_obs, descs), k in zip(sl_items, lengths):
            if k <= 0:
                continue
            first_desc = int(np.asarray(descs[0], dtype=np.float32).shape[0])
            break

        desc_gpu = row_t = col_t = None
        if total_cands > 0 and first_desc is not None:
            desc_np = np.empty((total_cands, first_desc), dtype=np.float32)
            row_idx_np = np.empty(total_cands, dtype=np.int64)
            col_idx_np = np.empty(total_cands, dtype=np.int64)
            off = 0
            for row_i, ((_obs, descs), k) in enumerate(zip(sl_items, lengths)):
                if k <= 0:
                    continue
                d = np.asarray(descs, dtype=np.float32)
                if d.ndim != 2 or d.shape[0] != k:
                    d = np.stack([np.asarray(x, dtype=np.float32) for x in descs])
                desc_np[off : off + k] = d
                row_idx_np[off : off + k] = row_i
                col_idx_np[off : off + k] = np.arange(k, dtype=np.int64)
                off += k
            desc_gpu = torch.as_tensor(desc_np, dtype=dtype, device=device)
            row_t = torch.as_tensor(row_idx_np, dtype=torch.long, device=device)
            col_t = torch.as_tensor(col_idx_np, dtype=torch.long, device=device)

        valid_mask = torch.zeros((n_dec, max_k), dtype=torch.bool, device=device)
        if row_t is not None:
            valid_mask[row_t, col_t] = True

        obs_np = np.asarray([item[0] for item in sl_traj], dtype=np.float32)
        return {
            "n_dec": n_dec,
            "max_k": max_k,
            "total_cands": total_cands,
            "all_items": sl_items,
            "all_traj": sl_traj,
            "all_advs": sl_advs,
            "desc_gpu": desc_gpu,
            "row_t": row_t,
            "col_t": col_t,
            "valid_mask": valid_mask,
            "all_obs_t": torch.as_tensor(obs_np, dtype=dtype, device=device),
            "boss_targets_t": torch.as_tensor(np.asarray(sl_boss, dtype=np.float32), device=device),
            "floor_targets_t": torch.as_tensor(np.asarray(sl_floors, dtype=np.float32), device=device),
            "ret_t": torch.as_tensor(sl_rets, dtype=dtype, device=device),
        }

    chunks: list[dict] = []
    start = 0
    cand_acc = 0
    for i, (_obs, descs) in enumerate(all_items):
        cand_acc += len(descs)
        if cand_acc >= max_chunk_cands and i >= start:
            chunks.append(_pack_slice(start, i + 1))
            start = i + 1
            cand_acc = 0
    if start < total_dec:
        chunks.append(_pack_slice(start, total_dec))
    return chunks, total_dec


def prepare_macro_batch(
    results: list,
    batch_advs: list[list[float]],
    batch_rets: list[list[float]],
    adv_mean: float,
    adv_std: float,
    aux_act3_target: str,
    use_is_ratio: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> dict | None:
    """Single-chunk helper delegating to `prepare_macro_chunks`."""
    chunks, total_dec = prepare_macro_chunks(
        results, batch_advs, batch_rets, adv_mean, adv_std,
        aux_act3_target, use_is_ratio, device, dtype, max_chunk_cands=10**9,
    )
    return chunks[0] if (total_dec > 0 and chunks) else None


def batch_macro_loss(
    net: MacroScorer,
    critic: MacroCritic,
    results: list,
    batch_advs: list[list[float]],
    batch_rets: list[list[float]],
    adv_mean: float,
    adv_std: float,
    aux_act3_target: str = "clear",
    entropy_coef: float = 0.03,
    alpha_act2: float = 0.0,
    alpha_act3: float = 0.0,
    alpha_heart: float = 0.0,
    aux_loss_coef: float = 0.05,
    use_is_ratio: bool = False,
    clip_ratio: float = 0.2,
    diag: dict | None = None,
    prepared: dict | None = None,
    critic_loss_mode: str = "mse",
    ref_log_probs: tuple[torch.Tensor, torch.Tensor] | None = None,
    ref_out: list | None = None,
    log_r_bounds: tuple[float, float] | None = None,
    dual_clip_coef: float | None = None,
    aux_head_coef: float = 0.0,
    hl_detach: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    """Compute vectorized, batched Macro Actor and Critic losses across all runs in a batch."""
    p = next(net.parameters())
    device = p.device
    dtype = p.dtype

    prep = prepared
    if prep is None:
        prep = prepare_macro_batch(
            results, batch_advs, batch_rets, adv_mean, adv_std,
            aux_act3_target, use_is_ratio, device, dtype,
        )
    if prep is None:
        return None, None, 0

    all_obs_t = prep["all_obs_t"]
    e_deck_u = None
    use_bf16 = (device.type == "cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if prep["desc_gpu"] is not None and isinstance(net, MacroScorer) and hasattr(net, "score_decisions_grouped"):
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                flat_scores, e_deck_u = net.score_decisions_grouped(
                    all_obs_t, prep["desc_gpu"], prep["row_t"], return_deck_embed=True,
                )
        else:
            flat_scores, e_deck_u = net.score_decisions_grouped(
                all_obs_t, prep["desc_gpu"], prep["row_t"], return_deck_embed=True,
            )
        flat_scores = flat_scores.float()
        if e_deck_u is not None:
            e_deck_u = e_deck_u.float()
        scores_pad = flat_scores.new_zeros((prep["n_dec"], prep["max_k"])).index_put(
            (prep["row_t"], prep["col_t"]), flat_scores,
        )
        all_scores = (scores_pad, prep["valid_mask"])
    else:
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores_pad, valid_m = _score_items_for_policy(net, prep["all_items"])
        else:
            scores_pad, valid_m = _score_items_for_policy(net, prep["all_items"])
        all_scores = (scores_pad.float(), valid_m)

    actor_loss = _compute_macro_policy_and_entropy(
        all_scores, prep["all_traj"], prep["all_advs"], entropy_coef, use_is_ratio, clip_ratio, diag, dtype, device,
        ref_log_probs=ref_log_probs, ref_out=ref_out,
        log_r_bounds=log_r_bounds, dual_clip_coef=dual_clip_coef,
    )

    boss_targets_t = prep["boss_targets_t"]
    ret_t = prep["ret_t"]

    if getattr(net, "is_multihead", False) and hasattr(net, "encode_deck"):
        if e_deck_u is not None:
            deck_emb = e_deck_u
        elif use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                deck_emb = net.encode_deck(all_obs_t)
            deck_emb = deck_emb.float()
        else:
            deck_emb = net.encode_deck(all_obs_t)
        actor_loss = actor_loss + (0.02 * float(prep["n_dec"])) * compute_deck_vicreg_loss(deck_emb)

    if (
        float(aux_head_coef) > 0.0
        and getattr(net, "is_multihead", False)
        and hasattr(net, "predict_aux_survival")
        and boss_targets_t is not None
        and prep["n_dec"] > 0
    ):
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                aux_pred = net.predict_aux_survival(all_obs_t)
        else:
            aux_pred = net.predict_aux_survival(all_obs_t)
        if aux_pred is not None:
            aux_pred = aux_pred.float()
            tgt4 = boss_targets_t[:, :4].float()
            floor_t = (
                prep["floor_targets_t"].float()
                if "floor_targets_t" in prep
                else torch.zeros(prep["n_dec"], dtype=torch.float32, device=device)
            )
            aux_bce = F.binary_cross_entropy_with_logits(aux_pred[:, :4], tgt4, reduction="sum")
            aux_reg = F.smooth_l1_loss(aux_pred[:, 4], floor_t, reduction="sum", beta=0.1)
            aux_raw = aux_bce + aux_reg
            actor_loss = actor_loss + float(aux_head_coef) * aux_raw
            if diag is not None:
                diag["aux_survival_loss"] = float(aux_raw.detach().item() / float(max(1, prep["n_dec"])))

    critic_loss = _compute_critic_loss_terms(
        critic, all_obs_t, ret_t, boss_targets_t, alpha_act2, alpha_act3, alpha_heart, aux_loss_coef, prep["n_dec"],
        critic_loss_mode=critic_loss_mode, diag=diag, hl_detach=hl_detach,
    )
    return actor_loss, critic_loss, prep["n_dec"]


def make_fused_adam(opt_cls, params, device: torch.device | str | None = None, **kwargs):
    """Build Adam/AdamW with CUDA `fused=True` when supported, falling back safely."""
    params_list = list(params)
    dev_type = getattr(device, "type", str(device or "")).lower()
    if dev_type.startswith("cuda") and torch.cuda.is_available():
        try:
            return opt_cls(params_list, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return opt_cls(params_list, **kwargs)


def _clone_state_for_save(obj):
    if isinstance(obj, np.ndarray):
        return obj.copy()
    if torch.is_tensor(obj):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_state_for_save(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_state_for_save(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_state_for_save(v) for v in obj)
    return copy.deepcopy(obj) if isinstance(obj, set) else obj


class AsyncCheckpointSaver:
    """Single-thread non-blocking atomic checkpoint saver (`tmp` + `os.replace`)."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self.last_error: str | None = None
        self.saves_completed: int = 0

    def is_busy(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive())

    def wait(self, timeout: float | None = None) -> bool:
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            alive = self._thread.is_alive()
            if not alive:
                self._thread = None
            return not alive
        return True

    def submit_torch_save(self, state_obj, path: str | Path) -> None:
        self.wait()
        snap = _clone_state_for_save(state_obj)
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")

        def _worker() -> None:
            try:
                torch.save(snap, tmp)
                os.replace(tmp, dst)
                self.saves_completed += 1
                self.last_error = None
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                print(f"[CKPT-ASYNC][WARN] failed saving {dst}: {self.last_error}", flush=True)
                try:
                    if tmp.exists():
                        tmp.unlink()
                except Exception:
                    pass

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()


_AsyncCheckpointSaver = AsyncCheckpointSaver


def compute_campfire_gauge_loss(net: MacroScorer, weight: float = 0.005) -> torch.Tensor:
    """Zero-mean gauge regularizer across all 6 campfire action branches and health curve consistency."""
    p = next(net.parameters())
    device = p.device
    dtype = p.dtype
    if float(weight) <= 0.0:
        return torch.zeros((), device=device, dtype=dtype)

    obs = torch.zeros(OBS_DIM, device=device, dtype=dtype)
    obs[0] = 40.0 / 200.0
    obs[1] = 80.0 / 200.0
    obs[2] = 100.0 / 1800.0
    obs[3] = 25.0 / 60.0

    descs = []
    for a in range(6):
        d = _blank()
        d[OFF_DTYPE + DT_REST] = 1.0
        d[OFF_REST + a] = 1.0
        d[OFF_SPRICE] = 0.5
        descs.append(d)

    test_states = [obs]
    obs_deck = obs.clone()
    obs_deck[14] = 0.5
    obs_deck[15] = 0.4
    obs_deck[RELIC_BASE + 86] = 1.0
    test_states.append(obs_deck)

    d_r = _blank(); d_r[OFF_DTYPE + DT_REST] = 1.0; d_r[OFF_REST + 0] = 1.0
    d_s = _blank(); d_s[OFF_DTYPE + DT_REST] = 1.0; d_s[OFF_REST + 1] = 1.0; d_s[OFF_SPRICE] = 0.8

    items = [(obs, descs)]
    for s_base in test_states:
        s_100 = s_base.clone(); s_100[0] = s_100[1]
        d_r_100 = list(d_r); d_r_100[OFF_SPRICE] = 0.0
        s_85 = s_base.clone(); s_85[0] = s_85[1] * 0.85
        d_r_85 = list(d_r); d_r_85[OFF_SPRICE] = 0.15
        s_30 = s_base.clone(); s_30[0] = s_base[1] * 0.30
        d_r_30 = list(d_r); d_r_30[OFF_SPRICE] = 0.70
        items.append((s_100, [d_r_100, d_s]))
        items.append((s_85, [d_r_85, d_s]))
        items.append((s_30, [d_r_30, d_s]))

    all_sc = net.score_many(items)
    scores = all_sc[0]
    mean_score = scores.mean()
    gauge_loss = weight * torch.mean((scores - mean_score) ** 2)

    curve_loss = torch.tensor(0.0, device=device, dtype=dtype)
    for idx_s in range(len(test_states)):
        sc_100 = all_sc[1 + idx_s * 3]
        sc_85 = all_sc[1 + idx_s * 3 + 1]
        sc_30 = all_sc[1 + idx_s * 3 + 2]
        curve_loss = curve_loss + torch.relu(2.0 - (sc_100[1] - sc_100[0])) ** 2
        curve_loss = curve_loss + torch.relu(1.0 - (sc_85[1] - sc_85[0])) ** 2
        curve_loss = curve_loss + torch.relu(3.0 - (sc_30[0] - sc_30[1])) ** 2

    return gauge_loss + weight * curve_loss


def compute_card_draft_gauge_loss(net: MacroScorer, weight: float = 0.005) -> torch.Tensor:
    """Gauge regularizer preventing foundational defensive cards from collapsing below SKIP."""
    p = next(net.parameters())
    device = p.device
    dtype = p.dtype
    if float(weight) <= 0.0:
        return torch.zeros((), device=device, dtype=dtype)

    defense_cards = (
        "ShrugItOff", "FeelNoPain", "TrueGrit", "PowerThrough",
        "Barricade", "Impervious", "FlameBarrier", "Disarm", "GhostlyArmor",
    )

    batch_rows = []
    num_states = 3
    num_cards = len(defense_cards)

    for floor, hp in [(12, 55), (20, 50), (28, 45)]:
        o = [0.0] * OBS_DIM
        o[0] = hp / 200.0
        o[1] = 80.0 / 200.0
        o[2] = 120.0 / 1800.0
        o[3] = floor / 60.0
        if OBS_DIM >= BASE_OBS_DIM + STATS_DIM:
            o[BASE_OBS_DIM] = 12.0 / 50.0
            o[BASE_OBS_DIM + 1] = 0.60
            o[BASE_OBS_DIM + 2] = 0.35

        d_skip = _blank()
        d_skip[OFF_DTYPE + DT_CARD] = 1.0
        d_skip[OFF_PASS] = 1.0
        batch_rows.append(o + d_skip)

        for cname in defense_cards:
            d = _blank()
            d[OFF_DTYPE + DT_CARD] = 1.0
            d[OFF_CARD + card_idx(cname)] = 1.0
            batch_rows.append(o + d)

    batch_t = torch.tensor(batch_rows, dtype=dtype, device=device)
    scores = net(batch_t).reshape(num_states, 1 + num_cards)

    skip_scores = scores[:, 0:1]
    card_scores = scores[:, 1:]

    diff = card_scores - skip_scores
    violations = torch.relu(0.0 - diff)
    return weight * torch.mean(violations ** 2)


def check_campfire_profile(net: MacroScorer) -> str:
    """Diagnostic profile showing Rest vs Smith probabilities across HP levels."""
    p = next(net.parameters())
    device = p.device
    dtype = p.dtype
    test_hps = [0.15, 0.35, 0.50, 0.70, 0.85]
    res = []
    with torch.no_grad():
        for hp in test_hps:
            obs = torch.zeros(OBS_DIM, device=device, dtype=dtype)
            obs[0] = (80.0 * hp) / 200.0
            obs[1] = 80.0 / 200.0
            obs[3] = 25.0 / 60.0
            d_rest = _blank()
            d_rest[OFF_DTYPE + DT_REST] = 1.0
            d_rest[OFF_REST + 0] = 1.0
            d_rest[OFF_SPRICE] = min(1.0, max(0.0, 1.0 - hp))
            d_smith = _blank()
            d_smith[OFF_DTYPE + DT_REST] = 1.0
            d_smith[OFF_REST + 1] = 1.0
            d_smith[OFF_SPRICE] = 0.8
            scores = net.score(obs, [d_rest, d_smith])
            probs = torch.softmax(scores, dim=0)
            res.append(f"{int(hp * 100)}%HP:R{probs[0].item():.2f}/S{probs[1].item():.2f}")
    return " | ".join(res)


def check_campfire_all_options(net: MacroScorer) -> str:
    """Diagnostic profile showing relative selection probabilities across all 6 campfire options."""
    p = next(net.parameters())
    device = p.device
    dtype = p.dtype
    with torch.no_grad():
        obs = torch.zeros(OBS_DIM, device=device, dtype=dtype)
        obs[0] = 40.0 / 200.0
        obs[1] = 80.0 / 200.0
        obs[3] = 25.0 / 60.0
        descs = []
        for a in range(6):
            d = _blank()
            d[OFF_DTYPE + DT_REST] = 1.0
            d[OFF_REST + a] = 1.0
            d[OFF_SPRICE] = 0.5
            descs.append(d)
        scores = net.score(obs, descs)
        probs = torch.softmax(scores, dim=0)
        labels = ["R", "S", "Rec", "Lift", "Toke", "Dig"]
        return " | ".join(f"{lbl}:{probs[i].item():.2f}" for i, lbl in enumerate(labels))


def counterfactual_campfire_loss(
    net: MacroScorer,
    samples: list[dict],
    margin: float = 1.0,
    min_adv: float = 0.0,
    weight: float = 1.0,
) -> torch.Tensor | None:
    """Distil paired counterfactual campfire outcomes into the scorer."""
    usable = [s for s in samples if float(s.get("adv", 0.0)) > min_adv]
    if not usable:
        return None
    p = next(net.parameters())
    device, dtype = p.device, p.dtype
    losses = []
    for s in usable:
        obs = torch.tensor(s["obs"], dtype=dtype, device=device)
        descs = [torch.tensor(d, dtype=dtype, device=device) for d in s["descs"]]
        scores = net.score(obs, descs)
        target = int(s["target_idx"])
        if not 0 <= target < scores.numel():
            continue
        others = torch.cat([scores[:target], scores[target + 1:]])
        if others.numel() == 0:
            continue
        losses.append(torch.relu(margin - (scores[target] - others.max())))
    if not losses:
        return None
    return weight * torch.stack(losses).mean()


def reset_campfire_action_bias(net, target: str = "all") -> int:
    """Zero the first-layer weights that read the campfire action one-hot."""
    first = getattr(net, "net", None)[0] if getattr(net, "net", None) is not None else None
    if first is None or not hasattr(first, "weight"):
        return 0
    base = int(getattr(net, "obs_dim", OBS_DIM))
    if target == "recall":
        cols = [base + OFF_REST + 2]
    else:
        cols = [base + OFF_REST + i for i in range(W_REST)]
    if max(cols) >= first.weight.shape[1]:
        return 0
    first.weight.data[:, cols] = 0.0
    return len(cols) * first.weight.shape[0]


def export_macro_onnx(model: MacroScorer, out_path: str | Path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = copy.deepcopy(model).cpu()
    cpu_model.eval()
    dummy = torch.randn(1, INPUT_DIM)
    torch.onnx.export(
        cpu_model, dummy, str(out_path),
        input_names=["input"], output_names=["score"],
        dynamic_axes={"input": {0: "batch_size"}, "score": {0: "batch_size"}},
        opset_version=11,
    )
    print(f"[ONNX] MacroScorer exported successfully -> {out_path} ({os.path.getsize(out_path)} bytes)")


def export_battle_onnx(model: EntityTransformer, out_path: str | Path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(model, [str(out_path)])
    print(f"[ONNX] Combat EntityTransformer exported successfully -> {out_path} ({os.path.getsize(out_path)} bytes)")


def export_macro_critic_onnx(model: MacroCritic, out_path: str | Path):
    """Export MacroCritic ONNX with input ['obs'] and output ['value'] matching MacroCriticInference.java."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = copy.deepcopy(model).cpu()
    cpu_model.eval()
    obs_dim = int(getattr(cpu_model, "obs_dim", OBS_DIM))
    dummy = torch.randn(1, obs_dim)
    torch.onnx.export(
        cpu_model, dummy, str(out_path),
        input_names=["obs"], output_names=["value"],
        dynamic_axes={"obs": {0: "batch_size"}, "value": {0: "batch_size"}},
        opset_version=11,
    )
    print(f"[ONNX] MacroCritic exported successfully -> {out_path} ({os.path.getsize(out_path)} bytes)")


def _sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_buildinfo_props(path) -> dict:
    props = {}
    try:
        with open(path, "r", encoding="ascii", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                props[k.strip()] = v.strip()
    except OSError:
        pass
    return props


def try_production_deploy(macro_model, battle_model, best_floor: float, macro_critic=None) -> bool:
    """HARD GUARD (audit TRAIN_VS_REAL 2026-10-01, finding 3.1-6 / iron rule 5)."""
    res_dir = ROOT / "mod" / "src" / "main" / "resources"
    onnx_dest = res_dir / "ai_model.onnx"
    macro_dest = res_dir / "macro_model.onnx"
    critic_dest = res_dir / "macro_critic.onnx"
    buildinfo = res_dir / "buildinfo.properties"

    deploy_cmd = (
        "python scripts/deploy_model.py --tag <NEW_TAG> "
        "--ckpt checkpoints/coevolution/best_battle.pt "
        "--macro-ckpt checkpoints/coevolution/best_macro.pt"
    )

    def _refuse(reason: str, extra: str = "") -> bool:
        print("[EXPORT][AUTODEPLOY][REFUSED] production deploy from training was BLOCKED.", flush=True)
        print(f"[EXPORT][AUTODEPLOY][REFUSED] reason: {reason}", flush=True)
        if extra:
            print(f"[EXPORT][AUTODEPLOY][REFUSED] {extra}", flush=True)
        print(f"[EXPORT][AUTODEPLOY][REFUSED] iron rule 5: production deploys go through "
              f"`{deploy_cmd}` (it refreshes buildinfo.properties and rebuilds+verifies the jar).", flush=True)
        print("[EXPORT][AUTODEPLOY][REFUSED] the champion models are staged next to the checkpoints only; "
              "nothing was written to the mod resources.", flush=True)
        return False

    if os.environ.get("STSAI_ALLOW_AUTODEPLOY", "").strip() != "1":
        print("[EXPORT][AUTODEPLOY][REFUSED] STSAI_ALLOW_AUTODEPLOY is not set to 1.", flush=True)
        print("[EXPORT][AUTODEPLOY][REFUSED] reason: production deploy from inside training requires an explicit "
              "per-run opt-in (export STSAI_ALLOW_AUTODEPLOY=1).", flush=True)
        print(f"[EXPORT][AUTODEPLOY][REFUSED] reason: refusing to write ONNX into mod/src/main/resources/ without it "
              f"(best_floor={best_floor:.2f}).", flush=True)
        print(f"[EXPORT][AUTODEPLOY][REFUSED] use instead: {deploy_cmd}", flush=True)
        print("[EXPORT][AUTODEPLOY][REFUSED] the champion models are staged next to the checkpoints; "
              "nothing was written to the mod resources.", flush=True)
        return False

    if not buildinfo.exists():
        return _refuse(
            "mod/src/main/resources/buildinfo.properties is absent -- deploy_model.py has never "
            "certified this build, so there is no self-certified baseline to keep honest.",
            f"use instead: {deploy_cmd}",
        )
    if not onnx_dest.exists() or not macro_dest.exists():
        return _refuse(
            "mod/src/main/resources/{ai_model.onnx,macro_model.onnx} is missing -- nothing to verify "
            "the buildinfo hashes against.",
            f"use instead: {deploy_cmd}",
        )

    props = _read_buildinfo_props(buildinfo)
    recorded_battle = props.get("onnx.sha256", "")
    recorded_macro = props.get("macro_onnx.sha256", "")
    if not recorded_battle or not recorded_macro:
        return _refuse(
            "buildinfo.properties has no onnx.sha256 / macro_onnx.sha256 -- it was not written by "
            "deploy_model.py.",
            f"use instead: {deploy_cmd}",
        )

    live_battle = _sha256_of(onnx_dest)
    live_macro = _sha256_of(macro_dest)
    if live_battle != recorded_battle or live_macro != recorded_macro:
        return _refuse(
            "buildinfo.properties does not match the ONNX files it is supposed to certify "
            f"(ai_model.onnx sha256 {live_battle[:12]}... vs buildinfo {recorded_battle[:12]}...; "
            f"macro_model.onnx {live_macro[:12]}... vs {recorded_macro[:12]}...). "
            "The deployed build is not self-certified.",
            f"run {deploy_cmd} first so the resources and buildinfo agree, then re-run training.",
        )

    print("[EXPORT][AUTODEPLOY] opt-in present (STSAI_ALLOW_AUTODEPLOY=1) and the currently deployed "
          "resources are self-certified by buildinfo.properties -> writing champion ONNX.", flush=True)
    export_macro_onnx(macro_model, macro_dest)
    export_battle_onnx(battle_model, onnx_dest)
    if macro_critic is not None:
        export_macro_critic_onnx(macro_critic, critic_dest)
    pkg_macro = ROOT / "mod" / "build" / "package" / "macro_model.onnx"
    pkg_battle = ROOT / "mod" / "build" / "package" / "ai_model.onnx"
    pkg_critic = ROOT / "mod" / "build" / "package" / "macro_critic.onnx"
    if pkg_macro.parent.exists():
        export_macro_onnx(macro_model, pkg_macro)
    if pkg_battle.parent.exists():
        export_battle_onnx(battle_model, pkg_battle)
    if macro_critic is not None and pkg_critic.parent.exists():
        export_macro_critic_onnx(macro_critic, pkg_critic)

    new_battle = _sha256_of(onnx_dest)
    new_macro = _sha256_of(macro_dest)
    new_critic = _sha256_of(critic_dest) if critic_dest.exists() else None
    lines = []
    with open(buildinfo, "r", encoding="ascii", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if s.startswith("onnx.sha256="):
                lines.append(f"onnx.sha256={new_battle}")
            elif s.startswith("macro_onnx.sha256="):
                lines.append(f"macro_onnx.sha256={new_macro}")
            elif new_critic is not None and s.startswith("macro_critic.sha256="):
                lines.append(f"macro_critic.sha256={new_critic}")
            else:
                lines.append(line.rstrip("\n"))
    with open(buildinfo, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[EXPORT][AUTODEPLOY] wrote champion ONNX into mod resources and refreshed buildinfo hashes "
          f"(ai={new_battle[:12]}..., macro={new_macro[:12]}...).", flush=True)
    print("[EXPORT][AUTODEPLOY][WARN] the mod JAR was NOT rebuilt. Until "
          f"`{deploy_cmd}` runs, the shipped jar still carries the PREVIOUS buildinfo -- "
          "do not treat this as a deployment.", flush=True)
    return True


def safe_export_models(
    macro_model,
    battle_model,
    ckdir: Path,
    best_floor: float,
    allow_production_deploy: bool = False,
    macro_critic=None,
):
    staging_dir = ckdir / "staging_onnx"
    staging_dir.mkdir(parents=True, exist_ok=True)
    export_macro_onnx(macro_model, staging_dir / "macro_model.onnx")
    export_battle_onnx(battle_model, staging_dir / "ai_model.onnx")
    if macro_critic is not None:
        export_macro_critic_onnx(macro_critic, staging_dir / "macro_critic.onnx")
    print(f"[EXPORT] Champion models exported to staging: {staging_dir}", flush=True)

    if allow_production_deploy and best_floor >= 25.0:
        try_production_deploy(macro_model, battle_model, best_floor, macro_critic=macro_critic)
    else:
        reason = "--no-export specified" if not allow_production_deploy else f"best_floor={best_floor:.2f} < 25.0 gate"
        print(f"[EXPORT] Production mod resources protected ({reason}). Staging models available in {staging_dir}", flush=True)


class EMA:
    """Exponential Moving Average of model parameters for evaluation and inference."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.98):
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    def update(self, model: torch.nn.Module):
        with torch.no_grad():
            for p_ema, p in zip(self.shadow.parameters(), model.parameters()):
                p_ema.data.mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)


def parse_eval_task(task) -> dict:
    """Decode an EVAL worker task into named fields."""
    ev = {
        "search_value": "rollout",
        "run_value_path": "",
        "horizon_turns": 2,
        "horizon_steps": 12,
        "dets": 3,
        "search_prior": None,
    }
    if len(task) >= 6:
        _, seed, mcts_sims, asc, tag, eval_mode = task[:6]
        if len(task) >= 7 and task[6] is not None:
            ev["search_value"] = str(task[6])
        if len(task) >= 8 and task[7]:
            ev["run_value_path"] = str(task[7])
        if len(task) >= 9 and task[8] is not None:
            ev["horizon_turns"] = int(task[8])
        if len(task) >= 10 and task[9] is not None:
            ev["horizon_steps"] = int(task[9])
        if len(task) >= 11 and task[10] is not None:
            ev["dets"] = int(task[10])
        if len(task) >= 12 and task[11] is not None:
            ev["search_prior"] = bool(task[11])
    else:
        _, seed, mcts_sims, asc, tag = task
        eval_mode = "search" if tag == "dyn" else "pure"
    ev.update({"seed": seed, "mcts_sims": mcts_sims, "asc": asc, "tag": tag,
               "eval_mode": eval_mode})
    return ev


def caliber_instrument_mismatch(ckpt_caliber_sims, run_caliber_sims, explicit_best_score=False) -> str:
    """Why a run must NOT promote on the baselines it just inherited ("" = fine)."""
    if explicit_best_score:
        return ""
    if ckpt_caliber_sims is None:
        return ""
    try:
        ck = int(ckpt_caliber_sims)
        run = int(run_caliber_sims)
    except (TypeError, ValueError):
        return ""
    if ck == run:
        return ""
    return (f"inherited baselines were measured at {ck} sims, this run evaluates at "
            f"{run} sims")


def caliber_needs_explicit_baseline(
    caliber_seeds: str,
    best_score,
    load_macro: str | None,
    search_value: str = "rollout",
) -> bool:
    """Whether the operator must supply --best-score for the requested instrument."""
    if best_score is not None:
        return False
    if not load_macro:
        return caliber_seeds == "independent" or search_value != "rollout"
    try:
        ck = torch.load(load_macro, map_location="cpu", weights_only=False)
    except Exception:
        return True
    recorded_value = str(ck.get("eval_caliber_search_value", "rollout") or "rollout")
    if recorded_value != search_value:
        return True
    if caliber_seeds != "independent":
        return False
    return str(ck.get("eval_caliber_instrument", "") or "") != "independent"


def sealed_baseline_reset(
    best_sealed_floor: float,
    best_sealed_win_rate: float,
    ck_sealed_epoch: str,
    sim_version: str,
    ck_sealed_search_value: str = "rollout",
    search_value: str = "rollout",
) -> tuple[float, float, str]:
    """Zero the sealed-set baseline unless it was PRODUCED in the current sim epoch."""
    if best_sealed_floor <= 0.0 and best_sealed_win_rate <= 0.0:
        return best_sealed_floor, best_sealed_win_rate, ""
    if str(ck_sealed_search_value or "rollout") != str(search_value or "rollout"):
        return 0.0, 0.0, (f"sealed baseline was measured with battle search value "
                          f"'{ck_sealed_search_value or 'rollout'}', not '{search_value}' -> reset "
                          f"(a different searcher is a different instrument)")
    if str(ck_sealed_epoch or "") == str(sim_version or ""):
        return best_sealed_floor, best_sealed_win_rate, ""
    reason = (f"sealed baseline {best_sealed_floor:.2f}/{best_sealed_win_rate:.1%} has epoch "
              f"provenance '{ck_sealed_epoch or 'UNKNOWN'}', not '{sim_version}' -> reset to "
              f"0.00/0.0% (cross-epoch comparisons are invalid)")
    return 0.0, 0.0, reason


def inspect_grpo_groups(results: list[dict], expected_group_size: int = 1) -> dict[str, int]:
    """Summarize seed-group completeness inside a collected batch."""
    counts: dict = {}
    for r in results:
        if not isinstance(r, dict):
            continue
        gid = r.get("seed_group_id")
        if gid is not None and r.get("macro_traj"):
            counts[gid] = counts.get(gid, 0) + 1
    exp = max(1, int(expected_group_size or 1))
    return {
        "total_groups": len(counts),
        "complete_groups": sum(1 for c in counts.values() if c >= exp and c >= 2),
        "split_groups": sum(1 for c in counts.values() if exp > 1 and c < exp),
        "singleton_groups": sum(1 for c in counts.values() if c < 2),
    }


def collect_grpo_batch(
    pending_train_results: list[dict],
    get_result_fn,
    target_n: int,
    seed_group_size: int,
    total_games: int | None = None,
) -> list[dict]:
    """Collect `target_n` results without splitting paired GRPO seed groups across batches."""
    if target_n <= 0:
        return []
    k_grp = max(1, int(seed_group_size or 1))
    if k_grp <= 1:
        results: list[dict] = []
        while len(results) < target_n:
            if pending_train_results:
                results.append(pending_train_results.pop(0))
                continue
            item = get_result_fn()
            if item is None:
                break
            results.append(item)
        return results

    def _expected_sz(gid) -> int:
        if total_games is not None and isinstance(gid, tuple) and len(gid) >= 1 and isinstance(gid[0], int):
            g_start = int(gid[0]) * k_grp
            return max(1, min(k_grp, int(total_games) - g_start))
        return k_grp

    def _pick_exact_indices(groups: list[list[dict]], n_ungrouped: int, goal: int) -> tuple[list[int], int] | None:
        if goal == 0:
            return [], 0
        dp: dict[int, list[int]] = {0: []}
        for idx, grp in enumerate(groups):
            sz = len(grp)
            if sz > goal:
                continue
            for prev_sum in list(dp.keys()):
                nxt = prev_sum + sz
                if nxt <= goal and nxt not in dp:
                    dp[nxt] = dp[prev_sum] + [idx]
        if goal in dp:
            return dp[goal], 0
        if n_ungrouped > 0:
            for s in sorted(dp.keys(), reverse=True):
                need_u = goal - s
                if 0 < need_u <= n_ungrouped:
                    return dp[s], need_u
        return None

    ready_groups: list[list[dict]] = []
    ungrouped: list[dict] = []
    buckets: dict = {}
    picked: tuple[list[int], int] | None = None
    while True:
        picked = _pick_exact_indices(ready_groups, len(ungrouped), target_n)
        if picked is not None:
            break
        if pending_train_results:
            item = pending_train_results.pop(0)
        else:
            item = get_result_fn()
            if item is None:
                break
        gid = item.get("seed_group_id") if isinstance(item, dict) else None
        if gid is None:
            ungrouped.append(item)
            continue
        grp = buckets.setdefault(gid, [])
        grp.append(item)
        if len(grp) >= _expected_sz(gid):
            ready_groups.append(buckets.pop(gid))

    if picked is not None:
        picked_idxs, n_take_u = picked
        picked_set = set(picked_idxs)
        results = []
        for idx in picked_idxs:
            results.extend(ready_groups[idx])
        if n_take_u > 0:
            results.extend(ungrouped[:n_take_u])
            ungrouped = ungrouped[n_take_u:]
        leftover: list[dict] = []
        for idx, grp in enumerate(ready_groups):
            if idx not in picked_set:
                leftover.extend(grp)
        leftover.extend(ungrouped)
        for grp in buckets.values():
            leftover.extend(grp)
        if leftover:
            pending_train_results[:0] = leftover
        return results

    results = []
    used_idx: set[int] = set()
    for idx, grp in enumerate(ready_groups):
        if len(results) + len(grp) <= target_n:
            results.extend(grp)
            used_idx.add(idx)
    if ungrouped and len(results) < target_n:
        take_u = min(len(ungrouped), target_n - len(results))
        results.extend(ungrouped[:take_u])
        ungrouped = ungrouped[take_u:]
    leftover_ready = [grp for idx, grp in enumerate(ready_groups) if idx not in used_idx]
    if len(results) < target_n and buckets:
        for gid_k in list(buckets.keys()):
            if len(results) >= target_n:
                break
            grp = buckets[gid_k]
            need = target_n - len(results)
            if len(grp) <= need:
                results.extend(buckets.pop(gid_k))
            else:
                results.extend(grp[:need])
                buckets[gid_k] = grp[need:]
    if not results and leftover_ready and target_n > 0:
        grp0 = leftover_ready.pop(0)
        results.extend(grp0[:target_n])
        if len(grp0) > target_n:
            leftover_ready.insert(0, grp0[target_n:])
    leftover = []
    for grp in leftover_ready:
        leftover.extend(grp)
    leftover.extend(ungrouped)
    for grp in buckets.values():
        leftover.extend(grp)
    if leftover:
        pending_train_results[:0] = leftover
    return results


def game_decision_count(r: dict) -> int:
    """Total battle + macro decisions recorded for one finished game result."""
    fb = r.get("flat_battle")
    b_dec = len(fb["obs"]) if isinstance(fb, dict) and "obs" in fb else len(r.get("battle_traj", []))
    return int(b_dec) + int(len(r.get("macro_traj", [])))


def collect_decision_batch(
    next_result_fn,
    enqueue_fn,
    target_decisions: int,
    slot_cap: int,
    done: int,
    total_games: int,
    outstanding: int,
    next_task_idx: int,
    games: list[int],
    est_dec_per_game: float,
) -> tuple[list[dict], int, int, int, float]:
    """Collect on-policy games in synchronized waves until accumulated decisions reach `target_decisions`."""
    results: list[dict] = []
    batch_decisions = 0
    while batch_decisions < target_decisions and (done + len(results)) < total_games:
        rem_games = total_games - (done + len(results))
        need_g = max(1, int(math.ceil((target_decisions - batch_decisions) / max(30.0, est_dec_per_game))))
        wave_target = min(slot_cap, rem_games, need_g)
        while outstanding < wave_target and next_task_idx < total_games:
            enqueue_fn(games[next_task_idx])
            next_task_idx += 1
            outstanding += 1
        if outstanding <= 0:
            break
        while outstanding > 0:
            r = next_result_fn()
            outstanding -= 1
            results.append(r)
            g_dec = game_decision_count(r)
            batch_decisions += g_dec
            if g_dec > 0:
                est_dec_per_game = 0.95 * est_dec_per_game + 0.05 * float(g_dec)
            projected = batch_decisions + outstanding * est_dec_per_game
            while projected < target_decisions and outstanding < slot_cap and next_task_idx < total_games:
                enqueue_fn(games[next_task_idx])
                next_task_idx += 1
                outstanding += 1
                projected = batch_decisions + outstanding * est_dec_per_game
    return results, batch_decisions, outstanding, next_task_idx, est_dec_per_game


def run_macro_ppo_update(
    macro_net: MacroScorer,
    macro_critic: MacroCritic,
    ema_macro: EMA,
    opt_macro: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    results: list[dict],
    alpha_act2: float,
    alpha_act3: float,
    alpha_heart: float,
    args,
    macro_replay: MacroReplayBuffer | None = None,
    campfire_cf_samples: list[dict] | None = None,
    entropy_coef: float | None = None,
    target_kl: float | None = None,
    current_game: int = 0,
    campfire_cf_mult: float = 1.0,
    deck_cf_samples: list[dict] | None = None,
    deck_cf_coef: float = 0.0,
    hl_detach: bool | None = None,
) -> dict:
    """Run GAE, optional replay augmentation, KL-guarded multi-epoch macro actor+critic updates, and EMA sync."""
    res_trajs = [r["macro_traj"] for r in results]
    rp_items: list = []
    if macro_replay is not None and len(macro_replay) > 0:
        rp_items = macro_replay.sample(
            int(getattr(args, "macro_replay", 0)),
            current_game=int(current_game),
            return_meta=True,
        )
    rp_trajs = [it["macro_traj"] for it in rp_items]

    all_gae_advs, all_gae_rets = compute_gae_batch(
        macro_critic,
        res_trajs + rp_trajs,
        gamma=0.995,
        gae_lambda=0.98,
        alpha_act2=alpha_act2,
        alpha_act3=alpha_act3,
        alpha_heart=alpha_heart,
        unshaped_returns=True,
    )
    n_res = len(res_trajs)
    batch_advs = all_gae_advs[:n_res]
    batch_rets = all_gae_rets[:n_res]

    macro_results, macro_advs, macro_rets = results, batch_advs, batch_rets
    rp_n = len(rp_items)
    rp_steps = sum(len(tr) for tr in rp_trajs)
    if rp_n:
        macro_results = list(results) + list(rp_items)
        macro_advs = list(batch_advs) + all_gae_advs[n_res:]
        macro_rets = list(batch_rets) + all_gae_rets[n_res:]

    flat_advs = [adv for a_list in macro_advs for adv in a_list]
    if len(flat_advs) > 1:
        adv_arr = np.asarray(flat_advs, dtype=np.float32)
        adv_mean = float(adv_arr.mean())
        adv_std = max(1e-6, float(adv_arr.std(ddof=1)))
    else:
        adv_mean, adv_std = 0.0, 1.0

    grpo_c = max(0.0, min(1.0, float(getattr(args, "macro_grpo_coef", 0.0) or 0.0)))
    grpo_expected = max(1, int(getattr(args, "macro_seed_group_size", 1) or 1))
    grpo_groups = 0
    grpo_split_groups = 0
    grpo_singleton_groups = 0
    grpo_within_stds: list[float] = []
    norm_advs: list[list[float]] = [
        [(float(a) - adv_mean) / adv_std for a in a_list]
        for a_list in macro_advs
    ]
    if grpo_c > 0.0 and n_res >= 2:
        by_group: dict = {}
        for i in range(n_res):
            gid = results[i].get("seed_group_id") if isinstance(results[i], dict) else None
            if gid is not None and res_trajs[i]:
                by_group.setdefault(gid, []).append(i)
        for idxs in by_group.values():
            if grpo_expected > 1 and len(idxs) < grpo_expected:
                grpo_split_groups += 1
            if len(idxs) < 2:
                grpo_singleton_groups += 1
                continue
            rets_g = [
                sum((0.995 ** t) * float(step[3]) for t, step in enumerate(res_trajs[i]))
                for i in idxs
            ]
            g_arr = np.asarray(rets_g, dtype=np.float32)
            g_mean = float(g_arr.mean())
            g_std = float(g_arr.std(ddof=1))
            grpo_groups += 1
            grpo_within_stds.append(g_std)
            for k_loc, i in enumerate(idxs):
                a_grpo = float(np.clip((rets_g[k_loc] - g_mean) / g_std, -4.0, 4.0)) if g_std > 1e-6 else 0.0
                norm_advs[i] = [(1.0 - grpo_c) * ga + grpo_c * a_grpo for ga in norm_advs[i]]
        if grpo_split_groups > 0:
            print(
                f"[GRPO][WARN] {grpo_split_groups}/{len(by_group)} seed groups split/incomplete "
                f"in batch (expected group_size={grpo_expected}; singletons={grpo_singleton_groups})",
                flush=True,
            )

    prep_advs = norm_advs
    prep_adv_mean, prep_adv_std = 0.0, 1.0

    macro_epochs = max(1, int(getattr(args, "macro_epochs", 1)))
    if macro_epochs > 1 and not getattr(args, "macro_is_ratio", False):
        raise RuntimeError(
            "--macro-epochs > 1 without --macro-is-ratio reached the "
            "trainer; refusing to silently train 1 pass"
        )

    tot_macro_loss = None
    camp_loss = None
    card_gauge_loss = None
    macro_has_steps = False
    est_diag: dict = {}
    grpo_within_std_val = float(np.mean(grpo_within_stds)) if grpo_within_stds else 0.0
    aux_head_coef = float(getattr(args, "macro_aux_head_coef", 0.0) or 0.0)

    p_macro = next(macro_net.parameters())
    prepared_chunks, total_macro_steps = prepare_macro_chunks(
        macro_results, prep_advs, macro_rets,
        adv_mean=prep_adv_mean, adv_std=prep_adv_std,
        aux_act3_target=getattr(args, "aux_act3_target", "clear"),
        use_is_ratio=bool(args.macro_is_ratio),
        device=p_macro.device, dtype=p_macro.dtype,
    )

    eff_ent = float(entropy_coef if entropy_coef is not None else getattr(args, "macro_entropy", 0.03))
    eff_tkl = float(target_kl if target_kl is not None else getattr(args, "macro_target_kl", 0.0))
    eff_hl_detach = bool(getattr(args, "hl_detach", False) if hl_detach is None else hl_detach)
    critic_loss_mode = str(getattr(args, "macro_critic_loss", "mse") or "mse")
    epochs_ran = 0
    kl_sum_last = 0.0
    ev_sum_last = 0.0
    ev_steps_last = 0
    macro_skipped_nonfinite = 0
    last_macro_grad_norm = 0.0

    for macro_epoch in range(macro_epochs):
        if macro_epoch > 0 and eff_tkl > 0.0 and kl_sum_last > 1.5 * eff_tkl:
            break
        epochs_ran += 1
        opt_macro.zero_grad(set_to_none=True)
        opt_critic.zero_grad(set_to_none=True)
        est_diag = {
            "is_ratio_enabled": False,
            "grpo_groups": int(grpo_groups),
            "grpo_split_groups": int(grpo_split_groups),
            "grpo_singleton_groups": int(grpo_singleton_groups),
            "grpo_within_std": float(grpo_within_std_val),
        }
        if total_macro_steps > 0 and prepared_chunks:
            macro_has_steps = True
            loss_acc_val = 0.0
            r_mean_sum = 0.0
            r_min_acc = float("inf")
            r_max_acc = float("-inf")
            clip_sum = 0.0
            kl_acc = 0.0
            beh_kl_acc = 0.0
            ratio_steps = 0
            kl_steps = 0
            ev_sum = 0.0
            ev_steps = 0
            aux_surv_acc = 0.0
            aux_surv_steps = 0
            for prep_chunk in prepared_chunks:
                c_diag: dict = {}
                ref_out = [] if macro_epoch == 0 else None
                c_act_loss, c_crit_loss, c_steps = batch_macro_loss(
                    macro_net,
                    macro_critic,
                    macro_results,
                    prep_advs,
                    macro_rets,
                    adv_mean=prep_adv_mean,
                    adv_std=prep_adv_std,
                    aux_act3_target=getattr(args, "aux_act3_target", "clear"),
                    entropy_coef=eff_ent,
                    alpha_act2=alpha_act2,
                    alpha_act3=alpha_act3,
                    alpha_heart=alpha_heart,
                    aux_loss_coef=0.05,
                    use_is_ratio=bool(args.macro_is_ratio),
                    clip_ratio=float(args.macro_clip_ratio),
                    diag=c_diag,
                    prepared=prep_chunk,
                    critic_loss_mode=critic_loss_mode,
                    ref_log_probs=prep_chunk.get("_ref_lp") if macro_epoch > 0 else None,
                    ref_out=ref_out,
                    log_r_bounds=(-10.0, 4.0),
                    dual_clip_coef=3.0,
                    aux_head_coef=aux_head_coef,
                    hl_detach=eff_hl_detach,
                )
                if ref_out:
                    prep_chunk["_ref_lp"] = ref_out[0]
                if c_act_loss is not None and c_steps > 0:
                    chunk_loss = (c_act_loss + 0.5 * c_crit_loss) / float(total_macro_steps)
                    chunk_loss.backward()
                    loss_acc_val += float(chunk_loss.detach().item())
                    if "critic_ev" in c_diag:
                        ev_sum += float(c_diag["critic_ev"]) * c_steps
                        ev_steps += c_steps
                    if "aux_survival_loss" in c_diag:
                        aux_surv_acc += float(c_diag["aux_survival_loss"]) * c_steps
                        aux_surv_steps += c_steps
                    if "approx_kl" in c_diag:
                        kl_acc += float(c_diag["approx_kl"]) * c_steps
                        kl_steps += c_steps
                    if c_diag.get("is_ratio_enabled"):
                        est_diag["is_ratio_enabled"] = True
                        r_mean_sum += float(c_diag["ratio_mean"]) * c_steps
                        r_min_acc = min(r_min_acc, float(c_diag["ratio_min"]))
                        r_max_acc = max(r_max_acc, float(c_diag["ratio_max"]))
                        clip_sum += float(c_diag["clip_frac"]) * c_steps
                        beh_kl_acc += float(c_diag.get("beh_kl", 0.0)) * c_steps
                        ratio_steps += c_steps

            if aux_surv_steps > 0:
                est_diag["aux_survival_loss"] = aux_surv_acc / aux_surv_steps

            if kl_steps > 0:
                est_diag["approx_kl"] = kl_acc / kl_steps
                kl_sum_last = float(est_diag["approx_kl"])
            if ratio_steps > 0:
                est_diag["ratio_mean"] = r_mean_sum / ratio_steps
                est_diag["ratio_min"] = r_min_acc
                est_diag["ratio_max"] = r_max_acc
                est_diag["clip_frac"] = clip_sum / ratio_steps
                est_diag["beh_kl"] = beh_kl_acc / ratio_steps
            if ev_steps > 0:
                ev_sum_last = ev_sum
                ev_steps_last = ev_steps
                est_diag["critic_ev"] = ev_sum / ev_steps

            eff_camp_gauge_w = float(args.macro_campfire_gauge_coef) * max(1.0, float(campfire_cf_mult))
            if eff_camp_gauge_w <= 0.0 and float(campfire_cf_mult) > 1.05:
                eff_camp_gauge_w = 0.002 * (float(campfire_cf_mult) - 1.0)
            camp_loss = compute_campfire_gauge_loss(macro_net, weight=eff_camp_gauge_w)
            card_gauge_loss = compute_card_draft_gauge_loss(macro_net, weight=args.macro_card_gauge_coef)
            cf_loss = None
            eff_cf_coef = float(args.campfire_cf_coef) * max(1.0, float(campfire_cf_mult))
            if campfire_cf_samples and eff_cf_coef > 0.0:
                cf_loss = counterfactual_campfire_loss(
                    macro_net,
                    campfire_cf_samples,
                    weight=eff_cf_coef,
                    min_adv=args.campfire_cf_min_adv,
                )
            deck_cf_loss = None
            if macro_epoch == 0 and deck_cf_samples and float(deck_cf_coef) > 0.0:
                from slay_next.training.deck_cf_oracle import counterfactual_deck_loss
                deck_cf_loss = counterfactual_deck_loss(
                    macro_net,
                    deck_cf_samples,
                    weight=float(deck_cf_coef),
                )
            reg_loss = camp_loss + card_gauge_loss
            if cf_loss is not None:
                reg_loss = reg_loss + cf_loss
            if deck_cf_loss is not None:
                reg_loss = reg_loss + deck_cf_loss
            if (
                eff_camp_gauge_w > 0.0
                or float(args.macro_card_gauge_coef) > 0.0
                or cf_loss is not None
                or deck_cf_loss is not None
            ):
                reg_loss.backward()
                loss_acc_val += float(reg_loss.detach().item())
            tot_macro_loss = torch.tensor(loss_acc_val, device=p_macro.device, dtype=p_macro.dtype)
            m_gnorm, m_skipped = guarded_opt_step(macro_net, opt_macro, max_norm=1.0)
            c_gnorm, c_skipped = guarded_opt_step(macro_critic, opt_critic, max_norm=1.0)
            last_macro_grad_norm = float(m_gnorm)
            if m_skipped or c_skipped:
                macro_skipped_nonfinite += 1
            if (not c_skipped) and hasattr(macro_critic, "hl_res_scale") and macro_critic.hl_res_scale is not None:
                macro_critic.hl_res_scale.data.clamp_(min=0.0)

    if macro_has_steps:
        ema_macro.update(macro_net)
    est_diag["epochs_ran"] = int(epochs_ran)
    est_diag["skipped_nonfinite"] = int(macro_skipped_nonfinite)
    est_diag["macro_grad_norm"] = float(last_macro_grad_norm)
    if ev_steps_last > 0 and "critic_ev" not in est_diag:
        est_diag["critic_ev"] = ev_sum_last / ev_steps_last

    if macro_replay is not None:
        added = 0
        for r in results:
            if macro_replay.add(
                r.get("macro_traj", []),
                reached_act4=bool(r.get("is_act3_clear")) or int(r.get("act", 0) or 0) >= 4,
                heart_win=bool(r.get("is_heart_win")),
                reached_act3=int(r.get("act", 0) or 0) >= 3 or int(r.get("floor", 0) or 0) >= 34,
                birth_game=int(current_game),
                floor=int(r.get("floor", 0) or 0),
                is_act3_clear=bool(r.get("is_act3_clear")),
            ):
                added += 1
        print("[MACRO-REPLAY] sampled %d trajs / %d steps into the loss | pushed %d | buffer %s"
              % (rp_n, rp_steps, added, macro_replay.describe()), flush=True)

    if p_macro.device.type == "cuda" and torch.cuda.memory_reserved() > 2_500_000_000:
        torch.cuda.empty_cache()

    return {
        "tot_macro_loss": tot_macro_loss,
        "camp_loss": camp_loss,
        "card_gauge_loss": card_gauge_loss,
        "macro_has_steps": macro_has_steps,
        "est_diag": est_diag,
    }


def build_macro_checkpoint_payload(
    macro_net: MacroScorer,
    macro_critic: MacroCritic,
    ema_macro: EMA,
    done_now: int,
    best_floor: float,
    best_fixed: float,
    best_score: float,
    best_sealed_floor: float,
    best_sealed_per_seed: dict,
    best_sealed_win_rate: float,
    provenance: dict,
    eval_bsv: str,
    lifetime_games: int,
    parent_checkpoint: str | None,
    eval_caliber_sims: int,
    caliber_eval_seeds: list[int],
    caliber_instrument: str,
    sealed_sha: str,
    sched_macro,
    sched_critic,
    sched_battle,
    ema_act1_rate,
    ema_act2_rate,
    ema_act3_rate,
    alpha_act2: float,
    alpha_act3: float,
    alpha_heart: float,
    current_scaffold_keys: int,
    ema_act4_reach: float | None,
    extra_state: dict | None = None,
) -> dict:
    """Build a canonical macro checkpoint dict shared across latest/best/emergency saves."""
    payload = {
        "net": macro_net.state_dict(),
        "critic": macro_critic.state_dict(),
        "ema": ema_macro.shadow.state_dict(),
        "done": int(done_now),
        "best_floor": float(best_floor),
        "best_fixed": float(best_fixed),
        "best_score": float(best_score),
        "best_sealed_floor": float(best_sealed_floor),
        "provenance": provenance,
        "best_sealed_epoch": SIM_VERSION,
        "best_sealed_search_value": str(eval_bsv),
        "lifetime_games": int(lifetime_games),
        "parent_checkpoint": parent_checkpoint,
        "best_sealed_per_seed": dict(best_sealed_per_seed),
        "best_sealed_win_rate": float(best_sealed_win_rate),
        "best_score_epoch": SIM_VERSION,
        "eval_caliber_mode": "search",
        "eval_caliber_sims": int(eval_caliber_sims),
        "eval_caliber_seeds": list(caliber_eval_seeds),
        "eval_caliber_instrument": caliber_instrument,
        "eval_caliber_search_value": str(eval_bsv),
        "sealed_eval_sha": str(sealed_sha),
        "sched_macro": sched_macro.state_dict() if sched_macro is not None else None,
        "sched_critic": sched_critic.state_dict() if sched_critic is not None else None,
        "sched_battle": sched_battle.state_dict() if sched_battle is not None else None,
        "ema_act1_rate": ema_act1_rate,
        "ema_act2_rate": ema_act2_rate,
        "ema_act3_rate": ema_act3_rate,
        "alpha_act2": float(alpha_act2),
        "alpha_act3": float(alpha_act3),
        "alpha_heart": float(alpha_heart),
        "scaffold_keys": int(current_scaffold_keys),
        "ema_act4_reach": float(ema_act4_reach) if ema_act4_reach is not None else 0.0,
        "sim_version": SIM_VERSION,
    }
    if isinstance(extra_state, dict):
        payload.update(extra_state)
    return payload


def build_battle_checkpoint_payload(
    battle_net: EntityTransformer,
    ema_battle: EMA,
    done_now: int,
    best_floor: float,
    best_sealed_floor: float,
    best_sealed_per_seed: dict,
    best_sealed_win_rate: float,
    provenance: dict,
    eval_bsv: str,
    lifetime_games: int,
    parent_checkpoint: str | None,
) -> dict:
    """Build a canonical battle checkpoint dict shared across latest/best/emergency saves."""
    return {
        "model_state_dict": battle_net.state_dict(),
        "ema": ema_battle.shadow.state_dict(),
        "done": int(done_now),
        "best_floor": float(best_floor),
        "best_sealed_floor": float(best_sealed_floor),
        "provenance": provenance,
        "best_sealed_epoch": SIM_VERSION,
        "best_sealed_search_value": str(eval_bsv),
        "lifetime_games": int(lifetime_games),
        "parent_checkpoint": parent_checkpoint,
        "best_sealed_per_seed": dict(best_sealed_per_seed),
        "best_sealed_win_rate": float(best_sealed_win_rate),
        "sim_version": SIM_VERSION,
    }


def summarize_eval_tracks(
    summarize_fn,
    eval_fixed: list[dict],
    eval_caliber: list[dict],
    eval_dyn: list[dict],
    track1_seeds: list[int],
    caliber_seeds: list[int],
    cur_best_fixed: float,
    eval_dynamic_search: bool,
) -> dict:
    """Aggregate async/sync eval track outputs into a uniform gate-ready summary."""
    stat_fixed = summarize_fn(eval_fixed)
    avg_fixed = stat_fixed["avg_floor"]
    stat_caliber = summarize_fn(eval_caliber)
    avg_caliber = stat_caliber["avg_floor"]
    base_gate = 16.5
    gate = max(base_gate, cur_best_fixed - 2.5) if cur_best_fixed > 0 else base_gate
    passed_gate = (avg_fixed >= gate) or (avg_fixed >= 15.0)
    if eval_dyn:
        stat_dyn = summarize_fn(eval_dyn)
        avg_dyn, wins_dyn, boss_dyn = stat_dyn["avg_floor"], stat_dyn["wins"], stat_dyn["act1_reach"]
    else:
        stat_dyn = summarize_fn([])
        avg_dyn, wins_dyn, boss_dyn = 0.0, 0, 0
    joint_floor = 0.4 * avg_fixed + 0.6 * (avg_dyn if (eval_dynamic_search and eval_dyn) else avg_caliber)
    return {
        "avg_fixed": avg_fixed, "wins_fixed": stat_fixed["wins"], "boss_fixed": stat_fixed["act1_reach"],
        "stat_fixed": stat_fixed, "stat_dyn": stat_dyn, "stat_caliber": stat_caliber,
        "avg_dyn": avg_dyn, "wins_dyn": wins_dyn, "boss_dyn": boss_dyn,
        "joint_floor": joint_floor, "passed_gate": passed_gate, "gate": gate,
        "avg_caliber": avg_caliber, "wins_caliber": stat_caliber["wins"],
        "boss_caliber": stat_caliber["act1_reach"], "caliber_ran": True,
        "caliber_seeds": list(caliber_seeds), "track1_seeds": list(track1_seeds),
    }


def save_snapshot_champion(
    ckdir: Path,
    snap_macro_sd: dict,
    snap_critic_sd: dict,
    snap_battle_sd: dict,
    done_now: int,
    best_floor: float,
    best_fixed: float,
    best_score: float,
    best_sealed_floor: float,
    best_sealed_per_seed: dict,
    best_sealed_win_rate: float,
    prov: dict,
    eval_bsv: str,
    life: int,
    parent_checkpoint: str | None,
    eval_caliber_sims: int,
    caliber_eval_seeds: list[int],
    caliber_instrument: str,
    sealed_sha: str,
    sched_macro,
    sched_critic,
    sched_battle,
    ema_act1_rate,
    ema_act2_rate,
    ema_act3_rate,
    alpha_act2: float,
    alpha_act3: float,
    alpha_heart: float,
    current_scaffold_keys: int,
    ema_act4_reach: float | None,
    allow_production_deploy: bool,
    extra_state: dict | None = None,
) -> None:
    """Persist evaluated snapshot champion weights cleanly without colliding with live updates."""
    tmp_m = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    tmp_m.load_state_dict(snap_macro_sd)
    tmp_c = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    tmp_c.load_state_dict(snap_critic_sd)
    tmp_b = EntityTransformer(
        obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4,
    )
    tmp_b.load_state_dict(snap_battle_sd)
    _tmp_em = EMA(tmp_m)
    _tmp_eb = EMA(tmp_b)
    torch.save(build_macro_checkpoint_payload(
        tmp_m, tmp_c, _tmp_em, done_now, best_floor, best_fixed, best_score,
        best_sealed_floor, best_sealed_per_seed, best_sealed_win_rate, prov, eval_bsv,
        life, parent_checkpoint, eval_caliber_sims, caliber_eval_seeds, caliber_instrument,
        sealed_sha, sched_macro, sched_critic, sched_battle,
        ema_act1_rate, ema_act2_rate, ema_act3_rate, alpha_act2, alpha_act3, alpha_heart,
        current_scaffold_keys, ema_act4_reach, extra_state=extra_state,
    ), ckdir / "best_macro.pt")
    torch.save(build_battle_checkpoint_payload(
        tmp_b, _tmp_eb, done_now, best_floor, best_sealed_floor,
        best_sealed_per_seed, best_sealed_win_rate, prov, eval_bsv, life, parent_checkpoint,
    ), ckdir / "best_battle.pt")
    safe_export_models(
        tmp_m, tmp_b, ckdir, best_floor,
        allow_production_deploy=allow_production_deploy, macro_critic=tmp_c,
    )


def _summarize_eval_batch(eval_res: list[dict]) -> dict:
    """Compute floor average and Act-1..Heart funnel rates with Wilson CIs."""
    import statistics as _stats

    if not eval_res:
        zero_ci = (0.0, 0.0)
        return {
            "avg_floor": 0.0, "wins": 0, "win_rate": 0.0, "win_ci": zero_ci,
            "act1_reach": 0, "act1_reach_rate": 0.0, "act1_reach_ci": zero_ci,
            "act1_clear": 0, "act1_clear_rate": 0.0, "act1_clear_ci": zero_ci,
            "act2_reach": 0, "act2_reach_rate": 0.0, "act2_reach_ci": zero_ci,
            "act2_clear": 0, "act2_clear_rate": 0.0, "act2_clear_ci": zero_ci,
            "act3_reach": 0, "act3_reach_rate": 0.0, "act3_reach_ci": zero_ci,
            "act3_clear": 0, "act3_clear_rate": 0.0, "act3_clear_ci": zero_ci,
            "act4_reach": 0, "act4_reach_rate": 0.0, "act4_reach_ci": zero_ci,
            "heart_reach": 0, "heart_reach_rate": 0.0, "heart_reach_ci": zero_ci,
            "heart_win": 0, "heart_win_rate": 0.0, "heart_win_ci": zero_ci,
            "n": 0,
        }
    n = len(eval_res)
    floors = [r["floor"] for r in eval_res]
    heart_wins = sum(1 for r in eval_res if r.get("is_heart_win", False) or (r.get("floor", 0) >= 56 and r.get("phase") == "VICTORY"))
    act3_clear_wins = sum(1 for r in eval_res if r.get("is_act3_clear", False) or (r.get("floor", 0) >= 51 and not r.get("is_heart_win", False)))
    a1_reach = sum(1 for f in floors if f >= 16)
    a1_clear = sum(1 for f in floors if f >= 17)
    a2_reach = sum(1 for f in floors if f >= 33)
    a2_clear = sum(1 for f in floors if f >= 34)
    a3_reach = sum(1 for f in floors if f >= 50)
    a3_clear = sum(1 for f in floors if f >= 51)
    a4_reach = sum(1 for f in floors if f >= 52)
    heart_reach = sum(1 for f in floors if f >= 55)
    return {
        "avg_floor": _stats.mean(floors),
        "wins": heart_wins, "win_rate": heart_wins / n, "win_ci": wilson_score_interval(heart_wins, n),
        "heart_win": heart_wins, "heart_win_rate": heart_wins / n, "heart_win_ci": wilson_score_interval(heart_wins, n),
        "act3_clear_wins": act3_clear_wins, "act3_clear_win_rate": act3_clear_wins / n,
        "act1_reach": a1_reach, "act1_reach_rate": a1_reach / n, "act1_reach_ci": wilson_score_interval(a1_reach, n),
        "act1_clear": a1_clear, "act1_clear_rate": a1_clear / n, "act1_clear_ci": wilson_score_interval(a1_clear, n),
        "act2_reach": a2_reach, "act2_reach_rate": a2_reach / n, "act2_reach_ci": wilson_score_interval(a2_reach, n),
        "act2_clear": a2_clear, "act2_clear_rate": a2_clear / n, "act2_clear_ci": wilson_score_interval(a2_clear, n),
        "act3_reach": a3_reach, "act3_reach_rate": a3_reach / n, "act3_reach_ci": wilson_score_interval(a3_reach, n),
        "act3_clear": a3_clear, "act3_clear_rate": a3_clear / n, "act3_clear_ci": wilson_score_interval(a3_clear, n),
        "act4_reach": a4_reach, "act4_reach_rate": a4_reach / n, "act4_reach_ci": wilson_score_interval(a4_reach, n),
        "heart_reach": heart_reach, "heart_reach_rate": heart_reach / n, "heart_reach_ci": wilson_score_interval(heart_reach, n),
        "n": n,
    }


def _format_eval_summary(tag: str, stat: dict) -> str:
    """Format a summarized evaluation dict into a compact one-line progress report."""
    if stat["n"] == 0:
        return f"{tag} (0): N/A"
    n = stat["n"]
    a1_ci = f"[{stat['act1_clear_ci'][0]*100:.1f}%, {stat['act1_clear_ci'][1]*100:.1f}%]"
    a2_ci = f"[{stat['act2_clear_ci'][0]*100:.1f}%, {stat['act2_clear_ci'][1]*100:.1f}%]"
    a3_ci = f"[{stat['act3_clear_ci'][0]*100:.1f}%, {stat['act3_clear_ci'][1]*100:.1f}%]"
    a4_ci = f"[{stat['act4_reach_ci'][0]*100:.1f}%, {stat['act4_reach_ci'][1]*100:.1f}%]"
    hr_ci = f"[{stat['heart_reach_ci'][0]*100:.1f}%, {stat['heart_reach_ci'][1]*100:.1f}%]"
    hw_ci = f"[{stat['heart_win_ci'][0]*100:.1f}%, {stat['heart_win_ci'][1]*100:.1f}%]"
    return (
        f"{tag} ({n}): {stat['avg_floor']:.2f} | Funnel: "
        f"A1_clr={stat['act1_clear_rate']*100:.1f}% {a1_ci}, "
        f"A2_clr={stat['act2_clear_rate']*100:.1f}% {a2_ci}, "
        f"A3_clr={stat['act3_clear_rate']*100:.1f}% {a3_ci}, "
        f"A4_rch={stat['act4_reach_rate']*100:.1f}% {a4_ci}, "
        f"Heart_rch={stat['heart_reach_rate']*100:.1f}% {hr_ci}, "
        f"Heart_win={stat['heart_win_rate']*100:.1f}% {hw_ci}"
    )


def compute_paired_stats(per_seed: dict, ref_per_seed: dict) -> tuple[float, float, int] | None:
    """Compute common-seed paired `(mean_diff, se, n)` between candidate and incumbent."""
    if not per_seed or not ref_per_seed:
        return None
    common = sorted(set(per_seed) & set(ref_per_seed))
    if len(common) < max(20, int(0.9 * len(per_seed))):
        return None
    d_arr = [per_seed[s] - ref_per_seed[s] for s in common]
    m_d = sum(d_arr) / len(d_arr)
    var_d = sum((x - m_d) ** 2 for x in d_arr) / max(1, len(d_arr) - 1)
    return m_d, (var_d / len(d_arr)) ** 0.5, len(common)


def load_merged_confirm_seeds(
    root_dir: Path,
    paths_spec: str,
    exclude_set: set[int] | None = None,
    per_file_seeds: int = 100,
) -> tuple[list[int], str]:
    """Load and deduplicate one or more sealed confirmation panels (e.g. 2x100 = 200 seeds)."""
    raw = str(paths_spec or "").strip()
    if not raw:
        return [], ""
    exclude = set(exclude_set or ())
    tokens = [tok.strip() for part in raw.replace(",", " ").split() for tok in (part,) if tok.strip()]
    merged: list[int] = []
    seen = set(exclude)
    for idx, tok in enumerate(tokens):
        p = Path(tok)
        if not p.is_absolute():
            p = Path(root_dir) / p
        seeds_i, _ = get_or_create_sealed_test_set(
            p, total_seeds=int(per_file_seeds), strata_count=4, base_salt=20261110 + idx * 101,
        )
        for s in seeds_i:
            si = int(s)
            if si not in seen:
                seen.add(si)
                merged.append(si)
    sha = hashlib.sha256(json.dumps(sorted(merged)).encode("utf-8")).hexdigest()[:16] if merged else ""
    return merged, sha


def gate2_unbiased_jury_decision(
    paired_confirm,
    avg_confirm: float,
    best_confirm_floor: float,
    mean_margin: float = 0.15,
    lower_margin: float = 0.60,
    floor_margin: float = 0.25,
) -> tuple[bool, str]:
    """Judge unbiased confirmation Jury against incumbent's unbiased confirmation baseline."""
    if best_confirm_floor <= 0.0:
        return True, f"initial unbiased confirm baseline={avg_confirm:.2f}"
    if paired_confirm is None:
        passed = float(avg_confirm) >= float(best_confirm_floor) - float(floor_margin)
        return bool(passed), f"unpaired confirm {avg_confirm:.2f} vs {best_confirm_floor:.2f}"
    mean_diff, se, n = paired_confirm
    lower = float(mean_diff) - 1.645 * float(se)
    passed = (
        float(mean_diff) >= -float(mean_margin)
        and lower > -float(lower_margin)
        and float(avg_confirm) >= float(best_confirm_floor) - float(floor_margin)
    )
    note = (
        f"{n} unbiased confirm seeds: diff {mean_diff:+.2f} SE {se:.2f} (L95 {lower:+.2f} > -{lower_margin:.2f}) | "
        f"avg {avg_confirm:.2f} vs best {best_confirm_floor:.2f} -> {'PASS' if passed else 'REJECT'}"
    )
    return bool(passed), note


class CheckpointSoupAggregator:
    """Track recent Stage-1 passing checkpoints and compute Top-K Stochastic Weight Averages (SWA)."""

    def __init__(self, max_k: int = 3) -> None:
        self.max_k = max(0, int(max_k))
        self.entries: list[dict] = []

    def size(self) -> int:
        return len(self.entries)

    def push(
        self,
        macro_sd: dict | None,
        critic_sd: dict | None,
        battle_sd: dict | None,
        playout_w: list[float] | None,
        score: float,
        done: int,
        playout_nnue_w: list[float] | None = None,
        playout_leaf_w: list[float] | None = None,
    ) -> None:
        if self.max_k <= 0 or macro_sd is None or battle_sd is None:
            return
        self.entries.append({
            "macro_sd": {k: v.detach().cpu().clone() for k, v in macro_sd.items()},
            "critic_sd": ({k: v.detach().cpu().clone() for k, v in critic_sd.items()} if critic_sd is not None else None),
            "battle_sd": {k: v.detach().cpu().clone() for k, v in battle_sd.items()},
            "playout_w": (list(playout_w) if playout_w else None),
            "playout_nnue_w": (list(playout_nnue_w) if playout_nnue_w else None),
            "playout_leaf_w": (list(playout_leaf_w) if playout_leaf_w else None),
            "score": float(score),
            "done": int(done),
        })
        # Keep recent top performers without letting very stale checkpoints dominate
        if len(self.entries) > self.max_k * 2:
            self.entries = self.entries[-self.max_k * 2 :]

    @staticmethod
    def _avg_sds(sds: list[dict]) -> dict:
        ref = sds[0]
        n = float(len(sds))
        out = {}
        for k, v in ref.items():
            if v.is_floating_point():
                acc = sum(sd[k].float() for sd in sds) / n
                out[k] = acc.to(dtype=v.dtype)
            else:
                out[k] = v.clone()
        return out

    def build_soup(self) -> dict | None:
        if self.max_k <= 0 or len(self.entries) < 2:
            return None
        ranked = sorted(self.entries, key=lambda e: (e["score"], e["done"]), reverse=True)[: self.max_k]
        m_avg = self._avg_sds([e["macro_sd"] for e in ranked])
        b_avg = self._avg_sds([e["battle_sd"] for e in ranked])
        crits = [e["critic_sd"] for e in ranked if e.get("critic_sd") is not None]
        c_avg = self._avg_sds(crits) if crits else None
        pws = [e["playout_w"] for e in ranked if e.get("playout_w")]
        pw_avg = None
        if pws and all(len(pw) == len(pws[0]) for pw in pws):
            pw_avg = [float(sum(pw[i] for pw in pws) / len(pws)) for i in range(len(pws[0]))]
        pnnues = [e["playout_nnue_w"] for e in ranked if e.get("playout_nnue_w")]
        pnnue_avg = None
        if pnnues and all(len(pw) == len(pnnues[0]) for pw in pnnues):
            pnnue_avg = [float(sum(pw[i] for pw in pnnues) / len(pnnues)) for i in range(len(pnnues[0]))]
        pleafs = [e["playout_leaf_w"] for e in ranked if e.get("playout_leaf_w")]
        pleaf_avg = None
        if pleafs and all(len(pw) == len(pleafs[0]) for pw in pleafs):
            pleaf_avg = [float(sum(pw[i] for pw in pleafs) / len(pleafs)) for i in range(len(pleafs[0]))]
        return {
            "macro_sd": m_avg,
            "critic_sd": c_avg,
            "battle_sd": b_avg,
            "playout_w": pw_avg,
            "playout_nnue_w": pnnue_avg,
            "playout_leaf_w": pleaf_avg,
            "k": len(ranked),
            "scores": [round(float(e["score"]), 2) for e in ranked],
        }


def save_playout_sidecar_file(playout_coevolver, out_path: Path) -> None:
    """Persist active PlayoutCoEvolver weights JSON without raising."""
    if playout_coevolver is None:
        return
    try:
        playout_coevolver.export_json(out_path)
    except Exception:
        pass


def evaluate_stage2_jury_and_swa(
    *,
    stage1_ok: bool,
    confirm_seeds: list[int],
    best_confirm_floor: float,
    best_confirm_per_seed: dict,
    snap_macro_sd: dict | None,
    snap_critic_sd: dict | None,
    snap_battle_sd: dict | None,
    avg_sealed: float,
    current_done: int,
    eval_caliber_sims: int,
    soup_agg: CheckpointSoupAggregator | None,
    active_playout_w: list[float] | None,
    ckdir: Path,
    run_sealed_eval_fn,
    swap_eval_weights_fn,
    active_playout_nnue_w: list[float] | None = None,
    active_playout_leaf_w: list[float] | None = None,
    swap_playout_fn=None,
) -> dict:
    """Run Stage-2 200-seed unbiased Jury on candidate EMA and optional Top-K SWA soup."""
    out = {
        "gate2_passed": False,
        "selected_kind": "ema",
        "macro_sd": snap_macro_sd,
        "critic_sd": snap_critic_sd,
        "battle_sd": snap_battle_sd,
        "playout_w": active_playout_w,
        "playout_nnue_w": active_playout_nnue_w,
        "playout_leaf_w": active_playout_leaf_w,
        "confirm_stat": None,
        "new_confirm_floor": float(best_confirm_floor),
        "new_confirm_per_seed": dict(best_confirm_per_seed),
    }
    if not stage1_ok or not confirm_seeds:
        out["gate2_passed"] = bool(stage1_ok)
        return out

    if soup_agg is not None and snap_macro_sd is not None and snap_battle_sd is not None:
        soup_agg.push(
            snap_macro_sd, snap_critic_sd, snap_battle_sd,
            active_playout_w, avg_sealed, current_done,
            playout_nnue_w=active_playout_nnue_w,
            playout_leaf_w=active_playout_leaf_w,
        )

    stat_ema = run_sealed_eval_fn(confirm_seeds, eval_caliber_sims)
    best_cand = ("ema", stat_ema, snap_macro_sd, snap_critic_sd, snap_battle_sd, active_playout_w, active_playout_nnue_w, active_playout_leaf_w)

    if soup_agg is not None and soup_agg.size() >= 2 and swap_eval_weights_fn is not None:
        soup = soup_agg.build_soup()
        if soup is not None:
            def _call_swap(m_sd, b_sd, c_sd):
                try:
                    swap_eval_weights_fn(m_sd, b_sd, c_sd=c_sd)
                except TypeError:
                    swap_eval_weights_fn(m_sd, b_sd)
            _call_swap(soup["macro_sd"], soup["battle_sd"], soup.get("critic_sd"))
            did_swap_po = False
            if swap_playout_fn is not None and (
                soup.get("playout_w") is not None
                or soup.get("playout_nnue_w") is not None
                or soup.get("playout_leaf_w") is not None
            ):
                try:
                    swap_playout_fn(soup.get("playout_w"), soup.get("playout_nnue_w"), soup.get("playout_leaf_w"))
                except TypeError:
                    swap_playout_fn(soup.get("playout_w"), soup.get("playout_nnue_w"))
                did_swap_po = True
            try:
                stat_swa = run_sealed_eval_fn(confirm_seeds, eval_caliber_sims)
            finally:
                _call_swap(snap_macro_sd, snap_battle_sd, snap_critic_sd)
                if did_swap_po and swap_playout_fn is not None:
                    try:
                        swap_playout_fn(active_playout_w, active_playout_nnue_w, active_playout_leaf_w)
                    except TypeError:
                        swap_playout_fn(active_playout_w, active_playout_nnue_w)
            print(
                f"[SWA] k={soup['k']} scores={soup['scores']} confirm={stat_swa['avg_floor']:.2f} "
                f"vs EMA={stat_ema['avg_floor']:.2f}",
                flush=True,
            )
            if float(stat_swa["avg_floor"]) > float(stat_ema["avg_floor"]) + 0.05:
                best_cand = (
                    "swa", stat_swa, soup["macro_sd"], soup["critic_sd"], soup["battle_sd"],
                    soup.get("playout_w"), soup.get("playout_nnue_w"), soup.get("playout_leaf_w"),
                )
                try:
                    torch.save({"net": soup["macro_sd"], "ema": soup["macro_sd"], "critic": soup["critic_sd"], "done": current_done}, ckdir / "swa_macro.pt")
                    torch.save({"model_state_dict": soup["battle_sd"], "ema": soup["battle_sd"], "done": current_done}, ckdir / "swa_battle.pt")
                except Exception:
                    pass

    sel_kind, sel_stat, sel_m, sel_c, sel_b, sel_pw, sel_pnnue, sel_pleaf = best_cand
    c_ps = sel_stat.get("per_seed") or {}
    c_paired = compute_paired_stats(c_ps, best_confirm_per_seed)
    cg_ok, cg_note = gate2_unbiased_jury_decision(c_paired, sel_stat["avg_floor"], best_confirm_floor)
    print(f"[GATE 2 CONFIRM ({sel_kind.upper()})] {cg_note}", flush=True)
    out.update({
        "gate2_passed": bool(cg_ok),
        "selected_kind": sel_kind,
        "macro_sd": sel_m,
        "critic_sd": sel_c,
        "battle_sd": sel_b,
        "playout_w": sel_pw,
        "playout_nnue_w": sel_pnnue,
        "playout_leaf_w": sel_pleaf,
        "confirm_stat": sel_stat,
    })
    if cg_ok:
        out["new_confirm_floor"] = float(sel_stat["avg_floor"])
        out["new_confirm_per_seed"] = dict(c_ps)
    return out


def export_final_champion_bundle(
    ckdir: Path,
    ema_macro,
    ema_battle,
    macro_critic: MacroCritic,
    best_floor: float,
    allow_production_deploy: bool,
    graft_macro_fn,
    graft_battle_fn,
    graft_battle_obs_fn,
) -> None:
    """Export final ONNX bundle from best_macro/best_battle (or live EMA fallback) + candidate summary."""
    from models.macro_scorer import graft_legacy_weights as _graft_legacy_weights

    report = {}
    for label, mp_name, bp_name in (
        ("best", "best_macro.pt", "best_battle.pt"),
        ("latest", "latest_macro.pt", "latest_battle.pt"),
        ("swa", "swa_macro.pt", "swa_battle.pt"),
    ):
        mp_p = ckdir / mp_name
        if mp_p.exists():
            try:
                _d = torch.load(mp_p, map_location="cpu", weights_only=False)
                report[label] = {
                    "done": int(_d.get("done", 0) or 0),
                    "best_sealed_floor": float(_d.get("best_sealed_floor", 0.0) or 0.0),
                    "best_confirm_floor": float(_d.get("best_confirm_floor", 0.0) or 0.0),
                    "best_floor": float(_d.get("best_floor", 0.0) or 0.0),
                }
            except Exception:
                pass
    if report:
        print(f"[BUNDLE-REPORT] {json.dumps(report)}", flush=True)
        try:
            (ckdir / "champion_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        except Exception:
            pass

    if (ckdir / "best_macro.pt").exists() and (ckdir / "best_battle.pt").exists():
        best_m_data = torch.load(ckdir / "best_macro.pt", map_location="cpu", weights_only=False)
        best_b_data = torch.load(ckdir / "best_battle.pt", map_location="cpu", weights_only=False)

        m_sd = best_m_data.get("ema", best_m_data.get("net", best_m_data))
        exp_in_dim = int(m_sd["net.0.weight"].shape[1]) if "net.0.weight" in m_sd else 0
        if exp_in_dim in (780, 788, 791) and not str(best_m_data.get("sim_version", "")).endswith("epoch2"):
            m_sd = graft_macro_fn(m_sd)
        if exp_in_dim < INPUT_DIM or ("relic_embed.weight" not in m_sd) or ("context_embed.weight" not in m_sd) or ("head_card_pick.0.weight" not in m_sd):
            best_m_data = _graft_legacy_weights(best_m_data, target_obs_dim=OBS_DIM, target_aux_dim=4)
            m_sd = best_m_data.get("ema", best_m_data.get("net", best_m_data))
        inferred_e = int(m_sd["cand_embed.weight"].shape[0]) if "cand_embed.weight" in m_sd else None
        q_t = m_sd.get("deck_embed.query")
        inferred_q = (1 if q_t.dim() == 1 else int(q_t.shape[0])) if isinstance(q_t, torch.Tensor) else None
        export_macro = MacroScorer(input_dim=INPUT_DIM, aux_dim=4, embed_dim=inferred_e, deck_queries=inferred_q)
        export_macro.load_state_dict(m_sd)

        export_critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
        if "critic" in best_m_data and best_m_data["critic"]["net.0.weight"].shape[1] == OBS_DIM:
            export_critic.load_state_dict(best_m_data["critic"])
        else:
            export_critic = macro_critic

        export_battle = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4)
        b_sd = best_b_data.get("ema", best_b_data.get("model_state_dict", best_b_data))
        if "potion_head.2.weight" in b_sd and b_sd["potion_head.2.weight"].shape[0] == 15:
            b_sd = graft_battle_fn(b_sd)
        b_sd = graft_battle_obs_fn(b_sd, target_obs_dim=BATTLE_OBS_DIM)
        export_battle.load_state_dict(b_sd)
        safe_export_models(export_macro, export_battle, ckdir, best_floor,
                           allow_production_deploy=allow_production_deploy, macro_critic=export_critic)
    else:
        safe_export_models(ema_macro.shadow, ema_battle.shadow, ckdir, best_floor,
                           allow_production_deploy=allow_production_deploy, macro_critic=macro_critic)


def _report_reward_mix(
    done: int,
    total_games: int,
    results: list[dict],
    macro_res: dict,
    args,
    emit_event_fn=None,
) -> None:
    """Emit [REWARD ...] objective mix + IS ratio + potential magnitude telemetry."""
    terms = {"floor": 0.0, "hp": 0.0, "win": 0.0}
    steps = 0
    for r in results:
        t = r.get("reward_terms")
        if not t:
            continue
        for k in terms:
            terms[k] += float(sum(t[k]))
        steps += len(t["floor"])
    grand = sum(terms.values())
    if grand <= 0 or steps <= 0:
        return
    sh = {k: 100.0 * terms[k] / grand for k in terms}
    camp_l = macro_res.get("camp_loss")
    card_l = macro_res.get("card_gauge_loss")
    gauge = (camp_l.item() if camp_l is not None else 0.0) + (card_l.item() if card_l is not None else 0.0)
    est_diag = macro_res.get("est_diag") or {}
    est = ""
    if est_diag.get("is_ratio_enabled"):
        est = (f" | IS ratio: mean {est_diag.get('ratio_mean', 0.0):.3f} "
               f"[{est_diag.get('ratio_min', 0.0):.3f},{est_diag.get('ratio_max', 0.0):.3f}] "
               f"clip {100.0 * est_diag.get('clip_frac', 0.0):.1f}%")
    elif args.macro_is_ratio:
        est = " | IS ratio: n/a (no behaviour logp)"

    phi_str = ""
    dphi_sum, dphi_n, phi_tot = 0.0, 0, 0.0
    for r in results:
        t = r.get("reward_terms")
        if not t or not t.get("heart_phi"):
            continue
        coef = float(t.get("phi_coef", 0.0) or 0.0)
        ext = list(t["heart_phi"]) + [coef * (1.0 if r.get("is_heart_win") else 0.0)]
        phi_tot += sum(t["heart_phi"])
        for i in range(len(ext) - 1):
            dphi_sum += abs(ext[i + 1] - ext[i])
            dphi_n += 1
    if dphi_n:
        per = dphi_sum / dphi_n
        phi_str = (f" | phi shaped: mean |dphi| {per:.4f}/step (~{per / 0.0182:.2f} floors), "
                   f"mean phi {phi_tot / max(1, dphi_n):.3f}")
    if emit_event_fn is not None:
        emit_event_fn(
            "reward", done=int(done), total=int(total_games), steps=int(steps),
            floor=round(float(terms["floor"]), 6), floor_pct=round(float(sh["floor"]), 4),
            hp=round(float(terms["hp"]), 6), hp_pct=round(float(sh["hp"]), 4),
            win=round(float(terms["win"]), 6), win_pct=round(float(sh["win"]), 4),
            reward_total=round(float(grand), 6), gauge_loss=float(gauge),
        )
    print(f"[REWARD {done}/{total_games}] macro steps {steps} | floor {terms['floor']:.3f} "
          f"({sh['floor']:.1f}%) hp {terms['hp']:.3f} ({sh['hp']:.1f}%) "
          f"win {terms['win']:.3f} ({sh['win']:.1f}%) | total {grand:.3f} "
          f"| gauge_loss {gauge:.6f}{est}{phi_str}", flush=True)


def _report_full_run_funnel(
    done: int,
    total_games: int,
    batch_index: int,
    results: list[dict],
    cum: dict,
    aux_hist: list[tuple[float, float]],
    reward_opts: dict,
    args,
    emit_event_fn=None,
) -> None:
    """Emit [A4], [RUN], [PREFLIGHT], [RUN-CUM], and [PHI/...] funnel telemetry."""
    branch = [r for r in results if r.get("is_act4_branch", False)]
    if branch:
        a4 = sum(1 for r in branch if int(r.get("floor", 0)) >= 52)
        spear = sum(1 for r in branch if int(r.get("floor", 0)) >= 55)
        heart = sum(1 for r in branch if r.get("is_heart_win", False))
        hp_end = statistics.mean([r.get("hp", 0) for r in branch])
        cf = [a for r in branch for a in r.get("campfire_ids", [])]
        print(f"[A4 {done}/{total_games}] act4-branch runs {len(branch)} | Act4 reach {a4} | "
              f"Shield&Spear clear {spear} | HEART WIN {heart}/{len(branch)} ({100.0 * heart / len(branch):.1f}%) | "
              f"mean end hp {hp_end:.1f} | prep campfire rest/smith "
              f"{sum(1 for a in cf if a == 0)}/{sum(1 for a in cf if a == 1)}", flush=True)

    crashed = [r for r in results if r.get("crashed")]
    full = [r for r in results if not (r.get("is_act4_branch") or r.get("is_anneal") or r.get("is_act3_entry") or r.get("is_frontier") or r.get("crashed"))]
    if crashed:
        c0 = crashed[0]
        print(f"[RUN][CRASH] {len(crashed)}/{len(results)} runs crashed (first: seed {c0.get('seed')} {c0.get('crash_error', '?')})", flush=True)
    if not full:
        return

    a3 = sum(1 for r in full if int(r.get("floor", 0)) >= 51)
    a4 = sum(1 for r in full if int(r.get("floor", 0)) >= 52)
    hw = sum(1 for r in full if r.get("is_heart_win"))
    mf = statistics.mean([int(r.get("floor", 0)) for r in full])
    pvals = [float(r["heart_p_act4"]) for r in full if r.get("heart_p_act4") is not None]
    pstr = f" | P_aux@Act4 {statistics.mean(pvals):.3f} (n={len(pvals)})" if pvals else ""

    cf_ids = [a for r in full for a in r.get("campfire_ids", [])]
    cfn = max(1, len(cf_ids))
    cf_cnt = {i: sum(1 for a in cf_ids if a == i) for i in range(6)}
    cum["campfire_steps"] += len(cf_ids)
    cum["recall_takes"] += cf_cnt[2]
    cfstr = ""
    if cf_ids:
        cfstr = (" | campfire rest/smith/recall/lift/toke/dig "
                 + "/".join(f"{100.0 * cf_cnt[i] / cfn:.0f}%" for i in range(6)) + f" (n={len(cf_ids)})")
    div = sum(int(r.get("elite_diverts", 0)) for r in full)
    if div:
        cfstr += f" | elite diverts {div} ({div / max(1, len(full)):.2f}/run)"
    pot_l = sum(int(r.get("potion_legal_steps", 0)) for r in full)
    pot_u = sum(int(r.get("potion_uses", 0)) for r in full)
    if pot_l:
        cfstr += f" | potions {pot_u}/{pot_l} ({100.0 * pot_u / pot_l:.2f}% of legal steps)"

    kr = [0, 0, 0]
    for r in full:
        for i, k in enumerate((r.get("keys") or (False, False, False))):
            if k:
                kr[i] += 1
    nk = max(1, len(full))
    kstr = f" | keys ruby/emerald/sapphire {100.0 * kr[0] / nk:.0f}%/{100.0 * kr[1] / nk:.0f}%/{100.0 * kr[2] / nk:.0f}%"

    co = sum(int(r.get("card_offers", 0)) for r in full)
    cp = sum(int(r.get("card_picks", 0)) for r in full)
    dstr = ""
    if co:
        dstr = (f" | cards {cp}/{co} ({100.0 * cp / co:.0f}% picked) "
                f"deck {statistics.mean([len(r.get('deck_cards') or []) for r in full]):.1f} "
                f"upg {statistics.mean([int(r.get('upgraded', 0)) for r in full]):.1f}")

    br = sum(int(r.get("boss_relics", 0)) for r in full)
    bp: dict[str, int] = {}
    bo: dict[str, int] = {}
    bpa: dict[str, int] = {}
    for r in full:
        for nm in (r.get("boss_relic_picks") or []):
            bp[nm] = bp.get(nm, 0) + 1
        for nm in (r.get("boss_relic_offers") or []):
            bo[nm] = bo.get(nm, 0) + 1
        for nm in (r.get("boss_relic_picks_act") or []):
            bpa[nm] = bpa.get(nm, 0) + 1
    bstr = (" | picks " + ", ".join(f"{nm} {c}" for nm, c in sorted(bp.items(), key=lambda kv: (-kv[1], kv[0]))[:5])) if bp else ""
    tr = sum(int(r.get("treasure_steps", 0)) for r in full)
    cho = sum(int(r.get("chest_offers", 0)) for r in full)
    ko = sum(int(r.get("key_offers", 0)) for r in full)
    kt = sum(int(r.get("key_takes", 0)) for r in full)

    if emit_event_fn is not None:
        emit_event_fn(
            "run_batch", done=int(done), total=int(total_games), full=int(len(full)),
            mean_floor=round(float(mf), 4), a3=int(a3), a4=int(a4), heart=int(hw),
            denom=int(len(full)), boss_relics=int(br), keys=[int(x) for x in kr],
            card_offers=int(co), card_picks=int(cp), treasure_steps=int(tr),
            chest_offers=int(cho), key_offers=int(ko), key_takes=int(kt),
            potion_uses=int(pot_u), potion_legal=int(pot_l),
            boss_relic_picks=dict(bp), boss_relic_offers=dict(bo),
        )
    crashstr = f" | crashed {len(crashed)}" if crashed else ""
    print(f"[RUN {done}/{total_games}] full runs {len(full)} | mean floor {mf:.2f} | "
          f"Act3 clear {a3} ({100.0 * a3 / len(full):.1f}%) | Act4 reach {a4} | "
          f"HEART WIN {hw}/{len(full)} ({100.0 * hw / len(full):.2f}%) | "
          f"boss relics {br}{bstr}{crashstr}{kstr}{dstr}{pstr}{cfstr}", flush=True)

    dn = max(1, len(full))
    dcnt = {k: sum(int((r.get("dec_counts") or {}).get(k, 0)) for r in full) for k in MACRO_SURFACES}
    acnt = {k: sum(int((r.get("auto_solved") or {}).get(k, 0)) for r in full) for k in MACRO_SURFACES}
    if cum["n"] == 0:
        print(f"[PREFLIGHT] macro decisions per run ({len(full)} full runs): "
              + " | ".join(f"{k} {v / dn:.2f}" for k, v in dcnt.items()), flush=True)
        print("[PREFLIGHT] auto-solved, policy never scored: "
              + " | ".join(f"{k} {v / dn:.2f}" for k, v in acnt.items()), flush=True)
        miss = [k for k in MACRO_SURFACES if dcnt.get(k, 0) == 0 and acnt.get(k, 0) == 0]
        if miss:
            print(f"[PREFLIGHT][SURFACE-MISSING] never presented in {len(full)} runs: {', '.join(miss)}", flush=True)
            if str(getattr(args, "preflight_surfaces", "warn")) == "abort":
                raise SystemExit("[PREFLIGHT][ABORT] surfaces never presented: " + ", ".join(miss))

    cum["crashed"] += len(crashed)
    for k, v in dcnt.items():
        if v:
            cum["dec"][k] = cum["dec"].get(k, 0) + int(v)
    for k, v in acnt.items():
        if v:
            cum["auto"][k] = cum["auto"].get(k, 0) + int(v)
    cum["n"] += len(full)
    cum["floor"] += mf * len(full)
    cum["act3"] += a3
    cum["act4"] += a4
    cum["heart"] += hw
    for i in range(3):
        cum["keys"][i] += kr[i]
    cum["card_offers"] += co
    cum["card_picks"] += cp
    cum["treasure_steps"] += tr
    cum["chest_offers"] += cho
    cum["key_offers"] += ko
    cum["key_takes"] += kt
    cum["boss_relics"] += br
    for nm, c in bp.items():
        cum["boss_relic_picks"][nm] = cum["boss_relic_picks"].get(nm, 0) + c
    for nm, c in bpa.items():
        cum["boss_relic_picks_act"][nm] = cum["boss_relic_picks_act"].get(nm, 0) + c
    for r2 in full:
        for nm in (r2.get("shop_buys") or []):
            cum["shop_buys"][nm] = cum["shop_buys"].get(nm, 0) + 1

    cn = max(1, cum["n"])
    if emit_event_fn is not None:
        emit_event_fn(
            "run_cum", done=int(done), total=int(total_games), n=int(cum["n"]),
            floor=round(float(cum["floor"] / cn), 4), act3=int(cum["act3"]),
            act3_pct=round(100.0 * cum["act3"] / cn, 4), act4=int(cum["act4"]),
            heart=int(cum["heart"]), heart_pct=round(100.0 * cum["heart"] / cn, 4),
            keys=[int(round(100.0 * x / cn)) for x in cum["keys"]], key_counts=[int(x) for x in cum["keys"]],
            card_picks=int(cum["card_picks"]), card_offers=int(cum["card_offers"]),
            boss_relics=int(cum["boss_relics"]), chest_offers=int(cum["chest_offers"]),
            treasure_steps=int(cum["treasure_steps"]), key_takes=int(cum["key_takes"]),
            key_offers=int(cum["key_offers"]), recall_takes=int(cum["recall_takes"]),
            campfire_steps=int(cum["campfire_steps"]), shop_buys=dict(cum["shop_buys"]),
            boss_relic_picks=dict(cum["boss_relic_picks"]), boss_relic_picks_act=dict(cum["boss_relic_picks_act"]),
            dec=dict(cum["dec"]), auto=dict(cum["auto"]), crashed=int(cum["crashed"]),
        )
    print(f"[RUN-CUM {done}/{total_games}] pooled {cum['n']} runs | mean floor {cum['floor'] / cn:.2f} | "
          f"Act3 clear {cum['act3']} ({100.0 * cum['act3'] / cn:.1f}%) | Act4 reach {cum['act4']} | "
          f"HEART WIN {cum['heart']}/{cum['n']} ({100.0 * cum['heart'] / cn:.2f}%) | "
          f"keys {100.0 * cum['keys'][0] / cn:.0f}%/{100.0 * cum['keys'][1] / cn:.0f}%/{100.0 * cum['keys'][2] / cn:.0f}% | "
          f"cards {cum['card_picks']}/{cum['card_offers']} | boss relics {cum['boss_relics']} | "
          f"recall {cum['recall_takes']}/{cum['campfire_steps']} campfire", flush=True)

    for r in full:
        if r.get("heart_p_act4") is not None:
            aux_hist.append((float(r["heart_p_act4"]), 1.0 if r.get("is_heart_win") else 0.0))
    while len(aux_hist) > 800:
        aux_hist.pop(0)
    if len(aux_hist) >= 200 and batch_index % 4 == 0:
        sc = [a for a, _ in aux_hist]
        lb = [b for _, b in aux_hist]
        auc = rank_auc(sc, lb)
        pos = int(sum(lb))
        src = "deck" if reward_opts.get("deck_potential") else "aux"
        gate_on = bool(_DECK_PHI_GATE["on"])
        gate_flip = False
        if src == "deck" and getattr(args, "macro_deck_phi_gate", "off") == "auto":
            gate_on, gate_flip = deck_phi_gate_update(float(auc), int(len(aux_hist)))
            reward_opts["deck_phi_gate_on"] = bool(gate_on)
        gate_s = "on" if gate_on else "off"
        if emit_event_fn is not None:
            emit_event_fn(
                "aux", done=int(done), total=int(total_games), src=src, n=int(len(aux_hist)),
                pred=round(float(statistics.mean(sc)), 6), realised=round(100.0 * pos / max(1, len(lb)), 4),
                auc=round(float(auc), 6), gate=gate_s, gate_flip=bool(gate_flip),
            )
        print(f"[PHI/{src} {done}/{total_games}] P(heart|Act4) last {len(aux_hist)} | AUC {auc:.3f} | gate {gate_s}", flush=True)


def save_champion_playout_sidecar(
    playout_coevolver,
    out_path: Path,
    snap_playout: tuple | None = None,
    s2: dict | None = None,
) -> None:
    """Persist champion playout (+NNUE/+Leaf) sidecar, temporarily swapping if SWA/snapshot differs."""
    sp = (
        snap_playout
        if (snap_playout is not None and any(x is not None for x in snap_playout))
        else (playout_coevolver.active_weights, playout_coevolver.active_nnue_weights, playout_coevolver.active_leaf_weights)
    )
    cand_po = (
        (s2.get("playout_w"), s2.get("playout_nnue_w"), s2.get("playout_leaf_w"))
        if (s2 is not None and s2.get("selected_kind") == "swa" and any(s2.get(k) is not None for k in ("playout_w", "playout_nnue_w", "playout_leaf_w")))
        else sp
    )
    orig_pw = list(playout_coevolver.active_weights)
    orig_pnn = list(playout_coevolver.active_nnue_weights) if playout_coevolver.active_nnue_weights is not None else None
    orig_plw = list(playout_coevolver.active_leaf_weights) if playout_coevolver.active_leaf_weights is not None else None
    swap_po = (cand_po != (orig_pw, orig_pnn, orig_plw))
    if swap_po:
        playout_coevolver.set_weights(
            list(cand_po[0] or orig_pw),
            bump_version=False,
            nnue_weights=(list(cand_po[1]) if cand_po[1] is not None else None),
            leaf_value_weights=(list(cand_po[2]) if cand_po[2] is not None else None),
        )
    try:
        save_playout_sidecar_file(playout_coevolver, out_path)
    finally:
        if swap_po:
            playout_coevolver.set_weights(orig_pw, bump_version=False, nnue_weights=orig_pnn, leaf_value_weights=orig_plw)


def build_async_eval_job(
    done: int,
    ema_macro,
    macro_critic,
    ema_battle_cpu: dict,
    track1_seeds: list[int],
    caliber_eval_seeds: list[int],
    dyn_seeds: list[int],
    args,
    eval_caliber_sims: int,
    eval_bsv: str,
    eval_rv_path: str,
    eval_h_turns: int,
    eval_h_steps: int,
    eval_dets: int,
    eval_search_prior: bool,
    playout_coevolver,
    best_fixed: float,
    sealed_eval_seeds: list[int],
    confirm_sealed_seeds: list[int],
    best_score: float,
    best_sealed_floor: float,
    best_sealed_win_rate: float,
    best_sealed_per_seed: dict,
    best_confirm_floor: float,
    best_confirm_per_seed: dict,
    promotion_disabled_reason: str,
    ckdir: Path,
) -> dict:
    """Build payload dictionary for async background eval + Stage-1/Stage-2/SWA promotion."""
    return {
        "type": "EVAL_JOB",
        "done": done,
        "macro_sd": {k: v.cpu() for k, v in ema_macro.shadow.state_dict().items()},
        "critic_sd": {k: v.cpu() for k, v in macro_critic.state_dict().items()},
        "battle_sd": ema_battle_cpu,
        "track1_seeds": track1_seeds,
        "caliber_seeds": list(caliber_eval_seeds),
        "dyn_seeds": dyn_seeds,
        "pure_mode": "pure_lookahead" if args.eval_lookahead else "pure",
        "eval_caliber_sims": eval_caliber_sims,
        "mcts_sims": args.mcts_sims,
        "bsv": eval_bsv,
        "rv_path": eval_rv_path,
        "h_turns": eval_h_turns,
        "h_steps": eval_h_steps,
        "dets": eval_dets,
        "playout_weights": list(playout_coevolver.active_weights),
        "playout_nnue_weights": (list(playout_coevolver.active_nnue_weights) if playout_coevolver.active_nnue_weights else None),
        "playout_leaf_weights": (list(playout_coevolver.active_leaf_weights) if playout_coevolver.active_leaf_weights else None),
        "eval_search_prior": eval_search_prior,
        "cur_best_fixed": float(best_fixed),
        "sealed_eval_seeds": list(sealed_eval_seeds),
        "confirm_sealed_seeds": list(confirm_sealed_seeds),
        "best_score": float(best_score),
        "best_sealed_floor": float(best_sealed_floor),
        "best_sealed_win_rate": float(best_sealed_win_rate),
        "best_sealed_per_seed": dict(best_sealed_per_seed),
        "best_confirm_floor": float(best_confirm_floor),
        "best_confirm_per_seed": dict(best_confirm_per_seed),
        "promotion_disabled_reason": str(promotion_disabled_reason),
        "swa_top_k": int(getattr(args, "swa_top_k", 0) or 0),
        "ckdir": str(ckdir),
    }


def build_grouped_train_seeds(
    total_games: int,
    seed_group_size: int,
    *,
    start_done: int = 0,
    fixed_set: set[int] | frozenset[int] | None = None,
    sealed_set: set[int] | frozenset[int] | None = None,
    seen_seeds: set[int] | frozenset[int] | None = None,
    rng_seed: int = 12345,
) -> list[int]:
    """Build deterministic training seed stream with paired groups aligned from `start_done`."""
    k_grp = max(1, int(seed_group_size or 1))
    total_n = max(0, int(total_games))
    resume_n = max(0, min(total_n, int(start_done)))
    blocked = set(fixed_set or ()) | set(sealed_set or ()) | set(seen_seeds or ())
    rng_train = random.Random(int(rng_seed))
    games: list[int] = []

    def _fill_until(limit: int) -> None:
        while len(games) < limit:
            s = rng_train.randint(1, 10**9)
            if s in blocked:
                continue
            for _ in range(k_grp):
                if len(games) < limit:
                    games.append(s)

    if resume_n > 0:
        _fill_until(resume_n)
    _fill_until(total_n)
    return games


def resolve_watchdog_anchor_playout(
    playout_coevolver,
    snap_playout: tuple | None = None,
    s2: dict | None = None,
) -> tuple:
    """Resolve champion playout (+NNUE/+Leaf) tuple for watchdog anchoring without sticky SWA fallback."""
    sp = (
        snap_playout
        if (snap_playout is not None and snap_playout[0] is not None)
        else (playout_coevolver.active_weights, playout_coevolver.active_nnue_weights, playout_coevolver.active_leaf_weights)
    )
    if (
        s2 is not None
        and s2.get("selected_kind") == "swa"
        and any(s2.get(k) is not None for k in ("playout_w", "playout_nnue_w", "playout_leaf_w"))
    ):
        return (s2.get("playout_w") or sp[0], s2.get("playout_nnue_w"), s2.get("playout_leaf_w"))
    return sp
