"""Closed-Loop Adaptive Curriculum, Alpha Decoupling, & Drift-Guard Controller (Pillar 2 & 3b).

Replaces blind open-loop game-progress decay (`done / args.games`) with closed-loop
Act-differentiated schedules anchored to clean deterministic evaluations:
  - Keeps Act 2/3 & Boss MCTS supervision strong until Act 3 clear rises;
  - Decouples auxiliary Act-survival weights (`alpha_act2/3/heart`) from noisy rollout collapse;
  - Cosine-anneals macro exploration/entropy and boosts counterfactual Campfire guard when needed.
"""
from __future__ import annotations

import math
from typing import Any


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(float(lo), min(float(hi), float(v)))


class AdaptiveCurriculumController:
    """Closed-loop scheduler driven by clean deterministic evaluation funnel rates."""

    def __init__(
        self,
        total_games: int,
        teacher_init: float = 1.0,
        teacher_min: float = 0.05,
        teacher_decay_games: int = 0,
        teacher_act3_init: float = 0.45,
        explore_init: float = 0.12,
        explore_min: float = 0.03,
        entropy_init: float = 0.03,
        entropy_min: float = 0.008,
        enabled: bool = True,
    ) -> None:
        self.total_games = max(1, int(total_games))
        self.teacher_init = float(teacher_init)
        self.teacher_min = float(teacher_min)
        self.teacher_decay_games = max(0, int(teacher_decay_games))
        self.teacher_act3_init = float(teacher_act3_init)
        self.explore_init = float(explore_init)
        self.explore_min = float(min(explore_init, explore_min))
        self.entropy_init = float(entropy_init)
        self.entropy_min = float(min(entropy_init, entropy_min))
        self.enabled = bool(enabled)

        # Deterministic eval funnel metrics (smoothed only across clean evals, never noisy training batches)
        self.eval_updates: int = 0
        self.eval_act1_clear: float = 0.0
        self.eval_act2_clear: float = 0.0
        self.eval_act3_clear: float = 0.0
        self.eval_avg_floor: float = 0.0
        self.campfire_cf_mult: float = 1.0
        self.pick_entropy_mult: float = 1.0

    def update_from_eval(self, stat_fixed: dict[str, Any] | None, stat_caliber: dict[str, Any] | None = None) -> None:
        """Update clean eval anchors used by closed-loop curriculum decisions."""
        ref = stat_caliber if (stat_caliber and stat_caliber.get("n", 0) > 0) else stat_fixed
        if not ref or ref.get("n", 0) <= 0:
            return
        a1 = float(ref.get("act1_clear_rate", 0.0))
        a2 = float(ref.get("act2_clear_rate", 0.0))
        a3 = float(ref.get("act3_clear_rate", 0.0))
        fl = float(ref.get("avg_floor", 0.0))
        if self.eval_updates == 0:
            self.eval_act1_clear = a1
            self.eval_act2_clear = a2
            self.eval_act3_clear = a3
            self.eval_avg_floor = fl
        else:
            # Blend 70% latest clean deterministic eval + 30% prior to suppress tiny sample flicker
            self.eval_act1_clear = 0.7 * a1 + 0.3 * self.eval_act1_clear
            self.eval_act2_clear = 0.7 * a2 + 0.3 * self.eval_act2_clear
            self.eval_act3_clear = 0.7 * a3 + 0.3 * self.eval_act3_clear
            self.eval_avg_floor = 0.7 * fl + 0.3 * self.eval_avg_floor
        self.eval_updates += 1

    def teacher_probs(self, done_games: int, open_loop_prob: float) -> tuple[float, float]:
        """Compute closed-loop `(teacher_act1, teacher_act3)` while preserving open-loop fallback."""
        if not self.enabled:
            return float(open_loop_prob), float(self.teacher_act3_init)

        base_p = float(open_loop_prob)
        if self.eval_updates <= 0:
            return base_p, max(0.35, float(self.teacher_act3_init))

        # Act 1: allow faster independence once A1 clear >= 85%; cushion back up if < 72%
        if self.eval_act1_clear < 0.72:
            boost1 = 0.15 * (0.72 - self.eval_act1_clear) / 0.72
            t_act1 = _clamp(max(base_p, self.teacher_min + 0.15) + boost1, self.teacher_min, self.teacher_init)
        elif self.eval_act1_clear >= 0.88:
            t_act1 = _clamp(base_p * 0.85, self.teacher_min, self.teacher_init)
        else:
            t_act1 = _clamp(base_p, self.teacher_min, self.teacher_init)

        # Act 2/3 & Boss teacher: stay strong while Act 3 mastery is developing
        target_floor = max(0.25, self.teacher_act3_init)
        if self.eval_act3_clear >= 0.40:
            # Only anneal down gently once Act 3 clear exceeds 40% consistently
            excess = _clamp((self.eval_act3_clear - 0.40) / 0.40, 0.0, 1.0)
            target_floor = max(0.15, self.teacher_act3_init * (1.0 - 0.45 * excess))
        elif self.eval_act2_clear < 0.50:
            target_floor = max(target_floor, 0.45)

        t_act3 = _clamp(max(t_act1, target_floor), self.teacher_min, max(self.teacher_init, target_floor))
        return float(t_act1), float(t_act3)

    def observe_batch_signals(
        self,
        card_pick_rate: float | None = None,
        camp_rest15: float | None = None,
        camp_rest35: float | None = None,
    ) -> None:
        """Adjust soft structural regularizers from observed policy behavior."""
        if not self.enabled:
            self.campfire_cf_mult = 1.0
            self.pick_entropy_mult = 1.0
            return
        # Soft Campfire Rest fortification if low-HP rest slips below 80% (or 35%-HP below 70%)
        need_boost = False
        severity = 0.0
        if camp_rest15 is not None and math.isfinite(camp_rest15) and camp_rest15 < 0.85:
            need_boost = True
            severity = max(severity, (0.85 - camp_rest15) / 0.85)
        if camp_rest35 is not None and math.isfinite(camp_rest35) and camp_rest35 < 0.72:
            need_boost = True
            severity = max(severity, (0.72 - camp_rest35) / 0.72)
        if need_boost:
            target_mult = _clamp(1.0 + 3.0 * severity, 1.25, 4.0)
            self.campfire_cf_mult = max(self.campfire_cf_mult, target_mult)
        else:
            self.campfire_cf_mult = max(1.0, self.campfire_cf_mult * 0.90)

        # Dampen entropy gently when over-drafting cards (>78% pick rate)
        if card_pick_rate is not None and math.isfinite(card_pick_rate) and card_pick_rate > 0.78:
            over = _clamp((card_pick_rate - 0.78) / 0.20, 0.0, 1.0)
            self.pick_entropy_mult = _clamp(1.0 - 0.45 * over, 0.55, 1.0)
        else:
            self.pick_entropy_mult = min(1.0, self.pick_entropy_mult + 0.05)

    def effective_explore_and_entropy(self, done_games: int) -> tuple[float, float, float]:
        """Return `(macro_explore_eps, macro_entropy_coef, campfire_cf_mult)`."""
        if not self.enabled:
            return self.explore_init, self.entropy_init, 1.0
        span = max(1, self.teacher_decay_games or self.total_games)
        frac = _clamp(float(done_games) / float(span), 0.0, 1.0)
        cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
        eff_eps = self.explore_min + (self.explore_init - self.explore_min) * cos_w
        eff_ent = (self.entropy_min + (self.entropy_init - self.entropy_min) * cos_w) * self.pick_entropy_mult
        return float(eff_eps), float(max(0.004, eff_ent)), float(self.campfire_cf_mult)

    def compute_auto_alphas(
        self,
        ema_act1: float,
        ema_act2: float,
        ema_act3: float,
        ema_act4: float,
        base_a2: float,
        base_a3: float,
        base_ah: float,
    ) -> tuple[float, float, float]:
        """Decouple auto-alphas from noisy rollout crashes using clean eval anchors + smooth floors."""
        if not self.enabled:
            r2 = max(0.0, min(1.0, (ema_act1 - 0.45) / 0.45)) * base_a2
            r3 = max(0.0, min(1.0, (ema_act2 - 0.35) / 0.50)) * base_a3
            rh = max(0.0, min(1.0, (ema_act3 - 0.12) / 0.35)) * base_ah
            return float(r2), float(r3), float(rh)

        eff_a1 = max(float(ema_act1), float(self.eval_act1_clear))
        eff_a2 = max(float(ema_act2), float(self.eval_act2_clear))
        eff_a3 = max(float(ema_act3), float(self.eval_act3_clear), float(ema_act4))

        raw_a2 = _clamp((eff_a1 - 0.45) / 0.45, 0.0, 1.0) * float(base_a2)
        raw_a3 = _clamp((eff_a2 - 0.30) / 0.50, 0.0, 1.0) * float(base_a3)
        raw_ah = _clamp((eff_a3 - 0.08) / 0.35, 0.0, 1.0) * float(base_ah)

        # Protective floor: once Act 1/2 are viable on clean eval, NEVER sever Act 2/3 survival gradient
        floor_a2 = 0.25 * float(base_a2) if eff_a1 >= 0.50 else 0.0
        floor_a3 = 0.25 * float(base_a3) if eff_a2 >= 0.25 else 0.0
        return float(max(raw_a2, floor_a2)), float(max(raw_a3, floor_a3)), float(raw_ah)

    def effective_frontier_prob(self, base_frontier_prob: float) -> float:
        """Lift daily Frontier replay share once Act 1/2 are strong to concentrate compute on Act 3."""
        p = max(0.0, float(base_frontier_prob))
        if not self.enabled or self.eval_updates <= 0:
            return p
        if self.eval_act1_clear >= 0.90 and self.eval_act2_clear >= 0.80:
            return max(p, 0.22)
        if self.eval_act1_clear >= 0.88:
            return max(p, 0.16)
        return p

    def state_dict(self) -> dict[str, Any]:
        return {
            "eval_updates": int(self.eval_updates),
            "eval_act1_clear": float(self.eval_act1_clear),
            "eval_act2_clear": float(self.eval_act2_clear),
            "eval_act3_clear": float(self.eval_act3_clear),
            "eval_avg_floor": float(self.eval_avg_floor),
            "campfire_cf_mult": float(self.campfire_cf_mult),
            "pick_entropy_mult": float(self.pick_entropy_mult),
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> bool:
        if not isinstance(state, dict):
            return False
        self.eval_updates = int(state.get("eval_updates", self.eval_updates))
        self.eval_act1_clear = float(state.get("eval_act1_clear", self.eval_act1_clear))
        self.eval_act2_clear = float(state.get("eval_act2_clear", self.eval_act2_clear))
        self.eval_act3_clear = float(state.get("eval_act3_clear", self.eval_act3_clear))
        self.eval_avg_floor = float(state.get("eval_avg_floor", self.eval_avg_floor))
        self.campfire_cf_mult = float(state.get("campfire_cf_mult", self.campfire_cf_mult))
        self.pick_entropy_mult = float(state.get("pick_entropy_mult", self.pick_entropy_mult))
        return True


class PlateauEscapeDetector:
    """Detect stagnating unbiased evaluations and pulse LR / entropy / frontier / Boss MCTS sims."""

    def __init__(
        self,
        enabled: bool = True,
        patience: int = 3,
        escape_batches: int = 64,
        min_delta: float = 0.15,
    ) -> None:
        self.enabled = bool(enabled)
        self.patience = max(2, int(patience))
        self.escape_batches = max(8, int(escape_batches))
        self.min_delta = float(min_delta)
        self.best_metric: float = -1e9
        self.stagnant_evals: int = 0
        self.escape_remaining_batches: int = 0
        self.escape_cycles_triggered: int = 0
        self.total_evals: int = 0

    @property
    def is_escaping(self) -> bool:
        return bool(self.enabled and self.escape_remaining_batches > 0)

    def observe_eval(self, metric_floor: float) -> bool:
        """Record one clean eval observation; returns True on the exact trigger of an escape pulse."""
        if not self.enabled or not math.isfinite(float(metric_floor)):
            return False
        self.total_evals += 1
        m = float(metric_floor)
        if m > self.best_metric + self.min_delta:
            self.best_metric = m
            self.stagnant_evals = 0
            return False
        if self.total_evals <= 1:
            self.best_metric = max(self.best_metric, m)
            return False
        self.stagnant_evals += 1
        if self.stagnant_evals >= self.patience:
            self.stagnant_evals = 0
            self.escape_remaining_batches = self.escape_batches
            self.escape_cycles_triggered += 1
            return True
        return False

    def step_batch(self) -> None:
        if self.escape_remaining_batches > 0:
            self.escape_remaining_batches -= 1

    def modifiers(
        self,
        base_frontier_prob: float,
        adaptive_ctrl: AdaptiveCurriculumController | None = None,
    ) -> dict[str, Any]:
        daily_f = (
            adaptive_ctrl.effective_frontier_prob(base_frontier_prob)
            if adaptive_ctrl is not None
            else max(0.0, float(base_frontier_prob))
        )
        if self.is_escaping:
            # Never inflate macro entropy while card pick rate is already over-drafting
            ent_mult = 1.40
            if adaptive_ctrl is not None and float(getattr(adaptive_ctrl, "pick_entropy_mult", 1.0)) < 0.85:
                ent_mult = 1.0
            return {
                "escaping": True,
                "frontier_prob": max(daily_f, 0.28),
                "boss_sims_mult_add": 0.60,
                "entropy_mult": ent_mult,
                "lr_boost_mult": 1.60,
            }
        return {
            "escaping": False,
            "frontier_prob": daily_f,
            "boss_sims_mult_add": 0.0,
            "entropy_mult": 1.0,
            "lr_boost_mult": 1.0,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_metric": float(self.best_metric),
            "stagnant_evals": int(self.stagnant_evals),
            "escape_remaining_batches": int(self.escape_remaining_batches),
            "escape_cycles_triggered": int(self.escape_cycles_triggered),
            "total_evals": int(self.total_evals),
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> bool:
        if not isinstance(state, dict):
            return False
        self.best_metric = float(state.get("best_metric", self.best_metric))
        self.stagnant_evals = int(state.get("stagnant_evals", 0))
        self.escape_remaining_batches = int(state.get("escape_remaining_batches", 0))
        self.escape_cycles_triggered = int(state.get("escape_cycles_triggered", 0))
        self.total_evals = int(state.get("total_evals", 0))
        return True
