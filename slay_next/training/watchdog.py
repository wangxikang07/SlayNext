"""Online Training Drift Watchdog & Auto-Rollback Controller (Pillar 5).

Monitors optimization and behavioral invariants continuously across training
batches and deterministic evaluations:
  - Optimization alerts: macro IS clip fraction / KL spikes, critic EV breakdown, battle KL
  - Behavioral alerts: sustained card over-drafting (>80% pick rate) & Campfire Rest collapse
  - Evaluation regression recovery: automatically rolls live weights back to the last
    verified anchor checkpoint when deterministic evaluation drops repeatedly, reducing
    LRs temporarily to stabilize training without silent runaway collapse.
"""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any


def _safe_qsize(q) -> str:
    """Queue depth for logging; 'na' where qsize() is unsupported."""
    try:
        return str(int(q.qsize()))
    except (NotImplementedError, OSError, ValueError):
        return "na"


def _heavy_process_report(exclude_pids: set[int] | None = None) -> tuple[int, list[str]]:
    """Count external CPU-heavy processes (cargo, rustc, python, java, node)."""
    exclude = set(exclude_pids or ())
    try:
        out = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return 0, []
    heavy: list[str] = []
    for line in out.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) < 2:
            continue
        name = parts[0].lower()
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        if pid in exclude:
            continue
        if name in ("cargo.exe", "rustc.exe", "link.exe", "javac.exe", "java.exe", "node.exe", "python.exe"):
            heavy.append(parts[0])
    return len(heavy), heavy


def _acquire_train_lock(path: Path) -> bool:
    """Publish a lock file so competing tools know a training run owns this box."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"pid={os.getpid()}\nstarted={time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
        return True
    except Exception:
        return False


class DriftWatchdog:
    """Self-healing monitor guarding long-horizon PPO/MCTS co-evolution."""

    def __init__(
        self,
        enabled: bool = True,
        rollback_enabled: bool = True,
        rollback_margin: float = 2.5,
        consecutive_drops_trigger: int = 2,
        min_games_before_rollback: int = 2048,
        cooldown_games: int = 2048,
    ) -> None:
        self.enabled = bool(enabled)
        self.rollback_enabled = bool(rollback_enabled)
        self.rollback_margin = float(rollback_margin)
        self.consecutive_drops_trigger = max(2, int(consecutive_drops_trigger))
        self.min_games_before_rollback = max(0, int(min_games_before_rollback))
        self.cooldown_games = max(512, int(cooldown_games))

        self.anchor_score: float = float("-inf")
        self.anchor_done: int = 0
        self.anchor_macro_sd: dict | None = None
        self.anchor_critic_sd: dict | None = None
        self.anchor_battle_sd: dict | None = None
        self.anchor_playout: list[float] | None = None
        self.anchor_playout_nnue: list[float] | None = None
        self.anchor_playout_leaf: list[float] | None = None

        self.consecutive_drops: int = 0
        self.last_rollback_done: int = -10**9
        self.rollbacks: int = 0
        self.overdraft_streak: int = 0
        self.macro_lr_mult: float = 1.0
        self.battle_lr_mult: float = 1.0
        self.lr_cooldown_batches: int = 0

    @staticmethod
    def _cpu_clone_sd(sd: dict) -> dict:
        return {
            k: v.detach().cpu().clone() if hasattr(v, "detach") else copy.deepcopy(v)
            for k, v in sd.items()
        }

    def set_anchor(
        self,
        done_games: int,
        score: float,
        macro_sd: dict,
        critic_sd: dict,
        battle_sd: dict,
        playout_weights: list[float] | None = None,
        playout_nnue_weights: list[float] | None = None,
        playout_leaf_weights: list[float] | None = None,
    ) -> None:
        """Record a verified deterministic checkpoint anchor."""
        self.anchor_done = int(done_games)
        self.anchor_score = float(score)
        self.anchor_macro_sd = self._cpu_clone_sd(macro_sd)
        self.anchor_critic_sd = self._cpu_clone_sd(critic_sd)
        self.anchor_battle_sd = self._cpu_clone_sd(battle_sd)
        self.anchor_playout = list(playout_weights) if playout_weights is not None else None
        self.anchor_playout_nnue = list(playout_nnue_weights) if playout_nnue_weights is not None else None
        self.anchor_playout_leaf = list(playout_leaf_weights) if playout_leaf_weights is not None else None
        self.consecutive_drops = 0

    def observe_batch(
        self,
        card_pick_rate: float | None = None,
        camp_rest15: float | None = None,
        macro_clip_frac: float | None = None,
        macro_kl: float | None = None,
        critic_ev: float | None = None,
        battle_kl: float | None = None,
    ) -> dict[str, Any]:
        """Inspect one training batch and return temporary LR multipliers + alerts."""
        alerts: list[str] = []
        if not self.enabled:
            return {"macro_lr_mult": 1.0, "battle_lr_mult": 1.0, "alerts": alerts}

        if self.lr_cooldown_batches > 0:
            self.lr_cooldown_batches -= 1
            if self.lr_cooldown_batches == 0:
                self.macro_lr_mult = 1.0
                self.battle_lr_mult = 1.0

        if macro_clip_frac is not None and math.isfinite(macro_clip_frac) and macro_clip_frac > 0.25:
            alerts.append(f"macro_clip_high={macro_clip_frac:.2f}")
            self.macro_lr_mult = min(self.macro_lr_mult, 0.5)
            self.lr_cooldown_batches = max(self.lr_cooldown_batches, 3)

        if macro_kl is not None and math.isfinite(macro_kl) and macro_kl > 0.08:
            alerts.append(f"macro_kl_high={macro_kl:.3f}")
            self.macro_lr_mult = min(self.macro_lr_mult, 0.5)
            self.lr_cooldown_batches = max(self.lr_cooldown_batches, 3)

        if battle_kl is not None and math.isfinite(battle_kl) and battle_kl > 0.08:
            alerts.append(f"battle_kl_high={battle_kl:.3f}")
            self.battle_lr_mult = min(self.battle_lr_mult, 0.5)
            self.lr_cooldown_batches = max(self.lr_cooldown_batches, 3)

        if card_pick_rate is not None and math.isfinite(card_pick_rate) and card_pick_rate > 0.78:
            self.overdraft_streak += 1
            if self.overdraft_streak >= 2 or card_pick_rate > 0.80:
                alerts.append(f"card_overdraft={card_pick_rate * 100:.1f}%")
                self.macro_lr_mult = min(self.macro_lr_mult, 0.5)
                self.lr_cooldown_batches = max(self.lr_cooldown_batches, 4)
        else:
            self.overdraft_streak = 0

        if camp_rest15 is not None and math.isfinite(camp_rest15) and camp_rest15 < 0.65:
            alerts.append(f"camp_rest15_low={camp_rest15:.2f}")

        if critic_ev is not None and math.isfinite(critic_ev) and critic_ev < -0.10:
            alerts.append(f"critic_ev_neg={critic_ev:.2f}")

        return {
            "macro_lr_mult": float(self.macro_lr_mult),
            "battle_lr_mult": float(self.battle_lr_mult),
            "alerts": alerts,
        }

    def observe_eval(
        self,
        done_games: int,
        score: float,
        macro_sd: dict,
        critic_sd: dict,
        battle_sd: dict,
        playout_weights: list[float] | None = None,
        playout_nnue_weights: list[float] | None = None,
        playout_leaf_weights: list[float] | None = None,
    ) -> dict[str, Any]:
        """Update anchor on verified improvement or trigger rollback after sustained drop."""
        if not self.enabled:
            return {"action": "disabled"}

        if self.anchor_macro_sd is None or float(score) >= self.anchor_score - 0.15:
            improved = self.anchor_macro_sd is None or float(score) > self.anchor_score
            if improved or (int(done_games) - self.anchor_done >= 4096 and float(score) >= self.anchor_score - 0.15):
                self.set_anchor(done_games, max(float(score), self.anchor_score if self.anchor_macro_sd is not None else float(score)),
                                macro_sd, critic_sd, battle_sd, playout_weights,
                                playout_nnue_weights=playout_nnue_weights,
                                playout_leaf_weights=playout_leaf_weights)
                return {"action": "anchor_updated", "anchor_score": float(self.anchor_score)}
            self.consecutive_drops = 0
            return {"action": "ok", "anchor_score": float(self.anchor_score)}

        drop = float(self.anchor_score - float(score))
        if drop > self.rollback_margin:
            self.consecutive_drops += 1
        else:
            self.consecutive_drops = 0

        can_rollback = (
            self.rollback_enabled
            and self.anchor_macro_sd is not None
            and int(done_games) >= self.min_games_before_rollback
            and self.consecutive_drops >= self.consecutive_drops_trigger
            and (int(done_games) - self.last_rollback_done) >= self.cooldown_games
        )
        if can_rollback:
            self.rollbacks += 1
            self.last_rollback_done = int(done_games)
            self.consecutive_drops = 0
            self.macro_lr_mult = 0.5
            self.battle_lr_mult = 0.5
            self.lr_cooldown_batches = 6
            return {
                "action": "rollback",
                "anchor_score": float(self.anchor_score),
                "anchor_done": int(self.anchor_done),
                "current_score": float(score),
                "drop": float(drop),
                "rollbacks": int(self.rollbacks),
                "macro_sd": self._cpu_clone_sd(self.anchor_macro_sd),
                "critic_sd": self._cpu_clone_sd(self.anchor_critic_sd),
                "battle_sd": self._cpu_clone_sd(self.anchor_battle_sd),
                "playout": list(self.anchor_playout) if self.anchor_playout is not None else None,
                "playout_nnue": list(self.anchor_playout_nnue) if self.anchor_playout_nnue is not None else None,
                "playout_leaf": list(self.anchor_playout_leaf) if self.anchor_playout_leaf is not None else None,
            }
        return {
            "action": "warn_drop" if self.consecutive_drops > 0 else "ok",
            "anchor_score": float(self.anchor_score),
            "current_score": float(score),
            "consecutive_drops": int(self.consecutive_drops),
        }


def extract_batch_health_metrics(results: list[dict]) -> tuple[float | None, float | None, float | None]:
    """Compute `(card_pick_rate, low_hp_rest15, low_hp_rest35)` across clean batch rollouts."""
    offers = 0
    picks = 0
    c15_tot = 0
    c15_rest = 0
    c35_tot = 0
    c35_rest = 0
    for r in results:
        if not isinstance(r, dict) or r.get("crashed") or r.get("is_frontier"):
            continue
        offers += int(r.get("card_offers", 0) or 0)
        picks += int(r.get("card_picks", 0) or 0)
        for c in (r.get("campfire_ctx") or ()):
            hp_r = float(c.get("hp_ratio", 1.0))
            chose_rest = int(c.get("chose", -1)) == 0
            if hp_r <= 0.22:
                c15_tot += 1
                if chose_rest:
                    c15_rest += 1
            if hp_r <= 0.42:
                c35_tot += 1
                if chose_rest:
                    c35_rest += 1
    pick_rate = (float(picks) / float(offers)) if offers >= 8 else None
    rest15 = (float(c15_rest) / float(c15_tot)) if c15_tot >= 2 else None
    rest35 = (float(c35_rest) / float(c35_tot)) if c35_tot >= 2 else None
    return pick_rate, rest15, rest35
