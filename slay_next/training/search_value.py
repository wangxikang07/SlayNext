"""Learned leaf values for battle search -- the replacement for the hand-tuned
rollout score in `rust_engine/src/mcts.rs`.

Why this module exists
----------------------
The battle teacher/evaluator used to be a hand-tuned function of a scripted
playout (`rollout_to_outcome` / `rollout_leaves`):

    win   -> 0.8 + 2.2 * (hp_retained * w + potion_retention * (1 - w))
    loss  -> -2.0 + damage_ratio * 0.5 + turns_survived * 0.2
    cap   -> -2.0 + damage_ratio * 1.5

Every constant in there (0.8, 2.2, 0.35, 0.05, 1.5, 0.2, the 25-turn cap, the
0.95/0.65 `w`) is hand-written prior knowledge, and it defines the scale that
the search optimises.  It is also the single value function shared by the
distillation teacher, the training-time evaluator and the deployed search
server, so its shape leaks into everything the agent learns.

`tools/probe_aux_potential.py`-style audits are why we no longer trust
hand-shaped potentials without a measurement, and the deck potential already
moved to "fit from run outcomes, admit only on cross-validated AUC".  This
module applies the same discipline to the battle leaf value.

The quantity we regress
-----------------------
    V(s) = E[ (final_floor - floor(s)) / 55 | s ]

i.e. *expected remaining floors of the run* from the battle state, normalised to
[0, 1].  This is the objective the user has legislated (成绩由层数决定), it is
measured from real run outcomes rather than invented, and it prices everything
the hand score priced by hand:

  * dying in this fight -> 0 remaining floors (the loss boundary is implicit);
  * winning at 5 HP instead of 30 HP -> fewer remaining floors, because the
    model learns how HP converts into progress from actual runs;
  * long fights (Awakened One / Heart / Shield & Spear) need no special
    horizon branch: an unresolved state is simply worth its expected future.

One scale, one function, for BOTH resolved ("terminal") and unresolved
("horizon") leaves.  That is deliberate: mixing a learned scale for horizon
leaves with the hand-tuned scale for resolved leaves makes the search compare
incomparable numbers, which is exactly the failure mode that made "neural
leaves" unusable in earlier attempts (`LeafResult.terminal` + a value head).

The continuation policy inside the playout is still `greedy_pick` in Rust (with
`horizon_turns`/`horizon_steps` capping it).  That is a *search structure*
choice, identical to the deployed search server, and is not a value constant;
`tools/fit_run_value.py` and `docs/plans/2026-10-20-teacher-value-plan.md`
record it as the next thing to audit.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn as nn

ACTION_DIM = 76
ACTION_END_TURN = 75

# Same clip window the deployed search server uses for learned leaf values.
VALUE_CLIP = (-2.0, 3.0)

# Context appended to the 460-dim battle observation.  The battle encoder has no
# absolute floor/act (only `floors_to_boss`), so without this the model cannot
# know whether "18 remaining floors" means the run is almost over or barely
# started.
CTX_DIM = 4
FLOOR_MAX = 55.0
ACT_MAX = 4.0


def aggregate_leaf_qs(
    acts: Iterable[int],
    qs: Iterable[float],
    temp: float = 0.5,
    avoid_premature_endturn: bool = False,
):
    """Turn per-simulation (action, Q) pairs into (best_action, policy_dist).

    Canonical implementation: `scripts/search_server.py` imports this one so the
    deployed searcher and the training teacher cannot drift apart.
    """
    acts = list(acts)
    qs = [float(q) for q in qs]
    if not acts:
        return ACTION_END_TURN, [0.0] * ACTION_DIM
    uniq = sorted(set(acts))
    acc = {a: [0.0, 0] for a in uniq}
    for a, q in zip(acts, qs):
        acc[a][0] += q
        acc[a][1] += 1
    mean_q = {a: acc[a][0] / max(1, acc[a][1]) for a in uniq}

    non_endturn = [a for a in uniq if a != ACTION_END_TURN]
    if avoid_premature_endturn and non_endturn and ACTION_END_TURN in mean_q:
        best_play = max(non_endturn, key=lambda a: mean_q[a])
        if mean_q[ACTION_END_TURN] - mean_q[best_play] < 0.05:
            mean_q[ACTION_END_TURN] = mean_q[best_play] - 0.01

    arr = np.array([mean_q[a] for a in uniq], dtype=np.float32)
    w = np.exp((arr - arr.max()) / max(1e-3, float(temp)))
    w /= w.sum()
    dist = [0.0] * ACTION_DIM
    for a, ww in zip(uniq, w):
        dist[a] = float(ww)
    return uniq[int(np.argmax(w))], dist


def run_context(env) -> np.ndarray:
    """Run-level context for a live `RustFullRunEnv` battle."""
    floor = int(env.get_current_floor())
    try:
        act = int(env.get_act())
    except Exception:
        act = 1
    try:
        is_boss = 1.0 if env.is_boss() else 0.0
    except Exception:
        is_boss = 1.0 if floor in (16, 33, 50, 55) else 0.0
    try:
        is_hard = 1.0 if env.is_elite_or_boss() else 0.0
    except Exception:
        is_hard = is_boss
    return np.array([floor / FLOOR_MAX, act / ACT_MAX, is_boss, is_hard], dtype=np.float32)


def context_from_row(floor: int) -> np.ndarray:
    """Same vector, rebuilt from a recorded floor (dataset side)."""
    floor = int(floor)
    act = 1 if floor <= 16 else 2 if floor <= 33 else 3 if floor <= 51 else 4
    is_boss = 1.0 if floor in (16, 33, 50, 55) else 0.0
    is_hard = 1.0 if (is_boss or floor in (8, 25, 42)) else 0.0
    # Elites are not recoverable from the floor number alone; the recorded rows
    # carry `is_hard` explicitly, so this fallback is only for ad-hoc use.
    return np.array([floor / FLOOR_MAX, act / ACT_MAX, is_boss, is_hard], dtype=np.float32)


class RunValueNet(nn.Module):
    """V(s) = expected remaining floors / 55 (floor head) and P(heart_win | s) (heart head).

    Deliberately small.  The label is one number per RUN (every decision in a run
    shares it), so the effective sample size is the number of runs, not the
    number of decisions -- a big model would memorise runs, not states.
    """

    def __init__(self, obs_dim: int = 492, ctx_dim: int = CTX_DIM, hidden: int = 128, dual_head: bool = True):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.ctx_dim = int(ctx_dim)
        self.dual_head = bool(dual_head)
        self.body = nn.Sequential(
            nn.Linear(obs_dim + ctx_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 64),
            nn.ReLU(),
        )
        self.floor_head = nn.Linear(64, 1)
        self.heart_head = nn.Linear(64, 1) if dual_head else None
        # Backwards compatibility: self.head points to floor_head
        self.head = self.floor_head

    def forward(self, obs: torch.Tensor, ctx: torch.Tensor, return_heart: bool = False) -> torch.Tensor:
        feat = self.body(torch.cat([obs, ctx], dim=-1))
        if return_heart and self.heart_head is not None:
            return torch.sigmoid(self.heart_head(feat)).squeeze(-1)
        return self.floor_head(feat).squeeze(-1)


def make_run_value_fn(model: RunValueNet, device: str = "cpu", heart_threshold_floor: int = 50) -> Callable:
    """Wrap a RunValueNet as `fn(obs_batch, ctx) -> np.ndarray` for the search.

    When floor >= heart_threshold_floor (Heart / Act-4), if model has heart_head,
    uses P(heart_win | s) instead of remaining floors / 55 (which is 0 at floor 55).
    """

    def fn(obs_batch: np.ndarray, ctx: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            o = torch.as_tensor(np.asarray(obs_batch, dtype=np.float32), device=device)
            c = torch.as_tensor(
                np.broadcast_to(np.asarray(ctx, dtype=np.float32), (o.shape[0], ctx.shape[0])).copy(),
                device=device,
            )
            cur_floor = float(ctx[0]) * FLOOR_MAX
            use_heart = (cur_floor >= heart_threshold_floor and getattr(model, "heart_head", None) is not None)
            if use_heart:
                return model(o, c, return_heart=True).detach().cpu().numpy().reshape(-1)
            return model(o, c).detach().cpu().numpy().reshape(-1)

    return fn


def leaf_decision(
    env,
    value_fn: Callable | None,
    n_sims: int,
    horizon_turns: int = 2,
    horizon_steps: int = 12,
    early_stop: bool = True,
    n_dets: int = 3,
    temp: float = 0.05,
    stats: dict | None = None,
    prefer_terminal: bool = False,
):
    """Battle decision from search leaves.

    `prefer_terminal=False` (default): every leaf -- resolved or horizon-capped --
    is scored by `value_fn`.  One scale throughout, which is what a learned value
    needs.

    `prefer_terminal=True`: resolved leaves use the hand-tuned terminal score that
    Rust already computed (`LeafResult.terminal`), unresolved ones get a neutral
    0.0.  Originally a control only: same flat search structure with the hand
    value, so a difference against the learned value isolates the value from the
    structure.  It is now also a deployment path -- the JNI bridge runs this exact
    structure (3 determinizations, uniform rollouts per root action, mean terminal
    score, argmax) in search_sync_state_flat, behind -Dstsai.search.flat=1.  The
    simulator measured +8.06 +- 1.35 floors over the PUCT tree on identical
    weights and seeds, which is why the structure left the lab at all; see
    docs/plans/2026-10-30-search-structure.md.
    """
    """Learned-leaf battle decision: (action, dist) or None when there is nothing to do.

    Every leaf -- resolved OR horizon-capped -- is scored by the same `value_fn`,
    so the search compares one scale throughout.

    `stats` (optional dict) is updated in place with the diagnostics that decide
    whether this value function is usable at all:
        leaves        -- number of leaves scored
        spread        -- mean over actions of (max Q - min Q): the within-decision
                         signal.  If this is ~0 the value cannot rank actions and
                         the teacher is just noise, no matter how good its
                         absolute accuracy is.
        q_min/q_max   -- absolute range, to catch a dead/constant model.
        n_unique_act  -- root action coverage
    """
    acts, _terms, leaf_obs = env.get_battle_leaves(
        int(n_sims), int(horizon_turns), int(horizon_steps), bool(early_stop), int(n_dets)
    )
    if not acts:
        return None
    if prefer_terminal:
        qs = np.clip(np.array([0.0 if t is None else float(t) for t in _terms], dtype=np.float32),
                     *VALUE_CLIP)
    else:
        if value_fn is None:
            raise RuntimeError("leaf_decision: value_fn is required unless prefer_terminal=True")
        ctx = run_context(env)
        batch = np.asarray(leaf_obs, dtype=np.float32)
        qs = np.clip(np.asarray(value_fn(batch, ctx), dtype=np.float32), *VALUE_CLIP)
    best, dist = aggregate_leaf_qs(acts, qs, temp=temp)

    if stats is not None:
        per_act: dict[int, list[float]] = {}
        for a, q in zip(acts, qs):
            per_act.setdefault(int(a), []).append(float(q))
        spreads = [max(v) - min(v) for v in per_act.values()]
        stats["leaves"] = int(stats.get("leaves", 0)) + int(len(acts))
        stats["calls"] = int(stats.get("calls", 0)) + 1
        stats["spread"] = float(stats.get("spread", 0.0)) + float(np.mean(spreads) if spreads else 0.0)
        stats["q_min"] = min(float(stats.get("q_min", 1e9)), float(qs.min()))
        stats["q_max"] = max(float(stats.get("q_max", -1e9)), float(qs.max()))
        stats["n_unique_act"] = int(stats.get("n_unique_act", 0)) + len(per_act)
        if prefer_terminal:
            stats["unresolved"] = int(stats.get("unresolved", 0)) + sum(1 for t in _terms if t is None)
        # `dist_max` is the distillation-target sharpness: a near-uniform target
        # teaches the policy nothing (and, as a CE target, actively pushes it
        # toward uniform). The learned value lives on a [0,1] scale, so its
        # temperature is NOT interchangeable with the hand score's.
        stats["dist_max"] = float(stats.get("dist_max", 0.0)) + float(max(dist))
    return best, dist


def summarise_stats(stats: dict) -> str:
    calls = max(1, int(stats.get("calls", 0)))
    return (
        f"calls {calls} | leaves/call {stats.get('leaves', 0) / calls:.1f} | "
        f"actions/decision {stats.get('n_unique_act', 0) / calls:.1f} | "
        f"mean within-decision spread {stats.get('spread', 0.0) / calls:.4f} | "
        f"target max-prob {stats.get('dist_max', 0.0) / calls:.3f} | "
        f"Q range [{stats.get('q_min', 0.0):+.3f}, {stats.get('q_max', 0.0):+.3f}]"
    )
