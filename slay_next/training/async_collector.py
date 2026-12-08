"""Bounded-staleness (<= 1-step lag) asynchronous Actor-Learner rollout collector.

Architecture & Race-Freedom Guarantees:
- Background collector thread exclusively owns `RustVecUnifiedEnv`, `SlotBuffer`s,
  `CombatPracticeReservoir`, `RunCheckpointReservoir`, `RustIsTreeBatch`, optional
  `RustMacroVineBatch`, its own `actor_net` parameter copy, its own `PinnedWireStaging`,
  and a dedicated CUDA `actor_stream`.
- Token-ring barrier enforces `max_staleness <= 1`:
    1. Actor produces Batch_0 with theta_0, pushes to `out_q`, immediately starts Batch_1
       with theta_0 while Learner trains Batch_0 (theta_0 -> theta_1).
    2. After finishing Batch_1, Actor parks idle on `_barrier_cmd_q` BEFORE touching `actor_net`
       again. Learner finishes updating theta_1, calls `sync_weights_and_release(net)` which
       atomically copies `net -> actor_net` via `_foreach_copy_` while Actor is parked, then
       releases Actor to deliver Batch_1 and immediately collect Batch_2 with theta_1!
- Zero data races on `actor_net` or Python reservoirs; any worker exception is propagated
  immediately to the main Learner thread without deadlocking.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import queue
import threading
import time
from typing import Any, Callable

import numpy as np
import torch

from slay_next.models.unified_net import UnifiedNet
from slay_next.training.macro_vine import (
    compute_vine_slot_mults,
    run_macro_vine_batch,
    select_macro_vine_slots,
    spawn_macro_vine_groups,
)
from slay_next.training.unified_ppo import (
    PRIV_DIM,
    UNIFIED_WIRE_BYTES,
    CombatPracticeReservoir,
    PinnedWireStaging,
    RunCheckpointReservoir,
    UnifiedRewardConfig,
    compute_full_run_step_reward,
)

_ZERO_TREE_PI = np.zeros((76,), dtype=np.float32)
_ZERO_TREE_PI.setflags(write=False)


@dataclass
class RolloutPacket:
    """Immutable batch payload transferred from Actor thread to Learner thread."""

    batch_id: int
    weight_version: int
    episodes: list[dict[str, Any]]
    buffered_decisions: int
    roll_ms: float
    dist_ms: float
    vine_ms: float
    # Incremental episode/telemetry deltas
    games_done: int
    full_runs_done: int
    total_decisions: int
    session_decisions: int
    next_seed: int
    run_wins: int
    practice_games: int
    practice_wins: int
    new_run_floors: list[int] = field(default_factory=list)
    new_run_act1: list[int] = field(default_factory=list)
    new_run_act2: list[int] = field(default_factory=list)
    new_run_act3: list[int] = field(default_factory=list)
    new_run_act4: list[int] = field(default_factory=list)
    new_run_heart_wins: list[int] = field(default_factory=list)
    new_run_key_counts: list[int] = field(default_factory=list)
    new_run_key_r: list[int] = field(default_factory=list)
    new_run_key_e: list[int] = field(default_factory=list)
    new_run_key_s: list[int] = field(default_factory=list)
    dec_scored_counts: dict[int, int] = field(default_factory=dict)
    dec_auto_counts: dict[int, int] = field(default_factory=dict)
    auto_end_turns_delta: int = 0
    vine_groups_done: int = 0
    target_reached: bool = False
    wall_expired: bool = False


class AsyncRolloutCollector:
    """Overlaps CPU Rust rollouts + IS-Tree + Macro Vine with GPU PPO learner updates."""

    def __init__(
        self,
        *,
        sts_mod: Any,
        actor_net: UnifiedNet,
        device: torch.device,
        use_bf16: bool,
        k_envs: int,
        target_decisions: int,
        target_games: int,
        count_full_only: bool,
        start_games_done: int,
        start_full_runs_done: int,
        start_total_decisions: int,
        start_next_seed: int,
        seed: int,
        scaffold_keys: int,
        ascension: int,
        asc_schedule: list[tuple[float, int]],
        scheduled_asc_fn: Callable[[int, list[tuple[float, int]], float], int],
        combat_practice_frac: float,
        fork_frac: float,
        tree_distill_frac: float,
        tree_distill_sims: int,
        macro_vine_frac: float,
        macro_vine_horizon: int,
        macro_vine_tau: float,
        auto_end_turn: bool,
        reward_cfg: UnifiedRewardConfig,
        max_wall_sec: float,
        t_start: float,
        slot_buffer_cls: Any,
        decision_names: dict[int, str],
        start_weight_version: int = 0,
        start_session_decisions: int = 0,
        init_ready_ev: Any | None = None,
        reservoir: CombatPracticeReservoir | None = None,
        run_reservoir: RunCheckpointReservoir | None = None,
        fight_center: Any | None = None,
        macro_vine_sigma_floor: float = 0.025,
        macro_vine_min_spread: float = 0.01,
        macro_vine_prior_eps: float = 0.08,
        macro_vine_elite_horizon: bool = False,
        macro_vine_to_boss: bool = False,
        tree_leaf_mode: int = 1,
        tree_auto_end_turn: bool = False,
        tree_enable_dag: bool = False,
        use_cuda_graphs: bool = False,
        asc_mix: list[tuple[int, float]] | None = None,
        scaffold_keys_mix: list[tuple[int, float]] | None = None,
        macro_vine_crn_k: int = 1,
        macro_vine_max_branches: int = 384,
        macro_vine_mpo_kl: float = 0.0,
        macro_vine_shop_eps: float = 0.20,
    ) -> None:
        self._sts = sts_mod
        self.actor_net = actor_net
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self.k_envs = int(k_envs)
        self.target_decisions = int(target_decisions)
        self.target_games = max(1, int(target_games))
        self.count_full_only = bool(count_full_only)
        self._games_done = int(start_games_done)
        self._full_runs_done = int(start_full_runs_done)
        self._total_decisions = int(start_total_decisions)
        self._session_decisions = int(start_session_decisions)
        self._next_seed = int(start_next_seed)
        self._seed = int(seed)
        self._scaffold_keys = int(scaffold_keys)
        self._scaffold_keys_mix = list(scaffold_keys_mix) if scaffold_keys_mix else []
        self._ascension = int(ascension)
        self._asc_schedule = list(asc_schedule)
        self._scheduled_asc_fn = scheduled_asc_fn
        self._asc_mix = list(asc_mix) if asc_mix else []
        self._combat_practice_frac = float(combat_practice_frac)
        self._fork_frac = float(fork_frac)
        self._tree_distill_frac = float(tree_distill_frac)
        self._tree_distill_sims = int(tree_distill_sims)
        self._macro_vine_frac = float(macro_vine_frac)
        self._macro_vine_horizon = int(macro_vine_horizon)
        self._macro_vine_tau = float(macro_vine_tau)
        self._macro_vine_sigma_floor = float(macro_vine_sigma_floor)
        self._macro_vine_min_spread = float(macro_vine_min_spread)
        self._macro_vine_prior_eps = float(macro_vine_prior_eps)
        self._macro_vine_elite_horizon = bool(macro_vine_elite_horizon)
        self._macro_vine_to_boss = bool(macro_vine_to_boss)
        self._macro_vine_crn_k = max(1, int(macro_vine_crn_k))
        self._macro_vine_max_branches = max(1, int(macro_vine_max_branches))
        self._macro_vine_mpo_kl = float(macro_vine_mpo_kl)
        self._macro_vine_shop_eps = float(macro_vine_shop_eps)
        self._tree_leaf_mode = int(tree_leaf_mode)
        self._tree_auto_end_turn = bool(tree_auto_end_turn)
        self._tree_enable_dag = bool(tree_enable_dag)
        if bool(use_cuda_graphs) and self.device.type == "cuda":
            self.actor_net.attach_graph_runners(
                self.device,
                policy_buckets=(4, 8, 16, 32, 64),
                infer_buckets=(4, 8, 16, 32, 64),
            )
            self._graph_runner = getattr(self.actor_net, "_infer_graph_runner", None)
        else:
            self._graph_runner = None
        self._auto_end_turn = bool(auto_end_turn)
        self._reward_cfg = reward_cfg
        self._max_wall_sec = float(max_wall_sec)
        self._t_start = float(t_start)
        self._slot_buffer_cls = slot_buffer_cls
        self._decision_names = dict(decision_names)
        self._init_ready_ev = init_ready_ev
        self.reservoir = reservoir if reservoir is not None else CombatPracticeReservoir(cap_per_cat=256)
        self.run_reservoir = run_reservoir if run_reservoir is not None else RunCheckpointReservoir(cap_per_act=128)
        self._fight_center = fight_center

        self._actor_stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self._out_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=2)
        self._parked_ev = threading.Event()
        self._release_q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=2)
        self._stop_ev = threading.Event()

        self._weight_version = int(start_weight_version)
        self._batch_id = 0
        self._actor_params = [p for p in self.actor_net.parameters()]
        self._actor_bufs = [b for b in self.actor_net.buffers()]
        self._thread = threading.Thread(target=self._worker_main, name="SlayAsyncActor", daemon=True)

    def _pick_ascension(self, prog: float, rng: np.random.Generator) -> int:
        if self._asc_mix:
            ascs = [a for a, _ in self._asc_mix]
            probs = [p for _, p in self._asc_mix]
            return int(rng.choice(ascs, p=probs))
        return int(self._scheduled_asc_fn(self._ascension, self._asc_schedule, prog))

    def _pick_scaffold_keys(self, rng: np.random.Generator) -> int:
        if self._scaffold_keys_mix:
            modes = [m for m, _ in self._scaffold_keys_mix]
            probs = [p for _, p in self._scaffold_keys_mix]
            return int(rng.choice(modes, p=probs))
        return int(self._scaffold_keys)

    def _reset_slot(
        self,
        vec: Any,
        s_idx: int,
        buf: Any,
        reservoir: CombatPracticeReservoir,
        run_reservoir: RunCheckpointReservoir,
        rng: np.random.Generator,
        weight_ver: int,
    ) -> None:
        """Mutually exclusive 3-way episode reset from a single uniform draw."""
        eff_prac_p = self._combat_practice_frac if len(reservoir) >= 8 else 0.0
        eff_fork_p = self._fork_frac if len(run_reservoir) >= 1 else 0.0
        u = float(rng.random())
        if u < eff_prac_p:
            cat, idx, snap = reservoir.sample(rng)
            vec.reset_slot_practice(s_idx, snap, self._next_seed)
            buf.reset_for(0, cat, idx)
        elif u < eff_prac_p + eff_fork_p:
            f_bkt, f_idx, rsnap = run_reservoir.sample_with_meta(rng, cur_step=weight_ver)
            f_act = int(getattr(rsnap, "act", f_bkt if isinstance(f_bkt, int) else 2))
            f_tgt_fl = int(getattr(rsnap, "target_floor", 0))
            vec.reset_slot_fork(s_idx, rsnap, self._next_seed)
            buf.reset_for(
                1,
                is_fork=True,
                fork_start_act=f_act,
                fork_idx=f_idx,
                fork_bucket=f_bkt,
                fork_target_floor=f_tgt_fl,
            )
        else:
            prog = float(self._full_runs_done if self.count_full_only else self._games_done) / float(self.target_games)
            asc_now = self._pick_ascension(prog, rng)
            keys_now = self._pick_scaffold_keys(rng)
            vec.reset_slot_full(s_idx, self._next_seed, int(keys_now), int(asc_now))
            buf.reset_for(1)

    def start(self) -> None:
        self._thread.start()

    def get_packet(self) -> RolloutPacket | None:
        """Retrieve next completed `RolloutPacket` or re-raise any worker exception."""
        tag, payload = self._out_q.get()
        if tag == "ERR":
            raise payload
        if tag == "DONE":
            return None
        return payload

    def sync_weights_and_release(
        self,
        src_net: UnifiedNet,
        *,
        target_decisions: int | None = None,
    ) -> None:
        """Wait until Actor parks idle, copy `src_net -> actor_net`, and release next collection."""
        if not self._thread.is_alive() and self._parked_ev.is_set() is False:
            return
        # Wait for worker to either park or exit
        while not self._parked_ev.wait(timeout=0.05):
            if not self._thread.is_alive():
                return
        self._parked_ev.clear()
        if target_decisions is not None:
            self.target_decisions = max(1, int(target_decisions))
        with torch.no_grad():
            src_params = [p for p in src_net.parameters()]
            src_bufs = [b for b in src_net.buffers()]
            if src_params:
                torch._foreach_copy_(self._actor_params, src_params)
            for dst_b, src_b in zip(self._actor_bufs, src_bufs):
                dst_b.copy_(src_b)
        ready_ev = None
        if self.device.type == "cuda":
            ready_ev = torch.cuda.Event()
            ready_ev.record(torch.cuda.current_stream(self.device))
        self._weight_version += 1
        self._release_q.put(("GO", (self._weight_version, ready_ev)))

    def close(self) -> None:
        self._stop_ev.set()
        try:
            self._release_q.put_nowait(("STOP", None))
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=60.0)
            if self._thread.is_alive():
                raise RuntimeError("AsyncRolloutCollector worker thread failed to stop within 60s")

    def _collect_one_batch(
        self,
        vec: Any,
        slot_bufs: list[Any],
        reservoir: CombatPracticeReservoir,
        run_reservoir: RunCheckpointReservoir,
        pending_tree_batch: Any,
        pending_vine_batch: Any | None,
        rollout_staging: PinnedWireStaging | None,
        rng: np.random.Generator,
        weight_ver: int,
        prev_ff_total: int,
    ) -> tuple[RolloutPacket | None, int]:
        completed_episodes: list[dict[str, Any]] = []
        buffered_decisions = 0
        pending_tree_targets: list[tuple[list[np.ndarray], list[float], int]] = []
        pending_vine_targets: list[tuple[list[np.ndarray], list[float], list[float], list[float], int, np.ndarray, int]] = []
        new_run_floors: list[int] = []
        new_run_act1: list[int] = []
        new_run_act2: list[int] = []
        new_run_act3: list[int] = []
        new_run_act4: list[int] = []
        new_run_heart_wins: list[int] = []
        new_run_key_counts: list[int] = []
        new_run_key_r: list[int] = []
        new_run_key_e: list[int] = []
        new_run_key_s: list[int] = []
        dec_scored_counts: dict[int, int] = {k: 0 for k in self._decision_names}
        dec_auto_counts: dict[int, int] = {k: 0 for k in self._decision_names}
        run_wins_delta = 0
        prac_games_delta = 0
        prac_wins_delta = 0

        has_distill = self._tree_distill_frac > 0.0
        has_vine = self._macro_vine_frac > 0.0 and pending_vine_batch is not None
        need_tree_arrays = has_distill or has_vine
        roll_ms_acc = 0.0
        max_ep_decisions = 2500

        while not self._stop_ev.is_set():
            if (self._full_runs_done if self.count_full_only else self._games_done) >= self.target_games:
                break
            t_tick0 = time.perf_counter()
            stream_ctx = torch.cuda.stream(self._actor_stream) if self._actor_stream is not None else _NullContext()
            with stream_ctx:
                if rollout_staging is not None and hasattr(vec, "encode_batch_into_ptr"):
                    batch_t, cand_mask_host, wire_2d, priv_mat, metas = rollout_staging.encode_vec_to_device(
                        vec, self.k_envs, None
                    )
                    dec_types, modes, cur_acts, cur_floors, cur_hps, cur_max_hps = metas
                    tf_host = rollout_staging._host_np["tok_feats"]
                elif rollout_staging is not None:
                    wire_buf, priv_flat, dec_types, modes, cur_acts, cur_floors, cur_hps, cur_max_hps = vec.encode_batch(None)
                    priv_mat = np.asarray(priv_flat, dtype=np.float32).reshape(self.k_envs, PRIV_DIM)
                    wire_2d = np.frombuffer(memoryview(wire_buf), dtype=np.uint8).reshape(self.k_envs, UNIFIED_WIRE_BYTES)
                    batch_t, cand_mask_host = rollout_staging.stage_to_device(wire_buf, self.k_envs, priv_mat=priv_mat)
                    tf_host = rollout_staging._host_np["tok_feats"]
                else:
                    from slay_next.training.unified_ppo import decode_wire_contiguous

                    wire_buf, priv_flat, dec_types, modes, cur_acts, cur_floors, cur_hps, cur_max_hps = vec.encode_batch(None)
                    priv_mat = np.asarray(priv_flat, dtype=np.float32).reshape(self.k_envs, PRIV_DIM)
                    wire_2d = np.frombuffer(memoryview(wire_buf), dtype=np.uint8).reshape(self.k_envs, UNIFIED_WIRE_BYTES)
                    batch_arr = decode_wire_contiguous(wire_buf, self.k_envs, privs=priv_mat, copy=True)
                    batch_t = {k: torch.from_numpy(v).to(self.device) for k, v in batch_arr.items()}
                    cand_mask_host = batch_arr["cand_mask"]
                    tf_host = batch_arr["tok_feats"]
                cur_battle_ids = vec.slot_battle_ids() if hasattr(vec, "slot_battle_ids") else None

                self.actor_net.eval()
                with torch.inference_mode(), torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                    if self._graph_runner is not None:
                        out = self._graph_runner(batch_t, use_priv=True, use_bf16=self.use_bf16)
                    else:
                        out = self.actor_net(batch_t, hl_detach=True, use_priv=True, compute_aux=False)
                    logits_f = out["logits"].float()
                    lp_all = torch.nn.functional.log_softmax(logits_f, dim=-1)
                    probs_all = lp_all.exp()
                    act_t = torch.multinomial(probs_all, 1).squeeze(-1)
                    logp_t = lp_all.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                    val_t = out["value"].float()
                    if has_distill:
                        max_prob_t = probs_all.max(dim=-1).values
                        meta_t = torch.stack([act_t.float(), logp_t, val_t, max_prob_t], dim=-1)
                    else:
                        meta_t = torch.stack([act_t.float(), logp_t, val_t], dim=-1)

                meta_np = meta_t.cpu().numpy()
                acts_np = meta_np[:, 0].astype(np.int64)
                logp_np = meta_np[:, 1]
                vals_np = meta_np[:, 2]
                cand_counts = (cand_mask_host >= 0.5).sum(axis=1)

                dec_arr = np.asarray(dec_types, dtype=np.int32)
                mode_arr = np.asarray(modes, dtype=np.int32)
                distill_slots: list[int] = []
                if has_distill:
                    d_mask = (
                        (dec_arr == 0)
                        & (cand_counts > 1)
                        & ((mode_arr == 0) | (meta_np[:, 3] < 0.70))
                        & (rng.random(self.k_envs) < self._tree_distill_frac)
                    )
                    distill_slots = np.flatnonzero(d_mask).tolist()

                vine_slots: list[int] = []
                if (
                    has_vine
                    and pending_vine_batch is not None
                    and len(pending_vine_targets) < 40
                    and pending_vine_batch.num_branches() < self._macro_vine_max_branches
                ):
                    vine_slots = select_macro_vine_slots(
                        mode_arr,
                        dec_arr,
                        cand_counts,
                        rng,
                        self._macro_vine_frac,
                        40 - len(pending_vine_targets),
                        slot_mults=compute_vine_slot_mults(slot_bufs, cur_floors),
                    )

                logits_d = v_pub_d = logits_v = None
                if distill_slots or vine_slots:
                    n_d = len(distill_slots)
                    comb_idx_t = torch.tensor(distill_slots + vine_slots, device=self.device, dtype=torch.long)
                    packed_dv = (
                        torch.cat([logits_f, out["v_pub"].float().unsqueeze(-1)], dim=-1)
                        .index_select(0, comb_idx_t)
                        .cpu()
                        .numpy()
                    )
                    if n_d > 0:
                        logits_d = np.ascontiguousarray(packed_dv[:n_d, :76], dtype=np.float32)
                        v_pub_d = np.ascontiguousarray(packed_dv[:n_d, 76], dtype=np.float32)
                    if vine_slots:
                        logits_v = packed_dv[n_d:, :76]

                distill_set: set[int] = set()
                if distill_slots and logits_d is not None and v_pub_d is not None:
                    seeds_d = [
                        int(self._seed * 1000003 + self._total_decisions + self._batch_id * 1024 + len(pending_tree_targets) + j)
                        for j in range(len(distill_slots))
                    ]
                    if self._tree_leaf_mode == 0:
                        m1_pos = [j for j, s_i in enumerate(distill_slots) if int(modes[s_i]) == 1]
                        if m1_pos:
                            from slay_next.training.unified_ppo import decode_wire_contiguous

                            m1_slots = [distill_slots[j] for j in m1_pos]
                            wb_m0, *_ = vec.encode_active_batch(m1_slots, 0)
                            arr_m0 = decode_wire_contiguous(wb_m0, len(m1_slots), privs=None, copy=True, int32_indices=False)
                            t_m0 = {k: torch.from_numpy(v).to(self.device) for k, v in arr_m0.items() if k != "priv_feats"}
                            with torch.inference_mode(), torch.amp.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
                                vp0 = self.actor_net(
                                    t_m0,
                                    hl_detach=True,
                                    use_priv=False,
                                    compute_aux=False,
                                    compute_logits=False,
                                )["value"].float().cpu().numpy()
                            for j, val0 in zip(m1_pos, vp0):
                                v_pub_d[j] = float(val0)
                    pending_tree_batch.spawn_from_vec(
                        vec,
                        distill_slots,
                        self._tree_distill_sims,
                        seeds_d,
                        np.ascontiguousarray(logits_d, dtype=np.float32).tobytes(),
                        np.ascontiguousarray(v_pub_d, dtype=np.float32).tobytes(),
                        leaf_mode=self._tree_leaf_mode,
                        auto_end_turn=self._tree_auto_end_turn,
                        enable_dag=self._tree_enable_dag,
                        pub_res_at_terminal=bool(getattr(self.actor_net, "use_combat_res_head", False)),
                    )
                    distill_set = set(distill_slots)

                vine_map: dict[int, tuple[np.ndarray, int]] = {}
                if vine_slots and logits_v is not None and pending_vine_batch is not None:
                    v_seeds = [
                        int(self._seed * 2000003 + self._total_decisions + self._batch_id * 4096 + len(pending_vine_targets) + j + 17)
                        for j in range(len(vine_slots))
                    ]
                    cands_per_group = spawn_macro_vine_groups(
                        pending_vine_batch,
                        vec,
                        vine_slots,
                        v_seeds,
                        self._macro_vine_horizon,
                        self._macro_vine_elite_horizon,
                        self._macro_vine_to_boss,
                        crn_k=self._macro_vine_crn_k,
                        max_total_branches=self._macro_vine_max_branches,
                    )
                    for pos_v, (s_i, cands_g) in enumerate(zip(vine_slots, cands_per_group)):
                        if len(cands_g) >= 2:
                            vine_map[s_i] = (logits_v[pos_v].copy(), int(dec_arr[s_i]))

            for s_idx in range(self.k_envs):
                buf = slot_bufs[s_idx]
                dt = int(dec_types[s_idx])
                if cand_counts[s_idx] <= 1:
                    dec_auto_counts[dt] = dec_auto_counts.get(dt, 0) + 1
                else:
                    dec_scored_counts[dt] = dec_scored_counts.get(dt, 0) + 1

                buf.append_frame(wire_2d[s_idx], priv_mat[s_idx])
                buf.actions.append(int(acts_np[s_idx]))
                buf.log_probs.append(float(logp_np[s_idx]))
                buf.values.append(float(vals_np[s_idx]))
                if need_tree_arrays:
                    buf.tree_pis.append(_ZERO_TREE_PI)
                    buf.has_tree_pi.append(0.0)
                    buf.vine_v_targets.append(0.0)
                    buf.has_vine_v.append(0.0)
                    if s_idx in distill_set:
                        pending_tree_targets.append((buf.tree_pis, buf.has_tree_pi, len(buf.tree_pis) - 1))
                    if s_idx in vine_map:
                        v_log, v_dt = vine_map[s_idx]
                        pending_vine_targets.append(
                            (buf.tree_pis, buf.has_tree_pi, buf.vine_v_targets, buf.has_vine_v, len(buf.tree_pis) - 1, v_log, v_dt)
                        )
                buf.prev_act = int(cur_acts[s_idx])
                buf.prev_floor = int(cur_floors[s_idx])
                buf.prev_hp = int(cur_hps[s_idx])
                buf.prev_max_hp = int(cur_max_hps[s_idx])
                if int(modes[s_idx]) == 1 and dt not in (0, 8):
                    tf0 = tf_host[s_idx, 0]
                    kr = bool(tf0[29] >= 0.5)
                    ke = bool(tf0[30] >= 0.5)
                    ks = bool(tf0[31] >= 0.5)
                    if not getattr(buf, "keys_initialized", False):
                        buf.key_r, buf.key_e, buf.key_s = kr, ke, ks
                        buf.keys_initialized = True
                    else:
                        gained = int(kr and not buf.key_r) + int(ke and not buf.key_e) + int(ks and not buf.key_s)
                        if (
                            gained > 0
                            and buf.rewards
                            and str(getattr(self._reward_cfg, "reward_mode", "legacy")) == "act4_decoupled"
                            and float(getattr(self._reward_cfg, "key_shaping_bonus", 0.0)) > 0.0
                        ):
                            buf.rewards[-1] += float(gained) * float(self._reward_cfg.key_shaping_bonus)
                        buf.key_r, buf.key_e, buf.key_s = kr, ke, ks
                buf.acts.append(buf.prev_act)
                buf.floors.append(float(buf.prev_floor))
                buf.hps.append(float(buf.prev_hp))
                buf.max_hps.append(float(buf.prev_max_hp))
                buf.battle_ids.append(int(cur_battle_ids[s_idx]) if cur_battle_ids is not None else int(buf.battle_seq))

            (
                _is_battle_steps,
                battle_overs,
                battle_wons,
                run_overs,
                run_wons,
                new_acts,
                new_floors,
                hps_after,
                max_hps_after,
                last_battle_wons,
                captured_snaps,
            ) = vec.step_batch(acts_np.tolist())

            for _, snap in captured_snaps:
                reservoir.add(snap)
            if self._fork_frac > 0.0:
                for rsnap in vec.drain_run_snapshots():
                    run_reservoir.add(rsnap, cur_step=weight_ver)

            for s_idx in range(self.k_envs):
                buf = slot_bufs[s_idx]
                mode_val = int(modes[s_idx])
                is_over = bool(run_overs[s_idx])
                is_win = bool(run_wons[s_idx])
                hp_after = int(hps_after[s_idx])
                max_hp_after = max(1, int(max_hps_after[s_idx]))
                new_act = int(new_acts[s_idx])
                new_floor = int(new_floors[s_idx])

                if mode_val == 0:
                    rew = 0.0
                    if is_over and is_win:
                        rew = 1.0 + self._reward_cfg.practice_hp_weight * (float(hp_after) / float(max_hp_after))
                    buf.rewards.append(float(rew))
                    if is_over or buf.n_steps >= max_ep_decisions:
                        reservoir.record_outcome(buf.practice_cat, buf.practice_idx, is_win)
                        prac_games_delta += 1
                        if is_win:
                            prac_wins_delta += 1
                        ep_len = buf.n_steps
                        ep_d: dict[str, Any] = {
                            "wires": buf.wire_buf[:ep_len].copy(),
                            "privs": buf.priv_buf[:ep_len].copy(),
                            "actions": list(buf.actions),
                            "log_probs": list(buf.log_probs),
                            "values": list(buf.values),
                            "rewards": list(buf.rewards),
                            "acts": list(buf.acts),
                            "floors": list(buf.floors),
                            "hps": list(buf.hps),
                            "max_hps": list(buf.max_hps),
                            "battle_ids": list(buf.battle_ids),
                            "mode": 0,
                            "is_win": bool(is_win),
                            "final_hp": float(hp_after),
                            "final_max_hp": float(max_hp_after),
                            "final_floor": float(buf.prev_floor),
                        }
                        if buf.tree_pis:
                            ep_d["tree_pis"] = buf.tree_pis
                            ep_d["has_tree_pi"] = buf.has_tree_pi
                        completed_episodes.append(ep_d)
                        buffered_decisions += ep_len
                        self._total_decisions += ep_len
                        self._session_decisions += ep_len
                        self._games_done += 1
                        self._next_seed += 1
                        self._reset_slot(vec, s_idx, buf, reservoir, run_reservoir, rng, weight_ver)
                    continue

                if bool(battle_overs[s_idx]):
                    buf.last_battle_won = bool(battle_wons[s_idx])
                    buf.battle_seq += 1
                else:
                    buf.last_battle_won = bool(last_battle_wons[s_idx])

                rew = compute_full_run_step_reward(
                    self._reward_cfg,
                    prev_act=buf.prev_act,
                    prev_floor=buf.prev_floor,
                    new_act=new_act,
                    new_floor=new_floor,
                    is_win=is_win,
                    battle_over=bool(battle_overs[s_idx]),
                    battle_won=bool(battle_wons[s_idx]),
                )
                buf.rewards.append(float(rew))

                if is_over or buf.n_steps >= max_ep_decisions:
                    ep_len = buf.n_steps
                    ep_d = {
                        "wires": buf.wire_buf[:ep_len].copy(),
                        "privs": buf.priv_buf[:ep_len].copy(),
                        "actions": list(buf.actions),
                        "log_probs": list(buf.log_probs),
                        "values": list(buf.values),
                        "rewards": list(buf.rewards),
                        "acts": list(buf.acts),
                        "floors": list(buf.floors),
                        "hps": list(buf.hps),
                        "max_hps": list(buf.max_hps),
                        "battle_ids": list(buf.battle_ids),
                        "mode": 1,
                        "is_win": bool(is_win),
                        "last_battle_won": bool(buf.last_battle_won),
                        "final_hp": float(hp_after),
                        "final_max_hp": float(max_hp_after),
                        "final_floor": float(new_floor),
                    }
                    if buf.tree_pis:
                        ep_d["tree_pis"] = buf.tree_pis
                        ep_d["has_tree_pi"] = buf.has_tree_pi
                        ep_d["vine_v_targets"] = buf.vine_v_targets
                        ep_d["has_vine_v"] = buf.has_vine_v
                    completed_episodes.append(ep_d)
                    if buf.is_fork:
                        if buf.fork_target_floor > 0:
                            fork_cleared = bool(is_win or (new_floor >= buf.fork_target_floor))
                        else:
                            fork_cleared = bool(is_win or (new_act > buf.fork_start_act))
                        run_reservoir.record_outcome(buf.fork_bucket, buf.fork_idx, fork_cleared)
                    else:
                        self._full_runs_done += 1
                        run_reservoir.record_clean_run_death(new_act, new_floor, is_win)
                        new_run_floors.append(int(new_floor))
                        new_run_act1.append(int(new_act >= 2 or new_floor > 16 or is_win))
                        new_run_act2.append(int(new_act >= 3 or new_floor > 33 or is_win))
                        new_run_act3.append(int(new_act >= 4 or new_floor > 50 or is_win))
                        new_run_act4.append(int(new_act >= 4))
                        new_run_heart_wins.append(int(is_win and new_act >= 4))
                        new_run_key_counts.append(int(buf.key_r) + int(buf.key_e) + int(buf.key_s))
                        new_run_key_r.append(int(buf.key_r))
                        new_run_key_e.append(int(buf.key_e))
                        new_run_key_s.append(int(buf.key_s))
                    if is_win:
                        run_wins_delta += 1
                    buffered_decisions += ep_len
                    self._total_decisions += ep_len
                    self._session_decisions += ep_len
                    self._games_done += 1
                    self._next_seed += 1
                    self._reset_slot(vec, s_idx, buf, reservoir, run_reservoir, rng, weight_ver)

            roll_ms_acc += (time.perf_counter() - t_tick0) * 1000.0
            wall_expired = self._max_wall_sec > 0.0 and (time.time() - self._t_start) >= self._max_wall_sec
            target_reached = (self._full_runs_done if self.count_full_only else self._games_done) >= self.target_games
            if wall_expired and not completed_episodes:
                break
            if (buffered_decisions >= self.target_decisions or target_reached or wall_expired) and completed_episodes:
                t_dist0 = time.perf_counter()
                stream_ctx = torch.cuda.stream(self._actor_stream) if self._actor_stream is not None else _NullContext()
                with stream_ctx:
                    if pending_tree_targets and len(pending_tree_batch) > 0:
                        from slay_next.search import run_is_tree_batch_rust

                        pis_mat, _ = run_is_tree_batch_rust(
                            pending_tree_batch,
                            self.actor_net,
                            self.device,
                            max_batch=1024,
                            stop_ev=self._stop_ev,
                        )
                        if not self._stop_ev.is_set():
                            for t_i, (t_pis, t_has, t_pos) in enumerate(pending_tree_targets):
                                t_pis[t_pos] = pis_mat[t_i]
                                t_has[t_pos] = 1.0
                        pending_tree_targets.clear()
                dist_ms = (time.perf_counter() - t_dist0) * 1000.0

                t_vine0 = time.perf_counter()
                vine_groups_done = 0
                with stream_ctx:
                    if pending_vine_targets and pending_vine_batch is not None and len(pending_vine_batch) > 0:
                        if len(pending_vine_targets) != len(pending_vine_batch):
                            raise RuntimeError(
                                f"Macro vine target count ({len(pending_vine_targets)}) != batch groups ({len(pending_vine_batch)})"
                            )
                        root_logits_v = [item[5] for item in pending_vine_targets]
                        dec_types_v = [item[6] for item in pending_vine_targets]
                        vine_v_arr = np.zeros((len(pending_vine_targets),), dtype=np.float32)
                        vine_v_val = np.zeros((len(pending_vine_targets),), dtype=np.float32)
                        vine_pis, vine_valid = run_macro_vine_batch(
                            pending_vine_batch,
                            self.actor_net,
                            self.device,
                            root_logits_v,
                            tau=self._macro_vine_tau,
                            sigma_floor=self._macro_vine_sigma_floor,
                            min_spread=self._macro_vine_min_spread,
                            prior_floor_eps=self._macro_vine_prior_eps,
                            use_bf16=self.use_bf16,
                            fight_center=self._fight_center,
                            stop_ev=self._stop_ev,
                            v_targets_out=vine_v_arr,
                            v_valid_out=vine_v_val,
                            mpo_kl_delta=self._macro_vine_mpo_kl,
                            dec_types_per_group=dec_types_v,
                            shop_prior_eps=self._macro_vine_shop_eps,
                        )
                        if not self._stop_ev.is_set():
                            for v_i, (v_pis, v_has, vv_tgt, vv_has, v_pos, _, _) in enumerate(pending_vine_targets):
                                if v_i < len(vine_v_val) and vine_v_val[v_i] > 0.5:
                                    vv_tgt[v_pos] = float(vine_v_arr[v_i])
                                    vv_has[v_pos] = 1.0
                                if v_i < len(vine_valid) and vine_valid[v_i]:
                                    v_pis[v_pos] = vine_pis[v_i]
                                    v_has[v_pos] = 1.0
                                    vine_groups_done += 1
                        pending_vine_targets.clear()
                vine_ms = (time.perf_counter() - t_vine0) * 1000.0
                if self._actor_stream is not None:
                    self._actor_stream.synchronize()

                ff_now = int(vec.total_auto_end_turns()) if hasattr(vec, "total_auto_end_turns") else 0
                ff_delta = ff_now - prev_ff_total
                pkt = RolloutPacket(
                    batch_id=self._batch_id,
                    weight_version=weight_ver,
                    episodes=completed_episodes,
                    buffered_decisions=buffered_decisions,
                    roll_ms=roll_ms_acc,
                    dist_ms=dist_ms,
                    vine_ms=vine_ms,
                    games_done=self._games_done,
                    full_runs_done=self._full_runs_done,
                    total_decisions=self._total_decisions,
                    session_decisions=self._session_decisions,
                    next_seed=self._next_seed,
                    run_wins=run_wins_delta,
                    practice_games=prac_games_delta,
                    practice_wins=prac_wins_delta,
                    new_run_floors=new_run_floors,
                    new_run_act1=new_run_act1,
                    new_run_act2=new_run_act2,
                    new_run_act3=new_run_act3,
                    new_run_act4=new_run_act4,
                    new_run_heart_wins=new_run_heart_wins,
                    new_run_key_counts=new_run_key_counts,
                    new_run_key_r=new_run_key_r,
                    new_run_key_e=new_run_key_e,
                    new_run_key_s=new_run_key_s,
                    dec_scored_counts=dec_scored_counts,
                    dec_auto_counts=dec_auto_counts,
                    auto_end_turns_delta=ff_delta,
                    vine_groups_done=vine_groups_done,
                    target_reached=target_reached,
                    wall_expired=wall_expired,
                )
                self._batch_id += 1
                return pkt, ff_now

        return None, prev_ff_total

    def _worker_main(self) -> None:
        try:
            if self._init_ready_ev is not None and self._actor_stream is not None:
                self._actor_stream.wait_event(self._init_ready_ev)
            rng = np.random.default_rng(self._seed + 7919)
            init_frac = min(
                1.0,
                float(self._full_runs_done if self.count_full_only else self._games_done) / float(self.target_games),
            )
            init_asc = self._scheduled_asc_fn(self._ascension, self._asc_schedule, init_frac)
            base_s = self._next_seed
            vec = self._sts.RustVecUnifiedEnv(
                k_envs=self.k_envs,
                base_seed=base_s,
                scaffold_keys=self._scaffold_keys,
                ascension_level=int(init_asc),
            )
            if self._asc_mix or self._scaffold_keys_mix:
                for s_idx in range(self.k_envs):
                    vec.reset_slot_full(
                        s_idx,
                        base_s + s_idx + 1,
                        self._pick_scaffold_keys(rng),
                        self._pick_ascension(init_frac, rng),
                    )
            if self._auto_end_turn and hasattr(vec, "set_auto_end_turn"):
                vec.set_auto_end_turn(True)
            self._next_seed += self.k_envs

            slot_bufs = [
                self._slot_buffer_cls(mode=1, prev_act=1, prev_floor=0, prev_hp=80, prev_max_hp=80)
                for _ in range(self.k_envs)
            ]
            reservoir = self.reservoir
            run_reservoir = self.run_reservoir
            pending_tree_batch = self._sts.RustIsTreeBatch()
            pending_vine_batch = (
                self._sts.RustMacroVineBatch(
                    floor_bonus=float(self._reward_cfg.floor_bonus),
                    act_clear_bonus=float(self._reward_cfg.act_clear_bonus),
                    win_reward=float(self._reward_cfg.win_reward),
                    reward_mode=str(self._reward_cfg.reward_mode),
                    act3_clear_bonus=float(self._reward_cfg.act3_clear_bonus),
                    act4_elite_bonus=float(self._reward_cfg.act4_elite_bonus),
                    heart_win_bonus=float(self._reward_cfg.heart_win_bonus),
                    key_shaping_bonus=float(self._reward_cfg.key_shaping_bonus),
                )
                if (self._macro_vine_frac > 0.0 and hasattr(self._sts, "RustMacroVineBatch"))
                else None
            )
            rollout_staging = PinnedWireStaging(self.k_envs, self.device, include_priv=True) if self.device.type == "cuda" else None

            cur_w_ver = int(self._weight_version)
            ff_total = 0

            # Batch 0 (warm start with theta_0)
            pkt0, ff_total = self._collect_one_batch(
                vec, slot_bufs, reservoir, run_reservoir, pending_tree_batch,
                pending_vine_batch, rollout_staging, rng, cur_w_ver, ff_total,
            )
            if pkt0 is None:
                self._out_q.put(("DONE", None))
                return
            self._out_q.put(("PKT", pkt0))
            if pkt0.target_reached or pkt0.wall_expired:
                self._out_q.put(("DONE", None))
                return

            # Steady-state token ring: produce Batch_{t+1} while Learner updates Batch_t,
            # then park idle so Learner can atomically copy theta_{t+1} -> actor_net.
            while not self._stop_ev.is_set():
                pkt_next, ff_total = self._collect_one_batch(
                    vec, slot_bufs, reservoir, run_reservoir, pending_tree_batch,
                    pending_vine_batch, rollout_staging, rng, cur_w_ver, ff_total,
                )
                # Park idle at barrier BEFORE handing off or reusing actor_net
                self._parked_ev.set()
                cmd, payload = self._release_q.get()
                if cmd == "STOP" or self._stop_ev.is_set():
                    break
                cur_w_ver, ready_ev = payload
                if ready_ev is not None and self._actor_stream is not None:
                    self._actor_stream.wait_event(ready_ev)
                if pkt_next is None:
                    self._out_q.put(("DONE", None))
                    break
                self._out_q.put(("PKT", pkt_next))
                if pkt_next.target_reached or pkt_next.wall_expired:
                    self._out_q.put(("DONE", None))
                    break
        except BaseException as exc:
            self._parked_ev.set()
            self._out_q.put(("ERR", exc))


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: Any) -> None:
        return None
