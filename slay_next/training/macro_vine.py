"""Phase 4: Same-Seed Common Random Numbers (CRN) Macro Group Counterfactual Rollouts (VinePPO / GRPO).

For sampled high-leverage macro decision states (CardReward, BossRelic, Campfire, Shop, Map),
clones ALL M legal choices under ONE shared freshly-derived RNG seed (`vine_seed`, updating BOTH
`eng.rng` and `eng.seed` so future battles never leak the main slot's RNG), rolls all M branches
forward in lockstep across Rust `WorkPool` until `horizon_floors` (never stopping mid-combat so
surviving branches consistently land on macro phases), bootstraps surviving horizon states with
`v_priv` (adding `fight_center.get(act)` in the rare `max_steps` mid-combat fallback), and
computes zero-mean group counterfactual advantages `A_i = (Q_i - mean(Q)) / (std(Q) + eps)`.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
import inspect
import threading
from typing import Any, Sequence

import numpy as np
import torch

from slay_next.models.unified_net import N_CANDS, PRIV_DIM, UnifiedNet
from slay_next.models.v2.jagged import V2_COUNTS_KEY, compute_v2_counts_np
from slay_next.training.ppo_gae import FightEndCenter, ascension_to_tier
from slay_next.training.unified_ppo import (
    _WIRE_DTYPE,
    UNIFIED_WIRE_BYTES,
    PinnedWireStaging,
    decode_wire_contiguous,
)


_VINE_STAGING_TLS = threading.local()

# Stratified decision multipliers & priority order so high-leverage Shop/BossRelic/DeckRemove
# aren't drowned out by frequent Map decisions inside the per-step group cap.
MACRO_VINE_DECISION_MULTS: dict[int, float] = {
    1: 0.20,   # MAP
    5: 1.00,   # CARD_REWARD
    2: 1.20,   # CAMPFIRE
    3: 2.50,   # SHOP
    7: 3.00,   # BOSS_RELIC
    11: 3.00,  # DECK_REMOVE
}
_VINE_PRIORITY_ORDER: dict[int, int] = {11: 0, 7: 1, 3: 2, 2: 3, 5: 4, 1: 5}


def select_macro_vine_slots(
    mode_arr: np.ndarray,
    dec_arr: np.ndarray,
    cand_counts: np.ndarray,
    rng: np.random.Generator,
    base_frac: float,
    rem_cap: int,
    slot_mults: np.ndarray | None = None,
) -> list[int]:
    """Select up to `rem_cap` macro slots with per-decision stratification, 3+ choice map guard, and priority."""
    if int(rem_cap) <= 0 or float(base_frac) <= 0.0:
        return []
    probs = np.zeros((len(dec_arr),), dtype=np.float64)
    for dt_k, mult in MACRO_VINE_DECISION_MULTS.items():
        probs[dec_arr == int(dt_k)] = min(1.0, float(base_frac) * float(mult))
    if slot_mults is not None:
        probs = np.minimum(1.0, probs * np.asarray(slot_mults, dtype=np.float64))
    v_mask = (
        (mode_arr == 1)
        & (cand_counts > 1)
        & ((dec_arr != 1) | (cand_counts >= 3))
        & (probs > 0.0)
        & (rng.random(len(dec_arr)) < probs)
    )
    chosen = np.flatnonzero(v_mask).tolist()
    if len(chosen) > int(rem_cap):
        chosen.sort(key=lambda idx: (_VINE_PRIORITY_ORDER.get(int(dec_arr[idx]), 99), int(idx)))
        chosen = chosen[: int(rem_cap)]
    return chosen


def compute_vine_slot_mults(slot_bufs: Sequence[Any], cur_floors: Sequence[int] | np.ndarray) -> np.ndarray:
    """Boost MacroVine sampling 2.5x on forked slots within `[target_floor - 3, target_floor - 1]`."""
    n = len(slot_bufs)
    mults = np.ones((n,), dtype=np.float64)
    for i in range(n):
        buf = slot_bufs[i]
        tgt_fl = int(getattr(buf, "fork_target_floor", 0) or 0)
        if bool(getattr(buf, "is_fork", False)) and tgt_fl > 0:
            fl = int(cur_floors[i])
            if (tgt_fl - 3) <= fl <= (tgt_fl - 1):
                mults[i] = 2.5
    return mults


_SPAWN_KW_SUPPORT_CACHE: dict[type, tuple[bool, bool]] = {}


def spawn_macro_vine_groups(
    vine_batch: Any,
    vec: Any,
    vine_slots: list[int],
    v_seeds: list[int],
    horizon_floors: int,
    elite_horizon: bool,
    to_boss: bool,
    *,
    crn_k: int = 1,
    max_total_branches: int = 384,
) -> Any:
    """Call `vine_batch.spawn_from_vec(...)` passing `crn_k` & `max_total_branches` when supported."""
    cls = type(vine_batch)
    sup = _SPAWN_KW_SUPPORT_CACHE.get(cls)
    if sup is None:
        try:
            params = inspect.signature(vine_batch.spawn_from_vec).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            sup = (has_var_kw or ("crn_k" in params), has_var_kw or ("max_total_branches" in params))
        except (TypeError, ValueError):
            sup = (False, False)
        _SPAWN_KW_SUPPORT_CACHE[cls] = sup
    has_crn_k, has_max_br = sup
    kw: dict[str, Any] = {}
    if has_crn_k:
        kw["crn_k"] = int(crn_k)
    elif int(crn_k) > 1:
        raise RuntimeError(f"{cls.__name__}.spawn_from_vec does not support crn_k={crn_k}; rebuild Rust engine")
    if has_max_br:
        kw["max_total_branches"] = int(max_total_branches)
    return vine_batch.spawn_from_vec(
        vec,
        vine_slots,
        v_seeds,
        int(horizon_floors),
        bool(elite_horizon),
        bool(to_boss),
        **kw,
    )


def _solve_mpo_policy(
    sub_l: np.ndarray,
    advs: np.ndarray,
    *,
    eps_mix: float,
    delta_kl: float,
) -> tuple[np.ndarray, float]:
    """Solve KL-constrained MPO teacher distribution over adaptive temperature-softened prior."""
    t_prior = max(1.0, float(np.std(sub_l)) / 1.5)
    scaled = (sub_l - float(np.max(sub_l))) / t_prior
    p_temp = np.exp(scaled)
    p_temp = p_temp / float(np.sum(p_temp) + 1e-12)
    eps_m = max(0.0, min(0.5, float(eps_mix)))
    if eps_m > 0.0:
        p_soft = (1.0 - eps_m) * p_temp + (eps_m / float(len(sub_l)))
    else:
        p_soft = p_temp
    p_soft = np.clip(p_soft, 1e-12, 1.0)
    p_soft = p_soft / float(np.sum(p_soft))
    log_soft = np.log(p_soft)

    def _eval_beta(beta: float) -> tuple[np.ndarray, float]:
        tilted = log_soft + beta * advs
        tilted = tilted - float(np.max(tilted))
        p = np.exp(tilted)
        p = p / float(np.sum(p) + 1e-12)
        kl = float(np.sum(np.where(p > 1e-15, p * (np.log(np.maximum(p, 1e-15)) - log_soft), 0.0)))
        return p, max(0.0, kl)

    beta_hi = 20.0
    p_hi, kl_hi = _eval_beta(beta_hi)
    if kl_hi <= delta_kl:
        return p_hi, kl_hi
    lo = 0.0
    hi = beta_hi
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        _, kl_mid = _eval_beta(mid)
        if kl_mid <= delta_kl:
            lo = mid
        else:
            hi = mid
    return _eval_beta(lo)


def _get_vine_staging(n: int, device: torch.device, include_priv: bool) -> PinnedWireStaging:
    cache: dict[str, PinnedWireStaging] | None = getattr(_VINE_STAGING_TLS, "cache", None)
    if cache is None:
        cache = {}
        _VINE_STAGING_TLS.cache = cache
    key = f"{device.type}:{device.index if device.index is not None else -1}:priv={int(include_priv)}"
    st = cache.get(key)
    if st is None:
        st = PinnedWireStaging(max(256, int(n)), device, include_priv=include_priv)
        cache[key] = st
    else:
        st.ensure_cap(int(n))
    return st


def _attach_v2_counts_from_host(
    batch_t: dict[str, torch.Tensor],
    host_np: Mapping[str, np.ndarray],
    end_idx: int,
    start_idx: int = 0,
) -> None:
    """Attach CPU int32 `[cnt, 10]` `_v2_counts` metadata from host arrays for sync-free v2 inference."""
    sliced = {
        k: host_np[k][start_idx:end_idx]
        for k in ("tok_ints", "cand_mask", "pw_ints", "mv_ints", "pool_ids")
        if k in host_np and host_np[k] is not None
    }
    batch_t[V2_COUNTS_KEY] = torch.from_numpy(compute_v2_counts_np(sliced))


def _pick_counterfactual_pairs(
    post_by_gid_cid: Mapping[int, Mapping[int, list[tuple[int, float]]]],
    *,
    max_pairs: int,
    pair_margin: float,
    skip_gids: set[int] | None = None,
    collect_t0_cv: bool = False,
) -> tuple[list[tuple[int, int, float]], list[tuple[int, float, int]]]:
    """Select balanced round-robin CRN candidate pairs above `pair_margin` across macro groups."""
    eff_margin = max(0.0, float(pair_margin))
    per_group_pairs: list[list[tuple[int, int, float]]] = []
    t0_cv_items: list[tuple[int, float, int]] = []
    for gid in sorted(post_by_gid_cid.keys()):
        if skip_gids and gid in skip_gids:
            continue
        cid_map = post_by_gid_cid[gid]
        agg_cands: list[tuple[int, float]] = []
        for cid_k in sorted(cid_map.keys()):
            entries = cid_map[cid_k]
            if not entries:
                continue
            rep_bid = min(b for b, _ in entries)
            mean_qp = float(np.mean([qp for _, qp in entries]))
            if np.isfinite(mean_qp):
                agg_cands.append((rep_bid, mean_qp))
        if len(agg_cands) < 2:
            continue
        if collect_t0_cv:
            q_bar_g = float(np.mean([qp for _, qp in agg_cands]))
            for rep_bid, mean_qp in agg_cands:
                t0_cv_items.append((rep_bid, float(mean_qp - q_bar_g), gid))

        c_list = sorted(agg_cands, key=lambda x: x[1], reverse=True)
        k_c = len(c_list)
        cand_ij: list[tuple[int, int]] = [(0, k_c - 1), (0, 1)]
        if k_c >= 3:
            cand_ij.extend([(1, k_c - 1), (0, 2)])
        if k_c >= 4:
            cand_ij.extend([(2, k_c - 1), (1, 2)])
        seen_ij: set[tuple[int, int]] = set()
        gp_list: list[tuple[int, int, float]] = []
        for ii, jj in cand_ij:
            if ii >= jj or (ii, jj) in seen_ij:
                continue
            seen_ij.add((ii, jj))
            ba, qa = c_list[ii]
            bb, qb = c_list[jj]
            dq = float(qa - qb)
            if abs(dq) >= eff_margin and np.isfinite(dq):
                gp_list.append((ba, bb, dq))
        if gp_list:
            per_group_pairs.append(gp_list)

    picked_pairs: list[tuple[int, int, float]] = []
    cap_p = max(1, int(max_pairs))
    rd = 0
    while len(picked_pairs) < cap_p:
        progressed = False
        for gp_list in per_group_pairs:
            if rd < len(gp_list):
                picked_pairs.append(gp_list[rd])
                progressed = True
                if len(picked_pairs) >= cap_p:
                    break
        if not progressed:
            break
        rd += 1
    return picked_pairs, t0_cv_items


def run_macro_vine_batch(
    vine_batch: Any,
    net: UnifiedNet,
    device: torch.device | str,
    root_logits_per_group: list[np.ndarray],
    *,
    tau: float = 0.5,
    sigma_floor: float = 0.025,
    min_spread: float = 0.01,
    prior_floor_eps: float = 0.08,
    max_batch: int = 512,
    use_bf16: bool = True,
    fight_center: FightEndCenter | None = None,
    stop_ev: threading.Event | None = None,
    stats_out: dict[str, float] | None = None,
    v_targets_out: np.ndarray | None = None,
    v_valid_out: np.ndarray | None = None,
    pair_out: dict[str, Any] | None = None,
    max_pairs: int = 96,
    mpo_kl_delta: float = 0.0,
    dec_types_per_group: Sequence[int] | None = None,
    shop_prior_eps: float = 0.20,
    pair_margin: float = 0.002,
    export_t0_cv: bool = False,
    true_pair_out: dict[str, Any] | None = None,
    pub_boot_net: Any | None = None,
    true_pair_margin: float = 0.012,
) -> tuple[np.ndarray, list[bool]]:
    """Roll out all CRN macro branches in `vine_batch` and return `(pi_mat [G, 76], valid [G])`."""
    n_groups = int(len(vine_batch))
    if n_groups == 0:
        return np.zeros((0, N_CANDS), dtype=np.float32), []
    if len(root_logits_per_group) != n_groups:
        raise ValueError(
            f"root_logits_per_group length ({len(root_logits_per_group)}) must match vine_batch groups ({n_groups})"
        )

    dev = torch.device(device)
    amp_enabled = bool(use_bf16 and dev.type == "cuda")
    was_training = net.training
    if was_training:
        net.eval()
    pnet = pub_boot_net if pub_boot_net is not None else net
    pnet_was_training = pnet.training if (pnet is not net) else False
    if pnet is not net and pnet_was_training:
        pnet.eval()

    try:
        # 1) Lockstep rollout of all active branches across Rust WorkPool + batched GPU forward
        want_pairs = pair_out is not None and hasattr(vine_batch, "peek_branch_meta")
        want_true_pairs = true_pair_out is not None and hasattr(vine_batch, "peek_branch_meta")
        if want_true_pairs and not (
            hasattr(vine_batch, "peek_branch_true_rewards")
            and hasattr(vine_batch, "finish_summary_with_true_rewards")
        ):
            raise RuntimeError(
                "Stale sts_rust_engine binary missing MacroVine true-reward methods; "
                "rebuild via `python scripts/build_engine.py`"
            )
        capture_pairs = want_pairs or want_true_pairs
        t0_frames: dict[int, tuple[np.ndarray, np.ndarray, int, float]] = {}
        t0_true_rews: dict[int, float] = {}
        has_soa = bool(
            dev.type == "cuda"
            and hasattr(vine_batch, "encode_active_into_ptrs")
            and hasattr(vine_batch, "active_count")
        )
        policy_runner = (
            getattr(net, "_policy_graph_runner", None)
            if (dev.type == "cuda" and not net.training)
            else None
        )
        infer_runner = (
            getattr(net, "_infer_graph_runner", None)
            if (dev.type == "cuda" and not net.training)
            else None
        )
        is_v2 = getattr(net, "arch_version", "v1") == "v2"
        max_b = max(1, int(max_batch))
        step_t = 0
        while True:
            if stop_ev is not None and stop_ev.is_set():
                vine_batch.clear()
                return np.zeros((n_groups, N_CANDS), dtype=np.float32), [False] * n_groups
            if has_soa:
                m = int(vine_batch.active_count())
                if m == 0:
                    break
                need_pairs_t0 = bool(step_t == 0 and capture_pairs)
                st = _get_vine_staging(m, dev, include_priv=False)
                priv_ptr = (
                    (int(st._raw_priv_t.data_ptr()), int(st._raw_priv_t.numel() * 4))
                    if need_pairs_t0
                    else None
                )
                wire_ptr = (
                    (int(st._raw_wire_t.data_ptr()), int(st._raw_wire_t.numel()))
                    if need_pairs_t0
                    else None
                )
                branch_ids = vine_batch.encode_active_into_ptrs(
                    st.wire_field_ptrs(),
                    priv_ptr=priv_ptr,
                    raw_wire_ptr=wire_ptr,
                )
                if need_pairs_t0:
                    p_gids, p_crews, _p_terms = vine_batch.peek_branch_meta()
                    p_t_rews = vine_batch.peek_branch_true_rewards() if want_true_pairs else None
                    md_arr = st._host_np["mode"]
                    dt_arr = st._host_np["decision_type"]
                    w_raw_np = st._raw_wire_np
                    p_t0 = st._raw_priv_np
                    for pos_t0, bid_v in enumerate(branch_ids):
                        if int(md_arr[pos_t0]) == 1 and int(dt_arr[pos_t0]) not in (0, 8):
                            bid_i = int(bid_v)
                            t0_frames[bid_i] = (
                                w_raw_np[pos_t0].copy(),
                                p_t0[pos_t0].copy(),
                                int(p_gids[bid_i]),
                                float(p_crews[bid_i]),
                            )
                            if p_t_rews is not None:
                                t0_true_rews[bid_i] = float(p_t_rews[bid_i])
                t_full, _ = st.stage_host_to_device(m)
            else:
                raw_wires, _priv_flat, branch_ids = vine_batch.encode_active()
                m = len(branch_ids)
                if m == 0:
                    break
                if step_t == 0 and capture_pairs:
                    p_gids, p_crews, _p_terms = vine_batch.peek_branch_meta()
                    p_t_rews = vine_batch.peek_branch_true_rewards() if want_true_pairs else None
                    w_t0 = np.frombuffer(raw_wires, dtype=_WIRE_DTYPE, count=m)
                    p_t0 = np.asarray(_priv_flat, dtype=np.float32).reshape(m, PRIV_DIM)
                    mv_t0 = memoryview(raw_wires)
                    for pos_t0, bid_v in enumerate(branch_ids):
                        md_t0 = w_t0["mode_decision"][pos_t0]
                        if int(md_t0[0]) == 1 and int(md_t0[1]) not in (0, 8):
                            bid_i = int(bid_v)
                            t0_frames[bid_i] = (
                                np.frombuffer(
                                    mv_t0[pos_t0 * UNIFIED_WIRE_BYTES : (pos_t0 + 1) * UNIFIED_WIRE_BYTES],
                                    dtype=np.uint8,
                                ).copy(),
                                p_t0[pos_t0].copy(),
                                int(p_gids[bid_i]),
                                float(p_crews[bid_i]),
                            )
                            if p_t_rews is not None:
                                t0_true_rews[bid_i] = float(p_t_rews[bid_i])

            acts_out: list[int] = []
            for s_i in range(0, m, max_b):
                e_i = min(m, s_i + max_b)
                cnt = e_i - s_i
                use_policy_graph = bool(
                    policy_runner is not None
                    and cnt <= int(policy_runner.buckets[-1])
                    and not getattr(policy_runner, "_disabled", False)
                )
                if has_soa:
                    t_in = dict(t_full) if (s_i == 0 and e_i == m) else {k: v[s_i:e_i] for k, v in t_full.items()}
                    if (not use_policy_graph) and is_v2:
                        _attach_v2_counts_from_host(t_in, st._host_np, e_i, start_idx=s_i)
                else:
                    mv = memoryview(raw_wires)[s_i * UNIFIED_WIRE_BYTES : e_i * UNIFIED_WIRE_BYTES]
                    if dev.type == "cuda":
                        st = _get_vine_staging(cnt, dev, include_priv=False)
                        t_in, _ = st.stage_to_device(mv, cnt, priv_mat=None)
                        if (not use_policy_graph) and is_v2:
                            _attach_v2_counts_from_host(t_in, st._host_np, cnt)
                    else:
                        arr = decode_wire_contiguous(mv, cnt, privs=None, copy=True, int32_indices=False)
                        t_in = {k: torch.from_numpy(v).to(dev) for k, v in arr.items() if k != "priv_feats"}
                        if (not use_policy_graph) and is_v2:
                            _attach_v2_counts_from_host(t_in, arr, cnt)

                if use_policy_graph:
                    acts_chunk = policy_runner.run_argmax_list(t_in, use_bf16=use_bf16)
                else:
                    with torch.inference_mode(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        logits = net(
                            t_in,
                            hl_detach=True,
                            use_priv=False,
                            compute_aux=False,
                            compute_values=False,
                        )["logits"]
                        # Deterministic greedy rollout inside CRN branches minimizes rollout variance
                        acts_chunk = logits.argmax(dim=-1).cpu().tolist()
                acts_out.extend(int(a) for a in acts_chunk)
            step_t += 1
            rem = int(vine_batch.step_active(branch_ids, acts_out))
            if rem == 0:
                break

        # 2) Bootstrap surviving non-terminal branches at horizon boundary with privileged critic `v_priv`
        # Scale alignment: macro head predicts uncentered full-run return; combat head predicts
        # fight-centered return (`v_post - fight_center(act)`), so re-add `fight_center(act)` on
        # any rare `max_steps` mid-combat fallback.
        boot_vals: dict[int, float] = {}
        pub_boot_vals: dict[int, float] = {}
        bad_true_bids: set[int] = set()
        use_factored_c = bool(getattr(net, "use_factored_combat_critic", False))
        v_clip_lo = 0.0 if use_factored_c else -1.49
        v_clip_hi = 4.0 if use_factored_c else 3.49
        b_wires, b_priv_flat, b_ids, b_decs, b_acts = vine_batch.encode_bootstrap()
        mb = len(b_ids)
        if mb > 0:
            b_priv = np.asarray(b_priv_flat, dtype=np.float32).reshape(mb, PRIV_DIM)
            has_tier = bool(getattr(fight_center, "tier_ema", None)) if fight_center is not None else False
            vals_all: list[float] = []
            pub_vals_all: list[float] = []
            p_wins_all: list[float | None] = []
            dvs_all: list[float | None] = []
            asc_vals: list[float] = []
            pnet_infer_runner = (
                getattr(pnet, "_infer_graph_runner", None)
                if (want_true_pairs and pnet is not net and dev.type == "cuda" and not pnet.training)
                else None
            )
            pnet_is_v2 = getattr(pnet, "arch_version", "v1") == "v2"
            for s_i in range(0, mb, max_b):
                e_i = min(mb, s_i + max_b)
                cnt = e_i - s_i
                mv = memoryview(b_wires)[s_i * UNIFIED_WIRE_BYTES : e_i * UNIFIED_WIRE_BYTES]
                use_graph = bool(
                    infer_runner is not None
                    and not getattr(infer_runner, "_disabled", False)
                    and cnt <= int(infer_runner.buckets[-1])
                )
                if dev.type == "cuda":
                    st = _get_vine_staging(cnt, dev, include_priv=True)
                    t_in, _ = st.stage_to_device(mv, cnt, priv_mat=b_priv[s_i:e_i])
                    if has_tier:
                        asc_vals.extend(float(x) for x in st._host_np["tok_feats"][:cnt, 1, 16])
                    if (not use_graph) and is_v2:
                        _attach_v2_counts_from_host(t_in, st._host_np, cnt)
                else:
                    arr = decode_wire_contiguous(mv, cnt, privs=b_priv[s_i:e_i], copy=True, int32_indices=False)
                    if has_tier:
                        asc_vals.extend(float(x) for x in arr["tok_feats"][:, 1, 16])
                    t_in = {k: torch.from_numpy(v).to(dev) for k, v in arr.items()}
                    if (not use_graph) and is_v2:
                        _attach_v2_counts_from_host(t_in, arr, cnt)
                if use_graph:
                    with torch.inference_mode():
                        out_b = infer_runner(t_in, use_priv=True, use_bf16=amp_enabled)
                else:
                    with torch.inference_mode(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        out_b = net(
                            t_in,
                            hl_detach=True,
                            use_priv=True,
                            compute_aux=False,
                            compute_logits=False,
                        )
                vals_all.extend(float(v) for v in out_b["value"].float().cpu().tolist())
                if want_true_pairs:
                    if pnet is net:
                        vp_src = out_b.get("v_pub", out_b["value"])
                        pub_vals_all.extend(float(v) for v in vp_src.float().cpu().tolist())
                    else:
                        use_p_graph = bool(
                            pnet_infer_runner is not None
                            and not getattr(pnet_infer_runner, "_disabled", False)
                            and cnt <= int(pnet_infer_runner.buckets[-1])
                        )
                        if (not use_p_graph) and pnet_is_v2 and (V2_COUNTS_KEY not in t_in):
                            if dev.type == "cuda":
                                _attach_v2_counts_from_host(t_in, st._host_np, cnt)
                            else:
                                _attach_v2_counts_from_host(t_in, arr, cnt)
                        if use_p_graph:
                            with torch.inference_mode():
                                out_p = pnet_infer_runner(t_in, use_priv=False, use_bf16=amp_enabled)
                        else:
                            with torch.inference_mode(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                                out_p = pnet(
                                    t_in,
                                    hl_detach=True,
                                    use_priv=False,
                                    compute_aux=False,
                                    compute_logits=False,
                                )
                        pub_vals_all.extend(float(v) for v in out_p["value"].float().cpu().tolist())
                pw_t = out_b.get("priv_win_logit")
                pdv_t = out_b.get("priv_dv")
                if pw_t is not None and pdv_t is not None:
                    p_wins_all.extend(float(x) for x in torch.sigmoid(pw_t.float()).cpu().tolist())
                    dvs_all.extend(float(x) for x in pdv_t.float().cpu().tolist())
                else:
                    p_wins_all.extend([None] * cnt)
                    dvs_all.extend([None] * cnt)
            b_tiers: list[int | None]
            if has_tier and len(asc_vals) == mb:
                b_tiers = [
                    ascension_to_tier(max(0, min(20, int(round(a_v * 20.0)))))
                    if np.isfinite(a_v)
                    else 0
                    for a_v in asc_vals
                ]
            else:
                b_tiers = [None] * mb
            for idx_b, (bid, dec_t, act_i, v, tier_i, p_w, dv_w) in enumerate(
                zip(b_ids, b_decs, b_acts, vals_all, b_tiers, p_wins_all, dvs_all)
            ):
                v_adj = float(v)
                if int(dec_t) in (0, 8):
                    if want_true_pairs:
                        bad_true_bids.add(int(bid))
                    if fight_center is not None:
                        fc_val = float(
                            fight_center.get(int(act_i), tier_i)
                            if tier_i is not None
                            else fight_center.get(int(act_i))
                        )
                        if (use_factored_c or (p_w is not None and dv_w is not None)) and p_w is not None and dv_w is not None:
                            v_adj = float(float(p_w) * (fc_val + float(dv_w)))
                        else:
                            v_adj += fc_val
                boot_vals[int(bid)] = v_adj
                if want_true_pairs and int(dec_t) not in (0, 8):
                    pv = float(pub_vals_all[idx_b])
                    pub_boot_vals[int(bid)] = float(np.clip(pv, v_clip_lo, v_clip_hi)) if np.isfinite(pv) else 0.0

        # 3) Aggregate Q_i per (gid, cid) across CRN K replicates BEFORE ranking/pairs
        if want_true_pairs:
            group_ids, cand_indices, cum_rewards, cum_true_rewards, reached_terms, _wons = (
                vine_batch.finish_summary_with_true_rewards()
            )
        else:
            group_ids, cand_indices, cum_rewards, reached_terms, _wons = vine_batch.finish_summary()
            cum_true_rewards = None
        bad_true_gids: set[int] = set()
        if bad_true_bids:
            for b_idx, gid in enumerate(group_ids):
                if b_idx in bad_true_bids:
                    bad_true_gids.add(int(gid))
        q_by_gid_cid: dict[int, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
        q_post_by_gid_cid: dict[int, dict[int, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
        q_true_post_by_gid_cid: dict[int, dict[int, list[tuple[int, float]]]] = defaultdict(lambda: defaultdict(list))
        for b_idx, (gid, cid, rew, is_term) in enumerate(zip(group_ids, cand_indices, cum_rewards, reached_terms)):
            gid_i = int(gid)
            cid_i = int(cid)
            q_val = float(rew) + (0.0 if bool(is_term) else boot_vals.get(b_idx, 0.0))
            q_by_gid_cid[gid_i][cid_i].append(q_val)
            if b_idx in t0_frames and np.isfinite(q_val):
                q_post_by_gid_cid[gid_i][cid_i].append((b_idx, float(q_val - t0_frames[b_idx][3])))
            if (
                want_true_pairs
                and cum_true_rewards is not None
                and gid_i not in bad_true_gids
                and b_idx in t0_true_rews
            ):
                t_rew = float(cum_true_rewards[b_idx])
                q_true = t_rew + (0.0 if bool(is_term) else pub_boot_vals.get(b_idx, 0.0))
                if np.isfinite(q_true):
                    q_true_post_by_gid_cid[gid_i][cid_i].append((b_idx, float(q_true - t0_true_rews[b_idx])))

        pi_mat = np.zeros((n_groups, N_CANDS), dtype=np.float32)
        valid_flags = [False] * n_groups
        inv_tau = 1.0 / max(1e-3, float(tau))
        s_floor = max(1e-5, float(sigma_floor))
        spread_min = max(0.0, float(min_spread))
        use_mpo = float(mpo_kl_delta) > 0.0
        stds_seen: list[float] = []
        dup_stds: list[float] = []
        mpo_kls: list[float] = []
        gated_low_spread = 0
        for gid in range(n_groups):
            by_cid = q_by_gid_cid.get(gid)
            if not by_cid or len(by_cid) < 2:
                continue
            cands = sorted(by_cid.keys())
            qs = np.asarray([float(np.mean(by_cid[c])) for c in cands], dtype=np.float64)
            if not np.all(np.isfinite(qs)):
                continue
            for c in cands:
                vals_c = by_cid[c]
                if len(vals_c) > 1:
                    dup_stds.append(float(np.std(vals_c)))

            root_l = np.asarray(root_logits_per_group[gid], dtype=np.float64).reshape(N_CANDS)
            sub_l_raw = root_l[cands]
            if not np.all(np.isfinite(sub_l_raw)):
                continue
            sub_l = sub_l_raw - float(np.max(sub_l_raw))
            log_prior = sub_l - float(np.log(np.sum(np.exp(sub_l)) + 1e-12))
            p_prior = np.exp(log_prior)
            p_prior = p_prior / float(np.sum(p_prior) + 1e-12)
            # Wave 3A: Low-variance on-policy CRN expected value E_{pi}[Q_i] calibrates V_macro even on low-spread states
            # MUST always use unmixed raw p_prior.
            if v_targets_out is not None and gid < len(v_targets_out):
                v_est = float(np.clip(float(np.dot(p_prior, qs)), v_clip_lo, v_clip_hi))
                if np.isfinite(v_est):
                    v_targets_out[gid] = v_est
                    if v_valid_out is not None and gid < len(v_valid_out):
                        v_valid_out[gid] = 1.0
            spread = float(qs.max() - qs.min())
            std = float(qs.std())
            stds_seen.append(std)
            if std < 1e-6 or spread < spread_min:
                gated_low_spread += 1
                continue
            denom = max(std, s_floor) + 1e-6
            advs = (qs - float(qs.mean())) / denom
            if use_mpo:
                dt_g = (
                    int(dec_types_per_group[gid])
                    if (dec_types_per_group is not None and gid < len(dec_types_per_group))
                    else -1
                )
                eps_mpo = (
                    max(float(prior_floor_eps), float(shop_prior_eps))
                    if dt_g in (3, 11)
                    else float(prior_floor_eps)
                )
                probs, kl_g = _solve_mpo_policy(
                    sub_l_raw,
                    advs,
                    eps_mix=eps_mpo,
                    delta_kl=float(mpo_kl_delta),
                )
                mpo_kls.append(kl_g)
            else:
                # Anchor on mixture prior so collapsed low-prior options (e.g. Shop Purge/Relics) can escape -inf traps
                eps_mix = max(0.0, min(0.5, float(prior_floor_eps)))
                if eps_mix > 0.0:
                    p_anchor = (1.0 - eps_mix) * p_prior + (eps_mix / float(len(cands)))
                    log_anchor = np.log(np.clip(p_anchor, 1e-12, 1.0))
                else:
                    log_anchor = log_prior
                tilted = log_anchor + np.clip(advs * inv_tau, -4.0, 4.0)
                tilted = tilted - float(np.max(tilted))
                probs = np.exp(tilted)
                probs = probs / float(np.sum(probs) + 1e-12)
            for c_i, p_i in zip(cands, probs):
                if 0 <= c_i < N_CANDS:
                    pi_mat[gid, c_i] = float(p_i)
            valid_flags[gid] = True

        picked_pairs_count = 0
        if pair_out is not None and q_post_by_gid_cid:
            picked_pairs, t0_cv_items = _pick_counterfactual_pairs(
                q_post_by_gid_cid,
                max_pairs=int(max_pairs),
                pair_margin=float(pair_margin),
                collect_t0_cv=bool(export_t0_cv),
            )
            picked_pairs_count = len(picked_pairs)
            if picked_pairs:
                wa_l = [t0_frames[ba][0] for ba, _, _ in picked_pairs]
                wb_l = [t0_frames[bb][0] for _, bb, _ in picked_pairs]
                pa_l = [t0_frames[ba][1] for ba, _, _ in picked_pairs]
                pb_l = [t0_frames[bb][1] for _, bb, _ in picked_pairs]
                pair_out["wires_a"] = np.stack(wa_l, axis=0)
                pair_out["wires_b"] = np.stack(wb_l, axis=0)
                pair_out["privs_a"] = np.stack(pa_l, axis=0).astype(np.float32, copy=False)
                pair_out["privs_b"] = np.stack(pb_l, axis=0).astype(np.float32, copy=False)
                pair_out["dq"] = np.asarray([dq for _, _, dq in picked_pairs], dtype=np.float32)

            if export_t0_cv and t0_cv_items:
                t0_w_all = np.stack([t0_frames[b][0] for b, _, _ in t0_cv_items], axis=0)
                t0_p_all = np.stack([t0_frames[b][1] for b, _, _ in t0_cv_items], axis=0).astype(np.float32, copy=False)
                n_t0 = int(len(t0_cv_items))
                vp_t0_all: list[float] = []
                vr_t0_all: list[float] = []
                for s_i in range(0, n_t0, max_b):
                    e_i = min(n_t0, s_i + max_b)
                    cnt = e_i - s_i
                    if dev.type == "cuda":
                        st = _get_vine_staging(cnt, dev, include_priv=True)
                        t_in, _ = st.stage_chunks_to_device([t0_w_all[s_i:e_i]], cnt, priv_mat=t0_p_all[s_i:e_i])
                    else:
                        arr = decode_wire_contiguous(
                            t0_w_all[s_i:e_i], cnt, privs=t0_p_all[s_i:e_i], copy=True, int32_indices=False
                        )
                        t_in = {k: torch.from_numpy(v).to(dev) for k, v in arr.items()}
                    with torch.inference_mode(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        out_t0 = net(
                            t_in,
                            hl_detach=True,
                            use_priv=True,
                            compute_aux=False,
                            compute_logits=False,
                        )
                    vp_t0_all.extend(float(x) for x in out_t0["v_pub"].float().cpu().tolist())
                    vr_t0_all.extend(float(x) for x in out_t0["v_priv"].float().cpu().tolist())
                pub_by_g: dict[int, list[float]] = defaultdict(list)
                priv_by_g: dict[int, list[float]] = defaultdict(list)
                for idx_t0, (_, _, gid_t0) in enumerate(t0_cv_items):
                    pub_by_g[gid_t0].append(vp_t0_all[idx_t0])
                    priv_by_g[gid_t0].append(vr_t0_all[idx_t0])
                anchor_pub = {g: float(np.mean(vs)) for g, vs in pub_by_g.items()}
                anchor_priv = {g: float(np.mean(vs)) for g, vs in priv_by_g.items()}
                t0_cv_pub = np.asarray(
                    [np.clip(anchor_pub[gid_t0] + dq_c, v_clip_lo, v_clip_hi) for _, dq_c, gid_t0 in t0_cv_items],
                    dtype=np.float32,
                )
                t0_cv_priv = np.asarray(
                    [np.clip(anchor_priv[gid_t0] + dq_c, v_clip_lo, v_clip_hi) for _, dq_c, gid_t0 in t0_cv_items],
                    dtype=np.float32,
                )
                pair_out["t0_all_wires"] = t0_w_all
                pair_out["t0_all_privs"] = t0_p_all
                pair_out["t0_cv_targets"] = t0_cv_pub
                pair_out["t0_cv_priv_targets"] = t0_cv_priv

        picked_true_pairs_count = 0
        true_dq_p50 = 0.0
        if want_true_pairs and true_pair_out is not None and q_true_post_by_gid_cid:
            picked_true, _ = _pick_counterfactual_pairs(
                q_true_post_by_gid_cid,
                max_pairs=int(max_pairs),
                pair_margin=float(true_pair_margin),
                skip_gids=bad_true_gids,
                collect_t0_cv=False,
            )
            picked_true_pairs_count = len(picked_true)
            if picked_true:
                wa_t = [t0_frames[ba][0] for ba, _, _ in picked_true]
                wb_t = [t0_frames[bb][0] for _, bb, _ in picked_true]
                dq_t = np.asarray([dq for _, _, dq in picked_true], dtype=np.float32)
                true_dq_p50 = float(np.median(np.abs(dq_t)))
                true_pair_out["wires_a"] = np.stack(wa_t, axis=0)
                true_pair_out["wires_b"] = np.stack(wb_t, axis=0)
                true_pair_out["dq"] = dq_t
                true_pair_out["n_pairs"] = float(picked_true_pairs_count)
                true_pair_out["dq_p50"] = float(true_dq_p50)

        if stats_out is not None:
            stats_out["n_groups"] = float(n_groups)
            stats_out["n_valid"] = float(sum(1 for v in valid_flags if v))
            stats_out["gated_low_spread"] = float(gated_low_spread)
            stats_out["std_p50"] = float(np.median(stds_seen)) if stds_seen else 0.0
            stats_out["vine_pairs_kept"] = float(picked_pairs_count)
            stats_out["vine_crn_k_agree"] = float(np.mean(dup_stds)) if dup_stds else 0.0
            stats_out["vine_mpo_kl"] = float(np.mean(mpo_kls)) if mpo_kls else 0.0
            if want_true_pairs:
                stats_out["true_vine_pairs_kept"] = float(picked_true_pairs_count)
                stats_out["true_vine_dq_p50"] = float(true_dq_p50)

        return pi_mat, valid_flags
    finally:
        if was_training:
            net.train()
        if pnet is not net and pnet_was_training:
            pnet.train()
