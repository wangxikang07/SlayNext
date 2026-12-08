"""Phase 3: Dual-Timescale PPG Auxiliary Replay Buffer for Macro & High-Value Frames.

Design safeguards (incorporating audit fixes):
  1. Stores compact raw wire frames (`16396B uint8`) + privileged features + uncentered
     macro full-run targets (`dec not in (0, 8)` and `cand_count > 1`) so stale combat
     `fight_center` baselines NEVER drift `value_mlp_combat`.
  2. Tracks `entry_step` for every slot; optional search-distillation `tree_pis` are only
     replayed when fresh (`cur_step - entry_step <= max_tree_age`), preventing stale teachers
     from pulling a newer online policy backward.
  3. Stores frozen online anchor policy `anc_p / anc_lp` in `float32` (zero bf16 rounding
     noise in KL) and enforces uniform `bc_weight = 1.0` KL policy anchoring across all
     replayed states during the auxiliary phase.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from slay_next.models.unified_net import FH_DIMS, N_CANDS, PRIV_DIM, UnifiedNet
from slay_next.models.v2.jagged import V2_COUNTS_KEY, compute_v2_counts_np
from slay_next.training.muon import guarded_opt_step
from slay_next.training.unified_ppo import (
    UNIFIED_WIRE_BYTES,
    _get_aux_label_staging,
    _is_v2_model,
    _window_denoms,
    decode_wire_contiguous,
    get_ppo_wire_staging,
)


class UnifiedAuxReplayBuffer:
    """Fixed-capacity ring buffer of scarce non-trivial macro & fresh distilled frames."""

    def __init__(self, capacity: int = 32768, fh_dims: int = FH_DIMS) -> None:
        self.capacity = max(256, int(capacity))
        self.fh_dims = max(1, int(fh_dims))
        self.wires = np.empty((self.capacity, UNIFIED_WIRE_BYTES), dtype=np.uint8)
        self.privs = np.empty((self.capacity, PRIV_DIM), dtype=np.float32)
        self.actions = np.empty((self.capacity,), dtype=np.int64)
        self.returns = np.empty((self.capacity,), dtype=np.float32)
        self.pub_returns = np.empty((self.capacity,), dtype=np.float32)
        self.aux_targets = np.empty((self.capacity, 2), dtype=np.float32)
        self.fh_targets = np.empty((self.capacity, self.fh_dims), dtype=np.float32)
        self.factored_targets = np.empty((self.capacity, 3), dtype=np.float32)
        self.has_factored = np.empty((self.capacity,), dtype=np.float32)
        self.tree_pis = np.empty((self.capacity, N_CANDS), dtype=np.float32)
        self.has_tree_pi = np.empty((self.capacity,), dtype=np.float32)
        self.entry_step = np.empty((self.capacity,), dtype=np.int64)
        self.size = 0
        self.write_pos = 0
        self.total_ingested = 0

    def __len__(self) -> int:
        return self.size

    def ingest_episodes(
        self,
        episodes: list[dict[str, Any]],
        train_batch: dict[str, np.ndarray],
        *,
        cur_step: int = 0,
    ) -> int:
        """Select non-trivial macro frames (uncentered full-run returns) into the ring buffer."""
        ep_wires: list[Any] = []
        t_lens: list[int] = []
        for ep in episodes:
            w = ep["wires"]
            t_len = int(w.shape[0]) if isinstance(w, np.ndarray) else len(w)
            if t_len == 0:
                continue
            ep_wires.append(w)
            t_lens.append(t_len)

        if not ep_wires:
            return 0
        n = sum(t_lens)
        if n != len(train_batch["actions"]):
            return 0

        dec = train_batch["decision_type"]
        cand_cnt = (train_batch["cand_mask"] >= 0.5).sum(axis=1)
        # Strictly ingest non-trivial macro frames (uncentered full-run returns, zero fight_center drift)
        is_macro_nt = (dec != 0) & (dec != 8) & (cand_cnt > 1)
        sel = np.flatnonzero(is_macro_nt)
        m = int(sel.size)
        if m == 0:
            return 0

        if m >= self.capacity:
            sel = sel[-self.capacity :]
            m = self.capacity
            self.write_pos = 0

        first = min(m, self.capacity - self.write_pos)
        second = m - first
        dst_slices = [(self.write_pos, self.write_pos + first, 0, first)]
        if second > 0:
            dst_slices.append((0, second, first, m))

        t_lens_arr = np.asarray(t_lens, dtype=np.int64)
        cum_ends = np.cumsum(t_lens_arr)
        cum_starts = cum_ends - t_lens_arr
        src_pub_ret = train_batch["pub_returns"] if "pub_returns" in train_batch else train_batch["returns"]
        step_i = int(cur_step)
        for d0, d1, s0, s1 in dst_slices:
            idx = sel[s0:s1]
            if idx.size > 0:
                ep_ids = np.searchsorted(cum_ends, idx, side="right")
                local_offsets = idx - cum_starts[ep_ids]
                splits = np.flatnonzero(ep_ids[1:] != ep_ids[:-1]) + 1
                bounds = (0, *splits.tolist(), int(idx.size))
                for b_i in range(len(bounds) - 1):
                    g0, g1 = bounds[b_i], bounds[b_i + 1]
                    ep_i = int(ep_ids[g0])
                    loc = local_offsets[g0:g1]
                    w_ep = ep_wires[ep_i]
                    if isinstance(w_ep, np.ndarray):
                        self.wires[d0 + g0 : d0 + g1] = w_ep[loc]
                    else:
                        self.wires[d0 + g0 : d0 + g1] = np.frombuffer(
                            b"".join(bytes(w_ep[int(j)]) for j in loc),
                            dtype=np.uint8,
                        ).reshape(g1 - g0, UNIFIED_WIRE_BYTES)
            self.privs[d0:d1] = train_batch["priv_feats"][idx]
            self.actions[d0:d1] = train_batch["actions"][idx]
            self.returns[d0:d1] = train_batch["returns"][idx]
            self.pub_returns[d0:d1] = src_pub_ret[idx]
            self.aux_targets[d0:d1] = train_batch["aux_targets"][idx]
            self.fh_targets[d0:d1] = train_batch["fh_targets"][idx]
            self.factored_targets[d0:d1] = train_batch["factored_targets"][idx]
            self.has_factored[d0:d1] = train_batch["has_factored"][idx]
            self.tree_pis[d0:d1] = train_batch["tree_pis"][idx]
            self.has_tree_pi[d0:d1] = train_batch["has_tree_pi"][idx]
            self.entry_step[d0:d1] = step_i

        self.write_pos = (self.write_pos + m) % self.capacity
        self.size = min(self.capacity, self.size + m)
        self.total_ingested += m
        return m

    def sample_batch(
        self,
        n_samples: int,
        rng: np.random.Generator,
        *,
        int32_indices: bool = True,
        cur_step: int = 0,
        max_tree_age: int = 8,
        decode_obs: bool = True,
    ) -> dict[str, Any]:
        """Uniformly sample `min(n_samples, size)` macro frames and gate stale `tree_pis`."""
        k = min(int(n_samples), self.size)
        if k <= 0:
            return {}
        idx = rng.choice(self.size, size=k, replace=False)
        w_sub = np.ascontiguousarray(self.wires[idx])
        p_sub = np.ascontiguousarray(self.privs[idx], dtype=np.float32)
        if decode_obs:
            batch = decode_wire_contiguous(
                w_sub,
                k,
                privs=p_sub,
                copy=True,
                int32_indices=int32_indices,
            )
        else:
            batch = {
                "_raw_wires": w_sub,
                "priv_feats": p_sub,
            }
        batch["actions"] = self.actions[idx].copy()
        batch["returns"] = self.returns[idx].copy()
        batch["pub_returns"] = self.pub_returns[idx].copy()
        batch["aux_targets"] = self.aux_targets[idx].copy()
        batch["fh_targets"] = self.fh_targets[idx].copy()
        batch["factored_targets"] = self.factored_targets[idx].copy()
        batch["has_factored"] = self.has_factored[idx].copy()
        batch["tree_pis"] = self.tree_pis[idx].copy()
        fresh_mask = ((int(cur_step) - self.entry_step[idx]) <= int(max_tree_age)).astype(np.float32)
        batch["has_tree_pi"] = (self.has_tree_pi[idx] * fresh_mask).astype(np.float32)
        return batch


def run_ppg_auxiliary_phase(
    net: UnifiedNet,
    opt: torch.optim.Optimizer,
    replay_batch: dict[str, Any],
    device: torch.device,
    *,
    minibatch: int = 1024,
    grad_accum: int = 2,
    aux_epochs: int = 2,
    vf_coef: float = 0.5,
    hl_coef: float = 0.25,
    aux_coef: float = 0.10,
    fh_coef: float = 0.10,
    pub_distill_coef: float = 0.25,
    tree_distill_coef: float = 0.15,
    factored_coef: float = 0.15,
    bc_coef: float = 1.0,
    unchoke_teacher_bc: bool = True,
    max_grad_norm: float = 1.0,
    use_bf16: bool = True,
    seed: int = 1,
) -> dict[str, float]:
    """Run PPG auxiliary phase: train macro critics + fresh distillation while strictly KL-anchoring policy."""
    if not replay_batch or len(replay_batch.get("actions", ())) == 0:
        return {"ppg_v_loss": 0.0, "ppg_bc_kl": 0.0, "ppg_tree": 0.0, "ppg_steps": 0.0, "skip_nf": 0.0}

    n = int(len(replay_batch["actions"]))
    amp_enabled = bool(use_bf16 and device.type == "cuda")
    obs_keys = (
        "tok_ints",
        "tok_feats",
        "pool_ids",
        "pool_feats",
        "pool_counts",
        "cand_refs",
        "cand_feats",
        "cand_mask",
        "mode",
        "decision_type",
        "pw_ints",
        "pw_feats",
        "mv_ints",
        "mv_feats",
        "priv_feats",
    )
    int_keys = {"tok_ints", "pool_ids", "cand_refs", "mode", "decision_type", "pw_ints", "mv_ints"}

    is_v2 = _is_v2_model(net)
    v2_counts_all_np: np.ndarray | None = None
    staged: dict[str, torch.Tensor] = {}
    if "_raw_wires" in replay_batch:
        raw_w = np.ascontiguousarray(replay_batch["_raw_wires"], dtype=np.uint8)
        priv_np = np.ascontiguousarray(replay_batch["priv_feats"], dtype=np.float32)
        if device.type == "cuda":
            st_ppg = get_ppo_wire_staging(n, device, include_priv=True)
            staged, _ = st_ppg.stage_chunks_to_device(
                [raw_w], n, priv_mat=priv_np, include_v2_counts=is_v2
            )
            if is_v2:
                v2_counts_all_np = staged.pop(V2_COUNTS_KEY).numpy()
        else:
            dec = decode_wire_contiguous(raw_w, n, privs=priv_np, copy=True, int32_indices=False)
            for k in obs_keys:
                staged[k] = torch.from_numpy(dec[k]).to(device=device)
            if is_v2:
                v2_counts_all_np = compute_v2_counts_np(dec)
    else:
        for k in obs_keys:
            t_h = torch.from_numpy(replay_batch[k])
            if k in int_keys and device.type == "cuda" and t_h.dtype != torch.int32:
                staged[k] = t_h.to(device=device, dtype=torch.int32, non_blocking=True)
            else:
                staged[k] = t_h.to(device=device, non_blocking=(device.type == "cuda"))
        if is_v2:
            if V2_COUNTS_KEY in replay_batch and isinstance(replay_batch[V2_COUNTS_KEY], np.ndarray):
                v2_counts_all_np = np.asarray(replay_batch[V2_COUNTS_KEY], dtype=np.int32)
            else:
                v2_counts_all_np = compute_v2_counts_np(replay_batch)
    label_keys = (
        "actions",
        "returns",
        "pub_returns",
        "aux_targets",
        "fh_targets",
        "factored_targets",
        "has_factored",
        "tree_pis",
        "has_tree_pi",
    )
    if device.type == "cuda":
        fh_d = int(replay_batch["fh_targets"].shape[1]) if replay_batch["fh_targets"].ndim == 2 else FH_DIMS
        aux_pin = _get_aux_label_staging(n, device, fh_dims=fh_d)
        for k in label_keys:
            src_arr = replay_batch["returns"] if (k == "pub_returns" and k not in replay_batch) else replay_batch[k]
            staged[k] = aux_pin.stage_to_device(k, src_arr, n)
    else:
        for k in label_keys:
            src_arr = replay_batch["returns"] if (k == "pub_returns" and k not in replay_batch) else replay_batch[k]
            staged[k] = torch.from_numpy(src_arr).to(device=device)

    # 1) Snapshot frozen online anchor policy pi_old(a|s) in float32 (zero bf16 KL rounding noise)
    net.eval()
    anc_p_all = torch.empty((n, N_CANDS), dtype=torch.float32, device=device)
    anc_lp_all = torch.empty((n, N_CANDS), dtype=torch.float32, device=device)
    chunk = max(1, min(n, max(int(minibatch), 512)))
    with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        for s_i in range(0, n, chunk):
            e_i = min(n, s_i + chunk)
            cmb = {k: staged[k][s_i:e_i] for k in obs_keys}
            if v2_counts_all_np is not None:
                cmb[V2_COUNTS_KEY] = torch.from_numpy(v2_counts_all_np[s_i:e_i])
            out_a = net(cmb, hl_detach=True, use_priv=False, compute_aux=False, compute_values=False)
            lp_a = F.log_softmax(out_a["logits"].float(), dim=-1)
            p_a = lp_a.exp()
            cm_a = cmb["cand_mask"] >= 0.5
            safe_lp_a = torch.where(cm_a, lp_a, torch.zeros_like(lp_a))
            anc_p_all[s_i:e_i] = p_a
            anc_lp_all[s_i:e_i] = safe_lp_a

    # 2) Auxiliary epochs: macro value + HL-Gauss + factored + fresh tree distill + uniform BC KL anchor
    net.train()
    opt.zero_grad(set_to_none=True)
    mb_size = min(max(1, int(minibatch)), n)
    accum = max(1, int(grad_accum))
    has_factored = net.factored_macro_head is not None and float(factored_coef) > 0.0
    rng = np.random.default_rng(int(seed))
    has_tree_np = np.asarray(replay_batch["has_tree_pi"], dtype=np.float32).reshape(n)
    has_tree_mask_np = has_tree_np > 0.5

    tot_v = torch.zeros((), device=device, dtype=torch.float64)
    tot_bc = torch.zeros((), device=device, dtype=torch.float64)
    tot_tree = torch.zeros((), device=device, dtype=torch.float64)
    micro_cnt = 0
    opt_steps = 0
    skip_nf = 0

    for _ep in range(max(1, int(aux_epochs))):
        perm_np = rng.permutation(n)
        perm = torch.from_numpy(perm_np).to(
            device=device, dtype=torch.long, non_blocking=(device.type == "cuda")
        )
        n_mbs = max(1, (n + mb_size - 1) // mb_size)
        win_t_cnts = (
            _window_denoms(perm_np, mb_size, accum, has_tree_mask_np, n_mbs, floor=0.0)
            if unchoke_teacher_bc
            else None
        )
        for mb_i in range(n_mbs):
            start = mb_i * mb_size
            end = min(n, start + mb_size)
            cur_len = end - start
            rem = min(accum, n_mbs - (mb_i // accum) * accum)
            idx_t = perm[start:end]

            mb = {k: staged[k].index_select(0, idx_t) for k in obs_keys}
            if v2_counts_all_np is not None:
                mb[V2_COUNTS_KEY] = torch.from_numpy(v2_counts_all_np[perm_np[start:end]])
            act_t = staged["actions"].index_select(0, idx_t)
            ret_f = staged["returns"].index_select(0, idx_t).float()
            pub_ret_f = staged["pub_returns"].index_select(0, idx_t).float()
            aux_t = staged["aux_targets"].index_select(0, idx_t).float()
            fh_t = staged["fh_targets"].index_select(0, idx_t).float()
            fact_t = staged["factored_targets"].index_select(0, idx_t).float()
            has_fact_t = staged["has_factored"].index_select(0, idx_t)
            tree_pi_t = staged["tree_pis"].index_select(0, idx_t).float()
            has_tree_t = staged["has_tree_pi"].index_select(0, idx_t)
            anc_p = anc_p_all.index_select(0, idx_t)
            anc_lp = anc_lp_all.index_select(0, idx_t)

            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = net(mb, hl_detach=False, use_priv=True, compute_aux=True)
                logits_f = out["logits"].float()
                log_p = F.log_softmax(logits_f, dim=-1)
                valid_m = mb["cand_mask"] >= 0.5
                safe_lp = torch.where(valid_m, log_p, torch.zeros_like(log_p))
                is_combat = (mb["decision_type"] == 0) | (mb["decision_type"] == 8)

                use_factored_c = bool(getattr(net, "use_factored_combat_critic", False))
                v_priv_s = out["v_priv_scalar"].float()
                v_priv_full = out["v_priv"].detach().float()
                v_pub_s = out["v_pub_scalar"].float()
                if use_factored_c:
                    m_f = (~is_combat).float()
                    m_cnt = m_f.sum()
                    m_denom = m_cnt.clamp(min=1.0)
                    v_loss = torch.where(
                        m_cnt > 0.5,
                        (
                            (
                                (v_priv_s - ret_f).pow(2)
                                + (v_pub_s - pub_ret_f).pow(2)
                                + float(pub_distill_coef) * (v_pub_s - v_priv_full).pow(2)
                            )
                            * m_f
                        ).sum()
                        / m_denom,
                        torch.zeros((), device=device, dtype=torch.float32),
                    )
                    hl_loss = torch.zeros((), device=device, dtype=torch.float32)
                    if out["priv_hl_logits"] is not None:
                        priv_hl_m = net.value_hl_macro.loss(out["priv_hl_logits"].float(), ret_f, reduction="none")
                        hl_loss = hl_loss + torch.where(
                            m_cnt > 0.5,
                            (priv_hl_m * m_f).sum() / m_denom,
                            torch.zeros((), device=device, dtype=torch.float32),
                        )
                    if out["pub_hl_logits"] is not None:
                        pub_hl_m = net.pub_value_hl_macro.loss(out["pub_hl_logits"].float(), pub_ret_f, reduction="none")
                        hl_loss = hl_loss + torch.where(
                            m_cnt > 0.5,
                            (pub_hl_m * m_f).sum() / m_denom,
                            torch.zeros((), device=device, dtype=torch.float32),
                        )
                else:
                    v_loss = (
                        F.mse_loss(v_priv_s, ret_f)
                        + F.mse_loss(v_pub_s, pub_ret_f)
                        + float(pub_distill_coef) * F.mse_loss(v_pub_s, v_priv_full)
                    )

                    if out["priv_hl_logits"] is not None:
                        priv_hl_f = out["priv_hl_logits"].float()
                        hl_loss = torch.where(
                            is_combat,
                            net.value_hl_combat.loss(priv_hl_f, ret_f, reduction="none"),
                            net.value_hl_macro.loss(priv_hl_f, ret_f, reduction="none"),
                        ).mean()
                    else:
                        hl_loss = torch.zeros((), device=device, dtype=torch.float32)
                    if out["pub_hl_logits"] is not None:
                        pub_hl_f = out["pub_hl_logits"].float()
                        hl_loss = hl_loss + torch.where(
                            is_combat,
                            net.pub_value_hl_combat.loss(pub_hl_f, pub_ret_f, reduction="none"),
                            net.pub_value_hl_macro.loss(pub_hl_f, pub_ret_f, reduction="none"),
                        ).mean()

                aux_loss = F.smooth_l1_loss(out["aux"].float(), aux_t)

                fh_loss = torch.zeros((), device=device, dtype=torch.float32)
                if out["fh"] is not None and str(getattr(getattr(net, "cfg", None), "fh_mode", "legacy")).lower() != "horizon12":
                    fh_pred = out["fh"].gather(1, act_t.view(-1, 1, 1).expand(-1, 1, fh_t.shape[1])).squeeze(1).float()
                    fh_per = F.smooth_l1_loss(fh_pred, fh_t, reduction="none").mean(dim=-1)
                    cm_f = is_combat.float()
                    fh_loss = (fh_per * cm_f).sum() / cm_f.sum().clamp(min=1.0)

                fact_loss = torch.zeros((), device=device, dtype=torch.float32)
                if has_factored and out.get("factored_macro") is not None:
                    fm = (has_fact_t > 0.5).float()
                    fp = out["factored_macro"].float()
                    l_rem = F.smooth_l1_loss(fp[:, 0], fact_t[:, 0], reduction="none")
                    l_act = F.binary_cross_entropy_with_logits(fp[:, 1], fact_t[:, 1], reduction="none")
                    l_hrt = F.binary_cross_entropy_with_logits(fp[:, 2], fact_t[:, 2], reduction="none")
                    fact_loss = ((l_rem + 0.5 * l_act + 0.5 * l_hrt) * fm).sum() / float(cur_len)

                # Fresh distillation only (age-gated in sample_batch);
                # when unchoke_teacher_bc=True, reduce BC anchor on fresh teacher frames so
                # `bc_coef=1.0` does not choke 91% of CRN MacroVine/IS-Tree policy supervision,
                # while preserving strict 1.0 BC anchoring on all non-teacher macro frames.
                t_mask = (has_tree_t > 0.5).float()
                t_ce = -(tree_pi_t * safe_lp).sum(dim=-1)
                if unchoke_teacher_bc:
                    assert win_t_cnts is not None
                    win_t_cnt = win_t_cnts[mb_i // accum]
                    if win_t_cnt > 0.5:
                        win_t_denom = max(32.0, win_t_cnt)
                        tree_loss = (t_ce * t_mask).sum() * (float(rem) / win_t_denom)
                    else:
                        tree_loss = torch.zeros((), device=device, dtype=torch.float32)
                    bc_per = (anc_p * (anc_lp - safe_lp)).sum(dim=-1).clamp(min=0.0)
                    bc_w = torch.where(t_mask > 0.5, torch.full_like(t_mask, 0.1), torch.ones_like(t_mask))
                    bc_kl = (bc_per * bc_w).sum() / bc_w.sum().clamp(min=1.0)
                else:
                    tree_loss = (t_ce * t_mask).sum() / float(cur_len)
                    bc_kl = (anc_p * (anc_lp - safe_lp)).sum(dim=-1).clamp(min=0.0).mean()

                loss = (
                    float(vf_coef) * v_loss
                    + float(hl_coef) * hl_loss
                    + float(aux_coef) * aux_loss
                    + float(fh_coef) * fh_loss
                    + float(factored_coef) * fact_loss
                    + float(tree_distill_coef) * tree_loss
                    + float(bc_coef) * bc_kl
                )

            (loss / float(rem)).backward()
            with torch.no_grad():
                tot_v.add_(v_loss.detach().double())
                tot_bc.add_(bc_kl.detach().double())
                tot_tree.add_(tree_loss.detach().double())
                micro_cnt += 1

            is_bound = ((mb_i + 1) % accum == 0) or (mb_i + 1 == n_mbs)
            if is_bound:
                _gn, skipped = guarded_opt_step(net, opt, max_norm=max_grad_norm)
                opt.zero_grad(set_to_none=True)
                opt_steps += 1
                if skipped:
                    skip_nf += 1

    denom = float(max(1, micro_cnt))
    return {
        "ppg_v_loss": float(tot_v.item()) / denom,
        "ppg_bc_kl": float(tot_bc.item()) / denom,
        "ppg_tree": float(tot_tree.item()) / denom,
        "ppg_steps": float(opt_steps),
        "skip_nf": float(skip_nf),
    }
