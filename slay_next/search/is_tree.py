"""Closed-loop Value-Head Information-Set Tree Search driver for UnifiedNet."""
from __future__ import annotations

import threading
from typing import Any

import numpy as np
import torch

from slay_next.models.unified_net import UnifiedNet
from slay_next.training.unified_ppo import PinnedWireStaging, decode_wire_contiguous


_EVAL_STAGING_TLS = threading.local()


def _get_eval_staging(n: int, device: torch.device) -> PinnedWireStaging:
    cache: dict[str, PinnedWireStaging] | None = getattr(_EVAL_STAGING_TLS, "cache", None)
    if cache is None:
        cache = {}
        _EVAL_STAGING_TLS.cache = cache
    key = f"{device.type}:{device.index if device.index is not None else -1}"
    st = cache.get(key)
    if st is None:
        st = PinnedWireStaging(max(256, int(n)), device, include_priv=False)
        cache[key] = st
    else:
        st.ensure_cap(int(n))
    return st


def _eval_wires_public_packed(
    raw_bytes: bytes | bytearray | memoryview,
    n: int,
    net: UnifiedNet,
    device: torch.device,
    *,
    return_res: bool = False,
) -> tuple[Any, ...]:
    """Evaluate strictly public packed wire frames via UnifiedNet (`use_priv=False`)."""
    nb = device.type == "cuda"
    n_int = int(n)
    infer_runner = (
        getattr(net, "_infer_graph_runner", None)
        if (nb and not net.training)
        else None
    )
    use_graph = bool(
        infer_runner is not None
        and not getattr(infer_runner, "_disabled", False)
        and n_int <= int(infer_runner.buckets[-1])
    )
    if nb:
        staging = _get_eval_staging(n_int, device)
        # B <= 64 hits StaticGraphInference buckets (4, 8, 16, 32, 64) unpadded;
        # B > 64 runs unpadded Sparse/dynamic-compiled trunk directly without padding waste.
        t_batch, _ = staging.stage_to_device(raw_bytes, n_int, priv_mat=None, pad_to=None)
    else:
        decoded = decode_wire_contiguous(raw_bytes, n_int, privs=None, copy=True, int32_indices=False)
        t_batch = {
            "tok_ints": torch.from_numpy(decoded["tok_ints"]).to(device=device, dtype=torch.long),
            "tok_feats": torch.from_numpy(decoded["tok_feats"]).to(device=device, dtype=torch.float32),
            "pool_ids": torch.from_numpy(decoded["pool_ids"]).to(device=device, dtype=torch.long),
            "pool_feats": torch.from_numpy(decoded["pool_feats"]).to(device=device, dtype=torch.float32),
            "pool_counts": torch.from_numpy(decoded["pool_counts"]).to(device=device, dtype=torch.float32),
            "cand_refs": torch.from_numpy(decoded["cand_refs"]).to(device=device, dtype=torch.long),
            "cand_feats": torch.from_numpy(decoded["cand_feats"]).to(device=device, dtype=torch.float32),
            "cand_mask": torch.from_numpy(decoded["cand_mask"]).to(device=device, dtype=torch.float32),
            "mode": torch.from_numpy(decoded["mode"]).to(device=device, dtype=torch.long),
            "decision_type": torch.from_numpy(decoded["decision_type"]).to(device=device, dtype=torch.long),
            "pw_ints": torch.from_numpy(decoded["pw_ints"]).to(device=device, dtype=torch.long),
            "pw_feats": torch.from_numpy(decoded["pw_feats"]).to(device=device, dtype=torch.float32),
            "mv_ints": torch.from_numpy(decoded["mv_ints"]).to(device=device, dtype=torch.long),
            "mv_feats": torch.from_numpy(decoded["mv_feats"]).to(device=device, dtype=torch.float32),
        }
    with torch.inference_mode():
        if use_graph:
            out = infer_runner(t_batch, use_priv=False, use_bf16=True)
        else:
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=nb):
                out = net(t_batch, hl_detach=True, use_priv=False, compute_aux=False)
        cols = [out["logits"][:n_int].float(), out["value"][:n_int].float().unsqueeze(-1)]
        has_res = "v_res" in out and out["v_res"] is not None
        if has_res:
            cols.append(out["v_res"][:n_int].float().unsqueeze(-1))
        packed = torch.cat(cols, dim=-1).detach().cpu().numpy()
    logits = np.ascontiguousarray(packed[:, :76], dtype=np.float32)
    values = np.ascontiguousarray(packed[:, 76], dtype=np.float32)
    if return_res:
        res_vals = np.ascontiguousarray(packed[:, 77], dtype=np.float32) if packed.shape[1] > 77 else None
        return logits, values, res_vals
    return logits, values


def _eval_wires_public(
    wires: list[bytes],
    net: UnifiedNet,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate strictly public wire frames via UnifiedNet (`use_priv=False`)."""
    if not wires:
        return np.zeros((0, 76), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    logits, values = _eval_wires_public_packed(b"".join(wires), len(wires), net, device)
    return logits, values


def _format_finish(res: tuple[Any, ...]) -> dict[str, Any]:
    best_action, root_pi, root_q, sims_executed, gate_skipped = res
    return {
        "best_action": int(best_action),
        "root_pi": np.asarray(root_pi, dtype=np.float32),
        "root_q": float(root_q),
        "sims_executed": int(sims_executed),
        "gate_skipped": bool(gate_skipped),
    }


def search_combat_is_tree_batch(
    sessions: list[Any],
    net: UnifiedNet,
    device: torch.device | str,
    max_batch: int = 64,
    precomputed_roots: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Run closed-loop CRN Gumbel Sequential Halving across `sessions` in lockstep waves."""
    if not sessions:
        return []
    dev = torch.device(device)
    was_training = net.training
    if was_training:
        net.eval()
    try:
        m = len(sessions)
        if precomputed_roots is not None:
            root_logits, root_values = precomputed_roots
        else:
            root_wires = [bytes(s.root_public_wire()) for s in sessions]
            root_logits, root_values = _eval_wires_public(root_wires, net, dev)
        for i, s in enumerate(sessions):
            s.set_root_prior(
                np.asarray(root_logits[i], dtype=np.float32).tolist(),
                float(root_values[i]),
            )

        while True:
            active = [i for i, s in enumerate(sessions) if not s.is_done()]
            if not active:
                break
            per_sess_lim = max(1, min(8, int(max_batch) // max(1, len(active))))
            pending_idx: list[int] = []
            pending_cnt: list[int] = []
            leaf_chunks: list[bytes] = []
            for i in active:
                wires = sessions[i].next_leaf_batch(per_sess_lim)
                if not wires:
                    continue
                pending_idx.append(i)
                pending_cnt.append(len(wires))
                leaf_chunks.extend(bytes(w) for w in wires)
            if not leaf_chunks:
                break
            logits, values = _eval_wires_public_packed(b"".join(leaf_chunks), len(leaf_chunks), net, dev)
            off = 0
            for s_idx, cnt in zip(pending_idx, pending_cnt):
                l_slice = logits[off : off + cnt]
                v_slice = values[off : off + cnt]
                sessions[s_idx].apply_leaf_eval(
                    l_slice.reshape(-1).astype(np.float32).tolist(),
                    v_slice.reshape(-1).astype(np.float32).tolist(),
                )
                off += cnt

        return [_format_finish(s.finish()) for s in sessions]
    finally:
        if was_training:
            net.train()


def search_combat_is_tree(
    session: Any,
    net: UnifiedNet,
    device: torch.device | str,
    max_batch: int = 8,
) -> dict[str, Any]:
    """Run closed-loop CRN Gumbel Sequential Halving search over a `RustIsTreeSession`."""
    return search_combat_is_tree_batch([session], net, device, max_batch=int(max_batch))[0]


def run_is_tree_batch_rust(
    tree_batch: Any,
    net: UnifiedNet,
    device: torch.device | str,
    max_batch: int = 1024,
    stop_ev: threading.Event | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Run closed-loop Gumbel Sequential Halving across all sessions inside `RustIsTreeBatch`."""
    if len(tree_batch) == 0:
        return np.zeros((0, 76), dtype=np.float32), []
    dev = torch.device(device)
    was_training = net.training
    if was_training:
        net.eval()
    try:
        while True:
            if stop_ev is not None and stop_ev.is_set():
                tree_batch.clear()
                return np.zeros((0, 76), dtype=np.float32), []
            raw_wires, n_leaves, p_idx, p_cnt = tree_batch.next_wave(int(max_batch))
            if int(n_leaves) <= 0:
                break
            logits, values, res_vals = _eval_wires_public_packed(raw_wires, int(n_leaves), net, dev, return_res=True)
            logits_b = np.ascontiguousarray(logits, dtype=np.float32).tobytes()
            values_b = np.ascontiguousarray(values, dtype=np.float32).tobytes()
            if res_vals is not None and bool(getattr(net, "use_combat_res_head", False)) and hasattr(tree_batch, "apply_wave_with_res"):
                res_b = np.ascontiguousarray(res_vals, dtype=np.float32).tobytes()
                tree_batch.apply_wave_with_res(p_idx, p_cnt, logits_b, values_b, res_b)
            else:
                tree_batch.apply_wave(p_idx, p_cnt, logits_b, values_b)
        pi_bytes, best_acts = tree_batch.finish_all()
        pi_mat = np.frombuffer(pi_bytes, dtype=np.float32).reshape(-1, 76).copy()
        return pi_mat, [int(a) for a in best_acts]
    finally:
        if was_training:
            net.train()


def run_is_tree_batch_rust_stats(
    tree_batch: Any,
    net: UnifiedNet,
    device: torch.device | str,
    max_batch: int = 512,
) -> tuple[np.ndarray, list[int], list[float], list[int], list[bool]]:
    """Run closed-loop Gumbel Sequential Halving and return full per-session search stats."""
    if len(tree_batch) == 0:
        return np.zeros((0, 76), dtype=np.float32), [], [], [], []
    dev = torch.device(device)
    was_training = net.training
    if was_training:
        net.eval()
    try:
        while True:
            raw_wires, n_leaves, p_idx, p_cnt = tree_batch.next_wave(int(max_batch))
            if int(n_leaves) <= 0:
                break
            logits, values, res_vals = _eval_wires_public_packed(raw_wires, int(n_leaves), net, dev, return_res=True)
            logits_b = np.ascontiguousarray(logits, dtype=np.float32).tobytes()
            values_b = np.ascontiguousarray(values, dtype=np.float32).tobytes()
            if res_vals is not None and bool(getattr(net, "use_combat_res_head", False)) and hasattr(tree_batch, "apply_wave_with_res"):
                res_b = np.ascontiguousarray(res_vals, dtype=np.float32).tobytes()
                tree_batch.apply_wave_with_res(p_idx, p_cnt, logits_b, values_b, res_b)
            else:
                tree_batch.apply_wave(p_idx, p_cnt, logits_b, values_b)
        pi_bytes, best_acts, root_qs, sims_exec, gate_skips = tree_batch.finish_all_stats()
        pi_mat = np.frombuffer(pi_bytes, dtype=np.float32).reshape(-1, 76).copy()
        return (
            pi_mat,
            [int(a) for a in best_acts],
            [float(q) for q in root_qs],
            [int(s) for s in sims_exec],
            [bool(g) for g in gate_skips],
        )
    finally:
        if was_training:
            net.train()
