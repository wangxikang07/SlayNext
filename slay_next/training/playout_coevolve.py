"""Online Playout MLP Co-Evolution Controller (Pillar 1b: Neural <-> Search Ratchet).

Breaks the static `DEFAULT_PLAYOUT_WEIGHTS` MCTS leaf ceiling by collecting
high-value Act 2/3 Elite & Boss decision states from `BattleNet`-guided MCTS
searches (`env.get_battle_playout_candidates()`), optimizing the tiny 48->32->1
Rust playout policy with KL-anchored cross-entropy, and accepting updates only
when held-out validation CE strictly improves without regression.
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PLAYOUT_LEGACY_FEAT_DIM = 48
PLAYOUT_LEGACY_HIDDEN = 32
PLAYOUT_LEGACY_W_COUNT = (
    PLAYOUT_LEGACY_FEAT_DIM * PLAYOUT_LEGACY_HIDDEN
    + PLAYOUT_LEGACY_HIDDEN
    + PLAYOUT_LEGACY_HIDDEN
    + 1
)  # 1601

PLAYOUT_FEAT_DIM = 64
PLAYOUT_HIDDEN = 64
PLAYOUT_W_COUNT = PLAYOUT_FEAT_DIM * PLAYOUT_HIDDEN + PLAYOUT_HIDDEN + PLAYOUT_HIDDEN + 1  # 4225

NNUE_CARD_VOCAB = 376
NNUE_MON_VOCAB = 68
NNUE_RELIC_BITS = 32
NNUE_EMB_DIM = 8
NNUE_IN_DIM = NNUE_EMB_DIM * 3  # 24
NNUE_HIDDEN = 16
PLAYOUT_NNUE_W_COUNT = (
    NNUE_CARD_VOCAB * NNUE_EMB_DIM
    + NNUE_MON_VOCAB * NNUE_EMB_DIM
    + NNUE_RELIC_BITS * NNUE_EMB_DIM
    + NNUE_HIDDEN * NNUE_IN_DIM
    + NNUE_HIDDEN
    + NNUE_HIDDEN
    + 1
)  # 4225

LEAF_DENSE_DIM = 32
LEAF_MON_VOCAB = NNUE_MON_VOCAB
LEAF_RELIC_BITS = NNUE_RELIC_BITS
LEAF_EMB_DIM = 8
LEAF_IN_DIM = LEAF_DENSE_DIM + LEAF_EMB_DIM * 2  # 48
LEAF_H1 = 32
LEAF_H2 = 16
LEAF_VALUE_W_COUNT = (
    LEAF_MON_VOCAB * LEAF_EMB_DIM
    + LEAF_RELIC_BITS * LEAF_EMB_DIM
    + LEAF_H1 * LEAF_IN_DIM
    + LEAF_H1
    + LEAF_H2 * LEAF_H1
    + LEAF_H2
    + LEAF_H2
    + 1
)  # 2913

_UNSET: Any = object()


def zero_nnue_weights() -> list[float]:
    return [0.0] * PLAYOUT_NNUE_W_COUNT


def zero_leaf_value_weights() -> list[float]:
    return [0.0] * LEAF_VALUE_W_COUNT


class PlayoutNnueTorch(nn.Module):
    """Exact differentiable mirror of Rust `playout_policy::PlayoutNnue` (4,225 sparse params)."""

    def __init__(self) -> None:
        super().__init__()
        self.card_emb = nn.Embedding(NNUE_CARD_VOCAB, NNUE_EMB_DIM)
        self.mon_emb = nn.Embedding(NNUE_MON_VOCAB, NNUE_EMB_DIM)
        self.relic_proj = nn.Linear(NNUE_RELIC_BITS, NNUE_EMB_DIM, bias=False)
        self.fc1 = nn.Linear(NNUE_IN_DIM, NNUE_HIDDEN)
        self.fc2 = nn.Linear(NNUE_HIDDEN, 1)
        self.reset_zero_residual()

    def reset_zero_residual(self, seed: int = 20261119) -> None:
        """Small-random input embeddings/fc1 + zero fc2 => exact 0.0 residual at t=0 without dead ReLU."""
        gen = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            self.card_emb.weight.copy_(torch.randn((NNUE_CARD_VOCAB, NNUE_EMB_DIM), generator=gen) * 0.15)
            self.mon_emb.weight.copy_(torch.randn((NNUE_MON_VOCAB, NNUE_EMB_DIM), generator=gen) * 0.15)
            self.relic_proj.weight.copy_(torch.randn((NNUE_EMB_DIM, NNUE_RELIC_BITS), generator=gen) * 0.15)
            self.fc1.weight.copy_(torch.randn((NNUE_HIDDEN, NNUE_IN_DIM), generator=gen) * 0.20)
            self.fc1.bias.fill_(0.10)
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()

    def forward(
        self,
        card_ids: torch.Tensor,
        mon_ids: torch.Tensor,
        relic_bits: torch.Tensor,
    ) -> torch.Tensor:
        """Compute sparse residual logits `[B, K]` matching Rust `PlayoutNnue::score_sparse`."""
        bsz, k = card_ids.shape
        c_idx = card_ids.clamp(0, NNUE_CARD_VOCAB - 1)
        m_idx = mon_ids.clamp(0, NNUE_MON_VOCAB - 1)
        c_e = self.card_emb(c_idx)  # [B, K, 8]
        m_e = self.mon_emb(m_idx).unsqueeze(1).expand(bsz, k, NNUE_EMB_DIM)  # [B, K, 8]
        r_e = self.relic_proj(relic_bits).unsqueeze(1).expand(bsz, k, NNUE_EMB_DIM)  # [B, K, 8]
        x = torch.cat([c_e, m_e, r_e], dim=-1)  # [B, K, 24]
        return self.fc2(F.relu(self.fc1(x))).squeeze(-1)

    def load_flat(self, flat: list[float] | np.ndarray) -> None:
        arr = np.asarray(flat, dtype=np.float32).reshape(-1)
        if arr.size != PLAYOUT_NNUE_W_COUNT or not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Expected {PLAYOUT_NNUE_W_COUNT} finite nnue weights, got {arr.size}")
        off = 0
        c_sz = NNUE_CARD_VOCAB * NNUE_EMB_DIM
        m_sz = NNUE_MON_VOCAB * NNUE_EMB_DIM
        r_sz = NNUE_RELIC_BITS * NNUE_EMB_DIM
        w1_sz = NNUE_HIDDEN * NNUE_IN_DIM
        with torch.no_grad():
            self.card_emb.weight.copy_(torch.from_numpy(arr[off : off + c_sz].reshape(NNUE_CARD_VOCAB, NNUE_EMB_DIM)))
            off += c_sz
            self.mon_emb.weight.copy_(torch.from_numpy(arr[off : off + m_sz].reshape(NNUE_MON_VOCAB, NNUE_EMB_DIM)))
            off += m_sz
            # Rust stores relic_proj as [NNUE_RELIC_BITS][NNUE_EMB_DIM]; nn.Linear stores [out, in] = [EMB, BITS]
            r_mat = arr[off : off + r_sz].reshape(NNUE_RELIC_BITS, NNUE_EMB_DIM).T.copy()
            self.relic_proj.weight.copy_(torch.from_numpy(r_mat))
            off += r_sz
            self.fc1.weight.copy_(torch.from_numpy(arr[off : off + w1_sz].reshape(NNUE_HIDDEN, NNUE_IN_DIM)))
            off += w1_sz
            self.fc1.bias.copy_(torch.from_numpy(arr[off : off + NNUE_HIDDEN]))
            off += NNUE_HIDDEN
            self.fc2.weight.copy_(torch.from_numpy(arr[off : off + NNUE_HIDDEN].reshape(1, NNUE_HIDDEN)))
            off += NNUE_HIDDEN
            self.fc2.bias.copy_(torch.tensor([float(arr[off])], dtype=torch.float32))

    def to_flat(self) -> list[float]:
        with torch.no_grad():
            vec = torch.cat([
                self.card_emb.weight.detach().reshape(-1),
                self.mon_emb.weight.detach().reshape(-1),
                self.relic_proj.weight.detach().T.contiguous().reshape(-1),
                self.fc1.weight.detach().reshape(-1),
                self.fc1.bias.detach().reshape(-1),
                self.fc2.weight.detach().reshape(-1),
                self.fc2.bias.detach().reshape(-1),
            ])
        return [float(v) for v in vec.cpu().tolist()]


class LeafValueNnueTorch(nn.Module):
    """Exact differentiable mirror of Rust `playout_policy::LeafValueNnue` (2,913 params)."""

    def __init__(self) -> None:
        super().__init__()
        self.mon_emb = nn.Embedding(LEAF_MON_VOCAB, LEAF_EMB_DIM)
        self.relic_proj = nn.Linear(LEAF_RELIC_BITS, LEAF_EMB_DIM, bias=False)
        self.fc1 = nn.Linear(LEAF_IN_DIM, LEAF_H1)
        self.fc2 = nn.Linear(LEAF_H1, LEAF_H2)
        self.fc3 = nn.Linear(LEAF_H2, 1)
        self.reset_zero_residual()

    def reset_zero_residual(self, seed: int = 20261122) -> None:
        gen = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            self.mon_emb.weight.copy_(torch.randn((LEAF_MON_VOCAB, LEAF_EMB_DIM), generator=gen) * 0.15)
            self.relic_proj.weight.copy_(torch.randn((LEAF_EMB_DIM, LEAF_RELIC_BITS), generator=gen) * 0.15)
            self.fc1.weight.copy_(torch.randn((LEAF_H1, LEAF_IN_DIM), generator=gen) * 0.15)
            self.fc1.bias.fill_(0.05)
            self.fc2.weight.copy_(torch.randn((LEAF_H2, LEAF_H1), generator=gen) * 0.15)
            self.fc2.bias.fill_(0.05)
            self.fc3.weight.zero_()
            self.fc3.bias.zero_()

    def forward(
        self,
        dense: torch.Tensor,
        mon_ids: torch.Tensor,
        relic_bits: torch.Tensor,
    ) -> torch.Tensor:
        m_e = self.mon_emb(mon_ids.clamp(0, LEAF_MON_VOCAB - 1))
        r_e = self.relic_proj(relic_bits)
        x = torch.cat([dense, m_e, r_e], dim=-1)
        h = F.relu(self.fc2(F.relu(self.fc1(x))))
        z = self.fc3(h).squeeze(-1)
        return 0.25 + 1.25 * torch.tanh(z)

    def load_flat(self, flat: list[float] | np.ndarray) -> None:
        arr = np.asarray(flat, dtype=np.float32).reshape(-1)
        if arr.size != LEAF_VALUE_W_COUNT or not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Expected {LEAF_VALUE_W_COUNT} finite leaf_value weights, got {arr.size}")
        off = 0
        m_sz = LEAF_MON_VOCAB * LEAF_EMB_DIM
        r_sz = LEAF_RELIC_BITS * LEAF_EMB_DIM
        w1_sz = LEAF_H1 * LEAF_IN_DIM
        w2_sz = LEAF_H2 * LEAF_H1
        with torch.no_grad():
            self.mon_emb.weight.copy_(torch.from_numpy(arr[off : off + m_sz].reshape(LEAF_MON_VOCAB, LEAF_EMB_DIM)))
            off += m_sz
            r_mat = arr[off : off + r_sz].reshape(LEAF_RELIC_BITS, LEAF_EMB_DIM).T.copy()
            self.relic_proj.weight.copy_(torch.from_numpy(r_mat))
            off += r_sz
            self.fc1.weight.copy_(torch.from_numpy(arr[off : off + w1_sz].reshape(LEAF_H1, LEAF_IN_DIM)))
            off += w1_sz
            self.fc1.bias.copy_(torch.from_numpy(arr[off : off + LEAF_H1]))
            off += LEAF_H1
            self.fc2.weight.copy_(torch.from_numpy(arr[off : off + w2_sz].reshape(LEAF_H2, LEAF_H1)))
            off += w2_sz
            self.fc2.bias.copy_(torch.from_numpy(arr[off : off + LEAF_H2]))
            off += LEAF_H2
            self.fc3.weight.copy_(torch.from_numpy(arr[off : off + LEAF_H2].reshape(1, LEAF_H2)))
            off += LEAF_H2
            self.fc3.bias.copy_(torch.tensor([float(arr[off])], dtype=torch.float32))

    def to_flat(self) -> list[float]:
        with torch.no_grad():
            vec = torch.cat([
                self.mon_emb.weight.detach().reshape(-1),
                self.relic_proj.weight.detach().T.contiguous().reshape(-1),
                self.fc1.weight.detach().reshape(-1),
                self.fc1.bias.detach().reshape(-1),
                self.fc2.weight.detach().reshape(-1),
                self.fc2.bias.detach().reshape(-1),
                self.fc3.weight.detach().reshape(-1),
                self.fc3.bias.detach().reshape(-1),
            ])
        return [float(v) for v in vec.cpu().tolist()]


def _collate_leaf_value_batch(
    batch: list[tuple],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(batch)
    dense = np.empty((bsz, LEAF_DENSE_DIM), dtype=np.float32)
    mon_ids = np.empty(bsz, dtype=np.int64)
    relic_bits = np.empty((bsz, LEAF_RELIC_BITS), dtype=np.float32)
    targets = np.empty(bsz, dtype=np.float32)
    weights = np.empty(bsz, dtype=np.float32)
    for i, (d, mid, rb, tgt, w) in enumerate(batch):
        dense[i] = d
        mon_ids[i] = int(mid)
        relic_bits[i] = rb
        targets[i] = float(tgt)
        weights[i] = float(w)
    return (
        torch.from_numpy(dense),
        torch.from_numpy(mon_ids),
        torch.from_numpy(relic_bits),
        torch.from_numpy(targets),
        torch.from_numpy(weights),
    )


def _eval_leaf_value_loss(model: LeafValueNnueTorch, samples: list[tuple], batch_size: int = 256) -> float:
    if not samples:
        return float("inf")
    model.eval()
    tot_loss = 0.0
    tot_w = 0.0
    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            d, mid, rb, tgt, w = _collate_leaf_value_batch(samples[i : i + batch_size])
            pred = model(d, mid, rb)
            sl1 = F.smooth_l1_loss(pred, tgt, reduction="none")
            tot_loss += float((sl1 * w).sum().item())
            tot_w += float(w.sum().item())
    return tot_loss / max(1e-8, tot_w)


def upgrade_legacy_playout_weights(weights: list[float] | np.ndarray) -> list[float]:
    """Lift legacy 1601-param (48->32->1) weights into 4225-param (64->64->1) with zero disruption."""
    arr = np.asarray(weights, dtype=np.float32).reshape(-1)
    if arr.size == PLAYOUT_W_COUNT:
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Non-finite playout weights")
        return [float(x) for x in arr.tolist()]
    if arr.size != PLAYOUT_LEGACY_W_COUNT:
        raise ValueError(
            f"Expected {PLAYOUT_W_COUNT} (or legacy {PLAYOUT_LEGACY_W_COUNT}) playout weights, got {arr.size}"
        )
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Non-finite legacy playout weights")

    b1_old_off = PLAYOUT_LEGACY_HIDDEN * PLAYOUT_LEGACY_FEAT_DIM
    w2_old_off = b1_old_off + PLAYOUT_LEGACY_HIDDEN

    w1 = np.zeros((PLAYOUT_HIDDEN, PLAYOUT_FEAT_DIM), dtype=np.float32)
    w1[:PLAYOUT_LEGACY_HIDDEN, :PLAYOUT_LEGACY_FEAT_DIM] = arr[:b1_old_off].reshape(
        PLAYOUT_LEGACY_HIDDEN, PLAYOUT_LEGACY_FEAT_DIM
    )
    b1 = np.zeros((PLAYOUT_HIDDEN,), dtype=np.float32)
    b1[:PLAYOUT_LEGACY_HIDDEN] = arr[b1_old_off:w2_old_off]
    w2 = np.zeros((PLAYOUT_HIDDEN,), dtype=np.float32)
    w2[:PLAYOUT_LEGACY_HIDDEN] = arr[w2_old_off : w2_old_off + PLAYOUT_LEGACY_HIDDEN]
    b2 = np.array([float(arr[w2_old_off + PLAYOUT_LEGACY_HIDDEN])], dtype=np.float32)

    out = np.concatenate([w1.reshape(-1), b1, w2, b2])
    return [float(x) for x in out.tolist()]


class PlayoutTorchMLP(nn.Module):
    """Exact differentiable mirror of Rust `playout_policy::PlayoutMlp` (64 -> ReLU(64) -> 1)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(PLAYOUT_FEAT_DIM, PLAYOUT_HIDDEN)
        self.fc2 = nn.Linear(PLAYOUT_HIDDEN, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x))).squeeze(-1)

    def load_flat(self, flat: list[float] | np.ndarray) -> None:
        upgraded = upgrade_legacy_playout_weights(flat)
        arr = np.asarray(upgraded, dtype=np.float32)
        b1_off = PLAYOUT_HIDDEN * PLAYOUT_FEAT_DIM
        w2_off = b1_off + PLAYOUT_HIDDEN
        with torch.no_grad():
            self.fc1.weight.copy_(torch.from_numpy(arr[:b1_off].reshape(PLAYOUT_HIDDEN, PLAYOUT_FEAT_DIM)))
            self.fc1.bias.copy_(torch.from_numpy(arr[b1_off:w2_off]))
            self.fc2.weight.copy_(torch.from_numpy(arr[w2_off : w2_off + PLAYOUT_HIDDEN].reshape(1, PLAYOUT_HIDDEN)))
            self.fc2.bias.copy_(torch.tensor([float(arr[w2_off + PLAYOUT_HIDDEN])], dtype=torch.float32))

    def to_flat(self) -> list[float]:
        with torch.no_grad():
            vec = torch.cat([
                self.fc1.weight.detach().reshape(-1),
                self.fc1.bias.detach().reshape(-1),
                self.fc2.weight.detach().reshape(-1),
                self.fc2.bias.detach().reshape(-1),
            ])
        return [float(v) for v in vec.cpu().tolist()]


def _mask_u32_to_bits(mask_u32: int) -> np.ndarray:
    m = int(mask_u32) & 0xFFFFFFFF
    return np.array([(m >> b) & 1 for b in range(NNUE_RELIC_BITS)], dtype=np.float32)


def _collate_playout_batch(
    batch: list[tuple],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-candidate decision records into dense `[B, max_K, 64]` + sparse Mini-NNUE tensors."""
    max_k = max(item[0].shape[0] for item in batch)
    bsz = len(batch)
    feats = np.zeros((bsz, max_k, PLAYOUT_FEAT_DIM), dtype=np.float32)
    probs = np.zeros((bsz, max_k), dtype=np.float32)
    mask = np.zeros((bsz, max_k), dtype=np.float32)
    weights = np.empty(bsz, dtype=np.float32)
    card_ids = np.full((bsz, max_k), NNUE_CARD_VOCAB - 1, dtype=np.int64)
    mon_ids = np.zeros(bsz, dtype=np.int64)
    relic_bits = np.zeros((bsz, NNUE_RELIC_BITS), dtype=np.float32)
    for i, item in enumerate(batch):
        f_arr, p_arr, w = item[0], item[1], item[2]
        k = f_arr.shape[0]
        feats[i, :k] = f_arr
        probs[i, :k] = p_arr
        mask[i, :k] = 1.0
        weights[i] = float(w)
        if len(item) >= 6 and item[3] is not None:
            c_arr = item[3]
            card_ids[i, :k] = np.clip(c_arr[:k], 0, NNUE_CARD_VOCAB - 1)
            mon_ids[i] = min(max(0, int(item[4])), NNUE_MON_VOCAB - 1)
            relic_bits[i] = item[5]
    return (
        torch.from_numpy(feats),
        torch.from_numpy(probs),
        torch.from_numpy(mask),
        torch.from_numpy(weights),
        torch.from_numpy(card_ids),
        torch.from_numpy(mon_ids),
        torch.from_numpy(relic_bits),
    )


def _eval_playout_metrics(
    model: PlayoutTorchMLP,
    samples: list[tuple],
    batch_size: int = 256,
    nnue: PlayoutNnueTorch | None = None,
) -> tuple[float, float]:
    """Compute weighted mean CE loss and top-1 agreement on a decision list."""
    if not samples:
        return float("inf"), 0.0
    model.eval()
    if nnue is not None:
        nnue.eval()
    total_ce = 0.0
    total_w = 0.0
    top1_hits = 0.0
    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            chunk = samples[i : i + batch_size]
            feats, tgt, mask, w, card_ids, mon_ids, relic_bits = _collate_playout_batch(chunk)
            logits = model(feats)
            if nnue is not None:
                logits = logits + nnue(card_ids, mon_ids, relic_bits)
            logits = logits.masked_fill(mask < 0.5, -1e4)
            log_probs = F.log_softmax(logits, dim=-1)
            ce = -(tgt * log_probs).sum(dim=-1)
            total_ce += float((ce * w).sum().item())
            total_w += float(w.sum().item())
            pred_top = logits.argmax(dim=-1)
            tgt_top = tgt.argmax(dim=-1)
            top1_hits += float(((pred_top == tgt_top).float() * w).sum().item())
    denom = max(1e-8, total_w)
    return total_ce / denom, top1_hits / denom


class PlayoutCoEvolver:
    """Validation-gated online distiller that co-evolves Rust's MCTS playout MLP + Mini-NNUE residual."""

    def __init__(
        self,
        initial_weights: list[float] | None = None,
        max_samples: int = 12000,
        update_every: int = 512,
        min_samples: int = 256,
        seed: int = 42,
        nnue_enabled: bool = False,
        initial_nnue_weights: list[float] | None = None,
        initial_leaf_weights: list[float] | None = None,
    ) -> None:
        if initial_weights is None:
            import sts_rust_engine as E
            initial_weights = list(E.get_playout_weights())
        self.default_weights: list[float] = upgrade_legacy_playout_weights(initial_weights)
        self.active_weights: list[float] = list(self.default_weights)
        self.nnue_enabled: bool = bool(nnue_enabled)
        if initial_nnue_weights is not None and len(initial_nnue_weights) == PLAYOUT_NNUE_W_COUNT:
            self.active_nnue_weights: list[float] | None = [float(x) for x in initial_nnue_weights]
        else:
            self.active_nnue_weights = None
        if initial_leaf_weights is not None and len(initial_leaf_weights) == LEAF_VALUE_W_COUNT:
            self.active_leaf_weights: list[float] | None = [float(x) for x in initial_leaf_weights]
        else:
            self.active_leaf_weights = None
        self.version: int = 0
        self.update_every = max(1, int(update_every))
        self.min_samples = max(16, int(min_samples))
        self.last_update_done: int = 0
        self.accepted_updates: int = 0
        self.rejected_updates: int = 0
        self.leaf_accepted_updates: int = 0
        self.leaf_rejected_updates: int = 0
        self._rng = random.Random(int(seed))
        self._ingest_count = 0
        self._leaf_ingest_count = 0

        late_cap = int(max_samples * 0.70)
        early_cap = max(256, int(max_samples) - late_cap)
        self.train_late: deque[tuple] = deque(maxlen=late_cap)
        self.train_early: deque[tuple] = deque(maxlen=early_cap)
        self.val_set: deque[tuple] = deque(maxlen=max(512, int(max_samples * 0.20)))
        self.val_boss: deque[tuple] = deque(maxlen=max(256, int(max_samples * 0.15)))
        self.leaf_train: deque[tuple] = deque(maxlen=max(512, int(max_samples)))
        self.leaf_val: deque[tuple] = deque(maxlen=max(256, int(max_samples * 0.25)))

    def total_samples(self) -> int:
        return len(self.train_late) + len(self.train_early) + len(self.val_set) + len(self.val_boss)

    def add_leaf_samples(self, samples: list[dict[str, Any]]) -> int:
        """Ingest combat midpoint `(dense_32, mon_id, relic_mask) -> terminal_value` samples."""
        added = 0
        for s in samples:
            dense = np.asarray(s.get("dense"), dtype=np.float32).reshape(-1)
            tv = float(s.get("terminal_value", 0.0))
            if dense.shape != (LEAF_DENSE_DIM,) or not (np.all(np.isfinite(dense)) and np.isfinite(tv)):
                continue
            mid = min(max(0, int(s.get("mon_id", 0))), LEAF_MON_VOCAB - 1)
            rb = _mask_u32_to_bits(int(s.get("relic_mask", 0)))
            is_boss = bool(s.get("is_boss", False))
            is_elite = bool(s.get("is_elite", False))
            act = int(s.get("act", 1))
            weight = 3.0 if (act >= 3 and (is_boss or is_elite)) else (2.0 if (act >= 3 or is_boss or is_elite) else 1.0)
            rec = (dense.copy(), mid, rb, float(np.clip(tv, -1.0, 1.5)), float(weight))
            self._leaf_ingest_count += 1
            g_seed = s.get("game_seed")
            if g_seed is not None:
                is_val = (((int(g_seed) * 2654435761) >> 16) % 5) == 0
            else:
                is_val = (self._leaf_ingest_count % 5) == 0
            if is_val:
                self.leaf_val.append(rec)
            else:
                self.leaf_train.append(rec)
            added += 1
        return added

    def add_game_samples(self, samples: list[dict[str, Any]]) -> int:
        """Ingest filtered teacher playout candidate features & MCTS distributions from one game."""
        added = 0
        for s in samples:
            feats = np.asarray(s.get("feats"), dtype=np.float32)
            probs = np.asarray(s.get("target_probs"), dtype=np.float32)
            if feats.ndim != 2 or feats.shape[1] != PLAYOUT_FEAT_DIM or feats.shape[0] < 2:
                continue
            if probs.shape != (feats.shape[0],):
                continue
            if not (np.all(np.isfinite(feats)) and np.all(np.isfinite(probs))):
                continue
            p_sum = float(np.clip(probs, 0.0, 1.0).sum())
            if p_sum <= 1e-6:
                continue
            probs = np.clip(probs, 0.0, 1.0) / p_sum
            is_late = bool(s.get("is_late", False))
            is_boss = bool(s.get("is_boss", False))
            is_elite = bool(s.get("is_elite", False))
            act = int(s.get("act", 3 if is_late else 1))
            if (act >= 3 and (is_boss or is_elite)) or (is_late and is_boss):
                weight = 3.0
            elif act >= 3 or is_boss or is_elite:
                weight = 2.0
            elif is_late:
                weight = 1.4
            else:
                weight = 1.0
            c_ids_raw = s.get("card_ids")
            if c_ids_raw is not None and len(c_ids_raw) == feats.shape[0]:
                c_ids = np.asarray(c_ids_raw, dtype=np.int64)
                m_id = int(s.get("mon_id", 0))
                r_bits = _mask_u32_to_bits(int(s.get("relic_mask", 0)))
                rec: tuple = (feats.copy(), probs.astype(np.float32, copy=True), float(weight), c_ids, m_id, r_bits)
            else:
                rec = (feats.copy(), probs.astype(np.float32, copy=True), float(weight))

            self._ingest_count += 1
            g_seed = s.get("game_seed")
            if g_seed is not None:
                is_val = (((int(g_seed) * 2654435761) >> 16) % 5) == 0
            else:
                is_val = (self._ingest_count % 5) == 0
            if is_val:
                if is_boss or (act >= 3 and is_elite):
                    self.val_boss.append(rec)
                else:
                    self.val_set.append(rec)
            elif is_late or is_boss or act >= 3:
                self.train_late.append(rec)
            else:
                self.train_early.append(rec)
            added += 1
        return added

    def set_weights(
        self,
        weights: list[float],
        bump_version: bool = True,
        nnue_weights: list[float] | None | Any = _UNSET,
        leaf_value_weights: list[float] | None | Any = _UNSET,
    ) -> bool:
        """Validate, apply, and optionally push playout dense + Mini-NNUE + LeafValue weights to Rust engine.

        Explicit ``None`` for ``nnue_weights`` or ``leaf_value_weights`` clears the corresponding active
        weights and resets them in Rust; omitting an argument preserves the current slot.
        """
        try:
            upgraded = upgrade_legacy_playout_weights(weights)
        except ValueError:
            return False

        next_nnue = self.active_nnue_weights
        if nnue_weights is None:
            next_nnue = None
        elif nnue_weights is not _UNSET:
            try:
                n_arr = np.asarray(nnue_weights, dtype=np.float32).reshape(-1)
            except (TypeError, ValueError):
                return False
            if n_arr.size != PLAYOUT_NNUE_W_COUNT or not bool(np.all(np.isfinite(n_arr))):
                return False
            next_nnue = [float(x) for x in n_arr.tolist()]

        next_leaf = self.active_leaf_weights
        if leaf_value_weights is None:
            next_leaf = None
        elif leaf_value_weights is not _UNSET:
            try:
                l_arr = np.asarray(leaf_value_weights, dtype=np.float32).reshape(-1)
            except (TypeError, ValueError):
                return False
            if l_arr.size != LEAF_VALUE_W_COUNT or not bool(np.all(np.isfinite(l_arr))):
                return False
            next_leaf = [float(x) for x in l_arr.tolist()]

        self.active_weights = upgraded
        self.active_nnue_weights = next_nnue
        self.active_leaf_weights = next_leaf
        if bump_version:
            self.version += 1
        try:
            import sts_rust_engine as E
            if hasattr(E, "set_playout_nnue_weights"):
                E.set_playout_nnue_weights(self.active_weights, self.active_nnue_weights, self.active_leaf_weights)
            else:
                E.set_playout_weights(self.active_weights)
                if hasattr(E, "set_leaf_value_weights"):
                    E.set_leaf_value_weights(self.active_leaf_weights)
            if self.active_leaf_weights is None and hasattr(E, "set_leaf_value_weights"):
                E.set_leaf_value_weights(None)
        except Exception:
            pass
        return True

    def maybe_refresh_leaf_value(
        self,
        lr: float = 2e-3,
        epochs: int = 8,
        batch_size: int = 128,
        bump_version: bool = True,
    ) -> dict[str, Any] | None:
        """Validation-gated SmoothL1 fit of LeafValueNnueTorch on combat midpoint -> terminal_value."""
        train_pool = list(self.leaf_train)
        val_pool = list(self.leaf_val)
        min_tr = max(32, self.min_samples // 2)
        min_va = max(8, min_tr // 4)
        if len(train_pool) < min_tr or len(val_pool) < min_va:
            return None

        curr_model = LeafValueNnueTorch()
        if self.active_leaf_weights is not None:
            curr_model.load_flat(self.active_leaf_weights)
        else:
            curr_model.reset_zero_residual(seed=20261122 + int(self.version))
        curr_model.eval()
        val_loss_before = _eval_leaf_value_loss(curr_model, val_pool)

        cand = LeafValueNnueTorch()
        if self.active_leaf_weights is not None:
            cand.load_flat(self.active_leaf_weights)
        else:
            cand.reset_zero_residual(seed=20261122 + int(self.version))
        cand.train()
        opt = torch.optim.AdamW(cand.parameters(), lr=float(lr), weight_decay=2e-4)
        n_ep = max(1, int(epochs))
        best_state: tuple[list[float], float] | None = None
        for _ in range(n_ep):
            self._rng.shuffle(train_pool)
            for start in range(0, len(train_pool), batch_size):
                d, mid, rb, tgt, w = _collate_leaf_value_batch(train_pool[start : start + batch_size])
                w_norm = w / torch.clamp(w.mean(), min=1e-6)
                pred = cand(d, mid, rb)
                loss = (F.smooth_l1_loss(pred, tgt, reduction="none") * w_norm).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cand.parameters(), 2.0)
                opt.step()
            cand.eval()
            ep_w = cand.to_flat()
            if all(np.isfinite(ep_w)) and float(max(abs(v) for v in ep_w)) <= 12.0:
                ep_val = _eval_leaf_value_loss(cand, val_pool)
                if best_state is None or ep_val < best_state[1]:
                    best_state = (ep_w, float(ep_val))
            cand.train()

        if best_state is None:
            self.leaf_rejected_updates += 1
            return {
                "accepted": False,
                "reason": "nonfinite_or_exploded",
                "val_loss_before": float(val_loss_before),
                "val_loss_after": float("inf"),
                "n_train": len(train_pool),
                "n_val": len(val_pool),
            }
        new_w, val_loss_after = best_state
        accepted = val_loss_after <= val_loss_before - 1e-4
        if accepted:
            self.set_weights(self.active_weights, bump_version=bump_version, leaf_value_weights=new_w)
            self.leaf_accepted_updates += 1
            reason = "val_improved"
        else:
            self.leaf_rejected_updates += 1
            reason = "no_val_gain"
        return {
            "accepted": bool(accepted),
            "reason": reason,
            "val_loss_before": float(val_loss_before),
            "val_loss_after": float(val_loss_after),
            "n_train": len(train_pool),
            "n_val": len(val_pool),
        }

    def maybe_refresh(
        self,
        done_games: int,
        lr: float = 1.5e-3,
        epochs: int = 6,
        batch_size: int = 128,
        anchor_kl: float = 0.15,
        l2_default: float = 2e-4,
        force: bool = False,
    ) -> dict[str, Any] | None:
        """Run validation-gated KL-anchored optimization when enough fresh MCTS plies exist."""
        if not force and (int(done_games) - self.last_update_done) < self.update_every:
            return None
        train_pool = list(self.train_late) + list(self.train_early)
        boss_val = list(self.val_boss)
        val_pool = list(self.val_set) + boss_val
        if len(train_pool) < self.min_samples or len(val_pool) < max(8, self.min_samples // 4):
            leaf_res = self.maybe_refresh_leaf_value(lr=max(1e-3, float(lr)), batch_size=batch_size, bump_version=True)
            if leaf_res is not None:
                self.last_update_done = int(done_games)
                return {
                    "accepted": bool(leaf_res["accepted"]),
                    "reason": f"leaf_{leaf_res['reason']}",
                    "val_ce_before": 0.0,
                    "val_ce_after": 0.0,
                    "val_acc_before": 0.0,
                    "val_acc_after": 0.0,
                    "val_boss_ce_before": 0.0,
                    "val_boss_ce_after": 0.0,
                    "n_boss_val": 0,
                    "version": int(self.version),
                    "n_train": 0,
                    "n_val": 0,
                    "nnue_active": bool(self.active_nnue_weights is not None),
                    "leaf_val": leaf_res,
                }
            return None

        self.last_update_done = int(done_games)
        curr_model = PlayoutTorchMLP()
        curr_model.load_flat(self.active_weights)
        curr_model.eval()

        has_sparse_samples = any(len(x) >= 6 for x in train_pool)
        use_nnue = bool(self.nnue_enabled and has_sparse_samples)
        curr_nnue: PlayoutNnueTorch | None = None
        cand_nnue: PlayoutNnueTorch | None = None
        if use_nnue:
            if self.active_nnue_weights is not None:
                curr_nnue = PlayoutNnueTorch()
                curr_nnue.load_flat(self.active_nnue_weights)
                curr_nnue.eval()
            cand_nnue = PlayoutNnueTorch()
            if self.active_nnue_weights is not None:
                cand_nnue.load_flat(self.active_nnue_weights)
            else:
                cand_nnue.reset_zero_residual(seed=20261119 + int(self.version))
            cand_nnue.train()

        cand_model = PlayoutTorchMLP()
        cand_model.load_flat(self.active_weights)
        # Symmetry breaker: wake any zero-lifted hidden units (32..63 from legacy 1601->4225)
        # while keeping fc2.weight[h] == 0.0 so t=0 predictions stay bit-identical to curr_model.
        with torch.no_grad():
            w1_norms = cand_model.fc1.weight.abs().sum(dim=1)
            dead_mask = (w1_norms < 1e-8) & (cand_model.fc2.weight.squeeze(0).abs() < 1e-8)
            if bool(dead_mask.any()):
                gen = torch.Generator().manual_seed(20261119 + int(self.version))
                n_dead = int(dead_mask.sum().item())
                cand_model.fc1.weight[dead_mask] = (
                    torch.randn((n_dead, PLAYOUT_FEAT_DIM), generator=gen, dtype=torch.float32) * 0.10
                )
                cand_model.fc1.bias[dead_mask] = 0.05
        cand_model.train()

        default_vec = torch.tensor(self.default_weights, dtype=torch.float32)
        val_ce_before, val_acc_before = _eval_playout_metrics(curr_model, val_pool, nnue=curr_nnue)
        val_boss_ce_before, _ = (
            _eval_playout_metrics(curr_model, boss_val, nnue=curr_nnue)
            if len(boss_val) >= 16
            else (val_ce_before, val_acc_before)
        )

        params = list(cand_model.parameters()) + (list(cand_nnue.parameters()) if cand_nnue is not None else [])
        opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=1e-4)
        n_epochs = max(1, int(epochs))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=n_epochs, eta_min=float(lr) * 0.1,
        )
        best_ep_state: dict[str, Any] | None = None
        for _ in range(n_epochs):
            self._rng.shuffle(train_pool)
            for start in range(0, len(train_pool), batch_size):
                chunk = train_pool[start : start + batch_size]
                feats, tgt, mask, w, card_ids, mon_ids, relic_bits = _collate_playout_batch(chunk)
                w_norm = w / torch.clamp(w.mean(), min=1e-6)

                logits = cand_model(feats)
                if cand_nnue is not None:
                    logits = logits + cand_nnue(card_ids, mon_ids, relic_bits)
                logits = logits.masked_fill(mask < 0.5, -1e4)
                log_p = F.log_softmax(logits, dim=-1)
                ce = (-(tgt * log_p).sum(dim=-1) * w_norm).mean()

                with torch.no_grad():
                    ref_logits = curr_model(feats)
                    if curr_nnue is not None:
                        ref_logits = ref_logits + curr_nnue(card_ids, mon_ids, relic_bits)
                    ref_logits = ref_logits.masked_fill(mask < 0.5, -1e4)
                    ref_probs = F.softmax(ref_logits, dim=-1)
                kl = (
                    torch.sum(ref_probs * (torch.log(torch.clamp(ref_probs, min=1e-8)) - log_p), dim=-1)
                    * mask.max(dim=-1).values
                    * w_norm
                ).mean()

                flat_vec = torch.cat([
                    cand_model.fc1.weight.reshape(-1),
                    cand_model.fc1.bias.reshape(-1),
                    cand_model.fc2.weight.reshape(-1),
                    cand_model.fc2.bias.reshape(-1),
                ])
                anchor_reg = F.mse_loss(flat_vec, default_vec)
                nnue_reg = 0.0
                if cand_nnue is not None:
                    nnue_reg = 5e-4 * sum((p ** 2).mean() for p in cand_nnue.parameters())
                loss = ce + float(anchor_kl) * kl + float(l2_default) * anchor_reg + nnue_reg

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()

            sched.step()
            cand_model.eval()
            if cand_nnue is not None:
                cand_nnue.eval()
            ep_w = cand_model.to_flat()
            ep_nnue = cand_nnue.to_flat() if cand_nnue is not None else self.active_nnue_weights
            ep_max_abs = float(max(abs(v) for v in ep_w))
            ep_nnue_ok = (ep_nnue is None) or (all(np.isfinite(ep_nnue)) and float(max(abs(v) for v in ep_nnue)) <= 12.0)
            if all(np.isfinite(ep_w)) and ep_max_abs <= 12.0 and ep_nnue_ok:
                ep_ce, ep_acc = _eval_playout_metrics(cand_model, val_pool, nnue=cand_nnue)
                ep_boss_ce, _ = (
                    _eval_playout_metrics(cand_model, boss_val, nnue=cand_nnue)
                    if len(boss_val) >= 16
                    else (ep_ce, ep_acc)
                )
                ep_boss_ok = (len(boss_val) < 16) or (ep_boss_ce <= val_boss_ce_before + 0.008)
                if ep_boss_ok and (best_ep_state is None or float(ep_ce) < float(best_ep_state["val_ce"])):
                    best_ep_state = {
                        "weights": ep_w,
                        "nnue": ep_nnue,
                        "val_ce": float(ep_ce),
                        "val_acc": float(ep_acc),
                        "boss_ce": float(ep_boss_ce),
                    }
            cand_model.train()
            if cand_nnue is not None:
                cand_nnue.train()

        if best_ep_state is not None:
            new_weights = best_ep_state["weights"]
            new_nnue = best_ep_state["nnue"]
            val_ce_after = float(best_ep_state["val_ce"])
            val_acc_after = float(best_ep_state["val_acc"])
            val_boss_ce_after = float(best_ep_state["boss_ce"])
            boss_ok = True
        else:
            cand_model.eval()
            if cand_nnue is not None:
                cand_nnue.eval()
            new_weights = cand_model.to_flat()
            new_nnue = cand_nnue.to_flat() if cand_nnue is not None else self.active_nnue_weights
            max_abs_w = float(max(abs(v) for v in new_weights))
            nnue_ok = (new_nnue is None) or (all(np.isfinite(new_nnue)) and float(max(abs(v) for v in new_nnue)) <= 12.0)
            if not all(np.isfinite(new_weights)) or max_abs_w > 12.0 or not nnue_ok:
                self.rejected_updates += 1
                return {
                    "accepted": False,
                    "reason": "nonfinite_or_exploded",
                    "val_ce_before": val_ce_before,
                    "val_ce_after": float("inf"),
                    "val_acc_before": val_acc_before,
                    "val_acc_after": val_acc_before,
                    "version": self.version,
                    "n_train": len(train_pool),
                    "n_val": len(val_pool),
                    "nnue_active": bool(cand_nnue is not None),
                }

            val_ce_after, val_acc_after = _eval_playout_metrics(cand_model, val_pool, nnue=cand_nnue)
            val_boss_ce_after, _ = (
                _eval_playout_metrics(cand_model, boss_val, nnue=cand_nnue)
                if len(boss_val) >= 16
                else (val_ce_after, val_acc_after)
            )
            boss_ok = (len(boss_val) < 16) or (val_boss_ce_after <= val_boss_ce_before + 0.008)
        accepted = (val_ce_after <= val_ce_before - 1e-5) and (val_acc_after >= val_acc_before - 0.02) and boss_ok
        if accepted:
            self.set_weights(new_weights, bump_version=True, nnue_weights=new_nnue)
            self.accepted_updates += 1
            reason = "val_improved"
        else:
            self.rejected_updates += 1
            reason = "boss_val_regressed" if not boss_ok else "no_val_gain"
        leaf_res = self.maybe_refresh_leaf_value(
            lr=max(1e-3, float(lr)), batch_size=batch_size, bump_version=(not accepted),
        )
        leaf_accepted = bool(leaf_res and leaf_res.get("accepted"))
        return {
            "accepted": bool(accepted or leaf_accepted),
            "reason": reason if accepted or not leaf_accepted else f"leaf_{leaf_res['reason']}",
            "val_ce_before": float(val_ce_before),
            "val_ce_after": float(val_ce_after),
            "val_acc_before": float(val_acc_before),
            "val_acc_after": float(val_acc_after),
            "val_boss_ce_before": float(val_boss_ce_before),
            "val_boss_ce_after": float(val_boss_ce_after),
            "n_boss_val": len(boss_val),
            "version": int(self.version),
            "n_train": len(train_pool),
            "n_val": len(val_pool),
            "nnue_active": bool(self.active_nnue_weights is not None),
            "leaf_val": leaf_res,
        }

    def export_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": int(self.version),
            "accepted_updates": int(self.accepted_updates),
            "weights": list(self.active_weights),
        }
        if self.active_nnue_weights is not None:
            payload["nnue_weights"] = list(self.active_nnue_weights)
        if self.active_leaf_weights is not None:
            payload["leaf_value_weights"] = list(self.active_leaf_weights)
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    def state_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "weights": list(self.active_weights),
            "version": int(self.version),
            "last_update_done": int(self.last_update_done),
            "accepted_updates": int(self.accepted_updates),
            "rejected_updates": int(self.rejected_updates),
            "leaf_accepted_updates": int(self.leaf_accepted_updates),
            "leaf_rejected_updates": int(self.leaf_rejected_updates),
        }
        if self.active_nnue_weights is not None:
            out["nnue_weights"] = list(self.active_nnue_weights)
        if self.active_leaf_weights is not None:
            out["leaf_value_weights"] = list(self.active_leaf_weights)
        return out

    def load_state_dict(self, state: dict[str, Any] | None) -> bool:
        if not isinstance(state, dict):
            return False
        w = state.get("weights")
        if not isinstance(w, (list, tuple)) or len(w) not in (PLAYOUT_W_COUNT, PLAYOUT_LEGACY_W_COUNT):
            return False
        nw_raw = state.get("nnue_weights")
        nw = [float(x) for x in nw_raw] if isinstance(nw_raw, (list, tuple)) and len(nw_raw) == PLAYOUT_NNUE_W_COUNT else None
        lw_raw = state.get("leaf_value_weights")
        lw = [float(x) for x in lw_raw] if isinstance(lw_raw, (list, tuple)) and len(lw_raw) == LEAF_VALUE_W_COUNT else None
        ok = self.set_weights([float(x) for x in w], bump_version=False, nnue_weights=nw, leaf_value_weights=lw)
        if not ok:
            return False
        self.version = int(state.get("version", self.version))
        self.last_update_done = int(state.get("last_update_done", 0))
        self.accepted_updates = int(state.get("accepted_updates", 0))
        self.rejected_updates = int(state.get("rejected_updates", 0))
        self.leaf_accepted_updates = int(state.get("leaf_accepted_updates", 0))
        self.leaf_rejected_updates = int(state.get("leaf_rejected_updates", 0))
        return True
