"""Decision-kind exploration tables, choice-level uniformization, behavior log-probs, and uniform-KL helpers."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

DECISION_NAME_TO_ID: dict[str, int] = {
    "combat": 0,
    "map": 1,
    "campfire": 2,
    "shop": 3,
    "event": 4,
    "card_reward": 5,
    "treasure": 6,
    "boss_relic": 7,
    "combat_select": 8,
    "deck_select": 9,
    "neow": 10,
    "deck_remove": 11,
    **{str(i): i for i in range(12)},
}


def parse_kind_float_table(
    spec: str,
    *,
    n_decisions: int = 12,
    max_val: float = 1.0,
    strict_lt_max: bool = False,
) -> np.ndarray:
    """Parse `'kind:val,...'` into a `(n_decisions,)` float32 array with strict bounds validation."""
    n_dec = int(n_decisions)
    if n_dec <= 0:
        raise ValueError(f"n_decisions must be > 0, got {n_decisions}")
    out = np.zeros((n_dec,), dtype=np.float32)
    text = str(spec or "").strip()
    if not text:
        return out
    for raw_part in text.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Expected 'kind:value' entry, got {part!r}")
        raw_key, raw_val = part.split(":", 1)
        key = raw_key.strip().lower()
        if key not in DECISION_NAME_TO_ID:
            raise ValueError(f"Unknown decision kind {raw_key.strip()!r}")
        idx = int(DECISION_NAME_TO_ID[key])
        if idx < 0 or idx >= n_dec:
            raise ValueError(f"Decision kind {key!r} (id={idx}) out of range [0, {n_dec})")
        try:
            val = float(raw_val.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid float value for {key!r}: {raw_val.strip()!r}") from exc
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value for {key!r}: {val}")
        if val < 0.0:
            raise ValueError(f"Negative value for {key!r}: {val}")
        if strict_lt_max:
            if val >= float(max_val):
                raise ValueError(f"Value for {key!r} must be < {max_val}, got {val}")
        else:
            if val > float(max_val):
                raise ValueError(f"Value for {key!r} must be <= {max_val}, got {val}")
        out[idx] = float(val)
    return out


def compute_choice_uniform_probs(
    cand_mask: torch.Tensor,
    cand_refs: torch.Tensor,
    cand_feats: torch.Tensor,
    decision_type: torch.Tensor,
) -> torch.Tensor:
    """Compute choice-level uniform distribution `u_choice` over the 76-action space (Fixes C6 & H6)."""
    valid = cand_mask >= 0.5
    valid_f = valid.float()
    b_sz, n_cands = valid.shape
    col_i32 = torch.arange(n_cands, device=valid.device, dtype=torch.int32).unsqueeze(0).expand(b_sz, n_cands)

    # Combat (dec == 0): group card plays targeting different enemies by hand slot ref_a in [0, 35].
    ref_a = cand_refs[:, :, 1].to(torch.int32)
    gid_combat = torch.where((ref_a >= 0) & (ref_a < 36), ref_a.clamp(0, 35), 36 + col_i32)

    # Deck select/remove (dec in {9, 11}): O(B*C) sort-run grouping of duplicate (ref_c, upgraded) keys.
    key = (cand_refs[:, :, 3].to(torch.int32) + 1).clamp(min=0) * 2 + (cand_feats[:, :, 1] >= 0.5).to(torch.int32)
    key_clean = torch.where(valid, key, -1 - col_i32)
    sk, order = torch.sort(key_clean, dim=-1)
    is_new = torch.cat(
        [
            torch.ones((b_sz, 1), device=valid.device, dtype=torch.int32),
            (sk[:, 1:] != sk[:, :-1]).to(torch.int32),
        ],
        dim=-1,
    )
    run_id = is_new.cumsum(dim=-1, dtype=torch.int32) - 1
    gid_deck = torch.zeros_like(run_id).scatter(1, order, run_id) + 36
    del key, key_clean, sk, order, is_new, run_id

    # Other macro decisions: each valid candidate slot forms its own group.
    gid_other = 36 + col_i32

    dec = decision_type.view(b_sz, 1)
    is_comb0 = dec == 0
    is_deck = (dec == 9) | (dec == 11)
    gid = torch.where(is_comb0, gid_combat, torch.where(is_deck, gid_deck, gid_other)).clamp(0, 111).long()
    del gid_combat, gid_deck, gid_other, col_i32

    group_cnt = valid_f.new_zeros((b_sz, 112)).scatter_add_(1, gid, valid_f)
    own_cnt = group_cnt.gather(1, gid).clamp(min=1.0)
    n_groups = (group_cnt > 0.5).float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    return valid_f / (own_cnt * n_groups)


def behavior_log_probs_all(
    logits_f: torch.Tensor,
    valid_mask: torch.Tensor,
    u_choice: torch.Tensor | None,
    decision_type: torch.Tensor,
    explore_table_t: torch.Tensor | None,
    combat_temp_t: torch.Tensor | None,
) -> torch.Tensor:
    """Compute branchless behavior log-probs combining combat temperature & macro uniform mixing (Fixes C5 & M1)."""
    base_lp = F.log_softmax(logits_f, dim=-1)
    dec_l = decision_type.long()
    is_combat = (dec_l == 0) | (dec_l == 8)

    if combat_temp_t is not None:
        t_logits = torch.where(valid_mask, logits_f / combat_temp_t, torch.full_like(logits_f, -1e9))
        comb_lp = F.log_softmax(t_logits, dim=-1)
        beh_lp = torch.where(is_combat.unsqueeze(-1), comb_lp, base_lp)
    else:
        beh_lp = base_lp

    if explore_table_t is not None and u_choice is not None:
        eps = explore_table_t[dec_l.clamp(0, 11)] * (~is_combat).float()
        eps_e = eps.unsqueeze(-1)
        log_1m = torch.log((1.0 - eps_e).clamp(min=1e-12))
        log_eps = torch.log(eps_e.clamp(min=1e-12))
        log_u = torch.where(valid_mask, torch.log(u_choice.clamp(min=1e-12)), torch.full_like(u_choice, -1e9))
        mix_lp = torch.logaddexp(beh_lp + log_1m, log_u + log_eps)
        beh_lp = torch.where((eps_e > 0.0) & valid_mask, mix_lp, beh_lp)

    return beh_lp


def uniform_kl_loss_per(
    log_probs_all: torch.Tensor,
    valid_mask: torch.Tensor,
    u_choice: torch.Tensor,
) -> torch.Tensor:
    """Compute sanitized per-sample `KL(u_choice || pi)` over valid candidates (Fix C6)."""
    safe_logp = torch.where(valid_mask, log_probs_all, torch.zeros_like(log_probs_all))
    safe_log_u = torch.where(valid_mask, torch.log(u_choice.clamp(min=1e-12)), torch.zeros_like(u_choice))
    return (u_choice * (safe_log_u - safe_logp)).sum(dim=-1).clamp(min=0.0)
