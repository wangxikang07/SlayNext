"""Macro-decision Scorer Network (Arm G Architecture) with Card & Relic Synergy Modeling & Critic.

Lightweight candidate-scoring policy network (~152k parameters) for all out-of-combat
decisions: map pathfinding, card rewards/skips, campfire choices, shop purchases, and events.

Architecture:
  Policy (MacroScorer):
    Input:  Global Observation (412 or 420 dim) ⊕ Candidate Descriptor (368 dim) = 780 or 788 dim
    Components:
      1. Base MLP: Linear(input_dim, 128) -> ReLU -> Linear(128, 128) -> ReLU -> Linear(128, 1)
      2. Residual Card, Relic & Context Synergy Layer:
         - Deck embedding: Linear(220, 32) from obs[14:234]
         - Relic embedding: Linear(178, 32) from obs[234:412] + LayerNorm(32)
         - Macro context embedding: Linear(12, 32) from obs[0:4] and obs[412:420] + LayerNorm(32)
         - Candidate card embedding: Linear(256, 32) from desc[5:261] (input[obs_dim+5 : obs_dim+261])
         - Bilinear Interaction: cat([e_cand, e_deck, e_cand * e_deck, e_relic, e_cand * e_relic, e_ctx, e_cand * e_ctx]) -> MLP -> score
         - Gated by is_card flag (identically 0 for non-card actions)
      3. Residual Candidate Relic x Master Deck Synergy Layer:
         - Candidate relic embedding: Linear(178, 32, bias=False) from desc[5:183] (input[obs_dim+5 : obs_dim+183])
         - Bilinear Interaction: cat([e_relic_cand, e_deck, e_relic_cand * e_deck]) -> MLP -> score
         - Gated by is_relic flag (identically 0 for non-relic actions)
    Output: Scalar score for the candidate. Softmax over legal candidates gives the action probability.

  Critic (MacroCritic):
    Input:  Global Observation (412 or 420 dim)
    Hidden: Linear(obs_dim, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Linear(64, 1)
    Output: Scalar state-value V(s) for GAE advantage estimation.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn

from slay_next.models.hl_gauss import HLGaussValueHead

# How the 220-slot deck histogram reaches the scorer.  The shipped default is one
# Linear(220, 32); measured on 1182 distinct real decks its 32-dim output has a
# stable rank of 3.11 while the input itself has 6.34 (tools/deck_repr_rank.py), so
# the policy separates decks along about three directions.  "mlp" is the
# pre-registered experiment in docs/plans/2026-10-31-deck-representation.md: same
# inputs and outputs, two layers and a LayerNorm in between, and it must reach an
# activation stable rank of at least 5.0 before anyone looks at floors.
DECK_EMBED_MODES = ("linear", "mlp", "tokens")
DECK_EMBED_HIDDEN = 128
DECK_TOKEN_DIM = 64


def deck_embed_mode() -> str:
    """Reads STS_DECK_EMBED, defaulting to the shipped structure.

    An unknown value falls back to "linear" rather than raising: this switch sits
    in the hot path of every worker process, and a typo must not take a run down.
    """
    raw = str(os.environ.get("STS_DECK_EMBED", "linear")).strip().lower()
    return raw if raw in DECK_EMBED_MODES else "linear"


class DeckSetEncoder(nn.Module):
    """220/280 counts -> one vector without flattening the deck into a fixed basis.

    The input is a histogram (card id -> count). Every occupied slot is a token
    (learned slot embedding + a projection of its log1p count) and pooling uses
    one or multiple learned attention queries plus masked max-pooling over active slots.
    """

    def __init__(
        self,
        embed_dim: int,
        n_slots: int = 220,
        hidden: int = DECK_TOKEN_DIM,
        n_queries: int = 1,
    ):
        super().__init__()
        self.n_slots = int(n_slots)
        self.hidden = int(hidden)
        self.n_queries = max(1, int(n_queries))
        self.slot = nn.Parameter(torch.zeros(self.n_slots, self.hidden))
        nn.init.normal_(self.slot, std=0.10)
        self.count_proj = nn.Linear(1, self.hidden)
        if self.n_queries == 1:
            self.query = nn.Parameter(torch.zeros(self.hidden))
        else:
            self.query = nn.Parameter(torch.zeros(self.n_queries, self.hidden))
        nn.init.normal_(self.query, std=0.10)
        self.norm = nn.LayerNorm(self.hidden)
        self.out = nn.Linear((self.n_queries + 1) * self.hidden, embed_dim, bias=False)
        nn.init.orthogonal_(self.out.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        counts = x.clamp_min(0.0)
        tok = self.slot.unsqueeze(0) + self.count_proj(torch.log1p(counts).unsqueeze(-1))
        tok = self.norm(tok)
        # Use float arithmetic rather than boolean torch.where so ONNX opset 11
        # exports without bool Where(9), which ONNX Runtime CPU rejects at load time.
        mask_f = (counts > 0.0).to(counts.dtype)
        any_active = mask_f.sum(dim=1, keepdim=True).clamp_max(1.0)
        eff_mask = mask_f + (1.0 - any_active)
        eff_3d = eff_mask.unsqueeze(-1)
        if self.n_queries == 1:
            scores = (tok * self.query).sum(-1) * eff_mask - 1e4 * (1.0 - eff_mask)
            attn = torch.softmax(scores, dim=1)
            pooled = (attn.unsqueeze(-1) * tok).sum(dim=1)
        else:
            scores = torch.matmul(tok, self.query.t()) * eff_3d - 1e4 * (1.0 - eff_3d)
            attn = torch.softmax(scores, dim=1)
            pooled = torch.bmm(attn.transpose(1, 2), tok).reshape(x.shape[0], self.n_queries * self.hidden)
        tok_masked = tok * eff_3d - 1e4 * (1.0 - eff_3d)
        mx = tok_masked.max(dim=1).values * any_active
        return self.out(torch.cat([pooled, mx], dim=-1))


def compute_deck_vicreg_loss(
    e_deck: torch.Tensor,
    var_target: float = 1.0,
    var_weight: float = 1.0,
    cov_weight: float = 0.25,
) -> torch.Tensor:
    """VICReg variance + correlation anti-collapse penalty on deck embeddings [N, D]."""
    if e_deck.dim() != 2 or e_deck.shape[0] < 2:
        return torch.zeros((), dtype=e_deck.dtype, device=e_deck.device)
    z = e_deck - e_deck.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    # Keep variance bounded both below and above so 1 axis cannot absorb total variance.
    var_loss = (
        torch.relu(var_target - std).mean()
        + 0.5 * torch.relu(std - 1.25 * var_target).mean()
    )
    cov = (z.T @ z) / float(max(1, e_deck.shape[0] - 1))
    off_diag = cov - torch.diag(torch.diag(cov))
    z_norm = z / std.unsqueeze(0)
    corr = (z_norm.T @ z_norm) / float(max(1, e_deck.shape[0] - 1))
    off_corr = corr - torch.diag(torch.diag(corr))
    dim_f = float(max(1, e_deck.shape[1]))
    cov_loss = (off_diag ** 2).sum() / dim_f + 2.0 * (off_corr ** 2).sum() / dim_f
    return var_weight * var_loss + cov_weight * cov_loss


def build_deck_embed(
    embed_dim: int,
    mode: str | None = None,
    n_slots: int = 220,
    n_queries: int = 1,
) -> nn.Module:
    """The deck encoder itself. Every branch takes n_slots floats and returns embed_dim."""
    mode = mode or deck_embed_mode()
    if mode == "tokens":
        return DeckSetEncoder(embed_dim, n_slots=n_slots, n_queries=n_queries)
    if mode == "mlp":
        return nn.Sequential(
            nn.Linear(n_slots, DECK_EMBED_HIDDEN),
            nn.GELU(),
            nn.LayerNorm(DECK_EMBED_HIDDEN),
            nn.Linear(DECK_EMBED_HIDDEN, embed_dim, bias=False),
        )
    return nn.Linear(n_slots, embed_dim, bias=False)


SURFACE_HEAD_NAMES = (
    "card_pick",
    "purge",
    "upgrade",
    "campfire_macro",
    "shop_misc",
    "map",
    "event_relic",
)


def _expand_linear_rows(v: torch.Tensor, target_rows: int, zero_new: bool = True, init_std: float = 0.01) -> torch.Tensor:
    old_rows = int(v.shape[0])
    if old_rows == target_rows:
        return v.clone()
    out = torch.zeros((target_rows, v.shape[1]), dtype=v.dtype, device=v.device)
    copy_r = min(old_rows, target_rows)
    out[:copy_r] = v[:copy_r]
    if target_rows > old_rows and not zero_new:
        nn.init.normal_(out[old_rows:], std=init_std)
    return out


def _expand_layernorm_tiled(
    w_embed: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    target_e: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tile embed rows [W; W] and zero new LN scale/bias so mean/var & output match 100% at t=0."""
    src_e = int(w_embed.shape[0])
    if src_e == target_e:
        return w_embed.clone(), gamma.clone(), beta.clone()
    if target_e > src_e and target_e % src_e == 0:
        reps = target_e // src_e
        new_w = w_embed.repeat(reps, 1)
        new_g = torch.zeros(target_e, dtype=gamma.dtype, device=gamma.device)
        new_b = torch.zeros(target_e, dtype=beta.dtype, device=beta.device)
        new_g[:src_e] = gamma
        new_b[:src_e] = beta
        return new_w, new_g, new_b
    new_w = _expand_linear_rows(w_embed, target_e, zero_new=True)
    new_g = torch.zeros(target_e, dtype=gamma.dtype, device=gamma.device)
    new_b = torch.zeros(target_e, dtype=beta.dtype, device=beta.device)
    copy_n = min(src_e, target_e)
    new_g[:copy_n] = gamma[:copy_n]
    new_b[:copy_n] = beta[:copy_n]
    return new_w, new_g, new_b


def _remap_block_linear_w0(
    v: torch.Tensor,
    trunk_cols: int,
    n_blocks: int,
    src_e: int,
    tgt_e: int,
    target_out_rows: int | None = None,
    init_std: float = 0.01,
) -> torch.Tensor:
    """Expand Linear over [trunk?, b_0(e), b_1(e), ...] preserving t=0 activation identically."""
    out_r = int(target_out_rows if target_out_rows is not None else v.shape[0])
    in_c = trunk_cols + n_blocks * tgt_e
    if v.shape == (out_r, in_c) and src_e == tgt_e:
        return v.clone()
    new_w = torch.zeros((out_r, in_c), dtype=v.dtype, device=v.device)
    copy_r = min(int(v.shape[0]), out_r)
    if trunk_cols > 0:
        copy_t = min(trunk_cols, int(v.shape[1]))
        new_w[:copy_r, :copy_t] = v[:copy_r, :copy_t]
    src_blocks = max(0, (int(v.shape[1]) - trunk_cols) // max(1, src_e))
    copy_e = min(src_e, tgt_e)
    for b in range(min(n_blocks, src_blocks)):
        s_off = trunk_cols + b * src_e
        d_off = trunk_cols + b * tgt_e
        new_w[:copy_r, d_off : d_off + copy_e] = v[:copy_r, s_off : s_off + copy_e]
        if tgt_e > copy_e and init_std > 0.0:
            nn.init.normal_(new_w[:copy_r, d_off + copy_e : d_off + tgt_e], std=init_std)
    if out_r > copy_r and init_std > 0.0:
        nn.init.normal_(new_w[copy_r:, :], std=init_std)
    return new_w


def graft_scorer_state_dict(
    sd: dict,
    target_obs_dim: int = 423,
    embed_dim: int = 32,
    target_aux_dim: int = 4,
    deck_mode: str | None = None,
    target_desc_dim: int | None = None,
    target_deck_queries: int | None = None,
) -> dict:
    """Adapts and grafts a MacroScorer state_dict cleanly across obs dims, embed_dim, queries, and surface_res."""
    is_ep6 = target_obs_dim >= 491
    if deck_mode is None:
        if "deck_embed.slot" in sd:
            deck_mode = "tokens"
        elif "deck_embed.0.weight" in sd:
            deck_mode = "mlp"
        elif is_ep6 and "STS_DECK_EMBED" not in os.environ:
            deck_mode = "tokens"
        else:
            deck_mode = "linear"
    desc_dim = target_desc_dim if target_desc_dim is not None else (369 if is_ep6 else 368)
    target_input_dim = target_obs_dim + desc_dim
    n_deck_slots = 280 if is_ep6 else 220

    src_e = int(sd["cand_embed.weight"].shape[0]) if isinstance(sd.get("cand_embed.weight"), torch.Tensor) else int(embed_dim)
    if isinstance(sd.get("deck_embed.query"), torch.Tensor):
        q_t = sd["deck_embed.query"]
        src_q = 1 if q_t.dim() == 1 else max(1, int(q_t.shape[0]))
    else:
        src_q = 1
    tgt_q = max(1, int(target_deck_queries)) if target_deck_queries is not None else src_q
    embed_dim = int(embed_dim)

    new_sd = {}
    for k, v in sd.items():
        if is_ep6 and k.startswith("boss_head."):
            # Epoch 6 drops the noisy boss_head auxiliary task from MacroScorer
            continue
        if k == "net.0.weight":
            out_features, in_features = v.shape
            if in_features in (780, 788, 791) and target_input_dim == 860:
                new_w = torch.zeros((out_features, 860), dtype=v.dtype, device=v.device)
                new_w[:, 0:234] = v[:, 0:234]
                if in_features == 780:
                    new_w[:, 294:472] = v[:, 234:412]
                    new_w[:, 491:859] = v[:, 412:780]
                elif in_features == 788:
                    new_w[:, 294:472] = v[:, 234:412]
                    new_w[:, 472:480] = v[:, 412:420]
                    new_w[:, 491:859] = v[:, 420:788]
                else:
                    new_w[:, 294:472] = v[:, 234:412]
                    new_w[:, 472:483] = v[:, 412:423]
                    new_w[:, 491:859] = v[:, 423:791]
                new_sd[k] = new_w
            elif in_features == 788 and target_obs_dim == 423:
                new_w = torch.zeros((out_features, 791), dtype=v.dtype, device=v.device)
                new_w[:, 0:420] = v[:, 0:420]
                new_w[:, 420:423] = 0.0
                new_w[:, 423:791] = v[:, 420:788]
                new_sd[k] = new_w
            elif in_features == 780 and target_obs_dim == 423:
                new_w = torch.zeros((out_features, 791), dtype=v.dtype, device=v.device)
                new_w[:, 0:412] = v[:, 0:412]
                new_w[:, 412:423] = 0.0
                new_w[:, 423:791] = v[:, 412:780]
                new_sd[k] = new_w
            elif in_features == 780 and target_obs_dim == 420:
                new_w = torch.zeros((out_features, 788), dtype=v.dtype, device=v.device)
                new_w[:, 0:412] = v[:, 0:412]
                new_w[:, 412:420] = 0.0
                new_w[:, 420:788] = v[:, 412:780]
                new_sd[k] = new_w
            elif in_features == 791 and target_obs_dim == 420:
                new_w = torch.zeros((out_features, 788), dtype=v.dtype, device=v.device)
                new_w[:, 0:420] = v[:, 0:420]
                new_w[:, 420:788] = v[:, 423:791]
                new_sd[k] = new_w
            elif in_features == 788 and target_obs_dim == 412:
                new_w = torch.zeros((out_features, 780), dtype=v.dtype, device=v.device)
                new_w[:, 0:412] = v[:, 0:412]
                new_w[:, 412:780] = v[:, 420:788]
                new_sd[k] = new_w
            elif in_features == 791 and target_obs_dim == 412:
                new_w = torch.zeros((out_features, 780), dtype=v.dtype, device=v.device)
                new_w[:, 0:412] = v[:, 0:412]
                new_w[:, 412:780] = v[:, 423:791]
                new_sd[k] = new_w
            else:
                new_sd[k] = v.clone() if isinstance(v, torch.Tensor) else v
        elif k == "cand_embed.weight" and is_ep6 and isinstance(v, torch.Tensor) and v.shape[1] == 256:
            new_w = torch.zeros((v.shape[0], 257), dtype=v.dtype, device=v.device)
            new_w[:, :256] = v
            new_sd[k] = _expand_linear_rows(new_w, embed_dim, zero_new=True)
        elif k == "relic_cand_embed.weight" and isinstance(v, torch.Tensor) and v.shape[1] == 178:
            new_w = torch.zeros((v.shape[0], 179), dtype=v.dtype, device=v.device)
            new_w[:, :178] = v
            new_sd[k] = _expand_linear_rows(new_w, embed_dim, zero_new=True)
        elif k == "context_embed.weight" and is_ep6 and isinstance(v, torch.Tensor) and v.shape[1] == 12:
            new_w = torch.zeros((v.shape[0], 23), dtype=v.dtype, device=v.device)
            new_w[:, :12] = v
            new_sd[k] = new_w
        elif k == "synergy_mlp.0.weight" and v.shape[1] in (src_e * 3, src_e * 5, src_e * 7, embed_dim * 3, embed_dim * 5, embed_dim * 7):
            new_sd[k] = _remap_block_linear_w0(v, trunk_cols=0, n_blocks=7, src_e=src_e, tgt_e=embed_dim, target_out_rows=embed_dim, init_std=0.01)
        elif k == "synergy_mlp.0.bias" and isinstance(v, torch.Tensor) and v.shape[0] != embed_dim:
            new_b = torch.zeros(embed_dim, dtype=v.dtype, device=v.device)
            copy_n = min(int(v.shape[0]), embed_dim)
            new_b[:copy_n] = v[:copy_n]
            new_sd[k] = new_b
        elif k == "synergy_mlp.2.weight" and isinstance(v, torch.Tensor) and v.shape[1] != embed_dim:
            new_w = torch.zeros((v.shape[0], embed_dim), dtype=v.dtype, device=v.device)
            copy_n = min(int(v.shape[1]), embed_dim)
            new_w[:, :copy_n] = v[:, :copy_n]
            new_sd[k] = new_w
        elif (not is_ep6) and k == "boss_head.2.weight" and isinstance(v, torch.Tensor) and v.shape[0] != target_aux_dim:
            if v.shape[0] < target_aux_dim:
                new_w = torch.zeros((target_aux_dim, v.shape[1]), dtype=v.dtype, device=v.device)
                new_w[: v.shape[0]] = v
                new_sd[k] = new_w
            else:
                new_sd[k] = v[:target_aux_dim].clone()
        elif (not is_ep6) and k == "boss_head.2.bias" and isinstance(v, torch.Tensor) and v.shape[0] != target_aux_dim:
            if v.shape[0] < target_aux_dim:
                new_b = torch.zeros((target_aux_dim,), dtype=v.dtype, device=v.device)
                new_b[: v.shape[0]] = v
                new_sd[k] = new_b
            else:
                new_sd[k] = v[:target_aux_dim].clone()
        else:
            new_sd[k] = v.clone() if isinstance(v, torch.Tensor) else v

    # Zero-disruption embed_dim expansion for vector projections and norms
    if src_e != embed_dim:
        for _k in ("cand_embed.weight", "relic_cand_embed.weight", "potion_cand_embed.weight", "camp_opt_embed.weight", "camp_keys_embed.weight", "camp_vit_embed.weight"):
            if _k in new_sd and isinstance(new_sd[_k], torch.Tensor) and new_sd[_k].shape[0] != embed_dim:
                new_sd[_k] = _expand_linear_rows(new_sd[_k], embed_dim, zero_new=True)
        for _emb_k, _ln_pref in (("relic_embed.weight", "relic_norm"), ("context_embed.weight", "context_norm")):
            if (
                _emb_k in new_sd
                and f"{_ln_pref}.weight" in new_sd
                and f"{_ln_pref}.bias" in new_sd
                and new_sd[_emb_k].shape[0] == src_e
            ):
                nw, ng, nb = _expand_layernorm_tiled(
                    new_sd[_emb_k], new_sd[f"{_ln_pref}.weight"], new_sd[f"{_ln_pref}.bias"], embed_dim,
                )
                new_sd[_emb_k] = nw
                new_sd[f"{_ln_pref}.weight"] = ng
                new_sd[f"{_ln_pref}.bias"] = nb
        if "relic_synergy_mlp.0.weight" in new_sd and new_sd["relic_synergy_mlp.0.weight"].shape != (embed_dim, embed_dim * 3):
            new_sd["relic_synergy_mlp.0.weight"] = _remap_block_linear_w0(
                new_sd["relic_synergy_mlp.0.weight"], 0, 3, src_e, embed_dim, embed_dim, init_std=0.01,
            )
        if "relic_synergy_mlp.0.bias" in new_sd and new_sd["relic_synergy_mlp.0.bias"].shape[0] != embed_dim:
            nb = torch.zeros(embed_dim, dtype=new_sd["relic_synergy_mlp.0.bias"].dtype, device=new_sd["relic_synergy_mlp.0.bias"].device)
            cn = min(int(new_sd["relic_synergy_mlp.0.bias"].shape[0]), embed_dim)
            nb[:cn] = new_sd["relic_synergy_mlp.0.bias"][:cn]
            new_sd["relic_synergy_mlp.0.bias"] = nb
        if "relic_synergy_mlp.2.weight" in new_sd and new_sd["relic_synergy_mlp.2.weight"].shape[1] != embed_dim:
            old_w = new_sd["relic_synergy_mlp.2.weight"]
            nw = torch.zeros((old_w.shape[0], embed_dim), dtype=old_w.dtype, device=old_w.device)
            cn = min(int(old_w.shape[1]), embed_dim)
            nw[:, :cn] = old_w[:, :cn]
            new_sd["relic_synergy_mlp.2.weight"] = nw
        if "camp_key_cross.0.weight" in new_sd and new_sd["camp_key_cross.0.weight"].shape != (embed_dim, embed_dim * 6):
            new_sd["camp_key_cross.0.weight"] = _remap_block_linear_w0(
                new_sd["camp_key_cross.0.weight"], 0, 6, src_e, embed_dim, embed_dim, init_std=1e-3,
            )
        if "camp_key_cross.0.bias" in new_sd and new_sd["camp_key_cross.0.bias"].shape[0] != embed_dim:
            nb = torch.zeros(embed_dim, dtype=new_sd["camp_key_cross.0.bias"].dtype, device=new_sd["camp_key_cross.0.bias"].device)
            cn = min(int(new_sd["camp_key_cross.0.bias"].shape[0]), embed_dim)
            nb[:cn] = new_sd["camp_key_cross.0.bias"][:cn]
            new_sd["camp_key_cross.0.bias"] = nb
        if "camp_key_cross.2.weight" in new_sd and new_sd["camp_key_cross.2.weight"].shape[1] != embed_dim:
            old_w = new_sd["camp_key_cross.2.weight"]
            nw = torch.zeros((old_w.shape[0], embed_dim), dtype=old_w.dtype, device=old_w.device)
            cn = min(int(old_w.shape[1]), embed_dim)
            nw[:, :cn] = old_w[:, :cn]
            new_sd["camp_key_cross.2.weight"] = nw

    ref_param = next((v for v in new_sd.values() if isinstance(v, torch.Tensor)), None)
    device = ref_param.device if ref_param is not None else "cpu"
    dtype = ref_param.dtype if ref_param is not None else torch.float32

    if deck_mode == "tokens":
        new_sd.pop("deck_embed.weight", None)
        _fresh = {
            "deck_embed." + k: v
            for k, v in build_deck_embed(embed_dim, mode="tokens", n_slots=n_deck_slots, n_queries=tgt_q).state_dict().items()
        }
        for _k, _v in _fresh.items():
            if _k not in new_sd:
                new_sd[_k] = _v.to(device=device, dtype=dtype)
                continue
            cur = new_sd[_k]
            if not isinstance(cur, torch.Tensor) or cur.shape == _v.shape:
                continue
            if _k == "deck_embed.slot" and cur.shape[0] == 220 and n_deck_slots == 280:
                expanded = _v.to(device=device, dtype=dtype).clone()
                expanded[:220] = cur.to(device=device, dtype=dtype)
                new_sd[_k] = expanded
            elif _k == "deck_embed.query":
                new_q = _v.to(device=device, dtype=dtype).clone()
                cur_d = cur.to(device=device, dtype=dtype)
                if cur_d.dim() == 1 and new_q.dim() == 2:
                    new_q[0] = cur_d
                elif cur_d.dim() == 2 and new_q.dim() == 1:
                    new_q.copy_(cur_d[0])
                elif cur_d.dim() == 2 and new_q.dim() == 2:
                    cq = min(int(cur_d.shape[0]), int(new_q.shape[0]))
                    new_q[:cq] = cur_d[:cq]
                new_sd[_k] = new_q
            elif _k == "deck_embed.out.weight":
                cur_d = cur.to(device=device, dtype=dtype)
                h_tok = max(1, int(cur_d.shape[1]) // (src_q + 1))
                new_out = torch.zeros_like(_v, device=device, dtype=dtype)
                cr = min(int(cur_d.shape[0]), int(new_out.shape[0]))
                cq = min(src_q, tgt_q)
                new_out[:cr, : cq * h_tok] = cur_d[:cr, : cq * h_tok]
                new_out[:cr, -h_tok:] = cur_d[:cr, -h_tok:]
                new_sd[_k] = new_out
            else:
                new_sd[_k] = _v.to(device=device, dtype=dtype)
        for _k in [_k for _k in new_sd if _k.startswith("deck_embed.") and _k not in _fresh]:
            new_sd.pop(_k, None)
    elif deck_mode == "mlp":
        new_sd.pop("deck_embed.weight", None)
        if "deck_embed.0.weight" not in new_sd or new_sd["deck_embed.0.weight"].shape[1] != n_deck_slots:
            _w = torch.empty((DECK_EMBED_HIDDEN, n_deck_slots), dtype=dtype, device=device)
            nn.init.normal_(_w, std=0.01)
            if "deck_embed.0.weight" in new_sd and new_sd["deck_embed.0.weight"].shape[1] == 220 and n_deck_slots == 280:
                _w[:, :220] = new_sd["deck_embed.0.weight"]
            new_sd["deck_embed.0.weight"] = _w
        if "deck_embed.0.bias" not in new_sd:
            new_sd["deck_embed.0.bias"] = torch.zeros(DECK_EMBED_HIDDEN, dtype=dtype, device=device)
        if "deck_embed.2.weight" not in new_sd:
            new_sd["deck_embed.2.weight"] = torch.ones(DECK_EMBED_HIDDEN, dtype=dtype, device=device)
        if "deck_embed.2.bias" not in new_sd:
            new_sd["deck_embed.2.bias"] = torch.zeros(DECK_EMBED_HIDDEN, dtype=dtype, device=device)
        if "deck_embed.3.weight" not in new_sd:
            _w = torch.empty((embed_dim, DECK_EMBED_HIDDEN), dtype=dtype, device=device)
            nn.init.normal_(_w, std=0.01)
            new_sd["deck_embed.3.weight"] = _w
        elif new_sd["deck_embed.3.weight"].shape[0] != embed_dim:
            new_sd["deck_embed.3.weight"] = _expand_linear_rows(new_sd["deck_embed.3.weight"], embed_dim, zero_new=True)
    else:
        for _k in [k for k in new_sd if k.startswith("deck_embed.") and k != "deck_embed.weight"]:
            new_sd.pop(_k, None)
        if "deck_embed.weight" not in new_sd or new_sd["deck_embed.weight"].shape != (embed_dim, n_deck_slots):
            deck_w = torch.zeros((embed_dim, n_deck_slots), dtype=dtype, device=device)
            if "deck_embed.weight" not in new_sd:
                nn.init.normal_(deck_w, std=0.01)
            else:
                old_dw = new_sd["deck_embed.weight"]
                cr = min(int(old_dw.shape[0]), embed_dim)
                cc = min(int(old_dw.shape[1]), n_deck_slots)
                deck_w[:cr, :cc] = old_dw[:cr, :cc]
            new_sd["deck_embed.weight"] = deck_w

    cand_in = 257 if desc_dim >= 369 else 256
    if "cand_embed.weight" not in new_sd:
        cand_w = torch.empty((embed_dim, cand_in), dtype=dtype, device=device)
        nn.init.normal_(cand_w, std=0.01)
        new_sd["cand_embed.weight"] = cand_w

    if "relic_embed.weight" not in new_sd:
        relic_w = torch.empty((embed_dim, 178), dtype=dtype, device=device)
        nn.init.normal_(relic_w, std=0.01)
        new_sd["relic_embed.weight"] = relic_w

    if "relic_norm.weight" not in new_sd:
        new_sd["relic_norm.weight"] = torch.ones(embed_dim, dtype=dtype, device=device)

    if "relic_norm.bias" not in new_sd:
        new_sd["relic_norm.bias"] = torch.zeros(embed_dim, dtype=dtype, device=device)

    ctx_in = 23 if is_ep6 else 12
    if "context_embed.weight" not in new_sd:
        ctx_w = torch.empty((embed_dim, ctx_in), dtype=dtype, device=device)
        nn.init.normal_(ctx_w, std=0.01)
        new_sd["context_embed.weight"] = ctx_w

    if "context_norm.weight" not in new_sd:
        new_sd["context_norm.weight"] = torch.ones(embed_dim, dtype=dtype, device=device)

    if "context_norm.bias" not in new_sd:
        new_sd["context_norm.bias"] = torch.zeros(embed_dim, dtype=dtype, device=device)

    if "synergy_mlp.0.weight" not in new_sd:
        new_sd["synergy_mlp.0.weight"] = torch.zeros((embed_dim, embed_dim * 7), dtype=dtype, device=device)

    if "synergy_mlp.0.bias" not in new_sd:
        new_sd["synergy_mlp.0.bias"] = torch.zeros(embed_dim, dtype=dtype, device=device)

    if "synergy_mlp.2.weight" not in new_sd:
        new_sd["synergy_mlp.2.weight"] = torch.zeros((1, embed_dim), dtype=dtype, device=device)

    if "synergy_mlp.2.bias" not in new_sd:
        new_sd["synergy_mlp.2.bias"] = torch.zeros(1, dtype=dtype, device=device)

    if "relic_cand_embed.weight" not in new_sd:
        relic_cand_w = torch.zeros((embed_dim, 179), dtype=dtype, device=device)
        nn.init.normal_(relic_cand_w[:, :178], std=0.01)
        new_sd["relic_cand_embed.weight"] = relic_cand_w

    if "potion_cand_embed.weight" not in new_sd:
        new_sd["potion_cand_embed.weight"] = torch.zeros((embed_dim, 29), dtype=dtype, device=device)

    if "relic_synergy_mlp.0.weight" not in new_sd:
        relic_syn_w0 = torch.empty((embed_dim, embed_dim * 3), dtype=dtype, device=device)
        nn.init.normal_(relic_syn_w0, std=0.01)
        new_sd["relic_synergy_mlp.0.weight"] = relic_syn_w0

    if "relic_synergy_mlp.0.bias" not in new_sd:
        new_sd["relic_synergy_mlp.0.bias"] = torch.zeros(embed_dim, dtype=dtype, device=device)

    if "relic_synergy_mlp.2.weight" not in new_sd:
        new_sd["relic_synergy_mlp.2.weight"] = torch.zeros((1, embed_dim), dtype=dtype, device=device)

    if "relic_synergy_mlp.2.bias" not in new_sd:
        new_sd["relic_synergy_mlp.2.bias"] = torch.zeros(1, dtype=dtype, device=device)

    if not is_ep6:
        if "boss_head.0.weight" not in new_sd:
            boss_w0 = torch.empty((32, 128), dtype=dtype, device=device)
            nn.init.normal_(boss_w0, std=0.01)
            new_sd["boss_head.0.weight"] = boss_w0
        if "boss_head.0.bias" not in new_sd:
            new_sd["boss_head.0.bias"] = torch.zeros(32, dtype=dtype, device=device)
        if "boss_head.2.weight" not in new_sd:
            boss_w2 = torch.empty((target_aux_dim, 32), dtype=dtype, device=device)
            nn.init.normal_(boss_w2, std=0.01)
            new_sd["boss_head.2.weight"] = boss_w2
        if "boss_head.2.bias" not in new_sd:
            new_sd["boss_head.2.bias"] = torch.zeros(target_aux_dim, dtype=dtype, device=device)
    else:
        head_specs = {
            "head_card_pick": (7, 64),
            "head_purge": (5, 64),
            "head_upgrade": (5, 64),
            "head_campfire_macro": (3, 48),
            "head_shop_misc": (5, 64),
            "head_map": (3, 48),
            "head_event_relic": (5, 64),
        }
        trunk_d = int(new_sd["net.2.weight"].shape[0]) if isinstance(new_sd.get("net.2.weight"), torch.Tensor) else 128
        for h_name, (n_blocks, hid_d) in head_specs.items():
            in_d = trunk_d + embed_dim * n_blocks
            w0_k = f"{h_name}.0.weight"
            if w0_k not in new_sd:
                _w0 = torch.empty((hid_d, in_d), dtype=dtype, device=device)
                nn.init.normal_(_w0, std=0.01)
                new_sd[w0_k] = _w0
            elif new_sd[w0_k].shape != (hid_d, in_d):
                new_sd[w0_k] = _remap_block_linear_w0(new_sd[w0_k], trunk_d, n_blocks, src_e, embed_dim, hid_d, init_std=0.01)
            if f"{h_name}.0.bias" not in new_sd:
                new_sd[f"{h_name}.0.bias"] = torch.zeros(hid_d, dtype=dtype, device=device)
            if f"{h_name}.2.weight" not in new_sd:
                _w2 = torch.empty((1, hid_d), dtype=dtype, device=device)
                nn.init.normal_(_w2, std=0.01)
                new_sd[f"{h_name}.2.weight"] = _w2
            if f"{h_name}.2.bias" not in new_sd:
                new_sd[f"{h_name}.2.bias"] = torch.zeros(1, dtype=dtype, device=device)

        # Only seed decoupled surface_res readouts from net.4 for legacy single-head checkpoints;
        # Epoch-6 multi-head checkpoints leave net.4 untrained random noise and would inject >1.0 score drift.
        is_legacy_single_head = not isinstance(sd.get("head_card_pick.2.weight"), torch.Tensor)
        has_base_w = is_legacy_single_head and isinstance(new_sd.get("net.4.weight"), torch.Tensor) and new_sd["net.4.weight"].shape == (1, trunk_d)
        has_base_b = is_legacy_single_head and isinstance(new_sd.get("net.4.bias"), torch.Tensor) and new_sd["net.4.bias"].shape == (1,)
        for s_name in SURFACE_HEAD_NAMES:
            sw_k = f"surface_res.{s_name}.weight"
            sb_k = f"surface_res.{s_name}.bias"
            if sw_k not in new_sd:
                new_sd[sw_k] = (
                    new_sd["net.4.weight"].to(device=device, dtype=dtype).clone()
                    if has_base_w
                    else torch.zeros((1, trunk_d), dtype=dtype, device=device)
                )
            if sb_k not in new_sd:
                new_sd[sb_k] = (
                    new_sd["net.4.bias"].to(device=device, dtype=dtype).clone()
                    if has_base_b
                    else torch.zeros((1,), dtype=dtype, device=device)
                )

    for _k, _shape in (
        ("camp_opt_embed.weight", (embed_dim, 7)),
        ("camp_keys_embed.weight", (embed_dim, 3)),
        ("camp_vit_embed.weight", (embed_dim, 3)),
    ):
        if _k not in new_sd:
            _w = torch.empty(_shape, dtype=dtype, device=device)
            nn.init.normal_(_w, std=0.01)
            new_sd[_k] = _w
    if "camp_key_cross.0.weight" not in new_sd:
        _w = torch.empty((embed_dim, embed_dim * 6), dtype=dtype, device=device)
        nn.init.normal_(_w, std=1e-3)
        new_sd["camp_key_cross.0.weight"] = _w
    if "camp_key_cross.0.bias" not in new_sd:
        new_sd["camp_key_cross.0.bias"] = torch.zeros(embed_dim, dtype=dtype, device=device)
    if "camp_key_cross.2.weight" not in new_sd:
        new_sd["camp_key_cross.2.weight"] = torch.zeros((1, embed_dim), dtype=dtype, device=device)
    if "camp_key_cross.2.bias" not in new_sd:
        new_sd["camp_key_cross.2.bias"] = torch.zeros(1, dtype=dtype, device=device)

    if is_ep6:
        _aux_in = embed_dim * 3
        if "aux_survival_head.0.weight" not in new_sd or new_sd["aux_survival_head.0.weight"].shape != (64, _aux_in):
            _aw0 = torch.empty((64, _aux_in), dtype=dtype, device=device)
            nn.init.normal_(_aw0, std=0.02)
            new_sd["aux_survival_head.0.weight"] = _aw0
        if "aux_survival_head.0.bias" not in new_sd or new_sd["aux_survival_head.0.bias"].shape != (64,):
            new_sd["aux_survival_head.0.bias"] = torch.zeros(64, dtype=dtype, device=device)
        if "aux_survival_head.2.weight" not in new_sd or new_sd["aux_survival_head.2.weight"].shape != (5, 64):
            _aw2 = torch.empty((5, 64), dtype=dtype, device=device)
            nn.init.normal_(_aw2, std=0.01)
            new_sd["aux_survival_head.2.weight"] = _aw2
        if "aux_survival_head.2.bias" not in new_sd or new_sd["aux_survival_head.2.bias"].shape != (5,):
            new_sd["aux_survival_head.2.bias"] = torch.zeros(5, dtype=dtype, device=device)

    return new_sd


def graft_critic_state_dict(
    sd: dict,
    target_obs_dim: int = 423,
    target_aux_dim: int = 4,
) -> dict:
    """Adapts and grafts a MacroCritic state_dict to the target observation dimension and aux head."""
    new_sd = {}
    for k, v in sd.items():
        if k == "net.0.weight":
            out_features, in_features = v.shape
            if in_features in (412, 420, 423) and target_obs_dim == 491:
                new_cw = torch.zeros((out_features, 491), dtype=v.dtype, device=v.device)
                new_cw[:, 0:234] = v[:, 0:234]
                new_cw[:, 294:472] = v[:, 234:412]
                if in_features >= 420:
                    new_cw[:, 472:480] = v[:, 412:420]
                if in_features >= 423:
                    new_cw[:, 480:483] = v[:, 420:423]
                new_sd[k] = new_cw
            elif in_features == 420 and target_obs_dim == 423:
                new_cw = torch.zeros((out_features, 423), dtype=v.dtype, device=v.device)
                new_cw[:, 0:420] = v[:, 0:420]
                new_cw[:, 420:423] = 0.0
                new_sd[k] = new_cw
            elif in_features == 412 and target_obs_dim == 423:
                new_cw = torch.zeros((out_features, 423), dtype=v.dtype, device=v.device)
                new_cw[:, 0:412] = v[:, 0:412]
                new_cw[:, 412:423] = 0.0
                new_sd[k] = new_cw
            elif in_features == 412 and target_obs_dim == 420:
                new_cw = torch.zeros((out_features, 420), dtype=v.dtype, device=v.device)
                new_cw[:, 0:412] = v[:, 0:412]
                new_cw[:, 412:420] = 0.0
                new_sd[k] = new_cw
            elif in_features == 423 and target_obs_dim == 420:
                new_cw = torch.zeros((out_features, 420), dtype=v.dtype, device=v.device)
                new_cw[:, 0:420] = v[:, 0:420]
                new_sd[k] = new_cw
            elif in_features == 420 and target_obs_dim == 412:
                new_cw = torch.zeros((out_features, 412), dtype=v.dtype, device=v.device)
                new_cw[:, 0:412] = v[:, 0:412]
                new_sd[k] = new_cw
            elif in_features == 423 and target_obs_dim == 412:
                new_cw = torch.zeros((out_features, 412), dtype=v.dtype, device=v.device)
                new_cw[:, 0:412] = v[:, 0:412]
                new_sd[k] = new_cw
            else:
                new_sd[k] = v.clone() if isinstance(v, torch.Tensor) else v
        elif k == "boss_head.2.weight" and isinstance(v, torch.Tensor) and v.shape[0] != target_aux_dim:
            if v.shape[0] < target_aux_dim:
                new_w = torch.zeros((target_aux_dim, v.shape[1]), dtype=v.dtype, device=v.device)
                new_w[: v.shape[0]] = v
                new_sd[k] = new_w
            else:
                new_sd[k] = v[:target_aux_dim].clone()
        elif k == "boss_head.2.bias" and isinstance(v, torch.Tensor) and v.shape[0] != target_aux_dim:
            if v.shape[0] < target_aux_dim:
                new_b = torch.zeros((target_aux_dim,), dtype=v.dtype, device=v.device)
                new_b[: v.shape[0]] = v
                new_sd[k] = new_b
            else:
                new_sd[k] = v[:target_aux_dim].clone()
        else:
            new_sd[k] = v.clone() if isinstance(v, torch.Tensor) else v

    ref_param = next((v for v in new_sd.values() if isinstance(v, torch.Tensor)), None)
    device = ref_param.device if ref_param is not None else "cpu"
    dtype = ref_param.dtype if ref_param is not None else torch.float32

    # Auxiliary Boss Survival Head & Epoch-6 Factorized Residual initialization for legacy checkpoints
    if "boss_head.0.weight" not in new_sd:
        boss_w0 = torch.empty((32, 64), dtype=dtype, device=device)
        nn.init.normal_(boss_w0, std=0.01)
        new_sd["boss_head.0.weight"] = boss_w0
    if "boss_head.0.bias" not in new_sd:
        new_sd["boss_head.0.bias"] = torch.zeros(32, dtype=dtype, device=device)
    if "boss_head.2.weight" not in new_sd:
        boss_w2 = torch.empty((target_aux_dim, 32), dtype=dtype, device=device)
        nn.init.normal_(boss_w2, std=0.01)
        new_sd["boss_head.2.weight"] = boss_w2
    if "boss_head.2.bias" not in new_sd:
        new_sd["boss_head.2.bias"] = torch.zeros(target_aux_dim, dtype=dtype, device=device)

    _fresh_c = MacroCritic(obs_dim=target_obs_dim, aux_dim=target_aux_dim).state_dict()
    if target_obs_dim >= 491:
        for _fk, _fv in _fresh_c.items():
            if _fk.startswith("factor_") and (
                _fk not in new_sd or (isinstance(new_sd[_fk], torch.Tensor) and new_sd[_fk].shape != _fv.shape)
            ):
                new_sd[_fk] = _fv.to(device=device, dtype=dtype).clone()
    else:
        for _fk in [k for k in new_sd if k.startswith("factor_")]:
            new_sd.pop(_fk, None)
    hl_mismatch = False
    for _hk, _hv in _fresh_c.items():
        if _hk.startswith("hl_head.") and (
            _hk not in new_sd
            or not isinstance(new_sd[_hk], torch.Tensor)
            or new_sd[_hk].shape != _hv.shape
        ):
            hl_mismatch = True
            break
    if not hl_mismatch and "hl_head.bin_centers" in new_sd and "hl_head.bin_centers" in _fresh_c:
        try:
            old_c = new_sd["hl_head.bin_centers"].detach().cpu().float()
            new_c = _fresh_c["hl_head.bin_centers"].detach().cpu().float()
            if old_c.shape != new_c.shape or float((old_c - new_c).abs().max().item()) > 1e-3:
                hl_mismatch = True
        except Exception:
            hl_mismatch = True
    for _hk, _hv in _fresh_c.items():
        if (_hk.startswith("hl_head.") or _hk == "hl_res_scale") and (
            hl_mismatch
            or _hk not in new_sd
            or (isinstance(new_sd[_hk], torch.Tensor) and new_sd[_hk].shape != _hv.shape)
        ):
            new_sd[_hk] = _hv.to(device=device, dtype=dtype).clone()

    return new_sd


class MacroScorer(nn.Module):
    def __init__(
        self,
        obs_dim: int = 491,
        desc_dim: int = 369,
        input_dim: int | None = None,
        arch: tuple[int, ...] = (128, 128),
        embed_dim: int | None = None,
        aux_dim: int = 4,
        deck_mode: str | None = None,
        deck_queries: int | None = None,
    ):
        super().__init__()
        if input_dim is not None:
            self.input_dim = input_dim
            if input_dim == 860:
                self.obs_dim = 491
                self.desc_dim = 369
            elif input_dim == 791:
                self.obs_dim = 423
                self.desc_dim = 368
            elif input_dim == 788:
                self.obs_dim = 420
                self.desc_dim = 368
            elif input_dim == 780:
                self.obs_dim = 412
                self.desc_dim = 368
            else:
                self.obs_dim = obs_dim
                self.desc_dim = desc_dim
        elif obs_dim in (860, 791, 788, 780):
            # Defensive guard: caller passed total input_dim positionally (e.g. MacroScorer(860))
            self.input_dim = obs_dim
            if obs_dim == 860:
                self.obs_dim = 491
                self.desc_dim = 369
            else:
                self.obs_dim = 423 if obs_dim == 791 else (420 if obs_dim == 788 else 412)
                self.desc_dim = 368
        else:
            self.obs_dim = obs_dim
            self.desc_dim = desc_dim
            self.input_dim = obs_dim + desc_dim

        self.is_multihead = self.obs_dim >= 491
        embed_dim = int(embed_dim) if embed_dim is not None else (64 if self.is_multihead else 32)
        deck_queries = max(1, int(deck_queries)) if deck_queries is not None else (4 if self.is_multihead else 1)
        self.embed_dim = embed_dim
        self.deck_queries = deck_queries
        self.aux_dim = aux_dim
        self.deck_slots = 280 if self.is_multihead else 220
        self.relic_start = 294 if self.is_multihead else 234
        self.stats_start = 472 if self.is_multihead else 412
        self.key_start = 480 if self.is_multihead else 420
        self.role_start = 483 if self.is_multihead else None
        self.ctx_in_dim = 23 if self.is_multihead else 12
        self.cand_in_dim = 257 if self.desc_dim >= 369 else 256

        # Base Trunk MLP (outputs scalar base residual on legacy; [B, 128] trunk feature on Epoch 6)
        layers = []
        prev = self.input_dim
        for h in arch:
            layers.extend([nn.Linear(prev, h), nn.ReLU()])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

        if deck_mode is not None and deck_mode in DECK_EMBED_MODES:
            eff_deck_mode = deck_mode
        elif self.is_multihead and "STS_DECK_EMBED" not in os.environ:
            eff_deck_mode = "tokens"
        else:
            eff_deck_mode = deck_embed_mode()
        self.deck_embed_mode = eff_deck_mode
        self.deck_embed = build_deck_embed(
            embed_dim, mode=eff_deck_mode, n_slots=self.deck_slots, n_queries=self.deck_queries,
        )
        self.cand_embed = nn.Linear(self.cand_in_dim, embed_dim, bias=False)
        self.relic_embed = nn.Linear(178, embed_dim, bias=False)
        self.relic_norm = nn.LayerNorm(embed_dim)

        self.context_embed = nn.Linear(self.ctx_in_dim, embed_dim, bias=False)
        self.context_norm = nn.LayerNorm(embed_dim)

        self.synergy_mlp = nn.Sequential(
            nn.Linear(embed_dim * 7, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )
        nn.init.normal_(self.synergy_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.synergy_mlp[-1].bias)
        nn.init.zeros_(self.synergy_mlp[0].weight[:, embed_dim * 3 :])

        # Residual Candidate Relic & Potion x Master Deck Synergy Modeling:
        self.relic_cand_embed = nn.Linear(179, embed_dim, bias=False)
        nn.init.normal_(self.relic_cand_embed.weight, std=0.01)
        with torch.no_grad():
            self.relic_cand_embed.weight[:, 178:].zero_()

        self.potion_cand_embed = nn.Linear(29, embed_dim, bias=False)
        nn.init.zeros_(self.potion_cand_embed.weight)

        self.relic_synergy_mlp = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )
        nn.init.normal_(self.relic_synergy_mlp[0].weight, std=0.01)
        nn.init.zeros_(self.relic_synergy_mlp[0].bias)
        nn.init.normal_(self.relic_synergy_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.relic_synergy_mlp[-1].bias)

        if self.is_multihead:
            # Epoch 6: remove noisy policy boss_head and route through 7 specialized task-surface heads
            trunk_dim = arch[-1]
            self.head_card_pick = nn.Sequential(nn.Linear(trunk_dim + embed_dim * 7, 64), nn.ReLU(), nn.Linear(64, 1))
            self.head_purge = nn.Sequential(nn.Linear(trunk_dim + embed_dim * 5, 64), nn.ReLU(), nn.Linear(64, 1))
            self.head_upgrade = nn.Sequential(nn.Linear(trunk_dim + embed_dim * 5, 64), nn.ReLU(), nn.Linear(64, 1))
            self.head_campfire_macro = nn.Sequential(nn.Linear(trunk_dim + embed_dim * 3, 48), nn.ReLU(), nn.Linear(48, 1))
            self.head_shop_misc = nn.Sequential(nn.Linear(trunk_dim + embed_dim * 5, 64), nn.ReLU(), nn.Linear(64, 1))
            self.head_map = nn.Sequential(nn.Linear(trunk_dim + embed_dim * 3, 48), nn.ReLU(), nn.Linear(48, 1))
            self.head_event_relic = nn.Sequential(nn.Linear(trunk_dim + embed_dim * 5, 64), nn.ReLU(), nn.Linear(64, 1))
            for h_mod in (
                self.head_card_pick, self.head_purge, self.head_upgrade,
                self.head_campfire_macro, self.head_shop_misc, self.head_map, self.head_event_relic,
            ):
                nn.init.normal_(h_mod[0].weight, std=0.02)
                nn.init.zeros_(h_mod[0].bias)
                nn.init.normal_(h_mod[-1].weight, std=0.01)
                nn.init.zeros_(h_mod[-1].bias)
            # Decoupled linear trunk readouts prevent scale shifts on Card Pick from drifting Campfire/Map
            self.surface_res = nn.ModuleDict({
                name: nn.Linear(trunk_dim, 1) for name in SURFACE_HEAD_NAMES
            })
            for _sr in self.surface_res.values():
                nn.init.normal_(_sr.weight, std=0.01)
                nn.init.zeros_(_sr.bias)
            # Training-only auxiliary head over [e_deck, e_relic, e_ctx] -> [act1, act2, act3, heart, floor/55.0]
            # Deliberately omitted from forward() so ONNX contract (860 -> 1) stays identical.
            self.aux_survival_head = nn.Sequential(
                nn.Linear(embed_dim * 3, 64),
                nn.ReLU(),
                nn.Linear(64, 5),
            )
            nn.init.normal_(self.aux_survival_head[0].weight, std=0.02)
            nn.init.zeros_(self.aux_survival_head[0].bias)
            nn.init.normal_(self.aux_survival_head[-1].weight, std=0.01)
            nn.init.zeros_(self.aux_survival_head[-1].bias)
        else:
            # Legacy compatibility (<491)
            self.boss_head = nn.Sequential(
                nn.Linear(arch[0], 32),
                nn.ReLU(),
                nn.Linear(32, aux_dim),
            )
            nn.init.normal_(self.boss_head[0].weight, std=0.01)
            nn.init.zeros_(self.boss_head[0].bias)
            nn.init.normal_(self.boss_head[-1].weight, std=0.01)
            nn.init.zeros_(self.boss_head[-1].bias)

        self.camp_opt_embed = nn.Linear(7, embed_dim, bias=False)
        self.camp_keys_embed = nn.Linear(3, embed_dim, bias=False)
        self.camp_vit_embed = nn.Linear(3, embed_dim, bias=False)
        nn.init.normal_(self.camp_opt_embed.weight, std=0.01)
        nn.init.normal_(self.camp_keys_embed.weight, std=0.01)
        nn.init.normal_(self.camp_vit_embed.weight, std=0.01)
        self.camp_key_cross = nn.Sequential(
            nn.Linear(embed_dim * 6, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )
        nn.init.normal_(self.camp_key_cross[0].weight, std=1e-3)
        nn.init.zeros_(self.camp_key_cross[0].bias)
        # Zero-init the output layer => the whole head is exactly 0 at t=0.
        nn.init.zeros_(self.camp_key_cross[-1].weight)
        nn.init.zeros_(self.camp_key_cross[-1].bias)

    def encode_deck(self, x: torch.Tensor) -> torch.Tensor:
        """Encode the deck count vector [14 : 14 + deck_slots] from obs or full input."""
        is_1d = x.dim() == 1
        if is_1d:
            x = x.unsqueeze(0)
        deck = x[:, 14 : 14 + self.deck_slots]
        out = self.deck_embed(deck)
        return out.squeeze(0) if is_1d else out

    def _compute_obs_embeddings(self, obs_u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute global obs-only embeddings `(e_deck, e_relic, e_ctx, w0_obs_plus_bias)` once per decision."""
        deck = obs_u[:, 14 : 14 + self.deck_slots]
        relic = obs_u[:, self.relic_start : self.relic_start + 178]
        e_deck = self.deck_embed(deck)
        has_relic = (relic.sum(dim=-1, keepdim=True) > 0.5).to(obs_u.dtype)
        e_relic = self.relic_norm(self.relic_embed(relic)) * has_relic
        if self.is_multihead:
            u_ctx = torch.cat([obs_u[:, 0:4], obs_u[:, self.stats_start : self.stats_start + 19]], dim=-1)
        elif self.obs_dim >= 420:
            u_ctx = torch.cat([obs_u[:, 0:4], obs_u[:, 412:420]], dim=-1)
        else:
            u_ctx = torch.cat([obs_u[:, 0:4], torch.zeros((obs_u.shape[0], 8), dtype=obs_u.dtype, device=obs_u.device)], dim=-1)
        e_ctx = self.context_norm(self.context_embed(u_ctx))
        w0 = self.net[0].weight
        obs_h0 = torch.nn.functional.linear(obs_u, w0[:, : self.obs_dim], self.net[0].bias)
        return e_deck, e_relic, e_ctx, obs_h0

    def _compute_desc_embeddings(self, desc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute candidate-descriptor embeddings `(e_cand, e_relic_cand, e_potion_cand, desc_h0)`."""
        cand_bits = desc[:, 5:261]
        if self.cand_in_dim == 257:
            cand_in = torch.cat([cand_bits, desc[:, 368:369]], dim=-1)
        else:
            cand_in = cand_bits
        e_cand = self.cand_embed(cand_in)
        e_relic_cand = self.relic_cand_embed(desc[:, 5 : 5 + 179])
        e_potion_cand = self.potion_cand_embed(desc[:, 5 : 5 + 29])
        w0 = self.net[0].weight
        desc_h0 = torch.nn.functional.linear(desc, w0[:, self.obs_dim :])
        return e_cand, e_relic_cand, e_potion_cand, desc_h0

    def _eval_multihead(
        self,
        trunk_feat: torch.Tensor,
        desc: torch.Tensor,
        e_deck: torch.Tensor,
        e_relic: torch.Tensor,
        e_ctx: torch.Tensor,
        e_cand: torch.Tensor,
        e_relic_cand: torch.Tensor,
        e_potion_cand: torch.Tensor,
        camp_score: torch.Tensor,
    ) -> torch.Tensor:
        """Shared Epoch 6/7 7-surface candidate scorer used identically by forward() and grouped scoring."""
        dt = trunk_feat.dtype
        cand_bits = desc[:, 5:261]
        is_dt_map = desc[:, 0] > 0.5
        is_dt_rest = desc[:, 1] > 0.5
        is_dt_shop = desc[:, 2] > 0.5
        is_dt_event = desc[:, 3] > 0.5
        is_dt_card = desc[:, 4] > 0.5

        has_cand = cand_bits.sum(dim=-1) > 0.5
        is_shop_card = is_dt_shop & (desc[:, 289] > 0.5)
        is_shop_relic_cand = is_dt_shop & (desc[:, 290] > 0.5)
        is_shop_potion_cand = is_dt_shop & (desc[:, 291] > 0.5)
        is_shop_purge = is_dt_shop & (desc[:, 292] > 0.5)
        has_price = desc[:, 294] > 1e-6
        is_upg_cand = is_dt_rest & (desc[:, 283] > 0.5) & has_cand

        m_card_pick = (is_dt_card | is_shop_card).to(dt).unsqueeze(-1)
        m_purge = is_shop_purge.to(dt).unsqueeze(-1)
        m_upgrade = is_upg_cand.to(dt).unsqueeze(-1)
        m_campfire_macro = (is_dt_rest & ~is_upg_cand).to(dt).unsqueeze(-1)
        m_map = is_dt_map.to(dt).unsqueeze(-1)
        is_free_relic = is_shop_relic_cand & ~has_price
        is_free_relic_f = is_free_relic.to(dt).unsqueeze(-1)
        is_paid_relic_f = (is_shop_relic_cand & has_price).to(dt).unsqueeze(-1)
        is_potion_f = is_shop_potion_cand.to(dt).unsqueeze(-1)
        m_event_relic = (is_dt_event | is_free_relic).to(dt).unsqueeze(-1)
        m_shop_misc = (is_dt_shop & ~(is_shop_card | is_shop_purge | is_free_relic)).to(dt).unsqueeze(-1)

        any_surface = m_card_pick + m_purge + m_upgrade + m_campfire_macro + m_shop_misc + m_map + m_event_relic
        m_event_relic = m_event_relic + (any_surface < 0.5).to(dt)

        feat_card_full = torch.cat([
            trunk_feat, e_cand, e_deck, e_cand * e_deck,
            e_relic, e_cand * e_relic, e_ctx, e_cand * e_ctx,
        ], dim=-1)
        feat_card_mod = torch.cat([trunk_feat, e_cand, e_deck, e_cand * e_deck, e_relic, e_ctx], dim=-1)
        feat_ctx = torch.cat([trunk_feat, e_deck, e_relic, e_ctx], dim=-1)
        feat_relic = torch.cat([trunk_feat, e_relic_cand, e_deck, e_relic_cand * e_deck, e_relic, e_ctx], dim=-1)
        e_shop_item = e_relic_cand * (1.0 - is_potion_f) + e_potion_cand * is_potion_f
        feat_shop_misc = torch.cat([trunk_feat, e_shop_item, e_deck, e_shop_item * e_deck, e_relic, e_ctx], dim=-1)

        relic_syn = self.relic_synergy_mlp(torch.cat([e_relic_cand, e_deck, e_relic_cand * e_deck], dim=-1))
        s_card_pick = self.surface_res["card_pick"](trunk_feat) + self.head_card_pick(feat_card_full) + self.synergy_mlp(feat_card_full[:, trunk_feat.shape[-1]:])
        s_purge = self.surface_res["purge"](trunk_feat) + self.head_purge(feat_card_mod)
        s_upgrade = self.surface_res["upgrade"](trunk_feat) + self.head_upgrade(feat_card_mod)
        s_campfire = self.surface_res["campfire_macro"](trunk_feat) + self.head_campfire_macro(feat_ctx) + camp_score
        s_shop_misc = self.surface_res["shop_misc"](trunk_feat) + self.head_shop_misc(feat_shop_misc) + relic_syn * is_paid_relic_f
        s_map = self.surface_res["map"](trunk_feat) + self.head_map(feat_ctx)
        s_event_relic = self.surface_res["event_relic"](trunk_feat) + self.head_event_relic(feat_relic) + relic_syn * is_free_relic_f

        return (
            m_card_pick * s_card_pick
            + m_purge * s_purge
            + m_upgrade * s_upgrade
            + m_campfire_macro * s_campfire
            + m_shop_misc * s_shop_misc
            + m_map * s_map
            + m_event_relic * s_event_relic
        )

    def _score_from_parts(
        self,
        desc: torch.Tensor,
        trunk_h0: torch.Tensor,
        e_deck: torch.Tensor,
        e_relic: torch.Tensor,
        e_ctx: torch.Tensor,
        e_cand: torch.Tensor,
        e_relic_cand: torch.Tensor,
        e_potion_cand: torch.Tensor,
        camp_score: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate legacy or Epoch-6 multihead scorer from pre-projected trunk & factorized features."""
        cand_bits = desc[:, 5:261]
        relic_cand = desc[:, 5 : 5 + 179]
        # Advance remaining net layers after net[0]
        h = self.net[1](trunk_h0)
        if not self.is_multihead:
            base_score = self.net[2:](h)
            is_card_reward = desc[:, 4] > 0.5
            is_shop_card = (desc[:, 2] > 0.5) & (desc[:, 289] > 0.5)
            is_card = ((is_card_reward | is_shop_card) & (cand_bits.sum(dim=-1) > 0.5)).unsqueeze(-1).to(h.dtype)
            inter = torch.cat([
                e_cand, e_deck, e_cand * e_deck,
                e_relic, e_cand * e_relic,
                e_ctx, e_cand * e_ctx,
            ], dim=-1)
            syn_score = self.synergy_mlp(inter) * is_card

            is_shop_relic = (desc[:, 2] > 0.5) & (desc[:, 290] > 0.5)
            is_relic = (is_shop_relic & (relic_cand.sum(dim=-1) > 0.5)).unsqueeze(-1).to(h.dtype)
            inter_relic = torch.cat([e_relic_cand, e_deck, e_relic_cand * e_deck], dim=-1)
            syn_relic_score = self.relic_synergy_mlp(inter_relic) * is_relic

            is_campfire = (desc[:, 1] > 0.5).unsqueeze(-1).to(h.dtype)
            return base_score + syn_score + syn_relic_score + camp_score * is_campfire

        trunk_feat = self.net[2:-1](h)
        return self._eval_multihead(
            trunk_feat, desc, e_deck, e_relic, e_ctx, e_cand, e_relic_cand, e_potion_cand, camp_score,
        )

    def _campfire_key_parts(self, obs_u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.obs_dim >= self.key_start + 3:
            keys = obs_u[:, self.key_start : self.key_start + 3]
        else:
            keys = torch.zeros((obs_u.shape[0], 3), dtype=obs_u.dtype, device=obs_u.device)
        vit = torch.stack([obs_u[:, 0], obs_u[:, 1], obs_u[:, 3]], dim=-1)
        return self.camp_keys_embed(keys), self.camp_vit_embed(vit)

    def _campfire_key_combine(self, e_opt: torch.Tensor, e_keys: torch.Tensor, e_vit: torch.Tensor) -> torch.Tensor:
        inter = torch.cat([
            e_opt,
            e_keys,
            e_vit,
            e_opt * e_keys,
            e_opt * e_vit,
            e_keys * e_vit,
        ], dim=-1)
        return self.camp_key_cross(inter)

    def score_decisions_grouped(
        self,
        obs_unique: torch.Tensor,
        desc_flat: torch.Tensor,
        row_t: torch.Tensor,
        return_deck_embed: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute candidate scores while running global obs / DeckSetEncoder once per unique decision."""
        e_deck_u, e_relic_u, e_ctx_u, obs_h0_u = self._compute_obs_embeddings(obs_unique)
        e_keys_u, e_vit_u = self._campfire_key_parts(obs_unique)
        e_cand, e_relic_cand, e_potion_cand, desc_h0 = self._compute_desc_embeddings(desc_flat)
        e_opt = self.camp_opt_embed(desc_flat[:, 282:289])
        camp_score = self._campfire_key_combine(e_opt, e_keys_u[row_t], e_vit_u[row_t])

        scores = self._score_from_parts(
            desc_flat,
            obs_h0_u[row_t] + desc_h0,
            e_deck_u[row_t],
            e_relic_u[row_t],
            e_ctx_u[row_t],
            e_cand,
            e_relic_cand,
            e_potion_cand,
            camp_score,
        ).squeeze(-1)
        if return_deck_embed:
            return scores, e_deck_u
        return scores

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass over candidate representation batch."""
        is_1d = x.dim() == 1
        if is_1d:
            x = x.unsqueeze(0)

        off = self.obs_dim
        cand_bits = x[:, off + 5 : off + 261]
        if self.cand_in_dim == 257:
            cand_upg = x[:, off + 368 : off + 369]
            cand_in = torch.cat([cand_bits, cand_upg], dim=-1)
        else:
            cand_in = cand_bits

        deck = x[:, 14 : 14 + self.deck_slots]
        relic = x[:, self.relic_start : self.relic_start + 178]

        e_deck = self.deck_embed(deck)
        e_cand = self.cand_embed(cand_in)
        has_relic = (relic.sum(dim=-1, keepdim=True) > 0.5).float()
        e_relic = self.relic_norm(self.relic_embed(relic)) * has_relic

        if self.is_multihead:
            u_ctx = torch.cat([x[:, 0:4], x[:, self.stats_start : self.stats_start + 19]], dim=-1)
        elif self.obs_dim >= 420:
            u_ctx = torch.cat([x[:, 0:4], x[:, 412:420]], dim=-1)
        else:
            u_ctx = torch.cat([x[:, 0:4], torch.zeros((x.shape[0], 8), dtype=x.dtype, device=x.device)], dim=-1)
        e_ctx = self.context_norm(self.context_embed(u_ctx))

        relic_cand = x[:, off + 5 : off + 5 + 179]
        e_relic_cand = self.relic_cand_embed(relic_cand)
        e_potion_cand = self.potion_cand_embed(x[:, off + 5 : off + 5 + 29])

        if not self.is_multihead:
            base_score = self.net(x)
            is_card_reward = x[:, off + 4] > 0.5
            is_shop_card = (x[:, off + 2] > 0.5) & (x[:, off + 289] > 0.5)
            is_card = ((is_card_reward | is_shop_card) & (cand_bits.sum(dim=-1) > 0.5)).unsqueeze(-1).float()
            inter = torch.cat([
                e_cand, e_deck, e_cand * e_deck,
                e_relic, e_cand * e_relic,
                e_ctx, e_cand * e_ctx,
            ], dim=-1)
            syn_score = self.synergy_mlp(inter) * is_card

            is_shop_relic = (x[:, off + 2] > 0.5) & (x[:, off + 290] > 0.5)
            is_relic = (is_shop_relic & (relic_cand.sum(dim=-1) > 0.5)).unsqueeze(-1).float()
            inter_relic = torch.cat([e_relic_cand, e_deck, e_relic_cand * e_deck], dim=-1)
            syn_relic_score = self.relic_synergy_mlp(inter_relic) * is_relic

            is_campfire = (x[:, off + 1] > 0.5).unsqueeze(-1).float()
            res = base_score + syn_score + syn_relic_score + self._campfire_key_score(x) * is_campfire
            return res.squeeze(0) if is_1d else res

        # Epoch 6: Decoupled 7-surface scoring over shared trunk + factorized encoders
        trunk_feat = self.net[:-1](x)
        res = self._eval_multihead(
            trunk_feat, x[:, off:], e_deck, e_relic, e_ctx,
            e_cand, e_relic_cand, e_potion_cand, self._campfire_key_score(x),
        )
        return res.squeeze(0) if is_1d else res

    def predict_aux_survival(self, obs_u: torch.Tensor) -> torch.Tensor | None:
        """Training-only 5-dim head `[act1_clear, act2_clear, act3_clear, heart_win, floor/55.0]`."""
        if not self.is_multihead or not hasattr(self, "aux_survival_head"):
            return None
        is_1d = obs_u.dim() == 1
        if is_1d:
            obs_u = obs_u.unsqueeze(0)
        e_deck, e_relic, e_ctx, _ = self._compute_obs_embeddings(obs_u)
        feat = torch.cat([e_deck, e_relic, e_ctx], dim=-1)
        out = self.aux_survival_head(feat)
        return out.squeeze(0) if is_1d else out

    def _campfire_key_score(self, x: torch.Tensor) -> torch.Tensor:
        """Residual score for campfire candidates conditioned on the owned keys."""
        off = self.obs_dim
        camp_opt = x[:, off + 282: off + 289]
        if self.obs_dim >= self.key_start + 3:
            keys = x[:, self.key_start : self.key_start + 3]
        else:
            keys = torch.zeros((x.shape[0], 3), dtype=x.dtype, device=x.device)
        vit = torch.stack([x[:, 0], x[:, 1], x[:, 3]], dim=-1)

        e_opt = self.camp_opt_embed(camp_opt)
        e_keys = self.camp_keys_embed(keys)
        e_vit = self.camp_vit_embed(vit)
        inter = torch.cat([
            e_opt,
            e_keys,
            e_vit,
            e_opt * e_keys,
            e_opt * e_vit,
            e_keys * e_vit,
        ], dim=-1)
        return self.camp_key_cross(inter)

    def predict_boss_survival(self, x: torch.Tensor) -> torch.Tensor:
        """Legacy helper (<491); boss prediction lives on MacroCritic in Epoch 6."""
        if not hasattr(self, "boss_head"):
            return torch.zeros((x.shape[0], self.aux_dim), dtype=x.dtype, device=x.device) if x.dim() > 1 else torch.zeros(self.aux_dim, dtype=x.dtype, device=x.device)
        with torch.no_grad():
            feat = self.net[:2](x)
            prob = torch.sigmoid(self.boss_head(feat))
            if prob.dim() > 1 and prob.shape[-1] == 1:
                prob = prob.squeeze(-1)
            return prob

    def score(self, obs: torch.Tensor, descs: list[list[float]]) -> torch.Tensor:
        """Score multiple candidate descriptors against a single global observation."""
        p = next(self.parameters())
        device = p.device
        dtype = p.dtype
        if not descs:
            return torch.empty(0, dtype=dtype, device=device)
        return self.score_many([(obs, descs)])[0]

    def _score_many_flat(self, items: list[tuple]) -> tuple[torch.Tensor, list[int]]:
        """Pack variable-length decision candidates into one contiguous forward pass."""
        import numpy as np

        p = next(self.parameters())
        device = p.device
        dtype = p.dtype
        if not items:
            return torch.empty(0, dtype=dtype, device=device), []

        lengths = [len(descs) for _obs, descs in items]
        total_cands = sum(lengths)
        if total_cands == 0:
            return torch.empty(0, dtype=dtype, device=device), lengths

        first_obs = None
        first_desc_dim = None
        for (obs, descs), k in zip(items, lengths):
            if k <= 0:
                continue
            o0 = obs.detach().cpu().numpy() if isinstance(obs, torch.Tensor) else np.asarray(obs, dtype=np.float32)
            first_obs = int(o0.shape[0])
            d0 = np.asarray(descs[0], dtype=np.float32)
            first_desc_dim = int(d0.shape[0])
            break

        row_dim = int(first_obs) + int(first_desc_dim)
        batch_np = np.empty((total_cands, row_dim), dtype=np.float32)
        off = 0
        for (obs, descs), k in zip(items, lengths):
            if k == 0:
                continue
            o = obs.detach().cpu().numpy() if isinstance(obs, torch.Tensor) else np.asarray(obs, dtype=np.float32)
            o = o.astype(np.float32, copy=False)
            d = np.asarray(descs, dtype=np.float32)
            if d.ndim != 2 or d.shape[0] != k:
                d = np.stack([np.asarray(x, dtype=np.float32) for x in descs])
            batch_np[off : off + k, : o.shape[0]] = o
            batch_np[off : off + k, o.shape[0] :] = d
            off += k

        batch = torch.as_tensor(batch_np, dtype=dtype, device=device)
        scores = self.forward(batch).squeeze(-1)
        return scores, lengths

    def score_many(self, items: list[tuple]) -> list[torch.Tensor]:
        """Score MANY decisions (each with its own candidate list) in ONE forward pass."""
        if not items:
            return []
        scores, lengths = self._score_many_flat(items)
        if not scores.numel():
            return [scores[:0] for _ in lengths]
        return list(torch.split(scores, lengths))

    def score_many_padded(self, items: list[tuple]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Score many decisions and pack candidate logits into `(N_dec, max_K)` + `valid_mask`."""
        import numpy as np

        p = next(self.parameters())
        device = p.device
        dtype = p.dtype
        if not items:
            return (
                torch.empty((0, 0), dtype=dtype, device=device),
                torch.empty((0, 0), dtype=torch.bool, device=device),
                [],
            )
        scores, lengths = self._score_many_flat(items)
        n_dec = len(lengths)
        max_k = max(lengths) if lengths else 0
        if max_k == 0 or not scores.numel():
            return (
                torch.zeros((n_dec, max_k), dtype=dtype, device=device),
                torch.zeros((n_dec, max_k), dtype=torch.bool, device=device),
                lengths,
            )

        total_cands = int(scores.numel())
        row_idx_np = np.empty(total_cands, dtype=np.int64)
        col_idx_np = np.empty(total_cands, dtype=np.int64)
        off = 0
        for row_i, k in enumerate(lengths):
            if k <= 0:
                continue
            row_idx_np[off : off + k] = row_i
            col_idx_np[off : off + k] = np.arange(k, dtype=np.int64)
            off += k

        row_t = torch.as_tensor(row_idx_np, dtype=torch.long, device=device)
        col_t = torch.as_tensor(col_idx_np, dtype=torch.long, device=device)
        scores_pad = scores.new_zeros((n_dec, max_k)).index_put((row_t, col_t), scores)
        valid_mask = torch.zeros((n_dec, max_k), dtype=torch.bool, device=device)
        valid_mask[row_t, col_t] = True
        return scores_pad, valid_mask, lengths

    def load_state_dict(self, state_dict: dict, strict: bool = True, assign: bool = False):
        """Auto-adapts legacy checkpoints before loading."""
        adapted_sd = graft_scorer_state_dict(
            state_dict,
            target_obs_dim=self.obs_dim,
            embed_dim=self.embed_dim,
            target_aux_dim=self.aux_dim,
            deck_mode=self.deck_embed_mode,
            target_desc_dim=self.desc_dim,
            target_deck_queries=self.deck_queries,
        )
        return super().load_state_dict(adapted_sd, strict=strict, assign=assign)


class MacroCritic(nn.Module):
    """State-Value Network V(s) combining flat MLP + zero-disruption factorized Deck/Relic/Ctx residual."""

    def __init__(self, obs_dim: int = 491, hidden_dims: tuple[int, ...] = (128, 64), aux_dim: int = 4):
        super().__init__()
        self.obs_dim = obs_dim
        self.aux_dim = aux_dim
        self.has_factor_branch = int(obs_dim) >= 491
        layers = []
        prev = obs_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU()])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

        self.boss_head = nn.Sequential(
            nn.Linear(prev, 32),
            nn.ReLU(),
            nn.Linear(32, aux_dim),
        )
        nn.init.normal_(self.boss_head[0].weight, std=0.01)
        nn.init.zeros_(self.boss_head[0].bias)
        nn.init.normal_(self.boss_head[-1].weight, std=0.01)
        nn.init.zeros_(self.boss_head[-1].bias)

        if self.has_factor_branch:
            self.factor_deck = DeckSetEncoder(32, n_slots=280, hidden=DECK_TOKEN_DIM, n_queries=4)
            self.factor_relic = nn.Linear(178, 32, bias=False)
            self.factor_relic_norm = nn.LayerNorm(32)
            self.factor_ctx = nn.Linear(23, 32, bias=False)
            self.factor_ctx_norm = nn.LayerNorm(32)
            self.factor_mlp = nn.Sequential(
                nn.Linear(prev + 32 * 3, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
            )
            # Zero-init output heads so legacy checkpoint loading preserves V(s) identically at t=0
            self.factor_val = nn.Linear(32, 1)
            nn.init.zeros_(self.factor_val.weight)
            nn.init.zeros_(self.factor_val.bias)
            self.factor_boss = nn.Linear(32, aux_dim)
            nn.init.zeros_(self.factor_boss.weight)
            nn.init.zeros_(self.factor_boss.bias)

        hl_in = prev + (32 if self.has_factor_branch else 0)
        self.hl_head = HLGaussValueHead(
            hl_in, num_bins=51, v_min=-0.5, v_max=6.0, sigma_ratio=0.75, hidden_dim=64,
        )
        # Zero-init blend gate ensures exact t=0 parity when loading scalar checkpoints
        self.hl_res_scale = nn.Parameter(torch.tensor(0.0))

    def _factor_features(self, obs2d: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        deck = obs2d[:, 14:294]
        relic = obs2d[:, 294:472]
        has_relic = (relic.sum(dim=-1, keepdim=True) > 0.5).to(obs2d.dtype)
        u_ctx = torch.cat([obs2d[:, 0:4], obs2d[:, 472:491]], dim=-1)
        f_deck = self.factor_deck(deck)
        f_relic = self.factor_relic_norm(self.factor_relic(relic)) * has_relic
        f_ctx = self.factor_ctx_norm(self.factor_ctx(u_ctx))
        return self.factor_mlp(torch.cat([feats, f_deck, f_relic, f_ctx], dim=-1))

    def forward(self, obs: torch.Tensor, return_aux: bool = False, return_dist: bool = False, hl_detach: bool = False):
        """Estimate state value V(s), optionally returning auxiliary boss logits and HL-Gauss distribution logits."""
        is_1d = obs.dim() == 1
        obs2d = obs.unsqueeze(0) if is_1d else obs
        feats = self.net[:-1](obs2d)
        val_scalar = self.net[-1](feats)
        f_hid = self._factor_features(obs2d, feats) if self.has_factor_branch else None
        if f_hid is not None:
            val_scalar = val_scalar + self.factor_val(f_hid)
        val_scalar = val_scalar.squeeze(-1) if val_scalar.dim() > 1 else val_scalar

        hl_in = torch.cat([feats, f_hid], dim=-1) if f_hid is not None else feats
        if hl_detach:
            hl_in = hl_in.detach()
        hl_val, hl_logits = self.hl_head(hl_in)
        hl_gate = torch.clamp(torch.tanh(self.hl_res_scale), 0.0, 1.0)
        val = val_scalar + hl_gate * (hl_val - val_scalar)

        if is_1d:
            val = val.squeeze(0)
            hl_logits = hl_logits.squeeze(0)
        if return_aux:
            boss_logit = self.boss_head(feats)
            if f_hid is not None:
                boss_logit = boss_logit + self.factor_boss(f_hid)
            if boss_logit.dim() > 1 and boss_logit.shape[-1] == 1:
                boss_logit = boss_logit.squeeze(-1)
            if is_1d:
                boss_logit = boss_logit.squeeze(0)
            if return_dist:
                return val, boss_logit, hl_logits
            return val, boss_logit
        if return_dist:
            return val, hl_logits
        return val

    def predict_boss_survival(self, obs: torch.Tensor) -> torch.Tensor:
        """Predicts probability of surviving the act boss in [0, 1]."""
        with torch.no_grad():
            is_1d = obs.dim() == 1
            obs2d = obs.unsqueeze(0) if is_1d else obs
            feats = self.net[:-1](obs2d)
            logit = self.boss_head(feats)
            if self.has_factor_branch:
                f_hid = self._factor_features(obs2d, feats)
                logit = logit + self.factor_boss(f_hid)
            prob = torch.sigmoid(logit)
            if prob.dim() > 1 and prob.shape[-1] == 1:
                prob = prob.squeeze(-1)
            return prob.squeeze(0) if is_1d else prob

    def load_state_dict(self, state_dict: dict, strict: bool = True, assign: bool = False):
        """Auto-adapts legacy checkpoints before loading."""
        adapted_sd = graft_critic_state_dict(
            state_dict,
            target_obs_dim=self.obs_dim,
            target_aux_dim=self.aux_dim,
        )
        return super().load_state_dict(adapted_sd, strict=strict, assign=assign)


def graft_legacy_weights(
    old_ckpt: dict,
    target_obs_dim: int = 491,
    embed_dim: int | None = None,
    target_aux_dim: int = 4,
    deck_mode: str | None = None,
    target_deck_queries: int | None = None,
) -> dict:
    """Zero-Disruption Weight Grafting for MacroScorer and MacroCritic checkpoints."""
    def _resolve_scorer_dims(sd_in: dict) -> tuple[int, int | None]:
        e = int(embed_dim) if embed_dim is not None else (
            int(sd_in["cand_embed.weight"].shape[0])
            if isinstance(sd_in.get("cand_embed.weight"), torch.Tensor)
            else (64 if target_obs_dim >= 491 else 32)
        )
        q = target_deck_queries
        if q is None and isinstance(sd_in.get("deck_embed.query"), torch.Tensor):
            qt = sd_in["deck_embed.query"]
            q = 1 if qt.dim() == 1 else max(1, int(qt.shape[0]))
        return e, q

    if "net.0.weight" in old_ckpt:
        in_dim = old_ckpt["net.0.weight"].shape[1]
        if in_dim in (780, 788, 791, 860):
            e, q = _resolve_scorer_dims(old_ckpt)
            return graft_scorer_state_dict(
                old_ckpt, target_obs_dim=target_obs_dim, embed_dim=e,
                target_aux_dim=target_aux_dim, deck_mode=deck_mode,
                target_deck_queries=q,
            )
        elif in_dim in (412, 420, 423, 491):
            return graft_critic_state_dict(old_ckpt, target_obs_dim=target_obs_dim, target_aux_dim=target_aux_dim)

    new_ckpt = {}
    if "net" in old_ckpt:
        e, q = _resolve_scorer_dims(old_ckpt["net"])
        new_ckpt["net"] = graft_scorer_state_dict(
            old_ckpt["net"], target_obs_dim=target_obs_dim, embed_dim=e,
            target_aux_dim=target_aux_dim, deck_mode=deck_mode,
            target_deck_queries=q,
        )
    if "ema" in old_ckpt:
        e, q = _resolve_scorer_dims(old_ckpt["ema"])
        new_ckpt["ema"] = graft_scorer_state_dict(
            old_ckpt["ema"], target_obs_dim=target_obs_dim, embed_dim=e,
            target_aux_dim=target_aux_dim, deck_mode=deck_mode,
            target_deck_queries=q,
        )
    if "critic" in old_ckpt:
        new_ckpt["critic"] = graft_critic_state_dict(old_ckpt["critic"], target_obs_dim=target_obs_dim, target_aux_dim=target_aux_dim)

    for k, v in old_ckpt.items():
        if k not in ("net", "ema", "critic"):
            new_ckpt[k] = v

    return new_ckpt

