"""Dual-Chain SMDP GAE, Fight-End Centering, Tactical Resource Delta, and Horizon-12 Future Targets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from slay_next.models.unified_net import N_CANDS

if TYPE_CHECKING:
    import torch

    from slay_next.training.unified_ppo import PinnedBatchUnpacker


@dataclass
class UnifiedRewardConfig:
    """Act-3-first / Act-4-decoupled sparse reward weights for Epoch 8+ unified PPO."""

    scaffold_keys: int = 0
    win_reward: float = 1.0
    act_clear_bonus: float = 0.25
    floor_bonus: float = 0.005
    practice_hp_weight: float = 0.25
    reward_mode: str = "legacy"  # "legacy" | "act4_decoupled"
    act3_clear_bonus: float = 1.0
    act4_elite_bonus: float = 0.3
    heart_win_bonus: float = 1.5
    key_shaping_bonus: float = 0.0


def compute_full_run_step_reward(
    reward_cfg: UnifiedRewardConfig,
    *,
    prev_act: int,
    prev_floor: int,
    new_act: int,
    new_floor: int,
    is_win: bool,
    battle_over: bool = False,
    battle_won: bool = False,
    prev_keys: tuple[bool, bool, bool] | None = None,
    new_keys: tuple[bool, bool, bool] | None = None,
) -> float:
    """Compute step reward for `mode==1` full runs in `legacy` or `act4_decoupled` mode."""
    rew = max(0, int(new_floor) - int(prev_floor)) * float(reward_cfg.floor_bonus)
    if str(getattr(reward_cfg, "reward_mode", "legacy")) != "act4_decoupled":
        if int(new_act) > int(prev_act):
            rew += float(reward_cfg.act_clear_bonus)
        if bool(is_win):
            rew += float(reward_cfg.win_reward)
        return float(rew)

    if int(new_act) > int(prev_act):
        if int(prev_act) < 3:
            rew += float(reward_cfg.act_clear_bonus)
        elif int(prev_act) == 3 and int(new_act) >= 4:
            rew += float(reward_cfg.act3_clear_bonus)
    elif bool(is_win) and int(new_act) <= 3:
        # Act 3 Boss cleared without all 3 keys -> Floor 51 Victory (`act == 3`)
        rew += float(reward_cfg.act3_clear_bonus)

    # Act 4 Shield & Spear sits on Floor 54 (Elite); Heart sits on Floor 55 -> Victory Floor 56.
    if bool(battle_over) and bool(battle_won) and int(new_act) >= 4 and int(new_floor) == 54 and not bool(is_win):
        rew += float(reward_cfg.act4_elite_bonus)

    if bool(is_win) and int(new_act) >= 4:
        rew += float(reward_cfg.heart_win_bonus)

    key_bonus = float(getattr(reward_cfg, "key_shaping_bonus", 0.0))
    if key_bonus > 0.0 and prev_keys is not None and new_keys is not None:
        gained = sum(1 for pk, nk in zip(prev_keys, new_keys) if bool(nk) and not bool(pk))
        if gained > 0:
            rew += float(gained) * key_bonus
    return float(rew)


def compute_fight_spans(
    decision_types: np.ndarray,
    battle_ids: np.ndarray | list[int] | None = None,
) -> list[tuple[int, int]]:
    """Return contiguous `[start, end)` intervals where decision is in combat (`0` or `8`),
    also splitting whenever `battle_ids` changes (e.g., A20 double-Boss consecutive combats)."""
    spans: list[tuple[int, int]] = []
    n = int(len(decision_types))
    bids = None if battle_ids is None else np.asarray(battle_ids, dtype=np.int64).reshape(-1)
    if bids is not None and int(bids.shape[0]) != n:
        raise ValueError(f"battle_ids length ({int(bids.shape[0])}) != decision_types length ({n})")
    i = 0
    while i < n:
        if int(decision_types[i]) in (0, 8):
            bid0 = int(bids[i]) if bids is not None else 0
            j = i + 1
            while j < n and int(decision_types[j]) in (0, 8) and (bids is None or int(bids[j]) == bid0):
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def ascension_to_tier(asc: int) -> int:
    """Bucket Slay the Spire Ascension 0..20 into 6 difficulty tiers matching major rule cliffs."""
    a = int(asc)
    if a <= 0:
        return 0
    if a <= 4:
        return 1
    if a <= 9:
        return 2
    if a <= 14:
        return 3
    if a <= 18:
        return 4
    return 5


class FightEndCenter:
    """Per-Act (and optional Wave 4A `(act, asc_tier)`) EMA baseline `E[V_post | act, tier]`."""

    def __init__(self, decay: float = 0.98) -> None:
        self.decay = float(decay)
        self.ema: dict[int, float] = {}
        self.counts: dict[int, int] = {}
        self.tier_ema: dict[tuple[int, int], float] = {}
        self.tier_counts: dict[tuple[int, int], int] = {}

    def get(self, act: int, asc_tier: int | None = None) -> float:
        a = int(act)
        if asc_tier is not None:
            k = (a, int(asc_tier))
            if k in self.tier_ema:
                return self.tier_ema[k]
        return self.ema.get(a, 0.0)

    def update(self, act: int, v_post: float, asc_tier: int | None = None) -> None:
        a = int(act)
        if not np.isfinite(v_post):
            return
        c = self.counts.get(a, 0) + 1
        self.counts[a] = c
        if a not in self.ema:
            self.ema[a] = float(v_post)
        else:
            alpha = max(1.0 - self.decay, 1.0 / float(c))
            self.ema[a] = (1.0 - alpha) * self.ema[a] + alpha * float(v_post)
        if asc_tier is not None:
            k = (a, int(asc_tier))
            tc = self.tier_counts.get(k, 0) + 1
            self.tier_counts[k] = tc
            if k not in self.tier_ema:
                self.tier_ema[k] = float(v_post)
            else:
                alpha_t = max(1.0 - self.decay, 1.0 / float(tc))
                self.tier_ema[k] = (1.0 - alpha_t) * self.tier_ema[k] + alpha_t * float(v_post)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "ema": dict(self.ema),
            "counts": dict(self.counts),
            "tier_ema": {f"{a}:{t}": float(v) for (a, t), v in self.tier_ema.items()},
            "tier_counts": {f"{a}:{t}": int(c) for (a, t), c in self.tier_counts.items()},
        }

    def load_state_dict(self, sd: dict[str, Any] | None) -> None:
        if not isinstance(sd, dict):
            return
        self.ema = {}
        for k, v in (sd.get("ema") or {}).items():
            try:
                fv = float(v)
                if np.isfinite(fv):
                    self.ema[int(k)] = fv
            except (TypeError, ValueError):
                continue
        self.counts = {}
        for k, c in (sd.get("counts") or {}).items():
            try:
                self.counts[int(k)] = int(c)
            except (TypeError, ValueError):
                continue
        self.tier_ema = {}
        for k, v in (sd.get("tier_ema") or {}).items():
            if isinstance(k, str) and ":" in k:
                try:
                    a_s, t_s = k.split(":", 1)
                    fv = float(v)
                    if np.isfinite(fv):
                        self.tier_ema[(int(a_s), int(t_s))] = fv
                except (TypeError, ValueError):
                    continue
        self.tier_counts = {}
        for k, c in (sd.get("tier_counts") or {}).items():
            if isinstance(k, str) and ":" in k:
                try:
                    a_s, t_s = k.split(":", 1)
                    self.tier_counts[(int(a_s), int(t_s))] = int(c)
                except (TypeError, ValueError):
                    continue


def _run_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    next_value: float,
    gamma: float,
    lam: float,
    rhos: np.ndarray | None = None,
    c_bar: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    t_len = len(rewards)
    adv = np.zeros(t_len, dtype=np.float32)
    last_gae = 0.0
    if rhos is None:
        for idx in range(t_len - 1, -1, -1):
            v_next = float(next_value) if idx == t_len - 1 else float(values[idx + 1])
            delta = float(rewards[idx]) + gamma * v_next - float(values[idx])
            last_gae = delta + gamma * lam * last_gae
            adv[idx] = float(last_gae)
        ret = adv + values.astype(np.float32)
        return adv, ret

    # V-trace-lambda corrected GAE (Espeholt et al., IMPALA Eq. 2) for bounded-staleness PPO:
    #   td_t = r_t + gamma * V(s_{t+1}) - V(s_t)
    #   adv_t = td_t + gamma * lam * v_res_{t+1}      (unweighted at step t; PPO ratio already applies pi_t/mu_t)
    #   v_res_t = rho_t * td_t + gamma * lam * c_t * v_res_{t+1}
    #   ret_t = V(s_t) + v_res_t
    # Reduces identically to standard GAE(gamma, lam) when rho_t = c_t = 1.
    ret = np.zeros(t_len, dtype=np.float32)
    last_vtrace = 0.0
    for idx in range(t_len - 1, -1, -1):
        rho_i = float(rhos[idx])
        c_i = min(float(c_bar), rho_i)
        v_i = float(values[idx])
        v_next = float(next_value) if idx == t_len - 1 else float(values[idx + 1])
        td = float(rewards[idx]) + gamma * v_next - v_i
        adv[idx] = float(td + gamma * lam * last_vtrace)
        last_vtrace = rho_i * td + gamma * lam * c_i * last_vtrace
        ret[idx] = float(v_i + last_vtrace)
    return adv, ret


# Per-potion strategic weights mirrored 1:1 from `slay_next/rust_engine/src/is_tree_search.rs::potion_strategic_weight`
# Indexed by `canonical_potion_idx` (0..=33; wire `tok_ints[17..22, 1] - 440`).
_POTION_STRATEGIC_WEIGHTS = (
    0.070,  # 0 BloodPotion (tracked separately in blood bucket)
    0.030,  # 1 ElixirPotion
    0.055,  # 2 HeartOfIron
    0.040,  # 3 FirePotion
    0.040,  # 4 BlockPotion
    0.050,  # 5 StrengthPotion
    0.050,  # 6 SpeedPotion
    0.040,  # 7 EnergyPotion
    0.040,  # 8 ExplosivePotion
    0.035,  # 9 FearPotion
    0.035,  # 10 WeakPotion
    0.035,  # 11 AttackPotion
    0.035,  # 12 SkillPotion
    0.050,  # 13 PowerPotion
    0.035,  # 14 ColorlessPotion
    0.055,  # 15 RegenPotion
    0.070,  # 16 DuplicationPotion
    0.045,  # 17 DistilledChaos
    0.050,  # 18 LiquidBronze
    0.045,  # 19 GamblersBrew
    0.055,  # 20 EssenceOfSteel
    0.050,  # 21 AncientPotion
    0.080,  # 22 CultistPotion
    0.160,  # 23 FairyInABottle (tracked separately in fairy bucket)
    0.060,  # 24 FruitJuice
    0.070,  # 25 EntropicBrew
    0.040,  # 26 SmokeBomb
    0.035,  # 27 UnknownPotion
    0.050,  # 28 DexterityPotion
    0.045,  # 29 SwiftPotion
    0.040,  # 30 FlexPotion
    0.045,  # 31 BlessingOfTheForge
    0.060,  # 32 LiquidMemories
    0.060,  # 33 SneckoOil
)


def _wire_potion_buckets(tok_ints_row: np.ndarray, consumed_slot: int = -1) -> tuple[float, float, float]:
    reg = 0.0
    blood = 0.0
    fairy = 0.0
    for slot in range(5):
        if slot == consumed_slot:
            continue
        if int(tok_ints_row[17 + slot, 0]) != 5:
            continue
        pidx = int(tok_ints_row[17 + slot, 1]) - 440
        if pidx < 0 or pidx >= len(_POTION_STRATEGIC_WEIGHTS):
            continue
        if pidx == 23:
            fairy += 0.160
        elif pidx == 0:
            blood += 0.070
        else:
            reg += _POTION_STRATEGIC_WEIGHTS[pidx]
    return reg, blood, fairy


def _compute_span_tactical_res_delta(
    start_rec: Any,
    end_combat_rec: Any,
    last_action: int,
    start_max_hp: float,
    end_max_hp: float,
    act: int,
    floor: float,
    post_fight_rec: Any | None = None,
) -> float:
    """Mirror `is_tree_search::compute_resource_delta` for won fights in `tactical_res` mode.

    Uses strictly combat-wire fields so post-combat RNG drops (e.g., auto-drunk FruitJuice or
    relic Max HP gains) never leak into combat value targets, while still crediting in-combat
    Feed / FruitJuice Max HP growth and catching terminal-turn FairyInABottle pops.
    """
    s_ti = start_rec["tok_ints"]
    s_tf = start_rec["tok_feats"]
    e_ti = end_combat_rec["tok_ints"]
    e_tf = end_combat_rec["tok_feats"]
    mon_tiers = s_ti[12:17, 3]
    mon_kinds = s_ti[12:17, 0]
    is_boss = bool(np.any((mon_kinds == 4) & (mon_tiers == 2)))
    is_elite = (not is_boss) and bool(np.any((mon_kinds == 4) & (mon_tiers == 1)))
    # Combat wire encodes key fraction `(ruby + emerald + sapphire) / 3.0` in `tok_feats[0, 31]`
    # (`gf[29]` is `time_warp / 12` and `gf[30]` is `cards_played_this_turn / 10`).
    all_keys = bool(float(s_tf[0, 31]) > 0.99)
    asc = int(round(float(s_tf[1, 16]) * 20.0))
    # Exclude true final bosses (Act 4 Heart, or Act 3 Boss at floor >= 50 without all 3 keys on A < 20)
    is_final_boss = (act >= 4 and is_boss) or (act == 3 and is_boss and floor >= 50.0 and (not all_keys) and asc < 20)
    if is_final_boss:
        return 0.0
    pot_mult = 0.30 if is_boss else (0.55 if is_elite else 1.00)
    blood_mult = max(0.80, pot_mult)
    end_dec = int(end_combat_rec["mode_decision"][1])
    la = int(last_action)
    # Only DEC_COMBAT (0) maps 50..74 to potion slots; DEC_COMBAT_SELECT (8) maps 0..N to card choices.
    consumed_last = (la - 50) // 5 if (end_dec == 0 and 50 <= la < 75) else -1
    r0, b0, f0 = _wire_potion_buckets(s_ti, -1)
    r1, b1, f1 = _wire_potion_buckets(e_ti, consumed_last)
    if post_fight_rec is not None:
        # Catch terminal-turn FairyInABottle revives without allowing post-combat Fairy drops to pollute f1.
        _, _, f_post = _wire_potion_buckets(post_fight_rec["tok_ints"], -1)
        f1 = min(f1, f_post)
    delta_pot = float(np.clip((r1 - r0) * pot_mult + (b1 - b0) * blood_mult + (f1 - f0), -0.22, 0.08))

    # Combat-only Max HP growth: isolate combat wire `tok_feats[0, 2] * 120.0` from post-fight RNG drops.
    s_max_wire = float(s_tf[0, 2]) * 120.0
    e_max_wire = float(e_tf[0, 2]) * 120.0
    if s_max_wire > 0.0 and e_max_wire > 0.0:
        last_gain = 0.0
        if end_dec == 0 and 0 <= la < 50:
            # UNIFIED_CARD_BASE(1) + CardId::Feed(57) == 58
            if int(end_combat_rec["cand_refs"][la, 3]) == 58:
                src_slot = int(end_combat_rec["cand_refs"][la, 1])
                upg = (2 <= src_slot < 12) and (int(e_ti[src_slot, 3]) > 0)
                last_gain = 4.0 if upg else 3.0
        elif end_dec == 0 and 50 <= la < 75:
            # UNIFIED_POTION_BASE(440) + FruitJuice(24) == 464; SacredBark == 480 + 119 == 599
            if int(end_combat_rec["cand_refs"][la, 3]) == 464:
                has_bark = bool(np.any(end_combat_rec["pool_ids"][4] == 599))
                last_gain = 10.0 if has_bark else 5.0
        combat_end_max = min(float(end_max_hp), e_max_wire + last_gain)
        d_max_hp = max(0.0, combat_end_max - s_max_wire)
    else:
        d_max_hp = max(0.0, float(end_max_hp) - float(start_max_hp))
    delta_growth = float(np.clip(0.012 * d_max_hp, 0.0, 0.12))
    return float(np.clip(delta_pot + delta_growth, -0.24, 0.15))


def _extract_enemy_wire_stats(w_view: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract total living enemy HP (`exp(7*mf[1])-1`), living count, active mask, and vocab IDs."""
    m_tok = w_view["tok_ints"][:, 12:17, :]
    m_ft = w_view["tok_feats"][:, 12:17, :]
    m_active = m_tok[:, :, 0] == 4
    m_vids = m_tok[:, :, 1].astype(np.int64, copy=False)
    m_hps = np.where(
        m_active,
        np.maximum(0.0, np.expm1(7.0 * np.clip(m_ft[:, :, 1].astype(np.float64), -1.0, 2.5))),
        0.0,
    )
    return m_hps.sum(axis=1), m_active.sum(axis=1), m_active, m_vids


def _fill_horizon12_fh_span(
    fh_t: np.ndarray,
    fh_m: np.ndarray,
    *,
    s: int,
    e: int,
    horizon: int,
    span_rews: np.ndarray,
    next_v: float,
    vals: np.ndarray,
    hps: np.ndarray,
    max_hps: np.ndarray,
    end_hp: float,
    f_won: float,
    combat_gamma: float,
    enemy_hp: np.ndarray,
    n_alive: np.ndarray,
    m_active: np.ndarray,
    m_vids: np.ndarray,
) -> None:
    """Fill 5-dim causal future-head labels `[adv_H, d_self_hp, d_enemy_hp, win_H, lose_H]` + masks."""
    from collections import Counter

    h = max(1, int(horizon))
    span_len_m1 = max(0, e - s - 1)
    trans_bad = np.zeros((span_len_m1,), dtype=bool)
    for idx_u in range(span_len_m1):
        u = s + idx_u
        if int(n_alive[u + 1]) > int(n_alive[u]) or float(enemy_hp[u + 1]) > float(enemy_hp[u]) + 25.0:
            trans_bad[idx_u] = True
            continue
        c0 = Counter(int(v) for v, ok in zip(m_vids[u], m_active[u]) if ok and int(v) > 0)
        c1 = Counter(int(v) for v, ok in zip(m_vids[u + 1], m_active[u + 1]) if ok and int(v) > 0)
        if any(cnt > c0.get(vid, 0) for vid, cnt in c1.items()):
            trans_bad[idx_u] = True

    enemy_hp_ref = float(enemy_hp[s]) if s < len(enemy_hp) else 0.0
    if enemy_hp_ref <= 0.5 and e > s:
        enemy_hp_ref = float(np.max(enemy_hp[s:e]))
    enemy_hp_ref = max(1.0, enemy_hp_ref)
    lost = float(f_won) < 0.5
    gamma_f = float(combat_gamma)

    for t in range(s, e):
        k = t + h
        if k < e:
            disc = gamma_f ** np.arange(h, dtype=np.float64)
            adv_h = float(np.dot(disc, span_rews[t - s : k - s])) + (gamma_f ** h) * float(vals[k]) - float(vals[t])
            d_self = float(np.clip((float(hps[k]) - float(hps[t])) / max(1.0, float(max_hps[t])), -1.5, 1.5))
            d_enemy = float(np.clip((float(enemy_hp[k]) - float(enemy_hp[t])) / enemy_hp_ref, -1.5, 1.5))
            w_f = 0.0
            l_f = 0.0
            bad_hp = bool(np.any(trans_bad[t - s : k - s]))
        else:
            steps_rem = e - t
            disc = gamma_f ** np.arange(steps_rem, dtype=np.float64)
            adv_h = (
                float(np.dot(disc, span_rews[t - s : e - s]))
                + (gamma_f ** steps_rem) * float(next_v)
                - float(vals[t])
            )
            hp_end = 0.0 if lost else float(end_hp)
            d_self = float(np.clip((hp_end - float(hps[t])) / max(1.0, float(max_hps[t])), -1.5, 1.5))
            e_hp_end = float(enemy_hp[e - 1]) if lost else 0.0
            d_enemy = float(np.clip((e_hp_end - float(enemy_hp[t])) / enemy_hp_ref, -1.5, 1.5))
            w_f = 0.0 if lost else 1.0
            l_f = 1.0 if lost else 0.0
            bad_hp = bool(np.any(trans_bad[t - s : (e - 1) - s])) if t < (e - 1) else False

        vals_row = (adv_h, d_self, d_enemy, w_f, l_f)
        fh_t[t] = [float(v) if np.isfinite(v) else 0.0 for v in vals_row]
        fh_m[t, :] = 1.0
        if bad_hp or float(enemy_hp[t]) <= 0.0 or not np.isfinite(d_enemy):
            fh_m[t, 2] = 0.0


_compute_horizon_fh_targets = _fill_horizon12_fh_span


def compute_dual_chain_gae(
    episodes: Sequence[dict[str, Any]],
    combat_gamma: float = 1.0,
    combat_lam: float = 0.95,
    macro_gamma: float = 1.0,
    macro_lam: float = 0.98,
    fight_center: FightEndCenter | None = None,
    reward_cfg: UnifiedRewardConfig | None = None,
    int32_indices: bool = False,
    vtrace_c_bar: float = 1.0,
    pinned_unpacker: PinnedBatchUnpacker | None = None,
    pre_unpacked_obs: tuple[dict[str, np.ndarray], dict[str, torch.Tensor]] | None = None,
    combat_pub_target: str = "tactical",
    combat_res_scale: float = 0.5,
    asc_bucket_norm: bool = False,
    fh_mode: str = "legacy",
    fh_horizon: int = 12,
    fh_dims: int | None = None,
    factored_cv_alpha: float = 1.0,
    pub_macro_target: str = "shaped",
    pub_td_lam: float = 1.0,
) -> dict[str, Any]:
    """Compute dual-chain GAE across heterogeneous full-run (`mode=1`) and practice (`mode=0`) episodes.

    Each episode dict must contain:
      - `wires`: list[bytes] or contiguous uint8 ndarray `(T, UNIFIED_WIRE_BYTES)`
      - `privs`: np.ndarray or list[Sequence[float]] length T
      - `actions`: np.ndarray (T,) int64
      - `log_probs`: np.ndarray (T,) float32
      - `values`: np.ndarray (T,) float32
      - `rewards`: np.ndarray (T,) float32 (immediate step rewards; terminal outcomes sit at last step)
      - `acts`: np.ndarray (T,) int32
      - `hps`: np.ndarray (T,) float32
      - `max_hps`: np.ndarray (T,) float32
      - `mode`: int (`1` full-run, `0` combat practice)
      - `is_win`: bool (for practice or full-run terminal win)
      - `final_hp`: float
      - `final_max_hp`: float
      - `final_floor`: float
    """
    from slay_next.training.unified_ppo import (
        _WIRE_DTYPE,
        decode_wire_batch,
        decode_wire_contiguous,
    )

    _cfg = reward_cfg or UnifiedRewardConfig()
    eff_fh_mode = str(fh_mode or "legacy").strip().lower()
    eff_fh_dims = int(fh_dims) if fh_dims is not None else (5 if eff_fh_mode == "horizon12" else 4)
    eff_fh_horizon = max(1, int(fh_horizon))
    eff_pub_macro_target = str(pub_macro_target or "shaped").strip().lower()
    if eff_pub_macro_target not in ("shaped", "true_terminal"):
        raise ValueError(f"Unsupported pub_macro_target: {pub_macro_target!r}")
    all_wire_chunks: list[np.ndarray] = []
    all_wire_bytes: list[bytes] = []
    all_arrays_only = True
    all_privs: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_ep_acts: list[np.ndarray] = []
    all_logp: list[np.ndarray] = []
    all_adv: list[np.ndarray] = []
    all_ret: list[np.ndarray] = []
    all_pub_ret: list[np.ndarray] = []
    all_pub_mc_ret: list[np.ndarray] = []
    all_aux: list[np.ndarray] = []
    all_fh: list[np.ndarray] = []
    all_fh_mask: list[np.ndarray] = []
    all_dec: list[np.ndarray] = []
    all_tree_pi: list[np.ndarray] = []
    all_has_tree: list[np.ndarray] = []
    all_vine_v: list[np.ndarray] = []
    all_has_vine_v: list[np.ndarray] = []
    all_combat_res: list[np.ndarray] = []
    all_has_combat_res: list[np.ndarray] = []
    all_factored: list[np.ndarray] = []
    all_has_factored: list[np.ndarray] = []
    all_asc_tier: list[np.ndarray] = []
    all_distill_mask: list[np.ndarray] = []
    all_reanalyze_mask: list[np.ndarray] = []
    all_win_t: list[np.ndarray] = []
    all_dv_t: list[np.ndarray] = []
    all_dv_valid: list[np.ndarray] = []
    all_base_old_probs: list[np.ndarray] = []
    has_base_old_probs = False
    all_state_max_probs: list[np.ndarray] = []
    has_state_max_probs = False

    cpt_mode = str(combat_pub_target).strip().lower()
    is_factored_cv = cpt_mode == "factored_cv"
    eff_fc_alpha = float(np.clip(factored_cv_alpha, 0.0, 1.0))

    pending_center_updates: list[tuple[int, float, int | None]] = []

    for ep in episodes:
        wires = ep["wires"]
        w_view: np.ndarray | None = None
        if isinstance(wires, np.ndarray):
            t_len = int(wires.shape[0])
            if t_len == 0:
                continue
            w_arr = np.ascontiguousarray(wires, dtype=np.uint8)
            w_view = np.frombuffer(w_arr, dtype=_WIRE_DTYPE, count=t_len)
            decs = w_view["mode_decision"][:, 1].astype(np.int64)
            ep_asc_norm = float(w_view["tok_feats"][0, 1, 16])
            if all_arrays_only:
                all_wire_chunks.append(w_arr)
            else:
                all_wire_bytes.append(w_arr.tobytes())
        else:
            t_len = len(wires)
            if t_len == 0:
                continue
            if all_arrays_only and all_wire_chunks:
                for ch in all_wire_chunks:
                    all_wire_bytes.append(ch.tobytes())
                all_wire_chunks.clear()
            all_arrays_only = False
            decs = np.fromiter(
                (int.from_bytes(w[16392:16396], "little", signed=True) for w in wires),
                dtype=np.int64,
                count=t_len,
            )
            ep_asc_norm = float(np.frombuffer(wires[0], dtype=_WIRE_DTYPE, count=1)["tok_feats"][0, 1, 16])
            all_wire_bytes.extend(wires)
        ep_asc_lvl = max(0, min(20, int(round(ep_asc_norm * 20.0)))) if np.isfinite(ep_asc_norm) else 0
        ep_tier = ascension_to_tier(ep_asc_lvl)
        all_asc_tier.append(np.full((t_len,), ep_tier, dtype=np.int32))

        actions = np.asarray(ep["actions"], dtype=np.int64)
        logp = np.asarray(ep["log_probs"], dtype=np.float32)
        vals = np.asarray(ep["values"], dtype=np.float32)
        rews = np.asarray(ep["rewards"], dtype=np.float32)
        acts = np.asarray(ep["acts"], dtype=np.int32)
        hps = np.asarray(ep["hps"], dtype=np.float32)
        max_hps = np.maximum(np.asarray(ep["max_hps"], dtype=np.float32), 1.0)
        privs = np.asarray(ep["privs"], dtype=np.float32)
        mode = int(ep["mode"])

        adv = np.zeros(t_len, dtype=np.float32)
        ret = np.zeros(t_len, dtype=np.float32)
        pub_ret = np.zeros(t_len, dtype=np.float32)
        pub_mc_ret = np.zeros(t_len, dtype=np.float32)
        aux_t = np.zeros((t_len, 2), dtype=np.float32)
        fh_t = np.zeros((t_len, eff_fh_dims), dtype=np.float32)
        fh_m = np.zeros((t_len, eff_fh_dims), dtype=np.float32)
        fact_t = np.zeros((t_len, 3), dtype=np.float32)
        has_fact = np.zeros((t_len,), dtype=np.float32)
        win_t = np.zeros((t_len,), dtype=np.float32)
        dv_t = np.zeros((t_len,), dtype=np.float32)
        dv_valid = np.zeros((t_len,), dtype=np.float32)
        ep_cr_vals = ep.get("combat_res_targets")
        ep_has_cr = ep.get("has_combat_res")
        v_rhos = (
            np.asarray(ep["vtrace_rhos"], dtype=np.float32).reshape(t_len)
            if ep.get("vtrace_rhos") is not None
            else None
        )

        use_tactical_res = str(combat_pub_target).strip().lower() == "tactical_res"
        need_w_view = use_tactical_res or (eff_fh_mode == "horizon12")
        if need_w_view and w_view is None:
            w_view = np.frombuffer(b"".join(wires), dtype=_WIRE_DTYPE, count=t_len)
        wire_recs = w_view if use_tactical_res else None
        if eff_fh_mode == "horizon12" and w_view is not None:
            enemy_hp, n_alive, m_active, m_vids = _extract_enemy_wire_stats(w_view)
        else:
            enemy_hp = n_alive = m_active = m_vids = None

        spans = compute_fight_spans(decs, ep.get("battle_ids"))
        is_distill_ep = bool(ep.get("distill_only", False))
        is_reanalyze_ep = bool(ep.get("is_reanalyze", is_distill_ep))
        all_distill_mask.append(np.full((t_len,), is_distill_ep, dtype=bool))
        all_reanalyze_mask.append(np.full((t_len,), 1.0 if is_reanalyze_ep else 0.0, dtype=np.float32))
        if is_distill_ep:
            ret = np.asarray(ep.get("returns", np.zeros(t_len, dtype=np.float32)), dtype=np.float32).reshape(t_len)
            pub_ret = np.asarray(ep.get("pub_returns", np.zeros(t_len, dtype=np.float32)), dtype=np.float32).reshape(t_len)
            pub_mc_ret = np.asarray(ep.get("pub_mc_returns", pub_ret), dtype=np.float32).reshape(t_len)
            if ep.get("aux_targets") is not None:
                aux_t = np.asarray(ep["aux_targets"], dtype=np.float32).reshape(t_len, 2)
            if ep.get("fh_targets") is not None:
                raw_fh = np.asarray(ep["fh_targets"], dtype=np.float32)
                if raw_fh.ndim == 2 and raw_fh.shape[0] == t_len:
                    copy_d = min(eff_fh_dims, int(raw_fh.shape[1]))
                    fh_t[:, :copy_d] = raw_fh[:, :copy_d]
        elif mode == 0:
            # Combat practice episode: standalone fight GAE
            end_hp = float(ep["final_hp"])
            end_max = max(1.0, float(ep["final_max_hp"]))
            is_win = bool(ep["is_win"])
            hp_ret_ratio = float(np.clip(end_hp / end_max, 0.0, 1.5))
            win_f = 1.0 if is_win else 0.0
            hp_proxy = float(np.clip(0.25 * (end_hp / end_max) - 0.15, -0.45, 0.45))
            tactical_v = float(np.clip(win_f * (1.0 + _cfg.practice_hp_weight * min(1.0, hp_ret_ratio)), 0.0, 1.49))
            for s, e in spans:
                if is_factored_cv:
                    eff_dv = hp_proxy if is_win else 0.0
                    span_rews = rews[s:e].copy()
                    span_rews[-1] = 0.0
                    next_v = win_f * (1.0 + eff_dv)
                    f_adv, f_ret = _run_gae(
                        span_rews,
                        vals[s:e],
                        next_v,
                        combat_gamma,
                        combat_lam,
                        rhos=(v_rhos[s:e] if v_rhos is not None else None),
                        c_bar=vtrace_c_bar,
                    )
                    adv[s:e] = f_adv
                    ret[s:e] = np.clip(f_ret, 0.0, 1.49)
                    pub_ret[s:e] = float(np.clip(win_f * (1.0 + eff_dv), 0.0, 1.49))
                    pub_mc_ret[s:e] = pub_ret[s:e]
                    win_t[s:e] = win_f
                    dv_t[s:e] = eff_dv
                    dv_valid[s:e] = win_f
                    fh_span_rews = span_rews
                    fh_next_v = next_v
                else:
                    f_adv, f_ret = _run_gae(
                        rews[s:e],
                        vals[s:e],
                        0.0,
                        combat_gamma,
                        combat_lam,
                        rhos=(v_rhos[s:e] if v_rhos is not None else None),
                        c_bar=vtrace_c_bar,
                    )
                    adv[s:e] = f_adv
                    ret[s:e] = np.clip(f_ret, -1.49, 3.49)
                    if use_tactical_res and is_win and wire_recs is not None and float(combat_res_scale) > 0.0:
                        res_d = _compute_span_tactical_res_delta(
                            wire_recs[s],
                            wire_recs[e - 1],
                            int(actions[e - 1]),
                            float(max_hps[s]),
                            end_max,
                            int(acts[s]),
                            float(ep.get("final_floor", 0.0)),
                        )
                        pub_ret[s:e] = float(np.clip(tactical_v + float(combat_res_scale) * res_d, 0.0, 1.49))
                    else:
                        pub_ret[s:e] = tactical_v
                    pub_mc_ret[s:e] = pub_ret[s:e]
                    fh_span_rews = rews[s:e]
                    fh_next_v = 0.0
                aux_t[s:e, 0] = win_f
                aux_t[s:e, 1] = hp_ret_ratio
                if eff_fh_mode == "horizon12" and enemy_hp is not None and n_alive is not None and m_active is not None and m_vids is not None:
                    _fill_horizon12_fh_span(
                        fh_t,
                        fh_m,
                        s=s,
                        e=e,
                        horizon=eff_fh_horizon,
                        span_rews=fh_span_rews,
                        next_v=fh_next_v,
                        vals=vals,
                        hps=hps,
                        max_hps=max_hps,
                        end_hp=end_hp,
                        f_won=win_f,
                        combat_gamma=combat_gamma,
                        enemy_hp=enemy_hp,
                        n_alive=n_alive,
                        m_active=m_active,
                        m_vids=m_vids,
                    )
                else:
                    span_len = max(1, e - s)
                    fh_t[s:e, 0] = win_f
                    fh_t[s:e, 1] = hp_ret_ratio
                    fh_t[s:e, 2] = np.arange(e - s, 0, -1, dtype=np.float32) / float(span_len)
                    fh_t[s:e, 3] = np.clip((end_hp - hps[s:e]) / max_hps[s:e], -1.0, 1.0)
                    fh_m[s:e, : min(4, eff_fh_dims)] = 1.0
        else:
            # 1) Macro SMDP chain over indices where decision_type is out-of-combat
            macro_idx = np.flatnonzero((decs != 0) & (decs != 8))
            final_floor_f = float(ep["final_floor"])
            fls = np.asarray(ep.get("floors", [0.0] * t_len), dtype=np.float32)
            act3_clear_f = 1.0 if (final_floor_f >= 51.0 or bool(ep["is_win"])) else 0.0
            heart_win_f = 1.0 if (bool(ep["is_win"]) and final_floor_f >= 52.0) else 0.0
            if macro_idx.size > 0:
                n_m = int(macro_idx.size)
                m_rews = np.zeros(n_m, dtype=np.float32)
                for j in range(n_m):
                    pos = int(macro_idx[j])
                    nxt = int(macro_idx[j + 1]) if (j + 1) < n_m else t_len
                    m_rews[j] = float(rews[pos:nxt].sum())
                m_vals = vals[macro_idx]
                m_adv, m_ret = _run_gae(
                    m_rews,
                    m_vals,
                    0.0,
                    macro_gamma,
                    macro_lam,
                    rhos=(v_rhos[macro_idx] if v_rhos is not None else None),
                    c_bar=vtrace_c_bar,
                )
                adv[macro_idx] = m_adv
                clipped_m_ret = np.clip(m_ret, 0.0, 4.0) if is_factored_cv else np.clip(m_ret, -1.49, 3.49)
                ret[macro_idx] = clipped_m_ret
                if eff_pub_macro_target == "true_terminal":
                    if "true_rewards" not in ep:
                        raise KeyError(
                            "Episode dict missing 'true_rewards' required for pub_macro_target='true_terminal'"
                        )
                    t_rews = np.asarray(ep["true_rewards"], dtype=np.float64)
                    if t_rews.shape[0] != t_len:
                        raise ValueError(
                            f"true_rewards length {t_rews.shape[0]} != episode length {t_len}"
                        )
                    # Undiscounted Monte-Carlo future terminal return (zero shaping, zero v_priv bootstrap)
                    fut_true = np.cumsum(t_rews[::-1])[::-1].astype(np.float32)
                    mc_m_ret = np.clip(fut_true[macro_idx], 0.0, 4.0)
                    pub_mc_ret[macro_idx] = mc_m_ret
                    if float(pub_td_lam) < 1.0 - 1e-6:
                        raw_pmv = ep.get("pub_macro_values")
                        if raw_pmv is None:
                            raise KeyError(
                                "Episode dict missing 'pub_macro_values' required for pub_td_lam < 1.0"
                            )
                        pmv_arr = np.asarray(raw_pmv, dtype=np.float32).reshape(-1)
                        if pmv_arr.shape[0] == n_m:
                            pub_m_vals = pmv_arr
                        elif pmv_arr.shape[0] == t_len:
                            pub_m_vals = pmv_arr[macro_idx]
                        else:
                            raise ValueError(
                                f"pub_macro_values length {pmv_arr.shape[0]} != macro_idx ({n_m}) or episode length ({t_len})"
                            )
                        m_true_rews = np.zeros(n_m, dtype=np.float32)
                        for j in range(n_m):
                            pos = int(macro_idx[j])
                            nxt = int(macro_idx[j + 1]) if (j + 1) < n_m else t_len
                            m_true_rews[j] = float(t_rews[pos:nxt].sum())
                        _, m_pub_td_ret = _run_gae(
                            m_true_rews,
                            pub_m_vals,
                            0.0,
                            1.0,
                            float(pub_td_lam),
                            rhos=(v_rhos[macro_idx] if v_rhos is not None else None),
                            c_bar=vtrace_c_bar,
                        )
                        pub_ret[macro_idx] = np.clip(m_pub_td_ret, 0.0, 4.0)
                    else:
                        pub_ret[macro_idx] = mc_m_ret
                else:
                    pub_ret[macro_idx] = clipped_m_ret
                    pub_mc_ret[macro_idx] = clipped_m_ret
                aux_t[macro_idx, 0] = 1.0 if ep["is_win"] else 0.0
                aux_t[macro_idx, 1] = float(np.clip(final_floor_f / 55.0, 0.0, 1.5))
                fact_t[macro_idx, 0] = np.clip((final_floor_f - fls[macro_idx]) / 55.0, 0.0, 1.2)
                fact_t[macro_idx, 1] = act3_clear_f
                fact_t[macro_idx, 2] = heart_win_f
                has_fact[macro_idx] = 1.0

            # 2) Combat chain over each contiguous fight span [s, e)
            for s, e in spans:
                f_act = int(acts[s])
                if e < t_len:
                    v_post = float(vals[e]) + float(rews[e - 1])
                    f_won = 1.0
                    end_hp = float(hps[e])
                    end_max = max(1.0, float(max_hps[e]))
                else:
                    v_post = float(rews[e - 1])
                    f_won = 1.0 if (bool(ep["is_win"]) or bool(ep.get("last_battle_won", False))) else 0.0
                    end_hp = float(ep["final_hp"])
                    end_max = max(1.0, float(ep["final_max_hp"]))

                tier_arg = ep_tier if asc_bucket_norm else None
                center = fight_center.get(f_act, tier_arg) if fight_center is not None else 0.0
                pending_center_updates.append((f_act, v_post, tier_arg))

                span_rews = rews[s:e].copy()
                span_rews[-1] = 0.0
                hp_ret_ratio = float(np.clip(end_hp / end_max, 0.0, 1.5))
                if is_factored_cv:
                    is_final_boss = (e == t_len) and bool(ep["is_win"]) and (f_act >= 3)
                    hp_proxy = float(np.clip(0.25 * (end_hp / end_max) - 0.15, -0.45, 0.45))
                    has_cr = (
                        ep_has_cr is not None
                        and ep_cr_vals is not None
                        and len(ep_has_cr) > s
                        and len(ep_cr_vals) > s
                        and float(ep_has_cr[s]) > 0.5
                        and np.isfinite(float(ep_cr_vals[s]))
                    )
                    if f_won < 0.5:
                        eff_dv = 0.0
                        dv_v_flag = 0.0
                    elif is_final_boss:
                        eff_dv = 0.0
                        dv_v_flag = 1.0
                    elif eff_fc_alpha > 0.0 and has_cr:
                        dv_macro = float(np.clip(float(ep_cr_vals[s]), -0.45, 0.45))
                        eff_dv = float(np.clip(eff_fc_alpha * dv_macro + (1.0 - eff_fc_alpha) * hp_proxy, -0.45, 0.45))
                        dv_v_flag = 1.0
                    else:
                        eff_dv = hp_proxy
                        dv_v_flag = 1.0
                    next_v = f_won * (1.0 + eff_dv)
                    f_adv, f_ret = _run_gae(
                        span_rews,
                        vals[s:e],
                        next_v,
                        combat_gamma,
                        combat_lam,
                        rhos=(v_rhos[s:e] if v_rhos is not None else None),
                        c_bar=vtrace_c_bar,
                    )
                    adv[s:e] = f_adv
                    ret[s:e] = np.clip(f_ret, 0.0, 1.49)
                    pub_ret[s:e] = float(np.clip(f_won * (1.0 + eff_dv), 0.0, 1.49))
                    pub_mc_ret[s:e] = pub_ret[s:e]
                    win_t[s:e] = f_won
                    dv_t[s:e] = eff_dv
                    dv_valid[s:e] = dv_v_flag
                else:
                    next_v = v_post - center
                    f_adv, f_ret = _run_gae(
                        span_rews,
                        vals[s:e],
                        next_v,
                        combat_gamma,
                        combat_lam,
                        rhos=(v_rhos[s:e] if v_rhos is not None else None),
                        c_bar=vtrace_c_bar,
                    )
                    adv[s:e] = f_adv
                    ret[s:e] = np.clip(f_ret, -1.49, 3.49)

                    if cpt_mode == "macro_cont":
                        pub_ret[s:e] = float(np.clip(v_post, 0.05, 3.49)) if f_won > 0.5 else 0.0
                    elif cpt_mode == "tactical_res":
                        base_tac = f_won * (1.0 + _cfg.practice_hp_weight * min(1.0, hp_ret_ratio))
                        if f_won > 0.5 and wire_recs is not None and float(combat_res_scale) > 0.0:
                            res_d = _compute_span_tactical_res_delta(
                                wire_recs[s],
                                wire_recs[e - 1],
                                int(actions[e - 1]),
                                float(max_hps[s]),
                                end_max,
                                f_act,
                                float(fls[s]),
                                post_fight_rec=(wire_recs[e] if e < t_len else None),
                            )
                            pub_ret[s:e] = float(np.clip(base_tac + float(combat_res_scale) * res_d, 0.0, 1.49))
                        else:
                            pub_ret[s:e] = float(np.clip(base_tac, 0.0, 1.49))
                    else:
                        pub_ret[s:e] = float(np.clip(f_won * (1.0 + _cfg.practice_hp_weight * min(1.0, hp_ret_ratio)), 0.0, 1.49))
                pub_mc_ret[s:e] = pub_ret[s:e]
                aux_t[s:e, 0] = f_won
                aux_t[s:e, 1] = hp_ret_ratio
                if eff_fh_mode == "horizon12" and enemy_hp is not None and n_alive is not None and m_active is not None and m_vids is not None:
                    _fill_horizon12_fh_span(
                        fh_t,
                        fh_m,
                        s=s,
                        e=e,
                        horizon=eff_fh_horizon,
                        span_rews=span_rews,
                        next_v=next_v,
                        vals=vals,
                        hps=hps,
                        max_hps=max_hps,
                        end_hp=end_hp,
                        f_won=f_won,
                        combat_gamma=combat_gamma,
                        enemy_hp=enemy_hp,
                        n_alive=n_alive,
                        m_active=m_active,
                        m_vids=m_vids,
                    )
                else:
                    span_len = max(1, e - s)
                    fh_t[s:e, 0] = f_won
                    fh_t[s:e, 1] = hp_ret_ratio
                    fh_t[s:e, 2] = np.arange(e - s, 0, -1, dtype=np.float32) / float(span_len)
                    fh_t[s:e, 3] = np.clip((end_hp - hps[s:e]) / max_hps[s:e], -1.0, 1.0)
                    fh_m[s:e, : min(4, eff_fh_dims)] = 1.0

        all_privs.append(privs)
        all_actions.append(actions)
        all_ep_acts.append(acts)
        all_logp.append(logp)
        all_adv.append(adv)
        all_ret.append(ret)
        all_pub_ret.append(pub_ret)
        all_pub_mc_ret.append(pub_mc_ret)
        all_aux.append(aux_t)
        all_fh.append(fh_t)
        all_fh_mask.append(fh_m)
        all_dec.append(decs)
        all_factored.append(fact_t)
        all_has_factored.append(has_fact)
        all_win_t.append(win_t)
        all_dv_t.append(dv_t)
        all_dv_valid.append(dv_valid)
        bop_ep = ep.get("base_old_probs")
        if bop_ep is not None:
            has_base_old_probs = True
            all_base_old_probs.append(np.asarray(bop_ep, dtype=np.float32).reshape(t_len))
        else:
            all_base_old_probs.append(np.exp(np.clip(logp, -20.0, 0.0)).astype(np.float32))
        smp_ep = ep.get("state_max_probs")
        if smp_ep is not None:
            has_state_max_probs = True
            all_state_max_probs.append(np.asarray(smp_ep, dtype=np.float32).reshape(t_len))
        else:
            all_state_max_probs.append(np.full((t_len,), -1.0, dtype=np.float32))
        if "tree_pis" in ep and ep["tree_pis"] is not None:
            ht_arr = np.asarray(ep["has_tree_pi"], dtype=np.float32).reshape(t_len)
            all_has_tree.append(ht_arr)
            if float(ht_arr.sum()) > 0.0:
                all_tree_pi.append(np.asarray(ep["tree_pis"], dtype=np.float32).reshape(t_len, N_CANDS))
            else:
                all_tree_pi.append(np.zeros((t_len, N_CANDS), dtype=np.float32))
        else:
            all_tree_pi.append(np.zeros((t_len, N_CANDS), dtype=np.float32))
            all_has_tree.append(np.zeros((t_len,), dtype=np.float32))
        if ep.get("vine_v_targets") is not None and ep.get("has_vine_v") is not None:
            hv_arr = np.asarray(ep["has_vine_v"], dtype=np.float32).reshape(t_len)
            all_has_vine_v.append(hv_arr)
            if float(hv_arr.sum()) > 0.0:
                all_vine_v.append(np.asarray(ep["vine_v_targets"], dtype=np.float32).reshape(t_len))
            else:
                all_vine_v.append(np.zeros((t_len,), dtype=np.float32))
        else:
            all_vine_v.append(np.zeros((t_len,), dtype=np.float32))
            all_has_vine_v.append(np.zeros((t_len,), dtype=np.float32))
        if ep.get("combat_res_targets") is not None and ep.get("has_combat_res") is not None and not bool(ep.get("distill_only", False)):
            hr_arr = np.asarray(ep["has_combat_res"], dtype=np.float32).reshape(t_len)
            all_has_combat_res.append(hr_arr)
            if float(hr_arr.sum()) > 0.0:
                all_combat_res.append(np.asarray(ep["combat_res_targets"], dtype=np.float32).reshape(t_len))
            else:
                all_combat_res.append(np.zeros((t_len,), dtype=np.float32))
        else:
            all_combat_res.append(np.zeros((t_len,), dtype=np.float32))
            all_has_combat_res.append(np.zeros((t_len,), dtype=np.float32))

    if fight_center is not None:
        for f_act, v_post, tier_arg in pending_center_updates:
            fight_center.update(f_act, v_post, tier_arg)

    if pre_unpacked_obs is not None:
        np_views, t_views = pre_unpacked_obs
        batch: dict[str, Any] = dict(np_views)
        batch["_pinned_tensors"] = t_views
    elif pinned_unpacker is not None and all_arrays_only and all_wire_chunks:
        np_views, t_views = pinned_unpacker.unpack_chunks(all_wire_chunks, all_privs)
        batch = dict(np_views)
        batch["_pinned_tensors"] = t_views
    elif all_arrays_only and all_wire_chunks:
        priv_cat = np.concatenate(all_privs, axis=0)
        wires_cat = np.concatenate(all_wire_chunks, axis=0)
        batch = decode_wire_contiguous(
            wires_cat,
            int(wires_cat.shape[0]),
            privs=priv_cat,
            copy=True,
            int32_indices=int32_indices,
        )
    else:
        priv_cat = np.concatenate(all_privs, axis=0)
        batch = decode_wire_batch(all_wire_bytes, privs=priv_cat, copy=True, int32_indices=int32_indices)
    adv_cat = np.concatenate(all_adv, axis=0).astype(np.float32)
    ret_cat = np.concatenate(all_ret, axis=0).astype(np.float32)
    dec_cat = np.concatenate(all_dec, axis=0)

    # Normalize advantages separately for combat (`dec in (0, 8)`) and macro (`~is_combat`),
    # optionally stratified by Wave 4A Ascension difficulty tier (`asc_bucket_norm=True`)
    # with safe fallback to the unstratified bucket when a tier has < 16 non-trivial frames.
    is_combat_arr = (dec_cat == 0) | (dec_cat == 8)
    distill_cat = np.concatenate(all_distill_mask, axis=0) if all_distill_mask else np.zeros_like(dec_cat, dtype=bool)
    is_nt_arr = ((batch["cand_mask"] >= 0.5).sum(axis=1) > 1) & (~distill_cat)
    asc_tier_cat = np.concatenate(all_asc_tier, axis=0) if all_asc_tier else np.zeros_like(dec_cat, dtype=np.int32)
    for mask in (is_combat_arr, ~is_combat_arr):
        stat_mask = mask & is_nt_arr
        if int(stat_mask.sum()) < 2:
            stat_mask = mask & (~distill_cat)
        if int(stat_mask.sum()) < 2:
            continue
        sub_g = adv_cat[stat_mask]
        mean_g = float(sub_g.mean())
        std_g = float(sub_g.std())
        if not asc_bucket_norm:
            if std_g > 1e-6:
                adv_cat[mask] = (adv_cat[mask] - mean_g) / (std_g + 1e-8)
            else:
                adv_cat[mask] = adv_cat[mask] - mean_g
        else:
            for tier_val in np.unique(asc_tier_cat[mask]):
                t_mask = mask & (asc_tier_cat == tier_val)
                t_stat = t_mask & is_nt_arr
                if int(t_stat.sum()) >= 16:
                    sub_t = adv_cat[t_stat]
                    mean_t = float(sub_t.mean())
                    std_t = float(sub_t.std())
                else:
                    mean_t, std_t = mean_g, std_g
                if std_t > 1e-6:
                    adv_cat[t_mask] = (adv_cat[t_mask] - mean_t) / (std_t + 1e-8)
                else:
                    adv_cat[t_mask] = adv_cat[t_mask] - mean_t

    if np.any(distill_cat):
        adv_cat[distill_cat] = 0.0
    batch["actions"] = np.concatenate(all_actions, axis=0).astype(np.int64)
    batch["acts"] = np.concatenate(all_ep_acts, axis=0).astype(np.int32)
    batch["old_log_probs"] = np.concatenate(all_logp, axis=0).astype(np.float32)
    batch["advantages"] = np.clip(adv_cat, -10.0, 10.0).astype(np.float32)
    batch["returns"] = ret_cat.astype(np.float32)
    batch["pub_returns"] = np.concatenate(all_pub_ret, axis=0).astype(np.float32)
    batch["pub_mc_returns"] = np.concatenate(all_pub_mc_ret, axis=0).astype(np.float32)
    batch["aux_targets"] = np.concatenate(all_aux, axis=0).astype(np.float32)
    batch["fh_targets"] = np.concatenate(all_fh, axis=0).astype(np.float32)
    batch["fh_masks"] = np.concatenate(all_fh_mask, axis=0).astype(np.float32)
    batch["factored_targets"] = np.concatenate(all_factored, axis=0).astype(np.float32)
    batch["has_factored"] = np.concatenate(all_has_factored, axis=0).astype(np.float32)
    batch["tree_pis"] = np.concatenate(all_tree_pi, axis=0).astype(np.float32)
    batch["has_tree_pi"] = np.concatenate(all_has_tree, axis=0).astype(np.float32)
    batch["vine_v_targets"] = np.concatenate(all_vine_v, axis=0).astype(np.float32)
    batch["has_vine_v"] = np.concatenate(all_has_vine_v, axis=0).astype(np.float32)
    batch["combat_res_targets"] = np.concatenate(all_combat_res, axis=0).astype(np.float32)
    batch["has_combat_res"] = np.concatenate(all_has_combat_res, axis=0).astype(np.float32)
    batch["is_reanalyze"] = (
        np.concatenate(all_reanalyze_mask, axis=0).astype(np.float32)
        if all_reanalyze_mask
        else np.zeros((int(batch["actions"].shape[0]),), dtype=np.float32)
    )
    batch["win_targets"] = (
        np.concatenate(all_win_t, axis=0).astype(np.float32)
        if all_win_t
        else np.zeros((int(batch["actions"].shape[0]),), dtype=np.float32)
    )
    batch["dv_targets"] = (
        np.concatenate(all_dv_t, axis=0).astype(np.float32)
        if all_dv_t
        else np.zeros((int(batch["actions"].shape[0]),), dtype=np.float32)
    )
    batch["dv_valid"] = (
        np.concatenate(all_dv_valid, axis=0).astype(np.float32)
        if all_dv_valid
        else np.zeros((int(batch["actions"].shape[0]),), dtype=np.float32)
    )
    if has_base_old_probs and all_base_old_probs:
        batch["base_old_probs"] = np.concatenate(all_base_old_probs, axis=0).astype(np.float32)
    if has_state_max_probs and all_state_max_probs:
        batch["state_max_probs"] = np.concatenate(all_state_max_probs, axis=0).astype(np.float32)
    return batch
