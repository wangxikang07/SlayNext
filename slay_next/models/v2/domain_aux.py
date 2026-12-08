"""Pure-PyTorch Zero-Init `SlayDomainAuxV2` domain-knowledge residual encoder for `UnifiedNetV2`.

Adds deterministic, public-only, anti-clairvoyant, ONNX-opset-17-safe Ironclad & macro-economy
domain features directly into `e_core` and global summary `g` with zero-initialized final
output projections so checkpoint warm-starts preserve exact step-0 behavioral equivalence.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from slay_next.models._schema_constants import (
    CANONICAL_POWERS,
    CANONICAL_RELICS,
    UNIFIED_CARD_BASE,
    UNIFIED_POWER_BASE,
    UNIFIED_RELIC_BASE,
    VOCAB_SIZE,
)
from slay_next.models.content_table import load_content_prior
from slay_next.models.v2.blocks import _work_dtype

_DURATION_POWER_NAMES: tuple[str, ...] = (
    "vulnerable",
    "weak",
    "frail",
    "intangible",
    "buffer",
    "artifact",
    "explosive",
    "fading",
    "thebomb",
    "blur",
    "drawreduction",
    "losestrength",
    "losedexterity",
)


def _hypergeom_p0_8(m: torch.Tensor, n: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Probability of drawing 0 targets in `k` draws without replacement from `n` cards with `m` targets.

    Uses a static 8-step loop (`k` clamped <= 8) with zero `lgamma`, zero NaN on empty piles,
    and full ONNX opset 17 compatibility.
    """
    n_c = n.clamp(min=0.0)
    m_c = torch.minimum(m.clamp(min=0.0), n_c)
    n_eff = torch.minimum(k.clamp(min=0.0), n_c)
    p0 = torch.ones_like(n_c)
    ones = torch.ones_like(n_c)
    for i in range(8):
        step = float(i)
        act = step < n_eff
        num = (n_c - m_c - step).clamp(min=0.0)
        den = (n_c - step).clamp(min=1.0)
        p0 = p0 * torch.where(act, num / den, ones)
    return p0


def _load_schema_lookups(vocab_size: int) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    """Load `schema/unified_schema.json` and build fail-fast card/relic/power vocab lookups."""
    schema_path = Path(__file__).resolve().parents[3] / "schema" / "unified_schema.json"
    if not schema_path.is_file():
        raise RuntimeError(f"SlayDomainAuxV2 missing unified schema file: {schema_path}")
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"SlayDomainAuxV2 failed to parse {schema_path}: {exc}") from exc
    if not isinstance(schema, dict) or "cards" not in schema:
        raise RuntimeError(f"SlayDomainAuxV2 invalid schema structure in {schema_path}")

    cards_raw = schema["cards"]
    if not isinstance(cards_raw, list) or not cards_raw:
        raise RuntimeError(f"SlayDomainAuxV2 schema['cards'] is empty or invalid in {schema_path}")

    card_ids: dict[str, int] = {}
    for idx, name in enumerate(cards_raw):
        vid = int(UNIFIED_CARD_BASE) + int(idx)
        if vid >= vocab_size:
            raise RuntimeError(f"Card '{name}' vocab id {vid} exceeds vocab_size={vocab_size}")
        card_ids[str(name)] = vid

    relic_ids: dict[str, int] = {}
    for idx, name in enumerate(CANONICAL_RELICS):
        vid = int(UNIFIED_RELIC_BASE) + int(idx)
        if vid >= vocab_size:
            raise RuntimeError(f"Relic '{name}' vocab id {vid} exceeds vocab_size={vocab_size}")
        relic_ids[str(name)] = vid

    power_ids: dict[str, int] = {}
    for idx, name in enumerate(CANONICAL_POWERS):
        vid = int(UNIFIED_POWER_BASE) + int(idx)
        if vid >= vocab_size:
            raise RuntimeError(f"Power '{name}' vocab id {vid} exceeds vocab_size={vocab_size}")
        power_ids[str(name)] = vid

    return card_ids, relic_ids, power_ids


def _resolve_id(table: dict[str, int], kind: str, name: str) -> int:
    if name not in table:
        raise RuntimeError(f"SlayDomainAuxV2 failed to resolve {kind} '{name}' from unified schema")
    return int(table[name])


class SlayDomainAuxV2(nn.Module):
    """Zero-initialized public-only Slay the Spire Ironclad & macro domain feature module."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int = VOCAB_SIZE,
        content_table: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)

        card_ids, relic_ids, power_ids = _load_schema_lookups(self.vocab_size)

        # Resolve and validate every referenced card / relic / power at construction time
        self._cid_defends = tuple(
            _resolve_id(card_ids, "card", n) for n in ("Defend_R", "Defend_G", "Defend_B", "Defend_P")
        )
        self._cid_second_wind = _resolve_id(card_ids, "card", "SecondWind")
        self._cid_fiend_fire = _resolve_id(card_ids, "card", "FiendFire")
        self._cid_burning_pact = _resolve_id(card_ids, "card", "BurningPact")
        self._cid_true_grit = _resolve_id(card_ids, "card", "TrueGrit")
        self._cid_sever_soul = _resolve_id(card_ids, "card", "SeverSoul")
        self._cid_offering = _resolve_id(card_ids, "card", "Offering")
        self._cid_bloodletting = _resolve_id(card_ids, "card", "Bloodletting")
        self._cid_hemokinesis = _resolve_id(card_ids, "card", "Hemokinesis")
        self._cid_body_slam = _resolve_id(card_ids, "card", "BodySlam")
        self._cid_entrench = _resolve_id(card_ids, "card", "Entrench")
        self._cid_feed = _resolve_id(card_ids, "card", "Feed")
        self._cid_whirlwind = _resolve_id(card_ids, "card", "Whirlwind")
        self._cid_slimed = _resolve_id(card_ids, "card", "Slimed")
        self._cid_clash = _resolve_id(card_ids, "card", "Clash")
        self._cid_normality = _resolve_id(card_ids, "card", "Normality")
        self._cid_signature_move = _resolve_id(card_ids, "card", "SignatureMove")
        self._cid_reflex = _resolve_id(card_ids, "card", "Reflex")
        self._cid_tactician = _resolve_id(card_ids, "card", "Tactician")
        self._cid_deus_ex_machina = _resolve_id(card_ids, "card", "DeusExMachina")

        self._rid_smiling_mask = _resolve_id(relic_ids, "relic", "smilingmask")
        self._rid_membership_card = _resolve_id(relic_ids, "relic", "membershipcard")
        self._rid_the_courier = _resolve_id(relic_ids, "relic", "thecourier")
        self._rid_regal_pillow = _resolve_id(relic_ids, "relic", "regalpillow")
        self._rid_dream_catcher = _resolve_id(relic_ids, "relic", "dreamcatcher")
        self._rid_eternal_feather = _resolve_id(relic_ids, "relic", "eternalfeather")
        self._rid_coffee_dripper = _resolve_id(relic_ids, "relic", "coffeedripper")
        self._rid_pennib = _resolve_id(relic_ids, "relic", "pennib")
        self._rid_nunchaku = _resolve_id(relic_ids, "relic", "nunchaku")
        self._rid_inkbottle = _resolve_id(relic_ids, "relic", "inkbottle")
        self._rid_happyflower = _resolve_id(relic_ids, "relic", "happyflower")
        self._rid_incenseburner = _resolve_id(relic_ids, "relic", "incenseburner")
        self._rid_sundial = _resolve_id(relic_ids, "relic", "sundial")
        self._rid_girya = _resolve_id(relic_ids, "relic", "girya")
        self._rid_omamori = _resolve_id(relic_ids, "relic", "omamori")
        self._rid_necronomicon = _resolve_id(relic_ids, "relic", "necronomicon")
        self._rid_orichalcum = _resolve_id(relic_ids, "relic", "orichalcum")
        self._rid_pocketwatch = _resolve_id(relic_ids, "relic", "pocketwatch")
        self._rid_art_of_war = _resolve_id(relic_ids, "relic", "artofwar")
        self._rid_velvet_choker = _resolve_id(relic_ids, "relic", "velvetchoker")
        self._rid_red_skull = _resolve_id(relic_ids, "relic", "redskull")
        self._rid_meat_on_bone = _resolve_id(relic_ids, "relic", "meatonthebone")
        self._rid_dead_branch = _resolve_id(relic_ids, "relic", "deadbranch")
        self._rid_snecko_eye = _resolve_id(relic_ids, "relic", "sneckoeye")
        self._rid_runic_pyramid = _resolve_id(relic_ids, "relic", "runicpyramid")
        self._rid_ice_cream = _resolve_id(relic_ids, "relic", "icecream")
        self._rid_the_abacus = _resolve_id(relic_ids, "relic", "theabacus")
        self._rid_chemical_x = _resolve_id(relic_ids, "relic", "chemicalx")
        self._rid_medical_kit = _resolve_id(relic_ids, "relic", "medicalkit")
        self._rid_blue_candle = _resolve_id(relic_ids, "relic", "bluecandle")

        self._pid_draw_next = _resolve_id(power_ids, "power", "drawcardnextturn")
        self._pid_draw_red = _resolve_id(power_ids, "power", "drawreduction")
        self._pid_barricade = _resolve_id(power_ids, "power", "barricade")
        self._pid_blur = _resolve_id(power_ids, "power", "blur")
        self._pid_next_turn_block = _resolve_id(power_ids, "power", "nextturnblock")
        self._pid_energized = _resolve_id(power_ids, "power", "energized")
        self._pid_nodraw = _resolve_id(power_ids, "power", "nodraw")
        self._pid_fnp = _resolve_id(power_ids, "power", "feelnopain")
        self._pid_de = _resolve_id(power_ids, "power", "darkembrace")
        self._pid_corruption = _resolve_id(power_ids, "power", "corruption")
        self._pid_rupture = _resolve_id(power_ids, "power", "rupture")
        self._pid_pennib = _resolve_id(power_ids, "power", "pennib")
        self._pid_minion = _resolve_id(power_ids, "power", "minion")
        self._pid_unawakened = _resolve_id(power_ids, "power", "unawakened")

        # Build [vocab_size, 5] static card category table: (block, attack, curse_status, draw, power)
        if content_table is None:
            _, ct_np = load_content_prior()
            ct = torch.from_numpy(ct_np).float()
        else:
            ct = content_table.detach().float().cpu()
        if ct.shape[0] < self.vocab_size:
            ct = torch.cat([ct, torch.zeros((self.vocab_size - ct.shape[0], ct.shape[1]), dtype=torch.float32)], dim=0)
        elif ct.shape[0] > self.vocab_size:
            ct = ct[: self.vocab_size]

        is_card = (ct[:, 0] > 0.5).float()
        card_cat = torch.zeros((self.vocab_size, 5), dtype=torch.float32)
        card_cat[:, 0] = (ct[:, 15] > 0.5).float() * is_card  # block
        for dv_id in self._cid_defends:
            card_cat[dv_id, 0] = 1.0
        card_cat[:, 1] = (ct[:, 5] > 0.5).float() * is_card   # attack
        card_cat[:, 2] = ((ct[:, 8] + ct[:, 9]) > 0.5).float() * is_card  # curse_status
        card_cat[:, 3] = (ct[:, 12] > 0.5).float() * is_card  # draw
        card_cat[:, 4] = (ct[:, 7] > 0.5).float() * is_card   # power
        self.register_buffer("card_cat_tbl", card_cat, persistent=False)
        card_bad_kind = torch.stack(
            [(ct[:, 9] > 0.5).float() * is_card, (ct[:, 8] > 0.5).float() * is_card], dim=-1
        )  # (status, curse)
        self.register_buffer("card_bad_kind_tbl", card_bad_kind, persistent=False)

        # Build [vocab_size, 1] duration-power mask (strictly non-boolean decaying powers)
        dur_tbl = torch.zeros((self.vocab_size, 1), dtype=torch.float32)
        for pname in _DURATION_POWER_NAMES:
            pid = _resolve_id(power_ids, "power", pname)
            dur_tbl[pid, 0] = 1.0
        self.register_buffer("is_duration_power_tbl", dur_tbl, persistent=False)

        # Sub-Block A: Global combat draw-forecast + macro economy MLP (36 -> 64 -> d_model)
        self.global_mlp = nn.Sequential(
            nn.LayerNorm(36, elementwise_affine=False),
            nn.Linear(36, 64),
            nn.SiLU(),
            nn.Linear(64, self.d_model, bias=False),
        )
        nn.init.zeros_(self.global_mlp[3].weight)

        # Sub-Block B1: Power stack-bucket & duration-threshold MLP (10 -> 48 -> d_model)
        self.pw_bucket_mlp = nn.Sequential(
            nn.LayerNorm(10, elementwise_affine=False),
            nn.Linear(10, 48),
            nn.SiLU(),
            nn.Linear(48, self.d_model, bias=False),
        )
        nn.init.zeros_(self.pw_bucket_mlp[3].weight)

        # Sub-Block B2: Relic armed/counter MLP -> global slot 0 & player-preview slot 1
        self.relic_armed_mlp = nn.Sequential(
            nn.LayerNorm(20, elementwise_affine=False),
            nn.Linear(20, 48),
            nn.SiLU(),
        )
        self.relic_g0_out = nn.Linear(48, self.d_model, bias=False)
        self.relic_g1_out = nn.Linear(48, self.d_model, bias=False)
        nn.init.zeros_(self.relic_g0_out.weight)
        nn.init.zeros_(self.relic_g1_out.weight)

        # Sub-Block C: Ironclad per-hand-slot synergy MLP (16 -> 48 -> d_model)
        self.ic_hand_mlp = nn.Sequential(
            nn.LayerNorm(16, elementwise_affine=False),
            nn.Linear(16, 48),
            nn.SiLU(),
            nn.Linear(48, self.d_model, bias=False),
        )
        nn.init.zeros_(self.ic_hand_mlp[3].weight)

    @staticmethod
    def _detect_combat_frame(tok_ints: torch.Tensor, decision_type: torch.Tensor) -> torch.Tensor:
        dec = decision_type.long().view(-1)
        has_mon = (tok_ints[:, 12:17, 0] == 4).any(dim=1)
        has_hand = (tok_ints[:, 2:12, 0] == 3).any(dim=1)
        return (dec == 0) | (dec == 8) | has_mon | has_hand

    @staticmethod
    def _has_relic(relic_ids: torch.Tensor, rid: int) -> torch.Tensor:
        return (relic_ids == rid).any(dim=1)

    @staticmethod
    def _relic_counter(relic_ids: torch.Tensor, relic_cnt: torch.Tensor, rid: int) -> tuple[torch.Tensor, torch.Tensor]:
        mask = relic_ids == rid
        has_r = mask.any(dim=1)
        cnt = torch.where(mask, relic_cnt, torch.zeros_like(relic_cnt)).max(dim=1).values
        return has_r, cnt

    def _parse_pw(
        self,
        pw_ints: torch.Tensor | None,
        pw_feats: torch.Tensor | None,
        n_core: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if pw_ints is None or pw_feats is None:
            return None
        pw_owner = pw_ints[:, :, 0].long()
        pw_vid = pw_ints[:, :, 1].long().clamp(0, self.vocab_size - 1)
        pw_valid = (pw_owner > 0) & (pw_owner < n_core) & (pw_vid > 0)
        pw_amt = torch.round(pw_feats[:, :, 0].float() * 10.0)
        return pw_owner, pw_vid, pw_valid, pw_amt

    @staticmethod
    def _player_power_amt(
        parsed_pw: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
        pid: int,
        b: int,
        device: torch.device,
    ) -> torch.Tensor:
        if parsed_pw is None:
            return torch.zeros((b,), dtype=torch.float32, device=device)
        pw_owner, pw_vid, pw_valid, pw_amt = parsed_pw
        m = pw_valid & (pw_owner == 1) & (pw_vid == pid)
        return torch.where(m, pw_amt, torch.zeros_like(pw_amt)).sum(dim=1)

    def _compute_global_features(
        self,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        pw_ints: torch.Tensor | None,
        pw_feats: torch.Tensor | None,
        decision_type: torch.Tensor,
    ) -> torch.Tensor:
        b = tok_ints.shape[0]
        dev = tok_ints.device
        n_core = tok_ints.shape[1]
        dec = decision_type.long().view(-1)
        is_combat = self._detect_combat_frame(tok_ints, dec)

        gf = tok_feats[:, 0, :].float()
        pf = tok_feats[:, 1, :].float()
        parsed_pw = self._parse_pw(pw_ints, pw_feats, n_core)

        relic_ids = pool_ids[:, 4].long().clamp(0, self.vocab_size - 1)
        has_pw_rel = self._has_relic(relic_ids, self._rid_pocketwatch).float()
        has_snecko = self._has_relic(relic_ids, self._rid_snecko_eye).float()
        has_ice_cream = self._has_relic(relic_ids, self._rid_ice_cream).float()
        has_pyramid = self._has_relic(relic_ids, self._rid_runic_pyramid).float()
        has_abacus = self._has_relic(relic_ids, self._rid_the_abacus)
        has_sundial = self._has_relic(relic_ids, self._rid_sundial)
        has_dead_branch = self._has_relic(relic_ids, self._rid_dead_branch).float()

        # --- 28 Combat dims ---
        draw_ids = pool_ids[:, 0].long().clamp(0, self.vocab_size - 1)
        disc_ids = pool_ids[:, 1].long().clamp(0, self.vocab_size - 1)
        exh_ids = pool_ids[:, 2].long().clamp(0, self.vocab_size - 1)

        draw_valid = draw_ids > 0
        disc_valid = disc_ids > 0
        n_d = draw_valid.float().sum(dim=1)
        n_s = disc_valid.float().sum(dim=1)
        n_ex = (exh_ids > 0).float().sum(dim=1)

        pw_draw_next = self._player_power_amt(parsed_pw, self._pid_draw_next, b, dev).clamp(min=0.0)
        pw_draw_red = self._player_power_amt(parsed_pw, self._pid_draw_red, b, dev).clamp(min=0.0)
        pocketwatch_armed = has_pw_rel * (gf[:, 30] <= 0.305).float()
        k_next = (5.0 + pw_draw_next - pw_draw_red + 2.0 * has_snecko + 3.0 * pocketwatch_armed).clamp(1.0, 8.0)

        r1 = torch.minimum(k_next, n_d)
        r2 = torch.minimum((k_next - n_d).clamp(min=0.0), n_s)

        cat_tbl = self.card_cat_tbl.to(device=dev, dtype=torch.float32)
        draw_cats = F.embedding(draw_ids, cat_tbl) * draw_valid.float().unsqueeze(-1)
        disc_cats = F.embedding(disc_ids, cat_tbl) * disc_valid.float().unsqueeze(-1)
        m_d = draw_cats.sum(dim=1)  # [B, 5]
        m_s = disc_cats.sum(dim=1)  # [B, 5]

        p0_d = _hypergeom_p0_8(m_d, n_d.unsqueeze(-1), r1.unsqueeze(-1))
        p0_s = _hypergeom_p0_8(m_s, n_s.unsqueeze(-1), r2.unsqueeze(-1))
        p_any = (
            (1.0 - p0_d * p0_s)
            * ((m_d + m_s) > 0.5).float()
            * (k_next.unsqueeze(-1) > 0.5).float()
        )  # [B, 5]

        # Expected counts (5 dims): block, attack, curse_status, zero_cost, high_cost(>=2)
        draw_cost = pool_feats[:, 0, :, 1].float()
        disc_cost = pool_feats[:, 1, :, 1].float()
        draw_not_bad = draw_cats[:, :, 2] < 0.5
        disc_not_bad = disc_cats[:, :, 2] < 0.5
        m_d_zero = (draw_valid & draw_not_bad & (draw_cost <= 0.01)).float().sum(dim=1)
        m_s_zero = (disc_valid & disc_not_bad & (disc_cost <= 0.01)).float().sum(dim=1)
        m_d_high = (draw_valid & (draw_cost >= 0.39)).float().sum(dim=1)
        m_s_high = (disc_valid & (disc_cost >= 0.39)).float().sum(dim=1)

        m_d_5 = torch.cat([m_d[:, :3], m_d_zero.unsqueeze(-1), m_d_high.unsqueeze(-1)], dim=-1)
        m_s_5 = torch.cat([m_s[:, :3], m_s_zero.unsqueeze(-1), m_s_high.unsqueeze(-1)], dim=-1)
        w1 = (r1 / n_d.clamp(min=1.0)).unsqueeze(-1)
        w2 = (r2 / n_s.clamp(min=1.0)).unsqueeze(-1)
        e_cnt_norm = (m_d_5 * w1 + m_s_5 * w2) / 5.0  # [B, 5]

        reshuffle_imminent = (n_d < k_next).float()
        cycle_turns = (n_d / k_next.clamp(min=1.0)) / 5.0

        pw_barricade = self._player_power_amt(parsed_pw, self._pid_barricade, b, dev) > 0.5
        pw_blur = self._player_power_amt(parsed_pw, self._pid_blur, b, dev) > 0.5
        barricade_or_blur = ((gf[:, 11] > 0.5) | pw_barricade | pw_blur).float()

        next_turn_block = self._player_power_amt(parsed_pw, self._pid_next_turn_block, b, dev).clamp(min=0.0) / 20.0
        energized = self._player_power_amt(parsed_pw, self._pid_energized, b, dev).clamp(min=0.0) / 5.0
        abacus_sundial_reshuf = (has_abacus | has_sundial).float() * reshuffle_imminent
        hand_len = (tok_ints[:, 2:12, 0] == 3).float().sum(dim=1) / 10.0
        pw_no_draw = self._player_power_amt(parsed_pw, self._pid_nodraw, b, dev) > 0.5
        no_draw = ((pf[:, 11] > 0.5) | pw_no_draw).float()

        combat_18 = torch.stack(
            [
                n_d / 20.0,
                n_s / 20.0,
                n_ex / 20.0,
                k_next / 8.0,
                reshuffle_imminent,
                cycle_turns,
                r1 / 8.0,
                r2 / 8.0,
                barricade_or_blur,
                next_turn_block,
                energized,
                has_ice_cream,
                has_pyramid,
                abacus_sundial_reshuf,
                has_dead_branch,
                has_snecko,
                hand_len,
                no_draw,
            ],
            dim=-1,
        )  # [B, 18]
        combat_28 = torch.cat([p_any, e_cnt_norm, combat_18], dim=-1) * is_combat.float().unsqueeze(-1)

        # --- 8 Macro dims ---
        master_ids = pool_ids[:, 3].long().clamp(0, self.vocab_size - 1)
        master_valid = master_ids > 0
        n_m = master_valid.float().sum(dim=1)
        m_cats = F.embedding(master_ids, cat_tbl) * master_valid.float().unsqueeze(-1)
        k5 = torch.full((b,), 5.0, dtype=torch.float32, device=dev)
        has_master = (n_m > 0.5).float()
        p0_blk_m = _hypergeom_p0_8(m_cats[:, :, 0].sum(dim=1), n_m, k5) * has_master
        p0_atk_m = _hypergeom_p0_8(m_cats[:, :, 1].sum(dim=1), n_m, k5) * has_master
        e_bad5_m = (m_cats[:, :, 2].sum(dim=1) * torch.minimum(n_m, k5) / n_m.clamp(min=1.0)) / 5.0
        unupg_cnt = (master_valid.float() * (1.0 - pool_feats[:, 3, :, 0].float().clamp(0.0, 1.0))).sum(dim=1)
        unupgraded_frac = unupg_cnt / n_m.clamp(min=1.0)

        # Shop removal affordability (H4.1)
        gold = gf[:, 27] * 500.0
        rem_cnt = torch.round(gf[:, 28].clamp(min=0.0) * 5.0)
        has_smiling = self._has_relic(relic_ids, self._rid_smiling_mask)
        has_member = self._has_relic(relic_ids, self._rid_membership_card)
        has_courier = self._has_relic(relic_ids, self._rid_the_courier)
        disc = torch.where(has_member, torch.full_like(gold, 0.5), torch.ones_like(gold)) * torch.where(
            has_courier, torch.full_like(gold, 0.8), torch.ones_like(gold)
        )
        removal_cost = torch.where(
            has_smiling,
            torch.full_like(gold, 50.0),
            torch.round((75.0 + 25.0 * rem_cnt) * disc),
        )
        can_afford_removal = (gold >= removal_cost - 0.5).float()
        gold_after_removal_norm = ((gold - removal_cost) / 500.0).clamp(-1.0, 2.0)

        # Act-3 Last-Shop Proxy (H4.2)
        act_is_3 = (gf[:, 25] >= 0.70) & (gf[:, 25] <= 0.80)
        route_valid = tok_ints[:, 22:29, 0] == 6
        has_route = route_valid.any(dim=1)
        route_shops = torch.where(
            route_valid,
            tok_feats[:, 22:29, 5].float(),
            torch.full_like(tok_feats[:, 22:29, 5].float(), -1.0),
        )
        max_shops = route_shops.max(dim=1).values
        act3_last_shop = (
            act_is_3
            & has_route
            & (dec != 1)
            & (max_shops < 0.05)
        ).float()

        # Campfire heal-relic synergy
        has_regal = self._has_relic(relic_ids, self._rid_regal_pillow).float()
        has_catcher = self._has_relic(relic_ids, self._rid_dream_catcher).float()
        has_feather = self._has_relic(relic_ids, self._rid_eternal_feather).float()
        has_dripper = self._has_relic(relic_ids, self._rid_coffee_dripper).float()
        missing_hp = (1.0 - gf[:, 0]).clamp(0.0, 1.0)
        campfire_synergy = (dec == 2).float() * (
            (1.0 - has_dripper) * (missing_hp + 0.35 * has_regal + 0.20 * has_catcher)
            - 0.25 * has_feather
        )

        macro_8 = torch.stack(
            [
                p0_blk_m,
                p0_atk_m,
                e_bad5_m,
                unupgraded_frac,
                can_afford_removal,
                gold_after_removal_norm,
                act3_last_shop,
                campfire_synergy,
            ],
            dim=-1,
        ) * (~is_combat).float().unsqueeze(-1)

        return torch.cat([combat_28, macro_8], dim=-1)

    def _compute_relic_features(
        self,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        decision_type: torch.Tensor,
    ) -> torch.Tensor:
        is_combat = self._detect_combat_frame(tok_ints, decision_type)
        is_combat_f = is_combat.float()
        gf = tok_feats[:, 0, :].float()

        relic_ids = pool_ids[:, 4].long().clamp(0, self.vocab_size - 1)
        # Java encodes unused counters as -1 / -2; clamp(min=0.0) before thresholding (H4.4)
        relic_cnt = pool_feats[:, 4, :, 0].float().clamp(min=0.0)

        has_pen, cnt_pen = self._relic_counter(relic_ids, relic_cnt, self._rid_pennib)
        pennib_9 = (has_pen & (cnt_pen >= 0.85)).float()
        pennib_8 = (has_pen & (cnt_pen >= 0.75) & (cnt_pen < 0.85)).float()

        has_nun, cnt_nun = self._relic_counter(relic_ids, relic_cnt, self._rid_nunchaku)
        nunchaku_9 = (has_nun & (cnt_nun >= 0.85)).float()

        has_ink, cnt_ink = self._relic_counter(relic_ids, relic_cnt, self._rid_inkbottle)
        inkbottle_9 = (has_ink & (cnt_ink >= 0.85)).float()

        has_hf, cnt_hf = self._relic_counter(relic_ids, relic_cnt, self._rid_happyflower)
        happyflower_2 = (has_hf & (cnt_hf >= 0.60)).float()

        has_ib, cnt_ib = self._relic_counter(relic_ids, relic_cnt, self._rid_incenseburner)
        incenseburner_5 = (has_ib & (cnt_ib >= 0.80)).float()

        has_sd, cnt_sd = self._relic_counter(relic_ids, relic_cnt, self._rid_sundial)
        sundial_2 = (has_sd & (cnt_sd >= 0.60)).float()

        has_gy, cnt_gy = self._relic_counter(relic_ids, relic_cnt, self._rid_girya)
        girya_lt3 = (has_gy & (cnt_gy < 0.95)).float()

        has_om, cnt_om = self._relic_counter(relic_ids, relic_cnt, self._rid_omamori)
        omamori_gt0 = (has_om & (cnt_om > 0.25)).float()

        has_nc, cnt_nc = self._relic_counter(relic_ids, relic_cnt, self._rid_necronomicon)
        necronomicon_active = (has_nc & (cnt_nc > 0.5)).float() * is_combat_f

        orichalcum_armed = self._has_relic(relic_ids, self._rid_orichalcum).float() * (gf[:, 5] <= 0.005).float() * is_combat_f
        pocketwatch_armed = (
            self._has_relic(relic_ids, self._rid_pocketwatch).float()
            * (gf[:, 30] <= 0.305).float()
            * is_combat_f
        )
        art_of_war = self._has_relic(relic_ids, self._rid_art_of_war).float() * is_combat_f
        velvet_choker_near_cap = (
            self._has_relic(relic_ids, self._rid_velvet_choker).float()
            * (gf[:, 30] >= 0.495).float()
            * is_combat_f
        )
        red_skull_active = (
            self._has_relic(relic_ids, self._rid_red_skull).float()
            * (gf[:, 0] <= 0.5005).float()
            * is_combat_f
        )

        meat_active = self._has_relic(relic_ids, self._rid_meat_on_bone).float() * (gf[:, 0] <= 0.5005).float()
        dead_branch = self._has_relic(relic_ids, self._rid_dead_branch).float()
        snecko_eye = self._has_relic(relic_ids, self._rid_snecko_eye).float()
        runic_pyramid = self._has_relic(relic_ids, self._rid_runic_pyramid).float()
        ice_cream = self._has_relic(relic_ids, self._rid_ice_cream).float()

        return torch.stack(
            [
                pennib_9,
                pennib_8,
                nunchaku_9,
                inkbottle_9,
                happyflower_2,
                incenseburner_5,
                sundial_2,
                girya_lt3,
                omamori_gt0,
                necronomicon_active,
                orichalcum_armed,
                pocketwatch_armed,
                art_of_war,
                velvet_choker_near_cap,
                red_skull_active,
                meat_active,
                dead_branch,
                snecko_eye,
                runic_pyramid,
                ice_cream,
            ],
            dim=-1,
        )

    def _compute_hand_features(
        self,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        pw_ints: torch.Tensor | None,
        pw_feats: torch.Tensor | None,
        core_valid: torch.Tensor,
        decision_type: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = tok_ints.shape[0]
        dev = tok_ints.device
        n_core = tok_ints.shape[1]
        is_combat = self._detect_combat_frame(tok_ints, decision_type)
        parsed_pw = self._parse_pw(pw_ints, pw_feats, n_core)

        gf = tok_feats[:, 0, :].float()
        pf = tok_feats[:, 1, :].float()
        hand_ids = tok_ints[:, 2:12, 1].long().clamp(0, self.vocab_size - 1)
        hand_valid = is_combat.unsqueeze(1) & (tok_ints[:, 2:12, 0] == 3) & core_valid[:, 2:12]
        cf = tok_feats[:, 2:12, :].float()

        is_attack = cf[:, :, 2] > 0.5
        is_skill = cf[:, :, 3] > 0.5
        is_non_atk = ~is_attack
        n_hand = hand_valid.float().sum(dim=1, keepdim=True)
        n_other_hand = (n_hand - 1.0).clamp(min=0.0)
        n_non_atk_other = ((hand_valid & is_non_atk).float().sum(dim=1, keepdim=True) - is_non_atk.float()).clamp(min=0.0)

        corruption_on = (gf[:, 15:16] > 0.5) | (
            self._player_power_amt(parsed_pw, self._pid_corruption, b, dev).unsqueeze(1) > 0.5
        )
        self_ex = (cf[:, :, 7] > 0.5) | (corruption_on & is_skill)
        is_sw_or_ss = (hand_ids == self._cid_second_wind) | (hand_ids == self._cid_sever_soul)
        is_ff = hand_ids == self._cid_fiend_fire
        is_1ex = (hand_ids == self._cid_burning_pact) | (hand_ids == self._cid_true_grit)

        other_exhausted = (
            is_sw_or_ss.float() * n_non_atk_other
            + is_ff.float() * n_other_hand
            + is_1ex.float() * (n_other_hand > 0.5).float()
        )
        exhaust_cnt = self_ex.float() + other_exhausted
        exhaust_cnt_norm = (exhaust_cnt / 10.0).clamp(0.0, 1.0)

        fnp_amt = torch.maximum(
            gf[:, 13:14] * 5.0,
            self._player_power_amt(parsed_pw, self._pid_fnp, b, dev).unsqueeze(1),
        ).clamp(min=0.0)
        fnp_block = (fnp_amt * exhaust_cnt / 30.0).clamp(0.0, 2.0)

        de_amt = torch.maximum(
            gf[:, 14:15] * 3.0,
            self._player_power_amt(parsed_pw, self._pid_de, b, dev).unsqueeze(1),
        ).clamp(min=0.0)
        de_draw = (de_amt * exhaust_cnt / 5.0).clamp(0.0, 2.0)

        rem_hand_before_draw = (n_hand - 1.0 - other_exhausted).clamp(min=0.0)
        hand10_overflow = (
            rem_hand_before_draw + de_amt * exhaust_cnt + (cf[:, :, 8] > 0.5).float() - 10.0
        ).clamp(min=0.0) / 5.0

        self_hp_loss = (
            6.0 * (hand_ids == self._cid_offering).float()
            + 3.0 * (hand_ids == self._cid_bloodletting).float()
            + 2.0 * (hand_ids == self._cid_hemokinesis).float()
        )
        hp = (gf[:, 1:2] * 120.0).clamp(min=1.0)
        self_hp_loss_frac = (self_hp_loss / hp).clamp(0.0, 2.0)
        self_hp_loss_lethal = ((self_hp_loss > 0.5) & (self_hp_loss >= hp)).float()

        has_rupture = (pf[:, 14:15] > 0.05) | (
            self._player_power_amt(parsed_pw, self._pid_rupture, b, dev).unsqueeze(1) > 0.5
        )
        rupture_trig = ((self_hp_loss > 0.5) & has_rupture).float()

        is_body_slam = hand_ids == self._cid_body_slam
        is_entrench = hand_ids == self._cid_entrench
        is_payoff = is_body_slam | is_entrench
        has_payoff = (hand_valid & is_payoff).any(dim=1, keepdim=True)
        payoff_with_block = is_payoff.float() * gf[:, 5:6].clamp(0.0, 2.0)
        blk_before_payoff = ((~is_payoff) & (cf[:, :, 12] > 0.01) & has_payoff).float()

        relic_ids = pool_ids[:, 4].long().clamp(0, self.vocab_size - 1)
        relic_cnt = pool_feats[:, 4, :, 0].float().clamp(min=0.0)
        has_pen, cnt_pen = self._relic_counter(relic_ids, relic_cnt, self._rid_pennib)
        pennib_active = (self._player_power_amt(parsed_pw, self._pid_pennib, b, dev) > 0.5) | (
            has_pen & (cnt_pen >= 0.85)
        )
        card_tot_dmg = cf[:, :, 10] * 50.0 * (cf[:, :, 11] * 5.0).clamp(min=1.0)
        atk_dmg = torch.where(hand_valid & is_attack, card_tot_dmg, torch.full_like(card_tot_dmg, -1.0))
        max_dmg = atk_dmg.max(dim=1, keepdim=True).values
        is_max_dmg_for_pen_nib = (
            pennib_active.unsqueeze(1) & hand_valid & is_attack & (atk_dmg > 0.0) & (atk_dmg >= max_dmg - 1e-3)
        ).float()

        # H4.5: Feed non-minion check via pw_ints on monster slots 12..16 for minion / unawakened
        mon_alive = tok_ints[:, 12:17, 0] == 4
        if parsed_pw is not None:
            pw_owner, pw_vid, pw_valid, _ = parsed_pw
            non_feed_pw = (pw_valid & ((pw_vid == self._pid_minion) | (pw_vid == self._pid_unawakened))).float()
            oh_pw = F.one_hot(pw_owner.clamp(0, n_core - 1), n_core).float().transpose(1, 2)
            slot_non_feed = torch.bmm(oh_pw, non_feed_pw.unsqueeze(-1)).squeeze(-1)[:, 12:17] > 0.5
            has_feedable_mon = (mon_alive & (~slot_non_feed)).any(dim=1, keepdim=True)
        else:
            has_feedable_mon = mon_alive.any(dim=1, keepdim=True)
        feed_non_minion_ok = ((hand_ids == self._cid_feed) & has_feedable_mon).float()

        # H4.5: Whirlwind effective X (energy + 2 * Chemical X)
        energy = (gf[:, 3:4] * 5.0).clamp(min=0.0)
        has_chem_x = self._has_relic(relic_ids, self._rid_chemical_x).float().unsqueeze(1)
        whirlwind_eff_x = ((hand_ids == self._cid_whirlwind).float() * (energy + 2.0 * has_chem_x) / 5.0).clamp(0.0, 2.0)

        bad_tbl = self.card_bad_kind_tbl.to(device=dev, dtype=torch.float32)
        hand_bad_kind = F.embedding(hand_ids, bad_tbl)
        is_status = hand_bad_kind[:, :, 0] > 0.5
        is_curse = hand_bad_kind[:, :, 1] > 0.5
        has_medical_kit = self._has_relic(relic_ids, self._rid_medical_kit).unsqueeze(1)
        has_blue_candle = self._has_relic(relic_ids, self._rid_blue_candle).unsqueeze(1)
        cost_ok = (cf[:, :, 0] * 5.0) <= (energy + 0.05)
        entangled_blk = is_attack & (gf[:, 22:23] > 0.5)
        has_non_atk_hand = (hand_valid & is_non_atk).any(dim=1, keepdim=True)
        clash_blk = (hand_ids == self._cid_clash) & has_non_atk_hand
        n_atk_hand = (hand_valid & is_attack).float().sum(dim=1, keepdim=True)
        sig_blk = (hand_ids == self._cid_signature_move) & (n_atk_hand > 1.5)
        passive_unplayable = (
            (hand_ids == self._cid_reflex)
            | (hand_ids == self._cid_tactician)
            | (hand_ids == self._cid_deus_ex_machina)
        )
        has_normality = (hand_valid & (hand_ids == self._cid_normality)).any(dim=1, keepdim=True)
        cards_played = gf[:, 30:31] * 10.0
        has_velvet_choker = self._has_relic(relic_ids, self._rid_velvet_choker).unsqueeze(1)
        cannot_play_cards = (has_velvet_choker & (cards_played >= 5.95)) | (has_normality & (cards_played >= 2.95))
        not_bad = ~(cf[:, :, 5] > 0.5)
        bad_playable = (
            ((hand_ids == self._cid_slimed) & cost_ok)
            | (is_status & (hand_ids != self._cid_slimed) & has_medical_kit)
            | (is_curse & has_blue_candle)
        )
        is_ethereal_or_status = ((cf[:, :, 6] > 0.5) | (cf[:, :, 5] > 0.5)).float()
        free_skill_corruption = (corruption_on & is_skill).float()
        eff_cost_norm = cf[:, :, 0].clamp(0.0, 2.0)
        is_playable = (
            (~cannot_play_cards)
            & (~passive_unplayable)
            & ((not_bad & cost_ok & (~entangled_blk) & (~clash_blk) & (~sig_blk)) | bad_playable)
        ).float()

        feats = torch.stack(
            [
                exhaust_cnt_norm,
                fnp_block,
                de_draw,
                hand10_overflow,
                self_hp_loss_frac,
                self_hp_loss_lethal,
                rupture_trig,
                payoff_with_block,
                blk_before_payoff,
                is_max_dmg_for_pen_nib,
                feed_non_minion_ok,
                whirlwind_eff_x,
                is_ethereal_or_status,
                free_skill_corruption,
                eff_cost_norm,
                is_playable,
            ],
            dim=-1,
        ) * hand_valid.float().unsqueeze(-1)
        return feats, hand_valid

    def apply_core(
        self,
        e_core: torch.Tensor,
        core_valid: torch.Tensor,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        pw_ints: torch.Tensor | None,
        pw_feats: torch.Tensor | None,
        decision_type: torch.Tensor,
    ) -> torch.Tensor:
        """Apply zero-init Sub-Block B (pw_bucket + relic_armed) and Sub-Block C (ic_hand) residuals to `e_core`."""
        dt = _work_dtype(e_core)
        n_core = e_core.shape[1]
        dev = e_core.device
        out = e_core

        # Sub-Block B1: Power stack-bucket & duration-threshold MLP scattered onto owner slots
        parsed_pw = self._parse_pw(pw_ints, pw_feats, n_core)
        if parsed_pw is not None:
            pw_owner, pw_vid, pw_valid, amt = parsed_pw
            dur_tbl = self.is_duration_power_tbl.to(device=dev, dtype=torch.float32)
            is_dur = F.embedding(pw_vid, dur_tbl).squeeze(-1)
            amt1 = (amt == 1.0).float()
            amt2 = (amt == 2.0).float()
            pw_x = torch.stack(
                [
                    amt1,
                    amt2,
                    (amt == 3.0).float(),
                    (amt >= 4.0).float(),
                    (amt < 0.0).float(),
                    (amt >= 29.5).float(),
                    amt1 * is_dur,
                    amt2 * is_dur,
                    (pw_owner == 1).float(),
                    ((pw_owner >= 12) & (pw_owner <= 16)).float(),
                ],
                dim=-1,
            ) * pw_valid.float().unsqueeze(-1)
            pw_w_dt = self.pw_bucket_mlp[1].weight.dtype
            pw_h = self.pw_bucket_mlp(pw_x.to(pw_w_dt)).to(dt) * pw_valid.to(dt).unsqueeze(-1)
            oh_pw = F.one_hot(pw_owner.clamp(0, n_core - 1), n_core).to(dt).transpose(1, 2)
            pw_delta = torch.bmm(oh_pw, pw_h) * core_valid.to(dt).unsqueeze(-1)
            out = out + pw_delta

        # Sub-Block B2: Relic armed/counter MLP onto slots 0 and 1
        rel_x = self._compute_relic_features(tok_ints, tok_feats, pool_ids, pool_feats, decision_type)
        rel_w_dt = self.relic_armed_mlp[1].weight.dtype
        rel_h = self.relic_armed_mlp(rel_x.to(rel_w_dt))
        g0_d = self.relic_g0_out(rel_h).to(dt) * core_valid[:, 0:1].to(dt)
        g1_d = self.relic_g1_out(rel_h).to(dt) * core_valid[:, 1:2].to(dt)
        rel_head = torch.stack([g0_d, g1_d], dim=1)  # [B, 2, D]
        out = out + F.pad(rel_head, (0, 0, 0, n_core - 2))

        # Sub-Block C: Ironclad per-hand-slot synergy MLP onto slots 2..11
        hand_x, hand_valid = self._compute_hand_features(
            tok_ints, tok_feats, pool_ids, pool_feats, pw_ints, pw_feats, core_valid, decision_type
        )
        hand_w_dt = self.ic_hand_mlp[1].weight.dtype
        hand_h = self.ic_hand_mlp(hand_x.to(hand_w_dt)).to(dt) * hand_valid.to(dt).unsqueeze(-1)
        out = out + F.pad(hand_h, (0, 0, 2, n_core - 12))

        return out

    def compute_global_delta(
        self,
        tok_ints: torch.Tensor,
        tok_feats: torch.Tensor,
        pool_ids: torch.Tensor,
        pool_feats: torch.Tensor,
        pw_ints: torch.Tensor | None,
        pw_feats: torch.Tensor | None,
        decision_type: torch.Tensor,
    ) -> torch.Tensor:
        """Compute zero-init Sub-Block A global delta `[B, d_model]` to add to `g`."""
        dt = _work_dtype(tok_feats)
        gx = self._compute_global_features(
            tok_ints, tok_feats, pool_ids, pool_feats, pw_ints, pw_feats, decision_type
        )
        g_w_dt = self.global_mlp[1].weight.dtype
        return self.global_mlp(gx.to(g_w_dt)).to(dt)


__all__ = ["SlayDomainAuxV2"]
