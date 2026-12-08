"""Static Content Prior Table (`[768, 24]`) for Epoch 8 Unified Entity Transformer.

Mirrors the unified vocabulary layout in `slay_next/rust_engine/src/preview.rs`:
  0:         PAD
  1..=369:   Cards (`CardId as u16 + 1`)
  370..=439: Monsters (`370 + monster_id`)
  440..=479: Potions (`440 + potion_idx`)
  480..=659: Relics (`480 + canonical_relic_idx`)
  660..=729: Events (`660 + event_id`)
  730..=739: Room Types
  740..=759: Bosses
  760..=767: Special Macro/Combat Actions
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from slay_next.models.deck_stats import (
    STATIC_CARD_DATA,
    TYPE_ATTACK,
    TYPE_CURSE,
    TYPE_POWER,
    TYPE_SKILL,
    TYPE_STATUS,
    is_starter_card,
    normalize_card_name,
)

from slay_next.models._schema_constants import (
    CANONICAL_POWERS,
    CANONICAL_RELICS,
    CONTENT_DIM,
    UNIFIED_ACTION_BASE,
    UNIFIED_BOSS_BASE,
    UNIFIED_CARD_BASE,
    UNIFIED_EVENT_BASE,
    UNIFIED_MONSTER_BASE,
    UNIFIED_POTION_BASE,
    UNIFIED_POWER_BASE,
    UNIFIED_RELIC_BASE,
    UNIFIED_ROOM_BASE,
    VOCAB_SIZE,
)

CONTENT_FEATURE_NAMES: tuple[str, ...] = (
    "kind_card",
    "kind_monster",
    "kind_potion",
    "kind_relic",
    "kind_other",
    "card_attack",
    "card_skill",
    "card_power",
    "card_curse",
    "card_status",
    "cost_base_norm",
    "cost_upg_norm",
    "card_is_draw",
    "role_frontload_atk",
    "role_aoe",
    "role_block",
    "role_scaling",
    "role_draw",
    "role_energy",
    "role_debuff",
    "role_exhaust",
    "is_starter",
    "elite_or_boss",
    "slot_norm",
)

DEFAULT_CONTENT_PATH = ROOT / "data" / "content_prior.json"


def _parse_rust_card_enum() -> list[str]:
    card_rs = ROOT / "slay_next" / "rust_engine" / "src" / "card.rs"
    if not card_rs.exists():
        return []
    text = card_rs.read_text(encoding="utf-8")
    m = re.search(r"pub enum CardId \{(.*?)\n\}", text, flags=re.DOTALL)
    if not m:
        return []
    names: list[str] = []
    for raw in m.group(1).splitlines():
        line = raw.split("//")[0].strip().rstrip(",").strip()
        if line:
            names.append(line)
    return names


def _load_card_roles() -> dict[str, list[float]]:
    roles_path = ROOT / "mod" / "src" / "main" / "resources" / "card_roles.json"
    if not roles_path.exists():
        return {}
    obj = json.loads(roles_path.read_text(encoding="utf-8"))
    roles = obj.get("roles", {})
    return {k.lower(): [float(x) for x in v[:8]] for k, v in roles.items()}


def _encode_cost_norm(c: int) -> float:
    if c < 0:
        return -0.25
    return min(1.5, float(c) / 3.0)


def build_content_table() -> tuple[tuple[str, ...], np.ndarray]:
    """Construct the deterministic `[VOCAB_SIZE, CONTENT_DIM]` float32 content prior table."""
    assert len(CONTENT_FEATURE_NAMES) == CONTENT_DIM
    table = np.zeros((VOCAB_SIZE, CONTENT_DIM), dtype=np.float32)

    card_names = _parse_rust_card_enum()
    roles_map = _load_card_roles()
    for idx, cname in enumerate(card_names):
        vid = UNIFIED_CARD_BASE + idx
        if vid >= UNIFIED_MONSTER_BASE:
            break
        clean, _ = normalize_card_name(cname)
        table[vid, 0] = 1.0  # kind_card
        ctype, base_c, upg_c, is_draw = STATIC_CARD_DATA.get(clean, (TYPE_SKILL, 1, 1, False))
        if ctype == TYPE_ATTACK:
            table[vid, 5] = 1.0
        elif ctype == TYPE_SKILL:
            table[vid, 6] = 1.0
        elif ctype == TYPE_POWER:
            table[vid, 7] = 1.0
        elif ctype == TYPE_CURSE:
            table[vid, 8] = 1.0
        elif ctype == TYPE_STATUS:
            table[vid, 9] = 1.0
        table[vid, 10] = _encode_cost_norm(base_c)
        table[vid, 11] = _encode_cost_norm(upg_c)
        table[vid, 12] = 1.0 if is_draw else 0.0
        rvec = roles_map.get(clean)
        if rvec:
            for r_i, val in enumerate(rvec[:8]):
                table[vid, 13 + r_i] = float(val)
        table[vid, 21] = 1.0 if is_starter_card(clean) else 0.0
        table[vid, 23] = float(idx) / max(1.0, float(len(card_names)))

    # Monsters 370..=439
    boss_ids = {23, 24, 25, 37, 38, 39, 52, 53, 54, 55, 58}
    elite_ids = {20, 21, 22, 34, 35, 36, 49, 50, 51, 56, 57}
    for mid in range(70):
        vid = UNIFIED_MONSTER_BASE + mid
        table[vid, 1] = 1.0  # kind_monster
        if mid in boss_ids:
            table[vid, 22] = 1.0
        elif mid in elite_ids:
            table[vid, 22] = 0.5
        table[vid, 23] = float(mid) / 70.0

    # Potions 440..=479
    for pid in range(40):
        vid = UNIFIED_POTION_BASE + pid
        table[vid, 2] = 1.0  # kind_potion
        table[vid, 23] = float(pid) / 40.0

    # Relics 480..=659
    boss_relic_names = {
        "blackblood", "ringsnake", "puredwater", "astrolabe", "blackstar",
        "bustedcrown", "callingbell", "coffeedripper", "cursedkey", "ectoplasm",
        "emptycage", "fusionhammer", "markofpain", "pandorasbox", "philosophersstone",
        "runiccube", "runicdome", "runicpyramid", "sacredbark", "slaverscollar",
        "sneckoeye", "sozu", "tinyhouse", "velvetchoker",
    }
    for rid in range(180):
        vid = UNIFIED_RELIC_BASE + rid
        table[vid, 3] = 1.0  # kind_relic
        if rid < len(CANONICAL_RELICS) and CANONICAL_RELICS[rid] in boss_relic_names:
            table[vid, 22] = 1.0
        table[vid, 23] = float(rid) / 180.0

    # Events, Rooms, Bosses, Special actions 660..=767 (preserve exact rows 0..767)
    for oid in range(UNIFIED_EVENT_BASE, UNIFIED_POWER_BASE):
        table[oid, 4] = 1.0  # kind_other
        if UNIFIED_BOSS_BASE <= oid < UNIFIED_ACTION_BASE:
            table[oid, 22] = 1.0
        table[oid, 23] = float(oid - UNIFIED_EVENT_BASE) / float(UNIFIED_POWER_BASE - UNIFIED_EVENT_BASE)

    # Canonical combat powers 768..=858 (+ reserved power slots 859..=1023)
    block_powers = {
        "dexterity", "barricade", "feelnopain", "flamebarrier", "juggernaut", "blur",
        "nextturnblock", "metallicize", "platedarmor", "buffer", "intangible",
        "equilibrium", "calm", "curlup", "selfrepair",
    }
    scaling_powers = {
        "strength", "demonform", "darkembrace", "corruption", "rupture", "combust",
        "rage", "doubletap", "vigor", "duplication", "evolve", "firebreathing",
        "brutality", "berserk", "thorns", "ritual", "regen", "poison", "enrage",
        "angry", "beatofdeath", "strengthup", "burst", "noxiousfumes", "focus",
        "echoform", "electrodynamics", "sadisticnature", "panache", "omega", "wrath", "divinity",
        "mayhem", "magnetism", "pennib", "thebomb",
    }
    draw_powers = {"drawcardnextturn", "evolve", "darkembrace", "nodraw", "drawreduction"}
    energy_powers = {"energized", "berserk", "corruption", "echoform"}
    debuff_powers = {
        "vulnerable", "weak", "frail", "losestrength", "losedexterity", "nodraw",
        "noblock", "drawreduction", "hex", "confused", "entangled", "constricted",
        "poison", "corpseexplosion", "talktothehand", "lockon", "slow", "shackled",
        "thievery", "stasis", "backattack", "surrounded",
    }
    n_pw_base = 79
    for oid in range(UNIFIED_POWER_BASE, VOCAB_SIZE):
        table[oid, 4] = 1.0  # kind_other
        idx = oid - UNIFIED_POWER_BASE
        if idx < len(CANONICAL_POWERS):
            pname = CANONICAL_POWERS[idx]
            if pname in block_powers:
                table[oid, 15] = 1.0
            if pname in scaling_powers:
                table[oid, 16] = 1.0
            if pname in draw_powers:
                table[oid, 17] = 1.0
            if pname in energy_powers:
                table[oid, 18] = 1.0
            if pname in debuff_powers:
                table[oid, 19] = 1.0
            # Keep idx < 79 normalization exact for 0.0 warm-start drift from epoch13_v1_45m
            if idx < n_pw_base:
                table[oid, 23] = float(idx) / float(n_pw_base)
            else:
                table[oid, 23] = float(idx) / float(VOCAB_SIZE - UNIFIED_POWER_BASE)
        else:
            table[oid, 23] = float(idx) / float(VOCAB_SIZE - UNIFIED_POWER_BASE)

    return CONTENT_FEATURE_NAMES, table


def save_content_prior(path: Path | str = DEFAULT_CONTENT_PATH) -> Path:
    names, table = build_content_table()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "content-prior/1",
        "vocab_size": VOCAB_SIZE,
        "content_dim": CONTENT_DIM,
        "feature_names": list(names),
        "table": np.round(table, 6).tolist(),
    }
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def load_content_prior(path: Path | str = DEFAULT_CONTENT_PATH) -> tuple[tuple[str, ...], np.ndarray]:
    p = Path(path)
    if p.exists():
        obj = json.loads(p.read_text(encoding="utf-8"))
        arr = np.asarray(obj["table"], dtype=np.float32)
        if arr.shape == (VOCAB_SIZE, CONTENT_DIM):
            return tuple(obj["feature_names"]), arr
    return build_content_table()


if __name__ == "__main__":
    out = save_content_prior()
    names, tab = load_content_prior(out)
    print(f"Saved {out} shape={tab.shape} features={len(names)}")
