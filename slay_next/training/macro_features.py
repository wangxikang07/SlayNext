"""Macro state/descriptor feature encoders, vocabularies, reward shaping, and deck potentials."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import os
import random
import re
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.deck_stats import (
    ROLE_DIM,
    TYPE_CURSE,
    compute_deck_macro_stats,
    compute_deck_role_saturation,
    deck_stats_diagnostics,
    get_card_metadata,
    is_starter_card,
    normalize_card_name,
)
from slay_next.training.config import MACRO_HP_MODES, MACRO_REWARD_MODES

OBS_CARD_CAP = 140
RELIC_BASE = 14 + OBS_CARD_CAP * 2                  # 294
BASE_OBS_DIM = RELIC_BASE + 178                     # 472
STATS_DIM = 8
KEY_DIM = 3
OBS_DIM = BASE_OBS_DIM + STATS_DIM + KEY_DIM + ROLE_DIM  # 491
BATTLE_ACTION_DIM = 76
BATTLE_OBS_DIM = 492

VOCAB_CAP = 256
EVENT_CAP = 64
EOPT_CAP = 8

DT_MAP, DT_REST, DT_SHOP, DT_EVENT, DT_CARD = 0, 1, 2, 3, 4

ROOM_MONSTER, ROOM_ELITE, ROOM_REST = 0, 1, 2
ROOM_SHOP, ROOM_EVENT, ROOM_TREASURE, ROOM_BOSS = 3, 4, 5, 6

OFF_DTYPE = 0;                  W_DTYPE = 5
OFF_CARD = OFF_DTYPE + W_DTYPE; W_CARD = VOCAB_CAP
OFF_MROOM = OFF_CARD + W_CARD;  W_MROOM = 7
OFF_MLA1 = OFF_MROOM + W_MROOM; W_MLA1 = 7
OFF_MLA2 = OFF_MLA1 + W_MLA1;   W_MLA2 = 7
OFF_REST = OFF_MLA2 + W_MLA2;   W_REST = 7
OFF_SITEM = OFF_REST + W_REST;  W_SITEM = 5
OFF_SPRICE = OFF_SITEM + W_SITEM; W_SPRICE = 1
OFF_EVID = OFF_SPRICE + W_SPRICE; W_EVID = EVENT_CAP
OFF_EOPT = OFF_EVID + W_EVID;     W_EOPT = EOPT_CAP
OFF_PASS = OFF_EOPT + W_EOPT;     W_PASS = 1
OFF_CARD_UPG = OFF_PASS + W_PASS; W_CARD_UPG = 1
DESC_DIM = OFF_CARD_UPG + W_CARD_UPG  # 369
INPUT_DIM = OBS_DIM + DESC_DIM        # 860
SAPPHIRE_KEY_RELIC_SLOT = 178
GOLD_MAX = 999.0

BOSS_FLOORS = (16, 33, 50)
SCAFFOLD_KEY_ORDER = ("ruby", "emerald", "sapphire")
SHOP_UPGRADE_RELICS = ("WarPaint", "Whetstone", "MoltenEgg2", "ToxicEgg2", "FrozenEgg2", "Apotheosis")
MACRO_SURFACES = ("MAP", "CARD_REWARD", "CAMPFIRE", "TREASURE", "BOSS_RELIC", "SHOP", "EVENT")

_MONSTER_NAMES = {
    0: "Cultist", 1: "JawWorm", 2: "LouseNormal", 3: "LouseDefensive", 4: "AcidSlime_S", 5: "AcidSlime_M", 6: "AcidSlime_L",
    7: "SpikeSlime_S", 8: "SpikeSlime_M", 9: "SpikeSlime_L", 10: "SlaverRed", 11: "SlaverBlue", 12: "FungiBeast",
    13: "Looter", 14: "Mugger", 15: "GremlinFat", 16: "GremlinSneaky", 17: "GremlinWizard", 18: "GremlinAngry",
    19: "GremlinTsundere", 20: "GremlinNob", 21: "Lagavulin", 22: "Sentry", 23: "SlimeBoss", 24: "TheGuardian",
    25: "Hexaghost", 26: "Byrd", 27: "Chosen", 28: "ShelledParasite", 29: "SphericGuardian", 30: "SnakePlant",
    31: "Snecko", 32: "Centurion", 33: "Mystic", 34: "BookOfStabbing", 35: "GremlinLeader", 36: "Taskmaster",
    37: "Champ", 38: "BronzeAutomaton", 39: "TheCollector", 40: "Darkling", 41: "OrbWalker", 42: "Exploder", 43: "Spiker",
    44: "Repulsor", 45: "Maw", 46: "SphereGirl", 47: "Transient", 48: "WrithingMass", 49: "GiantHead", 50: "Nemesis",
    51: "Reptomancer", 52: "TimeEater", 53: "AwakenedOne", 54: "Donu", 55: "Deca", 56: "SpireShield", 57: "SpireSpear",
    58: "CorruptHeart", 59: "Unknown",
}


def _norm_card_key(s: str) -> str:
    base = s.split("+")[0].strip()
    return base.replace(" ", "").replace("_", "").replace("-", "").replace("'", "").replace(".", "").lower()


VOCAB_PATH = ROOT / "slay_next" / "models" / "macro_card_vocab.json"
_vocab: dict[str, int] = {}
_vocab_norm: dict[str, int] = {}
if VOCAB_PATH.exists():
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        _vocab = json.load(f)
        for _k, _v in _vocab.items():
            _vocab_norm[_norm_card_key(_k)] = _v

CARDS_JSON = ROOT / "mod" / "src" / "main" / "resources" / "macro_obs_cards.json"
_obs_cards: dict[str, int] = {}
_obs_cards_norm: dict[str, int] = {}
if CARDS_JSON.exists():
    with open(CARDS_JSON, "r", encoding="utf-8") as f:
        _obs_cards = json.load(f)
        for _k, _v in _obs_cards.items():
            _obs_cards_norm[_norm_card_key(_k)] = _v

RELICS_JSON = ROOT / "mod" / "src" / "main" / "resources" / "macro_obs_relics.json"
_obs_relics: dict[str, int] = {}
_obs_relics_norm: dict[str, int] = {}
if RELICS_JSON.exists():
    with open(RELICS_JSON, "r", encoding="utf-8") as f:
        _obs_relics = json.load(f)
        for _k, _v in _obs_relics.items():
            _obs_relics_norm[_k.replace(" ", "").replace("_", "").replace("'", "").lower()] = _v


CANONICAL_EVENTS = [
    "invalid", "monster", "rest", "shop", "treasure", "neow event",
    "accursed blacksmith", "addict", "back to basics", "beggar", "big fish",
    "bonfire elementals", "colosseum", "cursed tome", "dead adventurer", "designer",
    "drug dealer", "duplicator", "face trader", "falling", "forgotten altar",
    "fountain of cleansing", "ghosts", "golden idol", "golden shrine", "golden wing",
    "knowing skull", "lab", "liars game", "living wall", "masked bandits",
    "match and keep", "mindbloom", "mushrooms", "mysterious sphere", "nest", "nloth",
    "note for yourself", "purifier", "scrap ooze", "secret portal", "sensory stone",
    "shining light", "the cleric", "the joust", "the library", "the mausoleum",
    "the moai head", "the woman in blue", "tomb of lord red mask", "transmorgrifier",
    "upgrade shrine", "vampires", "wemeetagain", "wheel of change", "winding halls",
    "world of goop",
]
EVENT_INDICES = {
    ev.replace(" ", "").replace("-", "").replace("'", "").lower(): i
    for i, ev in enumerate(CANONICAL_EVENTS)
}

_EVENT_KEY_STRIP = re.compile(r"[\s\-_'’‘?!?()\[\]:]+")

EVENT_NAME_ALIASES: dict[str, int] = {
    "bonfirespirits": 11,
    "councilofghosts": 22,
    "nloth": 36,
    "ssserpent": 28,
    "thelab": 27,
    "themysterioussphere": 34,
    "vampires": 52,
    "wemeetagain": 53,
    "womaninblue": 48,
    "colosseumpart2": 12,
}

UNKNOWN_EVENT_NAMES: list[str] = []
RAISE_ON_UNKNOWN_EVENT = False


def _event_lookup_key(raw_name: str) -> str:
    return _EVENT_KEY_STRIP.sub("", (raw_name or "").strip().lower())


def unknown_event_names() -> list[str]:
    return list(dict.fromkeys(UNKNOWN_EVENT_NAMES))


def resolve_event_index(raw_name: str, where: str = "build_choices") -> int:
    key = _event_lookup_key(raw_name)
    idx = EVENT_INDICES.get(key)
    if idx is None:
        idx = EVENT_NAME_ALIASES.get(key)
    if idx is None:
        if raw_name not in UNKNOWN_EVENT_NAMES:
            UNKNOWN_EVENT_NAMES.append(raw_name)
        msg = (f"[MACRO-EVENT WARNING] {where}: unknown event name {raw_name!r} "
               f"(key {key!r}); falling back to index 0 ('invalid').")
        if RAISE_ON_UNKNOWN_EVENT:
            raise ValueError(msg)
        print(msg, flush=True)
        return 0
    return idx


CANONICAL_POTIONS = [
    "bloodpotion", "elixirpotion", "heartofiron", "firepotion", "blockpotion",
    "strengthpotion", "speedpotion", "energypotion", "explosivepotion", "fearpotion",
    "weakpotion", "attackpotion", "skillpotion", "powerpotion", "colorlesspotion",
    "regenpotion", "duplicationpotion", "distilledchaos", "liquidbronze", "gamblersbrew",
    "essenceofsteel", "ancientpotion", "cultistpotion", "fairyinabottle", "fruitjuice",
    "entropicbrew", "smokebomb", "blessingoftheforge", "sneckooil",
]
POTION_INDICES = {p: i for i, p in enumerate(CANONICAL_POTIONS)}
POTION_INDICES["dexteritypotion"] = 6
POTION_INDICES["fairypotion"] = 23

_EVENT_LEAVE_RE = re.compile(r"leave|exit|ignore", re.IGNORECASE)


def option_is_leave(label: str) -> bool:
    return bool(_EVENT_LEAVE_RE.search(label or ""))


def event_leave_options(env) -> list[int]:
    getter = getattr(env, "get_current_event_options", None)
    if getter is None:
        return []
    out = []
    try:
        for i, label in enumerate(getter()):
            if option_is_leave(label):
                out.append(i)
    except Exception as e:
        print(f"[MACRO-EVENT WARNING] get_current_event_options() failed: {e}", flush=True)
        return []
    return out


def card_idx(name: str) -> int:
    clean = _norm_card_key(name)
    return _vocab_norm.get(clean, _vocab.get(name, VOCAB_CAP - 1))


NON_REMOVABLE_CURSES = frozenset({"necronomicurse", "ascendersbane", "curseofthebell"})


def deck_card_types(deck: list[str]) -> list[tuple[str, str, int, bool]]:
    out = []
    for c in deck:
        clean, upgraded = normalize_card_name(c)
        out.append((c, clean, get_card_metadata(clean, upgraded)[0], upgraded))
    return out


def deck_starter_and_curse_count(deck: list[str]) -> int:
    return sum(
        1 for _name, clean, ctype, _upg in deck_card_types(deck)
        if is_starter_card(clean) or ctype == TYPE_CURSE
    )


def deck_curse_stats(deck: list[str]) -> tuple[int, bool]:
    curse_count = 0
    has_removable = False
    for _name, clean, ctype, _upg in deck_card_types(deck):
        if ctype != TYPE_CURSE:
            continue
        curse_count += 1
        if clean not in NON_REMOVABLE_CURSES:
            has_removable = True
    return curse_count, has_removable


def _warn_unknown_deck_cards(env, phase: str, already_warned: set) -> None:
    try:
        deck = env.get_master_deck()
    except Exception:
        return
    diag = deck_stats_diagnostics(deck)
    if not diag["unknown_count"]:
        return
    key = (phase, tuple(diag["unknown_cards"]))
    if key in already_warned:
        return
    already_warned.add(key)
    print(f"[MACRO-DECK WARNING] phase={phase}: {diag['unknown_count']}/{diag['deck_size']} "
          f"master-deck cards absent from STATIC_CARD_DATA: {sorted(diag['unknown_cards'])}",
          flush=True)


def _blank() -> list[float]:
    return [0.0] * DESC_DIM


def _relic_slot(name: str) -> int | None:
    if not name:
        return None
    slot = _obs_relics.get(name)
    if slot is None:
        slot = _obs_relics_norm.get(
            name.replace(" ", "").replace("_", "").replace("'", "").lower()
        )
    return slot


def best_purge_card_index(env, battle_net=None, critic=None, candidate_indices=None) -> int | None:
    if not hasattr(env, "get_master_deck"):
        return None
    deck = env.get_master_deck()
    if not deck:
        return None

    if candidate_indices is not None:
        cands = list(candidate_indices)
    elif hasattr(env, "get_purgeable_card_indices"):
        cands = env.get_purgeable_card_indices()
    else:
        cands = list(range(len(deck)))

    if not cands:
        return None

    purgeable = [
        i for i in cands
        if not any(unp in deck[i].replace(" ", "").replace("_", "").lower()
                   for unp in ("ascendersbane", "curseofthebell", "necronomicurse"))
    ]
    if not purgeable:
        purgeable = cands
    if len(purgeable) <= 1:
        return purgeable[0]

    # Deduplicate identical cards (e.g. multiple Strike_R / Defend_R) before scoring.
    unique_purgeable: list[int] = []
    seen_cards: set[str] = set()
    for idx in purgeable:
        name = deck[idx]
        if name not in seen_cards:
            seen_cards.add(name)
            unique_purgeable.append(idx)
    if len(unique_purgeable) <= 1:
        return unique_purgeable[0]

    if critic is not None:
        import numpy as np

        base_arr = np.asarray(obs_vec(env, deck_override=deck), dtype=np.float32)
        obs_batch = np.repeat(base_arr[None, :], len(unique_purgeable), axis=0)

        def _card_bin(c_str: str) -> int | None:
            upgraded = "+" in c_str
            base = c_str.split("+")[0].strip()
            clean_base = _norm_card_key(base)
            slot = _obs_cards_norm.get(clean_base, _obs_cards.get(base))
            if slot is not None and 0 <= slot < OBS_CARD_CAP:
                return 14 + slot * 2 + (1 if upgraded else 0)
            return None

        bin_counts: dict[int, int] = {}
        for c_str in deck:
            b = _card_bin(c_str)
            if b is not None:
                bin_counts[b] = bin_counts.get(b, 0) + 1

        role_base = BASE_OBS_DIM + STATS_DIM + KEY_DIM
        for row_i, idx in enumerate(unique_purgeable):
            b = _card_bin(deck[idx])
            if b is not None:
                obs_batch[row_i, b] = min(1.0, float(max(0, bin_counts[b] - 1)) / 7.0)
            sub_deck = [c for j, c in enumerate(deck) if j != idx]
            stats = compute_deck_macro_stats(sub_deck)
            obs_batch[row_i, BASE_OBS_DIM : BASE_OBS_DIM + STATS_DIM] = stats[:STATS_DIM]
            roles = compute_deck_role_saturation(sub_deck)
            obs_batch[row_i, role_base : role_base + ROLE_DIM] = roles[:ROLE_DIM]

        with torch.inference_mode():
            c_dev = next(critic.parameters()).device
            obs_t = torch.from_numpy(obs_batch).to(c_dev)
            vals = critic(obs_t)
            if vals.dim() > 1:
                vals = vals.squeeze(-1)
            return unique_purgeable[int(torch.argmax(vals).item())]

    return unique_purgeable[0]


def _best_purge_card_name(env, battle_net=None, critic=None) -> str | None:
    idx = best_purge_card_index(env, battle_net=battle_net, critic=critic)
    if idx is not None:
        deck = env.get_master_deck()
        if 0 <= idx < len(deck):
            return deck[idx]
    return None


def obs_vec(env, deck_override=None) -> list[float]:
    """Generate the 491-dim Epoch 6 Global Observation matching MacroEncoder.java."""
    o = [0.0] * OBS_DIM
    cur_hp = env.get_current_hp()
    max_hp = max(1, env.get_player_max_hp())
    gold = env.get_gold()
    floor = env.get_current_floor()

    o[0] = min(1.0, float(cur_hp) / 200.0)
    o[1] = min(1.0, float(max_hp) / 200.0)
    o[2] = min(1.0, float(gold) / 1800.0)
    o[3] = min(1.0, float(floor) / 60.0)

    boss = env.get_act_boss_name().lower().replace(" ", "").replace("_", "")
    boss_idx = -1
    if "slime" in boss: boss_idx = 0
    elif "hexaghost" in boss: boss_idx = 1
    elif "guardian" in boss: boss_idx = 2
    elif "champ" in boss: boss_idx = 3
    elif "automaton" in boss: boss_idx = 4
    elif "collector" in boss: boss_idx = 5
    elif "timeeater" in boss: boss_idx = 6
    elif "donu" in boss: boss_idx = 7
    elif "awakened" in boss: boss_idx = 8
    elif "heart" in boss: boss_idx = 9
    if boss_idx >= 0:
        o[4 + boss_idx] = 1.0

    deck = deck_override if deck_override is not None else env.get_master_deck()
    for c_str in deck:
        upgraded = "+" in c_str
        base = c_str.split("+")[0].strip()
        clean_base = _norm_card_key(base)
        slot = _obs_cards_norm.get(clean_base, _obs_cards.get(base))
        if slot is not None and 0 <= slot < OBS_CARD_CAP:
            idx = 14 + slot * 2 + (1 if upgraded else 0)
            o[idx] = min(1.0, o[idx] + (1.0 / 7.0))

    relics = env.get_player_relics()
    for r in relics:
        slot = _obs_relics.get(r)
        if slot is not None and 0 <= slot < 178:
            o[RELIC_BASE + slot] = 1.0

    stats = compute_deck_macro_stats(deck)
    for i in range(min(STATS_DIM, len(stats))):
        o[BASE_OBS_DIM + i] = stats[i]

    key_base = BASE_OBS_DIM + STATS_DIM
    if hasattr(env, "has_keys"):
        ruby, emerald, sapphire = env.has_keys()
    else:
        ruby = env.has_ruby_key() if hasattr(env, "has_ruby_key") else False
        emerald = env.has_emerald_key() if hasattr(env, "has_emerald_key") else False
        sapphire = env.has_sapphire_key() if hasattr(env, "has_sapphire_key") else False
    o[key_base] = 1.0 if ruby else 0.0
    o[key_base + 1] = 1.0 if emerald else 0.0
    o[key_base + 2] = 1.0 if sapphire else 0.0

    role_base = key_base + KEY_DIM
    roles = compute_deck_role_saturation(deck)
    for i in range(min(ROLE_DIM, len(roles))):
        o[role_base + i] = roles[i]

    return o


def build_choices(env, battle_net=None, critic=None) -> tuple[str, list[list[float]], list[int]]:
    """Build the 369-dim Epoch 6 macro candidate descriptors for the env's current phase."""
    ph = env.phase_str()
    descs, exec_actions = [], []

    if ph == "CARD_REWARD":
        rewards = env.get_card_rewards()
        if not rewards:
            return ("card_empty", [], [])
        for i, c in enumerate(rewards):
            d = _blank()
            d[OFF_DTYPE + DT_CARD] = 1.0
            d[OFF_CARD + card_idx(c)] = 1.0
            d[OFF_CARD_UPG] = 1.0 if "+" in str(c) else 0.0
            descs.append(d)
            exec_actions.append(i)
        d = _blank()
        d[OFF_DTYPE + DT_CARD] = 1.0
        d[OFF_PASS] = 1.0
        descs.append(d)
        exec_actions.append(10)
        return ("card", descs, exec_actions)

    acts = env.valid_actions()
    if not acts:
        return (ph, [], [])

    if ph == "MAP":
        for node_idx in acts:
            d = _blank()
            d[OFF_DTYPE + DT_MAP] = 1.0
            ri = env.get_map_node_room_type(node_idx)
            if 0 <= ri < 7:
                d[OFF_MROOM + ri] = 1.0

            kids = env.get_map_node_children(node_idx)
            for c in kids:
                cri = env.get_map_node_room_type(c)
                if 0 <= cri < 7:
                    d[OFF_MLA1 + cri] += 1.0

            dag_feats = env.get_map_dag_features(node_idx)
            for i, val in enumerate(dag_feats):
                if i < 6:
                    d[OFF_MLA2 + i] = float(val)
            is_flame = env.is_flame_elite_node(node_idx) if hasattr(env, "is_flame_elite_node") else False
            d[OFF_MLA2 + 6] = 1.0 if is_flame else 0.0
            descs.append(d)
            exec_actions.append(node_idx)
        return ("map", descs, exec_actions)

    if ph == "CAMPFIRE":
        cur_hp = env.get_current_hp()
        max_hp = max(1, env.get_player_max_hp())
        deck = env.get_master_deck()
        total_deck = max(1, len(deck))
        upgradable = len(env.get_upgradable_card_indices()) if hasattr(env, "get_upgradable_card_indices") else sum(1 for c in deck if not c.endswith("+"))
        basics_curses = deck_starter_and_curse_count(deck)

        for a in acts:
            d = _blank()
            d[OFF_DTYPE + DT_REST] = 1.0
            if 0 <= a < W_REST:
                d[OFF_REST + a] = 1.0
            if a == 0:
                d[OFF_SPRICE] = min(1.0, max(0.0, float(max_hp - cur_hp) / max_hp))
            elif a == 1:
                d[OFF_SPRICE] = min(1.0, float(upgradable) / total_deck)
            elif a == 2:
                d[OFF_SPRICE] = min(1.0, float(env.get_current_floor()) / 50.0)
            elif a == 3:
                girya = getattr(env, "get_girya_counter", None)
                girya_lifts = girya() if callable(girya) else 0
                d[OFF_SPRICE] = max(0.0, (3.0 - min(3, max(0, girya_lifts))) / 3.0)
            elif a == 4:
                d[OFF_SPRICE] = min(1.0, float(basics_curses) / total_deck)
            elif a == 5:
                d[OFF_SPRICE] = 1.0
            descs.append(d)
            exec_actions.append(a)
        return ("rest", descs, exec_actions)

    if ph == "SHOP":
        shop_cards, shop_relics, shop_potions, purge_cost, _purge_used = env.get_current_shop_items()
        shop_acts = env.get_valid_shop_choices() if hasattr(env, "get_valid_shop_choices") else acts
        if 99 not in shop_acts:
            shop_acts = list(shop_acts) + [99]

        for a in shop_acts:
            d = _blank()
            d[OFF_DTYPE + DT_SHOP] = 1.0
            if a == 99:
                d[OFF_SITEM + 4] = 1.0
                d[OFF_PASS] = 1.0
            elif a in (0, 1, 2, 3, 4, 10, 11):
                d[OFF_SITEM + 0] = 1.0
                if a in (0, 1, 2):
                    card_slot = a
                elif a in (10, 11):
                    card_slot = 3 + (a - 10)
                else:
                    # get_current_shop_items() chains red_cards (5 in epoch10, 3 in legacy) + colorless_cards (2)
                    colorless_base = 5 if len(shop_cards) >= 7 else 3
                    card_slot = colorless_base + (a - 3)
                if card_slot < len(shop_cards):
                    c_name, price = shop_cards[card_slot]
                    d[OFF_CARD + card_idx(c_name)] = 1.0
                    d[OFF_CARD_UPG] = 1.0 if "+" in str(c_name) else 0.0
                    d[OFF_SPRICE] = min(1.0, max(0.0, float(price) / GOLD_MAX))
            elif a in (5, 6, 12):
                d[OFF_SITEM + 1] = 1.0
                rel_idx = (a - 5) if a in (5, 6) else 2
                if rel_idx < len(shop_relics):
                    r_name, price = shop_relics[rel_idx]
                    slot = _relic_slot(r_name)
                    if slot is not None and 0 <= slot < VOCAB_CAP:
                        d[OFF_CARD + slot] = 1.0
                    d[OFF_SPRICE] = min(1.0, max(0.0, float(price) / GOLD_MAX))
            elif a == 7:
                d[OFF_SITEM + 3] = 1.0
                d[OFF_SPRICE] = min(1.0, max(0.0, float(purge_cost) / GOLD_MAX))
                purge_name = _best_purge_card_name(env, battle_net=battle_net, critic=critic)
                if purge_name is not None:
                    d[OFF_CARD + card_idx(purge_name)] = 1.0
                    d[OFF_CARD_UPG] = 1.0 if "+" in str(purge_name) else 0.0
            elif a in (8, 9, 13):
                d[OFF_SITEM + 2] = 1.0
                pot_idx = (a - 8) if a in (8, 9) else 2
                if pot_idx < len(shop_potions):
                    p_name, price = shop_potions[pot_idx]
                    norm = p_name.replace(" ", "").replace("_", "").lower()
                    slot = POTION_INDICES.get(norm)
                    if slot is not None and 0 <= slot < VOCAB_CAP:
                        d[OFF_CARD + slot] = 1.0
                    d[OFF_SPRICE] = min(1.0, max(0.0, float(price) / GOLD_MAX))
            descs.append(d)
            exec_actions.append(a)
        return ("shop", descs, exec_actions)

    if ph == "EVENT":
        raw_ev_name = env.get_current_event_name()
        ev_idx = resolve_event_index(raw_ev_name, where="build_choices/EVENT")
        if not 0 <= ev_idx < EVENT_CAP:
            ev_idx = max(0, min(EVENT_CAP - 1, ev_idx))
        cur_hp = env.get_current_hp()
        max_hp = max(1, env.get_player_max_hp())
        gold = env.get_gold()
        relics = set(env.get_player_relics())
        deck = env.get_master_deck()

        curse_count, has_removable = deck_curse_stats(deck)
        leave_option_indices: list[int] = event_leave_options(env)

        curse_names_12 = (
            "Pain", "Regret", "Doubt", "Shame", "Writhe", "Decay",
            "Clumsy", "Parasite", "CurseOfTheBell", "Normality", "Injury", "Necronomicurse",
        )
        curse_names_12_l = tuple(c.lower() for c in curse_names_12)
        curse_flags = [False] * 12
        for c in deck:
            clean_c = _norm_card_key(c)
            for i, cname in enumerate(curse_names_12_l):
                if clean_c == cname or (cname == "curseofthebell" and "bell" in clean_c):
                    curse_flags[i] = True

        for a in acts:
            d = _blank()
            d[OFF_DTYPE + DT_EVENT] = 1.0
            d[OFF_EVID + ev_idx] = 1.0
            if 0 <= a < EOPT_CAP:
                d[OFF_EOPT + a] = 1.0
            if a in leave_option_indices:
                d[OFF_PASS] = 1.0

            d[261] = min(1.0, max(0.0, float(cur_hp) / max_hp))
            d[262] = min(1.0, max(0.0, float(gold) / 1800.0))
            d[263] = min(1.0, float(curse_count) / 10.0)
            d[264] = 1.0 if has_removable else 0.0
            d[265] = 1.0 if "Omamori" in relics else 0.0
            d[266] = 1.0 if "GoldenIdol" in relics or "Golden Idol" in relics else 0.0
            d[267] = 1.0 if "RedMask" in relics or "Red Mask" in relics else 0.0
            d[268] = 1.0 if "MarkOfTheBloom" in relics or "Mark of the Bloom" in relics else 0.0

            for i, cf in enumerate(curse_flags):
                if cf:
                    d[270 + i] = 1.0

            descs.append(d)
            exec_actions.append(a)
        return ("event", descs, exec_actions)

    if ph == "TREASURE":
        d_relic = _blank()
        d_relic[OFF_DTYPE + DT_SHOP] = 1.0
        d_relic[OFF_SITEM + 1] = 1.0
        r_name = env.get_chest_relic() if hasattr(env, "get_chest_relic") else ""
        slot = _relic_slot(r_name)
        if slot is not None and 0 <= slot < VOCAB_CAP:
            d_relic[OFF_CARD + slot] = 1.0
        d_relic[OFF_SPRICE] = 0.0
        descs.append(d_relic)
        exec_actions.append(0)

        if 1 in acts:
            d_key = _blank()
            d_key[OFF_DTYPE + DT_SHOP] = 1.0
            d_key[OFF_SITEM + 1] = 1.0
            d_key[OFF_CARD + SAPPHIRE_KEY_RELIC_SLOT] = 1.0
            d_key[OFF_SPRICE] = 0.0
            descs.append(d_key)
            exec_actions.append(1)
        return ("treasure", descs, exec_actions)

    if ph == "BOSS_RELIC":
        choices = env.get_boss_relic_choices() if hasattr(env, "get_boss_relic_choices") else []
        for i, r_name in enumerate(choices):
            d = _blank()
            d[OFF_DTYPE + DT_SHOP] = 1.0
            d[OFF_SITEM + 1] = 1.0
            slot = _relic_slot(r_name)
            if slot is not None and 0 <= slot < VOCAB_CAP:
                d[OFF_CARD + slot] = 1.0
            d[OFF_SPRICE] = 0.0
            descs.append(d)
            exec_actions.append(i)
        return ("boss_relic", descs, exec_actions)

    return (ph, [], [])


def boss_relic_act(floor: int) -> int:
    if floor <= BOSS_FLOORS[0]:
        return 1
    if floor <= BOSS_FLOORS[1]:
        return 2
    return 3


def get_scaffold_keys_tuple(
    key_count: int,
    seed: int | None = None,
    missing: str | None = None,
) -> tuple[bool, bool, bool] | None:
    if key_count >= 3:
        return (True, True, True)
    if key_count <= 0:
        return None
    if missing is not None:
        if missing not in SCAFFOLD_KEY_ORDER:
            raise ValueError(f"unknown missing key {missing!r}; expected one of {SCAFFOLD_KEY_ORDER}")
        miss_idx = SCAFFOLD_KEY_ORDER.index(missing)
        if key_count >= 2:
            return tuple(i != miss_idx for i in range(3))
        grant_idx = next(i for i in range(3) if i != miss_idx)
        return tuple(i == grant_idx for i in range(3))
    if key_count >= 2:
        subsets = [(False, True, True), (True, False, True), (True, True, False)]
        if seed is None:
            return subsets[1]
        return subsets[abs(hash(seed)) % 3]
    singletons = [(True, False, False), (False, True, False), (False, False, True)]
    if seed is None:
        return singletons[0]
    return singletons[abs(hash(seed)) % 3]


def compute_scaffold_keys_target(
    done: int,
    start_done: int,
    initial_keys: int,
    decay_steps: list[int] | None,
) -> int:
    if not decay_steps:
        return initial_keys
    passed = 0
    for m in decay_steps:
        eff_m = m if m > start_done else (start_done + m)
        if done >= eff_m:
            passed += 1
    return max(0, int(initial_keys) - passed)


def macro_reward_terms(
    records: list,
    final_floor: int,
    final_hp: int,
    max_hp: int,
    is_heart: bool,
    hp_mode: str = "level",
    hp_coef: float = 0.08,
    reward_mode: str = "telescope",
    act_clear_bonus: float = 0.0,
) -> dict[str, list[float]]:
    if hp_mode not in MACRO_HP_MODES:
        raise ValueError(f"unknown macro hp_mode {hp_mode!r}, expected one of {MACRO_HP_MODES}")
    if reward_mode not in MACRO_REWARD_MODES:
        raise ValueError(f"unknown macro reward_mode {reward_mode!r}, expected one of {MACRO_REWARD_MODES}")
    T = len(records)
    if reward_mode == "floor50":
        if T == 0:
            return {"floor": [], "hp": [], "win": []}
        floor_terms = [0.0] * (T - 1) + [float(final_floor) / 50.0]
        return {"floor": floor_terms, "hp": [0.0] * T, "win": [0.0] * T}
    floor_terms: list[float] = []
    hp_terms: list[float] = []
    win_terms: list[float] = []
    act_bonus = float(act_clear_bonus)
    for idx in range(T):
        p_floor, p_hp, p_max_hp = records[idx][3], records[idx][4], records[idx][5]
        if idx + 1 < T:
            next_floor = records[idx + 1][3]
            next_hp = records[idx + 1][4]
            next_max_hp = records[idx + 1][5]
            step_win = 0.0
        else:
            next_floor = final_floor
            next_hp = final_hp
            next_max_hp = max_hp
            step_win = 3.0 if is_heart else 0.0

        delta_f = max(0, next_floor - p_floor)
        if act_bonus > 0.0:
            # Explicit Act-Boss clear milestones (Act1: 16->17, Act2: 33->34, Act3: 50->51)
            for _boss_exit in (17, 34, 51):
                if p_floor < _boss_exit <= next_floor:
                    step_win += act_bonus
        next_ratio = float(next_hp) / max(1, next_max_hp)
        if hp_mode == "level":
            step_survival = hp_coef * next_ratio
        elif hp_mode == "delta":
            prev_ratio = float(p_hp) / max(1, p_max_hp)
            step_survival = hp_coef * (next_ratio - prev_ratio)
        else:
            step_survival = 0.0
        if idx + 1 == T and is_heart:
            step_survival += 0.5 * (float(final_hp) / max(1, max_hp))
        floor_terms.append(delta_f / 55.0)
        hp_terms.append(step_survival)
        win_terms.append(step_win)
    return {"floor": floor_terms, "hp": hp_terms, "win": win_terms}


def macro_step_rewards(
    records: list,
    final_floor: int,
    final_hp: int,
    max_hp: int,
    is_heart: bool,
    hp_mode: str = "level",
    hp_coef: float = 0.08,
    reward_mode: str = "telescope",
    act_clear_bonus: float = 0.0,
) -> list[float]:
    terms = macro_reward_terms(
        records, final_floor, final_hp, max_hp, is_heart, hp_mode=hp_mode, hp_coef=hp_coef,
        reward_mode=reward_mode, act_clear_bonus=act_clear_bonus,
    )
    return [f + h + w for f, h, w in zip(terms["floor"], terms["hp"], terms["win"])]


def macro_reward_summary(terms: dict[str, list[float]]) -> dict[str, float]:
    totals = {k: float(sum(v)) for k, v in terms.items()}
    grand = float(sum(totals.values()))
    shares = {k: (v / grand if grand > 0 else 0.0) for k, v in totals.items()}
    return {"totals": totals, "shares": shares, "grand": grand, "steps": len(next(iter(terms.values()), []))}


def macro_return_from(records: list, start_idx: int, gamma: float, rewards: list[float]) -> float:
    total = 0.0
    g = 1.0
    for i in range(start_idx, len(records)):
        total += g * rewards[i]
        g *= gamma
    return total


_DECK_PHI_GATE = {"on": True, "off_below": 0.55, "on_above": 0.60, "min_n": 200}


def deck_phi_gate_update(auc, n):
    was = bool(_DECK_PHI_GATE["on"])
    if n < int(_DECK_PHI_GATE["min_n"]) or auc != auc:
        return was, False
    if was and auc < float(_DECK_PHI_GATE["off_below"]):
        _DECK_PHI_GATE["on"] = False
    elif (not was) and auc >= float(_DECK_PHI_GATE["on_above"]):
        _DECK_PHI_GATE["on"] = True
    now = bool(_DECK_PHI_GATE["on"])
    return now, now != was


def rank_auc(scores: list[float], labels: list[float]) -> float:
    pos = [s for s, y in zip(scores, labels) if y > 0.5]
    neg = [s for s, y in zip(scores, labels) if y <= 0.5]
    if not pos or not neg:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_sum_pos = sum(r for r, y in zip(ranks, labels) if y > 0.5)
    return (rank_sum_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


DECK_PHI_CARD_OFF = 14
DECK_PHI_RELIC_OFF = RELIC_BASE
DECK_PHI_RELIC_SLOTS = 178


def load_deck_potential(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    if spec.get("kind") != "deck_heart_potential":
        raise ValueError(f"{path}: not a deck_heart_potential file ({spec.get('kind')!r})")
    n = len(spec["w"])
    expected_n = (DECK_PHI_RELIC_OFF - DECK_PHI_CARD_OFF) + DECK_PHI_RELIC_SLOTS
    if n == 220 + DECK_PHI_RELIC_SLOTS and expected_n == 280 + DECK_PHI_RELIC_SLOTS:
        pad = 60
        spec = dict(spec)
        spec["w"] = list(spec["w"][:220]) + [0.0] * pad + list(spec["w"][220:])
        spec["mean"] = list(spec["mean"][:220]) + [0.0] * pad + list(spec["mean"][220:])
        spec["std"] = list(spec["std"][:220]) + [1.0] * pad + list(spec["std"][220:])
        spec["obs_dim"] = expected_n
        n = expected_n
    if n != expected_n:
        raise ValueError(f"{path}: {n} weights, expected {expected_n}")
    return spec


def deck_heart_prob(obs_batch, spec: dict):
    x = obs_batch[:, DECK_PHI_CARD_OFF:DECK_PHI_RELIC_OFF + DECK_PHI_RELIC_SLOTS].float()
    if spec.get("deck_normalize", True):
        cards = x[:, :DECK_PHI_RELIC_OFF - DECK_PHI_CARD_OFF]
        n_slots = cards.sum(dim=1, keepdim=True).clamp_min(1e-6)
        x = torch.cat([cards / n_slots, x[:, DECK_PHI_RELIC_OFF - DECK_PHI_CARD_OFF:]], dim=1)
    mean = torch.tensor(spec["mean"], dtype=torch.float32, device=x.device)
    std = torch.tensor(spec["std"], dtype=torch.float32, device=x.device).clamp_min(1e-6)
    w = torch.tensor(spec["w"], dtype=torch.float32, device=x.device)
    b = float(spec.get("b", 0.0))
    return torch.sigmoid(((x - mean) / std) @ w + b)


def deck_obs_block(deck: list[str], relics: list[str], normalize: bool = True) -> torch.Tensor:
    o = torch.zeros(DECK_PHI_RELIC_OFF + DECK_PHI_RELIC_SLOTS)
    for c_str in deck:
        upgraded = "+" in c_str
        base = c_str.split("+")[0].strip()
        slot = _obs_cards_norm.get(_norm_card_key(base), _obs_cards.get(base))
        if slot is not None and 0 <= slot < OBS_CARD_CAP:
            idx = DECK_PHI_CARD_OFF + slot * 2 + (1 if upgraded else 0)
            o[idx] = min(1.0, float(o[idx]) + (1.0 / 7.0))
    if normalize:
        block = o[DECK_PHI_CARD_OFF:DECK_PHI_RELIC_OFF]
        n_slots = float(block.sum())
        if n_slots > 0:
            o[DECK_PHI_CARD_OFF:DECK_PHI_RELIC_OFF] = block / n_slots
    for r in relics:
        slot = _obs_relics.get(r)
        if slot is not None and 0 <= slot < DECK_PHI_RELIC_SLOTS:
            o[DECK_PHI_RELIC_OFF + slot] = 1.0
    return o[DECK_PHI_CARD_OFF:DECK_PHI_RELIC_OFF + DECK_PHI_RELIC_SLOTS]


def _fit_logistic(X, y, l2: float, steps: int = 600):
    n, d = X.shape
    w = torch.zeros(d, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    pos_w = float((n - y.sum()) / max(1.0, float(y.sum())))
    for _ in range(steps):
        opt.zero_grad()
        logit = X @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logit, y, pos_weight=torch.tensor(pos_w))
        loss = loss + l2 * (w * w).sum()
        loss.backward()
        opt.step()
    return w.detach(), float(b.detach()), pos_w


def _recalibrate_intercept(scores: torch.Tensor, base_rate: float) -> float:
    lo, hi = -30.0, 30.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(torch.sigmoid(scores + mid).mean()) > base_rate:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


_CARD_NAME_CACHE: list[str] | None = None


def _deck_phi_card_names() -> list[str]:
    global _CARD_NAME_CACHE
    if _CARD_NAME_CACHE is None:
        names: list[str] = []
        idx_to_card = {v: k for k, v in _obs_cards.items()}
        idx_to_card.update({v: k for k, v in _obs_cards_norm.items()})
        for s in range(OBS_CARD_CAP):
            base = idx_to_card.get(s, f"card{s}")
            names.append(base)
            names.append(f"{base}+")
        idx_to_relic = {v: k for k, v in _obs_relics.items()}
        for s in range(DECK_PHI_RELIC_SLOTS):
            names.append(idx_to_relic.get(s, f"relic{s}"))
        _CARD_NAME_CACHE = names
    return _CARD_NAME_CACHE


def _cv_scores(X: torch.Tensor, y: torch.Tensor, l2: float, folds: int = 5,
               seed: int = 0) -> tuple[list[float], list[float]]:
    n = X.shape[0]
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    scores = [0.0] * n
    for k in range(folds):
        te = idx[k::folds]
        tr_set = set(range(n)) - set(te)
        tr = [i for i in range(n) if i in tr_set]
        if not te or not tr:
            continue
        w, b, _ = _fit_logistic(X[tr], y[tr], l2, steps=400)
        for i in te:
            scores[i] = float(X[i] @ w + b)
    return scores, [float(v) for v in y]


def fit_deck_potential_from_rows(rows: list[dict], l2: float = 0.3, folds: int = 5) -> dict:
    if len(rows) < 12:
        raise ValueError(f"need >=12 labelled decks, got {len(rows)}")
    X = torch.stack([deck_obs_block(r["deck"], r["relics"]) for r in rows])
    y = torch.tensor([1.0 if r.get("win") else 0.0 for r in rows])
    n = len(rows)
    wins = int(y.sum())

    mu = X.mean(dim=0, keepdim=True)
    sd = X.std(dim=0, keepdim=True).clamp_min(1e-6)
    Xs = (X - mu) / sd

    w, _b, pos_w = _fit_logistic(Xs, y, l2)
    raw = Xs @ w
    b = _recalibrate_intercept(raw, wins / n)
    p = torch.sigmoid(raw + b)

    cv = rank_auc(*_cv_scores(Xs, y, l2, folds))
    ps = sorted(float(v) for v in p)
    q = lambda f: ps[min(len(ps) - 1, int(len(ps) * f))]
    return {
        "version": 1,
        "kind": "deck_heart_potential",
        "obs_dim": int(X.shape[1]),
        "feature_block": f"[{DECK_PHI_CARD_OFF}:{DECK_PHI_RELIC_OFF + DECK_PHI_RELIC_SLOTS}) (card fractions + relic indicators)",
        "deck_normalize": True,
        "mean": [float(v) for v in mu[0]],
        "std": [float(v) for v in sd[0]],
        "w": [float(v) for v in w],
        "b": b,
        "n": n,
        "positives": wins,
        "cv_auc": cv,
        "_diag": {
            "pos_weight": pos_w,
            "l2": l2,
            "train_auc": rank_auc([float(v) for v in p], [float(v) for v in y]),
            "phi_p10": q(0.1), "phi_p50": q(0.5), "phi_p90": q(0.9), "phi_max": ps[-1],
            "card_names": _deck_phi_card_names(),
        },
    }


def append_deck_log(path: str, r: dict) -> None:
    rec = {
        "seed": int(r.get("seed", 0) or 0),
        "floor": int(r.get("floor", 0) or 0),
        "win": bool(r.get("win", False) or r.get("is_heart_win", False)),
        "deck": list(r.get("deck_cards") or []),
        "relics": list((r.get("loadout") or {}).get("relics") or []),
        "max_hp": int((r.get("loadout") or {}).get("max_hp") or 0),
        "gold": int((r.get("loadout") or {}).get("gold") or 0),
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_champion_pool_rows(paths: list[str], min_floor: int = 52, min_cards: int = 10) -> list[dict]:
    rows: list[dict] = []
    seen: set = set()

    def _push(deck, relics, win, floor, source):
        deck = list(deck or [])
        if len(deck) < min_cards or int(floor or 0) < min_floor:
            return
        key = (tuple(sorted(deck)), tuple(sorted(relics or [])))
        if key in seen:
            return
        seen.add(key)
        rows.append({"deck": deck, "relics": list(relics or []), "win": bool(win),
                     "floor": int(floor or 0), "source": source})

    for p in paths:
        if not os.path.exists(p):
            continue
        if p.endswith(".jsonl"):
            try:
                with open(p, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            e = json.loads(line)
                        except Exception:
                            continue
                        _push(e.get("deck"), e.get("relics"), e.get("win"), e.get("floor"), p)
            except Exception as e:
                print(f"[DECK-PHI][WARN] cannot read {p}: {e}", flush=True)
            continue
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[DECK-PHI][WARN] cannot read {p}: {e}", flush=True)
            continue
        for e in data.get("champions", []):
            if not isinstance(e, dict):
                continue
            _push(e.get("deck"), e.get("relics"), e.get("is_win"), e.get("floor"), p)
    return rows


def apply_heart_potential(
    floor_terms: list[float],
    hp_terms: list[float],
    phis: list[float],
    phi_terminal: float,
    gamma: float = 0.995,
    extra_win_terms: list[float] | None = None,
) -> list[float]:
    if len(phis) != len(floor_terms) or len(hp_terms) != len(floor_terms):
        raise ValueError("apply_heart_potential: length mismatch")
    if extra_win_terms is not None and len(extra_win_terms) != len(floor_terms):
        raise ValueError("apply_heart_potential: extra_win_terms length mismatch")
    phis_ext = list(phis) + [float(phi_terminal)]
    out = []
    for i, (f, h) in enumerate(zip(floor_terms, hp_terms)):
        ew = float(extra_win_terms[i]) if extra_win_terms is not None else 0.0
        out.append(float(f) + float(h) + ew + gamma * phis_ext[i + 1] - phis_ext[i])
    return out


def key_phi_values(macro_obs_rows, weight: float,
                   key_dims: tuple[int, int, int] | None = None) -> list[float]:
    """phi_key(s) = weight * keys_held(s) / 3 for each macro observation row."""
    out = []
    default_ep6 = (BASE_OBS_DIM + STATS_DIM, BASE_OBS_DIM + STATS_DIM + 1, BASE_OBS_DIM + STATS_DIM + 2)
    for row in macro_obs_rows:
        dims = key_dims if key_dims is not None else (default_ep6 if len(row) >= OBS_DIM else (420, 421, 422))
        cnt = 0.0
        for d in dims:
            try:
                cnt += 1.0 if float(row[d]) > 0.5 else 0.0
            except Exception:
                pass
        out.append(float(weight) * cnt / 3.0)
    return out


def resolve_act4_entry_loadout(loadout: dict | None, mode: str = "full") -> dict | None:
    if not loadout:
        return loadout
    out = dict(loadout)
    if mode == "full":
        mh = out.get("max_hp")
        if mh:
            out["hp"] = int(mh)
    return out


def resolve_act3_entry_loadout(loadout: dict | None) -> dict | None:
    if not loadout:
        return loadout
    out = dict(loadout)
    mh = out.get("max_hp")
    if mh:
        out["hp"] = int(mh)
    return out
