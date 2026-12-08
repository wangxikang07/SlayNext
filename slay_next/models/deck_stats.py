"""Deck Macro Statistical Features & Canonical Static Card Registry.

Provides 100% deterministic, bit-exact single-precision (float32) macro statistics
for the Master Deck across Python, Java (MacroEncoder), and Rust.

8 Macro Features:
  0: deck_size_norm     = min(1.0, N / 50.0)
  1: attack_ratio       = count(Attack) / N
  2: skill_ratio        = count(Skill) / N
  3: power_ratio        = count(Power) / N
  4: starter_curse_ratio= count(Strike + Defend + Curse + Status) / N
  5: upgrade_ratio      = count(Upgraded) / N
  6: avg_cost           = min(1.0, sum(playable_cost) / (playable_count * 3.0)) if playable_count > 0 else 0.0
  7: draw_card_ratio    = count(Draw) / N
"""
from __future__ import annotations

from collections import Counter

import numpy as np

# Card Types: 0: Attack, 1: Skill, 2: Power, 3: Curse, 4: Status
TYPE_ATTACK = 0
TYPE_SKILL = 1
TYPE_POWER = 2
TYPE_CURSE = 3
TYPE_STATUS = 4

# Complete static card metadata registry for Ironclad & Colorless & Curses/Statuses
# Schema: "clean_id": (card_type, base_cost, upgraded_cost, is_draw)
# Unplayable cost is marked as -1.
# X-cost cards are standardized to baseline 3.0.
STATIC_CARD_DATA: dict[str, tuple[int, int, int, bool]] = {
    # --- Ironclad Basic ---
    "striker": (TYPE_ATTACK, 1, 1, False),
    "defendr": (TYPE_SKILL, 1, 1, False),
    "bash": (TYPE_ATTACK, 2, 2, False),

    # --- Starter Strikes/Defends of the OTHER characters (audit fix 2b). These
    # belong to the starter-card set used by feature 4 (starter_curse_ratio) and
    # by the Java TOKE price, but were absent from this table: every one of them
    # silently fell through the unknown-card fallback and was counted as a 1-cost
    # Skill. An Ironclad deck can also reach the colourless Strike/Defend (see
    # the "strike"/"defend" entries below), so these matter for the ratio's
    # correctness. Types/costs mirrored from the same Java classes on-device.
    "strikeg": (TYPE_ATTACK, 1, 1, False),  # Silent: green/Strike_Green.java
    "strikeb": (TYPE_ATTACK, 1, 1, False),  # Defect: blue/Strike_Blue.java
    "strikep": (TYPE_ATTACK, 1, 1, False),  # Purge:  purple/Strike_Purple.java
    "defendg": (TYPE_SKILL, 1, 1, False),   # green/Defend_Green.java
    "defendb": (TYPE_SKILL, 1, 1, False),   # blue/Defend_Blue.java
    "defendp": (TYPE_SKILL, 1, 1, False),   # purple/Defend_Purple.java
    # Colourless basic Strike/Defend (cardID "Strike"/"Defend" on-device, e.g. via
    # Prismatic Shard / other-character cards). They are already members of the
    # starter set used by feature 4 and by the Java TOKE price, but were missing
    # from this table, so they silently became "1-cost Skills". The Rust engine
    # folds both spellings onto Strike_R/Defend_R (card.rs:471); Java keeps them
    # distinct, so the table must too. Upgrading these changes damage/block only.
    "strike": (TYPE_ATTACK, 1, 1, False),
    "defend": (TYPE_SKILL, 1, 1, False),

    # --- Ironclad Common Attacks ---
    "cleave": (TYPE_ATTACK, 1, 1, False),
    "ironwave": (TYPE_ATTACK, 1, 1, False),
    "pommelstrike": (TYPE_ATTACK, 1, 1, True),
    "twinstrike": (TYPE_ATTACK, 1, 1, False),
    "heavyblade": (TYPE_ATTACK, 2, 2, False),
    "bodyslam": (TYPE_ATTACK, 1, 0, False),
    "headbutt": (TYPE_ATTACK, 1, 1, False),
    "thunderclap": (TYPE_ATTACK, 1, 1, False),
    "clothesline": (TYPE_ATTACK, 2, 2, False),
    "wildstrike": (TYPE_ATTACK, 1, 1, False),
    "perfectedstrike": (TYPE_ATTACK, 2, 2, False),
    # RecklessCharge: real card is an ATTACK with cost 0 (upgradeDamage(3) only,
    # so upgraded cost is 0 as well). It is in the Ironclad uncommon reward pool
    # (full_run.rs REWARD_UNCOMMON) and was previously the ONLY card reachable
    # from an Ironclad deck that hit the silent unknown-card fallback.
    "recklesscharge": (TYPE_ATTACK, 0, 0, False),
    "clash": (TYPE_ATTACK, 0, 0, False),
    "anger": (TYPE_ATTACK, 0, 0, False),
    "havoc": (TYPE_SKILL, 1, 0, False),
    "swordboomerang": (TYPE_ATTACK, 1, 1, False),

    # --- Ironclad Common Skills ---
    "shrugitoff": (TYPE_SKILL, 1, 1, True),
    "truegrit": (TYPE_SKILL, 1, 1, False),
    "warcry": (TYPE_SKILL, 0, 0, True),
    "flex": (TYPE_SKILL, 0, 0, False),
    "armaments": (TYPE_SKILL, 1, 1, False),

    # --- Ironclad Uncommon Attacks ---
    "uppercut": (TYPE_ATTACK, 2, 2, False),
    "carnage": (TYPE_ATTACK, 2, 2, False),
    "hemokinesis": (TYPE_ATTACK, 1, 1, False),
    "pummel": (TYPE_ATTACK, 1, 1, False),
    "dropkick": (TYPE_ATTACK, 1, 1, True),
    "rampage": (TYPE_ATTACK, 1, 1, False),
    "searingblow": (TYPE_ATTACK, 2, 2, False),
    "seversoul": (TYPE_ATTACK, 2, 2, False),
    "whirlwind": (TYPE_ATTACK, 3, 3, False), # X-cost standardized to 3
    "bloodforblood": (TYPE_ATTACK, 4, 3, False), # Static cost 4 / 3

    # --- Ironclad Uncommon Skills ---
    "spotweakness": (TYPE_SKILL, 1, 1, False),
    "disarm": (TYPE_SKILL, 1, 1, False),
    "ghostlyarmor": (TYPE_SKILL, 1, 1, False),
    "powerthrough": (TYPE_SKILL, 1, 1, False),
    "secondwind": (TYPE_SKILL, 1, 1, False),
    "entrench": (TYPE_SKILL, 2, 1, False),
    "flamebarrier": (TYPE_SKILL, 2, 2, False),
    "dualwield": (TYPE_SKILL, 1, 1, False),
    "seeingred": (TYPE_SKILL, 1, 0, False),  # decompiled red/SeeingRed.java:32 upgradeBaseCost(0)
    "battletrance": (TYPE_SKILL, 0, 0, True),
    "bloodletting": (TYPE_SKILL, 0, 0, False),
    "shockwave": (TYPE_SKILL, 2, 2, False),
    "intimidate": (TYPE_SKILL, 0, 0, False),
    "infernalblade": (TYPE_SKILL, 1, 0, False),
    "sentinel": (TYPE_SKILL, 1, 1, False),
    "rage": (TYPE_SKILL, 0, 0, False),
    "burningpact": (TYPE_SKILL, 1, 1, True),

    # --- Ironclad Uncommon Powers ---
    "inflame": (TYPE_POWER, 1, 1, False),
    "metallicize": (TYPE_POWER, 1, 1, False),
    "combust": (TYPE_POWER, 1, 1, False),
    "darkembrace": (TYPE_POWER, 2, 1, False),
    "evolve": (TYPE_POWER, 1, 1, False),
    "feelnopain": (TYPE_POWER, 1, 1, False),
    "firebreathing": (TYPE_POWER, 1, 1, False),
    "rupture": (TYPE_POWER, 1, 1, False),

    # --- Ironclad Rare Attacks ---
    "bludgeon": (TYPE_ATTACK, 3, 3, False),
    "feed": (TYPE_ATTACK, 1, 1, False),
    "fiendfire": (TYPE_ATTACK, 2, 2, False),
    "immolate": (TYPE_ATTACK, 2, 2, False),
    "reaper": (TYPE_ATTACK, 2, 2, False),

    # --- Ironclad Rare Skills ---
    "doubletap": (TYPE_SKILL, 1, 1, False),
    "exhume": (TYPE_SKILL, 1, 0, False),
    "impervious": (TYPE_SKILL, 2, 2, False),
    "limitbreak": (TYPE_SKILL, 1, 1, False),
    "offering": (TYPE_SKILL, 0, 0, True),

    # --- Ironclad Rare Powers ---
    "barricade": (TYPE_POWER, 3, 2, False),
    "demonform": (TYPE_POWER, 3, 3, False),
    "corruption": (TYPE_POWER, 3, 2, False),
    "juggernaut": (TYPE_POWER, 2, 2, False),
    "brutality": (TYPE_POWER, 0, 0, False),
    "berserk": (TYPE_POWER, 0, 0, False),

    # --- Colorless & Event Cards ---
    "apotheosis": (TYPE_SKILL, 2, 1, False),
    "bandageup": (TYPE_SKILL, 0, 0, False),
    "blind": (TYPE_SKILL, 0, 0, False),
    "chrysalis": (TYPE_SKILL, 2, 2, False),
    "darkshackles": (TYPE_SKILL, 0, 0, False),
    "deepbreath": (TYPE_SKILL, 0, 0, True),
    "discovery": (TYPE_SKILL, 1, 1, False),
    "dramaticentrance": (TYPE_ATTACK, 0, 0, False),
    "enlightenment": (TYPE_SKILL, 0, 0, False),
    "finesse": (TYPE_SKILL, 0, 0, True),
    "flashofsteel": (TYPE_ATTACK, 0, 0, True),
    "forethought": (TYPE_SKILL, 0, 0, False),
    "goodinstincts": (TYPE_SKILL, 0, 0, False),
    "handofgreed": (TYPE_ATTACK, 2, 2, False),
    "impatience": (TYPE_SKILL, 0, 0, True),
    "jackofalltrades": (TYPE_SKILL, 0, 0, False),
    "madness": (TYPE_SKILL, 1, 0, False),
    "magnetism": (TYPE_POWER, 2, 1, False),
    "masterofstrategy": (TYPE_SKILL, 0, 0, True),
    "mayhem": (TYPE_POWER, 2, 1, False),
    "metamorphosis": (TYPE_SKILL, 2, 2, False),
    "mindblast": (TYPE_ATTACK, 2, 1, False),
    "panacea": (TYPE_SKILL, 0, 0, False),
    "panache": (TYPE_POWER, 0, 0, False),
    "panicbutton": (TYPE_SKILL, 0, 0, False),
    "purity": (TYPE_SKILL, 0, 0, False),
    "sadisticnature": (TYPE_POWER, 0, 0, False),
    "secrettechnique": (TYPE_SKILL, 0, 0, True),
    "secretweapon": (TYPE_SKILL, 0, 0, True),
    "swiftstrike": (TYPE_ATTACK, 0, 0, False),
    "thebomb": (TYPE_SKILL, 2, 2, False),
    "thinkingahead": (TYPE_SKILL, 0, 0, True),
    "transmutation": (TYPE_SKILL, 3, 3, False), # X-cost standardized to 3
    "trip": (TYPE_SKILL, 0, 0, False),
    "violence": (TYPE_SKILL, 0, 0, True),
    "apparatition": (TYPE_SKILL, 1, 1, False),
    "apparition": (TYPE_SKILL, 1, 1, False),
    "bite": (TYPE_ATTACK, 1, 1, False),
    "ritualdagger": (TYPE_ATTACK, 1, 1, False),
    "jax": (TYPE_SKILL, 0, 0, False),

    # --- Curses (Unplayable by default, Pride is 1-cost) ---
    "ascendersbane": (TYPE_CURSE, -1, -1, False),
    "clumsy": (TYPE_CURSE, -1, -1, False),
    "curseofthebell": (TYPE_CURSE, -1, -1, False),
    "decay": (TYPE_CURSE, -1, -1, False),
    "doubt": (TYPE_CURSE, -1, -1, False),
    "injury": (TYPE_CURSE, -1, -1, False),
    "necronomicurse": (TYPE_CURSE, -1, -1, False),
    "normality": (TYPE_CURSE, -1, -1, False),
    "pain": (TYPE_CURSE, -1, -1, False),
    "parasite": (TYPE_CURSE, -1, -1, False),
    "pride": (TYPE_CURSE, 1, 1, False), # Playable curse
    "regret": (TYPE_CURSE, -1, -1, False),
    "shame": (TYPE_CURSE, -1, -1, False),
    "writhe": (TYPE_CURSE, -1, -1, False),

    # --- Status Cards ---
    "dazed": (TYPE_STATUS, -1, -1, False),
    "wound": (TYPE_STATUS, -1, -1, False),
    "burn": (TYPE_STATUS, -1, -1, False),
    "slimed": (TYPE_STATUS, 1, 1, False), # Playable status 1-cost
    "void": (TYPE_STATUS, -1, -1, False),
}


# Starter Strikes/Defends of ALL characters (MacroEncoder.java
# STARTER_STRIKES_AND_DEFENDS). Hoisted out of compute_deck_macro_stats so the
# CAMPFIRE TOKE price (train_coevolution) uses the exact same set.
STARTER_STRIKES_AND_DEFENDS = frozenset({
    "striker", "strikeg", "strikeb", "strikep", "strike",
    "defendr", "defendg", "defendb", "defendp", "defend",
})


def is_starter_card(clean_name: str) -> bool:
    """True when the (already normalised) card id is a starter Strike/Defend."""
    return clean_name in STARTER_STRIKES_AND_DEFENDS


def normalize_card_name(raw_name: str) -> tuple[str, bool]:
    """Extract clean card identifier and upgraded status.

    Supports formats:
      "Strike_R"   -> ("striker", False)
      "Strike_R+"  -> ("striker", True)
      "Defend_R+1" -> ("defendr", True)
      "Blood for Blood" -> ("bloodforblood", False)
    """
    s = raw_name.strip()
    upgraded = "+" in s
    if upgraded:
        s = s.split("+")[0].strip()

    clean = s.lower().replace(" ", "").replace("_", "").replace("-", "").replace("'", "").replace(".", "")
    return clean, upgraded


# ---------------------------------------------------------------------------
# Unknown-card fallback diagnostics (audit fix M7 / §2.2 item c)
#
# Every card id that is missing from STATIC_CARD_DATA used to be silently
# coerced into (TYPE_SKILL, cost=1, no draw). 236 of the 369 Rust CardId
# variants were absent, so the day a non-Ironclad character enters the
# training loop ~64% of its deck would quietly become "1-cost skills" and the
# model would learn feature distributions that can never occur on-device.
# The fallback below still returns a value (the encoder needs *some* tuple),
# but it is now counted and nameable so the failure mode can never again be
# silent.
# ---------------------------------------------------------------------------

# clean_id -> number of times the fallback was used
_FALLBACK_HITS: Counter[str] = Counter()
# number of deck computations that contained at least one fallback card
_FALLBACK_DECKS: int = 0


def _record_fallback(clean_name: str) -> None:
    """Count one unknown-card fallback hit (called by get_card_metadata)."""
    _FALLBACK_HITS[clean_name] += 1


def _record_fallback_deck() -> None:
    """Count one deck that contained at least one unknown card."""
    global _FALLBACK_DECKS
    _FALLBACK_DECKS += 1


def fallback_hits() -> dict[str, int]:
    """Cumulative per-card-id fallback counters since process start."""
    return dict(_FALLBACK_HITS)


def reset_fallback_counters() -> None:
    """Zero the cumulative fallback counters (useful per-epoch / per-worker)."""
    global _FALLBACK_DECKS
    _FALLBACK_HITS.clear()
    _FALLBACK_DECKS = 0


def fallback_cards_in_deck(deck_cards: list[str]) -> list[str]:
    """Return the deck entries (as spelled, order preserved) that hit the
    silent unknown-card fallback.

    This is the "loud" side of get_card_metadata: callers that hold a deck
    (compute_deck_macro_stats, the training loop, tools) can surface exactly
    which cards the static table does not know about.
    """
    out: list[str] = []
    for card_str in deck_cards:
        clean, _ = normalize_card_name(card_str)
        if clean not in STATIC_CARD_DATA:
            out.append(card_str)
    return out


def deck_stats_diagnostics(deck_cards: list[str]) -> dict:
    """Diagnostics for one deck: how many cards fell through the static table.

    Returns a plain dict (never raised) with keys:
      deck_size             - len(deck_cards)
      unknown_count         - number of deck entries hitting the fallback
      unknown_cards         - the raw deck entries (deduplicated, order preserved)
      unknown_clean_ids     - their normalised ids
      fallback_hits_cum     - cumulative fallback hits (all callers, process-wide)
      fallback_decks_cum    - cumulative number of decks containing a fallback
    """
    fb = fallback_cards_in_deck(deck_cards)
    seen: list[str] = []
    clean_ids: list[str] = []
    for entry in fb:
        clean, _ = normalize_card_name(entry)
        if entry not in seen:
            seen.append(entry)
        if clean not in clean_ids:
            clean_ids.append(clean)
    return {
        "deck_size": len(deck_cards),
        "unknown_count": len(fb),
        "unknown_cards": seen,
        "unknown_clean_ids": clean_ids,
        "fallback_hits_cum": int(sum(_FALLBACK_HITS.values())),
        "fallback_decks_cum": int(_FALLBACK_DECKS),
    }


def get_card_metadata(clean_name: str, upgraded: bool) -> tuple[int, int, bool]:
    """Returns (card_type, cost, is_draw).

    Defaults for unmapped cards: (TYPE_SKILL, 1, False) -- and every use of this
    default is counted in _FALLBACK_HITS so it can never be silent.
    """
    meta = STATIC_CARD_DATA.get(clean_name)
    if meta is not None:
        ctype, base_c, upg_c, is_draw = meta
        cost = upg_c if upgraded else base_c
        return ctype, cost, is_draw

    # Fallback heuristic for rare unmapped cards. Loud: counted by name.
    _record_fallback(clean_name)
    return TYPE_SKILL, 1, False


def compute_deck_macro_stats(deck_cards: list[str]) -> list[float]:
    """Computes the 8-dim deck macro statistics with IEEE 754 float32 bit-exact parity.

    Args:
        deck_cards: List of card name strings (e.g. from Rust env.get_master_deck()).
    Returns:
        8-element float list strictly in [0.0, 1.0].

    NOTE: the 8-element return shape is depended on by every caller; unknown-card
    fallbacks are recorded through deck_stats_diagnostics()/_FALLBACK_HITS instead
    of being smuggled into the vector.
    """
    n = len(deck_cards)
    if n == 0:
        return [0.0] * 8

    n_f32 = np.float32(n)
    attacks = 0
    skills = 0
    powers = 0
    curses_and_statuses = 0
    upgrades = 0
    draw_cards = 0
    total_playable_cost = 0
    playable_count = 0

    starters_and_curses = 0
    for card_str in deck_cards:
        clean, upgraded = normalize_card_name(card_str)
        ctype, cost, is_draw = get_card_metadata(clean, upgraded)

        if ctype == TYPE_ATTACK:
            attacks += 1
        elif ctype == TYPE_SKILL:
            skills += 1
        elif ctype == TYPE_POWER:
            powers += 1
        elif ctype in (TYPE_CURSE, TYPE_STATUS):
            curses_and_statuses += 1

        is_starter = is_starter_card(clean)
        is_curse = ctype in (TYPE_CURSE, TYPE_STATUS)
        if is_starter or is_curse:
            starters_and_curses += 1

        if upgraded:
            upgrades += 1

        if is_draw:
            draw_cards += 1

        if cost >= 0:
            total_playable_cost += cost
            playable_count += 1

    # Collect + count the unknown-card fallbacks for THIS deck (audit fix M7).
    # The count is surfaced through deck_stats_diagnostics()/fallback_hits() so the
    # failure mode can never be silent again; the 8-dim vector itself is unchanged.
    if fallback_cards_in_deck(deck_cards):
        _record_fallback_deck()

    # Single-precision direct division (bit-exact with Java `(float) count / (float) n`)
    f0 = float(min(np.float32(1.0), np.float32(n) / np.float32(50.0)))
    f1 = float(np.float32(attacks) / n_f32)
    f2 = float(np.float32(skills) / n_f32)
    f3 = float(np.float32(powers) / n_f32)
    f4 = float(np.float32(starters_and_curses) / n_f32)
    f5 = float(np.float32(upgrades) / n_f32)

    if playable_count > 0:
        f6 = float(min(np.float32(1.0), np.float32(total_playable_cost) / (np.float32(playable_count) * np.float32(3.0))))
    else:
        f6 = 0.0

    f7 = float(np.float32(draw_cards) / n_f32)

    return [f0, f1, f2, f3, f4, f5, f6, f7]


ROLE_DIM = 8
ROLE_NAMES = (
    "frontload",
    "aoe",
    "block",
    "scaling",
    "draw_manip",
    "energy_accel",
    "vuln_weak",
    "exhaust_syn",
)
# Decay constants tau per role so first copies signal strong value and redundant
# duplicates smoothly saturate via 1 - exp(-weighted_count / tau).
ROLE_TAUS = (3.0, 1.5, 3.5, 2.0, 2.5, 1.5, 2.0, 2.0)

# 8-bit physical role vectors for all Ironclad & Colorless cards.
# Starter Strikes/Defends, Curses, and Statuses intentionally carry [0]*8 so
# role coverage measures drafted deck capability cleanly alongside stats[4].
CARD_ROLE_DATA: dict[str, tuple[int, int, int, int, int, int, int, int]] = {
    # Ironclad Basic (Bash applies Vuln + frontload)
    "bash":             (1, 0, 0, 0, 0, 0, 1, 0),
    # Ironclad Common Attacks
    "cleave":           (1, 1, 0, 0, 0, 0, 0, 0),
    "ironwave":         (1, 0, 1, 0, 0, 0, 0, 0),
    "pommelstrike":     (1, 0, 0, 0, 1, 0, 0, 0),
    "twinstrike":       (1, 0, 0, 0, 0, 0, 0, 0),
    "heavyblade":       (1, 0, 0, 1, 0, 0, 0, 0),
    "bodyslam":         (1, 0, 0, 0, 0, 1, 0, 0),
    "headbutt":         (1, 0, 0, 0, 1, 0, 0, 0),
    "thunderclap":      (1, 1, 0, 0, 0, 0, 1, 0),
    "clothesline":      (1, 0, 0, 0, 0, 0, 1, 0),
    "wildstrike":       (1, 0, 0, 0, 0, 0, 0, 0),
    "perfectedstrike":  (1, 0, 0, 0, 0, 0, 0, 0),
    "recklesscharge":   (1, 0, 0, 0, 0, 1, 0, 0),
    "clash":            (1, 0, 0, 0, 0, 1, 0, 0),
    "anger":            (1, 0, 0, 0, 0, 1, 0, 0),
    "havoc":            (0, 0, 0, 0, 0, 0, 0, 1),
    "swordboomerang":   (1, 0, 0, 0, 0, 0, 0, 0),
    # Ironclad Common Skills
    "shrugitoff":       (0, 0, 1, 0, 1, 0, 0, 0),
    "truegrit":         (0, 0, 1, 0, 0, 0, 0, 1),
    "warcry":           (0, 0, 0, 0, 1, 0, 0, 1),
    "flex":             (0, 0, 0, 0, 0, 1, 0, 0),
    "armaments":        (0, 0, 1, 0, 0, 0, 0, 0),
    # Ironclad Uncommon Attacks
    "uppercut":         (1, 0, 0, 0, 0, 0, 1, 0),
    "carnage":          (1, 0, 0, 0, 0, 0, 0, 0),
    "hemokinesis":      (1, 0, 0, 0, 0, 0, 0, 0),
    "pummel":           (1, 0, 0, 0, 0, 0, 0, 1),
    "dropkick":         (1, 0, 0, 0, 1, 1, 0, 0),
    "rampage":          (1, 0, 0, 1, 0, 0, 0, 0),
    "searingblow":      (1, 0, 0, 1, 0, 0, 0, 0),
    "seversoul":        (1, 0, 0, 0, 0, 0, 0, 1),
    "whirlwind":        (1, 1, 0, 0, 0, 0, 0, 0),
    "bloodforblood":    (1, 0, 0, 0, 0, 1, 0, 0),
    # Ironclad Uncommon Skills
    "spotweakness":     (0, 0, 0, 1, 0, 0, 0, 0),
    "disarm":           (0, 0, 1, 0, 0, 0, 1, 1),
    "ghostlyarmor":     (0, 0, 1, 0, 0, 0, 0, 0),
    "powerthrough":     (0, 0, 1, 0, 0, 0, 0, 0),
    "secondwind":       (0, 0, 1, 0, 0, 0, 0, 1),
    "entrench":         (0, 0, 1, 1, 0, 0, 0, 0),
    "flamebarrier":     (0, 0, 1, 0, 0, 0, 0, 0),
    "dualwield":        (0, 0, 0, 1, 0, 0, 0, 0),
    "seeingred":        (0, 0, 0, 0, 0, 1, 0, 1),
    "battletrance":     (0, 0, 0, 0, 1, 0, 0, 0),
    "bloodletting":     (0, 0, 0, 0, 0, 1, 0, 0),
    "shockwave":        (0, 1, 0, 0, 0, 0, 1, 1),
    "intimidate":       (0, 1, 1, 0, 0, 0, 1, 1),
    "infernalblade":    (1, 0, 0, 0, 0, 0, 0, 1),
    "sentinel":         (0, 0, 1, 0, 0, 1, 0, 1),
    "rage":             (0, 0, 1, 0, 0, 0, 0, 0),
    "burningpact":      (0, 0, 0, 0, 1, 0, 0, 1),
    # Ironclad Uncommon Powers
    "inflame":          (0, 0, 0, 1, 0, 0, 0, 0),
    "metallicize":      (0, 0, 1, 1, 0, 0, 0, 0),
    "combust":          (0, 1, 0, 1, 0, 0, 0, 0),
    "darkembrace":      (0, 0, 0, 1, 1, 0, 0, 1),
    "evolve":           (0, 0, 0, 1, 1, 0, 0, 0),
    "feelnopain":       (0, 0, 1, 1, 0, 0, 0, 1),
    "firebreathing":    (0, 1, 0, 1, 0, 0, 0, 0),
    "rupture":          (0, 0, 0, 1, 0, 0, 0, 0),
    # Ironclad Rare Attacks
    "bludgeon":         (1, 0, 0, 0, 0, 0, 0, 0),
    "feed":             (1, 0, 0, 1, 0, 0, 0, 1),
    "fiendfire":        (1, 0, 0, 0, 0, 0, 0, 1),
    "immolate":         (1, 1, 0, 0, 0, 0, 0, 0),
    "reaper":           (1, 1, 1, 0, 0, 0, 0, 1),
    # Ironclad Rare Skills
    "doubletap":        (1, 0, 0, 0, 0, 1, 0, 0),
    "exhume":           (0, 0, 0, 1, 1, 0, 0, 1),
    "impervious":       (0, 0, 1, 0, 0, 0, 0, 1),
    "limitbreak":       (0, 0, 0, 1, 0, 0, 0, 0),
    "offering":         (0, 0, 0, 0, 1, 1, 0, 1),
    # Ironclad Rare Powers
    "barricade":        (0, 0, 1, 1, 0, 0, 0, 0),
    "demonform":        (0, 0, 0, 1, 0, 0, 0, 0),
    "corruption":       (0, 0, 0, 1, 0, 1, 0, 1),
    "juggernaut":       (0, 0, 0, 1, 0, 0, 0, 0),
    "brutality":        (0, 0, 0, 1, 1, 0, 0, 0),
    "berserk":          (0, 0, 0, 1, 0, 1, 0, 0),
    # Colorless & Event Cards
    "apotheosis":       (0, 0, 0, 1, 0, 0, 0, 1),
    "bandageup":        (0, 0, 1, 0, 0, 0, 0, 1),
    "blind":            (0, 0, 0, 0, 0, 0, 1, 0),
    "chrysalis":        (0, 0, 0, 1, 0, 0, 0, 1),
    "darkshackles":     (0, 0, 1, 0, 0, 0, 1, 1),
    "deepbreath":       (0, 0, 0, 0, 1, 0, 0, 0),
    "discovery":        (0, 0, 0, 0, 1, 0, 0, 1),
    "dramaticentrance": (1, 1, 0, 0, 0, 0, 0, 1),
    "enlightenment":    (0, 0, 0, 0, 0, 1, 0, 0),
    "finesse":          (0, 0, 1, 0, 1, 0, 0, 0),
    "flashofsteel":     (1, 0, 0, 0, 1, 1, 0, 0),
    "forethought":      (0, 0, 0, 0, 0, 1, 0, 0),
    "goodinstincts":    (0, 0, 1, 0, 0, 0, 0, 0),
    "handofgreed":      (1, 0, 0, 0, 0, 0, 0, 0),
    "impatience":       (0, 0, 0, 0, 1, 0, 0, 0),
    "jackofalltrades":  (0, 0, 0, 0, 1, 0, 0, 1),
    "madness":          (0, 0, 0, 0, 0, 1, 0, 1),
    "magnetism":        (0, 0, 0, 1, 0, 0, 0, 0),
    "masterofstrategy": (0, 0, 0, 0, 1, 0, 0, 1),
    "mayhem":           (0, 0, 0, 1, 0, 0, 0, 0),
    "metamorphosis":    (1, 0, 0, 1, 0, 0, 0, 1),
    "mindblast":        (1, 0, 0, 0, 0, 0, 0, 0),
    "panacea":          (0, 0, 1, 0, 0, 0, 0, 1),
    "panache":          (0, 1, 0, 1, 0, 0, 0, 0),
    "panicbutton":      (0, 0, 1, 0, 0, 0, 0, 1),
    "purity":           (0, 0, 0, 0, 0, 0, 0, 1),
    "sadisticnature":   (0, 0, 0, 1, 0, 0, 0, 0),
    "secrettechnique":  (0, 0, 0, 0, 1, 0, 0, 1),
    "secretweapon":     (0, 0, 0, 0, 1, 0, 0, 1),
    "swiftstrike":      (1, 0, 0, 0, 0, 1, 0, 0),
    "thebomb":          (1, 1, 0, 0, 0, 0, 0, 0),
    "thinkingahead":    (0, 0, 0, 0, 1, 0, 0, 1),
    "transmutation":    (0, 0, 0, 0, 1, 0, 0, 1),
    "trip":             (0, 0, 0, 0, 0, 0, 1, 0),
    "violence":         (0, 0, 0, 0, 1, 0, 0, 1),
    "apparatition":     (0, 0, 1, 0, 0, 0, 0, 1),
    "apparition":       (0, 0, 1, 0, 0, 0, 0, 1),
    "bite":             (1, 0, 1, 0, 0, 0, 0, 0),
    "ritualdagger":     (1, 0, 0, 1, 0, 0, 0, 1),
    "jax":              (0, 0, 0, 1, 0, 0, 0, 0),
}


def compute_deck_role_saturation(deck_cards: list[str]) -> list[float]:
    """Compute 8-dim decayed role saturation vector in [0.0, 1.0).

    Mirrors MacroEncoder.computeDeckRoleFeatures in Java:
      sums[r] += (1.3 if upgraded else 1.0) for each card matching role r
      feat[r] = 1.0 - exp(-sums[r] / tau[r])
    """
    if not deck_cards:
        return [0.0] * ROLE_DIM
    sums = [0.0] * ROLE_DIM
    for card_str in deck_cards:
        clean, upgraded = normalize_card_name(card_str)
        roles = CARD_ROLE_DATA.get(clean)
        if roles is None:
            continue
        w = 1.3 if upgraded else 1.0
        for r in range(ROLE_DIM):
            if roles[r]:
                sums[r] += w
    import math
    return [float(1.0 - math.exp(-sums[r] / ROLE_TAUS[r])) for r in range(ROLE_DIM)]
