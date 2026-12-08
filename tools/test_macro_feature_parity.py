#!/usr/bin/env python3
"""Macro-feature parity regression tests: Python training side vs the real game.

Everything the macro network sees that is derived from *card semantics* used to be
inferred with string heuristics and a static table that silently falls back to
"1-cost Skill" for any card it does not know. The Java mod, in contrast, reads the
live `AbstractCard` objects. These tests pin the Python side to the real game so
the model's training input distribution cannot drift from its deployment input
distribution again:

  1. A synthetic deck covering every card reachable by an Ironclad (driven off
     deck_stats.STATIC_CARD_DATA + the Rust reward/shop/event card pools) must
     NEVER hit the unknown-card fallback.            (audit fix M7 / item 2c)
  2. ~20 well-known cards must carry exactly the (type, base cost, upgraded cost)
     the decompiled real-game source defines -- cross-checked at runtime against
     `decompiled/com/megacrit/cardcrawl/cards/**`, including SeeingRed's
     `upgradeBaseCost(0)`.                           (audit fix M7 / item 1)
  3. The 16-card draw set must equal Java's `MacroEncoder.isDrawCard` list,
     parsed from the Java source at runtime.
  4. The event-name alias table must resolve all 9 previously-broken Rust event
     display names to their agreed indices, and must contain no contradictions
     with the canonical table.                       (audit fix M1 / item 3)
  5. Campfire TOKE price and event curse counts must use real card types, not
     substring tests.                                (audit fixes M3 / M4)

Usage:  python tools/test_macro_feature_parity.py
Exit code 0 = all parity checks passed.
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

from slay_next.models.deck_stats import (  # noqa: E402
    STATIC_CARD_DATA,
    STARTER_STRIKES_AND_DEFENDS,
    TYPE_ATTACK,
    TYPE_CURSE,
    TYPE_POWER,
    TYPE_SKILL,
    TYPE_STATUS,
    compute_deck_macro_stats,
    deck_stats_diagnostics,
    fallback_cards_in_deck,
    fallback_hits,
    get_card_metadata,
    reset_fallback_counters,
)
from slay_next.training.train_coevolution import (  # noqa: E402
    CANONICAL_EVENTS,
    EVENT_CAP,
    EVENT_INDICES,
    EVENT_NAME_ALIASES,
    _event_lookup_key,
    deck_curse_stats,
    deck_starter_and_curse_count,
    resolve_event_index,
)

RUST_CARD = os.path.join(ROOT, "slay_next", "rust_engine", "src", "card.rs")
RUST_FULL_RUN = os.path.join(ROOT, "slay_next", "rust_engine", "src", "full_run.rs")
RUST_SHOP = os.path.join(ROOT, "slay_next", "rust_engine", "src", "shop.rs")
RUST_EVENTS = os.path.join(ROOT, "slay_next", "rust_engine", "src", "events.rs")
JAVA_MACRO_ENCODER = os.path.join(ROOT, "mod", "src", "main", "java", "com", "stsai", "MacroEncoder.java")
DECOMPILED_CARDS = os.path.join(ROOT, "decompiled", "com", "megacrit", "cardcrawl", "cards")

# The 9 Rust event display names that used to resolve to index 0 ("invalid"),
# with the index both ends agreed on. Ssserpent is NOT a new slot: the live game
# class com.megacrit.cardcrawl.events.exordium.Sssserpent declares ID = "Liars
# Game", so it aliases onto canonical slot 28 and slots 57..63 stay unused.
BROKEN_RUST_EVENT_NAMES = {
    "Bonfire Spirits": 11,
    "Council of Ghosts": 22,
    "N'loth": 36,
    "Ssserpent": 28,
    "The Lab": 27,
    "The Mysterious Sphere": 34,
    "Vampires(?)": 52,
    "We Meet Again!": 53,
    "Woman in Blue": 48,
}


def norm(name: str) -> str:
    """Normalise a card/event name the way the engine and the training side do."""
    return (name.replace(" ", "").replace("-", "").replace(".", "")
            .replace("'", "").replace("_", "")).lower()


def parse_rust_card_ids() -> list:
    """Extract the CardId enum variant order from card.rs."""
    text = open(RUST_CARD, encoding="utf-8").read()
    m = re.search(r"pub enum CardId \{(.*?)\n\}", text, re.DOTALL)
    assert m, "CardId enum not found in card.rs"
    out = []
    for line in m.group(1).splitlines():
        line = line.split("//")[0].strip().rstrip(",")
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", line):
            out.append(line)
    return out


def parse_rust_pool(path: str, const_name: str) -> list:
    """Extract `pub const <const_name>: &[CardId] = &[ CardId::X, ... ];` entries."""
    text = open(path, encoding="utf-8").read()
    m = re.search(r"pub const %s\s*:\s*&\[CardId\]\s*=\s*&\[(.*?)\];" % const_name, text, re.DOTALL)
    assert m, f"{const_name} pool not found in {os.path.basename(path)}"
    return [v.strip() for v in re.findall(r"CardId::([A-Za-z0-9_]+)", m.group(1))]


def parse_rust_local_pool(path: str, var_name: str) -> list:
    """Extract `let <var_name> = [ CardId::X, ... ];` entries (shop / event pools)."""
    text = open(path, encoding="utf-8").read()
    m = re.search(r"let %s\s*=\s*\[(.*?)\];" % var_name, text, re.DOTALL)
    assert m, f"{var_name} pool not found in {os.path.basename(path)}"
    return [v.strip() for v in re.findall(r"CardId::([A-Za-z0-9_]+)", m.group(1))]


def rust_reachable_card_names() -> list:
    """Every card an Ironclad run can obtain, named the way the engine spells it.

    Sources: the Rust CardId enum, the Ironclad rarity reward pools
    (full_run.rs REWARD_COMMON / REWARD_UNCOMMON / REWARD_RARE) and the colourless
    pool a shop (shop.rs) or the Sensory Stone event (events.rs) can hand out.
    """
    pools = {
        "rust:enum": parse_rust_card_ids(),
        "rust:reward_common": parse_rust_pool(RUST_FULL_RUN, "REWARD_COMMON"),
        "rust:reward_uncommon": parse_rust_pool(RUST_FULL_RUN, "REWARD_UNCOMMON"),
        "rust:reward_rare": parse_rust_pool(RUST_FULL_RUN, "REWARD_RARE"),
        "rust:shop_colorless_unc": parse_rust_local_pool(RUST_SHOP, "colorless_uncommon"),
        "rust:shop_colorless_rare": parse_rust_local_pool(RUST_SHOP, "colorless_rare"),
        "rust:event_colorless": parse_rust_local_pool(RUST_EVENTS, "colorless_pool"),
    }
    names = []
    for src, variants in pools.items():
        for v in variants:
            if v not in names:
                names.append(v)
    return names


def synthetic_deck() -> list:
    """A deck string list that touches every reachable Ironclad card.

    Cards are spelled the way the Rust environment spells them (`Strike_R`,
    `PommelStrike`, ...); entries in STATIC_CARD_DATA that have no Rust variant of
    that name (e.g. the `apparatition` alias entry) are spelled title-cased, which
    normalises to the same clean id.
    """
    rust_names = rust_reachable_card_names()
    rust_norm = {norm(n) for n in rust_names}
    deck = []
    for name in rust_names:
        if norm(name) in STATIC_CARD_DATA and name != "Unknown":
            deck.append(name)
    for clean_id in STATIC_CARD_DATA:
        if clean_id not in rust_norm:
            deck.append(clean_id.title())
    # Exercise the upgrade path ("+") and the multi-character starter spellings.
    deck += ["Strike_R+", "Defend_R+", "SeeingRed+", "RecklessCharge+", "Strike_G",
             "Strike_B", "Strike_P", "Defend_G", "Defend_B", "Defend_P",
             "Strike", "Defend"]
    return deck


# ---------------------------------------------------------------------------
# Test 1: no silent unknown-card fallback on any reachable card
# ---------------------------------------------------------------------------
def test_no_unknown_card_fallback():
    deck = synthetic_deck()
    n_cards = len(deck)
    assert n_cards >= 120, f"synthetic deck is suspiciously small: {n_cards} entries"

    fb = fallback_cards_in_deck(deck)
    assert not fb, (
        f"{len(fb)} deck entries hit the silent (TYPE_SKILL, cost=1) fallback: "
        f"{sorted(set(fb))[:12]}. Add them to deck_stats.STATIC_CARD_DATA -- a card the "
        f"training side does not know is a card whose features are fabricated.")

    diag = deck_stats_diagnostics(deck)
    assert diag["unknown_count"] == 0, diag
    assert diag["fallback_hits_cum"] == 0, (
        f"compute_deck_macro_stats()/get_card_metadata() still fell back on a known deck: "
        f"{diag}")

    stats = compute_deck_macro_stats(deck)
    assert len(stats) == 8, f"deck stats must stay 8-dimensional, got {len(stats)}"
    assert all(0.0 <= s <= 1.0 for s in stats), stats
    print(f"[OK] No unknown-card fallback: {n_cards} synthetic deck entries, "
          f"every one resolved through STATIC_CARD_DATA ({len(STATIC_CARD_DATA)} table entries).")

    # Sanity: the diagnostic really does fire when it should (guard against the
    # guard being neutered).
    diag_missing = deck_stats_diagnostics(["Strike_R", "TotallyMadeUpCard+"])
    assert diag_missing["unknown_count"] == 1, diag_missing
    assert diag_missing["unknown_cards"] == ["TotallyMadeUpCard+"], diag_missing
    assert diag_missing["unknown_clean_ids"] == ["totallymadeupcard"], diag_missing
    print("[OK] deck_stats_diagnostics() still reports unknown cards loudly.")


# ---------------------------------------------------------------------------
# Test 2: card semantics match the decompiled real-game source
# ---------------------------------------------------------------------------
# (type, base_cost, upgraded_cost, is_draw, decompiled source)
# Values read from the decompiled sources; the runtime cross-check below parses
# the same files again so this table cannot silently rot.
EXPECTED_CARD_FACTS = {
    # Ironclad basics
    "striker":       (TYPE_ATTACK, 1, 1, False, "red/Strike_Red.java"),
    "defendr":       (TYPE_SKILL, 1, 1, False, "red/Defend_Red.java"),
    "bash":          (TYPE_ATTACK, 2, 2, False, "red/Bash.java"),
    # SeeingRed: upgrade() calls upgradeBaseCost(0) -> upgraded cost 0 (audit fix 1)
    "seeingred":     (TYPE_SKILL, 1, 0, False, "red/SeeingRed.java"),
    # RecklessCharge: ATTACK, cost 0, upgradeDamage(3) only (audit fix 2a)
    "recklesscharge": (TYPE_ATTACK, 0, 0, False, "red/RecklessCharge.java"),
    "pommelstrike":  (TYPE_ATTACK, 1, 1, True, "red/PommelStrike.java"),
    "heavyblade":    (TYPE_ATTACK, 2, 2, False, "red/HeavyBlade.java"),
    "bodyslam":      (TYPE_ATTACK, 1, 0, False, "red/BodySlam.java"),
    "ironwave":      (TYPE_ATTACK, 1, 1, False, "red/IronWave.java"),
    "wildstrike":    (TYPE_ATTACK, 1, 1, False, "red/WildStrike.java"),
    "twinstrike":    (TYPE_ATTACK, 1, 1, False, "red/TwinStrike.java"),
    "whirlwind":     (TYPE_ATTACK, 3, 3, False, "red/Whirlwind.java"),     # X-cost -> 3
    "bloodforblood": (TYPE_ATTACK, 4, 3, False, "red/BloodForBlood.java"),
    "havoc":         (TYPE_SKILL, 1, 0, False, "red/Havoc.java"),
    "flamebarrier":  (TYPE_SKILL, 2, 2, False, "red/FlameBarrier.java"),
    "barricade":     (TYPE_POWER, 3, 2, False, "red/Barricade.java"),
    "impervious":    (TYPE_SKILL, 2, 2, False, "red/Impervious.java"),
    "offering":      (TYPE_SKILL, 0, 0, True, "red/Offering.java"),
    "truegrit":      (TYPE_SKILL, 1, 1, False, "red/TrueGrit.java"),
    "armaments":     (TYPE_SKILL, 1, 1, False, "red/Armaments.java"),
    "headbutt":      (TYPE_ATTACK, 1, 1, False, "red/Headbutt.java"),
    "fiendfire":     (TYPE_ATTACK, 2, 2, False, "red/FiendFire.java"),
    "clash":         (TYPE_ATTACK, 0, 0, False, "red/Clash.java"),
    "flex":          (TYPE_SKILL, 0, 0, False, "red/Flex.java"),
    "bloodletting":  (TYPE_SKILL, 0, 0, False, "red/Bloodletting.java"),
    "battletrance":  (TYPE_SKILL, 0, 0, True, "red/BattleTrance.java"),
    "shrugitoff":    (TYPE_SKILL, 1, 1, True, "red/ShrugItOff.java"),
    "warcry":        (TYPE_SKILL, 0, 0, True, "red/Warcry.java"),
    "metallicize":   (TYPE_POWER, 1, 1, False, "red/Metallicize.java"),
    "darkembrace":   (TYPE_POWER, 2, 1, False, "red/DarkEmbrace.java"),
    "limitbreak":    (TYPE_SKILL, 1, 1, False, "red/LimitBreak.java"),
    # Colorless / status / curse cards
    "apotheosis":    (TYPE_SKILL, 2, 1, False, "colorless/Apotheosis.java"),
    "flashofsteel":  (TYPE_ATTACK, 0, 0, True, "colorless/FlashOfSteel.java"),
    "handofgreed":   (TYPE_ATTACK, 2, 2, False, "colorless/HandOfGreed.java"),
    "mindblast":     (TYPE_ATTACK, 2, 1, False, "colorless/MindBlast.java"),
    "jax":           (TYPE_SKILL, 0, 0, False, "colorless/Jax.java"),
    "bite":          (TYPE_ATTACK, 1, 1, False, "colorless/Bite.java"),
    "apparition":    (TYPE_SKILL, 1, 1, False, "colorless/Apparition.java"),
    "dazed":         (TYPE_STATUS, -1, -1, False, "status/Dazed.java"),
    "slimed":        (TYPE_STATUS, 1, 1, False, "status/Slimed.java"),
    "clumsy":        (TYPE_CURSE, -1, -1, False, "curses/Clumsy.java"),
    "injury":        (TYPE_CURSE, -1, -1, False, "curses/Injury.java"),
    "pride":         (TYPE_CURSE, 1, 1, False, "curses/Pride.java"),
    "ascendersbane": (TYPE_CURSE, -1, -1, False, "curses/AscendersBane.java"),
    "necronomicurse": (TYPE_CURSE, -1, -1, False, "curses/Necronomicurse.java"),
    "curseofthebell": (TYPE_CURSE, -1, -1, False, "curses/CurseOfTheBell.java"),
}

JAVA_TYPE_MAP = {
    "ATTACK": TYPE_ATTACK, "SKILL": TYPE_SKILL, "POWER": TYPE_POWER,
    "CURSE": TYPE_CURSE, "STATUS": TYPE_STATUS,
}

# Cards whose canonical cost is not the raw constructor cost (X-cost cards and the
# Java getCanonicalStaticCost special cases in MacroEncoder.java).
CANONICAL_COST_OVERRIDES = {
    "whirlwind": (3, 3),       # X-cost standardised to 3
    "transmutation": (3, 3),   # X-cost standardised to 3
    "bloodforblood": (4, 3),   # upgradeBaseCost(this.cost - 1)
}


def decompiled_card_facts(rel_path: str) -> tuple:
    """(type, base_cost, upgraded_cost) straight out of the decompiled source."""
    path = os.path.join(DECOMPILED_CARDS, rel_path)
    assert os.path.exists(path), f"decompiled source not found: {path}"
    text = open(path, encoding="utf-8").read()

    ctor = re.search(r"super\(ID,\s*[^,\n]+?\.NAME,\s*\"[^\"]*\",\s*(-?\d+),\s*"
                     r"[^,\n]+?cardStrings\.DESCRIPTION,\s*"
                     r"AbstractCard\.CardType\.([A-Z]+)", text)
    assert ctor, f"constructor (type/cost) not found in {rel_path}"
    base_cost = int(ctor.group(1))
    ctype = JAVA_TYPE_MAP[ctor.group(2)]
    # Unplayable cards use -2 in the decompiled source (AbstractCard.UNPLAYABLE);
    # both the Python table and Java's getCanonicalStaticCost normalise that to -1.
    if base_cost < 0:
        base_cost = -1

    up_cost = base_cost
    upg = re.search(r"public void upgrade\(\) \{(.*?)\n    \}", text, re.DOTALL)
    if upg:
        m = re.search(r"upgradeBaseCost\((\d+)\)", upg.group(1))
        if m:
            up_cost = int(m.group(1))
    return ctype, base_cost, up_cost


def test_card_facts_match_decompiled_source():
    checked = 0
    for clean_id, (etype, base_c, upg_c, is_draw, rel) in EXPECTED_CARD_FACTS.items():
        # 1. the static registry must hold exactly these facts
        assert clean_id in STATIC_CARD_DATA, (
            f"{clean_id} is missing from deck_stats.STATIC_CARD_DATA")
        got = STATIC_CARD_DATA[clean_id]
        assert got == (etype, base_c, upg_c, is_draw), (
            f"{clean_id}: STATIC_CARD_DATA has {got}, expected "
            f"{(etype, base_c, upg_c, is_draw)} (decompiled {rel})")
        # 2. get_card_metadata must return them for both upgrade states
        got_un = get_card_metadata(clean_id, False)
        got_up = get_card_metadata(clean_id, True)
        assert got_un == (etype, base_c, is_draw), f"{clean_id} unupgraded: {got_un}"
        assert got_up == (etype, upg_c, is_draw), f"{clean_id} upgraded: {got_up}"
        # 3. cross-check the type/cost pair against the decompiled source itself
        d_type, d_base, d_up = decompiled_card_facts(rel)
        exp_base, exp_up = CANONICAL_COST_OVERRIDES.get(clean_id, (d_base, d_up))
        assert etype == d_type, f"{clean_id}: type {etype} != decompiled {d_type} ({rel})"
        assert base_c == exp_base, f"{clean_id}: base cost {base_c} != decompiled {exp_base} ({rel})"
        assert upg_c == exp_up, f"{clean_id}: upgraded cost {upg_c} != decompiled {exp_up} ({rel})"
        checked += 1

    assert "seeingred" in EXPECTED_CARD_FACTS
    assert EXPECTED_CARD_FACTS["seeingred"][2] == 0, (
        "SeeingRed's upgraded cost must be 0 (decompiled red/SeeingRed.java: "
        "upgradeBaseCost(0))")
    print(f"[OK] Card semantics verified against the decompiled real-game source: "
          f"{checked} cards (type / base cost / upgraded cost), "
          f"{len(CANONICAL_COST_OVERRIDES)} canonical-cost overrides applied.")

    # Deck-level consequence of the SeeingRed/RecklessCharge fixes:
    # SeeingRed+ must count as a Skill with cost 0, RecklessCharge as an Attack.
    deck = ["Strike_R", "Defend_R", "Bash", "SeeingRed+", "PommelStrike", "Clumsy", "RecklessCharge"]
    s = compute_deck_macro_stats(deck)
    assert abs(s[1] - 4 / 7) < 1e-6, f"attack_ratio must count RecklessCharge: {s[1]}"
    assert abs(s[2] - 2 / 7) < 1e-6, f"skill_ratio must count SeeingRed: {s[2]}"
    assert abs(s[4] - 3 / 7) < 1e-6, f"starter_curse_ratio must count Strike_R/Defend_R/Clumsy: {s[4]}"
    assert abs(s[5] - 1 / 7) < 1e-6, f"upgrade_ratio must be 1/7 (SeeingRed+): {s[5]}"
    assert abs(s[6] - 5 / 18) < 1e-6, f"avg_cost must be 5/18 (costs 1,1,2,0,1,0): {s[6]}"
    print(f"[OK] Deck stats: attack_ratio={s[1]:.4f} skill_ratio={s[2]:.4f} "
          f"starter_curse={s[4]:.4f} upgrade={s[5]:.4f} avg_cost={s[6]:.4f}")


# ---------------------------------------------------------------------------
# Test 3: the draw-card set matches Java's MacroEncoder.isDrawCard
# ---------------------------------------------------------------------------
def parse_java_draw_cards() -> list:
    """Extract the clean.equals("<id>") list from Java's isDrawCard()."""
    text = open(JAVA_MACRO_ENCODER, encoding="utf-8").read()
    m = re.search(r"private static boolean isDrawCard\(String clean\) \{(.*?)\n    \}", text, re.DOTALL)
    assert m, "MacroEncoder.isDrawCard not found in MacroEncoder.java"
    return re.findall(r'clean\.equals\("([^"]+)"\)', m.group(1))


def test_draw_card_set_matches_java():
    java_draws = set(parse_java_draw_cards())
    py_draws = {k for k, v in STATIC_CARD_DATA.items() if v[3]}

    assert len(java_draws) == 16, (
        f"Java isDrawCard lists {len(java_draws)} cards, expected 16 -- did the "
        f"Java side change? {sorted(java_draws)}")
    assert py_draws == java_draws, (
        "Python draw-card set diverged from Java MacroEncoder.isDrawCard:\n"
        f"  python-only: {sorted(py_draws - java_draws)}\n"
        f"  java-only:   {sorted(java_draws - py_draws)}")
    print(f"[OK] Draw-card set matches Java isDrawCard exactly: {len(py_draws)} cards.")





def parse_java_starter_set() -> set:
    """Extract STARTER_STRIKES_AND_DEFENDS from MacroEncoder.java.

    This set feeds deck-stat feature 4 (starter_curse_ratio) and the CAMPFIRE
    TOKE price on BOTH ends, so it is a second cross-end parity surface that
    had no test at all before: a mutation that shaved an entry out of the
    Python set passed every existing check (review finding F11, mutation
    MUT-E).
    """
    text = open(JAVA_MACRO_ENCODER, encoding="utf-8").read()
    m = re.search(
        r"STARTER_STRIKES_AND_DEFENDS\s*=\s*new HashSet<>\(Arrays\.asList\((.*?)\)\);",
        text, re.DOTALL)
    assert m, "MacroEncoder.STARTER_STRIKES_AND_DEFENDS not found"
    return set(re.findall(r'"([^"]+)"', m.group(1)))


def test_starter_set_matches_java():
    """STARTER_STRIKES_AND_DEFENDS must match MacroEncoder.java entry-for-entry."""
    java_starters = parse_java_starter_set()
    py_starters = set(STARTER_STRIKES_AND_DEFENDS)

    assert len(java_starters) == 10, (
        f"Java STARTER_STRIKES_AND_DEFENDS lists {len(java_starters)} cards, "
        f"expected 10 -- did the Java side change? {sorted(java_starters)}")
    assert py_starters == java_starters, (
        "Python starter set diverged from MacroEncoder.STARTER_STRIKES_AND_DEFENDS: "
        "python-only: {} java-only: {}".format(
            sorted(py_starters - java_starters),
            sorted(java_starters - py_starters)))
    # Every entry must also be resolvable by the card table, otherwise
    # is_starter_card() and get_card_metadata() disagree about the same card.
    for card in sorted(py_starters):
        assert card in STATIC_CARD_DATA, (
            f"starter card {card!r} is in the starter set but missing from "
            f"STATIC_CARD_DATA, so it silently falls back to (SKILL, cost 1)")
    print(f"[OK] Starter set matches MacroEncoder exactly: {len(py_starters)} cards, "
          f"all present in STATIC_CARD_DATA.")


def test_fallback_counters_are_wired():
    """The loud-fallback machinery must actually fire (review F11, MUT-F/F2).

    Both counters are exercised through the PRODUCTION path — `get_card_metadata`
    for the per-card hit and `compute_deck_macro_stats` for the deck-level count —
    because those are the two functions a mutation would neuter. `deck_stats_diagnostics`
    only reports them.
    """
    reset_fallback_counters()

    saved = dict(STATIC_CARD_DATA)
    try:
        STATIC_CARD_DATA.pop("cleave", None)
        stats = compute_deck_macro_stats(["Cleave"])
        assert len(stats) == 8, f"compute_deck_macro_stats must still return 8 dims, got {len(stats)}"
        diags = deck_stats_diagnostics(["Cleave"])
        assert diags["unknown_count"] == 1, (
            f"expected exactly 1 unknown card for a 1-card deck, got {diags}")
        assert diags["fallback_decks_cum"] >= 1, (
            "compute_deck_macro_stats did not record the deck-level fallback counter "
            "(mutation MUT-F2 would pass silently)")
        hits = fallback_hits()
        assert hits.get("cleave", 0) >= 1, (
            "get_card_metadata did not record the fallback hit for 'cleave' -- "
            "the loud-fallback machinery is not wired (mutation MUT-F)")
        # sanity: the fallback signature really is (SKILL, cost 1)
        assert get_card_metadata("cleave", False)[:2] == (TYPE_SKILL, 1), (
            "unknown-card fallback must remain (SKILL, cost 1) -- it is the value the "
            "whole diagnostics surface exists to make visible")
    finally:
        STATIC_CARD_DATA.clear()
        STATIC_CARD_DATA.update(saved)
        reset_fallback_counters()
    print("[OK] Loud-fallback counters fire for unknown cards "
          "(per-card hit and cumulative deck count).")
# ---------------------------------------------------------------------------
# Test 4: event-name alias table
# ---------------------------------------------------------------------------
def test_event_name_aliases():
    # 4a. every previously-broken Rust display name resolves to its agreed index
    for name, expected in BROKEN_RUST_EVENT_NAMES.items():
        got = resolve_event_index(name, where="test_macro_feature_parity")
        assert got == expected, (
            f"event {name!r} resolved to index {got}, expected {expected}")
    print(f"[OK] All {len(BROKEN_RUST_EVENT_NAMES)} previously-broken Rust event names "
          f"resolve to their agreed indices (Ssserpent -> slot 28, canonical Liars Game).")

    # 4b. every canonical slot is covered, and no alias points at an unused slot
    # unless that is explicitly documented.
    keys = set(EVENT_INDICES)
    covered = set(EVENT_INDICES.values()) | set(EVENT_NAME_ALIASES.values())
    assert covered == set(range(len(CANONICAL_EVENTS))), (
        f"canonical event slots not covered by any lookup key: "
        f"{sorted(set(range(len(CANONICAL_EVENTS))) - covered)}")
    for k, v in EVENT_NAME_ALIASES.items():
        assert 0 <= v < EVENT_CAP, f"alias {k!r} -> {v} outside EVENT_CAP={EVENT_CAP}"
        if k in keys:
            assert EVENT_INDICES[k] == v, (
                f"alias {k!r} -> {v} contradicts canonical index {EVENT_INDICES[k]}")
        # Every alias must land on a canonical entry (never the 'invalid' slot, and
        # never a slot beyond the canonical list -- slot 57 is deliberately unused).
        assert v < len(CANONICAL_EVENTS), (
            f"alias {k!r} -> {v} points past the {len(CANONICAL_EVENTS)} canonical "
            f"entries; only document a spare slot if you mean to allocate it")
        assert CANONICAL_EVENTS[v] != "invalid", f"alias {k!r} points at 'invalid'"
    # Ssserpent IS the canonical Liars Game event (live class
    # com.megacrit.cardcrawl.events.exordium.Sssserpent carries ID = "Liars Game"),
    # so it must share slot 28 -- no spare slot is allocated.
    assert EVENT_NAME_ALIASES["ssserpent"] == 28 == EVENT_INDICES["liarsgame"], (
        f"Ssserpent must alias onto canonical slot 28 ('liars game'), got "
        f"{EVENT_NAME_ALIASES['ssserpent']}")
    assert EVENT_CAP > len(CANONICAL_EVENTS), (
        "EVENT_CAP must leave spare room, but no event may claim one today")
    assert not [v for v in EVENT_NAME_ALIASES.values() if v >= len(CANONICAL_EVENTS)], (
        "no alias may point at a slot past the canonical list")

    # 4c. every Rust event display name resolves to a real slot. NOTE: the key
    # extraction itself is under test here -- the naive norm() used to be the
    # lookup key and it does not strip apostrophes or trailing decoration.
    text = open(RUST_EVENTS, encoding="utf-8").read()
    rust_names = sorted(set(re.findall(r'name:\s*"([^"]+)"\.to_string\(\)', text)))
    assert rust_names, "no Rust event display names parsed"
    invalid = []
    for name in rust_names:
        key = _event_lookup_key(name)
        idx = EVENT_INDICES.get(key, EVENT_NAME_ALIASES.get(key, 0))
        if idx == 0:
            invalid.append(name)
    assert not invalid, (
        f"{len(invalid)} Rust event display names still fall into the 'invalid' slot: "
        f"{invalid}. Add them to EVENT_NAME_ALIASES (and MacroEncoder) instead of "
        f"silently claiming index 0.")
    print(f"[OK] All {len(rust_names)} Rust event display names resolve to a real slot "
          f"({len(EVENT_NAME_ALIASES)} aliases, no contradictions with the canonical table).")


# ---------------------------------------------------------------------------
# Test 5: campfire TOKE price + event curse counting use real card types
# ---------------------------------------------------------------------------
def test_toke_and_curse_counts_use_card_types():
    # substring-based bug #1: these were counted as "basic"
    for name in ["PommelStrike", "WildStrike", "TwinStrike", "PerfectedStrike"]:
        assert get_card_metadata(norm(name), False)[0] == TYPE_ATTACK, name
        assert deck_starter_and_curse_count([name]) == 0, (
            f"{name} must NOT count towards the TOKE price (it is not a starter Strike)")
    # substring-based bug #2: these were NOT counted although they are curses
    for name in ["Clumsy", "Injury", "Necronomicurse", "AscendersBane"]:
        assert get_card_metadata(norm(name), False)[0] == TYPE_CURSE, name
        assert deck_starter_and_curse_count([name]) == 1, (
            f"{name} is a curse and must count towards the TOKE price")
    assert get_card_metadata("pride", False)[0] == TYPE_CURSE
    assert deck_starter_and_curse_count(["Pride"]) == 1, "Pride is a playable curse"

    deck = ["Strike_R", "Defend_R", "PommelStrike", "WildStrike", "TwinStrike",
            "PerfectedStrike", "Clumsy", "Injury", "Necronomicurse", "AscendersBane", "Pride"]
    assert deck_starter_and_curse_count(deck) == 7, (
        f"TOKE count must be Strike_R + Defend_R + 5 curses = 7, got "
        f"{deck_starter_and_curse_count(deck)}")

    # Event curse context (dim 263 / 264): every CURSE counted, only the three
    # permanent curses are non-removable.
    curse_count, has_removable = deck_curse_stats(deck)
    assert curse_count == 5, f"curse_count must be 5 (all curses), got {curse_count}"
    assert has_removable, "has_removable must be True (Clumsy/Injury/Pride are removable)"
    only_permanent = ["Necronomicurse", "AscendersBane", "CurseOfTheBell"]
    assert deck_curse_stats(only_permanent) == (3, False), (
        "Necronomicurse/AscendersBane/CurseOfTheBell must set curse_count=3, "
        f"has_removable=0, got {deck_curse_stats(only_permanent)}")
    assert deck_curse_stats(["Dazed", "Wound"]) == (0, False), (
        "statuses are not curses and must not add to the event curse count")
    print("[OK] TOKE price and event curse counts use real card types "
          "(no substring heuristics; has_removable is reachable).")


def main():
    print("=" * 70)
    print("MACRO FEATURE PARITY: python training side vs real game")
    print("=" * 70)
    test_no_unknown_card_fallback()
    test_card_facts_match_decompiled_source()
    test_draw_card_set_matches_java()
    test_starter_set_matches_java()
    test_fallback_counters_are_wired()
    test_event_name_aliases()
    test_toke_and_curse_counts_use_card_types()
    print("\nALL MACRO-FEATURE PARITY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
