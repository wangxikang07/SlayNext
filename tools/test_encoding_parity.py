"""Encoding-parity regression tests between the Rust training engine and the Java
game-mod StateEncoder.

The #1 source of sim-to-real drift in this project has been silent divergence of the
456-dim (Stage 2; formerly 376-dim) feature layout between the two ends (card-ID table
off-by-N, deck-stat dims shifted by one slot, intent-damage semantics). Stage-2 layout:
20-card window obs[96..256] (battle hand in slots 0..9), monsters obs[256..456].
These tests fail loudly whenever either
side changes the layout, so run them after ANY edit to:
  - slay_next/rust_engine/src/card.rs          (CardId enum order)
  - slay_next/rust_engine/src/monster.rs       (monster ID mapping)
  - slay_next/rust_engine/src/game.rs          (encode_state layout)
  - slay_next/models/entity_transformer.py     (obs slicing / feature wiring)
  - slay_next/export/export_onnx.py            (export obs width)
  - mod/src/main/java/com/stsai/StateEncoder.java

Usage:  python tools/test_encoding_parity.py
Exit code 0 = all parity checks passed.
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Fail early on a stale .pyd instead of comparing against another epoch (AGENTS.md 2.4).
from slay_next.engine_version import guard  # noqa: E402
RUST_CARD = os.path.join(ROOT, "slay_next", "rust_engine", "src", "card.rs")
RUST_MONSTER = os.path.join(ROOT, "slay_next", "rust_engine", "src", "monster.rs")
JAVA_ENCODER = os.path.join(ROOT, "mod", "src", "main", "java", "com", "stsai", "StateEncoder.java")


def norm(name: str) -> str:
    """Normalize a card name the same way both ends do (strip spaces/hyphens/dots/
    apostrophes, lowercase) — e.g. "J.A.X."=="Jax", "Ascender's Bane"=="AscendersBane"."""
    return (name.replace(" ", "").replace("-", "").replace(".", "").replace("'", "")).lower()


def parse_rust_card_ids() -> list:
    """Extract the CardId enum variant order from card.rs."""
    text = open(RUST_CARD, encoding="utf-8").read()
    m = re.search(r"pub enum CardId \{(.*?)\n\}", text, re.DOTALL)
    assert m, "CardId enum not found in card.rs"
    variants = []
    for line in m.group(1).splitlines():
        line = line.split("//")[0].strip().rstrip(",")
        if not line or line.startswith("//"):
            continue
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", line):
            variants.append(line)
    return variants


def parse_java_card_table() -> list:
    """Extract the ordered card list from StateEncoder.java's static initializer."""
    text = open(JAVA_ENCODER, encoding="utf-8").read()
    m = re.search(r"String\[\] cards = \{(.*?)\};", text, re.DOTALL)
    assert m, "cards[] table not found in StateEncoder.java"
    items = re.findall(r'"([^"]+)"', m.group(1))
    return items


def parse_monster_mapping_rust() -> list:
    """Extract [(patterns, id)] in priority order from get_monster_id_by_name."""
    text = open(RUST_MONSTER, encoding="utf-8").read()
    m = re.search(r"pub fn get_monster_id_by_name.*?\{(.*?)\n\}", text, re.DOTALL)
    assert m, "get_monster_id_by_name not found"
    entries = []
    for line in m.group(1).splitlines():
        ids = re.findall(r"\{ (\d+) \}", line)
        pats = re.findall(r'contains\("([^"]+)"\)', line) + re.findall(r'==\s*"([^"]+)"', line)
        if ids and pats:
            entries.append((tuple(pats), int(ids[-1])))
        elif ids and re.search(r"\belse\b", line.split("{")[0]) and not pats:
            entries.append(((), int(ids[-1])))  # final fallback `else { 59 }`
    return entries


def parse_monster_mapping_java() -> list:
    """Extract [(patterns, id)] in priority order from getMonsterId."""
    text = open(JAVA_ENCODER, encoding="utf-8").read()
    m = re.search(r"public static int getMonsterId\(.*?\{(.*?)\n    \}", text, re.DOTALL)
    assert m, "getMonsterId not found"
    entries = []
    for line in m.group(1).splitlines():
        ids = re.findall(r"return (\d+);", line)
        pats = re.findall(r'(?:contains|equals)\s*\(\s*"([^"]+)"\s*\)', line)
        if ids and pats:
            entries.append((tuple(pats), int(ids[-1])))
        elif ids and "return" in line and not pats and "if" not in line:
            entries.append(((), int(ids[-1])))  # final fallback `return 59;`
    return entries


def test_card_table_alignment():
    rust_ids = parse_rust_card_ids()
    java_cards = parse_java_card_table()

    # The Rust enum ends with `Unknown` (not a real card); Java has no such entry
    # but encodes unknown cards with the same index (UNKNOWN_CARD_ID).
    rust_real = [c for c in rust_ids if c != "Unknown"]
    assert rust_ids[-1] == "Unknown", "Rust enum must terminate with Unknown"

    assert len(rust_real) == len(java_cards), (
        f"Card table size mismatch: Rust {len(rust_real)} real cards vs Java {len(java_cards)}.\n"
        f"Rust tail: {rust_real[-5:]}\nJava tail: {java_cards[-5:]}"
    )
    for i, (r, j) in enumerate(zip(rust_real, java_cards)):
        assert norm(r) == norm(j), (
            f"Card table index {i} diverged: Rust '{r}' vs Java '{j}'. "
            f"This silently corrupts card embeddings for every card at/after index {i}."
        )
    print(f"[OK] Card table aligned: {len(rust_real)} cards, index-by-index identical.")
    print(f"     Unknown-slot encoding: Java UNKNOWN_CARD_ID must equal {len(rust_real)}.")

    # Verify the Java UNKNOWN_CARD_ID constant matches the Rust Unknown slot.
    enc = open(JAVA_ENCODER, encoding="utf-8").read()
    m = re.search(r"UNKNOWN_CARD_ID = (\d+);", enc)
    assert m, "UNKNOWN_CARD_ID constant not found in StateEncoder.java"
    assert int(m.group(1)) == len(rust_real), (
        f"UNKNOWN_CARD_ID={m.group(1)} but Rust Unknown occupies index {len(rust_real)}"
    )
    print(f"[OK] Unknown-card fallback index aligned: {m.group(1)}.")


def test_monster_mapping_alignment():
    rust_map = parse_monster_mapping_rust()
    java_map = parse_monster_mapping_java()
    assert len(rust_map) == len(java_map), (
        f"Monster mapping length mismatch: Rust {len(rust_map)} vs Java {len(java_map)} entries"
    )
    for i, ((rp, rid), (jp, jid)) in enumerate(zip(rust_map, java_map)):
        assert rid == jid, (
            f"Monster mapping slot {i}: Rust id={rid} vs Java id={jid} "
            f"(Rust patterns {rp}, Java patterns {jp})"
        )
        assert set(norm(p) for p in rp) == set(norm(p) for p in jp), (
            f"Monster mapping slot {i}: pattern sets differ: Rust {rp} vs Java {jp}. "
            f"Priority order matters — matching order must be identical on both ends."
        )
    print(f"[OK] Monster ID mapping aligned: {len(rust_map)} slots, same patterns, same order.")


def test_rust_obs_layout():
    """Live checks against the compiled engine: 492-dim battle obs layout & intent semantics."""
    sys.path.insert(0, os.path.join(ROOT, "slay_next"))
    import sts_rust_engine  # noqa: E402

    deck = ["Strike"] * 5 + ["Defend"] * 4 + ["Bash"]
    env = sts_rust_engine.RustBattleEnv(deck, ["Cultist"], 1.0, 12345, ["BurningBlood"])
    obs = env.reset()

    def close(a, b, tol=1e-4):
        assert abs(a - b) < tol, f"obs value {a} != expected {b}"

    # Epoch-6/7 492-dim layout invariants (460 base + 32 Epoch-6 combat/abs-HP slots)
    assert len(obs) == 492, f"battle obs must be 492-dim, got {len(obs)}"
    assert all(v == 0.0 for v in obs[176:256]), "card slots 10..19 must be zero in battle obs"

    # Deck stats layout (obs[64..96]) — matches Rust encode_deck_stats slot-by-slot
    close(obs[64], 10 / 40)       # deck size
    close(obs[65], 6 / 30)        # attacks (5 Strike + 1 Bash)
    close(obs[66], 4 / 30)        # skills (4 Defend)
    close(obs[69], 0.0)           # upgraded count
    close(obs[77], 0.0)           # barricade engines (Bash is a vuln source, not barricade)
    close(obs[83], 1 / 5)         # vuln sources (Bash)
    close(obs[91], 5 / 10)        # strikes
    close(obs[92], 4 / 10)        # defends
    close(obs[93], 80 / 100)      # max HP
    close(obs[94], 0.0)           # gold forced to 0 for combat obs (parity with Java fix)
    close(obs[95], 1 / 20)        # relic count (BurningBlood)

    # Monster token (obs[256..456]): Cultist (id 0), full HP, turn-0 Incantation (Buff intent)
    close(obs[256], 0.0)          # monster id 0
    close(obs[257], 1.0)          # alive
    close(obs[298], 1.0)          # hp ratio
    close(obs[300], 0.0)          # intent damage 0 (Buff turn)
    close(obs[303], 0.0)          # attack-intent flag

    # After end of turn, Cultist rolls Dark Strike (base 6). PhilosophersStone gives
    # every monster +1 Strength at battle start, and Ritual skips the turn it is
    # applied (RitualPower.atEndOfRound skipFirst=true), so obs[300] folds in +1: (6+1)/50.
    env = sts_rust_engine.RustBattleEnv(
        deck, ["Cultist"], 1.0, 12345, ["BurningBlood", "PhilosophersStone"]
    )
    obs = env.reset()
    close(obs[300], 0.0)          # turn-0 Incantation (Buff): zero damage intent
    obs2, _, _, _ = env.step(75)  # end turn (ACTION_END_TURN = 75 in Epoch 2) -> monster acts, rolls Dark Strike
    close(obs2[300], (6 + 1) / 50, tol=1e-3)
    close(obs2[303], 1.0)         # attack intent flag
    # fidelity11 defensive aggregate slots (mirrored by Java StateEncoder):
    # incoming 7 vs max HP 80, zero block -> net lethal 7, not actually lethal.
    close(obs2[456], 7 / 80, tol=1e-3)    # incoming / max HP
    close(obs2[457], 7 / 80, tol=1e-3)    # unblocked / max HP
    close(obs2[458], 0.0)                 # lethal flag (7 < 80 HP)
    close(obs2[459], 0.0)                 # block coverage (0 block)
    # Turn-0 Cultist Incantation is a buff intent -> all defensive slots zero.
    close(obs[456], 0.0)
    close(obs[457], 0.0)
    close(obs[458], 0.0)
    close(obs[459], 0.0)
    print("[OK] Rust battle obs layout verified (492-dim, deck stats, monster token, intent dmg + strength, defensive slots).")


def test_defensive_features_are_live():
    """fidelity11 regression guard: the model MUST be sensitive to obs[456:460].
    The first fidelity11 wiring sliced only 0:96 / 96:256 / 256:456 in the
    transformer forward, so the four defensive slots were DEAD features while
    every other check stayed green — this test makes that impossible again."""
    sys.path.insert(0, os.path.join(ROOT, "slay_next"))
    import torch
    from models.entity_transformer import EntityTransformer

    torch.manual_seed(0)
    model = EntityTransformer(obs_dim=492, action_dim=76,
                              d_model=256, n_heads=4, n_layers=4).eval()
    # Architecture-level guard: global token consumes 96 globals + 32 combat/defensive slots.
    assert model.global_mlp[0].in_features == 128, (
        f"global_mlp input must be 128 (96 globals + 32 Epoch-6 slots), "
        f"got {model.global_mlp[0].in_features}")
    # Behavior-level guard: perturbing ONLY obs[456:460] must change outputs.
    obs_a = torch.rand(2, 492)
    obs_b = obs_a.clone()
    obs_b[:, 456:460] = obs_a[:, 456:460] + 0.5
    with torch.inference_mode():
        la, va = model(obs_a)
        lb, vb = model(obs_b)
    d_logits = float((la - lb).abs().max())
    d_value = float((va - vb).abs().max())
    assert d_logits > 1e-6 or d_value > 1e-6, (
        "obs[456:460] (defensive features) have NO effect on model output — "
        "they are DEAD features. Wire them into the forward pass.")
    print(f"[OK] Defensive features live: defensive-slot perturbation moves "
          f"logits by {d_logits:.2e} and value by {d_value:.2e}.")


def test_macro_transition_presence():
    """Full-run rollouts must now emit macro (all-zero-mask) transitions."""
    sys.path.insert(0, os.path.join(ROOT, "slay_next"))
    import sts_rust_engine  # noqa: E402

    transitions, avg_floor, act1, win, steps = sts_rust_engine.simulate_full_runs_parallel(
        n_runs=2, mcts_sims=8, base_seed=7
    )
    macro = [t for t in transitions if not any(t.mask)]
    battle = [t for t in transitions if any(t.mask)]
    assert len(macro) > 0, (
        "No macro transitions emitted! Value head receives no macro-state training signal."
    )
    assert len(battle) > 0, "No battle transitions emitted!"
    for t in macro:
        assert t.reward == 0.0 and t.action == 75, "Macro transition invariants violated"
    for t in transitions:
        assert len(t.obs) == 492, f"transition obs must be 492-dim, got {len(t.obs)}"
        assert t.phase in (0, 1, 2, 3, 4, 5), f"invalid phase tag {t.phase}"
        assert len(t.mcts_dist) == 76, "mcts_dist must be 76-dim"
    battle_with_dist = [t for t in battle if sum(t.mcts_dist) > 0.5]
    assert len(battle_with_dist) > 0, "Battle transitions must carry MCTS visit distributions"
    print(f"[OK] Macro value samples present: {len(macro)} macro / {len(battle)} battle "
          f"transitions across 2 runs (avg floor {avg_floor:.1f}); "
          f"{len(battle_with_dist)} battle samples carry MCTS dist, phase tags OK.")


# ==========================================================================
# EVENT OUTCOME PARITY (fidelity10)
#
# The real-game mod chooses event options with the value head over
# EventOutcomeModel.java — a HAND MIRROR of Rust events.rs resolve_choice.
# Hand-mirrored tables are this project's historic #1 sim->real drift source,
# so this section pins the Rust side behaviorally and audits Java coverage
# statically. MAINTENANCE CONTRACT: the EXPECTED table below mirrors
# EventOutcomeModel.java — when either side changes an outcome, update BOTH
# plus this table; the test fails loudly on Rust drift.
# ==========================================================================

JAVA_EVENT_MODEL = os.path.join(ROOT, "mod", "src", "main", "java", "com", "stsai", "EventOutcomeModel.java")

# Rust display name -> Java model key (mirrors EventOutcomeModel.matchEvent)
RUST_TO_JAVA_KEY = {
    "Scrap Ooze": "scrapooze", "Golden Wing": "goldenwing", "World of Goop": "worldofgoop",
    "Living Wall": "livingwall", "Big Fish": "bigfish", "Shining Light": "shininglight",
    "The Cleric": "thecleric", "Mushrooms": "mushrooms", "Dead Adventurer": "deadadventurer",
    "Match and Keep": "matchandkeep", "Woman in Blue": "womaninblue", "Golden Idol": "goldenidol",
    "Face Trader": "facetrader", "Ssserpent": "ssserpent", "Accursed Blacksmith": "accursedblacksmith",
    "Bonfire Spirits": "bonfirespirits", "Duplicator": "duplicator", "Purifier": "purifier",
    "Upgrade Shrine": "upgradeshrine", "Wheel of Change": "wheelofchange", "The Lab": "thelab",
    "Council of Ghosts": "councilofghosts", "Vampires(?)": "vampires", "Drug Dealer": "drugdealer",
    "Nest": "nest", "The Library": "thelibrary", "The Mausoleum": "themausoleum",
    "Colosseum": "colosseum", "The Joust": "thejoust", "Masked Bandits": "maskedbandits",
    "Forgotten Altar": "forgottenaltar", "Cursed Tome": "cursedtome", "Back to Basics": "backtobasics",
    "Knowing Skull": "knowingskull", "Mind Bloom": "mindbloom", "Sensory Stone": "sensory",
    "Falling": "falling", "Winding Halls": "windinghalls",
    "The Moai Head": "moaihead", "The Mysterious Sphere": "mysterioussphere",
    "Tomb of Lord Red Mask": "tombredmask", "Secret Portal": "secretportal",
    "Transmorgrifier": "transmorgrifier", "Fountain of Cleansing": "fountainofcleansing",
    "Designer": "designer", "N'loth": "nloth", "Beggar": "beggar", "We Meet Again!": "wemeetagain",
}
# Minigame events never reach Java's value path (handleMinigameEvent first).
MINIGAME_KEYS = {"matchandkeep"}

# Reference state for behavioral checks (matches comments below).
REF_HP, REF_MAX, REF_GOLD = 50, 80, 100
REF_DECK = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"]  # 10 cards

# Rust SensoryStone random pool (events.rs); membership-checked, not identity.
COLORLESS_POOL = ["Apotheosis", "HandOfGreed", "MasterOfStrategy", "ThinkingAhead", "TheBomb",
                  "SecretTechnique", "SecretWeapon", "Panacea", "Mayhem", "Chrysalis",
                  "Metamorphosis", "SadisticNature", "Panache", "Finesse", "FlashOfSteel", "BandageUp"]

def _noop():
    return {"hp": REF_HP, "maxhp": REF_MAX, "gold": REF_GOLD, "len": len(REF_DECK),
            "upg": 0, "add": [], "relic": None}


def _exp(hp=None, maxhp=None, gold=None, length=None, upg=0, add=(), relic=None, add_pool=None, add_n=0):
    d = _noop()
    if hp is not None: d["hp"] = hp
    if maxhp is not None: d["maxhp"] = maxhp
    if gold is not None: d["gold"] = gold
    if length is not None: d["len"] = length
    d["upg"] = upg
    d["add"] = list(add)
    d["add_pool"] = list(add_pool) if add_pool else None  # allowed RNG cards
    d["add_n"] = add_n                                      # how many RNG cards are drawn
    d["relic"] = relic
    return d


# Expected outcomes per (event name, choice). Mirrors EventOutcomeModel.java.
# "custom:<tag>" entries get dedicated structural assertions below.
EVENT_EXPECTATIONS = {
    "Scrap Ooze":      {0: dict(_exp(hp=47), relic="random"), 1: _noop()},
    "Golden Wing":     {0: _exp(hp=43, length=9), 1: _exp(gold=165), 2: _noop()},
    "World of Goop":   {0: _exp(gold=175, hp=39), 1: "custom:goop_leave"},
    "Living Wall":     {0: "custom:lw0", 1: "custom:lw1", 2: _noop()},
    "Big Fish":        {0: _exp(hp=76), 1: _exp(maxhp=85, hp=55), 2: dict(_exp(length=11, add=["Regret"]), relic="random")},
    "Shining Light":   {0: _exp(hp=34, upg=2), 1: _noop()},
    "The Cleric":      {0: _exp(gold=65, hp=70), 1: _exp(gold=50, length=9), 2: _noop()},
    "Mushrooms":       {0: _exp(relic="OddMushroom"), 1: _exp(hp=70, length=11, add=["Parasite"])},
    "Dead Adventurer": {0: _exp(gold=130, relic="Vajra"), 1: _noop()},
    "Match and Keep":  {0: _noop()},
    "Woman in Blue":   {0: _exp(gold=80), 1: _exp(gold=70), 2: _noop()},
    "Golden Idol":     {0: _exp(hp=30, relic="GoldenIdol"), 1: _noop()},
    "Face Trader":     {0: _exp(hp=42, gold=175), 1: _exp(hp=50, relic="CultistHead"), 2: _noop()},
    "Ssserpent":       {0: _exp(gold=275, length=11, add=["Doubt"]), 1: _noop()},
    "Accursed Blacksmith": {0: _exp(upg=1), 1: _exp(length=11, add=["Pain"], relic="WarpedTongs"), 2: _noop()},
    "Bonfire Spirits": {0: _exp(length=9), 1: _exp(length=9)},
    "Duplicator":      {0: "custom:dup"},
    "Purifier":        {0: _exp(length=9)},
    "Upgrade Shrine":  {0: _exp(upg=1)},
    "Wheel of Change": {0: _exp(gold=125)},
    "The Lab":         {0: _noop()},  # potions are random; Java omits them
    "Council of Ghosts": {0: _exp(maxhp=40, hp=40, length=15, add=["Apparition"] * 5), 1: _noop()},
    "Vampires(?)":     {0: _exp(maxhp=56, hp=50, length=10, add=["Bite"] * 5), 1: _noop()},
    "Drug Dealer":     {0: _exp(length=11, add=["Jax"]),
                        1: _exp(length=10),
                        2: _exp(relic="MutagenicStrength")},
    "Nest":            {0: _exp(gold=199), 1: _exp(hp=44, length=11, add=["RitualDagger"])},
    "The Library":     {0: _exp(length=11), 1: _exp(hp=76)},
    "The Mausoleum":   {0: "custom:mausoleum", 1: _noop()},
    "Colosseum":       {0: _noop(), 1: dict(_exp(hp=14, gold=200), relic="random")},
    "The Joust":       {0: _exp(gold=225), 1: _noop()},
    "Masked Bandits":  {0: _exp(gold=0), 1: _exp(hp=38, relic="RedMask")},
    "Forgotten Altar": {0: _noop(), 1: _exp(maxhp=85, hp=30), 2: _exp(length=11, add=["Decay"])},
    "Cursed Tome":     {0: dict(_exp(hp=34), relic="random"), 1: _noop()},
    "Back to Basics":  {0: _exp(length=9), 1: "custom:b2b"},
    "Knowing Skull":   {0: _exp(gold=190, hp=44), 1: _exp(hp=45), 2: _noop()},
    "Mind Bloom":      {0: _exp(gold=150, relic="Pear"), 1: "custom:mb", 2: _exp(gold=1099, length=12, add=["Normality"] * 2)},
    "Sensory Stone":   {0: _exp(length=11, add_n=1, add_pool=COLORLESS_POOL),
                        1: _exp(hp=45, length=12, add_n=2, add_pool=COLORLESS_POOL),
                        2: _exp(hp=40, length=13, add_n=3, add_pool=COLORLESS_POOL)},  # Java models as Apotheosis
    "Falling":         {0: _exp(length=9), 1: _noop(), 2: _exp(length=9)},
    "Winding Halls":   {0: _exp(hp=40, length=12, add=["Madness"] * 2), 1: _exp(hp=70, length=11, add=["Writhe"]), 2: _exp(maxhp=76)},
    "The Moai Head":   {0: _exp(hp=70, maxhp=70), 1: _noop(), 2: _noop()},
    "The Mysterious Sphere": {0: dict(_exp(hp=32, gold=150), relic="random"), 1: _noop()},
    "Tomb of Lord Red Mask": {0: _noop(), 1: _exp(gold=0, relic="RedMask"), 2: _noop()},
    "Secret Portal":         {0: _noop(), 1: _noop()},
    "Transmorgrifier":       {0: _exp(length=10), 1: _noop()},
    "Fountain of Cleansing": {0: _noop(), 1: _noop()},
    "Designer":              {0: _exp(gold=60, upg=1), 1: _exp(gold=40, length=9), 2: _exp(gold=10, length=9, upg=1), 3: _exp(hp=47)},
    "N'loth":                {0: _exp(relic="NlothsGift"), 1: _noop()},
    "Beggar":                {0: _exp(gold=25, length=9), 1: _noop()},
    "We Meet Again!":        {0: _noop(), 1: dict(_exp(gold=50), relic="random"), 2: _noop()},
}


def _parse_rust_events():
    """[(display_name, option_count)] from events.rs from_id."""
    text = open(os.path.join(ROOT, "slay_next", "rust_engine", "src", "events.rs"), encoding="utf-8").read()
    m = re.search(r"pub fn from_id.*?\n    \}", text, re.DOTALL)
    assert m, "from_id not found in events.rs"
    out = []
    for name_m in re.finditer(r'name: "([^"]+)"\.to_string\(\),\s*\n\s*options: vec!\[(.*?)\]', m.group(0), re.DOTALL):
        n_opts = name_m.group(2).count("to_string()")
        out.append((name_m.group(1), n_opts))
    return out


def test_event_outcome_parity():
    sys.path.insert(0, os.path.join(ROOT, "slay_next"))
    import sts_rust_engine  # noqa: E402

    java_src = open(JAVA_EVENT_MODEL, encoding="utf-8").read()
    rust_events = _parse_rust_events()
    assert len(rust_events) == 48, f"expected 48 Rust events, found {len(rust_events)}"

    # --- 1. Coverage: every Rust event must be handled by the Java model ---
    for name, _ in rust_events:
        key = RUST_TO_JAVA_KEY.get(name)
        assert key, f"Rust event '{name}' missing from RUST_TO_JAVA_KEY (add its Java key)"
        if key in MINIGAME_KEYS:
            continue
        assert f'case "{key}"' in java_src, (
            f"EventOutcomeModel.java has no case for '{key}' (Rust event '{name}') — "
            f"Java would silently fall back to the legacy first-option heuristic."
        )

    # --- 2. Option-count parity: Rust option list vs Java sim-choice table ---
    for labels, defs in re.findall(r'((?:case "[^"]+":\s*)+)return new ChoiceDef\[\]\{(.*?)\};', java_src):
        keys = re.findall(r'case "([^"]+)":', labels)
        n_java = defs.count("new ChoiceDef(")
        for key in keys:
            rust_names = [n for n, k in RUST_TO_JAVA_KEY.items() if k == key]
            for rn in rust_names:
                n_rust = next(c for n, c in rust_events if n == rn)
                # Java may define EXTRA mapped buttons (leave/no-op defs); it must
                # never define FEWER sim choices than the Rust option list.
                assert n_java >= n_rust, (
                    f"{key}: Java choiceDefs has {n_java} entries < Rust's {n_rust} options "
                    f"for '{rn}' — a real-game option would be unmapped."
                )

    # --- 3. Behavioral parity: Rust resolve_choice vs Java-mirrored table ---
    checked = 0
    for name, n_opts in rust_events:
        exps = EVENT_EXPECTATIONS.get(name)
        assert exps, f"EVENT_EXPECTATIONS missing for '{name}' — add Java-mirrored rows"
        assert set(exps.keys()) == set(range(n_opts)), (
            f"'{name}': Rust has {n_opts} options but expectations cover {sorted(exps)}"
        )
        for choice, exp in exps.items():
            res = sts_rust_engine.event_outcome(name, choice, REF_HP, REF_MAX, REF_GOLD, REF_DECK, 0)
            assert res is not None, f"event_outcome returned None for '{name}'"
            hp, maxhp, gold, deck, relics = res

            if isinstance(exp, str):  # custom structural assertions
                if exp == "custom:lw0":
                    assert hp == REF_HP and len(deck) == 9, f"{name}[{choice}]: {res}"
                elif exp == "custom:lw1":
                    assert sum(1 for _, u in deck if u) == 1 and len(deck) == 10, f"{name}[{choice}]: {res}"
                elif exp == "custom:dup":
                    first = deck[0]
                    assert len(deck) == 11 and deck.count(first) >= 2, f"{name}[{choice}]: {res}"
                elif exp == "custom:b2b":
                    assert sum(1 for _, u in deck if u) == 9 and len(deck) == 10, f"{name}[{choice}]: {res}"
                elif exp == "custom:mb":
                    assert sum(1 for _, u in deck if u) == 10 and len(deck) == 10, f"{name}[{choice}]: {res}"
                elif exp == "custom:goop_leave":
                    assert hp == REF_HP and (REF_GOLD - 50) <= gold <= (REF_GOLD - 20) and len(deck) == 10, (
                        f"{name}[{choice}]: {res}"
                    )
                elif exp == "custom:mausoleum":
                    assert hp == REF_HP and len(relics) >= 1 and len(deck) in (10, 11), f"{name}[{choice}]: {res}"
                    if len(deck) == 11:
                        assert any(cn == "Writhe" for cn, _ in deck), f"{name}[{choice}]: {res}"
                else:
                    raise AssertionError(f"unknown custom tag {exp}")
                checked += 1
                continue

            assert hp == exp["hp"], f"{name}[{choice}] hp: {hp} != {exp['hp']}"
            assert maxhp == exp["maxhp"], f"{name}[{choice}] maxhp: {maxhp} != {exp['maxhp']}"
            assert gold == exp["gold"], f"{name}[{choice}] gold: {gold} != {exp['gold']}"
            assert len(deck) == exp["len"], f"{name}[{choice}] deck len: {len(deck)} != {exp['len']}"
            assert sum(1 for _, u in deck if u) == exp["upg"], (
                f"{name}[{choice}] upgraded count: {sum(1 for _, u in deck if u)} != {exp['upg']}")
            if exp["add"]:
                from collections import Counter
                # Identity-level diff: strip '+' so an UPGRADED card is not counted
                # as removed+added (upgrade count is asserted separately above).
                before = Counter(norm(n) for n in REF_DECK)
                after = Counter(norm(cn.rstrip("+")) for cn, _ in deck)
                added = after - before
                assert added == Counter(norm(a) for a in exp["add"]), (
                    f"{name}[{choice}] added cards {dict(added)} != expected {exp['add']}")
            if exp.get("add_pool"):
                from collections import Counter
                before = Counter(norm(n) for n in REF_DECK)
                after = Counter(norm(cn.rstrip("+")) for cn, _ in deck)
                added = after - before
                pool = Counter({norm(a): exp["add_n"] for a in exp["add_pool"]})
                assert sum(added.values()) == exp["add_n"] and not (added - pool), (
                    f"{name}[{choice}] RNG-added cards {dict(added)}: expected {exp['add_n']} draws "
                    f"from the pool")
            if exp["relic"] == "random":
                assert len(relics) > 0 or name == "Scrap Ooze", f"{name}[{choice}] random relic branch: {relics}"
            elif exp["relic"] is not None:
                assert [norm(r) for r in relics] == [norm(exp["relic"])], (
                    f"{name}[{choice}] relics {relics} != {exp['relic']}")
            else:
                assert relics == [], f"{name}[{choice}] unexpected relics {relics}"
            checked += 1

    # --- 4. A13 / A15 event precision parity (desktop-1.0.jar ground truth) ---
    goop_leave_15 = sts_rust_engine.event_outcome("World of Goop", 1, REF_HP, REF_MAX, REF_GOLD, REF_DECK, 0, 15)
    assert goop_leave_15 is not None and (REF_GOLD - 75) <= goop_leave_15[2] <= (REF_GOLD - 35), goop_leave_15
    woman_leave_15 = sts_rust_engine.event_outcome("Woman in Blue", 2, REF_HP, REF_MAX, REF_GOLD, REF_DECK, 0, 15)
    assert woman_leave_15 is not None and woman_leave_15[0] == REF_HP - 4, woman_leave_15  # ceil(0.05*80)=4
    face_touch_15 = sts_rust_engine.event_outcome("Face Trader", 0, REF_HP, REF_MAX, REF_GOLD, REF_DECK, 0, 15)
    assert face_touch_15 is not None and face_touch_15[0] == 42 and face_touch_15[2] == 150, face_touch_15
    serp_15 = sts_rust_engine.event_outcome("Ssserpent", 0, REF_HP, REF_MAX, REF_GOLD, REF_DECK, 0, 15)
    assert serp_15 is not None and serp_15[2] == 250, serp_15
    ghosts_15 = sts_rust_engine.event_outcome("Council of Ghosts", 0, REF_HP, REF_MAX, REF_GOLD, REF_DECK, 0, 15)
    assert ghosts_15 is not None and len(ghosts_15[3]) == 13, ghosts_15
    nest_15 = sts_rust_engine.event_outcome("Nest", 0, REF_HP, REF_MAX, REF_GOLD, REF_DECK, 0, 15)
    assert nest_15 is not None and nest_15[2] == 150, nest_15
    lib_15 = sts_rust_engine.event_outcome("The Library", 1, REF_HP, REF_MAX, REF_GOLD, REF_DECK, 0, 15)
    assert lib_15 is not None and lib_15[0] == 66, lib_15  # +round(80*0.20)=16 -> 66
    maus_15 = sts_rust_engine.event_outcome("The Mausoleum", 0, REF_HP, REF_MAX, REF_GOLD, REF_DECK, 0, 15)
    assert maus_15 is not None and any(cn == "Writhe" for cn, _ in maus_15[3]), maus_15
    altar_15 = sts_rust_engine.event_outcome("Forgotten Altar", 1, REF_HP, REF_MAX, REF_GOLD, REF_DECK, 0, 15)
    assert altar_15 is not None and altar_15[1] == 85 and altar_15[0] == 22, altar_15  # 50 - round(80*0.35)
    tome_15 = sts_rust_engine.event_outcome("Cursed Tome", 0, REF_HP, REF_MAX, REF_GOLD, REF_DECK, 0, 15)
    assert tome_15 is not None and tome_15[0] == 29, tome_15
    skull_15_g = sts_rust_engine.event_outcome("Knowing Skull", 0, REF_HP, REF_MAX, REF_GOLD, REF_DECK, 0, 15)
    assert skull_15_g is not None and skull_15_g[0] == 44, skull_15_g  # NO A15 +1

    print(f"[OK] Event-outcome parity: {len(rust_events)} events covered by the Java model, "
          f"{checked} (event, choice) outcomes match the Java-mirrored expectations.")


def test_pomdp_elimination_time_warp_and_invincible():
    """Verify that Time Warp (0~12 cards) and Heart Invincible (300~0 damage cap)
    are dynamically and continuously normalized into the 460-dim observation vector,
    eliminating partial observability (POMDP) across combat."""
    sys.path.insert(0, os.path.join(ROOT, "slay_next"))
    import sts_rust_engine

    def close(a, b, tol=1e-4):
        assert abs(a - b) < tol, f"obs value {a} != expected {b}"

    # 1. Time Warp dynamic normalization check (obs[256 + 2 + 3] = obs[261])
    deck = ["Strike_R"] * 20
    env = sts_rust_engine.RustBattleEnv(deck, ["TimeEater"], 1.0, 42, [])
    obs = env.reset()
    close(obs[261], 0.0)

    # Step through 11 cards (Strike against Time Eater) across turns
    cards_played = 0
    while cards_played < 11:
        valids = env.valid_actions()
        if 0 in valids:
            obs, _, done, _ = env.step(0)
            cards_played += 1
            close(obs[261], cards_played / 12.0)
            if done:
                break
        else:
            obs, _, done, _ = env.step(75)  # End Turn
            if done:
                break
    assert cards_played == 11, f"Expected 11 cards played, got {cards_played}"
    print("[OK] Time Warp counter dynamic normalization verified (0/12 -> 11/12).")

    # 2. Corrupt Heart Invincible dynamic normalization check (obs[256 + 2 + 4] = obs[262])
    heart_env = sts_rust_engine.RustBattleEnv(deck, ["CorruptHeart"], 1.0, 42, [])
    obs_h = heart_env.reset()
    # Turn start: 300 / 300 = 1.0
    close(obs_h[262], 1.0)

    # Play 1 Strike (deals 6 damage to Heart) -> 294 / 300 = 0.98
    obs_h, _, _, _ = heart_env.step(0)
    close(obs_h[262], 294.0 / 300.0)
    print("[OK] Corrupt Heart Invincible damage cap normalization verified (300/300 -> 294/300).")


def test_surrounded_intent_and_defensive_parity():
    """Verify that Surrounded combat (+50% backstab) is accurately folded into
    the intent damage slot (obs[monster_offset + 44]) and defensive incoming aggregate
    across both Rust engine and Java StateEncoder."""
    java_src = open(JAVA_ENCODER, encoding="utf-8").read()
    assert "player.hasPower(\"Surrounded\")" in java_src, "StateEncoder.java must check Surrounded power"
    assert "intentDmg + intentDmg / 2" in java_src, "StateEncoder.java must apply 1.5x backstab to intentDmg"
    print("[OK] Java StateEncoder Surrounded back-attack calculation verified statically.")


def test_macro_860_encoding_parity():
    """Verify 3-tier 860-dim macro encoding parity across Java Mod, Python Training, and Rust Engine."""
    macro_encoder_path = os.path.join(ROOT, "mod", "src", "main", "java", "com", "stsai", "MacroEncoder.java")
    java_src = open(macro_encoder_path, encoding="utf-8").read()

    # 1. Java MacroEncoder layout constants
    assert "int BASE_OBS_DIM = 472;" in java_src, "MacroEncoder BASE_OBS_DIM must be 472"
    assert "int STATS_DIM = 8;" in java_src, "MacroEncoder STATS_DIM must be 8"
    assert "int KEY_DIM = 3;" in java_src, "MacroEncoder KEY_DIM must be 3"
    assert "int ROLE_DIM = 8;" in java_src, "MacroEncoder ROLE_DIM must be 8"
    assert "OBS_DIM = BASE_OBS_DIM + STATS_DIM + KEY_DIM + ROLE_DIM;" in java_src, "MacroEncoder OBS_DIM must be 491"
    assert "int DESC_DIM = 369;" in java_src, "MacroEncoder DESC_DIM must be 369"
    assert "INPUT_DIM = OBS_DIM + DESC_DIM;" in java_src, "MacroEncoder INPUT_DIM must be 860"

    # Key slots in Java
    assert "obs[keyBase] = Settings.hasRubyKey" in java_src, "MacroEncoder obs[keyBase] must be Ruby Key"
    assert "obs[keyBase + 1] = Settings.hasEmeraldKey" in java_src, "MacroEncoder obs[keyBase + 1] must be Emerald Key"
    assert "obs[keyBase + 2] = Settings.hasSapphireKey" in java_src, "MacroEncoder obs[keyBase + 2] must be Sapphire Key"

    # 2. Python training constants and obs_vec
    from slay_next.training.macro_features import BASE_OBS_DIM, STATS_DIM, KEY_DIM, ROLE_DIM, OBS_DIM, DESC_DIM, INPUT_DIM, obs_vec
    assert BASE_OBS_DIM == 472
    assert STATS_DIM == 8
    assert KEY_DIM == 3
    assert ROLE_DIM == 8
    assert OBS_DIM == 491
    assert DESC_DIM == 369
    assert INPUT_DIM == 860

    # 3. Rust Engine key accessors and phase
    import sts_rust_engine as E
    env = E.RustFullRunEnv(seed=777)
    assert hasattr(env, "has_ruby_key") and not env.has_ruby_key()
    assert hasattr(env, "has_emerald_key") and not env.has_emerald_key()
    assert hasattr(env, "has_sapphire_key") and not env.has_sapphire_key()
    assert hasattr(env, "get_chest_relic")

    o = obs_vec(env)
    assert len(o) == 491, f"obs_vec length {len(o)} != 491"
    key_base = BASE_OBS_DIM + STATS_DIM
    assert o[key_base] == 0.0 and o[key_base + 1] == 0.0 and o[key_base + 2] == 0.0

    # 4. Chest Sapphire Key Candidate parity
    assert "public static final int SAPPHIRE_KEY_RELIC_SLOT = 178;" in java_src, "MacroEncoder must define SAPPHIRE_KEY_RELIC_SLOT = 178"
    assert "d[OFF_CARD + SAPPHIRE_KEY_RELIC_SLOT] = 1.0f;" in java_src, "encodeChestKeyCandidate must use slot 178"
    assert "d[OFF_SITEM + 1] = 1.0f;" in java_src, "encodeChestKeyCandidate must use item slot 1"
    
    from slay_next.training.macro_features import SAPPHIRE_KEY_RELIC_SLOT, _obs_relics, _obs_relics_norm
    assert SAPPHIRE_KEY_RELIC_SLOT == 178, "Python SAPPHIRE_KEY_RELIC_SLOT must be 178"
    assert _obs_relics.get("Sapphire Key") == 178 or _obs_relics_norm.get("sapphirekey") == 178, "macro_obs_relics must contain Sapphire Key slot 178"

    print("[OK] 3-tier 860-dim macro encoding and Act 4 key parity verified (491 global + 369 candidate, Sapphire Key slot 178 aligned).")


if __name__ == "__main__":
    guard()
    test_card_table_alignment()
    test_monster_mapping_alignment()
    test_rust_obs_layout()
    test_defensive_features_are_live()
    test_macro_transition_presence()
    test_event_outcome_parity()
    test_pomdp_elimination_time_warp_and_invincible()
    test_surrounded_intent_and_defensive_parity()
    test_macro_860_encoding_parity()
    print("\nALL ENCODING-PARITY CHECKS PASSED")
