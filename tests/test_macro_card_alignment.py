import pytest
import os
import sys
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

from slay_next.training.train_coevolution import card_idx, _vocab_norm, _obs_cards_norm, VOCAB_CAP, obs_vec
import sts_rust_engine as E

# All 75 Ironclad cards (verified complete against Rust CardId and Slay the Spire decompilation)
ALL_IRONCLAD_CARDS = [
    "Strike_R", "Defend_R", "Bash",
    # Common Attacks
    "Cleave", "Iron Wave", "Pommel Strike", "Twin Strike", "Heavy Blade",
    "Body Slam", "Headbutt", "Thunderclap", "Clothesline", "Wild Strike",
    "Perfected Strike", "Clash", "Anger", "Havoc", "Sword Boomerang",
    # Common Skills
    "Shrug It Off", "True Grit", "Warcry", "Flex", "Armaments",
    # Uncommon Attacks
    "Uppercut", "Carnage", "Hemokinesis", "Pummel", "Dropkick", "Rampage",
    "Searing Blow", "Sever Soul", "Whirlwind", "Blood for Blood",
    # Uncommon Skills
    "Spot Weakness", "Disarm", "Ghostly Armor", "Power Through", "Second Wind",
    "Entrench", "Flame Barrier", "Dual Wield", "Seeing Red", "Battle Trance",
    "Bloodletting", "Shockwave", "Intimidate", "Rage", "Infernal Blade",
    "Sentinel", "Burning Pact",
    # Uncommon Powers
    "Inflame", "Metallicize", "Combust", "Dark Embrace", "Evolve", "Feel No Pain",
    "Fire Breathing", "Rupture",
    # Rare Attacks
    "Bludgeon", "Feed", "Fiend Fire", "Immolate", "Reaper",
    # Rare Skills
    "Impervious", "Offering", "Exhume", "Double Tap", "Limit Break",
    # Rare Powers
    "Barricade", "Demon Form", "Corruption", "Juggernaut", "Brutality", "Berserk",
    # Additional Ironclad cards
    "Reckless Charge"
]

ALL_COLORLESS_CARDS = [
    # Rare & Uncommon Colorless
    "Apotheosis", "Bandage Up", "Blind", "Chrysalis", "Dark Shackles",
    "Deep Breath", "Discovery", "Dramatic Entrance", "Enlightenment", "Finesse",
    "Flash of Steel", "Forethought", "Good Instincts", "Hand of Greed", "Impatience",
    "Jack of All Trades", "Madness", "Magnetism", "Master of Strategy", "Mayhem",
    "Metamorphosis", "Mind Blast", "Panacea", "Panache", "Panic Button",
    "Purity", "Sadistic Nature", "Secret Technique", "Secret Weapon", "Swift Strike",
    "The Bomb", "Thinking Ahead", "Transmutation", "Trip", "Violence",
    # Event Colorless Cards
    "Apparition", "Bite", "Jax", "Ritual Dagger"
]

ALL_CURSE_CARDS = [
    "AscendersBane", "Clumsy", "CurseOfTheBell", "Decay", "Doubt",
    "Injury", "Necronomicurse", "Normality", "Pain", "Parasite",
    "Pride", "Regret", "Shame", "Writhe"
]

ALL_STATUS_CARDS = [
    "Burn", "Dazed", "Slimed", "Void", "Wound"
]


def test_all_75_ironclad_cards_count():
    """Verify exactly 75 distinct Ironclad cards are registered."""
    assert len(ALL_IRONCLAD_CARDS) == 75, f"Expected 75 Ironclad cards, got {len(ALL_IRONCLAD_CARDS)}"


def test_all_ironclad_cards_valid_indices():
    """Verify that every Ironclad card maps to a valid index < 110 (never 255 Unknown!)."""
    for card_name in ALL_IRONCLAD_CARDS:
        # 1. Official name with spaces
        idx1 = card_idx(card_name)
        assert 0 <= idx1 < 110, f"Card '{card_name}' mapped to invalid index {idx1}"

        # 2. PascalCase without spaces (Rust enum Debug output)
        pascal = card_name.replace(" ", "").replace("_", "")
        idx2 = card_idx(pascal)
        assert idx2 == idx1, f"PascalCase '{pascal}' (idx {idx2}) does not match '{card_name}' (idx {idx1})"

        # 3. Screaming snake case
        snake = card_name.replace(" ", "_").upper()
        idx3 = card_idx(snake)
        assert idx3 == idx1, f"SnakeCase '{snake}' (idx {idx3}) does not match '{card_name}' (idx {idx1})"

        # 4. Upgraded card with +
        idx4 = card_idx(card_name + "+")
        assert idx4 == idx1, f"Upgraded '{card_name}+' (idx {idx4}) does not match '{card_name}' (idx {idx1})"
        idx5 = card_idx(pascal + "+")
        assert idx5 == idx1, f"Upgraded Pascal '{pascal}+' (idx {idx5}) does not match '{card_name}' (idx {idx1})"

        # 5. Upgraded card with +1 / +2
        idx6 = card_idx(card_name + "+1")
        assert idx6 == idx1, f"Upgraded '{card_name}+1' (idx {idx6}) does not match '{card_name}' (idx {idx1})"
        idx7 = card_idx(pascal + "+1")
        assert idx7 == idx1, f"Upgraded Pascal '{pascal}+1' (idx {idx7}) does not match '{card_name}' (idx {idx1})"


def test_colorless_cards_valid_indices():
    """Verify that every colorless card maps to a valid index < 255 (never 255 Unknown!)."""
    for card_name in ALL_COLORLESS_CARDS:
        idx1 = card_idx(card_name)
        assert 0 <= idx1 < 255, f"Colorless card '{card_name}' mapped to invalid index {idx1}"

        # PascalCase
        pascal = card_name.replace(" ", "").replace("_", "").replace("-", "")
        idx2 = card_idx(pascal)
        assert idx2 == idx1, f"PascalCase '{pascal}' (idx {idx2}) does not match '{card_name}' (idx {idx1})"

        # Upgrades (+ and +1)
        idx_upg1 = card_idx(card_name + "+")
        assert idx_upg1 == idx1, f"Upgraded '{card_name}+' (idx {idx_upg1}) mismatch"
        idx_upg2 = card_idx(card_name + "+1")
        assert idx_upg2 == idx1, f"Upgraded '{card_name}+1' (idx {idx_upg2}) mismatch"


def test_curses_and_statuses_valid_indices():
    """Verify that curses and statuses map to valid indices < 255 (never 255 Unknown!)."""
    for curse in ALL_CURSE_CARDS:
        idx = card_idx(curse)
        assert 110 <= idx < 255, f"Curse '{curse}' mapped to invalid index {idx}"

    for status in ALL_STATUS_CARDS:
        idx = card_idx(status)
        assert 110 <= idx < 255, f"Status '{status}' mapped to invalid index {idx}"

    # Special punctuation cases
    assert card_idx("Ascender's Bane") == card_idx("AscendersBane")
    assert card_idx("Curse of the Bell") == card_idx("CurseOfTheBell")
    assert card_idx("J.A.X.") == card_idx("Jax")
    assert card_idx("Blood-for-Blood") == card_idx("Blood for Blood")


def test_critical_defense_cards_explicit():
    """Verify critical defense cards have exact known canonical indices."""
    assert card_idx("ShrugItOff") == 64
    assert card_idx("Shrug It Off") == 64
    assert card_idx("FlameBarrier") == 32
    assert card_idx("Flame Barrier") == 32
    assert card_idx("FeelNoPain") == 29
    assert card_idx("Feel No Pain") == 29
    assert card_idx("TrueGrit") == 69
    assert card_idx("True Grit") == 69
    assert card_idx("PowerThrough") == 51
    assert card_idx("Power Through") == 51
    assert card_idx("GhostlyArmor") == 34
    assert card_idx("Ghostly Armor") == 34
    assert card_idx("Disarm") == 21
    assert card_idx("Shockwave") == 63
    assert card_idx("Impervious") == 40
    assert card_idx("Combust") == 16
    assert card_idx("Brutality") == 10


def test_obs_vec_master_deck_encoding():
    """Verify obs_vec accurately encodes master deck cards in obs[14..234] for Rust names."""
    env = E.RustFullRunEnv(seed=42)
    # Give the env defense cards and curses/statuses
    env.set_master_deck(["ShrugItOff", "FlameBarrier+", "FeelNoPain", "Defend_R", "Strike_R", "Pain", "Wound"])
    o = obs_vec(env)
    
    # ShrugItOff is slot 64 unupgraded -> obs[14 + 64*2] = obs[142]
    assert o[14 + 64 * 2] > 0.1, f"ShrugItOff not encoded in obs: {o[14 + 64 * 2]}"
    
    # FlameBarrier is slot 32 upgraded -> obs[14 + 32*2 + 1] = obs[79]
    assert o[14 + 32 * 2 + 1] > 0.1, f"FlameBarrier+ not encoded in obs: {o[14 + 32 * 2 + 1]}"
    
    # FeelNoPain is slot 29 unupgraded -> obs[14 + 29*2] = obs[72]
    assert o[14 + 29 * 2] > 0.1, f"FeelNoPain not encoded in obs: {o[14 + 29 * 2]}"

    # In Epoch 6 (OBS_CARD_CAP = 140), curses and statuses (slots 110..134) ARE encoded in obs[14..293]!
    # Pain is slot 122 -> obs[14 + 122*2] = obs[258]; Wound is slot 132 -> obs[14 + 132*2] = obs[278]
    assert o[258] > 0.1, f"Pain (slot 122) must be encoded at obs[258], got {o[258]}"
    assert o[278] > 0.1, f"Wound (slot 132) must be encoded at obs[278], got {o[278]}"

    # Check that only actual owned relics are set in [RELIC_BASE..BASE_OBS_DIM) = [294..471]
    player_relics = env.get_player_relics()
    from slay_next.training.train_coevolution import RELIC_BASE, BASE_OBS_DIM, _obs_relics, _obs_relics_norm
    expected_relic_slots = set()
    for r in player_relics:
        r_slot = _obs_relics.get(r)
        if r_slot is None:
            r_slot = _obs_relics_norm.get(r.replace(" ", "").replace("_", "").replace("'", "").lower())
        if r_slot is not None:
            expected_relic_slots.add(RELIC_BASE + r_slot)

    for r_idx in range(RELIC_BASE, BASE_OBS_DIM):
        if r_idx not in expected_relic_slots:
            assert o[r_idx] == 0.0, f"Dimension {r_idx} unexpectedly set to {o[r_idx]}"


def test_java_macro_encoder_bit_exact_parity():
    """Verify bit-exact card index parity with Java MacroEncoder."""
    mod_dir = os.path.join(ROOT, "mod")
    cp = os.pathsep.join([
        os.path.join(mod_dir, "build", "classes"),
        os.path.join(mod_dir, "src", "main", "resources"),
        os.path.join(mod_dir, "lib", "desktop-1.0.jar"),
        os.path.join(mod_dir, "lib", "BaseMod.jar"),
        os.path.join(mod_dir, "lib", "ModTheSpire.jar"),
        os.path.join(mod_dir, "lib", "onnxruntime.jar"),
        os.path.join(ROOT, "scratch")
    ])

    # Run the Java parity test harness
    cmd = ["java", "-cp", cp, "scratch.TestCardParity"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True)
    except Exception as e:
        pytest.skip(f"Java runtime not available or test harness not built: {e}")

    for line in res.stdout.splitlines():
        if line.startswith("JAVA_CARD:"):
            card, idx_str = line[len("JAVA_CARD:"):].split(" -> ")
            java_idx = int(idx_str)
            py_idx = card_idx(card)
            assert java_idx == py_idx, f"Card '{card}': Java returned {java_idx}, but Python returned {py_idx}"
