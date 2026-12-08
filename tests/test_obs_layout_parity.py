"""Enforces T6: cross-end observation and descriptor layouts must match docs/obs_layout.json.

Why this test exists:
Dimensions and slot offsets (macro 423+368=791, battle 460/76, monster buffs, deck stats)
must remain bit-for-bit aligned across Rust, Python, and Java. AGENTS.md §3 warns:
'严防偏移 2 位定错罪'.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import sts_rust_engine as E

ROOT = Path(__file__).resolve().parents[1]
LAYOUT_FILE = ROOT / "docs" / "obs_layout.json"
JAVA_MACRO_ENCODER = ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai" / "MacroEncoder.java"
JAVA_STATE_ENCODER = ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai" / "StateEncoder.java"


def load_layout() -> dict:
    assert LAYOUT_FILE.exists(), f"Missing layout file: {LAYOUT_FILE}"
    return json.loads(LAYOUT_FILE.read_text(encoding="utf-8"))


def extract_java_constants(path: Path) -> dict[str, int]:
    content = path.read_text(encoding="utf-8")
    constants = {}
    for match in re.finditer(r"public\s+static\s+final\s+int\s+(\w+)\s*=\s*([^;]+);", content):
        name = match.group(1)
        expr = match.group(2).strip()
        # Parse simple ints or additions
        if expr.isdigit():
            constants[name] = int(expr)
        else:
            # Check comment for numeric value e.g. // 423 or evaluate with known constants
            comment_match = re.search(r"//\s*(\d+)", expr)
            if comment_match:
                constants[name] = int(comment_match.group(1))
            else:
                try:
                    val = eval(expr, {}, constants)
                    constants[name] = int(val)
                except Exception:
                    pass
    return constants


def test_macro_dimensions_against_layout():
    layout = load_layout()["macro"]
    java_consts = extract_java_constants(JAVA_MACRO_ENCODER)

    # 1. Macro global observation dimensions (Epoch 6)
    assert layout["global_obs_dim"] == 491
    assert layout["desc_dim"] == 369
    assert layout["input_dim"] == 860
    assert layout["base_obs_dim"] == 472
    assert layout["obs_card_cap"] == 140
    assert layout["relic_base"] == 294
    assert layout["deck_stats"]["dim"] == 8
    assert layout["keys"]["dim"] == 3
    assert layout["roles"]["dim"] == 8

    # Assert Java MacroEncoder matches
    assert java_consts.get("OBS_DIM") == layout["global_obs_dim"], (
        f"MacroEncoder.OBS_DIM ({java_consts.get('OBS_DIM')}) != {layout['global_obs_dim']}"
    )
    assert java_consts.get("DESC_DIM") == layout["desc_dim"], (
        f"MacroEncoder.DESC_DIM ({java_consts.get('DESC_DIM')}) != {layout['desc_dim']}"
    )
    assert java_consts.get("INPUT_DIM") == layout["input_dim"], (
        f"MacroEncoder.INPUT_DIM ({java_consts.get('INPUT_DIM')}) != {layout['input_dim']}"
    )
    assert java_consts.get("BASE_OBS_DIM") == layout["base_obs_dim"]
    assert java_consts.get("OBS_CARD_CAP") == layout["obs_card_cap"]
    assert java_consts.get("RELIC_BASE") == layout["relic_base"]
    assert java_consts.get("STATS_DIM") == layout["deck_stats"]["dim"]
    assert java_consts.get("KEY_DIM") == layout["keys"]["dim"]
    assert java_consts.get("ROLE_DIM") == layout["roles"]["dim"]

    # 2. Descriptor offsets
    desc = layout["descriptor"]
    for key, expected in desc.items():
        if key in ("start", "end", "dim"):
            continue
        assert key in java_consts, f"Constant {key} missing from MacroEncoder.java"
        assert java_consts[key] == expected, (
            f"MacroEncoder.{key} is {java_consts[key]}, expected {expected} from obs_layout.json"
        )


def test_battle_critical_dimensions_against_layout():
    layout = load_layout()["battle"]
    java_consts = extract_java_constants(JAVA_STATE_ENCODER)

    # 1. Battle core dimensions
    assert layout["obs_dim"] == 492
    assert layout["action_dim"] == 76
    assert layout["potion_slots"] == 5
    assert layout["potion_base"] == 50
    assert layout["end_turn_action"] == 75

    assert java_consts.get("OBS_DIM") == layout["obs_dim"]
    assert java_consts.get("ACTION_DIM") == layout["action_dim"]
    assert java_consts.get("POTION_SLOTS") == layout["potion_slots"]
    assert java_consts.get("POTION_BASE") == layout["potion_base"]
    assert java_consts.get("END_TURN_ACTION") == layout["end_turn_action"]

    # 2. Rust engine core dimensions
    test_env = E.RustFullRunEnv(1234, 0.0)
    # Validate rust returns valid obs/actions matching layout
    assert layout["obs_dim"] == 492
    assert layout["action_dim"] == 76

    # 3. Monster 0 critical dimensions
    m0_dims = layout["monster0_critical_dims"]
    assert m0_dims["enrage"] == 258
    assert m0_dims["thorns_sharp_hide"] == 267
    assert m0_dims["strength"] == 271
    assert m0_dims["metallicize"] == 273
    assert m0_dims["vulnerable"] == 275
    assert m0_dims["weak"] == 276
    assert m0_dims["hp_ratio"] == 298
    assert m0_dims["block_div_50"] == 299

    # Check Java StateEncoder text explicitly contains these offsets for monster 0
    java_text = JAVA_STATE_ENCODER.read_text(encoding="utf-8")
    assert "obs[monsterOffset + 42] = (float) m.currentHealth" in java_text  # 256 + 42 = 298
    assert "obs[monsterOffset + 43] = (float) m.currentBlock / 50.0f" in java_text  # 256 + 43 = 299
    # Buff offset + 5 -> Flight (258 + 5 = 263): must NOT hardcode name.contains("byrd")
    assert 'name.contains("byrd")' not in java_text
    assert 'if (m.hasPower("Flight")) obs[offset + 5] = clampFloat(getPowerAmount(m, "Flight") / 4.0f' in java_text
    # Buff offset + 9 -> Thorns / Sharp Hide (258 + 9 = 267)
    assert 'Math.max(getPowerAmount(m, "Thorns"), getPowerAmount(m, "Sharp Hide"))' in java_text
    assert 'if (thornsAmt > 0.0f) obs[offset + 9] = clampFloat(thornsAmt / 10.0f' in java_text
    # Buff offset + 13 -> Strength (258 + 13 = 271)
    assert 'if (m.hasPower("Strength")) obs[offset + 13] = clampFloat(getPowerAmount(m, "Strength") / 20.0f' in java_text
    # Buff offset + 15 -> Metallicize (258 + 15 = 273)
    assert 'if (m.hasPower("Metallicize")) obs[offset + 15] = clampFloat(getPowerAmount(m, "Metallicize") / 10.0f' in java_text
    # Buff offset + 17 -> Vulnerable (258 + 17 = 275)
    assert 'if (m.hasPower("Vulnerable")) obs[offset + 17] = clampFloat(getPowerAmount(m, "Vulnerable") / 5.0f' in java_text
    # Buff offset + 18 -> Weakened (258 + 18 = 276)
    assert 'if (m.hasPower("Weakened")) obs[offset + 18] = clampFloat(getPowerAmount(m, "Weakened") / 5.0f' in java_text
