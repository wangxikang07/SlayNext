"""Generate golden traces for Java, Rust, and Python offline parity verification (T5).

Generates:
  - mod/src/test/resources/golden/combat_step.json
  - mod/src/test/resources/golden/card_reward_step.json
  - mod/src/test/resources/golden/boss_relic_step.json
  - mod/src/test/resources/golden/golden_traces.jsonl
"""
import json
import os
import sys
import subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

OUT_DIR = os.path.join(ROOT, "mod", "src", "test", "resources", "golden")
os.makedirs(OUT_DIR, exist_ok=True)

from slay_next.engine_version import guard
from slay_next.training.train_coevolution import (
    compute_deck_macro_stats,
    compute_deck_role_saturation,
    _obs_cards,
    _obs_relics,
    card_idx,
    _relic_slot,
    OBS_CARD_CAP,
    RELIC_BASE,
    OBS_DIM,
    BASE_OBS_DIM,
    STATS_DIM,
    KEY_DIM,
    ROLE_DIM,
    OFF_DTYPE,
    OFF_CARD,
    OFF_SITEM,
    OFF_SPRICE,
    OFF_PASS,
    OFF_CARD_UPG,
    DT_CARD,
    DT_SHOP,
    DESC_DIM,
)
import sts_rust_engine as E
from tools.sync_parity_real import sync_args


def make_global_obs(cur_hp, max_hp, gold, floor, boss_name, deck, relics, keys=(False, False, False)):
    o = [0.0] * OBS_DIM
    o[0] = min(1.0, float(cur_hp) / 200.0)
    o[1] = min(1.0, float(max_hp) / 200.0)
    o[2] = min(1.0, float(gold) / 1800.0)
    o[3] = min(1.0, float(floor) / 60.0)

    boss_map = {
        "slime": 0, "hexaghost": 1, "guardian": 2, "champ": 3, "automaton": 4,
        "collector": 5, "timeeater": 6, "donu": 7, "awakened": 8, "heart": 9
    }
    b_idx = boss_map.get(boss_name.lower())
    if b_idx is not None:
        o[4 + b_idx] = 1.0

    for c_str in deck:
        upgraded = "+" in c_str
        base = c_str.split("+")[0].strip()
        slot = _obs_cards.get(base)
        if slot is not None and 0 <= slot < OBS_CARD_CAP:
            idx = 14 + slot * 2 + (1 if upgraded else 0)
            o[idx] = min(1.0, o[idx] + (1.0 / 7.0))

    for r in relics:
        slot = _obs_relics.get(r)
        if slot is not None and 0 <= slot < 178:
            o[RELIC_BASE + slot] = 1.0

    stats = compute_deck_macro_stats(deck)
    for i in range(min(STATS_DIM, len(stats))):
        o[BASE_OBS_DIM + i] = stats[i]

    key_base = BASE_OBS_DIM + STATS_DIM
    o[key_base] = 1.0 if keys[0] else 0.0
    o[key_base + 1] = 1.0 if keys[1] else 0.0
    o[key_base + 2] = 1.0 if keys[2] else 0.0

    role_base = key_base + KEY_DIM
    roles = compute_deck_role_saturation(deck)
    for i in range(min(ROLE_DIM, len(roles))):
        o[role_base + i] = roles[i]
    return o


def generate():
    guard("scripts/generate_golden_traces.py")
    # 1. Combat step: preserve the canonical action-41 snapshot from golden/combat_step.json
    # when available (or fall back to obsdump), re-encoding obs and next_obs from the current
    # Rust engine so dimension/layout upgrades re-sync deterministically without picking an
    # End-Turn record from stale real-game dumps.
    combat_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "mod", "src", "test", "resources", "golden", "combat_step.json",
    )
    if os.path.exists(combat_path):
        with open(combat_path, "r", encoding="utf-8") as fh:
            real_rec = json.load(fh)
    else:
        out = subprocess.check_output(["powershell", "-Command", "Get-Content _sts_instances/p1/obsdump.jsonl -Tail 1"])
        real_rec = json.loads(out.decode("utf-8", errors="ignore").strip())

    args = sync_args(real_rec)
    rust_obs = np.asarray(E.sync_battle_encode(*args), dtype=np.float32)

    exp_act = int(real_rec.get("expected_action", real_rec.get("chosen", 41)))
    step_res = E.sync_battle_step(*args[:11], exp_act, *args[11:])
    next_obs = [round(float(x), 6) for x in step_res["obs"]]

    combat_record = {
        "step_type": "combat",
        "step": real_rec.get("step", 537),
        "floor": real_rec.get("floor", 42),
        "act": real_rec.get("act", 3),
        "turn": real_rec.get("turn", 1),
        "chosen": real_rec.get("chosen", exp_act),
        "expected_action": exp_act,
        "expected_action_name": real_rec.get("expected_action_name", f"action {exp_act}"),
        "energy": real_rec.get("energy", 3),
        "energy_max": real_rec.get("energy_max", 3),
        "relics": real_rec.get("relics", []),
        "obs": [round(float(x), 6) for x in rust_obs.tolist()],
        "mask": real_rec.get("mask", []),
        "snap": real_rec.get("snap", {}),
        "next_obs": next_obs,
        "next_obs_source": f"Rust sync_battle_step(action={exp_act}) -> encode_state; {len(next_obs)} dims",
    }

    # 2. Card Reward step
    starter_deck = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"]
    card_global_obs = make_global_obs(
        cur_hp=68, max_hp=80, gold=145, floor=12,
        boss_name="hexaghost",
        deck=starter_deck + ["Cleave"],
        relics=["Burning Blood", "Vajra"]
    )
    card_candidates = ["Carnage", "Inflame", "True Grit", "SKIP"]
    card_descriptors = []
    for c in card_candidates:
        d = [0.0] * DESC_DIM
        d[OFF_DTYPE + DT_CARD] = 1.0
        if c == "SKIP":
            d[OFF_PASS] = 1.0
        else:
            idx = card_idx(c)
            d[OFF_CARD + idx] = 1.0
            d[OFF_CARD_UPG] = 1.0 if "+" in c else 0.0
        card_descriptors.append([round(float(x), 4) for x in d])

    card_record = {
        "step_type": "card_reward",
        "floor": 12,
        "act": 1,
        "global_obs": [round(float(x), 6) for x in card_global_obs],
        "candidates": card_candidates,
        "descriptors": card_descriptors,
        "expected_action": 1,
        "expected_action_name": "Inflame"
    }

    # 3. Boss Relic step
    boss_global_obs = make_global_obs(
        cur_hp=75, max_hp=80, gold=230, floor=50,
        boss_name="champ",
        deck=starter_deck + ["Cleave", "Inflame", "True Grit+1"],
        relics=["Burning Blood", "Vajra", "Oddly Smooth Stone"]
    )
    boss_candidates = ["Snecko Eye", "Cursed Key", "Philosopher's Stone"]
    boss_descriptors = []
    for r in boss_candidates:
        d = [0.0] * DESC_DIM
        d[OFF_DTYPE + DT_SHOP] = 1.0
        d[OFF_SITEM + 1] = 1.0
        slot = _relic_slot(r)
        d[OFF_CARD + slot] = 1.0
        d[OFF_SPRICE] = 0.0
        boss_descriptors.append([round(float(x), 4) for x in d])

    boss_record = {
        "step_type": "boss_relic",
        "floor": 50,
        "act": 3,
        "global_obs": [round(float(x), 6) for x in boss_global_obs],
        "candidates": boss_candidates,
        "descriptors": boss_descriptors,
        "expected_action": 0,
        "expected_action_name": "Snecko Eye"
    }

    # Save individual JSON files
    combat_path = os.path.join(OUT_DIR, "combat_step.json")
    card_path = os.path.join(OUT_DIR, "card_reward_step.json")
    boss_path = os.path.join(OUT_DIR, "boss_relic_step.json")
    jsonl_path = os.path.join(OUT_DIR, "golden_traces.jsonl")

    with open(combat_path, "w", encoding="utf-8") as f:
        json.dump(combat_record, f, indent=2)
    with open(card_path, "w", encoding="utf-8") as f:
        json.dump(card_record, f, indent=2)
    with open(boss_path, "w", encoding="utf-8") as f:
        json.dump(boss_record, f, indent=2)

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in [combat_record, card_record, boss_record]:
            f.write(json.dumps(r) + "\n")

    print(f"[OK] Generated {combat_path}")
    print(f"[OK] Generated {card_path}")
    print(f"[OK] Generated {boss_path}")
    print(f"[OK] Generated {jsonl_path}")


if __name__ == "__main__":
    generate()
