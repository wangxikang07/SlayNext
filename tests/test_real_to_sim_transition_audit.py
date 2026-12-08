"""Tests for tools/real_to_sim_transition_audit.py."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.real_to_sim_transition_audit import audit_records  # noqa: E402


def _make_rec(
    step: int,
    t_ms: int,
    hp: int,
    block: int,
    energy: int,
    hand: list[str],
    hand_costs: list[int],
    discard: list[str],
    monster_hp: int,
    chosen: int,
) -> dict:
    return {
        "step": step,
        "t": t_ms,
        "floor": 4,
        "act": 1,
        "chosen": chosen,
        "energy": energy,
        "energy_max": 3,
        "relics": ["Burning Blood"],
        "snap": {
            "hp": hp,
            "max": 80,
            "block": block,
            "turn": 1,
            "hand": hand,
            "hand_costs": hand_costs,
            "draw": ["Defend_R", "Bash"],
            "draw_costs": [1, 2],
            "discard": discard,
            "discard_costs": [1] * len(discard),
            "exhaust": [],
            "exhaust_costs": [],
            "powers": {},
            "potions": ["slot", "slot", "slot"],
            "monsters": [
                {
                    "name": "Cultist",
                    "hp": monster_hp,
                    "max": 50,
                    "block": 0,
                    "intent": "BUFF",
                    "intent_dmg": 0,
                    "intent_hits": 0,
                    "intent_block": 0,
                    "intent_slimed": 0,
                    "powers": {},
                }
            ],
        },
    }


def test_real_to_sim_audit_matches_and_catches_divergence() -> None:
    # Pair 0->1: exact Strike_R hit (50 -> 44 HP, energy 3 -> 2, discard 0 -> 1)
    r0 = _make_rec(0, 1000, 70, 0, 3, ["Strike_R", "Defend_R"], [1, 1], [], 50, chosen=0)
    r1 = _make_rec(1, 1500, 70, 0, 2, ["Defend_R"], [1], ["Strike_R"], 44, chosen=40)
    # Pair 1->2: Defend_R with synthetic block divergence (expected 5, real reports 7)
    r2 = _make_rec(2, 2000, 70, 7, 1, [], [], ["Strike_R", "Defend_R"], 44, chosen=75)

    res = audit_records([r0, r1, r2])
    assert res["pairs_same_turn"] == 2
    assert res["deterministic_checked"] == 2
    assert res["deterministic_exact_matches"] == 1
    assert res["errors"] == 0
    assert res["top_divergences"][0]["key"] == "card:Defend_R::player_block"
    assert res["top_divergences"][0]["count"] == 1
    assert res["top_divergences"][0]["sample"]["real"] == 7
    assert res["top_divergences"][0]["sample"]["sim"] == 5
