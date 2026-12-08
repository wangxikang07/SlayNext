"""Act-4 reverse-curriculum entry state.

The loadouts harvested by `tools/harvest_act3_loadouts.py` store the HP the run
had in the Act-3 boss room. The real game heals to FULL HP on every act
transition at ascension < 5 (`AbstractDungeon.dungeonTransitionSetup()` ->
`player.heal(player.maxHealth)`, called from the dungeon constructor; the
Act-3 -> Act-4 door builds `TheEnding` through that path). Injecting the
harvested HP therefore trained and evaluated the Act-4 branch on a strictly
harder game than the one that ships: 3.3% vs 6.7% heart wins on the same 90
paired games/loadouts.

These tests pin the two modes so `harvested` keeps old experiments
reproducible while `full` stays the default.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

from slay_next.training.train_coevolution import resolve_act4_entry_loadout  # noqa: E402


POOL_ENTRY = {
    "seed": 20264004,
    "floor": 50,
    "relics": ["BurningBlood", "CoffeeDripper"],
    "max_hp": 88,
    "hp": 56,
    "gold": 190,
    "deck": ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"],
}


def test_full_mode_heals_to_max_hp():
    out = resolve_act4_entry_loadout(POOL_ENTRY, "full")
    assert out["hp"] == 88
    assert out["max_hp"] == 88


def test_harvested_mode_keeps_pre_transition_hp():
    out = resolve_act4_entry_loadout(POOL_ENTRY, "harvested")
    assert out["hp"] == 56


def test_full_mode_preserves_everything_else():
    out = resolve_act4_entry_loadout(POOL_ENTRY, "full")
    assert out["relics"] == POOL_ENTRY["relics"]
    assert out["deck"] == POOL_ENTRY["deck"]
    assert out["gold"] == POOL_ENTRY["gold"]
    assert out["floor"] == POOL_ENTRY["floor"]


def test_source_entry_is_not_mutated():
    """The pool is reused for every later rollout: healing in place would make
    the very first rollout permanently change the sampled distribution."""
    resolve_act4_entry_loadout(POOL_ENTRY, "full")
    assert POOL_ENTRY["hp"] == 56


def test_missing_max_hp_leaves_hp_alone():
    entry = dict(POOL_ENTRY)
    entry["max_hp"] = None
    assert resolve_act4_entry_loadout(entry, "full")["hp"] == 56


def test_none_and_empty_pass_through():
    assert resolve_act4_entry_loadout(None, "full") is None
    assert resolve_act4_entry_loadout({}, "full") == {}
