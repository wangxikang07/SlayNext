"""Tests for the champion pool's format-2 (deck + loadout) storage.

Defect being pinned (measured 2026-10-18, tools/measure_champion_loadout.py):
the pool stored ONLY the deck, so champion-annealing rollouts (~20% of every
training batch) started with the starter relic and nothing else. Replaying the
same 150-deck pool on the same seeds with a real Act-3-clear relic set moved the
mean floor from 36.17 to 47.75 (+11.58 paired, SE 2.29) and Act-3 clears from
0/12 to 6/12, i.e. the relic-less rollouts were dying in Act 2-3 and teaching the
combat net from a state distribution no real run can reach.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "slay_next"))

from slay_next.training.champion_deck_pool import ChampionDeckPool

DECK = ["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"]
LOADOUT = {"relics": ["BurningBlood", "Pear", "Orichalcum"], "max_hp": 92, "hp": 71, "gold": 205}


def test_register_with_loadout_roundtrips_through_disk(tmp_path):
    p = tmp_path / "champ.json"
    pool = ChampionDeckPool(save_path=p, champion_prob=1.0)
    assert pool.register_deck(DECK, floor=48, is_win=False, loadout=LOADOUT) is True
    assert p.exists()

    raw = json.loads(p.read_text(encoding="utf-8"))
    assert raw["format"] == 2
    assert raw["champions"][0]["relics"] == LOADOUT["relics"]

    reloaded = ChampionDeckPool(save_path=p)
    entry = reloaded.sample_entry()
    assert entry is not None
    assert entry["deck"] == DECK
    assert entry["relics"] == LOADOUT["relics"]
    assert entry["max_hp"] == 92 and entry["hp"] == 71 and entry["gold"] == 205
    assert reloaded.sample_deck() == DECK


def test_legacy_format_one_file_still_loads(tmp_path):
    """A pre-fix pool (list of decks) must load, with no relics recorded."""
    p = tmp_path / "legacy.json"
    p.write_text(json.dumps({"champions": [DECK, DECK[::-1] + ["Anger"]], "count": 2}), encoding="utf-8")
    pool = ChampionDeckPool(save_path=p)
    assert pool.size() == 2
    e = pool.sample_entry()
    assert e is not None and "deck" in e and "relics" not in e
    assert pool.sample_deck() in (DECK, DECK[::-1] + ["Anger"])


def test_duplicate_deck_is_rejected_regardless_of_loadout(tmp_path):
    pool = ChampionDeckPool(save_path=tmp_path / "c.json", champion_prob=1.0)
    assert pool.register_deck(DECK, 40, False, loadout=LOADOUT) is True
    assert pool.register_deck(DECK, 45, True, loadout=LOADOUT) is False
    assert pool.size() == 1


def test_qualification_and_size_cap(tmp_path):
    pool = ChampionDeckPool(save_path=tmp_path / "c.json", max_size=2, champion_prob=1.0)
    assert pool.register_deck(DECK[:7], 40, False) is False          # too short
    assert pool.register_deck(DECK, 30, False) is False              # floor < 35, no win
    assert pool.register_deck(DECK, 30, True) is True                # win qualifies
    d2 = DECK[:-1] + ["Anger"]
    d3 = DECK[:-1] + ["Cleave"]
    assert pool.register_deck(d2, 36, False) is True
    assert pool.register_deck(d3, 37, False) is True
    assert pool.size() == 2                                          # FIFO cap holds
    assert pool.sample_deck() != DECK                                # oldest evicted


def test_should_use_champion_requires_entries_and_train_mode(tmp_path):
    pool = ChampionDeckPool(save_path=tmp_path / "c.json", champion_prob=1.0)
    assert pool.should_use_champion(train=True) is False
    pool.register_deck(DECK, 40, False)
    assert pool.should_use_champion(train=True) is True
    assert pool.should_use_champion(train=False) is False
    assert pool.sample_entry() is not None
