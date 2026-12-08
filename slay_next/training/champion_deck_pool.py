"""Champion Annealing Deck Pool for SlayNext Coevolution (Idea 2).

Protects against co-evolution policy drift and catastrophic forgetting by maintaining
a historical buffer of high-performing champion decks (floors >= 35 or victories),
seeded with classic Ironclad archetypes (Strength, Corruption/Exhaust, Barricade/Body Slam,
Whirlwind/Energy, Perfected Strike).

During training, 80% of runs explore standard starting decks, and 20% anneal against
historical champion decks.

Loadout (format 2)
------------------
Each champion entry stores the deck AND the loadout the deck was earned with::

    {"deck": [...], "relics": [...], "max_hp": int|None, "hp": int|None, "gold": int|None}

Format 1 stored the deck only, so every champion-annealing rollout fought the whole
run with no relics at all -- a state no real run can reach, and ~20% of every
training batch.  Legacy list entries are still accepted on load (with no relics
recorded, which is exactly the defect this format fixes).
"""
from __future__ import annotations

import json
from pathlib import Path
import random


# Resolution 4: Strictly eliminate artificial pre-baked decks.
# Only native self-play victory/cleared runs are allowed in the champion pool.
ARCHETYPE_DECKS: list[list[str]] = []


class ChampionDeckPool:
    def __init__(
        self,
        save_path: str | Path | None = None,
        max_size: int = 150,
        champion_prob: float = 0.20,
    ):
        self.save_path = Path(save_path) if save_path else None
        self.max_size = max_size
        self.champion_prob = champion_prob
        self.archetypes: list[list[str]] = []
        self.champions: list[dict] = []

        if self.save_path and self.save_path.exists():
            self.load(self.save_path)

    def size(self) -> int:
        return len(self.champions)

    def sample_entry(self, rng=None) -> dict | None:
        """Sample a full champion entry (``deck`` + the loadout it was earned with)."""
        if not self.champions:
            return None
        r = rng if rng is not None else random
        return dict(r.choice(self.champions))

    def sample_deck(self, rng=None) -> list[str] | None:
        """Sample a champion deck uniformly from the pool of native self-play champions."""
        entry = self.sample_entry(rng=rng)
        return list(entry["deck"]) if entry else None

    def should_use_champion(self, train: bool = True, rng=None) -> bool:
        """Determines if upcoming training episode should use a champion deck.
        Requires genuine self-play champions in the pool."""
        r = rng if rng is not None else random
        return train and bool(self.champions) and (r.random() < self.champion_prob)

    def register_deck(
        self,
        deck: list[str],
        floor: int,
        is_win: bool,
        loadout: dict | None = None,
    ) -> bool:
        """Registers a deck if it meets champion qualification criteria (floor >= 35 or win).

        `loadout` is the final ``{"relics", "max_hp", "hp", "gold"}`` of the run that
        earned the deck, replayed on champion-annealing rollouts so the combat net
        sees the relic states those decks actually reach Act 3 with.
        """
        if not deck or len(deck) < 8:
            return False

        if not (is_win or floor >= 35):
            return False

        # Sort for canonical comparison to prevent duplicate entries
        deck_sorted = sorted(deck)
        for existing in self.archetypes + [c["deck"] for c in self.champions]:
            if sorted(existing) == deck_sorted:
                return False

        # `floor` / `is_win` are stored so tooling can ask "what do the decks that
        # ACTUALLY cleared Act 3 look like?" (a champion entry is any run with
        # floor >= 35, which is most Act-2 deaths). Load ignores unknown keys, so
        # older format-2 files keep working.
        entry: dict = {"deck": list(deck), "floor": int(floor), "is_win": bool(is_win)}
        if loadout:
            entry["relics"] = list(loadout.get("relics", []) or [])
            entry["max_hp"] = loadout.get("max_hp")
            entry["hp"] = loadout.get("hp")
            entry["gold"] = loadout.get("gold")
        self.champions.append(entry)
        if len(self.champions) > self.max_size:
            self.champions.pop(0)

        if self.save_path:
            self.save(self.save_path)
        return True

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "champions": self.champions,
            "count": len(self.champions),
            "format": 2,
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            return
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
                loaded = data.get("champions", [])
                if isinstance(loaded, list):
                    entries: list[dict] = []
                    for item in loaded:
                        if isinstance(item, dict) and isinstance(item.get("deck"), list):
                            if len(item["deck"]) >= 5:
                                entries.append(item)
                        elif isinstance(item, list) and len(item) >= 5:
                            # Legacy (format 1): deck only, no relics recorded.
                            entries.append({"deck": item})
                    self.champions = entries
        except Exception as e:
            print(f"[CHAMPION POOL][WARN] Failed to load {path}: {e}")
