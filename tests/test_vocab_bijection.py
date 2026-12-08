"""Vocab bijection guard: every card-slot mapping must avoid accidental ID collisions."""

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


_CANONICAL_ALIASES = {
    "defend": "defendr",
    "defendred": "defendr",
    "strike": "striker",
    "strikered": "striker",
    "apparatition": "apparition",
    "apparitions": "apparition",
    "bites": "bite",
}


def _norm_key(name: str) -> str:
    base = name.split("+")[0].strip()
    norm = re.sub(r"[\s_'.-]", "", base).lower()
    return _CANONICAL_ALIASES.get(norm, norm)


def test_macro_vocab_files_are_synced_and_bijective():
    model_vocab = json.loads((ROOT / "slay_next" / "models" / "macro_card_vocab.json").read_text(encoding="utf-8"))
    mod_vocab = json.loads((ROOT / "mod" / "src" / "main" / "resources" / "macro_card_vocab.json").read_text(encoding="utf-8"))
    mod_obs = json.loads((ROOT / "mod" / "src" / "main" / "resources" / "macro_obs_cards.json").read_text(encoding="utf-8"))

    assert model_vocab == mod_vocab, "Python and Java macro_card_vocab.json diverged"
    assert model_vocab == mod_obs, "macro_card_vocab.json and macro_obs_cards.json diverged"

    slot_to_norms = defaultdict(set)
    for k, idx in model_vocab.items():
        slot_to_norms[int(idx)].add(_norm_key(k))

    collisions = {slot: sorted(names) for slot, names in slot_to_norms.items() if len(names) > 1}
    assert not collisions, f"Distinct cards collide onto same slot(s): {collisions}"
    assert model_vocab["Brutality"] == 10 and model_vocab["BulletTime"] == 133
    assert model_vocab["Combust"] == 16 and model_vocab["Concentrate"] == 134
