"""Monster implementations + unified creator across all pools."""
from __future__ import annotations


def create_any_monster(monster_id: str, ascension: int = 0):
    """Create a monster from any pool (base / extended / bosses / act2 / act3)."""
    from .first_act import create_monster as create_first
    from .first_act_extended import MONSTER_REGISTRY_EXT
    from .first_act_missing import FIRST_ACT_MISSING
    from .bosses import BOSS_REGISTRY
    from .act2 import ACT2_REGISTRY
    from .act3 import ACT3_REGISTRY
    if monster_id in BOSS_REGISTRY:
        return BOSS_REGISTRY[monster_id](ascension)
    if monster_id in ACT3_REGISTRY:
        return ACT3_REGISTRY[monster_id](ascension)
    if monster_id in ACT2_REGISTRY:
        return ACT2_REGISTRY[monster_id](ascension)
    if monster_id in FIRST_ACT_MISSING:
        return FIRST_ACT_MISSING[monster_id](ascension)
    if monster_id in MONSTER_REGISTRY_EXT:
        return MONSTER_REGISTRY_EXT[monster_id](ascension)
    return create_first(monster_id, ascension)
