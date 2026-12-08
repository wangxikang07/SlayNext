"""Helper to apply powers to creatures (used by powers that grant other powers)."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .creature import Creature
    from .power import Power


def apply_power(target: "Creature", source: "Creature | None", power: "Power") -> "Power":
    """Add a power to target; returns the (possibly stacked) power instance."""
    existing = target.get_power(power.ID)
    if existing is not None:
        existing.stack(power.amount)
        return existing
    target.powers.append(power)
    return power
