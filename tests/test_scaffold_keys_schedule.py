"""Key-scaffolding stage schedule (including the 3-key deck-building stage).

`--scaffold-keys 3` grants all three keys, so every Act-3 clear transitions into
Act 4 with the run's OWN deck. That is the deck-building curriculum: the +3.0
heart bounty is only reachable when the run's real deck can kill the heart, so
the gradient flows back through the card rewards that built it. Measured
2026-10-18: P(heart|Act4) is deck-dominated (~50% with a draw engine +
DemonForm+, 0% with the median Act-3 deck), and the jump_to_act4 branch cannot
train card rewards because it starts in Act 4 with a fixed deck.

These tests pin both the 3-key stage and the generalized multi-milestone anneal
(3 -> 2 -> 1 -> 0) while keeping the legacy 2-key schedule byte-identical.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

from slay_next.training.train_coevolution import (  # noqa: E402
    compute_scaffold_keys_target,
    get_scaffold_keys_tuple,
)


def test_three_keys_grants_all():
    assert get_scaffold_keys_tuple(3, seed=123) == (True, True, True)
    assert get_scaffold_keys_tuple(3) == (True, True, True)


def test_legacy_stages_unchanged():
    assert get_scaffold_keys_tuple(0) is None
    # 1 key: exactly one True, rotated by seed.
    for seed in range(20):
        assert sum(get_scaffold_keys_tuple(1, seed=seed)) == 1
    # 2 keys: exactly one missing.
    for seed in range(20):
        assert sum(get_scaffold_keys_tuple(2, seed=seed)) == 2
    # Canonical defaults without a seed: 1 key = Ruby; 2 keys = Ruby+Sapphire
    # granted, i.e. emerald missing (tuple order is (ruby, emerald, sapphire)).
    assert get_scaffold_keys_tuple(1) == (True, False, False)
    assert get_scaffold_keys_tuple(2) == (True, False, True)


def test_three_key_schedule_anneals_3_2_1_0():
    steps = [1000, 2000, 3000]
    assert compute_scaffold_keys_target(done=500, start_done=0, initial_keys=3, decay_steps=steps) == 3
    assert compute_scaffold_keys_target(done=1000, start_done=0, initial_keys=3, decay_steps=steps) == 2
    assert compute_scaffold_keys_target(done=2500, start_done=0, initial_keys=3, decay_steps=steps) == 1
    assert compute_scaffold_keys_target(done=3000, start_done=0, initial_keys=3, decay_steps=steps) == 0
    assert compute_scaffold_keys_target(done=9999, start_done=0, initial_keys=3, decay_steps=steps) == 0


def test_legacy_two_key_schedule_is_identical():
    """The pre-2026-10-18 behaviour: 2 keys until m1, 1 until m2, 0 after."""
    steps = [6000, 13000]
    assert compute_scaffold_keys_target(done=5999, start_done=0, initial_keys=2, decay_steps=steps) == 2
    assert compute_scaffold_keys_target(done=6000, start_done=0, initial_keys=2, decay_steps=steps) == 1
    assert compute_scaffold_keys_target(done=13000, start_done=0, initial_keys=2, decay_steps=steps) == 0


def test_resume_relative_milestones():
    """Milestones smaller than start_done are interpreted as session-relative."""
    steps = [6000, 13000]
    assert compute_scaffold_keys_target(done=20000, start_done=20000, initial_keys=2,
                                        decay_steps=steps) == 2
    assert compute_scaffold_keys_target(done=26000, start_done=20000, initial_keys=2,
                                        decay_steps=steps) == 1
    assert compute_scaffold_keys_target(done=33000, start_done=20000, initial_keys=2,
                                        decay_steps=steps) == 0


def test_no_schedule_keeps_initial_keys():
    assert compute_scaffold_keys_target(done=99999, start_done=0, initial_keys=3,
                                        decay_steps=None) == 3
    assert compute_scaffold_keys_target(done=99999, start_done=0, initial_keys=3,
                                        decay_steps=[]) == 3

def test_pinned_missing_key():
    """`--scaffold-key-mode no-X` must pin exactly one mechanism's learning.

    Ordering is (ruby, emerald, sapphire); ruby = campfire Recall, emerald =
    burning elite, sapphire = chest. The rotating default gives each mechanism a
    third of the stage, which is right for a general curriculum but dilutes a
    single-mechanism fine-tune 3x. The three mechanisms are not comparable
    problems: measured real-game collection rates are emerald 82%, sapphire 27%,
    ruby 2%.
    """
    # Two keys pre-granted -> the pinned key is the only one missing.
    assert get_scaffold_keys_tuple(2, seed=7, missing="ruby") == (False, True, True)
    assert get_scaffold_keys_tuple(2, seed=7, missing="emerald") == (True, False, True)
    assert get_scaffold_keys_tuple(2, seed=7, missing="sapphire") == (True, True, False)
    # One key pre-granted -> the pinned key is never granted, and the granted key
    # is the first non-pinned one in (ruby, emerald, sapphire) order.
    assert get_scaffold_keys_tuple(1, seed=7, missing="ruby") == (False, True, False)
    assert get_scaffold_keys_tuple(1, seed=7, missing="emerald") == (True, False, False)
    assert get_scaffold_keys_tuple(1, seed=7, missing="sapphire") == (True, False, False)
    # Pinning must be seed-independent (a fine-tune cannot rotate its target).
    for seed in range(10):
        assert get_scaffold_keys_tuple(2, seed=seed, missing="ruby") == (False, True, True)
    # Three keys pre-granted stays all-granted, pinned or not.
    assert get_scaffold_keys_tuple(3, seed=7, missing="ruby") == (True, True, True)
    assert get_scaffold_keys_tuple(0, seed=7, missing="ruby") is None
    # Unknown mechanism names must fail loudly, not silently rotate.
    try:
        get_scaffold_keys_tuple(2, seed=7, missing="rubby")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown missing-key name must raise ValueError")
