"""The two spectral helpers behind tools/deck_repr_rank.py.

They are the entire basis of the deck-representation claim, so they get pinned:
stable rank and participation ratio on matrices whose answer is known by
construction.
"""
import importlib.util
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _mod():
    path = os.path.join(ROOT, "tools", "deck_repr_rank.py")
    spec = importlib.util.spec_from_file_location("deck_repr_rank", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_rank_helpers_on_a_rank_one_matrix():
    m = _mod()
    # every row is a multiple of the same vector -> exactly one nonzero singular value
    w = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [-1.0, -2.0, -3.0]])
    assert abs(m.stable_rank(w) - 1.0) < 1e-9
    assert abs(m.participation_ratio(w) - 1.0) < 1e-9


def test_rank_helpers_on_a_full_rank_orthonormal_matrix():
    m = _mod()
    w = np.eye(5)
    assert abs(m.stable_rank(w) - 5.0) < 1e-9
    assert abs(m.participation_ratio(w) - 5.0) < 1e-9


def test_rank_helpers_are_scale_invariant():
    m = _mod()
    rng = np.random.default_rng(0)
    w = rng.normal(size=(8, 20))
    for scale in (1e-3, 1.0, 1e3):
        assert abs(m.stable_rank(w * scale) - m.stable_rank(w)) < 1e-6
        assert abs(m.participation_ratio(w * scale) - m.participation_ratio(w)) < 1e-6


def test_rank_helpers_handle_a_zero_matrix():
    m = _mod()
    z = np.zeros((3, 4))
    assert m.stable_rank(z) == 0.0
    assert m.participation_ratio(z) == 0.0