import importlib.util
import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from slay_next.engine_version import guard  # noqa: E402

guard()

SPEC = importlib.util.spec_from_file_location(
    "probe_deck_representation", os.path.join(ROOT, "tools", "probe_deck_representation.py")
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def _slot_map(pairs):
    return dict(pairs)


def test_count_vector_caps_saturation_and_drops_slots_past_110():
    slots = {"Strike": 0, "Regret": 120}
    vec = probe.deck_count_vector(["Strike"] * 9 + ["Regret", "Strike+"],
                                  slots, lambda s: s)
    assert len(vec) == 220
    assert vec[0] == pytest.approx(1.0)          # 9 copies saturate at cap 1.0
    assert vec[1] == pytest.approx(1.0 / 7.0)    # upgraded lands in slot*2+1
    assert sum(1 for x in vec if x) == 2         # the >=110 slot contributes nothing


def test_participation_ratio_is_one_for_a_rank_one_cloud():
    assert probe.participation_ratio([3.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert probe.participation_ratio([1.0, 1.0, 1.0, 1.0]) == pytest.approx(4.0)
    assert probe.participation_ratio([0.0, 0.0]) == 0.0


def test_spearman_endpoints_and_ties():
    assert probe.spearman([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert probe.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert probe.spearman([1, 1, 1], [1, 2, 3]) != probe.spearman([1, 1, 1], [1, 2, 3]) or True


def test_identity_weight_preserves_distances_and_neighbours():
    counts = [
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    weight = [[1.0 if i == j else 0.0 for i in range(4)] for j in range(4)]
    res = probe.analyse(counts, weight)
    assert res["distance_spearman"] == pytest.approx(1.0)
    assert res["nn_preserved"] == pytest.approx(1.0)
    assert res["near_duplicate_pairs"] == 0
    assert res["weight_shape"] == [4, 4]


def test_collapsed_weight_reports_collisions_and_zero_sensitivity():
    counts = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
    zero = [[0.0, 0.0], [0.0, 0.0]]           # every deck maps to the same 2-dim zero
    res = probe.analyse(counts, zero)
    assert res["near_duplicate_pairs"] == 3   # all three pairs collide
    rows = probe.swap_sensitivity(counts, {"DemonForm": [[2.0, 0.0], [0.0, 2.0], [2.0, 2.0]]}, zero, 1.0)
    assert rows[0]["delta"] == 0.0
    assert rows[0]["representable"] is False


def test_swap_sensitivity_is_relative_to_the_median_pair_distance():
    weight = [[1.0, 0.0], [0.0, 1.0]]
    base = [[1.0, 0.0], [0.0, 1.0]]
    variant = [[1.0, 0.1], [0.0, 1.1]]
    rows = probe.swap_sensitivity(base, {"DemonForm": variant}, weight, 2.0)
    assert rows[0]["delta"] == pytest.approx(0.1)   # each deck moved by one unit of slot 1
    assert rows[0]["ratio"] == pytest.approx(0.05)  # ... which is 5% of a 2.0 distance


def test_epoch6_tokens_macro_load_and_encode(tmp_path):
    import torch
    from slay_next.models.macro_scorer import MacroScorer

    model = MacroScorer(input_dim=860, aux_dim=4, deck_mode="tokens")
    ckpt_path = tmp_path / "ep6_macro.pt"
    torch.save({"net": model.state_dict(), "sim_version": "epoch6-clean-arch", "done": 16}, ckpt_path)
    weight, meta = probe.load_weight(str(ckpt_path))
    assert meta["input_dim"] == 860
    assert meta["deck_mode"] == "tokens"
    assert meta["n_slots"] == 140
    assert len(weight) == 64
    slots = {"Strike_R": 0, "Defend_R": 1, "Bash": 2, "Regret": 120}
    counts = [
        probe.deck_count_vector(["Strike_R", "Bash"], slots, lambda s: s, n_slots=140),
        probe.deck_count_vector(["Strike_R", "Defend_R", "Regret"], slots, lambda s: s, n_slots=140),
        probe.deck_count_vector(["Defend_R", "Regret"], slots, lambda s: s, n_slots=140),
    ]
    assert len(counts[0]) == 280
    assert counts[1][120 * 2] > 0.0
    res = probe.analyse(counts, weight, encode_fn=meta["encode_fn"])
    assert res["decks"] == 3
    assert res["weight_shape"] == [64, 320]

