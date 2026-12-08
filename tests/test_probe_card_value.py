"""The card value probe: the parts that can be wrong without touching the engine."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))

import probe_card_value as P  # noqa: E402


def test_norm_keeps_the_upgrade_and_drops_the_spaces():
    assert P.norm("Ghostly Armor") == "ghostlyarmor"
    assert P.norm("GhostlyArmor") == "ghostlyarmor"
    # Flex+ and Flex are different cards; collapsing them would price the wrong one.
    assert P.norm("Flex+") != P.norm("Flex")


def test_kendall_tau_is_a_ranking_not_a_scale():
    assert P.kendall_tau([1, 2, 3], [10, 20, 30]) == 1.0
    assert P.kendall_tau([1, 2, 3], [30, 20, 10]) == -1.0
    assert P.kendall_tau([1, 2], [5, 5]) is None  # no pairs to compare
    # One inversion out of three pairs.
    assert abs(P.kendall_tau([1, 2, 3], [1, 3, 2]) - 1.0 / 3.0) < 1e-9


def test_pick_decks_scores_the_decisions_it_prices(tmp_path):
    rows = [
        {"deck": ["Strike_R"] * 5, "cands": ["Cleave", "Flex"], "scores": [1.0, 2.0, 3.0], "chosen": 0},
        {"deck": ["Strike_R"] * 5, "cands": ["Cleave", "Flex"], "scores": [1.0, 2.0, 3.0], "chosen": 1},
        {"deck": ["Strike_R"] * 8, "cands": ["Cleave", "Flex"], "scores": [1.0, 2.0, 3.0], "chosen": 2},
    ]
    decks = P.pick_decks(rows, 4)
    # One entry per distinct deck, biggest first, and each keeps the decision it came from.
    assert [len(d["cards"]) for d in decks] == [8, 5]
    assert decks[1]["decision"]["chosen"] == 0
    assert decks[0]["label"] != decks[1]["label"]


def test_build_spec_carries_the_offers_each_deck_was_given():
    decks = [{"label": "d00", "cards": ["Strike_R"],
              "decision": {"cands": ["Cleave", "Flex+"], "scores": [0, 0, 0]}}]
    spec = P.build_spec(decks, [["Cultist"], ["SlaverBlue", "Taskmaster", "SlaverRed"]], 300, 20, 0.5)
    assert spec["games"] == 300 and spec["calib_games"] == 20
    assert spec["fights"][1] == ["SlaverBlue", "Taskmaster", "SlaverRed"]
    assert spec["decks"][0]["candidates"] == ["Cleave", "Flex+"]


def test_load_decisions_skips_torn_lines(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(
        '{"deck": ["Strike_R"], "cands": ["Cleave"], "scores": [1, 2], "chosen": 0}\n'
        '{"deck": ["Strike_R"], "cands": ["Cleave"\n'
        '{"deck": ["Defend_R"], "cands": ["Flex"], "scores": [3, 4], "chosen": 1}\n',
        encoding="utf-8")
    rows = P.load_decisions(str(p))
    assert len(rows) == 2
    assert rows[1]["cands"] == ["Flex"]

def test_teacher_labels_keep_the_engine_ranking_and_the_policy_choice():
    probe = [
        {"deck": "d00", "candidate": "BASE", "delta": 0.0, "se": 0.0},
        {"deck": "d00", "candidate": "Bludgeon", "delta": 12.0, "se": 1.0},
        {"deck": "d00", "candidate": "Body Slam", "delta": -3.0, "se": 1.0},
        {"deck": "d00", "candidate": "Anger", "delta": 5.0, "se": 1.0},
    ]
    decks = [{"label": "d00", "decision": {
        "deck": ["Strike", "Defend"],
        "cands": ["Bludgeon", "Body Slam", "Anger"],
        "scores": [0.4, 0.5, 0.1],
        "chosen": 1,
    }}]
    labels = P.build_labels(probe, decks)
    assert len(labels) == 1
    lab = labels[0]
    assert lab["engine_best"] == "Bludgeon"          # engine prefers +12
    assert lab["policy_choice"] == "Body Slam"       # policy took the middle one
    assert abs(lab["engine_values"]["Anger"] - 5.0) < 1e-9


def test_a_deck_with_fewer_than_two_priced_cards_yields_no_label():
    probe = [{"deck": "d00", "candidate": "Bludgeon", "delta": 12.0, "se": 1.0}]
    decks = [{"label": "d00", "decision": {"deck": [], "cands": ["Bludgeon", "Anger"],
                                           "scores": [0.2, 0.1], "chosen": 0}}]
    assert P.build_labels(probe, decks) == []
