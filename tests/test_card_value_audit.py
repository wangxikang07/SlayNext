import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "card_value_audit.py"
sys.path.insert(0, str(REPO / "tools"))

import card_value_audit as cva  # noqa: E402


def _dump(tmp_path, rows, master="20261102"):
    p = tmp_path / "eval_x.json"
    p.write_text(json.dumps({"panel": {"master": master}, "rows": rows}), encoding="utf-8")
    return p


def _row(seed, floor, cards, act3_clear=False, act4_reach=False, heart_win=False):
    return {
        "seed": seed,
        "floor": floor,
        "deck_cards": cards,
        "deck_len": len(cards),
        "act3_clear": act3_clear,
        "act4_reach": act4_reach,
        "heart_win": heart_win,
    }


def test_normalize_upgrade_suffixes():
    assert cva.normalize("Strike_R+1") == ("Strike_R", True)
    assert cva.normalize("Bash+") == ("Bash", True)
    assert cva.normalize("IronWave") == ("IronWave", False)


def test_deck_set_dedups_duplicates_and_upgrades():
    assert cva.deck_set(["IronWave", "IronWave+1", "Strike_R"]) == {"IronWave", "Strike_R"}


def test_len_buckets():
    assert cva.len_bucket(10) == "<=12"
    assert cva.len_bucket(18) == "17-20"
    assert cva.len_bucket(40) == "25+"


def test_mantel_haenszel_matches_hand_computation():
    # one stratum: with 8/10 clear, without 4/10 clear -> OR = (8*6)/(2*4) = 6.0
    tab = {("17-20",): [8, 2, 4, 6]}
    got = cva.mantel_haenszel(tab)
    assert abs(got["or"] - 6.0) < 1e-12
    assert got["informative"] == 1
    assert got["lo"] < got["or"] < got["hi"]


def test_mantel_haenszel_degenerate_stratum_is_counted_not_crashing():
    # second stratum has no "without" arm: it must be skipped, not divide by zero
    tab = {("<=12",): [5, 0, 0, 0], ("17-20",): [3, 1, 1, 3]}
    got = cva.mantel_haenszel(tab)
    assert got["or"] is not None and got["strata"] == 2 and got["informative"] == 1


def test_empty_signal_returns_none():
    got = cva.mantel_haenszel({("25+",): [0, 4, 0, 3]})
    assert got["or"] is None


def test_presence_counts_runs_not_copies(tmp_path):
    rows = [
        _row(1, 55, ["IronWave", "IronWave", "Strike_R"], act3_clear=True),
        _row(2, 33, ["Strike_R"]),
    ]
    res = cva.analyse(rows, ["act3_clear"])
    by = {c["card"]: c for c in res["cards"]}
    assert by["IronWave"]["runs"] == 1
    assert by["IronWave"]["presence"] == 0.5
    assert abs(by["IronWave"]["mean_copies"] - 2.0) < 1e-9


def test_degnerate_short_decks_are_excluded_from_presence_floor(tmp_path):
    rows = [_row(i, 34, ["Strike_R"]) for i in range(200)]
    rows.append(_row(999, 55, ["RareThing"], act3_clear=True))
    res = cva.analyse(rows, ["act3_clear"], min_presence=0.01)
    assert "RareThing" not in {c["card"] for c in res["cards"]}


def test_cli_panel_filter_and_card_lookup(tmp_path):
    rows = [_row(i, 55 if i % 2 else 33, ["IronWave"] if i % 2 else ["Strike_R"],
                 act3_clear=bool(i % 2)) for i in range(40)]
    d = _dump(tmp_path, rows, master="20261102")
    other = tmp_path / "eval_other.json"
    other.write_text(json.dumps({"panel": {"master": "20261103"},
                                 "rows": [_row(1, 55, ["IronWave"], act3_clear=True)]}),
                     encoding="utf-8")
    out = subprocess.run(
        [sys.executable, str(TOOL), "--sources", str(tmp_path / "*.json"),
         "--panel-master", "20261102", "--card", "IronWave"],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert out.returncode == 0, out.stderr
    assert "IronWave" in out.stdout
    assert "runs=40" in out.stdout
    assert str(d)  # silence unused warning


def test_cli_missing_card_exits_1(tmp_path):
    _dump(tmp_path, [_row(i, 34, ["Strike_R"]) for i in range(50)])
    out = subprocess.run(
        [sys.executable, str(TOOL), "--sources", str(tmp_path / "*.json"),
         "--panel-master", "20261102", "--card", "NotARealCard"],
        capture_output=True, text=True, encoding="utf-8",
    )
    assert out.returncode == 1
