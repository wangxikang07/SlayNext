"""The card channel measurement: the parsing and the rank arithmetic."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import card_channel_rank as C  # noqa: E402


def test_offered_cards_survives_a_torn_line(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(chr(10).join([
        json.dumps({"cands": ["Anger", "Cleave"]}),
        json.dumps({"cands": ["Anger"]}),
        "{\"cands\": [\"BodySlam\"",  # a writer that was still running
    ]), encoding="utf-8")
    counts = C.offered_cards(str(p))
    assert counts["Anger"] == 2 and counts["Cleave"] == 1
    assert counts.most_common(1)[0][0] == "Anger"


def test_measure_reports_the_rank_of_a_known_block(tmp_path):
    import torch
    off = C.OFF_CARD
    W = torch.zeros(8, off + C.VOCAB_CAP)
    # only two directions of variation across card rows
    for i in range(C.VOCAB_CAP):
        W[0, off + i] = 1.0 if i % 2 == 0 else 0.0
        W[1, off + i] = 0.0 if i % 2 == 0 else 1.0
    ck = tmp_path / "m.pt"
    torch.save({"net": {"net.0.weight": W}}, ck)
    res = C.measure(str(ck))
    assert res["block_shape"] == [8, C.VOCAB_CAP]
    # Two orthogonal directions of equal size: stable rank is exactly 2, not a
    # fraction of the eight rows the block could have spanned.
    assert abs(res["weight_stable_rank"] - 2.0) < 1e-6