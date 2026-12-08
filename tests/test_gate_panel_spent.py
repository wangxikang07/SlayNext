"""The gate remembers which seed panel it spent (docs/gate-panel.md, mechanical).

The registry in docs/gate-panel.md is prose, and the failure it cannot prevent is a
panel spent twice: the second batch looks exactly like the first, so a winner picked
on a reused panel is indistinguishable from a real improvement. These tests pin the
mechanical half: every entry carries the panel, and a second batch on the same file
says so out loud before it plays a run.
"""

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture()
def gate(tmp_path, monkeypatch):
    """Import real_gate with HISTORY redirected into a temp file."""
    import real_gate

    hist = tmp_path / "history.json"
    monkeypatch.setattr(real_gate, "HISTORY", str(hist))
    return real_gate, hist, tmp_path


def _panel_file(tmp_path, name="panel.json", master=20261030, n=50):
    p = tmp_path / name
    p.write_text(json.dumps({"master": master, "n": n,
                             "seeds": list(range(1000, 1000 + n))}), encoding="utf-8")
    return str(p)


def test_panel_identity_reads_master_and_count(gate):
    rg, _hist, tmp_path = gate
    ident = rg.panel_identity(_panel_file(tmp_path))
    assert ident["file"] == "panel.json"
    assert ident["master"] == 20261030
    assert ident["n"] == 50


def test_panel_identity_is_none_without_a_file(gate):
    rg, _hist, _tmp = gate
    assert rg.panel_identity(None) is None


def test_panel_identity_survives_an_unreadable_file(gate):
    rg, _hist, tmp_path = gate
    bad = tmp_path / "broken.json"
    bad.write_text("{not json", encoding="utf-8")
    ident = rg.panel_identity(str(bad))
    assert ident["file"] == "broken.json"
    assert ident["master"] is None, "a broken file must not crash the gate"


def test_a_fresh_panel_is_not_reported_as_spent(gate, capsys):
    rg, _hist, tmp_path = gate
    n = rg.warn_spent_panel(rg.panel_identity(_panel_file(tmp_path)))
    assert n == 0
    assert "already spent" not in capsys.readouterr().out


def test_a_second_batch_on_the_same_panel_warns_with_who_spent_it(gate, capsys):
    rg, hist, tmp_path = gate
    path = _panel_file(tmp_path)
    ident = rg.panel_identity(path)
    hist.write_text(json.dumps([{"tag": "ep12-is4", "date": "2026-10-30 12:00",
                                 "panel": ident}]), encoding="utf-8")
    n = rg.warn_spent_panel(ident)
    out = capsys.readouterr().out
    assert n == 1
    assert "already spent" in out
    assert "panel.json" in out and "20261030" in out
    assert "ep12-is4" in out, "the warning must name the batch that spent it"


def test_entries_without_a_panel_field_are_recognised_by_seed_overlap(gate, capsys):
    """Older entries carry the seed list itself, so the spent panel is recoverable.

    Those are exactly the batches that spent the panel in play (ep9-43-noprior,
    ep11-rung1, ep12-is4), and a check that only understood the new field would
    have reported a used panel as fresh."""
    rg, hist, tmp_path = gate
    path = _panel_file(tmp_path)
    hist.write_text(json.dumps([{"tag": "ep9-43-noprior", "date": "2026-10-29 19:11",
                                 "seeds": [1003, 1011, 1042]}]), encoding="utf-8")
    n = rg.warn_spent_panel(rg.panel_identity(path), path)
    out = capsys.readouterr().out
    assert n == 1
    assert "seeds overlap" in out and "ep9-43-noprior" in out


def test_a_disjoint_seed_list_is_not_a_spent_panel(gate, capsys):
    rg, hist, tmp_path = gate
    path = _panel_file(tmp_path)
    hist.write_text(json.dumps([{"tag": "other-panel", "date": "2026-10-29 19:11",
                                 "seeds": [7, 8, 9]}]), encoding="utf-8")
    assert rg.warn_spent_panel(rg.panel_identity(path), path) == 0
    assert "already spent" not in capsys.readouterr().out