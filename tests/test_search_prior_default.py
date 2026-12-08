"""Pin the MCTS prior default, and keep the two measurements that moved it honest.

The default has been flipped twice:
  2026-10-29 OFF -- "18.67 floors with the prior vs 34.08 without". The prior-on arm was
    an interrupted 3-run batch (logs/real_gate_history.json[94], tag ep9-41dbg, n=3,
    floors 16/24/16), which the write-up then cited as 25 seeds.
  2026-10-30 ON  -- on the jar the 34.68 baseline was measured with, the two ep5b halves
    re-run with only the switch changed: prior off 35.12/34.24 (34.68), prior on
    37.16/36.08 (36.62), paired +1.53 +- 1.72 over 47 common seeds, boss reach 100% vs 94%.
This test exists because the flip is a one-character change that silently costs ~2 floors
and nothing else in the suite would notice.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CTRL = ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai" / "AIBattleController.java"
RUNNER = ROOT / "scripts" / "parallel_real_run.py"
DOC = ROOT / "docs" / "plans" / "2026-10-29-search-prior-is-poison.md"


def _read(p):
    return p.read_text(encoding="utf-8", errors="replace")


def _forward_prior_line():
    src = _read(CTRL)
    hits = [ln for ln in src.splitlines() if "boolean forwardPrior" in ln]
    assert len(hits) == 1, "expected exactly one forwardPrior assignment, got %d" % len(hits)
    return hits[0].strip()


def test_prior_is_on_by_default():
    line = _forward_prior_line()
    m = re.search(r'getProperty\("stsai\.search\.prior",\s*"([^"]*)"\)', line)
    assert m, "the property default is no longer a string literal: " + line
    assert m.group(1) == "1", (
        "the MCTS prior default is back to " + repr(m.group(1))
        + ": 34.68 floors were measured with it on 2026-10-30 and 36.62 with it on"
        + " (paired +1.53 +- 1.72). Re-measure both arms on the same fixed seeds"
        + " before shipping this."
    )
    assert '"1".equals(' in line, "the switch must stay an explicit opt-in/out: " + line


def test_the_switch_carries_both_measurements():
    src = _read(CTRL)
    idx = src.index("boolean forwardPrior")
    head = src[max(0, idx - 5000):idx]
    for token in ("34.68", "36.62", "18.67", "0.452"):
        assert token in head, "the comment above the switch lost the measurement " + token
    assert "n=3" in head, "the comment must record that the 18.67 arm was three runs"


def test_the_runner_documents_how_to_suppress_it():
    src = _read(RUNNER)
    assert "-Dstsai.search.prior=0" in src, (
        "parallel_real_run.py should document how to suppress the prior now that it is on"
    )
    assert "STSAI_JVM_ARGS" in src


def test_the_evidence_doc_exists_and_keeps_both_arms():
    assert DOC.exists(), "the write-up of the two-arm measurement is missing"
    text = _read(DOC)
    assert "34.08" in text and "18.67" in text
    assert "cosine" in text.lower() or "1.0000" in text, "the prior-exactness check must stay cited"
