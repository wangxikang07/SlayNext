"""Source-level invariants for the pure-caliber checkpoint track (2026-11-01).

Why a source test: the trainer is an 8,600-line script that only runs with a live
simulator, but the property that matters here is structural and easy to break by
copy-paste: PROGRESS THE SEALED GATE CANNOT SEE MUST NOT CHANGE PROMOTION.

Background: 7,264 extra games of training bought +1.75 floors of pure-caliber policy
(600 paired seeds, CI [0.82, 2.67]) while the sealed search caliber moved -0.12.
The trainer now keeps that progress in its own artifact, and promotion must stay
exactly where it was.  The artifact is written from run_eval (after track 1), not from
the Gate 2 branch: Gate 2 is skipped whenever Gate 1 screens a candidate out, which is
the common case, and a progress recorder that only runs on promotion is useless.
"""
from pathlib import Path

SRC = (Path(__file__).resolve().parents[1] / "slay_next" / "training" / "train_coevolution.py").read_text(encoding="utf-8")
MARK = "# Pure-caliber progress the sealed gate cannot see"


def _block() -> str:
    start = SRC.index(MARK)
    end = SRC.index("def drain_eval_results", start) if "def drain_eval_results" in SRC[start:] else start + 3000
    return SRC[start: min(end, start + 3000)]


def test_pure_track_is_initialised_outside_the_promotion_state():
    assert 'pure_track = {"fixed": 0.0, "done": -1}' in SRC
    init = SRC.index('pure_track = {"fixed": 0.0, "done": -1}')
    assert init < SRC.index(MARK)


def test_pure_track_runs_off_track1_not_off_the_gate():
    block = _block()
    assert "pure_best_macro.pt" in block
    assert "torch.save" in block
    assert '"eval_caliber_mode": "pure"' in block
    # it must sit after the track-1 measurement it reports on
    assert SRC.index('avg_fixed = stat_fixed["avg_floor"]') < SRC.index(MARK)


def test_pure_track_never_promotes():
    block = _block()
    for forbidden in ("is_new_champ = True", "gate2_passed = True", "best_sealed_floor = float"):
        assert forbidden not in block, forbidden


def test_the_promotion_path_is_still_guarded_by_gate2():
    idx = SRC.index("if gate2_passed:")
    assert "is_new_champ = True" in SRC[idx: idx + 200]
    # and the gate-2 branch must not mention the pure track at all
    assert "pure_best_macro.pt" not in SRC[idx: idx + 2000]


def test_pure_track_only_fires_on_a_real_improvement():
    assert 'if avg_fixed > pure_track["fixed"] + 0.05:' in _block()


def test_pure_track_records_provenance_and_its_seed_set():
    block = _block()
    assert "training_provenance(args, current_done)" in block
    assert '"eval_caliber_seeds": list(track1_seeds)' in block