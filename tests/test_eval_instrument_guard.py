"""A floor belongs to the instrument that measured it, --mcts-sims included.

Measured 2026-10-31: a run at --mcts-sims 20 loaded best_score=41.37 (recorded at
5 sims) and printed "Caliber reached 40.87 (threshold: best_score=41.37)".
Nothing was crowned, but the diagnostic read as a regression when it may just have
been a different ruler.  These tests pin the guard that makes that impossible.
"""
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from slay_next.training.train_coevolution import caliber_instrument_mismatch  # noqa: E402


def test_same_instrument_is_not_a_mismatch():
    assert caliber_instrument_mismatch(20, 20) == ""


def test_more_sims_than_the_baseline_is_a_mismatch():
    note = caliber_instrument_mismatch(5, 20)
    assert "5 sims" in note
    assert "20 sims" in note


def test_fewer_sims_than_the_baseline_is_a_mismatch_too():
    assert caliber_instrument_mismatch(80, 5) != ""


def test_an_explicit_best_score_re_enables_promotion():
    # The operator typing --best-score is saying "this is the number to beat".
    assert caliber_instrument_mismatch(5, 20, explicit_best_score=True) == ""


def test_a_checkpoint_without_the_field_is_tolerated():
    # Pre-2026-10 checkpoints carry no eval_caliber_sims; unknown != contradictory.
    assert caliber_instrument_mismatch(None, 20) == ""


def test_garbage_values_do_not_crash_the_trainer():
    assert caliber_instrument_mismatch("", 20) == ""
    assert caliber_instrument_mismatch(20, None) == ""


def test_the_trainer_actually_uses_the_guard():
    src = io.open(os.path.join(ROOT, "slay_next", "training", "train_coevolution.py"),
                  encoding="utf-8").read()
    mppo_src = io.open(os.path.join(ROOT, "slay_next", "training", "macro_ppo.py"),
                       encoding="utf-8").read()
    assert "caliber_instrument_note = caliber_instrument_mismatch(" in src
    assert "promotion_disabled_reason = caliber_instrument_note" in src
    # Gate 1 must obey it, otherwise the warning is decoration.
    idx = src.index("improved_g1 = (")
    gate = src[idx:idx + 1400]
    assert "if promotion_disabled_reason:" in gate
    assert "improved_g1 = False" in gate
    # And the centralized macro checkpoint builder must record the ruler's sims.
    assert '"eval_caliber_sims": int(eval_caliber_sims)' in mppo_src
    assert src.count("build_macro_checkpoint_payload(") >= 1
    assert src.count("_save_pair(") >= 3


def test_the_gate_can_be_pinned_to_one_instrument():
    """--eval-caliber-sims makes the recorded numbers independent of the budget."""
    cfg_src = io.open(os.path.join(ROOT, "slay_next", "training", "config.py"),
                      encoding="utf-8").read()
    src = io.open(os.path.join(ROOT, "slay_next", "training", "train_coevolution.py"),
                  encoding="utf-8").read()
    assert 'parser.add_argument("--eval-caliber-sims"' in cfg_src
    # 0 means "follow --mcts-sims": the historical behaviour must survive.
    assert 'eval_caliber_sims = int(getattr(args, "eval_caliber_sims", 0) or 0) or int(args.mcts_sims)' in src
    # Both gates must use the pinned instrument, not the training budget.
    assert 'eval_task_queue.put(("EVAL", s, eval_caliber_sims, 0, "caliber"' in src
    assert "stat_sealed = run_sealed_eval(sealed_eval_seeds, eval_caliber_sims)" in src
    assert "stat_sealed = run_sealed_eval(sealed_eval_seeds, args.mcts_sims)" not in src
    # And the checkpoint records the instrument that produced the number.
    assert '"eval_caliber_sims": int(args.mcts_sims)' not in src
