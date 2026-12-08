import argparse
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from slay_next.training.config import EPOCH6_PRESET, build_parser  # noqa: E402
from slay_next.training.train_coevolution import FAST_PRESET, apply_preset  # noqa: E402


def _parser():
    """The flags the fast preset owns, with the same defaults as the trainer."""
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=("none", "fast"), default="fast")
    p.add_argument("--games", type=int, default=3000)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--policy-server", choices=("off", "cpu", "cuda"), default="off")
    p.add_argument("--policy-window-ms", type=float, default=2.0)
    p.add_argument("--policy-max-batch", type=int, default=48)
    p.add_argument("--eval-every", type=int, default=512)
    return p


@pytest.fixture()
def cuda_ok(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


def test_the_preset_is_the_measured_configuration():
    """Wave 6A defaults FAST_PRESET batch=64 to saturate 48 workers cleanly."""
    assert FAST_PRESET == {
        "workers": 48,
        "batch": 64,
        "policy_server": "cuda",
        "policy_window_ms": 0.5,
        "policy_max_batch": 96,
        "eval_every": 2048,
    }


def test_fast_is_the_default_since_2026_10_31(cuda_ok):
    p = _parser()
    argv = ["--games", "6000"]
    a = p.parse_args(argv)
    applied = apply_preset(p, a, argv)
    assert applied == FAST_PRESET
    assert (a.workers, a.policy_server, a.eval_every) == (48, "cuda", 2048)


def test_preset_none_restores_the_old_behaviour():
    p = _parser()
    argv = ["--preset", "none"]
    a = p.parse_args(argv)
    assert apply_preset(p, a, argv) == {}
    assert a.workers == 12 and a.policy_server == "off" and a.eval_every == 512


def test_fast_preset_fills_every_flag_argv_never_mentioned(cuda_ok):
    p = _parser()
    argv = ["--preset", "fast", "--games", "6000"]
    a = p.parse_args(argv)
    assert apply_preset(p, a, argv) == FAST_PRESET
    assert (a.policy_window_ms, a.policy_max_batch) == (0.5, 96)


def test_an_explicit_flag_wins(cuda_ok):
    """A preset that overrides what the user typed hides a measurement."""
    p = _parser()
    argv = ["--preset", "fast", "--games", "6000", "--workers", "16", "--eval-every", "512"]
    a = p.parse_args(argv)
    applied = apply_preset(p, a, argv)
    assert a.workers == 16 and a.eval_every == 512
    assert "workers" not in applied and "eval_every" not in applied
    assert applied["policy_server"] == "cuda"


def test_workers_are_capped_for_small_runs(cuda_ok):
    """48 workers for a 16-game smoke is 48 torch imports for nothing."""
    p = _parser()
    argv = ["--preset", "fast", "--games", "16"]
    a = p.parse_args(argv)
    applied = apply_preset(p, a, argv)
    assert a.workers == 16 and applied["workers"] == 16


def test_a_big_run_keeps_the_full_worker_count(cuda_ok):
    p = _parser()
    argv = ["--preset", "fast", "--games", "6000"]
    a = p.parse_args(argv)
    apply_preset(p, a, argv)
    assert a.workers == 48


def test_no_cuda_is_an_abort_not_a_quiet_downgrade(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    p = _parser()
    argv = ["--preset", "fast"]
    a = p.parse_args(argv)
    with pytest.raises(SystemExit) as exc:
        apply_preset(p, a, argv)
    msg = str(exc.value.code)
    assert "no CUDA device" in msg
    assert "Drop --preset" in msg


def test_epoch6_preset_applies_speed_and_quality_bundle_without_overriding_cli(cuda_ok):
    p = build_parser()
    argv = ["--preset", "epoch6", "--games", "6000", "--batch", "32", "--macro-epochs", "2"]
    a = p.parse_args(argv)
    applied = apply_preset(p, a, argv)
    assert a.batch == 32
    assert a.macro_epochs == 2
    assert "batch" not in applied and "macro_epochs" not in applied
    for key in (
        "workers", "policy_server", "policy_window_ms", "policy_max_batch", "eval_every",
        "macro_hp_mode", "macro_is_ratio", "macro_replay", "macro_explore",
        "macro_campfire_gauge_coef", "macro_card_gauge_coef", "per_age_halflife", "cf_priority",
    ):
        assert applied[key] == EPOCH6_PRESET[key]
        assert getattr(a, key) == EPOCH6_PRESET[key]
    assert EPOCH6_PRESET["batch"] == 64
    assert EPOCH6_PRESET["async_eval"] is True
    assert EPOCH6_PRESET["replay_save_every_evals"] == 2
    assert EPOCH6_PRESET["per_age_halflife"] == 4000.0
    assert EPOCH6_PRESET["cf_priority"] == 3.0

    # Explicit negative boolean flags (--no-*) must override epoch6 preset booleans
    neg_argv = ["--preset", "epoch6", "--no-plateau-escape", "--no-watchdog", "--no-playout-coevolve"]
    a_neg = p.parse_args(neg_argv)
    neg_applied = apply_preset(p, a_neg, neg_argv)
    assert a_neg.plateau_escape is False and "plateau_escape" not in neg_applied
    assert a_neg.watchdog is False and "watchdog" not in neg_applied
    assert a_neg.playout_coevolve is False and "playout_coevolve" not in neg_applied
