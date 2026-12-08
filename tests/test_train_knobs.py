import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slay_next.training.train_coevolution import non_default_knobs  # noqa: E402


def _parser():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=3000)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--macro-is-ratio", action="store_true", default=False)
    p.add_argument("--ckpt-dir", default="scratch/ep")
    return p


def test_only_non_defaults_are_reported():
    p = _parser()
    args = p.parse_args(["--games", "64", "--macro-is-ratio"])
    knobs = non_default_knobs(p, args)
    assert knobs == {"games": 64, "macro_is_ratio": True}


def test_an_all_default_run_reports_nothing():
    p = _parser()
    assert non_default_knobs(p, p.parse_args([])) == {}


def test_help_is_not_a_knob():
    p = _parser()
    knobs = non_default_knobs(p, p.parse_args(["--workers", "20"]))
    assert "help" not in knobs and knobs == {"workers": 20}


def test_a_falsy_non_default_is_reported():
    # --double-buffer is default True in the real trainer; turning it off is a knob
    # even though the value is falsy, which is the bug a truthiness test would have.
    p = argparse.ArgumentParser()
    p.add_argument("--double-buffer", action="store_true", default=True)
    args = p.parse_args([])
    args.double_buffer = False
    assert non_default_knobs(p, args) == {"double_buffer": False}
