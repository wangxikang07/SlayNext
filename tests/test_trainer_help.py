"""The trainer must be able to print its own usage.

2026-11-01: a bare 5% inside the --battle-batch-size help made
train_coevolution.py --help raise ValueError: unsupported format character b, so the
trainer could not even show its options (same class of bug as 562bc7e in
tools/eval_sim_search.py). Only actually running the flag catches it.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_trainer_help_parses():
    proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "slay_next", "training", "train_coevolution.py"),
         "--help"],
        capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "--scaffold-keys" in proc.stdout