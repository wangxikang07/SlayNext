"""Test-session bootstrap: pin the top-level package named `training`.

`src/training` is imported as a TOP-LEVEL package by tests/test_training_pipeline.py
(`from training.train import Trainer`), while two production modules put
`slay_next/` on sys.path:

    tools/eval_sim_search.py:19        sys.path.insert(0, os.path.join(ROOT, "slay_next"))
    slay_next/training/train_coevolution.py:141
                                       sys.path.insert(0, str(ROOT / "slay_next"))

With `slay_next/` in front of `src/`, an innocuous `import training.train` resolves
`training` to `slay_next/training` -- which has no `train.py` -- and fails with
`ModuleNotFoundError: No module named 'training.train'`. Whether that happens
depends on which test modules were collected first, which is how a subset run
(`pytest tests/test_force_campfire_hook.py tests/test_training_pipeline.py ...`)
can fail while the full suite passes.

Importing `training` here, before any test module runs, registers the REAL package
(whose __path__ is src/training) in sys.modules, so later sys.path edits cannot
shadow it. This is deliberately in conftest rather than in the tests: it must
happen for every test file, and it must happen before collection imports them.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import training  # noqa: E402,F401  (registers src/training before anything shadows it)
