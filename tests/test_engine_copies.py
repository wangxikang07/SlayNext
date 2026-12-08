"""Enforces AGENTS.md §2.3: all six copies of sts_rust_engine.pyd must be bit-for-bit identical.

Why this test exists:
A developer or build script might rebuild the Rust engine and only copy the .pyd to
some subset of the six locations. Python's import system resolves sys.path in order,
so a stale copy in one location can silently shadow a fresh build, causing invisible
version drifts and irreproducible training/evaluation numbers.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from slay_next.engine_version import (
    DLL_COPIES,
    PYD_COPIES,
    check_dll_copies,
    check_engine_copies,
    check_pyd_copies,
)


def test_six_pyd_copies_exist_and_match_hash():
    if os.name == "nt":
        pyd_copies = check_pyd_copies(ROOT)
        dll_copies = check_dll_copies(ROOT)
        assert len(pyd_copies) == 6, f"Expected exactly 6 pyd copies, got {len(pyd_copies)}"
        assert len(dll_copies) == 2, f"Expected exactly 2 dll copies, got {len(dll_copies)}"
        copies = pyd_copies + dll_copies
        label = "pyd/dll"
    else:
        copies = check_engine_copies(ROOT)
        assert len(copies) >= 4, f"Expected >= 4 Linux .so copies, got {len(copies)}"
        label = ".so"

    missing = [c["path"] for c in copies if c["status"] == "MISSING"]
    assert not missing, f"Missing {label} copies: {missing}. Run 'python scripts/build_engine.py'."

    hashes = {c["path"]: c["md5"] for c in copies}
    unique_hashes = set(hashes.values())
    if len(unique_hashes) != 1:
        tbl = "\n".join(f"  [{c['status']:7s}] {c['md5']}  {c['path']}" for c in copies)
        assert False, (
            f"The canonical {label} copies have divergent hashes (found {len(unique_hashes)} unique):\n"
            f"{tbl}\n"
            f"Synchronize all copies by running: python scripts/build_engine.py"
        )
