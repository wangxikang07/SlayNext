#!/usr/bin/env python3
"""Build the Rust engine, synchronize all six pyd copies and native search dlls, and verify.

Enforces AGENTS.md §2.3 (six-copy rule) and §2.4 (SIM_VERSION pin) automatically:
1. cargo build --release in slay_next/rust_engine
2. Computes SHA256 and MD5 of the built dll
3. Copies to the 6 canonical pyd locations and 2 native search dll locations
4. Prints an alignment table
5. Runs a clean python subprocess to assert SIM_VERSION matches slay_next/engine_version.py

Usage:
    python scripts/build_engine.py
    python scripts/build_engine.py --skip-build   # sync existing release dll only
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slay_next.engine_version import (
    DLL_COPIES,
    PYD_COPIES,
    SIM_VERSION,
    assert_engine_hashes_synced,
    canonical_engine_copies,
)

IS_WINDOWS = os.name == "nt"


def _resolve_cargo_target_dir() -> Path:
    env_dir = os.environ.get("CARGO_TARGET_DIR")
    if env_dir:
        return Path(env_dir)
    return ROOT / "slay_next" / "rust_engine" / "target"


SRC_DLL = _resolve_cargo_target_dir() / "release" / (
    "sts_rust_engine.dll" if IS_WINDOWS else "libsts_rust_engine.so"
)

EXTRA_DLL_TARGETS = DLL_COPIES if IS_WINDOWS else ()


def hash_file(path: Path | str) -> tuple[str, str]:
    """Return (md5, sha256) hex strings."""
    with open(path, "rb") as f:
        data = f.read()
    return hashlib.md5(data).hexdigest(), hashlib.sha256(data).hexdigest()


def build_rust_engine() -> None:
    cargo_dir = ROOT / "slay_next" / "rust_engine"
    print(f"[BUILD] Running cargo build --release in {cargo_dir}...")
    env = os.environ.copy()
    if not IS_WINDOWS:
        # Guard against Windows host RUSTUP_HOME/CARGO_HOME/LD_LIBRARY_PATH leaking into WSL2
        for k in ("RUSTUP_HOME", "CARGO_HOME", "LD_LIBRARY_PATH"):
            v = env.get(k, "")
            if "\\" in v or (len(v) >= 2 and v[1] == ":"):
                env.pop(k, None)
        cargo_bin = str(Path.home() / ".cargo" / "bin")
        if cargo_bin not in env.get("PATH", ""):
            env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    res = subprocess.run(["cargo", "build", "--release"], cwd=str(cargo_dir), env=env)
    if res.returncode != 0:
        raise SystemExit(f"[BUILD ERROR] cargo build --release failed with code {res.returncode}")


def sync_copies(skip_build: bool = False) -> None:
    if not skip_build:
        build_rust_engine()

    src_bin = _resolve_cargo_target_dir() / "release" / (
        "sts_rust_engine.dll" if IS_WINDOWS else "libsts_rust_engine.so"
    )
    if not src_bin.exists():
        raise SystemExit(f"[ERROR] Source binary not found: {src_bin}")

    src_md5, src_sha = hash_file(src_bin)
    try:
        src_disp = str(src_bin.relative_to(ROOT))
    except ValueError:
        src_disp = str(src_bin)
    print(f"\n[SOURCE] {src_disp}")
    print(f"         MD5:    {src_md5}")
    print(f"         SHA256: {src_sha[:16]}...\n")

    if IS_WINDOWS:
        all_targets = [ROOT / p for p in list(PYD_COPIES) + list(EXTRA_DLL_TARGETS)]
    else:
        all_targets = list(canonical_engine_copies(ROOT))

    table = []
    mismatches = 0

    print("=== SYNCHRONIZING BINARIES ===")
    for dst in all_targets:
        try:
            rel_disp = str(dst.relative_to(ROOT))
        except ValueError:
            rel_disp = str(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(src_bin, dst)
            dst_md5, dst_sha = hash_file(dst)
            if dst_md5 == src_md5:
                status = "OK"
            else:
                status = "MISMATCH"
                mismatches += 1
            table.append((status, rel_disp, dst_md5))
        except Exception as exc:
            table.append(("ERROR", rel_disp, str(exc)))
            mismatches += 1

    for status, rel_path, val in table:
        print(f"  [{status:8s}] {val[:16]:16s}  {rel_path}")

    if mismatches > 0:
        raise SystemExit(f"[ERROR] {mismatches} targets failed to sync or hash-match.")

    synced_md5 = assert_engine_hashes_synced(ROOT)
    print(f"\n[SYNC] Canonical copies verified identical (MD5={synced_md5[:16]}...)")

    print("\n[VERIFY] Testing engine import and SIM_VERSION in subprocess...")
    cmd = [
        sys.executable,
        "-c",
        (
            "import sts_rust_engine as E; "
            "from slay_next.engine_version import SIM_VERSION, compute_rust_source_hash, engine_build_hash; "
            "bh = engine_build_hash(); "
            "src_h = compute_rust_source_hash(); "
            "bh_msg = f' BUILD_HASH={bh}' if bh else ''; "
            "print(f'[ENGINE LOADED] SIM_VERSION={E.SIM_VERSION}{bh_msg}'); "
            "assert E.SIM_VERSION == SIM_VERSION, "
            "f'Version mismatch: engine reports {E.SIM_VERSION!r}, expected {SIM_VERSION!r}'; "
            "assert (not bh) or (not src_h) or (bh == src_h), "
            "f'Build hash mismatch: engine reports {bh!r}, Rust sources {src_h!r}'"
        ),
    ]
    check = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if check.returncode != 0:
        print(check.stdout)
        print(check.stderr, file=sys.stderr)
        raise SystemExit(f"[VERIFY ERROR] Engine verification failed with code {check.returncode}")

    print(f"{check.stdout.strip()}")

    import importlib.util

    if importlib.util.find_spec("pytest") is not None:
        t_res = subprocess.run(
            [sys.executable, "-m", "pytest", "tests/test_engine_copies.py", "-q"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if t_res.returncode != 0:
            print(t_res.stdout)
            print(t_res.stderr, file=sys.stderr)
            raise SystemExit(f"[VERIFY ERROR] tests/test_engine_copies.py failed with code {t_res.returncode}")
        print(f"[TEST] {t_res.stdout.strip()}")

    print("\nSUCCESS: All copies synced and verified against SIM_VERSION=" + SIM_VERSION)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip cargo build and only synchronize existing release dll",
    )
    args = parser.parse_args()
    sync_copies(skip_build=args.skip_build)


if __name__ == "__main__":
    main()
