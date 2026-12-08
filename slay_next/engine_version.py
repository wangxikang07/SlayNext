"""Single source of truth for the simulation epoch marker (SIM_VERSION).

Why this module exists
----------------------
The marker used to live as a literal in three places: `train_coevolution.py`
(kept current), `train_long_run.py` (still said `fidelity36-act4-heart-epoch2`,
three epochs behind) and `tests/test_caliber_instrument.py`. Two of the three
were lying, so the "epoch change => new SIM_VERSION" rule from AGENTS.md §2.4
could not be enforced by reading the code, and `train_long_run.py` could stamp
a checkpoint with an epoch it did not simulate.

Rules
-----
* The literal lives HERE and nowhere else. Everything else imports it.
* `assert_engine_matches()` compares the pipeline's pin against the marker the
  loaded `sts_rust_engine` .pyd actually reports, which is the only way to
  catch a stale copy of one of the six pyd locations (AGENTS.md §2.3): without
  it a masked old build silently wins at import time.
"""
from __future__ import annotations

import hashlib
import inspect
import os
from pathlib import Path

# Bump ONLY together with a simulator rule change (AGENTS.md §2.4) and the
# matching literal in slay_next/rust_engine/src/lib.rs.
SIM_VERSION = "epoch16-fidelity-flywheel"

# The six canonical pyd copies that must stay synchronized on Windows (AGENTS.md §2.3).
PYD_COPIES = (
    "sts_rust_engine.pyd",
    os.path.join(".venv", "Lib", "site-packages", "sts_rust_engine.pyd"),
    os.path.join(".venv", "Lib", "site-packages", "sts_rust_engine", "sts_rust_engine.pyd"),
    os.path.join("slay_next", "rust_engine", "sts_rust_engine.pyd"),
    os.path.join("slay_next", "sts_rust_engine.pyd"),
    os.path.join("slay_next", "training", "sts_rust_engine.pyd"),
)

# The two canonical native search DLL copies on Windows (built from the same cdylib as PYD_COPIES).
DLL_COPIES = (
    "sts_native_search.dll",
    os.path.join("mod", "src", "main", "resources", "win32-x86-64", "sts_native_search.dll"),
)

# Canonical shared-object copies on Linux/WSL2 (isolated from Windows .pyd copies).
LINUX_SO_COPIES = (
    "sts_rust_engine.so",
    os.path.join("slay_next", "rust_engine", "sts_rust_engine.so"),
    os.path.join("slay_next", "sts_rust_engine.so"),
    os.path.join("slay_next", "training", "sts_rust_engine.so"),
)

# Epochs this pipeline considers superseded. Keeping the list makes the
# "cross-epoch numbers are not comparable" rule machine-checkable instead of
# dependent on whoever remembers the history. An entry ending in "-any" is a
# prefix rule: fidelity 37 shipped several tags (rollout-epoch3, ...) and pinning
# only one of them would let the rest look comparable.
SUPERSEDED_EPOCHS = (
    "fidelity36-act4-heart-epoch2",
    "fidelity37-any",
    "fidelity38-act4-heart-epoch4",
    "fidelity39-boss-relic-epoch5",
    "epoch6-phase1-mechanics",
    "epoch6-clean-arch",
    "epoch7-fidelity-clean",
    "epoch8-unified-precompute",
    "epoch9-subselect-ascension",
    "epoch10-fidelity-mechanics",
    "epoch11-ascension-fidelity",
    "epoch12-arch-and-potions",
    "epoch12b-preview-fixes",
    "epoch13-powers-and-moves",
    "epoch14-ironclad-content-parity",
    "epoch15-shop-purge-parity",
)


def _is_windows() -> bool:
    return os.name == "nt"


def _get_root() -> Path:
    return Path(__file__).resolve().parents[1]


def canonical_engine_copies(root: Path | str | None = None) -> list[Path]:
    """Return platform-appropriate canonical engine binary paths.

    - Windows (`os.name == 'nt'`): exact six `.pyd` copies (AGENTS.md §2.3).
    - Linux/WSL2: four repo-local `.so` copies plus active virtualenv site-packages `.so`.
    """
    base = Path(root) if root else _get_root()
    if _is_windows():
        return [base / rel for rel in PYD_COPIES]
    paths = [base / rel for rel in LINUX_SO_COPIES]
    try:
        import sysconfig

        sp = sysconfig.get_paths().get("platlib") or sysconfig.get_paths().get("purelib")
        if sp:
            sp_so = Path(sp) / "sts_rust_engine.so"
            seen = {p.resolve() for p in paths}
            if sp_so.resolve() not in seen:
                paths.append(sp_so)
    except Exception:
        pass
    return paths


def _hash_copy_list(paths: list[Path], base: Path) -> list[dict[str, str]]:
    results = []
    for p in paths:
        try:
            rel_path = str(p.relative_to(base))
        except ValueError:
            rel_path = str(p)
        if not p.exists():
            results.append({
                "path": rel_path,
                "abs_path": str(p),
                "status": "MISSING",
                "md5": "--------------------------------",
            })
        else:
            try:
                with open(p, "rb") as f:
                    digest = hashlib.md5(f.read()).hexdigest()
                results.append({
                    "path": rel_path,
                    "abs_path": str(p),
                    "status": "OK",
                    "md5": digest,
                })
            except Exception as e:
                results.append({
                    "path": rel_path,
                    "abs_path": str(p),
                    "status": "ERROR",
                    "md5": f"error: {e}",
                })
    return results


def check_pyd_copies(root: Path | str | None = None) -> list[dict[str, str]]:
    """Inspect the six canonical Windows pyd copies and compute their md5 hashes."""
    base = Path(root) if root else _get_root()
    return _hash_copy_list([base / rel for rel in PYD_COPIES], base)


def check_dll_copies(root: Path | str | None = None) -> list[dict[str, str]]:
    """Inspect the two canonical Windows sts_native_search.dll copies and compute their md5 hashes."""
    base = Path(root) if root else _get_root()
    return _hash_copy_list([base / rel for rel in DLL_COPIES], base)


def check_engine_copies(root: Path | str | None = None) -> list[dict[str, str]]:
    """Inspect platform-appropriate canonical engine copies (.pyd on Windows, .so on Linux)."""
    base = Path(root) if root else _get_root()
    if _is_windows():
        return check_pyd_copies(base)
    return _hash_copy_list(canonical_engine_copies(base), base)


def engine_version() -> str:
    """The marker reported by the loaded engine binary."""
    import sts_rust_engine as E

    return str(E.SIM_VERSION)


def engine_build_hash() -> str | None:
    """Return the Rust source build hash exposed by the loaded engine binary, if present."""
    import sts_rust_engine as E

    bh = getattr(E, "BUILD_HASH", None)
    if bh is None and callable(getattr(E, "engine_build_hash", None)):
        bh = E.engine_build_hash()
    return str(bh) if bh is not None else None


def compute_rust_source_hash(root: Path | str | None = None) -> str:
    """Compute the deterministic 32-hex SHA-256 over `rust_engine/src/**/*.rs` matching `build.rs`."""
    base = Path(root) if root else _get_root()
    src_dir = base / "slay_next" / "rust_engine" / "src"
    if not src_dir.is_dir():
        return ""
    entries: list[tuple[str, Path]] = []
    for p in src_dir.rglob("*.rs"):
        if p.is_file() and p.name.endswith(".rs"):
            entries.append((p.relative_to(src_dir).as_posix(), p))
    entries.sort(key=lambda item: item[0])
    h = hashlib.sha256()
    for rel, full_path in entries:
        norm = full_path.read_bytes().replace(b"\r\n", b"\n")
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(len(norm).to_bytes(8, "little"))
        h.update(norm)
        h.update(b"\xff")
    return h.hexdigest()[:32]


def assert_pyd_hashes_synced(root: Path | str | None = None) -> str:
    """Verify all six canonical Windows .pyd copies exist and share one MD5 hash."""
    copies = check_pyd_copies(root)
    missing = [c["path"] for c in copies if c["status"] != "OK"]
    hashes = {c["md5"] for c in copies if c["status"] == "OK"}
    if missing or len(hashes) != 1:
        tbl = "\n".join(f"  [{c['status']:7s}] {c['md5'][:16]}  {c['path']}" for c in copies)
        raise SystemExit(
            "[EPOCH] The six sts_rust_engine.pyd copies are missing or out of sync (AGENTS.md §2.3):\n"
            f"{tbl}\n"
            "Run 'python scripts/build_engine.py' to rebuild and synchronize."
        )
    return next(iter(hashes))


def assert_engine_hashes_synced(root: Path | str | None = None) -> str:
    """Verify platform canonical engine copies (.pyd + .dll on Windows, .so on Linux) share one MD5 hash."""
    if _is_windows():
        copies = check_pyd_copies(root) + check_dll_copies(root)
        missing = [c["path"] for c in copies if c["status"] != "OK"]
        hashes = {c["md5"] for c in copies if c["status"] == "OK"}
        if missing or len(hashes) != 1:
            tbl = "\n".join(f"  [{c['status']:7s}] {c['md5'][:16]}  {c['path']}" for c in copies)
            raise SystemExit(
                "[EPOCH] The six sts_rust_engine.pyd and two sts_native_search.dll copies are missing or out of sync (AGENTS.md §2.3):\n"
                f"{tbl}\n"
                "Run 'python scripts/build_engine.py' to rebuild and synchronize."
            )
        return next(iter(hashes))
    copies = check_engine_copies(root)
    missing = [c["path"] for c in copies if c["status"] != "OK"]
    hashes = {c["md5"] for c in copies if c["status"] == "OK"}
    if missing or len(hashes) != 1:
        tbl = "\n".join(f"  [{c['status']:7s}] {c['md5'][:16]}  {c['path']}" for c in copies)
        raise SystemExit(
            "[EPOCH] Canonical Linux sts_rust_engine.so copies are missing or out of sync:\n"
            f"{tbl}\n"
            "Run 'python scripts/build_engine.py' to rebuild and synchronize."
        )
    return next(iter(hashes))


def assert_engine_matches(where: str = "pipeline") -> str:
    """Hard-fail when the engine binary on sys.path is not the epoch this code pins.

    Also asserts canonical binary copies on disk have identical hashes when running inside
    the repo tree (six `.pyd` + two `.dll` copies on Windows, canonical `.so` copies on Linux),
    preventing a stale shadowed copy from going unnoticed. Returns the marker so callers can print it.
    """
    base = _get_root()
    if (base / "slay_next" / "rust_engine").exists():
        assert_engine_hashes_synced(base)
    try:
        got = engine_version()
    except Exception as err:
        copies = check_engine_copies()
        tbl = "\n".join(f"  [{c['status']:7s}] {c['md5'][:16]}  {c['path']}" for c in copies)
        raise SystemExit(
            f"[EPOCH] {where}: failed to import sts_rust_engine ({err}).\n"
            f"Copies on disk (all canonical copies must be identical):\n{tbl}\n"
            f"Run 'python scripts/build_engine.py' to rebuild and synchronize."
        )

    if got != SIM_VERSION:
        copies = check_engine_copies()
        tbl = "\n".join(f"  [{c['status']:7s}] {c['md5'][:16]}  {c['path']}" for c in copies)
        raise SystemExit(
            f"[EPOCH] {where}: the loaded sts_rust_engine reports {got!r} but this "
            f"pipeline pins {SIM_VERSION!r}.\n"
            f"Copies on disk (all canonical copies must be identical):\n{tbl}\n"
            f"Either a stale binary won at import time or the epoch was bumped in only one place.\n"
            f"Run 'python scripts/build_engine.py' to rebuild and synchronize."
        )
    bh = engine_build_hash()
    src_hash = compute_rust_source_hash(base) if (base / "slay_next" / "rust_engine" / "src").exists() else ""
    if (bh is not None) and src_hash and bh != src_hash:
        copies = check_engine_copies()
        tbl = "\n".join(f"  [{c['status']:7s}] {c['md5'][:16]}  {c['path']}" for c in copies)
        raise SystemExit(
            f"[EPOCH] {where}: loaded sts_rust_engine BUILD_HASH={bh!r} does not match "
            f"Rust source hash {src_hash!r}.\n"
            f"Copies on disk (all canonical copies must be identical):\n{tbl}\n"
            f"Run 'python scripts/build_engine.py' to rebuild and synchronize."
        )
    return got


def guard(where: str | None = None) -> str:
    """Lightweight entry guard for any script or tool touching the Rust engine.

    Usage at top of main():
        from slay_next.engine_version import guard
        guard()
    """
    if where is None:
        frame = inspect.currentframe()
        if frame and frame.f_back and frame.f_back.f_code:
            where = os.path.basename(frame.f_back.f_code.co_filename)
        else:
            where = "caller"
    return assert_engine_matches(where=where)


def is_superseded(epoch: str) -> bool:
    """True when numbers recorded under `epoch` must not be compared with today's.

    Unknown / empty provenance is NOT this function's job -- `sealed_baseline_reset`
    already refuses to gate on a record with no epoch at all.
    """
    if not epoch or epoch == SIM_VERSION:
        return False
    for rule in SUPERSEDED_EPOCHS:
        if rule.endswith("-any"):
            if epoch.startswith(rule[: -len("any")]):
                return True
        elif epoch == rule:
            return True
    return False
