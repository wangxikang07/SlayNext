# -*- coding: utf-8 -*-
"""The shared library may export exactly four symbols, and Java must agree.

Why this exists
---------------
The JNI boundary is the one place where a mistake is invisible until a game session
dies with UnsatisfiedLinkError, and it is a place where "harmless" attributes have
consequences: jni_bridge.rs had a stray #[no_mangle] on a plain Rust helper
(search_sync_state), which put a Rust-ABI symbol in the export table of the cdylib
shipped inside the Mod. Nothing broke, but nothing guaranteed it would not.

So the contract is pinned on both sides of the boundary:
  * Rust: the set of #[no_mangle] functions is exactly the Java_com_stsai_* entry
    points -- no Rust-internal helper may leak a symbol;
  * Java: the natives declared on SearchClient resolve to exactly those symbols, one
    per name (JNI rejects overloads without a signature suffix);
  * build: the built .pyd really contains those symbol names (skipped if absent).
"""
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRIDGE = os.path.join(ROOT, "slay_next", "rust_engine", "src", "jni_bridge.rs")
CLIENT = os.path.join(ROOT, "mod", "src", "main", "java", "com", "stsai", "SearchClient.java")
PYD = os.path.join(ROOT, "sts_rust_engine.pyd")

EXPECTED = {
    "Java_com_stsai_SearchClient_nativeSearch",
    # Flat roll-out search (2026-10-30): opt-in via -Dstsai.search.flat=1.
    "Java_com_stsai_SearchClient_nativeSearchFlat",
    "Java_com_stsai_SearchClient_nativePlan",
    "Java_com_stsai_SearchClient_nativePreviewActions",
    "Java_com_stsai_SearchClient_evaluateDirect",
    "Java_com_stsai_SearchClient_nativeSetPlayoutWeights",
    "Java_com_stsai_SearchClient_nativeSetSearchConfig",
    "Java_com_stsai_SearchClient_nativeTreeInit",
    "Java_com_stsai_SearchClient_nativeTreeStep",
    "Java_com_stsai_SearchClient_nativeTreeFinish",
    "Java_com_stsai_SearchClient_nativeTreeFinishKeep",
    "Java_com_stsai_SearchClient_nativeTreeReRoot",
    "Java_com_stsai_SearchClient_nativeTreeRelease",
}

# Anything here would be a Rust-ABI symbol deliberately exported to the DLL. Keep
# it empty: if a helper really must be visible outside Rust, say why in a comment.
NON_JNI_EXPORT_ALLOWLIST: set = set()


def _read(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def no_mangle_functions(src):
    """Names of every function directly preceded by #[no_mangle] (attributes may be stacked)."""
    lines = src.splitlines()
    found = []
    for i, line in enumerate(lines):
        if line.strip() != "#[no_mangle]":
            continue
        for j in range(i + 1, min(i + 5, len(lines))):
            nxt = lines[j].strip()
            if nxt.startswith("#["):
                continue
            m = re.search(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)", nxt)
            if m:
                found.append(m.group(1))
            break
    return found


def java_natives(src):
    return re.findall(
        r"\bnative\s+[\w.<>\[\]]+\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", src)


def test_the_bridge_exports_only_the_java_entry_points():
    fns = no_mangle_functions(_read(BRIDGE))
    assert fns, "parser found no #[no_mangle] functions: the layout changed, fix the scanner"
    jni = {f for f in fns if f.startswith("Java_")}
    assert jni == EXPECTED, (
        "exported JNI entry points changed; update the Mod and this list together:\n"
        f"  unexpected: {sorted(jni - EXPECTED)}\n  missing: {sorted(EXPECTED - jni)}")
    leaked = set(fns) - jni - NON_JNI_EXPORT_ALLOWLIST
    assert not leaked, (
        "these Rust helpers are exported from the cdylib by a stray #[no_mangle] and are "
        f"not part of the JNI contract: {sorted(leaked)}. Drop the attribute (plain pub fn "
        "is enough for Rust-internal calls).")


def test_no_function_is_exported_twice():
    fns = no_mangle_functions(_read(BRIDGE))
    assert len(fns) == len(set(fns)), f"duplicate #[no_mangle] names: {fns}"


def test_java_natives_resolve_to_the_exported_symbols():
    names = java_natives(_read(CLIENT))
    assert len(names) == len(set(names)), (
        "java.lang.UnsatisfiedLinkError: JNI cannot pick between two natives with the same "
        f"name without a signature suffix (got {names})")
    expected = {"Java_com_stsai_SearchClient_" + n for n in names}
    assert expected == EXPECTED, (
        "the Mod's native declarations and the Rust exports disagree; a mismatch is an "
        f"UnsatisfiedLinkError at first call:\n  java declares: {sorted(expected)}\n"
        f"  rust exports: {sorted(EXPECTED)}")


@pytest.mark.skipif(not os.path.exists(PYD), reason="engine .pyd not built in this checkout")
def test_the_built_library_contains_every_exported_name():
    data = open(PYD, "rb").read()
    missing = [s for s in sorted(EXPECTED) if s.encode("ascii") not in data]
    assert not missing, f"built .pyd is missing JNI symbol(s) {missing}: rebuild and re-sync"


@pytest.mark.skipif(not os.path.exists(PYD), reason="engine .pyd not built in this checkout")
def test_the_built_library_no_longer_carries_the_leaked_helper():
    # The Go-style leak this test was written for: raw ASCII symbol name in the binary.
    data = open(PYD, "rb").read()
    assert b"search_sync_state\x00" not in data, (
        "search_sync_state is exported again: rebuild after removing its #[no_mangle] "
        "and re-run scripts/build_engine.py")
