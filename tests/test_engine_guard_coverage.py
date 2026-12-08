"""Enforces T1: every script in tools/*.py and scripts/*.py that TOUCHES the Rust engine
must actually call guard() / assert_engine_matches() somewhere that runs.

Why this test exists
--------------------
The epoch marker SIM_VERSION must be checked before any simulation or evaluation, or a
stale .pyd silently produces numbers that look comparable but are not. The first version
of this test searched the raw file text for the substring "guard(", which meant:

  * a mention in a comment ("# call guard() here later") satisfied it, and
  * a helper function nobody calls satisfied it.

It therefore proved nothing about whether the guard runs. This version parses the module
with ast, ignores comments, and requires the call to be reachable from module level, from
the "if __name__ == __main__" block, or from a function that is (transitively) called
from either of those.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GUARD_NAMES = {"guard", "assert_engine_matches"}
ENGINE_NAMES = {"RustFullRunEnv", "RustBattleEnv", "RustSyncEnv"}

# Files that mention the engine but legitimately never load it, with the reason.
WHITELIST = {
    "scripts/build_engine.py": "Builder: compiles the Rust engine and syncs the pyd copies before any import can happen.",
    "tools/kill_orphan_workers.py": "Process management; inspects command lines as text.",
    "tools/verify_jni_status.py": "Java-side JNI harness; spawns the JVM, not the Python engine.",
}


def _call_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _is_main_guard(node: ast.If) -> bool:
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1:
        return False
    left, right = test.left, test.comparators[0]
    if not isinstance(left, ast.Name) or left.id != "__name__":
        return False
    return isinstance(right, ast.Constant) and right.value == "__main__"


def _analyze(source: str) -> dict:
    """Return mentions_engine / guards / effective / reachable for one module source."""
    tree = ast.parse(source)

    mentions_engine = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] == "sts_rust_engine" for a in node.names):
                mentions_engine = True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "sts_rust_engine":
                mentions_engine = True
            if any(a.name in ENGINE_NAMES for a in node.names):
                mentions_engine = True
        elif isinstance(node, ast.Name) and node.id in ENGINE_NAMES:
            mentions_engine = True
        elif isinstance(node, ast.Attribute) and node.attr in ENGINE_NAMES:
            mentions_engine = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if "sts_rust_engine" in node.value:
                mentions_engine = True

    # Function definitions: name -> directly called function names.
    funcs: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            called = {_call_name(c.func) for c in ast.walk(node) if isinstance(c, ast.Call)}
            funcs.setdefault(node.name, set()).update(called)

    # Roots: statements executed at module level, including the __main__ block body.
    roots: list[ast.stmt] = list(tree.body)
    for node in tree.body:
        if isinstance(node, ast.If) and _is_main_guard(node):
            roots.extend(node.body)

    reachable: set[str] = set()
    frontier: list[str] = []
    for stmt in roots:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue  # a def statement does not call anything
        for c in ast.walk(stmt):
            if isinstance(c, ast.Call):
                frontier.append(_call_name(c.func))
    while frontier:
        name = frontier.pop()
        if not name or name in reachable:
            continue
        reachable.add(name)
        frontier.extend(funcs.get(name, ()))

    guards: list[dict] = []

    def visit(node: ast.AST, ctx: str, func_stack: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, "function", func_stack + (child.name,))
                continue
            if isinstance(child, ast.If) and _is_main_guard(child):
                visit(child, "main", func_stack)
                continue
            if isinstance(child, ast.Call) and _call_name(child.func) in GUARD_NAMES:
                effective = (
                    ctx in ("module", "main")
                    or (ctx == "function" and any(f in reachable for f in func_stack))
                )
                guards.append({"line": child.lineno, "ctx": ctx, "funcs": func_stack, "effective": effective})
            else:
                visit(child, ctx, func_stack)

    visit(tree, "module", ())
    return {
        "mentions_engine": mentions_engine,
        "guards": guards,
        "effective": [g for g in guards if g["effective"]],
        "reachable": reachable,
    }


def _scripts() -> list[Path]:
    return sorted(list((ROOT / "tools").glob("*.py")) + list((ROOT / "scripts").glob("*.py")))


def _report(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:  # pragma: no cover - unreadable file
        raise AssertionError("cannot read %s: %s" % (path, exc))


def test_engine_guard_coverage():
    unguarded: list[str] = []
    unparsable: list[str] = []
    touched = 0

    for path in _scripts():
        rel = path.relative_to(ROOT).as_posix()
        source = _report(path)
        try:
            info = _analyze(source)
        except SyntaxError as exc:
            unparsable.append("%s: %s" % (rel, exc))
            continue
        if not info["mentions_engine"]:
            continue
        touched += 1
        if rel in WHITELIST:
            continue
        if not info["effective"]:
            if not info["guards"]:
                detail = "no guard call at all"
            else:
                detail = "guard call exists but never runs: " + ", ".join(
                    "line %d inside %s" % (g["line"], ".".join(g["funcs"]) or "module")
                    for g in info["guards"]
                )
            unguarded.append("%s (%s)" % (rel, detail))

    assert not unparsable, "could not parse:\n" + "\n".join(unparsable)
    assert touched > 0, "no script in tools/ or scripts/ appears to touch the engine - analyzer broken?"
    assert not unguarded, (
        "%d of %d engine-touching scripts never actually call the epoch guard:\n" % (len(unguarded), touched)
        + "\n".join("  - %s" % u for u in unguarded)
        + "\n\nAdd from slay_next.engine_version import guard and call it at import time, or inside"
          " the function your __main__ block calls."
    )


def test_analyzer_ignores_comments_and_dead_helpers():
    """Regression guard for the analyzer itself.

    The old text-based check accepted all three of the negative cases below.
    """
    comment_only = "# TODO: call guard() before running\nx = 1\n"
    docstring_only = chr(34) * 3 + "remember to guard() here" + chr(34) * 3 + "\nx = 1\n"
    dead_helper = (
        "def _unused():\n"
        "    guard('dead')\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    print('no guard call on this path')\n"
    )
    live_in_main = "def main():\n    guard('ok')\n\nif __name__ == '__main__':\n    main()\n"
    live_via_wrapper = (
        "def _go():\n    guard('ok')\n\n"
        "def main():\n    _go()\n\n"
        "if __name__ == '__main__':\n    main()\n"
    )

    assert not _analyze(comment_only)["guards"]
    assert not _analyze(docstring_only)["guards"]
    assert _analyze(dead_helper)["guards"], "the dead helper is found ..."
    assert not _analyze(dead_helper)["effective"], "... but it must NOT count as effective"
    assert _analyze("guard('ok')\n")["effective"]
    assert _analyze(live_in_main)["effective"]
    assert _analyze(live_via_wrapper)["effective"]


def test_engine_guard_import_order():
    """Asserts that guard is imported AFTER sys.path has been configured with ROOT.

    Otherwise direct execution (python tools/<tool>.py) fails immediately with
    ModuleNotFoundError: No module named slay_next.
    """
    broken_order = []
    for path in _scripts():
        rel = path.relative_to(ROOT).as_posix()
        lines = _report(path).splitlines()
        guard_imports = [i for i, l in enumerate(lines) if "from slay_next.engine_version import" in l]
        if not guard_imports:
            continue
        g_idx = guard_imports[0]
        sp_inserts = [i for i, l in enumerate(lines) if "sys.path.insert" in l]
        # The rule is "ROOT lands on sys.path before slay_next is imported", not "before
        # every sys.path.insert in the file": several tools add paths for unrelated
        # reasons further down, so comparing against the LAST insert made a correct
        # module-level import (test_encoding_parity.py) look broken.
        if sp_inserts and g_idx < min(sp_inserts):
            broken_order.append("%s (guard imported at line %d, first sys.path.insert at line %d)" % (rel, g_idx + 1, min(sp_inserts) + 1))

    assert not broken_order, (
        "The following %d script(s) import from slay_next BEFORE setting up sys.path:\n" % len(broken_order)
        + "\n".join("  - %s" % f for f in broken_order)
        + "\n\nMove the engine_version import to AFTER sys.path.insert(0, ROOT)."
    )
