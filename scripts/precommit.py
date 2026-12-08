#!/usr/bin/env python3
"""Pre-commit verification gate for SlayNext.

Runs multi-tier validation before commit:
1. Engine binary copy consistency check (pytest tests/test_engine_copies.py -q)
2. Rust engine tests (cargo test --release)
3. Python test suite (parallel CPU pool + dedicated CUDA lane, or --serial)
4. Java mod compilation + GoldenParityRunner compilation & execution (javac/java)

Usage:
    python scripts/precommit.py             # Full parallel verification gate (all checks)
    python scripts/precommit.py --fast      # Change-aware active fast gate (keeps all active tests)
    python scripts/precommit.py -j 6        # Override CPU pytest worker count
    python scripts/precommit.py --serial    # Serial pytest fallback for debugging
    python scripts/precommit.py --install   # Configure git pre-commit hook
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
from dataclasses import dataclass
import heapq
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
TIMING_CACHE_PATH = ROOT / ".pytest_cache" / "slay_precommit_timings.json"

EXCLUSIVE_GPU_SYMBOLS: frozenset[str] = frozenset({
    "attach_graph_runners",
    "StaticGraphInference",
    "PolicyArgmaxGraphInference",
    "graph_pool_handle",
    "CUDAGraph",
    "PolicyServerHandle",
    "GpuInferServer",
    "gpu_infer_server",
})

ALWAYS_ACTIVE_TESTS: frozenset[str] = frozenset({
    "test_engine_copies.py",
    "test_engine_version.py",
    "test_muon_optimizer.py",
    "test_doc_constants_sync.py",
    "test_unified_schema_sync.py",
    "test_golden_parity.py",
    "test_golden_gate.py",
    "test_wave2_java_and_jni_parity.py",
    "test_precommit_runner.py",
})

ACTIVE_MARKERS: tuple[str, ...] = (
    "unified_net",
    "train_unified",
    "unified_ppo",
    "models.v2",
    "models.factory",
    "export_unified_onnx",
    "check_unified_onnx_contract",
    "sync_unified_schema",
    "macro_vine",
    "reanalyze_worker",
    "async_collector",
    "gpu_infer_server",
    "eval_is_tree",
    "real_gate",
    "deploy_model",
    "stamp_buildinfo",
    "GoldenParity",
    "ppo_explore",
    "ppo_gae",
    "ppo_reservoirs",
    "sys_perf",
    "domain_aux",
    "RustVecUnifiedEnv",
    "IsTreeSession",
    "UNIFIED_WIRE_BYTES",
    "UnifiedEncoder",
    "UnifiedInference",
    "build_engine",
    "slay_next.training.macro_replay",
)

LEGACY_MARKERS: tuple[str, ...] = (
    "train_coevolution",
    "EntityTransformer",
    "MacroScorer",
    "MacroCritic",
    "battle_ppo",
    "macro_ppo",
    "policy_server",
    "rollout_worker",
    "pool_distill",
    "FullRunTrainer",
    "from training.",
    "import training.",
    "slay_next.training.config",
    "macro_features",
)

LEGACY_CODE_PATHS: tuple[str, ...] = (
    "src/",
    "slay_next/training/train_coevolution.py",
    "slay_next/training/battle_ppo.py",
    "slay_next/training/macro_ppo.py",
    "slay_next/training/rollout_worker.py",
    "slay_next/training/policy_server.py",
    "slay_next/training/macro_features.py",
    "slay_next/training/config.py",
    "slay_next/models/entity_transformer.py",
    "slay_next/models/macro_scorer.py",
    "tools/pool_distill.py",
)

CUDA_EXCLUDED_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@dataclass
class StepResult:
    name: str
    ok: bool
    elapsed_s: float
    returncode: int
    stdout: str
    stderr: str
    xml_path: Path | None = None


def _decode_bytes(raw: bytes | str | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    return raw.decode("utf-8", errors="replace")


def _default_cpu_jobs() -> int:
    cpus = os.cpu_count() or 4
    if cpus >= 12:
        return min(7, max(2, cpus // 3 + 1))
    return min(4, max(2, cpus // 2))


def is_legacy_test_file(path: Path) -> bool:
    """Return True iff `path` exclusively tests retired Epoch<=7 / src.training paths."""
    if path.name in ALWAYS_ACTIVE_TESTS:
        return False
    src = path.read_text(encoding="utf-8", errors="replace")
    has_active = any(marker in src for marker in ACTIVE_MARKERS)
    if has_active:
        return False
    return any(marker in src for marker in LEGACY_MARKERS)


def _node_uses_exclusive_gpu(node: ast.AST) -> bool:
    """Return True if an AST subtree directly references CUDA-Graph, GPU-server, or FA2-jagged APIs."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id in EXCLUSIVE_GPU_SYMBOLS:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in EXCLUSIVE_GPU_SYMBOLS:
            return True
        if isinstance(sub, ast.Import):
            if any("gpu_infer_server" in alias.name for alias in sub.names):
                return True
        if isinstance(sub, ast.ImportFrom):
            if "gpu_infer_server" in (sub.module or "") or any(
                "gpu_infer_server" in alias.name for alias in sub.names
            ):
                return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "gpu_infer_server.py" in sub.value:
            return True
    return False


def _node_has_cuda_attr(node: ast.AST) -> bool:
    return any(isinstance(sub, ast.Attribute) and sub.attr == "cuda" for sub in ast.walk(node))


def _decorator_has_non_function_scope(dec: ast.expr) -> bool:
    if not isinstance(dec, ast.Call):
        return False
    func = dec.func
    name = func.id if isinstance(func, ast.Name) else (func.attr if isinstance(func, ast.Attribute) else "")
    if name != "fixture":
        return False
    for kw in dec.keywords:
        if kw.arg == "scope" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            if kw.value.value in ("module", "session", "package"):
                return True
    return False


def _collect_symbol_refs(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
    return names


def classify_test_file_cuda_split(path: Path, root: Path = ROOT) -> tuple[list[str], list[str]]:
    """Split a pytest file into `(cuda_targets, cpu_targets)` safely and without item loss."""
    try:
        rel_posix = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel_posix = path.as_posix()

    src = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return [rel_posix], []

    if not _node_uses_exclusive_gpu(tree):
        return [], [rel_posix]

    top_funcs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            if node.name.startswith("Test") or any(
                (isinstance(b, ast.Name) and "TestCase" in b.id)
                or (isinstance(b, ast.Attribute) and "TestCase" in b.attr)
                for b in node.bases
            ):
                return [rel_posix], []
        elif isinstance(node, ast.Import):
            if any((alias.asname or alias.name).split(".")[0].startswith("test_") for alias in node.names):
                return [rel_posix], []
        elif isinstance(node, ast.ImportFrom):
            if any((alias.asname or alias.name).startswith("test_") for alias in node.names):
                return [rel_posix], []
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(_decorator_has_non_function_scope(d) for d in node.decorator_list):
                return [rel_posix], []
            top_funcs[node.name] = node
        else:
            if _node_uses_exclusive_gpu(node):
                return [rel_posix], []

    test_names = [name for name in top_funcs if name.startswith("test_")]
    if not test_names:
        return [rel_posix], []

    # Transitive taint propagation across top-level functions (tests + helpers).
    tainted: set[str] = set()
    refs_by_fn: dict[str, set[str]] = {}
    for fn_name, fn_node in top_funcs.items():
        refs = _collect_symbol_refs(fn_node)
        refs_by_fn[fn_name] = refs
        # Skip CPU-mocked spy tests unless they also touch torch.cuda directly.
        if "_monkeypatch_cpu_only_to" in refs and not _node_has_cuda_attr(fn_node):
            continue
        if _node_uses_exclusive_gpu(fn_node):
            tainted.add(fn_name)

    changed = True
    while changed:
        changed = False
        for fn_name, refs in refs_by_fn.items():
            if fn_name not in tainted and (refs & tainted):
                tainted.add(fn_name)
                changed = True

    cuda_funcs = [name for name in test_names if name in tainted]
    cpu_funcs = [name for name in test_names if name not in tainted]

    if not cuda_funcs:
        return [], [rel_posix]
    if not cpu_funcs:
        return [rel_posix], []
    return [f"{rel_posix}::{fn}" for fn in cuda_funcs], [f"{rel_posix}::{fn}" for fn in cpu_funcs]


def pack_targets_lpt(
    targets: list[str],
    durations: dict[str, float],
    n_workers: int,
) -> list[list[str]]:
    """Pack pytest targets into at most `n_workers` balanced shards using LPT greedy bin packing."""
    if not targets:
        return []
    k = max(1, min(int(n_workers), len(targets)))

    def _weight(target: str) -> float:
        if target in durations:
            return max(0.05, float(durations[target]))
        base = target.split("::", 1)[0]
        if base in durations:
            return max(0.05, float(durations[base]))
        return 1.0

    ordered = sorted(targets, key=lambda t: (-_weight(t), t))
    heap: list[tuple[float, int, list[str]]] = [(0.0, idx, []) for idx in range(k)]
    heapq.heapify(heap)
    for target in ordered:
        load, idx, items = heapq.heappop(heap)
        items.append(target)
        heapq.heappush(heap, (load + _weight(target), idx, items))
    shards = [items for _load, _idx, items in sorted(heap, key=lambda item: item[1]) if items]
    return shards


def load_timing_cache(cache_path: Path = TIMING_CACHE_PATH) -> dict[str, float]:
    try:
        if not cache_path.is_file():
            return {}
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        return {str(k): max(0.01, float(v)) for k, v in data.items() if isinstance(v, (int, float))}
    except Exception:
        return {}


def save_timing_cache(cache_path: Path, timings: dict[str, float]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(sorted(timings.items())), indent=2), encoding="utf-8")
        os.replace(tmp, cache_path)
    except Exception:
        pass


def parse_junit_timings(xml_paths: list[Path]) -> tuple[dict[str, float], dict[str, int]]:
    """Return `(timings, counts)` summed by file and by base test nodeid from JUnit XML reports."""
    timings: dict[str, float] = {}
    counts = {"passed": 0, "skipped": 0, "failed": 0, "errors": 0, "total": 0}
    for xml_path in xml_paths:
        if not xml_path.is_file():
            continue
        tree = ET.parse(xml_path)
        for tc in tree.iter("testcase"):
            counts["total"] += 1
            if tc.find("skipped") is not None:
                counts["skipped"] += 1
            elif tc.find("failure") is not None:
                counts["failed"] += 1
            elif tc.find("error") is not None:
                counts["errors"] += 1
            else:
                counts["passed"] += 1

            t_sec = float(tc.attrib.get("time", "0") or 0.0)
            cls = tc.attrib.get("classname", "")
            raw_name = tc.attrib.get("name", "")
            base_name = raw_name.split("[", 1)[0]
            parts = cls.split(".")
            if len(parts) >= 2 and parts[0] == "tests":
                rel_file = f"tests/{parts[1]}.py"
                timings[rel_file] = timings.get(rel_file, 0.0) + t_sec
                if base_name:
                    node_key = f"{rel_file}::{base_name}"
                    timings[node_key] = timings.get(node_key, 0.0) + t_sec
    return timings, counts


def get_changed_paths(root: Path = ROOT) -> set[str] | None:
    """Return modified, staged, and untracked POSIX paths relative to `root`, or None if git fails."""
    changed: set[str] = set()
    cmds = (
        ["git", "diff", "--name-only"],
        ["git", "diff", "--cached", "--name-only"],
        ["git", "ls-files", "--others", "--exclude-standard"],
    )
    for cmd in cmds:
        try:
            proc = subprocess.run(cmd, cwd=str(root), capture_output=True)
        except OSError:
            return None
        if proc.returncode != 0:
            return None
        for line in _decode_bytes(proc.stdout).splitlines():
            norm = line.strip().replace("\\", "/")
            if norm:
                changed.add(norm)
    return changed


def select_fast_tiers(changed_paths: set[str] | None, test_files: list[Path]) -> dict[str, object]:
    """Choose Rust, Java, and legacy-Python inclusion for `--fast` based on dirty paths."""
    if changed_paths is None:
        return {
            "run_rust": True,
            "run_java": True,
            "include_legacy_tests": True,
            "retained_tests": list(test_files),
            "skipped_legacy_tests": [],
            "reason": "git status unavailable (fail-safe: run all tiers)",
        }

    run_rust = any(
        p.startswith("slay_next/rust_engine/") or p.startswith("schema/")
        for p in changed_paths
    )
    run_java = any(
        p.startswith("mod/") or p.startswith("schema/") or p.startswith("data/golden")
        for p in changed_paths
    )
    changed_test_files = {p for p in changed_paths if p.startswith("tests/") and p.endswith(".py")}
    touches_legacy_code = any(
        p.startswith(lp) if lp.endswith("/") else p == lp
        for p in changed_paths
        for lp in LEGACY_CODE_PATHS
    )

    retained: list[Path] = []
    skipped_legacy: list[Path] = []
    for tf in test_files:
        rel_posix = f"tests/{tf.name}"
        if touches_legacy_code or rel_posix in changed_test_files or not is_legacy_test_file(tf):
            retained.append(tf)
        else:
            skipped_legacy.append(tf)

    return {
        "run_rust": run_rust,
        "run_java": run_java,
        "include_legacy_tests": touches_legacy_code,
        "retained_tests": retained,
        "skipped_legacy_tests": skipped_legacy,
        "reason": f"{len(changed_paths)} changed path(s)",
    }


def _run_subprocess(
    name: str,
    cmd: list[str],
    cwd: Path,
    *,
    env: dict[str, str] | None = None,
    xml_path: Path | None = None,
) -> StepResult:
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True)
    dt = time.perf_counter() - t0
    return StepResult(
        name=name,
        ok=(res.returncode == 0),
        elapsed_s=dt,
        returncode=res.returncode,
        stdout=_decode_bytes(res.stdout),
        stderr=_decode_bytes(res.stderr),
        xml_path=xml_path,
    )


def _run_java_chain(java_cp: str, java_srcs: list[str]) -> StepResult:
    t0 = time.perf_counter()
    mod_dir = ROOT / "mod"
    (mod_dir / "build" / "_javac_check").mkdir(parents=True, exist_ok=True)
    (mod_dir / "build" / "_test_check").mkdir(parents=True, exist_ok=True)
    stages = [
        (
            "Java Mod compilation (javac --release 8)",
            ["javac", "--release", "8", "-proc:none", "-cp", java_cp, "-d", "build/_javac_check"] + sorted(java_srcs),
        ),
        (
            "Java Golden Parity compilation (javac --release 8)",
            [
                "javac", "--release", "8", "-proc:none",
                "-cp", f"{java_cp};build/_javac_check",
                "-d", "build/_test_check",
                "src/test/java/com/stsai/GoldenParityRunner.java",
            ],
        ),
        (
            "Java Golden Parity execution (GoldenParityRunner)",
            [
                "java",
                "-cp", f"build/_test_check;build/_javac_check;src/test/resources;src/main/resources;{java_cp}",
                "com.stsai.GoldenParityRunner",
            ],
        ),
    ]
    logs: list[str] = []
    for stage_name, cmd in stages:
        sr = _run_subprocess(stage_name, cmd, mod_dir)
        logs.append(f"[{stage_name}] {sr.elapsed_s:.2f}s rc={sr.returncode}")
        if not sr.ok:
            return StepResult(
                name=stage_name,
                ok=False,
                elapsed_s=time.perf_counter() - t0,
                returncode=sr.returncode,
                stdout="\n".join(logs) + ("\n" + sr.stdout if sr.stdout else ""),
                stderr=sr.stderr,
            )
    return StepResult(
        name="Java compilation & GoldenParityRunner (3 stages)",
        ok=True,
        elapsed_s=time.perf_counter() - t0,
        returncode=0,
        stdout="\n".join(logs),
        stderr="",
    )


def _run_serial(args: argparse.Namespace, java_cp: str, java_srcs: list[str]) -> int:
    steps: list[tuple[str, list[str], Path]] = [
        (
            "Engine 6-copy hash consistency",
            [PY, "-m", "pytest", "tests/test_engine_copies.py", "-q"],
            ROOT,
        )
    ]
    if not args.fast:
        steps.append((
            "Rust test suite (cargo test --release)",
            ["cargo", "test", "--release"],
            ROOT / "slay_next" / "rust_engine",
        ))
    steps.append((
        "Python test suite (pytest tests -q)",
        [PY, "-m", "pytest", "tests", "-q"],
        ROOT,
    ))
    (ROOT / "mod" / "build" / "_javac_check").mkdir(parents=True, exist_ok=True)
    (ROOT / "mod" / "build" / "_test_check").mkdir(parents=True, exist_ok=True)
    steps.extend([
        (
            "Java Mod compilation (javac --release 8)",
            ["javac", "--release", "8", "-proc:none", "-cp", java_cp, "-d", "build/_javac_check"] + sorted(java_srcs),
            ROOT / "mod",
        ),
        (
            "Java Golden Parity compilation (javac --release 8)",
            [
                "javac", "--release", "8", "-proc:none",
                "-cp", f"{java_cp};build/_javac_check",
                "-d", "build/_test_check",
                "src/test/java/com/stsai/GoldenParityRunner.java",
            ],
            ROOT / "mod",
        ),
        (
            "Java Golden Parity execution (GoldenParityRunner)",
            [
                "java",
                "-cp", f"build/_test_check;build/_javac_check;src/test/resources;src/main/resources;{java_cp}",
                "com.stsai.GoldenParityRunner",
            ],
            ROOT / "mod",
        ),
    ])
    for name, cmd, cwd in steps:
        print(f"\n[PRE-COMMIT] >>> Running: {name}")
        res = subprocess.run(cmd, cwd=str(cwd))
        if res.returncode != 0:
            print(f"\n[PRE-COMMIT FAILED] {name} exited with code {res.returncode}", file=sys.stderr)
            return 1
        print(f"[PRE-COMMIT PASSED] {name}")
    print("\n==================================================")
    print("  [RESULT] ALL CHECKS PASSED!")
    print("==================================================")
    return 0


def install_hook() -> None:
    hooks_dir = ROOT / ".githooks"
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_file = hooks_dir / "pre-commit"

    py_path = Path(PY).as_posix()
    hook_content = (
        "#!/bin/sh\n"
        "# SlayNext automated pre-commit hook\n"
        f'"{py_path}" scripts/precommit.py\n'
    )
    hook_file.write_text(hook_content, encoding="utf-8")

    subprocess.run(["git", "config", "core.hooksPath", ".githooks"], cwd=str(ROOT), check=True)
    print(f"[HOOK] Installed pre-commit hook to {hook_file} and set git core.hooksPath to .githooks")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="Install git pre-commit hook")
    parser.add_argument("--fast", action="store_true", help="Run change-aware active fast gate (skip unchanged Rust/Java and untouched legacy tests)")
    parser.add_argument("-j", "--jobs", type=int, default=0, help="Number of CPU pytest worker subprocesses (0=auto)")
    parser.add_argument("--serial", action="store_true", help="Run checks serially (original debugging mode)")
    args = parser.parse_args()

    if args.install:
        install_hook()
        return 0

    t_gate_start = time.perf_counter()
    print("==================================================")
    print("      SlayNext Pre-Commit Verification Gate       ")
    print("==================================================")

    java_cp = "lib/desktop-1.0.jar;lib/BaseMod.jar;lib/ModTheSpire.jar;lib/onnxruntime.jar"
    java_srcs = [
        str(p.relative_to(ROOT / "mod"))
        for p in (ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai").glob("*.java")
    ]

    if args.serial:
        return _run_serial(args, java_cp, java_srcs)

    # 1. Fail-fast Stage 1: Engine binary copy consistency (~0.1s)
    print("\n[PRE-COMMIT] >>> Stage 1: Engine 6-copy hash consistency")
    sr_copies = _run_subprocess(
        "Engine 6-copy hash consistency",
        [PY, "-m", "pytest", "tests/test_engine_copies.py", "-q"],
        ROOT,
    )
    if not sr_copies.ok:
        print(sr_copies.stdout)
        print(sr_copies.stderr, file=sys.stderr)
        print("\n[PRE-COMMIT FAILED] Engine 6-copy hash consistency", file=sys.stderr)
        return 1
    print(f"[PRE-COMMIT PASSED] Engine 6-copy hash consistency ({sr_copies.elapsed_s:.2f}s)")

    all_test_files = sorted((ROOT / "tests").glob("test_*.py"))
    if args.fast:
        changed = get_changed_paths(ROOT)
        tier_plan = select_fast_tiers(changed, all_test_files)
        run_rust = bool(tier_plan["run_rust"])
        run_java = bool(tier_plan["run_java"])
        selected_files = list(tier_plan["retained_tests"])  # type: ignore[arg-type]
        skipped_legacy = list(tier_plan["skipped_legacy_tests"])  # type: ignore[arg-type]
        print(
            f"[PRE-COMMIT FAST] {tier_plan['reason']} | rust={run_rust} java={run_java} "
            f"python_files={len(selected_files)}/{len(all_test_files)} (skipped_legacy={len(skipped_legacy)})"
        )
    else:
        run_rust = True
        run_java = True
        selected_files = all_test_files

    # Split Python tests cleanly into dedicated CUDA lane vs LPT-balanced CPU workers.
    # `test_engine_copies.py` already ran in Stage 1, but we still include it or skip? Wait: keep full parity in full mode
    # or avoid duplicate? Keeping all `selected_files` preserves 100% parity with `pytest tests -q` (adds 0.1s on worker).
    cuda_targets: list[str] = []
    cpu_targets: list[str] = []
    for tf in selected_files:
        c_cuda, c_cpu = classify_test_file_cuda_split(tf, ROOT)
        cuda_targets.extend(c_cuda)
        cpu_targets.extend(c_cpu)

    timings = load_timing_cache(TIMING_CACHE_PATH)
    n_cpu_workers = int(args.jobs) if int(args.jobs) > 0 else _default_cpu_jobs()
    cpu_shards = pack_targets_lpt(cpu_targets, timings, n_cpu_workers)

    cuda_env = os.environ.copy()
    for k in CUDA_EXCLUDED_ENV_KEYS:
        cuda_env[k] = "2"

    cpu_env = os.environ.copy()
    for k in CUDA_EXCLUDED_ENV_KEYS:
        cpu_env[k] = "1"

    print(
        f"[PRE-COMMIT PLAN] cpu_workers={len(cpu_shards)} ({len(cpu_targets)} targets), "
        f"cuda_lane={1 if cuda_targets else 0} ({len(cuda_targets)} targets), "
        f"rust={run_rust}, java={run_java}"
    )

    xml_paths: list[Path] = []
    lane_results: list[StepResult] = []
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        futures: list[concurrent.futures.Future[StepResult]] = []
        max_workers = max(1, len(cpu_shards) + (1 if cuda_targets else 0) + (1 if run_rust else 0) + (1 if run_java else 0))

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            if run_rust:
                futures.append(
                    pool.submit(
                        _run_subprocess,
                        "Rust test suite (cargo test --release)",
                        ["cargo", "test", "--release"],
                        ROOT / "slay_next" / "rust_engine",
                    )
                )
            if run_java:
                futures.append(pool.submit(_run_java_chain, java_cp, java_srcs))
            if cuda_targets:
                cuda_xml = td_path / "cuda.xml"
                xml_paths.append(cuda_xml)
                futures.append(
                    pool.submit(
                        _run_subprocess,
                        f"Python CUDA lane ({len(cuda_targets)} targets)",
                        [PY, "-m", "pytest", "-q", f"--junitxml={cuda_xml}", *cuda_targets],
                        ROOT,
                        env=cuda_env,
                        xml_path=cuda_xml,
                    )
                )
            for idx, shard in enumerate(cpu_shards):
                shard_xml = td_path / f"cpu_{idx}.xml"
                xml_paths.append(shard_xml)
                futures.append(
                    pool.submit(
                        _run_subprocess,
                        f"Python CPU shard {idx} ({len(shard)} targets)",
                        [PY, "-m", "pytest", "-q", f"--junitxml={shard_xml}", *shard],
                        ROOT,
                        env=cpu_env,
                        xml_path=shard_xml,
                    )
                )

            for fut in concurrent.futures.as_completed(futures):
                sr = fut.result()
                lane_results.append(sr)
                tag = "PASS" if sr.ok else "FAIL"
                print(f"  [{tag}] {sr.name}: {sr.elapsed_s:.2f}s (rc={sr.returncode})")

        observed_timings, counts = parse_junit_timings(xml_paths)
        if observed_timings and all(sr.ok for sr in lane_results):
            merged = dict(timings)
            merged.update(observed_timings)
            save_timing_cache(TIMING_CACHE_PATH, merged)

    failed_lanes = [sr for sr in lane_results if not sr.ok]
    total_wall = time.perf_counter() - t_gate_start
    print(
        f"\n[PRE-COMMIT PYTEST] {counts['passed']} passed, {counts['skipped']} skipped, "
        f"{counts['failed']} failed, {counts['errors']} errors (total items={counts['total']})"
    )

    if failed_lanes:
        for sr in failed_lanes:
            print(f"\n--- FAILED LANE: {sr.name} (rc={sr.returncode}) ---", file=sys.stderr)
            if sr.stdout.strip():
                print(sr.stdout[-4000:], file=sys.stderr)
            if sr.stderr.strip():
                print(sr.stderr[-2000:], file=sys.stderr)
        print("\n==================================================", file=sys.stderr)
        print(f"  [RESULT] FAILED ({len(failed_lanes)} lane(s)) in {total_wall:.2f}s", file=sys.stderr)
        print("==================================================", file=sys.stderr)
        return 1

    print("\n==================================================")
    print(f"  [RESULT] ALL CHECKS PASSED in {total_wall:.2f}s!")
    print("==================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
