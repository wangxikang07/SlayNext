"""Unit tests for scripts/precommit.py parallel scheduler, CUDA split, LPT packing, and --fast tiering."""
from __future__ import annotations

import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.precommit import (  # noqa: E402
    classify_test_file_cuda_split,
    is_legacy_test_file,
    load_timing_cache,
    pack_targets_lpt,
    save_timing_cache,
    select_fast_tiers,
)


def test_cuda_split_preserves_all_tests_and_handles_helpers_and_conservatism(tmp_path: Path) -> None:
    # 1. Mixed file with exclusive-GPU helper -> transitive taint into caller;
    #    pure CPU test (even mentioning "torch.cuda.is_available" in a string literal) stays in CPU lane
    mixed = tmp_path / "test_mixed_sample.py"
    mixed.write_text(
        "\n".join([
            "import torch",
            "def _helper_gpu():",
            "    return torch.cuda.graph_pool_handle()",
            "def test_cpu_only_alpha():",
            "    s = 'torch.cuda.is_available'",
            "    assert isinstance(s, str) and 1 + 1 == 2",
            "def test_uses_gpu_via_helper():",
            "    assert _helper_gpu() is not None",
            "def test_uses_gpu_direct():",
            "    assert StaticGraphInference is not None",
        ]),
        encoding="utf-8",
    )
    cuda_t, cpu_t = classify_test_file_cuda_split(mixed, tmp_path)
    assert cuda_t == [
        "test_mixed_sample.py::test_uses_gpu_via_helper",
        "test_mixed_sample.py::test_uses_gpu_direct",
    ]
    assert cpu_t == ["test_mixed_sample.py::test_cpu_only_alpha"]

    # 2. Class-based test or module-scoped fixture with exclusive GPU API -> conservatively stays whole file in GPU lane
    cls_file = tmp_path / "test_class_cuda.py"
    cls_file.write_text(
        "\n".join([
            "import torch",
            "class TestGpuSuite:",
            "    def test_a(self):",
            "        assert torch.cuda.graph_pool_handle() is not None",
            "def test_plain_cpu():",
            "    assert True",
        ]),
        encoding="utf-8",
    )
    c_cls, u_cls = classify_test_file_cuda_split(cls_file, tmp_path)
    assert c_cls == ["test_class_cuda.py"]
    assert u_cls == []

    mod_fix = tmp_path / "test_mod_fixture_cuda.py"
    mod_fix.write_text(
        "\n".join([
            "import pytest, torch",
            "@pytest.fixture(scope='module')",
            "def fx():",
            "    return StaticGraphInference",
            "def test_plain_cpu():",
            "    assert True",
        ]),
        encoding="utf-8",
    )
    c_mod, u_mod = classify_test_file_cuda_split(mod_fix, tmp_path)
    assert c_mod == ["test_mod_fixture_cuda.py"]
    assert u_mod == []

    # 3. Pure CPU file -> whole file in CPU lane
    cpu_file = tmp_path / "test_pure_cpu.py"
    cpu_file.write_text("def test_one():\n    assert True\n", encoding="utf-8")
    c_cpu, u_cpu = classify_test_file_cuda_split(cpu_file, tmp_path)
    assert c_cpu == []
    assert u_cpu == ["test_pure_cpu.py"]

    # 4. Real repository parity check across all tests/test_*.py: disjoint & complete + exclusive GPU & CPU routing
    all_cuda: list[str] = []
    all_cpu: list[str] = []
    for p in sorted((ROOT / "tests").glob("test_*.py")):
        c_list, u_list = classify_test_file_cuda_split(p, ROOT)
        assert c_list or u_list, f"{p.name} produced empty target partition"
        assert set(c_list).isdisjoint(set(u_list))
        all_cuda.extend(c_list)
        all_cpu.extend(u_list)
    assert "tests/test_v2_speed_s1_infer.py::test_cuda_static_graph_parity_v2" in all_cuda
    assert "tests/test_v2_speed_s2_model.py::test_s2_packed_vs_dense_cpu_cuda_graphs_and_jagged_fa2" in all_cuda
    assert "tests/test_v2_speed_s2_model.py::test_p2_fused_subgraphs_parity_edge_cases_and_no_recompile" in all_cpu
    assert "tests/test_precommit_runner.py" in all_cpu
    assert "tests/test_engine_copies.py" in all_cpu
    assert "tests/test_v2_speed_s1_data.py" in all_cpu


def test_lpt_packing_conservation_balance_and_timing_cache(tmp_path: Path) -> None:
    targets = ["t0", "t1", "t2", "t3", "t4", "t5"]
    durations = {"t0": 30.0, "t1": 28.0, "t2": 12.0, "t3": 10.0, "t4": 9.0, "t5": 8.0}
    shards = pack_targets_lpt(targets, durations, n_workers=3)
    assert len(shards) == 3
    flattened = [x for s in shards for x in s]
    assert sorted(flattened) == sorted(targets)
    assert len(flattened) == len(targets)
    # Longest items t0, t1, t2 must land in distinct shards -> max shard load <= 38s
    loads = [sum(durations[x] for x in s) for s in shards]
    assert max(loads) <= 38.5

    # Graceful when fewer targets than workers
    shards_small = pack_targets_lpt(["a", "b"], {}, n_workers=6)
    assert len(shards_small) == 2

    # Timing cache roundtrip + corrupted JSON tolerance
    cache_p = tmp_path / "timings.json"
    save_timing_cache(cache_p, {"tests/a.py": 4.25})
    assert load_timing_cache(cache_p) == {"tests/a.py": 4.25}
    cache_p.write_text("{corrupt", encoding="utf-8")
    assert load_timing_cache(cache_p) == {}


def test_fast_mode_change_detection_and_legacy_classifier() -> None:
    # Retired Epoch<=7 / src.training files classified as legacy-only
    for name in ("test_wave6_speed_and_quality.py", "test_fullrun_trainer.py", "test_pure_ppo_updates.py"):
        assert is_legacy_test_file(ROOT / "tests" / name) is True

    # Active / parity / infra files never classified as legacy
    for name in (
        "test_engine_copies.py",
        "test_engine_version.py",
        "test_muon_optimizer.py",
        "test_unified_schema_sync.py",
        "test_doc_constants_sync.py",
        "test_golden_parity.py",
        "test_v2_speed_s2_model.py",
        "test_spirenet_wave1_ppo.py",
        "test_precommit_runner.py",
    ):
        assert is_legacy_test_file(ROOT / "tests" / name) is False

    all_files = sorted((ROOT / "tests").glob("test_*.py"))

    # Case 1: Only active UnifiedNet training edited -> skip Rust, Java, and legacy tests
    plan_active = select_fast_tiers({"slay_next/training/train_unified.py"}, all_files)
    assert plan_active["run_rust"] is False
    assert plan_active["run_java"] is False
    assert plan_active["include_legacy_tests"] is False
    assert len(plan_active["skipped_legacy_tests"]) > 0  # type: ignore[arg-type]

    # Case 2: Schema change -> triggers BOTH Rust and Java
    plan_schema = select_fast_tiers({"schema/unified_schema.json"}, all_files)
    assert plan_schema["run_rust"] is True
    assert plan_schema["run_java"] is True

    # Case 3: Rust change -> triggers Rust only
    plan_rust = select_fast_tiers({"slay_next/rust_engine/src/lib.rs"}, all_files)
    assert plan_rust["run_rust"] is True
    assert plan_rust["run_java"] is False

    # Case 4: Legacy trainer change -> retains all legacy tests
    plan_legacy = select_fast_tiers({"slay_next/training/battle_ppo.py"}, all_files)
    assert plan_legacy["include_legacy_tests"] is True
    assert len(plan_legacy["skipped_legacy_tests"]) == 0  # type: ignore[arg-type]

    # Case 5: git failure (None) -> fail-safe runs everything
    plan_safe = select_fast_tiers(None, all_files)
    assert plan_safe["run_rust"] is True
    assert plan_safe["run_java"] is True
    assert plan_safe["include_legacy_tests"] is True


def test_real_collect_count_conservation_with_cuda_split() -> None:
    """AST conservation check: every split file partitions 100% of its top-level `test_*` functions cleanly."""
    for p in sorted((ROOT / "tests").glob("test_*.py")):
        c_t, u_t = classify_test_file_cuda_split(p, ROOT)
        rel = p.relative_to(ROOT).as_posix()
        if c_t == [rel] and u_t == []:
            continue
        if u_t == [rel] and c_t == []:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        expected_funcs = [
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        ]
        assert expected_funcs, f"{rel} split without top-level test_* functions"
        cuda_names = [t.split("::", 1)[1] for t in c_t]
        cpu_names = [t.split("::", 1)[1] for t in u_t]
        assert len(cuda_names) + len(cpu_names) == len(expected_funcs)
        assert set(cuda_names).isdisjoint(set(cpu_names))
        assert set(cuda_names) | set(cpu_names) == set(expected_funcs)

    reg_c, reg_u = classify_test_file_cuda_split(ROOT / "tests" / "test_phase0_phase1_regressions.py", ROOT)
    assert reg_c == ["tests/test_phase0_phase1_regressions.py::test_cuda_graph_runners_isolated_from_outer_bf16_autocast"]
    assert len(reg_u) == 2
