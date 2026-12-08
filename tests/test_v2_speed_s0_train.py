"""Unit tests for Wave S0-B train_unified compile, kickstart release, and v2 RL recipe."""
from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import MagicMock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.training import train_unified as tu  # noqa: E402


class _DummyCompiledModule:
    def __init__(self, *, compile_ok: bool = True) -> None:
        self.compile_ok = compile_ok
        self.compile_calls: list[tuple[str, tuple[int, ...] | None]] = []
        self.graph_calls: list[tuple[torch.device, object, object]] = []
        self.disabled = 0

    def enable_compiled_subgraphs(
        self,
        mode: str = "default",
        allowed_batch_sizes: tuple[int, ...] | None = None,
    ) -> bool:
        self.compile_calls.append((mode, allowed_batch_sizes))
        return self.compile_ok

    def attach_graph_runners(
        self,
        device: torch.device,
        policy_buckets: tuple[int, ...] | None = None,
        infer_buckets: tuple[int, ...] | None = None,
    ) -> None:
        self.graph_calls.append((device, policy_buckets, infer_buckets))

    def disable_compiled_subgraphs(self) -> None:
        self.disabled += 1


def test_configure_torch_compile_compiles_kickstart_and_aligns_ema_buckets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tu, "enable_compiled_ppo_loss", lambda mode="default": False)
    monkeypatch.setattr(tu, "enable_compiled_orthogonalize", lambda mode="default": False)

    net = _DummyCompiledModule(compile_ok=False)
    ema_net = _DummyCompiledModule(compile_ok=True)
    eval_net = _DummyCompiledModule(compile_ok=True)
    ks_net = _DummyCompiledModule(compile_ok=True)

    info = tu._configure_torch_compile(
        net=net,  # type: ignore[arg-type]
        ema_net=ema_net,  # type: ignore[arg-type]
        mode_arg="on",
        device=torch.device("cuda"),
        allowed_batch_sizes=(128, 192, 512, 1024, 2048),
        eval_net=eval_net,  # type: ignore[arg-type]
        attach_graphs=True,
        kickstart_net=ks_net,  # type: ignore[arg-type]
    )

    assert set(info.keys()) == {
        "active",
        "blocks",
        "ema_blocks",
        "eval_blocks",
        "kickstart_blocks",
        "ppo_loss",
        "muon",
    }
    assert info["blocks"] is False
    assert info["ema_blocks"] is True
    assert info["eval_blocks"] is True
    assert info["kickstart_blocks"] is True
    assert info["active"] is True

    expected_ema_buckets = (256, 512, 1024, 2048)
    assert ema_net.compile_calls == [("default", expected_ema_buckets)]
    assert eval_net.compile_calls == [("default", expected_ema_buckets)]
    assert ks_net.compile_calls == [("default", expected_ema_buckets)]
    assert ks_net.graph_calls == []


def test_configure_torch_compile_kickstart_only_sets_active_and_cpu_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tu, "enable_compiled_ppo_loss", lambda mode="default": False)
    monkeypatch.setattr(tu, "enable_compiled_orthogonalize", lambda mode="default": False)

    net = _DummyCompiledModule(compile_ok=False)
    ks_net = _DummyCompiledModule(compile_ok=True)

    cuda_info = tu._configure_torch_compile(
        net=net,  # type: ignore[arg-type]
        ema_net=None,
        mode_arg="on",
        device=torch.device("cuda"),
        allowed_batch_sizes=(128, 192, 256, 512, 1024),
        eval_net=None,
        attach_graphs=False,
        kickstart_net=ks_net,  # type: ignore[arg-type]
    )
    assert cuda_info["kickstart_blocks"] is True
    assert cuda_info["active"] is True
    assert ks_net.compile_calls == [("default", (256, 512, 1024))]

    ks_cpu = _DummyCompiledModule(compile_ok=True)
    cpu_info = tu._configure_torch_compile(
        net=net,  # type: ignore[arg-type]
        ema_net=None,
        mode_arg="on",
        device=torch.device("cpu"),
        allowed_batch_sizes=(128, 256, 512),
        eval_net=None,
        attach_graphs=False,
        kickstart_net=ks_cpu,  # type: ignore[arg-type]
    )
    assert cpu_info["kickstart_blocks"] is False
    assert cpu_info["active"] is False
    assert ks_cpu.compile_calls == []


def test_v2_rl_recipe_loads_save_every_20_and_validates() -> None:
    recipe_path = ROOT / "configs" / "recipes" / "epoch16_waveC_v2_rl.json"
    ap = tu.build_arg_parser()
    args, info = tu.load_and_apply_recipe(ap, ["--recipe", str(recipe_path)])
    assert len(info["recipe_sha256"]) == 64
    assert args.save_every == 20
    assert tu.validate_train_args(args) == []

    ap_ovr = tu.build_arg_parser()
    args_ovr, _ = tu.load_and_apply_recipe(ap_ovr, ["--recipe", str(recipe_path), "--save-every", "5"])
    assert args_ovr.save_every == 5


def test_maybe_release_kickstart_anneals_and_frees_on_expiry(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gc_mock = MagicMock()
    empty_cache_mock = MagicMock()
    monkeypatch.setattr(tu.gc, "collect", gc_mock)
    monkeypatch.setattr(tu.torch.cuda, "empty_cache", empty_cache_mock)

    teacher = _DummyCompiledModule(compile_ok=True)
    holder: dict[str, object | None] = {"net": teacher}

    def _clear_ref() -> None:
        holder["net"] = None

    # Active phase: frac < ks_until -> linearly annealed, not freed
    ks_out, coef_out = tu._maybe_release_kickstart(
        holder["net"],  # type: ignore[arg-type]
        frac=0.125,
        ks_until=0.25,
        ks_coef=0.10,
        step_idx=10,
        device=torch.device("cuda"),
        clear_owner_ref=_clear_ref,
    )
    assert ks_out is teacher
    assert coef_out == pytest.approx(0.05)
    assert teacher.disabled == 0
    assert gc_mock.call_count == 0
    assert empty_cache_mock.call_count == 0
    assert capsys.readouterr().out == ""

    # Expiry on CUDA: disables compiled subgraphs, clears ref, gc.collect + empty_cache + log
    ks_out, coef_out = tu._maybe_release_kickstart(
        holder["net"],  # type: ignore[arg-type]
        frac=0.25,
        ks_until=0.25,
        ks_coef=0.10,
        step_idx=42,
        device=torch.device("cuda"),
        clear_owner_ref=_clear_ref,
    )
    assert ks_out is None
    assert holder["net"] is None
    assert coef_out == 0.0
    assert teacher.disabled == 1
    assert gc_mock.call_count == 1
    assert empty_cache_mock.call_count == 1
    out_txt = capsys.readouterr().out
    assert "[KICKSTART] Freed teacher model after frac=0.250 >= until_frac=0.250 (step=42)" in out_txt

    # Already freed: no-op
    ks_out2, coef_out2 = tu._maybe_release_kickstart(
        ks_out,  # type: ignore[arg-type]
        frac=0.50,
        ks_until=0.25,
        ks_coef=0.10,
        step_idx=43,
        device=torch.device("cuda"),
        clear_owner_ref=_clear_ref,
    )
    assert ks_out2 is None
    assert coef_out2 == 0.0
    assert gc_mock.call_count == 1
    assert empty_cache_mock.call_count == 1
    assert capsys.readouterr().out == ""

    # CPU expiry: gc.collect runs, cuda.empty_cache does NOT run
    cpu_teacher = _DummyCompiledModule(compile_ok=True)
    ks_cpu, coef_cpu = tu._maybe_release_kickstart(
        cpu_teacher,  # type: ignore[arg-type]
        frac=0.30,
        ks_until=0.25,
        ks_coef=0.10,
        step_idx=50,
        device=torch.device("cpu"),
    )
    assert ks_cpu is None
    assert coef_cpu == 0.0
    assert gc_mock.call_count == 2
    assert empty_cache_mock.call_count == 1
    assert "[KICKSTART] Freed teacher model after frac=0.300 >= until_frac=0.250 (step=50)" in capsys.readouterr().out
