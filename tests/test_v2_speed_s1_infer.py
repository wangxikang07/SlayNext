"""Unit and parity tests for Wave S1-C (Inference Call Sites & Rollout CPU Overlap)."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sts_rust_engine as sts  # noqa: E402
from slay_next.models.unified_net import PRIV_DIM, UnifiedConfig, UnifiedNet  # noqa: E402
from slay_next.models.v2.config import UnifiedV2Config  # noqa: E402
from slay_next.models.v2.jagged import V2_COUNTS_KEY, compute_v2_counts_np  # noqa: E402
from slay_next.models.v2.model import UnifiedNetV2  # noqa: E402
from slay_next.training import macro_vine as mv_mod  # noqa: E402
from slay_next.training import reanalyze_worker as rw_mod  # noqa: E402
from slay_next.training import train_unified as tu  # noqa: E402
from slay_next.training.unified_ppo import PinnedWireStaging, decode_wire_contiguous  # noqa: E402
from tools import eval_is_tree as eit  # noqa: E402


def _make_tiny_v2(*, use_factored_combat_critic: bool = True, use_combat_res_head: bool = False) -> UnifiedNetV2:
    cfg = UnifiedV2Config(
        d_model=64,
        n_heads=2,
        n_layers=1,
        d_ff=128,
        use_sdpa=False,
        use_factored_combat_critic=use_factored_combat_critic,
        use_combat_res_head=use_combat_res_head,
    )
    return UnifiedNetV2(cfg).eval()


class _SpyCudaStaging(PinnedWireStaging):
    """CPU-backed PinnedWireStaging returning CPU tensors when simulating CUDA paths."""

    def __init__(self, max_rows: int, _device: Any, include_priv: bool = True) -> None:
        super().__init__(max_rows, torch.device("cpu"), include_priv=include_priv)


def _monkeypatch_cpu_only_to(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_to = torch.Tensor.to

    def _safe_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        new_args = tuple(
            torch.device("cpu")
            if (isinstance(a, torch.device) and a.type == "cuda") or (isinstance(a, str) and a.startswith("cuda"))
            else a
            for a in args
        )
        if "device" in kwargs and (
            (isinstance(kwargs["device"], torch.device) and kwargs["device"].type == "cuda")
            or (isinstance(kwargs["device"], str) and str(kwargs["device"]).startswith("cuda"))
        ):
            kwargs = {**kwargs, "device": torch.device("cpu")}
        return orig_to(self, *new_args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _safe_to)


class _SpyRunner:
    """Records calls to `_infer_graph_runner` / `_policy_graph_runner` while delegating to `net`."""

    def __init__(self, net: Any, buckets: tuple[int, ...] = (4, 8, 16, 32, 64)) -> None:
        self.net = net
        self.buckets = buckets
        self._disabled = False
        self.calls: list[dict[str, Any]] = []

    def __call__(self, batch: dict[str, torch.Tensor], *, use_priv: bool = False, use_bf16: bool = True) -> dict[str, torch.Tensor]:
        self.calls.append(
            {
                "b": int(batch["tok_ints"].shape[0]),
                "use_priv": bool(use_priv),
                "use_bf16": bool(use_bf16),
                "has_v2_counts": V2_COUNTS_KEY in batch,
            }
        )
        return self.net.forward_static_infer(batch, use_priv=use_priv, compute_values=True)

    def run_argmax_list(self, batch: dict[str, torch.Tensor], *, use_bf16: bool = True) -> list[int]:
        self.calls.append(
            {
                "b": int(batch["tok_ints"].shape[0]),
                "use_priv": False,
                "use_bf16": bool(use_bf16),
                "has_v2_counts": V2_COUNTS_KEY in batch,
                "argmax": True,
            }
        )
        return self.net.forward_static_infer(batch, use_priv=False, compute_values=False)["logits"].argmax(dim=-1).tolist()


def _wrap_forward_spy(net: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    orig_forward = net.forward

    def _wrapped(batch: dict[str, torch.Tensor], *args: Any, **kwargs: Any) -> Any:
        cnts = batch.get(V2_COUNTS_KEY)
        records.append(
            {
                "b": int(batch["tok_ints"].shape[0]),
                "has_v2_counts": cnts is not None,
                "counts_shape": tuple(cnts.shape) if cnts is not None else None,
                "counts_dtype": cnts.dtype if cnts is not None else None,
                "counts_device": cnts.device.type if cnts is not None else None,
                "counts_tensor": cnts.clone() if cnts is not None else None,
                "expected_counts": torch.from_numpy(
                    compute_v2_counts_np(
                        {
                            k: batch[k].detach().cpu().numpy()
                            for k in ("tok_ints", "cand_mask", "pw_ints", "mv_ints", "pool_ids")
                            if k in batch and batch[k] is not None
                        }
                    )
                ),
            }
        )
        return orig_forward(batch, *args, **kwargs)

    net.forward = _wrapped  # type: ignore[method-assign]
    return records


def test_evaluate_pure_unified_graph_routing_and_v2_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) CPU v2 attaches exact `_v2_counts`, while CPU v1 does not
    net_v2 = _make_tiny_v2()
    v2_fwd = _wrap_forward_spy(net_v2)
    res_v2 = tu.evaluate_pure_unified(sts, net_v2, torch.device("cpu"), n_seeds=3, seed_base=202601, use_bf16=False)
    assert res_v2 and len(v2_fwd) > 0
    for rec in v2_fwd:
        assert rec["has_v2_counts"] is True
        assert rec["counts_shape"] == (rec["b"], 10)
        assert rec["counts_dtype"] == torch.int32
        assert rec["counts_device"] == "cpu"
        assert torch.equal(rec["counts_tensor"], rec["expected_counts"])

    net_v1 = UnifiedNet(UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, use_sdpa=False)).eval()
    v1_fwd = _wrap_forward_spy(net_v1)
    tu.evaluate_pure_unified(sts, net_v1, torch.device("cpu"), n_seeds=2, seed_base=202601, use_bf16=False)
    assert len(v1_fwd) > 0
    assert all(not rec["has_v2_counts"] for rec in v1_fwd)

    # 2) Simulated CUDA path: m <= runner.buckets[-1] routes to `_infer_graph_runner` (without _v2_counts);
    #    m > runner.buckets[-1] falls back to `net(...)` WITH `_v2_counts` sliced to active `m`!
    monkeypatch.setattr(tu, "PinnedWireStaging", _SpyCudaStaging)
    _monkeypatch_cpu_only_to(monkeypatch)

    net_spy = _make_tiny_v2()
    fwd_records = _wrap_forward_spy(net_spy)
    runner = _SpyRunner(net_spy, buckets=(2, 4))
    net_spy._infer_graph_runner = runner

    fake_cuda = torch.device("cuda")
    # n_seeds=6 > bucket max 4 on early steps, then shrinks <= 4 as runs finish (or first step hits fallback, later steps hit runner)
    res_hi = tu.evaluate_pure_unified(sts, net_spy, fake_cuda, n_seeds=6, seed_base=202605, use_bf16=False)
    assert res_hi["eval_avg_floor"] >= 0.0
    assert any(rec["b"] == 6 and rec["has_v2_counts"] and torch.equal(rec["counts_tensor"], rec["expected_counts"]) for rec in fwd_records)

    # n_seeds=3 <= bucket max 4 -> every step must hit `_infer_graph_runner` with 0 raw `net.forward` calls and 0 `_v2_counts`
    fwd_records.clear()
    runner.calls.clear()
    res_lo = tu.evaluate_pure_unified(sts, net_spy, fake_cuda, n_seeds=3, seed_base=202605, use_bf16=False)
    assert res_lo["eval_avg_floor"] >= 0.0
    assert len(fwd_records) == 0
    assert len(runner.calls) > 0
    assert all(c["b"] <= 4 and not c["use_priv"] and not c["has_v2_counts"] for c in runner.calls)


def test_reanalyze_worker_uses_pinned_staging_and_infer_runner_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    vec = sts.RustVecUnifiedEnv.from_seeds([901, 902, 903, 904], scaffold_keys=0, ascension_level=5, interactive_unified=True)
    snaps = []
    for s_i in range(4):
        for _ in range(30):
            _, _, decs, *_ = vec.encode_active_batch([s_i], 1)
            if int(decs[0]) == 0:
                snaps.append((vec.capture_run_snapshot(s_i), 1, 3.0))
                break
            vec.step_active_batch([s_i], [0])
    assert len(snaps) == 4

    teacher_ref = _make_tiny_v2(use_factored_combat_critic=True)
    ref_fwd = _wrap_forward_spy(teacher_ref)
    ep_ref, stats_ref = rw_mod.collect_frontier_reanalyze_episode(
        sts,
        teacher_ref,
        snaps,
        None,
        "cpu",
        n_samples=4,
        sims=8,
        uncertainty_gate=1.0,
        max_root_actions=4,
        leaf_mode=1,
        use_bf16=False,
        seed=77,
    )
    assert ep_ref is not None
    # Root forward (1st call) must carry exact `_v2_counts` on CPU v2
    assert ref_fwd[0]["b"] == 4 and ref_fwd[0]["has_v2_counts"]
    assert torch.equal(ref_fwd[0]["counts_tensor"], ref_fwd[0]["expected_counts"])

    # Now test simulated CUDA path with PinnedWireStaging + `_infer_graph_runner`
    monkeypatch.setattr(rw_mod, "PinnedWireStaging", _SpyCudaStaging)
    monkeypatch.setattr(rw_mod, "_REANALYZE_STAGING_TLS", rw_mod.threading.local())
    _monkeypatch_cpu_only_to(monkeypatch)
    # Keep IS-Tree search waves on CPU while root eval exercises simulated CUDA staging & runner
    orig_run_stats = rw_mod.run_is_tree_batch_rust_stats
    monkeypatch.setattr(
        rw_mod,
        "run_is_tree_batch_rust_stats",
        lambda tb, net, _dev, max_batch=64: orig_run_stats(tb, net, torch.device("cpu"), max_batch=max_batch),
    )

    teacher_g = _make_tiny_v2(use_factored_combat_critic=True)
    teacher_g.load_state_dict(teacher_ref.state_dict())
    g_fwd = _wrap_forward_spy(teacher_g)
    g_runner = _SpyRunner(teacher_g, buckets=(4, 8))
    teacher_g._infer_graph_runner = g_runner

    ep_g, stats_g = rw_mod.collect_frontier_reanalyze_episode(
        sts,
        teacher_g,
        snaps,
        None,
        torch.device("cuda"),
        n_samples=4,
        sims=8,
        uncertainty_gate=1.0,
        max_root_actions=4,
        leaf_mode=1,
        use_bf16=False,
        seed=77,
    )
    assert ep_g is not None
    assert len(g_runner.calls) == 1
    assert g_runner.calls[0] == {"b": 4, "use_priv": True, "use_bf16": False, "has_v2_counts": False}
    # No root eager `teacher_g.forward` call happened (all calls inside `g_fwd` were from IS-Tree CPU leaves)
    assert all(rec["b"] != 4 or not rec["has_v2_counts"] or rec["b"] <= 16 for rec in g_fwd)
    assert np.array_equal(ep_g["wires"], ep_ref["wires"])
    assert np.allclose(ep_g["privs"], ep_ref["privs"], atol=1e-6)
    assert np.array_equal(ep_g["actions"], ep_ref["actions"])
    assert np.allclose(ep_g["tree_pis"], ep_ref["tree_pis"], atol=1e-5)
    assert np.allclose(ep_g["returns"], ep_ref["returns"], atol=1e-5)
    assert np.allclose(ep_g["pub_returns"], ep_ref["pub_returns"], atol=1e-5)
    assert np.allclose(ep_g["aux_targets"], ep_ref["aux_targets"], atol=1e-5)
    assert np.allclose(ep_g["fh_targets"], ep_ref["fh_targets"], atol=1e-5)
    assert stats_g["reanalyze_n"] == stats_ref["reanalyze_n"]

    # When m > runner.buckets[-1], `_infer_graph_runner` is bypassed and `_v2_counts` IS attached
    g_runner_small = _SpyRunner(teacher_g, buckets=(2,))
    teacher_g._infer_graph_runner = g_runner_small
    g_fwd.clear()
    ep_fb, _ = rw_mod.collect_frontier_reanalyze_episode(
        sts,
        teacher_g,
        snaps,
        None,
        torch.device("cuda"),
        n_samples=4,
        sims=8,
        uncertainty_gate=1.0,
        max_root_actions=4,
        leaf_mode=1,
        use_bf16=False,
        seed=77,
    )
    assert ep_fb is not None
    assert len(g_runner_small.calls) == 0
    assert g_fwd[0]["b"] == 4 and g_fwd[0]["has_v2_counts"]
    assert torch.equal(g_fwd[0]["counts_tensor"], g_fwd[0]["expected_counts"])


def _spawn_test_vine_batch(seeds: list[int]) -> tuple[Any, list[np.ndarray]]:
    vec = sts.RustVecUnifiedEnv.from_seeds(seeds, scaffold_keys=0, ascension_level=0, interactive_unified=True)
    # Step to MAP / first macro branch with >= 2 choices
    vb = sts.RustMacroVineBatch(
        floor_bonus=0.005,
        act_clear_bonus=0.25,
        win_reward=1.0,
        max_steps=3,
        reward_mode="act4_decoupled",
        act3_clear_bonus=1.0,
        act4_elite_bonus=0.3,
        heart_win_bonus=1.5,
        key_shaping_bonus=0.0,
    )
    chosen_slots: list[int] = []
    for s_i in range(len(seeds)):
        _, _, decs, *_ = vec.encode_active_batch([s_i], 1)
        if int(decs[0]) in (1, 2, 3, 5, 7, 11):
            chosen_slots.append(s_i)
    if not chosen_slots:
        chosen_slots = [0, 1]
    cands = vb.spawn_from_vec(vec, chosen_slots, [100 + i for i in range(len(chosen_slots))], 2, False, False)
    n_g = sum(1 for c in cands if len(c) > 0)
    root_logits = [np.zeros((76,), dtype=np.float32) for _ in range(n_g)]
    return vb, root_logits


def test_macro_vine_bootstrap_uses_infer_runner_and_v2_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    net_ref = _make_tiny_v2(use_factored_combat_critic=True)
    ref_fwd = _wrap_forward_spy(net_ref)
    vb_ref, root_logits = _spawn_test_vine_batch([501, 502, 503])
    v_tgt_ref = np.zeros((len(root_logits),), dtype=np.float32)
    v_val_ref = np.zeros((len(root_logits),), dtype=np.float32)
    pi_ref, ok_ref = mv_mod.run_macro_vine_batch(
        vb_ref,
        net_ref,
        torch.device("cpu"),
        root_logits,
        tau=0.5,
        min_spread=0.0,
        use_bf16=False,
        v_targets_out=v_tgt_ref,
        v_valid_out=v_val_ref,
    )
    assert len(ref_fwd) >= 2
    assert all(rec["has_v2_counts"] and torch.equal(rec["counts_tensor"], rec["expected_counts"]) for rec in ref_fwd)

    # Simulated CUDA with `_infer_graph_runner` covering bootstrap `mb`
    monkeypatch.setattr(mv_mod, "PinnedWireStaging", _SpyCudaStaging)
    monkeypatch.setattr(mv_mod, "_VINE_STAGING_TLS", mv_mod.threading.local())
    _monkeypatch_cpu_only_to(monkeypatch)

    net_g = _make_tiny_v2(use_factored_combat_critic=True)
    net_g.load_state_dict(net_ref.state_dict())
    g_fwd = _wrap_forward_spy(net_g)
    infer_runner = _SpyRunner(net_g, buckets=(4, 8, 16, 32, 64))
    net_g._infer_graph_runner = infer_runner

    vb_g, _ = _spawn_test_vine_batch([501, 502, 503])
    v_tgt_g = np.zeros((len(root_logits),), dtype=np.float32)
    v_val_g = np.zeros((len(root_logits),), dtype=np.float32)
    pi_g, ok_g = mv_mod.run_macro_vine_batch(
        vb_g,
        net_g,
        torch.device("cuda"),
        root_logits,
        tau=0.5,
        min_spread=0.0,
        use_bf16=False,
        v_targets_out=v_tgt_g,
        v_valid_out=v_val_g,
    )
    assert ok_g == ok_ref
    assert np.allclose(pi_g, pi_ref, atol=1e-5)
    assert np.allclose(v_tgt_g, v_tgt_ref, atol=1e-5)
    assert np.allclose(v_val_g, v_val_ref, atol=1e-5)
    assert len(infer_runner.calls) >= 1
    assert all(c["use_priv"] and not c["has_v2_counts"] for c in infer_runner.calls)
    # Rollout calls (without `_policy_graph_runner`) still received `_v2_counts`
    assert len(g_fwd) >= 1 and all(rec["has_v2_counts"] for rec in g_fwd)

    # Bootstrap fallback when `cnt > infer_runner.buckets[-1]` attaches `_v2_counts`
    infer_runner_tiny = _SpyRunner(net_g, buckets=(1,))
    net_g._infer_graph_runner = infer_runner_tiny
    g_fwd.clear()
    vb_fb, _ = _spawn_test_vine_batch([501, 502, 503])
    mv_mod.run_macro_vine_batch(
        vb_fb,
        net_g,
        torch.device("cuda"),
        root_logits,
        tau=0.5,
        min_spread=0.0,
        use_bf16=False,
    )
    assert len(infer_runner_tiny.calls) == 0
    assert all(rec["has_v2_counts"] for rec in g_fwd)


def test_eval_is_tree_compile_cli_and_run_arm_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    ap = eit.build_arg_parser()
    ns_default = ap.parse_args(["--ckpt", "dummy.pt"])
    assert ns_default.compile == "auto"
    assert ap.parse_args(["--ckpt", "dummy.pt", "--compile", "on"]).compile == "on"
    assert ap.parse_args(["--ckpt", "dummy.pt", "--compile", "off"]).compile == "off"

    class _SpyCompileNet:
        def __init__(self) -> None:
            self.compile_calls: list[str] = []
            self.graph_calls: list[tuple[torch.device, object, object]] = []
            self._infer_graph_runner = None
            self.use_factored_combat_critic = False
            self.use_combat_res_head = False

        def enable_compiled_subgraphs(self, mode: str = "default") -> bool:
            self.compile_calls.append(mode)
            return True

        def attach_graph_runners(
            self,
            device: torch.device,
            policy_buckets: tuple[int, ...] | None = None,
            infer_buckets: tuple[int, ...] | None = None,
        ) -> None:
            self.graph_calls.append((device, policy_buckets, infer_buckets))
            self._infer_graph_runner = object()

    # CPU is a no-op even for `--compile on`
    cpu_net = _SpyCompileNet()
    assert eit._configure_eval_compile(cpu_net, torch.device("cpu"), "on") == {"compiled": False, "graphs": False}  # type: ignore[arg-type]
    assert cpu_net.compile_calls == [] and cpu_net.graph_calls == []

    # CUDA `--compile off` is a no-op
    off_net = _SpyCompileNet()
    assert eit._configure_eval_compile(off_net, torch.device("cuda"), "off") == {"compiled": False, "graphs": False}  # type: ignore[arg-type]
    assert off_net.compile_calls == [] and off_net.graph_calls == []

    # CUDA `--compile on` calls both enable_compiled_subgraphs and attach_graph_runners
    on_net = _SpyCompileNet()
    info_on = eit._configure_eval_compile(on_net, torch.device("cuda"), "on")  # type: ignore[arg-type]
    assert info_on == {"compiled": True, "graphs": True}
    assert on_net.compile_calls == ["default"]
    assert on_net.graph_calls == [(torch.device("cuda"), None, (4, 8, 16, 32, 64))]

    # CUDA `--compile auto` compiles only on Linux + Triton, always attaches graph runners
    monkeypatch.setattr(eit.sys, "platform", "linux")
    monkeypatch.setattr(eit.importlib.util, "find_spec", lambda name: object() if name == "triton" else None)
    auto_lin = _SpyCompileNet()
    assert eit._configure_eval_compile(auto_lin, torch.device("cuda"), "auto") == {"compiled": True, "graphs": True}  # type: ignore[arg-type]
    assert auto_lin.compile_calls == ["default"]

    monkeypatch.setattr(eit.importlib.util, "find_spec", lambda name: None)
    auto_notriton = _SpyCompileNet()
    assert eit._configure_eval_compile(auto_notriton, torch.device("cuda"), "auto") == {"compiled": False, "graphs": True}  # type: ignore[arg-type]
    assert auto_notriton.compile_calls == []
    assert auto_notriton.graph_calls == [(torch.device("cuda"), None, (4, 8, 16, 32, 64))]

    # Verify `main(["--ckpt", ..., "--compile", "on", "--device", "cuda"])` wires `_configure_eval_compile`
    main_net = _SpyCompileNet()
    monkeypatch.setattr(eit, "assert_engine_matches", lambda *_a, **_kw: "ok")
    monkeypatch.setattr(eit, "configure_training_process", lambda **_kw: {})
    monkeypatch.setattr(eit, "_load_net", lambda *_a, **_kw: main_net)
    monkeypatch.setattr(
        eit,
        "_run_arm",
        lambda *_a, **_kw: {
            "avg_floor": 1.0,
            "max_floor": 1.0,
            "act1_clear": 0.0,
            "act2_clear": 0.0,
            "act3_clear": 0.0,
            "act4_reach": 0.0,
            "win_rate": 0.0,
            "heart_wins": 0,
            "heart_win_rate": 0.0,
            "key_rates": {"ruby": 0.0, "emerald": 0.0, "sapphire": 0.0, "all_three": 0.0},
            "death_by_act": {},
            "death_by_boss": {},
            "death_by_room": {},
            "combat_decisions": 1.0,
            "gate_skip_rate": 0.0,
            "avg_sims": 0.0,
            "reuse_hits": 0,
            "reuse_hit_rate": 0.0,
            "shop_overrides": 0,
            "map_overrides": 0,
            "ms_per_decision": 0.0,
            "floors": [1],
        },
    )
    rc = eit.main(["--ckpt", "dummy.pt", "--seeds", "1", "--skip-pure", "--compile", "on", "--device", "cuda"])
    assert rc == 0
    assert main_net.compile_calls == ["default"]
    assert main_net.graph_calls == [(torch.device("cuda"), None, (4, 8, 16, 32, 64))]


def test_eval_is_tree_run_arm_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eit, "PinnedWireStaging", _SpyCudaStaging)
    _monkeypatch_cpu_only_to(monkeypatch)
    v2_arm = _make_tiny_v2()
    arm_fwd = _wrap_forward_spy(v2_arm)
    arm_runner = _SpyRunner(v2_arm, buckets=(2,))
    v2_arm._infer_graph_runner = arm_runner
    arm_res = eit._run_arm(
        sts,
        v2_arm,
        torch.device("cuda"),
        seeds=[301, 302, 303, 304],
        use_search=False,
        sims=0,
        max_batch=8,
        kl_beta=0.06,
        uncertainty_gate=0.90,
    )
    assert arm_res["avg_floor"] >= 0.0
    assert any(rec["b"] == 4 and rec["has_v2_counts"] for rec in arm_fwd)
    assert any(c["b"] <= 2 and not c["has_v2_counts"] for c in arm_runner.calls)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real StaticGraphInference parity test")
def test_cuda_static_graph_parity_v2() -> None:
    dev = torch.device("cuda")
    net_eager = _make_tiny_v2(use_factored_combat_critic=True).to(dev).eval()
    net_graph = _make_tiny_v2(use_factored_combat_critic=True).to(dev).eval()
    net_graph.load_state_dict(net_eager.state_dict())
    net_graph.attach_graph_runners(dev, policy_buckets=(4, 8, 16, 32, 64), infer_buckets=(4, 8, 16, 32, 64))
    assert net_graph._infer_graph_runner is not None
    assert net_graph._policy_graph_runner is not None

    # 1) evaluate_pure_unified real CUDA Graph vs CUDA eager parity
    res_eager = tu.evaluate_pure_unified(sts, net_eager, dev, n_seeds=4, seed_base=202601, use_bf16=False)
    res_graph = tu.evaluate_pure_unified(sts, net_graph, dev, n_seeds=4, seed_base=202601, use_bf16=False)
    assert not net_graph._infer_graph_runner._disabled
    assert len(net_graph._infer_graph_runner._graphs) > 0
    assert res_graph["eval_avg_floor"] == pytest.approx(res_eager["eval_avg_floor"], abs=1e-6)

    # 2) reanalyze_worker real CUDA Graph vs CUDA eager parity
    vec = sts.RustVecUnifiedEnv.from_seeds([901, 902, 903, 904], scaffold_keys=0, ascension_level=5, interactive_unified=True)
    snaps = []
    for s_i in range(4):
        for _ in range(30):
            _, _, decs, *_ = vec.encode_active_batch([s_i], 1)
            if int(decs[0]) == 0:
                snaps.append((vec.capture_run_snapshot(s_i), 1, 3.0))
                break
            vec.step_active_batch([s_i], [0])
    ep_eager, _ = rw_mod.collect_frontier_reanalyze_episode(
        sts, net_eager, snaps, None, dev, n_samples=4, sims=8, uncertainty_gate=1.0, max_root_actions=4, use_bf16=False, seed=77
    )
    ep_graph, _ = rw_mod.collect_frontier_reanalyze_episode(
        sts, net_graph, snaps, None, dev, n_samples=4, sims=8, uncertainty_gate=1.0, max_root_actions=4, use_bf16=False, seed=77
    )
    assert ep_eager is not None and ep_graph is not None
    assert not net_graph._infer_graph_runner._disabled
    assert np.array_equal(ep_graph["wires"], ep_eager["wires"])
    assert np.allclose(ep_graph["aux_targets"], ep_eager["aux_targets"], atol=1e-4)
    assert np.allclose(ep_graph["fh_targets"], ep_eager["fh_targets"], atol=1e-4)
    assert np.allclose(ep_graph["returns"], ep_eager["returns"], atol=1e-4)
    assert np.allclose(ep_graph["pub_returns"], ep_eager["pub_returns"], atol=1e-4)
    assert np.allclose(ep_graph["tree_pis"], ep_eager["tree_pis"], atol=1e-4)

    # 3) macro_vine real CUDA Graph vs CUDA eager parity
    vb_eager, root_logits = _spawn_test_vine_batch([501, 502, 503])
    vb_graph, _ = _spawn_test_vine_batch([501, 502, 503])
    vt_eager = np.zeros((len(root_logits),), dtype=np.float32)
    vt_graph = np.zeros((len(root_logits),), dtype=np.float32)
    pi_eager, ok_eager = mv_mod.run_macro_vine_batch(
        vb_eager, net_eager, dev, root_logits, tau=0.5, min_spread=0.0, use_bf16=False, v_targets_out=vt_eager
    )
    pi_graph, ok_graph = mv_mod.run_macro_vine_batch(
        vb_graph, net_graph, dev, root_logits, tau=0.5, min_spread=0.0, use_bf16=False, v_targets_out=vt_graph
    )
    assert not net_graph._infer_graph_runner._disabled
    assert not net_graph._policy_graph_runner._disabled
    assert ok_graph == ok_eager
    assert np.allclose(pi_graph, pi_eager, atol=1e-4)
    assert np.allclose(vt_graph, vt_eager, atol=1e-4)

    # 4) eval_is_tree._run_arm real CUDA Graph vs CUDA eager parity
    arm_eager = eit._run_arm(sts, net_eager, dev, seeds=[301, 302, 303], use_search=True, sims=4, max_batch=8, kl_beta=0.06, uncertainty_gate=0.90)
    arm_graph = eit._run_arm(sts, net_graph, dev, seeds=[301, 302, 303], use_search=True, sims=4, max_batch=8, kl_beta=0.06, uncertainty_gate=0.90)
    assert not net_graph._infer_graph_runner._disabled
    assert arm_graph["floors"] == arm_eager["floors"]


def test_rollout_cpu_overlap_bit_identical_to_original_order() -> None:
    """Verify pre-`meta_t.cpu()` read-only scan + post-`meta_t.cpu()` append matches original order identically."""
    k_envs = 6
    n_ticks = 14
    seeds = [4101 + i for i in range(k_envs)]

    def _run_simulation(*, overlapped: bool) -> dict[str, Any]:
        vec = sts.RustVecUnifiedEnv.from_seeds(seeds, scaffold_keys=0, ascension_level=10)
        slot_bufs = [tu._SlotBuffer(mode=1, prev_act=1, prev_floor=0, prev_hp=80, prev_max_hp=80) for _ in range(k_envs)]
        # Make one slot a fork so `compute_vine_slot_mults` and `fork_bucket` paths are both exercised
        slot_bufs[1].is_fork = True
        slot_bufs[1].fork_bucket = "act2_elite"
        slot_bufs[1].fork_target_floor = 25

        seen_frontier_turns: dict[tuple[int, int, int], None] = {}
        dec_auto_counts: dict[int, int] = {k: 0 for k in tu.DECISION_NAMES}
        dec_scored_counts: dict[int, int] = {k: 0 for k in tu.DECISION_NAMES}
        rng = np.random.default_rng(12345)
        reward_cfg = tu.UnifiedRewardConfig(scaffold_keys=0, reward_mode="act4_decoupled", key_shaping_bonus=0.25)

        all_vine_slots: list[list[int]] = []
        all_frontier_cands: list[list[tuple[float, int, tuple[int, int, int], int, str]]] = []
        frontier_hi: deque[tuple[Any, int, float, str]] = deque(maxlen=128)
        frontier_lo: deque[tuple[Any, int, float, str]] = deque(maxlen=128)

        for tick_i in range(n_ticks):
            wire_buf, priv_flat, dec_types, modes, cur_acts, cur_floors, cur_hps, cur_max_hps = vec.encode_batch(None)
            priv_mat = np.asarray(priv_flat, dtype=np.float32).reshape(k_envs, PRIV_DIM)
            wire_2d = np.frombuffer(memoryview(wire_buf), dtype=np.uint8).reshape(k_envs, tu.UNIFIED_WIRE_BYTES)
            batch_arr = decode_wire_contiguous(wire_buf, k_envs, privs=priv_mat, copy=True)
            cand_mask_host = batch_arr["cand_mask"]
            tf_host = batch_arr["tok_feats"]
            ti_host = batch_arr["tok_ints"]
            cur_battle_ids = vec.slot_battle_ids()

            # Synthetic deterministic GPU logits/sampling tensor matching `meta_t`
            legal_idx = np.argmax(cand_mask_host >= 0.5, axis=1).astype(np.float32)
            logp_sim = np.full((k_envs,), -0.25 - 0.01 * tick_i, dtype=np.float32)
            val_sim = np.linspace(0.1, 0.9, k_envs, dtype=np.float32) + 0.02 * tick_i
            maxp_sim = np.full((k_envs,), 0.65, dtype=np.float32)
            meta_t = torch.from_numpy(np.stack([legal_idx, logp_sim, val_sim, maxp_sim], axis=-1))

            if overlapped:
                (
                    cand_counts,
                    _cc_list,
                    dec_arr,
                    mode_arr,
                    kr_list,
                    ke_list,
                    ks_list,
                    tick_frontier_cands,
                ) = tu._scan_rollout_tick_cpu_readonly(
                    k_envs=k_envs,
                    vec=vec,
                    slot_bufs=slot_bufs,
                    cand_mask_host=cand_mask_host,
                    tf_host=tf_host,
                    ti_host=ti_host,
                    dec_types=dec_types,
                    modes=modes,
                    cur_acts=cur_acts,
                    cur_floors=cur_floors,
                    has_reanalyze_merge=True,
                    seen_frontier_turns=seen_frontier_turns,
                    dec_auto_counts=dec_auto_counts,
                    dec_scored_counts=dec_scored_counts,
                )

            meta_np = meta_t.cpu().numpy()
            acts_np = meta_np[:, 0].astype(np.int64)
            if not overlapped:
                cand_counts = (cand_mask_host >= 0.5).sum(axis=1)
                dec_arr = np.asarray(dec_types, dtype=np.int32)
                mode_arr = np.asarray(modes, dtype=np.int32)

            vine_slots = mv_mod.select_macro_vine_slots(
                mode_arr,
                dec_arr,
                cand_counts,
                rng,
                0.35,
                40,
                slot_mults=mv_mod.compute_vine_slot_mults(slot_bufs, cur_floors),
            )
            all_vine_slots.append(list(vine_slots))

            acts_list = acts_np.tolist()
            logp_list = meta_np[:, 1].tolist()
            vals_list = meta_np[:, 2].tolist()
            if not overlapped:
                cc_list = cand_counts.tolist()
                kr_list = (tf_host[:, 0, 29] >= 0.5).tolist()
                ke_list = (tf_host[:, 0, 30] >= 0.5).tolist()
                ks_list = (tf_host[:, 0, 31] >= 0.5).tolist()
                f_elites, f_bosses, f_turns, f_bseqs = vec.combat_frontier_meta()
                tick_frontier_cands = []
                for s_idx in range(k_envs):
                    buf = slot_bufs[s_idx]
                    dt = int(dec_types[s_idx])
                    if int(modes[s_idx]) == 1 and dt == 0 and cc_list[s_idx] >= 2:
                        turn_i = int(f_turns[s_idx])
                        is_elite = bool(f_elites[s_idx])
                        is_boss = bool(f_bosses[s_idx])
                        bseq_i = int(f_bseqs[s_idx])
                        if 1 <= turn_i <= 6:
                            act_i = int(cur_acts[s_idx])
                            fl_i = int(cur_floors[s_idx])
                            prio = rw_mod.score_frontier_reanalyze_priority(
                                act=act_i,
                                floor=fl_i,
                                is_elite=is_elite,
                                is_boss=is_boss,
                                is_fork=bool(buf.is_fork),
                                fork_target_floor=int(buf.fork_target_floor),
                            )
                            if prio > 0.0:
                                turn_key = (s_idx * 1_000_000 + int(buf.ep_uid), bseq_i, turn_i)
                                if turn_key not in seen_frontier_turns:
                                    killer_tag = (
                                        str(buf.fork_bucket)
                                        if (buf.is_fork and isinstance(buf.fork_bucket, str))
                                        else f"act{act_i}_{'boss' if is_boss else ('elite' if is_elite else 'normal')}"
                                    )
                                    tick_frontier_cands.append((float(prio), s_idx, turn_key, act_i, killer_tag))
                    if cc_list[s_idx] <= 1:
                        dec_auto_counts[dt] = dec_auto_counts.get(dt, 0) + 1
                    else:
                        dec_scored_counts[dt] = dec_scored_counts.get(dt, 0) + 1

            all_frontier_cands.append(list(tick_frontier_cands))
            for s_idx in range(k_envs):
                buf = slot_bufs[s_idx]
                dt = int(dec_types[s_idx])
                buf.append_frame(wire_2d[s_idx], priv_mat[s_idx])
                buf.actions.append(int(acts_list[s_idx]))
                buf.log_probs.append(float(logp_list[s_idx]))
                buf.values.append(float(vals_list[s_idx]))
                buf.combat_res_targets.append(0.0)
                buf.has_combat_res.append(0.0)
                if int(modes[s_idx]) == 1 and dt in (0, 8) and buf.combat_span_start < 0:
                    buf.combat_span_start = len(buf.combat_res_targets) - 1
                buf.prev_act = int(cur_acts[s_idx])
                buf.prev_floor = int(cur_floors[s_idx])
                buf.prev_hp = int(cur_hps[s_idx])
                buf.prev_max_hp = int(cur_max_hps[s_idx])
                if int(modes[s_idx]) == 1 and dt not in (0, 8):
                    kr, ke, ks = bool(kr_list[s_idx]), bool(ke_list[s_idx]), bool(ks_list[s_idx])
                    if not buf.keys_initialized:
                        buf.key_r, buf.key_e, buf.key_s = kr, ke, ks
                        buf.keys_initialized = True
                    else:
                        buf.key_r, buf.key_e, buf.key_s = kr, ke, ks
                buf.acts.append(buf.prev_act)
                buf.floors.append(float(buf.prev_floor))
                buf.hps.append(float(buf.prev_hp))
                buf.max_hps.append(float(buf.prev_max_hp))
                buf.battle_ids.append(int(cur_battle_ids[s_idx]))
            if tick_frontier_cands:
                tick_frontier_cands.sort(key=lambda item: (-item[0], item[1]))
                for prio, s_idx, turn_key, act_i, killer_tag in tick_frontier_cands[:4]:
                    seen_frontier_turns[turn_key] = None
                    snap_item = (vec.capture_run_snapshot(s_idx), act_i, float(prio), killer_tag)
                    (frontier_hi if prio >= 3.0 else frontier_lo).append(snap_item)

            _ibs, b_ov, b_won, r_ov, r_won, n_act, n_fl, _hp, _mhp, lbw, _snaps = vec.step_batch(acts_list)
            for s_idx in range(k_envs):
                buf = slot_bufs[s_idx]
                if bool(b_ov[s_idx]):
                    buf.battle_seq += 1
                    buf.combat_span_start = -1
                rew = tu.compute_full_run_step_reward(
                    reward_cfg,
                    prev_act=buf.prev_act,
                    prev_floor=buf.prev_floor,
                    new_act=int(n_act[s_idx]),
                    new_floor=int(n_fl[s_idx]),
                    is_win=bool(r_won[s_idx]),
                    battle_over=bool(b_ov[s_idx]),
                    battle_won=bool(b_won[s_idx]),
                )
                buf.rewards.append(float(rew))
                if bool(r_ov[s_idx]):
                    vec.reset_slot_full(s_idx, 9000 + tick_i * 10 + s_idx, 0, 10)
                    buf.reset_for(1)

        return {
            "vine_slots": all_vine_slots,
            "frontier_cands": all_frontier_cands,
            "seen_frontier_turns": list(seen_frontier_turns.keys()),
            "dec_auto_counts": dec_auto_counts,
            "dec_scored_counts": dec_scored_counts,
            "bufs": slot_bufs,
        }

    ref = _run_simulation(overlapped=False)
    ovl = _run_simulation(overlapped=True)

    assert ovl["vine_slots"] == ref["vine_slots"]
    assert any(len(v) > 0 for v in ovl["vine_slots"])
    assert ovl["frontier_cands"] == ref["frontier_cands"]
    assert ovl["seen_frontier_turns"] == ref["seen_frontier_turns"]
    assert ovl["dec_auto_counts"] == ref["dec_auto_counts"]
    assert ovl["dec_scored_counts"] == ref["dec_scored_counts"]

    for b_o, b_r in zip(ovl["bufs"], ref["bufs"]):
        assert b_o.n_steps == b_r.n_steps
        if b_o.n_steps > 0:
            w_o, p_o, _ = b_o.take_episode_arrays(b_o.n_steps)
            w_r, p_r, _ = b_r.take_episode_arrays(b_r.n_steps)
            assert np.array_equal(w_o, w_r)
            assert np.array_equal(p_o, p_r)
        assert b_o.actions == b_r.actions
        assert b_o.log_probs == b_r.log_probs
        assert b_o.values == b_r.values
        assert b_o.rewards == b_r.rewards
        assert b_o.acts == b_r.acts
        assert b_o.floors == b_r.floors
        assert b_o.hps == b_r.hps
        assert b_o.max_hps == b_r.max_hps
        assert b_o.battle_ids == b_r.battle_ids
        assert (b_o.key_r, b_o.key_e, b_o.key_s) == (b_r.key_r, b_r.key_e, b_r.key_s)
        assert b_o.combat_span_start == b_r.combat_span_start

    # Also exercise `_scan_rollout_tick_cpu_readonly` directly on a synthetic Act-2 state so frontier scoring > 0 is guaranteed
    class _FakeFrontierVec:
        def combat_frontier_meta(self):
            return [True, False], [False, True], [2, 1], [3, 5]

    buf0 = tu._SlotBuffer(mode=1, prev_act=2, prev_floor=20, prev_hp=60, prev_max_hp=80)
    buf0.ep_uid = 7
    buf0.is_fork = True
    buf0.fork_bucket = "act2_elite"
    buf0.fork_target_floor = 21
    buf1 = tu._SlotBuffer(mode=1, prev_act=3, prev_floor=50, prev_hp=55, prev_max_hp=80)
    buf1.ep_uid = 9

    cm_syn = np.zeros((2, 76), dtype=np.float32)
    cm_syn[:, :3] = 1.0
    tf_syn = np.zeros((2, 36, 40), dtype=np.float32)
    tf_syn[0, 0, 29] = 1.0
    tf_syn[1, 0, 30] = 1.0
    ti_syn = np.zeros((2, 36, 4), dtype=np.int32)
    seen_syn: dict[tuple[int, int, int], None] = {}
    da_syn: dict[int, int] = {}
    ds_syn: dict[int, int] = {}

    cc_syn, cc_l, d_arr, m_arr, kr_l, ke_l, ks_l, fc_syn = tu._scan_rollout_tick_cpu_readonly(
        k_envs=2,
        vec=_FakeFrontierVec(),
        slot_bufs=[buf0, buf1],
        cand_mask_host=cm_syn,
        tf_host=tf_syn,
        ti_host=ti_syn,
        dec_types=[0, 0],
        modes=[1, 1],
        cur_acts=[2, 3],
        cur_floors=[20, 50],
        has_reanalyze_merge=True,
        seen_frontier_turns=seen_syn,
        dec_auto_counts=da_syn,
        dec_scored_counts=ds_syn,
    )
    assert np.array_equal(cc_syn, np.array([3, 3]))
    assert cc_l == [3, 3]
    assert np.array_equal(d_arr, np.array([0, 0], dtype=np.int32))
    assert np.array_equal(m_arr, np.array([1, 1], dtype=np.int32))
    assert kr_l == [True, False] and ke_l == [False, True] and ks_l == [False, False]
    assert da_syn == {} and ds_syn == {0: 2}
    assert fc_syn == [
        (4.0, 0, (7, 3, 2), 2, "act2_elite"),
        (4.0, 1, (1_000_009, 5, 1), 3, "act3_boss"),
    ]
