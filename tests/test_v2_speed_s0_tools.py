"""Unit tests for Wave S0 Track S0-C speed & engineering updates in distill_unified_v2 and bench_unified_ops."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.models.factory import build_unified_model  # noqa: E402
from slay_next.models.v2 import UnifiedV2Config  # noqa: E402
from slay_next.training.muon import HybridMuonAdam  # noqa: E402
from slay_next.training.unified_ppo import UNIFIED_WIRE_BYTES  # noqa: E402
from tools import bench_unified_ops, distill_unified_v2  # noqa: E402


def _tiny_v2_cfg() -> UnifiedV2Config:
    return UnifiedV2Config(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_factored_combat_critic=True,
        use_factored_macro_critic=True,
        use_combat_res_head=False,
        use_asc_film=True,
        use_pw_mv=True,
    )


class _SpyTeacher(torch.nn.Module):
    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.cfg = inner.cfg
        self.compute_aux_calls: list[bool] = []
        self.use_priv_calls: list[bool] = []
        self.hl_detach_calls: list[bool] = []
        self.compile_modes: list[str] = []

    def enable_compiled_subgraphs(self, mode: str = "default", allowed_batch_sizes=None) -> bool:
        self.compile_modes.append(mode)
        return True

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        hl_detach: bool = True,
        use_priv: bool = True,
        compute_aux: bool = True,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor | None]:
        self.compute_aux_calls.append(bool(compute_aux))
        self.use_priv_calls.append(bool(use_priv))
        self.hl_detach_calls.append(bool(hl_detach))
        return self.inner(
            batch,
            hl_detach=hl_detach,
            use_priv=use_priv,
            compute_aux=compute_aux,
            **kwargs,
        )


def test_stage0_compute_aux_false_stacked_d2h_pt_shards_and_compile(tmp_path: Path) -> None:
    torch.manual_seed(11)
    base = build_unified_model(_tiny_v2_cfg()).eval()
    spy = _SpyTeacher(base).eval()

    pt_dir = tmp_path / "shards_pt"
    manifest_pt = distill_unified_v2.collect_teacher_distill_shards(
        spy,
        pt_dir,
        games=2,
        k_envs=2,
        seed=4242,
        ascension=0,
        shard_size=256,
        shard_format="pt",
        device="cpu",
        rollout_temp=0.0,
        max_ep_decisions=24,
        compile_mode="on",
    )
    assert len(spy.compute_aux_calls) > 0
    assert all(flag is False for flag in spy.compute_aux_calls)
    assert all(flag is True for flag in spy.use_priv_calls)
    assert all(flag is True for flag in spy.hl_detach_calls)
    assert spy.compile_modes == ["default"]
    assert manifest_pt["shard_format"] == "pt"
    assert len(manifest_pt["shards"]) >= 1
    first_pt = pt_dir / manifest_pt["shards"][0]["file"]
    assert first_pt.suffix == ".pt"
    raw_pt = torch.load(str(first_pt), map_location="cpu", weights_only=True)
    assert isinstance(raw_pt["wires"], torch.Tensor)
    assert raw_pt["wires"].shape[1] == UNIFIED_WIRE_BYTES

    data_pt, _ = distill_unified_v2.load_distill_shards(pt_dir)

    npz_dir = tmp_path / "shards_npz"
    manifest_npz = distill_unified_v2.collect_teacher_distill_shards(
        base,
        npz_dir,
        games=2,
        k_envs=2,
        seed=4242,
        ascension=0,
        shard_size=256,
        shard_format="npz",
        device="cpu",
        rollout_temp=0.0,
        max_ep_decisions=24,
        compile_mode="off",
    )
    assert manifest_npz["shard_format"] == "npz"
    data_npz, _ = distill_unified_v2.load_distill_shards(npz_dir)

    for k in distill_unified_v2.SHARD_ARRAY_KEYS:
        assert k in data_pt and k in data_npz
        assert data_pt[k].dtype == data_npz[k].dtype
        assert np.array_equal(data_pt[k], data_npz[k])


def test_stage1_tensor_accum_pinned_staging_limits_json_and_s2_passthrough(tmp_path: Path) -> None:
    torch.manual_seed(22)
    teacher = build_unified_model(_tiny_v2_cfg()).eval()
    shard_dir = tmp_path / "shards"
    distill_unified_v2.collect_teacher_distill_shards(
        teacher,
        shard_dir,
        games=4,
        k_envs=2,
        seed=777,
        ascension=0,
        shard_size=256,
        shard_format="pt",
        device="cpu",
        rollout_temp=1.0,
        max_ep_decisions=24,
    )
    data, _ = distill_unified_v2.load_distill_shards(shard_dir)
    n_rows = int(data["wires"].shape[0])
    assert n_rows >= 12

    # 1. _DistillLabelStaging matches un-staged labels exactly
    idx = np.arange(min(10, n_rows), dtype=np.int64)
    lbl_staging = distill_unified_v2._DistillLabelStaging(max_rows=16, device=torch.device("cpu"), shards=data)
    mb_plain, lbl_plain = distill_unified_v2._stage_distill_minibatch(data, idx, torch.device("cpu"), None)
    mb_staged, lbl_staged = distill_unified_v2._stage_distill_minibatch(
        data, idx, torch.device("cpu"), None, label_staging=lbl_staging
    )
    assert set(lbl_plain.keys()) == set(lbl_staged.keys())
    for k in lbl_plain:
        assert torch.allclose(lbl_plain[k], lbl_staged[k])
    assert torch.equal(mb_plain["tok_ints"], mb_staged["tok_ints"])

    # 2. evaluate_distill_v2 tensor accumulation matches single-batch exact computation
    student = build_unified_model(_tiny_v2_cfg()).eval()
    m_full = distill_unified_v2.evaluate_distill_v2(student, data, device="cpu", minibatch=n_rows)
    m_split = distill_unified_v2.evaluate_distill_v2(student, data, device="cpu", minibatch=max(2, n_rows // 3))
    for k in ("pi_kl_c", "pi_kl_m", "v_macro_rmse", "p_win_bce", "dv_hl_ce"):
        assert m_split[k] == pytest.approx(m_full[k], rel=1e-5, abs=1e-5)

    # 3. distill_v2_epoch respects max_steps cleanly
    opt = HybridMuonAdam(student, adam_lr=1e-4, muon_lr=5e-4, min_dim=64, device=torch.device("cpu"))
    ep_m = distill_unified_v2.distill_v2_epoch(
        student,
        opt,
        data,
        device="cpu",
        minibatch=4,
        grad_accum=2,
        max_steps=1,
    )
    assert ep_m["steps"] == 1.0
    assert ep_m["samples"] == 8.0

    # 4. --max-steps, --no-save-ckpt, --json-out in train_distill_v2
    out_ckpt = tmp_path / "should_not_exist.pt"
    json_path = tmp_path / "summary.json"
    res = distill_unified_v2.train_distill_v2(
        shard_dir,
        out_ckpt,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        epochs=4,
        minibatch=4,
        grad_accum=2,
        val_frac=0.25,
        device="cpu",
        use_bf16=False,
        max_steps=2,
        json_out=json_path,
        save_ckpt=False,
    )
    assert not out_ckpt.exists()
    assert res["opt_steps"] == 2
    assert json_path.is_file()
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    for req_k in ("elapsed_s", "dec_per_sec", "peak_vram_gb", "opt_steps", "total_samples", "val_metrics", "model_config"):
        assert req_k in summary
    for m_k in ("pi_kl_c", "pi_kl_m", "v_macro_rmse", "p_win_bce", "dv_hl_ce"):
        assert m_k in summary["val_metrics"]
        assert np.isfinite(summary["val_metrics"][m_k])
    assert summary["opt_steps"] == 2
    assert summary["peak_vram_gb"] == 0.0

    # 5. --max-wall-sec triggers early stop cleanly and still emits valid val_metrics
    json_wall = tmp_path / "summary_wall.json"
    res_wall = distill_unified_v2.train_distill_v2(
        shard_dir,
        out_ckpt,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        epochs=4,
        minibatch=4,
        grad_accum=2,
        val_frac=0.25,
        device="cpu",
        use_bf16=False,
        max_wall_sec=1e-6,
        json_out=json_wall,
        save_ckpt=False,
    )
    assert res_wall["opt_steps"] == 0
    for m_k in ("pi_kl_c", "pi_kl_m", "v_macro_rmse", "p_win_bce", "dv_hl_ce"):
        assert m_k in res_wall["val_metrics"]

    # 6. CLI flags + S2 pass-through (None vs set)
    ap = distill_unified_v2.build_arg_parser()
    args_default = ap.parse_args([])
    assert args_default.compile == "off"
    assert args_default.d_cand is None
    assert args_default.d_ff_cand is None
    assert args_default.n_heads_cand is None
    assert args_default.pw_mv_mode is None
    assert args_default.no_save_ckpt is False
    assert args_default.max_wall_sec == 0.0
    assert args_default.max_steps == 0
    assert args_default.json_out == ""

    args_set = ap.parse_args(
        [
            "--compile",
            "auto",
            "--max-wall-sec",
            "12.5",
            "--max-steps",
            "10",
            "--json-out",
            "out.json",
            "--no-save-ckpt",
            "--d-cand",
            "192",
            "--d-ff-cand",
            "512",
            "--n-heads-cand",
            "4",
            "--pw-mv-mode",
            "owner_scatter",
        ]
    )
    assert args_set.compile == "auto"
    assert args_set.max_wall_sec == 12.5
    assert args_set.max_steps == 10
    assert args_set.json_out == "out.json"
    assert args_set.no_save_ckpt is True
    assert args_set.d_cand == 192
    assert args_set.d_ff_cand == 512
    assert args_set.n_heads_cand == 4
    assert args_set.pw_mv_mode == "owner_scatter"

    # Pass-through works cleanly even before Wave S2 adds those fields to UnifiedV2Config
    net_pt = distill_unified_v2._build_student_v2_model(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        d_cand=192,
        d_ff_cand=512,
        n_heads_cand=4,
        pw_mv_mode="owner_scatter",
        device=torch.device("cpu"),
    )
    assert net_pt.cfg.d_model == 64


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for pinned staging & VRAM telemetry test")
def test_stage1_cuda_pinned_staging_and_vram(tmp_path: Path) -> None:
    torch.manual_seed(33)
    prev_mm = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn = bool(torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        teacher = build_unified_model(_tiny_v2_cfg()).eval()
        shard_dir = tmp_path / "shards_cuda"
        distill_unified_v2.collect_teacher_distill_shards(
            teacher,
            shard_dir,
            games=2,
            k_envs=2,
            seed=888,
            ascension=0,
            shard_size=128,
            shard_format="pt",
            device="cuda",
            max_ep_decisions=24,
            compile_mode="auto",
        )
        assert bool(torch.backends.cuda.matmul.allow_tf32) is False
        json_path = tmp_path / "cuda_summary.json"
        res = distill_unified_v2.train_distill_v2(
            shard_dir,
            tmp_path / "unused.pt",
            d_model=64,
            n_layers=2,
            n_heads=2,
            d_ff=128,
            use_sdpa=True,
            epochs=1,
            minibatch=8,
            grad_accum=1,
            val_frac=0.25,
            device="cuda",
            use_bf16=True,
            max_steps=2,
            json_out=json_path,
            save_ckpt=False,
        )
        assert bool(torch.backends.cuda.matmul.allow_tf32) is False
        assert bool(torch.backends.cudnn.allow_tf32) is False
        assert res["peak_vram_gb"] > 0.0
        assert res["opt_steps"] == 2
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def test_bench_unified_ops_realistic_sparsity_and_cli() -> None:
    cfg = _tiny_v2_cfg()
    b_dense = bench_unified_ops._make_batch(cfg, 16, torch.device("cpu"), realistic_sparsity=False)
    assert float((b_dense["tok_ints"][:, :, 0] != 0).sum(dim=1).float().mean().item()) == pytest.approx(10.0)
    assert float((b_dense["cand_mask"] >= 0.5).sum(dim=1).float().mean().item()) == pytest.approx(9.0)

    b_sp = bench_unified_ops._make_batch(cfg, 200, torch.device("cpu"), realistic_sparsity=True)
    core_cnt = (b_sp["tok_ints"][:, :, 0] != 0).sum(dim=1).float()
    ent_cnt = (b_sp["pool_ids"] != 0).sum(dim=(1, 2)).float()
    pw_cnt = ((b_sp["pw_ints"][:, :, 0] == 1) & (b_sp["pw_ints"][:, :, 1] > 0)).sum(dim=1).float()
    mv_cnt = (
        (b_sp["mv_ints"][:, :, 0] >= 12)
        & (b_sp["mv_ints"][:, :, 0] <= 14)
        & (b_sp["mv_ints"][:, :, 1] > 0)
    ).sum(dim=1).float()
    cand_cnt = (b_sp["cand_mask"] >= 0.5).sum(dim=1).float()

    assert 7.0 <= float(core_cnt.mean().item()) <= 11.0
    assert 13.0 <= float(ent_cnt.mean().item()) <= 25.0
    assert int((b_sp["pool_ids"][:, 0] != 0).sum(dim=1).eq(0).sum().item()) > 0
    assert 0.7 <= float(pw_cnt.mean().item()) <= 1.3
    assert 2.0 <= float(mv_cnt.mean().item()) <= 4.0
    assert 4.5 <= float(cand_cnt.mean().item()) <= 8.0
    n_long = int((cand_cnt == 24.0).sum().item())
    assert 15 <= n_long <= 25

    ap = bench_unified_ops.build_arg_parser()
    args = ap.parse_args(
        [
            "--arch-version",
            "v2",
            "--realistic-sparsity",
            "--d-cand",
            "192",
            "--d-ff-cand",
            "512",
            "--n-heads-cand",
            "4",
            "--pw-mv-mode",
            "owner_scatter",
        ]
    )
    assert args.arch_version == "v2"
    assert args.realistic_sparsity is True
    assert args.d_cand == 192
    assert args.d_ff_cand == 512
    assert args.n_heads_cand == 4
    assert args.pw_mv_mode == "owner_scatter"
