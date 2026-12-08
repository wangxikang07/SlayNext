"""Targeted regression tests for Phase 0-1 bugs found & fixed during review."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.models.unified_net import (
    PolicyArgmaxGraphInference,
    StaticGraphInference,
    UnifiedConfig,
    UnifiedNet,
)
from slay_next.training.unified_ppo import (
    _fill_horizon12_fh_span,
    compute_fight_spans,
)


def _make_sample_batch(b: int, decision: int, device: torch.device, seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    tok_ints = torch.zeros((b, 36, 4), dtype=torch.int32)
    tok_ints[:, 0, 0] = 1
    tok_ints[:, 0, 1] = 1
    tok_ints[:, 1, 0] = 2
    tok_ints[:, 1, 1] = 2
    tok_ints[:, 12, 0] = 4
    tok_ints[:, 12, 1] = 610
    tok_ints[:, 2, 0] = 3
    tok_ints[:, 2, 1] = 2
    tok_feats = torch.rand((b, 36, 32), generator=g, dtype=torch.float32) * 0.25
    tok_feats[:, 12, 1] = 0.5
    tok_feats[:, 12, 19] = 1.0
    pool_ids = torch.zeros((b, 5, 48), dtype=torch.int32)
    pool_ids[:, 0, :3] = torch.tensor([2, 3, 4], dtype=torch.int32)
    pool_feats = torch.zeros((b, 5, 48, 4), dtype=torch.float32)
    pool_counts = torch.zeros((b, 5), dtype=torch.float32)
    pool_counts[:, 0] = 3.0
    cand_refs = torch.full((b, 76, 4), -1, dtype=torch.int32)
    cand_refs[:, 0] = torch.tensor([0, 2, 12, 2], dtype=torch.int32)
    cand_refs[:, 1] = torch.tensor([1, -1, -1, 730], dtype=torch.int32)
    cand_feats = torch.rand((b, 76, 16), generator=g, dtype=torch.float32) * 0.1
    cand_mask = torch.zeros((b, 76), dtype=torch.float32)
    cand_mask[:, :2] = 1.0
    priv_feats = torch.randn((b, 48), generator=g, dtype=torch.float32) * 0.1
    return {
        "tok_ints": tok_ints.to(device),
        "tok_feats": tok_feats.to(device),
        "pool_ids": pool_ids.to(device),
        "pool_feats": pool_feats.to(device),
        "pool_counts": pool_counts.to(device),
        "cand_refs": cand_refs.to(device),
        "cand_feats": cand_feats.to(device),
        "cand_mask": cand_mask.to(device),
        "mode": torch.ones((b,), dtype=torch.int32, device=device),
        "decision_type": torch.full((b,), int(decision), dtype=torch.int32, device=device),
        "priv_feats": priv_feats.to(device),
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph autocast isolation test")
def test_cuda_graph_runners_isolated_from_outer_bf16_autocast() -> None:
    """Capturing SGI/PAGI inside an outer `autocast(cache_enabled=True)` must not leave dangling weight pointers."""
    torch.manual_seed(17)
    dev = torch.device("cuda")
    cfg = UnifiedConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        use_sdpa=True,
        use_proto_pool=True,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_asc_film=True,
        use_combat_res_head=True,
        fh_mode="horizon12",
        fh_horizon=12,
        fh_dims=5,
    )
    net = UnifiedNet(cfg).to(dev).eval()
    pool = torch.cuda.graph_pool_handle()
    cap_s = torch.cuda.Stream(device=dev)
    sgi = StaticGraphInference(net, dev, buckets=(4, 8, 16), graph_pool=pool, cap_stream=cap_s)
    pagi = PolicyArgmaxGraphInference(net, dev, buckets=(4, 8, 16), graph_pool=pool, cap_stream=cap_s)

    b0 = _make_sample_batch(8, decision=10, device=dev, seed=1)
    b1 = _make_sample_batch(8, decision=1, device=dev, seed=2)
    b16 = _make_sample_batch(16, decision=0, device=dev, seed=3)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out0 = sgi(b0, use_priv=True, use_bf16=True)
        act0 = pagi(b0, use_bf16=True)
    assert not sgi._disabled, "SGI capture unexpectedly failed and disabled CUDA graphs"
    assert not pagi._disabled, "PAGI capture unexpectedly failed and disabled CUDA graphs"
    assert torch.isfinite(out0["logits"]).all()
    assert int(act0.shape[0]) == 8

    # Churn allocator memory + capture bucket=16 (sharing the same graph pool) inside another outer autocast.
    churn = [torch.randn((256, 256), device=dev, dtype=torch.bfloat16) for _ in range(16)]
    del churn
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out16 = sgi(b16, use_priv=False, use_bf16=True)
    assert torch.isfinite(out16["logits"]).all()

    # Replay bucket=8 after outer autocast exit and shared-pool bucket=16 capture.
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out1 = sgi(b1, use_priv=True, use_bf16=True)
        act1 = pagi(b1, use_bf16=True)
        ref1 = net.forward_static_infer(b1, use_priv=True, compute_values=True)

    for k in ("logits", "value", "v_priv", "v_pub", "v_tactical", "v_res"):
        assert out1[k] is not None and torch.isfinite(out1[k]).all(), f"{k} became non-finite on CUDA Graph replay"
    assert torch.allclose(out1["logits"].float(), ref1["logits"].float(), atol=5e-2, rtol=1e-2)
    assert torch.equal(act1, ref1["logits"].argmax(dim=-1))


def test_horizon12_span_guards_zero_max_hp() -> None:
    """Zero max_hp in edge/synthetic frames must not produce inf/NaN future labels."""
    fh_t = np.zeros((3, 5), dtype=np.float32)
    fh_m = np.zeros((3, 5), dtype=np.float32)
    m_active = np.array([[True], [True], [True]], dtype=bool)
    m_vids = np.array([[610], [610], [610]], dtype=np.int64)
    _fill_horizon12_fh_span(
        fh_t,
        fh_m,
        s=0,
        e=3,
        horizon=12,
        span_rews=np.array([0.0, 0.1, 0.2], dtype=np.float32),
        next_v=0.8,
        vals=np.array([0.5, 0.6, 0.7], dtype=np.float32),
        hps=np.array([50.0, 48.0, 48.0], dtype=np.float32),
        max_hps=np.array([0.0, 0.0, 80.0], dtype=np.float32),
        end_hp=48.0,
        f_won=1.0,
        combat_gamma=1.0,
        enemy_hp=np.array([20.0, 12.0, 4.0], dtype=np.float32),
        n_alive=np.array([1, 1, 1], dtype=np.int64),
        m_active=m_active,
        m_vids=m_vids,
    )
    assert np.all(np.isfinite(fh_t))
    assert np.all(fh_m == 1.0)
    # Empty / malformed battle_ids check
    assert compute_fight_spans(np.array([1, 2, 5], dtype=np.int32), battle_ids=[0, 0, 0]) == []


def test_train_unified_grow_with_horizon12_and_schedule_by_wall_resume(tmp_path: Path) -> None:
    """Verify `--grow-schedule` with `horizon12` (`fh_opt`) and `--schedule-by-wall` `init_frac=0` on `--resume`."""
    ckpt_dir = tmp_path / "run_grow"
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")

    # 1) Start at d=64 L=2 with horizon12 and immediately grow to d=128 L=3 at frac=0.0.
    cmd1 = [
        sys.executable,
        "-m",
        "slay_next.training.train_unified",
        "--device",
        "cpu",
        "--compile",
        "off",
        "--cuda-graphs",
        "off",
        "--d-model",
        "64",
        "--n-layers",
        "2",
        "--n-heads",
        "2",
        "--d-ff",
        "128",
        "--fh-mode",
        "horizon12",
        "--fh-horizon",
        "12",
        "--grow-schedule",
        "0.0:128x3x4x512",
        "--combat-practice-frac",
        "0.0",
        "--preflight-surfaces",
        "off",
        "--games",
        "2",
        "--k-envs",
        "4",
        "--target-decisions",
        "32",
        "--minibatch",
        "16",
        "--grad-accum",
        "1",
        "--epochs",
        "1",
        "--eval-seeds",
        "1",
        "--eval-every",
        "9999",
        "--pool-every",
        "9999",
        "--save-every",
        "1",
        "--ckpt-dir",
        str(ckpt_dir),
    ]
    res1 = subprocess.run(cmd1, cwd=str(ROOT), env=env, capture_output=True, text=True)
    assert res1.returncode == 0, f"train1 failed:\n{res1.stdout}\n{res1.stderr}"
    assert "[GROW][" in res1.stdout
    assert "d=128 L=3" in res1.stdout

    latest = ckpt_dir / "latest_unified.pt"
    assert latest.exists()
    blob = torch.load(str(latest), map_location="cpu", weights_only=False)
    assert blob["model_config"]["d_model"] == 128
    assert blob["model_config"]["n_layers"] == 3
    assert blob["model_config"]["fh_mode"] == "horizon12"
    assert blob.get("fh_optimizer") is not None

    # Inject a large `full_runs_done` to simulate resuming an epoch12 checkpoint (~350k games)
    # with `--games 100 --schedule-by-wall --max-wall-sec 10 --batch-stage-schedule 0.5:2`.
    # `init_frac` must start at 0.0 so step 1 runs with `bm=1` (NOT `bm=2`).
    blob["full_runs_done"] = 400000
    blob["games_done"] = 800000
    resumed_seed_ckpt = tmp_path / "resumed_high_games.pt"
    torch.save(blob, str(resumed_seed_ckpt))

    ckpt_dir2 = tmp_path / "run_resume_wall"
    cmd2 = [
        sys.executable,
        "-m",
        "slay_next.training.train_unified",
        "--resume",
        str(resumed_seed_ckpt),
        "--device",
        "cpu",
        "--compile",
        "off",
        "--cuda-graphs",
        "off",
        "--fh-mode",
        "horizon12",
        "--fh-horizon",
        "12",
        "--preflight-surfaces",
        "off",
        "--combat-practice-frac",
        "0.0",
        "--games",
        "500000",
        "--max-wall-sec",
        "10.0",
        "--schedule-by-wall",
        "--batch-stage-schedule",
        "0.5:2",
        "--k-envs",
        "4",
        "--target-decisions",
        "32",
        "--minibatch",
        "16",
        "--grad-accum",
        "1",
        "--epochs",
        "1",
        "--eval-seeds",
        "1",
        "--eval-every",
        "9999",
        "--pool-every",
        "9999",
        "--save-every",
        "1",
        "--ckpt-dir",
        str(ckpt_dir2),
    ]
    res2 = subprocess.run(cmd2, cwd=str(ROOT), env=env, capture_output=True, text=True)
    assert res2.returncode == 0, f"train2 failed:\n{res2.stdout}\n{res2.stderr}"
    train_lines = [ln for ln in res2.stdout.splitlines() if ln.startswith("[UNIFIED][step=")]
    assert train_lines, f"No training step logged:\n{res2.stdout}"
    assert " bm=1 " in train_lines[0], f"Expected initial bm=1 under --schedule-by-wall, got: {train_lines[0]}"
