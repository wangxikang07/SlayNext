"""Gate 1 Microbenchmark: MHA eager vs SDPA eager vs torch.compile + ONNX opset-17 check."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import SIM_VERSION, assert_engine_matches
from slay_next.export.export_onnx import export_unified_onnx
from slay_next.models.factory import AnyUnifiedConfig, build_unified_model, config_from_dict
from slay_next.models.unified_net import StaticGraphInference
from slay_next.models.v2 import UnifiedV2Config


def _make_batch(
    cfg: AnyUnifiedConfig,
    b: int,
    device: torch.device,
    *,
    realistic_sparsity: bool = False,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(1234 + b)
    ti = torch.zeros(b, cfg.n_core, 4, dtype=torch.int64)
    ti[:, 0, 0] = 1
    ti[:, 1, 0] = 2

    cr = torch.zeros(b, cfg.n_cands, 4, dtype=torch.int64) - 1
    cr[:, :, 0] = torch.arange(cfg.n_cands).unsqueeze(0)
    cm = torch.zeros(b, cfg.n_cands, dtype=torch.float32)

    pw_i = torch.zeros(b, cfg.pw_cap, 2, dtype=torch.int64)
    mv_i = torch.zeros(b, cfg.mv_cap, 2, dtype=torch.int64)

    if not realistic_sparsity:
        ti[:, 2:10, 0] = 3
        ti[:, 2:10, 1] = torch.randint(1, 200, (b, 8), generator=g)
        cr[:, :8, 1] = 2
        cr[:, :8, 3] = torch.randint(1, 200, (b, 8), generator=g)
        cm[:, :8] = 1.0
        cm[:, 75] = 1.0
        pw_i[:, 0] = torch.tensor([1, 768])
        mv_i[:, 0] = torch.tensor([12, 1])
        pool_ids = torch.randint(0, 200, (b, cfg.n_pools, cfg.pool_cap), generator=g)
        pool_counts = torch.randint(1, 30, (b, cfg.n_pools), generator=g).float()
    else:
        # Realistic sparse state: core ~ 9/36, ent ~ 19/240, pw ~ 1/32, mv ~ 3/16, cand ~ 6/76 (10% long-tail=24)
        n_hand = torch.randint(4, 7, (b,), generator=g)  # 4..6 (mean 5) -> +2 +2 monsters = ~9/36
        n_mon = torch.randint(1, 4, (b,), generator=g)  # 1..3 (mean 2) at slots 12..14
        pool_ids = torch.zeros(b, cfg.n_pools, cfg.pool_cap, dtype=torch.int64)
        pool_counts = torch.zeros(b, cfg.n_pools, dtype=torch.float32)

        # ~10% long-tail rows with cand=24; remaining rows have 3..5 cands (mean ~4) -> overall mean ~6/76
        if b >= 10:
            n_long = max(1, int(round(0.10 * b)))
            perm_rows = torch.randperm(b, generator=g)
            long_mask = torch.zeros(b, dtype=torch.bool)
            long_mask[perm_rows[:n_long]] = True
        else:
            long_mask = torch.rand(b, generator=g) < 0.10

        for r in range(b):
            nh = int(n_hand[r].item())
            ti[r, 2 : 2 + nh, 0] = 3
            ti[r, 2 : 2 + nh, 1] = torch.randint(1, 200, (nh,), generator=g)
            nm = int(n_mon[r].item())
            ti[r, 12 : 12 + nm, 0] = 4
            ti[r, 12 : 12 + nm, 1] = torch.randint(1, 200, (nm,), generator=g)

            # Pool sizes: 0/1/2 sometimes empty (~2, ~2, ~2), pool 3 ~10, pool 4 ~3 -> sum ~19
            p_sizes = (
                0 if torch.rand((), generator=g).item() < 0.50 else int(torch.randint(2, 7, (1,), generator=g).item()),
                0 if torch.rand((), generator=g).item() < 0.50 else int(torch.randint(2, 7, (1,), generator=g).item()),
                0 if torch.rand((), generator=g).item() < 0.60 else int(torch.randint(2, 8, (1,), generator=g).item()),
                int(torch.randint(8, 13, (1,), generator=g).item()),
                int(torch.randint(2, 5, (1,), generator=g).item()),
            )
            for p_idx, cnt in enumerate(p_sizes):
                if p_idx < cfg.n_pools and cnt > 0:
                    c_eff = min(cnt, cfg.pool_cap)
                    pool_ids[r, p_idx, :c_eff] = torch.randint(1, 200, (c_eff,), generator=g)
                    pool_counts[r, p_idx] = float(c_eff)

            # Powers: ~1/32 (owner=1, vid>0)
            u_pw = torch.rand((), generator=g).item()
            n_pw = 0 if u_pw < 0.10 else (2 if u_pw >= 0.90 else 1)
            for j in range(min(n_pw, cfg.pw_cap)):
                pw_i[r, j, 0] = 1
                pw_i[r, j, 1] = int(torch.randint(1, 200, (1,), generator=g).item())

            # Monster moves: ~3/16 (owner in 12..14, type>0)
            n_mv = int(torch.randint(2, 5, (1,), generator=g).item())
            for j in range(min(n_mv, cfg.mv_cap)):
                mv_i[r, j, 0] = 12 + (j % 3)
                mv_i[r, j, 1] = int(torch.randint(1, 8, (1,), generator=g).item())

            # Candidates: 23 + slot 75 = 24 on long-tail rows, 2..4 + slot 75 = 3..5 (mean 4) otherwise
            n_c_cards = 23 if bool(long_mask[r].item()) else int(torch.randint(2, 5, (1,), generator=g).item())
            cr[r, :n_c_cards, 1] = 2
            cr[r, :n_c_cards, 3] = torch.randint(1, 200, (n_c_cards,), generator=g)
            cm[r, :n_c_cards] = 1.0
            cm[r, 75] = 1.0

    return {
        "tok_ints": ti.to(device),
        "tok_feats": torch.randn(b, cfg.n_core, cfg.tok_feat_dim, generator=g).to(device),
        "pool_ids": pool_ids.to(device),
        "pool_feats": torch.randn(b, cfg.n_pools, cfg.pool_cap, cfg.pool_feat_dim, generator=g).to(device),
        "pool_counts": pool_counts.to(device),
        "cand_refs": cr.to(device),
        "cand_feats": torch.randn(b, cfg.n_cands, cfg.cand_feat_dim, generator=g).to(device),
        "cand_mask": cm.to(device),
        "mode": torch.ones(b, dtype=torch.int64, device=device),
        "decision_type": torch.zeros(b, dtype=torch.int64, device=device),
        "pw_ints": pw_i.to(device),
        "pw_feats": torch.randn(b, cfg.pw_cap, cfg.pw_feat_dim, generator=g).to(device),
        "mv_ints": mv_i.to(device),
        "mv_feats": torch.randn(b, cfg.mv_cap, cfg.mv_feat_dim, generator=g).to(device),
        "priv_feats": torch.randn(b, cfg.priv_dim, generator=g).to(device),
    }


def _bench_one(
    net_or_mod: Any,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    is_train: bool,
    iters: int = 40,
    *,
    is_graph_runner: bool = False,
) -> float:
    amp = device.type == "cuda"

    def _run_step() -> None:
        if is_train:
            net_or_mod.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out = net_or_mod(batch, use_priv=True)
                loss = out["logits"].mean() + out["v_priv"].mean() + out["v_pub"].mean()
            loss.backward()
        elif is_graph_runner:
            _ = net_or_mod(batch, use_priv=False, use_bf16=amp)
        else:
            with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                _ = net_or_mod(batch, use_priv=False)

    for _ in range(10):
        _run_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        _run_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) * 1000.0 / float(iters)


def _measure_peak_vram_gb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**3), 4)


def _build_cfg_dict(args: argparse.Namespace, dim_kw: dict[str, int], *, use_sdpa: bool) -> dict[str, Any]:
    cfg_dict: dict[str, Any] = {"arch_version": args.arch_version, **dim_kw, "use_sdpa": bool(use_sdpa)}
    if args.arch_version == "v2":
        v2_fields = set(UnifiedV2Config.__dataclass_fields__.keys())
        overrides = {
            "d_cand": args.d_cand,
            "d_ff_cand": args.d_ff_cand,
            "n_heads_cand": args.n_heads_cand,
            "pw_mv_mode": args.pw_mv_mode,
        }
        for k, v in overrides.items():
            if v is not None and k in v2_fields:
                cfg_dict[k] = v
    return cfg_dict


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Gate 1: MHA vs SDPA vs torch.compile + StaticGraph benchmark")
    ap.add_argument("--arch-version", default="v1", choices=["v1", "v2"])
    ap.add_argument("--out", default="scratch/overhaul_gates/gate1_ops.json")
    ap.add_argument("--realistic-sparsity", action="store_true")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--d-cand", type=int, default=None)
    ap.add_argument("--d-ff-cand", type=int, default=None)
    ap.add_argument("--n-heads-cand", type=int, default=None)
    ap.add_argument("--pw-mv-mode", type=str, default=None, choices=["cross_attn", "owner_scatter"])
    return ap


def main(argv: list[str] | None = None) -> int:
    assert_engine_matches("bench_unified_ops")
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    iters = max(1, int(args.iters))
    realistic = bool(args.realistic_sparsity)
    infer_bs = (16, 64, 128, 256, 512)
    train_bs = (16, 64, 128, 256, 512, 1024)

    results: dict[str, Any] = {
        "gate": "Gate 1",
        "arch_version": args.arch_version,
        "sim_version": SIM_VERSION,
        "device": str(device),
        "torch_version": torch.__version__,
        "realistic_sparsity": realistic,
        "variants": {},
    }

    dim_kw = (
        {"d_model": 384, "n_heads": 6, "n_layers": 6, "d_ff": 1024}
        if args.arch_version == "v2"
        else {"d_model": 256, "n_heads": 4, "n_layers": 4, "d_ff": 1024}
    )

    for name, use_sdpa in [("mha_eager", False), ("sdpa_eager", True)]:
        cfg = config_from_dict(_build_cfg_dict(args, dim_kw, use_sdpa=use_sdpa))
        net = build_unified_model(cfg).to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        var_res: dict[str, Any] = {"infer_ms": {}, "train_ms": {}}
        for b in infer_bs:
            batch = _make_batch(cfg, b, device, realistic_sparsity=realistic)
            net.eval()
            var_res["infer_ms"][str(b)] = round(_bench_one(net, batch, device, is_train=False, iters=iters), 3)
        for b in train_bs:
            batch = _make_batch(cfg, b, device, realistic_sparsity=realistic)
            net.train()
            var_res["train_ms"][str(b)] = round(_bench_one(net, batch, device, is_train=True, iters=iters), 3)
        var_res["peak_vram_gb"] = _measure_peak_vram_gb(device)
        with tempfile.TemporaryDirectory() as tmp:
            onnx_p = str(Path(tmp) / f"{name}.onnx")
            try:
                diffs = export_unified_onnx(net.eval(), onnx_p, opset=17)
                var_res["onnx_ok"] = True
                var_res["onnx_max_diff"] = max(diffs["max_diff_logits"], diffs["max_diff_value"])
            except Exception as e:
                var_res["onnx_ok"] = False
                var_res["onnx_error"] = repr(e)
        results["variants"][name] = var_res

    # Test StaticGraphInference (buckets=(4,8,16,32,64)) on CUDA
    if device.type == "cuda":
        cfg_sg = config_from_dict(_build_cfg_dict(args, dim_kw, use_sdpa=True))
        net_sg = build_unified_model(cfg_sg).to(device).eval()
        sg_runner = StaticGraphInference(net_sg, device, buckets=(4, 8, 16, 32, 64))
        torch.cuda.reset_peak_memory_stats(device)
        sg_res: dict[str, Any] = {"buckets": [4, 8, 16, 32, 64], "infer_ms": {}}
        for b in (4, 8, 16, 32, 64):
            batch = _make_batch(cfg_sg, b, device, realistic_sparsity=realistic)
            sg_res["infer_ms"][str(b)] = round(
                _bench_one(sg_runner, batch, device, is_train=False, iters=iters, is_graph_runner=True),
                3,
            )
        sg_res["peak_vram_gb"] = _measure_peak_vram_gb(device)
        results["variants"]["static_graph"] = sg_res

    # Test torch.compile cleanly
    try:
        cfg_c = config_from_dict(_build_cfg_dict(args, dim_kw, use_sdpa=True))
        net_c = build_unified_model(cfg_c).to(device)
        if getattr(cfg_c, "arch_version", "v1") == "v2" and hasattr(net_c, "enable_compiled_subgraphs"):
            comp_ok_flag = bool(net_c.enable_compiled_subgraphs(mode="default"))
            comp = net_c
        else:
            comp = torch.compile(net_c)
            comp_ok_flag = True
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        c_res: dict[str, Any] = {
            "infer_ms": {},
            "train_ms": {},
            "compile_ok": comp_ok_flag,
            "infer_compiled_min_b": 128 if args.arch_version == "v2" else 1,
        }
        for b in infer_bs:
            batch = _make_batch(cfg_c, b, device, realistic_sparsity=realistic)
            net_c.eval()
            c_res["infer_ms"][str(b)] = round(_bench_one(comp, batch, device, is_train=False, iters=iters), 3)
        for b in train_bs:
            batch = _make_batch(cfg_c, b, device, realistic_sparsity=realistic)
            net_c.train()
            c_res["train_ms"][str(b)] = round(_bench_one(comp, batch, device, is_train=True, iters=iters), 3)
        c_res["infer_ms_eager_small"] = {str(b): c_res["infer_ms"][str(b)] for b in (16, 64)}
        c_res["infer_ms_128plus"] = {str(b): c_res["infer_ms"][str(b)] for b in (128, 256, 512)}
        c_res["peak_vram_gb"] = _measure_peak_vram_gb(device)
        results["variants"]["sdpa_compile"] = c_res
    except Exception as e:
        results["variants"]["sdpa_compile"] = {
            "compile_ok": False,
            "peak_vram_gb": _measure_peak_vram_gb(device),
            "error": f"{type(e).__name__}: {e}",
        }

    # Decision rule: >= 15% speedup AND ONNX opset-17 max_diff < 1e-4
    mha = results["variants"]["mha_eager"]
    sdpa = results["variants"]["sdpa_eager"]
    base_score = mha["infer_ms"]["64"] + mha["train_ms"]["512"]
    sdpa_score = sdpa["infer_ms"]["64"] + sdpa["train_ms"]["512"]
    sdpa_speedup = base_score / max(1e-6, sdpa_score)
    promote_sdpa = bool(sdpa.get("onnx_ok") and sdpa.get("onnx_max_diff", 1.0) < 1e-4 and sdpa_speedup >= 1.15)
    comp_ok = bool(results["variants"]["sdpa_compile"].get("compile_ok"))
    promote_compile = False
    if comp_ok:
        if args.arch_version == "v2":
            # In v2, small-batch inference uses StaticGraphInference (B<=64) while B>=128 uses compiled subgraphs.
            sg_var = results["variants"].get("static_graph")
            comp_infer_b64 = (
                sg_var["infer_ms"]["64"] if sg_var is not None else results["variants"]["sdpa_compile"]["infer_ms"]["64"]
            )
            comp_score = comp_infer_b64 + results["variants"]["sdpa_compile"]["train_ms"]["512"]
        else:
            comp_score = (
                results["variants"]["sdpa_compile"]["infer_ms"]["64"]
                + results["variants"]["sdpa_compile"]["train_ms"]["512"]
            )
        if base_score / max(1e-6, comp_score) >= 1.15:
            promote_compile = True

    results["sdpa_speedup"] = round(sdpa_speedup, 4)
    results["promote_sdpa_default"] = promote_sdpa
    results["promote_compile_default"] = promote_compile
    results["decision"] = (
        "promote_sdpa" if promote_sdpa else "keep_mha_default_sdpa_opt_in"
    ) + ("+compile" if promote_compile else "")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
