"""Wave S2 Track S2-A tests: decoupled d_cand, owner_scatter pw/mv, Muon split, CUDA Graphs, FA2 & ONNX parity."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_onnx_contract import UNIFIED_PUBLIC_INPUT_SPECS, check_unified_onnx_contract  # noqa: E402
from slay_next.engine_version import SIM_VERSION  # noqa: E402
from slay_next.export.export_onnx import UNIFIED_INPUT_NAMES, export_unified_onnx  # noqa: E402
from slay_next.models.factory import build_unified_model, config_from_dict, load_unified_checkpoint  # noqa: E402
from slay_next.models.v1.compat import load_unified_state_dict_compat  # noqa: E402
from slay_next.models.v1.runners import PolicyArgmaxGraphInference, StaticGraphInference  # noqa: E402
from slay_next.models.v2 import UnifiedNetV2, UnifiedV2Config  # noqa: E402
from slay_next.models.v2.blocks import _probe_flash_attn_jagged  # noqa: E402
from slay_next.models.v2.jagged import V2_COUNTS_KEY, compute_v2_counts_np  # noqa: E402
from slay_next.training.muon import HybridMuonAdam, select_muon_params  # noqa: E402
from tests.test_unified_net_v2 import _make_rich_batch, _wake_residual_gates  # noqa: E402


def _make_s2_cfgs() -> list[tuple[str, UnifiedV2Config]]:
    return [
        (
            "384x6_dcand192",
            UnifiedV2Config(
                d_model=384,
                n_layers=6,
                n_heads=6,
                d_ff=1024,
                d_cand=192,
                n_heads_cand=3,
                d_ff_cand=384,
                pw_mv_mode="owner_scatter",
                use_sdpa=True,
                use_future_head=True,
                use_pw_mv=True,
            ),
        ),
        (
            "256x4_scout_dcand128",
            UnifiedV2Config(
                d_model=256,
                n_layers=4,
                n_heads=4,
                d_ff=768,
                d_cand=128,
                n_heads_cand=2,
                d_ff_cand=256,
                pw_mv_mode="owner_scatter",
                use_sdpa=True,
                use_future_head=True,
                use_pw_mv=True,
            ),
        ),
    ]


def _wake_s2_gates(net: torch.nn.Module, std: float = 0.05) -> None:
    _wake_residual_gates(net, std=std)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if not p.requires_grad:
                continue
            if ("bind_pw_mlp.2" in name or "move_mlp.2" in name) and float(p.abs().max().item()) == 0.0:
                p.normal_(0.0, std)


def _attach_v2_counts(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    np_view = {k: v.detach().cpu().numpy() for k, v in batch.items() if isinstance(v, torch.Tensor)}
    batch[V2_COUNTS_KEY] = torch.from_numpy(compute_v2_counts_np(np_view))
    return batch


def _make_s2_batch(
    batch_size: int,
    *,
    seed: int = 123,
    device: torch.device | str = "cpu",
    n_core_active: int = 18,
    n_pool_items: int = 28,
    n_cands_active: int = 12,
    empty_pool_rows: tuple[int, ...] = (0,),
) -> dict[str, torch.Tensor]:
    dts = [0 if i % 2 == 0 else (1 if i % 4 == 1 else 5) for i in range(batch_size)]
    modes = [1 if i % 3 != 0 else 0 for i in range(batch_size)]
    b = _make_rich_batch(
        batch_size,
        decision_types=dts,
        modes=modes,
        n_core_active=n_core_active,
        n_pool_items=n_pool_items,
        n_cands_active=n_cands_active,
        empty_pool_rows=empty_pool_rows,
        seed=seed,
        device=device,
    )
    # Add multiple powers and moves targeting the same owner slots to test BMM scatter accumulation.
    b["pw_ints"][:, 2] = torch.tensor([1, 769], dtype=torch.int64, device=b["pw_ints"].device)
    b["pw_ints"][:, 3] = torch.tensor([12, 771], dtype=torch.int64, device=b["pw_ints"].device)
    b["pw_feats"][:, 2:4] = 0.65
    b["mv_ints"][:, 2] = torch.tensor([12, 3], dtype=torch.int64, device=b["mv_ints"].device)
    b["mv_feats"][:, 2] = 0.45
    return b


def test_s2_config_defaults_validation_and_backward_compat(tmp_path: Path) -> None:
    cfg_def = UnifiedV2Config()
    assert cfg_def.d_cand is None
    assert cfg_def.d_ff_cand is None
    assert cfg_def.n_heads_cand is None
    assert cfg_def.pw_mv_mode == "cross_attn"
    assert cfg_def.eff_d_cand == cfg_def.d_model == 384
    assert cfg_def.eff_d_ff_cand == cfg_def.d_ff == 1024
    assert cfg_def.eff_n_heads_cand == cfg_def.n_heads == 6

    cfg_norm = UnifiedV2Config(pw_mv_mode="  OWNER_SCATTER  ")
    assert cfg_norm.pw_mv_mode == "owner_scatter"
    cfg_empty = UnifiedV2Config(pw_mv_mode="")
    assert cfg_empty.pw_mv_mode == "cross_attn"

    with pytest.raises(ValueError, match="pw_mv_mode"):
        UnifiedV2Config(pw_mv_mode="bad_mode")
    with pytest.raises(ValueError, match="divisible"):
        UnifiedV2Config(d_model=384, n_heads=6, d_cand=192, n_heads_cand=5)
    with pytest.raises(ValueError, match="divisible"):
        UnifiedV2Config(d_model=256, n_heads=4, d_cand=128, n_heads_cand=3)
    with pytest.raises(ValueError):
        UnifiedV2Config(d_cand=0)
    with pytest.raises(ValueError):
        UnifiedV2Config(d_ff_cand=-8)
    with pytest.raises(ValueError):
        UnifiedV2Config(n_heads_cand=0)

    # Default UnifiedV2Config() produces identical state_dict keys to explicit equal settings without extra layers
    cfg_a = UnifiedV2Config(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False)
    cfg_b = UnifiedV2Config(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        d_cand=64,
        d_ff_cand=128,
        n_heads_cand=2,
        pw_mv_mode="cross_attn",
        use_sdpa=False,
    )
    net_a = UnifiedNetV2(cfg_a).eval()
    net_b = UnifiedNetV2(cfg_b).eval()
    assert list(net_a.state_dict().keys()) == list(net_b.state_dict().keys())
    assert "cand_head.cand_content_proj.weight" not in net_a.state_dict()
    assert "encoder.cross_attn_b.norm_q.weight" in net_a.state_dict()

    # Old checkpoint without S2 fields loads cleanly with 0 missing keys
    old_cfg_dict = cfg_a.to_dict()
    for k in ("d_cand", "d_ff_cand", "n_heads_cand", "pw_mv_mode"):
        old_cfg_dict.pop(k, None)
    ckpt_old = tmp_path / "legacy_v2.pt"
    torch.save(
        {
            "sim_version": SIM_VERSION,
            "model_config": old_cfg_dict,
            "model_state_dict": net_a.state_dict(),
            "ema": net_a.state_dict(),
        },
        str(ckpt_old),
    )
    reloaded, _ = load_unified_checkpoint(ckpt_old, device="cpu", prefer_ema=True)
    assert isinstance(reloaded, UnifiedNetV2)
    assert reloaded.cfg.pw_mv_mode == "cross_attn"
    assert reloaded.cfg.d_cand is None
    assert load_unified_state_dict_compat(reloaded, net_a.state_dict()) == []

    batch = _make_s2_batch(4, seed=11)
    with torch.inference_mode():
        o_orig = net_a(batch, hl_detach=True, use_priv=True, compute_aux=False)
        o_re = reloaded(batch, hl_detach=True, use_priv=True, compute_aux=False)
    assert torch.allclose(o_orig["logits"], o_re["logits"], atol=1e-6)
    assert torch.allclose(o_orig["v_pub"], o_re["v_pub"], atol=1e-6)

    # S2 config_from_dict round-trip
    for _label, cfg_s2 in _make_s2_cfgs():
        rt = config_from_dict(cfg_s2.to_dict())
        assert isinstance(rt, UnifiedV2Config)
        assert rt.eff_d_cand == cfg_s2.eff_d_cand
        assert rt.eff_d_ff_cand == cfg_s2.eff_d_ff_cand
        assert rt.eff_n_heads_cand == cfg_s2.eff_n_heads_cand
        assert rt.pw_mv_mode == "owner_scatter"


@pytest.mark.parametrize("label,cfg_s2", _make_s2_cfgs())
def test_s2_owner_scatter_zero_init_parity_and_step0_gradients(label: str, cfg_s2: UnifiedV2Config) -> None:
    torch.manual_seed(202 + cfg_s2.d_model)
    cfg_no_pw = UnifiedV2Config(**{**cfg_s2.to_dict(), "use_pw_mv": False, "use_sdpa": False})
    cfg_sc = UnifiedV2Config(**{**cfg_s2.to_dict(), "use_pw_mv": True, "use_sdpa": False})

    net_no_pw = build_unified_model(cfg_no_pw).eval()
    net_sc = build_unified_model(cfg_sc).eval()
    assert net_sc.encoder.cross_attn_b is None
    assert net_sc.encoder.pw_norm is None
    assert net_sc.encoder.mv_norm is None
    assert net_sc.bind_pw_out is net_sc.encoder.bind_pw_mlp[2]
    assert net_sc.move_out is net_sc.encoder.move_mlp[2]
    assert float(net_sc.encoder.bind_pw_mlp[2].weight.abs().max().item()) == 0.0
    assert float(net_sc.encoder.bind_pw_mlp[2].bias.abs().max().item()) == 0.0
    assert float(net_sc.encoder.move_mlp[2].weight.abs().max().item()) == 0.0
    assert float(net_sc.encoder.move_mlp[2].bias.abs().max().item()) == 0.0

    # Align all shared parameters from no_pw_mv -> owner_scatter while keeping zero-init on scatter MLPs
    notes = load_unified_state_dict_compat(net_sc, net_no_pw.state_dict())
    assert any("bind_pw_mlp" in n for n in notes)

    b = _make_s2_batch(6, seed=300 + cfg_s2.d_model)
    with torch.inference_mode():
        o_no_pw_pk = net_no_pw.forward_packed(b, hl_detach=True, use_priv=True, compute_aux=True)
        o_no_pw_dn = net_no_pw.forward_dense(b, hl_detach=True, use_priv=True, compute_aux=True)
        o_sc_pk = net_sc.forward_packed(b, hl_detach=True, use_priv=True, compute_aux=True)
        o_sc_dn = net_sc.forward_dense(b, hl_detach=True, use_priv=True, compute_aux=True)

    for key in ("logits", "v_pub", "v_priv", "value", "e_core", "g", "fh"):
        assert float((o_sc_pk[key] - o_no_pw_pk[key]).abs().max().item()) == 0.0, f"{label} packed {key} drift"
        assert float((o_sc_dn[key] - o_no_pw_dn[key]).abs().max().item()) == 0.0, f"{label} dense {key} drift"

    # Step 0 gradient flow check: bind_pw_mlp[2] & move_mlp[2] get non-zero finite gradients immediately
    net_sc.train()
    opt = HybridMuonAdam(net_sc, adam_lr=1e-2, muon_lr=1e-2, min_dim=64, device=torch.device("cpu"))
    valid_m = b["cand_mask"] >= 0.5
    for step_idx in range(2):
        opt.zero_grad(set_to_none=True)
        out = net_sc.forward_packed(b, hl_detach=False, use_priv=True, compute_aux=True)
        loss = (
            out["logits"][valid_m].pow(2).mean()
            + out["v_pub"].pow(2).mean()
            + out["v_priv"].pow(2).mean()
            + out["aux"].pow(2).mean()
            + out["fh"][valid_m].pow(2).mean()
        )
        loss.backward()
        for attr in ("bind_pw_mlp", "move_mlp"):
            mlp = getattr(net_sc.encoder, attr)
            assert mlp is not None
            w_g = mlp[2].weight.grad
            b_g = mlp[2].bias.grad
            assert w_g is not None and torch.isfinite(w_g).all()
            assert float(w_g.abs().max().item()) > 0.0, f"{label} step {step_idx} zero grad on {attr}[2].weight"
            assert b_g is not None and torch.isfinite(b_g).all()
            assert float(b_g.abs().max().item()) > 0.0, f"{label} step {step_idx} zero grad on {attr}[2].bias"
        assert net_sc.cand_head.cand_content_proj is not None
        ccp_g = net_sc.cand_head.cand_content_proj.weight.grad
        assert ccp_g is not None and torch.isfinite(ccp_g).all() and float(ccp_g.abs().max().item()) > 0.0
        if step_idx == 0:
            opt.step()
        else:
            for attr in ("bind_pw_mlp", "move_mlp"):
                mlp = getattr(net_sc.encoder, attr)
                assert mlp is not None
                g0 = mlp[0].weight.grad
                assert g0 is not None and torch.isfinite(g0).all() and float(g0.abs().max().item()) > 0.0


@pytest.mark.parametrize("label,cfg_s2", _make_s2_cfgs())
def test_s2_packed_vs_dense_cpu_cuda_graphs_and_jagged_fa2(label: str, cfg_s2: UnifiedV2Config) -> None:
    torch.manual_seed(404 + cfg_s2.d_model)
    cfg_cpu = UnifiedV2Config(**{**cfg_s2.to_dict(), "use_sdpa": False})
    net_cpu = build_unified_model(cfg_cpu).eval()
    _wake_s2_gates(net_cpu, std=0.05)

    for n_core_a, n_pool_a, n_cand_a in ((10, 12, 8), (24, 42, 22), (32, 70, 30)):
        b_cpu = _make_s2_batch(
            6,
            seed=500 + n_pool_a + cfg_s2.d_model,
            n_core_active=n_core_a,
            n_pool_items=n_pool_a,
            n_cands_active=n_cand_a,
            empty_pool_rows=(1, 5),
        )
        with torch.inference_mode():
            op = net_cpu.forward_packed(b_cpu, hl_detach=True, use_priv=True, compute_aux=True)
            od = net_cpu.forward_dense(b_cpu, hl_detach=True, use_priv=True, compute_aux=True)
        for key in ("logits", "v_pub", "v_priv", "value", "e_core"):
            assert torch.isfinite(op[key]).all(), f"{label} CPU {key} non-finite"
            assert float((op[key] - od[key]).abs().max().item()) < 1e-5, f"{label} CPU {key} mismatch"
        vm = b_cpu["cand_mask"] >= 0.5
        assert float((op["fh"][vm] - od["fh"][vm]).abs().max().item()) < 1e-5

    if not torch.cuda.is_available():
        return

    dev = torch.device("cuda")
    net_cu = build_unified_model(cfg_s2).to(dev).eval()
    _wake_s2_gates(net_cu, std=0.05)

    # CUDA FP32 & BF16 packed vs dense + CUDA Graph runners
    b_cu = _make_s2_batch(8, seed=600 + cfg_s2.d_model, device=dev)
    with torch.inference_mode():
        op_f = net_cu.forward_packed(b_cu, hl_detach=True, use_priv=True, compute_aux=False)
        od_f = net_cu.forward_dense(b_cu, hl_detach=True, use_priv=True, compute_aux=False)
    assert float((op_f["logits"] - od_f["logits"]).abs().max().item()) < 1e-4
    assert float((op_f["v_pub"] - od_f["v_pub"]).abs().max().item()) < 1e-4

    pool = torch.cuda.graph_pool_handle()
    cap_s = torch.cuda.Stream(device=dev)
    sgi = StaticGraphInference(net_cu, dev, buckets=(4, 8), graph_pool=pool, cap_stream=cap_s)
    pagi = PolicyArgmaxGraphInference(net_cu, dev, buckets=(4, 8), graph_pool=pool, cap_stream=cap_s)
    for b_sz in (3, 7):
        bg = _make_s2_batch(b_sz, seed=650 + b_sz + cfg_s2.d_model, device=dev)
        with torch.inference_mode():
            ref = net_cu.forward_dense(bg, hl_detach=True, use_priv=True, compute_aux=False)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_bf = net_cu.forward_dense(bg, hl_detach=True, use_priv=True, compute_aux=False)
        got = sgi(bg, use_priv=True, use_bf16=False)
        assert not sgi._disabled, f"{label} StaticGraphInference disabled at B={b_sz}"
        assert float((got["logits"] - ref["logits"]).abs().max().item()) < 1e-4
        assert float((got["v_pub"] - ref["v_pub"]).abs().max().item()) < 1e-4
        got_bf = sgi(bg, use_priv=True, use_bf16=True)
        assert not sgi._disabled, f"{label} StaticGraphInference BF16 disabled at B={b_sz}"
        assert float((got_bf["logits"] - ref_bf["logits"]).abs().max().item()) <= 5e-2
        assert float((got_bf["v_pub"] - ref_bf["v_pub"]).abs().max().item()) <= 5e-2
        acts = pagi.run_argmax_list(bg, use_bf16=False)
        assert not pagi._disabled, f"{label} PolicyArgmaxGraphInference disabled at B={b_sz}"
        assert acts == ref["logits"].argmax(dim=-1).cpu().tolist()
        acts_bf = pagi.run_argmax_list(bg, use_bf16=True)
        assert not pagi._disabled, f"{label} PolicyArgmaxGraphInference BF16 disabled at B={b_sz}"
        assert len(acts_bf) == b_sz

    # Jagged FA2 parity & grad cosine (when FlashAttention-2 NJT backend is available)
    if _probe_flash_attn_jagged():
        net_j = build_unified_model(cfg_s2).to(dev).train()
        assert net_j.encoder._jagged_min_b_train == 384
        net_j.encoder._jagged_min_b_train = 64
        net_j.encoder._jagged_min_b_infer = 64
        _wake_s2_gates(net_j, std=0.05)

        bj = _make_s2_batch(68, seed=700 + cfg_s2.d_model, device=dev)
        _attach_v2_counts(bj)
        vm_j = bj["cand_mask"] >= 0.5

        net_j.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            oj = net_j.forward_packed(bj, hl_detach=False, use_priv=True, compute_aux=True)
            lj = (
                oj["logits"][vm_j].pow(2).mean()
                + oj["v_pub"].pow(2).mean()
                + oj["v_priv"].pow(2).mean()
                + oj["aux"].pow(2).mean()
                + oj["fh"][vm_j].pow(2).mean()
            )
        lj.backward()
        grads_j = {n: p.grad.detach().clone() for n, p in net_j.named_parameters() if p.grad is not None}

        net_j.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            od = net_j.forward_dense(bj, hl_detach=False, use_priv=True, compute_aux=True)
            ld = (
                od["logits"][vm_j].pow(2).mean()
                + od["v_pub"].pow(2).mean()
                + od["v_priv"].pow(2).mean()
                + od["aux"].pow(2).mean()
                + od["fh"][vm_j].pow(2).mean()
            )
        ld.backward()
        grads_d = {n: p.grad.detach().clone() for n, p in net_j.named_parameters() if p.grad is not None}

        assert float((oj["logits"] - od["logits"]).abs().max().item()) <= 5e-2
        assert float((oj["v_pub"] - od["v_pub"]).abs().max().item()) <= 5e-2
        assert float((oj["v_priv"] - od["v_priv"]).abs().max().item()) <= 5e-2
        assert set(grads_j.keys()) == set(grads_d.keys())
        for n, gj in grads_j.items():
            gd = grads_d[n]
            assert torch.isfinite(gj).all(), f"{label} non-finite jagged grad on {n}"
            if float(gj.norm().item()) > 1e-7 and float(gd.norm().item()) > 1e-7:
                cos = float(F.cosine_similarity(gj.flatten().float(), gd.flatten().float(), dim=0).item())
                assert cos > 0.999, f"{label} low jagged grad cosine {cos:.6f} on {n}"

        # Also exercise default B >= 384 Jagged FA2 trigger on 256x4 scout in inference_mode
        if cfg_s2.d_model == 256:
            net_j.eval()
            net_j.encoder._jagged_min_b_infer = 384
            b384 = _make_s2_batch(384, seed=777, device=dev)
            _attach_v2_counts(b384)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o384_p = net_j.forward_packed(b384, hl_detach=True, use_priv=False, compute_aux=False)
                o384_d = net_j.forward_dense(b384, hl_detach=True, use_priv=False, compute_aux=False)
            assert float((o384_p["logits"] - o384_d["logits"]).abs().max().item()) <= 5e-2
            assert float((o384_p["v_pub"] - o384_d["v_pub"]).abs().max().item()) <= 5e-2

        if importlib.util.find_spec("triton") is not None:
            from torch._dynamo.utils import counters

            net_c = build_unified_model(cfg_s2).to(dev).train()
            net_c.encoder._jagged_min_b_train = 64
            net_c.encoder._jagged_min_b_infer = 64
            _wake_s2_gates(net_c, std=0.05)
            assert net_c.enable_compiled_subgraphs()
            torch._dynamo.reset()
            base_ug = None
            for idx, (bs, nc, npool, ncand) in enumerate(((66, 12, 18, 6), (72, 16, 26, 9), (80, 20, 34, 12))):
                bi = _make_s2_batch(
                    bs, n_core_active=nc, n_pool_items=npool, n_cands_active=ncand, seed=800 + idx, device=dev
                )
                _attach_v2_counts(bi)
                net_c.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    oi = net_c(bi, hl_detach=False, use_priv=True, compute_aux=True)
                    vm_i = bi["cand_mask"] >= 0.5
                    li = (
                        oi["logits"][vm_i].pow(2).mean()
                        + oi["v_pub"].pow(2).mean()
                        + oi["v_priv"].pow(2).mean()
                        + oi["aux"].pow(2).mean()
                        + oi["fh"][vm_i].pow(2).mean()
                    )
                li.backward()
                ug = int(counters["stats"].get("unique_graphs", 0))
                if base_ug is None:
                    base_ug = ug
                else:
                    assert ug == base_ug, f"{label} unexpected Dynamo recompile: {ug} != {base_ug}"
                assert not counters.get("recompiles"), f"{label} recompiles: {dict(counters['recompiles'])}"


@pytest.mark.parametrize("label,cfg_s2", _make_s2_cfgs())
def test_s2_onnx_opset17_contract_and_ort_parity(tmp_path: Path, label: str, cfg_s2: UnifiedV2Config) -> None:
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(900 + cfg_s2.d_model)
    cfg = UnifiedV2Config(**{**cfg_s2.to_dict(), "use_sdpa": False})
    net = build_unified_model(cfg).eval()
    _wake_s2_gates(net, std=0.05)

    onnx_path = tmp_path / f"unified_s2_{label}.onnx"
    export_unified_onnx(net, str(onnx_path), opset=17)
    assert check_unified_onnx_contract(str(onnx_path)) == len(UNIFIED_PUBLIC_INPUT_SPECS) == 13

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = tuple(inp.name for inp in sess.get_inputs())
    assert in_names == UNIFIED_INPUT_NAMES
    assert all("priv" not in n.lower() for n in in_names)

    b = _make_s2_batch(7, seed=950 + cfg_s2.d_model)
    with torch.inference_mode():
        pt_out = net(b, hl_detach=True, use_priv=False, compute_aux=False)

    feed = {
        "tok_ints": b["tok_ints"].numpy().astype(np.int64),
        "tok_feats": b["tok_feats"].numpy().astype(np.float32),
        "pool_ids": b["pool_ids"].numpy().astype(np.int64),
        "pool_feats": b["pool_feats"].numpy().astype(np.float32),
        "pool_counts": b["pool_counts"].numpy().astype(np.float32),
        "cand_refs": b["cand_refs"].numpy().astype(np.int64),
        "cand_feats": b["cand_feats"].numpy().astype(np.float32),
        "cand_mask": b["cand_mask"].numpy().astype(np.float32),
        "mode_decision": torch.stack([b["mode"], b["decision_type"]], dim=-1).numpy().astype(np.int64),
        "pw_ints": b["pw_ints"].numpy().astype(np.int64),
        "pw_feats": b["pw_feats"].numpy().astype(np.float32),
        "mv_ints": b["mv_ints"].numpy().astype(np.int64),
        "mv_feats": b["mv_feats"].numpy().astype(np.float32),
    }
    ort_logits, ort_val = sess.run(None, feed)
    max_dl = float(np.max(np.abs(pt_out["logits"].numpy() - ort_logits)))
    max_dv = float(np.max(np.abs(pt_out["v_pub"].numpy() - ort_val.reshape(-1))))
    assert max_dl < 1e-4, f"{label} ORT logits max_diff={max_dl}"
    assert max_dv < 1e-4, f"{label} ORT value max_diff={max_dv}"


@pytest.mark.parametrize("label,cfg_s2", _make_s2_cfgs())
def test_s2_hybrid_muon_adam_parameter_partitioning(label: str, cfg_s2: UnifiedV2Config) -> None:
    torch.manual_seed(1100 + cfg_s2.d_model)
    net = build_unified_model(cfg_s2)
    muon_items = select_muon_params(net, min_dim=64)
    muon_names = {name for name, _p, _k in muon_items}

    # New hidden 2D matrices >= 64 go to Muon
    expected_muon = {
        "encoder.bind_pw_mlp.0.weight",
        "encoder.move_mlp.0.weight",
        "cand_head.cand_content_proj.weight",
        "cand_head.cand_in_proj.weight",
        "cand_head.cand_cross_attn.attn.q_proj.weight",
        "cand_head.cand_cross_attn.attn.k_proj.weight",
        "cand_head.cand_cross_attn.attn.v_proj.weight",
        "cand_head.cand_cross_attn.attn.o_proj.weight",
        "cand_head.cand_ffn.w_gate.weight",
        "cand_head.cand_ffn.w_up.weight",
        "cand_head.cand_ffn.w_down.weight",
    }
    missing_muon = expected_muon - muon_names
    assert not missing_muon, f"{label} missing Muon params: {missing_muon}"

    # Excluded output layers, 1D norms/scalars, embeddings, and head outputs stay on AdamW
    expected_adam = {
        "encoder.bind_pw_mlp.2.weight",
        "encoder.bind_pw_mlp.2.bias",
        "encoder.move_mlp.2.weight",
        "encoder.move_mlp.2.bias",
        "encoder.feat_proj.3.weight",
        "cand_head.cand_feat_proj.3.weight",
        "cand_head.cand_head_combat.weight",
        "cand_head.cand_head_combat.bias",
        "cand_head.cand_head_macro.weight",
        "cand_head.cand_head_macro.bias",
        "cand_head.cand_in_norm.weight",
        "cand_head.cand_ffn_norm.weight",
        "cand_head.cand_cross_attn.norm_q.weight",
        "cand_head.cand_cross_attn.norm_kv.weight",
        "cand_head.cand_cross_attn.attn.q_norm.weight",
        "cand_head.cand_cross_attn.attn.k_norm.weight",
        "cand_head.act_emb.weight",
        "cand_head.cand_id_emb.weight",
        "cand_head.none_ref",
        "encoder.asc_film_mlp.2.weight",
        "fh_pred.0.weight",
    }
    overlap = expected_adam & muon_names
    assert not overlap, f"{label} Adam params leaked into Muon: {overlap}"

    opt = HybridMuonAdam(
        net,
        adam_lr=1e-4,
        muon_lr=5e-4,
        min_dim=64,
        weight_decay=1e-4,
        device=torch.device("cpu"),
    )
    muon_group_ids = {
        id(p) for g in opt.param_groups if g.get("role") == "muon" for p in g["params"]
    }
    adam_group_ids = {
        id(p) for g in opt.param_groups if g.get("role") == "adam" for p in g["params"]
    }
    assert muon_group_ids.isdisjoint(adam_group_ids)
    trainable_ids = {id(p) for p in net.parameters() if p.requires_grad}
    assert (muon_group_ids | adam_group_ids) == trainable_ids

    named_p = dict(net.named_parameters())
    for n in expected_muon:
        assert id(named_p[n]) in muon_group_ids, f"{label} {n} not in Muon group"
    for n in expected_adam:
        assert id(named_p[n]) in adam_group_ids, f"{label} {n} not in Adam group"

    # Smoke one optimization step & verify compile subgraph registration includes owner_scatter pw_mv
    b = _make_s2_batch(4, seed=1200 + cfg_s2.d_model)
    opt.zero_grad(set_to_none=True)
    out = net(b, hl_detach=False, use_priv=True, compute_aux=True)
    vm = b["cand_mask"] >= 0.5
    loss = out["logits"][vm].pow(2).mean() + out["v_pub"].pow(2).mean() + out["v_priv"].pow(2).mean()
    loss.backward()
    grad_norm, skipped = opt.guarded_step(max_norm=1.0)
    assert np.isfinite(grad_norm) and not skipped

    assert net.enable_compiled_subgraphs()
    assert "pw_mv" in net._compiled_fns
    assert "jagged_cross_kv" in net._compiled_fns
    assert "jagged_cand_cross_q" in net._compiled_fns
    assert "jagged_cand_cross_kv" in net._compiled_fns
    assert "jagged_cand_cross_post" in net._compiled_fns
    assert not any("_orig_mod." in k for k in net.state_dict().keys())
    net.disable_compiled_subgraphs()


@pytest.mark.parametrize("label,cfg_s2", _make_s2_cfgs())
def test_s2_jagged_cross_attn_and_end_to_end_path(
    monkeypatch: pytest.MonkeyPatch, label: str, cfg_s2: UnifiedV2Config
) -> None:
    import slay_next.models.v2.blocks as v2_blocks
    import slay_next.models.v2.encoder as v2_encoder
    import slay_next.models.v2.heads as v2_heads

    def _ref_jagged_attn(
        q_flat: torch.Tensor,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        q_offsets: torch.Tensor,
        kv_offsets: torch.Tensor,
        _min_q: int,
        _max_q: int,
        _min_k: int,
        _max_k: int,
    ) -> torch.Tensor:
        if q_flat.shape[0] == 0:
            return q_flat.new_zeros(q_flat.shape)
        q_offs = q_offsets.tolist()
        kv_offs = kv_offsets.tolist()
        outs: list[torch.Tensor] = []
        for qs, qe, ks, ke in zip(q_offs[:-1], q_offs[1:], kv_offs[:-1], kv_offs[1:]):
            qi = q_flat[qs:qe].transpose(0, 1).unsqueeze(0)
            ki = k_flat[ks:ke].transpose(0, 1).unsqueeze(0).to(qi.dtype)
            vi = v_flat[ks:ke].transpose(0, 1).unsqueeze(0).to(qi.dtype)
            yi = F.scaled_dot_product_attention(qi, ki, vi, dropout_p=0.0, is_causal=False)
            outs.append(yi.squeeze(0).transpose(0, 1))
        return torch.cat(outs, dim=0)

    monkeypatch.setattr(v2_blocks, "_probe_flash_attn_jagged", lambda: True)
    monkeypatch.setattr(v2_encoder, "_probe_flash_attn_jagged", lambda: True)
    monkeypatch.setattr(v2_heads, "_probe_flash_attn_jagged", lambda: True)
    monkeypatch.setattr(v2_blocks, "_jagged_fa2_attention", _ref_jagged_attn)
    monkeypatch.setattr(v2_encoder, "_jagged_fa2_attention", _ref_jagged_attn)

    torch.manual_seed(1300 + cfg_s2.d_model)
    d = int(cfg_s2.d_model)
    d_cand = int(cfg_s2.eff_d_cand)
    n_heads_cand = int(cfg_s2.eff_n_heads_cand)
    ca = v2_blocks.CrossAttnLayerV2(d_cand, n_heads_cand, use_sdpa=True, kv_dim=d).eval()
    q_lens = [3, 5]
    k_lens = [4, 7]
    q_x = torch.randn(2, max(q_lens), d_cand)
    kv_x = torch.randn(2, max(k_lens), d)
    k_mask = torch.zeros((2, max(k_lens)), dtype=torch.bool)
    q_mask = torch.zeros((2, max(q_lens)), dtype=torch.bool)
    for idx, (ql, kl) in enumerate(zip(q_lens, k_lens)):
        q_mask[idx, :ql] = True
        k_mask[idx, :kl] = True
    q_flat = torch.cat([q_x[0, : q_lens[0]], q_x[1, : q_lens[1]]], dim=0)
    kv_flat = torch.cat([kv_x[0, : k_lens[0]], kv_x[1, : k_lens[1]]], dim=0)
    q_off = torch.tensor([0, q_lens[0], sum(q_lens)], dtype=torch.int32)
    kv_off = torch.tensor([0, k_lens[0], sum(k_lens)], dtype=torch.int32)
    with torch.inference_mode():
        y_dense = ca(q_x, kv_x, k_mask)
        y_jag = ca.forward_jagged(q_flat, kv_flat, q_off, kv_off, min(q_lens), max(q_lens), min(k_lens), max(k_lens))
        y_jag_fn = ca.forward_jagged(
            q_flat,
            kv_flat,
            q_off,
            kv_off,
            min(q_lens),
            max(q_lens),
            min(k_lens),
            max(k_lens),
            q_fn=v2_blocks._jagged_cross_q_fn,
            kv_fn=v2_blocks._jagged_cross_kv_fn,
            post_fn=v2_blocks._jagged_cross_post_fn,
        )
    y_dense_flat = torch.cat([y_dense[0, : q_lens[0]], y_dense[1, : q_lens[1]]], dim=0)
    assert float((y_jag - y_dense_flat).abs().max().item()) < 1e-5
    assert float((y_jag_fn - y_dense_flat).abs().max().item()) < 1e-5

    if not torch.cuda.is_available():
        return

    dev = torch.device("cuda")
    net = build_unified_model(cfg_s2).to(dev).train()
    net.encoder._jagged_min_b_train = 64
    net.encoder._jagged_min_b_infer = 64
    _wake_s2_gates(net, std=0.05)

    b = _make_s2_batch(68, seed=1400 + cfg_s2.d_model, device=dev)
    _attach_v2_counts(b)
    vm = b["cand_mask"] >= 0.5

    # Verify encoder jagged_ctx ent_mem_flat uses d_model (not d_cand)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, h_c, _, e_m, _, _, j_ctx = net.encoder.forward_with_jagged_ctx(
            b["tok_ints"],
            b["tok_feats"].float(),
            b["pool_ids"],
            b["pool_feats"].float(),
            b["pool_counts"].float(),
            b["mode"].long().view(-1),
            b["decision_type"].long().view(-1),
            pw_ints=b["pw_ints"],
            pw_feats=b["pw_feats"].float(),
            mv_ints=b["mv_ints"],
            mv_feats=b["mv_feats"].float(),
            packed_entities=True,
            v2_counts=b[V2_COUNTS_KEY],
            need_dense_ent_mem=False,
        )
    assert j_ctx is not None
    assert h_c.shape[-1] == d
    assert e_m.shape == (68, 0, d)
    assert j_ctx["ent_mem_flat"].shape[-1] == d

    # End-to-end forward + backward parity through simulated Jagged FA2 (encoder + cand_head)
    net.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        oj = net.forward_packed(b, hl_detach=False, use_priv=True, compute_aux=True)
        lj = (
            oj["logits"][vm].pow(2).mean()
            + oj["v_pub"].pow(2).mean()
            + oj["v_priv"].pow(2).mean()
            + oj["aux"].pow(2).mean()
            + oj["fh"][vm].pow(2).mean()
        )
    lj.backward()
    grads_j = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}

    net.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        od = net.forward_dense(b, hl_detach=False, use_priv=True, compute_aux=True)
        ld = (
            od["logits"][vm].pow(2).mean()
            + od["v_pub"].pow(2).mean()
            + od["v_priv"].pow(2).mean()
            + od["aux"].pow(2).mean()
            + od["fh"][vm].pow(2).mean()
        )
    ld.backward()
    grads_d = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}

    assert float((oj["logits"] - od["logits"]).abs().max().item()) <= 5e-2
    assert float((oj["v_pub"] - od["v_pub"]).abs().max().item()) <= 5e-2
    assert float((oj["v_priv"] - od["v_priv"]).abs().max().item()) <= 5e-2
    assert set(grads_j.keys()) == set(grads_d.keys())
    for n, gj in grads_j.items():
        gd = grads_d[n]
        assert torch.isfinite(gj).all(), f"{label} non-finite simulated jagged grad on {n}"
        if float(gj.norm().item()) > 1e-7 and float(gd.norm().item()) > 1e-7:
            cos = float(F.cosine_similarity(gj.flatten().float(), gd.flatten().float(), dim=0).item())
            assert cos > 0.999, f"{label} low simulated jagged grad cosine {cos:.6f} on {n}"

    # Verify default B >= 384 Jagged FA2 trigger on 256x4 scout without overriding _jagged_min_b_infer
    if cfg_s2.d_model == 256:
        net.eval()
        net.encoder._jagged_min_b_infer = 384
        b384 = _make_s2_batch(384, seed=1450, device=dev)
        _attach_v2_counts(b384)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o384_p = net.forward_packed(b384, hl_detach=True, use_priv=False, compute_aux=False)
            o384_d = net.forward_dense(b384, hl_detach=True, use_priv=False, compute_aux=False)
        assert float((o384_p["logits"] - o384_d["logits"]).abs().max().item()) <= 5e-2
        assert float((o384_p["v_pub"] - o384_d["v_pub"]).abs().max().item()) <= 5e-2


def test_p2_fused_subgraphs_parity_edge_cases_and_no_recompile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify P2 fused v2 subgraphs match eager forward/backward, handle edge cases, and avoid Dynamo recompiles."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for v2 jagged fused subgraph parity test")

    import gc

    gc.collect()
    torch.cuda.empty_cache()

    import slay_next.models.v2.blocks as v2_blocks
    import slay_next.models.v2.encoder as v2_encoder
    import slay_next.models.v2.heads as v2_heads

    has_real_fa2 = bool(v2_blocks._probe_flash_attn_jagged())
    has_triton = importlib.util.find_spec("triton") is not None

    def _ref_jagged_attn(
        q_flat: torch.Tensor,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        q_offsets: torch.Tensor,
        kv_offsets: torch.Tensor,
        _min_q: int,
        _max_q: int,
        _min_k: int,
        _max_k: int,
    ) -> torch.Tensor:
        if q_flat.shape[0] == 0:
            return q_flat.new_zeros(q_flat.shape)
        q_offs = q_offsets.tolist()
        kv_offs = kv_offsets.tolist()
        outs: list[torch.Tensor] = []
        for qs, qe, ks, ke in zip(q_offs[:-1], q_offs[1:], kv_offs[:-1], kv_offs[1:]):
            qi = q_flat[qs:qe].transpose(0, 1).unsqueeze(0)
            ki = k_flat[ks:ke].transpose(0, 1).unsqueeze(0).to(qi.dtype)
            vi = v_flat[ks:ke].transpose(0, 1).unsqueeze(0).to(qi.dtype)
            yi = F.scaled_dot_product_attention(qi, ki, vi, dropout_p=0.0, is_causal=False)
            outs.append(yi.squeeze(0).transpose(0, 1))
        return torch.cat(outs, dim=0)

    if not has_real_fa2:
        monkeypatch.setattr(v2_blocks, "_probe_flash_attn_jagged", lambda: True)
        monkeypatch.setattr(v2_encoder, "_probe_flash_attn_jagged", lambda: True)
        monkeypatch.setattr(v2_heads, "_probe_flash_attn_jagged", lambda: True)
        monkeypatch.setattr(v2_blocks, "_jagged_fa2_attention", _ref_jagged_attn)
        monkeypatch.setattr(v2_encoder, "_jagged_fa2_attention", _ref_jagged_attn)

    def _enable_subgraphs_any_platform(m: UnifiedNetV2) -> str:
        if has_triton and m.enable_compiled_subgraphs(mode="default"):
            return "inductor"
        # Windows fallback: test exact compiled subgraph closures via TorchDynamo eager backend
        orig_find_spec = importlib.util.find_spec
        orig_compile = torch.compile

        def _fake_find_spec(name: str):
            return object() if name == "triton" else orig_find_spec(name)

        def _eager_compile(fn, **kw):
            kw["backend"] = "eager"
            kw.pop("mode", None)
            return orig_compile(fn, **kw)

        monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
        monkeypatch.setattr(torch, "compile", _eager_compile)
        assert m.enable_compiled_subgraphs(mode="default")
        return "eager_dynamo"

    dev = torch.device("cuda")
    cfg = UnifiedV2Config(
        d_model=384,
        n_layers=6,
        n_heads=6,
        d_ff=1024,
        pw_mv_mode="owner_scatter",
        use_sdpa=True,
        use_asc_film=True,
        use_factored_combat_critic=True,
        use_factored_macro_critic=True,
        use_future_head=False,
        use_pw_mv=True,
    )
    torch.manual_seed(2026)
    net = UnifiedNetV2(cfg).to(dev).train()
    net.encoder._jagged_min_b_train = 64
    net.encoder._jagged_min_b_infer = 64
    _wake_s2_gates(net, std=0.05)

    b_main = _make_s2_batch(68, seed=1500, device=dev)
    _attach_v2_counts(b_main)
    vm = b_main["cand_mask"] >= 0.5

    # Eager reference fwd+bwd
    net.disable_compiled_subgraphs()
    net.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_ref = net.forward_packed(b_main, hl_detach=False, use_priv=True, compute_aux=True)
        l_ref = (
            o_ref["logits"][vm].pow(2).mean()
            + o_ref["v_pub"].pow(2).mean()
            + o_ref["v_priv"].pow(2).mean()
            + o_ref["aux"].pow(2).mean()
            + o_ref["factored_macro"].pow(2).mean()
        )
    l_ref.backward()
    grads_ref = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}

    # Enable P2 fused subgraphs and compare fwd+bwd
    backend_kind = _enable_subgraphs_any_platform(net)
    for req_key in (
        "core_and_pw_mv",
        "jagged_ent_pma_prep",
        "jagged_pma_post_and_ca_pre",
        "jagged_ca_post_and_trunk_enter",
        "jagged_blk_post_pre",
        "jagged_blk_last_post_unpack_post_trunk",
        "jagged_cand_pre_and_qkv",
        "jagged_cand_cross_post_and_post",
    ):
        assert req_key in net._compiled_fns, f"missing P2 fused key {req_key}"

    net.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_opt = net.forward_packed(b_main, hl_detach=False, use_priv=True, compute_aux=True)
        l_opt = (
            o_opt["logits"][vm].pow(2).mean()
            + o_opt["v_pub"].pow(2).mean()
            + o_opt["v_priv"].pow(2).mean()
            + o_opt["aux"].pow(2).mean()
            + o_opt["factored_macro"].pow(2).mean()
        )
    l_opt.backward()
    grads_opt = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}

    # BF16 autocast switches `_rms_norm_tensor` when `torch.compiler.is_compiling()`, so 1-2 BF16 ULP (~1e-2) applies to both backends
    tol = 3e-2
    assert float((o_opt["logits"] - o_ref["logits"]).abs().max().item()) <= tol
    assert float((o_opt["v_pub"] - o_ref["v_pub"]).abs().max().item()) <= tol
    assert float((o_opt["v_priv"] - o_ref["v_priv"]).abs().max().item()) <= tol
    assert float((o_opt["aux"] - o_ref["aux"]).abs().max().item()) <= tol
    assert float((o_opt["factored_macro"] - o_ref["factored_macro"]).abs().max().item()) <= tol
    assert set(grads_ref.keys()).issubset(set(grads_opt.keys()))
    for extra_k in set(grads_opt.keys()) - set(grads_ref.keys()):
        assert float(grads_opt[extra_k].abs().max().item()) <= 1e-12, f"unexpected non-zero extra grad on {extra_k}"
    for n, g_ref in grads_ref.items():
        g_opt = grads_opt[n]
        assert torch.isfinite(g_opt).all(), f"non-finite fused grad on {n}"
        if float(g_opt.norm().item()) > 1e-6 and float(g_ref.norm().item()) > 1e-6:
            cos = float(F.cosine_similarity(g_opt.flatten().float(), g_ref.flatten().float(), dim=0).item())
            assert cos > 0.998, f"low grad cosine {cos:.6f} on {n}"

    # Edge cases: (1) n_ent_tot == 0, (2) partial n_ca_act < B, (3) compute_logits=False
    b_zero_ent = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_main.items()}
    b_zero_ent["pool_ids"].zero_()
    b_zero_ent["pool_counts"].zero_()
    _attach_v2_counts(b_zero_ent)

    b_partial_ca = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_main.items()}
    b_partial_ca["pool_ids"][:34].zero_()
    b_partial_ca["pool_counts"][:34].zero_()
    _attach_v2_counts(b_partial_ca)

    for tag, b_edge in (("zero_ent", b_zero_ent), ("partial_ca", b_partial_ca)):
        net.disable_compiled_subgraphs()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            r_edge = net.forward_packed(b_edge, hl_detach=True, use_priv=True)
        _enable_subgraphs_any_platform(net)
        net.encoder._jagged_min_b_infer = 64
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_edge = net.forward_packed(b_edge, hl_detach=True, use_priv=True)
        assert float((o_edge["logits"] - r_edge["logits"]).abs().max().item()) <= tol, tag
        assert float((o_edge["v_pub"] - r_edge["v_pub"]).abs().max().item()) <= tol, tag

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_nolog = net.forward_packed(b_main, hl_detach=True, use_priv=False, compute_logits=False)
    assert o_nolog["logits"] is None and torch.isfinite(o_nolog["v_pub"]).all()

    # Edge case (4): n_layers == 1
    cfg_1l = UnifiedV2Config(d_model=128, n_layers=1, n_heads=2, d_ff=256, pw_mv_mode="owner_scatter", use_sdpa=True)
    net_1l = UnifiedNetV2(cfg_1l).to(dev).train()
    net_1l.encoder._jagged_min_b_train = 64
    _enable_subgraphs_any_platform(net_1l)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_1l = net_1l.forward_packed(b_main, hl_detach=True, use_priv=True)
    (o_1l["logits"][vm].mean() + o_1l["v_priv"].mean()).backward()

    # Recompile stability across 4 varying (n_ent_tot, n_trunk_tot, n_cand_tot, n_mem_act)
    net.train()
    var_batches = []
    for i in range(4):
        bi = _make_s2_batch(68, seed=1600 + i * 37, device=dev)
        # Deliberately vary entity & candidate densities per batch
        bi["pool_ids"][:, 0, : (i + 1) * 3] = 0
        bi["cand_mask"][:, 2 + i : 6] = 0.0
        _attach_v2_counts(bi)
        var_batches.append(bi)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        net.forward_packed(var_batches[0], hl_detach=True, use_priv=True)
    import torch._dynamo.utils as dynamo_utils

    frames_after_warmup = int(dynamo_utils.counters["frames"]["total"])
    for bi in var_batches[1:]:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            net.forward_packed(bi, hl_detach=True, use_priv=True)
    frames_after_vary = int(dynamo_utils.counters["frames"]["total"])
    assert frames_after_vary == frames_after_warmup, (
        f"unexpected TorchDynamo recompilations: {frames_after_warmup} -> {frames_after_vary}"
    )
