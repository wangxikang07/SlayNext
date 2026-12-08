"""Wave S1 Track S1-B tests: RMSNorm BF16, ONNX parity, sync-free packing, Jagged FA2, compile & CUDA Graphs."""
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
from slay_next.export.export_onnx import UNIFIED_INPUT_NAMES, export_unified_onnx  # noqa: E402
from slay_next.models.factory import build_unified_model  # noqa: E402
from slay_next.models.v1.runners import PolicyArgmaxGraphInference, StaticGraphInference  # noqa: E402
from slay_next.models.v2 import UnifiedNetV2, UnifiedV2Config  # noqa: E402
from slay_next.models.v2.blocks import (  # noqa: E402
    RMSNorm,
    _jagged_fa2_attention,
    _probe_flash_attn_jagged,
)
from slay_next.models.v2.jagged import (  # noqa: E402
    V2_COUNTS_COLS,
    V2_COUNTS_KEY,
    compute_v2_counts_np,
    compute_v2_counts_torch,
)
from tests.test_unified_net_v2 import _make_rich_batch, _wake_residual_gates  # noqa: E402


def _make_cfg(
    *,
    d_model: int = 64,
    n_layers: int = 2,
    n_heads: int = 2,
    d_ff: int = 128,
    use_sdpa: bool = True,
    use_future_head: bool = False,
    use_pw_mv: bool = True,
) -> UnifiedV2Config:
    return UnifiedV2Config(
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        use_sdpa=use_sdpa,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_factored_combat_critic=True,
        use_factored_macro_critic=True,
        use_combat_res_head=False,
        use_asc_film=True,
        use_pw_mv=use_pw_mv,
        use_future_head=use_future_head,
    )


def _attach_v2_counts(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    np_view = {k: v.detach().cpu().numpy() for k, v in batch.items() if isinstance(v, torch.Tensor)}
    batch[V2_COUNTS_KEY] = torch.from_numpy(compute_v2_counts_np(np_view))
    return batch


def test_rmsnorm_bf16_autocast_dtype_preservation() -> None:
    torch.manual_seed(101)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev_str in devices:
        dev = torch.device(dev_str)
        norm = RMSNorm(64).to(dev)
        x_bf16 = torch.randn(4, 16, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
        with torch.amp.autocast(dev_str, dtype=torch.bfloat16):
            y = norm(x_bf16)
        assert y.dtype == torch.bfloat16, f"{dev_str} RMSNorm returned {y.dtype} instead of bfloat16"
        assert torch.isfinite(y).all()
        y.sum().backward()
        assert x_bf16.grad is not None and x_bf16.grad.dtype == torch.bfloat16
        assert norm.weight.grad is not None and torch.isfinite(norm.weight.grad).all()

        # FP32 parity against explicit formula
        x_fp32 = torch.randn(3, 8, 64, device=dev, dtype=torch.float32)
        y_fp32 = norm(x_fp32)
        assert y_fp32.dtype == torch.float32
        xf = x_fp32.float()
        ref = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + norm.eps)) * norm.weight
        assert torch.allclose(y_fp32, ref, atol=1e-6)


def test_onnx_opset17_contract_and_ort_parity(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    torch.manual_seed(202)
    cfg = _make_cfg(use_sdpa=False, use_future_head=True)
    net = build_unified_model(cfg).eval()
    _wake_residual_gates(net, std=0.05)

    onnx_path = tmp_path / "unified_v2_s1.onnx"
    export_unified_onnx(net, str(onnx_path), opset=17)
    assert check_unified_onnx_contract(str(onnx_path)) == len(UNIFIED_PUBLIC_INPUT_SPECS) == 13

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = tuple(inp.name for inp in sess.get_inputs())
    assert in_names == UNIFIED_INPUT_NAMES
    assert all("priv" not in n.lower() for n in in_names)

    # Test dynamic batch size B=7 != export dummy B=1
    b = _make_rich_batch(7, decision_types=[0, 1, 8, 5, 3, 11, 2], modes=[1, 1, 0, 1, 1, 1, 0], seed=203)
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
    assert np.max(np.abs(pt_out["logits"].numpy() - ort_logits)) < 1e-5
    assert np.max(np.abs(pt_out["v_pub"].numpy() - ort_val.reshape(-1))) < 1e-5


def test_bucket_packed_vs_dense_fp32_parity_with_future_head() -> None:
    torch.manual_seed(303)
    for use_fh in (False, True):
        cfg = _make_cfg(use_sdpa=False, use_future_head=use_fh)
        net = build_unified_model(cfg).eval()
        _wake_residual_gates(net, std=0.05)

        for n_core_a, n_pool_a, n_cand_a in ((10, 12, 8), (24, 42, 22), (32, 70, 30), (36, 110, 76)):
            b = _make_rich_batch(
                8,
                decision_types=[0, 1, 8, 5, 0, 3, 2, 11],
                n_core_active=n_core_a,
                n_pool_items=n_pool_a,
                n_cands_active=n_cand_a,
                empty_pool_rows=(2, 7),
                seed=300 + n_pool_a + n_cand_a,
            )
            # Verify compute_v2_counts_np == compute_v2_counts_torch
            c_torch = compute_v2_counts_torch(b)
            c_np = torch.from_numpy(compute_v2_counts_np({k: v.numpy() for k, v in b.items()}))
            assert c_torch.shape == (8, V2_COUNTS_COLS) and c_torch.dtype == torch.int32
            assert torch.equal(c_torch, c_np)

            with torch.inference_mode():
                o_pk = net.forward_packed(b, hl_detach=True, use_priv=True, compute_aux=True)
                o_dn = net.forward_dense(b, hl_detach=True, use_priv=True, compute_aux=True)
            assert float((o_pk["logits"] - o_dn["logits"]).abs().max().item()) < 1e-5
            assert float((o_pk["v_pub"] - o_dn["v_pub"]).abs().max().item()) < 1e-5
            assert float((o_pk["v_priv"] - o_dn["v_priv"]).abs().max().item()) < 1e-5
            assert float((o_pk["value"] - o_dn["value"]).abs().max().item()) < 1e-5
            if use_fh:
                vm = b["cand_mask"] >= 0.5
                assert o_pk["fh"] is not None and o_dn["fh"] is not None
                assert float((o_pk["fh"][vm] - o_dn["fh"][vm]).abs().max().item()) < 1e-5


def test_jagged_fa2_probe_and_strict_backend_no_math_fallback() -> None:
    avail = _probe_flash_attn_jagged()
    assert isinstance(avail, bool)
    if not torch.cuda.is_available():
        assert avail is False
        return
    if not avail:
        # Must raise inside strict FLASH_ATTENTION kernel rather than silently falling back to Math
        q = torch.randn(6, 2, 32, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(8, 2, 32, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(8, 2, 32, device="cuda", dtype=torch.bfloat16)
        q_off = torch.tensor([0, 2, 6], device="cuda", dtype=torch.int32)
        k_off = torch.tensor([0, 3, 8], device="cuda", dtype=torch.int32)
        with pytest.raises(RuntimeError):
            _jagged_fa2_attention(q, k, v, q_off, k_off, 2, 4, 3, 5)


@pytest.mark.skipif(not _probe_flash_attn_jagged(), reason="Requires CUDA FlashAttention-2 NJT support")
def test_jagged_fa2_bf16_parity_grad_cosine_strict_and_zero_recompiles() -> None:
    torch.manual_seed(404)
    dev = torch.device("cuda")
    cfg = _make_cfg(use_sdpa=True, use_future_head=True)
    net = build_unified_model(cfg).to(dev).train()
    net.encoder._jagged_min_b_train = 64
    net.encoder._jagged_min_b_infer = 64
    _wake_residual_gates(net, std=0.05)

    # 1. Strict FLASH_ATTENTION check: disallow MATH & EFFICIENT_ATTENTION globally during jagged helper call
    q = torch.randn(6, 2, 32, device=dev, dtype=torch.bfloat16)
    k = torch.randn(8, 2, 32, device=dev, dtype=torch.bfloat16)
    v = torch.randn(8, 2, 32, device=dev, dtype=torch.bfloat16)
    q_off = torch.tensor([0, 2, 6], device=dev, dtype=torch.int32)
    k_off = torch.tensor([0, 3, 8], device=dev, dtype=torch.int32)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        y_strict = _jagged_fa2_attention(q, k, v, q_off, k_off, 2, 4, 3, 5)
    assert y_strict.shape == (6, 2, 32) and torch.isfinite(y_strict).all()

    # 2. Full Jagged FA2 vs dense BF16 forward & gradient cosine (> 0.999)
    dts = [0 if i % 2 == 0 else (1 if i % 4 == 1 else 5) for i in range(72)]
    b = _make_rich_batch(
        72,
        decision_types=dts,
        n_core_active=20,
        n_pool_items=36,
        n_cands_active=14,
        empty_pool_rows=(0, 17, 71),
        seed=405,
        device=dev,
    )
    _attach_v2_counts(b)
    valid_m = b["cand_mask"] >= 0.5

    net.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_jag = net.forward_packed(b, hl_detach=False, use_priv=True, compute_aux=True)
        loss_j = (
            o_jag["logits"][valid_m].pow(2).mean()
            + o_jag["v_pub"].pow(2).mean()
            + o_jag["v_priv"].pow(2).mean()
            + o_jag["aux"].pow(2).mean()
            + o_jag["fh"][valid_m].pow(2).mean()
        )
    assert torch.isfinite(o_jag["logits"]).all()
    assert torch.isfinite(o_jag["v_pub"]).all() and torch.isfinite(o_jag["v_priv"]).all()
    loss_j.backward()
    grads_j = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}

    net.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_den = net.forward_dense(b, hl_detach=False, use_priv=True, compute_aux=True)
        loss_d = (
            o_den["logits"][valid_m].pow(2).mean()
            + o_den["v_pub"].pow(2).mean()
            + o_den["v_priv"].pow(2).mean()
            + o_den["aux"].pow(2).mean()
            + o_den["fh"][valid_m].pow(2).mean()
        )
    loss_d.backward()
    grads_d = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}

    assert float((o_jag["logits"] - o_den["logits"]).abs().max().item()) <= 5e-2
    assert float((o_jag["v_pub"] - o_den["v_pub"]).abs().max().item()) <= 5e-2
    assert float((o_jag["v_priv"] - o_den["v_priv"]).abs().max().item()) <= 5e-2
    assert set(grads_j.keys()) == set(grads_d.keys())
    for n, gj in grads_j.items():
        gd = grads_d[n]
        assert torch.isfinite(gj).all(), f"Non-finite jagged grad on {n}"
        if float(gj.norm().item()) > 1e-7 and float(gd.norm().item()) > 1e-7:
            cos = float(F.cosine_similarity(gj.flatten().float(), gd.flatten().float(), dim=0).item())
            assert cos > 0.999, f"Low gradient cosine {cos:.6f} on {n}"

    # 3. Zero Dynamo recompiles across 5 varying N_tot batches when compiled
    if importlib.util.find_spec("triton") is not None:
        from torch._dynamo.utils import counters

        net_c = build_unified_model(cfg).to(dev).train()
        net_c.encoder._jagged_min_b_train = 64
        net_c.encoder._jagged_min_b_infer = 64
        _wake_residual_gates(net_c, std=0.05)
        assert net_c.enable_compiled_subgraphs()
        torch._dynamo.reset()
        shapes = ((66, 12, 18, 6), (70, 16, 24, 9), (80, 20, 36, 12), (74, 14, 15, 7), (90, 18, 28, 10))
        base_ug = None
        for idx, (b_sz, nc, npool, ncand) in enumerate(shapes):
            bi = _make_rich_batch(
                b_sz,
                decision_types=[0 if i % 2 == 0 else 1 for i in range(b_sz)],
                n_core_active=nc,
                n_pool_items=npool,
                n_cands_active=ncand,
                empty_pool_rows=(0, 5),
                seed=500 + idx,
                device=dev,
            )
            _attach_v2_counts(bi)
            net_c.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                oi = net_c(bi, hl_detach=False, use_priv=True, compute_aux=True)
                vm = bi["cand_mask"] >= 0.5
                li = (
                    oi["logits"][vm].pow(2).mean()
                    + oi["v_pub"].pow(2).mean()
                    + oi["v_priv"].pow(2).mean()
                    + oi["aux"].pow(2).mean()
                    + oi["fh"][vm].pow(2).mean()
                )
            li.backward()
            ug = int(counters["stats"].get("unique_graphs", 0))
            if base_ug is None:
                base_ug = ug
            else:
                assert ug == base_ug, f"Unexpected Dynamo recompile at batch {idx}: {ug} != {base_ug}"
            assert not counters.get("recompiles"), f"Recompiles detected: {dict(counters['recompiles'])}"


def _build_edge_batches(batch_size: int, device: torch.device) -> list[tuple[str, dict[str, torch.Tensor]]]:
    cases: list[tuple[str, dict[str, torch.Tensor]]] = []

    # 1. Empty pools
    b_emp = _make_rich_batch(
        batch_size,
        decision_types=[0 if i % 2 == 0 else 1 for i in range(batch_size)],
        n_core_active=10,
        n_pool_items=0,
        n_cands_active=6,
        seed=601,
        device=device,
    )
    cases.append(("empty_pools", b_emp))

    # 2. All-zero warmup frame
    b_zero = {k: torch.zeros_like(v) for k, v in b_emp.items()}
    cases.append(("all_zero_warmup", b_zero))

    # 3. Single-candidate rows
    b_sc = _make_rich_batch(
        batch_size,
        decision_types=[0] * batch_size,
        n_core_active=8,
        n_pool_items=12,
        n_cands_active=1,
        seed=602,
        device=device,
    )
    cases.append(("single_candidate", b_sc))

    # 4. Pure macro batch (pw=0, mv=0)
    b_mac = _make_rich_batch(
        batch_size,
        decision_types=[1 if i % 2 == 0 else 5 for i in range(batch_size)],
        modes=[1] * batch_size,
        n_core_active=12,
        n_pool_items=18,
        n_cands_active=8,
        seed=603,
        device=device,
    )
    b_mac["pw_ints"].zero_()
    b_mac["mv_ints"].zero_()
    cases.append(("pure_macro_no_pw_mv", b_mac))

    # 5. Mixed rows: ent_cnt==0, cand_cnt==0, and core=0 & ent=0 & cand=1
    b_mix = _make_rich_batch(
        batch_size,
        decision_types=[0] * batch_size,
        n_core_active=12,
        n_pool_items=14,
        n_cands_active=5,
        empty_pool_rows=tuple(range(0, batch_size, 3)),
        seed=604,
        device=device,
    )
    b_mix["tok_ints"][:2].zero_()
    b_mix["pool_ids"][:2].zero_()
    b_mix["cand_mask"][:2] = 0.0
    b_mix["cand_mask"][:2, 0] = 1.0
    b_mix["cand_mask"][2:4] = 0.0
    cases.append(("mixed_zero_core_ent_cand", b_mix))

    # 6. All cand_cnt == 0
    b_noc = {k: v.clone() for k, v in b_emp.items()}
    b_noc["cand_mask"].zero_()
    cases.append(("all_cand_zero", b_noc))

    return cases


def test_edge_cases_packed_and_jagged_parity_no_nans() -> None:
    torch.manual_seed(600)
    cfg = _make_cfg(use_sdpa=torch.cuda.is_available(), use_future_head=True)
    net_cpu = build_unified_model(cfg).eval()
    _wake_residual_gates(net_cpu, std=0.05)

    for name, b in _build_edge_batches(8, torch.device("cpu")):
        with torch.inference_mode():
            op = net_cpu.forward_packed(b, hl_detach=True, use_priv=True, compute_aux=False)
            od = net_cpu.forward_dense(b, hl_detach=True, use_priv=True, compute_aux=False)
        for key in ("logits", "v_pub", "v_priv", "value"):
            assert torch.isfinite(op[key]).all(), f"CPU edge {name} {key} non-finite"
            assert float((op[key] - od[key]).abs().max().item()) < 1e-5, f"CPU edge {name} {key} mismatch"

    if _probe_flash_attn_jagged():
        dev = torch.device("cuda")
        net_cu = net_cpu.to(dev).eval()
        net_cu.encoder._jagged_min_b_train = 64
        net_cu.encoder._jagged_min_b_infer = 64
        for name, b in _build_edge_batches(64, dev):
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                op = net_cu.forward_packed(b, hl_detach=True, use_priv=True, compute_aux=False)
                od = net_cu.forward_dense(b, hl_detach=True, use_priv=True, compute_aux=False)
            for key in ("logits", "v_pub", "v_priv", "value"):
                assert torch.isfinite(op[key]).all(), f"FA2 edge {name} {key} non-finite"
                assert float((op[key] - od[key]).abs().max().item()) <= 5e-2, f"FA2 edge {name} {key} mismatch"


def test_compile_state_dict_clean_and_cuda_graph_runners() -> None:
    torch.manual_seed(707)
    cfg = _make_cfg(use_sdpa=True, use_future_head=True)
    net_cpu = build_unified_model(cfg).eval()
    ok_cpu = net_cpu.enable_compiled_subgraphs()
    assert ok_cpu is True
    assert not any("_orig_mod." in k for k in net_cpu.state_dict().keys())
    assert "core_embed" in net_cpu._compiled_fns
    assert "post_trunk" in net_cpu._compiled_fns
    assert "cand_packed" in net_cpu._compiled_fns
    assert "blocks" in net_cpu._compiled_fns
    net_cpu.disable_compiled_subgraphs()
    assert not any("_orig_mod." in k for k in net_cpu.state_dict().keys())

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for StaticGraphInference / PolicyArgmaxGraphInference test")

    dev = torch.device("cuda")
    net = build_unified_model(cfg).to(dev).eval()
    _wake_residual_gates(net, std=0.05)

    # If Triton is installed (e.g. Linux), enable compiled subgraphs and ensure B>=65 gate & CUDA graphs still work
    if importlib.util.find_spec("triton") is not None:
        assert net.enable_compiled_subgraphs()
        assert not any("_orig_mod." in k for k in net.state_dict().keys())

    pool = torch.cuda.graph_pool_handle()
    cap_s = torch.cuda.Stream(device=dev)
    sgi = StaticGraphInference(net, dev, buckets=(4, 8), graph_pool=pool, cap_stream=cap_s)
    pagi = PolicyArgmaxGraphInference(net, dev, buckets=(4, 8), graph_pool=pool, cap_stream=cap_s)

    for b_sz in (3, 7):
        b = _make_rich_batch(b_sz, decision_types=[0 if i % 2 == 0 else 1 for i in range(b_sz)], seed=710 + b_sz, device=dev)
        with torch.inference_mode():
            ref = net.forward_dense(b, hl_detach=True, use_priv=True, compute_aux=False)
        got = sgi(b, use_priv=True, use_bf16=False)
        assert not sgi._disabled
        assert float((got["logits"] - ref["logits"]).abs().max().item()) < 1e-4
        assert float((got["v_pub"] - ref["v_pub"]).abs().max().item()) < 1e-4
        acts = pagi.run_argmax_list(b, use_bf16=False)
        assert not pagi._disabled
        assert acts == ref["logits"].argmax(dim=-1).cpu().tolist()

    # Verify B >= 65 compile gate in eval mode & strictly uncompiled dense/static_infer
    net_gate = build_unified_model(cfg).to(dev).eval()
    core_hits = [0]
    orig_core_fn = net_gate.encoder.core_embed_forward

    def _spy_core(tok_ints, tok_feats, content):
        core_hits[0] += 1
        return orig_core_fn(tok_ints, tok_feats, content)

    net_gate._compiled_fns["core_embed"] = _spy_core
    net_gate._compiled_has_triton = True
    b64 = _make_rich_batch(64, decision_types=[0] * 64, seed=720, device=dev)
    b65 = _make_rich_batch(65, decision_types=[0] * 65, seed=721, device=dev)
    with torch.inference_mode():
        core_hits[0] = 0
        _ = net_gate.forward_packed(b64, hl_detach=True, use_priv=False, compute_aux=False)
        assert core_hits[0] == 0, "eval B=64 must not trigger compiled subgraphs"

        _ = net_gate.forward_packed(b65, hl_detach=True, use_priv=False, compute_aux=False)
        assert core_hits[0] == 1, "eval B=65 must trigger compiled subgraphs"

        core_hits[0] = 0
        _ = net_gate.forward_dense(b65, hl_detach=True, use_priv=False, compute_aux=False)
        _ = net_gate.forward_static_infer(b65, use_priv=False, compute_values=True)
        assert core_hits[0] == 0, "forward_dense / forward_static_infer must stay strictly uncompiled"


def test_sync_counter_zero_item_nonzero_and_at_most_one_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(808)
    _probe_flash_attn_jagged()  # warm cached probe outside measurement window
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_cfg(use_sdpa=torch.cuda.is_available(), use_future_head=True)
    net = build_unified_model(cfg).to(dev).eval()
    _wake_residual_gates(net, std=0.05)

    counts = {"item": 0, "nonzero": 0, "tolist": 0, "cpu": 0}
    orig_item = torch.Tensor.item
    orig_nonzero_t = torch.Tensor.nonzero
    orig_nonzero_fn = torch.nonzero
    orig_tolist = torch.Tensor.tolist
    orig_cpu = torch.Tensor.cpu

    def spy_item(self, *args, **kwargs):
        counts["item"] += 1
        return orig_item(self, *args, **kwargs)

    def spy_nonzero_t(self, *args, **kwargs):
        counts["nonzero"] += 1
        return orig_nonzero_t(self, *args, **kwargs)

    def spy_nonzero_fn(t, *args, **kwargs):
        counts["nonzero"] += 1
        return orig_nonzero_fn(t, *args, **kwargs)

    def spy_tolist(self, *args, **kwargs):
        counts["tolist"] += 1
        return orig_tolist(self, *args, **kwargs)

    def spy_cpu(self, *args, **kwargs):
        counts["cpu"] += 1
        return orig_cpu(self, *args, **kwargs)

    for b_sz in (16, 68):
        b_no = _make_rich_batch(
            b_sz,
            decision_types=[0 if i % 2 == 0 else 1 for i in range(b_sz)],
            n_core_active=14,
            n_pool_items=24,
            n_cands_active=10,
            empty_pool_rows=(0, 5),
            seed=810 + b_sz,
            device=dev,
        )
        b_with = _attach_v2_counts({k: v.clone() for k, v in b_no.items()})

        monkeypatch.setattr(torch.Tensor, "item", spy_item)
        monkeypatch.setattr(torch.Tensor, "nonzero", spy_nonzero_t)
        monkeypatch.setattr(torch, "nonzero", spy_nonzero_fn)
        monkeypatch.setattr(torch.Tensor, "tolist", spy_tolist)
        monkeypatch.setattr(torch.Tensor, "cpu", spy_cpu)
        try:
            # 1. With _v2_counts provided -> 0 item, 0 nonzero, 0 tolist, 0 cpu
            for k in counts:
                counts[k] = 0
            with torch.inference_mode(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                _ = net.forward_packed(b_with, hl_detach=True, use_priv=True, compute_aux=True)
            assert counts["item"] == 0, f"Unexpected .item() with _v2_counts at B={b_sz}: {counts}"
            assert counts["nonzero"] == 0, f"Unexpected .nonzero() with _v2_counts at B={b_sz}: {counts}"
            assert counts["tolist"] == 0, f"Unexpected .tolist() with _v2_counts at B={b_sz}: {counts}"
            assert counts["cpu"] == 0, f"Unexpected .cpu() with _v2_counts at B={b_sz}: {counts}"

            # 2. Without _v2_counts -> 0 item, 0 nonzero, 0 tolist, at most 1 combined .cpu()
            for k in counts:
                counts[k] = 0
            with torch.inference_mode(), torch.amp.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                _ = net.forward_packed(b_no, hl_detach=True, use_priv=True, compute_aux=True)
            assert counts["item"] == 0, f"Unexpected .item() without _v2_counts at B={b_sz}: {counts}"
            assert counts["nonzero"] == 0, f"Unexpected .nonzero() without _v2_counts at B={b_sz}: {counts}"
            assert counts["tolist"] == 0, f"Unexpected .tolist() without _v2_counts at B={b_sz}: {counts}"
            assert counts["cpu"] <= 1, f"Expected <= 1 .cpu() without _v2_counts at B={b_sz}, got {counts}"
        finally:
            monkeypatch.undo()


def test_s1_audit_regressions_empty_jagged_sdpa_mismatch_and_fh_sig() -> None:
    from slay_next.models.v2.jagged import build_encoder_jagged_meta

    dev_cpu = torch.device("cpu")
    empty_counts = np.zeros((0, V2_COUNTS_COLS), dtype=np.int32)
    empty_meta = build_encoder_jagged_meta(empty_counts, dev_cpu)
    assert empty_meta.n_trunk_tot == 0 and empty_meta.n_ent_tot == 0

    cfg = _make_cfg(use_sdpa=True, use_future_head=True)
    net = build_unified_model(cfg).eval()
    _wake_residual_gates(net, std=0.05)

    # Toggle fh_detach / fh_pred after compile registration -> _compiled_fh_mods stays original
    orig_fh = (net.fh_pred, net.fh_res, bool(net.cfg.fh_detach))
    assert net.enable_compiled_subgraphs()
    assert net._compiled_fh_mods == orig_fh
    net.cfg.fh_detach = not orig_fh[2]
    assert net._compiled_fh_mods[2] == orig_fh[2]
    net.cfg.fh_detach = orig_fh[2]
    net.disable_compiled_subgraphs()

    # core=0 & ent>0 & cand>0 forward+backward parity
    b_zero_core = _make_rich_batch(
        8,
        decision_types=[0] * 8,
        n_core_active=8,
        n_pool_items=12,
        n_cands_active=5,
        seed=901,
        device=dev_cpu,
    )
    b_zero_core["tok_ints"].zero_()
    _attach_v2_counts(b_zero_core)
    net.train()
    net.zero_grad(set_to_none=True)
    op = net.forward_packed(b_zero_core, hl_detach=False, use_priv=True, compute_aux=True)
    loss_p = op["logits"][b_zero_core["cand_mask"] >= 0.5].pow(2).mean() + op["v_pub"].pow(2).mean()
    loss_p.backward()
    assert torch.isfinite(op["logits"]).all()
    gp = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}
    net.zero_grad(set_to_none=True)
    od = net.forward_dense(b_zero_core, hl_detach=False, use_priv=True, compute_aux=True)
    loss_d = od["logits"][b_zero_core["cand_mask"] >= 0.5].pow(2).mean() + od["v_pub"].pow(2).mean()
    loss_d.backward()
    assert float((op["logits"] - od["logits"]).abs().max().item()) < 1e-5
    for n, g_val in gp.items():
        assert torch.allclose(g_val, net.get_parameter(n).grad, atol=1e-5, rtol=1e-4), f"Grad mismatch on {n}"

    # Verify jagged_ctx without v2_counts fails cleanly unless populated
    b_stub = _make_rich_batch(
        4, decision_types=[0] * 4, n_core_active=6, n_pool_items=6, n_cands_active=4, seed=902, device=dev_cpu
    )
    _attach_v2_counts(b_stub)
    content = net.encoder.content_table_emb(torch.float32)
    _, h_c, c_val, e_m, e_v, g_v, _ = net.encoder.forward_with_jagged_ctx(
        b_stub["tok_ints"],
        b_stub["tok_feats"].float(),
        b_stub["pool_ids"],
        b_stub["pool_feats"].float(),
        b_stub["pool_counts"].float(),
        b_stub["mode"].long().view(-1),
        b_stub["decision_type"].long().view(-1),
        v2_counts=b_stub[V2_COUNTS_KEY],
        content=content,
    )
    bad_ctx = {"ent_mem_flat": torch.zeros((0, cfg.d_model)), "ent_row_base": torch.zeros((4,), dtype=torch.long)}
    with pytest.raises(ValueError, match="v2_counts"):
        net.cand_head.forward_packed(
            h_c,
            c_val,
            e_m,
            e_v,
            g_v,
            b_stub["cand_refs"],
            b_stub["cand_feats"].float(),
            b_stub["cand_mask"].float(),
            b_stub["decision_type"].long().view(-1),
            content,
            jagged_ctx=bad_ctx,
            v2_counts=None,
        )

    if _probe_flash_attn_jagged():
        dev = torch.device("cuda")
        net_cu = build_unified_model(cfg).to(dev).eval()
        net_cu.encoder._jagged_min_b_train = 64
        net_cu.encoder._jagged_min_b_infer = 64
        _wake_residual_gates(net_cu, std=0.05)
        b_gpu = _make_rich_batch(
            64,
            decision_types=[0 if i % 2 == 0 else 1 for i in range(64)],
            n_core_active=14,
            n_pool_items=24,
            n_cands_active=10,
            seed=903,
            device=dev,
        )
        _attach_v2_counts(b_gpu)
        net_cu.cand_head.set_sdpa_enabled(False)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            op_m = net_cu.forward_packed(b_gpu, hl_detach=True, use_priv=True, compute_aux=False)
            od_m = net_cu.forward_dense(b_gpu, hl_detach=True, use_priv=True, compute_aux=False)
        assert float((op_m["logits"] - od_m["logits"]).abs().max().item()) <= 5e-2

        # Jagged FA2 backward with core=0 & ent>0 & cand>0
        net_cu2 = build_unified_model(cfg).to(dev).train()
        net_cu2.encoder._jagged_min_b_train = 64
        net_cu2.encoder._jagged_min_b_infer = 64
        _wake_residual_gates(net_cu2, std=0.05)
        b_zc_cu = _make_rich_batch(
            64,
            decision_types=[0] * 64,
            n_core_active=8,
            n_pool_items=16,
            n_cands_active=6,
            seed=904,
            device=dev,
        )
        b_zc_cu["tok_ints"].zero_()
        _attach_v2_counts(b_zc_cu)
        net_cu2.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ozc = net_cu2.forward_packed(b_zc_cu, hl_detach=False, use_priv=True, compute_aux=True)
            lzc = ozc["logits"][b_zc_cu["cand_mask"] >= 0.5].pow(2).mean() + ozc["v_pub"].pow(2).mean()
        lzc.backward()
        assert torch.isfinite(ozc["logits"]).all()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in net_cu2.parameters())
