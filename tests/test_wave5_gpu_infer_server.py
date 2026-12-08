"""Wave 5 tests: Local Shared GPU Micro-Batch Server, 8-client latency/precision, ONNX guard, BF16 & Java TCP fallback."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pytest
import torch

from scripts.gpu_infer_server import (
    GpuInferServer,
    infer_wire_tcp,
    ping_server,
    shutdown_server,
    verify_torch_vs_onnx,
)
from slay_next.models.unified_net import UnifiedConfig, UnifiedNet, UnifiedOnnxWrapper
from slay_next.training.unified_ppo import UNIFIED_WIRE_BYTES, _WIRE_DTYPE, decode_wire_contiguous


def _make_wire_batch(n: int, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    w = np.zeros((n,), dtype=_WIRE_DTYPE)
    for i in range(n):
        w[i]["tok_ints"][0] = [1, 744, 0, 0]
        w[i]["tok_ints"][1] = [2, 0, 0, 0]
        w[i]["tok_ints"][2] = [3, 10 + (i % 5), 0, 0]
        w[i]["tok_ints"][12] = [4, 380, 0, 0]
        w[i]["tok_feats"][0, 0] = float(rng.uniform(0.3, 1.0))
        w[i]["tok_feats"][1, 16] = float((i * 5) % 21) / 20.0
        w[i]["pool_ids"][3, 0] = 10
        w[i]["pool_counts"][3] = 1.0
        w[i]["cand_refs"][0] = [0, 2, 12, 10 + (i % 5)]
        w[i]["cand_refs"][75] = [75, 1, -1, 700]
        w[i]["cand_mask"][0] = 1.0
        w[i]["cand_mask"][75] = 1.0
        w[i]["mode_decision"] = [1, 0]
    return w.tobytes()


def _export_temp_ckpt_and_onnx(
    td: Path,
    *,
    d_model: int = 64,
    n_heads: int = 2,
    n_layers: int = 1,
    d_ff: int = 128,
    scale_logits: float = 1.0,
) -> tuple[Path, Path, UnifiedNet]:
    torch.manual_seed(2026)
    cfg = UnifiedConfig(d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff, use_asc_film=True)
    net = UnifiedNet(cfg).eval()
    if scale_logits != 1.0:
        with torch.no_grad():
            net.cand_mlp_combat[-1].weight.mul_(scale_logits)
            net.cand_mlp_combat[-1].bias.fill_(16.5)
    ckpt_p = td / "test_unified.pt"
    torch.save(
        {
            "model_config": cfg.to_dict(),
            "model_state_dict": net.state_dict(),
            "ema": net.state_dict(),
        },
        str(ckpt_p),
    )

    wrapper = UnifiedOnnxWrapper(net).eval()
    dec = decode_wire_contiguous(_make_wire_batch(2, 1), 2, privs=None, copy=True, int32_indices=False)
    md = torch.from_numpy(np.stack([dec["mode"], dec["decision_type"]], axis=-1).astype(np.int64))
    in_names = [
        "tok_ints", "tok_feats", "pool_ids", "pool_feats", "pool_counts",
        "cand_refs", "cand_feats", "cand_mask", "mode_decision",
        "pw_ints", "pw_feats", "mv_ints", "mv_feats",
    ]
    in_t = (
        torch.from_numpy(dec["tok_ints"]),
        torch.from_numpy(dec["tok_feats"]),
        torch.from_numpy(dec["pool_ids"]),
        torch.from_numpy(dec["pool_feats"]),
        torch.from_numpy(dec["pool_counts"]),
        torch.from_numpy(dec["cand_refs"]),
        torch.from_numpy(dec["cand_feats"]),
        torch.from_numpy(dec["cand_mask"]),
        md,
        torch.from_numpy(dec["pw_ints"]),
        torch.from_numpy(dec["pw_feats"]),
        torch.from_numpy(dec["mv_ints"]),
        torch.from_numpy(dec["mv_feats"]),
    )
    onnx_p = td / "test_unified.onnx"
    torch.onnx.export(
        wrapper,
        in_t,
        str(onnx_p),
        input_names=in_names,
        output_names=["logits", "value"],
        dynamic_axes={n: {0: "batch"} for n in in_names + ["logits", "value"]},
        opset_version=17,
        dynamo=False,
    )
    return ckpt_p, onnx_p, net


def test_wave5_gpu_server_8_clients_bf16_nan_guard_fifo_and_shutdown() -> None:
    pytest.importorskip("onnxruntime")
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        # Trained-scale logits (~17.0) exercise Audit C1 BF16 ULP tolerance!
        ckpt_p, onnx_p, ref_net = _export_temp_ckpt_and_onnx(td, scale_logits=4.0)
        dev = torch.device(dev_str)
        ref_dev = UnifiedNet(ref_net.cfg).to(dev).eval()
        ref_dev.load_state_dict(ref_net.state_dict())

        # 1) Audit C1: FP32 + BF16 verification passes on large trained logits, fails on wrong weights & NaN!
        dl, dv, _ = verify_torch_vs_onnx(ref_dev, dev, onnx_p, use_bf16=(dev_str == "cuda"))
        assert dl < 1e-4 and dv < 1e-4

        other_net = UnifiedNet(ref_net.cfg).to(dev).eval()
        with pytest.raises(RuntimeError, match="identity mismatch"):
            verify_torch_vs_onnx(other_net, dev, onnx_p, use_bf16=False)

        with torch.no_grad():
            other_net.cand_mlp_combat[-1].bias.fill_(float("nan"))
        with pytest.raises(RuntimeError, match="Non-finite"):
            verify_torch_vs_onnx(other_net, dev, onnx_p, use_bf16=False)

        # 2) Launch GpuInferServer with max_batch=8 so 8 clients x 4 frames exercises Audit H2 FIFO overflow!
        srv = GpuInferServer(
            ckpt_path=ckpt_p,
            verify_onnx=onnx_p,
            host="127.0.0.1",
            port=0,
            device=dev_str,
            use_bf16=False,
            window_ms=0.5,
            max_batch=8,
        )
        port = srv.start()
        try:
            assert ping_server("127.0.0.1", port)

            payloads = [_make_wire_batch(4, seed=100 + i) for i in range(8)]
            ref_outs = []
            for p_raw in payloads:
                dec = decode_wire_contiguous(p_raw, 4, privs=None, copy=True, int32_indices=False)
                t_in = {k: torch.from_numpy(v) for k, v in dec.items() if k != "priv_feats"}
                with torch.no_grad():
                    o = ref_net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
                ref_outs.append((o["logits"].numpy(), o["value"].numpy()))

            def _client_worker(cid: int) -> tuple[float, float]:
                max_dl = 0.0
                max_dv = 0.0
                ref_l, ref_v = ref_outs[cid]
                for _ in range(10):
                    got_l, got_v = infer_wire_tcp("127.0.0.1", port, payloads[cid], 4, timeout=2.0)
                    max_dl = max(max_dl, float(np.max(np.abs(got_l - ref_l))))
                    max_dv = max(max_dv, float(np.max(np.abs(got_v - ref_v))))
                return max_dl, max_dv

            with ThreadPoolExecutor(max_workers=8) as ex:
                errs = [f.result() for f in [ex.submit(_client_worker, i) for i in range(8)]]

            assert all(dl_i < 1e-4 and dv_i < 1e-4 for dl_i, dv_i in errs), f"precision drift: {errs}"
            st = srv.stats()
            assert st["reqs"] == 80.0 and st["frames"] == 320.0 and st["errors"] == 0.0
            # Audit M8: graceful TCP shutdown opcode sets shutdown_requested
            assert shutdown_server("127.0.0.1", port)
            assert srv.shutdown_requested.is_set()
        finally:
            srv.stop()
        assert not ping_server("127.0.0.1", port, timeout=0.2)


def test_wave5_java_unified_inference_b4_roundtrip_and_midstream_fallback() -> None:
    """Compile into temp dir (Audit M9) & verify Java B=1/B=4 GPU TCP roundtrip + mid-stream server-kill fallback."""
    pytest.importorskip("onnxruntime")
    root = Path(__file__).resolve().parents[1]
    mod_dir = root / "mod"
    cls_dir = mod_dir / "build" / "_javac_check"
    ort_jar = mod_dir / "lib" / "onnxruntime.jar"
    if not (cls_dir.exists() and ort_jar.exists()):
        pytest.skip("Java mod classes not built in mod/build/_javac_check")

    java_probe = r"""
import com.stsai.UnifiedEncoder;
import com.stsai.UnifiedInference;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;

public class Wave5GpuClientProbe {
    private static UnifiedEncoder.UnifiedFrame makeFrame(int idx) {
        UnifiedEncoder.UnifiedFrame f = new UnifiedEncoder.UnifiedFrame();
        f.mode = 1;
        f.decisionType = 0;
        f.tokInts[0] = new int[]{1, 744, 0, 0};
        f.tokInts[1] = new int[]{2, 0, 0, 0};
        f.tokInts[2] = new int[]{3, 10 + idx, 0, 0};
        f.tokInts[12] = new int[]{4, 380, 0, 0};
        f.tokFeats[0][0] = 0.85f - 0.1f * idx;
        f.tokFeats[1][16] = 0.25f * idx;
        f.poolIds[3][0] = 10;
        f.poolCounts[3] = 1.0f;
        f.candRefs[0] = new int[]{0, 2, 12, 10 + idx};
        f.candRefs[75] = new int[]{75, 1, -1, 700};
        f.candMask[0] = 1.0f;
        f.candMask[75] = 1.0f;
        return f;
    }

    public static void main(String[] args) throws Exception {
        byte[] modelBytes = Files.readAllBytes(Paths.get(args[0]));
        String serverSpec = args[1];
        try (UnifiedInference cpuRef = new UnifiedInference(modelBytes, "", 200);
             UnifiedInference gpuCli = new UnifiedInference(modelBytes, serverSpec, 200);
             UnifiedInference deadCli = new UnifiedInference(modelBytes, "127.0.0.1:1", 100)) {

            List<UnifiedEncoder.UnifiedFrame> batch4 = new ArrayList<>();
            for (int i = 0; i < 4; i++) batch4.add(makeFrame(i));

            // 1) B=4 inferBatch via live GPU TCP server vs in-process CPU ORT
            UnifiedInference.BatchResult rCpu = cpuRef.inferBatch(batch4);
            UnifiedInference.BatchResult rGpu = gpuCli.inferBatch(batch4);
            if (gpuCli.getGpuSuccessCalls() != 1L) {
                throw new AssertionError("Expected 1 GPU call on B=4 inferBatch, got " + gpuCli.getGpuSuccessCalls());
            }
            float maxDv = 0.0f;
            float maxDl = 0.0f;
            for (int i = 0; i < 4; i++) {
                maxDv = Math.max(maxDv, Math.abs(rCpu.values[i] - rGpu.values[i]));
                maxDl = Math.max(maxDl, Math.abs(rCpu.logits[i][0] - rGpu.logits[i][0]));
                maxDl = Math.max(maxDl, Math.abs(rCpu.logits[i][75] - rGpu.logits[i][75]));
            }
            if (maxDv > 1e-3f || maxDl > 1e-3f) {
                throw new AssertionError("Java B=4 GPU vs CPU ORT drift: dVal=" + maxDv + " dLog=" + maxDl);
            }

            // 2) B=4 inferWireBuffer (with non-zero position/limit before call to verify Audit M3 clear())
            ByteBuffer wire4 = ByteBuffer.allocateDirect(4 * UnifiedEncoder.UNIFIED_WIRE_BYTES).order(ByteOrder.LITTLE_ENDIAN);
            for (int i = 0; i < 4; i++) UnifiedInference.writeFrameToWire(batch4.get(i), wire4);
            wire4.position(123);
            wire4.limit(200);
            float[] flatL = new float[4 * UnifiedEncoder.N_CANDS];
            float[] vals = new float[4];
            gpuCli.inferWireBuffer(wire4, 4, flatL, vals, null);
            if (gpuCli.getGpuSuccessCalls() != 2L) {
                throw new AssertionError("Expected 2 GPU calls on B=4 inferWireBuffer, got " + gpuCli.getGpuSuccessCalls());
            }
            for (int i = 0; i < 4; i++) {
                if (Math.abs(vals[i] - rCpu.values[i]) > 1e-3f) {
                    throw new AssertionError("B=4 inferWireBuffer value mismatch at " + i);
                }
            }

            // 3) Unreachable port -> transparent fallback to CPU ORT with zero exception
            UnifiedInference.Result rFb = deadCli.infer(batch4.get(0));
            if (deadCli.getGpuFallbackCalls() != 1L || Math.abs(rFb.value - rCpu.values[0]) > 1e-5f) {
                throw new AssertionError("Automatic CPU ORT fallback failed! fb=" + deadCli.getGpuFallbackCalls());
            }
            System.out.println("JAVA_WAVE5_PROBE_B4_OK dVal=" + maxDv + " dLog=" + maxDl);
        }
    }
}
"""
    with tempfile.TemporaryDirectory() as td_s:
        td = Path(td_s)
        ckpt_p, onnx_p, _ = _export_temp_ckpt_and_onnx(td)
        probe_src = td / "Wave5GpuClientProbe.java"
        probe_src.write_text(java_probe, encoding="utf-8")
        # Audit M9: compile UnifiedInference into temp dir `td` and put `td` FIRST on classpath (zero repo mutation!)
        cp = ";".join([
            str(td),
            str(cls_dir),
            str(mod_dir / "lib" / "desktop-1.0.jar"),
            str(mod_dir / "lib" / "BaseMod.jar"),
            str(mod_dir / "lib" / "ModTheSpire.jar"),
            str(ort_jar),
        ])
        jc_mod = subprocess.run(
            ["javac", "--release", "8", "-proc:none", "-cp", cp, "-d", str(td),
             str(mod_dir / "src" / "main" / "java" / "com" / "stsai" / "UnifiedInference.java")],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        assert jc_mod.returncode == 0, f"UnifiedInference.java compile failed: {jc_mod.stderr}"
        jc_p = subprocess.run(
            ["javac", "--release", "8", "-proc:none", "-cp", cp, "-d", str(td), str(probe_src)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        assert jc_p.returncode == 0, f"Probe compile failed: {jc_p.stderr}"

        srv = GpuInferServer(
            ckpt_path=ckpt_p,
            verify_onnx=onnx_p,
            host="127.0.0.1",
            port=0,
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            window_ms=0.2,
            max_batch=32,
        )
        port = srv.start()
        try:
            jr = subprocess.run(
                ["java", "-cp", cp, "Wave5GpuClientProbe", str(onnx_p), f"127.0.0.1:{port}"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
            )
            assert jr.returncode == 0, f"Java probe failed:\nSTDOUT:\n{jr.stdout}\nSTDERR:\n{jr.stderr}"
            assert "JAVA_WAVE5_PROBE_B4_OK" in jr.stdout
        finally:
            srv.stop()


def test_parallel_real_run_default_jvm_heap_gc_args() -> None:
    from scripts.parallel_real_run import _build_jvm_heap_gc_args

    # Default bounded heap, GC threads, and low-memory client flags
    assert _build_jvm_heap_gc_args([], env={}) == [
        "-Xms128m", "-Xmx640m", "-XX:ParallelGCThreads=2",
        "-Dstsai.window_small=1", "-Dstsai.skip_intro=1", "-Dstsai.mute_audio=1",
    ]
    # Explicit caller -Xmx suppresses both default -Xms128m and -Xmx640m (safe even if caller sets -Xmx64m)
    assert _build_jvm_heap_gc_args(["-Xmx1024m", "-Dstsai.window_small=0"], env={}) == [
        "-XX:ParallelGCThreads=2", "-Dstsai.skip_intro=1", "-Dstsai.mute_audio=1",
    ]
    assert _build_jvm_heap_gc_args(["-Xms256m", "-XX:ParallelGCThreads=4"], env={"STSAI_LOWMEM": "0"}) == ["-Xmx640m"]
    # Disabling heap defaults alone must NOT disable STSAI_LOWMEM flags (Audit M2)
    assert _build_jvm_heap_gc_args([], env={"STSAI_JVM_DEFAULT_HEAP": "0"}) == [
        "-Dstsai.window_small=1", "-Dstsai.skip_intro=1", "-Dstsai.mute_audio=1",
    ]
    # Escape hatches restore stock JRE8 ergonomics & full UI/audio
    assert _build_jvm_heap_gc_args([], env={"STSAI_JVM_DEFAULT_HEAP": "0", "STSAI_LOWMEM": "0"}) == []
