"""Wave 5 (P4): Lightweight Local Shared GPU Micro-Batch Inference Server (`127.0.0.1` TCP).

Serves 1..16 concurrent Slay the Spire Java clients over a compact little-endian binary TCP
protocol using the exact 17,804-byte public wire frame (`UNIFIED_WIRE_BYTES = 17804`,
strictly 13 public / 0 `priv` inputs):

  Request:  [uint32 magic=0x53545335][uint32 B][B * 17804 raw wire bytes]
            (B == 0 is a health-check PING; B == 0xFFFFFFFF requests graceful SHUTDOWN)
  Response: [uint32 magic=0x53545335][uint32 status][uint32 B]
            [B * 76 float32 logits][B float32 values]  (status == 0 means OK)

When paired with `UnifiedInference.java` (`-Dstsai.gpu_server=127.0.0.1:<port>`), all Steam
instances share a single RTX 4060 GPU micro-batching queue (`~0.5ms` coalescing window),
unlocking larger models (`384/6`–`512/6`) and deeper live search while transparently falling
back to in-process CPU ONNX Runtime if the server is absent or times out (`>200ms`).
"""
from __future__ import annotations

import argparse
from collections import deque
import ctypes
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import queue
import signal
import socket
import struct
import sys
import threading
import time
import traceback
from typing import Any, Callable
import zipfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.models.factory import UnifiedModel, load_unified_checkpoint
from slay_next.models.unified_net import StaticGraphInference
from slay_next.training.unified_ppo import PinnedWireStaging, UNIFIED_WIRE_BYTES, decode_wire_contiguous

MAGIC = 0x53545335  # "STS5"
OP_SHUTDOWN = 0xFFFFFFFF
MAX_BATCH_HARD = 64
N_CANDS = 76
REQ_HDR_STRUCT = struct.Struct("<II")
RESP_HDR_STRUCT = struct.Struct("<III")


def _recv_exact(sock: socket.socket, n: int, *, allow_idle_timeout: bool = False) -> bytes | None:
    """Read exactly `n` bytes; raise `socket.timeout` ONLY when `got == 0` and `allow_idle_timeout`."""
    if n <= 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        try:
            chunk = sock.recv_into(view[got:], n - got)
        except socket.timeout:
            if got == 0 and allow_idle_timeout:
                raise
            # Partial frame timeout -> framing is broken; caller must close connection (Audit M5)
            return None
        if chunk <= 0:
            return None
        got += chunk
    return bytes(buf)


def _load_onnx_bytes(path_or_jar: Path) -> bytes:
    if path_or_jar.suffix.lower() == ".jar":
        with zipfile.ZipFile(path_or_jar, "r") as zf:
            return zf.read("unified_model.onnx")
    return path_or_jar.read_bytes()


def _check_onnx_public_contract(sess: Any, source_label: str) -> None:
    from slay_next.export.export_onnx import UNIFIED_INPUT_NAMES

    in_names = [i.name for i in sess.get_inputs()]
    if any("priv" in n.lower() for n in in_names) or tuple(in_names) != tuple(UNIFIED_INPUT_NAMES):
        raise RuntimeError(f"ONNX contract violation in {source_label}: inputs={in_names}")


def verify_torch_vs_onnx(
    net: UnifiedModel,
    device: torch.device,
    onnx_path_or_jar: Path,
    *,
    use_bf16: bool = False,
    tol: float = 5e-3,
) -> tuple[float, float, str]:
    """Verify loaded PyTorch `UnifiedNet` matches deployed `unified_model.onnx` before serving.

    Always verifies exact weight identity in FP32 with explicit `isfinite` guards (Audit C1),
    and when `use_bf16=True` runs an additional BF16 sanity pass checking finiteness,
    relative+absolute tolerance (`rtol=2e-2, atol=5e-2`), and argmax agreement.
    """
    import onnxruntime as ort
    from slay_next.training.unified_ppo import _WIRE_DTYPE

    raw_onnx = _load_onnx_bytes(onnx_path_or_jar)
    sha = hashlib.sha256(raw_onnx).hexdigest()
    sess = ort.InferenceSession(raw_onnx, providers=["CPUExecutionProvider"])
    _check_onnx_public_contract(sess, str(onnx_path_or_jar))

    # Deterministic 2-frame synthetic wire batch (A0 combat + A5 macro)
    w = np.zeros((2,), dtype=_WIRE_DTYPE)
    w[0]["tok_ints"][0] = [1, 744, 0, 0]
    w[0]["tok_ints"][1] = [2, 0, 0, 0]
    w[0]["tok_ints"][2] = [3, 10, 0, 0]
    w[0]["tok_ints"][12] = [4, 380, 0, 0]
    w[0]["tok_feats"][0, 0] = 0.80
    w[0]["tok_feats"][1, 16] = 0.0
    w[0]["pool_ids"][3, 0] = 10
    w[0]["pool_counts"][3] = 1.0
    w[0]["cand_refs"][0] = [0, 2, 12, 10]
    w[0]["cand_refs"][75] = [75, 1, -1, 700]
    w[0]["cand_mask"][0] = 1.0
    w[0]["cand_mask"][75] = 1.0
    w[0]["mode_decision"] = [1, 0]
    w[0]["pw_ints"][0] = [1, 768]
    w[0]["pw_feats"][0] = [0.3, 1.0, 0.25, 1.0]
    w[0]["mv_ints"][0] = [12, 1]
    w[0]["mv_feats"][0] = [1.0, 1.0, 0.24, 0.2, 0.2, 0.0, 0.0, 0.0]

    w[1]["tok_ints"][0] = [1, 744, 0, 0]
    w[1]["tok_ints"][1] = [2, 0, 0, 0]
    w[1]["tok_ints"][29] = [7, 730, 0, 0]
    w[1]["tok_feats"][0, 0] = 0.60
    w[1]["tok_feats"][1, 16] = 0.25
    w[1]["pool_ids"][3, 0] = 10
    w[1]["pool_counts"][3] = 1.0
    w[1]["cand_refs"][0] = [0, 29, -1, 730]
    w[1]["cand_mask"][0] = 1.0
    w[1]["mode_decision"] = [1, 1]

    raw_b = w.tobytes()
    dec = decode_wire_contiguous(raw_b, 2, privs=None, copy=True, int32_indices=False)
    md = np.stack([dec["mode"], dec["decision_type"]], axis=-1).astype(np.int64)
    ort_feed = {
        "tok_ints": dec["tok_ints"].astype(np.int64),
        "tok_feats": dec["tok_feats"].astype(np.float32),
        "pool_ids": dec["pool_ids"].astype(np.int64),
        "pool_feats": dec["pool_feats"].astype(np.float32),
        "pool_counts": dec["pool_counts"].astype(np.float32),
        "cand_refs": dec["cand_refs"].astype(np.int64),
        "cand_feats": dec["cand_feats"].astype(np.float32),
        "cand_mask": dec["cand_mask"].astype(np.float32),
        "mode_decision": md,
        "pw_ints": dec["pw_ints"].astype(np.int64),
        "pw_feats": dec["pw_feats"].astype(np.float32),
        "mv_ints": dec["mv_ints"].astype(np.int64),
        "mv_feats": dec["mv_feats"].astype(np.float32),
    }
    ort_logits, ort_vals = sess.run(None, ort_feed)
    ort_vals = np.asarray(ort_vals, dtype=np.float32).reshape(-1)
    legal = dec["cand_mask"] >= 0.5
    if not (np.all(np.isfinite(ort_logits[legal])) and np.all(np.isfinite(ort_vals))):
        raise RuntimeError(f"Non-finite ORT output in {onnx_path_or_jar} (sha={sha[:12]})")

    t_in = {k: torch.from_numpy(v).to(device) for k, v in dec.items() if k != "priv_feats"}
    # Pass 1: Strict FP32 weight-identity verification (never masked by BF16 quantization)
    with torch.inference_mode():
        out_fp32 = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
        pt_logits = out_fp32["logits"].float().cpu().numpy()
        pt_vals = out_fp32["value"].float().cpu().numpy().reshape(-1)

    if not (np.all(np.isfinite(pt_logits[legal])) and np.all(np.isfinite(pt_vals))):
        raise RuntimeError(f"Non-finite PyTorch FP32 output vs {onnx_path_or_jar} (sha={sha[:12]})")
    d_logits = float(np.max(np.abs(pt_logits[legal] - ort_logits[legal]))) if np.any(legal) else 0.0
    d_vals = float(np.max(np.abs(pt_vals - ort_vals)))
    if not (np.isfinite(d_logits) and np.isfinite(d_vals)) or d_logits > float(tol) or d_vals > float(tol):
        raise RuntimeError(
            f"GPU server checkpoint/ONNX identity mismatch vs {onnx_path_or_jar} (sha={sha[:12]}): "
            f"max|d_logits|={d_logits:.5f} max|d_value|={d_vals:.5f} > tol={float(tol):.5f}"
        )

    # Pass 2: BF16 numerical sanity when --bf16 is enabled on CUDA
    if bool(use_bf16 and device.type == "cuda"):
        with torch.inference_mode(), torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=True):
            out_bf = net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
            bf_logits = out_bf["logits"].float().cpu().numpy()
            bf_vals = out_bf["value"].float().cpu().numpy().reshape(-1)
        if not (np.all(np.isfinite(bf_logits[legal])) and np.all(np.isfinite(bf_vals))):
            raise RuntimeError(f"Non-finite BF16 output vs {onnx_path_or_jar} (sha={sha[:12]})")
        if not np.allclose(bf_logits[legal], ort_logits[legal], rtol=2e-2, atol=5e-2):
            max_bf = float(np.max(np.abs(bf_logits[legal] - ort_logits[legal])))
            raise RuntimeError(
                f"GPU server BF16 logit drift too large vs {onnx_path_or_jar} (sha={sha[:12]}): max|d|={max_bf:.5f}"
            )
        d_bf_v = float(np.max(np.abs(bf_vals - ort_vals)))
        if not np.isfinite(d_bf_v) or d_bf_v > 5e-2:
            raise RuntimeError(
                f"GPU server BF16 value drift too large vs {onnx_path_or_jar} (sha={sha[:12]}): max|dv|={d_bf_v:.5f}"
            )
    return d_logits, d_vals, sha


@dataclass
class _InferReq:
    raw_bytes: bytes
    batch_size: int
    event: threading.Event = field(default_factory=threading.Event)
    logits: np.ndarray | None = None
    values: np.ndarray | None = None
    error: str | None = None


class GpuInferServer:
    """Multi-client micro-batching TCP inference server for `UnifiedNet` (PyTorch CUDA/CPU or ORT)."""

    def __init__(
        self,
        *,
        ckpt_path: Path | None = None,
        onnx_path: Path | None = None,
        verify_onnx: Path | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        device: str = "cuda",
        use_bf16: bool = False,
        window_ms: float = 0.5,
        max_batch: int = 64,
        prefer_ema: bool = True,
        use_cuda_graphs: bool = True,
    ) -> None:
        self.host = str(host)
        self.requested_port = int(port)
        self.window_sec = max(0.0, float(window_ms) / 1000.0)
        self.max_batch = max(1, min(MAX_BATCH_HARD, int(max_batch)))
        self.use_bf16 = bool(use_bf16)
        self.use_cuda_graphs = bool(use_cuda_graphs)

        self._net: UnifiedModel | None = None
        self._graph_runner: StaticGraphInference | None = None
        self._ort_sess: Any = None
        self._device = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
        self._staging: PinnedWireStaging | None = None
        self.model_sha = "unknown"
        self.backend_label = ""

        if ckpt_path is not None:
            # Load checkpoint on CPU first so optimizer states never bloat GPU VRAM (Audit M6)
            net, _payload = load_unified_checkpoint(ckpt_path, device="cpu", prefer_ema=bool(prefer_ema))
            del _payload
            net = net.to(self._device).eval()
            self._net = net
            if self._device.type == "cuda":
                self._staging = PinnedWireStaging(self.max_batch, self._device, include_priv=False)
                if self.use_cuda_graphs:
                    srv_buckets = tuple(
                        sorted({*(b for b in (4, 8, 16, 32, 64) if b < self.max_batch), self.max_batch})
                    )
                    self._graph_runner = StaticGraphInference(net, self._device, buckets=srv_buckets)
            self.model_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()[:16]
            self.backend_label = f"torch:{self._device.type}:{'bf16' if (self.use_bf16 and self._device.type == 'cuda') else 'fp32'}"
            if verify_onnx is not None:
                dl, dv, osha = verify_torch_vs_onnx(net, self._device, verify_onnx, use_bf16=self.use_bf16)
                self.model_sha = f"ckpt={self.model_sha},onnx={osha[:12]}"
                print(
                    f"[GPU-SERVER] ONNX identity verified vs {verify_onnx.name} (sha={osha[:12]}, "
                    f"max|dLogits|={dl:.2e}, max|dVal|={dv:.2e})",
                    flush=True,
                )
            self._warmup_torch()
        elif onnx_path is not None:
            import onnxruntime as ort

            raw_onnx = _load_onnx_bytes(onnx_path)
            self.model_sha = hashlib.sha256(raw_onnx).hexdigest()[:16]
            want_cuda = self._device.type == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers()
            provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if want_cuda else ["CPUExecutionProvider"]
            self._ort_sess = ort.InferenceSession(raw_onnx, providers=provs)
            _check_onnx_public_contract(self._ort_sess, str(onnx_path))
            self.backend_label = f"ort:{self._ort_sess.get_providers()[0]}"
        else:
            raise ValueError("GpuInferServer requires either ckpt_path or onnx_path")

        self._q: queue.Queue[_InferReq | None] = queue.Queue(maxsize=1024)
        self._stop = threading.Event()
        self.shutdown_requested = threading.Event()
        self._srv_sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None
        self._socks_lock = threading.Lock()
        self._active_socks: set[socket.socket] = set()
        self._stats_lock = threading.Lock()
        self.total_reqs = 0
        self.total_batches = 0
        self.total_frames = 0
        self.total_errors = 0
        self._batch_ms: deque[float] = deque(maxlen=50000)
        self.port = 0

    def _warmup_torch(self) -> None:
        if self._net is None:
            return
        if self._graph_runner is not None:
            warm_bs = tuple(self._graph_runner.buckets)
        else:
            warm_bs = tuple(dict.fromkeys((1, min(self.max_batch, 16))))
        for wb in warm_bs:
            self._run_model_batch(bytes(wb * UNIFIED_WIRE_BYTES), wb)
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)

    def _run_model_batch(self, raw_bytes: bytes | bytearray, total_b: int) -> tuple[np.ndarray, np.ndarray]:
        if self._net is not None:
            amp_en = bool(self.use_bf16 and self._device.type == "cuda")
            if self._staging is not None and total_b <= self.max_batch:
                t_in, _ = self._staging.stage_to_device(raw_bytes, total_b, priv_mat=None)
            else:
                dec = decode_wire_contiguous(raw_bytes, total_b, privs=None, copy=True, int32_indices=(self._device.type == "cuda"))
                t_in = {k: torch.from_numpy(v).to(self._device) for k, v in dec.items() if k != "priv_feats"}
            with torch.inference_mode():
                runner = self._graph_runner
                if runner is not None and not getattr(runner, "_disabled", False) and total_b <= int(runner.buckets[-1]):
                    out = runner(t_in, use_priv=False, use_bf16=self.use_bf16)
                else:
                    with torch.amp.autocast(self._device.type, dtype=torch.bfloat16, enabled=amp_en):
                        out = self._net(t_in, hl_detach=True, use_priv=False, compute_aux=False)
                packed = torch.cat(
                    [out["logits"][:total_b].float(), out["value"][:total_b].float().unsqueeze(-1)],
                    dim=-1,
                ).cpu().numpy()
            logits = np.ascontiguousarray(packed[:, :N_CANDS], dtype=np.float32)
            vals = np.ascontiguousarray(packed[:, N_CANDS], dtype=np.float32)
            return logits, vals

        assert self._ort_sess is not None
        dec = decode_wire_contiguous(raw_bytes, total_b, privs=None, copy=True, int32_indices=False)
        md = np.stack([dec["mode"], dec["decision_type"]], axis=-1).astype(np.int64)
        ort_feed = {
            "tok_ints": dec["tok_ints"].astype(np.int64),
            "tok_feats": dec["tok_feats"].astype(np.float32),
            "pool_ids": dec["pool_ids"].astype(np.int64),
            "pool_feats": dec["pool_feats"].astype(np.float32),
            "pool_counts": dec["pool_counts"].astype(np.float32),
            "cand_refs": dec["cand_refs"].astype(np.int64),
            "cand_feats": dec["cand_feats"].astype(np.float32),
            "cand_mask": dec["cand_mask"].astype(np.float32),
            "mode_decision": md,
            "pw_ints": dec["pw_ints"].astype(np.int64),
            "pw_feats": dec["pw_feats"].astype(np.float32),
            "mv_ints": dec["mv_ints"].astype(np.int64),
            "mv_feats": dec["mv_feats"].astype(np.float32),
        }
        logits, vals = self._ort_sess.run(None, ort_feed)
        return (
            np.ascontiguousarray(logits, dtype=np.float32),
            np.ascontiguousarray(vals, dtype=np.float32).reshape(total_b),
        )

    def _worker_loop(self) -> None:
        pending: _InferReq | None = None
        try:
            while not self._stop.is_set():
                if pending is not None:
                    first = pending
                    pending = None
                else:
                    try:
                        first = self._q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                if first is None:
                    break

                batch_reqs = [first]
                total_b = first.batch_size
                deadline = time.perf_counter() + self.window_sec
                while total_b < self.max_batch:
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        break
                    try:
                        nxt = self._q.get(timeout=rem)
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._stop.set()
                        break
                    if total_b + nxt.batch_size > self.max_batch:
                        # Preserve strict FIFO order by holding overflow item for next wave (Audit H2)
                        pending = nxt
                        break
                    batch_reqs.append(nxt)
                    total_b += nxt.batch_size

                t0 = time.perf_counter()
                try:
                    if len(batch_reqs) == 1:
                        joined = batch_reqs[0].raw_bytes
                    else:
                        buf = bytearray(total_b * UNIFIED_WIRE_BYTES)
                        off = 0
                        for req in batch_reqs:
                            nbytes = req.batch_size * UNIFIED_WIRE_BYTES
                            buf[off : off + nbytes] = req.raw_bytes
                            off += nbytes
                        joined = buf
                    logits_all, vals_all = self._run_model_batch(joined, total_b)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    off = 0
                    for req in batch_reqs:
                        b = req.batch_size
                        req.logits = logits_all[off : off + b]
                        req.values = vals_all[off : off + b]
                        req.event.set()
                        off += b
                    with self._stats_lock:
                        self.total_reqs += len(batch_reqs)
                        self.total_batches += 1
                        self.total_frames += total_b
                        self._batch_ms.append(dt_ms)
                except Exception as exc:
                    err_s = f"{type(exc).__name__}: {exc}"
                    with self._stats_lock:
                        self.total_errors += 1
                        err_n = self.total_errors
                    if err_n <= 5:
                        print(f"[GPU-SERVER][ERR #{err_n}] {err_s}", file=sys.stderr, flush=True)
                        traceback.print_exc(file=sys.stderr)
                    for req in batch_reqs:
                        req.error = err_s
                        req.event.set()
        finally:
            # Drain any pending/queued requests so waiting client threads unblock immediately (Audit H3)
            if pending is not None:
                pending.error = "server_stopping"
                pending.event.set()
            while True:
                try:
                    rem_req = self._q.get_nowait()
                except queue.Empty:
                    break
                if rem_req is not None:
                    rem_req.error = "server_stopping"
                    rem_req.event.set()

    def _handle_client(self, conn: socket.socket) -> None:
        with self._socks_lock:
            self._active_socks.add(conn)
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(5.0)
            while not self._stop.is_set():
                try:
                    hdr = _recv_exact(conn, REQ_HDR_STRUCT.size, allow_idle_timeout=True)
                except socket.timeout:
                    continue
                if not hdr:
                    break
                magic, b_sz = REQ_HDR_STRUCT.unpack(hdr)
                if magic != MAGIC:
                    conn.sendall(RESP_HDR_STRUCT.pack(MAGIC, 1, 0))
                    break
                if b_sz == 0:
                    conn.sendall(RESP_HDR_STRUCT.pack(MAGIC, 0, 0))
                    continue
                if b_sz == OP_SHUTDOWN:
                    # Graceful localhost shutdown opcode so Windows callers receive final stats (Audit M8)
                    conn.sendall(RESP_HDR_STRUCT.pack(MAGIC, 0, 0))
                    self.shutdown_requested.set()
                    break
                if b_sz > self.max_batch:
                    conn.sendall(RESP_HDR_STRUCT.pack(MAGIC, 2, 0))
                    break
                payload = _recv_exact(conn, b_sz * UNIFIED_WIRE_BYTES, allow_idle_timeout=False)
                if payload is None:
                    break
                if self._stop.is_set():
                    conn.sendall(RESP_HDR_STRUCT.pack(MAGIC, 3, 0))
                    break
                req = _InferReq(raw_bytes=payload, batch_size=int(b_sz))
                try:
                    self._q.put(req, timeout=1.0)
                except queue.Full:
                    conn.sendall(RESP_HDR_STRUCT.pack(MAGIC, 4, 0))
                    continue
                if self._stop.is_set():
                    req.error = "server_stopping"
                    req.event.set()
                if not req.event.wait(timeout=5.0) or req.error is not None or req.logits is None or req.values is None:
                    conn.sendall(RESP_HDR_STRUCT.pack(MAGIC, 3, 0))
                    continue
                resp = (
                    RESP_HDR_STRUCT.pack(MAGIC, 0, b_sz)
                    + np.ascontiguousarray(req.logits, dtype="<f4").tobytes()
                    + np.ascontiguousarray(req.values, dtype="<f4").tobytes()
                )
                conn.sendall(resp)
        except OSError:
            pass
        finally:
            with self._socks_lock:
                self._active_socks.discard(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _accept_loop(self) -> None:
        assert self._srv_sock is not None
        while not self._stop.is_set():
            try:
                conn, _addr = self._srv_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._handle_client, args=(conn,), daemon=True)
            t.start()

    def start(self) -> int:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.requested_port))
        sock.listen(32)
        sock.settimeout(0.2)
        self._srv_sock = sock
        self.port = int(sock.getsockname()[1])

        self._worker_thread = threading.Thread(target=self._worker_loop, name="gpu_infer_worker", daemon=True)
        self._worker_thread.start()
        self._accept_thread = threading.Thread(target=self._accept_loop, name="gpu_infer_accept", daemon=True)
        self._accept_thread.start()
        return self.port

    def stats(self) -> dict[str, float]:
        with self._stats_lock:
            ms = np.asarray(list(self._batch_ms), dtype=np.float64) if self._batch_ms else np.zeros((0,), dtype=np.float64)
            return {
                "reqs": float(self.total_reqs),
                "batches": float(self.total_batches),
                "frames": float(self.total_frames),
                "errors": float(self.total_errors),
                "avg_batch": float(self.total_frames / max(1, self.total_batches)),
                "p50_ms": float(np.percentile(ms, 50)) if ms.size else 0.0,
                "p95_ms": float(np.percentile(ms, 95)) if ms.size else 0.0,
                "p99_ms": float(np.percentile(ms, 99)) if ms.size else 0.0,
            }

    def stop(self) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        if self._srv_sock is not None:
            try:
                self._srv_sock.close()
            except OSError:
                pass
        with self._socks_lock:
            socks_copy = list(self._active_socks)
        for c in socks_copy:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                c.close()
            except OSError:
                pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)


def ping_server(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(timeout)
            sock.sendall(REQ_HDR_STRUCT.pack(MAGIC, 0))
            hdr = _recv_exact(sock, RESP_HDR_STRUCT.size)
            if not hdr:
                return False
            magic, status, b_sz = RESP_HDR_STRUCT.unpack(hdr)
            return magic == MAGIC and status == 0 and b_sz == 0
    except OSError:
        return False


def shutdown_server(host: str, port: int, timeout: float = 0.5) -> bool:
    """Request graceful shutdown over localhost TCP so server flushes final latency stats."""
    try:
        with socket.create_connection((host, int(port)), timeout=timeout) as sock:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(timeout)
            sock.sendall(REQ_HDR_STRUCT.pack(MAGIC, OP_SHUTDOWN))
            hdr = _recv_exact(sock, RESP_HDR_STRUCT.size)
            if not hdr:
                return False
            magic, status, _ = RESP_HDR_STRUCT.unpack(hdr)
            return magic == MAGIC and status == 0
    except OSError:
        return False


def infer_wire_tcp(host: str, port: int, raw_bytes: bytes, batch_size: int, timeout: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Helper client for tests/benchmarks sending `batch_size` packed 16,396-byte wire frames."""
    with socket.create_connection((host, int(port)), timeout=timeout) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(timeout)
        sock.sendall(REQ_HDR_STRUCT.pack(MAGIC, int(batch_size)) + raw_bytes)
        hdr = _recv_exact(sock, RESP_HDR_STRUCT.size)
        if not hdr:
            raise ConnectionError("EOF reading response header")
        magic, status, b_out = RESP_HDR_STRUCT.unpack(hdr)
        if magic != MAGIC or status != 0 or b_out != int(batch_size):
            raise RuntimeError(f"GPU server error: magic={hex(magic)} status={status} b_out={b_out}")
        logits_raw = _recv_exact(sock, b_out * N_CANDS * 4)
        vals_raw = _recv_exact(sock, b_out * 4)
        if logits_raw is None or vals_raw is None:
            raise ConnectionError("EOF reading response payload")
        logits = np.frombuffer(logits_raw, dtype="<f4").reshape(b_out, N_CANDS).copy()
        vals = np.frombuffer(vals_raw, dtype="<f4").reshape(b_out).copy()
        return logits, vals


_WIN_SYNCHRONIZE = 0x00100000
_WIN_WAIT_TIMEOUT = 0x00000102
_WIN_ERROR_ACCESS_DENIED = 5
_WIN_INVALID_HANDLE_VALUES = (0, None, -1, (1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1)


def _get_win32_kernel32():
    """Return an isolated kernel32 WinDLL handle with explicit 64-bit HANDLE signatures."""
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    return kernel32


def _is_posix_pid_alive(pid: int) -> bool:
    """Check POSIX process liveness via signal 0 without killing or perturbing the target."""
    try:
        os.kill(int(pid), 0)
        return True
    except PermissionError:
        return True
    except (ProcessLookupError, OSError):
        return False


class _ParentPidWatchdog:
    """Daemon watchdog polling parent PID; uses WaitForSingleObject on Win32 to avoid CTRL_C_EVENT."""

    def __init__(
        self,
        parent_pid: int,
        on_parent_exit: Callable[[], None],
        *,
        poll_s: float = 1.0,
        stop_event: threading.Event | None = None,
    ) -> None:
        self.parent_pid = int(parent_pid)
        self._on_parent_exit = on_parent_exit
        self.poll_s = max(0.01, float(poll_s))
        self._stop_event = stop_event if stop_event is not None else threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> threading.Thread | None:
        if self.parent_pid <= 0:
            return None
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        t = threading.Thread(
            target=self.run,
            name=f"parent-pid-watchdog-{self.parent_pid}",
            daemon=True,
        )
        self._thread = t
        t.start()
        return t

    def stop(self, timeout: float | None = None) -> None:
        self._stop_event.set()
        if timeout is not None and self._thread is not None and threading.current_thread() is not self._thread:
            self._thread.join(timeout=timeout)

    def run(self) -> None:
        if self.parent_pid <= 0:
            return
        if sys.platform == "win32":
            self._run_win32()
        else:
            self._run_posix()

    def _run_win32(self) -> None:
        kernel32 = _get_win32_kernel32()

        handle = None
        while not self._stop_event.is_set():
            ctypes.set_last_error(0)
            handle = kernel32.OpenProcess(_WIN_SYNCHRONIZE, False, int(self.parent_pid))
            if handle not in _WIN_INVALID_HANDLE_VALUES:
                break
            err = ctypes.get_last_error()
            if err != _WIN_ERROR_ACCESS_DENIED:
                if not self._stop_event.is_set():
                    self._on_parent_exit()
                return
            if self._stop_event.wait(timeout=self.poll_s):
                return
        if handle in _WIN_INVALID_HANDLE_VALUES:
            return
        try:
            while not self._stop_event.is_set():
                if kernel32.WaitForSingleObject(handle, 0) != _WIN_WAIT_TIMEOUT:
                    if not self._stop_event.is_set():
                        self._on_parent_exit()
                    return
                if self._stop_event.wait(timeout=self.poll_s):
                    return
        finally:
            kernel32.CloseHandle(handle)

    def _run_posix(self) -> None:
        while not self._stop_event.is_set():
            if not _is_posix_pid_alive(self.parent_pid):
                if not self._stop_event.is_set():
                    self._on_parent_exit()
                return
            if self._stop_event.wait(timeout=self.poll_s):
                return


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 5 Local Shared GPU Micro-Batch Inference Server")
    ap.add_argument("--ckpt", type=str, default="", help="Path to UnifiedNet .pt checkpoint (PyTorch CUDA)")
    ap.add_argument("--onnx", type=str, default="", help="Path to unified_model.onnx or deployed .jar (ORT fallback)")
    ap.add_argument("--verify-onnx", type=str, default="", help="Optional .onnx or deployed .jar to verify checkpoint identity on startup")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0, help="TCP port (0=auto-assign ephemeral port)")
    ap.add_argument("--port-file", type=str, default="", help="Write bound port atomically to this file once ready")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--bf16", action="store_true", help="Use CUDA BF16 autocast (recommended for 384/6-512/6 models)")
    ap.add_argument("--window-ms", type=float, default=0.5, help="Micro-batch coalescing window in milliseconds")
    ap.add_argument("--max-batch", type=int, default=64, help="Maximum coalesced frames per GPU forward (<=64)")
    ap.add_argument("--no-ema", action="store_true", help="Serve model_state_dict instead of EMA weights")
    ap.add_argument("--no-cuda-graphs", action="store_true", help="Disable CUDA Graph capture for <=64 batches")
    ap.add_argument("--parent-pid", type=int, default=0, help="Optional parent PID watchdog (0=disabled)")
    args = ap.parse_args(argv)

    ckpt_p = Path(args.ckpt) if args.ckpt else None
    onnx_p = Path(args.onnx) if args.onnx else None
    verify_p = Path(args.verify_onnx) if args.verify_onnx else None
    if ckpt_p is None and onnx_p is None:
        ap.error("must specify --ckpt or --onnx")

    stop_ev = threading.Event()
    shutdown_done_ev = threading.Event()
    srv_ref: list[GpuInferServer | None] = [None]

    def _on_sig(_sig, _frame):
        stop_ev.set()

    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, _on_sig)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _on_sig)

    parent_pid = int(args.parent_pid)
    watchdog: _ParentPidWatchdog | None = None

    def _on_parent_exit() -> None:
        print(f"[GPU-SERVER] parent_pid={parent_pid} exited; initiating shutdown", flush=True)
        stop_ev.set()
        cur_srv = srv_ref[0]
        if cur_srv is not None:
            cur_srv.shutdown_requested.set()
        if not shutdown_done_ev.wait(timeout=5.0):
            os._exit(0)

    if parent_pid > 0:
        watchdog = _ParentPidWatchdog(
            parent_pid=parent_pid,
            on_parent_exit=_on_parent_exit,
            poll_s=1.0,
            stop_event=shutdown_done_ev,
        )
        watchdog.start()

    try:
        srv = GpuInferServer(
            ckpt_path=ckpt_p,
            onnx_path=onnx_p,
            verify_onnx=verify_p,
            host=args.host,
            port=int(args.port),
            device=args.device,
            use_bf16=bool(args.bf16),
            window_ms=float(args.window_ms),
            max_batch=int(args.max_batch),
            prefer_ema=not bool(args.no_ema),
            use_cuda_graphs=not bool(args.no_cuda_graphs),
        )
        srv_ref[0] = srv
        if not stop_ev.is_set():
            bound_port = srv.start()
            if args.port_file:
                pf = Path(args.port_file)
                pf.parent.mkdir(parents=True, exist_ok=True)
                tmp_pf = pf.with_suffix(pf.suffix + ".tmp")
                tmp_pf.write_text(f"{bound_port}\n", encoding="utf-8")
                os.replace(str(tmp_pf), str(pf))
            print(
                f"[GPU-SERVER] READY tcp://{args.host}:{bound_port} backend={srv.backend_label} "
                f"sha={srv.model_sha} window={args.window_ms}ms max_batch={srv.max_batch}",
                flush=True,
            )
            while not stop_ev.is_set() and not srv.shutdown_requested.is_set():
                srv.shutdown_requested.wait(timeout=0.5)
    finally:
        try:
            cur_srv = srv_ref[0]
            if cur_srv is not None:
                st = cur_srv.stats()
                cur_srv.stop()
                print(
                    f"[GPU-SERVER] STOPPED reqs={int(st['reqs'])} batches={int(st['batches'])} "
                    f"frames={int(st['frames'])} avg_batch={st['avg_batch']:.2f} "
                    f"p50={st['p50_ms']:.2f}ms p95={st['p95_ms']:.2f}ms p99={st['p99_ms']:.2f}ms errors={int(st['errors'])}",
                    flush=True,
                )
            if watchdog is not None:
                watchdog.stop()
        finally:
            shutdown_done_ev.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
