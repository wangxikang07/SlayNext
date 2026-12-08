"""One neural forward per *batch of games*, not one per decision.

Today every worker process owns a copy of the battle net and calls it once per
combat decision with a batch of exactly one. That is the wrong shape for this
model: 3.8M parameters is ~15 MB of weights, so a batch-1 forward is a pure
memory stream (7.2 ms pinned to one core, 4.3 ms on an idle box) and twelve
workers doing it at once saturate memory bandwidth rather than compute.

This module is a small inference server: workers send obs over a local socket,
the server groups whatever has arrived into one batch and replies. Measured on
this box (RTX 4060 Laptop, batch = samples per forward):

    batch   device      ms/sample   samples/s
        1   cpu x1           7.21         139     <- today: per worker, serial
       12   cpu x12          1.31         763
       48   cpu x12          0.68       1,483
       12   gpu              0.98       1,019
       96   gpu              0.12       8,687

Transport is deliberately dumb and framework-free: raw TCP sockets, 4-byte
big-endian length prefix, pickle payload, one select() loop. multiprocessing
connection.wait is *not* used -- on Windows it waits on kernel handles, and a
socket is not one, so a socket-based server built on it deadlocks silently.
"""
from __future__ import annotations

import copy
import os
import pickle
import select
import socket
import struct
import sys
import time
from typing import Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SLAY_NEXT = os.path.dirname(_HERE)
if _SLAY_NEXT not in sys.path:
    sys.path.insert(0, _SLAY_NEXT)

OBS_DIM = 492
ACTION_DIM = 76
_HDR = struct.Struct(">I")
_BIN_FLAG = 0x80000000
_BIN_REQ_META = struct.Struct(">BHH")  # slot_id (0=train, 1=eval, 2=eval_swa), nrows, ncols
_BIN_REP_META = struct.Struct(">H")    # nrows
_SLOT_IDS = {"train": 0, "eval": 1, "eval_swa": 2}


def build_battle_net(state_dict: dict, device: str = "cpu"):
    """Rebuild the battle net. Module level so spawn children can import it."""
    import torch
    from models.entity_transformer import EntityTransformer, graft_battle_obs_weights
    sd = graft_battle_obs_weights(state_dict, target_obs_dim=OBS_DIM)
    net = EntityTransformer(obs_dim=OBS_DIM, action_dim=ACTION_DIM,
                            d_model=256, n_heads=4, n_layers=4)
    net.load_state_dict(sd, strict=False)
    net.to(device)
    net.eval()
    return net


def send_msg(sock, obj) -> None:
    blob = pickle.dumps(obj, protocol=5)
    sock.sendall(_HDR.pack(len(blob)) + blob)


def recv_exact(sock, n: int) -> Optional[bytes]:
    chunks = []
    got = 0
    while got < n:
        try:
            b = sock.recv(n - got)
        except OSError:
            return None
        if not b:
            return None
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def recv_msg(sock):
    head = recv_exact(sock, _HDR.size)
    if head is None:
        return None
    (n,) = _HDR.unpack(head)
    n &= ~_BIN_FLAG
    blob = recv_exact(sock, n)
    if blob is None:
        return None
    return pickle.loads(blob)


def send_bin_infer_req(sock, obs: np.ndarray, slot_id: int = 0) -> None:
    arr = np.ascontiguousarray(obs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    nrows, ncols = int(arr.shape[0]), int(arr.shape[1])
    raw = arr.tobytes()
    meta = _BIN_REQ_META.pack(int(slot_id), nrows, ncols)
    sock.sendall(_HDR.pack(_BIN_FLAG | (len(meta) + len(raw))) + meta + raw)


def send_bin_infer_rep(sock, logits: np.ndarray, value: np.ndarray) -> None:
    lg = np.ascontiguousarray(logits, dtype=np.float32)
    val = np.ascontiguousarray(value, dtype=np.float32).reshape(-1)
    nrows = int(lg.shape[0])
    meta = _BIN_REP_META.pack(nrows)
    raw_lg = lg.tobytes()
    raw_val = val.tobytes()
    sock.sendall(_HDR.pack(_BIN_FLAG | (len(meta) + len(raw_lg) + len(raw_val))) + meta + raw_lg + raw_val)


def recv_infer_req(sock) -> Optional[tuple[int, object]]:
    head = recv_exact(sock, _HDR.size)
    if head is None:
        return None
    (raw_n,) = _HDR.unpack(head)
    is_bin = bool(raw_n & _BIN_FLAG)
    n = raw_n & ~_BIN_FLAG
    blob = recv_exact(sock, n)
    if blob is None:
        return None
    if is_bin:
        slot_id, nrows, ncols = _BIN_REQ_META.unpack_from(blob, 0)
        arr = np.frombuffer(blob, dtype=np.float32, offset=_BIN_REQ_META.size)
        return int(slot_id), arr.reshape(nrows, ncols)
    msg = pickle.loads(blob)
    if isinstance(msg, dict) and "type" in msg and "obs" not in msg:
        return -1, msg
    slot_id = _SLOT_IDS.get(str((msg or {}).get("slot", "train")), 0)
    return int(slot_id), np.asarray(msg["obs"], dtype=np.float32)


def recv_infer_rep(sock) -> Optional[tuple[np.ndarray, np.ndarray]]:
    head = recv_exact(sock, _HDR.size)
    if head is None:
        return None
    (raw_n,) = _HDR.unpack(head)
    is_bin = bool(raw_n & _BIN_FLAG)
    n = raw_n & ~_BIN_FLAG
    blob = recv_exact(sock, n)
    if blob is None:
        return None
    if is_bin:
        (nrows,) = _BIN_REP_META.unpack_from(blob, 0)
        off = _BIN_REP_META.size
        lg_bytes = nrows * ACTION_DIM * 4
        logits = np.frombuffer(blob, dtype=np.float32, count=nrows * ACTION_DIM, offset=off).reshape(nrows, ACTION_DIM).copy()
        value = np.frombuffer(blob, dtype=np.float32, count=nrows, offset=off + lg_bytes).copy()
        return logits, value
    rep = pickle.loads(blob)
    return np.asarray(rep["logits"], dtype=np.float32), np.asarray(rep["value"], dtype=np.float32)


_COMPILE_DISABLED = False


def _maybe_compile_model(model, device: str, fp16: bool, amp_dtype, compile_model: bool):
    global _COMPILE_DISABLED
    if not compile_model or model is None or _COMPILE_DISABLED:
        return model
    import torch
    try:
        compiled = torch.compile(model)
        dummy = torch.zeros((1, OBS_DIM), dtype=torch.float32, device=device)
        with torch.inference_mode():
            if str(device).startswith("cuda") and fp16:
                with torch.autocast("cuda", dtype=amp_dtype):
                    compiled(dummy)
            else:
                compiled(dummy)
        return compiled
    except Exception as exc:
        _COMPILE_DISABLED = True
        print(f"[POLICY-SERVER][WARN] torch.compile disabled ({type(exc).__name__}: {exc}); using eager fallback", flush=True)
        return model


class PolicyServer:
    """Batch several clients into one forward pass.

    net        : already built, already on device, already in eval mode.
    max_batch  : largest batch per forward. A wider batch is cheaper per sample
                 and adds latency to every request in that round.
    window_ms  : how long to wait for stragglers once the first request lands.
    """

    def __init__(self, net, max_batch: int = 64, window_ms: float = 2.0,
                 device: str = "cpu", eval_net=None, fp16: bool = True,
                 amp_dtype=None, eval_swa_net=None, compile_model: bool = False):
        import torch
        self._raw_net = net
        self._raw_eval_net = eval_net
        self._raw_eval_swa_net = eval_swa_net
        self.max_batch = int(max_batch)
        self.window = float(window_ms) / 1000.0
        self.device = device
        self.fp16 = bool(fp16)
        self.compile_model = bool(compile_model)
        if amp_dtype is not None:
            self.amp_dtype = amp_dtype
        elif str(device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16
        else:
            self.amp_dtype = torch.float16
        self.net = _maybe_compile_model(net, device, self.fp16, self.amp_dtype, self.compile_model)
        self.eval_net = _maybe_compile_model(eval_net, device, self.fp16, self.amp_dtype, self.compile_model)
        self.eval_swa_net = _maybe_compile_model(eval_swa_net, device, self.fp16, self.amp_dtype, self.compile_model)
        self._pin_buf = None
        self._pin_np = None
        if str(device).startswith("cuda") and torch.cuda.is_available():
            try:
                self._pin_buf = torch.empty((max(1, self.max_batch), OBS_DIM), dtype=torch.float32, pin_memory=True)
                self._pin_np = self._pin_buf.numpy()
            except Exception:
                self._pin_buf = None
                self._pin_np = None
        self.served = 0
        self.rounds = 0
        self._closed = False

    def _forward(self, obs: np.ndarray, slot_id: int = 0):
        import torch
        if slot_id == 2 and self.eval_swa_net is not None:
            model = self.eval_swa_net
        elif slot_id == 1 and self.eval_net is not None:
            model = self.eval_net
        elif slot_id == 2 and self.eval_net is not None:
            model = self.eval_net
        else:
            model = self.net
        is_cuda = str(self.device).startswith("cuda")
        with torch.inference_mode():
            arr = np.asarray(obs, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            n = int(arr.shape[0])
            if n == 0:
                return np.zeros((0, ACTION_DIM), dtype=np.float32), np.zeros((0,), dtype=np.float32)
            if is_cuda and arr.shape[1] == OBS_DIM and n <= 1024 and (
                self._pin_buf is None or n > self._pin_buf.shape[0]
            ):
                try:
                    new_cap = min(1024, max(n, self.max_batch))
                    self._pin_buf = torch.empty((new_cap, OBS_DIM), dtype=torch.float32, pin_memory=True)
                    self._pin_np = self._pin_buf.numpy()
                except Exception:
                    pass
            if self.device != "cpu" and self._pin_buf is not None and arr.shape[1] == OBS_DIM and n <= self._pin_buf.shape[0]:
                np.copyto(self._pin_np[:n], arr)
                t = self._pin_buf[:n].to(self.device, non_blocking=True)
            else:
                arr_c = arr if (arr.flags.c_contiguous and arr.flags.writeable) else np.array(arr, dtype=np.float32, copy=True)
                t = torch.from_numpy(arr_c)
                if self.device != "cpu":
                    if torch.cuda.is_available():
                        t = t.pin_memory()
                    t = t.to(self.device, non_blocking=True)
            if is_cuda and self.fp16:
                with torch.autocast("cuda", dtype=self.amp_dtype):
                    out = model(t)
            else:
                out = model(t)
            logits, value = out[0], out[1]
            if self.device != "cpu":
                logits = logits.float().cpu()
                value = value.float().cpu()
            else:
                logits = logits.float()
                value = value.float()
            return logits.numpy(), value.numpy().reshape(-1)

    def _reply(self, batch):
        # Partition a round by slot_id (`0` = train, `1` = eval, `2` = eval_swa) so
        # train/eval/SWA requests never cross-contaminate weights even if interleaved.
        by_slot: dict[int, list] = {}
        for item in batch:
            sock, slot_id, block = item
            by_slot.setdefault(int(slot_id), []).append((sock, block))
        for slot_id, group in by_slot.items():
            blocks = [g[1] for g in group]
            obs = np.concatenate(blocks, axis=0) if len(blocks) > 1 else blocks[0]
            logits, value = self._forward(obs, slot_id=slot_id)
            off = 0
            for sock, block in group:
                n = block.shape[0]
                try:
                    send_bin_infer_rep(sock, logits[off:off + n], value[off:off + n])
                except OSError:
                    pass
                off += n
            self.served += int(obs.shape[0])
            self.rounds += 1

    def _control(self, msg):
        kind = (msg or {}).get("type")
        if kind == "weights":
            self._raw_net.load_state_dict(msg["state"], strict=False)
            self._raw_net.eval()
            return {"ok": True}
        if kind == "eval_weights":
            if self._raw_eval_net is None:
                self._raw_eval_net = copy.deepcopy(self._raw_net)
                self._raw_eval_net.load_state_dict(msg["state"], strict=False)
                self._raw_eval_net.eval()
                self.eval_net = _maybe_compile_model(
                    self._raw_eval_net, self.device, self.fp16, self.amp_dtype, self.compile_model,
                )
            else:
                self._raw_eval_net.load_state_dict(msg["state"], strict=False)
                self._raw_eval_net.eval()
            return {"ok": True}
        if kind == "eval_swa_weights":
            if self._raw_eval_swa_net is None:
                base = self._raw_eval_net if self._raw_eval_net is not None else self._raw_net
                self._raw_eval_swa_net = copy.deepcopy(base)
                self._raw_eval_swa_net.load_state_dict(msg["state"], strict=False)
                self._raw_eval_swa_net.eval()
                self.eval_swa_net = _maybe_compile_model(
                    self._raw_eval_swa_net, self.device, self.fp16, self.amp_dtype, self.compile_model,
                )
            else:
                self._raw_eval_swa_net.load_state_dict(msg["state"], strict=False)
                self._raw_eval_swa_net.eval()
            return {"ok": True}
        if kind == "stats":
            return {"served": self.served, "rounds": self.rounds}
        if kind == "stop":
            self._closed = True
            return {"ok": True}
        return {"ok": False}

    def serve(self, listener: socket.socket, control=None):
        conns: list = []
        while not self._closed:
            watched = list(conns)
            if control is not None:
                watched.append(control)
            watched.append(listener)
            try:
                ready, _, _ = select.select(watched, [], [], 0.5)
            except (OSError, ValueError):
                if getattr(listener, "fileno", lambda: -1)() < 0:
                    break
                time.sleep(0.005)
                ready = []
            batch: list = []
            batch_rows = 0
            for sock in ready:
                if sock is control:
                    msg = recv_msg(control)
                    if msg is None:
                        control = None
                        continue
                    try:
                        send_msg(control, self._control(msg))
                    except OSError:
                        control = None
                    continue
                if sock is listener:
                    try:
                        c, _ = listener.accept()
                        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        conns.append(c)
                    except OSError:
                        pass
                    continue
                req = recv_infer_req(sock)
                if req is None:
                    conns.remove(sock)
                    try: sock.close()
                    except OSError: pass
                    continue
                slot_id, arr = req
                if slot_id == -1:
                    try:
                        send_msg(sock, self._control(arr))
                    except OSError:
                        pass
                    continue
                batch.append((sock, slot_id, arr))
                batch_rows += int(arr.shape[0]) if hasattr(arr, "shape") else 1
            if not batch:
                continue
            if batch_rows < self.max_batch and self.window > 0:
                deadline = time.perf_counter() + self.window
                while batch_rows < self.max_batch:
                    left = deadline - time.perf_counter()
                    if left <= 0:
                        break
                    busy = set(id(b[0]) for b in batch)
                    idle = [c for c in conns if id(c) not in busy]
                    if not idle:
                        break
                    try:
                        more, _, _ = select.select(idle, [], [], left)
                    except (OSError, ValueError):
                        break
                    if not more:
                        break
                    progressed = False
                    for sock in more:
                        req = recv_infer_req(sock)
                        if req is None:
                            conns.remove(sock)
                            try:
                                sock.close()
                            except OSError:
                                pass
                            continue
                        slot_id, arr = req
                        if slot_id == -1:
                            try:
                                send_msg(sock, self._control(arr))
                            except OSError:
                                pass
                            continue
                        batch.append((sock, slot_id, arr))
                        batch_rows += int(arr.shape[0]) if hasattr(arr, "shape") else 1
                        progressed = True
                        if batch_rows >= self.max_batch:
                            break
                    if not progressed:
                        break
            self._reply(batch)

    def stop(self):
        self._closed = True


class PolicyClient:
    """One socket, one call per decision."""

    def __init__(self, address, timeout: Optional[float] = None):
        self.address = address
        self.sock = socket.create_connection(address, timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.calls = 0

    def predict(self, obs, slot: str = "train"):
        """obs: (492,) or (N, 492). Returns (logits (N,76), value (N, 1))."""
        import torch
        slot_id = _SLOT_IDS.get(str(slot), 0)
        send_bin_infer_req(self.sock, np.asarray(obs, dtype=np.float32).reshape(-1, OBS_DIM), slot_id=slot_id)
        rep = recv_infer_rep(self.sock)
        if rep is None:
            raise ConnectionError("policy server closed the connection")
        logits_np, value_np = rep
        self.calls += 1
        return torch.from_numpy(logits_np), torch.from_numpy(value_np).reshape(-1, 1)

    def update_slot_weights(self, state_dict: dict, slot: str = "eval_swa") -> dict:
        msg_map = {"train": "weights", "eval": "eval_weights", "eval_swa": "eval_swa_weights"}
        msg_type = msg_map.get(str(slot), "weights")
        send_msg(self.sock, {"type": msg_type, "state": state_dict})
        return recv_msg(self.sock) or {}

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def _serve_main(port: int, state_dict: dict, device: str, max_batch: int,
                window_ms: float, ready_q, eval_state_dict: Optional[dict] = None, fp16: bool = True,
                amp_dtype=None, compile_model: bool = False):
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    net = build_battle_net(state_dict, device)
    eval_net = build_battle_net(eval_state_dict if eval_state_dict is not None else state_dict, device)
    eval_swa_net = build_battle_net(eval_state_dict if eval_state_dict is not None else state_dict, device)
    srv = PolicyServer(
        net, max_batch=max_batch, window_ms=window_ms, device=device,
        eval_net=eval_net, fp16=fp16, amp_dtype=amp_dtype,
        eval_swa_net=eval_swa_net, compile_model=compile_model,
    )
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", port))
    listener.listen(128)
    # Announce the port *before* accepting: the parent is the side that connects, so
    # waiting for a connection here deadlocks both ends (the first version did, and
    # it looked exactly like a crashed child).
    ready_q.put({"port": listener.getsockname()[1], "device": device})
    control, _addr = listener.accept()
    control.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    srv.serve(listener, control=control)


def _serve_entry(port: int, state_dict: dict, device: str, max_batch: int,
                 window_ms: float, ready_q, eval_state_dict: Optional[dict] = None, fp16: bool = True,
                 amp_dtype=None, compile_model: bool = False):
    # A daemon process that dies before the handshake disappears silently, and the
    # parent only sees an empty queue after its timeout. Report every failure
    # through ready_q instead of leaving it on a stderr nobody reads.
    try:
        _serve_main(port, state_dict, device, max_batch, window_ms, ready_q,
                    eval_state_dict=eval_state_dict, fp16=fp16, amp_dtype=amp_dtype,
                    compile_model=compile_model)
    except BaseException:
        import traceback
        try:
            ready_q.put({"error": traceback.format_exc()})
        except Exception:
            pass
        raise


class PolicyServerHandle:
    """Server process plus the control channel the trainer talks to."""

    def __init__(self, state_dict: dict, device: str = "cpu", max_batch: int = 64,
                 window_ms: float = 2.0, port: int = 0,
                 eval_state_dict: Optional[dict] = None, fp16: bool = True,
                 amp_dtype=None, compile_model: bool = False):
        import multiprocessing as mp
        self._ctx = mp.get_context("spawn")
        self._ready = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_serve_entry,
            args=(port, state_dict, device, max_batch, window_ms, self._ready, eval_state_dict, fp16, amp_dtype, compile_model),
            daemon=True,
        )
        self._proc.start()
        try:
            info = self._ready.get(timeout=180)
        except Exception:
            code = self._proc.exitcode
            self._proc.terminate()
            raise RuntimeError("policy server did not report ready (exit code %s)" % code)
        if "error" in info:
            self._proc.join(timeout=5)
            raise RuntimeError("policy server failed to start: %s" % info["error"])
        self.port = info["port"]
        self.device = info["device"]
        self.address = ("127.0.0.1", self.port)
        self._control = PolicyClient(self.address)
        self._control_ok = True
        self.stats()

    def update_weights(self, state_dict: dict, slot: str = "train") -> None:
        msg_map = {"train": "weights", "eval": "eval_weights", "eval_swa": "eval_swa_weights"}
        msg_type = msg_map.get(str(slot), "weights")
        send_msg(self._control.sock, {"type": msg_type, "state": state_dict})
        recv_msg(self._control.sock)

    def stats(self) -> dict:
        send_msg(self._control.sock, {"type": "stats"})
        return recv_msg(self._control.sock) or {}

    def client(self) -> "PolicyClient":
        return PolicyClient(self.address)

    def stop(self) -> None:
        try:
            send_msg(self._control.sock, {"type": "stop"})
        except OSError:
            pass
        try:
            self._control.close()
        except OSError:
            pass
        self._proc.join(timeout=10)
        if self._proc.is_alive():
            self._proc.terminate()


class RemoteBattleNet:
    """Drop-in stand-in for the battle net that forwards to the server.

    The worker path only asks the net for (logits, value) on one obs, or on a
    handful of lookahead obs; the aux heads are learner-only. Everything else
    that parameters()/.eval()/.to() exists for is a no-op, because there is
    nothing local to move.
    """

    def __init__(self, address, device: str = "cpu", slot: str = "train"):
        import torch
        self.client = PolicyClient(address)
        self.slot = str(slot)
        self._dev = torch.device(device)
        self._param = torch.zeros(1)

    def parameters(self):
        return iter([self._param])

    def eval(self):
        return self

    def train(self, mode: bool = True):
        return self

    def to(self, *args, **kwargs):
        return self

    def load_state_dict(self, state_dict, strict: bool = False):
        # Weights live in the server, which the trainer updates directly; a worker
        # reloading its own copy is exactly the thing this class removes.
        return None

    def __call__(self, obs, mask=None, return_aux: bool = False, return_vwin: bool = False):
        if return_aux or return_vwin:
            raise NotImplementedError("RemoteBattleNet carries no aux heads; "
                                      "the learner must run the local net")
        import torch
        arr = obs.detach().cpu().numpy() if torch.is_tensor(obs) else np.asarray(obs)
        logits, value = self.client.predict(arr, slot=self.slot)
        return logits, value

    def close(self):
        self.client.close()
