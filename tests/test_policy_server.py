"""The batched-inference server: does one forward really answer many clients?

These tests use a stub net (no transformer, no GPU) because what is under test
is the transport and the batching, not the model. The end-to-end speed claim is
measured by scratch/_ps_ab.sh against the trainer, not here.
"""
import os
import socket
import sys
import threading
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

# Import by dotted path: conftest.py pins the TOP-LEVEL name `training` to
# src/training (the other training stack), so `from training.policy_server` would
# look in the wrong package.
from slay_next.training.policy_server import (  # noqa: E402
    OBS_DIM, ACTION_DIM, PolicyServer, PolicyClient, RemoteBattleNet, send_msg, recv_msg,
)


class StubNet:
    """logits = sum of obs (so a reply can be traced to its request), value = 1 row."""

    def __init__(self):
        self.calls = 0
        self.rows = 0

    def load_state_dict(self, sd, strict=False):
        self.loaded = sd

    def eval(self):
        return self

    def __call__(self, x):
        self.calls += 1
        self.rows += int(x.shape[0])
        logits = torch.zeros((x.shape[0], ACTION_DIM))
        logits[:, 0] = x.sum(dim=1)
        value = torch.ones((x.shape[0], 1))
        return logits, value


def _serve_in_thread(net, max_batch=8, window_ms=2.0):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(64)
    srv = PolicyServer(net, max_batch=max_batch, window_ms=window_ms, device="cpu")
    errors = []

    def run():
        try:
            control, _ = listener.accept()
            srv.serve(listener, control=control)
        except BaseException as exc:  # pragma: no cover - surfaced by the test
            errors.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    addr = ("127.0.0.1", listener.getsockname()[1])
    control = PolicyClient(addr)
    return srv, addr, control, errors


def test_one_client_gets_its_own_row_back():
    net = StubNet()
    srv, addr, control, errors = _serve_in_thread(net)
    c = PolicyClient(addr)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[0] = 3.5
    logits, value = c.predict(obs)
    assert tuple(logits.shape) == (1, ACTION_DIM)
    assert tuple(value.shape) == (1, 1)
    assert float(logits[0, 0]) == pytest.approx(3.5, abs=1e-4)
    c.close(); control.close()
    assert not errors


def test_a_multi_row_request_keeps_row_order():
    net = StubNet()
    srv, addr, control, errors = _serve_in_thread(net)
    c = PolicyClient(addr)
    obs = np.zeros((3, OBS_DIM), dtype=np.float32)
    obs[0, 0] = 1.0; obs[1, 0] = 2.0; obs[2, 0] = 4.0
    logits, value = c.predict(obs)
    assert [round(float(x), 3) for x in logits[:, 0]] == [1.0, 2.0, 4.0]
    assert tuple(value.shape) == (3, 1)
    c.close(); control.close()
    assert not errors


def test_concurrent_clients_are_batched_into_fewer_forwards():
    net = StubNet()
    srv, addr, control, errors = _serve_in_thread(net, max_batch=8, window_ms=40.0)
    clients = [PolicyClient(addr) for _ in range(6)]
    out = {}
    ready = threading.Barrier(6)

    def ask(i):
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = float(i + 1)
        ready.wait(timeout=5.0)
        out[i] = float(enc_clients[i].predict(obs)[0][0, 0])

    enc_clients = clients
    ts = [threading.Thread(target=ask, args=(i,)) for i in range(6)]
    for t in ts: t.start()
    for t in ts: t.join()
    assert [out[i] for i in range(6)] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    # Six requests must not cost six forwards: that is the entire premise.
    assert net.calls < 6, "batched server fell back to one forward per client"
    for c in clients: c.close()
    control.close()
    assert not errors


def test_weights_can_be_replaced_while_clients_are_connected():
    net = StubNet()
    srv, addr, control, errors = _serve_in_thread(net)
    c = PolicyClient(addr)
    c.predict(np.zeros(OBS_DIM, dtype=np.float32))
    send_msg(control.sock, {"type": "weights", "state": {"marker": 1}})
    assert recv_msg(control.sock) == {"ok": True}
    assert getattr(net, "loaded", None) == {"marker": 1}
    c.predict(np.zeros(OBS_DIM, dtype=np.float32))
    c.close(); control.close()
    assert not errors


def test_remote_battle_net_matches_the_module_surface_the_worker_uses():
    net = StubNet()
    srv, addr, control, errors = _serve_in_thread(net)
    remote = RemoteBattleNet(addr)
    assert next(remote.parameters()).device.type == "cpu"
    logits, value = remote(torch.zeros(1, OBS_DIM))
    assert tuple(logits.shape) == (1, ACTION_DIM)
    assert tuple(value.shape) == (1, 1)
    remote.load_state_dict({})  # no-op: the weights live in the server
    with pytest.raises(NotImplementedError):
        remote(torch.zeros(1, OBS_DIM), return_aux=True)
    remote.close(); control.close()
    assert not errors


def test_eval_slot_isolation_and_weight_updates():
    train_net = StubNet()
    eval_net = StubNet()
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(32)
    srv = PolicyServer(train_net, max_batch=8, window_ms=2.0, device="cpu", eval_net=eval_net, fp16=False)
    errors = []

    def run():
        try:
            ctrl, _ = listener.accept()
            srv.serve(listener, control=ctrl)
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    addr = ("127.0.0.1", listener.getsockname()[1])
    ctrl = PolicyClient(addr)
    r_train = RemoteBattleNet(addr, slot="train")
    r_eval = RemoteBattleNet(addr, slot="eval")

    obs = np.ones((1, OBS_DIM), dtype=np.float32)
    r_train(obs)
    r_eval(obs)
    assert train_net.calls == 1
    assert eval_net.calls == 1

    send_msg(ctrl.sock, {"type": "eval_weights", "state": {"eval_marker": 9}})
    assert recv_msg(ctrl.sock) == {"ok": True}
    assert getattr(eval_net, "loaded", None) == {"eval_marker": 9}
    assert getattr(train_net, "loaded", None) is None

    r_train.close(); r_eval.close(); ctrl.close()
    assert not errors


def test_cuda_fp16_policy_server_matches_cpu_fp32_within_tolerance():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for PolicyServer FP16 parity check")
    from slay_next.models.entity_transformer import EntityTransformer
    from slay_next.training.policy_server import PolicyServerHandle

    torch.manual_seed(13)
    cpu_net = EntityTransformer(obs_dim=OBS_DIM, action_dim=ACTION_DIM, d_model=256, n_heads=4, n_layers=4).eval()
    sd = {k: v.cpu() for k, v in cpu_net.state_dict().items()}
    handle = PolicyServerHandle(sd, device="cuda", max_batch=16, window_ms=0.5, fp16=True)
    try:
        client = handle.client()
        obs = np.random.default_rng(7).standard_normal((4, OBS_DIM)).astype(np.float32) * 0.3
        with torch.no_grad():
            ref_logits, ref_val = cpu_net(torch.from_numpy(obs))
        srv_logits, srv_val = client.predict(obs, slot="train")
        client.close()
        assert float((srv_logits - ref_logits).abs().max().item()) < 2e-2
        assert float((srv_val - ref_val).abs().max().item()) < 2e-2
    finally:
        handle.stop()
