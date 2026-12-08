"""Unit & integration regression tests for Wave 6 (6A-6D) Speed & Policy-Quality upgrades."""
from __future__ import annotations

import os
from pathlib import Path
import queue
import socket
import sys
import threading
import time

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import guard  # noqa: E402

guard()

from slay_next.models.entity_transformer import EntityTransformer  # noqa: E402
from slay_next.models.macro_scorer import MacroCritic, MacroScorer  # noqa: E402
from slay_next.training.config import EPOCH6_PRESET, FAST_PRESET, apply_preset, build_parser  # noqa: E402
from slay_next.training.macro_features import BATTLE_ACTION_DIM, BATTLE_OBS_DIM, DESC_DIM, INPUT_DIM, OBS_DIM  # noqa: E402
from slay_next.training.macro_ppo import (  # noqa: E402
    AsyncCheckpointSaver,
    batch_macro_loss,
    make_fused_adam,
    prepare_macro_batch,
)
from slay_next.training.policy_server import (  # noqa: E402
    ACTION_DIM,
    OBS_DIM as PS_OBS_DIM,
    PolicyClient,
    PolicyServer,
    PolicyServerHandle,
    RemoteBattleNet,
)
from slay_next.training.rollout_worker import _fill_deferred_battle_values, async_eval_loop  # noqa: E402


class _SlotStubNet:
    def __init__(self, bias: float = 0.0):
        self.bias = float(bias)
        self.calls = 0

    def load_state_dict(self, sd, strict=False):
        if "bias" in sd:
            self.bias = float(sd["bias"])

    def eval(self):
        return self

    def __call__(self, x):
        self.calls += 1
        logits = torch.full((x.shape[0], ACTION_DIM), self.bias, dtype=torch.float32)
        logits[:, 0] = x.sum(dim=1) + self.bias
        value = torch.full((x.shape[0], 1), self.bias, dtype=torch.float32)
        return logits, value


def test_wave6a_policy_server_eval_swa_slot_isolation_and_overflow_fallback():
    t_net = _SlotStubNet(bias=1.0)
    e_net = _SlotStubNet(bias=2.0)
    s_net = _SlotStubNet(bias=3.0)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(32)
    srv = PolicyServer(
        t_net, max_batch=4, window_ms=1.0, device="cpu",
        eval_net=e_net, eval_swa_net=s_net, fp16=False, compile_model=False,
    )
    errors = []

    def _run():
        try:
            ctrl, _ = listener.accept()
            srv.serve(listener, control=ctrl)
        except BaseException as exc:
            errors.append(exc)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    addr = ("127.0.0.1", listener.getsockname()[1])
    ctrl = PolicyClient(addr)
    r_train = RemoteBattleNet(addr, slot="train")
    r_eval = RemoteBattleNet(addr, slot="eval")
    r_swa = RemoteBattleNet(addr, slot="eval_swa")
    try:
        obs = np.zeros((2, PS_OBS_DIM), dtype=np.float32)
        _, v0 = r_train(obs)
        _, v1 = r_eval(obs)
        _, v2 = r_swa(obs)
        assert float(v0[0, 0]) == pytest.approx(1.0)
        assert float(v1[0, 0]) == pytest.approx(2.0)
        assert float(v2[0, 0]) == pytest.approx(3.0)

        # Remote update_slot_weights from any client updates slot 2 cleanly without touching train/eval
        c_bg = PolicyClient(addr)
        try:
            rep = c_bg.update_slot_weights({"bias": 9.5}, slot="eval_swa")
            assert rep == {"ok": True}
        finally:
            c_bg.close()
        _, v0b = r_train(obs)
        _, v1b = r_eval(obs)
        _, v2b = r_swa(obs)
        assert float(v0b[0, 0]) == pytest.approx(1.0)
        assert float(v1b[0, 0]) == pytest.approx(2.0)
        assert float(v2b[0, 0]) == pytest.approx(9.5)

        # Overflow > max_batch=4 still works cleanly
        big = np.ones((7, PS_OBS_DIM), dtype=np.float32)
        lg_big, val_big = r_swa(big)
        assert tuple(lg_big.shape) == (7, ACTION_DIM)
        assert tuple(val_big.shape) == (7, 1)
    finally:
        r_train.close()
        r_eval.close()
        r_swa.close()
        ctrl.close()
        srv.stop()
        th.join(timeout=2.0)
        listener.close()
    assert not errors


def test_wave6a_cuda_policy_server_pinned_buffer_and_compile_fallback():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for PolicyServer pinned buffer parity")
    torch.manual_seed(5)
    cpu_net = EntityTransformer(
        obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4,
    ).eval()
    sd = {k: v.cpu() for k, v in cpu_net.state_dict().items()}
    # Even if Triton/compile isn't available on Windows, compile_model=True must fall back safely.
    handle = PolicyServerHandle(sd, device="cuda", max_batch=4, window_ms=0.5, fp16=True, compile_model=True)
    try:
        client = handle.client()
        try:
            obs_fit = np.random.default_rng(1).standard_normal((3, BATTLE_OBS_DIM)).astype(np.float32) * 0.25
            obs_over = np.random.default_rng(2).standard_normal((6, BATTLE_OBS_DIM)).astype(np.float32) * 0.25
            with torch.no_grad():
                ref_l1, ref_v1 = cpu_net(torch.from_numpy(obs_fit))
                ref_l2, ref_v2 = cpu_net(torch.from_numpy(obs_over))
            l1, v1 = client.predict(obs_fit, slot="eval")
            handle.update_weights(sd, slot="eval_swa")
            l2, v2 = client.predict(obs_over, slot="eval_swa")
            assert float((l1 - ref_l1).abs().max()) < 2e-2
            assert float((v1 - ref_v1).abs().max()) < 2e-2
            assert float((l2 - ref_l2).abs().max()) < 2e-2
            assert float((v2 - ref_v2).abs().max()) < 2e-2
        finally:
            client.close()
    finally:
        handle.stop()


def test_wave6a_async_checkpoint_saver_isolates_mutations_and_atomic_write(tmp_path):
    saver = AsyncCheckpointSaver()
    arr = np.ones((4, 8), dtype=np.float32)
    dst = tmp_path / "replay_buffer.pt"
    saver.submit_torch_save({"obs": arr, "size": 4}, dst)
    # Immediately mutate source array in-place on main thread; snapshot must remain 1.0
    arr.fill(99.0)
    assert saver.wait(timeout=15.0) is True
    assert saver.last_error is None
    assert dst.is_file()
    assert not (tmp_path / "replay_buffer.pt.tmp").exists()
    loaded = torch.load(dst, map_location="cpu", weights_only=False)
    assert float(loaded["obs"].max()) == pytest.approx(1.0)


def test_wave6a_deferred_battle_values_match_eager_forward():
    torch.manual_seed(0)
    bnet = EntityTransformer(
        obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=64, n_heads=2, n_layers=1,
    ).eval()
    rng = np.random.default_rng(42)
    o0 = rng.normal(0.0, 0.3, size=(BATTLE_OBS_DIM,)).astype(np.float32)
    o1 = rng.normal(0.0, 0.3, size=(BATTLE_OBS_DIM,)).astype(np.float32)
    with torch.no_grad():
        _, v_eager = bnet(torch.from_numpy(np.stack([o0, o1], axis=0)))
    seg = [
        {"obs": o0, "pred_val": None},
        {"obs": o1, "pred_val": 0.123},
        {"obs": o1, "pred_val": None},
    ]
    _fill_deferred_battle_values(seg, bnet)
    assert seg[0]["pred_val"] == pytest.approx(float(v_eager[0, 0]), abs=1e-5)
    assert seg[1]["pred_val"] == pytest.approx(0.123, abs=1e-6)
    assert seg[2]["pred_val"] == pytest.approx(float(v_eager[1, 0]), abs=1e-5)


def test_wave6a_fused_adam_and_cuda_bf16_macro_loss():
    mnet = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    opt_cpu = make_fused_adam(torch.optim.AdamW, mnet.parameters(), device="cpu", lr=1e-4)
    assert opt_cpu is not None

    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        return
    mnet_cuda = mnet.cuda()
    critic_cuda = critic.cuda()
    opt_cuda = make_fused_adam(torch.optim.Adam, mnet_cuda.parameters(), device="cuda", lr=1e-4)
    assert opt_cuda is not None
    rng = np.random.default_rng(9)
    obs = rng.normal(0.0, 0.2, size=(OBS_DIM,)).astype(np.float32)
    descs = [rng.normal(0.0, 0.2, size=(DESC_DIM,)).astype(np.float32) for _ in range(3)]
    res = [{"macro_traj": [(obs, descs, 0, 0.5, obs, 1.0, 1, False, -1.1)], "floor": 10, "act": 1}]
    prep = prepare_macro_batch(res, [[0.5]], [[0.5]], 0.0, 1.0, "clear", True, torch.device("cuda"), torch.float32)
    al, cl, n = batch_macro_loss(
        mnet_cuda, critic_cuda, res, [[0.5]], [[0.5]], 0.0, 1.0,
        use_is_ratio=True, critic_loss_mode="hl_gauss", prepared=prep,
    )
    assert n == 1
    assert al.dtype == torch.float32 and cl.dtype == torch.float32
    assert torch.isfinite(al) and torch.isfinite(cl)


def test_wave6a_async_eval_loop_process_pool_with_stage1_stage2_swa(tmp_path):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    job_q = ctx.Queue()
    out_q = ctx.Queue()

    mnet = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).eval()
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).eval()
    bnet = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4).eval()
    m_sd = {k: v.cpu() for k, v in mnet.state_dict().items()}
    c_sd = {k: v.cpu() for k, v in critic.state_dict().items()}
    b_sd = {k: v.cpu() for k, v in bnet.state_dict().items()}

    proc = ctx.Process(target=async_eval_loop, args=(job_q, out_q, None, 2), daemon=False)
    proc.start()
    try:
        for done_step in (100, 200):
            job_q.put({
                "type": "EVAL_JOB",
                "done": done_step,
                "macro_sd": m_sd,
                "critic_sd": c_sd,
                "battle_sd": b_sd,
                "track1_seeds": [11, 12],
                "caliber_seeds": [21, 22],
                "dyn_seeds": [],
                "pure_mode": "pure",
                "eval_caliber_sims": 5,
                "mcts_sims": 5,
                "bsv": "rollout",
                "rv_path": "",
                "h_turns": 2,
                "h_steps": 12,
                "dets": 1,
                "playout_weights": None,
                "playout_nnue_weights": None,
                "eval_search_prior": "off",
                "cur_best_fixed": 0.0,
                "sealed_eval_seeds": [31, 32],
                "confirm_sealed_seeds": [41, 42],
                "best_score": 0.0,
                "best_sealed_floor": 0.0,
                "best_sealed_win_rate": 0.0,
                "best_sealed_per_seed": {},
                "best_confirm_floor": 0.0,
                "best_confirm_per_seed": {},
                "promotion_disabled_reason": "",
                "swa_top_k": 2,
                "ckdir": str(tmp_path),
            })
            payload = out_q.get(timeout=120)
            assert payload["done"] == done_step
            assert len(payload["eval_fixed"]) == 2
            assert len(payload["eval_caliber"]) == 2
            bg = payload["bg_promotion"]
            assert bg is not None and bg["ran"] is True
            assert bg["improved_g1"] is True
            assert bg["s2"] is not None
    finally:
        job_q.put({"type": "STOP"})
        proc.join(timeout=15)
        if proc.is_alive():
            proc.terminate()


def test_wave6b_grpo_blending_with_replay_and_singleton_fallback():
    from types import SimpleNamespace
    from slay_next.training.macro_ppo import EMA, MacroReplayBuffer, run_macro_ppo_update

    torch.manual_seed(7)
    mnet = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    ema = EMA(mnet)
    opt_m = torch.optim.Adam(mnet.parameters(), lr=1e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=2e-4)
    replay = MacroReplayBuffer(max_steps=64, seed=5)
    rng = np.random.default_rng(13)

    def _mk_traj(rew_last: float):
        o0 = rng.normal(0.0, 0.2, size=(OBS_DIM,)).astype(np.float32)
        ds = [rng.normal(0.0, 0.2, size=(DESC_DIM,)).astype(np.float32) for _ in range(3)]
        return [
            (o0, ds, 0, 0.05, o0, 0.0, 1, False, -1.1),
            (o0, ds, 1, float(rew_last), o0, 1.0, 2, False, -1.1),
        ]

    replay.add(_mk_traj(0.2), reached_act4=False, heart_win=False, reached_act3=False, birth_game=1, floor=12)
    results = [
        {"macro_traj": _mk_traj(1.8), "floor": 42, "act": 3, "is_act3_clear": False, "is_heart_win": False, "seed_group_id": ("g0",)},
        {"macro_traj": _mk_traj(-0.4), "floor": 8, "act": 1, "is_act3_clear": False, "is_heart_win": False, "seed_group_id": ("g0",)},
        {"macro_traj": _mk_traj(0.5), "floor": 18, "act": 2, "is_act3_clear": False, "is_heart_win": False, "seed_group_id": ("g_single",)},
        # Equal-return degenerate group -> grpo_within_std == 0, still valid
        {"macro_traj": _mk_traj(0.3), "floor": 15, "act": 1, "is_act3_clear": False, "is_heart_win": False, "seed_group_id": ("g_tie",)},
        {"macro_traj": _mk_traj(0.3), "floor": 15, "act": 1, "is_act3_clear": False, "is_heart_win": False, "seed_group_id": ("g_tie",)},
    ]
    args = SimpleNamespace(
        macro_replay=2,
        macro_epochs=2,
        macro_is_ratio=True,
        macro_clip_ratio=0.2,
        aux_act3_target="clear",
        macro_entropy=0.015,
        macro_target_kl=0.05,
        macro_critic_loss="hl_gauss",
        macro_campfire_gauge_coef=0.0,
        macro_card_gauge_coef=0.0,
        campfire_cf_coef=0.0,
        campfire_cf_min_adv=1e-6,
        macro_grpo_coef=0.5,
        macro_aux_head_coef=0.05,
    )
    out = run_macro_ppo_update(
        mnet, critic, ema, opt_m, opt_c, results, 1.0, 1.0, 1.0, args,
        macro_replay=replay, current_game=10,
    )
    diag = out["est_diag"]
    assert diag["grpo_groups"] == 2
    assert diag["grpo_within_std"] > 0.1
    assert diag["aux_survival_loss"] > 0.0
    assert torch.isfinite(out["tot_macro_loss"])


def test_wave6b_aux_survival_head_zero_disruption_graft_and_onnx_contract(tmp_path):
    from slay_next.models.macro_scorer import graft_scorer_state_dict
    from slay_next.training.macro_ppo import export_macro_onnx

    torch.manual_seed(17)
    net = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).eval()
    assert hasattr(net, "aux_survival_head")

    x = torch.randn(4, INPUT_DIM)
    with torch.no_grad():
        ref_scores = net(x)

    # 1. Strip aux_survival_head.* (legacy Epoch 6 checkpoint) -> graft -> strict reload -> 0.0 diff
    sd_no_aux = {k: v.clone() for k, v in net.state_dict().items() if not k.startswith("aux_survival_head.")}
    grafted = graft_scorer_state_dict(sd_no_aux, target_obs_dim=OBS_DIM, embed_dim=net.embed_dim)
    net2 = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).eval()
    net2.load_state_dict(grafted, strict=True)
    with torch.no_grad():
        assert torch.allclose(net2(x), ref_scores, atol=1e-7)

    # 2. Training aux_survival_head computes finite loss & grads without leaking into ONNX 860->1
    net.train()
    rng = np.random.default_rng(19)
    obs = rng.normal(0.0, 0.2, size=(OBS_DIM,)).astype(np.float32)
    descs = [rng.normal(0.0, 0.2, size=(DESC_DIM,)).astype(np.float32) for _ in range(3)]
    res = [{"macro_traj": [(obs, descs, 0, 0.5, obs, 1.0, 1, False, -1.1)], "floor": 52, "act": 4, "is_act3_clear": True, "is_heart_win": True}]
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    prep = prepare_macro_batch(res, [[0.5]], [[0.5]], 0.0, 1.0, "clear", True, torch.device("cpu"), torch.float32)
    diag = {}
    al, cl, n = batch_macro_loss(
        net, critic, res, [[0.5]], [[0.5]], 0.0, 1.0,
        use_is_ratio=True, diag=diag, prepared=prep, aux_head_coef=0.05,
    )
    assert n == 1 and "aux_survival_loss" in diag
    net.zero_grad()
    (al + cl).backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in net.aux_survival_head.parameters())

    onnx_path = tmp_path / "macro_model.onnx"
    export_macro_onnx(net.eval(), onnx_path)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_shape = sess.get_inputs()[0].shape
    out_shape = sess.get_outputs()[0].shape
    assert in_shape[1] == INPUT_DIM == 860
    assert out_shape[-1] == 1
    ort_out = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
    with torch.no_grad():
        pt_out = net(x).numpy()
    assert np.allclose(ort_out, pt_out, atol=1e-4)


def test_wave6b_deck_cf_oracle_boss_relic_campfire_smith_heart_and_async(monkeypatch):
    import sts_rust_engine as E
    from slay_next.training.deck_cf_oracle import CounterfactualDeckOracle

    oracle = CounterfactualDeckOracle(min_margin=5.0, min_z=1.5, n_rollouts_per_boss=4, refresh_every=16, include_heart=True)
    seen_monsters = []

    def _fake_scores(specs):
        out = []
        for mod_deck, mons, relics, *_ in specs:
            seen_monsters.append(list(mons))
            if "SneckoEye" in relics or "DemonForm+" in mod_deck:
                out.append([140.0, 138.0, 142.0, 141.0])
            else:
                out.append([0.0, 0.0, 0.0, 0.0])
        return out

    monkeypatch.setattr(E, "batch_rollout_scores", _fake_scores)
    snaps = [
        {
            "kind": "boss_relic",
            "floor": 34,
            "obs": np.zeros(OBS_DIM, dtype=np.float32),
            "descs": [[0.0] * DESC_DIM for _ in range(3)],
            "deck": ["Strike_R", "Defend_R", "DemonForm"],
            "relics": ["BurningBlood"],
            "offers": ["TinyHouse", "SneckoEye", "Sozu"],
        },
        {
            "kind": "campfire_smith",
            "floor": 52,
            "obs": np.zeros(OBS_DIM, dtype=np.float32),
            "descs": [[0.0] * DESC_DIM for _ in range(2)],
            "deck": ["Strike_R", "DemonForm"],
            "relics": ["BurningBlood"],
            "rest_idx": 0,
            "smith_idx": 1,
            "heal_amount": 0.0,
        },
    ]
    assert oracle.add_snapshots(snaps) == 2
    assert oracle.submit_refresh_async(done_games=16) is True
    deadline = time.time() + 10.0
    rep = None
    while time.time() < deadline:
        rep = oracle.poll_refresh()
        if rep is not None:
            break
        time.sleep(0.01)
    oracle.close()
    assert rep is not None
    assert rep["evaluated"] == 2
    assert rep["accepted"] == 2
    kinds = {e["kind"]: e["best_idx"] for e in oracle.buffer}
    assert kinds["boss_relic"] == 1
    assert kinds["campfire_smith"] == 1
    assert ["SpireShield", "SpireSpear"] in seen_monsters
    assert ["CorruptHeart"] in seen_monsters
    assert EPOCH6_PRESET["deck_cf_coef"] == pytest.approx(0.03)
    assert EPOCH6_PRESET["deck_cf_update_every"] == 256
    assert EPOCH6_PRESET["macro_seed_group_size"] == 4
    assert EPOCH6_PRESET["macro_grpo_coef"] == pytest.approx(0.5)
    assert EPOCH6_PRESET["macro_aux_head_coef"] == pytest.approx(0.05)


def test_wave6c_battle_kl_per_ring_buffer_sims_weight_and_value_clip():
    from slay_next.models.entity_transformer import EntityTransformer
    from slay_next.training.battle_ppo import (
        BATTLE_ACTION_DIM,
        BATTLE_OBS_DIM,
        BattleReplayRingBuffer,
        _run_battle_track,
        run_battle_ppo_distill_update,
    )
    from slay_next.training.macro_ppo import EMA

    # 1. Backward compatibility loading legacy _ring_v1 state_dict lacking kl_div/pred_val/sims_used
    legacy_rb = BattleReplayRingBuffer(capacity=16, seed=3)
    obs = np.zeros((2, BATTLE_OBS_DIM), dtype=np.float32)
    mask = np.zeros((2, BATTLE_ACTION_DIM), dtype=np.float32)
    mask[:, 0] = 1.0
    mask[:, 75] = 1.0
    pi = np.zeros((2, BATTLE_ACTION_DIM), dtype=np.float32)
    pi[:, 0] = 0.8
    pi[:, 75] = 0.2
    legacy_rb.append_batch(
        obs, mask, np.array([0, 0]), np.array([-0.3, -0.3], dtype=np.float32),
        pi, np.array([1.0, -2.0], dtype=np.float32), np.array([1.0, 0.0], dtype=np.float32),
        np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32), np.array([1.0, 2.0], dtype=np.float32),
    )
    legacy_sd = legacy_rb.state_dict()
    for k in ("pred_val", "kl_div", "sims_used"):
        legacy_sd.pop(k, None)
    reloaded = BattleReplayRingBuffer(capacity=16, seed=9)
    assert reloaded.load_state_dict(legacy_sd) == 2
    sb = reloaded.sample_batch(2)
    assert np.allclose(sb["sims_used"], 50.0)
    assert np.allclose(sb["kl_div"], 0.0)
    assert sb["pred_val"].shape == (2,)

    # 2. KL-PER priority exact formula + Track B normalized sims_used weighting + Track A value_clip
    torch.manual_seed(11)
    bnet = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=64, n_heads=2, n_layers=1)
    ema = EMA(bnet)
    opt = torch.optim.AdamW(bnet.parameters(), lr=1e-4)
    rb = BattleReplayRingBuffer(capacity=32, seed=5)
    # 16 teacher items + 16 PPO items
    batch = {
        "obs": np.random.default_rng(21).normal(0, 0.2, size=(32, BATTLE_OBS_DIM)).astype(np.float32),
        "mask": np.tile(mask[:1], (32, 1)),
        "action": np.zeros(32, dtype=np.int64),
        "is_teacher": np.array([1.0] * 16 + [0.0] * 16, dtype=np.float32),
        "old_log_prob": np.full(32, -0.5, dtype=np.float32),
        "beh_log_prob": np.full(32, -0.5, dtype=np.float32),
        "target_pi": np.tile(pi[:1], (32, 1)),
        "target_val": np.concatenate([np.full(16, 4.0, dtype=np.float32), np.linspace(-3.0, 3.0, 16, dtype=np.float32)]),
        "gae_adv": np.linspace(-1.0, 1.0, 32, dtype=np.float32),
        "target_win": np.array([1.0] * 8 + [0.0] * 8 + [1.0] * 16, dtype=np.float32),
        "target_hp_delta": np.zeros(32, dtype=np.float32),
        "target_dmg": np.zeros(32, dtype=np.float32),
        "pred_val": np.full(32, 1.0, dtype=np.float32),
        "kl_div": np.array([2.5] * 16 + [0.0] * 16, dtype=np.float32),
        "sims_used": np.array([12.5] * 8 + [200.0] * 8 + [50.0] * 16, dtype=np.float32),
        "is_hard": np.array([True] * 16 + [False] * 16, dtype=bool),
    }
    res = run_battle_ppo_distill_update(
        bnet, ema, opt, batch, rb, torch.device("cpu"), torch.float32, False,
        battle_epochs=1, battle_batch_size=16, value_clip=0.5,
    )
    assert res["total_steps"] > 0 and np.isfinite(res["battle_loss_val"])
    assert len(rb) == 16
    # is_hard(1.0) + 2*min(3,2.5)(5.0) + 0.5*min(4,|4-1|)(1.5) + 1.5*loss + 0.5
    assert rb.priority[0] == pytest.approx(1.0 + 5.0 + 1.5 + 0.0 + 0.5, abs=1e-4)
    assert rb.priority[8] == pytest.approx(1.0 + 5.0 + 1.5 + 1.5 + 0.5, abs=1e-4)

    # Check Track A value_clip reduces gradient/loss change vs unclipped when pred far from old_val
    bnet_a = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=64, n_heads=2, n_layers=1)
    l_unclip, _, _ = _run_battle_track(
        bnet_a, torch.optim.SGD(bnet_a.parameters(), lr=0.0), torch.device("cpu"), torch.float32, False, 16,
        batch["obs"][:16], batch["mask"][:16], batch["action"][:16], batch["old_log_prob"][:16],
        batch["target_pi"][:16], np.full(16, 20.0, dtype=np.float32), batch["gae_adv"][:16],
        batch["target_win"][:16], batch["target_hp_delta"][:16], batch["target_dmg"][:16],
        mode="ppo", n_epochs=1, t_old_val=np.full(16, -20.0, dtype=np.float32), value_clip=0.2,
    )
    l_base, _, _ = _run_battle_track(
        bnet_a, torch.optim.SGD(bnet_a.parameters(), lr=0.0), torch.device("cpu"), torch.float32, False, 16,
        batch["obs"][:16], batch["mask"][:16], batch["action"][:16], batch["old_log_prob"][:16],
        batch["target_pi"][:16], np.full(16, 20.0, dtype=np.float32), batch["gae_adv"][:16],
        batch["target_win"][:16], batch["target_hp_delta"][:16], batch["target_dmg"][:16],
        mode="ppo", n_epochs=1, t_old_val=np.full(16, -20.0, dtype=np.float32), value_clip=0.0,
    )
    assert l_unclip >= l_base - 1e-6


def test_wave6c_rust_leaf_value_nnue_torch_parity_and_runic_dome():
    import json
    import sts_rust_engine as E
    from slay_next.training.playout_coevolve import (
        LEAF_DENSE_DIM,
        LEAF_RELIC_BITS,
        LEAF_VALUE_W_COUNT,
        LeafValueNnueTorch,
    )

    assert LEAF_VALUE_W_COUNT == 2913
    torch.manual_seed(29)
    net = LeafValueNnueTorch().eval()
    # Non-zero head weights to test full tanh/fc3 path
    with torch.no_grad():
        net.fc3.weight.normal_(0.0, 0.25)
        net.fc3.bias.fill_(0.12)
    flat = net.to_flat()
    assert len(flat) == LEAF_VALUE_W_COUNT

    rng = np.random.default_rng(31)
    for _ in range(10):
        dense = rng.normal(0.0, 1.0, size=(LEAF_DENSE_DIM,)).astype(np.float32)
        mon_id = int(rng.integers(0, 68))
        rmask = int(rng.integers(0, 2**31))
        rb = np.array([(rmask >> b) & 1 for b in range(LEAF_RELIC_BITS)], dtype=np.float32)
        with torch.no_grad():
            py_v = float(net(
                torch.from_numpy(dense).unsqueeze(0),
                torch.tensor([mon_id], dtype=torch.long),
                torch.from_numpy(rb).unsqueeze(0),
            ).item())
        rs_v = float(E.eval_leaf_value_parts(dense.tolist(), mon_id, rmask, flat))
        assert abs(py_v - rs_v) < 1e-5

    # RunicDome zero-leakage check via snapshot feature extraction
    snap_base = {
        "hp": 60, "max_hp": 80, "block": 5, "energy": 3, "energy_max": 3,
        "floor": 12, "turn": 2, "relics": ["RunicDome", "ChemicalX"],
        "hand": [{"id": "Strike_R", "upgrades": 0, "cost": 1}],
        "draw": [], "discard": [], "exhaust": [],
        "monsters": [{"id": "JawWorm", "current_hp": 35, "max_hp": 44, "intent": "ATTACK", "intent_dmg": 28, "intent_hits": 1}],
    }
    snap_alt = json.loads(json.dumps(snap_base))
    snap_alt["monsters"][0]["intent"] = "BUFF"
    snap_alt["monsters"][0]["intent_dmg"] = 0
    snap_alt["monsters"][0]["intent_hits"] = 0
    f1, m1, r1 = E.extract_leaf_value_features_json(json.dumps(snap_base))
    f2, m2, r2 = E.extract_leaf_value_features_json(json.dumps(snap_alt))
    assert f1 == f2 and m1 == m2 and r1 == r2
    assert (r1 & (1 << 24)) != 0, "ChemicalX bit 24 must be set via known_relic_bit(100)"


def test_wave6c_playout_coevolver_leaf_value_fit_and_sidecar_json(tmp_path):
    import json
    import sts_rust_engine as E
    from slay_next.training.playout_coevolve import LEAF_DENSE_DIM, LEAF_VALUE_W_COUNT, PlayoutCoEvolver

    orig_w = list(E.get_playout_weights())
    orig_leaf = E.get_leaf_value_weights()
    try:
        coe = PlayoutCoEvolver(max_samples=512, update_every=32, min_samples=32, seed=41, nnue_enabled=False)
        rng = np.random.default_rng(43)
        samples = []
        for i in range(160):
            d = rng.normal(0.0, 0.5, size=(LEAF_DENSE_DIM,)).astype(np.float32)
            tv = float(np.clip(0.25 + 0.9 * np.tanh(d[0] - 0.5 * d[10]), -1.0, 1.5))
            samples.append({
                "dense": d, "mon_id": i % 10, "relic_mask": (1 << (i % 16)),
                "terminal_value": tv, "act": 2, "is_boss": False, "is_elite": False, "game_seed": 1000 + i,
            })
        assert coe.add_leaf_samples(samples) == 160
        rep = coe.maybe_refresh_leaf_value(lr=8e-3, epochs=12, batch_size=32)
        assert rep is not None and rep["accepted"] is True
        assert rep["val_loss_after"] < rep["val_loss_before"] - 1e-3
        assert coe.active_leaf_weights is not None and len(coe.active_leaf_weights) == LEAF_VALUE_W_COUNT
        assert E.get_leaf_value_weights() == pytest.approx(coe.active_leaf_weights, abs=1e-6)

        sidecar = coe.export_json(tmp_path / "playout_weights.json")
        blob = json.loads(sidecar.read_text(encoding="utf-8"))
        assert "leaf_value_weights" in blob and len(blob["leaf_value_weights"]) == LEAF_VALUE_W_COUNT

        coe2 = PlayoutCoEvolver(max_samples=128, update_every=32, min_samples=32, seed=41)
        assert coe2.load_state_dict(coe.state_dict()) is True
        assert coe2.active_leaf_weights == pytest.approx(coe.active_leaf_weights, abs=1e-6)
    finally:
        E.set_playout_weights(orig_w)
        E.set_leaf_value_weights(orig_leaf)


def test_wave6c_truncated_rollout_blend_and_config_flags():
    import sts_rust_engine as E
    from slay_next.training.config import build_parser
    from slay_next.training.playout_coevolve import zero_leaf_value_weights

    parser = build_parser()
    args = parser.parse_args(["--battle-value-clip", "0.25", "--leaf-value-blend", "0.35", "--leaf-truncate-turns", "4"])
    assert args.battle_value_clip == pytest.approx(0.25)
    assert args.leaf_value_blend == pytest.approx(0.35)
    assert args.leaf_truncate_turns == 4

    orig_leaf = E.get_leaf_value_weights()
    try:
        E.set_leaf_value_weights(zero_leaf_value_weights())
        E.set_leaf_truncate_turns(2)
        E.set_leaf_value_blend(0.5)
        env = E.RustFullRunEnv(seed=777, shaping_coef=0.02)
        while env.phase_str() not in ("BATTLE", "GAME_OVER", "VICTORY"):
            acts = env.valid_macro_actions() if hasattr(env, "valid_macro_actions") else [0]
            env.step_macro(acts[0] if acts else 0)
        if env.phase_str() == "BATTLE":
            act, dist = env.get_battle_mcts(16)
            assert 0 <= act < 76 and abs(sum(dist) - 1.0) < 1e-3
    finally:
        E.set_leaf_value_blend(0.0)
        E.set_leaf_truncate_turns(6)
        E.set_leaf_value_weights(orig_leaf)


def test_wave6d_batched_game_runner_eval_parity_and_trajectory_isolation():
    from slay_next.models.entity_transformer import EntityTransformer
    from slay_next.models.macro_scorer import MacroCritic, MacroScorer
    from slay_next.training.battle_ppo import BATTLE_ACTION_DIM, BATTLE_OBS_DIM, flatten_battle_traj
    from slay_next.training.config import build_parser
    from slay_next.training.macro_ppo import INPUT_DIM, OBS_DIM
    from slay_next.training.rollout_worker import BatchedGameRunner, play_coevolve_game

    args = build_parser().parse_args(["--envs-per-worker", "4"])
    assert args.envs_per_worker == 4

    torch.manual_seed(61)
    m_net = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).eval()
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).eval()
    b_net = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=64, n_heads=2, n_layers=1).eval()

    seeds = [101, 202, 303]
    seq_res = [
        play_coevolve_game(s, m_net, b_net, macro_critic=critic, train=False, mcts_sims=8, eval_mode="pure")
        for s in seeds
    ]
    batched_res = BatchedGameRunner.run_games(
        [{"seed": s, "train": False, "mcts_sims": 8, "eval_mode": "pure"} for s in seeds],
        m_net, b_net, macro_critic=critic,
    )
    assert len(batched_res) == 3
    for rs, rb in zip(seq_res, batched_res):
        assert rs["seed"] == rb["seed"]
        assert rs["floor"] == rb["floor"]
        assert rs["act"] == rb["act"]
        assert rs["win"] == rb["win"]
        assert rs["deck_cards"] == rb["deck_cards"]

    train_specs = [
        {"seed": s, "train": True, "mcts_sims": 8, "teacher_prob": 0.5, "collect_playout": True}
        for s in [404, 505, 606]
    ]
    tr_res = BatchedGameRunner.run_games(train_specs, m_net, b_net, macro_critic=critic)
    assert [r["seed"] for r in tr_res] == [404, 505, 606]
    for r in tr_res:
        assert r["crashed"] is False
        assert len(r["macro_traj"]) >= 1
        assert len(r["battle_traj"]) >= 1
        fb = flatten_battle_traj(r["battle_traj"], boss_oversample=1)
        assert fb is not None and fb["n"] >= 1
        assert "kl_div" in fb and "sims_used" in fb and "pred_val" in fb


def test_wave6d_ab_search_calibration_smoke(tmp_path):
    from tools.ab_search_calibration import main as cal_main

    out_json = tmp_path / "cal_smoke.json"
    rep = cal_main([
        "--seeds", "2",
        "--mcts-sims", "8",
        "--workers", "1",
        "--untrained",
        "--arms", "puct_noprior_ref,gumbel_prior_tau16",
        "--out-json", str(out_json),
    ])
    assert rep["n_seeds"] == 2
    assert "puct_noprior_ref" in rep["arms"]
    assert "gumbel_prior_tau16" in rep["arms"]
    assert "paired_delta" in rep["arms"]["gumbel_prior_tau16"]["stats"]
    assert out_json.exists()


def test_wave6_bug1_batched_runner_pbrs_matches_play_coevolve_game():
    from slay_next.training.rollout_worker import BatchedGameRunner, play_coevolve_game

    torch.manual_seed(11)
    mnet = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).eval()
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).eval()
    bnet = EntityTransformer(
        obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4,
    ).eval()
    ropt = {"heart_potential": 0.2, "key_potential": 0.1, "report_alt": True}

    spec = {
        "seed": 101,
        "train": True,
        "mcts_sims": 4,
        "teacher_prob": 1.0,
        "explore_eps": 0.0,
        "reward_opts": ropt,
    }
    res_batched = BatchedGameRunner.run_games([spec], mnet, bnet, macro_critic=critic)[0]
    assert res_batched["crashed"] is False, res_batched.get("crash_error")
    assert res_batched["floor"] >= 1
    assert len(res_batched["macro_traj"]) >= 1
    rt_b = res_batched["reward_terms"]
    assert rt_b is not None
    assert rt_b.get("phi_source") == "aux+key"
    assert rt_b.get("phi_coef") == pytest.approx(0.2)
    assert len(rt_b.get("heart_phi", [])) == len(res_batched["macro_traj"])
    assert res_batched["reward_terms_alt"] is not None

    res_single = play_coevolve_game(
        101, mnet, bnet, macro_critic=critic, train=True, mcts_sims=4,
        teacher_prob=1.0, explore_eps=0.0, reward_opts=ropt,
    )
    assert res_single["crashed"] is False
    rt_s = res_single["reward_terms"]
    assert rt_s is not None and rt_s.get("phi_source") == "aux+key"
    assert res_single["reward_terms_alt"] is not None


def test_wave6_bug2_async_eval_loop_leaf_weights_and_stop_event(tmp_path):
    import multiprocessing as mp
    from slay_next.training.playout_coevolve import LEAF_VALUE_W_COUNT, PLAYOUT_FEAT_DIM, PLAYOUT_NNUE_W_COUNT
    from slay_next.training.rollout_worker import async_eval_loop

    ctx = mp.get_context("spawn")
    job_q = ctx.Queue()
    out_q = ctx.Queue()
    stop_ev = ctx.Event()

    mnet = MacroScorer(input_dim=INPUT_DIM, aux_dim=4).eval()
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4).eval()
    bnet = EntityTransformer(
        obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=256, n_heads=4, n_layers=4,
    ).eval()
    pw = [0.01] * PLAYOUT_FEAT_DIM
    pnn = [0.002] * PLAYOUT_NNUE_W_COUNT
    plw = [0.003] * LEAF_VALUE_W_COUNT

    proc = ctx.Process(
        target=async_eval_loop,
        args=(job_q, out_q, None, 2),
        kwargs={"stop_event": stop_ev},
        daemon=False,
    )
    proc.start()
    try:
        job_q.put({
            "type": "EVAL_JOB",
            "done": 128,
            "macro_sd": {k: v.cpu() for k, v in mnet.state_dict().items()},
            "critic_sd": {k: v.cpu() for k, v in critic.state_dict().items()},
            "battle_sd": {k: v.cpu() for k, v in bnet.state_dict().items()},
            "track1_seeds": [11],
            "caliber_seeds": [21],
            "dyn_seeds": [],
            "pure_mode": "pure",
            "eval_caliber_sims": 4,
            "mcts_sims": 4,
            "bsv": "rollout",
            "rv_path": "",
            "h_turns": 2,
            "h_steps": 12,
            "dets": 1,
            "playout_weights": pw,
            "playout_nnue_weights": pnn,
            "playout_leaf_weights": plw,
            "eval_search_prior": "off",
            "cur_best_fixed": 0.0,
            "sealed_eval_seeds": [],
            "confirm_sealed_seeds": [],
            "best_score": 0.0,
            "best_sealed_floor": 0.0,
            "best_sealed_win_rate": 0.0,
            "best_sealed_per_seed": {},
            "best_confirm_floor": 0.0,
            "best_confirm_per_seed": {},
            "promotion_disabled_reason": "",
            "swa_top_k": 0,
            "ckdir": str(tmp_path),
        })
        payload = out_q.get(timeout=120)
        assert payload["done"] == 128
        assert payload["playout_weights"] == pw
        assert payload["playout_nnue_weights"] == pnn
        assert payload["playout_leaf_weights"] == plw
        stop_ev.set()
        proc.join(timeout=10)
        assert not proc.is_alive()
    finally:
        stop_ev.set()
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)


def test_wave6_bug3_champion_pool_deterministic_rng_for_seed_groups(tmp_path):
    import random as _py_random
    from slay_next.training.champion_deck_pool import ChampionDeckPool

    pool = ChampionDeckPool(tmp_path / "champ.json", max_size=8, champion_prob=0.5)
    pool.register_deck(["Strike_R", "Bash", "PommelStrike"], floor=45, is_win=False, loadout={"relics": ["Burning Blood"]})
    pool.register_deck(["Strike_R", "DemonForm", "Reaper"], floor=55, is_win=True, loadout={"relics": ["Burning Blood", "SneckoEye"]})

    picks = [
        (
            pool.should_use_champion(train=True, rng=_py_random.Random(98765)),
            pool.sample_entry(rng=_py_random.Random(98765)),
            pool.sample_deck(rng=_py_random.Random(98765)),
        )
        for _ in range(4)
    ]
    assert all(p == picks[0] for p in picks)


def test_wave6_bug4_leaf_target_active_battle_priority_and_untruncated_cf_rollout():
    import sts_rust_engine as E
    from slay_next.training.macro_features import build_choices
    from slay_next.training.playout_coevolve import LEAF_VALUE_W_COUNT

    env = E.RustFullRunEnv(seed=77, shaping_coef=0.02)
    env.reset()
    # Advance through battle 1 to completion, then enter battle 2 and stop mid-fight
    battle1_done = False
    entered_battle2 = False
    snap1 = None
    b1_target = None
    for _ in range(200):
        ph = env.phase_str()
        if ph in ("GAME_OVER", "VICTORY"):
            break
        if ph == "BATTLE":
            if not battle1_done:
                if snap1 is None:
                    snap1 = env.get_battle_leaf_snapshot()
                acts = env.valid_actions()
                _, _, is_over, is_win = env.step_battle(acts[0])
                if is_over:
                    battle1_done = True
                    assert is_win
                    b1_target = env.compute_last_battle_leaf_target(*snap1[3:])
            else:
                entered_battle2 = True
                break
        else:
            _, _, exec_acts = build_choices(env)
            env.step_macro(int(exec_acts[0]) if exec_acts else 0)

    assert battle1_done and entered_battle2 and env.phase_str() == "BATTLE"
    assert b1_target is not None and b1_target > 0.0
    # In active battle 2 with monsters alive, leaf target must reflect battle 2 (< 0), NOT battle 1's win meta
    snap2 = env.get_battle_leaf_snapshot()
    assert snap2 is not None and len(snap2[0]) > 0
    deadlock_target = env.compute_last_battle_leaf_target(*snap2[3:])
    assert deadlock_target < 0.0

    # Untruncated batch_rollout_scores despite STS_LEAF_VALUE_BLEND=0.8 and truncate_turns=1
    orig_pw = E.get_playout_weights() if hasattr(E, "get_playout_weights") else None
    orig_nnue = E.get_playout_nnue_weights() if hasattr(E, "get_playout_nnue_weights") else None
    orig_leaf = E.get_leaf_value_weights() if hasattr(E, "get_leaf_value_weights") else None
    try:
        if orig_pw is not None and hasattr(E, "set_playout_nnue_weights"):
            E.set_playout_nnue_weights([0.0] * len(orig_pw), None, [0.0] * LEAF_VALUE_W_COUNT)
        else:
            E.set_leaf_value_weights([0.0] * LEAF_VALUE_W_COUNT)
        E.set_leaf_value_blend(0.0)
        E.set_leaf_truncate_turns(6)
        deck = ["Strike_R"] * 5 + ["Defend_R"] * 5 + ["Bash"]
        scores_base = E.batch_rollout_scores([(deck, ["Cultist"], ["Burning Blood"], 123, 6)])[0]
        E.set_leaf_value_blend(0.8)
        E.set_leaf_truncate_turns(1)
        scores = E.batch_rollout_scores([(deck, ["Cultist"], ["Burning Blood"], 123, 6)])[0]
        assert scores == scores_base
        assert any(s >= 100.0 for s in scores), f"Expected untruncated Cultist wins >=100, got {scores}"
    finally:
        E.set_leaf_value_blend(0.0)
        E.set_leaf_truncate_turns(6)
        if orig_pw is not None and hasattr(E, "set_playout_nnue_weights"):
            E.set_playout_nnue_weights(orig_pw, orig_nnue, orig_leaf)
        else:
            E.set_leaf_value_weights(orig_leaf)


def test_wave6_bug5_watchdog_leaf_rollback_and_smiling_mask_cost_zero(monkeypatch):
    from slay_next.training.deck_cf_oracle import CounterfactualDeckOracle
    from slay_next.training.watchdog import DriftWatchdog
    import sts_rust_engine as E

    # Watchdog preserves & restores playout_leaf_weights including None
    wd = DriftWatchdog(
        enabled=True, rollback_enabled=True, rollback_margin=2.0,
        consecutive_drops_trigger=1, min_games_before_rollback=0, cooldown_games=0,
    )
    mnet = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    bnet = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=64, n_heads=2, n_layers=1)
    leaf_anchor = [0.125] * 8
    wd.set_anchor(
        100, 40.0, mnet.state_dict(), critic.state_dict(), bnet.state_dict(),
        [0.5] * 4, playout_nnue_weights=[0.2] * 4, playout_leaf_weights=leaf_anchor,
    )
    ev1 = wd.observe_eval(
        200, 30.0, mnet.state_dict(), critic.state_dict(), bnet.state_dict(),
        [0.9] * 4, playout_nnue_weights=[0.9] * 4, playout_leaf_weights=[0.9] * 8,
    )
    assert ev1["action"] == "warn_drop"
    ev = wd.observe_eval(
        300, 30.0, mnet.state_dict(), critic.state_dict(), bnet.state_dict(),
        [0.9] * 4, playout_nnue_weights=[0.9] * 4, playout_leaf_weights=[0.9] * 8,
    )
    assert ev["action"] == "rollback"
    assert ev["playout_leaf"] == leaf_anchor

    # Smiling Mask purge_gold_cost == 0.0 must apply 0 penalty, not default 75.0 * 0.04 = 3.0
    oracle = CounterfactualDeckOracle(min_margin=0.5, min_z=1.0, n_rollouts_per_boss=4)
    snap = {
        "kind": "shop_purge",
        "obs": np.zeros(OBS_DIM, dtype=np.float32),
        "descs": [np.zeros(DESC_DIM, dtype=np.float32), np.zeros(DESC_DIM, dtype=np.float32)],
        "deck": ["Strike_R", "Strike_R", "Bash", "Defend_R"],
        "relics": ["Burning Blood", "Smiling Mask"],
        "floor": 10,
        "purge_idx": 0,
        "leave_idx": 1,
        "purge_card_name": "Strike_R",
        "purge_gold_cost": 0.0,
    }
    monkeypatch.setattr(
        E, "batch_rollout_scores",
        lambda specs: [[101.5] * 4 if len(s[0]) < 4 else [100.0] * 4 for s in specs],
    )
    res = oracle._compute_refresh_candidates([snap], done_games=10, include_heart=False)
    assert len(res["accepted_entries"]) == 1
    assert res["accepted_entries"][0]["best_idx"] == 0
    assert res["accepted_entries"][0]["spread"] == pytest.approx(1.5, abs=1e-5)


def test_wave6_followup_nonsticky_leaf_value_weights_and_calibration_isolation(tmp_path, monkeypatch):
    import json
    import sts_rust_engine as E
    from slay_next.training.playout_coevolve import (
        LEAF_VALUE_W_COUNT,
        PLAYOUT_NNUE_W_COUNT,
        PLAYOUT_W_COUNT,
        PlayoutCoEvolver,
    )
    import tools.ab_search_calibration as ab_cal

    orig_pw = list(E.get_playout_weights())
    orig_nnue = E.get_playout_nnue_weights()
    orig_leaf = E.get_leaf_value_weights()

    pw = [0.01] * PLAYOUT_W_COUNT
    nnue = [0.002] * PLAYOUT_NNUE_W_COUNT
    leaf = [0.005] * LEAF_VALUE_W_COUNT
    try:
        # 1. Rust set_playout_nnue_weights(..., None) must clear leaf_value (non-sticky), matching nnue,
        # and empty/bad-length slices must fail without clobbering active weights.
        E.set_playout_nnue_weights(pw, nnue, leaf)
        got_leaf = E.get_leaf_value_weights()
        assert got_leaf is not None and len(got_leaf) == LEAF_VALUE_W_COUNT
        assert E.get_playout_nnue_weights() is not None
        with pytest.raises(ValueError):
            E.set_playout_nnue_weights(pw, nnue, [])
        with pytest.raises(ValueError):
            E.set_leaf_value_weights([])
        assert E.get_leaf_value_weights() is not None
        E.set_playout_nnue_weights(pw, nnue, None)
        assert E.get_leaf_value_weights() is None
        assert E.get_playout_nnue_weights() is not None

        # 2. PlayoutCoEvolver.set_weights: explicit None clears, omitted preserves, bad input rejects atomically.
        coe = PlayoutCoEvolver(initial_weights=pw)
        assert coe.set_weights(pw, bump_version=False, nnue_weights=nnue, leaf_value_weights=leaf) is True
        assert coe.active_nnue_weights is not None
        assert coe.active_leaf_weights is not None
        assert E.get_leaf_value_weights() is not None

        ver_before = coe.version
        assert coe.set_weights(pw, bump_version=True) is True
        assert coe.version == ver_before + 1
        assert coe.active_nnue_weights is not None
        assert coe.active_leaf_weights is not None
        assert E.get_leaf_value_weights() is not None

        assert coe.set_weights(pw, bump_version=True, leaf_value_weights=[1.0]) is False
        assert coe.version == ver_before + 1
        assert coe.active_leaf_weights is not None
        assert coe.set_weights(pw, bump_version=True, leaf_value_weights=[float("nan")] * LEAF_VALUE_W_COUNT) is False
        assert coe.version == ver_before + 1
        assert coe.active_leaf_weights is not None
        assert coe.set_weights(pw, bump_version=True, leaf_value_weights="bad") is False
        assert coe.version == ver_before + 1
        assert coe.active_leaf_weights is not None

        assert coe.set_weights(pw, bump_version=False, leaf_value_weights=None) is True
        assert coe.active_leaf_weights is None
        assert coe.active_nnue_weights is not None
        assert E.get_leaf_value_weights() is None
        assert E.get_playout_nnue_weights() is not None

        assert coe.set_weights(pw, bump_version=False, nnue_weights=None) is True
        assert coe.active_nnue_weights is None
        assert E.get_playout_nnue_weights() is None

        # load_state_dict without leaf_value_weights must clear prior leaf weights.
        assert coe.load_state_dict({"weights": pw, "nnue_weights": nnue, "leaf_value_weights": leaf, "version": 5}) is True
        assert coe.active_leaf_weights is not None and E.get_leaf_value_weights() is not None
        assert coe.load_state_dict({"weights": pw, "version": 6}) is True
        assert coe.active_leaf_weights is None
        assert coe.active_nnue_weights is None
        assert E.get_leaf_value_weights() is None

        # 3. tools/ab_search_calibration sidecar helper & sequential workers<=1 arm isolation.
        with_leaf = tmp_path / "with_leaf.json"
        no_leaf = tmp_path / "no_leaf.json"
        with_leaf.write_text(json.dumps({"weights": pw, "nnue_weights": nnue, "leaf_value_weights": leaf}), encoding="utf-8")
        no_leaf.write_text(json.dumps({"weights": pw}), encoding="utf-8")

        ab_cal._apply_playout_sidecar(str(with_leaf))
        assert E.get_leaf_value_weights() is not None
        assert ab_cal._playout_sidecar_has_leaf(str(with_leaf)) is True
        assert ab_cal._playout_sidecar_has_leaf(str(no_leaf)) is False
        assert ab_cal._playout_sidecar_has_leaf(None) is False
        assert ab_cal._playout_sidecar_has_leaf(str(tmp_path / "missing.json")) is False

        ab_cal._apply_playout_sidecar(str(no_leaf))
        assert E.get_leaf_value_weights() is None
        ab_cal._apply_playout_sidecar(str(with_leaf))
        assert E.get_leaf_value_weights() is not None
        ab_cal._apply_playout_sidecar(None)
        assert E.get_leaf_value_weights() is None
        ab_cal._apply_playout_sidecar(str(with_leaf))
        ab_cal._apply_playout_sidecar(str(tmp_path / "missing.json"))
        assert E.get_leaf_value_weights() is None

        # Malformed sidecar leaf_value_weights must report False in _playout_sidecar_has_leaf and raise without clobbering.
        bad_empty = tmp_path / "bad_empty.json"
        bad_short = tmp_path / "bad_short.json"
        bad_str = tmp_path / "bad_str.json"
        bad_zero = tmp_path / "bad_zero.json"
        bad_empty.write_text(json.dumps({"weights": pw, "leaf_value_weights": []}), encoding="utf-8")
        bad_short.write_text(json.dumps({"weights": pw, "leaf_value_weights": [1.0, 2.0]}), encoding="utf-8")
        bad_str.write_text(json.dumps({"weights": pw, "leaf_value_weights": "bad"}), encoding="utf-8")
        bad_zero.write_text(json.dumps({"weights": pw, "leaf_value_weights": 0}), encoding="utf-8")
        for bp in (bad_empty, bad_short, bad_str, bad_zero):
            assert ab_cal._playout_sidecar_has_leaf(str(bp)) is False
        ab_cal._apply_playout_sidecar(str(with_leaf))
        for bp in (bad_empty, bad_short, bad_str, bad_zero):
            with pytest.raises(ValueError):
                ab_cal._apply_playout_sidecar(str(bp))
            assert E.get_leaf_value_weights() is not None

        ab_cal.run_calibration(
            [ab_cal.CalibrationArm("leaf_arm", leaf_value_blend=0.5, leaf_truncate_turns=2)],
            [11],
            mcts_sims=4,
            workers=1,
            playout_path=str(with_leaf),
            untrained=True,
        )
        assert E.get_leaf_value_weights() is None

        # Multi-worker (workers=2) sequential isolation check
        rep_w2_leaf = ab_cal.run_calibration(
            [ab_cal.CalibrationArm("leaf_arm", leaf_value_blend=0.5, leaf_truncate_turns=2)],
            [11, 22],
            mcts_sims=4,
            workers=2,
            playout_path=str(with_leaf),
            untrained=True,
        )
        assert rep_w2_leaf["arms"]["leaf_arm"]["stats"]["n"] == 2
        rep_w2_noleaf = ab_cal.run_calibration(
            [ab_cal.CalibrationArm("noleaf_arm", leaf_value_blend=0.5, leaf_truncate_turns=2)],
            [11, 22],
            mcts_sims=4,
            workers=2,
            playout_path=None,
            untrained=True,
        )
        assert rep_w2_noleaf["arms"]["noleaf_arm"]["stats"]["n"] == 2
        assert E.get_leaf_value_weights() is None

        # Even if leaf weights were pre-loaded in-process, sequential run with playout_path=None sees None.
        E.set_leaf_value_weights(leaf)
        seen_leaf_inside_run2 = []
        orig_eval_task = ab_cal._eval_cal_task

        def _spy_eval_task(task):
            seen_leaf_inside_run2.append(E.get_leaf_value_weights())
            return orig_eval_task(task)

        monkeypatch.setattr(ab_cal, "_eval_cal_task", _spy_eval_task)
        ab_cal.run_calibration(
            [ab_cal.CalibrationArm("noleaf_arm", leaf_value_blend=0.5, leaf_truncate_turns=2)],
            [11],
            mcts_sims=4,
            workers=1,
            playout_path=None,
            untrained=True,
        )
        assert seen_leaf_inside_run2 == [None]
        assert E.get_leaf_value_weights() is None

        # SWA watchdog anchor playout must not stickily inherit live leaf weights when SWA omits leaf.
        from slay_next.training.macro_ppo import resolve_watchdog_anchor_playout
        coe.set_weights(pw, bump_version=False, nnue_weights=nnue, leaf_value_weights=leaf)
        swa_anchor = resolve_watchdog_anchor_playout(
            coe,
            snap_playout=(pw, nnue, leaf),
            s2={"selected_kind": "swa", "playout_w": pw, "playout_nnue_w": nnue, "playout_leaf_w": None},
        )
        assert swa_anchor == (pw, nnue, None)
    finally:
        E.set_playout_nnue_weights(orig_pw, orig_nnue, orig_leaf)
        if orig_leaf is None and hasattr(E, "set_leaf_value_weights"):
            E.set_leaf_value_weights(None)


def test_wave6_followup_grpo_batch_guard_and_group_preservation(capsys):
    from types import SimpleNamespace
    from slay_next.training.config import validate_grpo_batch_config
    from slay_next.training.macro_ppo import (
        EMA,
        build_grouped_train_seeds,
        collect_grpo_batch,
        inspect_grpo_groups,
        run_macro_ppo_update,
    )

    def _cfg(**overrides):
        base = dict(batch=64, macro_seed_group_size=1, double_buffer=False, staleness=0)
        base.update(overrides)
        return SimpleNamespace(**base)

    validate_grpo_batch_config(_cfg(batch=64, macro_seed_group_size=4, double_buffer=False, staleness=0))
    validate_grpo_batch_config(_cfg(batch=64, macro_seed_group_size=4, double_buffer=True, staleness=1))
    validate_grpo_batch_config(_cfg(batch=10, macro_seed_group_size=1, double_buffer=True, staleness=2))

    with pytest.raises(ValueError, match="divisible"):
        validate_grpo_batch_config(_cfg(batch=10, macro_seed_group_size=4))
    with pytest.raises(ValueError, match="staleness >= 1"):
        validate_grpo_batch_config(_cfg(batch=64, macro_seed_group_size=4, double_buffer=True, staleness=0))
    with pytest.raises(ValueError, match="double-buffer"):
        validate_grpo_batch_config(_cfg(batch=64, macro_seed_group_size=4, double_buffer=True, staleness=2))
    with pytest.raises(ValueError, match=">= 1"):
        validate_grpo_batch_config(_cfg(batch=64, macro_seed_group_size=0))

    # Out-of-order interleaved arrival of fast/slow games across 4 seed groups (group size 2, batch 4).
    stream = iter([
        {"id": "0a", "seed_group_id": (0, 100), "macro_traj": [1]},
        {"id": "1a", "seed_group_id": (1, 101), "macro_traj": [1]},
        {"id": "2a", "seed_group_id": (2, 102), "macro_traj": [1]},
        {"id": "3a", "seed_group_id": (3, 103), "macro_traj": [1]},
        {"id": "2b", "seed_group_id": (2, 102), "macro_traj": [1]},
        {"id": "0b", "seed_group_id": (0, 100), "macro_traj": [1]},
        {"id": "3b", "seed_group_id": (3, 103), "macro_traj": [1]},
        {"id": "1b", "seed_group_id": (1, 101), "macro_traj": [1]},
    ])
    pending: list[dict] = []
    b1 = collect_grpo_batch(pending, lambda: next(stream, None), target_n=4, seed_group_size=2, total_games=8)
    assert len(b1) == 4
    assert inspect_grpo_groups(b1, 2) == {"total_groups": 2, "complete_groups": 2, "split_groups": 0, "singleton_groups": 0}
    b2 = collect_grpo_batch(pending, lambda: next(stream, None), target_n=4, seed_group_size=2, total_games=8)
    assert len(b2) == 4
    assert inspect_grpo_groups(b2, 2) == {"total_groups": 2, "complete_groups": 2, "split_groups": 0, "singleton_groups": 0}
    assert sorted(r["id"] for r in b1 + b2) == ["0a", "0b", "1a", "1b", "2a", "2b", "3a", "3b"]
    assert pending == []

    # Partial final tail group (total_games=6, group_size=4 => G0=4, G1=2).
    tail_stream = iter([
        {"id": "g1_0", "seed_group_id": (1, 20), "macro_traj": [1]},
        {"id": "g0_0", "seed_group_id": (0, 10), "macro_traj": [1]},
        {"id": "g0_1", "seed_group_id": (0, 10), "macro_traj": [1]},
        {"id": "g1_1", "seed_group_id": (1, 20), "macro_traj": [1]},
        {"id": "g0_2", "seed_group_id": (0, 10), "macro_traj": [1]},
        {"id": "g0_3", "seed_group_id": (0, 10), "macro_traj": [1]},
    ])
    pending_tail: list[dict] = []
    tb1 = collect_grpo_batch(pending_tail, lambda: next(tail_stream, None), target_n=4, seed_group_size=4, total_games=6)
    assert [r["id"] for r in tb1] == ["g0_0", "g0_1", "g0_2", "g0_3"]
    assert inspect_grpo_groups(tb1, 4)["split_groups"] == 0
    tb2 = collect_grpo_batch(pending_tail, lambda: next(tail_stream, None), target_n=2, seed_group_size=4, total_games=6)
    assert sorted(r["id"] for r in tb2) == ["g1_0", "g1_1"]
    assert pending_tail == []

    # Resumed run with start_done not divisible by seed_group_size must align remaining groups from start_done.
    start_done_r, rem_games_r, k_grp_r, batch_r = 50, 14, 4, 8
    games_r = build_grouped_train_seeds(start_done_r + rem_games_r, k_grp_r, start_done=start_done_r)
    assert len(games_r) == start_done_r + rem_games_r
    # Exactly 8 tasks in-flight for batch 1 (2 full groups of 4: indices 50..57), then 6 tasks (4 + 2).
    rem_tasks = [
        {"idx": idx, "seed_group_id": ((idx - start_done_r) // k_grp_r, games_r[idx]), "macro_traj": [1]}
        for idx in range(start_done_r, len(games_r))
    ]
    # Simulate in_flight_cap = batch_r = 8: batch 1 must succeed solely from the first 8 tasks!
    first_window = iter(rem_tasks[:batch_r][::-1])
    pending_r: list[dict] = []
    rb1 = collect_grpo_batch(pending_r, lambda: next(first_window, None), target_n=batch_r, seed_group_size=k_grp_r, total_games=rem_games_r)
    assert len(rb1) == 8
    assert inspect_grpo_groups(rb1, k_grp_r) == {"total_groups": 2, "complete_groups": 2, "split_groups": 0, "singleton_groups": 0}
    second_window = iter(rem_tasks[batch_r:][::-1])
    rb2 = collect_grpo_batch(pending_r, lambda: next(second_window, None), target_n=6, seed_group_size=k_grp_r, total_games=rem_games_r)
    assert len(rb2) == 6
    assert sorted(r["seed_group_id"][0] for r in rb2) == [2, 2, 2, 2, 3, 3]
    assert pending_r == []

    # run_macro_ppo_update must track grpo_split_groups / grpo_singleton_groups and warn on splits.
    torch.manual_seed(17)
    mnet = MacroScorer(input_dim=INPUT_DIM, aux_dim=4)
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    ema = EMA(mnet)
    opt_m = torch.optim.Adam(mnet.parameters(), lr=1e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=2e-4)
    rng = np.random.default_rng(29)

    def _mk_traj(rew_last: float):
        o0 = rng.normal(0.0, 0.2, size=(OBS_DIM,)).astype(np.float32)
        ds = [rng.normal(0.0, 0.2, size=(DESC_DIM,)).astype(np.float32) for _ in range(3)]
        return [
            (o0, ds, 0, 0.05, o0, 0.0, 1, False, -1.1),
            (o0, ds, 1, float(rew_last), o0, 1.0, 2, False, -1.1),
        ]

    args_grpo = SimpleNamespace(
        macro_replay=0,
        macro_epochs=1,
        macro_is_ratio=True,
        macro_clip_ratio=0.2,
        aux_act3_target="clear",
        macro_entropy=0.015,
        macro_target_kl=0.05,
        macro_critic_loss="hl_gauss",
        macro_campfire_gauge_coef=0.0,
        macro_card_gauge_coef=0.0,
        campfire_cf_coef=0.0,
        campfire_cf_min_adv=1e-6,
        macro_grpo_coef=0.5,
        macro_seed_group_size=2,
        macro_aux_head_coef=0.0,
    )
    split_res = [
        {"macro_traj": _mk_traj(1.5), "floor": 35, "act": 3, "is_act3_clear": False, "is_heart_win": False, "seed_group_id": (0, 100)},
        {"macro_traj": _mk_traj(-0.3), "floor": 12, "act": 1, "is_act3_clear": False, "is_heart_win": False, "seed_group_id": (0, 100)},
        {"macro_traj": _mk_traj(0.4), "floor": 19, "act": 2, "is_act3_clear": False, "is_heart_win": False, "seed_group_id": (1, 101)},
    ]
    out_split = run_macro_ppo_update(mnet, critic, ema, opt_m, opt_c, split_res, 1.0, 1.0, 1.0, args_grpo)
    assert out_split["est_diag"]["grpo_groups"] == 1
    assert out_split["est_diag"]["grpo_split_groups"] == 1
    assert out_split["est_diag"]["grpo_singleton_groups"] == 1
    assert "[GRPO][WARN]" in capsys.readouterr().out

    full_res = split_res + [
        {"macro_traj": _mk_traj(0.9), "floor": 26, "act": 2, "is_act3_clear": False, "is_heart_win": False, "seed_group_id": (1, 101)},
    ]
    out_full = run_macro_ppo_update(mnet, critic, ema, opt_m, opt_c, full_res, 1.0, 1.0, 1.0, args_grpo)
    assert out_full["est_diag"]["grpo_groups"] == 2
    assert out_full["est_diag"]["grpo_split_groups"] == 0
    assert out_full["est_diag"]["grpo_singleton_groups"] == 0


def test_wave6_followup_smith_target_parity_with_rust():
    import sts_rust_engine as E
    from slay_next.training.deck_cf_oracle import _best_smith_card_index

    env = E.RustFullRunEnv(seed=42)
    decks = [
        ["Bludgeon", "DemonForm"],                 # 8 vs 11
        ["Offering", "Corruption"],                # 8 vs 11
        ["Barricade", "DemonForm"],                # 11 vs 11 tie -> 0
        ["DarkEmbrace", "Reaper"],                 # 7 vs 8
        ["Juggernaut", "SearingBlow"],             # 7 vs 8
        ["Whirlwind", "FeelNoPain"],               # 4 vs 7
        ["Metallicize", "Evolve"],                 # 4 vs 7
        ["Brutality", "Combust"],                  # 4 vs 7
        ["DoubleTap", "Whirlwind"],                # 1 vs 4
        ["Exhume", "Shockwave"],                   # 1 vs 4
        ["Bash", "Brutality"],                     # 1 vs 4
        ["Bash", "BattleTrance"],                  # 1 vs 4
        ["Cleave", "DoubleTap"],                   # 1 vs 1 tie -> 0
        ["SearingBlow+", "Whirlwind"],             # SearingBlow+ IS repeatable (score 8 > 4)
        ["SearingBlow+1", "Strike_R"],             # SearingBlow+1 IS repeatable -> 0
        ["SearingBlow+", "AscendersBane", "Wound"],
        ["AscendersBane", "Wound", "Burn", "Strike_R", "Defend_R"],
        ["Strike_R", "Defend_R", "Bash"],          # Bash beats starters
        ["Strike_R", "Defend_R"],                  # starter fallback -> 0
        ["Strike_R+", "Defend_R+", "AscendersBane"],
    ]
    for deck in decks:
        env.set_master_deck(deck)
        rust_idx = env.get_best_smith_index()
        py_idx = _best_smith_card_index(deck)
        assert py_idx == rust_idx, f"deck={deck}: py={py_idx}, rust={rust_idx}"
        if rust_idx is not None:
            obs_camp = env.get_hypothetical_campfire_obs(1)
            obs_card = env.get_hypothetical_card_upgrade_obs(rust_idx)
            assert np.allclose(obs_camp, obs_card, atol=1e-6), f"obs mismatch on deck={deck}"

    # Display names with spaces / multi-digit Searing Blow+N upgrades (repeatable score 8 < Demon Form Power 11)
    assert _best_smith_card_index(["Searing Blow+2", "Feel No Pain", "Demon Form"]) == 2
    assert _best_smith_card_index(["Feel No Pain", "Searing Blow+2"]) == 1
    assert _best_smith_card_index(["Searing Blow", "Feel No Pain"]) == 0

    # Exhaustive parity over every CardId::from_str token in Rust card.rs
    import re as _re
    card_rs_text = (ROOT / "slay_next" / "rust_engine" / "src" / "card.rs").read_text(encoding="utf-8")
    m_from = _re.search(r"pub fn from_str\(name: &str\) -> Self \{(.*?)_ => CardId::Unknown", card_rs_text, _re.S)
    assert m_from is not None
    all_names = _re.findall(r'"([^"]+)"', m_from.group(1))
    assert len(all_names) > 400
    for cname in all_names:
        for d_case in ([cname, "Strike_R"], [cname, "Whirlwind"], [cname + "+", "Strike_R"], [cname + "+2", "FeelNoPain"]):
            env.set_master_deck(d_case)
            assert _best_smith_card_index(d_case) == env.get_best_smith_index(), f"Smith parity mismatch on {d_case}"


def test_wave6_followup_config_benchmark_comment_and_line_budget():
    from slay_next.training.config import build_parser, build_reward_opts

    tc_path = ROOT / "slay_next" / "training" / "train_coevolution.py"
    n_lines = len(tc_path.read_text(encoding="utf-8").splitlines())
    assert n_lines <= 1960 and n_lines < 2000, f"train_coevolution.py headroom shrunk: {n_lines}"

    cfg_text = (ROOT / "slay_next" / "training" / "config.py").read_text(encoding="utf-8")
    for token in ("190.8s", "145.2s", "+95.8s", "+36.2s", "8,629 g/h", "8,141 g/h", "1,950+"):
        assert token in cfg_text, f"missing reconciled benchmark figure {token!r} in config.py"

    args = build_parser().parse_args([])
    ropt = build_reward_opts(args, deck_phi_gate_on=True)
    assert ropt["deck_phi_gate_on"] is True
    assert ropt["reward_mode"] == str(args.macro_reward)
    assert "train_search_prior" in ropt


def test_cross_epoch_warmstart_resets_confirm_and_per_seed_baselines(tmp_path: Path):
    from types import SimpleNamespace
    import slay_next.training.train_coevolution as tc
    import slay_next.training.macro_ppo as mp
    from slay_next.engine_version import SIM_VERSION
    from slay_next.models.entity_transformer import EntityTransformer
    from slay_next.models.macro_scorer import MacroCritic, MacroScorer
    from slay_next.training.macro_features import BATTLE_ACTION_DIM, BATTLE_OBS_DIM, OBS_DIM

    macro_net = MacroScorer(input_dim=860, aux_dim=4, embed_dim=64, deck_queries=4)
    macro_critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    battle_net = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=64, n_heads=2, n_layers=1)
    ema_m = mp.EMA(macro_net, decay=0.99)
    ema_b = mp.EMA(battle_net, decay=0.99)
    args = SimpleNamespace(
        resume=False, reset_campfire_action_bias="", mcts_sims=50, eval_caliber_sims=0,
        caliber_seeds="checkpoint", battle_search_value="rollout", eval_search_prior="off",
        best_score=None, best_sealed_floor=0.0, eval_every=2048,
    )
    sealed_ps = {100 + i: 45 for i in range(20)}
    confirm_ps = {2000 + i: 46 for i in range(20)}
    cross_m = tmp_path / "cross_macro.pt"
    same_m = tmp_path / "same_macro.pt"
    b_p = tmp_path / "battle.pt"
    base_payload = {
        "net": macro_net.state_dict(), "critic": macro_critic.state_dict(), "ema": ema_m.shadow.state_dict(),
        "done": 2048, "best_floor": 46.7, "best_fixed": 32.1, "best_score": 46.2,
        "best_sealed_floor": 47.0, "best_sealed_win_rate": 0.04, "best_sealed_per_seed": sealed_ps,
        "best_confirm_floor": 46.7, "best_confirm_per_seed": confirm_ps,
    }
    torch.save({**base_payload, "best_sealed_epoch": "epoch6-clean-arch", "sim_version": "epoch6-clean-arch", "provenance": {"sim_version": "epoch6-clean-arch"}}, str(cross_m))
    torch.save({**base_payload, "best_sealed_epoch": SIM_VERSION, "sim_version": SIM_VERSION, "provenance": {"sim_version": SIM_VERSION}}, str(same_m))
    torch.save({"model_state_dict": battle_net.state_dict(), "ema": ema_b.shadow.state_dict()}, str(b_p))

    st_cross = tc._load_macro_and_battle_checkpoints(str(cross_m), str(b_p), macro_net, macro_critic, ema_m, battle_net, ema_b, torch.device("cpu"), tmp_path, args)
    assert st_cross["cross_epoch_reset"] is True
    assert st_cross["best_confirm_floor"] == 0.0
    assert st_cross["best_confirm_per_seed"] == {}
    assert st_cross["best_sealed_per_seed"] == {}
    assert st_cross["best_floor"] == 0.0
    assert st_cross["best_fixed"] == 0.0

    st_same = tc._load_macro_and_battle_checkpoints(str(same_m), str(b_p), macro_net, macro_critic, ema_m, battle_net, ema_b, torch.device("cpu"), tmp_path, args)
    assert st_same["cross_epoch_reset"] is False
    assert st_same["best_confirm_floor"] == pytest.approx(46.7)
    assert len(st_same["best_confirm_per_seed"]) == 20
    assert len(st_same["best_sealed_per_seed"]) == 20


