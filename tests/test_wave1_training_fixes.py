"""Regression suite for Wave 1 full-stack fixes (training signals, search prior decoupling, throughput)."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))

from models.entity_transformer import EntityTransformer  # noqa: E402
from models.macro_scorer import MacroCritic, graft_critic_state_dict  # noqa: E402
from slay_next.training.battle_ppo import (  # noqa: E402
    BattleReplayRingBuffer,
    _run_battle_track,
    compute_battle_gae,
)
from slay_next.training.macro_features import (  # noqa: E402
    BATTLE_ACTION_DIM,
    BATTLE_OBS_DIM,
    DESC_DIM,
    OBS_DIM,
)
from slay_next.training.macro_ppo import (  # noqa: E402
    DecayingCosineWarmRestartLR,
    MacroReplayBuffer,
    _compute_macro_policy_and_entropy,
    compute_gae_batch,
    prepare_macro_chunks,
)
from slay_next.training.playout_coevolve import PLAYOUT_FEAT_DIM, PlayoutCoEvolver  # noqa: E402
import slay_next.training.rollout_worker as rw  # noqa: E402
from slay_next.training.watchdog import DriftWatchdog  # noqa: E402


def _make_dummy_macro_traj(length: int = 3, final_r: float = 1.0) -> list:
    rng = np.random.default_rng(7)
    traj = []
    for i in range(length):
        obs = rng.normal(size=OBS_DIM).astype(np.float32)
        nxt = rng.normal(size=OBS_DIM).astype(np.float32)
        descs = [rng.normal(size=DESC_DIM).astype(np.float32) for _ in range(3)]
        done = 1.0 if i == length - 1 else 0.0
        r = final_r if done else 0.02
        traj.append((obs, descs, 0, r, nxt, done, "card", False, -0.7))
    return traj


def test_macro_replay_meta_preserves_boss_targets():
    buf = MacroReplayBuffer(max_steps=500, seed=42)
    t_a1 = _make_dummy_macro_traj(2, 0.1)
    t_a3 = _make_dummy_macro_traj(2, 1.0)
    t_hw = _make_dummy_macro_traj(2, 3.0)
    assert buf.add(t_a1, reached_act4=False, heart_win=False, reached_act3=False, birth_game=1, floor=12, is_act3_clear=False)
    assert buf.add(t_a3, reached_act4=True, heart_win=False, reached_act3=True, birth_game=2, floor=52, is_act3_clear=True)
    assert buf.add(t_hw, reached_act4=True, heart_win=True, reached_act3=True, birth_game=3, floor=56, is_act3_clear=True)

    plain = buf.sample(2, current_game=5, return_meta=False)
    assert all(isinstance(x, list) for x in plain)

    meta = buf.sample(3, current_game=5, return_meta=True)
    assert len(meta) == 3
    by_floor = {m["floor"]: m for m in meta}
    assert by_floor[52]["is_act3_clear"] is True and by_floor[52]["is_heart_win"] is False
    assert by_floor[56]["is_act3_clear"] is True and by_floor[56]["is_heart_win"] is True

    advs = [[0.1, 0.2] for _ in meta]
    rets = [[0.5, 1.0] for _ in meta]
    chunks, n_dec = prepare_macro_chunks(
        meta, advs, rets, adv_mean=0.0, adv_std=1.0,
        aux_act3_target="clear", use_is_ratio=True,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    assert n_dec == 6
    bt = chunks[0]["boss_targets_t"]
    assert float(bt[:, 2].sum().item()) >= 4.0
    assert float(bt[:, 3].sum().item()) >= 2.0


def test_compute_gae_batch_unshaped_returns_strips_pbrs_offset():
    critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    with torch.no_grad():
        critic.net[-1].weight.zero_()
        critic.net[-1].bias.zero_()
        critic.hl_res_scale.zero_()
        critic.boss_head[0].weight.zero_()
        critic.boss_head[0].bias.zero_()
        critic.boss_head[2].weight.zero_()
        critic.boss_head[2].bias.fill_(3.0)
        if hasattr(critic, "factor_val"):
            critic.factor_val.weight.zero_()
            critic.factor_val.bias.zero_()
            critic.factor_boss.weight.zero_()
            critic.factor_boss.bias.zero_()

    obs0 = np.zeros(OBS_DIM, dtype=np.float32)
    obs1 = np.ones(OBS_DIM, dtype=np.float32) * 0.2
    obs2 = np.ones(OBS_DIM, dtype=np.float32) * 0.4
    descs = [np.zeros(DESC_DIM, dtype=np.float32)]
    traj = [
        (obs0, descs, 0, 0.5, obs1, 0.0, "card", False, -0.5),
        (obs1, descs, 0, 1.0, obs2, 1.0, "card", False, -0.5),
    ]
    adv_c, ret_c = compute_gae_batch(critic, [traj], unshaped_returns=False)
    adv_u, ret_u = compute_gae_batch(critic, [traj], unshaped_returns=True)

    assert adv_u[0] == pytest.approx(adv_c[0], abs=1e-6)
    assert ret_u[0][1] == pytest.approx(1.0, abs=1e-5)
    assert ret_c[0][1] < ret_u[0][1] - 0.1  # coupled PBRS shifts terminal return down by -phi(obs1)


def test_macro_policy_clamping_and_dual_clip():
    scores = [torch.tensor([2.0, -5.0], dtype=torch.float32, requires_grad=True)]
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    descs = [np.zeros(DESC_DIM, dtype=np.float32)] * 2
    items = [(obs, descs, 0, 0.0, obs, 1.0, "card", False, -80.0)]
    loss = _compute_macro_policy_and_entropy(
        scores, items, [-2.0], entropy_coef=0.0, use_is_ratio=True, clip_ratio=0.2,
        diag=None, dtype=torch.float32, device=torch.device("cpu"),
        log_r_bounds=(-10.0, 4.0), dual_clip_coef=3.0,
    )
    assert torch.isfinite(loss)
    assert float(loss.item()) == pytest.approx(6.0, abs=1e-4)


def test_eval_bellman_lookahead_and_pure_mode_purity(monkeypatch):
    class _MockNet:
        def __call__(self, succ_obs):
            vals = [[float(row[0].item())] for row in succ_obs]
            return torch.zeros((len(vals), BATTLE_ACTION_DIM)), torch.tensor(vals, dtype=torch.float32)

    class _MockEnv:
        def __init__(self, previews_map):
            self._map = previews_map

        def preview_battle_actions(self, cands):
            return [self._map[int(c)] for c in cands]

    mask = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
    mask[0] = 1.0
    mask[1] = 1.0
    logits = np.full(BATTLE_ACTION_DIM, -10.0, dtype=np.float32)
    logits[0] = 1.0
    logits[1] = 0.8

    # Lethal win (prev_r=30.0) beats non-terminal V(s') = +28.0
    obs_win = np.zeros(BATTLE_OBS_DIM, dtype=np.float32)
    obs_non = np.zeros(BATTLE_OBS_DIM, dtype=np.float32)
    obs_non[0] = 28.0
    picked = rw._eval_bellman_lookahead(
        _MockEnv({0: (obs_non, 0.0, False, False), 1: (obs_win, 30.0, True, True)}),
        _MockNet(), mask, logits, top1=0, b_dev=torch.device("cpu"),
    )
    assert picked == 1

    # Suicide loss (terminal=-25.0) must be avoided when other action gives V(s') = -18.0
    obs_bad = np.zeros(BATTLE_OBS_DIM, dtype=np.float32)
    obs_ok = np.zeros(BATTLE_OBS_DIM, dtype=np.float32)
    obs_ok[0] = -18.0
    picked2 = rw._eval_bellman_lookahead(
        _MockEnv({0: (obs_bad, -25.0, True, False), 1: (obs_ok, 0.0, False, False)}),
        _MockNet(), mask, logits, top1=0, b_dev=torch.device("cpu"),
    )
    assert picked2 == 1

    # Pure mode must NOT call lookahead, whereas pure_lookahead DOES
    called = []
    monkeypatch.setattr(rw, "_eval_bellman_lookahead", lambda *a, **kw: called.append(1) or 0)
    monkeypatch.setattr(
        rw, "_masked_policy_probs",
        lambda *a, **kw: (logits, logits, np.ones(BATTLE_ACTION_DIM) / 2.0, None, 0.0, torch.device("cpu")),
    )

    class _BattleOnceEnv:
        def __init__(self):
            self._done = False
        def get_current_hp(self): return 60
        def get_current_floor(self): return 5
        def is_boss(self): return False
        def is_elite_or_boss(self): return False
        def phase_str(self): return "MAP" if self._done else "BATTLE"
        def get_battle_obs(self): return np.zeros(BATTLE_OBS_DIM, dtype=np.float32)
        def valid_actions(self): return [0, 1]
        def step_battle(self, aid):
            self._done = True
            return (np.zeros(BATTLE_OBS_DIM, dtype=np.float32), 0.0, True, True)

    net = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=64, n_heads=2, n_layers=1)
    rw._run_battle_phase(
        _BattleOnceEnv(), net, False, "pure", 0, 0.0, 0.0, False, 1.0,
        "rollout", None, None, 0.0, 2, 12, 3, False, [], [], {}, {},
    )
    assert called == []

    rw._run_battle_phase(
        _BattleOnceEnv(), net, False, "pure_lookahead", 0, 0.0, 0.0, False, 1.0,
        "rollout", None, None, 0.0, 2, 12, 3, False, [], [], {}, {},
    )
    assert called == [1]


def test_search_prior_decoupling_and_eval_sims_cap(monkeypatch):
    seen_priors = []

    class _StubEnv:
        def get_battle_mcts(self, n_sims, prior=None):
            seen_priors.append(prior)
            return 0, np.ones(BATTLE_ACTION_DIM, dtype=np.float32) / BATTLE_ACTION_DIM

    prior = np.ones(BATTLE_ACTION_DIM, dtype=np.float32)
    monkeypatch.setenv("STSAI_SEARCH_PRIOR", "0")
    rw.battle_search_decision(_StubEnv(), None, 40, prior, use_prior=True)
    assert seen_priors[-1] is not None

    monkeypatch.setenv("STSAI_SEARCH_PRIOR", "1")
    rw.battle_search_decision(_StubEnv(), None, 40, prior, use_prior=False)
    assert seen_priors[-1] is None

    obs = np.zeros(BATTLE_OBS_DIM, dtype=np.float32)
    capped = rw._compute_eval_battle_sims(obs, [0, 1, 2], floor=50, is_boss=True, is_elite=False, search_scale=1.0, eval_sims_cap=60)
    uncapped = rw._compute_eval_battle_sims(obs, [0, 1, 2], floor=50, is_boss=True, is_elite=False, search_scale=1.0, eval_sims_cap=0)
    assert capped == 60
    assert uncapped == 200


def test_battle_ppo_kl_mse_scale_per_is_and_dagger_gae():
    torch.manual_seed(0)
    bnet = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=64, n_heads=2, n_layers=1)
    bnet.eval()
    opt = torch.optim.Adam(bnet.parameters(), lr=1e-4)

    n = 16
    obs = torch.randn(n, BATTLE_OBS_DIM)
    mask = torch.zeros(n, BATTLE_ACTION_DIM)
    mask[:, :4] = 1.0
    with torch.no_grad():
        logits, _ = bnet(obs)
        masked = torch.where(mask > 0.5, logits, torch.full_like(logits, -1e4))
        lp = torch.log_softmax(masked, dim=-1)
    act = np.zeros(n, dtype=np.int64)
    olp = lp[:, 0].numpy().astype(np.float32)
    beh = (olp + 1.2).astype(np.float32)
    tpi = np.full((n, BATTLE_ACTION_DIM), 0.25, dtype=np.float32)
    tval = np.linspace(-25.0, 35.0, n, dtype=np.float32)
    adv = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    twin = (tval > 0).astype(np.float32)
    thpd = np.zeros(n, dtype=np.float32)
    tdmg = np.zeros(n, dtype=np.float32)

    diag: dict = {}
    acc_loss, steps, _ = _run_battle_track(
        bnet, opt, torch.device("cpu"), torch.float32, False, 32,
        obs.numpy(), mask.numpy(), act, olp, tpi, tval, adv, twin, thpd, tdmg,
        mode="ppo", n_epochs=1, target_kl=0.01, diag_out=diag,
        value_loss_mode="hl_gauss", t_beh=beh,
    )
    assert steps == 1
    assert diag["ppo_kl"] == pytest.approx(0.0, abs=1e-6)
    assert acc_loss < 10.0

    rb = BattleReplayRingBuffer(capacity=100, obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, seed=1)
    o1 = np.zeros((1, BATTLE_OBS_DIM), dtype=np.float32)
    m1 = np.ones((1, BATTLE_ACTION_DIM), dtype=np.float32)
    a1 = np.zeros(1, dtype=np.int64)
    z1 = np.zeros(1, dtype=np.float32)
    p1 = np.full((1, BATTLE_ACTION_DIM), 1.0 / BATTLE_ACTION_DIM, dtype=np.float32)
    for _ in range(10):
        rb.append_batch(o1, m1, a1, z1, p1, z1, np.ones(1, dtype=np.float32), z1, z1, np.array([1.0], dtype=np.float32))
    rb.append_batch(o1, m1, a1, z1, p1, z1, np.zeros(1, dtype=np.float32), z1, z1, np.array([25.0], dtype=np.float32))
    sb = rb.sample_batch(32)
    assert sb is not None and "is_weight" in sb
    assert float(sb["is_weight"].min()) > 0.0
    assert float(sb["is_weight"].max()) == pytest.approx(1.0, abs=1e-6)
    hi_w = sb["is_weight"][sb["target_win"] < 0.5]
    lo_w = sb["is_weight"][sb["target_win"] > 0.5]
    if len(hi_w) > 0 and len(lo_w) > 0:
        assert float(hi_w.mean()) < float(lo_w.mean())

    seq = [
        {"is_teacher": False, "step_reward": 1.0, "pred_val": 10.0},
        {"is_teacher": True, "is_dagger": True, "step_reward": 50.0, "pred_val": 20.0},
        {"is_teacher": False, "step_reward": 100.0, "pred_val": 25.0},
    ]
    compute_battle_gae(seq, gamma=0.99, lam=0.95)
    assert seq[0]["gae_adv"] == pytest.approx(1.0 + 0.99 * 20.0 - 10.0, abs=1e-5)


def test_hl_gauss_non_negative_gate_and_macro_vmax6():
    bnet = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=64, n_heads=2, n_layers=1)
    crit = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    assert float(crit.hl_head.v_max) == pytest.approx(6.0)

    b_obs = torch.randn(2, BATTLE_OBS_DIM)
    c_obs = torch.randn(2, OBS_DIM)
    with torch.no_grad():
        bnet.value_hl_scale.fill_(-2.0)
        crit.hl_res_scale.fill_(-2.0)
        _, v_neg = bnet(b_obs)
        bnet.value_hl_scale.zero_()
        _, v_zero = bnet(b_obs)
        assert torch.allclose(v_neg, v_zero, atol=1e-6)

        vc_neg = crit(c_obs)
        crit.hl_res_scale.zero_()
        vc_zero = crit(c_obs)
        assert torch.allclose(vc_neg, vc_zero, atol=1e-6)

    crit.zero_grad()
    with torch.no_grad():
        crit.hl_res_scale.zero_()
        crit.hl_head.proj[2].bias.fill_(5.0)
        crit.hl_head.proj[2].bias[-1] = 20.0
    v_pred, _ = crit(c_obs, return_dist=True)
    loss = -v_pred.mean()
    loss.backward()
    assert crit.hl_res_scale.grad is not None
    assert abs(float(crit.hl_res_scale.grad.item())) > 1e-4

    crit_old = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    old_sd = crit_old.state_dict()
    old_edges = torch.linspace(-0.5, 4.5, 52)
    old_sd["hl_head.bin_edges"] = old_edges
    old_sd["hl_head.bin_centers"] = 0.5 * (old_edges[:-1] + old_edges[1:])
    old_sd["hl_res_scale"] = torch.tensor(0.75)

    crit_new = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    crit_new.load_state_dict(old_sd)
    assert float(crit_new.hl_res_scale.item()) == pytest.approx(0.0)
    assert float(crit_new.hl_head.bin_centers[-1].item()) > 5.0

    grafted = graft_critic_state_dict(old_sd, target_obs_dim=OBS_DIM, target_aux_dim=4)
    assert float(grafted["hl_res_scale"].item()) == pytest.approx(0.0)
    assert float(grafted["hl_head.bin_centers"][-1].item()) > 5.0


def test_playout_coevolver_seed_split_best_epoch_and_boss_quota(monkeypatch):
    po = PlayoutCoEvolver(max_samples=500, min_samples=16, update_every=10, nnue_enabled=False, seed=0)
    for gs in range(1, 41):
        feats = np.ones((2, PLAYOUT_FEAT_DIM), dtype=np.float32) * float(gs)
        po.add_game_samples([
            {"feats": feats, "target_probs": [0.7, 0.3], "act": 2, "is_late": True, "game_seed": gs},
            {"feats": feats, "target_probs": [0.6, 0.4], "act": 2, "is_late": True, "game_seed": gs},
        ])
    train_markers = {int(r[0][0, 0]) for r in (list(po.train_late) + list(po.train_early))}
    val_markers = {int(r[0][0, 0]) for r in (list(po.val_set) + list(po.val_boss))}
    assert train_markers and val_markers
    assert train_markers.isdisjoint(val_markers)

    seq = iter([(0.80, 0.60), (0.70, 0.65), (0.30, 0.75), (0.95, 0.50)])
    monkeypatch.setattr("slay_next.training.playout_coevolve._eval_playout_metrics", lambda *a, **kw: next(seq))
    rep = po.maybe_refresh(done_games=20, epochs=3, batch_size=16, force=True)
    assert rep is not None
    assert rep["accepted"] is True
    assert rep["val_ce_after"] == pytest.approx(0.30, abs=1e-5)

    po_list = [{"act": 1, "is_boss": False} for _ in range(50)]

    class _Act3BossEnv:
        def __init__(self): self._done = False
        def get_current_hp(self): return 60
        def get_current_floor(self): return 50
        def is_boss(self): return True
        def is_elite_or_boss(self): return True
        def phase_str(self): return "MAP" if self._done else "BATTLE"
        def get_battle_obs(self): return np.zeros(BATTLE_OBS_DIM, dtype=np.float32)
        def valid_actions(self): return [0, 1]
        def get_battle_playout_candidates_ex(self):
            return ([0, 1], [0.0] * (2 * PLAYOUT_FEAT_DIM), [1, 2], 7, 0)
        def get_act_boss_name(self): return "TimeEater"
        def step_battle(self, aid):
            self._done = True
            return (np.zeros(BATTLE_OBS_DIM, dtype=np.float32), 0.0, True, True)

    bnet = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=64, n_heads=2, n_layers=1)
    monkeypatch.setattr(rw, "battle_search_decision", lambda *a, **kw: (0, np.ones(BATTLE_ACTION_DIM, dtype=np.float32)))
    monkeypatch.setattr(
        rw, "_masked_policy_probs",
        lambda *a, **kw: (np.zeros(BATTLE_ACTION_DIM), np.zeros(BATTLE_ACTION_DIM), np.ones(BATTLE_ACTION_DIM) / 2.0, np.ones(BATTLE_ACTION_DIM) / 2.0, 0.0, torch.device("cpu")),
    )
    rw._run_battle_phase(
        _Act3BossEnv(), bnet, True, "pure", 50, 1.0, 1.0, False, 1.0,
        "rollout", None, None, 0.0, 2, 12, 3, False, [], [], {}, {},
        collect_playout=True, playout_samples_out=po_list, seed=98765,
    )
    assert len(po_list) == 51
    assert po_list[-1]["act"] == 3 and po_list[-1]["is_boss"] is True
    assert po_list[-1]["game_seed"] == 98765


def test_lr_soft_restart_watchdog_nnue_and_line_budget():
    param = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.SGD([param], lr=1e-3)
    sched = DecayingCosineWarmRestartLR(opt, T_cycle=2048, warmup_steps=250, eta_min_ratio=0.1)
    for _ in range(1000):
        sched.step()
    sched.soft_restart(0.65)
    for _ in range(8):
        sched.step()
    assert opt.param_groups[0]["lr"] >= 0.60 * 1e-3

    wd = DriftWatchdog(enabled=True, rollback_enabled=True, rollback_margin=2.0, min_games_before_rollback=0)
    sd = {"w": torch.tensor([1.0])}
    wd.set_anchor(100, 40.0, sd, sd, sd, [0.1, 0.2], playout_nnue_weights=[0.5, -0.5])
    ev1 = wd.observe_eval(200, 35.0, sd, sd, sd, [9.0, 9.0], playout_nnue_weights=[9.0, 9.0])
    assert ev1["action"] == "warn_drop"
    ev2 = wd.observe_eval(300, 34.0, sd, sd, sd, [9.0, 9.0], playout_nnue_weights=[9.0, 9.0])
    assert ev2["action"] == "rollback"
    assert ev2["playout_nnue"] == [0.5, -0.5]

    tc_lines = len((ROOT / "slay_next" / "training" / "train_coevolution.py").read_text(encoding="utf-8").splitlines())
    assert tc_lines < 2000

    java_src = (ROOT / "mod" / "src" / "main" / "java" / "com" / "stsai" / "CombatAgentDriver.java").read_text(encoding="utf-8")
    assert "STRICT_PURE" in java_src
    assert "Math.max(25.0f, prev.reward)" in java_src
