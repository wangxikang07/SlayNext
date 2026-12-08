"""Unit tests for contiguous BattleReplayRingBuffer (PER, age decay, wraparound, persistence)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))

from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.battle_ppo import BattleReplayRingBuffer, run_battle_ppo_distill_update
from slay_next.training.macro_ppo import EMA


def test_ring_buffer_wraparound_and_state_roundtrip():
    buf = BattleReplayRingBuffer(capacity=5, obs_dim=8, action_dim=4, seed=1)
    obs = np.arange(7 * 8, dtype=np.float32).reshape(7, 8)
    mask = np.ones((7, 4), dtype=np.float32)
    act = np.arange(7, dtype=np.int64) % 4
    olp = np.zeros(7, dtype=np.float32)
    tpi = np.full((7, 4), 0.25, dtype=np.float32)
    tval = np.linspace(-1.0, 1.0, 7, dtype=np.float32)
    twin = np.ones(7, dtype=np.float32)
    thpd = np.zeros(7, dtype=np.float32)
    tdmg = np.zeros(7, dtype=np.float32)
    pri = np.full(7, 2.0, dtype=np.float32)

    buf.append_batch(obs[:3], mask[:3], act[:3], olp[:3], tpi[:3], tval[:3], twin[:3], thpd[:3], tdmg[:3], pri[:3], birth_game=10)
    assert len(buf) == 3
    buf.append_batch(obs[3:7], mask[3:7], act[3:7], olp[3:7], tpi[3:7], tval[3:7], twin[3:7], thpd[3:7], tdmg[3:7], pri[3:7], birth_game=20)
    assert len(buf) == 5

    sd = buf.state_dict()
    assert sd["_ring_v1"] is True
    buf2 = BattleReplayRingBuffer(capacity=5, obs_dim=8, action_dim=4, seed=2)
    assert buf2.load_state_dict(sd) == 5
    assert np.allclose(buf2.obs[:5], buf.obs[:5])
    assert np.array_equal(buf2.birth_game[:5], buf.birth_game[:5])


def test_ring_buffer_age_halflife_downweights_stale_entries():
    buf = BattleReplayRingBuffer(capacity=100, obs_dim=4, action_dim=2, seed=99)
    n_half = 20
    stale_obs = np.zeros((n_half, 4), dtype=np.float32)
    fresh_obs = np.ones((n_half, 4), dtype=np.float32)
    mask = np.ones((n_half, 2), dtype=np.float32)
    act = np.zeros(n_half, dtype=np.int64)
    z = np.zeros(n_half, dtype=np.float32)
    tpi = np.full((n_half, 2), 0.5, dtype=np.float32)
    pri = np.full(n_half, 2.0, dtype=np.float32)

    # Stale entries created at game 0, fresh entries created at game 12000.
    buf.append_batch(stale_obs, mask, act, z, tpi, z, np.ones(n_half, dtype=np.float32), z, z, pri, birth_game=0, is_cf=True)
    buf.append_batch(fresh_obs, mask, act, z, tpi, z, np.ones(n_half, dtype=np.float32), z, z, pri, birth_game=12000, is_cf=False)

    sampled = buf.sample_batch(400, current_game=12000, age_halflife=3000.0)
    fresh_frac = float(np.mean(sampled["obs"][:, 0] > 0.5))
    assert fresh_frac > 0.78


def test_ring_buffer_loads_legacy_dict_list_with_dim_padding():
    legacy = [{
        "obs": np.full(460, 0.25, dtype=np.float32),
        "mask": np.ones(76, dtype=np.float32),
        "action": 3,
        "old_log_prob": -0.5,
        "target_pi": np.full(76, 1.0 / 76.0, dtype=np.float32),
        "target_val": 0.5,
        "target_win": 1.0,
        "target_hp_delta": 0.0,
        "target_dmg": 0.1,
        "priority": 3.0,
    }]
    buf = BattleReplayRingBuffer(capacity=16, obs_dim=492, action_dim=76, seed=3)
    assert buf.load_state_dict(legacy) == 1
    assert buf.obs[0, :460].min() == 0.25
    assert buf.obs[0, 460:].max() == 0.0


def test_run_battle_ppo_distill_update_with_ring_buffer():
    torch.manual_seed(0)
    net = EntityTransformer(obs_dim=492, action_dim=76, d_model=64, n_heads=2, n_layers=1)
    ema = EMA(net, decay=0.99)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    buf = BattleReplayRingBuffer(capacity=64, obs_dim=492, action_dim=76, seed=7)

    n = 12
    mask = np.zeros((n, 76), dtype=np.float32)
    mask[:, :4] = 1.0
    tpi = np.zeros((n, 76), dtype=np.float32)
    tpi[:, :4] = 0.25
    cur_batch = {
        "obs": np.random.randn(n, 492).astype(np.float32),
        "mask": mask,
        "action": np.zeros(n, dtype=np.int64),
        "old_log_prob": np.full(n, -1.38, dtype=np.float32),
        "target_pi": tpi,
        "target_val": np.zeros(n, dtype=np.float32),
        "target_win": np.full(n, 0.5, dtype=np.float32),
        "target_hp_delta": np.zeros(n, dtype=np.float32),
        "target_dmg": np.ones(n, dtype=np.float32),
        "is_teacher": np.array([1.0] * 6 + [0.0] * 6, dtype=np.float32),
        "is_hard": np.ones(n, dtype=np.float32),
        "gae_adv": np.ones(n, dtype=np.float32),
    }
    res = run_battle_ppo_distill_update(
        net, ema, opt, cur_batch, buf,
        torch.device("cpu"), torch.float32, False, 1, 8,
        current_game=100, per_age_halflife=3000.0,
    )
    assert res["total_steps"] >= 2
    assert len(buf) == 6
