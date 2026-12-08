"""Unit tests for Epoch 8 Unified PPO (`decode_wire_batch`, Dual-Chain GAE, Reservoir, Muon+bf16 update)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sts_rust_engine as sts  # noqa: E402
from slay_next.models.unified_net import UnifiedConfig, UnifiedNet
from slay_next.training.muon import HybridMuonAdam
from slay_next.training.unified_ppo import (
    UNIFIED_WIRE_BYTES,
    CombatPracticeReservoir,
    FightEndCenter,
    compute_dual_chain_gae,
    compute_fight_spans,
    decode_wire_batch,
    update_unified_ppo,
)


def test_decode_wire_batch_matches_pydict() -> None:
    env = sts.RustFullRunEnv(seed=77, shaping_coef=0.0)
    # Step into first combat so both macro & battle wire shapes are exercised
    while env.phase_str() != "BATTLE":
        _, _, m_map, _ = env.get_unified_wire(1)
        env.step_macro(m_map[0])

    d = env.get_unified_obs(1)
    wire, priv, m_map, dec = env.get_unified_wire(1)
    assert len(wire) == UNIFIED_WIRE_BYTES
    assert m_map == []
    assert dec == 0

    arr = decode_wire_batch([wire], privs=[priv])
    assert arr["tok_ints"].shape == (1, 36, 4)
    assert np.array_equal(arr["tok_ints"][0], np.asarray(d["tok_ints"], dtype=np.int64))
    assert np.allclose(arr["tok_feats"][0], np.asarray(d["tok_feats"], dtype=np.float32), atol=1e-6)
    assert np.array_equal(arr["pool_ids"][0], np.asarray(d["pool_ids"], dtype=np.int64))
    assert np.allclose(arr["pool_feats"][0], np.asarray(d["pool_feats"], dtype=np.float32), atol=1e-6)
    assert np.allclose(arr["cand_feats"][0], np.asarray(d["cand_feats"], dtype=np.float32), atol=1e-6)
    assert np.array_equal(arr["cand_mask"][0], np.asarray(d["cand_mask"], dtype=np.float32))
    assert int(arr["mode"][0]) == 1
    assert int(arr["decision_type"][0]) == 0


def test_dual_chain_smdp_gae_and_fight_center() -> None:
    env = sts.RustFullRunEnv(seed=13, shaping_coef=0.0)
    wires: list[bytes] = []
    privs: list[list[float]] = []

    # Collect: macro map step -> 2 combat steps -> synthetic macro step
    w0, p0, _, d0 = env.get_unified_wire(1)
    assert d0 == 1
    wires.append(w0)
    privs.append(p0)

    while env.phase_str() != "BATTLE":
        _, _, m_map, _ = env.get_unified_wire(1)
        env.step_macro(m_map[0])
    for _ in range(2):
        w, p, _, dc = env.get_unified_wire(1)
        assert dc == 0
        wires.append(w)
        privs.append(p)
        va = env.valid_actions()
        env.step_battle_sparse(va[0])

    # Add final macro step wire (map/event template)
    wires.append(w0)
    privs.append(p0)

    assert compute_fight_spans(np.array([1, 0, 0, 1])) == [(1, 3)]
    fc = FightEndCenter(decay=0.9)
    fc.update(1, 0.4)

    ep = {
        "wires": wires,
        "privs": privs,
        "actions": [0, 0, 0, 0],
        "log_probs": [-0.5, -0.5, -0.5, -0.5],
        "values": [0.2, 0.1, 0.15, 0.7],
        "rewards": [0.005, 0.0, 0.01, 0.25],
        "acts": [1, 1, 1, 2],
        "hps": [70.0, 70.0, 68.0, 68.0],
        "max_hps": [80.0, 80.0, 80.0, 80.0],
        "mode": 1,
        "is_win": False,
        "last_battle_won": True,
        "final_hp": 68.0,
        "final_max_hp": 80.0,
        "final_floor": 2.0,
    }
    batch = compute_dual_chain_gae([ep], fight_center=fc)
    assert batch["returns"].shape == (4,)
    assert np.all(np.isfinite(batch["returns"]))
    assert np.all(np.isfinite(batch["advantages"]))
    # Centered combat return: at step 2 (end of fight), next_v = (0.7 + 0.01) - 0.4 = 0.31
    assert abs(float(batch["returns"][2]) - 0.31) < 1e-4
    # Macro SMDP folded fight reward 0.01 into step 0: GAE checks out finite
    assert batch["aux_targets"].shape == (4, 2)
    assert batch["fh_targets"].shape == (4, 4)


def test_combat_practice_reservoir_and_ppo_step() -> None:
    env = sts.RustFullRunEnv(seed=5, shaping_coef=0.0)
    while env.phase_str() != "BATTLE":
        _, _, m_map, _ = env.get_unified_wire(1)
        env.step_macro(m_map[0])
    snap = env.capture_combat_snapshot()
    assert snap is not None

    res = CombatPracticeReservoir(cap_per_cat=16)
    res.add(snap)
    rng = np.random.default_rng(1)
    cat, idx, got = res.sample(rng)
    assert cat == snap.category and idx == 0
    res.record_outcome(cat, idx, True)

    penv = sts.RustCombatPracticeEnv(got, 999)
    wires, privs, acts, lps, vals, rews, hps, mhps = [], [], [], [], [], [], [], []
    for _ in range(16):
        w, p, _ = penv.get_unified_wire()
        wires.append(w)
        privs.append(p)
        va = penv.valid_actions()
        acts.append(int(va[0]))
        lps.append(-1.0)
        vals.append(0.3)
        hp, mhp = penv.get_player_hp()
        hps.append(float(hp))
        mhps.append(float(mhp))
        over, won, hp_a, mhp_a = penv.step(int(va[0]))
        rews.append(1.0 if (over and won) else 0.0)
        if over:
            break
    if len(wires) < 4:
        while len(wires) < 4:
            wires.append(wires[-1])
            privs.append(privs[-1])
            acts.append(acts[-1])
            lps.append(-1.0)
            vals.append(0.3)
            rews.append(0.0)
            hps.append(hps[-1])
            mhps.append(mhps[-1])

    ep = {
        "wires": wires,
        "privs": privs,
        "actions": acts,
        "log_probs": lps,
        "values": vals,
        "rewards": rews,
        "acts": [1] * len(wires),
        "hps": hps,
        "max_hps": mhps,
        "mode": 0,
        "is_win": True,
        "final_hp": hps[-1],
        "final_max_hp": mhps[-1],
        "final_floor": 1.0,
    }
    train_batch = compute_dual_chain_gae([ep])
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128)
    net = UnifiedNet(cfg)
    opt = HybridMuonAdam(net, adam_lr=1e-4, muon_lr=5e-4, device="cpu")
    stats = update_unified_ppo(
        net,
        opt,
        train_batch,
        device=torch.device("cpu"),
        minibatch=2,
        grad_accum=2,
        epochs=1,
        use_bf16=False,
    )
    assert stats["skip_nf"] == 0.0
    assert stats["steps"] >= 1.0
