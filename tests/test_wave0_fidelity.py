"""Pure-Python unit tests for Wave 0 fidelity, Reanalyze isolation, optimizer WD, and parity fixes."""
from __future__ import annotations

import os
from pathlib import Path
import re
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import (  # noqa: E402
    DLL_COPIES,
    PYD_COPIES,
    SIM_VERSION,
    SUPERSEDED_EPOCHS,
    assert_engine_hashes_synced,
    check_dll_copies,
    compute_rust_source_hash,
    is_superseded,
)
from slay_next.models.unified_net import UnifiedConfig, UnifiedNet  # noqa: E402
from slay_next.training.muon import HybridMuonAdam, Muon  # noqa: E402
import slay_next.training.reanalyze_worker as reanalyze_worker  # noqa: E402
from slay_next.training.train_unified import build_arg_parser, validate_train_args  # noqa: E402
from slay_next.training.unified_ppo import (  # noqa: E402
    N_CANDS,
    PRIV_DIM,
    UNIFIED_WIRE_BYTES,
    _POTION_STRATEGIC_WEIGHTS,
    _WIRE_DTYPE,
    _ppo_loss_core,
    _wire_potion_buckets,
    compute_dual_chain_gae,
    update_unified_ppo,
)
from tools.real_to_sim_transition_audit import (  # noqa: E402
    _compare_transition,
    _describe_action,
    audit_records,
)
from tools.sync_parity_real import (  # noqa: E402
    supports_ascension_kwarg,
    sync_args,
    sync_ascension_level,
    sync_kwargs,
)


def _make_wire_bytes(
    n: int,
    *,
    mode: int = 0,
    dec: int = 0,
    asc: int = 5,
    n_cands: int = 3,
    potion_indices: tuple[int, ...] = (),
) -> np.ndarray:
    w = np.zeros((n,), dtype=_WIRE_DTYPE)
    for i in range(n):
        w[i]["mode_decision"] = [mode, dec]
        w[i]["tok_ints"][0] = [1, 744, 0, 0]
        w[i]["tok_ints"][1] = [2, 0, 0, 0]
        w[i]["tok_feats"][0, 2] = 80.0 / 120.0
        w[i]["tok_feats"][1, 16] = float(asc) / 20.0
        w[i]["tok_ints"][12] = [4, 370, 0, 0]
        w[i]["tok_feats"][12, 1] = float(np.log1p(30.0) / 7.0)
        for pslot, pidx in enumerate(potion_indices[:5]):
            w[i]["tok_ints"][17 + pslot] = [5, 440 + int(pidx), pslot, 0]
        for c in range(n_cands):
            w[i]["cand_mask"][c] = 1.0
    return np.frombuffer(w.tobytes(), dtype=np.uint8).reshape(n, UNIFIED_WIRE_BYTES).copy()


def _make_batch_from_wires(
    wires_u8: np.ndarray,
    *,
    actions: np.ndarray,
    returns: np.ndarray,
    pub_returns: np.ndarray,
    tree_pis: np.ndarray | None = None,
    has_tree_pi: np.ndarray | None = None,
    is_reanalyze: np.ndarray | None = None,
    fh_dims: int = 4,
) -> dict[str, np.ndarray]:
    n = int(wires_u8.shape[0])
    from slay_next.training.unified_ppo import decode_wire_contiguous

    b = decode_wire_contiguous(wires_u8, n, privs=np.zeros((n, PRIV_DIM), dtype=np.float32), copy=True)
    b["actions"] = actions.astype(np.int64)
    b["acts"] = np.ones((n,), dtype=np.int32)
    b["old_log_probs"] = np.full((n,), -1.0, dtype=np.float32)
    b["advantages"] = np.linspace(-0.5, 0.5, n, dtype=np.float32)
    b["returns"] = returns.astype(np.float32)
    b["pub_returns"] = pub_returns.astype(np.float32)
    b["aux_targets"] = np.zeros((n, 2), dtype=np.float32)
    b["fh_targets"] = np.zeros((n, fh_dims), dtype=np.float32)
    if tree_pis is not None:
        b["tree_pis"] = tree_pis.astype(np.float32)
    else:
        b["tree_pis"] = np.zeros((n, N_CANDS), dtype=np.float32)
    if has_tree_pi is not None:
        b["has_tree_pi"] = has_tree_pi.astype(np.float32)
    else:
        b["has_tree_pi"] = np.zeros((n,), dtype=np.float32)
    if is_reanalyze is not None:
        b["is_reanalyze"] = is_reanalyze.astype(np.float32)
    return b


def test_engine_version_epoch16_and_dll_copies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert SIM_VERSION == "epoch16-fidelity-flywheel"
    assert "epoch15-shop-purge-parity" in SUPERSEDED_EPOCHS
    assert is_superseded("epoch15-shop-purge-parity") is True
    assert is_superseded(SIM_VERSION) is False
    assert len(DLL_COPIES) == 2

    payload = b"dummy-rust-cdylib"
    for rel in list(PYD_COPIES) + list(DLL_COPIES):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(payload)

    dll_info = check_dll_copies(tmp_path)
    assert len(dll_info) == 2 and all(c["status"] == "OK" for c in dll_info)

    monkeypatch.setattr("slay_next.engine_version._is_windows", lambda: True)
    digest = assert_engine_hashes_synced(tmp_path)
    assert len(digest) == 32

    # Corrupting one DLL copy must hard-fail assert_engine_hashes_synced on Windows
    (tmp_path / DLL_COPIES[1]).write_bytes(b"stale-dll")
    with pytest.raises(SystemExit):
        assert_engine_hashes_synced(tmp_path)
    monkeypatch.undo()

    # compute_rust_source_hash normalizes CRLF -> LF identically across Windows & Linux
    rs_a = tmp_path / "slay_next" / "rust_engine" / "src"
    rs_a.mkdir(parents=True, exist_ok=True)
    (rs_a / "lib.rs").write_bytes(b"pub const X: i32 = 1;\r\n")
    h_crlf = compute_rust_source_hash(tmp_path)
    (rs_a / "lib.rs").write_bytes(b"pub const X: i32 = 1;\n")
    h_lf = compute_rust_source_hash(tmp_path)
    assert len(h_crlf) == 32 and h_crlf == h_lf
    (rs_a / "lib.rs").write_bytes(b"pub const X: i32 = 2;\n")
    assert compute_rust_source_hash(tmp_path) != h_lf


def test_reanalyze_kl_nonzero_and_is_reanalyze_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(7)
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")
    teacher = UnifiedNet(cfg).eval()
    m = 4
    wires_u8 = _make_wire_bytes(m, mode=1, dec=0, asc=5, n_cands=3)

    class _FakeVec:
        def __init__(self, k_envs: int, **_kw) -> None:
            self.k = k_envs

        def set_auto_end_turn(self, _v: bool) -> None:
            pass

        def reset_slot_fork(self, _i: int, _snap, _seed: int) -> None:
            pass

        def encode_active_batch(self, slots, _mode: int):
            k = len(slots)
            return (
                wires_u8[:k].tobytes(),
                np.zeros((k, PRIV_DIM), dtype=np.float32),
                np.zeros((k,), dtype=np.int32),
                np.ones((k,), dtype=np.int32),
                np.ones((k,), dtype=np.int32),
                np.full((k,), 3.0, dtype=np.float32),
                np.full((k,), 60.0, dtype=np.float32),
                np.full((k,), 80.0, dtype=np.float32),
            )

    class _FakeTreeBatch:
        def spawn_from_vec(self, *_a, **_kw) -> None:
            pass

    fake_sts = types.SimpleNamespace(RustVecUnifiedEnv=_FakeVec, RustIsTreeBatch=_FakeTreeBatch)

    sharp_pi = np.zeros((m, N_CANDS), dtype=np.float32)
    sharp_pi[:, 1] = 0.90
    sharp_pi[:, 0] = 0.05
    sharp_pi[:, 2] = 0.05

    def _fake_search(_tb, _net, _dev, max_batch: int = 64):
        return (
            sharp_pi.copy(),
            np.zeros((m,), dtype=np.float32),
            np.full((m,), 0.85, dtype=np.float32),
            np.full((m,), 64, dtype=np.int32),
            np.zeros((m,), dtype=bool),
        )

    monkeypatch.setattr(reanalyze_worker, "run_is_tree_batch_rust_stats", _fake_search)

    ep, stats = reanalyze_worker.collect_frontier_reanalyze_episode(
        fake_sts,
        teacher,
        [(object(), 4) for _ in range(4)],
        None,
        "cpu",
        n_samples=m,
        sims=16,
        use_bf16=False,
        seed=11,
    )
    assert ep is not None
    assert ep["distill_only"] is True
    assert ep["is_reanalyze"] is True
    assert stats["reanalyze_n"] == float(m)
    assert stats["reanalyze_kl"] > 0.05

    normal_wires = _make_wire_bytes(2, mode=1, dec=0, asc=5, n_cands=3)
    normal_ep = {
        "mode": 0,
        "is_win": True,
        "final_hp": 70.0,
        "final_max_hp": 80.0,
        "final_floor": 3.0,
        "wires": normal_wires,
        "privs": np.zeros((2, PRIV_DIM), dtype=np.float32),
        "actions": np.array([0, 1], dtype=np.int64),
        "log_probs": np.array([-0.6, -0.6], dtype=np.float32),
        "values": np.array([0.4, 0.7], dtype=np.float32),
        "rewards": np.array([0.0, 1.0], dtype=np.float32),
        "acts": np.array([1, 1], dtype=np.int32),
        "floors": np.array([3.0, 3.0], dtype=np.float32),
        "hps": np.array([75.0, 72.0], dtype=np.float32),
        "max_hps": np.array([80.0, 80.0], dtype=np.float32),
    }
    b_norm_only = compute_dual_chain_gae([normal_ep])
    b_merged = compute_dual_chain_gae([normal_ep, ep])
    assert np.allclose(b_norm_only["is_reanalyze"], 0.0)
    assert np.allclose(b_merged["is_reanalyze"][:2], 0.0)
    assert np.allclose(b_merged["is_reanalyze"][2:], 1.0)
    assert np.allclose(b_merged["advantages"][:2], b_norm_only["advantages"], atol=1e-6)
    assert np.allclose(b_merged["advantages"][2:], 0.0)


def test_ppo_loss_core_reanalyze_isolation_and_coef_scaling() -> None:
    torch.manual_seed(17)
    b_sz = 12
    logits = torch.full((b_sz, N_CANDS), -1e9, dtype=torch.float32)
    cand_mask = torch.zeros((b_sz, N_CANDS), dtype=torch.float32)
    cand_mask[:, :3] = 1.0
    # Non-reanalyze rows (0..5): moderate logits
    logits[:6, :3] = torch.tensor([0.2, -0.1, 0.0])
    # Reanalyze rows (6..11): skewed sharp logits that would corrupt entropy / ema_kl / ks_kl if leaked
    logits[6:, :3] = torch.tensor([6.0, -5.0, -5.0])

    ema_p = torch.zeros((b_sz, N_CANDS), dtype=torch.float32)
    ema_p[:, :3] = 1.0 / 3.0
    ema_lp = torch.where(cand_mask >= 0.5, torch.full_like(ema_p, float(np.log(1.0 / 3.0))), torch.zeros_like(ema_p))

    tree_pi = torch.zeros((b_sz, N_CANDS), dtype=torch.float32)
    tree_pi[:, 1] = 0.8
    tree_pi[:, 0] = 0.1
    tree_pi[:, 2] = 0.1
    has_tree = torch.zeros((b_sz,), dtype=torch.float32)
    has_tree[6:] = 1.0
    is_re = torch.zeros((b_sz,), dtype=torch.float32)
    is_re[6:] = 1.0

    # Baseline with identical non-reanalyze rows and identical-to-non-reanalyze dummy rows (with is_reanalyze=1)
    logits_alt = logits.clone()
    logits_alt[6:, :3] = torch.tensor([-8.0, 9.0, -8.0])
    adv_a = torch.ones((b_sz,), dtype=torch.float32)
    adv_b = adv_a.clone()
    adv_b[6:] = 100.0
    edges = torch.linspace(-1.5, 3.5, 52)
    common = (
        torch.zeros((b_sz,)),
        torch.zeros((b_sz,)),
        torch.zeros((b_sz,)),
        torch.zeros((b_sz,)),
        None,
        None,
        torch.zeros((b_sz, 2)),
        None,
        None,
        torch.zeros((b_sz,), dtype=torch.long),
        torch.full((b_sz,), -1.0),
    )
    tail = (
        torch.zeros((b_sz,)),
        torch.zeros((b_sz,)),
        torch.zeros((b_sz, 2)),
        torch.zeros((b_sz, 4)),
        cand_mask,
        torch.zeros((b_sz,), dtype=torch.long),
        ema_p,
        ema_lp,
        tree_pi,
        has_tree,
        None,
        None,
        edges, 0.25, -1.5, 3.5,
        edges, 0.25, -1.5, 3.5,
        edges, 0.25, -1.5, 3.5,
        edges, 0.25, -1.5, 3.5,
        0.2, 0.5, 0.0, 0.0, 0.0, 0.25,
        torch.tensor(0.01),
        torch.tensor(0.02),
        0.1,
        0.2,
        0.0,
        True,
        True,
    )

    out_a = _ppo_loss_core(
        logits, *common, adv_a, *tail, ks_p_mb=ema_p, ks_lp_mb=ema_lp, kickstart_coef=0.15, is_reanalyze_t=is_re, reanalyze_kl_coef=0.25
    )
    out_b = _ppo_loss_core(
        logits_alt, *common, adv_b, *tail, ks_p_mb=ema_p, ks_lp_mb=ema_lp, kickstart_coef=0.15, is_reanalyze_t=is_re, reanalyze_kl_coef=0.25
    )
    out_c = _ppo_loss_core(
        logits, *common, adv_a, *tail, ks_p_mb=ema_p, ks_lp_mb=ema_lp, kickstart_coef=0.15, is_reanalyze_t=is_re, reanalyze_kl_coef=0.50
    )

    # pi_loss[1], ema_kl[8], tree_loss[9] (online-only=0), ent_stat[11], approx_kl[12], ks_kl[25]
    assert torch.isclose(out_a[1], out_b[1], atol=1e-6)
    assert torch.isclose(out_a[8], out_b[8], atol=1e-6)
    assert float(out_a[9].item()) == 0.0
    assert torch.isclose(out_a[11], out_b[11], atol=1e-6)
    assert torch.isclose(out_a[12], out_b[12], atol=1e-6)
    assert torch.isclose(out_a[25], out_b[25], atol=1e-6)
    # reanalyze_loss[26] reports unscaled KL while total loss[0] scales linearly with reanalyze_kl_coef; v_res_loss[-1] stays last
    assert float(out_a[26].item()) > 0.0
    assert torch.isclose(out_c[26], out_a[26], atol=1e-6)
    assert torch.isclose(out_c[0] - out_a[0], 0.25 * out_a[26], atol=1e-5)
    assert float(out_a[-1].item()) == 0.0

    # Zero is_reanalyze tensor must match is_reanalyze_t=None exactly
    z_re = torch.zeros((b_sz,), dtype=torch.float32)
    out_none = _ppo_loss_core(logits, *common, adv_a, *tail, is_reanalyze_t=None, reanalyze_kl_coef=0.25)
    out_zero = _ppo_loss_core(logits, *common, adv_a, *tail, is_reanalyze_t=z_re, reanalyze_kl_coef=0.25)
    assert torch.isclose(out_none[0], out_zero[0], atol=1e-6)
    assert torch.isclose(out_none[11], out_zero[11], atol=1e-6)

    # Mixed batch: online tree rows (0..3: has_tree=1, is_re=0) -> tree_loss only;
    # reanalyze rows (6..9: has_tree=1, is_re=1) -> reanalyze_loss only
    has_tree_mix = torch.zeros((b_sz,), dtype=torch.float32)
    has_tree_mix[:4] = 1.0
    has_tree_mix[6:10] = 1.0
    tail_mix = tail[:9] + (has_tree_mix,) + tail[10:]
    out_mix = _ppo_loss_core(logits, *common, adv_a, *tail_mix, is_reanalyze_t=is_re, reanalyze_kl_coef=0.25)
    out_online_only = _ppo_loss_core(
        logits, *common, adv_a, *(tail[:9] + (torch.tensor([1, 1, 1, 1] + [0] * 8, dtype=torch.float32),) + tail[10:]),
        is_reanalyze_t=is_re, reanalyze_kl_coef=0.25,
    )
    out_re_only = _ppo_loss_core(
        logits, *common, adv_a, *(tail[:9] + (torch.tensor([0] * 6 + [1, 1, 1, 1, 0, 0], dtype=torch.float32),) + tail[10:]),
        is_reanalyze_t=is_re, reanalyze_kl_coef=0.25,
    )
    assert float(out_mix[9].item()) > 0.0 and torch.isclose(out_mix[9], out_online_only[9], atol=1e-6)
    assert float(out_mix[26].item()) > 0.0 and torch.isclose(out_mix[26], out_re_only[26], atol=1e-6)
    assert float(out_online_only[26].item()) == 0.0 and float(out_re_only[9].item()) == 0.0

    # End-to-end update_unified_ppo runs cleanly even with tree_distill_coef=0.0 and reanalyze_kl_coef=0.25
    net = UnifiedNet(UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off"))
    opt = HybridMuonAdam(net, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu"))
    wires = _make_wire_bytes(8, mode=1, dec=0, asc=5, n_cands=3)
    tp = np.zeros((8, N_CANDS), dtype=np.float32)
    tp[:, 1] = 1.0
    batch = _make_batch_from_wires(
        wires,
        actions=np.zeros((8,), dtype=np.int64),
        returns=np.zeros((8,), dtype=np.float32),
        pub_returns=np.ones((8,), dtype=np.float32),
        tree_pis=tp,
        has_tree_pi=np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32),
        is_reanalyze=np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32),
    )
    st = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=8,
        epochs=1,
        use_bf16=False,
        tree_distill_coef=0.0,
        reanalyze_kl_coef=0.25,
    )
    assert st["reanalyze_loss"] > 0.0
    assert st["tree_loss"] == 0.0
    assert st["skip_nf"] == 0.0


def test_tactical_res_reaches_pub_ret_target_in_update() -> None:
    torch.manual_seed(3)
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off")
    net = UnifiedNet(cfg)
    # Force pub_value_mlp_combat initial output to ~0.0 so RMSE directly measures distance to chosen target
    with torch.no_grad():
        for p in net.pub_value_mlp_combat.parameters():
            p.zero_()
    opt = HybridMuonAdam(net, adam_lr=1e-8, muon_lr=1e-8, min_dim=64, device=torch.device("cpu"))

    wires = _make_wire_bytes(8, mode=0, dec=0, asc=5, n_cands=3)
    batch = _make_batch_from_wires(
        wires,
        actions=np.zeros((8,), dtype=np.int64),
        returns=np.full((8,), 0.25, dtype=np.float32),
        pub_returns=np.full((8,), 1.25, dtype=np.float32),
    )
    st_res = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=8,
        epochs=1,
        use_bf16=False,
        combat_pub_target="tactical_res",
    )
    assert abs(st_res["v_combat_rmse"] - 1.25) < 0.02

    st_leg = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=8,
        epochs=1,
        use_bf16=False,
        combat_pub_target="legacy",
    )
    assert abs(st_leg["v_combat_rmse"] - 0.25) < 0.02


def test_potion_strategic_weights_34_matches_rust() -> None:
    assert len(_POTION_STRATEGIC_WEIGHTS) == 34

    preview_rs = (ROOT / "slay_next" / "rust_engine" / "src" / "preview.rs").read_text(encoding="utf-8")
    is_tree_rs = (ROOT / "slay_next" / "rust_engine" / "src" / "is_tree_search.rs").read_text(encoding="utf-8")

    # Parse canonical_potion_idx: PotionId::Variant => idx
    m_idx_block = re.search(r"pub fn canonical_potion_idx\(p: PotionId\) -> usize \{(.*?)\n\}", preview_rs, re.S)
    assert m_idx_block is not None
    idx_to_name: dict[int, str] = {}
    for variant, idx_s in re.findall(r"PotionId::([A-Za-z0-9_]+)\s*=>\s*(\d+)", m_idx_block.group(1)):
        idx_to_name[int(idx_s)] = variant
    assert len(idx_to_name) == 34

    # Parse potion_strategic_weight match arms
    m_w_block = re.search(r"pub fn potion_strategic_weight\(p: PotionId\) -> f32 \{(.*?)\n\}", is_tree_rs, re.S)
    assert m_w_block is not None
    rust_weights: dict[str, float] = {}
    for arm_lhs, val_s in re.findall(r"((?:PotionId::[A-Za-z0-9_]+\s*\|\s*)*PotionId::[A-Za-z0-9_]+)\s*=>\s*([0-9.]+)", m_w_block.group(1)):
        for variant in re.findall(r"PotionId::([A-Za-z0-9_]+)", arm_lhs):
            rust_weights[variant] = float(val_s)
    assert len(rust_weights) == 34

    for idx in range(34):
        name = idx_to_name[idx]
        assert _POTION_STRATEGIC_WEIGHTS[idx] == pytest.approx(rust_weights[name], abs=1e-7), (
            f"Mismatch at potion idx={idx} ({name})"
        )

    # Confirm Epoch 14 indices 28..33 are counted in _wire_potion_buckets
    w_row = np.zeros((36, 4), dtype=np.int32)
    for slot, pidx in enumerate((28, 29, 30, 31, 32)):
        w_row[17 + slot] = [5, 440 + pidx, slot, 0]
    reg, blood, fairy = _wire_potion_buckets(w_row, consumed_slot=-1)
    assert reg == pytest.approx(0.050 + 0.045 + 0.040 + 0.045 + 0.060, abs=1e-6)
    assert blood == 0.0 and fairy == 0.0


def test_muon_decoupled_weight_decay_both_ok_branches() -> None:
    lr = 0.1
    wd = 0.5
    p1 = nn.Parameter(torch.full((64, 64), 2.0, dtype=torch.float32))
    p1.grad = torch.zeros_like(p1)
    m1 = Muon([("w", p1, 1)], lr=lr, weight_decay=wd)
    m1.step(ok=None)
    assert torch.allclose(p1.detach(), torch.full_like(p1, 2.0 * (1.0 - lr * wd)), atol=1e-6)
    assert m1.state_dict()["weight_decay"] == pytest.approx(wd)

    p2 = nn.Parameter(torch.full((64, 64), 2.0, dtype=torch.float32))
    p2.grad = torch.zeros_like(p2)
    m2 = Muon([("w", p2, 1)], lr=lr, weight_decay=wd)
    m2.step(ok=torch.tensor(1.0))
    assert torch.allclose(p2.detach(), torch.full_like(p2, 2.0 * (1.0 - lr * wd)), atol=1e-6)

    p3 = nn.Parameter(torch.full((64, 64), 2.0, dtype=torch.float32))
    p3.grad = torch.ones_like(p3)
    m3 = Muon([("w", p3, 1)], lr=lr, weight_decay=wd)
    m3.step(ok=torch.tensor(0.0))
    assert torch.equal(p3.detach(), torch.full_like(p3, 2.0))


def test_hybrid_muon_adam_3group_split_lr_sync_and_2to3_resume() -> None:
    class _ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 64)
            self.norm = nn.LayerNorm(64)
            self.hidden = nn.Linear(64, 64)
            self.head = nn.Sequential(nn.GELU(), nn.Linear(64, 16))

    torch.manual_seed(11)
    net = _ToyNet()
    opt0 = HybridMuonAdam(net, adam_lr=3e-4, muon_lr=2e-3, min_dim=64, weight_decay=0.0)
    assert len(opt0.param_groups) == 2

    # Run 1 step so Muon buffers are populated before saving 2-group checkpoint
    x = torch.randint(0, 32, (4, 8))
    loss0 = net.head(net.hidden(net.norm(net.emb(x)))).pow(2).mean()
    loss0.backward()
    opt0.step()
    sd_2group = opt0.state_dict()
    sd_legacy = {
        "adam": sd_2group["adam"],
        "muon": sd_2group["muon"],
        "param_group_lrs": [3e-4, 2e-3],
    }

    opt3 = HybridMuonAdam(net, adam_lr=1e-5, muon_lr=1e-5, min_dim=64, weight_decay=0.1, muon_wd=0.05)
    assert isinstance(opt3.adam, torch.optim.AdamW)
    assert len(opt3.param_groups) == 3
    assert [g["role"] for g in opt3.param_groups] == ["adam", "adam", "muon"]
    assert opt3.param_groups[0]["weight_decay"] == pytest.approx(0.1)
    assert opt3.param_groups[1]["weight_decay"] == pytest.approx(0.0)
    decay_ids = {id(p) for p in opt3.param_groups[0]["params"]}
    nodecay_ids = {id(p) for p in opt3.param_groups[1]["params"]}
    assert id(net.head[1].weight) in decay_ids
    assert id(net.emb.weight) in nodecay_ids
    assert id(net.norm.weight) in nodecay_ids
    assert id(net.hidden.bias) in nodecay_ids

    # 2 -> 3 group warmstart preserves Muon buffers & maps old Adam/Muon LRs onto all 3 groups
    opt3.load_state_dict(sd_legacy)
    assert opt3.param_groups[0]["lr"] == pytest.approx(3e-4)
    assert opt3.param_groups[1]["lr"] == pytest.approx(3e-4)
    assert opt3.adam.param_groups[0]["lr"] == pytest.approx(3e-4)
    assert opt3.adam.param_groups[1]["lr"] == pytest.approx(3e-4)
    assert opt3.param_groups[2]["lr"] == pytest.approx(2e-3)
    assert opt3.muon.lr == pytest.approx(2e-3)
    assert torch.allclose(opt3.muon.buf["hidden.weight"], opt0.muon.buf["hidden.weight"])

    # Mutating opt3.param_groups updates both AdamW groups and preserves no-decay on emb/bias
    for g in opt3.param_groups:
        g["lr"] = 0.05 if g["role"] == "adam" else 0.02
    opt3.zero_grad(set_to_none=True)
    for p in net.parameters():
        p.grad = torch.zeros_like(p)
    emb_before = net.emb.weight.detach().clone()
    head_w_before = net.head[1].weight.detach().clone()
    opt3.step()
    assert torch.equal(net.emb.weight.detach(), emb_before)
    assert torch.allclose(net.head[1].weight.detach(), head_w_before * (1.0 - 0.05 * 0.1), atol=1e-5)

    # Resuming a 3-group checkpoint preserves newly supplied CLI weight_decay
    opt3_new_wd = HybridMuonAdam(net, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, weight_decay=0.05, device=torch.device("cpu"))
    opt3_new_wd.load_state_dict(opt3.state_dict())
    assert opt3_new_wd.adam.param_groups[0]["weight_decay"] == pytest.approx(0.05)
    assert opt3_new_wd.adam.param_groups[1]["weight_decay"] == pytest.approx(0.0)


def test_train_unified_wd_cli_args() -> None:
    ap = build_arg_parser()
    args_def = ap.parse_args([])
    assert args_def.muon_wd == 0.0
    assert args_def.adam_wd == 0.0
    assert validate_train_args(args_def) == []

    args_wd = ap.parse_args(["--muon-wd", "0.02", "--adam-wd", "0.01"])
    assert args_wd.muon_wd == pytest.approx(0.02)
    assert args_wd.adam_wd == pytest.approx(0.01)
    assert validate_train_args(args_wd) == []

    args_bad = ap.parse_args(["--muon-wd", "-0.01"])
    assert validate_train_args(args_bad)


def test_sync_parity_real_5_monsters_and_ascension() -> None:
    obs = [0.0] * 460
    for i in range(4):
        obs[256 + 50 * i + 1] = 1.0
    obs[457] = 0.0  # defense-feats slot that `256 + 50*4 + 1` previously misread!

    rec = {
        "floor": 42,
        "act": 3,
        "ascension_level": 17,
        "energy": 3,
        "energy_max": 3,
        "relics": [],
        "obs": obs,
        "snap": {
            "hp": 60,
            "max": 80,
            "block": 0,
            "turn": 1,
            "powers": {},
            "potions": ["slot"] * 3,
            "hand": ["Strike_R"],
            "draw": ["Defend_R"],
            "discard": [],
            "exhaust": [],
            "monsters": [
                {"name": "Reptomancer", "hp": 180, "max": 180, "block": 0, "intent": "ATTACK", "intent_dmg": 16, "intent_hits": 2, "powers": {}},
                {"name": "Dagger", "hp": 20, "max": 20, "block": 0, "intent": "ATTACK", "intent_dmg": 9, "intent_hits": 1, "powers": {}},
                {"name": "Dagger", "hp": 21, "max": 21, "block": 0, "intent": "ATTACK", "intent_dmg": 9, "intent_hits": 1, "powers": {}},
                {"name": "Dagger", "hp": 22, "max": 22, "block": 0, "intent": "ATTACK", "intent_dmg": 9, "intent_hits": 1, "powers": {}},
                {"name": "Dagger", "hp": 23, "max": 23, "block": 0, "intent": "ATTACK", "intent_dmg": 9, "intent_hits": 1, "powers": {}},
            ],
        },
    }
    args = sync_args(rec)
    assert len(args) == 16
    monsters = args[7]
    assert len(monsters) == 5
    assert monsters[4][4] is True and monsters[4][1] == 23
    assert sync_ascension_level(rec) == 17
    assert sync_kwargs(rec) == {"ascension_level": 17}
    assert sync_ascension_level({"snap": {"ascension": 25}}) == 20
    assert supports_ascension_kwarg(lambda x, ascension_level=0: None) is True
    assert supports_ascension_kwarg(lambda x: None) is False


def test_real_to_sim_transition_audit_normalization_and_escape() -> None:
    assert _describe_action({"snap": {"hand": ["Pommel Strike"], "potions": [], "powers": {}}}, 0)[1] is False
    assert _describe_action({"snap": {"hand": ["True Grit"], "potions": [], "powers": {}}}, 40)[1] is False
    assert _describe_action({"snap": {"hand": ["True Grit+1"], "potions": [], "powers": {}}}, 40)[1] is True
    assert _describe_action({"snap": {"hand": ["Strike_R"], "potions": [], "powers": {"Dark Embrace": 1}}}, 40)[1] is False
    assert _describe_action({"snap": {"hand": [], "potions": ["Elixir"], "powers": {}}}, 50)[1] is False
    assert _describe_action({"snap": {"hand": [], "potions": ["Elixir Potion"], "powers": {}}}, 50)[1] is False
    assert _describe_action({"snap": {"hand": [], "potions": ["Distilled Chaos"], "powers": {}}}, 50)[1] is False
    assert _describe_action({"snap": {"hand": [], "potions": ["Block Potion"], "powers": {}}}, 50)[1] is True

    sim_res = {
        "player_hp": 70,
        "player_block": 0,
        "player_energy": 2,
        "monsters": [{"hp": 35, "block": 0, "alive": True}],
        "hand": ["Defend_R"],
        "discard_len": 1,
        "exhaust_len": 0,
    }
    rec_n = {
        "floor": 4,
        "act": 1,
        "step": 2,
        "t": 1000,
        "energy": 2,
        "snap": {
            "hp": 70,
            "block": 0,
            "turn": 2,
            "hand": ["Defend_R"],
            "discard": ["Strike_R"],
            "exhaust": [],
            "monsters": [{"name": "Looter", "hp": 35, "max": 44, "block": 0, "intent": "ESCAPE"}],
        },
    }
    assert _compare_transition(sim_res, rec_n) == []

    seen_asc: list[int] = []

    class _FakeSts:
        @staticmethod
        def sync_battle_step(*_a, ascension_level: int = 0):
            seen_asc.append(ascension_level)
            return sim_res

    rec_t = {
        "floor": 4,
        "act": 1,
        "step": 1,
        "t": 500,
        "chosen": 0,
        "ascension_level": 12,
        "energy": 3,
        "energy_max": 3,
        "relics": [],
        "snap": {
            "hp": 70,
            "max": 80,
            "block": 0,
            "turn": 2,
            "powers": {},
            "potions": ["slot"] * 3,
            "hand": ["Strike_R", "Defend_R"],
            "draw": [],
            "discard": [],
            "exhaust": [],
            "monsters": [{"name": "Looter", "hp": 44, "max": 44, "block": 0, "intent": "ESCAPE"}],
        },
    }
    report = audit_records([rec_t, rec_n], sts_mod=_FakeSts)
    assert report["deterministic_checked"] == 1
    assert report["deterministic_exact_matches"] == 1
    assert seen_asc == [12]
