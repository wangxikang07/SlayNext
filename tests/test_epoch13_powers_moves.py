"""Epoch 13 Option 2 verification suite: 1024 vocab, 17,804B wire, BindPW/MoveMLP, Muon/EMA, ONNX, and Rust parity."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_onnx_contract import check_unified_onnx_contract
from scripts.gpu_infer_server import verify_torch_vs_onnx
from slay_next.engine_version import SIM_VERSION, assert_engine_matches
from slay_next.export.export_onnx import UNIFIED_INPUT_NAMES, export_unified_onnx
from slay_next.models.content_table import (
    CANONICAL_POWERS,
    UNIFIED_POWER_BASE,
    VOCAB_SIZE,
    load_content_prior,
)
from slay_next.models.unified_net import (
    MV_CAP,
    MV_FEAT_DIM,
    PW_CAP,
    PW_FEAT_DIM,
    UnifiedConfig,
    UnifiedNet,
    load_unified_state_dict_compat,
)
from slay_next.training.muon import HybridMuonAdam, select_muon_params
from slay_next.training.unified_ppo import (
    EMAModel,
    PinnedBatchUnpacker,
    PinnedWireStaging,
    UNIFIED_WIRE_BYTES,
    _WIRE_DTYPE,
    decode_wire_contiguous,
)
from tools.grow_model import _verify_drift, grow_model

assert_engine_matches("tests/test_epoch13_powers_moves")
import sts_rust_engine as sts  # noqa: E402


def test_epoch13_constants_and_content_prior() -> None:
    assert SIM_VERSION == "epoch16-fidelity-flywheel"
    assert VOCAB_SIZE == 1024
    assert UNIFIED_POWER_BASE == 768
    assert len(CANONICAL_POWERS) == 91
    assert UNIFIED_WIRE_BYTES == 17804
    assert _WIRE_DTYPE.itemsize == 17804
    assert len(UNIFIED_INPUT_NAMES) == 13

    _names, tab = load_content_prior()
    assert tab.shape == (1024, 24)
    assert np.all(np.isfinite(tab))
    # Every canonical power has kind_other=1.0
    assert np.all(tab[UNIFIED_POWER_BASE : UNIFIED_POWER_BASE + 91, 4] == 1.0)


def test_epoch13_wire_unpack_and_zero_drift_compat_resume() -> None:
    vec = sts.RustVecUnifiedEnv.from_seeds([401, 402, 403, 404], scaffold_keys=0, ascension_level=5, interactive_unified=True)
    raw_w, priv_f, *_ = vec.encode_batch(None)
    assert len(raw_w) == 4 * 17804

    dec = decode_wire_contiguous(raw_w, 4, privs=priv_f, copy=True, int32_indices=False)
    assert dec["pw_ints"].shape == (4, PW_CAP, 2)
    assert dec["pw_feats"].shape == (4, PW_CAP, PW_FEAT_DIM)
    assert dec["mv_ints"].shape == (4, MV_CAP, 2)
    assert dec["mv_feats"].shape == (4, MV_CAP, MV_FEAT_DIM)

    # Test PinnedWireStaging + PinnedBatchUnpacker parity
    unpacker = PinnedBatchUnpacker(8, torch.device("cpu"))
    chunk = np.frombuffer(raw_w, dtype=np.uint8).reshape(4, UNIFIED_WIRE_BYTES).copy()
    np_v, _t_v = unpacker.unpack_chunks([chunk[:2], chunk[2:]], [np.asarray(priv_f, dtype=np.float32).reshape(4, 48)])
    for key in ("tok_ints", "pw_ints", "pw_feats", "mv_ints", "mv_feats", "cand_mask"):
        assert np.array_equal(np_v[key], dec[key]), f"Mismatch on {key}"

    staging = PinnedWireStaging(8, torch.device("cpu"))
    t_dev, _cm = staging.stage_to_device(raw_w, 4, priv_mat=np.asarray(priv_f, dtype=np.float32).reshape(4, 48))
    assert np.array_equal(t_dev["pw_ints"].numpy(), dec["pw_ints"])

    # Legacy 768 teacher -> Epoch 13 1024 student exact zero-drift load + EMA resume
    t_cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, vocab_size=768, use_pw_mv=False)
    s_cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, vocab_size=1024, use_pw_mv=True)
    teacher = UnifiedNet(t_cfg).eval()
    student = UnifiedNet(s_cfg).eval()
    load_unified_state_dict_compat(student, teacher.state_dict())

    ema = EMAModel(student)
    ema.load_state_dict(teacher.state_dict())
    ema.sync_to(student)

    # Synthetic active pw/mv entries must yield exact 0.0 drift when bind_pw_out/move_out are zero-init
    batch_t = {k: torch.from_numpy(v) for k, v in dec.items()}
    batch_t["pw_ints"][:, 0] = torch.tensor([1, 768], dtype=torch.int64)
    batch_t["pw_ints"][:, 1] = torch.tensor([12, 770], dtype=torch.int64)
    batch_t["pw_feats"][:, :2] = 0.5
    batch_t["mv_ints"][:, 0] = torch.tensor([12, 1], dtype=torch.int64)
    batch_t["mv_feats"][:, 0] = 0.4

    with torch.inference_mode():
        ot = teacher(batch_t, use_priv=True)
        os_ = student(batch_t, use_priv=True)
    assert float((ot["logits"] - os_["logits"]).abs().max().item()) == 0.0
    assert float((ot["value"] - os_["value"]).abs().max().item()) == 0.0

    # Zero-init residual projections must NOT route into Muon
    muon_names = {n for n, _, _ in select_muon_params(student, min_dim=32)}
    assert "bind_pw_out.weight" not in muon_names
    assert "move_out.weight" not in muon_names
    opt = HybridMuonAdam(student, adam_lr=1e-4, muon_lr=1e-4, min_dim=32, device=torch.device("cpu"))
    assert len(opt.param_groups) >= 1


def test_epoch13_dense_packed_grow_and_onnx_13_inputs() -> None:
    pytest.importorskip("onnxruntime")
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, vocab_size=1024, use_pw_mv=True, use_sdpa=True)
    net = UnifiedNet(cfg).eval()
    with torch.no_grad():
        assert net.bind_pw_out is not None and net.move_out is not None
        net.bind_pw_out.weight.normal_(0.0, 0.1)
        net.move_out.weight.normal_(0.0, 0.1)

    torch.manual_seed(11)
    B = 4
    batch = {
        "tok_ints": torch.cat(
            [
                torch.tensor([[[1, 744, 0, 0]] * B], dtype=torch.int64).transpose(0, 1),
                torch.randint(1, 5, (B, 35, 4), dtype=torch.int64),
            ],
            dim=1,
        ),
        "tok_feats": torch.randn(B, 36, 32),
        "pool_ids": torch.randint(0, 80, (B, 5, 48)),
        "pool_feats": torch.randn(B, 5, 48, 4),
        "pool_counts": torch.randint(1, 15, (B, 5)).float(),
        "cand_refs": torch.randint(-1, 8, (B, 76, 4)),
        "cand_feats": torch.randn(B, 76, 16),
        "cand_mask": torch.ones(B, 76),
        "mode": torch.tensor([1, 0, 1, 1], dtype=torch.int64),
        "decision_type": torch.tensor([0, 0, 2, 5], dtype=torch.int64),
        "pw_ints": torch.zeros(B, PW_CAP, 2, dtype=torch.int64),
        "pw_feats": torch.randn(B, PW_CAP, PW_FEAT_DIM),
        "mv_ints": torch.zeros(B, MV_CAP, 2, dtype=torch.int64),
        "mv_feats": torch.randn(B, MV_CAP, MV_FEAT_DIM),
        "priv_feats": torch.randn(B, 48),
    }
    batch["tok_ints"][:, 17:, 0] = 0
    batch["cand_refs"][:, :, 0] = torch.arange(76).unsqueeze(0)
    batch["cand_refs"][:, :, 3] = batch["cand_refs"][:, :, 3].clamp(0, 80)
    batch["pw_ints"][:, 0] = torch.tensor([1, 768], dtype=torch.int64)
    batch["pw_ints"][:, 1] = torch.tensor([12, 770], dtype=torch.int64)
    batch["mv_ints"][:, 0] = torch.tensor([12, 1], dtype=torch.int64)

    with torch.inference_mode():
        e_d, h_d, g_d = net.encode_trunk(
            batch["tok_ints"],
            batch["tok_feats"],
            batch["pool_ids"],
            batch["pool_feats"],
            batch["pool_counts"],
            batch["mode"],
            batch["decision_type"],
            force_dense=True,
            pw_ints=batch["pw_ints"],
            pw_feats=batch["pw_feats"],
            mv_ints=batch["mv_ints"],
            mv_feats=batch["mv_feats"],
        )
        _h_p, _cp, _ca, g_p, *_ = net._encode_trunk_packed(
            batch["tok_ints"],
            batch["tok_feats"],
            batch["pool_ids"],
            batch["pool_feats"],
            batch["pool_counts"],
            batch["mode"],
            batch["decision_type"],
            pw_ints=batch["pw_ints"],
            pw_feats=batch["pw_feats"],
            mv_ints=batch["mv_ints"],
            mv_feats=batch["mv_feats"],
        )
    assert float((g_d - g_p).abs().max().item()) < 1e-4

    # Grow width & depth cleanly with active BindPW/MoveMLP
    grown = grow_model(net, d_new=96, n_layers_new=2, n_heads_new=3, d_ff_new=192)
    dl, dv = _verify_drift(net, grown)
    assert dl < 1e-4 and dv < 1e-4

    # 13-input ONNX export + contract + gpu_infer_server verify
    with tempfile.TemporaryDirectory() as td_s:
        onnx_p = Path(td_s) / "e13_model.onnx"
        info = export_unified_onnx(grown, str(onnx_p), opset=17)
        assert check_unified_onnx_contract(str(onnx_p)) == 13
        assert info["max_diff_logits"] < 1e-4 and info["max_diff_value"] < 1e-4
        dl2, dv2, _sha = verify_torch_vs_onnx(grown, torch.device("cpu"), onnx_p)
        assert dl2 < 1e-4 and dv2 < 1e-4


def test_epoch13_rust_searing_blow_and_runic_dome_wire() -> None:
    rf = sts.sync_battle_encode_unified(
        player=(60, 80, 0, 3, 3, [("Strength", -2), ("Barricade", -1)]),
        potions=[],
        relics=["RunicDome"],
        hand=[("Searing Blow+3", 2)],
        draw_pool=[],
        discard=[],
        exhaust=[],
        monsters=[("Cultist", 50, 50, 0, True, "ATTACK", 12, 1, 0, 0)],
        monster_powers=[[("Ritual", 3)]],
        turn=1,
        rng_seed=77,
        sim_idx=0,
        floor=5,
        act=1,
        monster_move_history=None,
        ascension_level=0,
    )
    tok_feats = np.asarray(rf["tok_feats"], dtype=np.float32)
    assert abs(float(tok_feats[2, 13]) - 0.3) < 1e-5
    pw_ints = np.asarray(rf["pw_ints"], dtype=np.int64)
    mv_feats = np.asarray(rf["mv_feats"], dtype=np.float32)
    pw_pairs = {(int(r[0]), int(r[1])) for r in pw_ints if int(r[0]) > 0}
    assert (1, 768) in pw_pairs
    assert (1, 768 + 5) in pw_pairs
    assert (12, 768 + 33) in pw_pairs
    # RunicDome must emit NO is_current=1 move rows!
    assert np.all(mv_feats[:, 1] == 0.0)
