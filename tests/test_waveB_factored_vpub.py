"""Focused tests for Wave B Track B2 (`factored_cv` + Factored Combat Critic + GAE + PPO + Recipe)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sts_rust_engine as sts  # noqa: E402
from scripts.check_onnx_contract import UNIFIED_PUBLIC_INPUT_SPECS, check_unified_onnx_contract  # noqa: E402
from slay_next.export.export_onnx import UNIFIED_INPUT_NAMES, export_unified_onnx  # noqa: E402
from slay_next.models.factory import UnifiedV2Config, build_unified_model, config_from_dict  # noqa: E402
from slay_next.models.unified_net import (  # noqa: E402
    CAND_FEAT_DIM,
    MV_CAP,
    MV_FEAT_DIM,
    N_CANDS,
    N_CORE,
    N_POOLS,
    POOL_CAP,
    POOL_FEAT_DIM,
    PRIV_DIM,
    PW_CAP,
    PW_FEAT_DIM,
    TOK_FEAT_DIM,
    UnifiedConfig,
    UnifiedNet,
    load_unified_state_dict_compat,
)
from slay_next.training.macro_replay import UnifiedAuxReplayBuffer, run_ppg_auxiliary_phase  # noqa: E402
from slay_next.training.macro_vine import run_macro_vine_batch  # noqa: E402
from slay_next.training.muon import HybridMuonAdam  # noqa: E402
from slay_next.training.ppo_gae import FightEndCenter, UnifiedRewardConfig, compute_dual_chain_gae  # noqa: E402
from slay_next.training import train_unified  # noqa: E402
from slay_next.training.train_unified import (  # noqa: E402
    _compute_pub_td_lambda,
    _extract_pending_res_eval_arrays,
    _maybe_trim_cuda_cache,
    build_arg_parser,
    compute_factored_cv_alpha,
    compute_vpub_combat_dv,
    compute_within_act_var,
    load_and_apply_recipe,
    reinit_true_pub_macro_heads,
    resolve_initial_ema_vmacro_r2,
    resolve_resume_model_config,
    validate_train_args,
)
from slay_next.training.unified_ppo import (  # noqa: E402
    EMAModel,
    UNIFIED_WIRE_BYTES,
    _WIRE_DTYPE,
    _ppo_loss_core,
    spawn_is_tree_from_vec,
    update_unified_ppo,
)
from tools.eval_is_tree import _load_net as eval_load_net  # noqa: E402


def _make_synthetic_batch(
    n: int,
    *,
    decision_types: list[int],
    modes: list[int] | None = None,
    seed: int = 7,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    ti = np.zeros((n, N_CORE, 4), dtype=np.int64)
    ti[:, 0, 0] = 1
    ti[:, 2:6, 0] = 3
    ti[:, 2:6, 1] = rng.integers(1, 70, size=(n, 4))
    tf = rng.normal(0.0, 0.3, size=(n, N_CORE, TOK_FEAT_DIM)).astype(np.float32)
    pids = rng.integers(0, 70, size=(n, N_POOLS, POOL_CAP), dtype=np.int64)
    pf = rng.random((n, N_POOLS, POOL_CAP, POOL_FEAT_DIM)).astype(np.float32)
    pc = rng.integers(1, 16, size=(n, N_POOLS)).astype(np.float32)
    cr = np.zeros((n, N_CANDS, 4), dtype=np.int64) - 1
    cr[:, :, 0] = np.arange(N_CANDS)[None, :]
    cr[:, :4, 1] = 2
    cr[:, :4, 3] = rng.integers(1, 70, size=(n, 4))
    cf = rng.normal(0.0, 0.3, size=(n, N_CANDS, CAND_FEAT_DIM)).astype(np.float32)
    cm = np.zeros((n, N_CANDS), dtype=np.float32)
    cm[:, :4] = 1.0
    cm[:, 75] = 1.0
    md = np.asarray(modes if modes is not None else [1] * n, dtype=np.int64)
    dt = np.asarray(decision_types, dtype=np.int64)
    pw_i = np.zeros((n, PW_CAP, 2), dtype=np.int64)
    pw_i[:, 0] = [1, 768]
    pw_f = np.zeros((n, PW_CAP, PW_FEAT_DIM), dtype=np.float32)
    mv_i = np.zeros((n, MV_CAP, 2), dtype=np.int64)
    mv_f = np.zeros((n, MV_CAP, MV_FEAT_DIM), dtype=np.float32)
    priv = rng.normal(0.0, 0.25, size=(n, PRIV_DIM)).astype(np.float32)
    return {
        "tok_ints": ti,
        "tok_feats": tf,
        "pool_ids": pids,
        "pool_feats": pf,
        "pool_counts": pc,
        "cand_refs": cr,
        "cand_feats": cf,
        "cand_mask": cm,
        "mode": md,
        "decision_type": dt,
        "pw_ints": pw_i,
        "pw_feats": pw_f,
        "mv_ints": mv_i,
        "mv_feats": mv_f,
        "priv_feats": priv,
    }


def _to_torch(arrs: dict[str, np.ndarray], device: torch.device = torch.device("cpu")) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device) for k, v in arrs.items()}


def test_factored_combat_critic_heads_compat_and_trunk_grads() -> None:
    cfg = UnifiedConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_factored_combat_critic=True,
        use_proto_pool=True,
        use_asc_film=True,
    )
    assert float(cfg.hl_macro_min or 0.0) == pytest.approx(0.0)
    assert float(cfg.hl_macro_max or 0.0) == pytest.approx(4.0)
    assert float(cfg.pub_hl_macro_min or 0.0) == pytest.approx(0.0)
    assert float(cfg.pub_hl_macro_max or 0.0) == pytest.approx(4.0)

    net = UnifiedNet(cfg)
    assert net.pub_combat_win_head is not None
    assert net.pub_combat_dv_hl is not None
    assert net.priv_combat_win_head is not None
    assert net.priv_combat_dv_hl is not None
    assert net.pub_combat_dv_hl.num_bins == 31
    assert net.priv_combat_dv_hl.num_bins == 31
    assert float(net.pub_combat_dv_hl.v_min) == pytest.approx(-0.45)
    assert float(net.pub_combat_dv_hl.v_max) == pytest.approx(0.45)
    assert net.pub_value_hl_macro.num_bins == 51
    assert float(net.pub_value_hl_macro.v_min) == pytest.approx(0.0)
    assert float(net.pub_value_hl_macro.v_max) == pytest.approx(4.0)

    batch = _to_torch(_make_synthetic_batch(4, decision_types=[0, 1, 8, 5]))
    out = net(batch, hl_detach=True, use_priv=True)

    # Macro HL logits stay 51-bin across mixed combat/macro batches without colliding with 31-bin dv heads
    assert out["pub_hl_logits"].shape == (4, 51)
    assert out["priv_hl_logits"].shape == (4, 51)
    assert out["pub_win_logit"].shape == (4,)
    assert out["pub_dv_hl_logits"].shape == (4, 31)
    assert out["pub_dv"].shape == (4,)
    assert out["priv_win_logit"].shape == (4,)
    assert out["priv_dv_hl_logits"].shape == (4, 31)
    assert out["priv_dv"].shape == (4,)

    expected_pub_c = torch.sigmoid(out["pub_win_logit"]) * (1.0 + out["pub_dv"])
    expected_priv_c = torch.sigmoid(out["priv_win_logit"]) * (1.0 + out["priv_dv"])
    assert torch.allclose(out["v_pub"][[0, 2]], expected_pub_c[[0, 2]], atol=1e-5)
    assert torch.allclose(out["v_pub"][[1, 3]], out["v_pub_scalar"][[1, 3]], atol=1e-5)
    assert torch.allclose(out["v_priv"][[0, 2]], expected_priv_c[[0, 2]], atol=1e-5)
    assert torch.allclose(out["v_priv"][[1, 3]], out["v_priv_scalar"][[1, 3]], atol=1e-5)

    # At t=0: HLGauss final Linear and priv_proj[-1] are zero-init -> neutral prior dv == 0.0
    assert torch.allclose(out["pub_dv"], torch.zeros_like(out["pub_dv"]), atol=1e-6)
    assert torch.allclose(out["priv_dv"], torch.zeros_like(out["priv_dv"]), atol=1e-6)

    # Verify gradients enter final layers immediately at t=0, and flow to trunk + priv_proj[0] once off t=0 zero-init
    with torch.no_grad():
        net.pub_combat_dv_hl.proj[2].weight.normal_(std=0.05)
        net.priv_combat_dv_hl.proj[2].weight.normal_(std=0.05)
        net.priv_proj[-1].weight.normal_(std=0.05)

    trunk_param = next(p for n, p in net.named_parameters() if n.startswith("blocks.0.") and p.requires_grad)
    priv_param = net.priv_proj[0].weight

    for tensor_name, expects_priv_grad in (
        ("pub_win_logit", False),
        ("pub_dv_hl_logits", False),
        ("priv_win_logit", True),
        ("priv_dv_hl_logits", True),
    ):
        net.zero_grad(set_to_none=True)
        out_g = net(batch, hl_detach=True, use_priv=True)
        (out_g[tensor_name].pow(2)).sum().backward()
        assert trunk_param.grad is not None and float(trunk_param.grad.abs().sum()) > 0.0, tensor_name
        if expects_priv_grad:
            assert priv_param.grad is not None and float(priv_param.grad.abs().sum()) > 0.0, tensor_name
        else:
            assert priv_param.grad is None or float(priv_param.grad.abs().sum()) == 0.0, tensor_name

    # Epoch 14 legacy warm-start compat loading: drops V_res, keeps [0.0, 4.0] bins, init-missing new combat heads
    legacy_cfg = UnifiedConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_combat_res_head=True,
        use_factored_macro_critic=True,
        use_proto_pool=True,
        use_asc_film=True,
        hl_macro_min=-0.5,
        hl_macro_max=3.5,
        pub_hl_macro_min=-0.5,
        pub_hl_macro_max=3.5,
    )
    legacy_net = UnifiedNet(legacy_cfg)
    resolved_cfg = resolve_resume_model_config(
        legacy_cfg.to_dict(),
        eff_use_sdpa=False,
        eff_hl_mode="calibrated",
        eff_pub_value_mode="blend",
        eff_pub_hl_c_max=None,
        use_factored_macro_critic=True,
        use_synergy_attn=False,
        synergy_scope=None,
        use_proto_pool=True,
        use_asc_film=True,
        use_combat_res_head=False,
        use_factored_combat_critic=True,
        hl_macro_min=0.0,
        hl_macro_max=4.0,
        pub_hl_macro_min=0.0,
        pub_hl_macro_max=4.0,
    )
    assert resolved_cfg.use_factored_combat_critic is True
    assert resolved_cfg.use_combat_res_head is False
    wave_b_net = UnifiedNet(resolved_cfg)
    with torch.no_grad():
        legacy_net.pub_hl_beta.fill_(1.0)
        legacy_net.hl_beta.fill_(1.0)
        # Seed realistic peaked HL-Gauss bias (~1.6) + small weights to catch any +0.50 bin-shift bias
        torch.manual_seed(17)
        peaked_b_pub = -((legacy_net.pub_value_hl_macro.bin_centers.float() - 1.6) / 0.25) ** 2
        peaked_b_priv = -((legacy_net.value_hl_macro.bin_centers.float() - 1.6) / 0.25) ** 2
        torch.nn.init.normal_(legacy_net.pub_value_hl_macro.proj[2].weight, std=0.05)
        legacy_net.pub_value_hl_macro.proj[2].bias.copy_(peaked_b_pub)
        torch.nn.init.normal_(legacy_net.value_hl_macro.proj[2].weight, std=0.05)
        legacy_net.value_hl_macro.proj[2].bias.copy_(peaked_b_priv)
    legacy_net.eval()
    compat_notes = load_unified_state_dict_compat(wave_b_net, legacy_net.state_dict())
    wave_b_net.eval()
    assert any(str(x).startswith("keep_calibrated_bins:") for x in compat_notes)
    assert any(str(x).startswith("remap_calibrated_bins:pub_value_hl_macro") for x in compat_notes)
    assert any(str(x).startswith("init_missing:pub_combat_win_head") for x in compat_notes)
    assert float(wave_b_net.pub_value_hl_macro.v_min) == pytest.approx(0.0)
    assert float(wave_b_net.pub_value_hl_macro.v_max) == pytest.approx(4.0)
    assert float(wave_b_net.value_hl_macro.v_min) == pytest.approx(0.0)
    assert float(wave_b_net.value_hl_macro.v_max) == pytest.approx(4.0)

    # Check shifted-bin value parity (both student AND EMAModel must not inject +0.50 macro bias)
    from slay_next.training.unified_ppo import EMAModel

    ema = EMAModel(wave_b_net, decay=0.95)
    ema.load_state_dict(legacy_net.state_dict())
    ema_net = UnifiedNet(resolved_cfg).eval()
    ema.sync_to(ema_net)
    m_batch = _to_torch(_make_synthetic_batch(4, decision_types=[1, 5, 3, 2]))
    with torch.inference_mode():
        o_leg = legacy_net(m_batch, use_priv=True)
        o_wb = wave_b_net(m_batch, use_priv=True)
        o_ema = ema_net(m_batch, use_priv=True)
    assert abs(float((o_wb["v_pub"] - o_leg["v_pub"]).mean().item())) < 0.03
    assert abs(float((o_wb["v_priv"] - o_leg["v_priv"]).mean().item())) < 0.03
    assert abs(float((o_ema["v_pub"] - o_leg["v_pub"]).mean().item())) < 0.03


def test_factored_combat_critic_onnx_contract_and_ort_parity(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    cfg = UnifiedConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_factored_combat_critic=True,
        use_proto_pool=True,
        use_asc_film=True,
    )
    net = UnifiedNet(cfg).eval()
    onnx_path = tmp_path / "waveB_factored.onnx"
    export_unified_onnx(net, str(onnx_path))

    n_inputs = check_unified_onnx_contract(onnx_path)
    assert n_inputs == len(UNIFIED_PUBLIC_INPUT_SPECS) == 13

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_names = tuple(i.name for i in sess.get_inputs())
    assert in_names == UNIFIED_INPUT_NAMES
    assert all("priv" not in name.lower() for name in in_names)
    assert len(sess.get_outputs()) == 2

    arr = _make_synthetic_batch(4, decision_types=[0, 1, 8, 5], modes=[1, 1, 0, 1], seed=19)
    with torch.inference_mode():
        pt_out = net(_to_torch(arr), hl_detach=True, use_priv=False)
    ort_feed = {
        "tok_ints": arr["tok_ints"],
        "tok_feats": arr["tok_feats"],
        "pool_ids": arr["pool_ids"],
        "pool_feats": arr["pool_feats"],
        "pool_counts": arr["pool_counts"],
        "cand_refs": arr["cand_refs"],
        "cand_feats": arr["cand_feats"],
        "cand_mask": arr["cand_mask"],
        "mode_decision": np.stack([arr["mode"], arr["decision_type"]], axis=-1),
        "pw_ints": arr["pw_ints"],
        "pw_feats": arr["pw_feats"],
        "mv_ints": arr["mv_ints"],
        "mv_feats": arr["mv_feats"],
    }
    ort_logits, ort_val = sess.run(None, ort_feed)
    assert ort_logits.shape == (4, N_CANDS)
    assert ort_val.shape == (4, 1)
    assert np.max(np.abs(pt_out["logits"].numpy() - ort_logits)) < 1e-4
    assert np.max(np.abs(pt_out["v_pub"].numpy() - ort_val.reshape(-1))) < 1e-5


def test_factored_cv_gae_targets_final_boss_practice_and_alpha_blend() -> None:
    env = sts.RustFullRunEnv(seed=13, shaping_coef=0.0)
    w_m, p_m, _, d_m = env.get_unified_wire(1)
    assert d_m == 1
    while env.phase_str() != "BATTLE":
        _, _, m_map, _ = env.get_unified_wire(1)
        env.step_macro(m_map[0])
    w_c, p_c, _, d_c = env.get_unified_wire(1)
    assert d_c == 0

    fc = FightEndCenter(decay=0.9)
    # Give fight_center a non-trivial baseline so any illegal subtraction would be immediately exposed
    fc.update(1, 0.85, asc_tier=0)

    # 1) Non-final won fight (mode=1): macro step -> 2 combat steps -> post-combat macro step
    ep_nonfinal = {
        "wires": [w_m, w_c, w_c, w_m],
        "privs": [p_m, p_c, p_c, p_m],
        "actions": [0, 0, 0, 0],
        "log_probs": [-0.5, -0.5, -0.5, -0.5],
        "values": [0.2, 0.4, 0.5, 0.9],
        "rewards": [0.005, 0.0, 0.01, 0.25],
        "acts": [1, 1, 1, 1],
        "hps": [70.0, 70.0, 64.0, 64.0],
        "max_hps": [80.0, 80.0, 80.0, 80.0],
        "combat_res_targets": [0.0, 0.25, 0.25, 0.0],
        "has_combat_res": [0.0, 1.0, 1.0, 0.0],
        "mode": 1,
        "is_win": False,
        "last_battle_won": True,
        "final_hp": 64.0,
        "final_max_hp": 80.0,
        "final_floor": 2.0,
    }
    # HP proxy at end of fight = 0.25 * (64 / 80) - 0.15 = 0.05
    expected_hp_proxy = 0.25 * (64.0 / 80.0) - 0.15
    b_alpha0 = compute_dual_chain_gae(
        [ep_nonfinal],
        fight_center=fc,
        combat_pub_target="factored_cv",
        factored_cv_alpha=0.0,
    )
    expected_next_v0 = 1.0 * (1.0 + expected_hp_proxy)
    assert b_alpha0["win_targets"][1] == pytest.approx(1.0)
    assert b_alpha0["win_targets"][2] == pytest.approx(1.0)
    assert b_alpha0["dv_targets"][1] == pytest.approx(expected_hp_proxy, abs=1e-5)
    assert b_alpha0["dv_valid"][1] == pytest.approx(1.0)
    assert b_alpha0["dv_valid"][0] == pytest.approx(0.0)
    # Combat step at span end uses next_v = f_won * (1 + eff_dv) WITHOUT subtracting fight_center (0.85)
    assert b_alpha0["returns"][2] == pytest.approx(expected_next_v0, abs=1e-4)
    assert b_alpha0["pub_returns"][1] == pytest.approx(expected_next_v0, abs=1e-4)
    assert b_alpha0["pub_returns"][2] == pytest.approx(expected_next_v0, abs=1e-4)

    # Blend alpha = 0.6 -> dv = 0.6 * 0.25 + 0.4 * 0.05 = 0.17
    b_alpha_mix = compute_dual_chain_gae(
        [ep_nonfinal],
        fight_center=fc,
        combat_pub_target="factored_cv",
        factored_cv_alpha=0.6,
    )
    expected_dv_mix = 0.6 * 0.25 + 0.4 * expected_hp_proxy
    assert b_alpha_mix["dv_targets"][2] == pytest.approx(expected_dv_mix, abs=1e-5)
    assert b_alpha_mix["returns"][2] == pytest.approx(1.0 + expected_dv_mix, abs=1e-4)

    # 2) Final boss win (e == t_len, is_win=True, act=3): dv_target forced to 0.0!
    ep_final_boss = {
        "wires": [w_m, w_c, w_c],
        "privs": [p_m, p_c, p_c],
        "actions": [0, 0, 0],
        "log_probs": [-0.4, -0.4, -0.4],
        "values": [2.0, 0.8, 0.9],
        "rewards": [0.1, 0.0, 1.0],
        "acts": [3, 3, 3],
        "hps": [50.0, 40.0, 12.0],
        "max_hps": [80.0, 80.0, 80.0],
        "mode": 1,
        "is_win": True,
        "last_battle_won": True,
        "final_hp": 12.0,
        "final_max_hp": 80.0,
        "final_floor": 50.0,
    }
    b_boss = compute_dual_chain_gae(
        [ep_final_boss],
        combat_pub_target="factored_cv",
        factored_cv_alpha=1.0,
    )
    assert b_boss["win_targets"][1] == pytest.approx(1.0)
    assert b_boss["dv_targets"][1] == pytest.approx(0.0, abs=1e-6)
    assert b_boss["dv_targets"][2] == pytest.approx(0.0, abs=1e-6)
    assert b_boss["dv_valid"][1] == pytest.approx(1.0)
    assert b_boss["returns"][2] == pytest.approx(1.0, abs=1e-5)
    assert 0.0 <= float(b_boss["returns"][0]) <= 4.0

    # 3) Practice mode (mode == 0): won uses HP proxy; lost sets win=0, dv_valid=0
    ep_prac_win = {
        "wires": [w_c, w_c],
        "privs": [p_c, p_c],
        "actions": [0, 0],
        "log_probs": [-0.5, -0.5],
        "values": [0.5, 0.6],
        "rewards": [0.0, 1.2],
        "acts": [1, 1],
        "hps": [80.0, 48.0],
        "max_hps": [80.0, 80.0],
        "mode": 0,
        "is_win": True,
        "final_hp": 48.0,
        "final_max_hp": 80.0,
        "final_floor": 4.0,
    }
    ep_prac_loss = {
        **ep_prac_win,
        "rewards": [0.0, 0.0],
        "is_win": False,
        "final_hp": 0.0,
    }
    b_prac = compute_dual_chain_gae(
        [ep_prac_win, ep_prac_loss],
        combat_pub_target="factored_cv",
        factored_cv_alpha=1.0,
    )
    exp_prac_dv = 0.25 * (48.0 / 80.0) - 0.15  # 0.0
    assert b_prac["win_targets"][0] == pytest.approx(1.0)
    assert b_prac["dv_valid"][0] == pytest.approx(1.0)
    assert b_prac["dv_targets"][0] == pytest.approx(exp_prac_dv, abs=1e-5)
    assert b_prac["pub_returns"][0] == pytest.approx(1.0 + exp_prac_dv, abs=1e-5)
    assert b_prac["win_targets"][2] == pytest.approx(0.0)
    assert b_prac["dv_valid"][2] == pytest.approx(0.0)
    assert b_prac["pub_returns"][2] == pytest.approx(0.0)


def test_factored_cv_ppo_reanalyze_mask_ppg_and_macro_vine_timeout() -> None:
    cfg = UnifiedConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_factored_combat_critic=True,
        use_proto_pool=True,
        use_asc_film=True,
    )
    net = UnifiedNet(cfg)
    with torch.no_grad():
        net.pub_combat_dv_hl.proj[2].weight.normal_(std=0.05)
        net.priv_combat_dv_hl.proj[2].weight.normal_(std=0.05)
    n = 8
    # Rows 0,1 = won combat non-reanalyze; 2,3 = lost combat non-reanalyze; 4,5 = reanalyze combat; 6,7 = macro
    dts = [0, 8, 0, 8, 0, 0, 1, 5]
    raw = _make_synthetic_batch(n, decision_types=dts, seed=31)
    mb_t = _to_torch(raw)

    act_t = torch.zeros((n,), dtype=torch.long)
    old_lp_t = torch.full((n,), -1.2, dtype=torch.float32)
    adv_t = torch.ones((n,), dtype=torch.float32) * 0.2
    ret_t = torch.tensor([1.15, 0.95, 0.0, 0.0, 0.7, 0.8, 2.8, 3.75], dtype=torch.float32)
    pub_ret_t = ret_t.clone()
    aux_t = torch.zeros((n, 2), dtype=torch.float32)
    fh_t = torch.zeros((n, 4), dtype=torch.float32)
    win_t = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    dv_t = torch.tensor([0.15, -0.05, 0.0, 0.0, 0.25, -0.2, 0.0, 0.0], dtype=torch.float32)
    dv_valid_t = torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=torch.float32)

    # 1) Pure reanalyze rows -> ZERO gradient on factored combat critic heads
    re_mask_only = torch.ones((2,), dtype=torch.float32)
    mb_re = _to_torch(_make_synthetic_batch(2, decision_types=[0, 8], seed=33))
    net.zero_grad(set_to_none=True)
    out_re = net(mb_re, hl_detach=True, use_priv=True)
    re_pi = torch.full((2, N_CANDS), 1.0 / N_CANDS, dtype=torch.float32)
    has_re_pi = torch.ones((2,), dtype=torch.float32)
    re_loss = _ppo_loss_core(
        out_re["logits"],
        out_re["v_priv_scalar"],
        out_re["v_priv"].detach(),
        out_re["v_pub_scalar"],
        out_re["v_pub"],
        out_re["priv_hl_logits"],
        out_re["pub_hl_logits"],
        out_re["aux"],
        out_re["fh"],
        None,
        act_t[:2],
        old_lp_t[:2],
        adv_t[:2],
        ret_t[:2],
        pub_ret_t[:2],
        aux_t[:2],
        fh_t[:2],
        mb_re["cand_mask"],
        mb_re["decision_type"],
        None,
        None,
        re_pi,
        has_re_pi,
        None,
        None,
        net.value_hl_combat.bin_edges,
        float(net.value_hl_combat.sigma),
        float(net.value_hl_combat.v_min),
        float(net.value_hl_combat.v_max),
        net.value_hl_macro.bin_edges,
        float(net.value_hl_macro.sigma),
        float(net.value_hl_macro.v_min),
        float(net.value_hl_macro.v_max),
        net.pub_value_hl_combat.bin_edges,
        float(net.pub_value_hl_combat.sigma),
        float(net.pub_value_hl_combat.v_min),
        float(net.pub_value_hl_combat.v_max),
        net.pub_value_hl_macro.bin_edges,
        float(net.pub_value_hl_macro.sigma),
        float(net.pub_value_hl_macro.v_min),
        float(net.pub_value_hl_macro.v_max),
        0.2,
        0.5,
        0.25,
        0.1,
        0.1,
        0.25,
        torch.tensor(0.01),
        torch.tensor(0.02),
        0.0,
        0.0,
        0.0,
        True,
        False,
        mb_re["mode"],
        is_reanalyze_t=re_mask_only,
        reanalyze_kl_coef=0.25,
        factored_combat_critic=True,
        pub_win_logit=out_re["pub_win_logit"],
        pub_dv_hl_logits=out_re["pub_dv_hl_logits"],
        priv_win_logit=out_re["priv_win_logit"],
        priv_dv_hl_logits=out_re["priv_dv_hl_logits"],
        win_t=win_t[:2],
        dv_t=dv_t[:2],
        dv_valid_t=dv_valid_t[:2],
        dv_edges=net.priv_combat_dv_hl.bin_edges,
        dv_sigma=float(net.priv_combat_dv_hl.sigma),
        dv_vmin=float(net.priv_combat_dv_hl.v_min),
        dv_vmax=float(net.priv_combat_dv_hl.v_max),
        pdv_edges=net.pub_combat_dv_hl.bin_edges,
        pdv_sigma=float(net.pub_combat_dv_hl.sigma),
        pdv_vmin=float(net.pub_combat_dv_hl.v_min),
        pdv_vmax=float(net.pub_combat_dv_hl.v_max),
    )[0]
    re_loss.backward()
    for head in (net.pub_combat_win_head, net.priv_combat_win_head, net.pub_combat_dv_hl, net.priv_combat_dv_hl):
        for p in head.parameters():
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0

    # 2) Lost combat rows (dv_valid=0) -> ZERO gradient on dv_hl heads (still updates win_head!)
    net.zero_grad(set_to_none=True)
    out_loss_row = net(_to_torch(_make_synthetic_batch(2, decision_types=[0, 8], seed=37)), hl_detach=True, use_priv=True)
    loss_lost_only = _ppo_loss_core(
        out_loss_row["logits"],
        out_loss_row["v_priv_scalar"],
        out_loss_row["v_priv"].detach(),
        out_loss_row["v_pub_scalar"],
        out_loss_row["v_pub"],
        out_loss_row["priv_hl_logits"],
        out_loss_row["pub_hl_logits"],
        out_loss_row["aux"],
        out_loss_row["fh"],
        None,
        act_t[:2],
        old_lp_t[:2],
        adv_t[:2],
        ret_t[2:4],
        pub_ret_t[2:4],
        aux_t[:2],
        fh_t[:2],
        mb_re["cand_mask"],
        torch.tensor([0, 8], dtype=torch.int64),
        None,
        None,
        None,
        None,
        None,
        None,
        net.value_hl_combat.bin_edges,
        float(net.value_hl_combat.sigma),
        float(net.value_hl_combat.v_min),
        float(net.value_hl_combat.v_max),
        net.value_hl_macro.bin_edges,
        float(net.value_hl_macro.sigma),
        float(net.value_hl_macro.v_min),
        float(net.value_hl_macro.v_max),
        net.pub_value_hl_combat.bin_edges,
        float(net.pub_value_hl_combat.sigma),
        float(net.pub_value_hl_combat.v_min),
        float(net.pub_value_hl_combat.v_max),
        net.pub_value_hl_macro.bin_edges,
        float(net.pub_value_hl_macro.sigma),
        float(net.pub_value_hl_macro.v_min),
        float(net.pub_value_hl_macro.v_max),
        0.2,
        0.5,
        0.25,
        0.1,
        0.1,
        0.25,
        torch.tensor(0.01),
        torch.tensor(0.02),
        0.0,
        0.0,
        0.0,
        True,
        False,
        mb_re["mode"],
        is_reanalyze_t=torch.zeros((2,), dtype=torch.float32),
        reanalyze_kl_coef=0.0,
        factored_combat_critic=True,
        pub_win_logit=out_loss_row["pub_win_logit"],
        pub_dv_hl_logits=out_loss_row["pub_dv_hl_logits"],
        priv_win_logit=out_loss_row["priv_win_logit"],
        priv_dv_hl_logits=out_loss_row["priv_dv_hl_logits"],
        win_t=win_t[2:4],
        dv_t=dv_t[2:4],
        dv_valid_t=dv_valid_t[2:4],
        dv_edges=net.priv_combat_dv_hl.bin_edges,
        dv_sigma=float(net.priv_combat_dv_hl.sigma),
        dv_vmin=float(net.priv_combat_dv_hl.v_min),
        dv_vmax=float(net.priv_combat_dv_hl.v_max),
        pdv_edges=net.pub_combat_dv_hl.bin_edges,
        pdv_sigma=float(net.pub_combat_dv_hl.sigma),
        pdv_vmin=float(net.pub_combat_dv_hl.v_min),
        pdv_vmax=float(net.pub_combat_dv_hl.v_max),
    )[0]
    loss_lost_only.backward()
    for head in (net.pub_combat_dv_hl, net.priv_combat_dv_hl):
        for p in head.parameters():
            assert p.grad is None or float(p.grad.abs().sum()) == 0.0
    assert float(net.pub_combat_win_head[0].weight.grad.abs().sum()) > 0.0

    # 3) End-to-end update_unified_ppo + PPG auxiliary phase (returns up to 3.75 in [0, 4])
    opt = HybridMuonAdam(net, adam_lr=1e-4, muon_lr=5e-4, min_dim=64, device=torch.device("cpu"))
    full_batch = {
        **raw,
        "actions": act_t.numpy(),
        "old_log_probs": old_lp_t.numpy(),
        "advantages": adv_t.numpy(),
        "returns": ret_t.numpy(),
        "pub_returns": pub_ret_t.numpy(),
        "aux_targets": aux_t.numpy(),
        "fh_targets": fh_t.numpy(),
        "win_targets": win_t.numpy(),
        "dv_targets": dv_t.numpy(),
        "dv_valid": dv_valid_t.numpy(),
        "is_reanalyze": np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32),
    }
    ppo_stats = update_unified_ppo(
        net,
        opt,
        full_batch,
        device=torch.device("cpu"),
        minibatch=8,
        grad_accum=1,
        epochs=1,
        use_bf16=False,
        combat_pub_target="factored_cv",
    )
    assert ppo_stats["skip_nf"] == 0.0
    assert np.isfinite(ppo_stats["value_loss"]) and np.isfinite(ppo_stats["hl_loss"])

    macro_only = _make_synthetic_batch(4, decision_types=[1, 2, 3, 5], seed=41)
    ppg_batch = {
        **macro_only,
        "actions": np.zeros((4,), dtype=np.int64),
        "returns": np.array([1.2, 2.4, 3.6, 3.9], dtype=np.float32),
        "aux_targets": np.zeros((4, 2), dtype=np.float32),
        "fh_targets": np.zeros((4, 4), dtype=np.float32),
        "factored_targets": np.zeros((4, 3), dtype=np.float32),
        "has_factored": np.zeros((4,), dtype=np.float32),
        "tree_pis": np.full((4, N_CANDS), 1.0 / N_CANDS, dtype=np.float32),
        "has_tree_pi": np.zeros((4,), dtype=np.float32),
    }
    ppg_stats = run_ppg_auxiliary_phase(
        net,
        opt,
        ppg_batch,
        device=torch.device("cpu"),
        minibatch=4,
        grad_accum=1,
        aux_epochs=1,
        use_bf16=False,
    )
    assert ppg_stats["skip_nf"] == 0.0 and np.isfinite(ppg_stats["ppg_v_loss"])

    # 4) MacroVine mid-combat timeout fallback: boot_vals[bid] = p_win * (fight_center + dv)
    env_c = sts.RustFullRunEnv(seed=9, shaping_coef=0.0)
    while env_c.phase_str() != "BATTLE":
        _, _, m_map, _ = env_c.get_unified_wire(1)
        env_c.step_macro(m_map[0])
    c_wire, c_priv, _, c_dt = env_c.get_unified_wire(1)
    assert c_dt == 0

    class _FakeVineBatch:
        def __len__(self) -> int:
            return 1

        def encode_active(self):
            return b"", [], []

        def encode_bootstrap(self):
            return c_wire + c_wire, list(c_priv) + list(c_priv), [0, 1], [0, 0], [1, 1]

        def finish_summary(self):
            return [0, 0], [0, 1], [0.0, 0.2], [False, False], [False, False]

        def clear(self) -> None:
            pass

    fc_vine = FightEndCenter(decay=0.9)
    fc_vine.update(1, 2.35)
    net.eval()
    arr_c = _to_torch(
        {k: np.concatenate([v, v], axis=0) for k, v in _to_numpy_wire(c_wire, c_priv).items()}
    )
    with torch.inference_mode():
        exp_out = net(arr_c, hl_detach=True, use_priv=True, compute_aux=False, compute_logits=False)
        exp_p_win = float(torch.sigmoid(exp_out["priv_win_logit"][0]).item())
        exp_dv = float(exp_out["priv_dv"][0].item())
    expected_boot = exp_p_win * (fc_vine.get(1) + exp_dv)

    root_l = np.full((N_CANDS,), -1e4, dtype=np.float32)
    root_l[0] = 0.0
    root_l[1] = 0.0
    v_tgts = np.zeros((1,), dtype=np.float32)
    v_val = np.zeros((1,), dtype=np.float32)
    run_macro_vine_batch(
        _FakeVineBatch(),
        net,
        torch.device("cpu"),
        [root_l],
        use_bf16=False,
        fight_center=fc_vine,
        v_targets_out=v_tgts,
        v_valid_out=v_val,
    )
    assert v_val[0] == 1.0
    # E_{p_prior}[Q] = 0.5 * (0 + boot) + 0.5 * (0.2 + boot) = expected_boot + 0.1
    assert v_tgts[0] == pytest.approx(expected_boot + 0.1, abs=1e-4)


def _to_numpy_wire(wire: bytes, priv: list[float]) -> dict[str, np.ndarray]:
    from slay_next.training.unified_ppo import decode_wire_contiguous

    return decode_wire_contiguous(wire, 1, privs=[priv], copy=True, int32_indices=False)


def test_waveB_arg_guards_recipe_and_spawn_guard(tmp_path: Path) -> None:
    def _ns(**overrides):
        ap = build_arg_parser()
        ns = ap.parse_args([])
        for k, v in overrides.items():
            setattr(ns, k, v)
        return ns

    assert validate_train_args(_ns(pipeline="async1", use_factored_combat_critic=True))
    assert validate_train_args(_ns(pipeline="async1", combat_pub_target="factored_cv", use_factored_combat_critic=True))
    assert validate_train_args(_ns(combat_pub_target="factored_cv", use_factored_combat_critic=False))
    assert validate_train_args(_ns(use_factored_combat_critic=True, use_combat_res_head=True))
    assert validate_train_args(_ns(combat_pub_target="factored_cv", use_factored_combat_critic=True, use_combat_res_head=True))
    assert validate_train_args(_ns(use_factored_combat_critic=True, combat_pub_target="factored_cv", factored_cv_alpha=1.2))
    assert validate_train_args(_ns(use_factored_combat_critic=True, combat_pub_target="factored_cv", factored_cv_alpha=float("nan")))
    assert validate_train_args(_ns(use_factored_combat_critic=True, combat_pub_target="factored_cv", factored_cv_alpha=-1.0)) == []
    assert validate_train_args(_ns(use_factored_combat_critic=True, combat_pub_target="factored_cv", factored_cv_alpha=0.5)) == []

    recipe_path = ROOT / "configs" / "recipes" / "epoch16_waveB_unified_vpub.json"
    ap = build_arg_parser()
    args, info = load_and_apply_recipe(ap, ["--recipe", str(recipe_path)])
    assert validate_train_args(args) == []
    assert args.combat_pub_target == "factored_cv"
    assert args.use_factored_combat_critic is True
    assert args.use_combat_res_head is False
    assert args.unified_vpub_terminal is True
    assert args.hl_macro_min == pytest.approx(0.0)
    assert args.hl_macro_max == pytest.approx(4.0)
    assert args.pub_hl_macro_min == pytest.approx(0.0)
    assert args.pub_hl_macro_max == pytest.approx(4.0)
    assert len(info["recipe_sha256"]) == 64

    class _LegacyTreeBatch:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def spawn_from_vec(
            self,
            vec,
            slots,
            sims,
            seeds,
            root_logits_bytes,
            root_values_bytes,
            leaf_mode: int = 1,
            pub_res_at_terminal: bool = False,
        ) -> None:
            self.calls.append({"leaf_mode": leaf_mode, "pub_res_at_terminal": pub_res_at_terminal})

    class _WaveBTreeBatch:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def spawn_from_vec(
            self,
            vec,
            slots,
            sims,
            seeds,
            root_logits_bytes,
            root_values_bytes,
            leaf_mode: int = 1,
            pub_res_at_terminal: bool = False,
            unified_vpub_terminal: bool = False,
            gate_temp: float = 1.0,
        ) -> None:
            self.calls.append(
                {
                    "leaf_mode": leaf_mode,
                    "pub_res_at_terminal": pub_res_at_terminal,
                    "unified_vpub_terminal": unified_vpub_terminal,
                    "gate_temp": gate_temp,
                }
            )

    legacy_tb = _LegacyTreeBatch()
    spawn_is_tree_from_vec(
        legacy_tb, None, [0], 8, [1], b"", b"", leaf_mode=1, pub_res_at_terminal=False, unified_vpub_terminal=True, gate_temp=0.75
    )
    assert legacy_tb.calls == [{"leaf_mode": 1, "pub_res_at_terminal": False}]

    wb_tb = _WaveBTreeBatch()
    spawn_is_tree_from_vec(
        wb_tb, None, [0], 8, [1], b"", b"", leaf_mode=1, pub_res_at_terminal=False, unified_vpub_terminal=True, gate_temp=0.75
    )
    assert wb_tb.calls == [
        {"leaf_mode": 1, "pub_res_at_terminal": False, "unified_vpub_terminal": True, "gate_temp": 0.75}
    ]

    # Verify eval_is_tree._load_net infers use_factored_combat_critic from state keys when missing in model_config
    cfg_wb = UnifiedConfig(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False, use_factored_combat_critic=True)
    net_wb = UnifiedNet(cfg_wb)
    ckpt_p = tmp_path / "inferred_wb.pt"
    raw_cfg_without_flag = net_wb.cfg.to_dict()
    raw_cfg_without_flag.pop("use_factored_combat_critic", None)
    torch.save({"model_config": raw_cfg_without_flag, "model_state_dict": net_wb.state_dict()}, str(ckpt_p))
    reloaded = eval_load_net(ckpt_p, torch.device("cpu"), prefer_ema=False)
    assert reloaded.use_factored_combat_critic is True

    # Pre-resume validate_train_args allows `--resume wb.pt --combat-pub-target factored_cv` without repeating flag
    res_args = build_arg_parser().parse_args(
        ["--resume", str(ckpt_p), "--combat-pub-target", "factored_cv"]
    )
    assert validate_train_args(res_args) == []
    assert validate_train_args(res_args, resolved_cfg=reloaded.cfg) == []


def test_extract_pending_res_eval_arrays_indices_and_privs() -> None:
    """Verify 10-tuple `(tgt, has, s0, s1, tw, tp, aw, ap, bw, bp)` extraction uses aw=6, ap=7, bw=8, bp=9."""
    rng = np.random.default_rng(123)
    items = []
    expected_aw = []
    expected_bw = []
    expected_ap = []
    expected_bp = []
    for i in range(2):
        tw = rng.integers(0, 255, size=(UNIFIED_WIRE_BYTES,), dtype=np.uint8).tobytes()
        aw = rng.integers(0, 255, size=(UNIFIED_WIRE_BYTES,), dtype=np.uint8).tobytes()
        bw = rng.integers(0, 255, size=(UNIFIED_WIRE_BYTES,), dtype=np.uint8).tobytes()
        tp = [float(10 + i)] * PRIV_DIM
        ap = [float(20 + i)] * PRIV_DIM
        bp = [float(30 + i)] * PRIV_DIM
        expected_aw.append(aw)
        expected_bw.append(bw)
        expected_ap.append(ap)
        expected_bp.append(bp)
        items.append(([0.0], [0.0], 0, 1, tw, tp, aw, ap, bw, bp))

    chunks_cv, priv_cv = _extract_pending_res_eval_arrays(items, is_factored_cv=True)
    assert priv_cv is None
    assert len(chunks_cv) == 4
    assert chunks_cv[0].shape == (1, UNIFIED_WIRE_BYTES)
    assert chunks_cv[0].tobytes() == expected_aw[0]
    assert chunks_cv[1].tobytes() == expected_aw[1]
    assert chunks_cv[2].tobytes() == expected_bw[0]
    assert chunks_cv[3].tobytes() == expected_bw[1]

    chunks_v1, priv_v1 = _extract_pending_res_eval_arrays(items, is_factored_cv=False)
    assert priv_v1 is not None
    assert priv_v1.shape == (4, PRIV_DIM)
    assert priv_v1.dtype == np.float32
    np.testing.assert_allclose(priv_v1[:2], np.asarray(expected_ap, dtype=np.float32))
    np.testing.assert_allclose(priv_v1[2:], np.asarray(expected_bp, dtype=np.float32))
    assert chunks_v1[0].tobytes() == expected_aw[0]
    assert chunks_v1[2].tobytes() == expected_bw[0]


def test_maybe_trim_cuda_cache_cpu_and_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_maybe_trim_cuda_cache` no-ops on CPU and only trims CUDA when reserved > threshold."""
    assert _maybe_trim_cuda_cache(torch.device("cpu")) == (0.0, 0.0, False)

    gb = 1024**3
    empty_calls = 0
    state = {"alloc": int(2.4 * gb), "res": int(3.2 * gb)}

    def _fake_alloc(_dev: object) -> int:
        return state["alloc"]

    def _fake_res(_dev: object) -> int:
        return state["res"]

    def _fake_empty() -> None:
        nonlocal empty_calls
        empty_calls += 1
        state["res"] = int(2.6 * gb)

    monkeypatch.setattr(torch.cuda, "memory_allocated", _fake_alloc)
    monkeypatch.setattr(torch.cuda, "memory_reserved", _fake_res)
    monkeypatch.setattr(torch.cuda, "empty_cache", _fake_empty)

    cuda_dev = torch.device("cuda", 0)
    a1, r1, t1 = _maybe_trim_cuda_cache(cuda_dev, threshold_bytes=int(3.8 * gb))
    assert a1 == pytest.approx(2.4)
    assert r1 == pytest.approx(3.2)
    assert t1 is False
    assert empty_calls == 0

    state["res"] = int(4.1 * gb)
    a2, r2, t2 = _maybe_trim_cuda_cache(cuda_dev, threshold_bytes=int(3.8 * gb))
    assert a2 == pytest.approx(2.4)
    assert r2 == pytest.approx(2.6)
    assert t2 is True
    assert empty_calls == 1


def test_compute_factored_cv_alpha_scale_invariant_r2_and_overrides() -> None:
    assert compute_factored_cv_alpha(-1.0, -0.2) == pytest.approx(0.0)
    assert compute_factored_cv_alpha(-1.0, 0.05) == pytest.approx(0.0)
    assert compute_factored_cv_alpha(-1.0, 0.175) == pytest.approx(0.5)
    assert compute_factored_cv_alpha(-1.0, 0.30) == pytest.approx(1.0)
    assert compute_factored_cv_alpha(-1.0, 0.80) == pytest.approx(1.0)
    assert compute_factored_cv_alpha(-1.0, float("nan")) == pytest.approx(0.0)

    # Fixed overrides ignore cur_r2 and clamp to [0, 1]
    assert compute_factored_cv_alpha(0.0, 0.90) == pytest.approx(0.0)
    assert compute_factored_cv_alpha(0.35, -0.50) == pytest.approx(0.35)
    assert compute_factored_cv_alpha(1.0, 0.0) == pytest.approx(1.0)

    # Scale-invariance check under pure 0/1 terminal variance (Var=0.19, RMSE=0.32 -> R^2~0.461)
    r2_terminal = 1.0 - (0.32 * 0.32) / 0.19
    assert compute_factored_cv_alpha(-1.0, r2_terminal) == pytest.approx(1.0)


def test_train_unified_max_session_steps_shaping_and_r2_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_dir = tmp_path / "smoke_ab"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_unified.py",
            "--device",
            "cpu",
            "--pipeline",
            "sync",
            "--compile",
            "off",
            "--k-envs",
            "4",
            "--games",
            "1000",
            "--max-session-steps",
            "2",
            "--target-decisions",
            "64",
            "--minibatch",
            "32",
            "--grad-accum",
            "1",
            "--epochs",
            "1",
            "--d-model",
            "32",
            "--n-layers",
            "1",
            "--n-heads",
            "2",
            "--d-ff",
            "64",
            "--combat-practice-frac",
            "0.0",
            "--tree-distill-frac",
            "0.0",
            "--reward-mode",
            "act4_decoupled",
            "--use-factored-combat-critic",
            "--combat-pub-target",
            "factored_cv",
            "--factored-cv-alpha",
            "-1.0",
            "--shaping-end-scale",
            "0.0",
            "--shaping-anneal-until-frac",
            "0.5",
            "--eval-every",
            "0",
            "--pool-every",
            "0",
            "--save-every",
            "1",
            "--preflight-surfaces",
            "off",
            "--no-keep-awake",
            "--ckpt-dir",
            str(ckpt_dir),
        ],
    )
    train_unified.main()
    metrics_lines = (ckpt_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    train_rows = [json.loads(line) for line in metrics_lines if json.loads(line).get("event") == "train"]
    assert len(train_rows) == 2
    assert train_rows[0]["step"] == 1
    assert train_rows[1]["step"] == 2
    assert train_rows[0]["shaping_scale"] == pytest.approx(1.0)
    assert train_rows[1]["shaping_scale"] == pytest.approx(0.0)
    for row in train_rows:
        assert "ema_vmacro_r2" in row
        assert "v_macro_r2" in row
        assert np.isfinite(float(row["ema_vmacro_r2"]))

    ckpt_blob = torch.load(str(ckpt_dir / "latest_unified.pt"), map_location="cpu", weights_only=False)
    assert ckpt_blob["step"] == 2
    assert "ema_vmacro_r2" in ckpt_blob
    assert np.isfinite(float(ckpt_blob["ema_vmacro_r2"]))

    done_rows = [json.loads(line) for line in metrics_lines if json.loads(line).get("event") == "done"]
    assert len(done_rows) == 1
    assert done_rows[0]["session_steps"] == 2
    assert done_rows[0]["max_session_steps"] == 2
    assert done_rows[0]["shaping_scale"] == pytest.approx(0.0)


def test_compute_within_act_var_and_smooth_legacy_resume() -> None:
    from tools.eval_component_benches import _compute_vpub_tau_by_act

    # 3 Acts with constant within-Act spread (std=0.1, var=0.01) but large between-Act mean jump:
    returns = np.array([0.2, 0.4, 0.7, 0.9, 1.2, 1.4], dtype=np.float32)
    acts = np.array([1, 1, 2, 2, 3, 3], dtype=np.int32)
    w_var = compute_within_act_var(returns, acts)
    assert w_var == pytest.approx(0.01, rel=1e-5)
    assert np.var(returns) > 0.15  # Pooled var is >15x larger due to Act mean jumps

    # A trivial critic that only predicts per-Act means has MSE = 0.01 -> within-Act R^2 = 0.0 -> alpha = 0.0
    r2_within = 1.0 - 0.01 / w_var
    assert r2_within == pytest.approx(0.0, abs=1e-5)
    assert compute_factored_cv_alpha(-1.0, r2_within) == pytest.approx(0.0)

    # Scale invariance: scaling returns by 3x scales within-Act variance by 9x
    assert compute_within_act_var(3.0 * returns, acts) == pytest.approx(9.0 * w_var, rel=1e-5)

    # Legacy resume warm-start avoids Step-1 jump to alpha=1.0 while matching alpha=0.35 smoothly
    legacy_blob = {"model_config": {"use_factored_combat_critic": True}, "ema_vmacro_rmse": 0.25442}
    rmse_leg, r2_leg = resolve_initial_ema_vmacro_r2(legacy_blob, resume=True, best_reset=False)
    assert rmse_leg == pytest.approx(0.25442)
    assert r2_leg == pytest.approx(0.1375)
    assert compute_factored_cv_alpha(-1.0, r2_leg) == pytest.approx(0.35)

    # Saved ema_vmacro_r2 takes precedence on resume unless best_reset=True
    modern_blob = {
        "model_config": {"use_factored_combat_critic": True},
        "ema_vmacro_rmse": 0.25,
        "ema_vmacro_r2": 0.28,
    }
    _, r2_mod = resolve_initial_ema_vmacro_r2(modern_blob, resume=True, best_reset=False)
    assert r2_mod == pytest.approx(0.28)
    _, r2_rst = resolve_initial_ema_vmacro_r2(modern_blob, resume=True, best_reset=True)
    assert r2_rst == pytest.approx(0.0)

    # Verify per-Act conditional Kendall's tau aggregation
    within_tau, by_act = _compute_vpub_tau_by_act(
        [1, 1, 1, 2, 2, 2],
        [0.1, 0.2, 0.3, 0.9, 0.8, 0.7],
        [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
    )
    assert by_act["act1"]["tau"] == pytest.approx(1.0)
    assert by_act["act2"]["tau"] == pytest.approx(-1.0)
    assert within_tau == pytest.approx(0.0)


def test_routeA_gae_true_terminal_mc_and_decoupling() -> None:
    env = sts.RustFullRunEnv(seed=17, shaping_coef=0.0)
    w_m, p_m, _, _ = env.get_unified_wire(1)
    while env.phase_str() != "BATTLE":
        _, _, m_map, _ = env.get_unified_wire(1)
        env.step_macro(m_map[0])
    w_c, p_c, _, _ = env.get_unified_wire(1)

    # Shaped rewards include floor+act shaping (+0.005, +0.25), while true_rewards have 0 shaping and 1.0 terminal only.
    ep = {
        "wires": [w_m, w_c, w_m, w_m],
        "privs": [p_m, p_c, p_m, p_m],
        "actions": [0, 0, 0, 0],
        "log_probs": [-0.4, -0.4, -0.4, -0.4],
        "values": [0.9, 0.9, 0.8, 0.7],
        "rewards": [0.255, 0.0, 0.005, 1.0],
        "true_rewards": [0.0, 0.0, 0.0, 1.0],
        "acts": [1, 1, 2, 3],
        "hps": [70.0, 70.0, 65.0, 65.0],
        "max_hps": [80.0, 80.0, 80.0, 80.0],
        "mode": 1,
        "is_win": True,
        "last_battle_won": True,
        "final_hp": 65.0,
        "final_max_hp": 80.0,
        "final_floor": 51.0,
    }
    rcfg = UnifiedRewardConfig(reward_mode="act4_decoupled")
    b_shaped = compute_dual_chain_gae(
        [ep], reward_cfg=rcfg, combat_pub_target="factored_cv", pub_macro_target="shaped"
    )
    b_true = compute_dual_chain_gae(
        [ep], reward_cfg=rcfg, combat_pub_target="factored_cv", pub_macro_target="true_terminal"
    )
    # GAE ret & adv must be bit-identical so PPO & v_priv preserve full high-SNR shaping
    np.testing.assert_array_equal(b_true["returns"], b_shaped["returns"])
    np.testing.assert_array_equal(b_true["advantages"], b_shaped["advantages"])
    # On macro indices [0, 2, 3], pub_returns must equal exact undiscounted MC fut_true=[1.0, 1.0, 1.0] (0 bootstrapping!)
    assert not np.allclose(b_shaped["pub_returns"][[0, 2, 3]], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(b_true["pub_returns"][[0, 2, 3]], [1.0, 1.0, 1.0], atol=1e-6)

    ep_missing = dict(ep)
    ep_missing.pop("true_rewards")
    with pytest.raises(KeyError, match="true_rewards"):
        compute_dual_chain_gae(
            [ep_missing], reward_cfg=rcfg, combat_pub_target="factored_cv", pub_macro_target="true_terminal"
        )


def test_routeA_ppo_and_ppg_isolate_vpub_from_shaping_and_vine_pairs() -> None:
    import copy

    cfg = UnifiedConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_factored_combat_critic=True,
        hl_macro_min=0.0,
        hl_macro_max=4.0,
        pub_hl_macro_min=-0.25,
        pub_hl_macro_max=3.75,
    )
    net_a = UnifiedNet(cfg)
    for mod in net_a.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    net_b = copy.deepcopy(net_a)
    net_b.load_state_dict(net_a.state_dict())

    env = sts.RustFullRunEnv(seed=21, shaping_coef=0.0)
    w_m, p_m, _, _ = env.get_unified_wire(1)
    n = 8
    from slay_next.training.unified_ppo import decode_wire_contiguous

    w_arr = np.frombuffer(b"".join([w_m] * n), dtype=np.uint8).reshape(n, UNIFIED_WIRE_BYTES).copy()
    p_arr = np.asarray([p_m] * n, dtype=np.float32)
    dec = decode_wire_contiguous(w_arr, n, privs=p_arr, copy=True, int32_indices=False)

    def _make_inputs(ret_val: float, vine_val: float, dq_vals: list[float], t0_val: float):
        b = dict(dec)
        b["actions"] = np.zeros((n,), dtype=np.int64)
        b["old_log_probs"] = np.full((n,), -0.5, dtype=np.float32)
        b["advantages"] = np.zeros((n,), dtype=np.float32)
        b["returns"] = np.full((n,), ret_val, dtype=np.float32)
        b["pub_returns"] = np.full((n,), 0.42, dtype=np.float32)  # identical across A and B
        b["aux_targets"] = np.zeros((n, 2), dtype=np.float32)
        b["fh_targets"] = np.zeros((n, 4), dtype=np.float32)
        b["factored_targets"] = np.zeros((n, 3), dtype=np.float32)
        b["has_factored"] = np.zeros((n,), dtype=np.float32)
        b["vine_v_targets"] = np.full((n,), vine_val, dtype=np.float32)
        b["has_vine_v"] = np.ones((n,), dtype=np.float32)
        pb = {
            "wires_a": w_arr[:2].copy(),
            "wires_b": w_arr[:2].copy(),
            "privs_a": p_arr[:2].copy(),
            "privs_b": p_arr[:2].copy(),
            "dq": np.array(dq_vals, dtype=np.float32),
            "t0_all_wires": w_arr[:2].copy(),
            "t0_all_privs": p_arr[:2].copy(),
            "t0_cv_targets": np.array([t0_val, t0_val], dtype=np.float32),
            "t0_cv_priv_targets": np.array([t0_val, t0_val], dtype=np.float32),
        }
        return b, pb

    batch_a, pair_a = _make_inputs(-0.50, -0.50, [-0.50, 0.50], -0.50)
    batch_b, pair_b = _make_inputs(2.60, 2.80, [0.90, -0.80], 2.75)

    opt_a = HybridMuonAdam(net_a, adam_lr=1e-4, muon_lr=1e-4)
    opt_b = HybridMuonAdam(net_b, adam_lr=1e-4, muon_lr=1e-4)
    init_pub_mlp = {k: v.detach().clone() for k, v in net_a.pub_value_mlp_macro.named_parameters()}

    for cur_net, cur_opt, cur_b, cur_p in ((net_a, opt_a, batch_a, pair_a), (net_b, opt_b, batch_b, pair_b)):
        update_unified_ppo(
            cur_net,
            cur_opt,
            cur_b,
            device=torch.device("cpu"),
            minibatch=n,
            grad_accum=1,
            epochs=1,
            vf_coef=0.5,
            hl_coef=0.25,
            aux_coef=0.0,
            fh_coef=0.0,
            ent_coef_combat=0.0,
            ent_coef_macro=0.0,
            use_bf16=False,
            pub_distill_coef=0.0,
            pub_hl_beta=1.0,
            hl_beta=1.0,
            combat_pub_target="factored_cv",
            vine_v_coef=0.5,
            macro_pair_batch=cur_p,
            macro_vine_pair_coef=1.0,
            pair_bt_coef=0.2,
            macro_vine_t0_cv_v_coef=0.5,
            pair_supervise_pub=False,
            max_grad_norm=1e6,
        )

    # 1) Both public macro heads updated (driven by pub_returns=0.42 != init) AND match BIT-FOR-BIT across A vs B
    max_pub_move = max(float((v.detach() - init_pub_mlp[k]).abs().max().item()) for k, v in net_a.pub_value_mlp_macro.named_parameters())
    assert max_pub_move > 1e-6
    for k in init_pub_mlp:
        assert torch.allclose(
            net_a.pub_value_mlp_macro.state_dict()[k],
            net_b.pub_value_mlp_macro.state_dict()[k],
            atol=1e-7,
        )
    for k in net_a.pub_value_hl_macro.state_dict():
        assert torch.allclose(
            net_a.pub_value_hl_macro.state_dict()[k],
            net_b.pub_value_hl_macro.state_dict()[k],
            atol=1e-7,
        )

    # 2) Private macro head STILL responds strongly to shaped returns + MacroVine
    priv_diff = max(
        float((net_a.value_mlp_macro.state_dict()[k] - net_b.value_mlp_macro.state_dict()[k]).abs().max().item())
        for k in net_a.value_mlp_macro.state_dict()
    )
    assert priv_diff > 1e-5

    # 3) UnifiedAuxReplayBuffer + run_ppg_auxiliary_phase preserve & use distinct pub_returns (not returns)
    def _ppg_sample(ret_val: float) -> dict[str, Any]:
        buf = UnifiedAuxReplayBuffer(capacity=256)
        ep_stub = {"wires": w_arr}
        ing_batch = {
            "actions": batch_a["actions"],
            "decision_type": batch_a["decision_type"],
            "cand_mask": batch_a["cand_mask"],
            "priv_feats": p_arr,
            "returns": np.full((n,), ret_val, dtype=np.float32),
            "pub_returns": np.full((n,), 0.37, dtype=np.float32),
            "aux_targets": batch_a["aux_targets"],
            "fh_targets": batch_a["fh_targets"],
            "factored_targets": batch_a["factored_targets"],
            "has_factored": batch_a["has_factored"],
            "tree_pis": np.full((n, N_CANDS), 1.0 / 5.0, dtype=np.float32),
            "has_tree_pi": np.zeros((n,), dtype=np.float32),
        }
        assert buf.ingest_episodes([ep_stub], ing_batch, cur_step=0) == n
        s = buf.sample_batch(n, np.random.default_rng(11), decode_obs=False)
        np.testing.assert_allclose(s["pub_returns"], 0.37)
        np.testing.assert_allclose(s["returns"], ret_val)
        return s

    samp_a = _ppg_sample(-0.50)
    samp_b = _ppg_sample(2.90)
    ppg_net_a = copy.deepcopy(net_a)
    ppg_net_b = copy.deepcopy(net_a)
    ppg_opt_a = HybridMuonAdam(ppg_net_a, adam_lr=1e-4, muon_lr=1e-4)
    ppg_opt_b = HybridMuonAdam(ppg_net_b, adam_lr=1e-4, muon_lr=1e-4)
    for cur_net, cur_opt, cur_s in ((ppg_net_a, ppg_opt_a, samp_a), (ppg_net_b, ppg_opt_b, samp_b)):
        run_ppg_auxiliary_phase(
            cur_net,
            cur_opt,
            cur_s,
            device=torch.device("cpu"),
            minibatch=n,
            grad_accum=1,
            aux_epochs=1,
            vf_coef=0.5,
            hl_coef=0.25,
            aux_coef=0.0,
            fh_coef=0.0,
            pub_distill_coef=0.0,
            tree_distill_coef=0.0,
            factored_coef=0.0,
            bc_coef=0.0,
            use_bf16=False,
            max_grad_norm=1e6,
        )
    for k in ppg_net_a.pub_value_mlp_macro.state_dict():
        assert torch.allclose(
            ppg_net_a.pub_value_mlp_macro.state_dict()[k],
            ppg_net_b.pub_value_mlp_macro.state_dict()[k],
            atol=1e-7,
        )
    for k in ppg_net_a.pub_value_hl_macro.state_dict():
        assert torch.allclose(
            ppg_net_a.pub_value_hl_macro.state_dict()[k],
            ppg_net_b.pub_value_hl_macro.state_dict()[k],
            atol=1e-7,
        )
    ppg_priv_diff = max(
        float((ppg_net_a.value_mlp_macro.state_dict()[k] - ppg_net_b.value_mlp_macro.state_dict()[k]).abs().max().item())
        for k in ppg_net_a.value_mlp_macro.state_dict()
    )
    assert ppg_priv_diff > 1e-5


def test_routeA_rel_dv_r2_gate_and_cli_guards(tmp_path: Path) -> None:
    # 1) Relative dv math + floor + NaN preservation
    vp = np.array([0.25, 0.15, 0.50, 0.00, np.nan], dtype=np.float32)
    vr = np.array([0.20, 0.10, 0.20, 0.20, 0.20], dtype=np.float32)
    dv_add = compute_vpub_combat_dv(vp, vr, rel_eps=0.0)
    np.testing.assert_allclose(dv_add[:4], [0.05, 0.05, 0.30, -0.20], atol=1e-6)
    assert np.isnan(dv_add[4])

    dv_rel = compute_vpub_combat_dv(vp, vr, rel_eps=0.20)
    np.testing.assert_allclose(dv_rel[:4], [0.25, 0.25, 0.45, -0.45], atol=1e-6)
    assert np.isnan(dv_rel[4])

    # 2) Spawn fail-fast guard against stale Rust binaries
    class _LegacyTB:
        def spawn_from_vec(self, vec, slots, n_sims, seeds, l_b, v_b, unified_vpub_terminal=False) -> None:
            pass

    with pytest.raises(RuntimeError, match="vpub_rel_dv_eps"):
        spawn_is_tree_from_vec(_LegacyTB(), None, [0], 8, [1], b"", b"", vpub_rel_dv_eps=0.20)

    # Real compiled RustIsTreeBatch must accept vpub_rel_dv_eps cleanly
    vec = sts.RustVecUnifiedEnv(k_envs=1, base_seed=123, scaffold_keys=0, ascension_level=10)
    wb, *_ = vec.encode_active_batch([0], 1)
    assert len(wb) == UNIFIED_WIRE_BYTES

    # 3) MC-calibrated alpha ramp & cross-target warm-start reset
    assert compute_factored_cv_alpha(-1.0, 0.010, pub_macro_target="true_terminal") == pytest.approx(0.0)
    assert compute_factored_cv_alpha(-1.0, 0.0475, pub_macro_target="true_terminal") == pytest.approx(0.5)
    assert compute_factored_cv_alpha(-1.0, 0.090, pub_macro_target="true_terminal") == pytest.approx(1.0)

    arm0_blob = {
        "model_config": {"use_factored_combat_critic": True},
        "ema_vmacro_rmse": 0.25,
        "ema_vmacro_r2": 0.48,
        "provenance": {"knobs": {"pub_macro_target": "shaped"}},
    }
    assert resolve_initial_ema_vmacro_r2(arm0_blob, resume=True, best_reset=False, pub_macro_target="shaped")[1] == pytest.approx(0.48)
    assert resolve_initial_ema_vmacro_r2(arm0_blob, resume=True, best_reset=False, pub_macro_target="true_terminal") == pytest.approx((1.0, 0.0))

    # 4) CLI validation guards
    ap = build_arg_parser()
    assert validate_train_args(ap.parse_args(["--pipeline", "async1", "--pub-macro-target", "true_terminal"]))
    assert validate_train_args(ap.parse_args(["--vpub-rel-dv-eps", "-0.1"]))
    assert validate_train_args(ap.parse_args(["--vpub-rel-dv-eps", "2.5"]))
    assert validate_train_args(ap.parse_args(["--pub-macro-target", "true_terminal", "--vpub-rel-dv-eps", "0.20"])) == []


def test_routeA_resume_hl_remap_and_2step_cpu_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_base = tmp_path / "base_shaped"
    ckpt_routeA = tmp_path / "routeA_true"
    base_args = [
        "train_unified.py",
        "--device",
        "cpu",
        "--pipeline",
        "sync",
        "--compile",
        "off",
        "--k-envs",
        "4",
        "--games",
        "1000",
        "--max-session-steps",
        "1",
        "--target-decisions",
        "64",
        "--minibatch",
        "32",
        "--grad-accum",
        "1",
        "--epochs",
        "1",
        "--d-model",
        "32",
        "--n-layers",
        "1",
        "--n-heads",
        "2",
        "--d-ff",
        "64",
        "--combat-practice-frac",
        "0.0",
        "--tree-distill-frac",
        "0.0",
        "--reward-mode",
        "act4_decoupled",
        "--use-factored-combat-critic",
        "--combat-pub-target",
        "factored_cv",
        "--factored-cv-alpha",
        "-1.0",
        "--eval-every",
        "0",
        "--pool-every",
        "0",
        "--save-every",
        "1",
        "--preflight-surfaces",
        "off",
        "--no-keep-awake",
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *base_args,
            "--pub-hl-macro-min",
            "0.0",
            "--pub-hl-macro-max",
            "4.0",
            "--pub-macro-target",
            "shaped",
            "--ckpt-dir",
            str(ckpt_base),
        ],
    )
    train_unified.main()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            *base_args,
            "--resume",
            str(ckpt_base / "latest_unified.pt"),
            "--pub-hl-macro-min",
            "-0.25",
            "--pub-hl-macro-max",
            "3.75",
            "--pub-macro-target",
            "true_terminal",
            "--vpub-rel-dv-eps",
            "0.20",
            "--ckpt-dir",
            str(ckpt_routeA),
        ],
    )
    train_unified.main()

    blob_a = torch.load(str(ckpt_routeA / "latest_unified.pt"), map_location="cpu", weights_only=False)
    assert blob_a["step"] == 2
    assert float(blob_a["model_config"]["pub_hl_macro_min"]) == pytest.approx(-0.25)
    assert float(blob_a["model_config"]["pub_hl_macro_max"]) == pytest.approx(3.75)
    assert blob_a["provenance"]["knobs"]["pub_macro_target"] == "true_terminal"
    assert float(blob_a["provenance"]["knobs"]["vpub_rel_dv_eps"]) == pytest.approx(0.20)
    assert np.isfinite(float(blob_a["ema_vmacro_r2"]))

    rows = [json.loads(line) for line in (ckpt_routeA / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    train_rows = [r for r in rows if r.get("event") == "train"]
    assert len(train_rows) == 1
    assert train_rows[0]["factored_cv_alpha"] == pytest.approx(0.0)


def test_routeA15_gae_pub_td_lambda_and_mc_returns() -> None:
    # 1) _compute_pub_td_lambda schedule
    assert _compute_pub_td_lambda(0, is_true_pub_macro=True, td_lambda=0.90, mc_steps=10, warmup_steps=25) == pytest.approx(1.0)
    assert _compute_pub_td_lambda(9, is_true_pub_macro=True, td_lambda=0.90, mc_steps=10, warmup_steps=25) == pytest.approx(1.0)
    assert 0.99 < _compute_pub_td_lambda(10, is_true_pub_macro=True, td_lambda=0.90, mc_steps=10, warmup_steps=25) < 1.0
    assert _compute_pub_td_lambda(35, is_true_pub_macro=True, td_lambda=0.90, mc_steps=10, warmup_steps=25) == pytest.approx(0.90)
    assert _compute_pub_td_lambda(50, is_true_pub_macro=False, td_lambda=0.90, mc_steps=10, warmup_steps=25) == pytest.approx(1.0)

    env = sts.RustFullRunEnv(seed=17, shaping_coef=0.0)
    w_m, p_m, _, _ = env.get_unified_wire(1)
    while env.phase_str() != "BATTLE":
        _, _, m_map, _ = env.get_unified_wire(1)
        env.step_macro(m_map[0])
    w_c, p_c, _, _ = env.get_unified_wire(1)

    ep = {
        "wires": [w_m, w_c, w_m, w_m],
        "privs": [p_m, p_c, p_m, p_m],
        "actions": [0, 0, 0, 0],
        "log_probs": [-0.4, -0.4, -0.4, -0.4],
        "values": [0.9, 0.9, 0.8, 0.7],
        "rewards": [0.255, 0.0, 0.005, 1.0],
        "true_rewards": [0.0, 0.0, 0.0, 1.0],
        "acts": [1, 1, 2, 3],
        "hps": [70.0, 70.0, 65.0, 65.0],
        "max_hps": [80.0, 80.0, 80.0, 80.0],
        "mode": 1,
        "is_win": True,
        "last_battle_won": True,
        "final_hp": 65.0,
        "final_max_hp": 80.0,
        "final_floor": 51.0,
    }
    rcfg = UnifiedRewardConfig(reward_mode="act4_decoupled")
    b_mc = compute_dual_chain_gae(
        [ep],
        reward_cfg=rcfg,
        combat_pub_target="factored_cv",
        pub_macro_target="true_terminal",
        pub_td_lam=1.0,
    )
    np.testing.assert_allclose(b_mc["pub_returns"][[0, 2, 3]], [1.0, 1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(b_mc["pub_mc_returns"][[0, 2, 3]], [1.0, 1.0, 1.0], atol=1e-6)

    ep_td = dict(ep)
    ep_td["pub_macro_values"] = np.array([0.20, 0.40, 0.60], dtype=np.float32)
    b_td = compute_dual_chain_gae(
        [ep_td],
        reward_cfg=rcfg,
        combat_pub_target="factored_cv",
        pub_macro_target="true_terminal",
        pub_td_lam=0.90,
    )
    # pub_mc_returns stays pure MC [1.0, 1.0, 1.0], while pub_returns reflects TD(lambda=0.90) bootstrap
    np.testing.assert_allclose(b_td["pub_mc_returns"][[0, 2, 3]], [1.0, 1.0, 1.0], atol=1e-6)
    assert b_td["pub_returns"][0] < 0.99
    assert not np.allclose(b_td["pub_returns"][[0, 2, 3]], [1.0, 1.0, 1.0])

    # Missing pub_macro_values must raise noisily when pub_td_lam < 1.0
    with pytest.raises(KeyError, match="pub_macro_values"):
        compute_dual_chain_gae(
            [ep],
            reward_cfg=rcfg,
            combat_pub_target="factored_cv",
            pub_macro_target="true_terminal",
            pub_td_lam=0.90,
        )


def test_routeA15_macro_vine_true_pairs_and_combat_fallback_drop() -> None:
    def _mk_wire(dec: int) -> bytes:
        w = np.zeros((1,), dtype=_WIRE_DTYPE)
        w[0]["mode_decision"] = [1, dec]
        w[0]["tok_ints"][0] = [1, 744, 0, 0]
        w[0]["tok_ints"][1] = [2, 0, 0, 0]
        w[0]["tok_ints"][29] = [7, 730, 0, 0]
        w[0]["tok_ints"][30] = [7, 731, 1, 0]
        w[0]["cand_refs"][0] = [0, 29, -1, 730]
        w[0]["cand_refs"][1] = [1, 30, -1, 731]
        w[0]["cand_mask"][0] = 1.0
        w[0]["cand_mask"][1] = 1.0
        return w.tobytes()

    class _MockTrueVineBatch:
        def __init__(self) -> None:
            self._step = 0

        def __len__(self) -> int:
            return 2

        def encode_active(self):
            if self._step > 0:
                return b"", np.zeros((0,), dtype=np.float32), []
            ws = b"".join(_mk_wire(1) for _ in range(4))
            ps = np.zeros((4, PRIV_DIM), dtype=np.float32)
            return ws, ps, [0, 1, 2, 3]

        def step_active(self, _bids, _acts) -> int:
            self._step += 1
            return 0

        def peek_branch_meta(self):
            # branches 0,1 -> gid 0; branches 2,3 -> gid 1
            return [0, 0, 1, 1], [0.005, 0.005, 0.005, 0.005], [False, False, False, False]

        def peek_branch_true_rewards(self):
            return [0.0, 0.0, 0.0, 0.0]

        def encode_bootstrap(self):
            # Branch 0 (gid 0) drops out in mid-combat (dec=0), branch 2 (gid 1) hits macro dec=1 -> gid 0 must drop completely
            b_ws = _mk_wire(0) + _mk_wire(1)
            b_ps = np.zeros((2, PRIV_DIM), dtype=np.float32)
            return b_ws, b_ps, [0, 2], [0, 1], [1, 1]

        def finish_summary(self):
            return [0, 0, 1, 1], [0, 1, 0, 1], [0.2, 0.9, 0.1, 0.8], [False, True, False, True], [False, True, False, True]

        def finish_summary_with_true_rewards(self):
            # Exact Rust tuple order: (gids, cands, cum_rewards, cum_true_rewards, reached_terms, wons)
            return (
                [0, 0, 1, 1],
                [0, 1, 0, 1],
                [0.2, 0.9, 0.1, 0.8],
                [0.0, 1.0, 0.0, 0.5],
                [False, True, False, True],
                [False, True, False, True],
            )

        def clear(self) -> None:
            pass

    cfg = UnifiedV2Config(
        d_model=64,
        n_layers=1,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_factored_combat_critic=True,
        pub_hl_macro_bins=101,
        pub_hl_macro_min=-0.10,
        pub_hl_macro_max=2.90,
        use_pw_mv=False,
    )
    net = build_unified_model(cfg).eval()
    boot_net = build_unified_model(cfg).eval()
    reinit_true_pub_macro_heads(boot_net, prior_v=0.25)

    logits_r = [np.zeros((N_CANDS,), dtype=np.float32), np.zeros((N_CANDS,), dtype=np.float32)]
    true_pair_out: dict[str, np.ndarray] = {}
    stats_out: dict[str, float] = {}
    run_macro_vine_batch(
        _MockTrueVineBatch(),
        net,
        "cpu",
        logits_r,
        use_bf16=False,
        min_spread=0.0,
        true_pair_out=true_pair_out,
        pub_boot_net=boot_net,
        true_pair_margin=0.012,
        stats_out=stats_out,
    )
    # Only gid=1 survives (gid=0 dropped due to branch 0 combat fallback): 1 pair, dq = 0.50 - 0.25 = 0.25
    assert true_pair_out["wires_a"].shape == (1, UNIFIED_WIRE_BYTES)
    assert true_pair_out["wires_b"].shape == (1, UNIFIED_WIRE_BYTES)
    assert stats_out["true_vine_pairs_kept"] == pytest.approx(1.0)
    assert abs(float(true_pair_out["dq"][0])) == pytest.approx(0.25, abs=0.03)

    # Real RustMacroVineBatch end-to-end smoke with peek_branch_true_rewards & finish_summary_with_true_rewards
    vec = sts.RustVecUnifiedEnv(k_envs=4, base_seed=6091, scaffold_keys=0, ascension_level=10)
    vb_real = sts.RustMacroVineBatch(floor_bonus=0.005, act_clear_bonus=0.25, win_reward=1.0, reward_mode="act4_decoupled", max_steps=8)
    for _ in range(30):
        wb, _, dts, ms, *_ = vec.encode_batch(None)
        arr = sts_arr = __import__("slay_next.training.unified_ppo", fromlist=["decode_wire_contiguous"]).decode_wire_contiguous(wb, 4, copy=True)
        found = [i for i in range(4) if int(ms[i]) == 1 and int(dts[i]) not in (0, 8) and int((arr["cand_mask"][i] >= 0.5).sum()) >= 2]
        if found:
            vb_real.spawn_from_vec(vec, [found[0]], [777], 2, False, False)
            break
        vec.step_batch([int(np.flatnonzero(sts_arr["cand_mask"][i] >= 0.5)[0]) for i in range(4)])
    assert len(vb_real) == 1
    tp_real: dict[str, np.ndarray] = {}
    st_real: dict[str, float] = {}
    run_macro_vine_batch(
        vb_real,
        net,
        "cpu",
        [np.zeros((N_CANDS,), dtype=np.float32)],
        use_bf16=False,
        min_spread=0.0,
        true_pair_out=tp_real,
        pub_boot_net=boot_net,
        true_pair_margin=0.0,
        stats_out=st_real,
    )
    assert "true_vine_pairs_kept" in st_real


def test_routeA15_101bin_resume_reinit_ppo_grads_and_onnx(tmp_path: Path) -> None:
    cfg51 = UnifiedV2Config(
        d_model=64,
        n_layers=1,
        n_heads=2,
        d_ff=128,
        use_sdpa=False,
        hl_mode="calibrated",
        pub_value_mode="blend",
        use_factored_combat_critic=True,
        pub_hl_macro_min=0.0,
        pub_hl_macro_max=4.0,
        use_pw_mv=False,
    )
    net51 = build_unified_model(cfg51)
    opt51 = HybridMuonAdam(net51, adam_lr=1e-4, muon_lr=1e-4, min_dim=32)
    ema51 = EMAModel(net51, decay=0.95)
    # Populate Adam/Muon buffers with 1 dummy step using real encoded macro wires
    env = sts.RustFullRunEnv(seed=29, shaping_coef=0.0)
    w_m, p_m, _, _ = env.get_unified_wire(1)
    from slay_next.training.unified_ppo import decode_wire_contiguous

    w_16 = np.frombuffer(b"".join([w_m] * 16), dtype=np.uint8).reshape(16, UNIFIED_WIRE_BYTES).copy()
    p_16 = np.asarray([p_m] * 16, dtype=np.float32)
    batch_fake = dict(decode_wire_contiguous(w_16, 16, privs=p_16, copy=True, int32_indices=False))
    batch_fake["actions"] = np.zeros((16,), dtype=np.int64)
    batch_fake["old_log_probs"] = np.full((16,), -0.5, dtype=np.float32)
    batch_fake["advantages"] = np.zeros((16,), dtype=np.float32)
    batch_fake["returns"] = np.full((16,), 0.45, dtype=np.float32)
    batch_fake["pub_returns"] = np.full((16,), 0.45, dtype=np.float32)
    batch_fake["aux_targets"] = np.zeros((16, 2), dtype=np.float32)
    batch_fake["fh_targets"] = np.zeros((16, 4), dtype=np.float32)
    batch_fake["factored_targets"] = np.zeros((16, 3), dtype=np.float32)
    batch_fake["has_factored"] = np.zeros((16,), dtype=np.float32)
    update_unified_ppo(net51, opt51, batch_fake, device=torch.device("cpu"), minibatch=16, grad_accum=1, epochs=1, use_bf16=False)
    ema51.update(net51)

    sd51 = net51.state_dict()
    opt51_sd = opt51.state_dict()
    ema51_sd = ema51.cpu_state_dict()

    # Resolve 51 -> 101 bin config on resume & infer from state_dict afterwards
    cfg101 = resolve_resume_model_config(
        cfg51.to_dict(),
        eff_use_sdpa=False,
        eff_hl_mode="calibrated",
        eff_pub_value_mode="blend",
        eff_pub_hl_c_max=None,
        use_factored_macro_critic=True,
        use_synergy_attn=False,
        synergy_scope="all",
        use_factored_combat_critic=True,
        pub_hl_macro_min=-0.10,
        pub_hl_macro_max=2.90,
        pub_hl_macro_bins=101,
        state_dict=sd51,
    )
    assert cfg101.hl_bins == 51
    assert cfg101.pub_hl_macro_bins == 101
    assert float(cfg101.pub_hl_macro_min) == pytest.approx(-0.10)
    assert float(cfg101.pub_hl_macro_max) == pytest.approx(2.90)

    net101 = build_unified_model(cfg101)
    load_unified_state_dict_compat(net101, sd51)
    assert torch.allclose(net101.pub_value_hl_macro.proj[0].weight, net51.pub_value_hl_macro.proj[0].weight)
    opt101 = HybridMuonAdam(
        net101,
        adam_lr=1e-4,
        muon_lr=1e-4,
        min_dim=32,
        head_lr_scale_prefixes=("pub_value_mlp_macro.", "pub_value_hl_macro."),
        head_lr_scale=10.0,
    )
    opt101.load_state_dict(opt51_sd)
    adam_lrs_101 = sorted({round(float(g["lr"]), 8) for g in opt101.param_groups if g.get("role") == "adam"})
    assert adam_lrs_101 == [pytest.approx(1e-4), pytest.approx(1e-3)]
    ema101 = EMAModel(net101, decay=0.95)
    ema101.load_state_dict(ema51_sd)
    assert torch.allclose(
        ema101.shadow["pub_value_hl_macro.proj.0.weight"],
        ema51.shadow["pub_value_hl_macro.proj.0.weight"],
    )

    reinit_pfxs = reinit_true_pub_macro_heads(net101, prior_v=0.30)
    assert set(reinit_pfxs) == {"pub_value_mlp_macro.", "pub_value_hl_macro."}
    assert float(net101.pub_value_hl_macro.proj[-1].bias.abs().max().item()) < 5.0
    ce_at_zero = float(
        net101.pub_value_hl_macro.loss(
            net101.pub_value_hl_macro.proj[-1].bias.unsqueeze(0),
            torch.tensor([0.0]),
        ).item()
    )
    assert ce_at_zero < 4.0
    opt101.reset_params_by_prefix(reinit_pfxs)
    for n_p, p_t in net101.named_parameters():
        if any(n_p.startswith(pfx) for pfx in reinit_pfxs):
            assert p_t not in opt101.adam.state
            assert p_t not in opt101.muon.buf

    # Check config_from_dict automatically recovers pub_hl_macro_bins=101 from state_dict
    cfg_recovered = config_from_dict(cfg51.to_dict(), state_dict=net101.state_dict())
    assert cfg_recovered.pub_hl_macro_bins == 101

    # Check neutral prior 0.30 output on macro frames
    w_cat = np.stack([np.frombuffer(w_m, dtype=np.uint8), np.frombuffer(w_m, dtype=np.uint8)], axis=0)
    arr_chk = decode_wire_contiguous(w_cat, 2, copy=True)
    arr_chk[__import__("slay_next.models.v2.jagged", fromlist=["V2_COUNTS_KEY"]).V2_COUNTS_KEY] = __import__(
        "slay_next.models.v2.jagged", fromlist=["compute_v2_counts_np"]
    ).compute_v2_counts_np(arr_chk)
    t_chk = {k: torch.from_numpy(v) for k, v in arr_chk.items() if k != "priv_feats"}
    with torch.no_grad():
        o_chk = net101(t_chk, hl_detach=True, use_priv=False, compute_aux=False, compute_pub_hl=True)
        assert float(o_chk["v_pub_scalar"][0].item()) == pytest.approx(0.30, abs=0.01)
        assert float(o_chk["v_pub"][0].item()) == pytest.approx(0.30, abs=0.02)

    # Check update_unified_ppo true_pair_batch flows gradients to BOTH pub_value_hl_macro and pub_value_mlp_macro
    _, _, m_acts, _ = env.get_unified_wire(1)
    env.step_macro(m_acts[0])
    w_m2, _, _, _ = env.get_unified_wire(1)
    w_cat_b = np.stack([np.frombuffer(w_m2, dtype=np.uint8), np.frombuffer(w_m2, dtype=np.uint8)], axis=0)
    true_pair_batch = {
        "wires_a": w_cat,
        "wires_b": w_cat_b,
        "dq": np.array([0.22, -0.18], dtype=np.float32),
    }
    w101_before = {
        "hl": net101.pub_value_hl_macro.proj[-1].weight.detach().clone(),
        "mlp": net101.pub_value_mlp_macro[-1].weight.detach().clone(),
    }
    batch_fake["pub_mc_returns"] = np.full((16,), 0.40, dtype=np.float32)
    stats = update_unified_ppo(
        net101,
        opt101,
        batch_fake,
        device=torch.device("cpu"),
        minibatch=16,
        grad_accum=1,
        epochs=1,
        use_bf16=False,
        true_pair_batch=true_pair_batch,
        true_pair_coef=1.0,
        true_pair_weight_scale=0.08,
    )
    assert stats["true_vine_pairs_kept"] == pytest.approx(2.0)
    assert float(stats["true_vine_pair_loss"]) > 0.0
    assert np.isfinite(float(stats["v_macro_mc_rmse"])) and float(stats["v_macro_mc_rmse"]) > 0.0
    assert (net101.pub_value_hl_macro.proj[-1].weight.detach() - w101_before["hl"]).abs().max().item() > 1e-7
    assert (net101.pub_value_mlp_macro[-1].weight.detach() - w101_before["mlp"]).abs().max().item() > 1e-7

    # ONNX contract check with 101-bin V_pub head (13 public inputs, 0 priv)
    onnx_path = tmp_path / "unified_101bin.onnx"
    export_unified_onnx(net101.eval(), onnx_path, opset=17)
    n_inputs = check_unified_onnx_contract(onnx_path)
    assert n_inputs == len(UNIFIED_PUBLIC_INPUT_SPECS) == 13
    assert net101.pub_value_hl_macro.num_bins == 101
