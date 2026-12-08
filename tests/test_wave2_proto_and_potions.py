"""Wave 2 (Epoch 12) unit & parity tests: Multi-Prototype Synergy Pool, ONNX contract, and tactical_res GAE."""
from __future__ import annotations

import os
import tempfile
import numpy as np
import pytest
import torch

from scripts.check_onnx_contract import check_unified_onnx_contract
from slay_next.engine_version import SIM_VERSION, SUPERSEDED_EPOCHS
from slay_next.export.export_onnx import export_unified_onnx
from slay_next.models.unified_net import (
    UnifiedConfig,
    UnifiedNet,
    load_unified_state_dict_compat,
)
from slay_next.training.muon import HybridMuonAdam, select_muon_params
from slay_next.training.train_unified import resolve_resume_model_config
from slay_next.training.unified_ppo import (
    UNIFIED_WIRE_BYTES,
    _WIRE_DTYPE,
    compute_dual_chain_gae,
)


def _make_dummy_batch(B: int = 8, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(202612)
    tok_ints = np.zeros((B, 36, 4), dtype=np.int64)
    tok_feats = np.zeros((B, 36, 32), dtype=np.float32)
    pool_ids = np.zeros((B, 5, 48), dtype=np.int64)
    pool_feats = np.zeros((B, 5, 48, 4), dtype=np.float32)
    pool_counts = np.zeros((B, 5), dtype=np.float32)
    cand_refs = np.full((B, 76, 4), -1, dtype=np.int64)
    cand_feats = np.zeros((B, 76, 16), dtype=np.float32)
    cand_mask = np.zeros((B, 76), dtype=np.float32)
    mode = np.ones((B,), dtype=np.int64)
    dec = np.array([0 if i % 2 == 0 else (3 if i % 4 == 1 else 9) for i in range(B)], dtype=np.int64)

    for b in range(B):
        tok_ints[b, 0] = [1, 744, 0, 0]
        tok_ints[b, 1] = [2, 0, 0, 0]
        tok_feats[b, 0, 0] = 0.8
        # Populate 16 core options on Shop/DeckSelect macro frames, hand+monster on combat
        if dec[b] == 0:
            for h in range(5):
                tok_ints[b, 2 + h] = [3, 1 + h, h, 0]
            tok_ints[b, 12] = [4, 400, 0, 1]
            for c in range(6):
                cand_mask[b, c] = 1.0
                cand_refs[b, c] = [c, 2 + min(c, 4), 12, 1 + c]
            cand_mask[b, 75] = 1.0
            cand_refs[b, 75] = [75, -1, -1, 760]
        else:
            for i in range(12):
                slot = 29 + i if i < 7 else 2 + (i - 7)
                tok_ints[b, slot] = [7, 10 + i, i, i % 2]
                tok_feats[b, slot, 0] = 0.2 * (i + 1) / 12.0
                cand_mask[b, i] = 1.0
                cand_refs[b, i] = [i, slot, -1, 10 + i]
                cand_feats[b, i, 0] = 0.1 * i
        # Leave b == B - 1 with empty deck/relic pools to verify empty-pool zero handling
        if b < B - 1:
            n_deck = 6 + (b % 5) * 3
            n_rel = 2 + (b % 4)
            pool_ids[b, 3, :n_deck] = rng.integers(1, 200, size=n_deck)
            pool_feats[b, 3, :n_deck, :] = rng.random((n_deck, 4)).astype(np.float32)
            pool_counts[b, 3] = float(n_deck)
            pool_ids[b, 4, :n_rel] = rng.integers(480, 560, size=n_rel)
            pool_feats[b, 4, :n_rel, :] = rng.random((n_rel, 4)).astype(np.float32)
            pool_counts[b, 4] = float(n_rel)
            pool_ids[b, 0, :4] = rng.integers(1, 50, size=4)
            pool_counts[b, 0] = 4.0

    dev = torch.device(device)
    return {
        "tok_ints": torch.from_numpy(tok_ints).to(dev),
        "tok_feats": torch.from_numpy(tok_feats).to(dev),
        "pool_ids": torch.from_numpy(pool_ids).to(dev),
        "pool_feats": torch.from_numpy(pool_feats).to(dev),
        "pool_counts": torch.from_numpy(pool_counts).to(dev),
        "cand_refs": torch.from_numpy(cand_refs).to(dev),
        "cand_feats": torch.from_numpy(cand_feats).to(dev),
        "cand_mask": torch.from_numpy(cand_mask).to(dev),
        "mode": torch.from_numpy(mode).to(dev),
        "decision_type": torch.from_numpy(dec).to(dev),
        "pw_ints": torch.zeros((B, 32, 2), dtype=torch.int64, device=dev),
        "pw_feats": torch.zeros((B, 32, 4), dtype=torch.float32, device=dev),
        "mv_ints": torch.zeros((B, 16, 2), dtype=torch.int64, device=dev),
        "mv_feats": torch.zeros((B, 16, 8), dtype=torch.float32, device=dev),
        "priv_feats": torch.zeros((B, 48), dtype=torch.float32, device=dev),
    }


def test_epoch12_sim_version_and_proto_zero_drift_warmstart() -> None:
    assert SIM_VERSION == "epoch16-fidelity-flywheel"
    assert "epoch11-ascension-fidelity" in SUPERSEDED_EPOCHS
    assert "epoch12-arch-and-potions" in SUPERSEDED_EPOCHS
    assert "epoch12b-preview-fixes" in SUPERSEDED_EPOCHS
    assert "epoch13-powers-and-moves" in SUPERSEDED_EPOCHS
    assert "epoch14-ironclad-content-parity" in SUPERSEDED_EPOCHS
    assert "epoch15-shop-purge-parity" in SUPERSEDED_EPOCHS

    torch.manual_seed(7)
    base_cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=2, d_ff=128, hl_mode="off", use_proto_pool=False)
    base_net = UnifiedNet(base_cfg).eval()

    proto_cfg = resolve_resume_model_config(
        base_cfg.to_dict(),
        eff_use_sdpa=False,
        eff_hl_mode="off",
        eff_pub_value_mode="mse",
        eff_pub_hl_c_max=None,
        use_factored_macro_critic=False,
        use_synergy_attn=False,
        synergy_scope=None,
        use_proto_pool=True,
    )
    assert proto_cfg.use_proto_pool is True and proto_cfg.use_synergy_attn is False
    proto_net = UnifiedNet(proto_cfg).eval()
    notes = load_unified_state_dict_compat(proto_net, base_net.state_dict())
    assert any("proto_deck_out" in n for n in notes)

    batch = _make_dummy_batch(B=8)
    with torch.inference_mode():
        o_base = base_net(batch, use_priv=False, compute_aux=False)
        o_proto = proto_net(batch, use_priv=False, compute_aux=False)
    assert float((o_base["logits"] - o_proto["logits"]).abs().max()) == 0.0
    assert float((o_base["v_pub"] - o_proto["v_pub"]).abs().max()) == 0.0

    # Zero-init output gates are placed on Adam (not Muon) for gentle warmstart
    muon_names = {n for n, _, _ in select_muon_params(proto_net, min_dim=64)}
    assert "proto_deck_out.1.weight" not in muon_names
    assert "proto_relic_out.1.weight" not in muon_names
    assert "proto_syn_out.weight" not in muon_names


def test_proto_pool_dense_packed_jagged_and_onnx_parity() -> None:
    torch.manual_seed(11)
    cfg = UnifiedConfig(
        d_model=64,
        n_heads=2,
        n_layers=2,
        d_ff=128,
        hl_mode="off",
        use_sdpa=True,
        use_proto_pool=True,
    )
    net = UnifiedNet(cfg).eval()
    # Non-zero gate weights so the prototype path genuinely affects logits & values
    with torch.no_grad():
        net.proto_deck_out[1].weight.normal_(0.0, 0.05)
        net.proto_relic_out[1].weight.normal_(0.0, 0.05)
        net.proto_syn_out.weight.normal_(0.0, 0.15)

    batch = _make_dummy_batch(B=8)
    with torch.inference_mode():
        out_packed = net._forward_packed_path(batch, use_priv=False, compute_aux=False, use_jagged=False)
        out_dense = net.forward_static_infer(batch, use_priv=False)
    d_logits = float((out_packed["logits"] - out_dense["logits"]).abs().max())
    d_val = float((out_packed["v_pub"] - out_dense["v_pub"]).abs().max())
    assert d_logits < 1e-4, f"packed vs dense logits mismatch: {d_logits}"
    assert d_val < 1e-4, f"packed vs dense v_pub mismatch: {d_val}"

    # Verify macro synergy residual leaves combat frames untouched while changing macro logits
    with torch.no_grad():
        saved_syn = net.proto_syn_out.weight.clone()
        net.proto_syn_out.weight.zero_()
        out_no_syn = net._forward_packed_path(batch, use_priv=False, compute_aux=False, use_jagged=False)
        net.proto_syn_out.weight.copy_(saved_syn)
    combat_rows = batch["decision_type"] == 0
    macro_rows = batch["decision_type"] != 0
    assert float((out_packed["logits"][combat_rows] - out_no_syn["logits"][combat_rows]).abs().max()) == 0.0
    assert float((out_packed["logits"][macro_rows] - out_no_syn["logits"][macro_rows]).abs().max()) > 1e-4

    # Verify ONNX opset-17 export & strict 9 public / 0 priv contract
    with tempfile.TemporaryDirectory() as td:
        onnx_path = os.path.join(td, "proto_unified.onnx")
        export_unified_onnx(net, onnx_path, opset=17)
        check_unified_onnx_contract(onnx_path)
        import onnxruntime as ort

        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        md = torch.stack([batch["mode"], batch["decision_type"]], dim=-1).numpy().astype(np.int64)
        ort_logits, ort_val = sess.run(
            None,
            {
                "tok_ints": batch["tok_ints"].numpy().astype(np.int64),
                "tok_feats": batch["tok_feats"].numpy().astype(np.float32),
                "pool_ids": batch["pool_ids"].numpy().astype(np.int64),
                "pool_feats": batch["pool_feats"].numpy().astype(np.float32),
                "pool_counts": batch["pool_counts"].numpy().astype(np.float32),
                "cand_refs": batch["cand_refs"].numpy().astype(np.int64),
                "cand_feats": batch["cand_feats"].numpy().astype(np.float32),
                "cand_mask": batch["cand_mask"].numpy().astype(np.float32),
                "mode_decision": md,
                "pw_ints": batch["pw_ints"].numpy().astype(np.int64),
                "pw_feats": batch["pw_feats"].numpy().astype(np.float32),
                "mv_ints": batch["mv_ints"].numpy().astype(np.int64),
                "mv_feats": batch["mv_feats"].numpy().astype(np.float32),
            },
        )
        assert float(np.max(np.abs(ort_logits - out_dense["logits"].numpy()))) < 1e-4
        assert float(np.max(np.abs(ort_val.reshape(-1) - out_dense["v_pub"].numpy()))) < 1e-4

    if torch.cuda.is_available():
        net_cu = net.to("cuda").eval()
        batch_cu = _make_dummy_batch(B=8, device="cuda")
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_jag = net_cu._forward_packed_path(batch_cu, use_priv=False, compute_aux=False, use_jagged=True)
            o_pk = net_cu._forward_packed_path(batch_cu, use_priv=False, compute_aux=False, use_jagged=False)
        assert float((o_jag["logits"].float() - o_pk["logits"].float()).abs().max()) < 2e-2
        assert float((o_jag["v_pub"].float() - o_pk["v_pub"].float()).abs().max()) < 2e-2


def test_proto_pool_gradients_wake_all_parameters() -> None:
    torch.manual_seed(13)
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off", use_proto_pool=True)
    net = UnifiedNet(cfg).train()
    opt = HybridMuonAdam(net, adam_lr=1e-2, muon_lr=1e-2, min_dim=64)
    batch = _make_dummy_batch(B=8)

    # Step 1 wakes zero-init output gates; Step 2 propagates into proto_k / proto_q_* / proto_syn_p / proto_syn_c
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = net(batch, use_priv=True, compute_aux=False)
        valid_logits = out["logits"].masked_fill(batch["cand_mask"] < 0.5, 0.0)
        loss = (valid_logits ** 2).mean() + (out["v_pub"] ** 2).mean()
        loss.backward()
        opt.step()

    for name in (
        "proto_k.weight",
        "proto_q_deck",
        "proto_q_relic",
        "proto_deck_out.1.weight",
        "proto_relic_out.1.weight",
        "proto_syn_p.weight",
        "proto_syn_c.weight",
        "proto_syn_out.weight",
    ):
        p = dict(net.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max()) > 0.0, f"Dead gradient on {name}"


def test_tactical_res_pub_target_alignment() -> None:
    # Build a synthetic 2-step combat span + 1 macro step where player loses Fairy on step 0,
    # kills with upgraded Feed+ on step 1 (cand_refs[0, 3] == 58, slot 2 upgraded=1 -> +4 Max HP),
    # and ALSO gets a post-combat FruitJuice drop (+5 Max HP -> 89 total) that must NOT leak into combat target!
    w = np.zeros((3,), dtype=_WIRE_DTYPE)
    # Step 0 (combat start): Normal monster (tier=0), max_hp=80, Fairy (pidx=23) in slot 0, Fire (pidx=3) in slot 1
    w[0]["mode_decision"] = [1, 0]
    w[0]["tok_feats"][0, 2] = 80.0 / 120.0
    w[0]["tok_ints"][12] = [4, 400, 0, 0]
    w[0]["tok_ints"][17] = [5, 440 + 23, 0, 0]
    w[0]["tok_ints"][18] = [5, 440 + 3, 1, 0]
    w[0]["cand_mask"][0] = 1.0
    # Step 1 (combat end): Fairy already gone, Fire drunk earlier (gone), kills with upgraded Feed+ (action 0)
    w[1]["mode_decision"] = [1, 0]
    w[1]["tok_feats"][0, 2] = 80.0 / 120.0
    w[1]["tok_ints"][2] = [3, 58, 0, 1]  # Feed+ in hand slot 0 (core slot 2)
    w[1]["tok_ints"][12] = [4, 400, 0, 0]
    w[1]["cand_refs"][0] = [0, 2, 12, 58]
    w[1]["cand_mask"][0] = 1.0
    # Step 2 (post-fight macro): HP 89/89 (+4 from Feed+, +5 from post-combat RNG FruitJuice drop!)
    w[2]["mode_decision"] = [1, 5]
    w[2]["tok_feats"][0, 2] = 89.0 / 120.0
    w[2]["cand_mask"][0] = 1.0

    ep = {
        "wires": np.frombuffer(w.tobytes(), dtype=np.uint8).reshape(3, UNIFIED_WIRE_BYTES),
        "privs": np.zeros((3, 48), dtype=np.float32),
        "actions": np.array([0, 0, 0], dtype=np.int64),
        "log_probs": np.zeros(3, dtype=np.float32),
        "values": np.array([0.5, 0.5, 1.0], dtype=np.float32),
        "rewards": np.array([0.0, 0.005, 0.0], dtype=np.float32),
        "acts": np.array([1, 1, 1], dtype=np.int32),
        "floors": np.array([3.0, 3.0, 3.0], dtype=np.float32),
        "hps": np.array([80.0, 80.0, 89.0], dtype=np.float32),
        "max_hps": np.array([80.0, 80.0, 89.0], dtype=np.float32),
        "mode": 1,
        "is_win": False,
        "final_hp": 89.0,
        "final_max_hp": 89.0,
        "final_floor": 3.0,
    }
    b_tac = compute_dual_chain_gae([ep], combat_pub_target="tactical")
    b_res = compute_dual_chain_gae([ep], combat_pub_target="tactical_res", combat_res_scale=0.5)
    # Base tactical = 1.0 + 0.25 * 1.0 = 1.25
    assert np.isclose(b_tac["pub_returns"][0], 1.25, atol=1e-5)
    # Res delta: lost Fairy (-0.160) + lost Fire (-0.040) = -0.200; ONLY Feed+ (+4 -> +0.048), NOT post-fight FruitJuice!
    # Net = (-0.200 + 0.048) * 0.5 = -0.076 -> 1.174
    assert np.isclose(b_res["pub_returns"][0], 1.174, atol=1e-4)
    assert np.isclose(b_res["pub_returns"][1], 1.174, atol=1e-4)


def test_tactical_res_audit_regressions_c1_h1_h3() -> None:
    # C1: Act-3 Boss at floor 50 with all 3 keys (`tok_feats[0, 31] == 1.0`, `gf[29]=gf[30]=0`) is NOT final boss!
    # Also H3: terminal-turn Fairy pop is detected via post-fight macro record (`wire_recs[e]`).
    def _make_boss_ep(key_frac: float, end_dec: int = 0, last_act: int = 75, fairy_pop_terminal: bool = False) -> dict:
        w = np.zeros((2,), dtype=_WIRE_DTYPE)
        w[0]["mode_decision"] = [1, end_dec]
        w[0]["tok_feats"][0, 2] = 80.0 / 120.0
        w[0]["tok_feats"][0, 31] = key_frac
        w[0]["tok_ints"][12] = [4, 420, 0, 2]  # Boss tier=2
        w[0]["tok_ints"][17] = [5, 440 + 23, 0, 0]  # Fairy slot 0
        w[0]["tok_ints"][18] = [5, 440 + 3, 1, 0]  # Fire slot 1
        w[0]["cand_mask"][0] = 1.0
        # Post-fight macro frame
        w[1]["mode_decision"] = [1, 5]
        w[1]["tok_feats"][0, 2] = 85.0 / 120.0  # post-combat RNG FruitJuice (+5 Max HP) must NOT leak!
        if not fairy_pop_terminal:
            w[1]["tok_ints"][17] = [5, 440 + 23, 0, 0]
        w[1]["tok_ints"][18] = [5, 440 + 3, 1, 0]
        w[1]["cand_mask"][0] = 1.0
        return {
            "wires": np.frombuffer(w.tobytes(), dtype=np.uint8).reshape(2, UNIFIED_WIRE_BYTES),
            "privs": np.zeros((2, 48), dtype=np.float32),
            "actions": np.array([last_act, 0], dtype=np.int64),
            "log_probs": np.zeros(2, dtype=np.float32),
            "values": np.array([1.0, 1.5], dtype=np.float32),
            "rewards": np.array([0.05, 0.0], dtype=np.float32),
            "acts": np.array([3, 3], dtype=np.int32),
            "floors": np.array([50.0, 50.0], dtype=np.float32),
            "hps": np.array([80.0, 85.0], dtype=np.float32),
            "max_hps": np.array([80.0, 85.0], dtype=np.float32),
            "mode": 1,
            "is_win": False,
            "final_hp": 85.0,
            "final_max_hp": 85.0,
            "final_floor": 50.0,
        }

    # Act-3 Boss with 2/3 keys -> true final boss on A0 -> res_delta strictly 0.0 (pub_return = 1.25)
    b_final = compute_dual_chain_gae(
        [_make_boss_ep(2.0 / 3.0, fairy_pop_terminal=True)],
        combat_pub_target="tactical_res",
        combat_res_scale=0.5,
    )
    assert np.isclose(b_final["pub_returns"][0], 1.25, atol=1e-5)

    # Act-3 Boss with 3/3 keys (`gf[31] == 1.0`) AND terminal-turn Fairy pop -> NOT final boss!
    # Fairy lost (-0.160), post-combat FruitJuice +5 MaxHP ignored (0.0) -> 1.25 - 0.08 = 1.17
    b_3key = compute_dual_chain_gae(
        [_make_boss_ep(1.0, fairy_pop_terminal=True)],
        combat_pub_target="tactical_res",
        combat_res_scale=0.5,
    )
    assert np.isclose(b_3key["pub_returns"][0], 1.17, atol=1e-4)

    # H3: DEC_COMBAT_SELECT (8) with last_action=55 must NOT falsely mark potion slot 1 as consumed!
    b_sel = compute_dual_chain_gae(
        [_make_boss_ep(1.0, end_dec=8, last_act=55, fairy_pop_terminal=False)],
        combat_pub_target="tactical_res",
        combat_res_scale=0.5,
    )
    assert np.isclose(b_sel["pub_returns"][0], 1.25, atol=1e-5)


def test_proto_pool_grow_width_and_muon_resume_preservation() -> None:
    from tools.grow_model import grow_width

    torch.manual_seed(19)
    cfg_small = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off", use_proto_pool=True)
    net_small = UnifiedNet(cfg_small).eval()
    with torch.no_grad():
        net_small.proto_deck_out[1].weight.normal_(0.0, 0.05)
        net_small.proto_relic_out[1].weight.normal_(0.0, 0.05)
        net_small.proto_syn_out.weight.normal_(0.0, 0.15)
    net_grown = grow_width(net_small, d_new=128, n_heads_new=4, d_ff_new=256).eval()
    batch = _make_dummy_batch(B=6)
    with torch.inference_mode():
        o1 = net_small(batch, use_priv=False, compute_aux=False)
        o2 = net_grown(batch, use_priv=False, compute_aux=False)
    assert float((o1["logits"] - o2["logits"]).abs().max()) < 1e-4
    assert float((o1["v_pub"] - o2["v_pub"]).abs().max()) < 1e-4

    # M4: HybridMuonAdam preserves Muon momentum when resuming base ckpt with newly enabled --use-proto-pool
    base_net = UnifiedNet(UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, hl_mode="off", use_proto_pool=False))
    base_opt = HybridMuonAdam(base_net, adam_lr=1e-3, muon_lr=1e-3, min_dim=64)
    out_b = base_net(batch, use_priv=True, compute_aux=False)
    (out_b["logits"].sum() + out_b["v_pub"].sum()).backward()
    base_opt.step()
    base_sd = base_opt.state_dict()
    base_muon_buf = base_sd["muon"]["buf"]
    assert len(base_muon_buf) > 0

    proto_net = UnifiedNet(cfg_small)
    proto_opt = HybridMuonAdam(proto_net, adam_lr=1e-3, muon_lr=1e-3, min_dim=64)
    proto_opt.load_state_dict(base_sd)
    loaded_muon_buf = proto_opt.state_dict()["muon"]["buf"]
    assert len(loaded_muon_buf) >= len(base_muon_buf)
    for k, v in base_muon_buf.items():
        assert torch.allclose(loaded_muon_buf[k], v)

    # M2: Mutually exclusive flags rejected cleanly
    with pytest.raises(ValueError):
        resolve_resume_model_config(
            {},
            eff_use_sdpa=False,
            eff_hl_mode="off",
            eff_pub_value_mode="mse",
            eff_pub_hl_c_max=None,
            use_factored_macro_critic=False,
            use_synergy_attn=True,
            synergy_scope=None,
            use_proto_pool=True,
        )
    cfg_syn = resolve_resume_model_config(
        {"use_proto_pool": True},
        eff_use_sdpa=False,
        eff_hl_mode="off",
        eff_pub_value_mode="mse",
        eff_pub_hl_c_max=None,
        use_factored_macro_critic=False,
        use_synergy_attn=True,
        synergy_scope=None,
        use_proto_pool=False,
    )
    assert cfg_syn.use_synergy_attn is True and cfg_syn.use_proto_pool is False
