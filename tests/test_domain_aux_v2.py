"""Test suite for Wave 2 Pure-PyTorch Zero-Init `SlayDomainAuxV2` in `UnifiedNetV2`."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_onnx_contract import check_unified_onnx_contract  # noqa: E402
from slay_next.export.export_onnx import UNIFIED_INPUT_NAMES, export_unified_onnx  # noqa: E402
from slay_next.models._schema_constants import (  # noqa: E402
    CANONICAL_POWERS,
    CANONICAL_RELICS,
    UNIFIED_CARD_BASE,
    UNIFIED_POWER_BASE,
    UNIFIED_RELIC_BASE,
)
from slay_next.models.factory import build_unified_model, config_from_dict  # noqa: E402
from slay_next.models.v1 import load_unified_state_dict_compat  # noqa: E402
from slay_next.models.v2 import SlayDomainAuxV2, UnifiedNetV2, UnifiedV2Config  # noqa: E402
from slay_next.models.v2.domain_aux import _hypergeom_p0_8  # noqa: E402
from slay_next.training.muon import select_muon_params  # noqa: E402
from tests.test_unified_net_v2 import _make_rich_batch, _make_v2_cfg, _wake_residual_gates  # noqa: E402


def _wake_domain_aux_gates(net: UnifiedNetV2, std: float = 0.05) -> None:
    """Perturb zero-init final projections of `domain_aux` so all sub-blocks actively contribute."""
    dom = net.encoder.domain_aux
    assert dom is not None
    with torch.no_grad():
        for name, p in dom.named_parameters():
            if name.endswith(".weight") and float(p.abs().max().item()) == 0.0:
                p.normal_(0.0, std)


def _make_domain_cfg(*, d_model: int = 64, use_domain_aux: bool = True) -> UnifiedV2Config:
    cfg = _make_v2_cfg(d_model=d_model, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False)
    return UnifiedV2Config(**{**cfg.to_dict(), "use_domain_aux": use_domain_aux})


def test_schema_resolution_and_fail_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    dom = SlayDomainAuxV2(d_model=64)
    # Persistent state_dict contains ONLY learnable parameters (buffers are persistent=False)
    assert len(dom.state_dict()) > 0
    for k in dom.state_dict().keys():
        assert "tbl" not in k
    assert dom.card_cat_tbl.shape == (1024, 5)
    assert dom.is_duration_power_tbl.shape == (1024, 1)
    # Duration table must mark vulnerable (duration) and NOT mark minion (boolean)
    vuln_vid = UNIFIED_POWER_BASE + CANONICAL_POWERS.index("vulnerable")
    minion_vid = UNIFIED_POWER_BASE + CANONICAL_POWERS.index("minion")
    assert float(dom.is_duration_power_tbl[vuln_vid, 0]) == 1.0
    assert float(dom.is_duration_power_tbl[minion_vid, 0]) == 0.0

    # Fail-fast when schema is missing
    import slay_next.models.v2.domain_aux as da_mod

    monkeypatch.setattr(da_mod, "Path", lambda *_a, **_kw: Path("a/b/c/d/nonexistent_schema_path_xyz"))
    with pytest.raises(RuntimeError, match="missing unified schema"):
        SlayDomainAuxV2(d_model=64)


def test_step0_zero_drift_from_base_ckpt_and_step1_nonzero_grads() -> None:
    torch.manual_seed(123)
    cfg_base = _make_domain_cfg(d_model=64, use_domain_aux=False)
    cfg_dom = _make_domain_cfg(d_model=64, use_domain_aux=True)

    net_base = build_unified_model(cfg_base).eval()
    net_dom = build_unified_model(cfg_dom).eval()
    notes = load_unified_state_dict_compat(net_dom, net_base.state_dict())
    assert any("encoder.domain_aux." in n for n in notes)

    batch = _make_rich_batch(6, decision_types=[0, 1, 2, 3, 5, 8], seed=42)
    # Ensure at least one tracked relic & card trigger is present so Step-1 weight grads are non-zero
    batch["pool_ids"][0, 4, 0] = UNIFIED_RELIC_BASE + CANONICAL_RELICS.index("pennib")
    batch["pool_feats"][0, 4, 0, 0] = 0.9
    batch["pool_ids"][1, 4, 0] = UNIFIED_RELIC_BASE + CANONICAL_RELICS.index("deadbranch")
    batch["tok_ints"][0, 2, 0] = 3
    batch["tok_ints"][0, 2, 1] = UNIFIED_CARD_BASE + 57  # Feed/Whirlwind/etc.
    with torch.inference_mode():
        out_base = net_base(batch, hl_detach=True, use_priv=True, compute_aux=False)
        out_dom = net_dom(batch, hl_detach=True, use_priv=True, compute_aux=False)

    assert float((out_dom["logits"] - out_base["logits"]).abs().max().item()) == 0.0
    assert float((out_dom["v_pub"] - out_base["v_pub"]).abs().max().item()) == 0.0
    assert float((out_dom["v_priv"] - out_base["v_priv"]).abs().max().item()) == 0.0

    # Step 0 -> final zero-init output layers receive non-zero grads; after 1 optimizer step -> all domain_aux layers do
    net_dom.train()
    opt = torch.optim.AdamW(net_dom.parameters(), lr=1e-2)
    for step in range(2):
        opt.zero_grad()
        o = net_dom(batch, hl_detach=False, use_priv=True, compute_aux=True)
        loss = o["logits"].sum() + o["v_pub"].sum() + o["v_priv"].sum()
        loss.backward()
        if step == 1:
            for pname, p in net_dom.encoder.domain_aux.named_parameters():
                assert p.grad is not None, f"Missing grad on {pname} at step 1"
                assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad on {pname} at step 1"
        opt.step()


def test_two_stage_hypergeometric_exact_vs_math_comb() -> None:
    def exact_p0(m: int, n: int, k: int) -> float:
        m_c = min(max(m, 0), max(n, 0))
        n_eff = min(max(k, 0), max(n, 0))
        if n_eff == 0:
            return 1.0
        if m_c > n - n_eff:
            return 0.0
        return math.comb(n - m_c, n_eff) / math.comb(n, n_eff)

    cases = [
        (0, 0, 5),    # N=0 empty pile
        (0, 10, 5),   # M=0
        (3, 4, 7),    # k > N
        (2, 2, 5),    # k > N, M == N
        (5, 12, 8),   # k = 8 max clamp
        (6, 48, 5),   # full cap 48
        (50, 48, 5),  # M > N safety clamp
    ]
    m_t = torch.tensor([c[0] for c in cases], dtype=torch.float32)
    n_t = torch.tensor([c[1] for c in cases], dtype=torch.float32)
    k_t = torch.tensor([c[2] for c in cases], dtype=torch.float32)
    got = _hypergeom_p0_8(m_t, n_t, k_t)
    assert torch.isfinite(got).all()
    for idx, (m, n, k) in enumerate(cases):
        exp = exact_p0(m, n, k)
        assert float(got[idx]) == pytest.approx(exp, abs=1e-6), f"case {cases[idx]}"

    # End-to-end 2-stage reshuffle (N_d < k, pool_counts > 48) inside SlayDomainAuxV2._compute_global_features
    dom = SlayDomainAuxV2(d_model=64)
    b = 3
    ti = torch.zeros((b, 36, 4), dtype=torch.int64)
    ti[:, 0, 0] = 1
    ti[:, 2, 0] = 3
    ti[:, 2, 1] = UNIFIED_CARD_BASE + 0
    tf = torch.zeros((b, 36, 32), dtype=torch.float32)
    pids = torch.zeros((b, 5, 48), dtype=torch.int64)
    pf = torch.zeros((b, 5, 48, 4), dtype=torch.float32)
    dec = torch.zeros((b,), dtype=torch.int64)

    defend_vid = UNIFIED_CARD_BASE + 1  # Defend_R (block)
    strike_vid = UNIFIED_CARD_BASE + 0  # Strike_R (attack)

    # Row 0: N_d = 2 (both Strike), N_s = 4 (1 Defend, 3 Strike), k = 5 -> r1=2, r2=3
    pids[0, 0, :2] = strike_vid
    pids[0, 1, 0] = defend_vid
    pids[0, 1, 1:4] = strike_vid
    # Row 1: N_d = 0, N_s = 0 (empty piles)
    # Row 2: 48 cards in draw_pile (10 Defend, 38 Strike) even if pool_counts > 48
    pids[2, 0, :10] = defend_vid
    pids[2, 0, 10:48] = strike_vid

    gf_out = dom._compute_global_features(ti, tf, pids, pf, None, None, dec)
    assert torch.isfinite(gf_out).all()
    # p_any[0] = block probability
    exp_r0_blk = 1.0 - exact_p0(0, 2, 2) * exact_p0(1, 4, 3)
    exp_r2_blk = 1.0 - exact_p0(10, 48, 5)
    assert float(gf_out[0, 0]) == pytest.approx(exp_r0_blk, abs=1e-6)
    assert float(gf_out[1, 0]) == pytest.approx(0.0, abs=1e-6)
    assert float(gf_out[2, 0]) == pytest.approx(exp_r2_blk, abs=1e-6)


def test_discovery_macro_zero_pw_s_post_ref_and_anti_clairvoyance() -> None:
    torch.manual_seed(77)
    cfg = _make_domain_cfg(d_model=64, use_domain_aux=True)
    net = build_unified_model(cfg).eval()
    _wake_residual_gates(net, std=0.05)
    _wake_domain_aux_gates(net, std=0.05)
    dom = net.encoder.domain_aux
    assert dom is not None

    # 1. DiscoveryPick (dec=5) while monsters/hand present -> combat frame True, macro dims zero
    b_disc = _make_rich_batch(2, decision_types=[5, 5], seed=33)
    assert bool(dom._detect_combat_frame(b_disc["tok_ints"], b_disc["decision_type"]).all())
    gf_disc = dom._compute_global_features(
        b_disc["tok_ints"], b_disc["tok_feats"], b_disc["pool_ids"], b_disc["pool_feats"],
        b_disc["pw_ints"], b_disc["pw_feats"], b_disc["decision_type"]
    )
    assert float(gf_disc[:, 28:].abs().max().item()) == 0.0

    # 2. Pure macro (dec=3 Shop Act 3, dec=2 Campfire) with has_pw_mv=False (all pw/mv=0)
    b_mac = _make_rich_batch(2, decision_types=[3, 2], modes=[0, 0], seed=55)
    b_mac["tok_ints"][:, 2:22, :] = 0
    b_mac["tok_ints"][:, 22, :] = torch.tensor([6, 730, 0, 0])
    b_mac["tok_feats"][:, 22, 5] = 0.0  # 0 child shops ahead after current Shop (< 0.05) -> true last shop
    b_mac["tok_feats"][:, 0, 25] = 0.75  # Act 3
    b_mac["tok_feats"][:, 0, 27] = 0.20  # 100 gold
    b_mac["tok_feats"][:, 0, 28] = 0.20  # 1 removal -> base 100g
    b_mac["pw_ints"].zero_()
    b_mac["pw_feats"].zero_()
    b_mac["mv_ints"].zero_()
    b_mac["mv_feats"].zero_()
    # Java negative relic counters (-1, -2) must clamp safely to 0
    b_mac["pool_feats"][:, 4, :, 0] = -2.0
    b_mac["pool_ids"][0, 4, 0] = UNIFIED_RELIC_BASE + CANONICAL_RELICS.index("smilingmask")
    with torch.inference_mode():
        o_mac = net(b_mac, hl_detach=True, use_priv=False, compute_aux=False)
    assert torch.isfinite(o_mac["logits"]).all() and torch.isfinite(o_mac["v_pub"]).all()
    gf_mac = dom._compute_global_features(
        b_mac["tok_ints"], b_mac["tok_feats"], b_mac["pool_ids"], b_mac["pool_feats"],
        None, None, b_mac["decision_type"]
    )
    assert float(gf_mac[:, :28].abs().max().item()) == 0.0
    assert float(gf_mac[0, 28 + 6]) == 1.0  # Act-3 last shop on dec=3 when child max_shops == 0.0
    assert float(gf_mac[1, 28 + 6]) == 1.0  # dec=2 also sees max_shops < 0.05 -> 1.0

    # When 1 future shop remains ahead (max_shops=0.1), dec=3 Shop must NOT flag last shop
    b_mac_not_last = {k: v.clone() for k, v in b_mac.items()}
    b_mac_not_last["tok_feats"][:, 22, 5] = 0.1
    gf_mac_nl = dom._compute_global_features(
        b_mac_not_last["tok_ints"], b_mac_not_last["tok_feats"], b_mac_not_last["pool_ids"],
        b_mac_not_last["pool_feats"], None, None, b_mac_not_last["decision_type"]
    )
    assert float(gf_mac_nl[0, 28 + 6]) == 0.0
    assert float(gf_mac_nl[1, 28 + 6]) == 0.0

    # 3. 0-PW/MV combat and synthetic s_post_ref (pool_ids[:, 0..2] = 0)
    b_spost = _make_rich_batch(2, decision_types=[0, 8], seed=66)
    b_spost["pool_ids"][:, :3, :] = 0
    b_spost["pool_feats"][:, :3, :, :] = 0.0
    b_spost["pool_counts"][:, :3] = 0.0
    b_spost["pw_ints"].zero_()
    b_spost["pw_feats"].zero_()
    b_spost["mv_ints"].zero_()
    b_spost["mv_feats"].zero_()
    with torch.inference_mode():
        o_spost = net(b_spost, hl_detach=True, use_priv=False, compute_aux=False)
    assert torch.isfinite(o_spost["logits"]).all() and torch.isfinite(o_spost["v_pub"]).all()

    # 4. H4.3 duration-only crit_1turn & H4.5 Feed/Whirlwind
    minion_vid = UNIFIED_POWER_BASE + CANONICAL_POWERS.index("minion")
    vuln_vid = UNIFIED_POWER_BASE + CANONICAL_POWERS.index("vulnerable")
    b_h4 = _make_rich_batch(2, decision_types=[0, 0], seed=88)
    b_h4["tok_ints"][:, 12:17, 0] = 0
    b_h4["tok_ints"][:, 12, 0] = 4  # 1 living monster at slot 12
    b_h4["tok_ints"][:, 2, :] = torch.tensor([3, UNIFIED_CARD_BASE + 90, 0, 0])  # Feed = index 90 -> vid 91? resolve safely
    feed_idx = UNIFIED_CARD_BASE + (SlayDomainAuxV2(64)._cid_feed - UNIFIED_CARD_BASE)
    whirl_idx = SlayDomainAuxV2(64)._cid_whirlwind
    b_h4["tok_ints"][:, 2, 1] = feed_idx
    b_h4["tok_ints"][:, 3, 0] = 3
    b_h4["tok_ints"][:, 3, 1] = whirl_idx
    b_h4["pw_ints"].zero_()
    b_h4["pw_feats"].zero_()
    # Row 0: monster 12 has minion=1 (Feed disabled, crit_1turn=0); Row 1: monster 12 has vulnerable=1 (Feed ok, crit_1turn=1)
    b_h4["pw_ints"][0, 0] = torch.tensor([12, minion_vid])
    b_h4["pw_feats"][0, 0, 0] = 0.1
    b_h4["pw_ints"][1, 0] = torch.tensor([12, vuln_vid])
    b_h4["pw_feats"][1, 0, 0] = 0.1
    hf, _ = dom._compute_hand_features(
        b_h4["tok_ints"], b_h4["tok_feats"], b_h4["pool_ids"], b_h4["pool_feats"],
        b_h4["pw_ints"], b_h4["pw_feats"], (b_h4["tok_ints"][:, :, 0] != 0), b_h4["decision_type"]
    )
    assert float(hf[0, 0, 10]) == 0.0  # Feed blocked by minion power
    assert float(hf[1, 0, 10]) == 1.0  # Feed ok on vulnerable non-minion
    assert float(hf[0, 1, 11]) > 0.0   # Whirlwind eff_x > 0

    # 5. Anti-clairvoyance: draw-pile permutation invariance & RunicDome mv/priv invariance
    b_perm = {k: v.clone() for k, v in b_disc.items()}
    perm = torch.randperm(48)
    b_perm["pool_ids"][:, 0, :] = b_disc["pool_ids"][:, 0, perm]
    b_perm["pool_feats"][:, 0, :, :] = b_disc["pool_feats"][:, 0, perm, :]
    with torch.inference_mode():
        dg_a = dom.compute_global_delta(
            b_disc["tok_ints"], b_disc["tok_feats"], b_disc["pool_ids"], b_disc["pool_feats"],
            b_disc["pw_ints"], b_disc["pw_feats"], b_disc["decision_type"]
        )
        dg_b = dom.compute_global_delta(
            b_perm["tok_ints"], b_perm["tok_feats"], b_perm["pool_ids"], b_perm["pool_feats"],
            b_perm["pw_ints"], b_perm["pw_feats"], b_perm["decision_type"]
        )
        assert float((dg_a - dg_b).abs().max().item()) < 1e-6

        b_dome = {k: v.clone() for k, v in b_disc.items()}
        b_dome["mv_ints"].zero_()
        b_dome["mv_feats"].zero_()
        b_dome["priv_feats"] = torch.randn_like(b_dome["priv_feats"]) * 10.0
        dg_dome = dom.compute_global_delta(
            b_dome["tok_ints"], b_dome["tok_feats"], b_dome["pool_ids"], b_dome["pool_feats"],
            b_dome["pw_ints"], b_dome["pw_feats"], b_dome["decision_type"]
        )
        assert float((dg_a - dg_dome).abs().max().item()) == 0.0


def test_packed_dense_parity_onnx_opset17_and_ort(tmp_path: Path) -> None:
    torch.manual_seed(2028)
    cfg = _make_domain_cfg(d_model=64, use_domain_aux=True)
    net = build_unified_model(cfg).eval()
    _wake_residual_gates(net, std=0.05)
    _wake_domain_aux_gates(net, std=0.05)

    batch = _make_rich_batch(
        6,
        decision_types=[0, 1, 2, 3, 5, 8],
        n_core_active=24,
        n_pool_items=36,
        n_cands_active=20,
        empty_pool_rows=(4,),
        seed=101,
    )
    batch["tok_ints"][2, 22, 0] = 6
    batch["tok_feats"][2, 0, 25] = 0.75
    batch["tok_feats"][3, 0, 25] = 0.75
    batch["pool_feats"][:, 4, :, 0] = -1.0
    batch["pool_feats"][0, 4, 0, 0] = 0.9

    with torch.inference_mode():
        o_pk = net.forward_packed(batch, hl_detach=True, use_priv=True, compute_aux=False)
        o_dn = net.forward_dense(batch, hl_detach=True, use_priv=True, compute_aux=False)

    assert float((o_pk["logits"] - o_dn["logits"]).abs().max().item()) < 1e-5
    assert float((o_pk["v_pub"] - o_dn["v_pub"]).abs().max().item()) < 1e-5
    assert float((o_pk["v_priv"] - o_dn["v_priv"]).abs().max().item()) < 1e-5

    onnx_path = tmp_path / "unified_domain_aux_v2.onnx"
    stats = export_unified_onnx(net, str(onnx_path), opset=17)
    assert stats["max_diff_logits"] < 1e-4
    assert stats["max_diff_value"] < 1e-4
    assert check_unified_onnx_contract(str(onnx_path)) == 13

    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    mode_dec = torch.stack([batch["mode"], batch["decision_type"]], dim=-1)
    ort_feed = {
        "tok_ints": batch["tok_ints"].numpy(),
        "tok_feats": batch["tok_feats"].numpy(),
        "pool_ids": batch["pool_ids"].numpy(),
        "pool_feats": batch["pool_feats"].numpy(),
        "pool_counts": batch["pool_counts"].numpy(),
        "cand_refs": batch["cand_refs"].numpy(),
        "cand_feats": batch["cand_feats"].numpy(),
        "cand_mask": batch["cand_mask"].numpy(),
        "mode_decision": mode_dec.numpy(),
        "pw_ints": batch["pw_ints"].numpy(),
        "pw_feats": batch["pw_feats"].numpy(),
        "mv_ints": batch["mv_ints"].numpy(),
        "mv_feats": batch["mv_feats"].numpy(),
    }
    ort_logits, ort_val = sess.run(None, ort_feed)
    wrapper = net.make_onnx_wrapper().eval()
    with torch.inference_mode():
        pt_logits, pt_val = wrapper(*(torch.from_numpy(ort_feed[k]) for k in UNIFIED_INPUT_NAMES))
    d_log = float(np.abs(pt_logits.numpy() - ort_logits).max())
    d_val = float(np.abs(pt_val.numpy() - ort_val).max())
    assert d_log < 1e-4, f"ORT logits diff {d_log}"
    assert d_val < 1e-4, f"ORT value diff {d_val}"


def test_muon_exclusion_and_factory_autoinfer() -> None:
    cfg = _make_domain_cfg(d_model=128, use_domain_aux=True)
    net = build_unified_model(cfg)
    muon_items = select_muon_params(net, min_dim=64)
    muon_names = [name for name, _, _ in muon_items]
    assert not any(n.startswith("encoder.domain_aux.") for n in muon_names)

    sd = net.state_dict()
    bare_cfg_dict = cfg.to_dict()
    bare_cfg_dict.pop("use_domain_aux", None)
    inferred = config_from_dict(bare_cfg_dict, state_dict=sd)
    assert isinstance(inferred, UnifiedV2Config)
    assert inferred.use_domain_aux is True


def test_rust_parity_pocketwatch_thresholds_overflow_playability_and_resume_autoinfer() -> None:
    import sts_rust_engine as sts
    from slay_next.training.train_unified import resolve_resume_model_config

    dom = SlayDomainAuxV2(d_model=64)

    def _encode(player, relics, hand, draw):
        d = sts.sync_battle_encode_unified(
            player,
            [None] * 5,
            relics,
            [(c, None) for c in hand],
            [(c, None) for c in draw],
            [],
            [],
            [("Cultist", 50, 50, 0, True, "BUFF", 0, 0, 0, 0)],
            [[]],
            1,
            42,
        )
        out = {
            k: torch.as_tensor(d[k]).unsqueeze(0)
            for k in (
                "tok_ints", "tok_feats", "pool_ids", "pool_feats",
                "pool_counts", "pw_ints", "pw_feats", "mv_ints", "mv_feats",
            )
        }
        out["decision_type"] = torch.tensor([int(d["decision_type"])], dtype=torch.int64)
        return out

    # 1. Pocketwatch Turn 1 (gf[28]=0.05, cards_played=0) -> armed and k_next=8
    t_pw = _encode((80, 80, 0, 3, 3, []), ["Pocketwatch"], ["Strike_R"] * 5, ["Strike_R"] * 12)
    gf_pw = dom._compute_global_features(
        t_pw["tok_ints"], t_pw["tok_feats"], t_pw["pool_ids"], t_pw["pool_feats"],
        t_pw["pw_ints"], t_pw["pw_feats"], t_pw["decision_type"],
    )
    rf_pw = dom._compute_relic_features(
        t_pw["tok_ints"], t_pw["tok_feats"], t_pw["pool_ids"], t_pw["pool_feats"], t_pw["decision_type"]
    )
    assert float(gf_pw[0, 5 + 5 + 3]) * 8.0 == pytest.approx(8.0, abs=1e-5)
    assert float(rf_pw[0, 11]) == 1.0

    # 2. Red Skull / Meat on the Bone exact <=50% HP boundary (51/101=False vs 50/100=True)
    t_51 = _encode((51, 101, 0, 3, 3, []), ["Red Skull", "Meat on the Bone"], ["Strike_R"], ["Strike_R"] * 5)
    t_50 = _encode((50, 100, 0, 3, 3, []), ["Red Skull", "Meat on the Bone"], ["Strike_R"], ["Strike_R"] * 5)
    rf_51 = dom._compute_relic_features(t_51["tok_ints"], t_51["tok_feats"], t_51["pool_ids"], t_51["pool_feats"], t_51["decision_type"])
    rf_50 = dom._compute_relic_features(t_50["tok_ints"], t_50["tok_feats"], t_50["pool_ids"], t_50["pool_feats"], t_50["decision_type"])
    assert float(rf_51[0, 14]) == 0.0 and float(rf_51[0, 15]) == 0.0
    assert float(rf_50[0, 14]) == 1.0 and float(rf_50[0, 15]) == 1.0

    # 3. FiendFire 8-hand + Dark Embrace(1): 0 remaining + 8 draws = 8 -> 0 overflow
    t_ff = _encode((80, 80, 0, 3, 3, [("Dark Embrace", 1)]), [], ["FiendFire"] + ["Strike_R"] * 7, ["Strike_R"] * 12)
    hf_ff, _ = dom._compute_hand_features(
        t_ff["tok_ints"], t_ff["tok_feats"], t_ff["pool_ids"], t_ff["pool_feats"],
        t_ff["pw_ints"], t_ff["pw_feats"], (t_ff["tok_ints"][:, :, 0] != 0), t_ff["decision_type"],
    )
    assert float(hf_ff[0, 0, 3]) == 0.0

    # 4. Playability under Entangled + Medical Kit + Blue Candle + Slimed (1 vs 0 energy)
    t_ep = _encode(
        (80, 80, 0, 3, 3, [("Entangled", 1)]),
        ["Medical Kit", "Blue Candle"],
        ["Strike_R", "Slimed", "Wound", "Injury", "Defend_R"],
        ["Strike_R"] * 5,
    )
    hf_ep, _ = dom._compute_hand_features(
        t_ep["tok_ints"], t_ep["tok_feats"], t_ep["pool_ids"], t_ep["pool_feats"],
        t_ep["pw_ints"], t_ep["pw_feats"], (t_ep["tok_ints"][:, :, 0] != 0), t_ep["decision_type"],
    )
    assert [float(hf_ep[0, i, 15]) for i in range(5)] == [0.0, 1.0, 1.0, 1.0, 1.0]

    # 4b. Slimed + MedicalKit at 0 energy is NOT playable; Clash blocked by non-Attack; SignatureMove blocked by >=2 Attacks
    t_0e = _encode(
        (80, 80, 0, 0, 3, []),
        ["Medical Kit", "Blue Candle"],
        ["Slimed", "Wound", "Injury", "Clash", "SignatureMove"],
        ["Strike_R"] * 5,
    )
    hf_0e, _ = dom._compute_hand_features(
        t_0e["tok_ints"], t_0e["tok_feats"], t_0e["pool_ids"], t_0e["pool_feats"],
        t_0e["pw_ints"], t_0e["pw_feats"], (t_0e["tok_ints"][:, :, 0] != 0), t_0e["decision_type"],
    )
    assert [float(hf_0e[0, i, 15]) for i in range(5)] == [0.0, 1.0, 1.0, 0.0, 0.0]

    t_cl = _encode((80, 80, 0, 3, 3, []), [], ["Clash", "SignatureMove"], ["Strike_R"] * 5)
    hf_cl, _ = dom._compute_hand_features(
        t_cl["tok_ints"], t_cl["tok_feats"], t_cl["pool_ids"], t_cl["pool_feats"],
        t_cl["pw_ints"], t_cl["pw_feats"], (t_cl["tok_ints"][:, :, 0] != 0), t_cl["decision_type"],
    )
    assert [float(hf_cl[0, i, 15]) for i in range(2)] == [1.0, 0.0]  # both Attacks -> Clash ok, SignatureMove blocked

    t_cl_blk = _encode((80, 80, 0, 3, 3, []), [], ["Clash", "Defend_R", "SignatureMove"], ["Strike_R"] * 5)
    hf_cl_blk, _ = dom._compute_hand_features(
        t_cl_blk["tok_ints"], t_cl_blk["tok_feats"], t_cl_blk["pool_ids"], t_cl_blk["pool_feats"],
        t_cl_blk["pw_ints"], t_cl_blk["pw_feats"], (t_cl_blk["tok_ints"][:, :, 0] != 0), t_cl_blk["decision_type"],
    )
    assert [float(hf_cl_blk[0, i, 15]) for i in range(3)] == [0.0, 1.0, 0.0]  # Defend blocks Clash; Clash+SigMove=2 Atks blocks SigMove

    t_sig_ok = _encode((80, 80, 0, 3, 3, []), [], ["Defend_R", "SignatureMove"], ["Strike_R"] * 5)
    hf_sig_ok, _ = dom._compute_hand_features(
        t_sig_ok["tok_ints"], t_sig_ok["tok_feats"], t_sig_ok["pool_ids"], t_sig_ok["pool_feats"],
        t_sig_ok["pw_ints"], t_sig_ok["pw_feats"], (t_sig_ok["tok_ints"][:, :, 0] != 0), t_sig_ok["decision_type"],
    )
    assert [float(hf_sig_ok[0, i, 15]) for i in range(2)] == [1.0, 1.0]  # single Attack in hand -> SignatureMove ok

    t_cl_ok = _encode((80, 80, 0, 3, 3, []), [], ["Clash", "Strike_R"], ["Strike_R"] * 5)
    hf_cl_ok, _ = dom._compute_hand_features(
        t_cl_ok["tok_ints"], t_cl_ok["tok_feats"], t_cl_ok["pool_ids"], t_cl_ok["pool_feats"],
        t_cl_ok["pw_ints"], t_cl_ok["pw_feats"], (t_cl_ok["tok_ints"][:, :, 0] != 0), t_cl_ok["decision_type"],
    )
    assert [float(hf_cl_ok[0, i, 15]) for i in range(2)] == [1.0, 1.0]

    # 4c. Velvet Choker (>=6 cards played) & Normality (>=3 cards played)
    t_vc = _encode((80, 80, 0, 3, 3, []), ["Velvet Choker"], ["Anger", "Defend_R"], ["Strike_R"] * 5)
    t_vc["tok_feats"][0, 0, 30] = 0.6
    hf_vc, _ = dom._compute_hand_features(
        t_vc["tok_ints"], t_vc["tok_feats"], t_vc["pool_ids"], t_vc["pool_feats"],
        t_vc["pw_ints"], t_vc["pw_feats"], (t_vc["tok_ints"][:, :, 0] != 0), t_vc["decision_type"],
    )
    assert [float(hf_vc[0, i, 15]) for i in range(2)] == [0.0, 0.0]

    t_norm = _encode((80, 80, 0, 3, 3, []), ["Blue Candle"], ["Anger", "Normality"], ["Strike_R"] * 5)
    t_norm["tok_feats"][0, 0, 30] = 0.3
    hf_norm, _ = dom._compute_hand_features(
        t_norm["tok_ints"], t_norm["tok_feats"], t_norm["pool_ids"], t_norm["pool_feats"],
        t_norm["pw_ints"], t_norm["pw_feats"], (t_norm["tok_ints"][:, :, 0] != 0), t_norm["decision_type"],
    )
    assert [float(hf_norm[0, i, 15]) for i in range(2)] == [0.0, 0.0]

    # 5. resolve_resume_model_config preserves state_dict domain_aux auto-inference when key omitted or None
    cfg = _make_domain_cfg(d_model=64, use_domain_aux=True)
    net = build_unified_model(cfg)
    for omitted_val in ("omit", None):
        raw_cfg = cfg.to_dict()
        if omitted_val == "omit":
            raw_cfg.pop("use_domain_aux", None)
        else:
            raw_cfg["use_domain_aux"] = None
        resumed = resolve_resume_model_config(
            raw_cfg,
            eff_use_sdpa=False,
            eff_hl_mode="calibrated",
            eff_pub_value_mode="blend",
            eff_pub_hl_c_max=None,
            use_factored_macro_critic=True,
            use_synergy_attn=False,
            synergy_scope="all",
            state_dict=net.state_dict(),
            use_domain_aux=False,
        )
        assert resumed.use_domain_aux is True
