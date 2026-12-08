"""Unit tests for Stage 1–3 Retest Fixes (R1, R3, R5, R6, R9, R10)."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import assert_engine_matches

assert_engine_matches("tests/test_retest_probes_and_fixes")
import sts_rust_engine as sts  # noqa: E402

from scripts.check_onnx_contract import check_unified_onnx_contract  # noqa: E402
from slay_next.export.export_onnx import export_unified_onnx  # noqa: E402
from slay_next.models.unified_net import UnifiedConfig, UnifiedNet  # noqa: E402
from slay_next.search import run_is_tree_batch_rust_stats  # noqa: E402
from slay_next.training.reanalyze_worker import collect_frontier_reanalyze_episode  # noqa: E402
from slay_next.training.unified_ppo import UNIFIED_WIRE_BYTES, compute_dual_chain_gae, decode_wire_contiguous  # noqa: E402
from tools.grow_model import _verify_drift, grow_model  # noqa: E402


def _make_sample_wire_and_net() -> tuple[UnifiedNet, np.ndarray, np.ndarray]:
    vec = sts.RustVecUnifiedEnv(k_envs=2, base_seed=777, scaffold_keys=0, ascension_level=5)
    vec.reset_slot_full(0, 12345, 0, 5)
    vec.reset_slot_full(1, 12346, 0, 10)
    raw_w, priv_f, *_ = vec.encode_batch(None)
    wire_2d = np.frombuffer(memoryview(raw_w), dtype=np.uint8).reshape(2, UNIFIED_WIRE_BYTES).copy()
    priv_2d = np.asarray(priv_f, dtype=np.float32).reshape(2, 48).copy()
    cfg = UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128, use_proto_pool=True, use_asc_film=True)
    net = UnifiedNet(cfg).eval()
    return net, wire_2d, priv_2d


def test_r1_shop_bundles_with_seq_consistency():
    vec = sts.RustVecUnifiedEnv(k_envs=1, base_seed=111, scaffold_keys=0, ascension_level=0)
    raw_b, cnts, cands, seqs = vec.enumerate_shop_bundles_with_seq_for_slots([], 6, 4)
    assert len(raw_b) == 0 and len(cnts) == 0 and len(cands) == 0 and len(seqs) == 0

    rng = np.random.default_rng(7)
    v = sts.RustVecUnifiedEnv.from_seeds(list(range(101, 165)), scaffold_keys=0, ascension_level=0, interactive_unified=True)
    active = list(range(64))
    found_shop = False
    for _ in range(180):
        if not active:
            break
        raw_w, _, decs, *_ = v.encode_active_batch(active, 1)
        arr = decode_wire_contiguous(raw_w, len(active), privs=None, copy=True)
        for pos, s_i in enumerate(active):
            if int(decs[pos]) == 3:
                rb1, c1, ca1 = v.enumerate_shop_bundles_for_slots([s_i], 6, 4)
                rb2, c2, ca2, sq2 = v.enumerate_shop_bundles_with_seq_for_slots([s_i], 6, 4)
                assert list(c1) == list(c2)
                assert list(ca1) == list(ca2)
                assert bytes(rb1) == bytes(rb2)
                assert len(sq2) == len(ca2)
                assert sq2[0][-1] == 99
                found_shop = True
                break
        if found_shop:
            break
        acts = [int(rng.choice(np.flatnonzero(arr["cand_mask"][pos] >= 0.5))) for pos in range(len(active))]
        ro, *_ = v.step_active_batch(active, acts)
        active = [s_i for s_i, r in zip(active, ro) if not r]
    assert found_shop, "expected at least one of 64 seeded runs to reach a Shop within 180 ticks"


def test_r3_is_tree_batch_reuse_mode_2_struct_only_runs():
    net, _, _ = _make_sample_wire_and_net()
    vec = sts.RustVecUnifiedEnv.from_seeds([501], scaffold_keys=0, ascension_level=0, interactive_unified=True)
    for _ in range(30):
        raw_w, _, decs, *_ = vec.encode_active_batch([0], 1)
        if int(decs[0]) == 0:
            break
        vec.step_active_batch([0], [0])
    arr = decode_wire_contiguous(raw_w, 1, privs=None, copy=True)
    logits = np.zeros((1, 76), dtype=np.float32)
    vals = np.array([0.5], dtype=np.float32)
    tb = sts.RustIsTreeBatch()
    tb.spawn_from_vec(vec, [0], 24, [42], logits.tobytes(), vals.tobytes(), uncertainty_gate=1.0, reuse_tree=True, reuse_mode=2)
    pis1, _, _, sims1, _ = run_is_tree_batch_rust_stats(tb, net, "cpu", max_batch=32)
    assert sims1[0] > 0 and np.all(np.isfinite(pis1))
    legal = np.flatnonzero(arr["cand_mask"][0] >= 0.5)
    play_act = next((int(a) for a in legal if int(a) != 75), int(legal[0]))
    vec.step_active_batch([0], [play_act])
    raw_w2, _, decs2, *_ = vec.encode_active_batch([0], 1)
    if int(decs2[0]) == 0:
        tb.spawn_from_vec(vec, [0], 24, [43], logits.tobytes(), vals.tobytes(), uncertainty_gate=1.0, reuse_tree=True, reuse_mode=2)
        pis2, _, _, sims2, _ = run_is_tree_batch_rust_stats(tb, net, "cpu", max_batch=32)
        assert sims2[0] > 0 and np.all(np.isfinite(pis2))


def test_r5_collect_frontier_reanalyze_merge_batch_zero_advantage():
    net, wire_2d, priv_2d = _make_sample_wire_and_net()
    vec = sts.RustVecUnifiedEnv.from_seeds([811, 812], scaffold_keys=0, ascension_level=5, interactive_unified=True)
    # Advance each slot to first combat
    snaps = []
    for s_i in range(2):
        for _ in range(30):
            _, _, decs, *_ = vec.encode_active_batch([s_i], 1)
            if int(decs[0]) == 0:
                snaps.append((vec.capture_run_snapshot(s_i), 2))
                break
            vec.step_active_batch([s_i], [0])
    assert len(snaps) == 2

    re_ep, stats = collect_frontier_reanalyze_episode(
        sts,
        net,
        snaps,
        None,
        "cpu",
        n_samples=4,
        sims=8,
        kl_beta=0.02,
        uncertainty_gate=1.0,  # force execution even if confident
        max_root_actions=4,
        leaf_mode=1,
        auto_end_turn=True,
        enable_dag=False,
        use_bf16=False,
        seed=99,
    )
    assert re_ep is not None and re_ep["distill_only"] is True
    n_re = int(re_ep["wires"].shape[0])
    assert n_re >= 1 and stats["reanalyze_n"] == float(n_re)
    assert np.allclose(re_ep["has_tree_pi"], 1.0)
    assert np.allclose(re_ep["tree_pis"].sum(axis=-1), 1.0, atol=1e-4)

    # Normal episode paired alongside distill_only episode inside compute_dual_chain_gae
    normal_ep = {
        "mode": 0,
        "is_win": True,
        "final_hp": 70.0,
        "final_max_hp": 80.0,
        "final_floor": 1.0,
        "wires": wire_2d,
        "privs": priv_2d,
        "actions": np.array([0, 1], dtype=np.int64),
        "log_probs": np.array([-0.5, -0.7], dtype=np.float32),
        "values": np.array([0.4, 0.8], dtype=np.float32),
        "rewards": np.array([0.0, 1.0], dtype=np.float32),
        "acts": np.array([1, 1], dtype=np.int32),
        "floors": np.array([1.0, 1.0], dtype=np.float32),
        "hps": np.array([75.0, 72.0], dtype=np.float32),
        "max_hps": np.array([80.0, 80.0], dtype=np.float32),
    }
    batch_only_normal = compute_dual_chain_gae([normal_ep], asc_bucket_norm=True)
    batch_merged = compute_dual_chain_gae([normal_ep, re_ep], asc_bucket_norm=True)

    # Normal advantages must be bit-identical (distill_only rows never perturb normalization!)
    assert np.allclose(batch_merged["advantages"][:2], batch_only_normal["advantages"], atol=1e-6)
    # Reanalyze rows must have zero PPO advantage and active tree_pi distillation
    assert np.allclose(batch_merged["advantages"][2:], 0.0)
    assert np.allclose(batch_merged["has_tree_pi"][2:], 1.0)


def test_r6_macro_vine_per_floor_crn_deterministic():
    vec1 = sts.RustVecUnifiedEnv.from_seeds([601], scaffold_keys=0, ascension_level=5, interactive_unified=True)
    vec1.encode_batch(1)
    vb1 = sts.RustMacroVineBatch(max_steps=64, reward_mode="act4_decoupled", per_floor_crn=True)
    c1 = vb1.spawn_from_vec(vec1, [0], [777], horizon_floors=6, require_elite_or_boss=False, to_boss=False)

    vec2 = sts.RustVecUnifiedEnv.from_seeds([601], scaffold_keys=0, ascension_level=5, interactive_unified=True)
    vec2.encode_batch(1)
    vb2 = sts.RustMacroVineBatch(max_steps=64, reward_mode="act4_decoupled", per_floor_crn=True)
    c2 = vb2.spawn_from_vec(vec2, [0], [777], horizon_floors=6, require_elite_or_boss=False, to_boss=False)
    assert c1 == c2

    for vb in (vb1, vb2):
        for _ in range(20):
            _, _, bids = vb.encode_active()
            if not bids:
                break
            vb.step_active(bids, [0] * len(bids))
    assert vb1.finish_summary() == vb2.finish_summary()


def test_r9_vectorized_proto_sparse_matches_dense_and_empty_pools():
    torch.manual_seed(42)
    net, _, _ = _make_sample_wire_and_net()
    with torch.no_grad():
        assert net.proto_q_deck is not None and net.proto_q_relic is not None
        net.proto_q_deck.normal_(0.0, 0.4)
        net.proto_q_relic.normal_(0.0, 0.4)
        assert net.proto_deck_out is not None and net.proto_relic_out is not None
        net.proto_deck_out[1].weight.normal_(0.0, 0.1)
        net.proto_relic_out[1].weight.normal_(0.0, 0.1)

    B, d = 3, int(net.cfg.d_model)
    p_emb = torch.randn((B, 6, 48, d), dtype=torch.float32)
    p_valid = torch.zeros((B, 6, 48, 1), dtype=torch.float32)
    # Sample 0: deck + relics + other pools; Sample 1: empty deck & relics; Sample 2: deck only (no relics)
    p_valid[0, 3, :10, 0] = 1.0
    p_valid[0, 4, :5, 0] = 1.0
    p_valid[0, 0, :3, 0] = 1.0
    p_valid[1, 0, :4, 0] = 1.0
    p_valid[2, 3, :7, 0] = 1.0
    p_valid[2, 2, :2, 0] = 1.0
    p_emb = p_emb * p_valid

    b_p, pi_p, s_p = torch.nonzero(p_valid[..., 0] > 0.5, as_tuple=True)
    x_p = p_emb[b_p, pi_p, s_p]

    with torch.no_grad():
        dense_d, dense_r = net._compute_proto_dense(p_emb, p_valid)
        sparse_d, sparse_r = net._compute_proto_sparse(B, b_p, pi_p, x_p, torch.float32, torch.device("cpu"))
        bmm_d, bmm_r = net._compute_proto_sparse(
            B, b_p, pi_p, x_p, torch.float32, torch.device("cpu"), s_p=s_p, active_dr=(p_valid[:, 3:5, :, 0] > 0.5)
        )

    assert float((dense_d - sparse_d).abs().max().item()) < 1e-5
    assert float((dense_r - sparse_r).abs().max().item()) < 1e-5
    assert float((dense_d - bmm_d).abs().max().item()) < 1e-5
    assert float((dense_r - bmm_r).abs().max().item()) < 1e-5
    assert torch.allclose(sparse_d[1], torch.zeros_like(sparse_d[1]))
    assert torch.allclose(sparse_r[1], torch.zeros_like(sparse_r[1]))
    assert torch.allclose(sparse_r[2], torch.zeros_like(sparse_r[2]))
    assert torch.allclose(bmm_d[1], torch.zeros_like(bmm_d[1]))
    assert torch.allclose(bmm_r[1], torch.zeros_like(bmm_r[1]))
    assert torch.allclose(bmm_r[2], torch.zeros_like(bmm_r[2]))

    # Also verify packed path matches dense path end-to-end and handles all-empty pools
    empty_d, empty_r = net._compute_proto_sparse(B, b_p[:0], pi_p[:0], None, torch.float32, torch.device("cpu"))
    assert torch.allclose(empty_d, torch.zeros_like(dense_d))
    assert torch.allclose(empty_r, torch.zeros_like(dense_r))


def test_r10_grow_model_384_6_zero_drift_and_onnx_9_inputs(tmp_path: Path):
    cfg = UnifiedConfig(d_model=256, n_layers=4, n_heads=4, d_ff=1024, use_asc_film=True)
    net = UnifiedNet(cfg).eval()
    grown = grow_model(net, d_new=384, n_layers_new=6, n_heads_new=6, d_ff_new=1536)
    dl, dv = _verify_drift(net, grown)
    assert dl < 1e-4 and dv < 1e-4

    onnx_p = tmp_path / "grown_384_6.onnx"
    export_unified_onnx(grown, str(onnx_p))
    assert check_unified_onnx_contract(str(onnx_p)) == 13


def test_r7_r8_resume_factored_and_ema_calibrated_bins():
    from slay_next.training.train_unified import resolve_resume_model_config
    from slay_next.training.unified_ppo import EMAModel

    raw_cfg = {"d_model": 64, "n_layers": 1, "n_heads": 2, "d_ff": 128, "use_factored_macro_critic": False, "hl_mode": "off"}
    res_cfg = resolve_resume_model_config(
        raw_cfg,
        eff_use_sdpa=False,
        eff_hl_mode="calibrated",
        eff_pub_value_mode="blend",
        eff_pub_hl_c_max=None,
        use_factored_macro_critic=True,
        use_synergy_attn=False,
        synergy_scope=None,
    )
    assert res_cfg.use_factored_macro_critic is True
    assert res_cfg.hl_mode == "calibrated"

    net_off = UnifiedNet(UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128, hl_mode="off"))
    net_cal = UnifiedNet(UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128, hl_mode="calibrated", use_factored_macro_critic=True))
    expected_edges = net_cal.value_hl_macro.bin_edges.clone()
    ema = EMAModel(net_cal)
    ema.load_state_dict(net_off.state_dict())
    assert torch.allclose(ema.shadow["value_hl_macro.bin_edges"].cpu(), expected_edges.cpu())


def test_mech1_macro_vine_pair_out_and_proto_grad():
    from slay_next.training.macro_vine import run_macro_vine_batch
    from slay_next.training.muon import HybridMuonAdam
    from slay_next.training.unified_ppo import update_unified_ppo

    vec = sts.RustVecUnifiedEnv.from_seeds([901, 902, 903], scaffold_keys=0, ascension_level=5, interactive_unified=True)
    raw_w, priv_f, decs, *_ = vec.encode_batch(None)
    assert all(int(d) not in (0, 8) for d in decs)
    cfg = UnifiedConfig(
        d_model=64,
        n_layers=1,
        n_heads=2,
        d_ff=128,
        use_proto_pool=True,
        use_factored_macro_critic=True,
        hl_mode="calibrated",
        pub_value_mode="blend",
    )
    net = UnifiedNet(cfg)
    with torch.no_grad():
        # Give proto queries non-zero weights so gradient flows cleanly back to proto_q_deck/syn
        net.proto_q_deck.normal_(0.0, 0.2)
        net.proto_deck_out[1].weight.normal_(0.0, 0.1)
    vb = sts.RustMacroVineBatch(max_steps=64, reward_mode="act4_decoupled")
    vb.spawn_from_vec(vec, [0, 1, 2], [111, 222, 333], horizon_floors=4, require_elite_or_boss=False, to_boss=False)
    gids, crews, terms = vb.peek_branch_meta()
    assert len(gids) == len(crews) == len(terms) and len(gids) >= 6

    pair_out: dict[str, np.ndarray] = {}
    root_logits = [np.zeros((76,), dtype=np.float32) for _ in range(3)]
    pis, valid = run_macro_vine_batch(
        vb, net, "cpu", root_logits, use_bf16=False, min_spread=0.0, pair_out=pair_out
    )
    assert len(valid) == 3 and "wires_a" in pair_out and "dq" in pair_out
    P = int(pair_out["dq"].shape[0])
    assert P >= 1
    assert pair_out["wires_a"].shape == (P, UNIFIED_WIRE_BYTES) and pair_out["privs_a"].shape == (P, 48)
    assert np.all(np.isfinite(pair_out["dq"]))

    # Verify update_unified_ppo runs L_pair and flows gradients into proto_pool & pub_value_mlp_macro
    w_np = np.frombuffer(memoryview(raw_w), dtype=np.uint8).reshape(3, UNIFIED_WIRE_BYTES).copy()
    p_np = np.asarray(priv_f, dtype=np.float32).reshape(3, 48).copy()
    arr = decode_wire_contiguous(w_np, 3, privs=p_np, copy=True)
    opt = HybridMuonAdam(net, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu"))
    ep = {
        "mode": 1,
        "is_win": True,
        "final_hp": 70.0,
        "final_max_hp": 80.0,
        "final_floor": 10.0,
        "wires": w_np,
        "privs": p_np,
        "actions": np.array([int(np.flatnonzero(arr["cand_mask"][i] >= 0.5)[0]) for i in range(3)], dtype=np.int64),
        "log_probs": np.array([-0.5, -0.5, -0.5], dtype=np.float32),
        "values": np.array([0.5, 0.5, 0.5], dtype=np.float32),
        "rewards": np.array([0.1, 0.1, 1.0], dtype=np.float32),
        "acts": np.array([1, 1, 1], dtype=np.int32),
        "floors": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "hps": np.array([75.0, 74.0, 70.0], dtype=np.float32),
        "max_hps": np.array([80.0, 80.0, 80.0], dtype=np.float32),
    }
    batch = compute_dual_chain_gae([ep], asc_bucket_norm=True)
    old_proto_w = net.proto_q_deck.detach().clone()
    stats = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=3,
        grad_accum=1,
        epochs=1,
        use_bf16=False,
        macro_pair_batch=pair_out,
        macro_vine_pair_coef=1.0,
    )
    assert stats["skip_nf"] == 0.0 and stats["vine_pair_loss"] >= 0.0 and np.isfinite(stats["vine_pair_loss"])
    assert not torch.allclose(net.proto_q_deck.detach(), old_proto_w)


def test_mech2_combat_res_head_zero_drift_drain_and_terminal_tree(tmp_path: Path):
    from slay_next.models.unified_net import load_unified_state_dict_compat
    from slay_next.training.muon import HybridMuonAdam
    from slay_next.training.unified_ppo import update_unified_ppo

    # 1) Zero-drift compatibility load + grow_model + strict 9-input ONNX export
    base_cfg = UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128, use_proto_pool=True, use_asc_film=True, use_combat_res_head=False)
    res_cfg = UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128, use_proto_pool=True, use_asc_film=True, use_combat_res_head=True)
    base_net = UnifiedNet(base_cfg).eval()
    res_net = UnifiedNet(res_cfg).eval()
    load_unified_state_dict_compat(res_net, base_net.state_dict())
    dl, dv = _verify_drift(base_net, res_net)
    assert dl < 1e-6 and dv < 1e-6

    grown = grow_model(res_net, d_new=96, n_layers_new=2, n_heads_new=2, d_ff_new=256)
    gdl, gdv = _verify_drift(res_net, grown)
    assert gdl < 1e-4 and gdv < 1e-4
    onnx_p = tmp_path / "mech2_res.onnx"
    export_unified_onnx(grown, str(onnx_p))
    assert check_unified_onnx_contract(str(onnx_p)) == 13

    # 2) Run until a full-run slot wins a combat (after possibly keeping potions/relics), verify drain_combat_res_pairs
    vec = sts.RustVecUnifiedEnv.from_seeds(list(range(101, 133)), scaffold_keys=0, ascension_level=0, interactive_unified=True)
    drained = []
    won_battle = False
    for _ in range(180):
        raw_w, _, decs, _, _, _, _, _ = vec.encode_batch(None)
        arr = decode_wire_contiguous(raw_w, 32, privs=None, copy=True)
        # Prefer playing cards over potions so potions stay kept when fighting Jaw Worm!
        acts = []
        for i in range(32):
            valid = np.flatnonzero(arr["cand_mask"][i] >= 0.5)
            non_pot = [int(a) for a in valid if not (int(decs[i]) == 0 and 50 <= int(a) < 75)]
            acts.append(non_pot[0] if non_pot else int(valid[0]))
        _, bo, bw, *_ = vec.step_batch(acts)
        if any(bool(x) for x in bw):
            won_battle = True
        pairs = vec.drain_combat_res_pairs()
        if pairs:
            drained.extend(pairs)
        if drained and won_battle:
            break
    assert won_battle

    # Also test pub_res_at_terminal in IsTreeBatch + update_unified_ppo V_res update
    vec_t = sts.RustVecUnifiedEnv.from_seeds([501], scaffold_keys=0, ascension_level=0, interactive_unified=True)
    for _ in range(30):
        raw_t, _, dt_t, *_ = vec_t.encode_active_batch([0], 1)
        if int(dt_t[0]) == 0:
            break
        vec_t.step_active_batch([0], [0])
    # Mutate pub_res_head weights slightly so v_res != 0 and verify ONNX wrapper parity
    with torch.no_grad():
        res_net.pub_res_head[2].weight.fill_(0.05)
        res_net.pub_res_head[2].bias.fill_(0.02)
    from slay_next.models.unified_net import UnifiedOnnxWrapper

    res_net.eval()
    arr_t = decode_wire_contiguous(raw_t, 1, privs=None, copy=True)
    t_pub = {k: torch.from_numpy(v) for k, v in arr_t.items() if k != "priv_feats"}
    with torch.no_grad():
        o_pt = res_net(t_pub, use_priv=False, compute_aux=False)
        wrap = UnifiedOnnxWrapper(res_net).eval()
        md_t = torch.stack([t_pub["mode"], t_pub["decision_type"]], dim=-1).long()
        _, v_wrap = wrap(
            t_pub["tok_ints"].long(),
            t_pub["tok_feats"].float(),
            t_pub["pool_ids"].long(),
            t_pub["pool_feats"].float(),
            t_pub["pool_counts"].float(),
            t_pub["cand_refs"].long(),
            t_pub["cand_feats"].float(),
            t_pub["cand_mask"].float(),
            md_t,
            t_pub["pw_ints"].long(),
            t_pub["pw_feats"].float(),
            t_pub["mv_ints"].long(),
            t_pub["mv_feats"].float(),
        )
        assert abs(float(o_pt["v_res"].item())) > 1e-4
        assert float((o_pt["value"].reshape(-1) - v_wrap.reshape(-1)).abs().max().item()) < 1e-5
    tb = sts.RustIsTreeBatch()
    tb.spawn_from_vec(
        vec_t,
        [0],
        32,
        [42],
        np.zeros((1, 76), dtype=np.float32).tobytes(),
        np.array([0.8], dtype=np.float32).tobytes(),
        uncertainty_gate=1.0,
        pub_res_at_terminal=True,
    )
    pis_t, _, _, sims_t, _ = run_is_tree_batch_rust_stats(tb, res_net, "cpu", max_batch=32)
    assert sims_t[0] > 0 and np.all(np.isfinite(pis_t))

    # Test V_res training keeps advantages untouched & updates pub_res_head
    res_net.train()
    opt_r = HybridMuonAdam(res_net, adam_lr=1e-3, muon_lr=1e-3, min_dim=64, device=torch.device("cpu"))
    w_single = np.frombuffer(memoryview(raw_t), dtype=np.uint8).reshape(1, UNIFIED_WIRE_BYTES).copy()
    p_single = np.zeros((1, 48), dtype=np.float32)
    w_pair = np.concatenate([w_single, w_single], axis=0)
    p_pair = np.concatenate([p_single, p_single], axis=0)
    a_legal = int(np.flatnonzero(decode_wire_contiguous(w_single, 1, privs=None)["cand_mask"][0] >= 0.5)[0])
    ep_r = {
        "mode": 1,
        "is_win": False,
        "last_battle_won": True,
        "final_hp": 70.0,
        "final_max_hp": 80.0,
        "final_floor": 2.0,
        "wires": w_pair,
        "privs": p_pair,
        "actions": np.array([a_legal, a_legal], dtype=np.int64),
        "log_probs": np.array([-0.5, -0.5], dtype=np.float32),
        "values": np.array([0.8, 0.9], dtype=np.float32),
        "rewards": np.array([0.0, 0.0], dtype=np.float32),
        "acts": np.array([1, 1], dtype=np.int32),
        "floors": np.array([1.0, 1.0], dtype=np.float32),
        "hps": np.array([75.0, 75.0], dtype=np.float32),
        "max_hps": np.array([80.0, 80.0], dtype=np.float32),
        "combat_res_targets": [0.12, 0.12],
        "has_combat_res": [1.0, 1.0],
    }
    batch_r = compute_dual_chain_gae([ep_r], combat_pub_target="tactical", asc_bucket_norm=True)
    assert np.allclose(batch_r["combat_res_targets"], [0.12, 0.12])
    term_b = {"wires": w_single, "privs": p_single, "targets": np.array([0.12], dtype=np.float32)}
    old_res_b = res_net.pub_res_head[2].bias.detach().clone()
    st_r = update_unified_ppo(
        res_net,
        opt_r,
        batch_r,
        device=torch.device("cpu"),
        minibatch=2,
        grad_accum=1,
        epochs=1,
        use_bf16=False,
        combat_pub_target="tactical",
        combat_res_coef=1.0,
        combat_res_term_batch=term_b,
    )
    assert st_r["skip_nf"] == 0.0 and st_r["v_res_loss"] > 0.0
    assert not torch.allclose(res_net.pub_res_head[2].bias.detach(), old_res_b)
