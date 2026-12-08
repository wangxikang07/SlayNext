"""Wave 4 unit, parity, zero-drift, ONNX contract & Reanalyze tests."""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch

from slay_next.models.unified_net import (
    UnifiedConfig,
    UnifiedNet,
    UnifiedOnnxWrapper,
    load_unified_state_dict_compat,
)
from slay_next.training.muon import HybridMuonAdam
from slay_next.training.reanalyze_worker import run_frontier_reanalyze_step
from slay_next.training.unified_ppo import (
    UNIFIED_WIRE_BYTES,
    _WIRE_DTYPE,
    CombatPracticeReservoir,
    FightEndCenter,
    ascension_to_tier,
    compute_dual_chain_gae,
)
from tools.grow_model import grow_width


def _make_dummy_batch(ascs: list[int], device: torch.device) -> dict[str, torch.Tensor]:
    B = len(ascs)
    tok_ints = torch.zeros((B, 36, 4), dtype=torch.long, device=device)
    tok_feats = torch.zeros((B, 36, 32), dtype=torch.float32, device=device)
    for i, a in enumerate(ascs):
        tok_ints[i, 0] = torch.tensor([1, 744, 0, 0], device=device)
        tok_ints[i, 1] = torch.tensor([2, 0, 0, 0], device=device)
        tok_ints[i, 2] = torch.tensor([3, 10, 0, 0], device=device)
        tok_ints[i, 12] = torch.tensor([4, 380, 0, 0], device=device)
        tok_feats[i, 0, 0] = 0.75
        tok_feats[i, 1, 16] = float(a) / 20.0
    pool_ids = torch.zeros((B, 5, 48), dtype=torch.long, device=device)
    pool_ids[:, 3, 0] = 10
    pool_ids[:, 4, 0] = 500
    pool_feats = torch.zeros((B, 5, 48, 4), dtype=torch.float32, device=device)
    pool_counts = torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0]] * B, dtype=torch.float32, device=device)
    cand_refs = torch.zeros((B, 76, 4), dtype=torch.long, device=device)
    cand_refs[:, 0] = torch.tensor([0, 2, 12, 10], device=device)
    cand_refs[:, 75] = torch.tensor([75, 1, -1, 700], device=device)
    cand_feats = torch.zeros((B, 76, 16), dtype=torch.float32, device=device)
    cand_mask = torch.zeros((B, 76), dtype=torch.float32, device=device)
    cand_mask[:, 0] = 1.0
    cand_mask[:, 75] = 1.0
    return {
        "tok_ints": tok_ints,
        "tok_feats": tok_feats,
        "pool_ids": pool_ids,
        "pool_feats": pool_feats,
        "pool_counts": pool_counts,
        "cand_refs": cand_refs,
        "cand_feats": cand_feats,
        "cand_mask": cand_mask,
        "mode": torch.ones((B,), dtype=torch.long, device=device),
        "decision_type": torch.zeros((B,), dtype=torch.long, device=device),
        "pw_ints": torch.zeros((B, 32, 2), dtype=torch.long, device=device),
        "pw_feats": torch.zeros((B, 32, 4), dtype=torch.float32, device=device),
        "mv_ints": torch.zeros((B, 16, 2), dtype=torch.long, device=device),
        "mv_feats": torch.zeros((B, 16, 8), dtype=torch.float32, device=device),
    }


def test_wave4a_asc_film_zero_drift_warmstart_growth_muon_and_onnx() -> None:
    torch.manual_seed(123)
    dev = torch.device("cpu")
    base_cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, use_asc_film=False)
    base_net = UnifiedNet(base_cfg).eval()

    film_cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, use_asc_film=True, asc_film_hidden=48)
    film_net = UnifiedNet(film_cfg).eval()
    notes = load_unified_state_dict_compat(film_net, base_net.state_dict())
    assert any("asc_film_mlp" in n for n in notes)

    # 1) Zero-drift warmstart across A0, A5, A10, A15, A20!
    batch = _make_dummy_batch([0, 5, 10, 15, 20], dev)
    with torch.no_grad():
        o_base = base_net(batch, use_priv=False, compute_aux=False)
        o_film = film_net(batch, use_priv=False, compute_aux=False)
    assert torch.allclose(o_base["logits"], o_film["logits"], atol=1e-6)
    assert torch.allclose(o_base["value"], o_film["value"], atol=1e-6)

    # 2) Perturb FiLM output -> A0 vs A20 outputs diverge cleanly, dense == packed, grow_width is zero-drift
    with torch.no_grad():
        assert film_net.asc_film_mlp is not None
        film_net.asc_film_mlp[2].weight.normal_(0.0, 0.2)
        film_net.asc_film_mlp[2].bias.normal_(0.0, 0.1)
        o_p = film_net._forward_packed_path(batch, use_priv=False, compute_aux=False, use_jagged=False)
        o_d = film_net.forward_static_infer(batch, use_priv=False)
    assert torch.allclose(o_p["logits"], o_d["logits"], atol=1e-5)
    assert torch.allclose(o_p["value"], o_d["value"], atol=1e-5)
    assert not torch.allclose(o_p["value"][0], o_p["value"][4], atol=1e-4), "A0 and A20 must diverge after FiLM activation"

    # 3) Zero-drift grow_width preserves FiLM outputs
    grown = grow_width(film_net, d_new=96, n_heads_new=3, d_ff_new=192).eval()
    with torch.no_grad():
        o_g = grown(batch, use_priv=False, compute_aux=False)
    assert torch.allclose(o_p["logits"], o_g["logits"], atol=1e-4)
    assert torch.allclose(o_p["value"], o_g["value"], atol=1e-4)

    # 4) HybridMuonAdam routes asc_film_mlp (hidden=48 < 64) cleanly to AdamW, NOT Muon
    from slay_next.training.muon import select_muon_params
    muon_params = {id(p) for _, p, _ in select_muon_params(film_net, min_dim=64)}
    for p in film_net.asc_film_mlp.parameters():
        assert id(p) not in muon_params, "asc_film_mlp must route to AdamW to avoid zero-init Muon shock"

    # 5) ONNX export verifies strict 9 public / 0 priv inputs and ORT parity
    ort = pytest.importorskip("onnxruntime")
    wrapper = UnifiedOnnxWrapper(film_net).eval()
    md = torch.stack([batch["mode"], batch["decision_type"]], dim=-1)
    inputs_t = (
        batch["tok_ints"],
        batch["tok_feats"],
        batch["pool_ids"],
        batch["pool_feats"],
        batch["pool_counts"],
        batch["cand_refs"],
        batch["cand_feats"],
        batch["cand_mask"],
        md,
        batch["pw_ints"],
        batch["pw_feats"],
        batch["mv_ints"],
        batch["mv_feats"],
    )
    in_names = [
        "tok_ints", "tok_feats", "pool_ids", "pool_feats", "pool_counts",
        "cand_refs", "cand_feats", "cand_mask", "mode_decision",
        "pw_ints", "pw_feats", "mv_ints", "mv_feats",
    ]
    with tempfile.TemporaryDirectory() as td:
        onnx_path = Path(td) / "wave4_film.onnx"
        torch.onnx.export(
            wrapper,
            inputs_t,
            str(onnx_path),
            input_names=in_names,
            output_names=["logits", "value"],
            dynamic_axes={n: {0: "batch"} for n in in_names + ["logits", "value"]},
            opset_version=17,
            dynamo=False,
        )
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        got_names = [i.name for i in sess.get_inputs()]
        assert got_names == in_names
        assert all("priv" not in n.lower() for n in got_names)
        ort_out = sess.run(None, {n: t.numpy() for n, t in zip(in_names, inputs_t)})
        assert np.max(np.abs(ort_out[0] - o_p["logits"].numpy())) < 1e-4
        assert np.max(np.abs(ort_out[1].reshape(-1) - o_p["value"].numpy())) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Jagged FA2 parity check")
def test_wave4a_asc_film_jagged_cuda_parity() -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda")
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, use_sdpa=True, use_asc_film=True)
    net = UnifiedNet(cfg).to(dev).eval()
    with torch.no_grad():
        assert net.asc_film_mlp is not None
        net.asc_film_mlp[2].weight.normal_(0.0, 0.15)
        net.asc_film_mlp[2].bias.normal_(0.0, 0.05)
    batch = _make_dummy_batch([0, 5, 10, 15, 20], dev)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        o_p = net._forward_packed_path(batch, use_priv=False, compute_aux=False, use_jagged=False)
        o_j = net._forward_packed_path(batch, use_priv=False, compute_aux=False, use_jagged=True)
    assert torch.max(torch.abs(o_p["logits"].float() - o_j["logits"].float())).item() < 2e-2
    assert torch.max(torch.abs(o_p["value"].float() - o_j["value"].float())).item() < 2e-2


def test_wave4a_fight_center_tier_isolation_and_asc_bucket_gae() -> None:
    assert [ascension_to_tier(a) for a in (0, 1, 4, 5, 9, 10, 14, 15, 18, 19, 20)] == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]

    fc = FightEndCenter(decay=0.9)
    fc.update(1, 2.0, asc_tier=0)
    fc.update(1, 0.4, asc_tier=5)
    assert np.isclose(fc.get(1, asc_tier=0), 2.0)
    assert np.isclose(fc.get(1, asc_tier=5), 0.4)
    # Unseen tier falls back to global Act EMA
    assert np.isclose(fc.get(1, asc_tier=3), fc.get(1))
    sd = fc.state_dict()
    fc2 = FightEndCenter()
    fc2.load_state_dict(sd)
    assert np.isclose(fc2.get(1, asc_tier=0), 2.0)
    assert np.isclose(fc2.get(1, asc_tier=5), 0.4)

    def _make_ep(asc: int, base_rew: float, n_steps: int = 20) -> dict:
        w = np.zeros((n_steps,), dtype=_WIRE_DTYPE)
        for i in range(n_steps):
            w[i]["mode_decision"] = [1, 1]
            w[i]["tok_ints"][0] = [1, 744, 0, 0]
            w[i]["tok_ints"][1] = [2, 0, 0, 0]
            w[i]["tok_feats"][1, 16] = float(asc) / 20.0
            w[i]["cand_mask"][0] = 1.0
            w[i]["cand_mask"][1] = 1.0
        return {
            "wires": np.frombuffer(w.tobytes(), dtype=np.uint8).reshape(n_steps, UNIFIED_WIRE_BYTES),
            "privs": np.zeros((n_steps, 48), dtype=np.float32),
            "actions": np.zeros((n_steps,), dtype=np.int64),
            "log_probs": np.full((n_steps,), -0.693, dtype=np.float32),
            "values": np.zeros((n_steps,), dtype=np.float32),
            "rewards": np.linspace(base_rew, base_rew + 0.5, n_steps, dtype=np.float32),
            "acts": np.ones((n_steps,), dtype=np.int32),
            "floors": np.arange(1, n_steps + 1, dtype=np.float32),
            "hps": np.full((n_steps,), 80.0, dtype=np.float32),
            "max_hps": np.full((n_steps,), 80.0, dtype=np.float32),
            "mode": 1,
            "is_win": False,
            "final_hp": 80.0,
            "final_max_hp": 80.0,
            "final_floor": float(n_steps),
        }

    # A0 has huge positive returns (+10), A20 has negative returns (-10):
    # without bucketing A20 advantages are all negative; WITH asc_bucket_norm both tiers are zero-mean!
    eps = [_make_ep(0, 10.0, 20), _make_ep(20, -10.0, 20)]
    b_unbucketed = compute_dual_chain_gae(eps, asc_bucket_norm=False)
    b_bucketed = compute_dual_chain_gae(eps, asc_bucket_norm=True)
    assert float(b_unbucketed["advantages"][20:].mean()) < -0.5
    assert abs(float(b_bucketed["advantages"][:20].mean())) < 1e-4
    assert abs(float(b_bucketed["advantages"][20:].mean())) < 1e-4


def test_wave4b_frontier_reanalyze_step_end_to_end() -> None:
    import sts_rust_engine as sts

    torch.manual_seed(99)
    cfg = UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, use_asc_film=True)
    net = UnifiedNet(cfg)
    teacher = UnifiedNet(cfg).eval()
    teacher.load_state_dict(net.state_dict())
    opt = HybridMuonAdam(net, adam_lr=1e-2, muon_lr=1e-2, min_dim=64)

    # Collect real combat snapshots from RustVecUnifiedEnv into reservoir
    vec = sts.RustVecUnifiedEnv(k_envs=8, base_seed=50101, scaffold_keys=0, ascension_level=5)
    reservoir = CombatPracticeReservoir(cap_per_cat=64)
    for _ in range(15):
        vec.encode_batch(None)
        step_out = vec.step_batch([0] * 8)
        captured_snaps = step_out[-1]
        for _, snap in captured_snaps:
            reservoir.add(snap)
        if len(reservoir) >= 8:
            break
    assert len(reservoir) >= 4, "expected real battle snapshots from RustVecUnifiedEnv"

    before = net.cand_mlp_combat[-1].weight.detach().clone()
    stats = run_frontier_reanalyze_step(
        sts,
        net,
        teacher,
        opt,
        reservoir,
        device="cpu",
        n_samples=6,
        sims=4,
        kl_coef=0.5,
        uncertainty_gate=1.01,  # force search execution on every sample
        use_bf16=False,
        seed=777,
    )
    assert stats["reanalyze_skip_nf"] == 0.0
    assert stats["reanalyze_n"] >= 1.0
    assert np.isfinite(stats["reanalyze_kl"])
    assert not torch.allclose(net.cand_mlp_combat[-1].weight, before), "Reanalyze KL step must update policy weights"
    # Audit H2: no stale grads left on net, and LR restored cleanly
    assert all(p.grad is None for p in net.parameters()), "Reanalyze must zero_grad after step (H2)"
    assert np.isclose(opt.muon.lr, 1e-2) and np.isclose(opt.param_groups[0]["lr"], 1e-2)


def test_wave4_audit_regressions_import_resume_act4_weight_and_thread_safe_reservoir() -> None:
    """Verify Audit C1 (train_unified import), C2 (reservoir lock), M2 (act4 priority), L2/L3."""
    from slay_next.training.muon import select_muon_params
    from slay_next.training.reanalyze_worker import _category_frontier_weight
    from slay_next.training.train_unified import resolve_resume_model_config

    # Audit C1 + resolve_resume_model_config both directions
    c1 = resolve_resume_model_config(
        {"use_asc_film": True},
        eff_use_sdpa=False,
        eff_hl_mode="off",
        eff_pub_value_mode="mse",
        eff_pub_hl_c_max=None,
        use_factored_macro_critic=False,
        use_synergy_attn=False,
        synergy_scope=None,
        use_proto_pool=False,
        use_asc_film=False,
    )
    assert c1.use_asc_film is True
    c2 = resolve_resume_model_config(
        {},
        eff_use_sdpa=False,
        eff_hl_mode="off",
        eff_pub_value_mode="mse",
        eff_pub_hl_c_max=None,
        use_factored_macro_critic=False,
        use_synergy_attn=False,
        synergy_scope=None,
        use_proto_pool=False,
        use_asc_film=True,
    )
    assert c2.use_asc_film is True

    # Audit M2: "act4" strictly outranks "act3_boss" and "act2_boss"
    assert _category_frontier_weight("act4") > _category_frontier_weight("act3_boss")
    assert _category_frontier_weight("act4") > _category_frontier_weight("act2_boss")

    # Audit L3: asc_film_ excluded from Muon even when min_dim=8
    net = UnifiedNet(UnifiedConfig(d_model=64, n_heads=2, n_layers=1, d_ff=128, use_asc_film=True))
    m_names = {n for n, _, _ in select_muon_params(net, min_dim=8)}
    assert all(not n.startswith("asc_film_") for n in m_names)

    # Audit L2: FightEndCenter.load_state_dict ignores non-finite and malformed keys
    fc = FightEndCenter()
    fc.load_state_dict({"ema": {1: float("nan"), 2: 1.5}, "tier_ema": {"bad": 1.0, "1:0": float("inf"), "2:3": 0.9}})
    assert 1 not in fc.ema and fc.get(2) == 1.5
    assert (2, 3) in fc.tier_ema and np.isclose(fc.get(2, 3), 0.9)

    # Audit C2: snapshot_buckets returns isolated copies
    res = CombatPracticeReservoir(cap_per_cat=8)
    class _S:
        category = "act4"
    res.add(_S())
    snap = res.snapshot_buckets()
    assert len(snap["act4"]) == 1
    res.add(_S())
    assert len(snap["act4"]) == 1 and len(res) == 2

