"""Tests for Epoch 9 Unified long-run guardrails and Unified deploy/gate identity closure."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_lr_and_entropy_schedules() -> None:
    from slay_next.training.train_unified import _ent_multiplier, _lr_multiplier

    assert _lr_multiplier(0.0, "constant") == 1.0
    assert _lr_multiplier(0.9, "constant") == 1.0
    assert pytest.approx(_lr_multiplier(0.0, "cosine", warmup_frac=0.1, min_mult=0.2), abs=1e-6) == 0.1
    assert pytest.approx(_lr_multiplier(0.1, "cosine", warmup_frac=0.1, min_mult=0.2), abs=1e-6) == 1.0
    assert pytest.approx(_lr_multiplier(1.0, "cosine", warmup_frac=0.1, min_mult=0.2), abs=1e-6) == 0.2
    mid = _lr_multiplier(0.55, "cosine", warmup_frac=0.1, min_mult=0.2)
    assert pytest.approx(mid, abs=1e-6) == 0.6

    assert pytest.approx(_ent_multiplier(0.0, end_mult=0.5), abs=1e-6) == 1.0
    assert pytest.approx(_ent_multiplier(0.5, end_mult=0.5), abs=1e-6) == 0.75
    assert pytest.approx(_ent_multiplier(1.0, end_mult=0.5), abs=1e-6) == 0.5


def test_ema_model_warmup_clears_init_and_loads_strict() -> None:
    import torch
    from slay_next.models.unified_net import UnifiedConfig, UnifiedNet
    from slay_next.training.unified_ppo import EMAModel

    torch.manual_seed(7)
    cfg = UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128)
    net = UnifiedNet(cfg)
    ema = EMAModel(net, decay=0.95)
    assert ema.updates == 0

    with torch.no_grad():
        for p in net.parameters():
            p.add_(2.0)

    # Step 1: d = 0.0 -> exact copy of step-1 trained weights (zero Step-0 init leakage)
    ema.update(net)
    assert ema.updates == 1
    first_pname = next(k for k, _ in net.named_parameters())
    assert torch.allclose(ema.state_dict()[first_pname], net.state_dict()[first_pname], atol=1e-7)

    # Step 2: d = 1/4 = 0.25 -> 0.25 * old + 0.75 * new
    old_val = ema.state_dict()[first_pname].clone()
    with torch.no_grad():
        net.state_dict()[first_pname].add_(4.0)
    ema.update(net)
    assert ema.updates == 2
    expected = 0.25 * old_val + 0.75 * net.state_dict()[first_pname]
    assert torch.allclose(ema.state_dict()[first_pname], expected, atol=1e-6)

    # Ensure strictly tensor-only state_dict loads cleanly with strict=True
    target_net = UnifiedNet(cfg)
    target_net.load_state_dict(ema.state_dict(), strict=True)


def test_train_unified_resume_advances_seed_preserves_best_and_writes_metrics(tmp_path: Path) -> None:
    import torch

    ckpt_dir = tmp_path / "u_ckpt"
    base_cmd = [
        sys.executable,
        str(ROOT / "slay_next" / "training" / "train_unified.py"),
        "--d-model", "64",
        "--n-layers", "1",
        "--n-heads", "2",
        "--d-ff", "128",
        "--k-envs", "4",
        "--target-decisions", "64",
        "--minibatch", "32",
        "--grad-accum", "1",
        "--epochs", "1",
        "--combat-practice-frac", "0.0",
        "--tree-distill-frac", "0.0",
        "--eval-seeds", "2",
        "--eval-every", "1",
        "--ckpt-dir", str(ckpt_dir),
        "--device", "cpu",
    ]
    r1 = subprocess.run(base_cmd + ["--games", "4"], cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert r1.returncode == 0, f"run1 failed:\n{r1.stdout}\n{r1.stderr}"

    latest = ckpt_dir / "latest_unified.pt"
    metrics_p = ckpt_dir / "metrics.jsonl"
    assert latest.exists()
    assert metrics_p.exists()

    blob1 = torch.load(str(latest), map_location="cpu", weights_only=False)
    seed1 = int(blob1["next_seed"])
    full1 = int(blob1["full_runs_done"])
    best1 = float(blob1["best_pure_floor"])
    ema_u1 = int(blob1["ema_updates"])
    assert seed1 > 42001
    assert full1 >= 4
    assert best1 >= 0.0
    assert ema_u1 >= 1

    # Artificially inflate best_pure_floor in latest to ensure resume does not clobber a higher record
    blob1["best_pure_floor"] = 999.0
    torch.save(blob1, str(latest))

    r2 = subprocess.run(
        base_cmd + ["--games", "8", "--resume", str(latest)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert r2.returncode == 0, f"run2 failed:\n{r2.stdout}\n{r2.stderr}"

    blob2 = torch.load(str(latest), map_location="cpu", weights_only=False)
    assert int(blob2["next_seed"]) > seed1
    assert int(blob2["full_runs_done"]) >= 8
    assert float(blob2["best_pure_floor"]) == 999.0
    assert int(blob2["ema_updates"]) > ema_u1

    lines = [json.loads(ln) for ln in metrics_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    events = {row["event"] for row in lines}
    assert {"train", "eval", "done"}.issubset(events)


def test_unified_buildinfo_stamp_deploy_and_gate_forwarding(tmp_path: Path, monkeypatch) -> None:
    import torch
    from scripts import deploy_model as dm
    from scripts import parallel_real_run as prr
    from scripts import real_gate as rg
    from scripts import stamp_buildinfo as sb
    from slay_next.engine_version import SIM_VERSION

    dims = {"ai_model.onnx": 492, "macro_model.onnx": 860, "macro_critic.onnx": 491}
    monkeypatch.setattr(sb, "onnx_input_dim", lambda p: dims[os.path.basename(p)])

    for name in ("ai_model.onnx", "macro_model.onnx", "macro_critic.onnx", "unified_model.onnx"):
        (tmp_path / name).write_bytes(b"fake-" + name.encode("ascii"))

    uckpt = tmp_path / "best_pure_unified.pt"
    torch.save(
        {
            "sim_version": SIM_VERSION,
            "full_runs_done": 1200,
            "best_pure_floor": 24.5,
            "model_state_dict": {},
        },
        str(uckpt),
    )
    meta = dm.ckpt_metadata(str(uckpt))
    assert meta["iter"] == 1200
    assert meta["best_score"] == 24.5
    assert meta["sim_version"] == SIM_VERSION

    bi_path = tmp_path / "buildinfo.properties"
    info = sb.stamp(res_dir=str(tmp_path), tag="u-tag", ckpt_meta=meta, out=str(bi_path))
    u_sha = dm.sha256_of(str(tmp_path / "unified_model.onnx"))
    assert info["unified_onnx.sha256"] == u_sha

    jar = tmp_path / "stsai-mod.jar"
    with zipfile.ZipFile(jar, "w") as z:
        z.write(bi_path, "buildinfo.properties")
    monkeypatch.setattr(rg, "DEPLOYED_JAR", str(jar))
    jar_info = rg.read_jar_buildinfo()
    assert jar_info["unified_onnx_sha"] == u_sha[:16]

    assert rg.resolve_unified_mode({}) == "auto"
    assert rg.resolve_unified_mode({"STSAI_UNIFIED": "1"}) == "1"
    assert rg.resolve_unified_mode({"STSAI_UNIFIED": "1", "STSAI_JVM_ARGS": "-Dstsai.unified=0"}) == "0"

    monkeypatch.setenv("STSAI_UNIFIED", "1")
    monkeypatch.setattr(rg, "HISTORY", str(tmp_path / "hist.json"))
    entry = rg.make_entry(
        "u-tag",
        "pure",
        {
            "n": 10,
            "avg_floor": 20.0,
            "median_floor": 20.0,
            "p25_floor": 15.0,
            "p75_floor": 25.0,
            "max_floor": 35,
            "boss_reach": 1.0,
            "act1_clear": 0.9,
            "act2_clear": 0.5,
            "act3_clear": 0.0,
            "act4_reach": 0.0,
            "win_rate": 0.0,
            "heart_kills": 0,
            "ruby_rate": 0.0,
            "emerald_rate": 0.0,
            "sapphire_rate": 0.0,
            "floor_std": 4.0,
            "killers": {},
            "wall_hits": {},
        },
        calibrate=True,
    )
    assert entry["unified_onnx_sha"] == u_sha[:16]
    assert entry["unified_mode"] == "1"

    # Verify parallel_real_run forwards -Dstsai.unified=1
    launched_cmds = []

    class DummyProc:
        pid = 12345

        def poll(self):
            return None

    monkeypatch.setattr(prr.subprocess, "Popen", lambda cmd, **kw: (launched_cmds.append(cmd), DummyProc())[1])
    monkeypatch.setattr(prr, "instance_dir", lambda idx: str(tmp_path / "insts" / f"p{idx}"))
    (tmp_path / "insts" / "p1").mkdir(parents=True, exist_ok=True)
    wk = prr.Worker(1)
    wk.launch(seed="42")
    assert "-Dstsai.unified=1" in launched_cmds[0]


def test_sparse_unified_net_matches_dense_onnx_path_and_grads(tmp_path: Path) -> None:
    import torch
    import torch.nn.functional as F
    from slay_next.export.export_onnx import export_unified_onnx
    from slay_next.models.unified_net import (
        CAND_FEAT_DIM,
        N_CANDS,
        N_CORE,
        N_POOLS,
        POOL_CAP,
        POOL_FEAT_DIM,
        PRIV_DIM,
        TOK_FEAT_DIM,
        UnifiedConfig,
        UnifiedNet,
    )

    torch.manual_seed(123)
    cfg = UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128, use_sdpa=True)
    net = UnifiedNet(cfg).eval()

    B = 4
    ti = torch.zeros((B, N_CORE, 4), dtype=torch.int64)
    ti[:, 0, 0] = 1
    ti[:, 2:6, 0] = 3
    ti[:, 2:6, 1] = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [2, 4, 6, 8], [1, 3, 5, 7]])
    tf = torch.randn((B, N_CORE, TOK_FEAT_DIM), dtype=torch.float32) * 0.25

    pids = torch.zeros((B, N_POOLS, POOL_CAP), dtype=torch.int64)
    pids[0, 0, :3] = torch.tensor([1, 5, 9])
    pids[1, 1, :2] = torch.tensor([2, 7])
    # row 2 intentionally leaves all pools empty to cover empty-pool edge case
    pids[3, 4, :4] = torch.tensor([10, 11, 12, 13])
    pf = torch.randn((B, N_POOLS, POOL_CAP, POOL_FEAT_DIM), dtype=torch.float32) * 0.1
    pc = torch.tensor(
        [
            [3, 0, 0, 0, 0],
            [0, 2, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 4],
        ],
        dtype=torch.float32,
    )

    cr = torch.zeros((B, N_CANDS, 4), dtype=torch.int64) - 1
    cr[:, :, 0] = torch.arange(N_CANDS).unsqueeze(0)
    cr[:, :3, 1] = 2
    cr[:, :3, 3] = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9], [1, 4, 7]])
    cf = torch.randn((B, N_CANDS, CAND_FEAT_DIM), dtype=torch.float32) * 0.2
    cm = torch.zeros((B, N_CANDS), dtype=torch.float32)
    cm[0, :3] = 1.0
    cm[0, 75] = 1.0
    cm[1, 0] = 1.0  # single valid candidate
    # row 2 intentionally all-zero cand_mask edge case
    cm[3, :2] = 1.0

    md_mode = torch.tensor([1, 0, 1, 1], dtype=torch.int64)
    md_dec = torch.tensor([0, 8, 1, 5], dtype=torch.int64)  # mixed combat + macro
    priv = torch.randn((B, PRIV_DIM), dtype=torch.float32) * 0.1

    batch = {
        "tok_ints": ti,
        "tok_feats": tf,
        "pool_ids": pids,
        "pool_feats": pf,
        "pool_counts": pc,
        "cand_refs": cr,
        "cand_feats": cf,
        "cand_mask": cm,
        "mode": md_mode,
        "decision_type": md_dec,
        "priv_feats": priv,
    }

    def run_dense_reference(use_priv: bool):
        vs = cfg.vocab_size
        d = cfg.d_model
        kind = ti[:, :, 0].clamp(0, cfg.n_kinds - 1)
        ids = ti[:, :, 1].clamp(0, vs - 1)
        aux = ti[:, :, 3].clamp(0, vs - 1)
        content = net._content_table_emb(torch.float32)
        slot_ids = torch.arange(N_CORE).unsqueeze(0)
        e_core = net.core_norm(
            net.kind_emb(kind)
            + net.id_emb(ids)
            + net.aux_emb(aux)
            + net.slot_emb(slot_ids)
            + net.feat_proj(tf)
            + F.embedding(ids, content)
        )
        p_ids = pids.clamp(0, vs - 1)
        p_valid = (pids > 0).to(torch.float32).unsqueeze(-1)
        p_emb = net.id_emb(p_ids) + F.embedding(p_ids, content) + net.pool_feat_proj(pf)
        p_emb = (p_emb + net.bind_pool_out(F.gelu(net.bind_pool_in(p_emb)))) * p_valid
        p_mean = p_emb.sum(dim=2) / p_valid.sum(dim=2).clamp(min=1.0)
        p_tok = net.pool_norm(
            p_mean
            + net.pool_emb.unsqueeze(0)
            + torch.log1p(pc.clamp(min=0.0)).unsqueeze(-1) * net.pool_n.unsqueeze(0)
        )
        seq = torch.cat([e_core, p_tok], dim=1)
        src_pad = torch.cat([kind == 0, torch.zeros((B, N_POOLS), dtype=torch.bool)], dim=1)
        x = seq
        for block in net.blocks:
            x = block(x, src_pad)
        H = net.final_norm(x)
        valid_f = (~src_pad).to(H.dtype).unsqueeze(-1)
        g = (H * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
        g = g + net.dec_emb(md_dec) + net.mode_emb(md_mode)
        h_core = H[:, :N_CORE, :]

        zero_ref = net.none_ref.view(1, 1, d).expand(B, N_CANDS, d)
        ref_a = cr[:, :, 1]
        ref_b = cr[:, :, 2]
        ha = torch.where((ref_a >= 0).unsqueeze(-1), torch.gather(h_core, 1, ref_a.clamp(0, N_CORE - 1).unsqueeze(-1).expand(-1, -1, d)), zero_ref)
        hb = torch.where((ref_b >= 0).unsqueeze(-1), torch.gather(h_core, 1, ref_b.clamp(0, N_CORE - 1).unsqueeze(-1).expand(-1, -1, d)), zero_ref)
        act_e = net.act_emb(cr[:, :, 0]) + net.cand_id_emb(cr[:, :, 3].clamp(0, vs - 1)) + F.embedding(cr[:, :, 3].clamp(0, vs - 1), content) + net.cand_feat_proj(cf)
        zc = torch.cat([ha, hb, act_e, g.unsqueeze(1).expand(-1, N_CANDS, -1)], dim=-1)
        is_macro = net._is_macro_decision(md_dec).unsqueeze(1)
        score = torch.where(is_macro, net.cand_mlp_macro(zc).squeeze(-1), net.cand_mlp_combat(zc).squeeze(-1))
        fh = net.fh_pred(zc.detach() if cfg.fh_detach else zc)
        res = net.fh_res(fh.detach()).squeeze(-1)
        score = score + torch.where(is_macro, torch.zeros_like(res), res)
        logits = score.masked_fill(cm < 0.5, -1e9)
        v_pub, _, _ = net.pub_value_heads(g, md_dec, hl_detach=True, compute_hl=use_priv)
        v_priv, _, _, _ = net.value_heads(g, md_dec, priv, hl_detach=True, use_priv=use_priv)
        return logits, v_pub, v_priv, fh

    # 1. Forward parity
    out_sp = net(batch, hl_detach=True, use_priv=True)
    d_logits, d_vpub, d_vpriv, d_fh = run_dense_reference(use_priv=True)
    assert torch.allclose(out_sp["logits"], d_logits, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_sp["v_pub"], d_vpub, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_sp["v_priv"], d_vpriv, atol=1e-5, rtol=1e-5)
    valid_combat = (cm >= 0.5) & ((md_dec == 0) | (md_dec == 8)).unsqueeze(1)
    assert torch.allclose(out_sp["fh"][valid_combat], d_fh[valid_combat], atol=1e-5, rtol=1e-5)

    # 2. Backward gradient parity
    net.zero_grad(set_to_none=True)
    loss_sp = (out_sp["logits"] * cm).sum() + out_sp["v_pub"].sum() + out_sp["v_priv"].sum() + out_sp["fh"][valid_combat].sum()
    loss_sp.backward()
    grads_sp = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}

    net.zero_grad(set_to_none=True)
    d_logits2, d_vpub2, d_vpriv2, d_fh2 = run_dense_reference(use_priv=True)
    loss_dn = (d_logits2 * cm).sum() + d_vpub2.sum() + d_vpriv2.sum() + d_fh2[valid_combat].sum()
    loss_dn.backward()
    grads_dn = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}

    assert set(grads_sp.keys()) == set(grads_dn.keys())
    for n in grads_sp:
        assert torch.allclose(grads_sp[n], grads_dn[n], atol=1e-4, rtol=1e-4), f"grad mismatch in {n}"

    # 3. ONNX export passes when use_sdpa=True
    onnx_out = tmp_path / "sdpa_unified.onnx"
    res = export_unified_onnx(net, str(onnx_out))
    assert res["max_diff_logits"] < 1e-4
    assert res["max_diff_value"] < 1e-4
    assert all(b.use_sdpa for b in net.blocks)


def test_batched_evaluate_pure_unified_deterministic() -> None:
    import torch
    import sts_rust_engine as sts
    from slay_next.models.unified_net import UnifiedConfig, UnifiedNet
    from slay_next.training.train_unified import evaluate_pure_unified

    torch.manual_seed(11)
    net = UnifiedNet(UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128, use_sdpa=True))
    m1 = evaluate_pure_unified(sts, net, torch.device("cpu"), n_seeds=3, seed_base=202601, use_bf16=False)
    m2 = evaluate_pure_unified(sts, net, torch.device("cpu"), n_seeds=3, seed_base=202601, use_bf16=False)
    assert m1 == m2
