"""Unit tests for Wave S2-B train_unified CLI/config resolution, scout recipe, and async aux ingest."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import SIM_VERSION  # noqa: E402
from slay_next.models.factory import UnifiedConfig, UnifiedV2Config, build_unified_model, config_from_dict  # noqa: E402
from slay_next.models.unified_net import FH_DIMS, N_CANDS, PRIV_DIM  # noqa: E402
from slay_next.training import train_unified as tu  # noqa: E402
from slay_next.training.macro_replay import UnifiedAuxReplayBuffer  # noqa: E402
from slay_next.training.unified_ppo import UNIFIED_WIRE_BYTES  # noqa: E402


def _make_synthetic_step(
    n_eps: int,
    steps_per_ep: int,
    *,
    seed: int,
    fh_dims: int = FH_DIMS,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    episodes: list[dict[str, Any]] = []
    total = n_eps * steps_per_ep
    for _ in range(n_eps):
        wires = rng.integers(0, 256, size=(steps_per_ep, UNIFIED_WIRE_BYTES), dtype=np.uint8)
        episodes.append({"wires": wires, "_buf_pair": (wires, np.empty((steps_per_ep, PRIV_DIM), dtype=np.float32))})

    dec = np.tile(np.asarray([0, 1, 3, 5, 8], dtype=np.int32), (total + 4) // 5)[:total]
    cand_mask = np.full((total, N_CANDS), -1e9, dtype=np.float32)
    cand_mask[:, 0] = 1.0
    cand_mask[np.arange(total) % 2 == 1, 1] = 1.0
    cand_mask[np.arange(total) % 3 == 0, 2] = 1.0

    train_batch: dict[str, np.ndarray] = {
        "actions": rng.integers(0, N_CANDS, size=(total,), dtype=np.int64),
        "decision_type": dec,
        "cand_mask": cand_mask,
        "priv_feats": rng.normal(size=(total, PRIV_DIM)).astype(np.float32),
        "returns": rng.normal(size=(total,)).astype(np.float32),
        "pub_returns": rng.normal(loc=0.5, scale=0.4, size=(total,)).astype(np.float32),
        "aux_targets": rng.normal(size=(total, 2)).astype(np.float32),
        "fh_targets": rng.normal(size=(total, fh_dims)).astype(np.float32),
        "factored_targets": rng.normal(size=(total, 3)).astype(np.float32),
        "has_factored": (rng.random(total) > 0.5).astype(np.float32),
        "tree_pis": rng.dirichlet(np.ones(N_CANDS), size=total).astype(np.float32),
        "has_tree_pi": (rng.random(total) > 0.7).astype(np.float32),
        "advantages": rng.normal(size=(total,)).astype(np.float32),
    }
    return episodes, train_batch


def test_cli_v2_speed_s2_flags_default_none_and_parse() -> None:
    ap = tu.build_arg_parser()
    defaults = ap.parse_args([])
    assert defaults.d_cand is None
    assert defaults.d_ff_cand is None
    assert defaults.n_heads_cand is None
    assert defaults.pw_mv_mode is None

    parsed = ap.parse_args(
        [
            "--arch-version",
            "v2",
            "--d-cand",
            "128",
            "--d-ff-cand",
            "256",
            "--n-heads-cand",
            "2",
            "--pw-mv-mode",
            "owner_scatter",
        ]
    )
    assert parsed.d_cand == 128
    assert parsed.d_ff_cand == 256
    assert parsed.n_heads_cand == 2
    assert parsed.pw_mv_mode == "owner_scatter"
    assert tu.validate_train_args(parsed) == []

    with pytest.raises(SystemExit):
        ap.parse_args(["--pw-mv-mode", "invalid_mode"])


def test_validate_train_args_v1_rejects_and_v2_checks_dims() -> None:
    ap = tu.build_arg_parser()

    for flag in (
        ["--d-cand", "128"],
        ["--d-ff-cand", "256"],
        ["--n-heads-cand", "2"],
        ["--pw-mv-mode", "owner_scatter"],
    ):
        errs_default = tu.validate_train_args(ap.parse_args(flag))
        assert any("only supported for arch_version=v2" in e for e in errs_default)
        errs_v1 = tu.validate_train_args(ap.parse_args(["--arch-version", "v1", *flag]))
        assert any("only supported for arch_version=v2" in e for e in errs_v1)
        errs_res_v1 = tu.validate_train_args(
            ap.parse_args(["--resume", "ckpt_v1.pt", *flag]),
            resolved_cfg=UnifiedConfig(),
        )
        assert any("only supported for arch_version=v2" in e for e in errs_res_v1)

    # Pre-resume without explicit --arch-version defers v1/v2 check to resolve_resume_model_config
    assert tu.validate_train_args(ap.parse_args(["--resume", "ckpt_v2.pt", "--d-cand", "128"])) == []
    # Explicit --arch-version v1 with --resume fails fast
    assert tu.validate_train_args(ap.parse_args(["--resume", "ckpt_v1.pt", "--arch-version", "v1", "--d-cand", "128"]))

    # v2 divisibility and non-positive checks
    bad_div = ap.parse_args(["--arch-version", "v2", "--d-cand", "128", "--n-heads-cand", "3"])
    assert any("divisible" in e for e in tu.validate_train_args(bad_div))

    bad_default_heads = ap.parse_args(["--arch-version", "v2", "--d-model", "256", "--n-heads", "4", "--d-cand", "130"])
    assert any("divisible" in e for e in tu.validate_train_args(bad_default_heads))

    bad_cand_heads = ap.parse_args(["--arch-version", "v2", "--d-model", "256", "--n-heads", "4", "--n-heads-cand", "3"])
    assert any("divisible" in e for e in tu.validate_train_args(bad_cand_heads))

    for bad_flag in (
        ["--arch-version", "v2", "--d-cand", "0"],
        ["--arch-version", "v2", "--d-ff-cand", "-64"],
        ["--arch-version", "v2", "--n-heads-cand", "0"],
    ):
        errs = tu.validate_train_args(ap.parse_args(bad_flag))
        assert any("> 0" in e for e in errs)


def test_fresh_model_config_forwards_v2_cand_and_pw_mv_mode() -> None:
    ap = tu.build_arg_parser()
    args_def = ap.parse_args(["--arch-version", "v2"])
    cfg_d_def = tu._build_fresh_model_config_dict(
        args_def,
        eff_arch_fresh="v2",
        eff_use_sdpa=True,
        eff_pub_value_mode="blend",
        eff_hl_mode="calibrated",
        eff_pub_hl_c_max=None,
        eff_synergy_scope="all",
    )
    assert "d_cand" not in cfg_d_def
    assert "d_ff_cand" not in cfg_d_def
    assert "n_heads_cand" not in cfg_d_def
    assert cfg_d_def["pw_mv_mode"] == "cross_attn"
    cfg_def = config_from_dict(cfg_d_def)
    assert isinstance(cfg_def, UnifiedV2Config)
    assert cfg_def.d_cand is None
    assert cfg_def.d_ff_cand is None
    assert cfg_def.n_heads_cand is None
    assert cfg_def.pw_mv_mode == "cross_attn"

    args_scout = ap.parse_args(
        [
            "--arch-version",
            "v2",
            "--d-model",
            "256",
            "--n-layers",
            "4",
            "--n-heads",
            "4",
            "--d-ff",
            "768",
            "--d-cand",
            "128",
            "--d-ff-cand",
            "256",
            "--n-heads-cand",
            "2",
            "--pw-mv-mode",
            "owner_scatter",
        ]
    )
    cfg_d_scout = tu._build_fresh_model_config_dict(
        args_scout,
        eff_arch_fresh="v2",
        eff_use_sdpa=True,
        eff_pub_value_mode="blend",
        eff_hl_mode="calibrated",
        eff_pub_hl_c_max=None,
        eff_synergy_scope="all",
    )
    assert cfg_d_scout["d_cand"] == 128
    assert cfg_d_scout["d_ff_cand"] == 256
    assert cfg_d_scout["n_heads_cand"] == 2
    assert cfg_d_scout["pw_mv_mode"] == "owner_scatter"
    cfg_scout = config_from_dict(cfg_d_scout)
    assert isinstance(cfg_scout, UnifiedV2Config)
    assert cfg_scout.d_cand == 128
    assert cfg_scout.d_ff_cand == 256
    assert cfg_scout.n_heads_cand == 2
    assert cfg_scout.pw_mv_mode == "owner_scatter"


def test_resolve_resume_model_config_v1_rejects_and_v2_checks_conflicts() -> None:
    common_kw: dict[str, Any] = dict(
        eff_use_sdpa=False,
        eff_hl_mode="calibrated",
        eff_pub_value_mode="blend",
        eff_pub_hl_c_max=None,
        use_factored_macro_critic=True,
        use_synergy_attn=False,
        synergy_scope=None,
        use_proto_pool=False,
        use_asc_film=True,
        use_combat_res_head=False,
        use_factored_combat_critic=True,
    )

    v1_raw = UnifiedConfig(d_model=64, n_layers=2, n_heads=2, d_ff=128, use_sdpa=False).to_dict()
    for bad_kw in (
        {"d_cand": 128},
        {"d_ff_cand": 256},
        {"n_heads_cand": 2},
        {"pw_mv_mode": "owner_scatter"},
    ):
        with pytest.raises(ValueError, match="only supported for arch_version=v2"):
            tu.resolve_resume_model_config(v1_raw, **common_kw, **bad_kw)

    # Legacy v2 checkpoint without explicit d_cand/d_ff_cand/n_heads_cand/pw_mv_mode
    v2_legacy_raw = {
        "arch_version": "v2",
        "d_model": 384,
        "n_layers": 6,
        "n_heads": 6,
        "d_ff": 1024,
    }
    res_legacy = tu.resolve_resume_model_config(v2_legacy_raw, **common_kw)
    assert isinstance(res_legacy, UnifiedV2Config)
    assert res_legacy.d_cand is None
    assert res_legacy.d_ff_cand is None
    assert res_legacy.n_heads_cand is None
    assert res_legacy.pw_mv_mode == "cross_attn"

    # Matching explicit CLI dims preserve None for absent ckpt cand dims
    res_legacy_match = tu.resolve_resume_model_config(
        v2_legacy_raw,
        **common_kw,
        d_cand=384,
        d_ff_cand=1024,
        n_heads_cand=6,
        pw_mv_mode="cross_attn",
    )
    assert isinstance(res_legacy_match, UnifiedV2Config)
    assert res_legacy_match.d_cand is None
    assert res_legacy_match.d_ff_cand is None
    assert res_legacy_match.n_heads_cand is None
    assert res_legacy_match.pw_mv_mode == "cross_attn"

    # Mismatches against legacy v2 defaults raise ValueError
    with pytest.raises(ValueError, match="--d-cand"):
        tu.resolve_resume_model_config(v2_legacy_raw, **common_kw, d_cand=128)
    with pytest.raises(ValueError, match="--d-ff-cand"):
        tu.resolve_resume_model_config(v2_legacy_raw, **common_kw, d_ff_cand=256)
    with pytest.raises(ValueError, match="--n-heads-cand"):
        tu.resolve_resume_model_config(v2_legacy_raw, **common_kw, n_heads_cand=2)
    with pytest.raises(ValueError, match="--pw-mv-mode"):
        tu.resolve_resume_model_config(v2_legacy_raw, **common_kw, pw_mv_mode="owner_scatter")

    # Scout v2 checkpoint with explicit cand dims & owner_scatter
    v2_scout_raw = UnifiedV2Config(
        d_model=256,
        n_layers=4,
        n_heads=4,
        d_ff=768,
        d_cand=128,
        d_ff_cand=256,
        n_heads_cand=2,
        pw_mv_mode="owner_scatter",
        use_sdpa=False,
    ).to_dict()

    res_scout_none = tu.resolve_resume_model_config(v2_scout_raw, **common_kw, no_pw_mv=True)
    assert isinstance(res_scout_none, UnifiedV2Config)
    assert res_scout_none.d_cand == 128
    assert res_scout_none.d_ff_cand == 256
    assert res_scout_none.n_heads_cand == 2
    assert res_scout_none.pw_mv_mode == "owner_scatter"
    assert res_scout_none.use_pw_mv is False

    res_scout_match = tu.resolve_resume_model_config(
        v2_scout_raw,
        **common_kw,
        d_cand=128,
        d_ff_cand=256,
        n_heads_cand=2,
        pw_mv_mode="owner_scatter",
    )
    assert isinstance(res_scout_match, UnifiedV2Config)
    assert res_scout_match.d_cand == 128
    assert res_scout_match.d_ff_cand == 256
    assert res_scout_match.n_heads_cand == 2
    assert res_scout_match.pw_mv_mode == "owner_scatter"

    for conflict_kw in (
        {"d_cand": 256},
        {"d_ff_cand": 768},
        {"n_heads_cand": 4},
        {"pw_mv_mode": "cross_attn"},
    ):
        with pytest.raises(ValueError, match="conflicts with resumed checkpoint"):
            tu.resolve_resume_model_config(v2_scout_raw, **common_kw, **conflict_kw)


def test_scout_recipe_loads_validates_and_matches_resume_config() -> None:
    recipe_path = ROOT / "configs" / "recipes" / "epoch16_waveC_v2_256x4_scout.json"
    assert recipe_path.is_file()
    ap = tu.build_arg_parser()
    args, info = tu.load_and_apply_recipe(ap, ["--recipe", str(recipe_path)])
    assert len(info["recipe_sha256"]) == 64

    assert args.arch_version == "v2"
    assert args.d_model == 256
    assert args.n_layers == 4
    assert args.n_heads == 4
    assert args.d_ff == 768
    assert args.d_cand == 128
    assert args.n_heads_cand == 2
    assert args.d_ff_cand == 256
    assert args.pw_mv_mode == "owner_scatter"
    assert args.k_envs == 512
    assert args.target_decisions == 8192
    assert args.minibatch == 1024
    assert args.grad_accum == 2
    assert args.epochs == 2
    assert args.batch_stage_schedule == "0.50:2"
    assert args.compile == "on"
    assert args.pipeline == "sync"
    assert args.save_every == 20
    assert args.ckpt_dir == "checkpoints/epoch16_waveC_v2_256x4_scout"
    assert args.export_onnx == "checkpoints/epoch16_waveC_v2_256x4_scout/unified_model.onnx"
    assert args.resume == "checkpoints/epoch16_waveC_v2_256x4_scout/stage1_v2.pt"
    assert args.kickstart_teacher == "checkpoints/epoch16_waveC_v2_256x4_scout/stage1_v2.pt"
    assert args.lr == pytest.approx(7e-5)
    assert args.muon_lr == pytest.approx(3.5e-4)
    assert tu.validate_train_args(args) == []

    scout_cfg = UnifiedV2Config(
        d_model=256,
        n_layers=4,
        n_heads=4,
        d_ff=768,
        d_cand=128,
        d_ff_cand=256,
        n_heads_cand=2,
        pw_mv_mode="owner_scatter",
    )
    resolved = tu.resolve_resume_model_config(
        scout_cfg.to_dict(),
        eff_use_sdpa=bool(args.use_sdpa),
        eff_hl_mode=str(args.hl_mode),
        eff_pub_value_mode=str(args.pub_value_mode),
        eff_pub_hl_c_max=None,
        use_factored_macro_critic=bool(args.use_factored_macro_critic),
        use_synergy_attn=bool(args.use_synergy_attn),
        synergy_scope=args.synergy_scope,
        use_proto_pool=bool(args.use_proto_pool),
        use_asc_film=bool(args.use_asc_film),
        use_combat_res_head=bool(args.use_combat_res_head),
        use_factored_combat_critic=bool(args.use_factored_combat_critic),
        hl_macro_min=args.hl_macro_min,
        hl_macro_max=args.hl_macro_max,
        pub_hl_macro_min=args.pub_hl_macro_min,
        pub_hl_macro_max=args.pub_hl_macro_max,
        no_pw_mv=bool(args.no_pw_mv),
        fh_mode=args.fh_mode,
        fh_horizon=args.fh_horizon,
        arch_version=args.arch_version,
        raw_pub_value_mode=args.pub_value_mode,
        strict_arch=True,
        d_cand=args.d_cand,
        d_ff_cand=args.d_ff_cand,
        n_heads_cand=args.n_heads_cand,
        pw_mv_mode=args.pw_mv_mode,
    )
    assert tu.validate_train_args(args, resolved_cfg=resolved) == []
    assert SIM_VERSION == "epoch16-fidelity-flywheel"
    assert UNIFIED_WIRE_BYTES == 17804
    net_scout = build_unified_model(resolved)
    assert net_scout.cfg.d_cand == 128
    assert net_scout.cfg.d_ff_cand == 256
    assert net_scout.cfg.n_heads_cand == 2
    assert net_scout.cfg.pw_mv_mode == "owner_scatter"

    # CLI override precedence
    ap_ovr = tu.build_arg_parser()
    args_ovr, _ = tu.load_and_apply_recipe(
        ap_ovr,
        ["--recipe", str(recipe_path), "--pw-mv-mode", "cross_attn", "--d-cand", "256", "--n-heads-cand", "4"],
    )
    assert args_ovr.pw_mv_mode == "cross_attn"
    assert args_ovr.d_cand == 256
    assert args_ovr.n_heads_cand == 4
    assert tu.validate_train_args(args_ovr) == []


def test_async_aux_ingestor_matches_sync_and_respects_snapshot_and_ordering() -> None:
    buf_sync = UnifiedAuxReplayBuffer(capacity=256)
    buf_async = UnifiedAuxReplayBuffer(capacity=256)

    orig_ingest = buf_async.ingest_episodes
    step0_started = threading.Event()
    allow_step0_finish = threading.Event()
    call_threads: list[int] = []

    def _wrapped_ingest(episodes, train_batch, *, cur_step=0):
        call_threads.append(threading.get_ident())
        if cur_step == 0:
            step0_started.set()
            assert allow_step0_finish.wait(timeout=5.0)
        return orig_ingest(episodes, train_batch, cur_step=cur_step)

    buf_async.ingest_episodes = _wrapped_ingest  # type: ignore[method-assign]
    ingestor = tu._AsyncAuxIngestor(buf_async)
    try:
        eps0, tb0 = _make_synthetic_step(3, 17, seed=101)
        m_sync0 = buf_sync.ingest_episodes(eps0, tb0, cur_step=0)
        fut0 = ingestor.submit(eps0, tb0, cur_step=0)

        assert step0_started.wait(timeout=5.0)
        # Mutating caller containers while background ingest is paused must not break snapshot
        for ep in eps0:
            ep.pop("_buf_pair", None)
        eps0.clear()
        tb0.clear()
        assert not fut0.done()

        allow_step0_finish.set()
        assert ingestor.flush() == m_sync0

        # Next two steps (overlap + flush before sample_batch)
        eps1, tb1 = _make_synthetic_step(4, 23, seed=102)
        eps2, tb2 = _make_synthetic_step(5, 19, seed=103)
        m_sync1 = buf_sync.ingest_episodes(eps1, tb1, cur_step=1)
        m_sync2 = buf_sync.ingest_episodes(eps2, tb2, cur_step=2)

        ingestor.submit(eps1, tb1, cur_step=1)
        ingestor.submit(eps2, tb2, cur_step=2)  # auto-joins step 1 before running step 2
        assert ingestor.flush() == m_sync2
        assert len(call_threads) == 3
        assert all(tid != threading.get_ident() for tid in call_threads)
    finally:
        ingestor.close()

    assert buf_async.size == buf_sync.size > 0
    assert buf_async.write_pos == buf_sync.write_pos
    assert buf_async.total_ingested == buf_sync.total_ingested == (m_sync0 + m_sync1 + m_sync2)
    n = buf_sync.size
    for attr in (
        "wires",
        "privs",
        "actions",
        "returns",
        "pub_returns",
        "aux_targets",
        "fh_targets",
        "factored_targets",
        "has_factored",
        "tree_pis",
        "has_tree_pi",
        "entry_step",
    ):
        np.testing.assert_array_equal(getattr(buf_async, attr)[:n], getattr(buf_sync, attr)[:n])

    # sample_batch draws identically with same RNG seed after flush
    s_sync = buf_sync.sample_batch(16, np.random.default_rng(77), cur_step=2, decode_obs=False)
    s_async = buf_async.sample_batch(16, np.random.default_rng(77), cur_step=2, decode_obs=False)
    for k in s_sync:
        np.testing.assert_array_equal(s_async[k], s_sync[k])


def test_async_aux_ingestor_propagates_exceptions_loudly() -> None:
    buf = UnifiedAuxReplayBuffer(capacity=256)

    def _boom_ingest(*_args, **_kwargs):
        raise RuntimeError("ingest boom")

    buf.ingest_episodes = _boom_ingest  # type: ignore[method-assign]
    eps, tb = _make_synthetic_step(2, 10, seed=55)

    # 1. Propagates on flush()
    ing1 = tu._AsyncAuxIngestor(buf)
    try:
        ing1.submit(eps, tb, cur_step=0)
        with pytest.raises(RuntimeError, match="ingest boom"):
            ing1.flush()
    finally:
        ing1.close()

    # 2. Propagates on close() even if caller never flushed explicitly
    ing2 = tu._AsyncAuxIngestor(buf)
    ing2.submit(eps, tb, cur_step=1)
    with pytest.raises(RuntimeError, match="ingest boom"):
        ing2.close()


def test_cli_routeA15_flags_and_guards() -> None:
    ap = tu.build_arg_parser()
    defaults = ap.parse_args([])
    assert defaults.pub_hl_macro_bins is None
    assert defaults.pub_td_lambda == pytest.approx(1.0)
    assert defaults.pub_td_mc_steps == 0
    assert defaults.pub_td_warmup_steps == 0
    assert defaults.macro_vine_true_pair_margin == pytest.approx(0.012)
    assert defaults.macro_vine_true_pair_weight_scale == pytest.approx(0.08)
    assert defaults.pub_macro_head_lr_mult == pytest.approx(1.0)

    valid_ns = ap.parse_args(
        [
            "--arch-version",
            "v2",
            "--use-factored-combat-critic",
            "--combat-pub-target",
            "factored_cv",
            "--pub-macro-target",
            "true_terminal",
            "--pub-hl-macro-bins",
            "101",
            "--pub-td-lambda",
            "0.90",
            "--pub-td-mc-steps",
            "10",
            "--pub-td-warmup-steps",
            "25",
            "--macro-vine-true-pair-margin",
            "0.012",
            "--macro-vine-true-pair-weight-scale",
            "0.08",
            "--pub-macro-head-lr-mult",
            "10.0",
        ]
    )
    assert tu.validate_train_args(valid_ns) == []

    for bad_args in (
        ["--arch-version", "v2", "--use-factored-combat-critic", "--pub-hl-macro-bins", "3"],
        ["--arch-version", "v1", "--pub-hl-macro-bins", "101"],
        ["--pub-td-lambda", "1.2"],
        ["--pub-td-lambda", "-0.1"],
        ["--pub-td-mc-steps", "-1"],
        ["--pub-td-warmup-steps", "-1"],
        ["--macro-vine-true-pair-margin", "-0.01"],
        ["--macro-vine-true-pair-weight-scale", "-0.01"],
        ["--pub-macro-head-lr-mult", "0.0"],
        ["--pub-macro-head-lr-mult", "-2.0"],
    ):
        assert tu.validate_train_args(ap.parse_args(bad_args)), f"Expected validation error for {bad_args}"


def test_cli_fork_bucket_weights_eval_keys_and_power_recipe() -> None:
    ap = tu.build_arg_parser()
    defaults = ap.parse_args([])
    assert defaults.fork_bucket_weights == ""
    assert defaults.eval_scaffold_keys == 0

    recipe_args, _ = tu.load_and_apply_recipe(ap, ["--recipe", "configs/recipes/epoch16_a20_power_k3.json"])
    assert recipe_args.ascension == 20
    assert recipe_args.eval_scaffold_keys == 3
    assert recipe_args.scaffold_keys_mix == "3:1.0"
    assert recipe_args.key_shaping_bonus == pytest.approx(0.0)
    assert "act4_entry:0.10" in recipe_args.fork_bucket_weights
    assert tu.validate_train_args(recipe_args) == []

    for bad_args in (
        ["--eval-scaffold-keys", "-1"],
        ["--eval-scaffold-keys", "8"],
        ["--fork-bucket-weights", "unknown_bucket:0.5"],
        ["--fork-bucket-weights", "act2_mid:-0.2"],
    ):
        assert tu.validate_train_args(ap.parse_args(bad_args)), f"Expected validation error for {bad_args}"

    blob = {
        "best_pure_floor": 40.0,
        "best_search_floor": 42.0,
        "provenance": {"knobs": {"ascension": 20, "eval_scaffold_keys": 0}, "sim_version": tu.SIM_VERSION},
    }
    assert tu.resolve_resume_best_floors(blob, eval_asc=20, eval_scaffold_keys=0) == (40.0, 42.0, False)
    assert tu.resolve_resume_best_floors(blob, eval_asc=20, eval_scaffold_keys=3) == (-1.0, -1.0, True)
