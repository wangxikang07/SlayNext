"""Fail-fast CLI flag validation tests for `slay_next/training/train_unified.py`."""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
from slay_next.models.unified_net import UnifiedConfig  # noqa: E402
from slay_next.training.train_unified import (  # noqa: E402
    build_arg_parser,
    load_and_apply_recipe,
    validate_train_args,
)


def _base_args(**overrides) -> Namespace:
    defaults = dict(
        use_synergy_attn=False,
        use_proto_pool=True,
        pipeline="sync",
        reanalyze_every=4,
        reanalyze_batch=32,
        reanalyze_sims=64,
        reanalyze_mode="merge_batch",
        combat_practice_frac=0.20,
        macro_vine_per_floor_crn=False,
        use_combat_res_head=True,
        macro_vine_pair_coef=0.1,
        macro_vine_frac=0.25,
        combat_pub_target="tactical",
        schedule_by_wall=True,
        max_wall_sec=2700.0,
        kickstart_teacher="checkpoints/teacher.pt",
        kickstart_coef=0.10,
        kickstart_until_frac=0.30,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


def test_valid_sync_and_clean_async1_pass() -> None:
    assert validate_train_args(_base_args()) == []
    clean_async = _base_args(
        pipeline="async1",
        reanalyze_every=0,
        use_combat_res_head=False,
        macro_vine_pair_coef=0.0,
    )
    assert validate_train_args(clean_async) == []


def test_incompatible_flag_combinations_are_rejected() -> None:
    # 1. Mutual exclusion
    assert validate_train_args(_base_args(use_synergy_attn=True, use_proto_pool=True))

    # 2. async1 rejects reanalyze / V_res / L_pair (both CLI and resume-inherited cfg) / per-floor-crn
    assert validate_train_args(_base_args(pipeline="async1", reanalyze_every=4, use_combat_res_head=False, macro_vine_pair_coef=0.0))
    assert validate_train_args(_base_args(pipeline="async1", reanalyze_every=0, use_combat_res_head=True, macro_vine_pair_coef=0.0))
    assert validate_train_args(_base_args(pipeline="async1", reanalyze_every=0, use_combat_res_head=False, macro_vine_pair_coef=0.1))
    assert validate_train_args(_base_args(pipeline="async1", reanalyze_every=0, use_combat_res_head=False, macro_vine_pair_coef=0.0, macro_vine_per_floor_crn=True))
    assert validate_train_args(
        _base_args(pipeline="async1", reanalyze_every=0, use_combat_res_head=False, macro_vine_pair_coef=0.0),
        resolved_cfg=UnifiedConfig(use_combat_res_head=True),
    )

    # 3. macro_vine_pair_coef without macro_vine_frac
    assert validate_train_args(_base_args(macro_vine_pair_coef=0.1, macro_vine_frac=0.0))

    # 4. reanalyze with macro_cont, zero batch/sims, or isolated mode with zero practice frac
    assert validate_train_args(_base_args(reanalyze_every=4, combat_pub_target="macro_cont"))
    assert validate_train_args(_base_args(reanalyze_every=4, reanalyze_batch=0))
    assert validate_train_args(_base_args(reanalyze_every=4, reanalyze_sims=0))
    assert validate_train_args(_base_args(reanalyze_every=4, reanalyze_mode="isolated", combat_practice_frac=0.0))

    # 5. schedule_by_wall without max_wall_sec
    assert validate_train_args(_base_args(schedule_by_wall=True, max_wall_sec=0.0))

    # 6. kickstart_teacher with zero coef or zero until_frac
    assert validate_train_args(_base_args(kickstart_teacher="t.pt", kickstart_coef=0.0))
    assert validate_train_args(_base_args(kickstart_teacher="t.pt", kickstart_until_frac=0.0))

    # 7. batch_stage_inner_mode, clip_eps / clip_eps_end, ppo_ewma_mode, outer_disp_window
    assert validate_train_args(_base_args(batch_stage_inner_mode="bad_mode"))
    assert validate_train_args(_base_args(clip_eps=0.0))
    assert validate_train_args(_base_args(clip_eps=0.2, clip_eps_end=0.0))
    assert validate_train_args(_base_args(clip_eps=0.2, clip_eps_end=0.3))
    assert validate_train_args(_base_args(ppo_ewma_mode="bad_ewma"))
    assert validate_train_args(_base_args(ppo_ewma_is_clip=-0.1))
    assert validate_train_args(_base_args(outer_disp_window=0))
    assert validate_train_args(
        _base_args(
            pipeline="async1",
            reanalyze_every=0,
            use_combat_res_head=False,
            macro_vine_pair_coef=0.0,
            ppo_ewma_mode="ema_reuse",
        )
    )


def test_recipe_loading_and_cli_override(tmp_path: Path) -> None:
    recipe_file = tmp_path / "test_recipe.json"
    recipe_file.write_text(json.dumps({
        "_comment": "ignore metadata",
        "ascension": 10,
        "batch_stage_schedule": "0.50:2",
        "use_proto_pool": True,
    }), encoding="utf-8")
    ap = build_arg_parser()
    args, info = load_and_apply_recipe(ap, ["--recipe", str(recipe_file), "--ascension", "5"])
    assert args.ascension == 5
    assert args.batch_stage_schedule == "0.50:2"
    assert args.use_proto_pool is True
    assert len(info["recipe_sha256"]) == 64

    prod_recipe = ROOT / "configs" / "recipes" / "epoch14_a10_long.json"
    ap2 = build_arg_parser()
    prod_args, prod_info = load_and_apply_recipe(ap2, ["--recipe", str(prod_recipe)])
    assert prod_args.ascension == 10
    assert validate_train_args(prod_args) == []
    assert len(prod_info["recipe_sha256"]) == 64


def test_warmstart_recipes_specify_critical_finetune_knobs() -> None:
    """Every checked-in warm-start recipe must explicitly pin fine-tune knobs instead of relying on from-scratch defaults."""
    required_keys = (
        "lr",
        "muon_lr",
        "reward_mode",
        "scaffold_keys_mix",
        "combat_practice_frac",
        "grad_accum",
        "macro_vine_frac",
        "macro_vine_pair_coef",
        "ppg_epochs",
        "reanalyze_batch",
        "use_asc_film",
        "asc_bucket_norm",
        "pub_value_mode",
        "hl_mode",
        "hl_beta_end",
    )
    recipes = sorted((ROOT / "configs" / "recipes").glob("*.json"))
    assert recipes, "Expected at least one recipe under configs/recipes/"
    for rp in recipes:
        obj = json.loads(rp.read_text(encoding="utf-8"))
        if not str(obj.get("resume", "")).strip():
            continue
        missing = [k for k in required_keys if k not in obj]
        assert not missing, f"Warm-start recipe {rp.name} missing fine-tune keys: {missing}"
        assert float(obj["lr"]) <= 1e-4, f"{rp.name} warm-start lr={obj['lr']} too high"
        assert float(obj["muon_lr"]) <= 5e-4, f"{rp.name} warm-start muon_lr={obj['muon_lr']} too high"
        ap = build_arg_parser()
        args, _ = load_and_apply_recipe(ap, ["--recipe", str(rp)])
        assert validate_train_args(args) == []
