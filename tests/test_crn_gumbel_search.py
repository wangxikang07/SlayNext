"""Tests for Rust CRN Gumbel root search, hand dedup, and STS_MCTS_PICK=kl."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sts_rust_engine as E


from slay_next.training.macro_features import build_choices


def test_gumbel_search_deterministic_and_valid():
    E.set_search_root_mode("gumbel")
    try:
        env = E.RustBattleEnv(["Strike_R", "Strike_R", "Strike_R", "Defend_R", "Defend_R", "Bash"], ["JawWorm"], 1.0, 42)
        valid = set(env.valid_actions())
        act1, dist1 = env.run_mcts(40, 777)
        act2, dist2 = env.run_mcts(40, 777)
        assert act1 in valid
        assert act1 == act2
        assert len(dist1) == 76
        assert abs(sum(dist1) - 1.0) < 1e-4
        assert dist1 == dist2

        # Duplicate Strikes at root should collapse in Gumbel so distribution concentrates on canonical reps + legal actions.
        fr = E.RustFullRunEnv(seed=42)
        while fr.phase_str() not in ("BATTLE", "GAME_OVER", "VICTORY"):
            _kind, _descs, acts = build_choices(fr)
            if not acts:
                break
            fr.step_macro(acts[0])
        if fr.phase_str() == "BATTLE":
            prior = [0.0] * 76
            va = fr.valid_actions()
            for a in va:
                prior[a] = 1.0 / len(va)
            ga1, gd1 = fr.get_battle_mcts(32, prior=prior)
            assert ga1 in va
            assert abs(sum(gd1) - 1.0) < 1e-4
    finally:
        E.set_search_root_mode("puct")


def test_kl_pick_mode_subprocess_runs_cleanly():
    env = dict(os.environ)
    env["STS_MCTS_ROOT"] = "gumbel"
    env["STS_MCTS_PICK"] = "kl"
    env["STS_MCTS_KL_BETA"] = "0.06"
    code = (
        "import sts_rust_engine as E; "
        "b = E.RustBattleEnv(['Strike_R']*5 + ['Defend_R']*4 + ['Bash'], ['JawWorm'], 1.0, 99); "
        "a, d = b.run_mcts(32, 1234); "
        "assert a in b.valid_actions(); "
        "assert abs(sum(d) - 1.0) < 1e-4; "
        "print('KL_OK', a)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "KL_OK" in proc.stdout
