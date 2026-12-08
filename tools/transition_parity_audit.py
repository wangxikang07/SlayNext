"""Stepwise Combat Transition & Mask Parity Audit (Step 2F)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import assert_engine_matches  # noqa: E402
from slay_next.training.unified_ppo import UNIFIED_WIRE_BYTES, decode_wire_batch  # noqa: E402


def audit_transitions(n_fights: int = 20, seed: int = 2026) -> dict[str, int]:
    import sts_rust_engine as sts  # noqa: E402

    rng = np.random.default_rng(seed)
    fights_checked = 0
    steps_checked = 0
    snapshots_verified = 0

    for idx in range(n_fights):
        env = sts.RustFullRunEnv(seed=int(seed + idx * 31 + 1), shaping_coef=0.0)
        if idx % 4 == 0:
            # Force Runic Dome combat test every 4th fight
            env.grant_keys(0)
        step_guard = 0
        while str(env.phase_str()) != "BATTLE" and str(env.phase_str()) not in ("GAME_OVER", "VICTORY") and step_guard < 30:
            _, _, m_map, dec_t = env.get_unified_wire(1)
            if dec_t not in (0, 8) and m_map:
                env.step_macro(int(m_map[0]))
            step_guard += 1

        if str(env.phase_str()) != "BATTLE":
            continue

        snap = env.capture_combat_snapshot()
        assert snap is not None, f"fight {idx}: expected CombatSnapshot in BATTLE"
        prac_a = sts.RustCombatPracticeEnv(snap, int(seed + idx))
        prac_b = sts.RustCombatPracticeEnv(snap, int(seed + idx))

        # Check bit-exact deterministic transition trajectory over practice clones + live FullRunEnv steps
        for t in range(40):
            va_native = set(int(x) for x in prac_a.valid_actions())
            if not va_native:
                break
            wa, pa, dec_a = prac_a.get_unified_wire()
            wb, pb, dec_b = prac_b.get_unified_wire()
            assert len(wa) == UNIFIED_WIRE_BYTES
            assert wa == wb and np.allclose(pa, pb, atol=1e-7)
            assert int(dec_a) == int(dec_b)

            arr = decode_wire_batch([wa], privs=[pa])
            for k_arr, v_arr in arr.items():
                if np.issubdtype(v_arr.dtype, np.floating):
                    assert np.all(np.isfinite(v_arr)), f"Non-finite {k_arr} at fight {idx} step {t}"

            va_mask = set(np.flatnonzero(arr["cand_mask"][0] >= 0.5).tolist())
            assert va_mask == va_native, (
                f"Fight {idx} step {t}: cand_mask {sorted(va_mask)} != valid_actions {sorted(va_native)}"
            )

            act = int(rng.choice(sorted(va_native)))
            oa = prac_a.step(act)
            ob = prac_b.step(act)
            assert oa == ob, f"Non-deterministic step outcome on fight {idx} step {t}: {oa} vs {ob}"
            steps_checked += 1
            if oa[0]:
                break

        # Also step live RustFullRunEnv battle transitions and validate bounds & masks
        live_steps = 0
        while str(env.phase_str()) == "BATTLE" and live_steps < 60:
            w, pv, _, dec_t = env.get_unified_wire(1)
            arr = decode_wire_batch([w], privs=[pv])
            for k_arr, v_arr in arr.items():
                if np.issubdtype(v_arr.dtype, np.floating):
                    assert np.all(np.isfinite(v_arr)), f"Live non-finite {k_arr}"
            va_native = set(int(x) for x in env.valid_actions())
            va_mask = set(np.flatnonzero(arr["cand_mask"][0] >= 0.5).tolist())
            assert va_mask == va_native, f"Live fight {idx}: cand_mask {va_mask} != valid {va_native}"
            hp = int(env.get_current_hp())
            assert hp > 0
            act = int(rng.choice(sorted(va_native)))
            env.step_battle_sparse(act)
            live_steps += 1
            steps_checked += 1

        fights_checked += 1
        snapshots_verified += 1

    assert fights_checked >= max(1, n_fights // 2), f"Only checked {fights_checked} fights"
    return {
        "fights": fights_checked,
        "steps": steps_checked,
        "snapshots": snapshots_verified,
    }


def main() -> int:
    assert_engine_matches("transition_parity_audit")
    ap = argparse.ArgumentParser(description="Combat Transition & Mask Parity Shadow Audit")
    ap.add_argument("--n-fights", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    stats = audit_transitions(n_fights=args.n_fights, seed=args.seed)
    print(f"[TRANSITION-AUDIT] PASS fights={stats['fights']} steps={stats['steps']} snapshots={stats['snapshots']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
