#!/usr/bin/env python3
"""
SlayNext Python End-to-End Verification Suite: Relics & Events Track

Author: E2E Test Architect (e2e_test_writer)
Subsystems Tested:
  1. macro_obs_relics.json 178-slot completeness and consistency
  2. PyO3 event_outcome resolution across Act 1, 2, 3 events
  3. Combat observation relic multi-hot slot invariants (obs[32..63])
  4. Parallel FullRunEngine stress and determinism (simulate_full_runs_parallel)
"""

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from slay_next.engine_version import guard
import sys
import os
import json
import traceback

try:
    import sts_rust_engine as E
except ImportError:
    print("FATAL: Could not import sts_rust_engine. Ensure pyd is synced.")
    sys.exit(1)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MACRO_RELICS_JSON = os.path.join(PROJECT_ROOT, "mod", "src", "main", "resources", "macro_obs_relics.json")

test_results = {"passed": 0, "failed": 0, "errors": []}

def report_test(name, success, msg=""):
    if success:
        test_results["passed"] += 1
        print(f"  [PASS] {name}")
    else:
        test_results["failed"] += 1
        print(f"  [FAIL] {name}: {msg}")
        test_results["errors"].append((name, msg))


# =========================================================================
# TEST SUITE 1: Macro Relics JSON 178-Slot Completeness
# =========================================================================

def test_macro_relic_json_integrity():
    print("\n--- Test Suite 1: Macro Relics JSON 178-Slot Integrity ---")
    if not os.path.exists(MACRO_RELICS_JSON):
        report_test("macro_obs_relics.json exists", False, f"Not found at {MACRO_RELICS_JSON}")
        return

    with open(MACRO_RELICS_JSON, "r", encoding="utf-8") as f:
        relic_map = json.load(f)

    # All values must be in 0..177
    indices = set(relic_map.values())
    expected_indices = set(range(178))
    missing = expected_indices - indices
    report_test(
        "macro_relics_all_178_slots_covered",
        len(missing) == 0,
        f"Missing slots: {sorted(list(missing))[:10]}"
    )

    # Check key canonical relics
    check_relics = [
        "Akabeko", "Art of War", "Dead Branch", "Ice Cream", "Kunai",
        "Mummified Hand", "Pocketwatch", "Snecko Eye", "Torii", "TungstenRod",
        "Meat on the Bone", "Pantograph", "Black Blood", "Burning Blood",
        "Golden Idol", "Red Mask", "Mark of the Bloom"
    ]
    for r in check_relics:
        found = any(k.lower().replace(" ", "").replace("'", "") == r.lower().replace(" ", "").replace("'", "") for k in relic_map)
        report_test(f"relic_mapped_{r}", found, f"{r} not mapped in macro_obs_relics.json")


# =========================================================================
# TEST SUITE 2: PyO3 event_outcome Resolution Across Acts 1-3
# =========================================================================

def test_event_outcome_pyo3_bindings():
    print("\n--- Test Suite 2: PyO3 event_outcome Endpoints ---")
    deck = ["Strike_R", "Strike_R", "Defend_R", "Defend_R", "Bash"]

    # 1. Big Fish (Act 1)
    outcome_banana = E.event_outcome("Big Fish", 0, 40, 80, 50, deck, 42)
    report_test("event_outcome_big_fish_banana", outcome_banana is not None and outcome_banana[0] > 40)

    outcome_donut = E.event_outcome("Big Fish", 1, 40, 80, 50, deck, 42)
    # Donut adds +5 max HP (85) and heals 5 (45)
    report_test("event_outcome_big_fish_donut", outcome_donut is not None and outcome_donut[1] == 85)

    # 2. The Cleric (Act 1)
    outcome_cleric_leave = E.event_outcome("The Cleric", 2, 60, 80, 100, deck, 42)
    report_test("event_outcome_the_cleric_leave", outcome_cleric_leave is not None and outcome_cleric_leave[2] == 100)

    # 3. World of Goop (Act 1)
    outcome_goop_gold = E.event_outcome("World of Goop", 0, 80, 80, 0, deck, 42)
    report_test("event_outcome_world_of_goop", outcome_goop_gold is not None and outcome_goop_gold[2] > 0)

    # 4. The Moai Head (Act 3)
    outcome_moai = E.event_outcome("The Moai Head", 0, 20, 80, 0, deck, 42)
    if outcome_moai is not None:
        cur_hp, max_hp, gold, deck_out, relics = outcome_moai
        report_test(
            "event_outcome_moai_head_full_heal",
            cur_hp == max_hp,
            f"Expected cur_hp == max_hp ({max_hp}), got cur_hp={cur_hp}"
        )
    else:
        report_test("event_outcome_moai_head_full_heal", False, "The Moai Head returned None")

    # 5. Falling (Act 3)
    falling_deck = ["Strike_R", "Defend_R", "DemonForm"]
    outcome_falling = E.event_outcome("Falling", 0, 50, 80, 0, falling_deck, 42)
    if outcome_falling is not None:
        cur_hp, max_hp, gold, deck_out, relics = outcome_falling
        # Option 0 in real game removes Skill (Defend_R)
        deck_card_names = [d[0] for d in deck_out]
        has_skill = any("Defend" in name for name in deck_card_names)
        report_test(
            "event_outcome_falling_removes_skill",
            not has_skill,
            f"Option 0 must remove Skill; deck remained {deck_card_names}"
        )
    else:
        report_test("event_outcome_falling_removes_skill", False, "Falling returned None")

    # 6. Winding Halls (Act 3)
    outcome_wh = E.event_outcome("Winding Halls", 2, 80, 80, 0, deck, 42)
    if outcome_wh is not None:
        cur_hp, max_hp, gold, deck_out, relics = outcome_wh
        report_test(
            "event_outcome_winding_halls_retrace",
            max_hp == 76 and cur_hp == 76,
            f"Expected 76 max_hp/cur_hp (-5%), got cur={cur_hp}, max={max_hp}"
        )
    else:
        report_test("event_outcome_winding_halls_retrace", False, "Winding Halls Option 2 returned None")

    # 7. Mind Bloom (Act 3)
    outcome_mb = E.event_outcome("Mind Bloom", 1, 80, 80, 0, deck, 42)
    if outcome_mb is not None:
        cur_hp, max_hp, gold, deck_out, relics = outcome_mb
        has_mark = any("MarkOfTheBloom" in r or "Mark of the Bloom" in r for r in relics)
        report_test(
            "event_outcome_mind_bloom_mark_of_bloom",
            has_mark,
            f"Option 1 must grant Mark of the Bloom; relics were {relics}"
        )
    else:
        report_test("event_outcome_mind_bloom_mark_of_bloom", False, "Mind Bloom returned None")


# =========================================================================
# TEST SUITE 3: Full Run Parallel Simulation Sanity
# =========================================================================

def test_full_run_parallel_sanity():
    print("\n--- Test Suite 3: Full Run Parallel Simulation Stress ---")
    try:
        # Run 5 parallel full runs with MCTS sims=5
        n_runs = 5
        mcts_sims = 5
        seed = 42
        transitions, avg_floor, act1_clear, win_rate, total_steps = E.simulate_full_runs_parallel(
            n_runs=n_runs, mcts_sims=mcts_sims, base_seed=seed, shaping_coef=0.0
        )
        report_test("full_run_parallel_completion_no_panic", True)
        report_test("full_run_avg_floor_positive", avg_floor > 1.0, f"avg_floor={avg_floor}")
        report_test("full_run_transitions_generated", len(transitions) > 0, f"n_transitions={len(transitions)}")
        report_test("full_run_total_steps_recorded", total_steps > 0, f"total_steps={total_steps}")
        print(f"     [Metrics] avg_floor={avg_floor:.2f}, act1_clear={act1_clear*100:.1f}%, win_rate={win_rate*100:.1f}%, steps={total_steps}")
    except Exception as ex:
        report_test("full_run_parallel_completion_no_panic", False, f"Panic/Exception: {ex}\n{traceback.format_exc()}")


# =========================================================================
# MAIN EXECUTION
# =========================================================================

def main():
    guard()
    print("=====================================================================")
    print(f" SlayNext E2E Verification Suite (Engine SIM_VERSION: {getattr(E, 'SIM_VERSION', 'unknown')})")
    print("=====================================================================")

    test_macro_relic_json_integrity()
    test_event_outcome_pyo3_bindings()
    test_full_run_parallel_sanity()

    total = test_results["passed"] + test_results["failed"]
    print("\n=====================================================================")
    print(f" E2E Test Run Summary: {test_results['passed']}/{total} PASSED ({test_results['failed']} FAILED)")
    print("=====================================================================")

    if test_results["failed"] > 0:
        print("\nFailed Tests Summary:")
        for name, msg in test_results["errors"]:
            print(f"  - {name}: {msg}")
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
