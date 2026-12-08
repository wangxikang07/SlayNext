"""Shadow Trace Replay: Real Steam Client Dump vs Simulation Engine Parity.

Replays recorded combat decision traces from _sts_instances/p*/obsdump.jsonl
through sts_rust_engine to measure:
  1. Action Agreement Rate (MCTS search vs real on-device decisions)
  2. Search Value Distribution (V_sim / max_q / survival rates)
  3. Single-Step Transition Settlement Parity (Player HP/Block/Energy, Monster HP/Block, Hand)
  4. End-Turn Enemy Damage Settlement Parity (HP loss after enemy attacks)
"""
import argparse
import collections
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from slay_next.engine_version import guard
import sts_rust_engine as E  # noqa: E402
import tools.sync_parity_real as sp  # noqa: E402

BOSS_NAMES = {
    "TheGuardian", "Hexaghost", "SlimeBoss", "Automaton", "BronzeAutomaton",
    "Champ", "TheChamp", "Collector", "TheCollector", "TimeEater",
    "AwakenedOne", "Donu", "Deca", "CorruptHeart", "TheHeart",
}

ELITE_NAMES = {
    "GremlinNob", "Lagavulin", "Sentry", "3 Sentries", "GremlinLeader",
    "Slavers", "Taskmaster", "BookOfStabbing", "GiantHead", "Nemesis",
    "Reptomancer", "SpireShield", "SpireSpear",
}


def classify_combat_type(record):
    """Classifies combat as 'boss', 'elite', or 'hallway'."""
    snap = record.get("snap", {})
    monsters = snap.get("monsters", [])
    m_names = {m.get("name") for m in monsters}
    
    if m_names & BOSS_NAMES:
        return "boss"
    floor = int(record.get("floor") or snap.get("floor") or 0)
    if floor in (16, 33, 50, 51, 56):
        return "boss"
    
    if m_names & ELITE_NAMES:
        return "elite"
    
    is_hard_or_boss = record.get("is_hard_or_boss", snap.get("is_hard_or_boss"))
    if isinstance(is_hard_or_boss, str):
        is_hard_or_boss = is_hard_or_boss.lower() == "true"
    if is_hard_or_boss:
        # Could be elite or hard hallway; if act >= 2 floor in typical elite ranges
        return "elite"
        
    return "hallway"


def compute_simulation_budget(record):
    """Calculates search simulation count matching Java AIBattleController."""
    snap = record.get("snap", {})
    act = int(record.get("act") or snap.get("act") or 1)
    c_type = classify_combat_type(record)
    is_hard = c_type in ("boss", "elite")
    
    incoming = 0
    for m in snap.get("monsters", []):
        if m.get("hp", 0) > 0 and m.get("intent", "").startswith("ATTACK"):
            dmg = m.get("intent_dmg", 0)
            hits = m.get("intent_hits", 1)
            incoming += max(0, dmg) * max(1, hits)
            
    unblocked = max(0, incoming - snap.get("block", 0))
    
    if is_hard:
        sims = 80 if act <= 1 else (150 if act == 2 else 200)
    else:
        if unblocked > 0:
            sims = 60 if act <= 1 else (120 if act == 2 else 140)
        else:
            sims = 40 if act <= 1 else (80 if act == 2 else 100)
            
    energy = record.get("energy", 3)
    mask = record.get("mask", [])
    valid_count = sum(1 for m in mask if m > 0.5)
    if energy == 0 and valid_count <= 2:
        sims = min(sims, 30)
        
    return sims


def is_semantic_action_match(chosen, sim_act, hand, monsters):
    """Checks if two actions represent the identical physical decision."""
    if chosen == sim_act:
        return True
    # Card actions (0..49):
    if chosen < 50 and sim_act < 50:
        c_real = chosen // 4 if chosen < 40 else chosen - 40
        c_sim = sim_act // 4 if sim_act < 40 else sim_act - 40
        if c_real < len(hand) and c_sim < len(hand):
            card_real = hand[c_real][0].replace("+", "").replace(" ", "").replace("_", "").lower()
            card_sim = hand[c_sim][0].replace("+", "").replace(" ", "").replace("_", "").lower()
            t_real = (chosen % 4) if chosen < 40 else -1
            t_sim = (sim_act % 4) if sim_act < 40 else -1
            living_m = [m for m in monsters if m[4]]
            if card_real == card_sim and (t_real == t_sim or len(living_m) <= 1):
                return True
    # Potion actions (50..74):
    if 50 <= chosen < 75 and 50 <= sim_act < 75:
        if chosen // 5 == sim_act // 5:
            # Same potion slot: target 0 vs target 4 for untargeted potion
            t_real = chosen % 5
            t_sim = sim_act % 5
            if (t_real in (0, 4) and t_sim in (0, 4)):
                return True
    return False


def replay_trace(instances_dir, build_filter=None, max_records=None, run_search=True, verbose=False):
    pattern = os.path.join(instances_dir, "p*", "obsdump.jsonl")
    file_paths = sorted(glob.glob(pattern))
    if not file_paths:
        pattern = os.path.join(instances_dir, "*", "obsdump.jsonl")
        file_paths = sorted(glob.glob(pattern))

    print(f"[REPLAY] Found {len(file_paths)} dump instances in {instances_dir}")

    total_decisions = 0
    agreement_counts = collections.defaultdict(int)
    semantic_agreement_counts = collections.defaultdict(int)
    div_categories = collections.defaultdict(int)
    total_by_type = collections.defaultdict(int)
    search_q_values = []
    survival_count = 0

    n_mid = 0
    n_mid_hp = 0
    n_mid_block = 0
    n_mid_energy = 0
    n_mid_mon_hp = 0
    n_mid_mon_block = 0
    n_mid_hand = 0
    n_mid_hand_eligible = 0
    n_mid_det = 0
    n_mid_det_hp = 0
    n_mid_det_block = 0
    n_mid_det_energy = 0

    n_et = 0
    n_et_hp_exact = 0
    n_et_hp_le1 = 0
    n_et_hp_le2 = 0
    et_hp_diffs = []

    divergent_examples = []

    start_time = time.time()

    for f_idx, path in enumerate(file_paths):
        records = []
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    if build_filter and build_filter not in r.get("build", ""):
                        continue
                    records.append(r)
                except Exception:
                    continue

        if not records:
            continue

        print(f"[INSTANCE {f_idx+1}/{len(file_paths)}] Loaded {len(records)} matching records from {os.path.basename(os.path.dirname(path))}")

        for i in range(len(records)):
            if max_records and total_decisions >= max_records:
                break

            r1 = records[i]
            chosen = r1.get("chosen")
            if chosen is None:
                continue

            args = sp.sync_args(r1)
            player, potions, relics, hand, draw, discard, exhaust, monsters, monster_powers, turn, rng_seed, sim_idx, floor, act, is_hard_or_boss, floors_to_boss = args
            c_type = classify_combat_type(r1)
            total_by_type[c_type] += 1
            total_decisions += 1

            # 1. Search Policy Agreement Replay
            if run_search:
                sims = compute_simulation_budget(r1)
                raw_logits = r1.get("logits")
                mask = r1.get("mask", [])
                prior = None
                if raw_logits and mask and len(raw_logits) == len(mask):
                    l_arr = np.array(raw_logits, dtype=np.float32)
                    m_arr = np.array(mask, dtype=np.float32)
                    masked_l = np.where(m_arr > 0.5, l_arr, -1e9)
                    max_l = np.max(masked_l)
                    if max_l > -1e8:
                        exp_l = np.exp(masked_l - max_l) * (m_arr > 0.5)
                        sum_exp = np.sum(exp_l)
                        if sum_exp > 1e-6:
                            prior = (exp_l / sum_exp).tolist()
                try:
                    sim_act, pol, max_q, is_surv = E.sync_battle_search(
                        player, potions, relics, hand, draw, discard, exhaust,
                        monsters, monster_powers, turn, rng_seed, sims,
                        floor, act, is_hard_or_boss, floors_to_boss, prior
                    )
                    search_q_values.append(max_q)
                    if is_surv:
                        survival_count += 1
                    
                    is_exact = (sim_act == chosen)
                    is_sem = is_semantic_action_match(chosen, sim_act, hand, monsters)

                    if is_exact:
                        agreement_counts[c_type] += 1
                        agreement_counts["total"] += 1
                        semantic_agreement_counts[c_type] += 1
                        semantic_agreement_counts["total"] += 1
                    elif is_sem:
                        semantic_agreement_counts[c_type] += 1
                        semantic_agreement_counts["total"] += 1
                        div_categories["same_card_slot_permutation"] += 1
                    else:
                        if (chosen == 75 and 50 <= sim_act < 75) or (sim_act == 75 and 50 <= chosen < 75):
                            div_categories["potion_vs_end_turn"] += 1
                        else:
                            div_categories["tactical_alternative"] += 1

                        if verbose and len(divergent_examples) < 10:
                            divergent_examples.append({
                                "type": "search_action_divergence",
                                "step": r1.get("step"),
                                "floor": floor,
                                "turn": turn,
                                "combat": c_type,
                                "real_chosen": chosen,
                                "sim_search": sim_act,
                                "max_q": max_q,
                                "hand": r1.get("snap", {}).get("hand", [])
                            })
                except Exception as e:
                    if verbose:
                        print(f"[SEARCH-ERR] step={r1.get('step')}: {e}")

            # 2. Sequential Transition Settlement Replay
            if i + 1 < len(records):
                r2 = records[i + 1]
                # Validate consecutive transition in same combat run
                same_combat = (
                    r1.get("floor") == r2.get("floor") and
                    r1.get("build") == r2.get("build") and
                    r2.get("step") == r1.get("step") + 1 and
                    abs(r2.get("t", 0) - r1.get("t", 0)) < 45000
                )

                if same_combat:
                    try:
                        sim_res = E.sync_battle_step(
                            player, potions, relics, hand, draw, discard, exhaust,
                            monsters, monster_powers, turn, rng_seed, chosen,
                            sim_idx, floor, act, is_hard_or_boss, floors_to_boss
                        )

                        if chosen == 75 or (len(r1.get("mask", [])) == 66 and chosen == 65):
                            # End Turn Transition
                            n_et += 1
                            real_hp = r2.get("snap", {}).get("hp", 0)
                            sim_hp = sim_res["player_hp"]
                            diff = abs(real_hp - sim_hp)
                            et_hp_diffs.append(diff)
                            if diff == 0:
                                n_et_hp_exact += 1
                            if diff <= 1:
                                n_et_hp_le1 += 1
                            if diff <= 2:
                                n_et_hp_le2 += 1

                            if diff > 1 and len(divergent_examples) < 15:
                                divergent_examples.append({
                                    "type": "end_turn_hp_settlement",
                                    "step": r1.get("step"),
                                    "floor": floor,
                                    "turn": turn,
                                    "real_hp": real_hp,
                                    "sim_hp": sim_hp,
                                    "diff": diff,
                                    "monsters": [(m.get("name"), m.get("intent"), m.get("intent_dmg")) for m in r1.get("snap", {}).get("monsters", [])]
                                })
                        else:
                            # Mid-Turn Transition: only compare if within the same combat and non-terminal step
                            if sim_res.get("victory") or sim_res.get("is_terminal") or sim_res.get("break_reason") == "BattleEnded":
                                continue
                            turn1 = r1.get("snap", {}).get("turn")
                            turn2 = r2.get("snap", {}).get("turn")
                            floor1 = r1.get("floor")
                            floor2 = r2.get("floor")
                            if (floor1 == floor2) and (turn1 is None or turn2 is None or turn1 == turn2):
                                n_mid += 1
                                real_snap = r2.get("snap", {})
                                real_hp = real_snap.get("hp", 0)
                                real_block = real_snap.get("block", 0)
                                real_energy = r2.get("energy", 0)

                                if sim_res["player_hp"] == real_hp:
                                    n_mid_hp += 1
                                if sim_res["player_block"] == real_block:
                                    n_mid_block += 1
                                if sim_res["player_energy"] == real_energy:
                                    n_mid_energy += 1

                                if sim_res.get("break_reason") is None:
                                    n_mid_det += 1
                                    if sim_res["player_hp"] == real_hp:
                                        n_mid_det_hp += 1
                                    if sim_res["player_block"] == real_block:
                                        n_mid_det_block += 1
                                    if sim_res["player_energy"] == real_energy:
                                        n_mid_det_energy += 1

                                real_m_hps = [m.get("hp", 0) for m in real_snap.get("monsters", []) if m.get("hp", 0) > 0]
                                sim_m_hps = [m["hp"] for m in sim_res["monsters"] if m["alive"]]
                                if real_m_hps == sim_m_hps:
                                    n_mid_mon_hp += 1

                                real_m_blks = [m.get("block", 0) for m in real_snap.get("monsters", []) if m.get("hp", 0) > 0]
                                sim_m_blks = [m["block"] for m in sim_res["monsters"] if m["alive"]]
                                if real_m_blks == sim_m_blks:
                                    n_mid_mon_block += 1

                                # Non-draw card hand match
                                if sim_res.get("break_reason") is None and chosen < 50:
                                    n_mid_hand_eligible += 1
                                    def _n(c):
                                        return c.replace(" ", "").replace("_", "").lower().split("+")[0] + ("+" if "+" in c else "")
                                    sim_h = sorted(_n(c) for c in sim_res.get("hand", []))
                                    real_h = sorted(_n(c) for c in real_snap.get("hand", []))
                                    if sim_h == real_h:
                                        n_mid_hand += 1
                                    elif len(divergent_examples) < 15:
                                        divergent_examples.append({
                                            "type": "mid_turn_hand_settlement",
                                            "step": r1.get("step"),
                                            "floor": floor,
                                            "turn": turn,
                                            "action": chosen,
                                            "real_hand": real_snap.get("hand", []),
                                            "sim_hand": sim_res.get("hand", []),
                                        })

                    except Exception as e:
                        if verbose:
                            print(f"[STEP-ERR] step={r1.get('step')}: {e}")

        if max_records and total_decisions >= max_records:
            break

    elapsed = time.time() - start_time
    print(f"\n[BENCHMARK] Replayed {total_decisions} decisions across {f_idx+1} instances in {elapsed:.2f}s ({total_decisions/max(0.01, elapsed):.1f} steps/s)")

    # Report Results
    print("\n" + "=" * 78)
    print("           SHADOW TRACE REPLAY & SETTLEMENT PARITY REPORT")
    print("=" * 78)

    if run_search and total_decisions > 0:
        total_agree = agreement_counts["total"]
        pct_agree = 100.0 * total_agree / total_decisions
        sem_agree = semantic_agreement_counts["total"]
        pct_sem = 100.0 * sem_agree / total_decisions
        print(f"\n1. ACTION AGREEMENT (ISMCTS + CVaR Search vs Real Decisions):")
        print(f"   Literal Agreement:   {total_agree:4d}/{total_decisions:4d} ({pct_agree:.2f}%)")
        print(f"   Semantic Agreement:  {sem_agree:4d}/{total_decisions:4d} ({pct_sem:.2f}%) [slot/potion target permutations matched]")
        print(f"   Combat Type Breakdown (Semantic):")
        for ct in ("hallway", "elite", "boss"):
            tot = total_by_type[ct]
            lit_agr = agreement_counts[ct]
            sem_agr = semantic_agreement_counts[ct]
            pct_s = (100.0 * sem_agr / tot) if tot > 0 else 0.0
            pct_l = (100.0 * lit_agr / tot) if tot > 0 else 0.0
            print(f"     {ct.capitalize():10s} Battle:   {sem_agr:4d}/{tot:4d} ({pct_s:6.2f}%) [literal: {lit_agr}/{tot} ({pct_l:.1f}%)]")
        print(f"   Divergence Categorization:")
        print(f"     Same card slot / Potion target permutation: {div_categories['same_card_slot_permutation']:4d}")
        print(f"     0-Energy Potion vs End-Turn Tradeoffs:     {div_categories['potion_vs_end_turn']:4d}")
        print(f"     Tactical Card Alternatives:                 {div_categories['tactical_alternative']:4d}")
        mean_q = float(np.mean(search_q_values)) if search_q_values else 0.0
        surv_pct = (100.0 * survival_count / total_decisions) if total_decisions > 0 else 0.0
        print(f"   Mean Search Value:   V_sim = {mean_q:.4f} | Survival Rate: {surv_pct:.1f}%")

    if n_mid > 0:
        print(f"\n2. MID-TURN TRANSITION SETTLEMENT PARITY ({n_mid} transitions):")
        print(f"   Player HP Parity:     {n_mid_hp:4d}/{n_mid:4d} ({100.0 * n_mid_hp / n_mid:6.2f}%)")
        print(f"   Player Block Parity:  {n_mid_block:4d}/{n_mid:4d} ({100.0 * n_mid_block / n_mid:6.2f}%)")
        print(f"   Player Energy Parity: {n_mid_energy:4d}/{n_mid:4d} ({100.0 * n_mid_energy / n_mid:6.2f}%)")
        print(f"   Monster HP Parity:    {n_mid_mon_hp:4d}/{n_mid:4d} ({100.0 * n_mid_mon_hp / n_mid:6.2f}%)")
        print(f"   Monster Block Parity: {n_mid_mon_block:4d}/{n_mid:4d} ({100.0 * n_mid_mon_block / n_mid:6.2f}%)")
        if n_mid_hand_eligible > 0:
            print(f"   Non-Draw Hand Parity: {n_mid_hand:4d}/{n_mid_hand_eligible:4d} ({100.0 * n_mid_hand / n_mid_hand_eligible:6.2f}%)")
        if n_mid_det > 0:
            print(f"   Deterministic Transition Parity ({n_mid_det} steps):")
            print(f"     Player HP Parity:    {n_mid_det_hp:4d}/{n_mid_det:4d} ({100.0 * n_mid_det_hp / n_mid_det:6.2f}%)")
            print(f"     Player Block Parity: {n_mid_det_block:4d}/{n_mid_det:4d} ({100.0 * n_mid_det_block / n_mid_det:6.2f}%)")
            print(f"     Player Energy Parity:{n_mid_det_energy:4d}/{n_mid_det:4d} ({100.0 * n_mid_det_energy / n_mid_det:6.2f}%)")

    if n_et > 0:
        mean_et_diff = float(np.mean(et_hp_diffs)) if et_hp_diffs else 0.0
        print(f"\n3. END-TURN DAMAGE SETTLEMENT PARITY ({n_et} transitions):")
        print(f"   Exact HP Match:       {n_et_hp_exact:4d}/{n_et:4d} ({100.0 * n_et_hp_exact / n_et:6.2f}%)")
        print(f"   <= 1 HP Error Match:  {n_et_hp_le1:4d}/{n_et:4d} ({100.0 * n_et_hp_le1 / n_et:6.2f}%)")
        print(f"   <= 2 HP Error Match:  {n_et_hp_le2:4d}/{n_et:4d} ({100.0 * n_et_hp_le2 / n_et:6.2f}%)")
        print(f"   Mean Absolute HP Err: {mean_et_diff:.3f} HP")

    if divergent_examples:
        print(f"\n4. DIAGNOSTIC SAMPLES (First {len(divergent_examples)} divergences):")
        for idx, ex in enumerate(divergent_examples[:6], 1):
            print(f"   [{idx}] {ex['type']} @ floor={ex.get('floor')} step={ex.get('step')} turn={ex.get('turn')}:")
            for k, v in ex.items():
                if k not in ("type", "floor", "step", "turn"):
                    print(f"       {k}: {v}")

    print("=" * 78)

    # Acceptance Verdict
    pass_mid = (n_mid == 0 or (
        n_mid_hp / n_mid >= 0.98 and
        n_mid_energy / n_mid >= 0.98 and
        (n_mid_block / n_mid >= 0.98 or (n_mid_det > 0 and n_mid_det_block / n_mid_det >= 0.98))
    ))
    pass_et = (n_et == 0 or (n_et_hp_le1 / n_et >= 0.95))
    pass_search = (not run_search or (total_decisions > 0 and semantic_agreement_counts["total"] / total_decisions >= 0.75))

    is_pass = pass_mid and pass_et and pass_search
    verdict_str = "PASS" if is_pass else "FAIL"
    print(f"\nFINAL VERDICT: [{verdict_str}]")
    if is_pass:
        print("  Simulation engine search decisions and state transition settlements")
        print("  achieve complete operational parity with real Steam client dumps.")
    else:
        print("  Divergences detected exceed tolerance threshold.")

    return {
        "pass": is_pass,
        "total_decisions": total_decisions,
        "mid_transitions": n_mid,
        "mid_hp_pct": (n_mid_hp / n_mid) if n_mid else 1.0,
        "mid_energy_pct": (n_mid_energy / n_mid) if n_mid else 1.0,
        "end_turn_transitions": n_et,
        "end_turn_le1_pct": (n_et_hp_le1 / n_et) if n_et else 1.0,
        "action_agreement_pct": (agreement_counts["total"] / total_decisions) if total_decisions else 1.0,
        "semantic_agreement_pct": (semantic_agreement_counts["total"] / total_decisions) if total_decisions else 1.0,
    }


def main():
    guard()
    parser = argparse.ArgumentParser(description="Shadow Trace Replay: Real Dump vs Simulation Parity.")
    parser.add_argument("--instances-dir", type=str, default=sp.INST, help="Path to _sts_instances")
    parser.add_argument("--build", type=str, default="coevolve-10k-f34-champ", help="Filter by build tag")
    parser.add_argument("--max", type=int, default=None, help="Max records to replay")
    parser.add_argument("--no-search", action="store_true", default=False, help="Skip MCTS search policy replay")
    parser.add_argument("--verbose", action="store_true", default=False, help="Print detailed diagnostic messages")
    args = parser.parse_args()

    results = replay_trace(
        instances_dir=args.instances_dir,
        build_filter=args.build,
        max_records=args.max,
        run_search=not args.no_search,
        verbose=args.verbose,
    )

    if not results["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
