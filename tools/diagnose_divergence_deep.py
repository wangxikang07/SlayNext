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
import sts_rust_engine as E
import tools.sync_parity_real as sp
from tools.trace_divergence import classify_combat_type, compute_simulation_budget, is_semantic_action_match

def main():
    guard()
    parser = argparse.ArgumentParser()
    parser.add_argument("--max", type=int, default=1500)
    parser.add_argument("--build", type=str, default="multi-horizon-step8k")
    args = parser.parse_args()

    instances = sorted(glob.glob("C:/made_in_AI/slay/_sts_instances/p*/obsdump.jsonl"))
    print(f"[DIAGNOSE] Scanning {len(instances)} instances for build '{args.build}' up to {args.max} records...")

    records = []
    for p in instances:
        with open(p, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    if args.build in r.get("build", ""):
                        records.append(r)
                except Exception:
                    continue

    print(f"[DIAGNOSE] Total records loaded: {len(records)}")
    if len(records) > args.max:
        records = records[-args.max:]
    print(f"[DIAGNOSE] Selected latest {len(records)} records for frame-by-frame deep audit.")

    block_mismatches = []
    monster_hp_mismatches = []
    endturn_mismatches = []
    boss_action_mismatches = []
    elite_action_mismatches = []

    n_mid = 0
    n_mid_block_ok = 0
    n_mid_mhp_ok = 0
    n_et = 0
    n_et_exact = 0

    n_act_total = 0
    n_act_boss_total = 0
    n_act_boss_ok = 0

    for i in range(len(records) - 1):
        r1 = records[i]
        r2 = records[i + 1]

        chosen = r1.get("chosen")
        if chosen is None:
            continue

        c_type = classify_combat_type(r1)
        args_tuple = sp.sync_args(r1)
        player, potions, relics, hand, draw, discard, exhaust, monsters, monster_powers, turn, rng_seed, sim_idx, floor, act, is_hard_or_boss, floors_to_boss = args_tuple

        # Check Action agreement for Boss & Elite
        if c_type == "boss" and len(boss_action_mismatches) < 15:
            n_act_boss_total += 1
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
                if is_semantic_action_match(chosen, sim_act, hand, monsters):
                    n_act_boss_ok += 1
                else:
                    boss_action_mismatches.append({
                        "floor": floor,
                        "turn": turn,
                        "real_chosen": chosen,
                        "sim_search": sim_act,
                        "hand": r1.get("snap", {}).get("hand", []),
                        "monsters": [(m.get("name"), m.get("hp"), m.get("intent")) for m in r1.get("snap", {}).get("monsters", [])]
                    })
            except Exception as e:
                pass

        # Check sequential transition
        same_combat = (
            r1.get("floor") == r2.get("floor") and
            r2.get("step") == r1.get("step") + 1 and
            abs(r2.get("t", 0) - r1.get("t", 0)) < 45000
        )
        if not same_combat:
            continue

        try:
            sim_res = E.sync_battle_step(
                player, potions, relics, hand, draw, discard, exhaust,
                monsters, monster_powers, turn, rng_seed, chosen,
                sim_idx, floor, act, is_hard_or_boss, floors_to_boss
            )
        except Exception:
            continue

        if chosen == 75 or (len(r1.get("mask", [])) == 66 and chosen == 65):
            # End turn
            n_et += 1
            real_hp = r2.get("snap", {}).get("hp", 0)
            sim_hp = sim_res["player_hp"]
            if real_hp == sim_hp:
                n_et_exact += 1
            else:
                if len(endturn_mismatches) < 15:
                    endturn_mismatches.append({
                        "floor": floor,
                        "turn": turn,
                        "real_hp": real_hp,
                        "sim_hp": sim_hp,
                        "diff": real_hp - sim_hp,
                        "monsters": [(m.get("name"), m.get("intent"), m.get("intent_dmg")) for m in r1.get("snap", {}).get("monsters", [])]
                    })
        else:
            # Mid-turn transition
            if sim_res.get("victory") or sim_res.get("is_terminal") or sim_res.get("break_reason") == "BattleEnded":
                continue
            t1 = r1.get("snap", {}).get("turn")
            t2 = r2.get("snap", {}).get("turn")
            if t1 is not None and t2 is not None and t1 == t2:
                n_mid += 1
                real_snap = r2.get("snap", {})
                real_block = real_snap.get("block", 0)
                sim_block = sim_res["player_block"]
                if real_block == sim_block:
                    n_mid_block_ok += 1
                else:
                    if len(block_mismatches) < 10:
                        card_name = r1.get("snap", {}).get("hand", [])[chosen] if chosen < len(r1.get("snap", {}).get("hand", [])) else f"action_{chosen}"
                        block_mismatches.append({
                            "floor": floor,
                            "turn": turn,
                            "card": card_name,
                            "real_block": real_block,
                            "sim_block": sim_block,
                            "diff": real_block - sim_block,
                            "powers": r1.get("snap", {}).get("player_powers", {})
                        })

                # Check monster HP
                sim_m_hp = sim_res.get("monster_hp", [])
                real_monsters = real_snap.get("monsters", [])
                mhp_match = True
                mhp_details = []
                for idx, rm in enumerate(real_monsters):
                    if idx < len(sim_m_hp):
                        rh = rm.get("hp", 0)
                        sh = sim_m_hp[idx]
                        if rh != sh:
                            mhp_match = False
                            mhp_details.append((rm.get("name"), rh, sh))
                if mhp_match:
                    n_mid_mhp_ok += 1
                else:
                    if len(monster_hp_mismatches) < 10:
                        card_name = r1.get("snap", {}).get("hand", [])[chosen] if chosen < len(r1.get("snap", {}).get("hand", [])) else f"action_{chosen}"
                        monster_hp_mismatches.append({
                            "floor": floor,
                            "turn": turn,
                            "card": card_name,
                            "mhp_diff": mhp_details,
                            "relics": relics
                        })

    print("\n" + "=" * 70)
    print("DEEP TRANSITION & ACTION SETTLEMENT AUDIT REPORT")
    print("=" * 70)
    print(f"Mid-Turn Transitions: {n_mid}")
    print(f"  - Block Exact Match:      {n_mid_block_ok}/{n_mid} ({n_mid_block_ok/max(1, n_mid)*100:.2f}%)")
    print(f"  - Monster HP Exact Match: {n_mid_mhp_ok}/{n_mid} ({n_mid_mhp_ok/max(1, n_mid)*100:.2f}%)")
    print(f"End-Turn Transitions: {n_et}")
    print(f"  - Player HP Exact Match:  {n_et_exact}/{n_et} ({n_et_exact/max(1, n_et)*100:.2f}%)")
    if n_act_boss_total > 0:
        print(f"Boss Actions Evaluated: {n_act_boss_total}")
        print(f"  - Boss Action Agreement:  {n_act_boss_ok}/{n_act_boss_total} ({n_act_boss_ok/n_act_boss_total*100:.2f}%)")

    print("\n[TOP BLOCK MISMATCHES]")
    for b in block_mismatches[:5]:
        print(" ", b)

    print("\n[TOP MONSTER HP MISMATCHES]")
    for m in monster_hp_mismatches[:5]:
        print(" ", m)

    print("\n[TOP END-TURN HP MISMATCHES]")
    for e in endturn_mismatches[:5]:
        print(" ", e)

    print("\n[TOP BOSS ACTION DIVERGENCES]")
    for a in boss_action_mismatches[:5]:
        print(" ", a)
    print("=" * 70)

if __name__ == "__main__":
    main()
