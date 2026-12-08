#!/usr/bin/env python3
"""Where does the key chain break: the score margin, per mechanism.

A real clear needs all three keys, and the measured real-machine collection rates
are emerald 82%, sapphire (chest) 27%, campfire Recall 2%. Those numbers say
nothing about WHY a mechanism fails, and the answer turned out not to be "not
enough exploration": the campfire Recall carried a -35 saturated action bias, so
the greedy policy never pressed it in 230 opportunities (see
docs/plans/2026-10-19-recall-saturated-bias.md). This tool is the instrument that
makes the same question answerable for every mechanism at once:

  * CAMPFIRE Recall offered -> score margin of Recall vs the best other option,
    how often it is taken, and whether the "minimal-cost oracle" condition
    (emerald AND sapphire already held) changes the picture.
  * TREASURE chest key offered -> score margin of "take the key" vs "take the
    relic", and how often the key wins. The engine offers [0]=relic, [1]=key only
    when the chest actually contains the Sapphire Key.

Runs with no key scaffolding, so what you measure is what would happen on the
real machine (modulo the epsilon-less greedy policy matching the deployed one).

Usage
  .venv\\Scripts\\python.exe tools/diag_key_credit.py --games 30 --workers 12 --mode search
  .venv\\Scripts\\python.exe tools/diag_key_credit.py --games 30 --macro-path scratch/recall2/latest_macro.pt
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import torch
from slay_next.engine_version import guard
from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer

from slay_next.training.train_coevolution import play_coevolve_game

RECALL_ACTION = 2        # campfire exec action for Recall (Ruby Key)
CHEST_KEY_ACTION = 1     # treasure exec action for the key (0 = relic)
# Map room indices, matching MacroEncoder: 0 monster, 1 elite, 2 rest, 3 shop,
# 4 event, 5 treasure, 6 boss. The chosen node's type is read out of the chosen
# candidate's OFF_MROOM one-hot, so no env access is needed inside the hook.
from slay_next.training.train_coevolution import OFF_MLA2, OFF_MROOM  # noqa: E402

ROOM_NAMES = ("monster", "elite", "rest", "shop", "event", "treasure", "boss")


def _chosen_room(descs, chosen_idx: int) -> int:
    try:
        d = descs[chosen_idx]
        seg = d[OFF_MROOM:OFF_MROOM + 7]
        return max(range(len(seg)), key=lambda i: seg[i])
    except Exception:
        return -1


def _chosen_flame(descs, chosen_idx: int) -> bool:
    """Whether the CHOSEN map node is the burning elite (descriptor bit OFF_MLA2+6).

    The bit exists on both ends (Python build_choices and Java MacroEncoder
    "[275..281]: ... + flame elite flag"), so a policy that wants the emerald key
    CAN aim at the burning elite specifically. This flag measures whether it does.
    """
    try:
        return bool(descs[chosen_idx][OFF_MLA2 + 6] > 0.5)
    except Exception:
        return False


def run_one(task: tuple) -> dict:
    seed, macro_sd, battle_sd, sims, mode = task
    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4)
    macro_net.load_state_dict(macro_sd)
    macro_net.eval()
    battle_net = EntityTransformer(action_dim=76)
    battle_net.load_state_dict(battle_sd)
    battle_net.eval()

    events: list[dict] = []

    def hook(ev: dict):
        ph = ev.get("phase")
        if ph == "MAP":
            # Which room types does the policy actually walk into? The emerald key
            # needs the BURNING elite, whose flag lives at OFF_MLA2 + 6.
            _descs = ev.get("descs") or []
            _ci = int(ev.get("chosen_idx", 0))
            _scores = list(ev.get("scores") or [])
            _flame_idx = [i for i, d in enumerate(_descs)
                          if len(d) > OFF_MLA2 + 6 and d[OFF_MLA2 + 6] > 0.5]
            _fm = 0.0
            if _flame_idx and _scores:
                _best_flame = max(_scores[i] for i in _flame_idx)
                _others = [s for i, s in enumerate(_scores) if i not in _flame_idx]
                _fm = float(_best_flame - max(_others)) if _others else 0.0
            ri = _chosen_room(_descs, _ci)
            events.append({"kind": "map", "floor": int(ev["floor"]), "room": ri,
                           "flame": _chosen_flame(_descs, _ci),
                           "flame_offered": bool(_flame_idx),
                           "flame_margin": _fm,
                           "keys": [bool(k) for k in ev["keys"]], "taken": False,
                           "margin": 0.0})
            return None
        if ph == "CAMPFIRE" and RECALL_ACTION in ev.get("exec_actions", []):
            acts = list(ev["exec_actions"])
            sc = list(ev["scores"])
            i = acts.index(RECALL_ACTION)
            others = [s for j, s in enumerate(sc) if j != i]
            events.append({"kind": "campfire_recall", "floor": int(ev["floor"]),
                           "keys": [bool(k) for k in ev["keys"]],
                           "taken": int(ev["exec_actions"][ev["chosen_idx"]]) == RECALL_ACTION,
                           "margin": float(sc[i] - max(others)) if others else 0.0})
        elif ph == "TREASURE" and CHEST_KEY_ACTION in ev.get("exec_actions", []):
            acts = list(ev["exec_actions"])
            sc = list(ev["scores"])
            i = acts.index(CHEST_KEY_ACTION)
            relic_scores = [s for j, s in enumerate(sc) if j != i]
            events.append({"kind": "chest_key", "floor": int(ev["floor"]),
                           "keys": [bool(k) for k in ev["keys"]],
                           "taken": int(ev["exec_actions"][ev["chosen_idx"]]) == CHEST_KEY_ACTION,
                           "margin": float(sc[i] - max(relic_scores)) if relic_scores else 0.0})
        return None

    g = play_coevolve_game(
        seed=seed, macro_net=macro_net, battle_net=battle_net, macro_critic=None,
        train=False, mcts_sims=sims, eval_mode=mode, macro_hook=hook,
    )
    return {"seed": seed, "floor": g["floor"], "win": bool(g["win"]),
            "keys": [bool(k) for k in (g.get("keys") or (False, False, False))],
            "combat": [
                {"floor": int(c.get("floor", 0)), "is_elite": bool(c.get("is_elite")),
                 "is_boss": bool(c.get("is_boss")), "win": bool(c.get("win")),
                 "hp_lost": int(c.get("dmg_lost", 0) or 0),
                 "monsters": str(c.get("monsters", ""))[:40]}
                for c in (g.get("combat_summary") or [])
            ],
            "events": events}


def summarize(kind: str, evs: list[dict]) -> None:
    if not evs:
        print(f"\n[{kind}] never offered in {len(evs)} events -- structurally unreachable "
              f"for this deck/policy; nothing can be learned from it")
        return
    taken = sum(1 for e in evs if e["taken"])
    margins = [e["margin"] for e in evs]
    print(f"\n[{kind}] offered {len(evs)} | taken {taken} ({100.0 * taken / len(evs):.1f}%)")
    print(f"  margin (this option vs best other): mean {statistics.mean(margins):+7.2f} | "
          f"median {statistics.median(margins):+7.2f} | max {max(margins):+7.2f} | "
          f"min {min(margins):+7.2f} | positive in {sum(1 for m in margins if m > 0)}/{len(margins)}")
    if kind == "campfire_recall":
        # The minimal-cost oracle: spend the campfire on the key only once the
        # other two keys are already held, so the upgrade/rest is not wasted on a
        # run that will die before Act 3 anyway.
        keyed = [e for e in evs if e["keys"][1] and e["keys"][2]]
        if keyed:
            mk = [e["margin"] for e in keyed]
            print(f"  when emerald+sapphire already held (n={len(keyed)}): "
                  f"margin mean {statistics.mean(mk):+7.2f} | taken "
                  f"{sum(1 for e in keyed if e['taken'])}/{len(keyed)}")
        early = [e for e in evs if not (e["keys"][1] and e["keys"][2])]
        if early:
            me = [e["margin"] for e in early]
            print(f"  before both other keys held (n={len(early)}):  "
                  f"margin mean {statistics.mean(me):+7.2f} | taken "
                  f"{sum(1 for e in early if e['taken'])}/{len(early)}")


def wilson_ci(k: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    """Calculate the Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    spread = (z * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))) / denom
    return (max(0.0, center - spread), min(1.0, center + spread))


def summarize_chest_credit(rows: list[dict]) -> dict:
    """Print the (key_take) x (act4_reach, heart_win) 2x2 attribution table with Wilson intervals."""
    taken_runs = []
    refused_runs = []
    never_runs = []

    for r in rows:
        chest_evs = [e for e in r.get("events", []) if e.get("kind") == "chest_key"]
        if not chest_evs:
            never_runs.append(r)
        elif any(e.get("taken") for e in chest_evs):
            taken_runs.append(r)
        else:
            refused_runs.append(r)

    print("\n" + "=" * 78)
    print("SAPPHIRE (CHEST KEY) CREDIT TABLE  (2x2 Outcomes: Taken vs Refused)")
    print("=" * 78)
    offered_tot = len(taken_runs) + len(refused_runs)
    print(f"Total runs: {len(rows)} | Chest key offered in {offered_tot}/{len(rows)} runs")
    print(f"{'Group':<22} | {'N':<5} | {'Act4 Reach':<23} | {'Heart Win':<23}")
    print("-" * 78)

    stats = {}
    for key, label, group in (("taken", "Key Taken (Sapphire)", taken_runs),
                              ("refused", "Key Refused (Relic)", refused_runs),
                              ("never", "Never Encountered", never_runs)):
        n_g = len(group)
        if n_g == 0:
            print(f"{label:<22} | {0:<5} | {'0/0 (n/a)':<23} | {'0/0 (n/a)':<23}")
            stats[key] = {"n": 0, "act4": 0, "act4_rate": 0.0, "act4_ci": (0.0, 0.0), "heart": 0, "heart_rate": 0.0, "heart_ci": (0.0, 0.0)}
            continue
        act4 = sum(1 for r in group if r.get("floor", 0) >= 52)
        act4_rate = act4 / n_g
        act4_ci = wilson_ci(act4, n_g)

        heart = sum(1 for r in group if r.get("win"))
        heart_rate = heart / n_g
        h_ci = wilson_ci(heart, n_g)

        stats[key] = {
            "n": n_g,
            "act4": act4,
            "act4_rate": round(act4_rate, 4),
            "act4_ci": (round(act4_ci[0], 4), round(act4_ci[1], 4)),
            "heart": heart,
            "heart_rate": round(heart_rate, 4),
            "heart_ci": (round(h_ci[0], 4), round(h_ci[1], 4)),
        }

        print(f"{label:<22} | {n_g:<5} | "
              f"{act4:3d}/{n_g:<3} ({act4_rate*100:4.1f}% [{act4_ci[0]*100:4.1f}%-{act4_ci[1]*100:4.1f}%]) | "
              f"{heart:3d}/{n_g:<3} ({heart_rate*100:4.1f}% [{h_ci[0]*100:4.1f}%-{h_ci[1]*100:4.1f}%])")
    print("=" * 78)
    return stats


def main() -> None:
    guard()
    ap = argparse.ArgumentParser(description="Key-chain credit diagnostics (Recall + chest key)")
    ap.add_argument("--games", type=int, default=30)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--sims", type=int, default=25)
    ap.add_argument("--mode", default="search", choices=["pure", "search"])
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "scratch/recall2/latest_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "scratch/recall2/latest_battle.pt"))
    ap.add_argument("--seed-base", type=int, default=20266001)
    ap.add_argument("--dump", default="")
    ap.add_argument("--load", default="", help="Path to json file dumped with --dump to inspect offline")
    args = ap.parse_args()

    if args.load:
        with open(args.load, "r", encoding="utf-8") as f:
            rows = json.load(f)
        print(f"[DIAG] loaded {len(rows)} pre-recorded runs from {args.load}")
    else:
        ck = torch.load(args.macro_path, map_location="cpu", weights_only=False)
        ck = graft_legacy_weights(ck, target_obs_dim=423, target_aux_dim=4)
        macro_sd = ck["ema"] if "ema" in ck else ck["net"]
        ck_b = torch.load(args.battle_path, map_location="cpu", weights_only=False)
        battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]
        print(f"[DIAG] macro={args.macro_path} battle={args.battle_path} "
              f"| mode={args.mode} games={args.games}")

        tasks = [(args.seed_base + i * 7, macro_sd, battle_sd, args.sims, args.mode)
                 for i in range(args.games)]
        rows = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, r in enumerate(ex.map(run_one, tasks)):
                rows.append(r)
                print(f"[{i+1:03d}/{args.games}] seed {r['seed']} floor={r['floor']:2d} "
                      f"keys={[int(k) for k in r['keys']]} events={len(r['events'])}", flush=True)


    n = len(rows)
    print("\n" + "=" * 74)
    floors = [r["floor"] for r in rows]
    print(f"[RUNS] n={n} | avg floor {statistics.mean(floors):.2f} | max {max(floors)} "
          f"| act3 clear {sum(1 for f in floors if f >= 51)} | act4 entry "
          f"{sum(1 for f in floors if f >= 52)} | heart {sum(1 for r in rows if r['win'])}")
    # Where do runs actually END? Average floor hides whether the wall is an act
    # transition or a specific stretch inside one, and "Act-3 clear 22%" says
    # nothing about the 78% that died earlier in the same act.
    bands = [(1, 16, "Act 1 (1-16)"), (17, 33, "Act 2 (17-33)"),
             (34, 50, "Act 3 (34-50)"), (51, 51, "Act-3 boss (51)"),
             (52, 54, "Act 4 (52-54)"), (55, 99, "Heart (55+)")]
    print("  run-end floor distribution:")
    for lo, hi, label in bands:
        k = sum(1 for f in floors if lo <= f <= hi)
        if k:
            print(f"    {label:20s} {k:3d}/{n} = {100.0 * k / n:5.1f}%")
    for i, name in enumerate(("ruby", "emerald", "sapphire")):
        k = sum(1 for r in rows if r["keys"][i])
        print(f"  {name:8s} {k}/{n} = {100.0 * k / n:.1f}%")
    allk = sum(1 for r in rows if all(r["keys"]))
    print(f"  all three {allk}/{n} = {100.0 * allk / n:.1f}%")

    evs = [e for r in rows for e in r["events"]]
    maps = [e for e in evs if e["kind"] == "map"]
    if maps:
        counts = {i: 0 for i in range(7)}
        for e in maps:
            if 0 <= e["room"] < 7:
                counts[e["room"]] += 1
        tot = max(1, sum(counts.values()))
        print(f"\n[map] {len(maps)} node choices over {n} runs "
              f"({len(maps) / max(1, n):.1f} per run):")
        print("  " + " | ".join(f"{ROOM_NAMES[i]} {100.0 * c / tot:.0f}%"
                                for i, c in counts.items() if c))
        elites = counts[1]
        print(f"  elites chosen {elites} ({elites / max(1, n):.2f} per run). The emerald key "
              f"needs the BURNING elite specifically; the map candidate carries no flame bit, so "
              f"the policy cannot aim at it -- only ~1 in 3 elites is the flame node.")
        flame_chosen = sum(1 for e in maps if e.get("flame"))
        flame_off = sum(1 for e in maps if e.get("flame_offered"))
        print(f"  burning elite ON OFFER at {flame_off}/{len(maps)} map decisions; "
              f"CHOSEN {flame_chosen} times -> emerald reachable at "
              f"{100.0 * flame_chosen / max(1, n):.0f}% of runs at this rate")
        if flame_off == 0:
            print("  !! the flame bit was NEVER set on any candidate: either "
                  "is_flame_elite_node() is not wired into build_choices, or it is False "
                  "all run. An option the descriptor cannot mark is an option the policy "
                  "can never aim at.")
        else:
            _fms = [e["flame_margin"] for e in maps if e.get("flame_offered")]
            print(f"  burning-elite score margin (best flame node vs best other option) "
                  f"over those {len(_fms)} decisions: mean {statistics.mean(_fms):+7.2f} | "
                  f"median {statistics.median(_fms):+7.2f} | max {max(_fms):+7.2f} | "
                  f"positive in {sum(1 for v in _fms if v > 0)}/{len(_fms)}")
    summarize("campfire_recall", [e for e in evs if e["kind"] == "campfire_recall"])
    summarize("chest_key", [e for e in evs if e["kind"] == "chest_key"])
    summarize_chest_credit(rows)


    # Which FIGHTS end the run? "Act 2 kills 31% of runs" is not actionable until
    # it names the encounter, and the Act-2/3 monster behaviours are still a P1
    # fidelity item -- so this is the pointer into that audit.
    print("\n[where runs die] losing combat by act band:")
    for lo, hi, label in ((1, 16, "Act 1"), (17, 33, "Act 2"), (34, 51, "Act 3")):
        kills: dict[str, int] = {}
        for r in rows:
            if not (lo <= r["floor"] <= hi):
                continue
            lost = [c for c in r["combat"] if not c["win"]]
            if lost:
                last = max(lost, key=lambda c: c["floor"])
                nm = last["monsters"].strip("[]'\" ") or "?"
                # Encounter names come back as a comma list; the first monster is
                # enough to identify the fight for a single-encounter or elite.
                kills[nm.split(",")[0]] = kills.get(nm.split(",")[0], 0) + 1
        if not kills:
            continue
        tot = sum(kills.values())
        print(f"  {label}: {tot} runs")
        for nm, k in sorted(kills.items(), key=lambda kv: -kv[1])[:6]:
            print(f"    {nm:34s} {k:3d}")
    combats = [c for r in rows for c in r["combat"]]
    for label, sel in (("elite", [c for c in combats if c["is_elite"]]),
                       ("boss", [c for c in combats if c["is_boss"] and not c["is_elite"]]),
                       ("hallway", [c for c in combats if not c["is_elite"] and not c["is_boss"]])):
        if not sel:
            print(f"\n[combat/{label}] none fought")
            continue
        wins = sum(1 for c in sel if c["win"])
        hp = [c["hp_lost"] for c in sel]
        print(f"\n[combat/{label}] {len(sel)} fights | won {wins} "
              f"({100.0 * wins / len(sel):.1f}%) | hp lost mean {statistics.mean(hp):.1f} "
              f"| median {statistics.median(hp):.0f} | max {max(hp)}")
    elites = [c for c in combats if c["is_elite"]]
    if elites:
        by_name: dict[str, list[int]] = {}
        for c in elites:
            by_name.setdefault(c["monsters"], []).append(1 if c["win"] else 0)
        print("  elite fights by monster (wins/n):")
        for nm, v in sorted(by_name.items(), key=lambda kv: -len(kv[1]))[:8]:
            print(f"    {nm:42s} {sum(v)}/{len(v)}")

    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            json.dump(rows, f)
        print(f"\n[DIAG] wrote {args.dump}")


if __name__ == "__main__":
    main()
