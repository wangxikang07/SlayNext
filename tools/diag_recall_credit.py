#!/usr/bin/env python3
"""Counterfactual diagnosis of the campfire Recall (Ruby Key) decision.

The handover (docs/PROJECT_HANDOVER_2026-10-18.md §6) reports that the macro
scorer assigns Recall a large negative score at the pre-boss campfire
(SMITH +29.32 vs RECALL -18.42 on seed 686579304), so no Act-4 entry ever
happens once the key scaffolding is removed.

Before touching any algorithm this tool answers the measurement questions that
diagnosis depends on, under the SAME seeds, weights and eval mode ("measurement
before judgement"):

  Q1  Is the Recall physical channel intact in the simulator?
      -> force_recall arm must end with keys ruby=True and, when the other two
         keys are also owned, must actually enter Act 4 (floor >= 52).
  Q2  What is the *true* causal value of pressing Recall?
      -> compare `model` (argmax), `no_recall` (argmax restricted to non-Recall)
         and `force_recall` / `keyed_recall` arms on identical seeds.
  Q3  How key-aware is the current scorer?
      -> log every campfire decision (floor, keys, candidate ids, raw scores).
         The analysis prints Recall-vs-best-other score margins grouped by key
         state, and the synthetic key-sensitivity probe re-scores the recorded
         descriptors with obs[420:423] flipped.

Arms
  model         : unmodified argmax policy (the deployed behaviour)
  no_recall     : argmax over candidates excluding Recall (upper bound of the
                  "never recall" policy the network currently implements)
  force_recall  : press Recall at the first campfire where it is offered
  keyed_recall  : press Recall only when emerald AND sapphire are already held
                  (the minimal-cost oracle: it never spends the upgrade before
                  the other two keys are secured)

Every arm is run per-seed in a worker process; results and the full campfire
trace are written as JSONL so the analysis is reproducible from disk.

Usage
  .venv\\Scripts\\python.exe tools\\diag_recall_credit.py --games 30 --mode search \
      --sims 50 --workers 8 --arm model --out logs/recall_model.jsonl
  .venv\\Scripts\\python.exe tools\\diag_recall_credit.py --games 30 --mode pure \
      --workers 8 --arm keyed_recall --out logs/recall_keyed.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import torch

from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game

RECALL_ACTION = 2  # campfire action id (CampfireChoice::Recall), cf. campfire.rs
REST_ACTION = 0
SMITH_ACTION = 1


def _campfire_choice(info: dict) -> int | None:
    """Choose an override index for the current candidate list (arm logic)."""
    exec_actions = info["exec_actions"]
    if RECALL_ACTION not in exec_actions:
        return None
    recall_idx = exec_actions.index(RECALL_ACTION)
    scores = info["scores"]
    arm = info["_arm"]
    if arm == "force_recall":
        return recall_idx
    if arm == "keyed_recall":
        ruby, emerald, sapphire = info["keys"]
        # Only spend the campfire once the other two keys are secured.
        return recall_idx if (emerald and sapphire) else None
    if arm == "no_recall":
        best_i, best_s = None, -1e30
        for i, s in enumerate(scores):
            if exec_actions[i] == RECALL_ACTION:
                continue
            if s > best_s:
                best_i, best_s = i, s
        return best_i
    return None  # model arm: pure observer


def run_single(task: tuple) -> dict:
    seed, macro_sd, battle_sd, critic_sd, mode, mcts_sims, arm, train, temp = task
    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4)
    macro_net.load_state_dict(macro_sd)
    macro_net.eval()
    battle_net = EntityTransformer(action_dim=76)
    battle_net.load_state_dict(battle_sd)
    battle_net.eval()
    macro_critic = None
    if critic_sd is not None:
        macro_critic = MacroCritic(obs_dim=423, aux_dim=4)
        macro_critic.load_state_dict(critic_sd)
        macro_critic.eval()

    trace: list[dict] = []

    def hook(info: dict) -> int | None:
        if info["phase"] != "CAMPFIRE":
            return None
        info = dict(info)
        info["_arm"] = arm
        override = _campfire_choice(info)
        exec_actions = info["exec_actions"]
        scores = info["scores"]
        ruby, emerald, sapphire = info["keys"]
        chosen = override if override is not None else info["chosen_idx"]
        trace.append({
            "floor": info["floor"],
            "act": info["act"],
            "hp": info["hp"],
            "max_hp": info["max_hp"],
            "keys": [bool(ruby), bool(emerald), bool(sapphire)],
            "cands": [int(a) for a in exec_actions],
            "scores": [float(s) for s in scores],
            "argmax_act": int(exec_actions[info["chosen_idx"]]),
            "taken_act": int(exec_actions[chosen]),
            "recall_available": bool(RECALL_ACTION in exec_actions),
            "obs_keys": [float(info["obs"][420]), float(info["obs"][421]), float(info["obs"][422])],
            "obs_floor": float(info["obs"][3]),
            "obs_hp_ratio": float(info["obs"][0]),
            "obs": [float(x) for x in info["obs"]],
            "descs": [[float(x) for x in d] for d in info["descs"]],
        })
        return override

    g = play_coevolve_game(
        seed=seed,
        macro_net=macro_net,
        battle_net=battle_net,
        macro_critic=macro_critic,
        train=train,
        mcts_sims=mcts_sims,
        eval_mode=mode,
        temp=temp,
        macro_hook=hook,
    )
    floor = g["floor"]
    return {
        "seed": seed,
        "arm": arm,
        "floor": floor,
        "win": bool(g.get("is_heart_win", False)),
        "act3_clear": floor >= 51,
        "act4_reach": floor >= 52,
        "heart_reach": floor >= 55,
        "keys": [bool(k) for k in g.get("keys", (False, False, False))],
        "phase": g.get("phase", ""),
        "trace": trace,
    }


def _load_ckpts(macro_path: str, battle_path: str):
    ck_m = torch.load(macro_path, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=423, target_aux_dim=4)
    macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]
    critic_sd = ck_m.get("critic")
    ck_b = torch.load(battle_path, map_location="cpu", weights_only=False)
    battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]
    return macro_sd, battle_sd, critic_sd, ck_m


def main() -> None:
    ap = argparse.ArgumentParser(description="Campfire Recall counterfactual diagnosis")
    ap.add_argument("--games", type=int, default=30)
    ap.add_argument("--mode", default="search", choices=["pure", "search"])
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--arm", default="model",
                    choices=["model", "no_recall", "force_recall", "keyed_recall"])
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--out", default="")
    ap.add_argument("--seed-base", type=int, default=20261001,
                    help="same seed set as tools/eval_sim_search.py by default")
    ap.add_argument("--seed-stride", type=int, default=7)
    ap.add_argument("--train", action="store_true",
                    help="sample macros like the trainer (temperature + epsilon mixing)")
    ap.add_argument("--temp", type=float, default=1.05,
                    help="macro temperature used when --train is set")
    args = ap.parse_args()

    macro_sd, battle_sd, critic_sd, ck_m = _load_ckpts(args.macro_path, args.battle_path)
    step = ck_m.get("step", ck_m.get("game", "?"))
    print(f"[DIAG] macro={args.macro_path} step={step} battle={args.battle_path}")
    print(f"[DIAG] arm={args.arm} games={args.games} mode={args.mode} sims={args.sims} "
          f"workers={args.workers} seeds={args.seed_base}+{args.seed_stride}i")
    print("=" * 78)

    tasks = [
        (args.seed_base + i * args.seed_stride, macro_sd, battle_sd, critic_sd,
         args.mode, args.sims, args.arm, bool(args.train), float(args.temp))
        for i in range(args.games)
    ]
    t0 = time.time()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(run_single, tasks)):
            results.append(res)
            print(f"[{i+1:02d}/{args.games}] seed {res['seed']} floor={res['floor']:2d} "
                  f"keys={res['keys']} a4={res['act4_reach']} heart={res['win']} "
                  f"campfires={len(res['trace'])}", flush=True)
    elapsed = time.time() - t0

    floors = [r["floor"] for r in results]
    n = len(results)
    print("\n" + "=" * 78)
    print(f"[RESULT] arm={args.arm} mode={args.mode} sims={args.sims} in {elapsed:.1f}s")
    print(f"  avg_floor       : {np.mean(floors):.2f} (std {np.std(floors):.2f})")
    print(f"  median / max    : {np.median(floors):.1f} / {max(floors)}")
    print(f"  act1_clear(>=17): {sum(f >= 17 for f in floors)}/{n}")
    print(f"  act2_clear(>=34): {sum(f >= 34 for f in floors)}/{n}")
    print(f"  act3_clear(>=51): {sum(f >= 51 for f in floors)}/{n}")
    print(f"  act4_reach(>=52): {sum(f >= 52 for f in floors)}/{n}")
    print(f"  heart_reach(>=55): {sum(f >= 55 for f in floors)}/{n}")
    print(f"  heart_win       : {sum(r['win'] for r in results)}/{n}")

    recall_avail = [rec for r in results for rec in r["trace"] if rec["recall_available"]]
    recall_taken = [rec for rec in recall_avail if rec["taken_act"] == RECALL_ACTION]
    print(f"  campfire Recall offered: {len(recall_avail)} | taken: {len(recall_taken)}")
    for label, pred in (("keys=(0,1,1)", lambda k: k == [False, True, True]),
                        ("keys=(0,0,1)", lambda k: k == [False, False, True]),
                        ("keys=(0,0,0)", lambda k: k == [False, False, False])):
        sub = [rec for rec in recall_avail if pred(rec["keys"])]
        if not sub:
            continue
        margins = []
        for rec in sub:
            s = dict(zip(rec["cands"], rec["scores"]))
            others = [v for k, v in s.items() if k != RECALL_ACTION]
            margins.append(s[RECALL_ACTION] - max(others))
        taken_recall = sum(1 for rec in sub if rec["taken_act"] == RECALL_ACTION)
        chosen_acts = Counter(rec["argmax_act"] for rec in sub)
        print(f"  {label}: n={len(sub)} recall_taken={taken_recall} "
              f"argmax={dict(chosen_acts)} margin_mean={np.mean(margins):+.2f} "
              f"margin_max={np.max(margins):+.2f}")

    out = args.out
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[DIAG] wrote {out}")


if __name__ == "__main__":
    main()
