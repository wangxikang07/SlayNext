#!/usr/bin/env python3
"""Paired counterfactual evaluation of key-gated campfire Recall decisions.

Problem (docs/PROJECT_HANDOVER_2026-10-18.md §6):
    The macro scorer scores RECALL ~47..-90 points below SMITH/REST at every
    campfire, so with 0 pre-granted keys the policy never owns the Ruby Key and
    Act 4 can never be entered. The reward that would justify Recall is a
    *joint* event -- green key AND blue key AND Act-3 clear AND (rarely) a heart
    kill -- so plain on-policy GAE sees ~no positive return for it. This is a
    credit-assignment collapse, not a missing feature.

Method (handover §7 route 2, "targeted counterfactual replay"):
    For every seed we (1) play the game with the current policy and remember the
    first campfire at which Recall is offered while emerald AND sapphire are
    already held ("key-gated" state: the only remaining key is the Ruby one),
    then (2) replay the SAME seed from scratch and force Recall at exactly that
    decision. Everything before the branch point is identical by construction
    (the policy is deterministic in eval mode and the Rust engine's RNG state is
    a function of the action sequence), so the two runs are a paired
    counterfactual: the only difference is the campfire action.

    Both tails are scored with `macro_step_rewards` -- the trainer's own reward
    function, imported rather than re-derived -- and discounted at the macro GAE
    gamma 0.995. The paired difference
        adv = J(Recall) - J(current policy)
    is an unbiased, low-variance estimate of the advantage of Recall in that
    state, and is exactly the signal that the sparse terminal return fails to
    deliver. Samples are written as a distillation dataset.

Usage
    .venv\\Scripts\\python.exe tools\\gen_counterfactual_campfire.py \
        --seeds 400 --workers 16 --mode search --sims 50 \
        --out data/counterfactual_campfire_traj.pt --jsonl logs/campfire_cf.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time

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
from slay_next.training.train_coevolution import (
    play_coevolve_game,
    macro_step_rewards,
    macro_return_from,
)

RECALL_ACTION = 2
MACRO_GAMMA = 0.995


def _is_keyed_campfire(info: dict) -> bool:
    """Recall is offered and the only missing key is the Ruby one."""
    if info["phase"] != "CAMPFIRE":
        return False
    if RECALL_ACTION not in info["exec_actions"]:
        return False
    ruby, emerald, sapphire = info["keys"]
    return (not ruby) and emerald and sapphire


def play_branch(
    seed: int,
    macro_sd,
    battle_sd,
    critic_sd,
    mode: str,
    sims: int,
    force_recall_at: int | None = None,
) -> dict:
    """Play one game; optionally press Recall at the `force_recall_at`-th keyed campfire.

    Returns the decision log, the keyed-campfire snapshot (if any) and the final
    outcome, so the caller can compute the paired counterfactual return.
    """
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

    # records use the trainer's tuple layout: (obs, descs, action, floor, hp, max_hp, is_camp)
    records: list = []
    keyed: list[dict] = []
    state = {"keyed_seen": 0, "forced": False}

    def hook(info: dict) -> int | None:
        phase = info["phase"]
        is_camp = phase == "CAMPFIRE"
        records.append((None, None, info["chosen_idx"], info["floor"], info["hp"],
                        info["max_hp"], is_camp))
        if not _is_keyed_campfire(info):
            return None
        idx = len(records) - 1
        exec_actions = info["exec_actions"]
        recall_idx = exec_actions.index(RECALL_ACTION)
        keyed.append({
            "record_idx": idx,
            "floor": info["floor"],
            "act": info["act"],
            "hp": info["hp"],
            "max_hp": info["max_hp"],
            "keys": [bool(k) for k in info["keys"]],
            "obs": [float(v) for v in info["obs"]],
            "descs": [[float(v) for v in d] for d in info["descs"]],
            "cands": [int(a) for a in exec_actions],
            "scores": [float(s) for s in info["scores"]],
            "recall_idx": int(recall_idx),
            "policy_idx": int(info["chosen_idx"]),
        })
        if force_recall_at is not None and state["keyed_seen"] == force_recall_at:
            state["forced"] = True
            state["keyed_seen"] += 1
            return recall_idx
        state["keyed_seen"] += 1
        return None

    g = play_coevolve_game(
        seed=seed,
        macro_net=macro_net,
        battle_net=battle_net,
        macro_critic=macro_critic,
        train=False,
        mcts_sims=sims,
        eval_mode=mode,
        macro_hook=hook,
    )
    return {"seed": seed, "game": g, "records": records, "keyed": keyed,
            "forced": state["forced"]}


def _branch_return(branch: dict) -> tuple[float, list[float]]:
    """Discounted-to-go return of every recorded decision under the trainer's reward."""
    g = branch["game"]
    records = branch["records"]
    final_hp = g["hp"]
    max_hp = max(1, g.get("max_hp", 0) or 0)
    if max_hp <= 1:
        # The runner exposes the final deck/floor but not max HP; recover it from
        # the last record (campfires/card rewards always carry it).
        max_hp = max([r[5] for r in records] + [1])
    rewards = macro_step_rewards(records, g["floor"], final_hp, max_hp, bool(g["win"]))
    to_go = [macro_return_from(records, i, MACRO_GAMMA, rewards) for i in range(len(records))]
    return to_go, rewards


def run_pair(task: tuple) -> dict:
    seed, macro_sd, battle_sd, critic_sd, mode, sims = task
    base = play_branch(seed, macro_sd, battle_sd, critic_sd, mode, sims)
    out = {
        "seed": seed,
        "baseline_floor": base["game"]["floor"],
        "baseline_win": bool(base["game"]["win"]),
        "baseline_keys": [bool(k) for k in base["game"].get("keys", (False, False, False))],
        "keyed": base["keyed"],
        "samples": [],
        "branch": None,
    }
    if not base["keyed"]:
        return out

    # Evaluate the counterfactual on the FIRST keyed campfire only: after that
    # branch point the two runs diverge (different deck/keys), so a second
    # counterfactual in the same game would no longer be paired.
    b_to_go, _ = _branch_return(base)
    rec = base["keyed"][0]
    j_base = b_to_go[rec["record_idx"]]

    br = play_branch(seed, macro_sd, battle_sd, critic_sd, mode, sims, force_recall_at=0)
    if not br["forced"]:
        return out
    r_to_go, _ = _branch_return(br)
    j_recall = r_to_go[rec["record_idx"]]

    adv = float(j_recall - j_base)
    target = int(rec["recall_idx"]) if adv > 0 else int(rec["policy_idx"])
    out["branch"] = {
        "floor": br["game"]["floor"],
        "win": bool(br["game"]["win"]),
        "keys": [bool(k) for k in br["game"].get("keys", (False, False, False))],
        "j_base": float(j_base),
        "j_recall": float(j_recall),
        "adv": adv,
        "target_idx": target,
        "recalled": True,
    }
    out["samples"].append({
        "seed": seed,
        "floor": rec["floor"],
        "hp": rec["hp"],
        "max_hp": rec["max_hp"],
        "keys": rec["keys"],
        "obs": rec["obs"],
        "descs": rec["descs"],
        "cands": rec["cands"],
        "recall_idx": rec["recall_idx"],
        "policy_idx": rec["policy_idx"],
        "target_idx": target,
        "adv": adv,
        "j_base": float(j_base),
        "j_recall": float(j_recall),
    })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired counterfactual Recall dataset")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--seed-base", type=int, default=20262000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--mode", default="search", choices=["pure", "search"])
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data/counterfactual_campfire_traj.pt"))
    ap.add_argument("--jsonl", default="")
    args = ap.parse_args()

    ck_m = torch.load(args.macro_path, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=423, target_aux_dim=4)
    macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]
    critic_sd = ck_m.get("critic")
    ck_b = torch.load(args.battle_path, map_location="cpu", weights_only=False)
    battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]

    m_sha = hashlib.sha256(open(args.macro_path, "rb").read()).hexdigest()[:16]
    print(f"[CF] macro={args.macro_path} sha={m_sha}")
    print(f"[CF] battle={args.battle_path}")
    print(f"[CF] seeds={args.seeds} base={args.seed_base} workers={args.workers} "
          f"mode={args.mode} sims={args.sims}")
    print("=" * 78)

    tasks = [(args.seed_base + i, macro_sd, battle_sd, critic_sd, args.mode, args.sims)
             for i in range(args.seeds)]
    t0 = time.time()
    outs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, o in enumerate(ex.map(run_pair, tasks)):
            outs.append(o)
            if (i + 1) % 10 == 0 or o["samples"]:
                br = o["branch"]
                if br:
                    print(f"[{i+1:4d}/{args.seeds}] seed {o['seed']} keyed@{o['keyed'][0]['floor']:2d} "
                          f"base_floor={o['baseline_floor']:2d} recall_floor={br['floor']:2d} "
                          f"j_base={br['j_base']:+.4f} j_recall={br['j_recall']:+.4f} "
                          f"adv={br['adv']:+.4f} target={'RECALL' if br['target_idx'] == o['keyed'][0]['recall_idx'] else 'POLICY'}")
                else:
                    print(f"[{i+1:4d}/{args.seeds}] seed {o['seed']} base_floor={o['baseline_floor']:2d} (no keyed campfire)")
            if len(outs) % 25 == 0:
                print(f"    ... {len(outs)} seeds done in {time.time()-t0:.0f}s", flush=True)

    samples = [s for o in outs for s in o["samples"]]
    keyed_games = [o for o in outs if o["samples"]]
    floors = [o["baseline_floor"] for o in outs]
    advs = [s["adv"] for s in samples]
    n_pos = sum(1 for s in samples if s["adv"] > 0)
    print("\n" + "=" * 78)
    print(f"[CF] seeds={len(outs)} in {time.time()-t0:.1f}s")
    print(f"[CF] baseline avg floor: {np.mean(floors):.2f} | act3 clear: "
          f"{sum(f >= 51 for f in floors)}/{len(floors)} | act4: {sum(f >= 52 for f in floors)}")
    print(f"[CF] key-gated campfires found: {len(keyed_games)} in {len(keyed_games)} games")
    if samples:
        print(f"[CF] paired samples: {len(samples)} | Recall preferred: {n_pos} "
              f"({n_pos/len(samples)*100:.1f}%)")
        print(f"[CF] advantage: mean {np.mean(advs):+.4f} median {np.median(advs):+.4f} "
              f"min {np.min(advs):+.4f} max {np.max(advs):+.4f}")
        pos = [a for a in advs if a > 0]
        if pos:
            print(f"[CF] positive advantage mean {np.mean(pos):+.4f}")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        payload = {
            "samples": samples,
            "meta": {
                "macro_path": args.macro_path,
                "macro_sha16": m_sha,
                "battle_path": args.battle_path,
                "mode": args.mode,
                "sims": args.sims,
                "seeds": len(outs),
                "seed_base": args.seed_base,
                "gamma": MACRO_GAMMA,
                "n_samples": len(samples),
                "n_positive": n_pos,
            },
        }
        torch.save(payload, args.out)
        print(f"[CF] wrote {args.out} ({len(samples)} samples)")
    if args.jsonl:
        with open(args.jsonl, "w", encoding="utf-8") as f:
            for o in outs:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        print(f"[CF] wrote {args.jsonl}")


if __name__ == "__main__":
    main()
