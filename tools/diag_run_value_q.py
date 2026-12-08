#!/usr/bin/env python3
"""Why does the learned-value search lose 25 floors? Dump per-action Q.

Prints, for the first N battle decisions of one run, the legal actions and their
mean learned Q plus what the search picks. Also prints the hand-tuned rollout
teacher's action for the same state, so a systematic disagreement is visible.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import torch

import slay_next.training.train_coevolution as tc
from slay_next.models.macro_scorer import MacroScorer, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.search_value import aggregate_leaf_qs, make_run_value_fn, run_context

CARDS = {}


def load_card_names():
    import json
    p = os.path.join(ROOT, "data", "card_vocab.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            blob = json.load(fh)
        for i, n in enumerate(blob if isinstance(blob, list) else blob.get("cards", [])):
            CARDS[i] = n


def name_action(a: int, obs) -> str:
    if a == 75:
        return "EndTurn"
    if a >= 50:
        return f"Potion{(a - 50) // 5}"
    card_id = int(round(obs[96 + 8 * a] * 367.0)) if a < 40 else int(round(obs[96 + 8 * (a - 40)] * 367.0))
    return f"{CARDS.get(card_id, f'card{card_id}')}->{a % 4 if a < 40 else 'self'}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261001)
    ap.add_argument("--decisions", type=int, default=12)
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--horizon-turns", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--run-value-path", default=os.path.join(ROOT, "data/run_value_model.pt"))
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    args = ap.parse_args()
    load_card_names()

    ck = graft_legacy_weights(torch.load(args.macro_path, map_location="cpu", weights_only=False),
                              target_obs_dim=423, target_aux_dim=4)
    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4).eval()
    macro_net.load_state_dict(ck["ema"] if "ema" in ck else ck["net"])
    bck = torch.load(args.battle_path, map_location="cpu", weights_only=False)
    battle_net = EntityTransformer(action_dim=76).eval()
    battle_net.load_state_dict(bck["ema"] if "ema" in bck else bck["model_state_dict"])
    net, _blob = tc.load_run_value_model(args.run_value_path)
    value_fn = make_run_value_fn(net, device="cpu")

    orig = tc.battle_search_decision
    state = {"n": 0}

    def patched(env, battle_net_, n_sims, policy_prior, search_value="rollout", run_value_fn=None,
                stats=None, temp=0.05, horizon_turns=2, horizon_steps=12, n_dets=3):
        out = orig(env, battle_net_, n_sims, policy_prior, search_value, run_value_fn, stats,
                   temp, horizon_turns, horizon_steps, n_dets)
        if search_value != "run_value":
            return out
        state["n"] += 1
        if state["n"] > args.decisions:
            return out
        acts, terms, leaf_obs = env.get_battle_leaves(int(n_sims), horizon_turns, horizon_steps,
                                                      True, n_dets)
        obs = env.get_battle_obs()
        ctx = run_context(env)
        qs = np.clip(value_fn(np.asarray(leaf_obs, dtype=np.float32), ctx), -2.0, 3.0)
        per: dict[int, list[float]] = {}
        for a, q in zip(acts, qs):
            per.setdefault(int(a), []).append(float(q))
        hand_act, _ = env.get_battle_mcts(int(n_sims), prior=policy_prior)
        n_term = sum(1 for t in terms if t is not None)
        print(f"\n[Q] floor {env.get_current_floor()} decision {state['n']} | "
              f"leaves {len(acts)} ({n_term} resolved) | hp {env.get_current_hp()} | "
              f"learned={name_action(out[0], obs)} hand={name_action(hand_act, obs)}")
        for a in sorted(per):
            vals = per[a]
            print(f"      {name_action(a, obs):22s} Q {np.mean(vals):+0.4f} "
                  f"(n={len(vals)}, min {min(vals):+0.4f}, max {max(vals):+0.4f})")
        return out

    tc.battle_search_decision = patched
    try:
        g = tc.play_coevolve_game(int(args.seed), macro_net, battle_net, train=False,
                                 mcts_sims=args.sims, eval_mode="search",
                                 battle_search_value="run_value", run_value_fn=value_fn,
                                 battle_search_temp=args.temp,
                                 battle_search_horizon_turns=args.horizon_turns)
    finally:
        tc.battle_search_decision = orig
    print(f"\n[Q] run ended at floor {g['floor']}")


if __name__ == "__main__":
    main()
