#!/usr/bin/env python3
"""Probe the learned battle leaf value before trusting it with a 100-seed run.

Answers three questions in one go, on real states from real runs:

1. **Does it move?** mean within-decision spread of Q across candidate actions,
   and the sharpness of the distillation target (`dist_max`). A value that is
   flat inside a decision cannot rank actions no matter how well calibrated it is.
2. **Does it agree with the hand-tuned teacher?** per-decision action agreement
   between the rollout MCTS and the learned-leaf search. High agreement means the
   two values encode the same policy and swapping them is cosmetic; low agreement
   means they really disagree and the floors test is the decisive one.
3. **What does it do to the run?** floor reached and whether it wins its fights.

Usage
  .venv\\Scripts\\python.exe tools/probe_search_value.py --games 3 \\
      --run-value-path data/run_value_model.pt --agreement
"""
from __future__ import annotations

import argparse
import os
import sys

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
from slay_next.training.search_value import make_run_value_fn


class AgreementProbe:
    """Monkeypatch `battle_search_decision` so each learned-leaf decision is ALSO
    asked of the hand-tuned rollout search. Pure observer: the learned action is
    what gets played."""

    def __init__(self, sims: int):
        self.sims = sims
        self.agree = 0
        self.total = 0
        self._orig = None

    def __enter__(self):
        self._orig = tc.battle_search_decision
        orig = self._orig
        probe = self

        def patched(env, battle_net, n_sims, policy_prior, search_value="rollout",
                    run_value_fn=None, stats=None, temp=0.05,
                    horizon_turns=2, horizon_steps=12, n_dets=3):
            out = orig(env, battle_net, n_sims, policy_prior, search_value,
                       run_value_fn, stats, temp, horizon_turns, horizon_steps, n_dets)
            if search_value == "run_value" and out is not None:
                hand_act, _hand_dist = env.get_battle_mcts(int(n_sims), prior=policy_prior)
                probe.total += 1
                if int(out[0]) == int(hand_act):
                    probe.agree += 1
            return out

        tc.battle_search_decision = patched
        return self

    def __exit__(self, *exc):
        tc.battle_search_decision = self._orig
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Probe the learned battle leaf value")
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--sims", type=int, default=25)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--run-value-path", default=os.path.join(ROOT, "data/run_value_model.pt"))
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[20261001, 20261008, 20261015])
    ap.add_argument("--agreement", action="store_true",
                    help="also run the hand-tuned rollout search on every decision (~2x cost)")
    args = ap.parse_args()

    ck = graft_legacy_weights(torch.load(args.macro_path, map_location="cpu", weights_only=False),
                              target_obs_dim=423, target_aux_dim=4)
    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4).eval()
    macro_net.load_state_dict(ck["ema"] if "ema" in ck else ck["net"])
    bck = torch.load(args.battle_path, map_location="cpu", weights_only=False)
    battle_net = EntityTransformer(action_dim=76).eval()
    battle_net.load_state_dict(bck["ema"] if "ema" in bck else bck["model_state_dict"])

    net, blob = tc.load_run_value_model(args.run_value_path)
    meta = blob.get("meta", {}) if isinstance(blob, dict) else {}
    print(f"[PROBE] model {args.run_value_path}")
    if meta:
        print(f"[PROBE] meta: n_runs={meta.get('n_runs')} cv_r2={meta.get('cv_r2')} "
              f"floor_baseline_r2={meta.get('floor_baseline_r2')} "
              f"within_fight_span={meta.get('within_fight_span')} "
              f"corr_hp_ratio={meta.get('corr_hp_ratio')}")
    value_fn = make_run_value_fn(net, device="cpu")

    for seed in args.seeds[: args.games]:
        st: dict = {}
        probe = None
        if args.agreement:
            probe = AgreementProbe(args.sims)
            probe.__enter__()
        try:
            g = tc.play_coevolve_game(int(seed), macro_net, battle_net, train=False,
                                      mcts_sims=args.sims, eval_mode="search",
                                      battle_search_value="run_value", run_value_fn=value_fn,
                                      search_value_stats=st, battle_search_temp=args.temp)
        finally:
            if probe is not None:
                probe.__exit__()
        fights = g.get("combat_summary", []) or []
        lost = sum(1 for c in fights if not c.get("win"))
        print(f"\n[PROBE] seed {seed}: floor {g['floor']} | heart {g.get('is_heart_win')} | "
              f"fights lost {lost}/{len(fights)}")
        print(f"[PROBE]   {tc.summarise_stats(st)}")
        if probe is not None and probe.total:
            print(f"[PROBE]   action agreement with the hand-tuned rollout teacher: "
                  f"{probe.agree}/{probe.total} = {100.0 * probe.agree / probe.total:.1f}%")


if __name__ == "__main__":
    main()
