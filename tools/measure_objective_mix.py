"""Measure the macro objective mix (which reward term actually drives learning).

Motivation (measured 2026-10-18)
--------------------------------
On 4 training rollouts (214 macro steps) the macro return decomposed as

    floor progress  delta_floor/55     2.891   18.8%
    hp "survival"   0.08 * hp_ratio   12.501   81.2%
    heart win       3.0 terminal        0.000    0.0%

i.e. the objective was dominated by "be at high hp on every macro step".  Because
a longer run also has more macro steps, that term pays for DURATION a second time
and outvotes floor progress (per step: 0.0584 hp vs 0.0135 floor).  That is a
property of the reward definition, not of any one run, so it can be measured on
any checkpoint -- which is what this tool does, on the SAME trajectories under
every hp mode, so the comparison is paired.

Usage
-----
    python tools/measure_objective_mix.py --games 4 --mcts-sims 25 \
        --macro checkpoints/coevolution/best_macro.pt \
        --battle checkpoints/coevolution/best_battle.pt
"""
from __future__ import annotations

import argparse
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

import torch

from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import (
    MACRO_HP_MODES, play_coevolve_game, macro_reward_summary,
)


def main():
    ap = argparse.ArgumentParser(description="Macro reward decomposition on live rollouts")
    ap.add_argument("--games", type=int, default=4)
    ap.add_argument("--mcts-sims", type=int, default=25)
    ap.add_argument("--seed-base", type=int, default=20265001)
    ap.add_argument("--macro", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--hp-coef", type=float, default=0.08)
    ap.add_argument("--temp", type=float, default=1.0)
    args = ap.parse_args()

    ck_m = torch.load(args.macro, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=423, target_aux_dim=4)
    macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]
    critic_sd = ck_m.get("critic")
    ck_b = torch.load(args.battle, map_location="cpu", weights_only=False)
    battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]

    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4)
    macro_net.load_state_dict(macro_sd)
    macro_net.eval()
    battle_net = EntityTransformer(action_dim=76)
    battle_net.load_state_dict(battle_sd)
    battle_net.eval()
    critic = None
    if critic_sd is not None:
        critic = MacroCritic(obs_dim=423, aux_dim=4)
        critic.load_state_dict(critic_sd)
        critic.eval()

    print(f"[MIX] {args.games} training-mode rollouts, mcts_sims={args.mcts_sims}, temp={args.temp}, "
          f"hp_coef={args.hp_coef}")
    print(f"[MIX] macro={args.macro}\n[MIX] battle={args.battle}")

    agg = {m: {"floor": 0.0, "hp": 0.0, "win": 0.0} for m in MACRO_HP_MODES}
    steps_total = 0
    floors = []
    for i in range(args.games):
        seed = args.seed_base + i
        g = play_coevolve_game(
            seed=seed, macro_net=macro_net, battle_net=battle_net, macro_critic=critic,
            train=True, mcts_sims=args.mcts_sims, temp=args.temp,
            reward_opts={"hp_mode": "level", "hp_coef": args.hp_coef, "report_alt": True},
        )
        floors.append(int(g["floor"]))
        base = g.get("reward_terms")
        alts = g.get("reward_terms_alt") or {}
        per_roll = {"level": base, **alts}
        line = []
        for mode, terms in per_roll.items():
            if not terms:
                continue
            s = macro_reward_summary(terms)
            for k in agg[mode]:
                agg[mode][k] += s["totals"][k]
            line.append(f"{mode}: total {s['grand']:.3f} "
                        f"(floor {s['shares']['floor'] * 100:.1f}% / hp {s['shares']['hp'] * 100:.1f}% "
                        f"/ win {s['shares']['win'] * 100:.1f}%)")
        steps_total += len(base["floor"]) if base else 0
        print(f"[MIX] seed {seed} floor {g['floor']:2d} heart={bool(g.get('is_heart_win'))} "
              f"steps {len(base['floor']) if base else 0} | " + " | ".join(line), flush=True)

    print("-" * 78)
    print(f"[MIX] {len(floors)} rollouts, floors={floors}, macro steps={steps_total}")
    for mode in MACRO_HP_MODES:
        tot = agg[mode]
        grand = sum(tot.values())
        if grand <= 0:
            continue
        sh = {k: 100.0 * v / grand for k, v in tot.items()}
        per_step = {k: (v / steps_total if steps_total else 0.0) for k, v in tot.items()}
        print(f"[MIX] hp_mode={mode:<5s} total {grand:8.3f} | floor {tot['floor']:7.3f} ({sh['floor']:5.1f}%) "
              f"hp {tot['hp']:8.3f} ({sh['hp']:5.1f}%) win {tot['win']:6.3f} ({sh['win']:5.1f}%) "
              f"| per-step floor {per_step['floor']:.4f} hp {per_step['hp']:+.4f}")
    if steps_total:
        print(f"[MIX] entering Act 4 is worth 4/55 = {4 / 55.0:.4f} in the floor term; "
              f"one macro step of the legacy hp term is worth "
              f"{agg['level']['hp'] / steps_total:.4f} -- the campfire Recall trade is priced "
              f"against the latter, not the former.")


if __name__ == "__main__":
    main()
