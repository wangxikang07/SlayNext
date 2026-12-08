"""Measure what the two hand-written macro regularizers actually do to the policy.

Both terms are "prior knowledge" rather than measurements:

* `compute_campfire_gauge_loss` mean-centers the scores of all 6 campfire branches
  on a SYNTHETIC state (50% hp, 80 max hp, 100 gold, floor 25, keys ALL ZERO) and
  then enforces "at >=85% hp Smith >= Rest", "at <=30% hp Rest >= Smith" with
  squared-hinge margins. The mean-centering part is the problem: it drives every
  campfire branch toward the mean, so any branch the DATA likes (Recall included)
  is actively pulled back down.
* `compute_card_draft_gauge_loss` hardcodes 9 defensive card names that must not
  score below SKIP on 3 synthetic states.

The project's red line forbids hand-written action preferences, so these need to
be measured, not assumed. This tool reports, on the loaded checkpoint:

  1. the value and gradient norm of each term vs the real policy-gradient term, on
     a REAL rollout (so "small" or "dominant" is a measured ratio, not an opinion);
  2. the direction of the fight: cosine similarity between the regularizer
     gradient and the actor gradient;
  3. the suppression test: K SGD steps on the campfire gauge term ALONE, and what
     that does to the campfire action profile (Rest / Smith / Recall margins).

Usage
-----
    python tools/measure_macro_regularizers.py --steps 200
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
    play_coevolve_game, game_loss, compute_gae, compute_campfire_gauge_loss,
    compute_card_draft_gauge_loss, check_campfire_all_options,
)


def _grad_vec(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)
                      for g, p in zip(grads, params)])


def main():
    ap = argparse.ArgumentParser(description="Measure macro regularizer value/grad vs the policy gradient")
    ap.add_argument("--macro", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--seed", type=int, default=20265004)
    ap.add_argument("--mcts-sims", type=int, default=25)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-2)
    args = ap.parse_args()

    ck_m = torch.load(args.macro, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=423, target_aux_dim=4)
    ck_b = torch.load(args.battle, map_location="cpu", weights_only=False)

    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4)
    macro_net.load_state_dict(ck_m["ema"] if "ema" in ck_m else ck_m["net"])
    macro_net.train(False)
    critic = MacroCritic(obs_dim=423, aux_dim=4)
    critic.load_state_dict(ck_m["critic"])
    battle_net = EntityTransformer(action_dim=76)
    battle_net.load_state_dict(ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"])
    battle_net.eval()

    print(f"[REG] macro={args.macro}")
    print(f"[REG] campfire profile at load: {check_campfire_all_options(macro_net)}")

    g = play_coevolve_game(
        seed=args.seed, macro_net=macro_net, battle_net=battle_net, macro_critic=critic,
        train=True, mcts_sims=args.mcts_sims, temp=1.05,
    )
    traj = g["macro_traj"]
    print(f"[REG] rollout seed {args.seed}: floor {g['floor']}, {len(traj)} macro decisions")
    if not traj:
        raise SystemExit("[REG] no macro decisions in this rollout; pick another seed")

    # A unit-ish advantage so the actor gradient has a well-defined scale.
    advs = [1.0 / len(traj)] * len(traj)
    rets = [0.0] * len(traj)
    actor, _ = game_loss(macro_net, critic, traj, advs, rets, entropy_coef=0.0)
    params = [p for p in macro_net.parameters() if p.requires_grad]

    camp = compute_campfire_gauge_loss(macro_net, weight=0.005)
    card = compute_card_draft_gauge_loss(macro_net, weight=0.005)

    ga = _grad_vec(actor, params)
    gc = _grad_vec(camp, params)
    gd = _grad_vec(card, params)
    cos = torch.nn.functional.cosine_similarity

    print("-" * 78)
    print(f"[REG] actor loss          {float(actor):+.6f} | grad norm {float(ga.norm()):.6e}")
    print(f"[REG] campfire gauge loss {float(camp):+.6f} | grad norm {float(gc.norm()):.6e} "
          f"| ratio {float(gc.norm() / ga.norm()):.3f}x actor | cos(actor, gauge) {float(cos(ga, gc, dim=0)):+.3f}")
    print(f"[REG] card gauge loss     {float(card):+.6f} | grad norm {float(gd.norm()):.6e} "
          f"| ratio {float(gd.norm() / ga.norm()):.3f}x actor | cos(actor, gauge) {float(cos(ga, gd, dim=0)):+.3f}")
    print("      (cos < 0 means the regularizer pushes the policy in the OPPOSITE direction "
          "to this rollout's advantage-weighted gradient; cos ~ 0 means it is orthogonal and "
          "only constrains the shared trunk.)")

    # Suppression test: optimise the campfire gauge term alone and watch the profile.
    opt = torch.optim.SGD(macro_net.parameters(), lr=args.lr)
    before = check_campfire_all_options(macro_net)
    for _ in range(args.steps):
        opt.zero_grad()
        loss = compute_campfire_gauge_loss(macro_net, weight=0.005)
        loss.backward()
        opt.step()
    after = check_campfire_all_options(macro_net)
    print("-" * 78)
    print(f"[REG] campfire gauge alone, {args.steps} SGD steps @ lr={args.lr}:")
    print(f"[REG]   before: {before}")
    print(f"[REG]   after : {after}")
    print("[REG] Reading: 'R:' 'S:' 'Rec:' are the argmax margins of Rest / Smith / Recall "
          "in the synthetic gauge state. A gauge term that flattens these toward the mean "
          "cannot be 'neutral': it is a hand-written prior on top of the data.")


if __name__ == "__main__":
    main()
