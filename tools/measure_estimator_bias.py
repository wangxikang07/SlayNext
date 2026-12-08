"""Measure how far the macro policy-gradient estimate is from the policy it claims to optimise.

The macro rollout samples actions from

    mu(a|s) = (1 - eps) * softmax(score(s)/T) + eps / |A|        (eps = 0.30/0.15 when
                                                                 Recall is available at a
                                                                 campfire, 0.40-0.60 at
                                                                 treasure, 0.06 otherwise)

but the actor loss is the plain `-sum(log pi(a) * A)`. That is a policy-gradient
estimator for the BEHAVIOUR distribution mu, not for pi, and the two differ by
exactly the exploration mixture. `game_loss(use_is_ratio=True)` replaces it with
the clipped importance-ratio surrogate `-min(r*A, clip(r,1-c,1+c)*A)` with
`r = pi/mu`, using the behaviour log-prob the rollout now records.

This tool quantifies the mismatch on a real rollout from the loaded checkpoint:
per-decision `log pi(a) - log mu(a)`, and the angle between the plain-form and
IS-form gradients.

Usage
-----
    python tools/measure_estimator_bias.py --seed 20265004 --mcts-sims 25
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
from slay_next.training.train_coevolution import play_coevolve_game, game_loss


def _grad(actor_loss, params):
    grads = torch.autograd.grad(actor_loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)
                      for g, p in zip(grads, params)])


def main():
    ap = argparse.ArgumentParser(description="Quantify the macro estimator's off-policy bias")
    ap.add_argument("--macro", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--seed", type=int, default=20265004)
    ap.add_argument("--mcts-sims", type=int, default=25)
    args = ap.parse_args()

    ck_m = torch.load(args.macro, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=423, target_aux_dim=4)
    ck_b = torch.load(args.battle, map_location="cpu", weights_only=False)

    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4)
    macro_net.load_state_dict(ck_m["ema"] if "ema" in ck_m else ck_m["net"])
    macro_net.eval()
    critic = MacroCritic(obs_dim=423, aux_dim=4)
    critic.load_state_dict(ck_m["critic"])
    battle_net = EntityTransformer(action_dim=76)
    battle_net.load_state_dict(ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"])
    battle_net.eval()

    g = play_coevolve_game(
        seed=args.seed, macro_net=macro_net, battle_net=battle_net, macro_critic=critic,
        train=True, mcts_sims=args.mcts_sims, temp=1.05,
    )
    traj = g["macro_traj"]
    if not traj:
        raise SystemExit("[BIAS] rollout produced no macro decisions")
    n_with = sum(1 for it in traj if len(it) > 8 and it[8] is not None)
    print(f"[BIAS] seed {args.seed}: floor {g['floor']}, {len(traj)} macro decisions, "
          f"{n_with} with a recorded behaviour log-prob")

    gaps = []
    for it in traj:
        if len(it) <= 8 or it[8] is None:
            continue
        with torch.no_grad():
            lp_pi = float(torch.log_softmax(macro_net.score(torch.tensor(it[0]), it[1]), dim=0)[it[2]])
        gaps.append(lp_pi - float(it[8]))  # log(pi/mu) = log ratio
    if not gaps:
        print("[BIAS] no behaviour log-probs recorded -> estimator is plain-form only")
        return
    import math
    ratios = [math.exp(x) for x in gaps]
    print(f"[BIAS] log(pi/mu): mean {sum(gaps) / len(gaps):+.4f}, "
          f"min {min(gaps):+.4f}, max {max(gaps):+.4f}")
    print(f"[BIAS] importance ratio pi/mu: mean {sum(ratios) / len(ratios):.4f}, "
          f"min {min(ratios):.4f}, max {max(ratios):.4f}  "
          f"(a ratio of 1.0 everywhere would mean mu == pi and the plain form is exact)")

    advs = [1.0 / len(traj)] * len(traj)
    rets = [0.0] * len(traj)
    params = [p for p in macro_net.parameters() if p.requires_grad]

    macro_net.zero_grad()
    plain, _ = game_loss(macro_net, critic, traj, advs, rets, entropy_coef=0.0)
    gp = _grad(plain, params)
    diag: dict = {}
    macro_net.zero_grad()
    is_loss, _ = game_loss(macro_net, critic, traj, advs, rets, entropy_coef=0.0,
                           use_is_ratio=True, diag=diag)
    gi = _grad(is_loss, params)

    cos = float(torch.nn.functional.cosine_similarity(gp, gi, dim=0))
    print(f"[BIAS] gradient of plain form  norm {float(gp.norm()):.6e}")
    print(f"[BIAS] gradient of IS form     norm {float(gi.norm()):.6e} "
          f"(= {float(gi.norm() / gp.norm()):.3f}x)")
    print(f"[BIAS] cos(plain, IS) = {cos:+.4f}  -> the plain form points "
          f"{'very nearly' if cos > 0.99 else 'measurably differently'} the same way")
    print(f"[BIAS] clip fraction under --macro-clip-ratio 0.2: {100.0 * diag.get('clip_frac', 0.0):.1f}%")
    print("[BIAS] Reading: with eps-mixed exploration the plain form is a gradient estimator for "
          "mu, so cos < 1 is the size of the bias that --macro-is-ratio removes.")


if __name__ == "__main__":
    main()
