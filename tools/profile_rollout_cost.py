"""Where does a training rollout actually spend its wall time?

The 2026-10-18 optimisation pass measured 0.042 s per floor in BOTH pure and
search eval mode, which suggests the per-floor engine + Python loop -- not the
MCTS -- dominates at the production sim budget. That was an inference from two
wall-clock totals. This tool makes the split direct with cProfile (which does
time the Rust builtins, so `get_battle_mcts` is visible), and it separates:

  * the Rust search builtins (`get_battle_mcts` / leaves / value),
  * the Rust env accessors the Python loop calls per action,
  * torch forward passes,
  * the rest of the Python loop.

Usage
-----
    python tools/profile_rollout_cost.py --games 3 --mcts-sims 25
"""
from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
import sys
import time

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
from slay_next.training.train_coevolution import play_coevolve_game

SEARCH_NAMES = ("get_battle_mcts", "get_battle_leaves", "get_battle_value")


def main():
    ap = argparse.ArgumentParser(description="Per-component wall-time split of a training rollout")
    ap.add_argument("--games", type=int, default=3)
    ap.add_argument("--mcts-sims", type=int, default=25)
    ap.add_argument("--seed-base", type=int, default=20265001)
    ap.add_argument("--top", type=int, default=22)
    ap.add_argument("--macro", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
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

    floors = []

    def run():
        for i in range(args.games):
            g = play_coevolve_game(
                seed=args.seed_base + i, macro_net=macro_net, battle_net=battle_net,
                macro_critic=critic, train=True, mcts_sims=args.mcts_sims, temp=1.05,
            )
            floors.append(g["floor"])

    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    run()
    pr.disable()
    total = time.perf_counter() - t0

    st = pstats.Stats(pr)
    # Aggregate by function name so the Rust builtins (which appear once per call site)
    # and the torch copies collapse into comparable buckets.
    agg: dict[str, tuple[float, int]] = {}
    for (fname, lineno, func), (_cc, nc, tt, ct, _callers) in st.stats.items():
        key = f"{os.path.basename(fname)}:{func}"
        t, c = agg.get(key, (0.0, 0))
        agg[key] = (t + tt, c + nc)

    print(f"[PROFILE] {args.games} training games, mcts_sims={args.mcts_sims}, floors={floors}")
    print(f"[PROFILE] total wall {total:.2f}s -> {total / args.games:.2f}s/game "
          f"({args.games / (total / 3600.0):.0f} games/hour, single process)")

    search_t = sum(t for k, (t, _) in agg.items() if any(s in k for s in SEARCH_NAMES))
    torch_t = sum(t for k, (t, _) in agg.items() if "/torch/" in k or k.startswith("torch"))
    print(f"[PROFILE] search builtins: {search_t:.3f}s = {100.0 * search_t / total:.1f}% of wall")
    print(f"[PROFILE] torch (any):     {torch_t:.3f}s = {100.0 * torch_t / total:.1f}% of wall")
    print("-" * 88)
    print(f"{'function':44s} {'calls':>9s} {'self s':>9s} {'share':>7s} {'us/call':>9s}")
    for key, (t, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:args.top]:
        if t <= 0:
            continue
        print(f"{key[:44]:44s} {c:9d} {t:9.3f} {100.0 * t / total:6.1f}% {1e6 * t / max(1, c):9.1f}")
    print("-" * 88)
    print("Reading: if the search builtins are a small share, rewriting them (batched MCTS)")
    print("cannot be the big win; the per-action Python loop and env accessors are.")


if __name__ == "__main__":
    main()
