"""Verify: is deck-building the bottleneck for the Champ (act-2 boss) wall?

Uses the trainer's real play_run() (same driving logic as training) and
collects pre-battle deck features inside it, so the sampled runs match the
trained policy's distribution. Compares won vs lost battles' pre-battle deck.

Usage:
  python -m src.training.verify_deck_bottleneck --n-runs 40 --resume checkpoints/curriculum_v2/iter_80.pt
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-runs", type=int, default=40)
    parser.add_argument("--n-sims", type=int, default=30)
    parser.add_argument("--enemy-scale", type=float, default=0.3)
    parser.add_argument("--resume", default=None,
                        help="trained checkpoint (meta+battle weights)")
    args = parser.parse_args()

    np.random.seed(0); torch.manual_seed(0)

    from training.fullrun_train import FullRunTrainer

    trainer = FullRunTrainer(seed=0, battle_n_sims=args.n_sims, device="cpu",
                             ckpt_dir="checkpoints/_verify")
    if args.resume and os.path.exists(args.resume):
        trainer.load(args.resume)
        print(f"[verify] loaded trained weights from {args.resume}", flush=True)
    else:
        trainer.load_battle_pretrain("checkpoints/battle_warmup_v3/best.pt")
    trainer.env.enemy_scale = args.enemy_scale

    # instrument: monkeypatch _resolve_battle to snapshot deck before each fight
    gym_env = trainer.env
    orig_resolve = gym_env._resolve_battle
    snapshots = []

    def resolve_with_snapshot():
        fr = gym_env.env
        if fr.phase == fr.PHASE_BATTLE:
            d = fr.master_deck
            feats = (len(d),
                     sum(1 for c in d if c.upgraded),
                     len(fr.player.relics),
                     sum(1 for p in fr.player.potions if p is not None),
                     sum(1 for c in d if hasattr(c, "type") and c.type.value == 0),
                     sum(1 for c in d if hasattr(c, "type") and c.type.value == 1),
                     sum(1 for c in d if hasattr(c, "type") and c.type.value == 2))
            hp_ratio = fr.player.current_hp / max(1, fr.player.max_hp)
            kind = "boss" if fr._battle_kind.get("boss") else (
                "elite" if fr._battle_kind.get("elite") else "monster")
            mids = set(m.monster_id for m in fr.battle_env.game.monsters)
            orig_resolve()
            won = 1.0 if not fr.run_over else 0.0
            for mid in mids:
                snapshots.append((kind, mid, won, hp_ratio, *feats))
        else:
            orig_resolve()
    gym_env._resolve_battle = resolve_with_snapshot

    wins = 0; floors = []
    for _ in range(args.n_runs):
        run = trainer.play_run()
        wins += 1 if run["outcome"] > 0 else 0
        floors.append(run["env"].floor)

    print(f"runs={args.n_runs} wins={wins} "
          f"(enemy_scale={args.enemy_scale}) "
          f"avg_floor={sum(floors)/len(floors):.1f} max={max(floors)}", flush=True)
    print(f"total battles sampled: {len(snapshots)}", flush=True)

    from collections import defaultdict
    agg = defaultdict(lambda: {"n": 0, "won": 0, "ds_w": 0.0, "ds_l": 0.0,
                               "up_w": 0.0, "up_l": 0.0, "re_w": 0.0, "re_l": 0.0,
                               "po_w": 0.0, "po_l": 0.0, "at_w": 0.0, "at_l": 0.0,
                               "sk_w": 0.0, "sk_l": 0.0, "pw_w": 0.0, "pw_l": 0.0,
                               "hp_w": 0.0, "hp_l": 0.0})
    for kind, mid, won, hp, ds, up, re, po, at, sk, pw in snapshots:
        a = agg[(kind, mid)]
        a["n"] += 1; a["won"] += won
        tgt = a if won > 0 else a
        k = "_w" if won > 0 else "_l"
        a["ds" + k] += ds; a["up" + k] += up; a["re" + k] += re
        a["po" + k] += po; a["at" + k] += at; a["sk" + k] += sk
        a["pw" + k] += pw; a["hp" + k] += hp

    print(f"\n{'kind':7s}{'monster':20s}{'wr':>5s} {'deckW/L':>10s} {'upgW/L':>9s} "
          f"{'relicW/L':>9s} {'atkW/L':>8s} {'sklW/L':>8s} {'pwrW/L':>8s} {'hpW/L':>7s}", flush=True)
    for (kind, mid), a in sorted(agg.items(), key=lambda kv: kv[1]["won"] / max(1, kv[1]["n"])):
        n = a["n"]; w = a["won"]; l = n - w
        fmt = lambda vw, vl: (f"{vw/max(1,w):.1f}/-" if l == 0 else f"{vw/max(1,w):.1f}/{vl/max(1,l):.1f}")
        print(f"{kind:7s}{mid:20s}{w/n:5.2f} "
              f"{fmt(a['ds_w'], a['ds_l']):>10s} {fmt(a['up_w'], a['up_l']):>9s} "
              f"{fmt(a['re_w'], a['re_l']):>9s} {fmt(a['at_w'], a['at_l']):>8s} "
              f"{fmt(a['sk_w'], a['sk_l']):>8s} {fmt(a['pw_w'], a['pw_l']):>8s} "
              f"{fmt(a['hp_w'], a['hp_l']):>7s}", flush=True)


if __name__ == "__main__":
    main()
