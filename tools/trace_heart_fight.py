#!/usr/bin/env python3
"""Trace one Corrupt Heart fight decision by decision.

The heart fight is the only Act-4 bottleneck (Shield & Spear is cleared 99%),
and the pilot loses it at ~4% even with strong decks. To fix behaviour we first
have to see it: this tool plays one Act-4 game with the native MCTS teacher as
the decision maker (teacher_prob=1.0, i.e. the strongest pilot available without
changing the policy) and prints, for the heart room, every decision:

    obs[0]   = player HP / max HP                 (game.rs:3243)
    obs[298] = monster0 HP / max HP               (monster_offset 256 + 42)
    obs[3]   = player strength / 20               (game.rs:3246)
    obs[9]   = demon form stacks / 5              (game.rs:3252)
    obs[2]   = player block / 100                 (game.rs:3245)

Usage
  .venv\\Scripts\\python.exe tools\\trace_heart_fight.py --loadout-pool scratch/heart_god_decks.pt \\
      --idx 0 --sims 50 --teacher-prob 1.0
  .venv\\Scripts\\python.exe tools\\trace_heart_fight.py --loadout-pool data/act3_loadouts_v2_eval.pt \\
      --idx 3 --seed 20263007
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch

from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import play_coevolve_game

CARD_NAMES = {75: "END_TURN"}


def _rust_card_names() -> dict[int, str]:
    """CardId index -> name, parsed from the Rust enum declaration order.

    The battle observation stores a hand card as ``c.id as u16 / 367`` in
    obs[96 + 8*i] (game.rs hand-token block), so the enum order is the id map.
    """
    import re
    src = open(os.path.join(ROOT, "slay_next/rust_engine/src/card.rs"), encoding="utf-8").read()
    m = re.search(r"pub enum CardId \{(.*?)\n\}", src, re.S)
    out = {}
    if not m:
        return out
    idx = 0
    for line in m.group(1).splitlines():
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("#"):
            continue
        s = s.split(",")[0].strip()
        if not s:
            continue
        out[idx] = s
        idx += 1
    return out


def _decode_action(action: int, hand_ids: list[int], names: dict[int, str]) -> str:
    if action == 75:
        return "END TURN"
    if 50 <= action < 75:
        return f"POTION slot {(action - 50) // 5}"
    if action >= 40:
        hi = action - 40
        cid = hand_ids[hi] if hi < len(hand_ids) else -1
        return f"hand[{hi}] {names.get(cid, cid)}"
    hi, tgt = action // 4, action % 4
    cid = hand_ids[hi] if hi < len(hand_ids) else -1
    return f"hand[{hi}] {names.get(cid, cid)} -> tgt{tgt}"



def main() -> None:
    ap = argparse.ArgumentParser(description="Decision-level trace of the Corrupt Heart fight")
    ap.add_argument("--loadout-pool", default=os.path.join(ROOT, "scratch/heart_god_decks.pt"))
    ap.add_argument("--idx", type=int, default=0, help="loadout index inside the pool")
    ap.add_argument("--seed", type=int, default=20263001)
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--teacher-prob", type=float, default=1.0)
    ap.add_argument("--macro-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"))
    ap.add_argument("--battle-path", default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"))
    ap.add_argument("--full-heal", action="store_true", default=True)
    args = ap.parse_args()

    ck_m = torch.load(args.macro_path, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=423, target_aux_dim=4)
    macro_net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4)
    macro_net.load_state_dict(ck_m["ema"] if "ema" in ck_m else ck_m["net"])
    macro_net.eval()
    critic = None
    if ck_m.get("critic"):
        critic = MacroCritic(obs_dim=423, aux_dim=4)
        critic.load_state_dict(ck_m["critic"])
        critic.eval()
    ck_b = torch.load(args.battle_path, map_location="cpu", weights_only=False)
    battle_net = EntityTransformer(action_dim=76)
    battle_net.load_state_dict(ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"])
    battle_net.eval()

    raw = torch.load(args.loadout_pool, map_location="cpu", weights_only=False)
    pool = list(raw.get("loadouts", raw)) if isinstance(raw, dict) else list(raw)
    lo = dict(pool[args.idx % len(pool)])
    if args.full_heal:
        lo["hp"] = int(lo.get("max_hp") or lo.get("hp") or 80)
    name = lo.get("name", f"idx{args.idx}")
    print(f"[TRACE] loadout={name} deck={len(lo['deck'])} relics={len(lo.get('relics') or [])} "
          f"hp={lo.get('hp')}/{lo.get('max_hp')} seed={args.seed} sims={args.sims} "
          f"teacher_prob={args.teacher_prob}")

    g = play_coevolve_game(
        seed=args.seed, macro_net=macro_net, battle_net=battle_net, macro_critic=critic,
        train=True, mcts_sims=args.sims, eval_mode="search", jump_act4=True, loadout=lo,
        teacher_prob=args.teacher_prob, teacher_prob_act3=args.teacher_prob,
    )
    traj = [s for s in (g.get("battle_traj") or []) if int(s.get("floor", 0)) >= 55]
    print(f"[TRACE] result: floor={g['floor']} win={g['win']} hp_end={g['hp']} "
          f"heart_room_decisions={len(traj)}")
    if not traj:
        print("[TRACE] no heart-room decisions recorded")
        return

    max_hp = max(1, int(lo.get("max_hp") or 80))
    names = _rust_card_names()
    print("  step  action              playerHP  block  str  demonform  heartHP%")
    for i, s in enumerate(traj):
        o = s["obs"]
        php = o[0] * max_hp
        block = o[2] * 100.0
        strength = o[3] * 20.0
        demon = o[9] * 5.0
        heart = o[298] * 100.0
        hand_ids = [int(round(o[96 + 8 * j] * 367.0)) for j in range(10)]
        what = _decode_action(int(s["action"]), hand_ids, names)
        print(f"  {i:4d}  {what:22s} {php:8.1f}  {block:5.1f}  {strength:3.0f}  "
              f"{demon:9.1f}  {heart:7.1f}")


if __name__ == "__main__":
    main()
