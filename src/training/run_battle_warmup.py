"""Battle warm-up for the full-run RunNet.

Trains ONLY the battle head + trunk on fixed single-monster fights so the
network learns basic card play / potion use / end-turn before the full-run
meta training starts. The checkpoint is then loaded by run_fullrun.py via
--pretrain.

Usage:
    python -m src.training.run_battle_warmup --iterations 100 --ckpt-dir checkpoints/battle_warmup
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--self-play", type=int, default=32, help="games per iter")
    parser.add_argument("--train-steps", type=int, default=64)
    parser.add_argument("--n-sims", type=int, default=20, help="MCTS sims per move")
    parser.add_argument("--monster", default="Cultist", help="monster id to fight")
    parser.add_argument("--deck", default="Strike_R:4,Defend_R:4,Bash:2")
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--ckpt-dir", default="checkpoints/battle_warmup")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() and args.device == "auto" else args.device
    os.makedirs(args.ckpt_dir, exist_ok=True)

    from training.fullrun_train import RunNet
    from sts_env.env import StsBattleEnv
    from training.mcts import MCTS, valid_flat, apply_flat_action, ACTION_SPACE

    net = RunNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=1e-3)
    replay = deque(maxlen=200000)

    deck = []
    for part in args.deck.split(","):
        name, _, cnt = part.partition(":")
        deck.extend([name] * (int(cnt) if cnt else 1))

    def battle_model():
        class Wrapper(nn.Module):
            def __init__(self, n):
                super().__init__()
                self.net = n
            def forward(self, obs, mask=None):
                bl, val = self.net(obs)
                return bl, val
        return Wrapper(net)

    bm = battle_model()
    bm.eval()

    stats = {"games": 0, "wins": 0, "losses": 0, "best_winrate": 0.0}

    # monster pool covering all acts (from the full-run env)
    from sts_env.full_run import FullRunEnv
    _ref = FullRunEnv(seed=0)
    _warmup_monsters = []
    for act in [1, 2, 3]:
        _warmup_monsters += list(_ref.monster_pool_weak[act])
        _warmup_monsters += list(_ref.elite_pool[act])
        _warmup_monsters += list(_ref.boss_pool[act])

    for it in range(1, args.iterations + 1):
        # self-play games vs random monsters from the pool
        net.eval()
        for _ in range(args.self_play):
            mid = random.choice(_warmup_monsters)
            env = StsBattleEnv(deck, [mid])
            env.reset()
            # give the player a couple potions to learn potion use
            from sts_env.potions import all_potion_ids
            pid = random.choice(all_potion_ids())
            env.game.player.potions[0] = pid
            game = env.game
            episode = []
            guard = 0
            while not game.is_terminal() and guard < 200:
                guard += 1
                if game.phase != "PLAYER":
                    game.run_monster_turn()
                    continue
                vf = valid_flat(game)
                if not vf:
                    game.end_player_turn()
                    continue
                mcts = MCTS(bm, game, n_sims=args.n_sims, device=device)
                visits = mcts.search(vf)
                dist = mcts.policy_distribution(visits)
                enc = env._encode_state()
                episode.append((enc.copy(), dist))
                best = mcts.best_action(visits)
                apply_flat_action(game, best)
                game.check_battle_over()
            outcome = 1.0 if game.victory else -1.0
            stats["games"] += 1
            stats["wins"] += 1 if outcome > 0 else 0
            stats["losses"] += 1 if outcome < 0 else 0
            for obs, d in episode:
                replay.append((obs, d, outcome))

        # train
        net.train()
        tot = 0.0
        for _ in range(args.train_steps):
            if len(replay) < 32:
                break
            batch = random.sample(list(replay), 32)
            obs = torch.as_tensor(np.stack([b[0] for b in batch]),
                                  dtype=torch.float32, device=device)
            target = torch.as_tensor(np.stack([b[1] for b in batch]),
                                     dtype=torch.float32, device=device)
            outc = torch.as_tensor([b[2] for b in batch], dtype=torch.float32, device=device)
            optimizer.zero_grad()
            bl, val = net(obs)
            log_b = torch.log_softmax(bl, dim=1)
            loss = -(target * log_b).sum(dim=1).mean()
            loss = loss + nn.functional.mse_loss(val.squeeze(-1), outc)
            loss.backward()
            optimizer.step()
            tot += float(loss.item())
        net.eval()
        avg_loss = tot / max(1, args.train_steps)

        if it % args.eval_every == 0:
            # evaluate greedy
            wins = 0
            for _ in range(10):
                env = StsBattleEnv(deck, [args.monster])
                env.reset()
                game = env.game
                guard = 0
                while not game.is_terminal() and guard < 200:
                    guard += 1
                    if game.phase != "PLAYER":
                        game.run_monster_turn()
                        continue
                    vf = valid_flat(game)
                    if not vf:
                        game.end_player_turn()
                        continue
                    obs = env._encode_state()
                    mask = torch.zeros(ACTION_SPACE, dtype=torch.float32, device=device)
                    for a in vf:
                        mask[a] = 1.0
                    with torch.no_grad():
                        bl, _ = net(torch.as_tensor(obs, dtype=torch.float32,
                                                    device=device).unsqueeze(0),
                                    torch.as_tensor(mask, dtype=torch.float32,
                                                    device=device).unsqueeze(0))
                        bl = bl + (mask.unsqueeze(0) - 1) * 1e9
                        a = int(torch.argmax(bl, dim=1).item())
                    apply_flat_action(game, a)
                    game.check_battle_over()
                wins += 1 if game.victory else 0
            wr = wins / 10.0
            stats["best_winrate"] = max(stats["best_winrate"], wr)
            print(f"[warmup iter {it}] games={stats['games']} win={stats['wins']} "
                  f"loss={stats['losses']} winrate={wr:.3f} best={stats['best_winrate']:.3f} "
                  f"loss={avg_loss:.4f} replay={len(replay)}", flush=True)
            if wr >= 0.9:
                path = os.path.join(args.ckpt_dir, "best.pt")
                torch.save({"net": net.state_dict(), "stats": stats}, path)
                print(f"[warmup] saved best at {path}", flush=True)
        if it % 20 == 0:
            torch.save({"net": net.state_dict(), "stats": stats},
                       os.path.join(args.ckpt_dir, f"iter_{it}.pt"))
    torch.save({"net": net.state_dict(), "stats": stats},
               os.path.join(args.ckpt_dir, "final.pt"))
    print("[warmup] done", flush=True)


if __name__ == "__main__":
    main()
