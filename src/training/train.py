"""Self-play training loop for the Slay the Spire battle policy.

Approach (as designed): AlphaZero-style.
  - Play battles vs fixed monsters; at each player decision point run MCTS.
  - Training data: (state, MCTS visit distribution, game outcome).
  - Policy is trained to match MCTS distribution; value is trained to
    predict the outcome.
  - Evaluation vs a random baseline periodically; checkpoint when win rate
    improves.

For the first training batch we use a SMALL fixed deck (a few strikes/defends)
vs a single weak enemy so the network learns fast. Later batches scale up.
"""
from __future__ import annotations

import json
import os
import random
import time
from collections import deque
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sts_env.env import StsBattleEnv
from .mcts import MCTS, apply_flat_action, valid_flat, END_TURN_FLAT, ACTION_SPACE
from .model import StsNet, mask_from_valid

# constants
MAX_ENEMIES = 5
END_TURN_FLAT = 50


def to_flat(card_idx, target_idx):
    return card_idx * MAX_ENEMIES + target_idx


def valid_flat_from_env(env: StsBattleEnv) -> List[int]:
    """Map env.game.valid_actions() to flat indices (cards + potions + END_TURN)."""
    return valid_flat(env.game)


class Trainer:
    def __init__(self, deck: List[str], monster_ids: List[str],
                 ascension: int = 0, obs_dim: int = 512,
                 n_actions: int = ACTION_SPACE, hidden: int = 256,
                 n_sims: int = 50, device: str = "auto",
                 lr: float = 1e-3, ckpt_dir: str = "checkpoints"):
        self.device = self._pick_device(device)
        self.deck = deck
        self.monster_ids = monster_ids
        self.ascension = ascension
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.model = StsNet(obs_dim, n_actions, hidden).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.mcts = None  # created per game (needs game handle)
        self.n_sims = n_sims
        self.ckpt_dir = ckpt_dir
        os.makedirs(ckpt_dir, exist_ok=True)
        self.replay = deque(maxlen=200000)
        self.stats = {
            "games": 0, "wins": 0, "losses": 0, "avg_turns": 0.0,
            "loss_hist": [], "winrate_history": [], "best_winrate": 0.0,
        }

    def _pick_device(self, device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    # ---- data collection ----
    def play_episode(self, temperature: float = 1.0) -> Tuple[float, List]:
        """Play one battle, collecting training data.

        Returns (outcome, data) where outcome = +1 win / -1 loss and
        data is a list of (obs, policy_distribution, outcome) tuples.
        """
        env = StsBattleEnv(self.deck, self.monster_ids, self.ascension)
        obs = env.reset()[0]
        game = env.game
        mcts = MCTS(self.model, game, n_sims=self.n_sims, device=self.device)

        episode = []
        done = False
        while not done:
            valid = valid_flat_from_env(env)
            if not valid:
                break
            visits = mcts.search(valid)
            dist = mcts.policy_distribution(visits)
            # sample from visit distribution (temperature for exploration)
            probs = np.array([dist[a] for a in valid], dtype=np.float64)
            # guard against all-zero (no visits recorded)
            s = probs.sum()
            if s <= 0:
                probs = np.full(len(valid), 1.0 / len(valid))
            else:
                probs = probs / s
            probs = np.power(probs, 1.0 / max(temperature, 1e-9))
            probs = probs / probs.sum()
            a = int(np.random.choice(valid, p=probs))
            episode.append((obs.copy(), dist, 0.0))  # outcome filled later
            # step (handles cards, potions, END_TURN via mcts apply_flat_action)
            apply_flat_action(env.game, a)
            env.game.check_battle_over()
            done = env.game.is_terminal()
            obs = env._encode_state()
            if len(episode) > 200:
                break

        outcome = 1.0 if env.game.victory else -1.0
        # label every state with the outcome
        episode = [(o, d, outcome) for (o, d, _) in episode]
        return outcome, episode

    def self_play(self, num_games: int) -> None:
        """Collect self-play games into replay buffer."""
        for _ in range(num_games):
            outcome, episode = self.play_episode()
            self.replay.extend(episode)
            self.stats["games"] += 1
            if outcome > 0:
                self.stats["wins"] += 1
            else:
                self.stats["losses"] += 1

    # ---- training step ----
    def train_step(self, batch_size: int = 256) -> float:
        if len(self.replay) < batch_size:
            return 0.0
        batch = random.sample(self.replay, batch_size)
        obs = torch.as_tensor(np.stack([b[0] for b in batch]),
                              dtype=torch.float32, device=self.device)
        policies = torch.as_tensor(np.stack([b[1] for b in batch]),
                                   dtype=torch.float32, device=self.device)
        outcomes = torch.as_tensor([b[2] for b in batch],
                                   dtype=torch.float32, device=self.device)

        self.model.train()
        self.optimizer.zero_grad()
        logits, values = self.model(obs, None)
        # policy loss: cross-entropy between MCTS distribution and network
        log_probs = torch.log_softmax(logits, dim=1)
        policy_loss = -(policies * log_probs).sum(dim=1).mean()
        # value loss: MSE to outcome
        value_loss = nn.functional.mse_loss(values.squeeze(-1), outcomes)
        loss = policy_loss + value_loss
        loss.backward()
        self.optimizer.step()
        self.model.eval()
        return float(loss.item())

    # ---- evaluation ----
    def evaluate(self, num_games: int = 50) -> float:
        """Win rate vs a random baseline (no MCTS, greedy network policy)."""
        wins = 0
        for _ in range(num_games):
            env = StsBattleEnv(self.deck, self.monster_ids, self.ascension)
            obs = env.reset()[0]
            done = False
            while not done:
                valid = valid_flat_from_env(env)
                if not valid:
                    break
                # greedy argmax of network policy
                mask = torch.zeros(self.n_actions, dtype=torch.float32, device=self.device)
                for a in valid:
                    mask[a] = 1.0
                with torch.no_grad():
                    logits, _ = self.model(
                        torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0),
                        mask.unsqueeze(0))
                    logits = logits + (mask - 1) * 1e9
                    a = int(torch.argmax(logits, dim=1).item())
                apply_flat_action(env.game, a)
                env.game.check_battle_over()
                done = env.game.is_terminal()
                obs = env._encode_state()
            if env.game.victory:
                wins += 1
        return wins / num_games

    # ---- checkpointing ----
    def save_checkpoint(self, path: str = None) -> str:
        path = path or os.path.join(self.ckpt_dir, "model.pt")
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "stats": self.stats,
            "deck": self.deck,
            "monster_ids": self.monster_ids,
        }, path)
        return path

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.stats = ckpt["stats"]

    # ---- main loop ----
    def run(self, total_iterations: int, self_play_games: int = 32,
            train_steps: int = 64, eval_games: int = 30,
            eval_every: int = 50, save_every: int = 100,
            log_fn=None) -> None:
        """Main training loop.

        Iterations: self-play -> train -> (periodically) evaluate + checkpoint.
        """
        def log(msg):
            print(msg, flush=True)
            if log_fn:
                log_fn(msg)

        log(f"[trainer] device={self.device} deck={self.deck}")
        for it in range(1, total_iterations + 1):
            self.self_play(self_play_games)
            total_loss = 0.0
            for _ in range(train_steps):
                total_loss += self.train_step()
            avg_loss = total_loss / max(train_steps, 1)
            self.stats["loss_hist"].append(avg_loss)

            if it % eval_every == 0:
                wr = self.evaluate(eval_games)
                self.stats["winrate_history"].append(wr)
                if wr > self.stats["best_winrate"]:
                    self.stats["best_winrate"] = wr
                    self.save_checkpoint(os.path.join(self.ckpt_dir, "best.pt"))
                self.stats["avg_turns"] = self.stats["avg_turns"] or 0
                log(f"[iter {it}] games={self.stats['games']} "
                    f"win={self.stats['wins']} loss={self.stats['losses']} "
                    f"winrate={wr:.3f} best={self.stats['best_winrate']:.3f} "
                    f"loss={avg_loss:.4f}")

            if it % save_every == 0:
                self.save_checkpoint(os.path.join(self.ckpt_dir, f"iter_{it}.pt"))
                log(f"[iter {it}] checkpoint saved")

            if it % 10 == 0:
                wr_greedy = self.stats["winrate_history"][-1] if self.stats["winrate_history"] else 0
                # light progress line
                log(f"[iter {it}] running... replay={len(self.replay)} "
                    f"games={self.stats['games']}")

        self.save_checkpoint(os.path.join(self.ckpt_dir, "final.pt"))
        log("[trainer] training complete")
