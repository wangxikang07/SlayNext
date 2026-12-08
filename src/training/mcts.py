"""Monte Carlo Tree Search over the battle game tree.

Each MCTS node corresponds to a battle state at a PLAYER decision point.
Every simulation works on its own deep copy of the game state, so search
never corrupts the live environment.

Algorithm per simulation:
  1. Copy the game state (GameContext).
  2. Descend the tree using PUCT while the node is expanded.
  3. At a leaf: if untried actions remain, expand the best-prior one.
  4. Rollout the rest of the game from the leaf's copied state with a
     fast random policy to a terminal; outcome is the value.
  5. Back up the value along the visited path.

After N simulations, the policy at the root is visit counts per action.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from sts_env.game_context import GameContext


@dataclass
class Node:
    parent: Optional["Node"] = None
    action: Optional[int] = None   # flat action leading INTO this node
    prior: float = 0.0
    n: int = 0
    w: float = 0.0
    children: Dict[int, "Node"] = field(default_factory=dict)
    untried: List[int] = field(default_factory=list)
    terminal: bool = False
    value: float = 0.0  # cached neural value at expansion
    action_at_root: Optional[int] = None
    prior_map: Dict[int, float] = field(default_factory=dict)  # action -> prior

    def q(self) -> float:
        return self.w / self.n if self.n > 0 else 0.0

    def is_expanded(self) -> bool:
        return bool(self.children) or self.terminal


MAX_ENEMIES = 5
END_TURN_FLAT = 50          # max_hand * max_enemies = 10*5
POTION_BASE = 51            # potion actions: 51 + slot*5 + target
N_POTION_SLOTS = 3
POTION_ACTION_END = POTION_BASE + N_POTION_SLOTS * MAX_ENEMIES  # 66
ACTION_SPACE = POTION_ACTION_END  # 66 total actions


def valid_flat(g: GameContext) -> List[int]:
    """Return valid flat action indices for a game state.

    Encoding: card_idx * MAX_ENEMIES + target_idx for cards,
    END_TURN_FLAT for end turn, and POTION_BASE + slot*MAX_ENEMIES + target
    for potion use. Non-targeted cards use target slot 0.
    """
    valid = []
    for action in g.valid_actions():
        if action[0] == "END_TURN":
            valid.append(END_TURN_FLAT)
        elif action[0] == "POTION":
            # ("POTION", slot, monster_target) -> 51 + slot*5 + target
            slot = action[1]
            target = action[2]
            valid.append(POTION_BASE + slot * MAX_ENEMIES + max(target, 0))
        else:
            card_idx, target_idx = action
            valid.append(card_idx * MAX_ENEMIES + max(target_idx, 0))
    return valid


def apply_flat_action(g: GameContext, a: int) -> None:
    if a == END_TURN_FLAT:
        g.end_player_turn()
        return
    if a >= POTION_BASE:
        # potion action: 51 + slot*5 + target
        rel = a - POTION_BASE
        slot = rel // MAX_ENEMIES
        raw_target = rel % MAX_ENEMIES
        g.apply_action(("POTION", slot, raw_target if raw_target < len(g.alive_monsters()) else -1))
        g.check_battle_over()
        return
    card_idx = a // MAX_ENEMIES
    raw_target = a % MAX_ENEMIES
    if card_idx >= len(g.player.hand):
        # stale action (card gone from hand) -> end turn instead
        g.end_player_turn()
        return
    card = g.player.hand[card_idx]
    from sts_env.card import CardTarget
    if card.target in (CardTarget.ENEMY, CardTarget.SELF_AND_ENEMY):
        alive = g.alive_monsters()
        if not alive:
            g.end_player_turn()
            return
        # clamp target to alive-monster index space
        t = min(raw_target, len(alive) - 1)
        g.apply_action((card_idx, t))
    else:
        g.apply_action((card_idx, -1))
    g.check_battle_over()


class MCTS:
    END_TURN_FLAT = END_TURN_FLAT

    def __init__(self, model, game: GameContext, n_sims: int = 50,
                 c_puct: float = 1.4, device: str = "cpu",
                 rollout_steps: int = 80, value_fn=None,
                 use_neural_leaf: bool = True, use_fast_clone: bool = True):
        self.model = model
        self.game = game            # live game, never mutated by search
        self.n_sims = n_sims
        self.c_puct = c_puct
        self.device = device
        self.rollout_steps = rollout_steps
        self.use_neural_leaf = use_neural_leaf
        self.use_fast_clone = use_fast_clone
        self.model.eval()
        # optional custom terminal-value function (e.g. HP-loss battle value).
        # default: win=+1 / loss=-1 / draw=0 (the classic self-play signal).
        self.value_fn = value_fn or (lambda g: 1.0 if g.victory else (-1.0 if g.is_terminal() else 0.0))

    def _terminal_value(self, g: GameContext) -> float:
        return float(self.value_fn(g))

    def search(self, valid_flat: List[int], n_sims: Optional[int] = None) -> Dict[int, int]:
        """Run MCTS from the live game's current position. Returns visit counts."""
        ns = n_sims or self.n_sims
        root = Node()
        root.untried = list(valid_flat)
        probs, root_val = self._policy_and_value(self.game, valid_flat)
        root.value = root_val
        root.prior_map = dict(probs)

        visits: Dict[int, int] = {a: 0 for a in valid_flat}

        for _ in range(ns):
            # 1. fast clone the current position (or deepcopy fallback)
            if self.use_fast_clone and hasattr(self.game, "fast_clone"):
                g = self.game.fast_clone()
            else:
                g = copy.deepcopy(self.game)
            # 2. descend + simulate on the copy
            node, value = self._simulate(root, g)
            # 3. back up
            self._backup(node, value)
            if node.action_at_root is not None:
                visits[node.action_at_root] = visits.get(node.action_at_root, 0) + 1

        return visits

    def _simulate(self, root: Node, g: GameContext) -> Tuple[Node, float]:
        """One simulation starting from a copy g. Returns (leaf_node, value)."""
        node = root
        # track the root-level action (the first child chosen)
        root_action = None

        # tree descent
        depth = 0
        while node.is_expanded() and depth < 50:
            if node.terminal:
                # reached a known terminal through the tree
                return node, self._terminal_value(g)
            # pick best child by PUCT
            best_a = None
            best_val = -1e18
            for a, child in node.children.items():
                u = self.c_puct * child.prior * math.sqrt(node.n + 1) / (1 + child.n)
                val = child.q() + u
                if val > best_val:
                    best_val = val
                    best_a = a
            if best_a is None:
                break
            if root_action is None:
                root_action = best_a
            self._apply_flat_action(g, best_a)
            node = node.children[best_a]
            depth += 1

        # expansion: pick the best-prior untried action
        if node.untried:
            # pick untried action with highest prior (using single forward pass)
            probs, val = self._policy_and_value(g, node.untried)
            a = max(node.untried, key=lambda x: probs[x])
            node.untried.remove(a)
            child = Node(parent=node, action=a, prior=probs[a], value=val)
            node.children[a] = child
            if root_action is None:
                root_action = a
            self._apply_flat_action(g, a)
            node = child
            node.untried = self._valid_flat(g)

        # node is now a leaf (possibly newly expanded); check terminal
        if g.is_terminal():
            node.terminal = True
            node.value = self._terminal_value(g)
            return node, node.value

        # Leaf evaluation: AlphaZero Neural Value Head (or traditional random rollout)
        if self.use_neural_leaf:
            _, val = self._policy_and_value(g, self._valid_flat(g))
            value = val
        else:
            value = self._rollout(g)

        node.value = value
        # store root action for visit counting
        node.action_at_root = root_action
        return node, value

    def _rollout(self, g: GameContext) -> float:
        """Fast random rollout to a terminal. Returns win=+1 / loss=-1 / draw=0."""
        steps = 0
        while not g.is_terminal() and steps < self.rollout_steps:
            valid = self._valid_flat(g)
            if not valid:
                break
            a = np.random.choice(valid)
            self._apply_flat_action(g, a)
            g.check_battle_over()
            steps += 1
        if g.is_terminal():
            return self._terminal_value(g)
        return 0.0

    def _backup(self, node: Node, value: float) -> None:
        n = node
        while n is not None:
            n.n += 1
            n.w += value
            n = n.parent

    # ---- action mapping ----
    def _valid_flat(self, g: GameContext) -> List[int]:
        return valid_flat(g)

    def _apply_flat_action(self, g: GameContext, a: int) -> None:
        apply_flat_action(g, a)

    # ---- neural helpers ----
    def _encode_state(self, g: GameContext) -> np.ndarray:
        """Encode a game state the same way the env does."""
        from sts_env.env import StsBattleEnv
        env = StsBattleEnv([], [], obs_dim=512)
        env.game = g
        return env._encode_state()

    def _policy_and_value(self, g: GameContext, valid: List[int]) -> Tuple[Dict[int, float], float]:
        """Combined single forward pass for policy logits and value estimation."""
        obs = self._encode_state(g)
        mask = np.zeros(ACTION_SPACE, dtype=np.float32)
        for a in valid:
            mask[a] = 1.0
        with torch.inference_mode():
            t_obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            t_mask = torch.as_tensor(mask, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits, value = self.model(t_obs, t_mask)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            val = float(value.squeeze().item())
        out = {}
        s = 0.0
        for a in valid:
            s += probs[a]
        s = s or 1e-9
        for a in valid:
            out[a] = probs[a] / s
        return out, val

    def _policy_probs(self, g: GameContext, valid: List[int]) -> Dict[int, float]:
        probs, _ = self._policy_and_value(g, valid)
        return probs

    def _eval_node(self, g: GameContext) -> Tuple[float, float]:
        valid = self._valid_flat(g)
        _, val = self._policy_and_value(g, valid)
        return val, 0.0

    def best_action(self, visits: Dict[int, int]) -> int:
        return max(visits, key=visits.get)

    def policy_distribution(self, visits: Dict[int, int]) -> np.ndarray:
        """Visit counts normalized to a probability vector (training target)."""
        dist = np.zeros(ACTION_SPACE, dtype=np.float32)
        total = sum(visits.values()) or 1
        for a, c in visits.items():
            dist[a] = c / total
        return dist
