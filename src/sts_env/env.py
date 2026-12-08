"""Gymnasium wrapper around GameContext — the RL training environment.

Observation: encoded battle state (fixed-size float vector).
Action space: Discrete over flattened (card_index * n_targets + target_index)
plus END_TURN as the last action.

For the first training batch we use a small fixed deck against a single
enemy so the policy learns fast; later batches expand to full decks.
"""
from __future__ import annotations

from typing import List, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .game_context import GameContext


class StsBattleEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, deck: List[str], monster_ids: List[str],
                 ascension: int = 0, player_max_hp: int = 80,
                 max_steps: int = 200, obs_dim: int = 512):
        super().__init__()
        self.deck = deck
        self.monster_ids = monster_ids
        self.ascension = ascension
        self.player_max_hp = player_max_hp
        self.max_steps = max_steps
        self.obs_dim = obs_dim

        # max actions: hand (10) * enemies (5) + END_TURN + potions (3*5)
        self.max_hand = 10
        self.max_enemies = 5
        self.action_space = spaces.Discrete(self.max_hand * self.max_enemies + 1 + 3 * self.max_enemies)
        self.observation_space = spaces.Box(low=-1000, high=1000, shape=(obs_dim,), dtype=np.float32)

        self.game = None
        self.steps = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game = GameContext(self.deck, self.monster_ids, self.ascension, self.player_max_hp)
        self.steps = 0
        return self._encode_state(), {}

    def step(self, action: int):
        """Map flat action to (card_idx, target_idx), potion use, or END_TURN."""
        assert not self.game.is_terminal(), "step after terminal"
        self.steps += 1

        end_turn = self.max_hand * self.max_enemies
        potion_base = end_turn + 1
        if action == end_turn:
            self.game.end_player_turn()
        elif action >= potion_base:
            # potion action: potion_base + slot*5 + target
            from training.mcts import apply_flat_action
            apply_flat_action(self.game, action)
        else:
            card_idx = action // self.max_enemies
            target_idx = action % self.max_enemies
            valid = self.game.valid_actions()
            # ensure it's actually valid; if not, fall back to END_TURN
            if (card_idx, target_idx) not in valid:
                self.game.end_player_turn()
            else:
                self.game.apply_action((card_idx, target_idx))

        self.game.check_battle_over()

        terminated = self.game.is_terminal()
        truncated = self.steps >= self.max_steps
        if truncated and not terminated:
            self.game.battle_over = True
            self.game.victory = False
            terminated = True

        reward = 0.0
        if terminated:
            reward = self.game.reward()
        obs = self._encode_state()
        return obs, reward, terminated, truncated, {}

    def _encode_state(self) -> np.ndarray:
        """Fixed-size encoding of battle state for the neural network."""
        g = self.game
        p = g.player
        vec = np.zeros(self.obs_dim, dtype=np.float32)
        idx = 0

        def put(v):
            nonlocal idx
            vec[idx] = v
            idx += 1

        # player stats
        put(p.current_hp / 100.0)
        put(p.max_hp / 100.0)
        put(p.current_block / 100.0)
        put(p.energy / 10.0)
        put(p.turn / 50.0)
        # player powers (index by known power slots)
        power_slots = ["Strength", "Dexterity", "Vulnerable", "Weakened",
                       "Poison", "Metallicize", "Demon Form", "Plated Armor",
                       "Thorns", "Regeneration", "Ritual", "Intangible"]
        for pid in power_slots:
            pow_ = p.get_power(pid)
            put((pow_.amount if pow_ else 0) / 30.0)
        # hand card features: cost, type, damage, block, magic per card
        for ci in range(self.max_hand):
            if ci < len(p.hand):
                c = p.hand[ci]
                put(c.cost_for_turn / 5.0)
                put(c.type.value / 5.0)
                put(max(0, c.base_damage) / 50.0)
                put(max(0, c.base_block) / 50.0)
                put(max(0, c.base_magic_number) / 20.0)
            else:
                put(0); put(0); put(0); put(0); put(0)
        # deck sizes
        put(len(p.draw_pile) / 50.0)
        put(len(p.discard_pile) / 50.0)
        put(len(p.exhaust_pile) / 50.0)
        # enemies
        alive = g.alive_monsters()
        for mi in range(self.max_enemies):
            if mi < len(alive):
                m = alive[mi]
                put(m.current_hp / 100.0)
                put(m.max_hp / 100.0)
                put(m.current_block / 100.0)
                put((m.intent.value if m.intent else -1) / 20.0)
                put((m.intent_dmg if m.intent_dmg >= 0 else 0) / 50.0)
            else:
                put(0); put(0); put(0); put(0); put(0)
        # potions: fixed list of known potion ids, 3 slots each one-hot
        from .potions import all_potion_ids
        potion_ids = all_potion_ids()
        potion_lut = {pid: i for i, pid in enumerate(potion_ids)}
        for slot in range(3):
            pid = p.potions[slot] if slot < len(p.potions) else None
            if pid in potion_lut:
                vec[idx + potion_lut[pid]] = 1.0
            idx += len(potion_ids)
        # pad remainder
        if idx < self.obs_dim:
            vec[idx:] = 0.0
        return vec
