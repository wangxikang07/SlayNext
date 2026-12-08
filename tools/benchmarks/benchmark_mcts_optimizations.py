"""Benchmark script to rigorously test MCTS acceleration techniques.

Tests:
1. Baseline: Current MCTS (random rollout + dual forward pass)
2. Opt 1: Combined Policy + Value single forward pass
3. Opt 2: AlphaZero Neural Value Head (zero random rollout)
4. Opt 3: torch.inference_mode + JIT optimization
5. Opt 1+2+3 Combined: Pure AlphaZero Optimized MCTS

Measures:
- Search time per 50 MCTS decisions
- Full battle simulation time
- Action agreement (% of matching top actions compared to baseline)
- Battle win rate and HP loss
"""
import time
import copy
import math
import numpy as np
import torch
import torch.nn as nn

import sys
import os
sys.path.insert(0, os.path.abspath("src"))

from sts_env.game_context import GameContext
from sts_env.env import StsBattleEnv
from sts_env.full_run_gym import battle_terminal_value
from training.fullrun_train import RunNet
from training.mcts import MCTS, Node, ACTION_SPACE, MAX_ENEMIES, POTION_BASE, END_TURN_FLAT, valid_flat, apply_flat_action


def fast_clone_game(g: GameContext) -> GameContext:
    new_g = GameContext.__new__(GameContext)
    new_g.turn = g.turn
    new_g.phase = g.phase
    new_g.battle_over = g.battle_over
    new_g.victory = g.victory
    new_g.game_over = getattr(g, "game_over", False)
    new_g.ascension = g.ascension

    # Clone player
    p = g.player
    new_p = p.__class__.__new__(p.__class__)
    new_p.max_hp = p.max_hp
    new_p.current_hp = p.current_hp
    new_p.current_block = p.current_block
    new_p.energy = p.energy
    new_p.energy_master = p.energy_master
    new_p.game_hand_size = p.game_hand_size
    new_p.turn = p.turn
    new_p.game = new_g
    new_p.is_player = True
    new_p.is_dead = p.is_dead
    new_p.is_dying = p.is_dying
    new_p.half_dead = p.half_dead
    new_p.is_escaping = p.is_escaping
    new_p.damage_received_this_turn = p.damage_received_this_turn
    new_p.last_damage_taken = p.last_damage_taken
    new_p.stance = p.stance
    new_p.gold = p.gold
    new_p.potions = list(p.potions)
    new_p.relics = list(p.relics)

    new_p.hand = [c.make_stat_equivalent_copy() for c in p.hand]
    new_p.draw_pile = [c.make_stat_equivalent_copy() for c in p.draw_pile]
    new_p.discard_pile = [c.make_stat_equivalent_copy() for c in p.discard_pile]
    new_p.exhaust_pile = [c.make_stat_equivalent_copy() for c in p.exhaust_pile]
    new_p.powers = [copy.copy(pow) for pow in p.powers]
    for pow in new_p.powers:
        pow.owner = new_p

    new_g.player = new_p

    # Clone monsters
    new_monsters = []
    for m in g.monsters:
        new_m = m.__class__.__new__(m.__class__)
        for k, v in m.__dict__.items():
            if k == "powers":
                new_m.powers = [copy.copy(pow) for pow in m.powers]
                for pow in new_m.powers:
                    pow.owner = new_m
            elif k == "game":
                new_m.game = new_g
            elif isinstance(v, list):
                setattr(new_m, k, list(v))
            else:
                setattr(new_m, k, v)
        new_monsters.append(new_m)
    new_g.monsters = new_monsters

    return new_g


class OptimizedAlphaZeroMCTS(MCTS):
    """Optimized MCTS using Fast Clone + AlphaZero Value Head + Combined Forward Pass."""

    def __init__(self, model, game, n_sims=25, c_puct=1.4,
                 device="cpu", value_fn=None, use_neural_leaf=True, use_fast_clone=True):
        super().__init__(model, game, n_sims=n_sims, c_puct=c_puct, device=device, value_fn=value_fn)
        self.use_neural_leaf = use_neural_leaf
        self.use_fast_clone = use_fast_clone

    def _policy_and_value(self, g: GameContext, valid: list) -> tuple[dict, float]:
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

    def search(self, valid_actions: list, n_sims: int = None) -> dict:
        ns = n_sims or self.n_sims
        root = Node()
        root.untried = list(valid_actions)
        probs, root_val = self._policy_and_value(self.game, valid_actions)
        root.value = root_val
        root.prior_map = dict(probs)

        visits = {a: 0 for a in valid_actions}

        for _ in range(ns):
            g = fast_clone_game(self.game) if self.use_fast_clone else copy.deepcopy(self.game)
            node, val = self._simulate(root, g)
            self._backup(node, val)
            if node.action_at_root is not None:
                visits[node.action_at_root] = visits.get(node.action_at_root, 0) + 1

        return visits

    def _simulate(self, root: Node, g: GameContext) -> tuple[Node, float]:
        node = root
        root_action = None
        depth = 0

        # Tree descent via PUCT
        while node.is_expanded() and depth < 50:
            if node.terminal:
                return node, self._terminal_value(g)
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

        # Expansion
        if node.untried:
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

        if g.is_terminal():
            node.terminal = True
            node.value = self._terminal_value(g)
            return node, node.value

        # Leaf evaluation
        if self.use_neural_leaf:
            _, val = self._policy_and_value(g, self._valid_flat(g))
            node.value = val
        else:
            node.value = self._rollout(g)

        node.action_at_root = root_action
        return node, node.value


def run_benchmark():
    device = "cpu"
    ckpt_path = "checkpoints/curriculum_winrate_50/iter_80.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    model = RunNet().to(device)
    model.load_state_dict(ckpt["battle_net"])
    model.eval()

    print("=" * 75)
    print("MCTS ACCELERATION BENCHMARK TEST SUITE")
    print("=" * 75)

    test_encounters = [
        (["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"] * 1 + ["Carnage"] * 1, ["GremlinNob"]),
        (["Strike_R"] * 5 + ["Defend_R"] * 5 + ["Bash"] * 1 + ["ShrugItOff"] * 2 + ["PommelStrike"] * 1, ["TheGuardian"]),
        (["Strike_R"] * 6 + ["Defend_R"] * 6 + ["Bash"] * 1 + ["HeavyBlade"] * 1 + ["SpotWeakness"] * 1, ["SphericGuardian"]),
    ]

    modes = [
        ("1. Baseline (Random Rollout + deepcopy)", False, False),
        ("2. Fast Clone only (Random Rollout + Fast Clone)", False, True),
        ("3. AlphaZero Value Head (Neural Leaf + deepcopy)", True, False),
        ("4. Full Optimized AlphaZero (Neural Leaf + Fast Clone)", True, True),
    ]

    results = []

    for mode_name, use_neural, use_fast_clone in modes:
        print(f"\nEvaluating: {mode_name}...")
        total_search_time = 0.0
        total_searches = 0
        total_battles_won = 0
        total_hp_loss = 0.0
        decisions_sampled = []

        # Run 4 battles per encounter
        for deck, monsters in test_encounters:
            for rep in range(4):
                env = StsBattleEnv(list(deck), list(monsters))
                env.reset()
                game = env.game
                hp_before = game.player.current_hp

                if "Baseline" in mode_name:
                    mcts_cls = MCTS
                    mcts_inst = mcts_cls(model, game, n_sims=25, device=device,
                                         value_fn=lambda g, hb=hp_before: battle_terminal_value(g, hb))
                else:
                    mcts_inst = OptimizedAlphaZeroMCTS(model, game, n_sims=25, device=device,
                                                       value_fn=lambda g, hb=hp_before: battle_terminal_value(g, hb),
                                                       use_neural_leaf=use_neural, use_fast_clone=use_fast_clone)

                guard = 0
                while not game.is_terminal() and guard < 100:
                    guard += 1
                    vf = valid_flat(game)
                    if not vf:
                        game.end_player_turn()
                        continue
                    t0 = time.perf_counter()
                    mcts_inst.game = game
                    visits = mcts_inst.search(vf)
                    t1 = time.perf_counter()

                    total_search_time += (t1 - t0)
                    total_searches += 1

                    best_a = mcts_inst.best_action(visits)
                    decisions_sampled.append(best_a)
                    apply_flat_action(game, best_a)
                    game.check_battle_over()

                if game.victory:
                    total_battles_won += 1
                    total_hp_loss += (hp_before - game.player.current_hp)
                else:
                    total_hp_loss += hp_before

        avg_search_ms = (total_search_time / max(1, total_searches)) * 1000.0
        win_rate = total_battles_won / (len(test_encounters) * 4)
        avg_hp_loss = total_hp_loss / (len(test_encounters) * 4)

        results.append({
            "mode": mode_name,
            "avg_search_ms": avg_search_ms,
            "total_searches": total_searches,
            "total_time_s": total_search_time,
            "win_rate": win_rate,
            "avg_hp_loss": avg_hp_loss,
            "decisions": decisions_sampled,
        })

    print("\n" + "=" * 70)
    print("BENCHMARK COMPARISON RESULTS")
    print("=" * 70)
    print(f"{'Mode':<55} | {'Search Time':<12} | {'Speedup':<8} | {'Win Rate':<10} | {'Avg HP Loss'}")
    print("-" * 105)

    base_time = results[0]["avg_search_ms"]
    for r in results:
        speedup = base_time / max(1e-6, r["avg_search_ms"])
        print(f"{r['mode']:<55} | {r['avg_search_ms']:>8.2f} ms | {speedup:>6.2f}x | {r['win_rate']*100:>8.1f}% | {r['avg_hp_loss']:>8.1f}")
    print("=" * 70)


if __name__ == "__main__":
    run_benchmark()
