"""Co-training for the full run: decoupled battle / meta value targets.

Approach (co-training design, docs/plans/2026-08-13-co-training-design.md):
  - Battle network (RunNet, loaded from warmup): FINETUNED at a small-ish
    learning rate inside the real full-run environment (grown decks + relics +
    potions + elites/bosses), so it adapts to the distribution it actually
    faces. Battle value = HP loss (win => -hp lost, loss => -30). MCTS runs
    with that value, so the visit distribution favors low-damage wins, and we
    train the battle net to fit that distribution + the HP-loss value.
  - Meta network (MetaNet, independent): trained with REINFORCE + a value
    baseline on its own dense shaped reward (floor progress + hp + relics +
    deck growth + death/victory). Never shares a trunk with the battle net.
  - Both train from the SAME run's data (true co-training on one environment
    instance), with independent optimizers and value baselines so the two
    networks' progress doesn't corrupt each other's learning signal.
"""
from __future__ import annotations

import copy
import concurrent.futures
import os
import random
from collections import deque
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sts_env.full_run_gym import FullRunGymEnv, battle_terminal_value
from training.model import StsNet
from training.mcts import MCTS, valid_flat, apply_flat_action, END_TURN_FLAT


class ResBlock(nn.Module):
    """Residual Block with LayerNorm and GELU activations."""
    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))


class RunNet(nn.Module):
    """Battle network: ResMLP backbone + battle policy head + battle value head.

    Features Residual connections, LayerNorm, and GELU to capture complex card
    synergies, relics, and monster debuff interactions without gradient degradation.
    """

    def __init__(self, obs_dim: int = 512, battle_n: int = None,
                 meta_n: int = 200, hidden: int = 512, num_blocks: int = 2):
        super().__init__()
        if battle_n is None:
            from .mcts import ACTION_SPACE
            battle_n = ACTION_SPACE
        self.input_layer = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(num_blocks)])
        self.battle_head = nn.Linear(hidden, battle_n)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, obs, battle_mask=None):
        h = self.input_layer(obs)
        for block in self.blocks:
            h = block(h)
        battle_logits = self.battle_head(h)
        value = self.value_head(h)
        if battle_mask is not None:
            battle_logits = battle_logits + (battle_mask - 1) * 1e9
        return battle_logits, value


class MetaNet(nn.Module):
    """Independent meta-decision network with ResMLP backbone.

    Consumes 512-dim full-run observation, outputs:
      - meta_logits : 200 slots for run-level decisions (MAP/REST/SHOP/...)
      - value       : scalar return-to-go estimate
    """

    def __init__(self, obs_dim: int = 512, meta_n: int = 200, hidden: int = 512, num_blocks: int = 2):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(num_blocks)])
        self.meta_head = nn.Linear(hidden, meta_n)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, obs, meta_mask=None):
        h = self.input_layer(obs)
        for block in self.blocks:
            h = block(h)
        meta_logits = self.meta_head(h)
        value = self.value_head(h)
        if meta_mask is not None:
            meta_logits = meta_logits + (meta_mask - 1) * 1e9
        return meta_logits, value


def _play_run_worker(args):
    """Standalone worker function for multiprocessing parallel self-play."""
    meta_sd, battle_sd, enemy_scale, battle_n_sims, temperature, obs_dim, ascension, seed = args
    import random
    import numpy as np
    import torch
    from sts_env.full_run_gym import FullRunGymEnv

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    meta_net = MetaNet(obs_dim=obs_dim).to("cpu")
    meta_net.load_state_dict(meta_sd)
    meta_net.eval()

    battle_net = RunNet(obs_dim=obs_dim).to("cpu")
    battle_net.load_state_dict(battle_sd)
    battle_net.eval()

    env = FullRunGymEnv(
        seed=random.randint(0, 1000000),
        ascension=ascension,
        obs_dim=obs_dim,
        battle_policy=battle_net,
        battle_n_sims=battle_n_sims,
        device="cpu",
    )
    env.enemy_scale = enemy_scale
    env.reset()
    transitions = []
    done = False
    guard = 0
    while not done and guard < 400:
        guard += 1
        if env.env.phase == env.env.PHASE_BATTLE:
            env._resolve_battle()
            if env.env.run_over or env.env.phase == env.env.PHASE_BATTLE:
                break
            continue
        valid = env.valid_action_indices()
        if not valid:
            break
        obs = env._encode()
        meta_mask = torch.zeros(200, dtype=torch.float32)
        for a in valid:
            if 0 <= a < 200:
                meta_mask[a] = 1.0
        with torch.inference_mode():
            logits, _ = meta_net(
                torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0),
                meta_mask=meta_mask.unsqueeze(0),
            )
            meta_logits = logits.squeeze(0)
            log_probs = torch.log_softmax(meta_logits, dim=-1)
            probs = torch.softmax(meta_logits / max(temperature, 1e-9), dim=-1)
            probs = probs / (probs.sum() or 1.0)
            if temperature > 0.1:
                flat = int(torch.multinomial(probs, 1).item())
            else:
                flat = int(torch.argmax(probs).item())
            old_logp = float(log_probs[flat].item())
        obs_before = obs.copy()
        _, reward, _, _, _ = env.step(flat)
        transitions.append((obs_before, flat, reward, meta_mask.numpy(), old_logp))
        done = env.env.run_over or env.steps >= env.max_steps

    outcome = 1.0 if env.env.victory else 0.0
    return {
        "outcome": outcome,
        "transitions": transitions,
        "battle_data": env.battle_data,
        "battle_encounters": env.battle_encounters,
        "run_over": env.env.run_over,
        "death_cause": getattr(env.env, "death_cause", None),
        "floor": env.env.floor,
    }


class FullRunTrainer:
    def __init__(self, seed: int = 0, ascension: int = 0,
                 battle_n_sims: int = 30, device: str = "auto",
                 ckpt_dir: str = "checkpoints/fullrun",
                 meta_lr: float = 1e-3, battle_lr: float = 5e-4,
                 enemy_scale: float = 1.0, num_workers: int = 4):
        self.device = self._pick_device(device)
        self.seed = seed
        self.ascension = ascension
        self.battle_n_sims = battle_n_sims
        self.num_workers = max(1, num_workers)
        self.ckpt_dir = ckpt_dir
        self.obs_dim = 512
        os.makedirs(ckpt_dir, exist_ok=True)
        # battle network (loaded from warmup, then finetuned at battle_lr)
        self.battle_net = RunNet().to(self.device)
        self.battle_optimizer = optim.Adam(self.battle_net.parameters(), lr=battle_lr)
        # independent meta network
        self.meta_net = MetaNet().to(self.device)
        self.meta_optimizer = optim.Adam(self.meta_net.parameters(), lr=meta_lr)
        self.env = FullRunGymEnv(seed=seed, ascension=ascension,
                                 battle_policy=self._battle_model(),
                                 battle_n_sims=battle_n_sims,
                                 device=self.device)
        # difficulty scaling: 1.0 = 100% standard monster HP
        self.enemy_scale = enemy_scale
        self.env.enemy_scale = enemy_scale
        self.rollout_buffer = []                    # on-policy buffer for PPO: (obs, action, return, adv, mask, old_logp)
        self.replay = deque(maxlen=100000)          # legacy buffer
        self.battle_replay = deque(maxlen=200000)   # (battle_obs, dist, value)
        self.elite_replay = deque(maxlen=100000)
        self.elite_stats = {"wins": 0, "total": 0}
        self.stats = {"runs": 0, "wins": 0, "losses": 0,
                      "best_winrate": 0.0, "winrate_hist": [], "loss_hist": [],
                      "battle_loss_hist": []}
        self.death_causes = {}
        self.death_floors = []

    def _pick_device(self, device):
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def _battle_model(self):
        """Wrap the battle net for MCTS (forward(obs, mask) -> (logits, value))."""
        return _BattleWrapper(self.battle_net)

    # ---- rollout ----
    def play_run(self, temperature: float = 0.3) -> dict:
        """Play one full run. Returns outcome and collected (obs, meta_action) data."""
        self.meta_net.eval()
        self.battle_net.eval()
        env = self.env
        env.reset()
        transitions = []
        done = False
        guard = 0
        while not done and guard < 400:
            guard += 1
            if env.env.phase == env.env.PHASE_BATTLE:
                env._resolve_battle()
                if env.env.run_over or env.env.phase == env.env.PHASE_BATTLE:
                    break
                continue
            valid = env.valid_action_indices()
            if not valid:
                break
            obs = env._encode()
            # build the 200-dim mask for this decision
            meta_mask = torch.zeros(200, dtype=torch.float32, device=self.device)
            for a in valid:
                if 0 <= a < 200:
                    meta_mask[a] = 1.0
            meta_logits = self._meta_logits_masked(obs, meta_mask)
            log_probs = torch.log_softmax(meta_logits, dim=-1)
            # temperature-sampled policy
            probs = torch.softmax(meta_logits / max(temperature, 1e-9), dim=-1)
            probs = probs / (probs.sum() or 1.0)
            if temperature > 0.1:
                flat = int(torch.multinomial(probs, 1).item())
            else:
                flat = int(torch.argmax(probs).item())
            old_logp = float(log_probs[flat].item())
            obs_before = obs.copy()
            _, reward, _, _, _ = env.step(flat)
            transitions.append((obs_before, flat, reward, meta_mask.cpu().numpy(), old_logp))
            done = env.env.run_over or env.steps >= env.max_steps

        outcome = 1.0 if env.env.victory else 0.0
        return {"outcome": outcome, "transitions": transitions,
                "battle_data": env.battle_data,
                "battle_encounters": env.battle_encounters,
                "env": env.env}

    def load_battle_pretrain(self, path: str) -> None:
        """Load the battle net from a warmup checkpoint (then it is finetuned)."""
        ckpt = torch.load(path, map_location=self.device)
        src = ckpt["model"] if "model" in ckpt else ckpt["net"]
        sd = self.battle_net.state_dict()
        copied = 0
        for k, v in src.items():
            if k in sd and sd[k].shape == v.shape:
                sd[k] = v
                copied += 1
        # legacy StsNet keys: trunk.* / policy_head.* -> battle_head.*
        for k, v in src.items():
            if k.startswith("policy_head."):
                target = "battle_head." + k.split(".", 1)[1]
                if target in sd and sd[target].shape[0] == v.shape[0]:
                    sd[target] = v
                    copied += 1
        self.battle_net.load_state_dict(sd)
        self.battle_net.eval()
        print(f"[fullrun] loaded battle pretrain from {path} ({copied} params)", flush=True)

    def _meta_logits_masked(self, obs, meta_mask):
        """Forward the meta net with an explicit 200-dim mask (1=valid)."""
        with torch.no_grad():
            meta_logits, _ = self.meta_net(
                torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0),
                meta_mask=meta_mask.unsqueeze(0))
        return meta_logits.squeeze(0)

    def self_play(self, num_runs: int) -> None:
        if self.num_workers > 1 and num_runs > 1:
            meta_sd = {k: v.cpu() for k, v in self.meta_net.state_dict().items()}
            battle_sd = {k: v.cpu() for k, v in self.battle_net.state_dict().items()}
            worker_args = [(meta_sd, battle_sd, self.enemy_scale, self.battle_n_sims,
                            0.3, self.obs_dim, self.ascension, self.seed + random.randint(1, 1000000))
                           for _ in range(num_runs)]
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(self.num_workers, num_runs)) as executor:
                runs = list(executor.map(_play_run_worker, worker_args))
        else:
            runs = [self.play_run() for _ in range(num_runs)]

        for run in runs:
            outcome = run["outcome"]
            self.stats["runs"] += 1
            if outcome > 0:
                self.stats["wins"] += 1
            else:
                self.stats["losses"] += 1
                # record death cause + floor for supervision
                if not run.get("run_over", False):
                    cause = "timeout(max_steps)"
                else:
                    cause = run.get("death_cause") or "unknown"
                self.death_causes[cause] = self.death_causes.get(cause, 0) + 1
            # GAE (Generalized Advantage Estimation) with gamma=0.99, lambda=0.95
            transitions = run["transitions"]
            if transitions:
                rewards = [t[2] for t in transitions]
                is_over = run.get("run_over", False)
                terminal_reward = 4.0 if run["outcome"] > 0 else (-4.0 if is_over else 0.0)
                obs_arr = np.stack([t[0] for t in transitions])
                mask_arr = np.stack([t[3] for t in transitions])
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device)
                    mask_t = torch.as_tensor(mask_arr, dtype=torch.float32, device=self.device)
                    _, vals = self.meta_net(obs_t, mask_t)
                    v_arr = vals.squeeze(-1).cpu().numpy()

                T = len(transitions)
                gamma = 0.99
                gae_lambda = 0.95
                adv = np.zeros(T, dtype=np.float32)
                returns = np.zeros(T, dtype=np.float32)
                last_gae = 0.0

                for t in reversed(range(T)):
                    if t == T - 1:
                        r_t = rewards[t] + terminal_reward
                        v_next = 0.0 if (run["outcome"] > 0 or is_over) else float(v_arr[t])
                    else:
                        r_t = rewards[t]
                        v_next = float(v_arr[t + 1])
                    delta = r_t + gamma * v_next - float(v_arr[t])
                    last_gae = delta + gamma * gae_lambda * last_gae
                    adv[t] = last_gae
                    returns[t] = adv[t] + float(v_arr[t])

                for (obs, flat, _, mask, old_logp), ret_val, adv_val in zip(transitions, returns, adv):
                    self.rollout_buffer.append((obs, flat, float(ret_val), float(adv_val), mask, float(old_logp)))
            # battle data: (battle_obs, MCTS visit distribution, HP-loss value)
            for b_obs, dist, value, _won in run["battle_data"]:
                self.battle_replay.append((b_obs, dist, value))

    def elite_warmup(self, num_games: int = 4) -> None:
        """Self-play grown-deck fights vs random elite monsters, into self.elite_replay.

        Elite fights are the actual wall in self-play: runs die at elite battles
        around floor 11-15, so the battle net sees few of them with a grown
        deck. This generates that missing distribution directly: a strong grown
        deck + relics + potions vs a random elite, played with MCTS under the
        HP-loss value. Trained with a dedicated step (elite_train_step) so it
        does NOT dilute the on-distribution normal-fight learning.

        Elite pools are unlocked by a difficulty curriculum: the pool starts at
        act-1 elites (which the net can already beat ~50% with a strong deck),
        and act-2/act-3 elites are added as warmup win rate climbs. This avoids
        flooding the buffer with elites the net has no chance against (their
        MCTS visit distributions are noise).
        """
        self.battle_net.eval()
        # curriculum: unlock act-2 elites when act-1 is being won, act-3 when
        # the overall warmup win rate is high.
        ww = self.elite_stats["wins"] / max(1, self.elite_stats["total"])
        max_act = 1
        if ww > 0.35:
            max_act = 2
        if ww > 0.55:
            max_act = 3
        # grown-deck builder: strong focused builds (see the per-game loop).
        from sts_env.relics import create_relic
        from sts_env.potions import all_potion_ids
        from sts_env.env import StsBattleEnv
        from training.mcts import MCTS, valid_flat, apply_flat_action
        from sts_env.full_run import FullRunEnv

        elite_ids = []
        _ref = FullRunEnv(seed=0)
        for act in range(1, max_act + 1):
            elite_ids += _ref.elite_pool[act]
        potion_ids = all_potion_ids()

        for _ in range(num_games):
            # Build a STRONG "grown" deck: alternate between a strength-stack
            # build and a block/body-slam build.
            if random.random() < 0.5:
                # strength stack: stack Inflame/DemonForm, pump Strikes
                deck = (["Strike_R"] * 8 + ["Inflame"] * 4 +
                        ["Defend_R"] * 6 + ["Bash"] * 2 + ["DemonForm"] * 2)
            else:
                # block-slam: pile block, convert with BodySlam
                deck = (["Defend_R"] * 12 + ["BodySlam"] * 6 +
                        ["Strike_R"] * 4 + ["Bash"] * 2)
            elite = random.choice(elite_ids)
            env = StsBattleEnv(deck, [elite])
            env.reset()
            game = env.game
            # give the player relics + potions + a realistic pre-battle HP
            for rid in random.sample(list(_ref.relic_pool_common) +
                                     list(_ref.relic_pool_uncommon) +
                                     list(_ref.relic_pool_rare), k=random.randint(1, 3)):
                try:
                    game.player.relics.append(create_relic(rid, game.player))
                except KeyError:
                    pass
            for slot in range(3):
                if random.random() < 0.5:
                    game.player.potions[slot] = random.choice(potion_ids)
            game.player.current_hp = int(game.player.max_hp * random.uniform(0.5, 1.0))
            # play the fight with MCTS under HP-loss value
            hp_before = game.player.current_hp
            steps = []
            guard = 0
            while not game.is_terminal() and guard < 300:
                guard += 1
                if game.phase != "PLAYER":
                    game.run_monster_turn()
                    continue
                vf = valid_flat(game)
                if not vf:
                    game.end_player_turn()
                    continue
                from sts_env.full_run_gym import battle_terminal_value
                mcts = MCTS(self.battle_net, game, n_sims=40,
                            device=self.device,
                            value_fn=lambda g, hb=hp_before: battle_terminal_value(g, hb))
                visits = mcts.search(vf)
                dist = mcts.policy_distribution(visits)
                enc = StsBattleEnv([], [], obs_dim=self.obs_dim)
                enc.game = game
                steps.append((enc._encode_state().copy(), dist))
                best = mcts.best_action(visits)
                apply_flat_action(game, best)
                game.check_battle_over()
            won = 1.0 if game.victory else 0.0
            self.elite_stats["total"] += 1
            self.elite_stats["wins"] += 1 if won else 0
            value = battle_terminal_value(game, hp_before)
            for obs, dist in steps:
                self.elite_replay.append((obs, dist, value))

    def boss_warmup(self, num_games: int = 1) -> None:
        """Self-play grown-deck fights vs Boss monsters, into self.elite_replay.

        Boss fights (especially Act 2 Champ, BronzeAutomaton, Collector) are key walls.
        This provides exposure to Boss mechanics (Execute, phase transitions, summons)
        with solid archetype decks (Strength-scaling, Barricade/Block-slam, Aggressive).
        """
        self.battle_net.eval()
        from sts_env.relics import create_relic
        from sts_env.potions import all_potion_ids
        from sts_env.env import StsBattleEnv
        from training.mcts import MCTS, valid_flat, apply_flat_action
        from sts_env.full_run import FullRunEnv

        _ref = FullRunEnv(seed=0)
        # Weight Act 1 Bosses heavily (70%) to break the 16F wall, and Act 2 Bosses (30%)
        boss_pool_act1 = _ref.boss_pool[1]
        boss_pool_act2 = _ref.boss_pool[2]
        potion_ids = all_potion_ids()

        for _ in range(num_games):
            r = random.random()
            if r < 0.25:
                # Hyper-scaling Strength build
                deck = (["Strike_R"] * 6 + ["Inflame"] * 3 + ["SpotWeakness"] * 2 +
                        ["DemonForm"] * 2 + ["Defend_R"] * 6 + ["HeavyBlade"] * 3 + ["Bash"] * 2)
            elif r < 0.50:
                # Barricade + Entrench + Body Slam build
                deck = (["Defend_R"] * 8 + ["ShrugItOff"] * 4 + ["FlameBarrier"] * 2 +
                        ["Impervious"] * 2 + ["Barricade"] * 2 + ["Entrench"] * 2 + ["BodySlam"] * 4)
            elif r < 0.75:
                # Fast aggression + Whirlwind burst
                deck = (["Strike_R"] * 6 + ["Whirlwind"] * 3 + ["Flex"] * 3 +
                        ["Offering"] * 2 + ["Defend_R"] * 6 + ["Bash"] * 2 + ["Cleave"] * 2)
            else:
                # General balanced Ironclad deck
                deck = (["Strike_R"] * 8 + ["Defend_R"] * 8 + ["Bash"] * 2 +
                        ["Uppercut"] * 2 + ["Shockwave"] * 2 + ["PommelStrike"] * 2)

            boss_id = random.choice(boss_pool_act1 if random.random() < 0.70 else boss_pool_act2)
            env = StsBattleEnv(deck, [boss_id])
            env.reset()
            game = env.game
            # Relics & potions for realistic late-act conditions
            for rid in random.sample(list(_ref.relic_pool_common) +
                                     list(_ref.relic_pool_uncommon) +
                                     list(_ref.relic_pool_rare), k=random.randint(2, 4)):
                try:
                    game.player.relics.append(create_relic(rid, game.player))
                except KeyError:
                    pass
            for slot in range(3):
                if random.random() < 0.6:
                    game.player.potions[slot] = random.choice(potion_ids)
            game.player.current_hp = int(game.player.max_hp * random.uniform(0.6, 1.0))

            hp_before = game.player.current_hp
            steps = []
            guard = 0
            while not game.is_terminal() and guard < 400:
                guard += 1
                if game.phase != "PLAYER":
                    game.run_monster_turn()
                    continue
                vf = valid_flat(game)
                if not vf:
                    game.end_player_turn()
                    continue
                from sts_env.full_run_gym import battle_terminal_value
                mcts = MCTS(self.battle_net, game, n_sims=60,
                            device=self.device,
                            value_fn=lambda g, hb=hp_before: battle_terminal_value(g, hb))
                visits = mcts.search(vf)
                dist = mcts.policy_distribution(visits)
                enc = StsBattleEnv([], [], obs_dim=self.obs_dim)
                enc.game = game
                steps.append((enc._encode_state().copy(), dist))
                best = mcts.best_action(visits)
                apply_flat_action(game, best)
                game.check_battle_over()
            value = battle_terminal_value(game, hp_before)
            for obs, dist in steps:
                self.elite_replay.append((obs, dist, value))

    def train_step(self, epochs: int = 4, batch_size: int = 128, clip_eps: float = 0.2, ent_coef: float = 0.01) -> float:
        """PPO-Clipped multi-epoch training step on fresh on-policy rollout buffer."""
        if len(self.rollout_buffer) < 16:
            return 0.0
        obs_all = torch.as_tensor(np.stack([b[0] for b in self.rollout_buffer]), dtype=torch.float32, device=self.device)
        actions_all = torch.as_tensor([b[1] for b in self.rollout_buffer], dtype=torch.long, device=self.device)
        returns_all = torch.as_tensor([b[2] for b in self.rollout_buffer], dtype=torch.float32, device=self.device)
        adv_all = torch.as_tensor([b[3] for b in self.rollout_buffer], dtype=torch.float32, device=self.device)
        masks_all = torch.as_tensor(np.stack([b[4] for b in self.rollout_buffer]), dtype=torch.float32, device=self.device)
        old_logp_all = torch.as_tensor([b[5] for b in self.rollout_buffer], dtype=torch.float32, device=self.device)

        # Batch advantage normalization
        adv_norm = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)
        returns_clamped = torch.clamp(returns_all, -5.0, 5.0)

        N = len(self.rollout_buffer)
        total_loss = 0.0
        steps = 0
        self.meta_net.train()

        for _ in range(epochs):
            perm = torch.randperm(N)
            for start in range(0, N, batch_size):
                idx = perm[start:start + batch_size]
                b_obs = obs_all[idx]
                b_actions = actions_all[idx]
                b_returns = returns_clamped[idx]
                b_adv = adv_norm[idx]
                b_masks = masks_all[idx]
                b_old_logp = old_logp_all[idx]

                self.meta_optimizer.zero_grad()
                meta_logits, value = self.meta_net(b_obs, b_masks)
                v = value.squeeze(-1)
                log_p = torch.log_softmax(meta_logits, dim=-1)
                logp_a = log_p.gather(1, b_actions.unsqueeze(1)).squeeze(1)

                # PPO-Clipped policy objective
                ratio = torch.exp(logp_a - b_old_logp)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value function loss
                vloss = nn.functional.smooth_l1_loss(v, b_returns)

                # Entropy regularization for healthy exploration
                probs = torch.softmax(meta_logits, dim=-1)
                entropy = -(probs * torch.clamp(log_p, min=-20.0)).sum(dim=-1).mean()

                loss = policy_loss + 0.5 * vloss - ent_coef * entropy
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.meta_net.parameters(), 1.0)
                self.meta_optimizer.step()

                total_loss += float(loss.item())
                steps += 1

        self.meta_net.eval()
        self.rollout_buffer = []  # Clear on-policy rollout buffer after training
        return float(total_loss / max(1, steps))

    def battle_train_step(self, batch_size: int = 1024) -> float:
        """One battle finetuning step on MCTS visit distribution + HP-loss value."""
        if len(self.battle_replay) < 64:
            return 0.0
        bs = min(len(self.battle_replay), batch_size)
        batch = random.sample(self.battle_replay, bs)
        obs = torch.as_tensor(np.stack([b[0] for b in batch]),
                              dtype=torch.float32, device=self.device)
        target = torch.as_tensor(np.stack([b[1] for b in batch]),
                                 dtype=torch.float32, device=self.device)
        value = torch.as_tensor([b[2] for b in batch],
                                dtype=torch.float32, device=self.device)

        self.battle_net.train()
        self.battle_optimizer.zero_grad()
        logits, pred_value = self.battle_net(obs)
        log_b = torch.log_softmax(logits, dim=1)
        ce = -(target * log_b).sum(dim=1).mean()
        vloss = nn.functional.smooth_l1_loss(pred_value.squeeze(-1),
                                             torch.clamp(value, -30.0, 0.0))
        loss = ce + vloss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.battle_net.parameters(), 1.0)
        self.battle_optimizer.step()
        self.battle_net.eval()
        return float(loss.item())

    def elite_train_step(self, batch_size: int = 1024) -> float:
        """Dedicated finetuning step on elite-warmup data (grown-deck elite fights)."""
        if len(self.elite_replay) < 64:
            return 0.0
        bs = min(len(self.elite_replay), batch_size)
        batch = random.sample(self.elite_replay, bs)
        obs = torch.as_tensor(np.stack([b[0] for b in batch]),
                              dtype=torch.float32, device=self.device)
        target = torch.as_tensor(np.stack([b[1] for b in batch]),
                                 dtype=torch.float32, device=self.device)
        value = torch.as_tensor([b[2] for b in batch],
                                dtype=torch.float32, device=self.device)

        self.battle_net.train()
        self.battle_optimizer.zero_grad()
        logits, pred_value = self.battle_net(obs)
        log_b = torch.log_softmax(logits, dim=1)
        ce = -(target * log_b).sum(dim=1).mean()
        vloss = nn.functional.smooth_l1_loss(pred_value.squeeze(-1),
                                             torch.clamp(value, -30.0, 0.0))
        loss = ce + vloss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.battle_net.parameters(), 1.0)
        self.battle_optimizer.step()
        self.battle_net.eval()
        return float(loss.item())

    def evaluate(self, num_runs: int = 30) -> float:
        wins = 0
        for _ in range(num_runs):
            run = self.play_run()
            wins += 1 if run["outcome"] > 0 else 0
        return wins / num_runs

    def save(self, path=None):
        path = path or os.path.join(self.ckpt_dir, "fullrun.pt")
        torch.save({"meta_net": self.meta_net.state_dict(),
                    "battle_net": self.battle_net.state_dict(),
                    "meta_opt": self.meta_optimizer.state_dict(),
                    "battle_opt": self.battle_optimizer.state_dict(),
                    "stats": self.stats}, path)
        return path

    def _load_net_robust(self, target_net: nn.Module, state_dict: dict) -> int:
        """Load matching weights from state_dict into target_net without erroring on architecture updates."""
        if not state_dict:
            return 0
        target_sd = target_net.state_dict()
        matched = 0
        for k, v in state_dict.items():
            if k in target_sd and target_sd[k].shape == v.shape:
                target_sd[k] = v
                matched += 1
            elif k.startswith("trunk.0."):
                tgt_k = k.replace("trunk.0.", "input_layer.0.")
                if tgt_k in target_sd and target_sd[tgt_k].shape == v.shape:
                    target_sd[tgt_k] = v
                    matched += 1
        target_net.load_state_dict(target_sd)
        return matched

    def load(self, path, override_enemy_scale: float = None):
        ckpt = torch.load(path, map_location=self.device)
        self._load_net_robust(self.meta_net, ckpt.get("meta_net", {}))
        self._load_net_robust(self.battle_net, ckpt.get("battle_net", {}))
        self.stats = ckpt.get("stats", self.stats)
        if override_enemy_scale is not None:
            self.enemy_scale = override_enemy_scale
            self.env.enemy_scale = override_enemy_scale

    def run(self, iterations: int, self_play: int = 8, train_steps: int = 16,
            battle_train_steps: int = 8, eval_every: int = 10, eval_runs: int = 20) -> None:
        # rolling stats for supervision
        self.stats.setdefault("avg_floor", [])
        self.stats.setdefault("battle_winrate", [])
        self.stats.setdefault("hp_loss_avg", [])
        floor_sum = 0.0
        battle_wins = 0
        battle_total = 0
        for it in range(1, iterations + 1):
            self.self_play(self_play)
            self.elite_warmup(2)
            self.boss_warmup(3)
            avg = self.train_step(epochs=4, batch_size=128)
            self.stats["loss_hist"].append(avg)
            btot = 0.0
            for _ in range(battle_train_steps):
                btot += self.battle_train_step()
            bavg = btot / max(1, battle_train_steps)
            self.stats["battle_loss_hist"].append(bavg)
            etot = 0.0
            for _ in range(battle_train_steps):
                etot += self.elite_train_step()
            eavg = etot / max(1, battle_train_steps)
            self.stats.setdefault("elite_loss_hist", []).append(eavg)
            if it % eval_every == 0:
                # evaluate + collect supervision metrics
                wr, avg_floor, b_wr, hp_loss_avg, mon_table, hp_table, elite_rate = self.evaluate_detailed(eval_runs)
                self.stats["winrate_hist"].append(wr)
                self.stats["avg_floor"].append(avg_floor)
                self.stats["battle_winrate"].append(b_wr)
                self.stats["hp_loss_avg"].append(hp_loss_avg)
                self.stats.setdefault("elite_rate", []).append(elite_rate)
                if wr > self.stats["best_winrate"]:
                    self.stats["best_winrate"] = wr
                    self.save(os.path.join(self.ckpt_dir, "best.pt"))
                # difficulty curriculum: promote to higher monster HP once the agent masters the current HP level (eval winrate >= 35%)
                if self.enemy_scale < 1.0 and wr >= 0.35:
                    old_scale = self.enemy_scale
                    self.enemy_scale = min(1.0, round(self.enemy_scale + 0.10, 2))
                    print(f"🎉 [curriculum] LEVEL UP! Promoted from {old_scale*100:.0f}% HP to {self.enemy_scale*100:.0f}% HP after achieving {wr*100:.1f}% win rate!", flush=True)
                    self.save(os.path.join(self.ckpt_dir, f"stage_{int(self.enemy_scale*100)}hp.pt"))
                self.env.enemy_scale = self.enemy_scale
                esw = self.elite_stats["wins"] / max(1, self.elite_stats["total"])
                print(f"[iter {it}] runs={self.stats['runs']} "
                      f"win={self.stats['wins']} loss={self.stats['losses']} "
                      f"winrate={wr:.3f} best={self.stats['best_winrate']:.3f} "
                      f"avg_floor={avg_floor:.1f} battle_wr={b_wr:.3f} "
                      f"elite_rate={elite_rate:.2f} escale={self.enemy_scale:.2f} "
                      f"elite_wr={esw:.3f}({self.elite_stats['wins']}/{self.elite_stats['total']}) "
                      f"hp_loss={hp_loss_avg:.1f} "
                      f"loss={avg:.4f} bloss={bavg:.4f} eloss={eavg:.4f}", flush=True)
                # per-monster win rate (worst first), capped for readability
                worst = mon_table[:8]
                if worst:
                    parts = ", ".join(f"{kind}:{mid}:{w}/{t}" for _wr, w, t, mid, kind in worst)
                    print(f"  [mon_wr] {parts}", flush=True)
                # HP-bucket win rate by kind (0=low<0.35, 1=mid<0.7, 2=high>=0.7).
                # Lets us attribute losses: high-HP entry that still loses =>
                # battle net weakness; low-HP entry that loses => meta left run hurt.
                for kind in ("elite", "boss", "monster"):
                    rows = [(r, w, t, b) for r, w, t, k, b in hp_table if k == kind]
                    if rows:
                        parts = ", ".join(f"hp{b}:{w}/{t}" for _r, w, t, b in rows)
                        print(f"  [hpwr:{kind}] {parts}", flush=True)
                # death distribution supervision
                if self.death_causes:
                    top = sorted(self.death_causes.items(), key=lambda x: -x[1])[:5]
                    parts = ", ".join(f"{c}:{n}" for c, n in top)
                    if self.death_floors:
                        dfl = self.death_floors
                        parts += f" | death_floor_avg={sum(dfl)/len(dfl):.1f} max={max(dfl)}"
                    print(f"  [deaths] {parts}", flush=True)
            if it % 20 == 0:
                self.save(os.path.join(self.ckpt_dir, f"iter_{it}.pt"))
        self.save(os.path.join(self.ckpt_dir, "final.pt"))
        print("[fullrun] training complete", flush=True)

    def evaluate_detailed(self, num_runs: int = 20):
        """Win rate + average floor + battle win rate + avg hp loss +
        per-monster win-rate table (worst first), evaluated in parallel across worker processes."""
        if self.num_workers > 1 and num_runs > 1:
            meta_sd = {k: v.cpu() for k, v in self.meta_net.state_dict().items()}
            battle_sd = {k: v.cpu() for k, v in self.battle_net.state_dict().items()}
            worker_args = [(meta_sd, battle_sd, self.enemy_scale, self.battle_n_sims,
                            0.15, self.obs_dim, self.ascension, self.seed + 99999 + i)
                           for i in range(num_runs)]
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(self.num_workers, num_runs)) as executor:
                runs = list(executor.map(_play_run_worker, worker_args))
        else:
            runs = [self.play_run(temperature=0.15) for _ in range(num_runs)]

        wins = 0
        floor_sum = 0.0
        battle_wins = 0
        battle_total = 0
        hp_loss_sum = 0.0
        hp_loss_n = 0
        per_monster: dict = {}  # monster_id -> [wins, total]
        # HP-bucket win rate: (kind, bucket) -> [wins, total]
        # bucket: 0 = hp_ratio < 0.35, 1 = < 0.7, 2 = >= 0.7
        hp_buckets: dict = {}
        battle_encounters_all = []  # (mid, won, kind, hp_ratio) across all runs
        for run in runs:
            wins += 1 if run["outcome"] > 0 else 0
            floor_sum += run.get("floor", getattr(run.get("env", None), "floor", 0))
            for obs, dist, value, won in run["battle_data"]:
                battle_total += 1
                battle_wins += 1 if won > 0 else 0
                # for wins the value is -(hp lost); count only wins
                if won > 0:
                    hp_loss_sum += -value
                    hp_loss_n += 1
            battle_encounters_all.extend(run["battle_encounters"])
            for enc in run["battle_encounters"]:
                mid, won, kind, hp_ratio = enc
                row = per_monster.setdefault(mid, [0, 0, kind])
                row[1] += 1
                if won > 0:
                    row[0] += 1
                bucket = 0 if hp_ratio < 0.35 else (1 if hp_ratio < 0.7 else 2)
                brow = hp_buckets.setdefault((kind, bucket), [0, 0])
                brow[1] += 1
                if won > 0:
                    brow[0] += 1
        # per-monster win rate table, worst first (fewest wins / highest losses)
        table = []
        for mid, (mw, mt, kind) in per_monster.items():
            table.append((mw / max(1, mt), mw, mt, mid, kind))
        table.sort(key=lambda r: r[0])  # ascending win rate -> worst first
        # HP-bucket win rate table (worst first)
        hp_table = []
        for (kind, bucket), (bw, bt) in hp_buckets.items():
            hp_table.append((bw / max(1, bt), bw, bt, kind, bucket))
        hp_table.sort(key=lambda r: r[0])
        # elite encounter rate: fraction of all battles that were elite. If
        # meta is learning to avoid unwinnable elites, this should FALL while
        # battle_wr stays stable.
        elite_n = sum(1 for mid, won, kind, _ in battle_encounters_all if kind == "elite")
        return (wins / num_runs,
                floor_sum / num_runs,
                battle_wins / max(1, battle_total),
                hp_loss_sum / max(1, hp_loss_n),
                table,
                hp_table,
                elite_n / max(1, len(battle_encounters_all)))


class _BattleWrapper(nn.Module):
    """Wrap the battle net so MCTS can call forward(obs, mask) -> (logits, value)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, obs, mask=None):
        return self.net(obs, mask)
