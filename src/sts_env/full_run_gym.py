"""Full-run Gym environment: wraps FullRunEnv for end-to-end RL training.

Design:
  - The battle sub-loop is driven by the trained battle policy + MCTS
    (self-play level), so the meta policy only makes non-battle decisions.
  - Observation encodes the full run state (floor, act, hp, gold, deck stats,
    relics, current map position, available nodes, phase).
  - Action space: a set of fixed slots that covers all meta decisions.
    We use a compact Discrete space and a phase-specific masking.

For the first version we keep it simple: actions are (phase, index) tuples
flattened into a single integer, and we return the list of valid indices.
"""
from __future__ import annotations

from typing import List, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .full_run import FullRunEnv


def battle_terminal_value(game, hp_before: float, loss_penalty: float = 30.0) -> float:
    """HP-loss battle value for a terminal battle game.

    win  => -(hp lost)  (as low as possible -> high value)
    loss => -loss_penalty (fixed, worse than any win)
    """
    if game.victory:
        return -min(50.0, max(0.0, float(hp_before) - float(game.player.current_hp)))
    return -float(loss_penalty)


def predict_elite_beatability(battle_policy, env, device: str = "cpu") -> float:
    """Predict how winnable the current deck's fights vs THIS act's elites are.

    Uses the battle net's value head on the current master deck vs each elite
    in the current act's elite pool, averaged. The battle value is HP-loss
    (win => -hp lost, loss => -30), so a more-negative value means worse
    expected outcome. Returns the mean over elites (a crude 0..1 via sigmoid
    is NOT applied; keep the raw value so the meta net can calibrate).
    Returns 0.0 if no elites / no battle policy.
    """
    if battle_policy is None or env is None:
        return 0.0
    act = env.act
    pool = env.elite_pool.get(act, [])
    if not pool:
        return 0.0
    import numpy as np
    import torch
    from sts_env.env import StsBattleEnv
    deck = [c.card_id for c in env.master_deck]
    vals = []
    for eid in pool:
        try:
            b = StsBattleEnv(deck, [eid])
            b.reset()
            g = b.game
            g.player.current_hp = env.player.current_hp
            g.player.max_hp = env.player.max_hp
            g.player.relics = env.player.relics
            g.player.potions = env.player.potions
            from training.mcts import valid_flat
            valid = valid_flat(g)
            mask = np.zeros(66, dtype=np.float32)
            for a in valid:
                mask[a] = 1.0
            with torch.no_grad():
                obs = torch.as_tensor(b._encode_state(), dtype=torch.float32,
                                      device=device).unsqueeze(0)
                m = torch.as_tensor(mask, dtype=torch.float32, device=device).unsqueeze(0)
                _, value = battle_policy(obs, m)
                vals.append(float(value.squeeze().item()))
        except Exception:
            continue
    if not vals:
        return 0.0
    return float(np.mean(vals))


class FullRunGymEnv(gym.Env):
    metadata = {"render_modes": []}

    # action slots: MAP(up to 7 starts), REST(2), SHOP(up to 16), REWARD(3),
    # EVENT(up to 6), CHEST(2), BOSS(3), BATTLE handled internally
    MAX_ACTION = 200

    def __init__(self, seed: int = 0, ascension: int = 0,
                 battle_policy=None, battle_n_sims: int = 30,
                 device: str = "cpu", obs_dim: int = 512,
                 enemy_scale: float = 1.0):
        super().__init__()
        self.run_seed = seed
        self.ascension = ascension
        self.enemy_scale = enemy_scale
        self.battle_policy = battle_policy  # trained battle net or None
        self.battle_n_sims = battle_n_sims
        self.device = device
        self.obs_dim = obs_dim
        self.action_space = spaces.Discrete(self.MAX_ACTION)
        self.observation_space = spaces.Box(low=-1000, high=1000,
                                            shape=(obs_dim,), dtype=np.float32)
        self.env = None
        self.steps = 0
        self.max_steps = 5000

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.env = FullRunEnv(seed=self.run_seed, ascension=self.ascension,
                              enemy_scale=self.enemy_scale)
        self.steps = 0
        self._last_hp = self.env.player.current_hp
        self._last_gold = self.env.gold
        self._last_relics = len(self.env.player.relics)
        self._last_floor = self.env.floor
        self._last_deck_size = len(self.env.master_deck)
        self._last_bosses = self.env.bosses_slain
        self._last_elites = self.env.elites_slain
        self.battle_data = []  # (obs, policy_dist, battle_value, won) per decision
        self.battle_encounters = []  # per-battle: (monster_id, won, kind) kind in elite/monster/boss
        return self._encode(), {}

    def valid_action_indices(self) -> List[int]:
        """Return valid flat action indices for the current meta phase."""
        if self.env is None:
            return []
        acts = self.env.valid_actions()
        return [self._flatten(a) for a in acts]

    # Action slot layout (collision-free with map node indices 0..105):
    #   MAP:   0..105  (node index, includes boss node)
    #   REST:  106 heal / 107 smith
    #   SHOP:  108 leave, 109..120 buy (a2 0..11)
    #   REWARD: 130..132 (a1 0..2 choices), 133 (skip)
    #   EVENT:  140..145 (a1 0..5)
    #   CHEST:  150 take / 151 skip
    #   BOSS:   155..157 (a1 0..2)
    MAP_SLOTS = 106  # 15 rows x 7 cols = 105 grid nodes + 1 boss node

    def _flatten(self, action: Tuple) -> int:
        """Flatten a (phase, arg1, arg2) action into an int slot."""
        phase = action[0]
        a1 = action[1] if len(action) > 1 else None
        a2 = action[2] if len(action) > 2 else None
        if phase == "MAP":
            return a1  # node index (0..105)
        elif phase == "BATTLE":
            # battle is handled internally; not exposed
            return 0
        elif phase == "REST":
            return 106 + (0 if a1 == "heal" else 1)
        elif phase == "SHOP":
            if a1 == "leave":
                return 108
            return 109 + a2  # buy slot
        elif phase == "REWARD":
            if a1 == "skip":
                return 133
            return 130 + a1
        elif phase == "EVENT":
            return 140 + a1
        elif phase == "CHEST":
            return 150 + (0 if a1 == "take" else 1)
        elif phase == "BOSS":
            return 155 + a1
        return 0

    def _unflatten(self, flat: int) -> Tuple:
        if flat < self.MAP_SLOTS:
            return ("MAP", flat, None)
        elif flat < 108:
            return ("REST", "heal" if flat == 106 else "smith", None)
        elif flat < 109:
            return ("SHOP", "leave", None)
        elif flat < 130:
            return ("SHOP", "buy", flat - 109)
        elif flat < 140:
            if flat == 133:
                return ("REWARD", "skip", None)
            return ("REWARD", flat - 130, None)
        elif flat < 150:
            return ("EVENT", flat - 140, None)
        elif flat < 155:
            return ("CHEST", "take" if flat == 150 else "skip", None)
        elif flat < 200:
            return ("BOSS", flat - 155, None)
        return ("MAP", 0, None)

    def step(self, action: int):
        self.steps += 1
        if self.env is None:
            return self._encode(), 0.0, True, False, {}

        # remember state before the action
        hp_before = self.env.player.current_hp
        gold_before = self.env.gold
        relics_before = len(self.env.player.relics)
        floor_before = self.env.floor
        deck_before = len(self.env.master_deck)
        basic_cards_before = sum(1 for c in self.env.master_deck if getattr(c, "card_id", "") in ("Strike_R", "Defend_R"))
        bosses_before = self.env.bosses_slain
        elites_before = self.env.elites_slain

        # If in battle, resolve the battle to completion first.
        meta_action = None
        if self.env.phase == self.env.PHASE_BATTLE:
            self._resolve_battle()
        else:
            valid = self.valid_action_indices()
            if valid and action not in valid:
                action = valid[0] if valid else action
            meta_action = self._unflatten(action)
            self.env.step(meta_action)

        self.env.steps = self.steps
        terminated = self.env.run_over or self.steps >= self.max_steps

        # ---- Milestone & Shaped Reward ----
        if self.env.victory:
            reward = 4.0                      # full run won (top ultimate objective)
        elif self.env.run_over:
            reward = -4.0                     # died (strong symmetry with victory)
        else:
            reward = 0.0
            # Milestone: clearing an Elite (+0.08: healthy calculated risk for relics)
            if self.env.elites_slain > elites_before:
                reward += 0.08
            # Milestone: clearing a Boss / Act (+1.20: high incentive to build a deck capable of defeating the Act Boss)
            if self.env.bosses_slain > bosses_before:
                reward += 1.20
            # floor progression (survival signal, strengthened)
            if self.env.floor > floor_before:
                reward += 0.05
            # HP preservation (core survival signal). Center at 0.4 so merely
            # surviving earns positive reward; high HP (0.8+) earns much more.
            # At campfire (REST), evaluate HP using pre-rest HP so healing does NOT
            # receive an artificial immediate step reward over smithing.
            if meta_action and meta_action[0] == "REST":
                hp_eval = hp_before
            else:
                hp_eval = self.env.player.current_hp
            hp_ratio = hp_eval / max(1, self.env.player.max_hp)
            reward += 0.6 * (hp_ratio - 0.4)
            # relics obtained (small)
            if len(self.env.player.relics) > relics_before:
                reward += 0.05
            # Deck purification shaping:
            # - No bonus for growing deck (prevents deck bloat)
            # - Positive bonus (+0.04) for purging basic Strikes / Defends at shops/events
            basic_cards_after = sum(1 for c in self.env.master_deck if getattr(c, "card_id", "") in ("Strike_R", "Defend_R"))
            if basic_cards_after < basic_cards_before:
                reward += 0.04  # encourage removing basic strikes/defends for deck purity
            # HP lost this step (usually from battle) — per-point penalty
            hp_lost = hp_before - self.env.player.current_hp
            if hp_lost > 0:
                reward -= 0.05 * hp_lost
            # Route / Path selection shaping:
            # Penalize recklessly entering elite room when HP < 50%
            if meta_action and meta_action[0] == "MAP":
                hp_ratio_before = hp_before / max(1, self.env.player.max_hp)
                node_idx = meta_action[1]
                if self.env.current_map and 0 <= node_idx < len(self.env.current_map.nodes):
                    target_node = self.env.current_map.nodes[node_idx]
                    from .dungeon_map import RoomType
                    if target_node.room_type == RoomType.ELITE and hp_ratio_before < 0.50:
                        reward -= 0.20  # penalty for pathing into elite room with dangerously low HP

        # update last-state tracking
        self._last_hp = self.env.player.current_hp
        self._last_gold = self.env.gold
        self._last_relics = len(self.env.player.relics)
        self._last_floor = self.env.floor
        self._last_deck_size = len(self.env.master_deck)
        self._last_bosses = self.env.bosses_slain
        self._last_elites = self.env.elites_slain
        return self._encode(), reward, terminated, False, {}

    def _resolve_battle(self) -> None:
        """Play the battle to a terminal using battle_policy (MCTS) or random.

        Records battle training data into self.battle_data: for each player
        decision point, (battle_obs, MCTS visit distribution, battle_value).
        battle_value is the HP-loss battle value (win => -hp lost, loss => -K)
        filled in when the battle resolves.
        """
        env = self.env
        # capture the run's HP before the fight (the battle value is the
        # delta caused by THIS fight, decoupled from the pre-battle HP level
        # that meta decisions produced).
        hp_before = env.player.current_hp
        battle_steps = []
        battle_game = None
        battle_guard = 0
        while env.phase == env.PHASE_BATTLE and not env.run_over and battle_guard < 500:
            battle_guard += 1
            battle_game = env.battle_env.game
            if battle_game.is_terminal():
                env._battle_end()
                break
            acts = battle_game.valid_actions()
            if not acts:
                battle_game.end_player_turn()
                continue
            if self.battle_policy is not None:
                from training.mcts import MCTS, valid_flat, apply_flat_action, ACTION_SPACE
                from sts_env.env import StsBattleEnv
                # Adaptive MCTS Search Budget:
                # Normal monster: 15 sims (fast, 75% of fights)
                # Elite monster:  40 sims (tactical relic fights)
                # Boss monster:   60 sims (deep lookahead on phase transitions & 35-dmg bursts)
                is_boss = bool(env._battle_kind and env._battle_kind.get("boss"))
                is_elite = bool(env._battle_kind and env._battle_kind.get("elite"))
                sims = 60 if is_boss else (40 if is_elite else 15)
                mcts = MCTS(self.battle_policy, battle_game,
                            n_sims=sims, device=self.device,
                            value_fn=lambda g, hb=hp_before: battle_terminal_value(g, hb))
                vf = valid_flat(battle_game)
                visits = mcts.search(vf)
                # record the policy target (visit distribution)
                dist = mcts.policy_distribution(visits)
                enc = StsBattleEnv([], [], obs_dim=self.obs_dim)
                enc.game = battle_game
                battle_steps.append((enc._encode_state().copy(), dist))
                best = mcts.best_action(visits)
                apply_flat_action(battle_game, best)
            else:
                import random
                battle_game.apply_action(random.choice(acts))
            battle_game.check_battle_over()
            if battle_game.is_terminal():
                env._battle_end()
                break

        # Fallback: if battle_guard limit was reached, force battle termination so the run cannot stall
        if env.phase == env.PHASE_BATTLE:
            if battle_game is not None:
                battle_game.defeat = True
            env._battle_end()

        # label the recorded battle steps with the HP-loss battle value for
        # THIS battle (its own pre-battle HP). battle_data accumulates across
        # all battles of the run (reset only on env.reset()).
        if battle_game is not None:
            value = battle_terminal_value(battle_game, hp_before)
            won = 1.0 if battle_game.victory else 0.0
            for obs, dist in battle_steps:
                self.battle_data.append((obs, dist, value, won))
            # record one encounter row per distinct monster in this fight,
            # tagged with the PRE-battle HP ratio (0..1) so we can attribute
            # losses to "battle net weakness" vs "meta left the run hurt".
            # (env.player.current_hp has already been overwritten by
            # _battle_end, so use the hp_before captured at entry.)
            hp_ratio = hp_before / max(1, env.player.max_hp)
            kind = "boss" if env._battle_kind.get("boss") else (
                "elite" if env._battle_kind.get("elite") else "monster")
            seen = set()
            for m in battle_game.monsters:
                mid = getattr(m, "monster_id", None)
                if mid is None or mid in seen:
                    continue
                seen.add(mid)
                self.battle_encounters.append((mid, won, kind, hp_ratio))

    def _encode(self) -> np.ndarray:
        vec = np.zeros(self.obs_dim, dtype=np.float32)
        if self.env is None:
            return vec
        e = self.env
        p = e.player
        idx = 0

        def put(v):
            nonlocal idx
            vec[idx] = v
            idx += 1

        # ---- core stats (0-5) ----
        put(p.current_hp / 100.0)
        put(p.max_hp / 100.0)
        put(e.gold / 500.0)
        put(e.floor / 30.0)
        put(e.act / 3.0)
        put(1.0 if e.victory else 0.0)

        # ---- deck stats (6-10) ----
        deck = e.master_deck
        put(len(deck) / 50.0)
        attacks = sum(1 for c in deck if hasattr(c, "type") and c.type.value == 0)
        skills = sum(1 for c in deck if hasattr(c, "type") and c.type.value == 1)
        powers = sum(1 for c in deck if hasattr(c, "type") and c.type.value == 2)
        put(attacks / 30.0)
        put(skills / 30.0)
        put(powers / 10.0)
        put(sum(1 for c in deck if c.upgraded) / 30.0)

        # ---- resources (11-12) ----
        put(len(p.relics) / 20.0)
        put(sum(1 for pot in p.potions if pot is not None) / 3.0)

        # ---- map position (13-15): per-candidate node encoding ----
        # Each reachable next node is encoded as its OWN feature block so the
        # net can tell WHICH candidate is an elite/shop/rest (per-node info),
        # not just how many of each type there are. The action for MAP is the
        # node's global index, so aligning the candidate's global index to its
        # feature block lets the net associate "action 39" with "REST node".
        if e.current_map and e.current_node:
            put(e.current_node.y / 15.0)
            nxt = e._reachable_next_nodes()
            put(len(nxt) / 7.0)
            # per-candidate block: [global_idx/MAP_SLOTS, type one-hot(7)]
            from .dungeon_map import RoomType
            cand = sorted(nxt, key=lambda n: e.current_map.nodes.index(n))
            for n in cand[:6]:
                gi = e.current_map.nodes.index(n)
                put(gi / float(self.MAP_SLOTS))
                rt = n.room_type
                ty = {RoomType.MONSTER: 0, RoomType.ELITE: 1, RoomType.SHOP: 2,
                      RoomType.REST: 3, RoomType.EVENT: 4, RoomType.TREASURE: 5,
                      RoomType.BOSS: 6}.get(rt, 0)
                for t in range(7):
                    put(1.0 if t == ty else 0.0)
            # pad to a fixed 6 candidates x 8 dims = 48
            for _ in range(6 - len(cand)):
                for _ in range(8):
                    put(0.0)
        else:
            for _ in range(2 + 6 * 8):
                put(0.0)

        # ---- elite beatability (16): how winnable current-deck elite fights
        # look under the battle net's value head (raw HP-loss value; more
        # negative = worse). Lets meta learn to AVOID elites it can't beat
        # instead of charging into a guaranteed loss. Only meaningful at MAP
        # decision points (when route choice matters), so compute only there.
        if e.phase == e.PHASE_MAP:
            put(predict_elite_beatability(self.battle_policy, e, self.device) / -30.0)
        else:
            put(0.0)

        # ---- phase (24) ----
        phases = ["MAP", "BATTLE", "REST", "SHOP", "REWARD", "EVENT", "CHEST", "BOSS_REWARD"]
        ph_idx = phases.index(e.phase) if e.phase in phases else -1
        put((ph_idx + 1) / 10.0)

        # ---- potions one-hot (25-57): 3 slots x 11 potion types ----
        from .potions import all_potion_ids
        potion_ids = all_potion_ids()
        potion_lut = {pid: i for i, pid in enumerate(potion_ids)}
        for slot in range(3):
            pid = p.potions[slot] if slot < len(p.potions) else None
            if pid in potion_lut:
                vec[idx + potion_lut[pid]] = 1.0
            idx += len(potion_ids)

        # ---- relics one-hot (58-96): all known relic ids ----
        from .relics import RELIC_REGISTRY
        relic_ids = sorted(RELIC_REGISTRY.keys())
        relic_lut = {rid: i for i, rid in enumerate(relic_ids)}
        for r in p.relics:
            rid = getattr(r, "relic_id", None) or getattr(r, "name", None)
            if rid in relic_lut:
                vec[idx + relic_lut[rid]] = 1.0
        idx += len(relic_ids)

        # ---- deck composition one-hot (97-129): card id counts ----
        card_ids = e.card_pool
        card_lut = {cid: i for i, cid in enumerate(card_ids)}
        for c in deck:
            cid = getattr(c, "card_id", None) or getattr(c, "id", None)
            if cid in card_lut:
                vec[idx + card_lut[cid]] += 1.0 / 10.0
        idx += len(card_ids)

        # ---- event context (130-137): current event options ----
        if e.event is not None and hasattr(e, "event_options"):
            ev_opts = e.event_options
            put(len(ev_opts) / 6.0)
            for i, opt in enumerate(ev_opts[:5]):
                put(1.0 if i < len(ev_opts) else 0.0)
        else:
            for _ in range(6):
                put(0.0)
        # event name one-hot if present (fixed list from the events module)
        if e.event is not None and hasattr(e, "event_name"):
            from .events import EXORDIUM_EVENTS, CITY_EVENTS, BEYOND_EVENTS, SHRINE_EVENTS
            ev_names = list(EXORDIUM_EVENTS.keys()) + list(CITY_EVENTS.keys()) \
                       + list(BEYOND_EVENTS.keys()) + list(SHRINE_EVENTS.keys())
            ev_lut = {n: i for i, n in enumerate(ev_names)}
            if e.event_name in ev_lut:
                vec[idx + ev_lut[e.event_name]] = 1.0
        idx += 5

        # ---- shop context: item types + prices + card_ids (up to 8 items x 7 dims) ----
        if e.phase == e.PHASE_SHOP:
            shop = e.shop_items
            put(len(shop) / 16.0)
            for i, item in enumerate(shop[:8]):
                if item["type"] == "card":
                    vec[idx] = 1.0  # type flag
                    c = item.get("card")
                    cid = getattr(c, "card_id", None) or getattr(c, "id", None)
                    if cid and cid in card_lut:
                        vec[idx + 1] = (card_lut[cid] + 1) / float(len(card_ids))
                elif item["type"] == "relic":
                    vec[idx + 2] = 1.0
                elif item["type"] == "potion":
                    vec[idx + 3] = 1.0
                elif item["type"] == "purge":
                    vec[idx + 4] = 1.0
                vec[idx + 5] = item["price"] / 300.0
                vec[idx + 6] = 1.0 if item["affordable"] else 0.0
                idx += 7
            for _ in range(8 - min(8, len(shop))):
                idx += 7
        else:
            put(0.0)
            idx += 8 * 7

        # ---- card reward context (3 choices x 10 dims): candidate card features ----
        if e.phase == e.PHASE_REWARD and hasattr(e, "card_rewards"):
            for c in e.card_rewards[:3]:
                vec[idx] = 1.0  # present
                cid = getattr(c, "card_id", None) or getattr(c, "id", None)
                if cid and cid in card_lut:
                    vec[idx + 1] = (card_lut[cid] + 1) / float(len(card_ids))
                # type: 0 attack, 1 skill, 2 power
                ct = getattr(c, "type", None)
                ct_val = ct.value if hasattr(ct, "value") else -1
                if ct_val == 0:
                    vec[idx + 2] = 1.0
                elif ct_val == 1:
                    vec[idx + 3] = 1.0
                elif ct_val == 2:
                    vec[idx + 4] = 1.0
                # rarity: 2 common, 3 uncommon, 4 rare
                cr = getattr(c, "rarity", None)
                cr_val = cr.value if hasattr(cr, "value") else -1
                if cr_val == 2 or cr_val == 0:
                    vec[idx + 5] = 1.0
                elif cr_val == 3:
                    vec[idx + 6] = 1.0
                elif cr_val == 4:
                    vec[idx + 7] = 1.0
                vec[idx + 8] = getattr(c, "cost", 1) / 4.0
                vec[idx + 9] = 1.0 if getattr(c, "upgraded", False) else 0.0
                idx += 10
            for _ in range(3 - min(3, len(e.card_rewards))):
                idx += 10
        else:
            idx += 3 * 10

        # ---- boss reward context (compact one-hot over boss relic pool) ----
        # The relic one-hot block above already encodes OWNED relics. Here we
        # encode the 3 CHOICES (a distinct decision) over the small boss-relic
        # pool, so it never overflows the fixed obs_dim.
        boss_pool = getattr(e, "relic_pool_boss", [])
        if e.phase == e.PHASE_BOSS_REWARD and hasattr(e, "boss_relic_choices"):
            boss_lut = {rid: i for i, rid in enumerate(boss_pool)}
            for choice in e.boss_relic_choices[:3]:
                rid = getattr(choice, "relic_id", None) or getattr(choice, "name", None)
                if rid in boss_lut:
                    vec[idx + boss_lut[rid]] = 1.0
                idx += len(boss_pool)
            for _ in range(3 - min(3, len(e.boss_relic_choices))):
                idx += len(boss_pool)
        else:
            idx += len(boss_pool) * 3
        # rest/shop/boss padding handled by vec zeros

        return vec


def make_full_run_env(seed=0, ascension=0, battle_policy=None,
                      battle_n_sims=30, device="cpu"):
    return FullRunGymEnv(seed=seed, ascension=ascension,
                         battle_policy=battle_policy,
                         battle_n_sims=battle_n_sims, device=device)
