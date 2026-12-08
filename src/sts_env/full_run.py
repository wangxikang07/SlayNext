"""Full-run Slay the Spire environment: map, fights, rest, shop, events, rewards.

Drives a complete run from Neow to the final boss with all meta systems:
  - map navigation (route choice)
  - battles (via StsBattleEnv / GameContext)
  - rest sites (heal or smith)
  - shops (buy cards/relics/potions, remove cards)
  - card rewards (pick 1 of 3)
  - potions (use in combat)
  - relics (from elites/bosses/chests/shops/events)
  - events (random encounters with choices)

Action space (flattened): different action sets depending on phase.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

from .card import AbstractCard, CardRarity, CardType
from .dungeon_map import Map, MapNode, RoomType, generate_map
from .player import Player


# room type probability (per act)
ROOM_SHOP = 0.05
ROOM_REST = 0.12
ROOM_EVENT = 0.22
ROOM_ELITE = 0.08


class FullRunEnv:
    """A complete Slay the Spire run with all meta decisions."""

    # phase names
    PHASE_MAP = "MAP"           # choosing next node
    PHASE_BATTLE = "BATTLE"     # in combat
    PHASE_REST = "REST"         # rest site (heal / smith)
    PHASE_SHOP = "SHOP"         # shop (buy / leave)
    PHASE_REWARD = "REWARD"     # card reward (pick 1 of 3)
    PHASE_EVENT = "EVENT"       # event choice
    PHASE_CHEST = "CHEST"       # treasure chest (take relic / skip)
    PHASE_BOSS_REWARD = "BOSS_REWARD"  # boss relic pick
    PHASE_GAME_OVER = "GAME_OVER"

    def __init__(self, seed: Optional[int] = None, ascension: int = 0,
                 card_pool: Optional[List[str]] = None,
                 monster_pool: Optional[List[str]] = None,
                 enemy_scale: float = 1.0):
        self.seed = seed
        self.rng = random.Random(seed)
        self.ascension = ascension
        self.enemy_scale = enemy_scale
        self.act = 1

        # player state
        self.player = Player(max_hp=80)
        self.player.gold = 99
        self.player.relics = []
        self.player.game = None  # set during battle
        self.player.max_hp = 80
        self.player.current_hp = 80

        # starting deck
        self.player.init_deck(["Strike_R"] * 5 + ["Defend_R"] * 4 + ["Bash"])
        self.master_deck = list(self.player.draw_pile)

        # relics
        from .relics import BurningBlood
        self.player.relics.append(BurningBlood(self.player))

        # potions
        self.player.potion_slots = 3
        self.player.potions: List[Optional[str]] = [None] * 3

        # meta
        self.floor = 0
        self.gold = 99
        self.current_map: Optional[Map] = None
        self.current_node: Optional[MapNode] = None
        self.phase = self.PHASE_MAP
        self.battle_env = None  # StsBattleEnv when in combat
        self.event = None
        self.shop_items = []
        self.card_rewards: List[AbstractCard] = []
        self.boss_relic_choices: List = []
        self.gold_gained = 0
        self.monsters_slain = 0
        self.elites_slain = 0
        self.bosses_slain = 0
        self.run_over = False
        self.victory = False
        self.steps = 0
        self.max_steps = 20000
        self.death_cause = None  # set when a run ends in defeat
        self.card_blizz_random = -5  # Real-game rare card pity accumulator
        self.potion_drop_chance = 40  # Real-game potion drop chance baseline (40%)

        # card pools (only cards implemented in cards/ironclad.py)
        self.card_pool = card_pool or [
            # common
            "Strike_R", "Defend_R", "Anger", "Cleave", "SwordBoomerang",
            "PommelStrike", "IronWave", "BodySlam", "Clash", "HeavyBlade",
            "PerfectedStrike", "ShrugItOff", "Clothesline", "Flex", "Havoc",
            "Headbutt", "ThunderClap", "TrueGrit", "TwinStrike", "Warcry",
            "WildStrike", "Armaments",
            # uncommon
            "Uppercut", "Bash", "Inflame", "BattleTrance", "Disarm", "Shockwave",
            "FlameBarrier", "GhostlyArmor", "SecondWind", "FeelNoPain",
            "DarkEmbrace", "Entrench", "SearingBlow", "BloodForBlood",
            "Bloodletting", "BurningPact", "Carnage", "Combust", "Dropkick",
            "DualWield", "Evolve", "FireBreathing", "Hemokinesis",
            "InfernalBlade", "Intimidate", "Metallicize", "PowerThrough",
            "Pummel", "Rage", "Rampage", "RecklessCharge", "Rupture",
            "SeeingRed", "Sentinel", "SeverSoul", "SpotWeakness",
            # rare
            "Bludgeon", "Offering", "DemonForm", "Barricade", "Corruption",
            "Immolate", "Feed", "Berserk", "Brutality", "DoubleTap", "Exhume",
            "FiendFire", "Impervious", "Juggernaut", "LimitBreak", "Reaper",
        ]
        self.potion_pool = [
            "FirePotion", "BlockPotion", "StrengthPotion", "BloodPotion",
            "SwiftPotion", "EnergyPotion", "ExplosivePotion", "PoisonPotion",
            "DexterityPotion", "FearPotion", "WeakenPotion",
        ]
        self.relic_pool_common = [
            "Vajra", "Anchor", "BagOfPreparation", "BagOfMarbles",
            "OddlySmoothStone", "Lantern", "BronzeScales", "BloodVial",
            "Strawberry", "SmilingMask", "PreservedInsect", "Akabeko",
            "Whetstone", "WarPaint",
        ]
        self.relic_pool_uncommon = ["Shuriken", "Kunai", "CentennialPuzzle", "DreamCatcher"]
        self.relic_pool_rare = ["FossilizedHelix", "LizardTail"]
        self.relic_pool_boss = [
            "CoffeeDripper", "Sozu", "Ectoplasm", "PhilosopherStone",
            "RunicPyramid", "BustedCrown", "FusionHammer", "MarkOfPain",
            "PandorasBox", "VelvetChoker", "CursedKey", "Astrolabe",
            "BlackStar", "CallingBell", "EmptyCage",
        ]
        self.relic_pool_shop = ["TheCourier", "MembershipCard", "OrangePellets"]

        # monster pools per act (matching the game's encounter pools)
        self.monster_pool_weak = {
            1: ["LouseNormal", "LouseDefensive", "Cultist", "JawWorm",
                "GremlinFat", "GremlinTsundere", "GremlinThief", "Looter",
                "FungiBeast", "AcidSlime_M", "AcidSlime_S", "SpikeSlime_M",
                "SpikeSlime_S"],
            2: ["SlaverBlue", "SlaverRed", "Looter", "FungiBeast", "Byrd",
                "Mugger", "SnakePlant", "Chosen", "ShelledParasite",
                "SphericGuardian", "Snecko", "Centurion", "Healer"],
            3: ["Darkling", "Exploder", "OrbWalker", "Repulsor", "Spiker",
                "SpireGrowth", "WrithingMass", "Transient", "Maw", "Nemesis"],
        }
        self.elite_pool = {
            1: ["GremlinNob", "Lagavulin"],
            2: ["GremlinLeader", "BookOfStabbing", "SnakePlant"],
            3: ["GiantHead", "Nemesis", "Reptomancer"],
        }
        # Boss pool per act (real bosses, matching the game).
        # Act 1: SlimeBoss / Hexaghost / TheGuardian
        # Act 2: BronzeAutomaton / Champ / TheCollector
        # Act 3: AwakenedOne / Donu / Deca / TimeEater
        # (Act 2/3 bosses are added in later passes; fall back to SlimeBoss for now)
        self.boss_pool = {
            1: ["SlimeBoss", "Hexaghost", "TheGuardian"],
            2: ["BronzeAutomaton", "Champ", "TheCollector"],
            3: ["AwakenedOne", "Donu", "Deca", "TimeEater"],
        }

        # event definitions (id -> list of (option_label, effect_fn))
        self.event_defs = self._init_events()

        self._start_run()

    # =============== run lifecycle ===============
    def _start_run(self) -> None:
        self.floor = 0
        self.act = 1
        self.current_map = generate_map(self.rng.random(), elite_multiplier=1.6 if self.ascension >= 1 else 1.0)
        self.phase = self.PHASE_MAP
        self.run_over = False
        self.victory = False

    def _next_act(self) -> None:
        self.act += 1
        # heal between acts
        if self.ascension >= 5:
            heal_amt = (self.player.max_hp - self.player.current_hp) * 0.75
            self.player.heal(int(heal_amt))
        else:
            self.player.heal(self.player.max_hp)
        self.current_map = generate_map(self.rng.random(), elite_multiplier=1.6 if self.ascension >= 1 else 1.0)
        self.current_node = None
        self.phase = self.PHASE_MAP

    # =============== public API ===============
    def valid_actions(self) -> List[Tuple]:
        """Return list of valid actions for the current phase."""
        if self.phase == self.PHASE_MAP:
            nodes = self._reachable_next_nodes()
            return [("MAP", self.current_map.nodes.index(n), None) for n in nodes]
        elif self.phase == self.PHASE_BATTLE:
            if self.battle_env and self.battle_env.game:
                acts = []
                for action in self.battle_env.game.valid_actions():
                    if action[0] == "END_TURN":
                        acts.append(("BATTLE", "END_TURN", -1))
                    elif action[0] == "POTION":
                        acts.append(("BATTLE", "POTION", action[1], action[2]))
                    else:
                        acts.append(("BATTLE", action[0], action[1]))
                return acts
            return []
        elif self.phase == self.PHASE_REST:
            return [("REST", "heal", None), ("REST", "smith", None)]
        elif self.phase == self.PHASE_SHOP:
            actions = [("SHOP", "leave", None)]
            for i, item in enumerate(self.shop_items):
                if item["affordable"]:
                    actions.append(("SHOP", "buy", i))
            return actions
        elif self.phase == self.PHASE_REWARD:
            acts = [("REWARD", i, None) for i in range(len(self.card_rewards))]
            acts.append(("REWARD", "skip", None))
            return acts
        elif self.phase == self.PHASE_EVENT:
            return [("EVENT", i, None) for i in range(len(self.event_options))]
        elif self.phase == self.PHASE_CHEST:
            return [("CHEST", "take", None), ("CHEST", "skip", None)]
        elif self.phase == self.PHASE_BOSS_REWARD:
            return [("BOSS", i, None) for i in range(len(self.boss_relic_choices))]
        elif self.phase == self.PHASE_GAME_OVER:
            return []
        return []

    def step(self, action: Tuple) -> Tuple[dict, float, bool, dict]:
        """Apply an action, return (info, reward, done, extra).

        Dispatch is by the action's first element (the phase tag), which is
        the same tag that valid_actions() produced for the current phase.
        """
        self.steps += 1
        reward = 0.0
        done = False
        floor_before = self.floor
        tag = action[0]

        if tag == "MAP":
            self._enter_node(action[1])
            if self.floor > floor_before:
                reward = 0.05
        elif tag == "BATTLE":
            # action is ("BATTLE", card_idx, target_idx),
            # ("BATTLE", "END_TURN", -1), or ("BATTLE", "POTION", slot, target)
            if action[1] == "END_TURN":
                self.battle_env.game.end_player_turn()
                reward = self._battle_check()
            elif action[1] == "POTION":
                self.battle_env.game.use_potion(action[2], action[3])
                reward = self._battle_check()
            else:
                self.battle_env.game.apply_action((action[1], action[2]))
                reward = self._battle_check()
        elif tag == "REST":
            reward = self._rest_step(action[1])
        elif tag == "SHOP":
            reward = self._shop_step(action[1], action[2])
        elif tag == "REWARD":
            reward = self._reward_step(action[1])
        elif tag == "EVENT":
            reward = self._event_step(action[1])
        elif tag == "CHEST":
            reward = self._chest_step(action[1])
        elif tag == "BOSS":
            reward = self._boss_reward_step(action[1])

        info = self._get_info()
        done = self.run_over or self.steps >= self.max_steps
        return info, reward, done, {}

    def _get_info(self) -> dict:
        return {
            "phase": self.phase,
            "floor": self.floor,
            "act": self.act,
            "hp": self.player.current_hp,
            "max_hp": self.player.max_hp,
            "gold": self.gold,
            "victory": self.victory,
        }

    # =============== map ===============
    def _reachable_next_nodes(self) -> List[MapNode]:
        if self.current_node is None:
            # start: row 0 nodes
            return [n for n in self.current_map.start_nodes() if n.reachable]
        # current node's children (must be reachable and not taken), de-duped
        # by node index (children lists can repeat the same node).
        seen = set()
        nxt = []
        for ci in self.current_node.children:
            child = self.current_map.nodes[ci]
            if child.reachable and not child.taken and ci not in seen:
                seen.add(ci)
                nxt.append(child)
        return nxt

    def _enter_node(self, node_idx: int) -> None:
        node = self.current_map.nodes[node_idx]
        node.taken = True
        self.current_node = node
        self.floor += 1
        rt = node.room_type
        if rt == RoomType.MONSTER:
            self._start_battle(monster_id=self._pick_monster("monster"))
        elif rt == RoomType.ELITE:
            self._start_battle(monster_id=self._pick_monster("elite"), elite=True)
        elif rt == RoomType.REST:
            self.phase = self.PHASE_REST
        elif rt == RoomType.SHOP:
            self._setup_shop()
        elif rt == RoomType.EVENT:
            self._setup_event()
        elif rt == RoomType.TREASURE:
            self.phase = self.PHASE_CHEST
        elif rt == RoomType.BOSS:
            self._start_battle(monster_id=self._pick_monster("boss"), elite=True, boss=True)
        self.phase_after_node = rt

    def _pick_monster(self, kind: str) -> str:
        pool = self.monster_pool_weak[self.act]
        if kind == "elite":
            pool = self.elite_pool[self.act]
        elif kind == "boss":
            pool = self.boss_pool[self.act]
        return self.rng.choice(pool)

    def _gain_gold(self, amount: int) -> None:
        """Gain gold, applying relic modifiers (e.g. Ectoplasm)."""
        for r in self.player.relics:
            amount = r.on_gain_gold(amount)
        self.gold += amount

    def _spend_gold(self, amount: int) -> int:
        """Spend gold, applying relic modifiers."""
        for r in self.player.relics:
            amount = r.on_spend_gold(amount)
        self.gold = max(0, self.gold - amount)
        return amount

    # =============== battle ===============
    def _start_battle(self, monster_id: str, elite: bool = False, boss: bool = False) -> None:
        from .env import StsBattleEnv
        # build deck from master deck (preserving upgrades and custom stats)
        deck = [c.make_stat_equivalent_copy() for c in self.master_deck]
        self.battle_env = StsBattleEnv(deck, [monster_id], self.ascension, player_max_hp=self.player.max_hp)
        # reset to build the game, then sync run state
        self.battle_env.reset()
        g = self.battle_env.game
        g.player.current_hp = self.player.current_hp
        g.player.max_hp = self.player.max_hp
        g.player.gold = self.gold
        g.player.relics = self.player.relics
        g.player.potions = self.player.potions
        # give the player their actual master deck
        g.player.master_deck = list(self.master_deck)
        g.elite = elite or boss
        # trigger battle-start hooks for player relics
        for r in g.player.relics:
            r.owner = g.player
            if hasattr(r, "at_battle_start"):
                r.at_battle_start()
        # difficulty curriculum: scale enemy HP down so the meta net can
        # achieve early wins (needed to seed positive REINFORCE gradients);
        # ramps back toward 1.0 as the agent gets better.
        if self.enemy_scale < 1.0:
            for m in g.monsters:
                m.max_hp = max(1, int(m.max_hp * self.enemy_scale))
                m.current_hp = min(m.current_hp, m.max_hp)
        self.phase = self.PHASE_BATTLE
        self._battle_kind = {"elite": elite, "boss": boss}

    def _battle_check(self) -> float:
        """Check battle state after an action; transition on terminal."""
        if self.battle_env is None:
            return 0.0
        self.battle_env.game.check_battle_over()
        if self.battle_env.game.is_terminal():
            self._battle_end()
        return 0.0

    def _battle_step(self, action: Tuple) -> float:
        obs, reward, term, trunc, _ = self.battle_env.step(action)
        if self.battle_env.game.is_terminal():
            self._battle_end()
        return reward

    def _battle_end(self) -> None:
        g = self.battle_env.game
        if g.victory:
            hp_before = self.player.current_hp
            self.player.current_hp = g.player.current_hp
            self.player.max_hp = g.player.max_hp
            self.gold = g.player.gold
            # heal from Burning Blood
            for r in self.player.relics:
                if hasattr(r, "on_victory"):
                    r.on_victory(self.player)
            self.monsters_slain += 1
            kind = self._battle_kind
            if kind.get("boss"):
                self.bosses_slain += 1
                self._boss_rewards()
            elif kind.get("elite"):
                self.elites_slain += 1
                self._elite_rewards()
            else:
                self._normal_rewards()
        else:
            self.player.current_hp = g.player.current_hp
            self.run_over = True
            self.victory = False
            self.death_cause = f"battle:{self._battle_kind and ('elite' if self._battle_kind.get('elite') else ('boss' if self._battle_kind.get('boss') else 'monster'))}"
    def _normal_rewards(self) -> None:
        # gold
        gold = self.rng.randint(10, 20)
        self._gain_gold(gold)
        # card reward with pity timer
        self._setup_card_reward(is_elite=False)
        # potion with real-game pity compensation
        if not hasattr(self, "potion_drop_chance"):
            self.potion_drop_chance = 40
        if self.rng.random() * 100 < self.potion_drop_chance:
            self._add_potion()
            self.potion_drop_chance = max(10, self.potion_drop_chance - 10)
        else:
            self.potion_drop_chance = min(90, self.potion_drop_chance + 10)

    def _elite_rewards(self) -> None:
        gold = self.rng.randint(25, 35)
        self._gain_gold(gold)
        relic = self._random_relic("elite")
        if relic:
            self.player.relics.append(relic)
        self._setup_card_reward(is_elite=True)
        if not hasattr(self, "potion_drop_chance"):
            self.potion_drop_chance = 40
        if self.rng.random() * 100 < self.potion_drop_chance:
            self._add_potion()
            self.potion_drop_chance = max(10, self.potion_drop_chance - 10)
        else:
            self.potion_drop_chance = min(90, self.potion_drop_chance + 10)

    def _boss_rewards(self) -> None:
        gold = 100 + self.rng.randint(-5, 5)
        if self.ascension >= 13:
            gold = int(gold * 0.75)
        self._gain_gold(gold)
        # boss relic 3-choose-1
        self.boss_relic_choices = [self._random_relic("boss") for _ in range(3)]
        self.boss_relic_choices = [r for r in self.boss_relic_choices if r]
        self.phase = self.PHASE_BOSS_REWARD

    def _random_relic(self, kind: str):
        from .relics import create_relic
        pool = self.relic_pool_common + self.relic_pool_uncommon + self.relic_pool_rare
        if kind == "elite":
            roll = self.rng.random()
            if roll < 0.5:
                pool = self.relic_pool_common
            elif roll > 0.83:
                pool = self.relic_pool_rare
            else:
                pool = self.relic_pool_uncommon
        elif kind == "boss":
            pool = self.relic_pool_boss
        elif kind == "shop":
            pool = self.relic_pool_shop
        elif kind == "chest":
            roll = self.rng.random()
            if roll < 0.5:
                pool = self.relic_pool_common
            elif roll < 0.85:
                pool = self.relic_pool_uncommon
            else:
                pool = self.relic_pool_rare
        if not pool:
            return None
        # retry a few times: some pool entries may reference unimplemented relics
        for _ in range(5):
            rid = self.rng.choice(pool)
            try:
                return create_relic(rid, self.player)
            except KeyError:
                pool = [r for r in pool if r != rid]
        return None

    def _setup_card_reward(self, is_elite: bool = False) -> None:
        n_cards = 3
        self.card_rewards = []
        if not hasattr(self, "card_blizz_random"):
            self.card_blizz_random = -5

        # Real-game Rare Card Pity Calculation
        base_rare_pct = 10 if is_elite else 3
        rare_threshold = max(1, base_rare_pct + self.card_blizz_random)

        # Act upgrade chance: Act 1 = 0%, Act 2 = 25%, Act 3 = 50%
        upgrade_chance = 0.0 if self.act <= 1 else (0.25 if self.act == 2 else 0.50)

        rolled_rare = False
        for _ in range(n_cards):
            roll = self.rng.random() * 100
            if roll < rare_threshold:
                rarity = CardRarity.RARE
                rolled_rare = True
            elif roll < 40:
                rarity = CardRarity.UNCOMMON
            else:
                rarity = CardRarity.COMMON

            pool = [c for c in self.card_pool if c in self._cards_by_rarity(rarity)]
            if pool:
                cid = self.rng.choice(pool)
                card = self._make_card(cid)
                if self.rng.random() < upgrade_chance:
                    card.upgrade()
                self.card_rewards.append(card)

        # Update Pity Timer
        if rolled_rare:
            self.card_blizz_random = -5
        else:
            self.card_blizz_random += (2 if is_elite else 1)

        self.phase = self.PHASE_REWARD

    def _cards_by_rarity(self, rarity: CardRarity) -> List[str]:
        # map known cards to rarity (mirrors the game's card pool)
        mapping = {
            CardRarity.COMMON: ["Anger", "Cleave", "SwordBoomerang", "PommelStrike",
                                "IronWave", "BodySlam", "Clash", "HeavyBlade",
                                "PerfectedStrike", "ShrugItOff", "Clothesline",
                                "Flex", "Havoc", "Headbutt", "ThunderClap",
                                "TrueGrit", "TwinStrike", "Warcry", "WildStrike",
                                "Armaments"],
            CardRarity.UNCOMMON: ["Uppercut", "Bash", "Inflame", "BattleTrance",
                                  "Disarm", "Shockwave", "FlameBarrier",
                                  "GhostlyArmor", "SecondWind", "FeelNoPain",
                                  "DarkEmbrace", "Entrench", "SearingBlow",
                                  "BloodForBlood", "Bloodletting", "BurningPact",
                                  "Carnage", "Combust", "Dropkick", "DualWield",
                                  "Evolve", "FireBreathing", "Hemokinesis",
                                  "InfernalBlade", "Intimidate", "Metallicize",
                                  "PowerThrough", "Pummel", "Rage", "Rampage",
                                  "RecklessCharge", "Rupture", "SeeingRed",
                                  "Sentinel", "SeverSoul", "SpotWeakness"],
            CardRarity.RARE: ["Bludgeon", "Offering", "DemonForm", "Barricade",
                              "Corruption", "Immolate", "Feed", "Berserk",
                              "Brutality", "DoubleTap", "Exhume", "FiendFire",
                              "Impervious", "Juggernaut", "LimitBreak", "Reaper"],
        }
        return mapping.get(rarity, [])

    def _make_card(self, cid: str) -> AbstractCard:
        from .cards.ironclad import create_card
        return create_card(cid)

    def _setup_next_phase_after_reward(self) -> bool:
        """After card reward picked, return to map or continue."""
        self.phase = self.PHASE_MAP
        return True

    def _reward_step(self, idx: int | str) -> float:
        if idx == "skip":
            self.phase = self.PHASE_MAP
            return 0.0
        if isinstance(idx, int) and 0 <= idx < len(self.card_rewards):
            self.master_deck.append(self.card_rewards[idx])
        self.phase = self.PHASE_MAP
        return 0.0

    def _add_potion(self) -> None:
        slot = self._empty_potion_slot()
        if slot is not None:
            self.player.potions[slot] = self.rng.choice(self.potion_pool)

    def _empty_potion_slot(self) -> Optional[int]:
        for i in range(3):
            if self.player.potions[i] is None:
                return i
        return None

    # =============== rest ===============
    def _rest_step(self, choice: str) -> float:
        if choice == "heal":
            heal = int(self.player.max_hp * 0.3)
            self.player.heal(heal)
        elif choice == "smith":
            # upgrade a random upgradable card, prioritizing non-starter core cards
            core_upgradable = [c for c in self.master_deck if not c.upgraded and
                               getattr(c, "card_id", getattr(c, "id", "")) not in ("Strike_R", "Defend_R")]
            if core_upgradable:
                self.rng.choice(core_upgradable).upgrade()
            else:
                upgradable = [c for c in self.master_deck if not c.upgraded]
                if upgradable:
                    self.rng.choice(upgradable).upgrade()
        self.phase = self.PHASE_MAP
        return 0.0

    # =============== shop ===============
    def _setup_shop(self) -> None:
        self.shop_items = []
        # 5 colored cards (1 on sale)
        cards = []
        for _ in range(5):
            roll = self.rng.random()
            if roll < 0.5:
                rarity = CardRarity.COMMON
            elif roll < 0.85:
                rarity = CardRarity.UNCOMMON
            else:
                rarity = CardRarity.RARE
            pool = self._cards_by_rarity(rarity)
            if pool:
                cid = self.rng.choice(pool)
                cards.append(self._make_card(cid))
        if cards:
            sale = self.rng.randint(0, len(cards) - 1)
        for i, c in enumerate(cards):
            price_map = {CardRarity.COMMON: 50, CardRarity.UNCOMMON: 75, CardRarity.RARE: 150}
            base = price_map.get(c.rarity, 50)
            price = int(base * self.rng.uniform(0.9, 1.1))
            if i == sale:
                price //= 2
            self.shop_items.append({"type": "card", "card": c, "price": price,
                                    "affordable": self.gold >= price})
        # 3 relics
        for _ in range(3):
            r = self._random_relic("shop" if _ == 2 else "random")
            price = 150 if _ == 2 else {CardRarity.COMMON: 150, CardRarity.UNCOMMON: 250, CardRarity.RARE: 300}.get(
                getattr(r, "rarity", None) or CardRarity.COMMON, 150)
            self.shop_items.append({"type": "relic", "relic": r, "price": int(price * self.rng.uniform(0.95, 1.05)),
                                    "affordable": self.gold >= int(price * 0.95)})
        # 3 potions
        for _ in range(3):
            pid = self.rng.choice(self.potion_pool)
            price = 50 if pid in ["FirePotion", "BlockPotion", "StrengthPotion", "BloodPotion"] else 75
            self.shop_items.append({"type": "potion", "potion": pid, "price": int(price * self.rng.uniform(0.95, 1.05)),
                                    "affordable": self.gold >= int(price * 0.95)})
        # purge service
        self.shop_items.append({"type": "purge", "price": 75, "affordable": self.gold >= 75})
        self.phase = self.PHASE_SHOP

    def _shop_step(self, action: str, idx: Optional[int]) -> float:
        if action == "leave":
            self.phase = self.PHASE_MAP
            return 0.0
        if idx is not None and idx < len(self.shop_items):
            item = self.shop_items[idx]
            if not item["affordable"]:
                return 0.0
            self._spend_gold(item["price"])
            if item["type"] == "card":
                self.master_deck.append(item["card"])
            elif item["type"] == "relic":
                self.player.relics.append(item["relic"])
            elif item["type"] == "potion":
                slot = self._empty_potion_slot()
                if slot is not None:
                    self.player.potions[slot] = item["potion"]
            elif item["type"] == "purge":
                # remove a random card (or pick)
                if self.master_deck:
                    self.master_deck.pop(0)
            self.shop_items[idx]["affordable"] = False
            self._refresh_shop_affordability()
        return 0.0

    def _refresh_shop_affordability(self) -> None:
        for item in self.shop_items:
            if item["type"] == "purge":
                item["affordable"] = self.gold >= 75
            else:
                item["affordable"] = self.gold >= item["price"]

    # =============== chest ===============
    def _chest_step(self, choice: str) -> float:
        if choice == "take":
            relic = self._random_relic("chest")
            if relic:
                self.player.relics.append(relic)
            # maybe gold
            if self.rng.random() < 0.5:
                self._gain_gold(25)
        self.phase = self.PHASE_MAP
        return 0.0

    # =============== boss reward ===============
    def _boss_reward_step(self, idx: int) -> float:
        if 0 <= idx < len(self.boss_relic_choices):
            self.player.relics.append(self.boss_relic_choices[idx])
        # if last act, victory
        if self.act >= 3:
            self.run_over = True
            self.victory = True
        else:
            self._next_act()
        return 1.0 if self.victory else 0.0

    # =============== events ===============
    def _init_events(self) -> dict:
        # Legacy dict form kept for compatibility; actual events come from
        # the events module (per-act pools) via _setup_event.
        from .events import EXORDIUM_EVENTS, CITY_EVENTS, BEYOND_EVENTS, SHRINE_EVENTS
        return {}

    def _setup_event(self) -> None:
        # pick a random event from the current act's pool (shrines can appear
        # anywhere; act-specific events come from that act's pool)
        from .events import EXORDIUM_EVENTS, CITY_EVENTS, BEYOND_EVENTS, SHRINE_EVENTS
        act_pool = {1: EXORDIUM_EVENTS, 2: CITY_EVENTS, 3: BEYOND_EVENTS}
        pool = dict(SHRINE_EVENTS)
        pool.update(act_pool.get(self.act, EXORDIUM_EVENTS))
        event_name = self.rng.choice(list(pool.keys()))
        ev = pool[event_name]
        self.event = ev
        self.event_name = event_name
        self.event_options = ev.options
        self.phase = self.PHASE_EVENT

    def _event_step(self, idx: int) -> float:
        if self.event is None or idx >= len(self.event.options):
            self.phase = self.PHASE_MAP
            return 0.0
        # apply the chosen effect function (from the events module GameEvent)
        effect = self.event.effects[idx]
        effect(self)
        # an event that drained HP to 0 kills the run
        if self.player.current_hp <= 0:
            self.run_over = True
            self.victory = False
            self.death_cause = f"event:{self.event_name}"
        self.phase = self.PHASE_MAP
        return 0.0

    # =============== terminal ===============
    @property
    def done(self) -> bool:
        return self.run_over

    def reset(self) -> None:
        self.__init__(seed=self.seed, ascension=self.ascension)
