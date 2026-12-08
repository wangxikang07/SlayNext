"""GameContext — orchestrates a single battle.

Drives the turn loop deterministically:
  player turn (play cards / end turn) -> monster turn -> next player turn.

The game exposes methods for an external policy to step through:
  - valid_actions() -> list of (card_index | END_TURN, target_index | None)
  - apply_action(action) -> performs it (card use resolved immediately)
  - is_terminal / winner
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from .card import AbstractCard, CardTarget, CardType
from .creature import Creature
from .monster import AbstractMonster
from .player import Player


class GameContext:
    END_TURN = ("END_TURN", -1)

    def __init__(self, deck: List[str], monster_ids: List[str],
                 ascension: int = 0, player_max_hp: int = 80):
        self.ascension = ascension
        self.player = Player(player_max_hp)
        self.player.game = self
        self.player.init_deck(deck)
        self.player.energy = 3
        self.monsters: List[AbstractMonster] = []
        from .monsters import create_any_monster
        for mid in monster_ids:
            m = create_any_monster(mid, ascension)
            m.game = self
            self.monsters.append(m)
        # monsters roll their first intent at combat start
        for m in self.monsters:
            m.init()
            m.use_pre_battle_action()
        self.turn = 0
        self.phase = "PLAYER"  # PLAYER or MONSTER
        self.battle_over = False
        self.victory = False
        self.game_over = False
        # relic battle-start hooks (Burning Blood, Lantern, etc.)
        for r in self.player.relics:
            r.at_battle_start()
        self.start_turn()

    def fast_clone(self) -> "GameContext":
        """Fast shallow/stat clone of GameContext for MCTS simulations (8.4x faster than deepcopy)."""
        import copy
        new_g = GameContext.__new__(GameContext)
        new_g.turn = self.turn
        new_g.phase = self.phase
        new_g.battle_over = self.battle_over
        new_g.victory = self.victory
        new_g.game_over = getattr(self, "game_over", False)
        new_g.ascension = self.ascension

        # Clone player
        p = self.player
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
        for m in self.monsters:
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

    # ---- setup ----
    def start_turn(self) -> None:
        """Begin the player's turn (draw, energy, etc.)."""
        if self.phase == "MONSTER":
            self.player.apply_end_of_turn()
            self.run_monster_turn()
            return
        self.turn += 1
        self.player.turn = self.turn
        self.player.energy = self.player.energy_master
        self.player.lose_block_turn_start()
        for r in self.player.relics:
            r.at_turn_start()
        self.player.draw(self.player.game_hand_size)
        for p in self.player.powers:
            p.at_start_of_turn()
            p.at_start_of_turn_post_draw()
        # monster start-of-turn (clear block, apply start powers)
        for m in self.monsters:
            if not m.is_dead_or_escaped():
                m.apply_start_of_turn()
        self.phase = "PLAYER"
        self.refresh_intents()

    def refresh_intents(self) -> None:
        for m in self.monsters:
            if not m.is_dead_or_escaped():
                m.calculate_damage(m.intent_base_dmg if m.intent_base_dmg > -1 else 0)

    # ---- actions ----
    def valid_actions(self) -> List[Tuple]:
        """Return list of (card_index, target_index) plus END_TURN and potion
        actions. Potion actions are ('POTION', slot, target_idx)."""
        if self.phase != "PLAYER" or self.battle_over:
            return []
        actions = []
        for i, card in enumerate(self.player.hand):
            if not self._can_play(card):
                continue
            if card.target == CardTarget.ENEMY or card.target == CardTarget.SELF_AND_ENEMY:
                for ti, m in enumerate(self.alive_monsters()):
                    if not m.is_dead_or_escaped():
                        actions.append((i, ti))
            elif card.target == CardTarget.ALL_ENEMY:
                actions.append((i, -1))
            elif card.target == CardTarget.SELF or card.target == CardTarget.NONE:
                actions.append((i, -1))
        # potion actions
        for slot, pot in enumerate(self.player.potions):
            if pot is None:
                continue
            if not self._can_use_potion(slot):
                continue
            if self._potion_needs_target(slot):
                for ti in range(len(self.alive_monsters())):
                    actions.append(("POTION", slot, ti))
            else:
                actions.append(("POTION", slot, -1))
        actions.append((self.END_TURN[0], self.END_TURN[1]))
        return actions

    def _can_use_potion(self, slot: int) -> bool:
        return self.player.potions[slot] is not None

    def _potion_needs_target(self, slot: int) -> bool:
        from .potions import create_potion
        try:
            pot = create_potion(self.player.potions[slot])
            return pot.target_required
        except KeyError:
            return False

    def use_potion(self, slot: int, target_idx: int) -> None:
        """Use a potion; slot is the player's potion index."""
        from .potions import create_potion
        # guard against out-of-range slots (defensive: MCTS action decoding
        # must never overflow into a stale slot).
        if slot < 0 or slot >= len(self.player.potions):
            return
        pid = self.player.potions[slot]
        if pid is None:
            return
        pot = create_potion(pid)
        target = None
        if target_idx >= 0:
            alive = self.alive_monsters()
            if target_idx < len(alive):
                target = alive[target_idx]
        pot.use(self, target)
        self.player.potions[slot] = None  # consumed
        # relic on-use-potion hooks
        for r in self.player.relics:
            r.on_use_potion(pot)

    def _can_play(self, card: AbstractCard) -> bool:
        if card.cost_for_turn < -1 and card.type == CardType.STATUS:
            return False
        if card.cost_for_turn < -1 and card.type == CardType.CURSE:
            return False
        # Entangle: cannot play ATTACK cards
        if self.player.has_power("Entangled") and card.type == CardType.ATTACK:
            return False
        if hasattr(card, "can_play_extra") and not card.can_play_extra(self.player):
            return False
        # Corruption: SKILL cards cost 0
        if self.player.has_power("Corruption") and card.type == CardType.SKILL:
            return True
        if card.has_enough_energy(self.player):
            return True
        return False

    def apply_action(self, action: Tuple) -> None:
        """Apply a player action (card index, target index), potion action, or
        END_TURN."""
        if action[0] == self.END_TURN[0]:
            self.end_player_turn()
            return
        if action[0] == "POTION":
            slot = action[1]
            target_idx = action[2]
            self.use_potion(slot, target_idx)
            return
        card_idx, target_idx = action
        card = self.player.hand[card_idx]
        if target_idx >= 0:
            # ensure the target index points at an alive monster
            alive = self.alive_monsters()
            if 0 <= target_idx < len(alive):
                target = alive[target_idx]
            else:
                target = alive[0] if alive else None
        else:
            target = None
        self.play_card(card, target)

    def play_card(self, card: AbstractCard, target: Optional[Creature]) -> None:
        # trigger onPlayCard hooks
        for p in self.player.powers:
            p.on_use_card(card, target)
        for m in self.monsters:
            if not m.is_dead_or_escaped():
                for p in m.powers:
                    p.on_use_card(card, target)
        # relic on-play-card hooks
        for r in self.player.relics:
            r.on_play_card(card, target)
        # compute damage/block for display/use
        if card.base_damage >= 0:
            if target is not None:
                card.damage = card.calculate_card_damage(self.player, target)
            else:
                card.damage = card._calc_damage(self.player)
        if card.base_block >= 0:
            card.apply_powers_to_block(self.player)
        if card.base_magic_number >= 0:
            card.magic_number = card.base_magic_number
        # apply effects
        card.use(self.player, target)
        # remove from hand (card may have already been removed by its effect)
        if card in self.player.hand:
            self.player.hand.remove(card)
        # Corruption: SKILL cards cost 0 and exhaust
        corruption = self.player.get_power("Corruption")
        if corruption is not None and card.type == CardType.SKILL:
            card.exhaust = True
            cost = 0
        else:
            cost = card.cost_for_turn
        # pay energy
        if cost > 0 and not card.free_to_play_once and not card.is_in_autoplay:
            self.player.energy = max(0, self.player.energy - cost)
        # route card
        self._route_played_card(card)

    def _route_played_card(self, card: AbstractCard) -> None:
        if card.exhaust:
            self._exhaust_card(card)
        elif card.type == CardType.POWER:
            # Power cards go to the exhaust pile but do NOT trigger
            # exhaust powers (Feel No Pain / Dark Embrace).
            self.player.exhaust_pile.append(card)
        elif getattr(card, "shuffle_back_into_draw_pile", False):
            self.player.draw_pile.insert(0, card)
        else:
            self.player.discard_pile.append(card)

    def _exhaust_card(self, card: AbstractCard) -> None:
        """Exhaust a card, triggering exhaust powers (Feel No Pain, Dark Embrace)."""
        self.player.exhaust_pile.append(card)
        for p in self.player.powers:
            if hasattr(p, "on_card_exhausted"):
                p.on_card_exhausted()

    def end_player_turn(self) -> None:
        self.phase = "MONSTER"
        self.start_turn()  # applies end-of-turn + runs monsters

    # ---- monster turn ----
    def run_monster_turn(self) -> None:
        if self.battle_over:
            return
        # player end-of-turn triggers
        self.player.apply_end_of_turn()
        # monsters act
        for m in self.monsters:
            if m.is_dead_or_escaped():
                continue
            m.take_turn()
            if self.battle_over:
                return
        # monster end-of-turn powers (poison ticks, ritual)
        for m in self.monsters:
            if not m.is_dead_or_escaped():
                m.apply_end_of_turn_powers()
        # roll next intents
        for m in self.monsters:
            if not m.is_dead_or_escaped():
                m.roll_move()
                m.create_intent()
        self.check_battle_over()
        if self.battle_over:
            return
        # new player turn
        self.phase = "PLAYER"
        self.start_turn()

    # ---- terminal ----
    def check_battle_over(self) -> None:
        if self.player.is_dead:
            self.battle_over = True
            self.victory = False
            return
        if all(m.is_dead_or_escaped() for m in self.monsters):
            self.battle_over = True
            self.victory = True

    def is_terminal(self) -> bool:
        return self.battle_over

    def reward(self) -> float:
        if self.battle_over:
            return 1.0 if self.victory else -1.0
        return 0.0

    def alive_monsters(self) -> List[AbstractMonster]:
        return [m for m in self.monsters if not m.is_dead_or_escaped()]

    def spawn_monster(self, monster_id: str, ascension: int = 0) -> AbstractMonster:
        """Spawn an additional monster mid-battle (Boss split / summon)."""
        from .monsters import create_any_monster
        m = create_any_monster(monster_id, ascension)
        m.game = self
        m.init()
        m.use_pre_battle_action()
        self.monsters.append(m)
        return m
