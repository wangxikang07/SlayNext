"""AbstractMonster — intent system, move history, turn flow. Mirrors decompiled source."""
from __future__ import annotations

import random
from enum import Enum
from typing import List, Optional

from .creature import Creature
from .damage_info import DamageInfo


class Intent(Enum):
    ATTACK = 0
    ATTACK_BUFF = 1
    ATTACK_DEBUFF = 2
    ATTACK_DEFEND = 3
    BUFF = 4
    DEBUFF = 5
    STRONG_DEBUFF = 6
    DEBUG = 7
    DEFEND = 8
    DEFEND_DEBUFF = 9
    DEFEND_BUFF = 10
    ESCAPE = 11
    MAGIC = 12
    NONE = 13
    SLEEP = 14
    STUN = 15
    UNKNOWN = 16


class EnemyMoveInfo:
    def __init__(self, next_move: int, intent: Intent, base_damage: int,
                 multiplier: int = 0, is_multi_damage: bool = False):
        self.next_move = next_move
        self.intent = intent
        self.base_damage = base_damage
        self.multiplier = multiplier
        self.is_multi_damage = is_multi_damage


class AbstractMonster(Creature):
    monster_id = ""
    name = ""
    is_boss = False
    is_elite = False

    def __init__(self, max_hp: int, is_player: bool = False):
        super().__init__(max_hp, is_player)
        self.move_history: List[int] = []
        self.next_move: int = -1
        self.move: Optional[EnemyMoveInfo] = None
        self.intent: Intent = Intent.DEBUG
        self.intent_dmg = -1
        self.intent_base_dmg = -1
        self.intent_multi_amt = 0
        self.is_multi_dmg = False
        self.first_move = True
        self.used_first_move = False
        self.move_name = ""
        self.attacks: List[DamageInfo] = []
        self.game = None  # set by GameContext

    # ---- move history helpers ----
    def last_move(self, move: int) -> bool:
        return bool(self.move_history) and self.move_history[-1] == move

    def last_move_before(self, move: int) -> bool:
        return len(self.move_history) >= 2 and self.move_history[-2] == move

    def last_two_moves(self, move: int) -> bool:
        return (len(self.move_history) >= 2
                and self.move_history[-1] == move
                and self.move_history[-2] == move)

    def set_move(self, next_move: int, intent: Intent, base_damage: int = -1,
                 multiplier: int = 0, is_multi_damage: bool = False) -> None:
        if next_move != -1:
            self.move_history.append(next_move)
        self.move = EnemyMoveInfo(next_move, intent, base_damage, multiplier, is_multi_damage)

    def roll_move(self) -> None:
        self.get_move(random.randint(0, 99))

    def create_intent(self) -> None:
        if self.move is None:
            return
        self.intent = self.move.intent
        self.next_move = self.move.next_move
        self.intent_base_dmg = self.move.base_damage
        if self.move.base_damage > -1:
            self.calculate_damage(self.intent_base_dmg)
            if self.move.is_multi_damage:
                self.intent_multi_amt = self.move.multiplier
                self.is_multi_dmg = True
            else:
                self.intent_multi_amt = -1
                self.is_multi_dmg = False
        self.update_intent_damage()

    def update_intent_damage(self) -> None:
        pass

    def calculate_damage(self, dmg: int) -> None:
        """Monster-side damage with powers/vulnerable, mirrors calculateDamage()."""
        from .damage_info import DamageType
        tmp = float(dmg)
        for p in self.powers:
            tmp = p.at_damage_give(tmp, DamageType.NORMAL)
        player = self.game.player if self.game else None
        if player is not None:
            for p in player.powers:
                tmp = p.at_damage_receive(tmp, DamageType.NORMAL)
            if player.stance is not None:
                tmp = player.stance.at_damage_receive(tmp, DamageType.NORMAL)
        for p in self.powers:
            tmp = p.at_damage_final_give(tmp, DamageType.NORMAL)
        tmp = max(0.0, tmp)
        self.intent_dmg = int(tmp)

    def get_move(self, num: int) -> None:
        raise NotImplementedError

    def take_turn(self) -> None:
        raise NotImplementedError

    def init(self) -> None:
        self.roll_move()
        self.create_intent()

    def apply_start_of_turn(self) -> None:
        """Monster clears block and applies start-of-turn powers."""
        if not self.has_power("Barricade"):
            self.lose_block(999)
        for p in self.powers:
            p.at_start_of_turn()

    def apply_end_of_turn_powers(self) -> None:
        for p in list(self.powers):
            p.at_end_of_turn(False)
        for p in list(self.powers):
            p.at_end_of_round()

    def die(self):
        super().die()

    def use_pre_battle_action(self) -> None:
        pass
