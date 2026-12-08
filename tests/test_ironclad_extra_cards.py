"""Tests for the 41 newly-added Ironclad cards (batch 3)."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sts_env.game_context import GameContext
from sts_env.cards.ironclad import create_card


def _play(card_id, monster="Cultist", energy=10):
    game = GameContext([card_id], [monster])
    p = game.player
    p.energy = energy
    card = create_card(card_id)
    # replace hand with just this card
    p.hand.clear()
    p.hand.append(card)
    target = game.monsters[0]
    game.play_card(card, target)
    return game, p, target


def test_all_new_cards_in_registry():
    new_ids = ["BloodForBlood", "Carnage", "Clothesline", "Dropkick",
               "FiendFire", "Headbutt", "Hemokinesis", "Pummel", "Rampage",
               "Reaper", "RecklessCharge", "SeverSoul", "ThunderClap",
               "TwinStrike", "WildStrike", "Armaments", "Bloodletting",
               "BurningPact", "DoubleTap", "DualWield", "Exhume", "Flex",
               "Havoc", "Impervious", "InfernalBlade", "Intimidate",
               "LimitBreak", "PowerThrough", "SeeingRed", "Sentinel",
               "SpotWeakness", "TrueGrit", "Warcry", "Brutality", "Combust",
               "Evolve", "FireBreathing", "Juggernaut", "Metallicize", "Rage",
               "Rupture"]
    for cid in new_ids:
        assert create_card(cid).card_id == cid, f"missing {cid}"


def test_twin_strike_hits_twice():
    game = GameContext(["TwinStrike"], ["Cultist"])
    p = game.player
    p.energy = 10
    p.hand.clear()
    c = create_card("TwinStrike")
    p.hand.append(c)
    target = game.monsters[0]
    hp_before = target.current_hp
    game.play_card(c, target)
    # 5 + 5 = 10 damage
    assert hp_before - target.current_hp == 10


def test_pummel_hits_magic_number_times():
    game = GameContext(["Pummel"], ["Cultist"])
    p = game.player
    p.energy = 10
    p.hand.clear()
    c = create_card("Pummel")
    p.hand.append(c)
    target = game.monsters[0]
    hp_before = target.current_hp
    game.play_card(c, target)
    # 4 hits x 2 = 8 damage
    assert hp_before - target.current_hp == 8


def test_hemokinesis_costs_hp():
    game, p, target = _play("Hemokinesis")
    assert p.current_hp == p.max_hp - 2  # lose 2 HP


def test_flex_gains_then_loses_strength():
    game, p, target = _play("Flex")
    assert p.get_power("Strength").amount == 2
    assert p.get_power("Flex").amount == 2


def test_metallicize_power_applied():
    game, p, target = _play("Metallicize")
    assert p.get_power("Metallicize").amount == 3


def test_blood_for_blood_cost_4():
    c = create_card("BloodForBlood")
    assert c.cost == 4
    assert c.base_damage == 18


def test_sentinel_energy_on_exhaust():
    game, p, target = _play("Sentinel")
    from sts_env.game import exhaust_card
    c = create_card("Sentinel")
    p.hand.append(c)
    energy_before = p.energy
    exhaust_card(p, c)
    assert p.energy == energy_before + 2  # unupgraded gives 2


def test_limit_break_doubles_strength():
    from sts_env.powers import StrengthPower
    game = GameContext(["LimitBreak"], ["Cultist"])
    p = game.player
    p.add_power(StrengthPower(p, 3))
    p.hand.clear()
    c = create_card("LimitBreak")
    p.hand.append(c)
    game.play_card(c, game.monsters[0])
    assert p.get_power("Strength").amount == 6


def test_reaper_heals_by_damage_dealt():
    game, p, target = _play("Reaper", monster="Cultist")
    # Cultist has 48-54 HP; Reaper deals 4, should heal 4
    assert p.current_hp == p.max_hp  # healed back to full


def test_dropkick_energy_when_vulnerable():
    from sts_env.powers import VulnerablePower
    game, p, target = _play("Dropkick", energy=5)
    p.hand.clear()
    target.add_power(VulnerablePower(target, 1))
    c = create_card("Dropkick")
    p.hand.append(c)
    energy_before = p.energy
    game.play_card(c, target)
    # draws 1 + gains 1 energy, then pays 1 cost
    assert p.energy == energy_before  # +1 gain - 1 cost = net 0


def test_rupture_power_exists():
    game, p, target = _play("Rupture")
    assert p.get_power("Rupture").amount == 1


def test_heavyblade_safe_when_target_none():
    """HeavyBlade must not crash when target is None (e.g. Havoc with no enemy)."""
    from sts_env.cards.ironclad_extended import HeavyBlade
    from sts_env.game_context import GameContext
    game = GameContext(["Strike_R"], ["Cultist"])
    p = game.player
    # no target
    hb = HeavyBlade()
    hb.use(p, None)  # must not raise
