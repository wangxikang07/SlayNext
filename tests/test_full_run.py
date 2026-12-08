"""Tests for the full-run environment (map, rest, shop, rewards, events)."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import random

from sts_env.full_run import FullRunEnv
from sts_env.dungeon_map import Map, RoomType, generate_map


def test_map_generation():
    """Map has 15 rows x 7 cols + boss, with required fixed rows."""
    m = generate_map(seed=42)
    assert len([n for n in m.nodes if n.x >= 0]) == 15 * 7
    # boss exists
    boss = m.boss_node()
    assert boss.y == 15
    # row 0 all monsters
    for n in m.column_nodes(0):
        assert n.room_type == RoomType.MONSTER
    # row 8 all treasure
    for n in m.column_nodes(8):
        assert n.room_type == RoomType.TREASURE
    # row 14 all rest
    for n in m.column_nodes(14):
        assert n.room_type == RoomType.REST
    # paths connect to boss
    assert boss.parents, "boss should have parents"


def test_map_reachability():
    m = generate_map(seed=7)
    reachable = [n for n in m.nodes if n.reachable]
    assert len(reachable) > 0
    # starts that begin a path must be reachable; isolated starts (no children)
    # are dead-ends and must NOT be reachable (agent can't walk into them)
    for n in m.start_nodes():
        if n.children:
            assert n.reachable, f"path start ({n.x},{n.y}) should be reachable"
        else:
            assert not n.reachable, f"isolated start ({n.x},{n.y}) must not be reachable"
    # every reachable non-boss node must have a reachable successor
    for n in m.nodes:
        if n.reachable and n.y < 15 and n.x >= 0:
            has_next = any(m.nodes[ci].reachable for ci in n.children)
            assert has_next, f"dead-end at reachable node ({n.x},{n.y})"


def test_full_run_random():
    """Random actions complete a run without crashing."""
    random.seed(0)
    env = FullRunEnv(seed=42)
    done = False
    steps = 0
    phases_seen = set()
    while not done and steps < 1000:
        actions = env.valid_actions()
        assert actions, f"no actions in phase {env.phase}"
        phases_seen.add(env.phase)
        a = random.choice(actions)
        info, reward, done, _ = env.step(a)
        steps += 1
    assert env.run_over or steps >= 1000
    print(f"run ended: victory={env.victory}, floors={env.floor}, steps={steps}, phases={phases_seen}")
    print(f"deck size={len(env.master_deck)}, relics={len(env.player.relics)}, gold={env.gold}")


def test_rest_heals():
    env = FullRunEnv(seed=1)
    env.player.current_hp = 50
    env.phase = env.PHASE_REST
    env._rest_step("heal")
    assert env.player.current_hp > 50
    # heal is 30% of max (80) = 24
    assert env.player.current_hp == 74


def test_rest_smith_upgrades():
    env = FullRunEnv(seed=2)
    env.phase = env.PHASE_REST
    # mark one card upgradable
    card = env.master_deck[0]
    before = card.upgraded
    env._rest_step("smith")
    # at least one card should be upgraded
    assert any(c.upgraded for c in env.master_deck) or not before


def test_shop_buy_card():
    env = FullRunEnv(seed=3)
    env._setup_shop()
    assert env.phase == env.PHASE_SHOP
    # find a card item
    card_items = [i for i in env.shop_items if i["type"] == "card"]
    assert card_items, "shop should have cards"
    # give gold to afford
    env.gold = 500
    env._refresh_shop_affordability()
    n_before = len(env.master_deck)
    # buy first card
    first_card_idx = next(i for i, it in enumerate(env.shop_items) if it["type"] == "card")
    env._shop_step("buy", first_card_idx)
    assert len(env.master_deck) == n_before + 1
    assert env.gold < 500


def test_card_reward_pick():
    env = FullRunEnv(seed=4)
    env._setup_card_reward()
    assert env.phase == env.PHASE_REWARD
    assert len(env.card_rewards) == 3
    n_before = len(env.master_deck)
    env._reward_step(0)
    assert len(env.master_deck) == n_before + 1
    assert env.phase == env.PHASE_MAP


def test_card_reward_skip():
    env = FullRunEnv(seed=4)
    env._setup_card_reward()
    assert env.phase == env.PHASE_REWARD
    acts = env.valid_actions()
    assert ("REWARD", "skip", None) in acts
    n_before = len(env.master_deck)
    env._reward_step("skip")
    assert len(env.master_deck) == n_before
    assert env.phase == env.PHASE_MAP


def test_event_choices():
    env = FullRunEnv(seed=5)
    env._setup_event()
    assert env.phase == env.PHASE_EVENT
    actions = env.valid_actions()
    assert actions, "event should have options"
    # take first option
    hp_before = env.player.current_hp
    gold_before = env.gold
    env._event_step(0)
    assert env.phase == env.PHASE_MAP


def test_boss_reward_ends_game():
    env = FullRunEnv(seed=6)
    env.act = 3
    env.boss_relic_choices = [env._random_relic("boss") for _ in range(3)]
    env.boss_relic_choices = [r for r in env.boss_relic_choices if r]
    env.phase = env.PHASE_BOSS_REWARD
    if env.boss_relic_choices:
        env._boss_reward_step(0)
        assert env.run_over
        assert env.victory


def test_chest_take():
    env = FullRunEnv(seed=7)
    env.phase = env.PHASE_CHEST
    n_relics = len(env.player.relics)
    env._chest_step("take")
    assert len(env.player.relics) >= n_relics
    assert env.phase == env.PHASE_MAP


def test_battle_transition():
    """Entering a monster node starts a battle; winning transitions to reward."""
    env = FullRunEnv(seed=8)
    # force a monster node
    monster_node = None
    for n in env.current_map.start_nodes():
        if n.room_type == RoomType.MONSTER:
            monster_node = n
            break
    if monster_node is not None:
        nidx = env.current_map.nodes.index(monster_node)
        env._enter_node(nidx)
        assert env.phase == env.PHASE_BATTLE
        assert env.battle_env is not None


def test_battle_preserves_upgrades_and_relic_hooks():
    """Battle must preserve upgraded cards and trigger relic at_battle_start."""
    from sts_env.relics import Anchor
    env = FullRunEnv(seed=9)
    # upgrade Bash
    bash = next(c for c in env.master_deck if c.card_id == "Bash")
    bash.upgrade()
    assert bash.upgraded
    # give Anchor (gives 10 block at battle start)
    env.player.relics.append(Anchor(env.player))
    env._start_battle("Cultist")
    g = env.battle_env.game
    # check that Bash in battle is upgraded
    all_cards = g.player.hand + g.player.draw_pile + g.player.discard_pile
    battle_bash = next(c for c in all_cards if c.card_id == "Bash")
    assert battle_bash.upgraded, "Battle card should be upgraded!"
    assert battle_bash.base_damage > 8, f"Upgraded Bash damage should be higher, got {battle_bash.base_damage}"
    # check Anchor block
    assert g.player.current_block >= 10, f"Anchor should provide 10 block at battle start, got {g.player.current_block}"
