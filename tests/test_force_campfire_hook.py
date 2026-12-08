"""The forced-campfire measurement arm.

`--force-campfire` exists to price the smith/rest trade on the same weights and
seeds (docs/plans/2026-10-31-upgrade-economy.md section 3 step 1). It is only
trustworthy if it touches NOTHING except the campfire surface, so that is what
these tests pin: other phases pass through untouched, a campfire that does not
offer the wanted action passes through, and mode 'none' installs no hook at all.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tools.eval_sim_search import (CARD_SKIP_ACTION, SHOP_PURGE_ACTION, SHOP_UPGRADE_RELICS,
                                   campfire_hook, cardpick_hook, combined_hook, shop_hook)


def test_none_installs_no_hook():
    assert campfire_hook("none") is None


def test_smith_and_rest_pick_their_own_action_id():
    ctx = {"phase": "CAMPFIRE", "exec_actions": [0, 1, 2, 3]}
    assert campfire_hook("smith")(ctx) == 1
    assert campfire_hook("rest")(ctx) == 0


def test_every_other_surface_passes_through():
    hook = campfire_hook("smith")
    for phase in ("MAP", "CARD_REWARD", "TREASURE", "BOSS_RELIC", "SHOP", "EVENT"):
        assert hook({"phase": phase, "exec_actions": [0, 1]}) is None


def test_a_campfire_without_the_wanted_action_passes_through():
    # Only Recall and Lift on offer: forcing smith must not invent an action.
    hook = campfire_hook("smith")
    assert hook({"phase": "CAMPFIRE", "exec_actions": [2, 3]}) is None
    assert hook({"phase": "CAMPFIRE", "exec_actions": []}) is None


def test_the_hook_indexes_the_action_not_the_position():
    # exec_actions order is the env's, not sorted: index-of-value, never a constant.
    ctx = {"phase": "CAMPFIRE", "exec_actions": [2, 0, 1]}
    assert campfire_hook("rest")(ctx) == 1
    assert campfire_hook("smith")(ctx) == 2


def test_cardpick_none_installs_no_hook():
    assert cardpick_hook("none") is None


def test_skip_takes_the_skip_option_and_pick_takes_the_first_card():
    ctx = {"phase": "CARD_REWARD", "exec_actions": [0, 1, 2, CARD_SKIP_ACTION]}
    assert cardpick_hook("skip")(ctx) == 3
    assert cardpick_hook("pick")(ctx) == 0


def test_cardpick_leaves_every_other_surface_alone():
    hook = cardpick_hook("skip")
    for phase in ("MAP", "CAMPFIRE", "TREASURE", "BOSS_RELIC", "SHOP", "EVENT"):
        assert hook({"phase": phase, "exec_actions": [0, 10]}) is None


def test_a_reward_without_the_wanted_option_passes_through():
    hook = cardpick_hook("skip")
    assert hook({"phase": "CARD_REWARD", "exec_actions": [0, 1]}) is None
    assert hook({"phase": "CARD_REWARD", "exec_actions": []}) is None


def test_the_combined_hook_is_none_when_nothing_is_forced():
    assert combined_hook("none", "none") is None


def test_the_combined_hook_dispatches_by_phase():
    hook = combined_hook("smith", "skip")
    assert hook({"phase": "CAMPFIRE", "exec_actions": [0, 1]}) == 1
    assert hook({"phase": "CARD_REWARD", "exec_actions": [0, 10]}) == 1
    assert hook({"phase": "SHOP", "exec_actions": [0, 1]}) is None


def _shop_ctx(acts, relics=(), chosen=99):
    return {"phase": "SHOP", "exec_actions": list(acts), "shop_relics": list(relics),
            "chosen_idx": chosen}


def test_shop_none_installs_no_hook():
    assert shop_hook("none") is None


def test_purge_is_only_taken_when_the_engine_offers_it():
    hook = shop_hook("purge")
    assert hook(_shop_ctx([0, 1, 5, 6, 7, 99])) == 4
    # The engine drops 7 when the purge is used up or unaffordable
    # (full_run.rs:2108), and the arm must then leave the decision alone.
    assert hook(_shop_ctx([0, 1, 5, 6, 99])) is None


def test_upg_buys_only_an_upgrade_relic_and_knows_the_action_ids():
    hook = shop_hook("upg")
    assert "Whetstone" in SHOP_UPGRADE_RELICS
    # Relic slot 0 is bought with action 5, slot 1 with action 6.
    assert hook(_shop_ctx([0, 5, 6, 99], relics=["Anchor", "Whetstone"])) == 2
    assert hook(_shop_ctx([0, 5, 6, 99], relics=["Whetstone", "Anchor"])) == 1
    assert hook(_shop_ctx([0, 5, 6, 99], relics=["Anchor", "Vajra"])) is None


def test_shop_hook_passes_through_other_surfaces():
    hook = shop_hook("purge")
    assert hook({"phase": "CARD_REWARD", "exec_actions": [0, 1, 10], "chosen_idx": 0}) is None


def test_shop_hook_counts_how_often_it_actually_changed_the_pick():
    stats = {}
    hook = shop_hook("purge", stats)
    acts = [0, SHOP_PURGE_ACTION, 99]
    hook(_shop_ctx(acts, chosen=0))   # policy wanted the card, arm overrides
    hook(_shop_ctx(acts, chosen=1))   # policy already wanted the purge
    assert stats["shop_steers"] == 2
    assert stats["shop_overrides"] == 1


def test_combined_hook_chains_the_shop_arm():
    hook = combined_hook(force_shop="purge")
    assert hook is not None
    assert hook(_shop_ctx([0, SHOP_PURGE_ACTION, 99])) == 1
    assert combined_hook() is None
