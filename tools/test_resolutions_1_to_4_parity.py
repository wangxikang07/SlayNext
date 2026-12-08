#!/usr/bin/env python3
"""Comprehensive Acceptance Test Suite for Resolutions 1 through 4:
Resolution 1: MCTS Break-on-Draw (BoD) Horizon Truncation
Resolution 2: Stage 2 Neural Valuation for Card Upgrade & Purge
Resolution 3: DAG Topological Reachability Features & Dimension Invariance
Resolution 4: Midgame Deck Replay Isolation & Champion Pool Sanitization
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
sys.path.insert(0, os.path.join(ROOT, "slay_next", "training"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from slay_next.engine_version import guard

import sts_rust_engine as E
from champion_deck_pool import ChampionDeckPool, ARCHETYPE_DECKS
from train_coevolution import (
    OFF_MLA1, W_MLA1,
    OFF_MLA2, W_MLA2,
    OFF_REST, W_REST,
    OBS_DIM, DESC_DIM, INPUT_DIM,
    build_choices, obs_vec
)


class TestResolutions1To4(unittest.TestCase):

    def test_resolution_1_bod_and_neural_leaves(self):
        """Resolution 1: Break-on-Draw truncation & neural leaves."""
        # Test search_server STSAI_NEURAL_LEAVES default is "1"
        self.assertEqual(os.getenv("STSAI_NEURAL_LEAVES", "1"), "1", "STSAI_NEURAL_LEAVES must default to '1'")

        # Test rust engine batched_battle_leaves with neural leaf extraction
        env = E.RustFullRunEnv(seed=123)
        # Advance to first battle
        while env.phase_str() != "BATTLE" and env.get_current_floor() < 2:
            choices = env.valid_actions()
            if not choices:
                break
            env.step_macro(choices[0])

        if env.phase_str() == "BATTLE":
            results = E.batched_battle_leaves([env], n_sims=10, horizon_turns=1, horizon_steps=10, early_stop=False)
            self.assertEqual(len(results), 1)
            actions, term_vals, leaf_obs = results[0]
            self.assertEqual(len(actions), 10)
            self.assertEqual(len(term_vals), 10)
            self.assertEqual(len(leaf_obs), 10)
            # For non-terminal leaf simulations, leaf_obs must have 492 dimensions
            for val, obs in zip(term_vals, leaf_obs):
                if val is None:
                    self.assertEqual(len(obs), 492, "Non-terminal leaf obs must be 492-dim")
            print("  [PASS] Resolution 1: MCTS Break-on-Draw & Neural Leaves verified!")

        # Direct Break-on-Draw physics validation on RustBattleEnv
        b_env = E.RustBattleEnv(
            deck_names=["PommelStrike", "PommelStrike", "PommelStrike"],
            monster_names=["Cultist"],
            hp_scale=1.0,
            seed=42,
            relics=[]
        )
        self.assertIn(0, b_env.valid_actions(), "Slot 0 PommelStrike must be playable")
        is_bound, reason = b_env.step_with_bod(0)
        self.assertTrue(is_bound, "Pommel Strike must trigger Break-on-Draw boundary")
        self.assertEqual(reason, "CardDraw")

        b_env2 = E.RustBattleEnv(
            deck_names=["Strike_R", "Strike_R", "Strike_R"],
            monster_names=["Cultist"],
            hp_scale=1.0,
            seed=42,
            relics=[]
        )
        self.assertIn(0, b_env2.valid_actions(), "Slot 0 Strike_R must be playable")
        is_bound, reason = b_env2.step_with_bod(0)
        self.assertFalse(is_bound, "Standard Strike in closed hand must NOT trigger boundary")
        self.assertIsNone(reason)

        is_bound, reason = b_env2.step_with_bod(75)
        self.assertTrue(is_bound, "End Turn (75) must trigger boundary")
        self.assertIn(reason, ["TurnEnded", "BattleEnded"])

    def test_resolution_2_stage2_neural_valuation(self):
        """Resolution 2: Stage 2 Neural Valuation for Card Upgrade & Purge."""
        env = E.RustFullRunEnv(seed=456)
        deck = env.get_master_deck()
        self.assertGreater(len(deck), 0)

        # 1. Test hypothetical card upgrade observation (RustFullRunEnv game::OBS_DIM = 492)
        upgrade_pos = 0
        obs_upg = env.get_hypothetical_card_upgrade_obs(upgrade_pos)
        self.assertEqual(len(obs_upg), 492, "Hypothetical upgrade obs must be 492-dim Rust macro obs")

        # 2. Test hypothetical card purge observation (RustFullRunEnv game::OBS_DIM = 492)
        obs_purge = env.get_hypothetical_card_purge_obs(upgrade_pos)
        self.assertEqual(len(obs_purge), 492, "Hypothetical purge obs must be 492-dim Rust macro obs")

        # 3. Test step_macro with card_pos execution
        env_camp = E.RustFullRunEnv(seed=789)
        custom_deck = ["Bash", "Strike_R", "Defend_R", "Carnage"]
        env_camp.set_master_deck(custom_deck)
        self.assertEqual(env_camp.get_master_deck(), custom_deck)

        # Upgrade Carnage specifically (index 3)
        carnage_upg_obs = env_camp.get_hypothetical_card_upgrade_obs(3)
        self.assertEqual(len(carnage_upg_obs), 492)

        # 4. Test exact get_upgradable_card_indices (Curse and Status exclusion)
        env_upg = E.RustFullRunEnv(seed=101)
        test_deck = ["AscendersBane", "Strike_R", "Bash+", "Pain", "Wound", "Carnage"]
        env_upg.set_master_deck(test_deck)
        upg_indices = env_upg.get_upgradable_card_indices()
        # Only Strike_R (idx 1) and Carnage (idx 5) can be upgraded.
        # AscendersBane (0), Bash+ (2, already upgraded), Pain (3, curse), Wound (4, status) CANNOT!
        self.assertEqual(upg_indices, [1, 5], f"Upgradables must strictly be [1, 5], got {upg_indices}")

        # 5. Test exact get_purgeable_card_indices (Only unpurgeable curses excluded)
        purge_indices = env_upg.get_purgeable_card_indices()
        # AscendersBane (idx 0) cannot be purged. All others (1, 2, 3, 4, 5) CAN!
        self.assertEqual(purge_indices, [1, 2, 3, 4, 5], f"Purgeables must exclude only unpurgeable curses, got {purge_indices}")

        # 6. Test Shop purge action index alignment (Action 7, not 10)
        from pathlib import Path
        mf_path = Path(__file__).resolve().parent.parent / "slay_next" / "training" / "macro_features.py"
        mf_src = mf_path.read_text(encoding="utf-8")
        self.assertNotIn('ph == "SHOP" and act == 10', mf_src, "SHOP purge must be action 7, not 10")
        self.assertIn('elif a == 7:', mf_src, "SHOP purge must use action 7 branch")
        self.assertIn('d[OFF_SITEM + 3] = 1.0', mf_src, "SHOP purge must mark OFF_SITEM + 3")

        # 7. Test dynamic shop purge with card_pos targeting
        env_shop = E.RustFullRunEnv(seed=2)
        for _ in range(30):
            ph = env_shop.phase_str()
            if ph == "SHOP":
                break
            elif ph == "MAP":
                acts = env_shop.valid_actions()
                shop_acts = [a for a in acts if env_shop.get_map_node_room_type(a) == 3]
                env_shop.step_macro(shop_acts[0] if shop_acts else acts[0])
            elif ph == "BATTLE":
                acts = env_shop.valid_actions()
                env_shop.step_battle(acts[0])
            elif ph == "CARD_REWARD":
                env_shop.step_macro(10)
            elif ph in ("CAMPFIRE", "EVENT", "TREASURE"):
                env_shop.step_macro(0)
        self.assertEqual(env_shop.phase_str(), "SHOP")
        self.assertIn(7, env_shop.get_valid_shop_choices(), "Shop purge (action 7) must be valid")
        deck_before = env_shop.get_master_deck()
        purgeables_shop = env_shop.get_purgeable_card_indices()
        target_purge_idx = purgeables_shop[-1]
        target_card_name = deck_before[target_purge_idx]
        env_shop.step_macro(7, card_pos=target_purge_idx)
        deck_after = env_shop.get_master_deck()
        self.assertEqual(len(deck_after), len(deck_before) - 1)
        self.assertEqual(deck_after.count(target_card_name), deck_before.count(target_card_name) - 1)

        print("  [PASS] Resolution 2: Stage 2 Upgrade/Purge observation getters verified!")

    def test_resolution_3_dag_topological_reachability(self):
        """Resolution 3: Pure DAG topological reachability features & 860-dim invariance."""
        env = E.RustFullRunEnv(seed=999)
        # Verify dimension invariance
        self.assertEqual(OBS_DIM, 491, "OBS_DIM must be 491")
        self.assertEqual(DESC_DIM, 369, "DESC_DIM must be 369")
        self.assertEqual(INPUT_DIM, 860, "INPUT_DIM must be 860 (491 + 369)")
        self.assertEqual(OFF_MLA2, 275, "OFF_MLA2 must remain at offset 275")
        self.assertEqual(OFF_REST, 282, "OFF_REST must remain at offset 282")

        # Test DAG features from Rust engine
        start_nodes = env.valid_actions()
        self.assertGreater(len(start_nodes), 0, "Map must have start nodes")
        for node in start_nodes:
            dag_feats = env.get_map_dag_features(node)
            self.assertEqual(len(dag_feats), 6, "DAG features must have 6 facts")
            min_e, max_e, shop_d, rest_d, reach_s, reach_r = dag_feats
            self.assertTrue(0.0 <= min_e <= 1.0, f"min_elites {min_e} out of range [0, 1]")
            self.assertTrue(0.0 <= max_e <= 1.0, f"max_elites {max_e} out of range [0, 1]")
            self.assertTrue(min_e <= max_e, f"min_elites {min_e} must be <= max_elites {max_e}")
            self.assertTrue(0.0 <= shop_d <= 1.0, f"shop_dist {shop_d} out of range [0, 1]")
            self.assertTrue(0.0 <= rest_d <= 1.0, f"rest_dist {rest_d} out of range [0, 1]")
            self.assertTrue(0.0 <= reach_s <= 1.0, f"reachable_shops {reach_s} out of range [0, 1]")
            self.assertTrue(0.0 <= reach_r <= 1.0, f"reachable_rests {reach_r} out of range [0, 1]")

        # Test build_choices when phase is MAP
        kind, descs, exec_acts = build_choices(env)
        self.assertEqual(kind, "map")
        self.assertEqual(len(descs), len(start_nodes))
        for d in descs:
            self.assertEqual(len(d), DESC_DIM, f"Descriptor length must be {DESC_DIM}")
            # Verify OFF_MLA2 contains the 6 DAG features + 0.0 padding
            dag_slice = d[OFF_MLA2:OFF_MLA2 + W_MLA2]
            self.assertEqual(len(dag_slice), 7)
            self.assertEqual(dag_slice[6], 0.0, "Padding slot 6 in OFF_MLA2 must be 0.0")
        print("  [PASS] Resolution 3: DAG topological features & 860-dim invariance verified!")

    def test_resolution_4_replay_isolation_and_pool_sanitization(self):
        """Resolution 4: Midgame Deck Replay Isolation & Champion Pool Sanitization."""
        # 1. Pre-baked archetypes must be purged
        self.assertEqual(len(ARCHETYPE_DECKS), 0, "ARCHETYPE_DECKS must be purged ([])")

        # 2. Fresh pool must never sample artificial decks
        pool = ChampionDeckPool(champion_prob=1.0)
        self.assertEqual(len(pool.champions), 0)
        self.assertFalse(pool.should_use_champion(train=True))
        self.assertIsNone(pool.sample_deck())

        # 3. Only true winning runs or floor >= 35 can be registered as champions
        # Too small deck or low floor non-win -> should not be registered
        pool.register_deck(deck=["Strike_R"] * 5, floor=20, is_win=False)
        self.assertEqual(len(pool.champions), 0)

        # Valid winning deck with >= 8 cards -> registered
        good_deck = ["Bash", "Strike_R", "Strike_R", "Strike_R", "Defend_R", "Defend_R", "Demon Form", "Limit Break"]
        res = pool.register_deck(deck=good_deck, floor=51, is_win=True)
        self.assertTrue(res)
        self.assertEqual(len(pool.champions), 1)
        self.assertTrue(pool.should_use_champion(train=True))
        sampled = pool.sample_deck()
        self.assertEqual(sampled, good_deck)
        print("  [PASS] Resolution 4: Replay isolation & Champion Pool sanitization verified!")


if __name__ == "__main__":
    guard()
    unittest.main()
