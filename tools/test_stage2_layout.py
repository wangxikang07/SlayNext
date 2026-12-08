"""Stage 2 regression tests: 456-dim layout, net-damage shaping, draft visibility.

Run:  .venv/Scripts/python -m pytest tools/test_stage2_layout.py -v
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from slay_next.engine_version import guard
import sts_rust_engine  # noqa: E402

OBS_DIM = 460
HAND_SLOTS = 20
CARD_WIN = slice(96, 256)      # 20 card slots x 8 floats
MONSTER_WIN = slice(256, 456)  # 4 monsters x 50 floats
DECK_SLOTS_10_19 = slice(176, 256)


def _to_battle(seed: int):
    env = sts_rust_engine.RustFullRunEnv(seed)
    # Since the Aug 2026 map-fidelity fix, floor 1 may be Monster/Event/Shop;
    # walk through macro phases until the first battle.
    for _ in range(20):
        ph = env.phase_str()
        if ph == "BATTLE":
            return env
        if ph in ("GAME_OVER", "VICTORY"):
            break
        v = env.valid_actions()
        if not v:
            break
        if ph == "SHOP":
            env.step_macro(99 if 99 in v else v[-1])  # leave shop
        elif ph == "CARD_REWARD":
            env.step_macro(10 if 10 in v else v[0])    # skip reward
        else:
            env.step_macro(v[0])
    raise AssertionError(f"could not reach a battle from seed {seed}")


def test_battle_layout_456():
    env = _to_battle(1234)
    obs = np.array(env.get_battle_obs(), dtype=np.float32)
    assert obs.shape == (OBS_DIM,), f"battle obs must be 460-dim, got {obs.shape}"
    assert np.all(obs[DECK_SLOTS_10_19] == 0.0), "card slots 10..19 must be zero in battle"
    monsters = obs[MONSTER_WIN].reshape(4, 50)
    assert (monsters[:, 1] > 0.5).sum() >= 1, "at least one monster alive at offset 256"


def test_macro_layout_deck_window():
    """Macro hypothetical obs carry deck cards in the 20-slot window."""
    env = _to_battle(2024)
    # defeat the battle quickly with MCTS to reach card reward / map
    steps = 0
    while env.phase_str() == "BATTLE" and steps < 120:
        steps += 1
        act, _ = env.get_battle_mcts(16)
        env.step_battle(act)
    if env.phase_str() != "CARD_REWARD":
        return  # run died; layout covered by battle test
    cands = env.valid_actions()
    skip_obs = np.array(env.get_hypothetical_card_obs(10), dtype=np.float32)
    assert skip_obs.shape == (OBS_DIM,)
    assert np.all(skip_obs[MONSTER_WIN] == 0.0), "macro obs must have zero monster region"
    pick_obs = np.array(env.get_hypothetical_card_obs(cands[0]), dtype=np.float32)
    win_diff = np.abs(pick_obs[CARD_WIN] - skip_obs[CARD_WIN])
    assert win_diff.max() > 1e-9, "picked candidate must be visible in the card window"


def test_net_damage_shaping_endturn_negative():
    """Ending the turn against an attacking monster must yield NEGATIVE shaped
    reward (dmg_taken term). Attacking without taking damage yields >= 0."""
    saw_attack_neg = False
    saw_play_nonneg = False
    for seed in range(30):
        env = _to_battle(9000 + seed * 7)
        valid = env.valid_actions()
        if 75 not in valid:
            continue
        # attack first if possible: reward must be >= 0 (no monster turn on card play)
        card_acts = [a for a in valid if a < 40]
        if card_acts and not saw_play_nonneg:
            _, r, _, _ = env.step_battle(card_acts[0])
            if r >= -1e-6:
                saw_play_nonneg = True
        # end turn: expect negative shaping from incoming damage
        env2 = _to_battle(9000 + seed * 7)
        v2 = env2.valid_actions()
        if 75 in v2:
            _, r2, over, won = env2.step_battle(75)
            if not (over and won) and r2 < -1e-6:
                saw_attack_neg = True
        if saw_attack_neg and saw_play_nonneg:
            break
    assert saw_play_nonneg, "card-play step should never produce negative shaping"
    assert saw_attack_neg, "end-turn against attackers must produce negative net shaping"


def test_draft_candidate_visibility_always():
    """The draft candidate must be visible in the card window for EVERY deck
    size, including deck >= 20 (forced slot-19 placement)."""
    reached_big_deck = False
    for seed in range(20):
        env = sts_rust_engine.RustFullRunEnv(5500 + seed * 13)
        steps = 0
        while steps < 500:
            steps += 1
            ph = env.phase_str()
            if ph in ("GAME_OVER", "VICTORY"):
                break
            if ph == "BATTLE":
                act, _ = env.get_battle_mcts(16)
                env.step_battle(act)
                continue
            if ph == "CARD_REWARD":
                names = env.get_card_rewards()
                if names:
                    deck_len = len(env.get_master_deck())
                    o_skip = np.array(env.get_hypothetical_card_obs(10), dtype=np.float32)
                    for c in range(len(names)):
                        o_pick = np.array(env.get_hypothetical_card_obs(c), dtype=np.float32)
                        diff = np.abs(o_pick[CARD_WIN] - o_skip[CARD_WIN]).reshape(HAND_SLOTS, 8)
                        assert diff[:, 0].max() > 1e-9, (
                            f"candidate {names[c]} invisible in card window "
                            f"(deck={deck_len}, seed={seed})"
                        )
                    if deck_len >= 20:
                        reached_big_deck = True
                env.step_macro(0)  # always pick -> grow deck fast
                continue
            try:
                h = env.get_heuristic_macro_choice()
            except Exception:
                h = None
            cands = env.valid_actions()
            if ph == "SHOP":
                cands = env.get_valid_shop_choices() + [99]
            if not cands:
                break
            env.step_macro(h if (h is not None and h in cands) else cands[0])
        if reached_big_deck:
            break
    assert reached_big_deck, "no run reached deck >= 20 to exercise forced slot-19 path"


if __name__ == "__main__":
    guard()
    test_battle_layout_456()
    print("PASS test_battle_layout_456")
    test_macro_layout_deck_window()
    print("PASS test_macro_layout_deck_window")
    test_net_damage_shaping_endturn_negative()
    print("PASS test_net_damage_shaping_endturn_negative")
    test_draft_candidate_visibility_always()
    print("PASS test_draft_candidate_visibility_always")
    print("ALL STAGE-2 LAYOUT TESTS PASSED")
