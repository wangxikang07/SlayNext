"""Tests for the full-run Gym environment."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import random


def test_full_run_gym_steps():
    """The gym env completes episodes with random meta actions."""
    from sts_env.full_run_gym import FullRunGymEnv
    env = FullRunGymEnv(seed=42)
    obs, info = env.reset()
    assert obs.shape == (512,)
    done = False
    steps = 0
    phases = set()
    while not done and steps < 800:
        valid = env.valid_action_indices()
        if not valid:
            break
        obs, reward, term, trunc, _ = env.step(random.choice(valid))
        phases.add(env.env.phase if env.env else "?")
        done = term or trunc
        steps += 1
    assert steps > 0
    print(f"gym run: steps={steps}, victory={env.env.victory}, phases={phases}")


def test_full_run_gym_encode():
    from sts_env.full_run_gym import FullRunGymEnv
    env = FullRunGymEnv(seed=1)
    obs, _ = env.reset()
    assert obs.shape == (512,)
    assert obs[0] == 80 / 100.0  # hp 80/100


def test_map_obs_per_candidate_distinguishable():
    """MAP observation must encode each candidate node's index + type, so the
    net can tell WHICH action is an elite/shop/rest (not just counts)."""
    import random
    from sts_env.full_run_gym import FullRunGymEnv
    # find a seed where a MAP node has >= 2 children of mixed types
    found = False
    for seed in range(80):
        env = FullRunGymEnv(seed=seed)
        env.reset()
        for _ in range(15):
            if env.env.phase == env.env.PHASE_MAP:
                nxt = env.env._reachable_next_nodes()
                types = set(n.room_type.name for n in nxt)
                if len(types) >= 2 and len(nxt) >= 2:
                    found = True
                    obs = env._encode()
                    # map block: idx13=y, idx14=count, then per-candidate
                    # [global_idx/MAP_SLOTS + 7 type one-hot] x6
                    cand = sorted(nxt, key=lambda n: env.env.current_map.nodes.index(n))
                    for i, n in enumerate(cand[:6]):
                        base = 15 + i * 8
                        gi = env.env.current_map.nodes.index(n)
                        assert abs(obs[base] - gi / env.MAP_SLOTS) < 1e-5, \
                            f"candidate {i} global idx not encoded: {obs[base]}"
                        ty = {0: 'MONSTER', 1: 'ELITE', 2: 'SHOP', 3: 'REST',
                              4: 'EVENT', 5: 'TREASURE', 6: 'BOSS'}
                        onehot = obs[base + 1: base + 8]
                        assert int(onehot.argmax()) >= 0
                        assert abs(onehot.sum() - 1.0) < 1e-5
                    break
            vi = env.valid_action_indices()
            if not vi:
                break
            env.step(random.choice(vi))
        if found:
            break
    assert found, "no mixed-type MAP node found in first 80 seeds"


def test_action_slots_do_not_collide_with_map_nodes():
    """Regression: MAP node indices (0..105) must not overlap REST/SHOP/...
    slots. A previous bug put REST at 100 and SHOP at 102+, so runs reaching
    the final map rows (node indices >= 100) got stuck looping forever."""
    from sts_env.full_run_gym import FullRunGymEnv
    env = FullRunGymEnv(seed=0)
    env.reset()
    # drive a run far enough to reach node indices >= 100 (near the boss)
    # by repeatedly entering valid MAP nodes without fighting
    guard = 0
    while guard < 60 and not env.env.run_over:
        guard += 1
        if env.env.phase == env.env.PHASE_MAP:
            valid = env.env.valid_actions()
            # pick the highest-index reachable node to force index growth
            nxt = max(valid, key=lambda a: a[1])
            flat = env._flatten(nxt)
            # a MAP action must round-trip through flatten/unflatten
            assert flat < env.MAP_SLOTS, f"MAP node {nxt[1]} collided at slot {flat}"
            back = env._unflatten(flat)
            assert back[0] == "MAP" and back[1] == nxt[1], f"roundtrip failed: {nxt} -> {flat} -> {back}"
            env.step(flat)
        elif env.env.phase == env.env.PHASE_BATTLE:
            env._resolve_battle()
        else:
            # non-map phase: take the first valid meta action to move on
            vi = env.valid_action_indices()
            if not vi:
                break
            env.step(vi[0])
    # sanity: non-map action slots must be >= MAP_SLOTS
    assert env._flatten(("REST", "heal", None)) == 106
    assert env._flatten(("REST", "smith", None)) == 107
    assert env._flatten(("REWARD", 0, None)) == 130
    assert env._flatten(("REWARD", "skip", None)) == 133
    assert env._unflatten(133) == ("REWARD", "skip", None)
    assert env._flatten(("EVENT", 0, None)) == 140
    assert env._flatten(("CHEST", "take", None)) == 150
    assert env._flatten(("BOSS", 0, None)) == 155


def test_card_reward_observation_encoding():
    """Card reward observation must encode candidate cards so MetaNet is not blind."""
    from sts_env.full_run_gym import FullRunGymEnv
    from sts_env.cards.ironclad import create_card
    env = FullRunGymEnv(seed=1)
    env.reset()
    env.env.phase = env.env.PHASE_REWARD
    env.env.card_rewards = [create_card("DemonForm"), create_card("Strike_R"), create_card("Defend_R")]
    obs1 = env._encode()
    assert obs1.shape == (512,)

    # changing the candidate cards must change the observation vector
    env.env.card_rewards = [create_card("Bludgeon"), create_card("Inflame"), create_card("Bash")]
    obs2 = env._encode()
    assert obs2.shape == (512,)
    assert not (obs1 == obs2).all(), "observation did not change when candidate cards changed!"



def test_full_run_with_battle_policy():
    """A trained battle policy can drive the battle sub-loop."""
    import torch
    from training.model import StsNet
    from sts_env.full_run_gym import FullRunGymEnv

    model = StsNet(512, 66)
    env = FullRunGymEnv(seed=7, battle_policy=model, battle_n_sims=10, device="cpu")
    obs, _ = env.reset()
    done = False
    steps = 0
    while not done and steps < 500:
        valid = env.valid_action_indices()
        if not valid:
            break
        obs, reward, term, trunc, _ = env.step(random.choice(valid))
        done = term or trunc
        steps += 1
    # The battle policy (untrained) should at least not crash
    assert steps > 0
