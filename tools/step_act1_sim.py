import os
import sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
from slay_next.engine_version import guard
guard()

import sts_rust_engine as E
from slay_next.models.macro_scorer import MacroScorer
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import build_choices, obs_vec

macro_path = os.path.join(ROOT, "checkpoints/coevolution/latest_macro.pt")
battle_path = os.path.join(ROOT, "checkpoints/coevolution/latest_battle.pt")

ck_m = torch.load(macro_path, map_location="cpu", weights_only=False)
macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]

ck_b = torch.load(battle_path, map_location="cpu", weights_only=False)
battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]

macro_net = MacroScorer(obs_dim=420, desc_dim=368)
macro_net.load_state_dict(macro_sd)
macro_net.eval()

battle_net = EntityTransformer(action_dim=76)
battle_net.load_state_dict(battle_sd)
battle_net.eval()

print("=== STEPPING THROUGH ACT 1 RUNS IN DETAIL ===")
for i in range(10):
    seed = 20261001 + i * 7
    env = E.RustFullRunEnv(seed=seed, shaping_coef=0.02)
    boss_name = env.get_act_boss_name()
    steps = 0
    entered_boss = False
    boss_hp_start = None
    boss_steps = 0
    campfire_choices = []
    
    while steps < 300:
        steps += 1
        ph = env.phase_str()
        fl = env.get_current_floor()
        hp = env.get_current_hp()
        max_hp = env.get_player_max_hp()
        
        if ph in ("GAME_OVER", "VICTORY"):
            break
            
        if fl >= 16 and not entered_boss and ph == "BATTLE":
            entered_boss = True
            boss_hp_start = hp
            print(f"\n[Seed {seed}] Entering Act 1 Boss: {boss_name} with HP {hp}/{max_hp}, Deck {len(env.get_master_deck())} cards, Campfires: {campfire_choices}")
            
        if ph == "BATTLE":
            if entered_boss:
                boss_steps += 1
            # Step combat
            obs = env.get_battle_obs()
            valid_actions = env.valid_actions()
            mask = np.zeros(76, dtype=np.float32)
            mask[valid_actions] = 1.0
            with torch.no_grad():
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                logits, _ = battle_net(obs_t)
                logits_np = logits.squeeze(0).numpy()
                masked_logits = np.where(mask > 0.5, logits_np, -1e4)
                act = int(np.argmax(masked_logits))
            next_obs, r, is_over, is_win = env.step_battle(act)
            if entered_boss and is_over:
                print(f"  Boss fight finished! Outcome: {'WIN' if is_win else 'LOSS'}, Final HP: {env.get_current_hp()}/{max_hp}, Turns/Actions: {boss_steps}")
                if is_win:
                    break
            continue
            
        if ph == "CAMPFIRE":
            # Record campfire choice
            kind, descs, exec_actions = build_choices(env, battle_net)
            # Evaluate with macro_net
            o = obs_vec(env)
            best_s, best_a = -1e9, 0
            for d, a in zip(descs, exec_actions):
                inp = torch.tensor(o + d, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    s = macro_net(inp).item()
                if s > best_s:
                    best_s = s
                    best_a = a
            campfire_choices.append("REST" if best_a == 0 else "SMITH" if best_a == 1 else str(best_a))
            env.step_macro(best_a)
            continue
            
        # Normal macro decision
        kind, descs, exec_actions = build_choices(env, battle_net)
        if not descs:
            if ph == "CARD_REWARD": env.step_macro(10)
            elif ph == "SHOP": env.step_macro(99)
            else: break
            continue
        o = obs_vec(env)
        best_s, best_a = -1e9, exec_actions[0]
        for d, a in zip(descs, exec_actions):
            inp = torch.tensor(o + d, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                s = macro_net(inp).item()
            if s > best_s:
                best_s = s
                best_a = a
        env.step_macro(best_a)
