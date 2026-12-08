import os, sys, torch
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
from slay_next.engine_version import guard
guard()

import sts_rust_engine as E
from slay_next.models.macro_scorer import MacroScorer
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import build_choices, obs_vec

macro_path = os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt")
battle_path = os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt")
ck_m = torch.load(macro_path, map_location="cpu", weights_only=False)
macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]
ck_b = torch.load(battle_path, map_location="cpu", weights_only=False)
battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]

macro_net = MacroScorer(obs_dim=420, desc_dim=368); macro_net.load_state_dict(macro_sd); macro_net.eval()
battle_net = EntityTransformer(action_dim=76); battle_net.load_state_dict(battle_sd); battle_net.eval()

seed = 20261015
env = E.RustFullRunEnv(seed=seed, shaping_coef=0.02)

print(f"=== TRACING SEED {seed} UP TO FLOOR 33 ===")

while env.get_current_floor() < 34 and env.phase_str() not in ("GAME_OVER", "VICTORY"):
    ph = env.phase_str()
    fl = env.get_current_floor()
    
    if ph == "BATTLE":
        if fl == 33:
            print(f"\n==========================================")
            print(f"=== DETAILED FLOOR 33 BATTLE LOG ===")
            print(f"==========================================")
            turn = 1
            action_in_turn = 0
            while env.phase_str() == "BATTLE":
                obs = env.get_battle_obs()
                valid_actions = env.valid_actions()
                mask = np.zeros(76, dtype=np.float32)
                mask[valid_actions] = 1.0
                
                # Print status at start of turn (or before each action)
                p_hp = int(round(obs[0] * env.get_player_max_hp()))
                p_block = int(round(obs[2] * 100.0))
                p_energy = int(round(obs[1] * 5.0))
                
                m_info = []
                for i in range(3):
                    base = 256 + i * 50
                    if obs[base+1] > 0.5:
                        m_id = int(round(obs[base] * 64.0))
                        m_hp_r = obs[base+42]
                        m_blk = int(round(obs[base+43] * 50.0))
                        m_dmg = int(round(obs[base+44] * 50.0))
                        m_hits = int(round(obs[base+45] * 5.0))
                        m_info.append(f"M{i}(ID {m_id}): HP_r={m_hp_r:.2f}, Blk={m_blk}, Int={m_dmg}x{m_hits}")
                
                with torch.no_grad():
                    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                    logits, _ = battle_net(obs_t)
                    logits_np = logits.squeeze(0).numpy()
                    masked_logits = np.where(mask > 0.5, logits_np, -1e4)
                    max_l = np.max(masked_logits)
                    exp_l = np.exp(np.clip(masked_logits - max_l, -30.0, 0.0)) * mask
                    denom = float(np.sum(exp_l))
                    prior = (exp_l / denom).tolist() if denom > 1e-6 else None
                
                aid, dist = env.get_battle_mcts(120, prior=prior)
                
                print(f"  [Turn {turn:2d} Act {action_in_turn:2d}] Player: HP {p_hp}, Blk {p_block}, En {p_energy} | Enemies: {' ; '.join(m_info)} | Chosen Action: {aid}")
                
                action_in_turn += 1
                if aid == 75:
                    turn += 1
                    action_in_turn = 0
                    
                env.step_battle(aid)
            print(f"Battle Ended! Final Phase: {env.phase_str()}, HP: {env.get_current_hp()}")
            break
            
        while env.phase_str() == "BATTLE":
            valid = env.valid_actions()
            mask = np.zeros(76, dtype=np.float32)
            mask[valid] = 1.0
            with torch.no_grad():
                obs_t = torch.tensor(env.get_battle_obs(), dtype=torch.float32).unsqueeze(0)
                logits, _ = battle_net(obs_t)
                logits_np = logits.squeeze(0).numpy()
                masked_logits = np.where(mask > 0.5, logits_np, -1e4)
                max_l = np.max(masked_logits)
                exp_l = np.exp(np.clip(masked_logits - max_l, -30.0, 0.0)) * mask
                denom = float(np.sum(exp_l))
                prior = (exp_l / denom).tolist() if denom > 1e-6 else None
            sims = 120 if env.is_elite_or_boss() else 50
            aid, _ = env.get_battle_mcts(sims, prior=prior)
            env.step_battle(aid)
        continue
        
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
        with torch.no_grad(): s = macro_net(inp).item()
        if s > best_s: best_s = s; best_a = a
    env.step_macro(best_a)
