import os, sys, torch, numpy as np
ROOT = 'c:/made_in_AI/slay'
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'slay_next'))
from slay_next.engine_version import guard
guard()
import sts_rust_engine as E
from slay_next.models.macro_scorer import MacroScorer
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import build_choices, obs_vec

macro_path = os.path.join(ROOT, 'checkpoints/coevolution/best_macro.pt')
battle_path = os.path.join(ROOT, 'checkpoints/coevolution/best_battle.pt')
macro_net = MacroScorer(obs_dim=420, desc_dim=368); macro_net.load_state_dict(torch.load(macro_path, weights_only=False)['ema']); macro_net.eval()
battle_net = EntityTransformer(action_dim=76); battle_net.load_state_dict(torch.load(battle_path, weights_only=False)['ema']); battle_net.eval()

seed = 20261015
env = E.RustFullRunEnv(seed=seed, shaping_coef=0.02)

while env.get_current_floor() < 34 and env.phase_str() not in ('GAME_OVER', 'VICTORY'):
    ph = env.phase_str()
    fl = env.get_current_floor()
    
    if ph == 'BATTLE':
        if fl == 20: # Snake plant: died in 1 turn!
            print(f"=== FLOOR 20 BATTLE STEP TRACE ===")
            step = 0
            while env.phase_str() == 'BATTLE':
                step += 1
                obs = env.get_battle_obs()
                valid = env.valid_actions()
                mask = np.zeros(76, dtype=np.float32)
                mask[valid] = 1.0
                with torch.no_grad():
                    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                    logits, _ = battle_net(obs_t)
                    logits_np = logits.squeeze(0).numpy()
                    masked_logits = np.where(mask > 0.5, logits_np, -1e4)
                    max_l = np.max(masked_logits)
                    exp_l = np.exp(np.clip(masked_logits - max_l, -30.0, 0.0)) * mask
                    denom = float(np.sum(exp_l))
                    prior = (exp_l / denom).tolist() if denom > 1e-6 else None
                sims = 50
                aid, _ = env.get_battle_mcts(sims, prior=prior)
                
                # Card info from obs:
                # In 460-dim obs: hand is at 96..176: 10 cards x 8 floats
                # hand[i] starts at 96 + i*8
                # card_id_norm = obs[96 + (aid%10)*8]
                card_str = "None"
                if aid < 50:
                    c_idx = aid % 10
                    target = aid // 10
                    c_id_raw = int(round(obs[96 + c_idx*8] * 367.0))
                    c_cost = int(round(obs[96 + c_idx*8 + 1] * 5.0))
                    card_str = f"HandIdx {c_idx} (ID {c_id_raw}, Cost {c_cost}) -> Target {target}"
                elif aid < 75:
                    card_str = f"Potion {aid}"
                else:
                    card_str = "EndTurn"
                    
                m_hp_before = obs[256+42]
                next_obs, reward, is_over, is_win = env.step_battle(aid)
                m_hp_after = next_obs[256+42]
                print(f"  Step {step}: Action {aid} ({card_str}) | M0 HP_r: {m_hp_before:.2f} -> {m_hp_after:.2f} | Reward: {reward:.3f}")
            break
            
        while env.phase_str() == 'BATTLE':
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
