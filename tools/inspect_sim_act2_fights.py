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

print(f"=== DETAILED MONSTER INSPECTION IN ACT 2 FOR SEED {seed} ===")

while env.get_current_floor() < 34 and env.phase_str() not in ('GAME_OVER', 'VICTORY'):
    ph = env.phase_str()
    fl = env.get_current_floor()
    
    if ph == 'BATTLE':
        is_act2 = (17 <= fl <= 33)
        obs = env.get_battle_obs()
        m_names = []
        for i in range(4):
            base = 256 + i * 50
            if obs[base+1] > 0.5:
                m_id = int(round(obs[base] * 64.0))
                m_hp_r = obs[base+42]
                m_blk = int(round(obs[base+43] * 50.0))
                m_dmg = int(round(obs[base+44] * 50.0))
                m_hits = int(round(obs[base+45] * 5.0))
                m_names.append(f"M{i}(ID {m_id}): HP_r={m_hp_r:.2f}, Blk={m_blk}, Int={m_dmg}x{m_hits}")
        
        hp_start = env.get_current_hp()
        turn_count = 0
        total_unblocked_dmg_taken = 0
        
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
            if aid == 75:
                turn_count += 1
            hp_prev = env.get_current_hp()
            env.step_battle(aid)
            hp_post = env.get_current_hp()
            if hp_post < hp_prev:
                total_unblocked_dmg_taken += (hp_prev - hp_post)
                
        hp_end = env.get_current_hp()
        if is_act2:
            print(f"Floor {fl:2d} BATTLE ({' ; '.join(m_names)}):")
            print(f"    HP {hp_start} -> {hp_end} (Direct Dmg Taken: {total_unblocked_dmg_taken}) in {turn_count} turns")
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
