import os, sys, torch
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
from slay_next.engine_version import guard
guard()

import sts_rust_engine as E
from slay_next.models.entity_transformer import EntityTransformer

battle_path = os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt")
ck_b = torch.load(battle_path, map_location="cpu", weights_only=False)
battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]
battle_net = EntityTransformer(action_dim=76); battle_net.load_state_dict(battle_sd); battle_net.eval()

# Let's inspect what happens in RustFullRunEnv when reaching Floor 33 boss!
# We can find a seed that reached Floor 33 (e.g. 20261001, 20261015, 20261050)
for seed in [20261001, 20261015, 20261050]:
    env = E.RustFullRunEnv(seed=seed, shaping_coef=0.02)
    while env.get_current_floor() < 33 and env.phase_str() not in ("GAME_OVER", "VICTORY"):
        ph = env.phase_str()
        if ph == "BATTLE":
            while env.phase_str() == "BATTLE":
                obs = env.get_battle_obs()
                mask = np.zeros(76, dtype=np.float32)
                mask[env.valid_actions()] = 1.0
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                logits, _ = battle_net(obs_t)
                act = int(np.argmax(np.where(mask > 0.5, logits.squeeze(0).detach().numpy(), -1e4)))
                env.step_battle(act)
            continue
        # Macro
        acts = env.valid_actions()
        if not acts:
            if ph == "CARD_REWARD": env.step_macro(10)
            elif ph == "SHOP": env.step_macro(99)
            else: break
            continue
        env.step_macro(acts[0])
        
    if env.get_current_floor() == 33 and env.phase_str() == "BATTLE":
        print(f"\n=======================================================")
        print(f"=== SEED {seed} REACHED BOSS ROOM FLOOR 33 ===")
        print(f"Boss: {env.get_act_boss_name()}, HP: {env.get_current_hp()}/{env.get_player_max_hp()}")
        print(f"Deck ({len(env.get_master_deck())}): {env.get_master_deck()}")
        print(f"Relics: {env.get_player_relics()}")
        print(f"=======================================================")
        
        turn = 0
        step = 0
        while env.phase_str() == "BATTLE" and step < 80:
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
                
            aid, _ = env.get_battle_mcts(120, prior=prior)
            
            hp_before = env.get_current_hp()
            next_obs, r, is_over, is_win = env.step_battle(aid)
            hp_after = env.get_current_hp()
            
            if aid == 75:
                turn += 1
                print(f"  Turn {turn:2d} END | HP: {hp_after}")
            else:
                print(f"    Step {step:2d} | Played Action {aid:2d} | HP: {hp_before}->{hp_after}")
                
            if is_over:
                print(f"BOSS COMBAT OVER: Win={is_win}, Final HP={hp_after}, Turns={turn}")
                break
