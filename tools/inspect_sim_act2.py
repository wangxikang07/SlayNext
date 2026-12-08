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

# Let's run 5 games and inspect Act 2 in detail
for seed in [20261001, 20261008, 20261015, 20261029, 20261050]:
    env = E.RustFullRunEnv(seed=seed, shaping_coef=0.02)
    rooms_in_act2 = []
    damage_in_act2 = []
    campfire_choices = []
    
    print(f"\n=======================================================")
    print(f"=== SIMULATION RUN: SEED {seed} ===")
    print(f"=======================================================")
    
    while env.get_current_floor() < 51 and env.phase_str() not in ("GAME_OVER", "VICTORY"):
        ph = env.phase_str()
        fl = env.get_current_floor()
        hp = env.get_current_hp()
        
        if fl >= 17 and fl <= 33:
            # We are in Act 2!
            if ph == "CAMPFIRE":
                pass
        
        if ph == "BATTLE":
            hp_start = env.get_current_hp()
            is_elite = env.is_elite_or_boss() and not env.is_boss()
            is_boss = env.is_boss()
            
            while env.phase_str() == "BATTLE":
                obs = env.get_battle_obs()
                valid_actions = env.valid_actions()
                mask = np.zeros(76, dtype=np.float32)
                mask[valid_actions] = 1.0
                
                # MCTS search
                with torch.no_grad():
                    obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                    logits, _ = battle_net(obs_t)
                    logits_np = logits.squeeze(0).numpy()
                    masked_logits = np.where(mask > 0.5, logits_np, -1e4)
                    max_l = np.max(masked_logits)
                    exp_l = np.exp(np.clip(masked_logits - max_l, -30.0, 0.0)) * mask
                    denom = float(np.sum(exp_l))
                    prior = (exp_l / denom).tolist() if denom > 1e-6 else None
                
                sims = 120 if (is_elite or is_boss) else 50
                aid, _ = env.get_battle_mcts(sims, prior=prior)
                env.step_battle(aid)
            
            hp_end = env.get_current_hp()
            dmg = hp_start - hp_end
            if 17 <= fl <= 33:
                tag = "BOSS" if is_boss else ("ELITE" if is_elite else "NORMAL")
                print(f"  [Floor {fl:2d} {tag:<6}] HP {hp_start} -> {hp_end} (Lost {dmg:2d} HP)")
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
            with torch.no_grad():
                s = macro_net(inp).item()
            if s > best_s: best_s = s; best_a = a
            
        if 17 <= fl <= 33:
            if ph == "MAP":
                rt = env.get_map_node_room_type(best_a)
                rt_name = ["Monster", "Elite", "Rest", "Shop", "Event", "Treasure", "Boss"][rt]
                print(f"  [Floor {fl:2d} MAP] Selected Node {best_a} -> Room: {rt_name}")
            elif ph == "CAMPFIRE":
                choice_name = ["Rest", "Smith", "Recall", "Lift", "Toke", "Dig"][best_a]
                print(f"  [Floor {fl:2d} CAMPFIRE] Choice: {choice_name} (HP: {hp}/{env.get_player_max_hp()})")
            elif ph == "CARD_REWARD":
                if best_a < 10:
                    chosen_card = env.get_card_rewards()[best_a]
                    print(f"  [Floor {fl:2d} DRAFT] Picked Card: {chosen_card}")
                else:
                    print(f"  [Floor {fl:2d} DRAFT] SKIP")
                    
        env.step_macro(best_a)
    
    print(f"RUN FINISHED: Floor={env.get_current_floor()}, Phase={env.phase_str()}, HP={env.get_current_hp()}/{env.get_player_max_hp()}")
