import os, sys, torch
ROOT = 'c:/made_in_AI/slay'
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

while env.get_current_floor() < 34 and env.phase_str() not in ("GAME_OVER", "VICTORY"):
    ph = env.phase_str()
    fl = env.get_current_floor()
    
    if ph == "BATTLE":
        if fl == 33:
            obs = env.get_battle_obs()
            # In 460-dim obs:
            # Player: 0..18 (hp: obs[0], max_hp: obs[1], block: obs[2], energy: obs[3])
            # Monster 0:基址 256
            # dim 256: hp, dim 257: max_hp, dim 298: hp_ratio, dim 299: block/50
            print(f"Floor 33 BATTLE OBS:")
            print(f"  Player HP: {obs[0]}, Max HP: {obs[1]}, Block: {obs[2]}, Energy: {obs[3]}")
            for m_i in range(4):
                base = 256 + m_i * 44 # wait, what is monster slot stride in 460 obs?
                # let's check obs[256], obs[257], obs[298], obs[299]
                print(f"  Slot {m_i} base {base}: hp={obs[base]}, max_hp={obs[base+1]}")
            break
            
        while env.phase_str() == "BATTLE":
            valid = env.valid_actions()
            env.step_battle(valid[0])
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
