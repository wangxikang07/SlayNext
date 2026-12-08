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

macro_path = os.path.join(ROOT, "checkpoints/coevolution/latest_macro.pt")
battle_path = os.path.join(ROOT, "checkpoints/coevolution/latest_battle.pt")
ck_m = torch.load(macro_path, map_location="cpu", weights_only=False)
macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]
ck_b = torch.load(battle_path, map_location="cpu", weights_only=False)
battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]

macro_net = MacroScorer(obs_dim=420, desc_dim=368); macro_net.load_state_dict(macro_sd); macro_net.eval()
battle_net = EntityTransformer(action_dim=76); battle_net.load_state_dict(battle_sd); battle_net.eval()

for target_seed in [20261001, 20261008, 20261015]:
    env = E.RustFullRunEnv(seed=target_seed, shaping_coef=0.02)
    path = []
    elites = 0
    while env.get_current_floor() < 17 and not env.phase_str() in ("GAME_OVER", "VICTORY"):
        ph = env.phase_str()
        fl = env.get_current_floor()
        if ph == "BATTLE":
            is_elite = env.is_elite_or_boss() and not env.is_boss()
            if is_elite: elites += 1
            # fast resolve
            while env.phase_str() == "BATTLE":
                obs = env.get_battle_obs()
                mask = np.zeros(76, dtype=np.float32)
                mask[env.valid_actions()] = 1.0
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                logits, _ = battle_net(obs_t)
                act = int(np.argmax(np.where(mask > 0.5, logits.squeeze(0).detach().numpy(), -1e4)))
                env.step_battle(act)
            continue
        kind, descs, exec_actions = build_choices(env, battle_net)
        if not descs:
            if ph == "CARD_REWARD": env.step_macro(10)
            elif ph == "SHOP": env.step_macro(99)
            else: break
            continue
        if ph == "MAP":
            # Record choice
            best_s, best_a = -1e9, exec_actions[0]
            o = obs_vec(env)
            for d, a in zip(descs, exec_actions):
                inp = torch.tensor(o + d, dtype=torch.float32).unsqueeze(0)
                s = macro_net(inp).item()
                if s > best_s: best_s = s; best_a = a
            # What room type was chosen?
            rt = env.get_map_node_room_type(best_a)
            path.append((fl, rt))
            env.step_macro(best_a)
            continue
        # other macro
        o = obs_vec(env)
        best_s, best_a = -1e9, exec_actions[0]
        for d, a in zip(descs, exec_actions):
            inp = torch.tensor(o + d, dtype=torch.float32).unsqueeze(0)
            s = macro_net(inp).item()
            if s > best_s: best_s = s; best_a = a
        env.step_macro(best_a)
    print(f"Seed {target_seed}: path len {len(path)}, elites fought: {elites}")
    print(f"  Path: {path}")
