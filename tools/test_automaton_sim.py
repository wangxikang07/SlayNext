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

# Typical Act 2 deck
deck = [
    "Strike_R", "Strike_R", "Strike_R", "Strike_R+", "Strike_R+",
    "Defend_R", "Defend_R", "Defend_R", "Defend_R+",
    "Bash", "Anger", "Anger", "PommelStrike", "Cleave",
    "Thunderclap", "TwinStrike", "IronWave", "ShrugItOff", "Hemokinesis"
]
monsters = ["BronzeAutomaton", "BronzeOrb", "BronzeOrb"]

print("=== 5 SIMULATED BATTLES AGAINST BRONZE AUTOMATON ===")
for seed in range(5):
    env = E.RustBattleEnv(deck, monsters, hp_scale=1.0, seed=12345 + seed * 100, relics=["BurningBlood"])
    obs = env.reset()
    start_hp = env.player_hp()
    steps = 0
    turns = 0
    actions_taken = []
    
    while not (env.is_victory() or env.is_defeat()) and steps < 60:
        steps += 1
        valid_actions = env.valid_actions()
        if not valid_actions:
            break
            
        mask = np.zeros(76, dtype=np.float32)
        mask[valid_actions] = 1.0
        
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            logits, _ = battle_net(obs_t)
            logits_np = logits.squeeze(0).numpy()
            masked_logits = np.where(mask > 0.5, logits_np, -1e4)
            max_l = np.max(masked_logits)
            exp_l = np.exp(np.clip(masked_logits - max_l, -30.0, 0.0)) * mask
            denom = float(np.sum(exp_l))
            prior = (exp_l / denom).tolist() if denom > 1e-6 else None
            
        # Run search with 120 sims (Act 2 Boss budget)
        aid, dist = env.run_mcts(120, 12345 + seed * 100 + steps)
        actions_taken.append(aid)
        if aid == 75:
            turns += 1
        obs, reward, done, win = env.step(aid)
        
    final_hp = env.player_hp()
    print(f"Seed {seed}: Win={env.is_victory()} | Defeat={env.is_defeat()} | Start HP={start_hp}, End HP={final_hp} (Lost {start_hp - final_hp} HP) in {turns} turns, {steps} actions")
