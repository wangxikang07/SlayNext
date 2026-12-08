import os
import sys
import torch
import numpy as np

ROOT = r'c:\made_in_AI\slay'
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'slay_next'))
from slay_next.engine_version import guard

import sts_rust_engine as E
from slay_next.models.macro_scorer import MacroScorer
from slay_next.models.entity_transformer import EntityTransformer
from slay_next.training.train_coevolution import BATTLE_ACTION_DIM

def inspect_seed_combats(seed=20261008):
    macro_path = os.path.join(ROOT, 'checkpoints/coevolution/best_macro.pt')
    battle_path = os.path.join(ROOT, 'checkpoints/coevolution/best_battle.pt')

    ck_m = torch.load(macro_path, map_location='cpu', weights_only=False)
    macro_sd = ck_m['ema'] if 'ema' in ck_m else ck_m['net']
    macro_net = MacroScorer(obs_dim=420, desc_dim=368)
    macro_net.load_state_dict(macro_sd)
    macro_net.eval()

    ck_b = torch.load(battle_path, map_location='cpu', weights_only=False)
    battle_sd = ck_b['ema'] if 'ema' in ck_b else ck_b['model_state_dict']
    battle_net = EntityTransformer(action_dim=76)
    battle_net.load_state_dict(battle_sd)
    battle_net.eval()

    env = E.RustFullRunEnv(seed=seed, shaping_coef=0.02)
    steps = 0

    print(f"============================================================")
    print(f"Detailed Fight Stepper for Seed {seed}")
    print(f"============================================================")

    while steps < 2000:
        steps += 1
        ph = env.phase_str()
        if ph in ("GAME_OVER", "VICTORY"):
            break

        floor = env.get_current_floor()

        if ph == "BATTLE":
            hp_start = env.get_current_hp()
            is_boss = env.is_boss()
            is_elite = env.is_elite_or_boss()
            b_steps = 0
            
            # Print combat banner for Boss or Elite or Act 2
            track_fight = is_boss or is_elite or floor in (16, 22, 26, 33)
            if track_fight:
                boss_name = env.get_act_boss_name() if is_boss else ""
                ctype = "BOSS " + boss_name if is_boss else ("ELITE" if is_elite else "NORMAL")
                print(f"\n--- [Floor {floor:2d} START COMBAT: {ctype}] Player HP: {hp_start} ---")

            prev_turn = -1
            while env.phase_str() == "BATTLE" and b_steps < 150:
                b_steps += 1
                valid_actions = env.valid_actions()
                if not valid_actions:
                    break
                obs = env.get_battle_obs()
                mask = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
                mask[valid_actions] = 1.0

                # Determine policy prior
                with torch.no_grad():
                    b_dev = next(battle_net.parameters()).device
                    obs_t = torch.tensor(obs, dtype=torch.float32, device=b_dev).unsqueeze(0)
                    logits, _ = battle_net(obs_t)
                    logits_np = logits.squeeze(0).cpu().numpy()
                    masked_logits = np.where(mask > 0.5, logits_np, -1e4)
                    max_l = np.max(masked_logits)
                    exp_l = np.exp(np.clip(masked_logits - max_l, -30.0, 0.0)) * mask
                    denom = float(np.sum(exp_l))
                    policy_prior = (exp_l / denom).tolist() if denom > 1e-6 else None

                curr_sims = 80 if floor <= 16 else (150 if floor <= 33 else 200) if (is_boss or is_elite) else (40 if floor <= 16 else (80 if floor <= 33 else 100))
                mcts_aid, _ = env.get_battle_mcts(curr_sims, prior=policy_prior)
                action_to_play = mcts_aid if (0 <= mcts_aid < BATTLE_ACTION_DIM and mask[mcts_aid] > 0.5) else int(np.argmax(masked_logits))

                hp_before = env.get_current_hp()
                next_obs, reward, is_over, is_win = env.step_battle(action_to_play)
                hp_after = env.get_current_hp()

                if track_fight:
                    # Print action
                    act_name = f"Card {action_to_play}" if action_to_play < 50 else (f"Potion {action_to_play-50}" if action_to_play < 75 else "END_TURN")
                    if action_to_play == 75 or is_over:
                        dmg_turn = hp_before - hp_after
                        print(f"    Step {b_steps:2d}: {act_name} -> HP: {hp_before} -> {hp_after} (lost {dmg_turn}) | is_over={is_over}")
                    elif b_steps <= 10 or action_to_play < 50:
                        print(f"    Step {b_steps:2d}: {act_name}")

            final_hp = env.get_current_hp()
            if track_fight:
                print(f"--- [Floor {floor:2d} END COMBAT] HP: {hp_start} -> {final_hp} (Total Lost: {hp_start - final_hp}) in {b_steps} steps ---\n")
            continue

        # Macro phases
        valid_m = env.valid_actions()
        if not valid_m:
            break
        if ph == "CAMPFIRE":
            cands = [env.get_hypothetical_campfire_obs(c) for c in valid_m]
            with torch.no_grad():
                scores = macro_net(torch.tensor(np.array(cands), dtype=torch.float32)).squeeze(-1).numpy()
                best_c = valid_m[int(np.argmax(scores))]
            hp_b = env.get_current_hp()
            env.step_macro(best_c)
            hp_a = env.get_current_hp()
            action_str = "REST (+%d HP -> %d)" % (hp_a - hp_b, hp_a) if best_c == 0 else "SMITH"
            print(f"  [Floor {floor:2d} CAMPFIRE] {action_str}")
            continue
        elif ph == "CARD_REWARD":
            cands = [env.get_hypothetical_card_obs(c) for c in valid_m]
            with torch.no_grad():
                scores = macro_net(torch.tensor(np.array(cands), dtype=torch.float32)).squeeze(-1).numpy()
                best_c = valid_m[int(np.argmax(scores))]
            env.step_macro(best_c)
        elif ph == "MAP":
            cands = [env.get_hypothetical_map_obs(c) for c in valid_m]
            with torch.no_grad():
                scores = macro_net(torch.tensor(np.array(cands), dtype=torch.float32)).squeeze(-1).numpy()
                best_c = valid_m[int(np.argmax(scores))]
            env.step_macro(best_c)
        else:
            env.step_macro(valid_m[0])

if __name__ == '__main__':
    guard()
    inspect_seed_combats(20261008)
