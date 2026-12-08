"""Run 200 full procedural runs to accurately calculate the average floor reached and survival distribution across all 3 Acts (51 Floors)."""

import sts_rust_engine
import numpy as np
import time

def evaluate_floor_exploration(num_runs=200, mcts_sims=30):
    print(f"==========================================================================")
    print(f"SLAYNEXT 2.0 FULL 3-ACT (51 FLOORS) EXPLORATION EVALUATION (100% Full Official Benchmark)")
    print(f"Simulating {num_runs} Full Procedural Runs across Act 1 -> Act 2 -> Act 3 (51 Floors)...")
    print(f"==========================================================================")
    
    floors = []
    wins = []
    final_hps = []
    battles_won_list = []
    
    t0 = time.time()
    for i in range(num_runs):
        seed = 100000 + i * 37
        run_env = sts_rust_engine.RustFullRunEnv(seed=seed)
        won, floor_reached, final_hp, battles = run_env.simulate_full_run(mcts_sims=mcts_sims)
        
        floors.append(floor_reached)
        wins.append(won)
        final_hps.append(final_hp)
        battles_won_list.append(battles)
        
        if (i + 1) % 50 == 0 or (i + 1) == num_runs:
            curr_avg = np.mean(floors)
            curr_act1 = np.mean(np.array(floors) >= 16) * 100.0
            curr_act2 = np.mean(np.array(floors) >= 33) * 100.0
            curr_wr = np.mean(wins) * 100.0
            print(f"[{i+1:3d}/{num_runs}] Avg Floor: {curr_avg:.2f}/51 | Act 1 Pass: {curr_act1:.1f}% | Act 2 Pass: {curr_act2:.1f}% | Full Win: {curr_wr:.1f}%")
            
    t1 = time.time()
    elapsed = t1 - t0
    
    floors = np.array(floors)
    wins = np.array(wins)
    final_hps = np.array(final_hps)
    
    avg_floor = np.mean(floors)
    median_floor = np.median(floors)
    act1_pass = np.mean(floors >= 16) * 100.0
    act2_pass = np.mean(floors >= 33) * 100.0
    win_rate = np.mean(wins) * 100.0
    
    print("\n" + "=" * 60)
    print("[RESULT] FULL-RUN 3-ACT STATISTICAL EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total Runs (总测试局数)        : {num_runs} 局")
    print(f"Elapsed Time (总耗时)          : {elapsed:.2f} 秒 ({num_runs / elapsed:.1f} 局/秒)")
    print(f"Mean Floor (平均探索层数)      : {avg_floor:.2f} / 51 层")
    print(f"Median Floor (中位数探索层数)  : {median_floor:.1f} 层")
    print(f"Act 1 Pass Rate (第一幕通关率) : {act1_pass:.1f}% (第16层Boss)")
    print(f"Act 2 Pass Rate (第二幕通关率) : {act2_pass:.1f}% (第33层Boss)")
    print(f"Act 3 Full Win Rate (三幕全通) : {win_rate:.1f}% (第51层Boss)")
    print(f"Avg Battles Won (平均获胜战斗) : {np.mean(battles_won_list):.2f} 场")
    
    print("\n--- Act 阶梯式到达分布 ---")
    print(f"Act 1 (1~16层)  到达率: 100.0% | 成功突围至 Act 2: {act1_pass:.1f}%")
    print(f"Act 2 (17~33层) 到达率: {act1_pass:5.1f}% | 成功突围至 Act 3: {act2_pass:.1f}%")
    print(f"Act 3 (34~51层) 到达率: {act2_pass:5.1f}% | 成功全通杀穿尖塔: {win_rate:.1f}%")

    return {
        "avg_floor": avg_floor,
        "median_floor": median_floor,
        "act1_pass": act1_pass,
        "act2_pass": act2_pass,
        "win_rate": win_rate,
        "num_runs": num_runs,
        "elapsed": elapsed
    }

if __name__ == "__main__":
    evaluate_floor_exploration(200, 30)
