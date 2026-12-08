# 宏奖励去掉 hp 项：纯策略口径 +0.46 ± 0.38 层，与保留 hp 项（+0.56 ± 0.39）分不开

> 2026-11-01 05:00–05:40。动机：`docs/plans/2026-11-01-training-budget.md` §1 发现「2464 局训练动不了搜索口径的楼层」，
> 而宏奖励里 hp 项占了旧目标的 83%（`docs/plans/2026-10-18-optimization-pass.md`），第一大嫌疑就是「hp 项把楼层信号淹没」。
> 这一刀把它直接拿掉，用更灵敏的纯策略口径看训练到底学到什么。

## 0. 结论先行

| 臂 | 目标 | 训练局数 | 纯策略楼层（600 配对种子） | 对冠军 | 对体积臂 |
| --- | --- | --- | --- | --- | --- |
| 冠军（未训练） | — | — | **21.80** | — | — |
| `t3_vol` | `--macro-hp-mode delta` | 2464 | **22.36** | +0.56 ± 0.39 | — |
| `t4_nohp` | `--macro-hp-mode none` | 2400 | **22.26** | +0.46 ± 0.38 | **−0.10 ± 0.37** |

- 两臂**训练量几乎相同**（2464 vs 2400 局），只差宏奖励里有没有 hp 项（日志 `[REWARD] macro hp term: mode=none coef=0.080 ... hp 0.000 (0.0%)` 确认 hp 项真的归零）。
- 结果：**+0.56 vs +0.46，彼此差 −0.10 ± 0.37（CI [−0.83,+0.64]）**，per-seed 170/154/276。⇒ **hp 项不是「淹没楼层信号」的元凶**：拿掉它，策略学到的量一模一样。
- 顺带把 §8.1 的手写先验减法（`--macro-campfire-gauge-coef 0 --macro-card-gauge-coef 0`，实测只占 actor 梯度 0.006x / 精确 0）也一起在这条臂里关掉了，**同样测不出差别**。

## 1. 为什么这条负结果有用

- 它一次关掉了「训练推不动」的两个最容易动手的解释：① 宏奖励的 hp 项淹楼层（否）；② 两条手写 gauge 损失挡路（否）。
- 剩下的解释集中在**估计器/优化器**（IS 裁剪、lr、优势归一化）与**单价**（每 1000 局只值 0.23 层纯策略）两处，前者可以靠开关继续切片，后者只能靠训练量。
- 与同期的 `docs/plans/2026-11-01-training-budget.md` §1.5 合读：**权重在动、策略在小幅变好（+0.5 层/2400 局）、搜索口径看不出来**。所以「训不出来」不是目标函数里哪一项写错了，而是**每单位算力买到的楼层太少**。

## 2. 复现

```bash
cd /c/made_in_AI/slay
mkdir -p scratch/t4_nohp && cp checkpoints/coevolution/best_macro.pt  scratch/t4_nohp/latest_macro.pt
cp checkpoints/coevolution/best_battle.pt scratch/t4_nohp/latest_battle.pt
.venv/Scripts/python.exe slay_next/training/train_coevolution.py --games 2400 --batch 64 --workers 10 \
  --mcts-sims 5 --eval-every 100000 --ckpt-every 2 --ckpt-dir scratch/t4_nohp --resume \
  --scaffold-keys 2 --scaffold-key-mode no-ruby --scaffold-key-rotate-prob 0.2 \
  --macro-hp-mode none --macro-heart-potential 0 --champion-loadout relics --macro-is-ratio \
  --macro-epochs 4 --reset-campfire-action-bias recall \
  --macro-campfire-gauge-coef 0 --macro-card-gauge-coef 0
# 纯策略口径（不搜索，600 配对种子）
.venv/Scripts/python.exe tools/eval_sim_search.py --games 600 --mode pure --workers 6 \
  --seeds-file data/eval_seeds_600.json --macro-path scratch/t4_nohp/latest_macro.pt \
  --battle-path scratch/t4_nohp/latest_battle.pt --dump scratch/pure_nohp_600.json
.venv/Scripts/python.exe tools/compare_evals.py scratch/pure_nohp_600.json scratch/pure_vol_600.json --power
```

## 3. 处置

- `--macro-hp-mode` 保持默认 `delta`（本臂没有给出改默认值的理由；`none` 也没坏处，可作为将来的正则化选项）。
- 阶段 5 的「手写先验减法」在这一臂里顺带完成了一半：gauge 两条关掉不损失，可安全默认 0（但也不必改，因为它不是瓶颈）。
- 下一刀应切**估计器**：`--macro-is-ratio` 的裁剪比例（实测 clip 3.1%–6.9%）、lr 3e-4、以及优势按批归一化是否把「都快到 40 层」的批内差异洗平——三者都能用同一套纯策略口径在 ~40 分钟内分辨。