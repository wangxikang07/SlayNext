# 训练预算是死路：等墙钟下「多局少搜索」与「少局多搜索」都动不了楼层，冠军是更新规则的不动点

> 2026-11-01 夜。动机：备忘录 §8.1 T3（「数据体积优先」）从未被实测；计划里它是阶段 5 的第二个大项。
> 判据（计划原文）：同墙钟双臂，若「多局」不优则锁死体积优先。结果比判据更强——**两臂都不动**。

## 0. 结论先行

| 臂 | 训练局数 | 训练搜索 | 楼层（600 配对种子） | 对冠军 | 对另一臂 |
| --- | --- | --- | --- | --- | --- |
| 冠军（`checkpoints/coevolution/best_*`） | — | — | **40.24** | — | — |
| `t3_vol`（体积臂） | 2464 | 5 sims | **40.26** | **+0.02 ± 0.46** | — |
| `t3_sims2`（搜索臂，等墙钟） | 1364 | 20 sims | **39.91** | **−0.33 ± 0.45** | −0.35 ± 0.48（体积臂优） |

- 三条比较的 95% CI 全部包含 0；McNemar act3_clear：体积臂 vs 搜索臂 **69 vs 69，p=1.0000**。
- 也就是说：**约 2500 局训练把评测楼层移动了 +0.02 层**（配对 CI 半宽 0.46）。
- **T3 的判据被更强的结果覆盖**：不是「数据体积 vs 搜索预算」哪个更值钱——搜索预算这一轴确实空，而**数据体积这一轴有信号（纯策略口径 +0.56 ± 0.39 层/2464 局）但被搜索仪器吃掉**，见 §1.5。

## 1. 冠军是不动点（这是本轮真正的发现）

- `checkpoints/coevolution/best_macro.pt` 与 `best_battle.pt` 的元数据都是 **`done: 64`**、`best_floor: 41.25`
  —— 被部署的冠军是**训练跑到第 64 局时**保存的那一份，之后上千局没有一次在训练口径上打败它。
- 今晚的两条臂从这份冠军热启，各自又跑了 2464 / 1364 局（含 38 / 20 次 battle 更新、macro 每批 4 个 pass），
  在 600 配对种子的评测口径上：**+0.02 ± 0.46** 与 **−0.33 ± 0.45**。
- 加上 ep12 自己跑的 3000 局（同样没有产生更高的 `best_floor`），累计**约 5500 局**训练没有把这份权重推动一步。
- ⇒ 结论不是「训练不够」，而是**当前更新规则在这份权重附近没有可用的梯度方向**：
  要么目标函数（`--macro-hp-mode delta` 的 hp 项 + 层数 + 碎心奖金）与楼层不对齐，要么估计器把信号洗掉了。
  这也解释了为什么整晚所有「换叶子 / 换终局值 / 换卡价 / 换编码器」的改动都测不出楼层：**策略本身不动**，
  而搜索侧的量都只影响同一个不动点附近的排序。

## 1.5 权重确实动了，动的是「纯策略」，被搜索吸收掉了（本轮第二刀）

先把「没有梯度」这个解释排除掉。用 `tools/check_embedding_drift.py` 量 2464 局之后的权重位移：

- macro：15 张 ≥4 行的表 **0 DEAD / 1 LOW / 14 ACTIVE**，中位位移 3.6e-05 ~ 4.5e-03（`net.0.weight` 6.8e-04、`boss_head.0.weight` 4.5e-03）；
- battle：36 张表 **0 DEAD / 0 LOW / 36 ACTIVE**（`aux_hp_head.0.weight` 中位 1.9e-04、最大 3.7e-02）。

所以不是「梯度为零」。但搜索口径的楼层是平的（+0.02 ± 0.46）。于是换一个**更灵敏的仪器**再问一次：同一份权重，「纯策略」口径（`--mode pure`，不搜索，12/600 张分辨率不同但配对可比）下的 600 配对种子：

| 口径 | 冠军 | 体积臂（+2464 局） | 配对差 | per-seed |
| --- | --- | --- | --- | --- |
| 搜索（`--mode search --search-prior on`） | 40.24 | 40.26 | **+0.02 ± 0.46** | — |
| 纯策略（`--mode pure`） | 21.80 | **22.36** | **+0.56 ± 0.39**（t=1.45，CI [−0.20,+1.32]） | 168 胜 / 137 负 / 295 平 |

读法（三层，都要说清楚）：

1. **训练确实在改进策略**，方向为正：纯口径 +0.56 层（相对 21.80 是 +2.6%），配对 168 胜 137 负；但 CI 含 0，**不构成统计显著**，只能说「方向为正、幅度约半层」。
2. **搜索把这份改进吃掉了**：同样的权重差，搜索口径 +0.02、纯口径 +0.56。搜索（80–200 sims + 先验 + 手写宏观脚手架）给出的楼层基本由仪器决定，策略差 0.5 层落在仪器噪声里。
3. **单位成本**：2464 局 ≈ 35 分钟（10 workers）→ 每 1000 局约 **+0.23 层纯策略**。若这份线性关系成立，要在搜索口径上看见 +2 层，需要约 **9000 局**（≈2.3 小时）；今晚的 2500 局只够动 0.5 层，本来就测不出来。

⇒ 修正 §0 第 3 条的措辞：T3 不是「两轴皆空」，而是 **「搜索预算这一轴确实空；数据体积这一轴有效，但单价太贵（0.23 层/千局），今晚的量只够噪声以内」**。

**派生的一条工程建议（低成本、可立刻用）**：现在冠军挑选只用搜索口径的 `best_floor`（在 done=64 就锁死了 41.25），而搜索口径对 0.5 层的策略改进不敏感 ⇒ **真改进被丢掉**。把纯策略口径作为 `best_floor` 平局/同分时的 tiebreaker（或并行记录 `best_pure_floor`），能让这 0.23 层/千局的信号进入冠军挑选，而不是等到它攒够 2 层。
## 2. 搜索的边际成本（有用的副产品）

- 同一时刻两臂同时跑（各 10 workers，240 秒窗口）：体积臂 **+320 局**（0.75 s/局）、搜索臂 **+152 局**（1.58 s/局）。
  ⇒ 训练搜索从 5 → 20 sims（4 倍）只让每局墙钟变成 **2.1 倍**，不是 4 倍：每决策的固定开销（网络前向、观测编码、IPC）摊薄了搜索。
- 训练里 sims 不是直接用的：`train_coevolution.py:3356` 的 `scale = mcts_sims / 50.0`，走廊 Act-1 是 `30×scale`（5 sims → 3，20 sims → 12），
  精英/Boss 是 `50/120/180×scale`（5 sims → 5，20 sims → 20）。所以「20 sims 训练」实际是 Act-1 走廊 12 次落子。
- **评测口径不吃 `--mcts-sims`**：`train_coevolution.py:3392` 的 eval 分支用真实客户端的 Java 排程（80/150/200 精英 Boss、40–100 走廊），
  并覆盖调用方的 sims。这就是为什么「训练 sims 扫描」不能当评测强度旋钮，也是为什么两条臂必须用外部 600 种子评测比。

## 3. 一个必须记住的遥测口径警告

两条臂的训练期 `[RUN]` 楼层都在**同一段时间里单调下滑**（体积臂 38.3 → 29.8，搜索臂 38.4 → 29.1），
而同期评测口径的楼层纹丝不动（40.2）。⇒ **`[RUN]` 的 mean floor 是游标不是量尺**：
它随训练口径的搜索预算、探索噪声、批次大小漂移，不能用来判「权重变好还是变坏」，也不能跨臂比较。
判楼层只有一条路：固定的评测口径 + 配对种子（`tools/eval_sim_search.py --dump` + `tools/compare_evals.py --mcnemar --power`）。

## 4. 复现

```bash
cd /c/made_in_AI/slay
# 两条臂（各 10 workers 同时跑；都从冠军热启，--eval-every 关掉训练内评测以保等墙钟）
cp checkpoints/coevolution/best_macro.pt  scratch/t3_vol/latest_macro.pt
cp checkpoints/coevolution/best_battle.pt scratch/t3_vol/latest_battle.pt
.venv/Scripts/python.exe slay_next/training/train_coevolution.py --games 2400 --batch 64 --workers 10 \
  --mcts-sims 5 --eval-every 100000 --ckpt-every 2 --ckpt-dir scratch/t3_vol --resume \
  --scaffold-keys 2 --scaffold-key-mode no-ruby --scaffold-key-rotate-prob 0.2 --macro-hp-mode delta \
  --macro-heart-potential 0 --champion-loadout relics --macro-is-ratio --macro-epochs 4 --reset-campfire-action-bias recall
# 搜索臂同配置，只改 --mcts-sims 20 --games 1300 --ckpt-dir scratch/t3_sims2
# 评测（10 workers 各一条，同时跑）
.venv/Scripts/python.exe tools/eval_sim_search.py --games 600 --mode search --search-prior on --workers 10 \
  --seeds-file data/eval_seeds_600.json --macro-path scratch/t3_vol/latest_macro.pt \
  --battle-path scratch/t3_vol/latest_battle.pt --dump scratch/eval_t3_vol.json
.venv/Scripts/python.exe tools/compare_evals.py scratch/eval_t3_vol.json scratch/tv4_graded_600.json --mcnemar --power
```

## 5. 对计划的处置

- T3 关闭（不是「锁死体积优先」，而是**两轴皆空**）。今后不再用「加局数/加搜索」当改进手段，除非先证明更新规则能推动楼层。
- 阶段 5 的剩余项（手写先验减法）继续按梯度份额处理：`--macro-campfire-gauge-coef` / `--macro-card-gauge-coef`
  实测只占 actor 梯度 0.006x / 精确 0（`docs/plans/2026-10-18-optimization-pass.md`），**它们不是不动点的原因**。
- 真正待办（下一轮的第一件事）：**给「更新规则为什么推不动」定位**——候选：① 宏奖励里的 hp 项把楼层信号淹没（`--macro-hp-mode` 已有三档，可配对测）；
  ② `--macro-is-ratio` 的裁剪把梯度吃掉（实测 clip 6.9%，不高，但要看未裁剪时的梯度范数）；③ 学习率对这份权重大（3e-4，`sched_macro` 的余弦循环）；
  ④ 优势归一化把「都快到 40 层」的批内差异洗平。四条都可以用同一套 600 种子评测 + 训练期梯度统计在数小时内分辨。