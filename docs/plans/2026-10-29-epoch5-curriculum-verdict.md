# epoch5 之后「卡组课程在退」的判定（2026-10-29）

> 触发：交接清单复核时发现 epoch5 之后的两个训练日志（`scratch/ep7_gate_long.log`、`scratch/ep8_replay.log`）都给出
> mean floor 35–37、Act-3 通关 11–12%、碎心 0.005–0.016，而 epoch4 时代的 deck4 跑法是 Act-3 20.3% / 碎心 7.7%。
> 结论被写成「epoch5 把 Boss 遗物改成学习相位，卡组课程退步了」。本文档用同一批固定种子把这件事测清楚。

## 0. 结论先行

1. **对从 epoch4 权重热启动的策略，epoch5 规则没有让它变差**：同一批 30 个固定种子、同一引擎，
   epoch4 血统（`best_macro.pt`）42.77 层，epoch5 训练 128 局后的权重 43.00 层，配对差 **+0.23 ± 2.34**（t=0.10）。
2. **退步的是盘上那套部署血统**：`checkpoints/coevolution/latest_macro.pt`（epoch2 血统，记录 best_floor 45.0）
   在 epoch5 规则下只有 **35.07 层**，与 epoch4 血统配对差 **−7.70 ± 2.90**（t=2.66，19 胜 6 负 5 平，95% CI [−13.37, −2.03]）。
   它的 45.0 是在 `fidelity36` 规则下得到的，跨纪元没有迁移过来。
3. **「训练日志的层数」和「评测层数」不是一个口径**，差 7–8 层不是退步而是测量：`tools/eval_sim_search.py`
   在 `--mode search` 下**忽略 `--sims`**，用的是 Java 对齐的固定预算（elite/boss 80/150/200 次），
   而训练 rollout 是 5 次。同一套权重：训练 `[RUN]` 35.70，评测 43.00。

## 1. 测量（全部可复现）

固定种子 = `tools/eval_sim_search.py` 内建 `20261001 + 7i`（i=0..29），mode=search，12 workers，epoch5 引擎
（`SIM_VERSION=fidelity39-boss-relic-epoch5`）。三份 dump：`scratch/eval_ep4.json`、`scratch/eval_deployed.json`、
`scratch/eval_ep5.json`。

| 权重 | 说明 | mean floor | Act-3 通关 (floor≥51) | Act-4 | 碎心 | 平均残血 |
|---|---|---|---|---|---|---|
| `checkpoints/coevolution/best_macro.pt` | epoch4 血统，记录 41.25 | **42.77** | 7/30 | 0 | 0 | 11.5 |
| `checkpoints/coevolution/latest_macro.pt` | 盘上部署血统，记录 45.0（epoch2） | **35.07** | 2/30 | 0 | 0 | 4.4 |
| `scratch/ep8_replay/latest_macro.pt` | epoch5 训练 128 局（从 epoch4 血统热启动） | **43.00** | 6/30 | 1 | 0 | 11.3 |

配对（同一 seed 相减，工具 `tools/compare_evals.py`）：

- epoch5 训练 − epoch4 血统 = **+0.23 ± 2.34**（t=0.10；9 胜 / 8 负 / 13 平）⇒ 无差别。
- epoch4 血统 − 部署血统 = **+7.70 ± 2.90**（t=2.66；19 胜 / 6 负 / 5 平）⇒ 部署血统显著更差。

**精度提醒**：配对差的标准差是 **12 层**，30 个种子的 95% CI 半宽 ≈ 5.7 层。这个样本量只能分辨 6 层以上的差别；
想判定 2 层需要约 280 个种子。所以单批均值差 1–2 层在这里没有意义，必须用配对 dump（这也是新工具存在的理由）。

## 2. 为什么「看起来在退」

三个口径被混在一起减：

| 口径 | 来源 | 每局搜索预算 | 噪声 |
|---|---|---|---|
| 训练 `[RUN]` | `train_coevolution.py` 每批 64 局 | **5 sims** + 温度 1.05 + ε 探索 | 单批 ±2 层 |
| 仿真评测 | `tools/eval_sim_search.py --mode search` | **固定 80/150/200**（`--sims` 被忽略） | 30 种子 ±4.3 层 |
| 实机门测 | `scripts/real_gate.py` 2×25 | 真实游戏 | ±2 层/批 |

同一套权重在这三个口径下给出的数字本来就不同（ep8 权重：训练 35.70 / 评测 43.00），因此
「deck4 的 20.3%」与「ep7 的 11.7%」若分别来自训练口径，就只能当趋势看，不能当结论。
而**同口径（训练 5 sims、32 局）在今天重测**：epoch4 血统 Act-3 通关 6/32 = 18.8%（≈ deck4 的 20.3%），
部署血统 0/32 —— 退步属于部署血统，不属于 epoch5 规则本身。

## 3. 机制线索（部署血统到底差在哪）

同一口径下各打 32 局（`scratch/probe_dep.out` / `scratch/probe_ep4.out`，`--scaffold-keys 3`）：

| 观测 | 部署血统 | epoch4 血统 | 口径 |
|---|---|---|---|
| Boss 遗物 Top5 | **Ectoplasm 8, Sozu 8**, SlaversCollar 7, CallingBell 3, Astrolabe 2 | SlaversCollar 8, Ectoplasm 7, PhilosophersStone 7, Astrolabe 4, BlackStar 4 | 训练探针 32 局 |
| 拿牌率 / 卡组大小 | **96%** / 28.4 张 | 66% / 22.7 张 | 训练探针 32 局 |
| Act-3 通关 (floor≥51) | 0/32 | 6/32 | 训练探针 32 局 |
| Act-2 到达 (floor≥17) | 25/30 | 28/30 | 评测 30 种子 |
| Act-3 到达 (floor≥34) | **12/30** | 22/30 | 评测 30 种子 |

- 部署血统在**第一幕 Boss 的三选一**里 39 次里 16 次拿 Ectoplasm/Sozu（41%），这两个都是**永久经济残疾**
  （无金币 / 无药水）；它同时把 96% 的卡奖都吃掉，卡组涨到 28 张。两条叠加正好打在 Act 2 上（Act-2→Act-3 掉 10 个种子）。
- epoch4 血统的分布里 Sozu 根本没进前五。也就是说：**epoch5 让「第一幕 Boss 之后的一次永久构筑决策」从引擎暗箱
  变成了策略自己的选择**，没在这个相位上训练过的权重会当场把整局经济打残。这不是规则 bug，是**能力缺口**。
- 也说明 epoch5 的设计意图（让梯度穿过真实的遗物选择）是对的：该相位确实是高杠杆的，只是旧权重在上面是零样本。

## 4. 结论

- **撤回**「epoch5 之后卡组课程退步」的判断：证据不成立，被减掉的是两个不同口径（顺带也是两套不同权重）。
- **保留**一条真问题：盘上部署血统（`latest_macro.pt`，epoch2）在 epoch5 规则下是三个候选中**最差**的，
  而它的 45.0 是 epoch2 时代的记录值。**下一次部署绝不能沿用它**，应从 epoch5 一致的血统导出
  （`best_macro.pt` 或 epoch5 训练产物），并在 `scripts/deploy_model.py` 的 `buildinfo` 里带上 sim_version
  （已由身份守卫读取，`scripts/real_gate.py` 会拒绝与旧基线相减）。
- 门测基线 `42.98` 是 `fidelity30` 时代、且属于另一套权重，仍需按 `docs/STATE.md` §3 的规则**同种子重测**后才有基线。

## 5. 复现命令

```bash
# 三份 dump（每份约 2 分钟，12 workers）
.venv/Scripts/python.exe tools/eval_sim_search.py --games 30 --mode search --workers 12 \
  --macro-path checkpoints/coevolution/best_macro.pt \
  --battle-path checkpoints/coevolution/best_battle.pt --dump scratch/eval_ep4.json
.venv/Scripts/python.exe tools/eval_sim_search.py --games 30 --mode search --workers 12 \
  --macro-path checkpoints/coevolution/latest_macro.pt \
  --battle-path checkpoints/coevolution/latest_battle.pt --dump scratch/eval_deployed.json
.venv/Scripts/python.exe tools/eval_sim_search.py --games 30 --mode search --workers 12 \
  --macro-path scratch/ep8_replay/latest_macro.pt \
  --battle-path scratch/ep8_replay/latest_battle.pt --dump scratch/eval_ep5.json

# 配对比较（同 seed 相减 + funnel + 判定）
.venv/Scripts/python.exe tools/compare_evals.py scratch/eval_ep4.json scratch/eval_deployed.json \
  --label-a epoch4 --label-b deployed
```

## 6. 本次顺带补的测量工具

- `tools/compare_evals.py`：两份 dump 的**配对**比较（mean diff / SE / t / 95% CI / 胜负平 / funnel 计数），
  并拒绝把不同 `SIM_VERSION` 的两份 dump 说成「同一场游戏的两个策略」；测试 `tests/test_compare_evals.py`（6 条）。
- `[RUN]` / `[RUN-CUM]` 的 Boss 遗物**身份**直方图（此前只有计数），见提交 `58574f0`。

## 7. 补测：512 局 epoch5 训练能不能改观？（2026-10-29 12:45，`scratch/ep9_verify`）

命令：`--games 512 --batch 64 --workers 12 --mcts-sims 5 --scaffold-keys 3 --macro-hp-mode delta --macro-heart-potential 0 --ckpt-every 8 --load-macro checkpoints/coevolution/best_macro.pt`，跑完用同一套 30 种子评测（`scratch/eval_ep9.json`）。

| 口径 | 结果 |
|---|---|
| **评测口径**（search，30 种子） | **43.87 层**（8/30 Act-3 通关、1 个进 Act-4、平均残血 14.2）；与 `best_macro` 的 42.77 配对差 **+1.10 ± 2.22**（t=0.50）⇒ **在噪声内** |
| 训练口径（5 sims，8 批 ≈55 局/批，合池 435 局） | floor 36.95 → 31.08；逐批 Act-3 通关 14.1 / 12.5 / 30.6 / 3.8 / 14.5 / 8.3 / 7.7 / 4.0 %；合池 **12.0%** |
| 碎心（训练口径） | **8/435 = 1.84%**（首批 1/64 = 1.56%，无变化） |
| 训练 EMA | Act-3 23.2% → 19.6%，Act-2 55.5% → 52.2%，A4 14.1% → 13.2%（512 局内单调缓降） |

三条读数：

1. **评测口径没有被练坏**：+1.10 层落在 ±2.22 的噪声里，而 30 个配对种子的分辨率只有 ~6 层 ⇒ 这份数据**无法回答「epoch5 训练是否有效」**，只能回答「没有把它练坏」。
2. **训练口径在 512 局内缓慢向下漂**（Act-3 EMA −3.6pp，floor 36.95→31.08）。形状与 `scratch/ep7_gate_long.log` / `scratch/ep8_replay.log` 一致——三者都是从收敛点热启动的短跑 ⇒ 早先读到的「35–37 层、11–12%」更像**热启动后学习率/温度尚未平衡的漂移**，而不是规则回归。要证实需 2000+ 局并配一次 bLR 双臂。
3. **Boss 遗物相位确实在被采样**：8 批共 **626 次三选一**（95/批、≈1.5 局/次），但 Ectoplasm+Sozu 的批内份额没有下降趋势（23% / 15% / … / 26%）。对这个相位，楼层是**低效度量**：它的有效样本量（626 次决策）远大于楼层信号的样本量（435 局、配对 sd 12 层）。

**建议的下一步（二选一）**：

- **A. 廉价且判别力高一个量级**：给 `[RUN]` 加显式字段 `| econ relics Ectoplasm+Sozu k/n (p%)`（纯遥测，不改奖励）。626 次三选一上的标准误 ≈1.6pp，能分辨 5pp 的变化；楼层要分辨 2 层需要 ~280 个配对种子。
- **B. 直接下结论**：`--games 2000`（约 65 分钟）+ 100 个配对种子的评测（分辨率 2.35 层），与 `best_macro` 配对比较。若 CI 仍含 0，就说明「epoch5 的规则改动在这个训练预算下对策略无可测影响」，此后算力应投到卡组课程（keys=2 缺 sapphire），而不是继续磨 epoch5。
