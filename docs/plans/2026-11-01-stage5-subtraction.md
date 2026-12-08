# 阶段 5 减法清单：手写层还剩什么，能不能删（2026-11-01 结案）

> 计划里的阶段 5 是「把藏在仿真器/训练器里的手写动作规则逐项定价，能删就删」。
> 本文逐项给出**定价结果或不可删的理由**；这是该阶段的结案表。

## 0. 结案表

| 手写项 | 位置 | 判决 | 依据 |
| --- | --- | --- | --- |
| `compute_campfire_gauge_loss` | `train_coevolution.py`（`--macro-campfire-gauge-coef`，默认 0.005） | **可置 0**（已实测无差别） | `t4_nohp` 臂同时把它与卡奖 gauge 归零，2400 局后纯策略 22.26 vs 保留两条的 22.36（**−0.10 ± 0.37**）；旧测量里它只占 actor 梯度 0.006x |
| `compute_card_draft_gauge_loss` | 同上（`--macro-card-gauge-coef`） | **可置 0** | 同上臂；旧测量里精确占 0 梯度 |
| `reset_campfire_action_bias`（recall 偏置） | 同上 | **保留** | 营地强制三臂 100 种子：`none` 40.65 / `smith` 35.59（−5.06 ± 1.23）/ `rest` 36.94（−3.71 ± 1.15）⇒ 拿掉偏置让策略自己选，比任何强制都差 |
| `best_purge_card_index` / `_best_purge_card_name` | `train_coevolution.py:639` / `:706` | **不能删（不是先验）** | 它是**编码保真**：Java 的 `encodeShopCandidate(3, bestPurge, ...)` 会把被移除的卡名写进 `OFF_CARD`（`AIBattleController:2186-2200`），Python 必须复现同一个 argmax，否则部署时模型看到训练中没见过的候选（审计修复 7 / M6） |
| 地图启发式 | —— | **不存在** | `slay_next/rust_engine/src` 里没有任何地图评分函数；地图节点由策略选（`[PREFLIGHT]` 遥测：`MAP` **16.11 次/局**） |
| `--macro-heart-potential`（φ） | 训练器 | **保持 0** | `tools/probe_aux_potential.py`：AUC 0.393 / Spearman −0.269（反信息），2026-10-18 已关；今晚 `[PHI/aux]` 遥测再次确认 AUC **0.338**（blind/anti） |
| `--macro-is-ratio` | 训练器 | **保持开启** | 行为策略是 ε 混合，朴素 `-log π·A` 是 μ 的梯度；`cos(朴素, IS)=0.195` |
| `--champion-loadout relics` | 训练器 | **保持** | 退火局不戴遗物会让样本落在「1 层 + 零遗物」上，配对修复 **+11.58 层** |

## 1. 结论

**阶段 5 的减法空间已经用尽**：剩下的手写项要么是**编码保真**（删了三端就对不上），要么是**已定价且划算**（recall 偏置、IS、champion loadout），要么**根本不存在**（地图启发式）。

这与今晚另外三条负结果互证：手写宏观层的三个**可选择**轴（营地 / 卡奖 / 商店移除）全部定价完毕，**没有一条是「策略明显做错、改成强制就对」**（营地 −3.7 ~ −5.1、卡奖 reorder −4.19 / price −4.34 / pick −11.36、商店移除 −1.55）。
⇒ 「手写层挡路」这条假设可以关掉；增益只能来自**学习信号本身**（`docs/plans/2026-11-01-search-caliber-saturation.md`：11.9k 局后搜索口径 +1.90 ± 0.56 是宏观层的延迟传导）。

## 2. 复现

```bash
cd /c/made_in_AI/slay
# 两条 gauge 归零 + 去 hp 项的臂（见 2026-11-01-macro-objective-arm.md）
.venv/Scripts/python.exe slay_next/training/train_coevolution.py --games 2400 --batch 64 --workers 10 \
  --mcts-sims 5 --eval-every 100000 --ckpt-dir scratch/t4_nohp --resume \
  --macro-hp-mode none --macro-campfire-gauge-coef 0 --macro-card-gauge-coef 0 ...
# 编码保真的权威参照（Java 侧）
grep -n "bestPurge" mod/src/main/java/com/stsai/AIBattleController.java
```