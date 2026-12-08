# 逐卡价值审计（现有 dump，不重训）

日期：2026-11-02 · 工具：`tools/card_value_audit.py`（测试 `tests/test_card_value_audit.py` 10 passed）

## 为什么做

用户观察到"模型特别喜欢抓铁斩波（IronWave），抓牌环节还有很大进步空间"。要把这句话变成可判定的问题，
需要一个**不重训、不改训练器**的口径。评测 dump 里每个种子都带最终卡组（`deck_cards`），所以可以在
现有数据上估计"等深度、等卡组大小时，某张牌是否与更好的结局同行"。

## 方法（以及为什么不是裸相关）

裸的"有这张牌 vs 没有"是**向上的偏倚**：只有活得久的 run 才有机会被offer到这张牌。因此：

- 分层 = **卡组长度桶**（`<=12 / 13-16 / 17-20 / 21-24 / 25+`），报 Mantel–Haenszel 优势比
  （Robins–Breslow–Greenland 方差给 95% CI），并单独报 informative 层数。
- **不用"走到的幕"做分层**：`act3_clear` 几乎等价于"到达第四幕"，按幕分层等于控掉结果本身
  （第一版就是这么写的，information 层只剩 3 个，且 strata 里大量 0/0）。正确做法是**限制人群**：
  `--min-floor 34` = 只看进了第三幕的 run，再比较有没有通关第三幕。
- 口径：`--panel-master 20261102`（600 种子固定面板），本报告用 vol4 五个 dump（c1–c5，3000 run，
  keys=0 口径）。**跨面板不可比**，与 600b 面板不可混。

**它不是因果**：策略"只在自己已经很强时才抓某张牌"会让它显得更好。读法应是
"等深度等大小下，哪些牌与成功同行"，不是"加这张牌能涨几层"。

## 结果（vol4 c1–c5，3000 run，结局 = 通关第三幕）

修复前的裸 MH（按幕×长度分层）与修复后数字方向一致，下面是修复后的：

| 牌 | MH OR（95% CI） | 出场率 | 平均份数 |
|---|---|---|---|
| Reaper | **2.37 [1.96, 2.88]** | 37.4% | 1.23 |
| DemonForm | **1.91 [1.59, 2.29]** | 39.8% | 1.43 |
| Impervious | **1.68 [1.40, 2.01]** | 32.4% | 1.30 |
| Immolate | **1.58 [1.33, 1.89]** | 36.6% | 1.32 |
| Metallicize | **1.57 [1.30, 1.89]** | 55.5% | 1.50 |
| TwinStrike | **0.71 [0.57, 0.88]** | 74.5% | **1.99** |
| RecklessCharge | **0.61 [0.46, 0.80]** | 12.1% | 1.07 |
| SeverSoul | 0.75 [0.60, 0.94] | 16.2% | 1.09 |
| Cleave | 0.81 [0.68, 0.97] | 36.6% | 1.29 |
| Anger | 0.85 [0.71, 1.00] | 51.4% | 1.39 |

人群限定为"进了第三幕"（2137 run，`--min-floor 34`）后方向不变：Reaper 2.09、DemonForm 1.69、
Metallicize 1.62、Impervious 1.52、Immolate 1.45 / RecklessCharge 0.63、TwinStrike 0.68、Cleave 0.82。

### 铁斩波本身

`--min-floor 34 --card IronWave`（1563/2137 run，**73.1% 的第三幕入场卡组里有它，平均 1.83 张**）：

| 结局 | 有它时的率 | MH OR（95% CI） |
|---|---|---|
| act3_clear | 43.6% | **1.07 [0.88, 1.31]** |
| act4_reach | 7.0% | 1.29 [0.84, 1.99] |
| heart_win | 2.4% | 1.33 [0.62, 2.81] |

⇒ **铁斩波是"中性"牌**：每个区间的 CI 都盖住 1。它不是坏牌，但它是**占位牌** —— 在 73% 的卡组里
占了 1.8 个槽位，换来的是统计上为零的边际价值。这正好解释了"为什么模型爱抓它"：
在没有"需求量/饱和"概念的值函数里，一张中性牌永远显得"多一点输出，没有坏处"。

## 与手写顾问（SpireStrategist）的交叉验证

同一批数据同时验证了那份 C# 顾问的两个结构主张（见 `2026-11-02-spirestrategist-teardown.md`）：

1. **攻击饱和是真的**：廉价攻击（TwinStrike 平均 2.0 张、Anger 1.4 张、Cleave 1.3 张、IronWave 1.8 张）
   全部 OR < 1 或 ≈ 1，而成长件与高质量格挡（DemonForm / Reaper / Impervious / Metallicize）OR 1.5–2.4。
   它的 `damage_plan.py` 用"过渡攻击共用补伤害预算"给这件事定价：第 5 张攻击牌不是在补缺口，而是在摊薄。
2. **每份衰减**：它是 `0.7**seen[name]`，第 5 张只剩 0.24 的价值。我们**没有任何**这样的结构。

## 下一步（按性价比排）

1. **剂量-反应**（`--dose`）：把"有 1 张 / 2 张 / 3+ 张"分开报。如果 OR 随份数单调下滑，就是攻击饱和的
   直接证据（比"是否有"强得多）。纯离线，无风险。
2. **角色覆盖量特征**：从卡组算 attack/block 覆盖单位（0.7 衰减、按幕归一）+ growth 件数 + 抽牌/能量密度，
   看它是否比"某张卡是否存在"更能预测 act3_clear。若信息量更高，再作为**额外输入通道**接进宏编码器
   （8–12 维小向量），而不是替换 220 槽卡直方图。
3. **不改奖励、不加手写分数**：本次审计的所有结论只用于"给学习器喂什么特征"，不用于写规则。

## 复现

```bash
# 发现所有可用 dump 与口径
.venv/Scripts/python.exe tools/card_value_audit.py --discover

# 主表（vol4 五块，3000 run）
.venv/Scripts/python.exe tools/card_value_audit.py --sources 'scratch/vol4/*.json' --top 10

# 条件设计：只看进了第三幕的 run
.venv/Scripts/python.exe tools/card_value_audit.py --sources 'scratch/vol4/*.json' --min-floor 34 --top 10

# 单卡
.venv/Scripts/python.exe tools/card_value_audit.py --sources 'scratch/vol4/*.json' --min-floor 34 --card IronWave
```

注意：控制台是 GBK，打印中文前要 `PYTHONIOENCODING=utf-8`。
