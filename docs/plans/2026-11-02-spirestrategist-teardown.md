# SpireStrategist 拆解（STS2 手写顾问）：能抄什么、不能抄什么

日期：2026-11-02 · 来源：`SpireStrategist-main`（v0.6.55，15 MB，140 个 .cs + 23 个 .py）

## 它是什么

杀戮尖塔 2 的本地顾问模组：把牌组/血量/遗物/金币/地图当输入，用**手写可解释启发式**给卡牌、路线、
营火、商店、事件打分，并可接管操作。README 明写 *"No online AI account... Scores are not win probabilities"*，
验证口径是「236 条核心回归 + 16 个原生 hook + 20 条奖励回放」，自己声明**不是胜率测量**。

它是 **STS2 的牌池**（五个原生角色各一套 `data/<角色>-cards-v0.111.0.json`，字段
`pool / basic{id,className,type,rarity,cost,upgradeLevel,keywords,variables} / upgraded{...}`）。
我们的引擎是 STS1 的 368 张卡 ⇒ **逐卡数值零可迁移性，只有结构可迁移**。

## 不能抄的（我们已有实验判决）

| 它的做法 | 我们的判决 |
|---|---|
| 手写宏观三轴（营地 / 卡奖 / 商店移除） | 全判负（STATE.md，2026-10） |
| 手写卡价（reorder / price / pick / legacy） | 40.24 / 36.05 / 35.90 / 28.88，全部低于 40.24 基线 |
| 复制 RNG 流做 8 节点 × 3 次供牌的前瞻（`SilentForecast`） | 对模组必要，对我们是多余：我们有完整仿真器 |
| 按角色复制整套策略（Defect / Silent / Regent / Necrobinder 各一套文件） | 维护地狱，且证明其**不可泛化**——正是我们要避免的 |
| 用人类抓取率当先验 | 它自己写了限制："不直接用持有胜率排序"，只在同稀有度/版本/难度内做有限修正。抓取率混人气与水平 |

## 值得抄的四件（都是**结构**，用作特征/先验，不是用作分数）

### ① 角色空间的"覆盖 ÷ 需求"归一 + 每份衰减 —— `tools/DefectDraft/readiness.py:1-27`

```python
attack += float(v.get('Damage',0))/10 * 0.7**seen[name]   # 同名第 k 张按 0.7^k 衰减
block  += float(v.get('Block',0))/10  * 0.7**seen[name]
ratio = known/max(1,len(deck))                            # 未知牌占比（诚实度）
return clamp(attack/8,0,1)*ratio, clamp(block/7,0,1)*ratio # 需求：进攻 8 单位、防御 7 单位
```

关键性质：**第 5 张同功能牌只值第一张的 0.7⁴ = 0.24**；刻度是"本幕需要多少"，不是"这张牌绝对多强"。
我们的宏编码器只有 220 槽原始计数 + `Linear(220,32)`（`slay_next/models/macro_scorer.py:36,95`），
**完全没有"需求量"概念** ⇒ 中性牌（如铁斩波）在值函数里永远显得"多一点输出，没有坏处"。

### ② 过渡牌的共享伤害预算 —— `tools/DefectDraft/damage_plan.py:22-27`

```python
coverage = 非基础攻击牌张数
burden = max(0, coverage-1)*.9 if act==1 else 1.5+(act-2)*1.5+min(2, coverage*.6)
parts.append(('过渡攻击共用补伤害预算，不能逐张当成新缺口', -min(6, burden)))
```

机制表述很精确：**新攻击牌不是在补缺口，是在摊薄一个已经够用的缺口**；且按幕变化（act1 每张 0.9，
act3 每张 1.5+）。这与我们的审计结果同向（见 `2026-11-02-card-value-audit.md`：廉价攻击 OR 0.61–0.85，
成长件/高质量格挡 OR 1.5–2.4）。

### ③ 加牌 / 删牌 / 升级三套独立估值 —— `docs/shared-rules.md`

> "删牌看保留价值，不能拿'再抓一张的分数'直接反推出已有核心该删。"

我们的商店移除轴翻车可能与"同一个头既给拿又给删"有关：那样删核心与删打击会被同一支梯度推着走。

### ④ 方向（archetype）由已有核心计算，且"未来组件不算当前战力" —— `tools/DefectDraft/direction.py:8-30`

```python
def evidence(names): return sum(w*min(1.5, number(n)) for n,w in names.items())  # 重复弱件不能造出成熟策略
horizon = (1-progress*0.5) if act==1 else 0.35 if act==2 else 0                    # 未来可期程度随幕衰减
affinity = 该牌所属方向的最强 evidence
```

这是"流派价值需要信用分配"的一个廉价实现：**不给手写分数，给评论家一个"当前方向 + 成熟度"的低维摘要**。
`min(1.5, n)` 是一句关键设计：重复的弱件不能靠堆数量伪装成成熟策略。

## 与我们路线的正确接法

1. 先把 ①②④ 变成**特征**（attack/block 覆盖单位、攻击饱和计数、方向 evidence），离线验证它们对
   `act3_clear` 的信息量是否高于"某张卡是否存在"。
2. 信息量更高时，作为**额外输入通道**（8–12 维）接进宏编码器 —— 不是替换 220 槽直方图，也不写进奖励。
3. ③ 作为建模原则检查：审计我们"拿/删/升级"是否共用同一个输出头。
4. **不引入任何手写权重**。这份代码的全部价值在特征词汇表，不在它的分数。

## 一句话

那份顾问是"把人类策略知识编码成公式"，我们已经在这一点上失败三次；但它把**"这个卡组的输出够不够、
多抓一张攻击值多少、当前方向是什么"**这三件事写成了可计算的量，而这三件事正是我们的评论家缺的输入。
