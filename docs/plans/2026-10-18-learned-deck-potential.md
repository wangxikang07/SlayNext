# 学出来的卡组质量势函数 φ(loadout) = P(碎心 | 卡组)

日期：2026-10-18 深夜
状态：已实现、已通过测试、已入训（`scratch/ep5`）
关联：`2026-10-18-epoch4-heart-a0-and-boss-chest.md`、`2026-10-18-act4-heart-deck-not-pilot.md`

---

## 1. 问题

墙是卡组：同一套权重，4 个 Act-3 通关卡组回放 6/12 = 50%，其余 20 个 0/74，独立
held-out 18 池 0/90。而 +3.0 碎心奖金是**一次性**的，只在最后一条 macro 记录上支付，
所以一个"抽牌引擎/DemonForm+"级别的卡奖决策要等 ~70 步才拿到它的信用，噪声完全淹没
信号。每 64 局只有 2–3 次碎心，于是策略每批都在**追那两三条特殊轨迹**。

这就是需要 PBRS（势函数塑形）的原因。但势函数必须能"看见"卡组质量。

## 2. 两个势函数来源，一个能用、一个不能用

### 2.1 critic 的 aux 头 —— 实测**反信息**，已抛弃

`--macro-heart-potential` 原本拿 `macro_critic.predict_boss_survival()[3]` 当 φ。
`tools/probe_aux_potential.py` 在 24 个真实 Act-3 通关 loadout × 4 局上实测：

| 指标 | 值 |
| --- | --- |
| Act-4 入口 φ 均值 | **0.0052**（实况 20.8%） |
| AUC（φ → 是否碎心） | **0.393** |
| Spearman（φ → 每 loadout 胜率） | **−0.269** |

最刺眼的是：回放 **4/4 全胜**的三个 loadout 得分 0.0023 / 0.0037 / 0.0073，而 0/4 的
输家最高 0.0104 —— **赢的卡组被打了最低分**。

这不是"分布外"能解释的。新增的 `[AUX]` 每 4 批遥测（最近 800 个 Act-4 入口）在
keys=3 课程下（Act-4 状态**在分布内**）复测：

```
[AUX 3328/8000] P_aux@Act4 over last 577 Act-4 entries | mean pred 0.0039 | realised 20.6% | AUC 0.345
[AUX 3584/8000] P_aux@Act4 over last 624 Act-4 entries | mean pred 0.0039 | realised 20.8% | AUC 0.340
```

⇒ 在线 AUC 0.34，比离线更差。**势函数比瞎猜还差不是"无害"**：telescope 保住了
episode 总和（只差 −φ(s₀)），所以最优策略不变，但它把**步内信用沿着一条与真相
负相关的轴**重新分配 —— 恰好是"卡组质量"这条轴。所以 `--macro-heart-potential`
在 aux 源上必须保持 0。

### 2.2 从**结果**拟合 —— 能用的那个

`champion_decks.json` 里每个跑到 35 层以上的局都存了 `deck / relics / floor / is_win`。
在 keys=3 课程下 `is_win` 就是**碎心**。于是这个池就是一个**自带标签、还在长大的**
数据集：(loadout → 有没有杀掉心脏)。

`tools/fit_deck_potential.py` 在上面拟合 L2 逻辑回归：

```
[DECK-PHI] n=98 Act-3-clear decks | heart wins 25 (25.5%)
[DECK-PHI] 5-fold CV AUC = 0.700
phi on observed decks: p10 0.021 | p50 0.064 | p90 0.953
```

特征就是 macro 观测的卡/遗物块（`obs[14:234]` 卡牌计数、`obs[234:412]` 遗物指示），
所以**权重能直接作用在 macro obs 上**，rollout 里不需要任何额外记账，而且 φ 只在
"决策真的改了卡组/遗物"的那些步上变 —— 正好是稀疏奖金够不到的那些决策。

**它自己重新发现了人类共识**（没有任何卡表先验）：

| 特征 | w |
| --- | --- |
| `TUNGSTENROD`（钨钢棒：每次失血 −1，**完全抵消心脏的 Beat of Death 1**） | +0.97 |
| `demonform+` | +0.94 |
| `impervious+` | +0.82 |
| `SNECKOEYE`（每回合抽 7） | +0.78 |
| `COFFEEDRIPPER` / `pommelstrike+` / `SELFFORMINGCLAY` | +0.73 / +0.67 / +0.53 |
| `girya` / `CHARONSASHES` / `FUSIONHAMMER` / `RUNICPYRAMID` | −0.6 ~ −0.7 |

单变量口径同样干净：`TUNGSTENROD` 出现时碎心率 42.9%（比基线 +22.1pp）、
`pocketwatch` +21.4pp、`torii` +20.9pp、`limitbreak+` +14.6pp。

**卡组尺寸混淆已修**：早期版本用原始 1/7 计数当特征，于是"30 张牌"永远比"10 张牌"
分高，塑形会奖励**见牌就抓**。现在卡牌特征归一化成**占比**（拟合与打分两端都用
"封顶槽位和"求分母，两边逐位一致），`starter*3`（臃肿版）得分 0.0002 < `starter`
0.0006，不再奖励摊大饼。CV AUC 也从 0.669 → **0.700**。

## 3. 接法（区间用现有 `apply_heart_potential`）

```
r_t = floor_t + hp_t + γ·φ(s_{t+1}) − φ(s_t),      φ(terminal) = 3.0 若碎心，否则 0
```

这是**替换**终端奖金而不是叠加：任何固定 φ 下，discounted episode 总和
= `γ^T·φ_T − φ(s_0)`，即 `3.0 − φ(s_0)`（碎心局）/ `−φ(s_0)`（失败局），
**奖金一分不多一分不少**，只是把信用从终端那一步摊到建卡的每一步上。有单测
（`tests/test_deck_potential.py::test_telescope_preserves_the_bounty_with_a_deck_potential`）
逐位钉住这个恒等式，以及"卡组没变的步塑形项恒为 (γ−1)φ"。

开关：
- `--macro-deck-potential data/deck_potential.json`（势函数来源，优先于 aux）
- `--macro-heart-potential 3.0`（系数；`[REWARD]` 行会打印 `source=deck`）

## 4. 验证

- `tests/test_deck_potential.py` 7 个：编码往返、**卡组尺寸归一化**、原始计数模式、
  遗物指示、spec 校验（kind/长度）、telescope 恒等式、以及**对已发布拟合**的抽查
  （钨钢棒 + SneckoEye 的 φ 必须高于起始卡组）。
- 冒烟跑（64 局，epoch 4 sim）：`source=deck`，无 `[PBRS][WARN]`，
  `[RUN] P_aux@Act4 0.225 (n=8)`（之前是 0.004），`[REWARD] floor 34.29 (102.3%) |
  hp −3.77 (−11.2%) | win 3.000 (8.9%)`。
- 全量 Python：**225 passed / 1 skipped**。

## 5. 纪元 4 第一段训练（`scratch/ep4`，4200 局）的结论

**没有退化** —— 这是一次跨纪元对比陷阱。`[EVAL-CALIBER] 41.03` 与记录里的
`best_score 44.37` 是**不同种子集、不同纪元**的数字，不可比。同种子配对口径
（`tools/eval_sim_search.py --mode search`，30 局，epoch 4）：

| 权重 | Avg Floor |
| --- | --- |
| `scratch/deck4/latest_*`（开跑前） | **38.70** |
| `scratch/ep4/latest_*`（跑 4200 局后） | **39.50** |

⇒ **+0.80 层**。所以 `--scaffold-keys 3` 课程对标准局至少不是负收益，可以继续。
（注意：不带 `--grant-keys` 的 eval 结构性进不了 Act 4，所以这批数字只反映 1–51 层。）

## 6. 卡组到底差在哪：尺寸/升级都不是判别轴（2026-10-19，875 个 Act-4 入口）

`--deck-log` 攒到 875 个真的进了第四幕的卡组（163 胜 = 18.6%）后，做一个最朴素的三分位对照：

| 分组 | 碎心率 |
| --- | --- |
| 小卡组 22–29 张 | 48/291 = **16.5%** |
| 中卡组 29–32 张 | 61/291 = **21.0%** |
| 大卡组 32–41 张 | 54/293 = **18.4%** |
| 升级少（2–7） | 51/291 = 17.5% |
| 升级中（7–10） | 55/291 = 18.9% |
| 升级多（10–28） | 57/293 = **19.5%** |

胜/负两组的卡组尺寸中位数都是 **30 张**，平均升级数 9.3 vs 9.2，遗物 14.0 vs 13.3。

⇒ **「精简卡组」不是这里的杠杆**，升级只有很弱的单调正效应（+2pp）。判别力全在**卡牌身份**上
（φ 的 CV AUC 0.786，靠的正是逐卡权重）。这也说明两件事：
1. 不要给策略加任何"少抓牌/精简"的先验 —— 数据不支持；
2. Recall（用掉一次营地机会 = 少一次锻造）确有真实机会成本（~2pp 量级），
   所以它的 EV 必须靠碎心奖金来付，这也解释了为什么 Recall 学得慢。

## 7. 训练中途重拟合 φ 会让目标**非平稳**，实测有害（2026-10-19 夜）

`--macro-deck-potential-refit-every 500` 本意是让 φ 跟上策略，但 φ 出现在**奖励函数**里：
每 500 局换一次 φ，就是每 500 局换一次目标函数，价值函数与优势估计一直在追一个移动靶。

两条臂，**同一个热启动点（elite3）**、其余配置完全相同：

| 臂 | 重拟合 | Act-1/2/3 EMA（起 → 止） | 结果 |
| --- | --- | --- | --- |
| `elite4`（4000 局） | 7 次 | 86.7/58.8/26.8 → **85.8/54.2/24.5** | 三项全**降**，caliber 41.7→38.0 |
| `hold1`（2500 局） | **0 次（冻结）** | 87.0/59.0/27.0 → **89.3/62.0/29.3** | 三项全**升**（768 局时） |

⇒ **φ 应当在两次训练之间重拟合，不要在训练中途频繁换。**
冻结不是「放弃更新」：池子照样长（`--deck-log`），下一轮开跑前重跑
`tools/fit_deck_potential.py --pool scratch/deck_log.jsonl --save data/deck_potential.json`
即可 —— 现在那一版是 **2671 张卡组 / 528 胜，CV AUC 0.824**（p10/p50/p90 = 0.096/0.178/0.325）。

`elite4` 是本轮唯一一条「跑得更久反而更差」的记录，值得留档：4000 局里
Act-2 通关 58.8% → 54.2%，同期 φ 换了 7 版。

## 8. 下一步

1. `scratch/ep5` 在跑（ep4 热启动 + 卡组势函数）。判据：`[RUN] HEART WIN` 的
   **每 Act-4 入口胜率**、`[REWARD]` 里 floor/hp/win 的配比、以及配对口径的
   `eval_sim_search` 楼层不低于 ep4 的 39.50。
2. **周期重拟合** φ：池子随训练长大，φ 会过时。目前是人工节奏（重跑
   `fit_deck_potential.py` 后重启），落地后可做成 `--macro-deck-potential-refit-every N`。
3. 卡组势函数稳定后，再回到钥匙阶梯：`--scaffold-key-mode no-ruby` → Recall
   → `no-sapphire` → 宝箱 → keys=1 → keys=0 → 实机门测。
