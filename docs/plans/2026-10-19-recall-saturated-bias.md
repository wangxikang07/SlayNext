# Recall 是被一个 −35 的饱和动作偏置锁死的（2026-10-19）

状态：已定位、已修、已在训（`scratch/recall2`）
关联：`2026-10-19-key-ladder-runbook.md`、`2026-10-18-deck-building-curriculum.md`

---

## 1. 为什么这件事比碎心更重要

真实跑法要一次通关，概率是这五项相乘：

```
P(通关) = P(Act3 通关) × P(Ruby) × P(Sapphire) × P(Emerald) × P(碎心)
        = 0.40        × 0.02  × 0.27       × 0.82      × 0.15
        ≈ 0.0003   （也就是 0/200 的现实）
```

同一套权重、同一 sim（epoch 4，search 模式，30 个固定种子）：

| 权重 | 平均楼层 | 碎心（24 个真实 Act-3 通关卡组，满血入口） |
| --- | --- | --- |
| 实机部署 `checkpoints/coevolution/best_*` | 37.87 | **3/24 = 12.5%** |
| `scratch/ep6/latest_*`（epoch-4 训练后） | 36.93 | **4/24 = 16.7%** |

⇒ **心脏战不是 0，它已经有 12–17%**；而钥匙链把 0.40 × 0.02 × 0.27 × 0.82 打到 0.002。
**把 Ruby 从 0.02 提到 0.9，收益是 45 倍；把碎心从 0.15 提到 0.5 只有 3.3 倍。**
所以 `Recall` 是当前唯一的高杠杆项 —— 而它一直是 0。

## 2. 不是「探索不够」，是「价值估计被锁死」

`tools/diag_recall_credit.py` 用部署权重复现了 30 局 search 模式：

```
campfire Recall offered: 230 | taken: 0
margin_mean=-88.37 margin_max=-33.45     （Recall 分数 vs 最佳其它选项）
```

ε 探索不是没给机会：`--macro-explore symmetric` 下 Recall 每个营地有 ~2.5% 的采样概率。
问题是**分数差太离谱**，梯度永远追不上：PG 单步 ≈ lr·A ≈ 1e-5，要补 35–88 分需要 10⁵–10⁶ 个 Recall 样本。
熵正则也救不了 —— 饱和时 `p·log p → 0`，梯度正好在需要的地方消失。

## 3. 到底是哪一项在扣分：描述符归因

拿 230 条真实营地决策（`logs/recall_model.jsonl` 里有 obs 与 3 个候选描述符），离线改描述符再打分：

| 干预 | Recall 分数（均值） |
| --- | --- |
| 原样 | **−35.94** |
| 把共享的 price 特征（`floor/50`）置 0 | −39.50 |
| 把描述符换成 Smith 的（保留 Recall 的 one-hot） | −31.69 |
| **只把动作 one-hot 从 Recall 位挪到 Smith 位** | **−1.09** |

⇒ **整个 −35 全部来自「动作身份」这一位 one-hot**，与价格、与其它描述符特征无关。
换句话说：网络学到的不是「Recall 在这个局面不好」，而是「营地动作 2 一文不值」——
一个常量偏置。它来自**旧目标**：那时碎心奖金从未被支付、Act 4 几乎必死，Recall 确实等于浪费一次锻造。

## 4. 修法：删掉偏置，而不是爬出来

`--reset-campfire-action-bias`：把第一层里读取营地动作 one-hot 的那 7 列权重置 0
（同时对 live net 与 EMA shadow 生效，否则 EMA 一刷新就把旧偏置带回来），
于是**营地分数不再依赖「是哪个选项」**，Rest/Smith/Recall/Lift/Toke/Dig 必须按**当前**目标重新估值。

- 这是**对称**的：它删除一个学到的偏好，不是安装一个 —— 所以不触碰「不得为让模型按 Recall 加先验」的红线。
- 保留：卡组/遗物协同、卡奖偏好、路径选择等全部其它知识（只动 896 个参数）。
- 描述符里仍然区分 Rest（缺 HP 比例）/ Smith（可升级比例）/ Lift（Girya 计数），
  Recall 的 price 是 `floor/50`，它的价值只能从奖金里学。

同一批 230 条决策上的前后对比：

```
BEFORE  Recall margin: mean -87.32 | median -75.18 | max -33.45 | picked   0/230
AFTER   Recall margin: mean -11.56 | median  -5.69 | max  +2.93 | picked  29/230  (12.6%)
```

真实训练第一线（`keys=2`，缺 Ruby，3000 局）：

```
[BIAS-RESET] zeroed 896 first-layer weights ...
[RUN 64/3000] Act3 clear 12 (24.5%) | Act4 reach 12 | campfire rest/smith/recall/...
              31%/55%/13%/...
```

- **Act-4 入口 / Act-3 通关 = 12/12 = 100%**（之前 48%）
- Recall 从 4–5% 升到 **13%**
- 顺带一个有意思的结果：Rest 从 57% 掉到 31%、Smith 升到 55% —— 这是**重新学出来的**答案
  （卡组质量在目标里权重更高），不是任何先验。

## 5. 附带修的两件事

- **`--macro-explore-ucb-beta`**（计数式 UCB 探索）：`beta / sqrt(1+visits(phase,action))`
  加到采样 logits 上。它只提高采样概率，**单独不能**修饱和的价值估计，
  但配合重置能让冷门动作保持被尝试。注意计数必须只对**被选中的动作**加，
  否则每个选项的计数同步增长、bonus 变成常量、softmax 直接把它约掉（这个 bug 踩过一次）。
- **`--macro-explore symmetric`**：营地/宝箱共用一个 ε，不再在「Recall 可用时」单独抬到 0.30。

## 6. 下一步

1. `scratch/recall2` 跑完 3000 局，看 Recall 能否**继续**从 13% 往上走（现在 margin 只有 −11.6，梯度追得动了）。
2. 然后 `tools/run_ladder.py --start chest`：同一个手法处理宝箱（Sapphire）。
3. 最后 `keys=0` 的真实跑法 + 实机门测。
