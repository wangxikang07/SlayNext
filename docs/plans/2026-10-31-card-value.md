# 卡值多少钱：引擎地面真值，以及策略是否同意

2026-10-31。状态：探针可跑，首轮数字已出。

## 0. 结论先行

- 引擎能给一张卡定价，而且价格分得开：同一批 24 个真实决策上，`Bludgeon +26.1`、`Combust+ +23.9`、`Hemokinesis+ +22.3` … 到 `BodySlam −12.3`、`TrueGrit+ −11.4`（分数单位 = 每次胜利 100 + 剩余血量，配对同种子）。
- **宏观策略的候选排序与引擎值几乎不相关**：Kendall tau 均值 **−0.083**（中位 −0.333），top-1 与引擎一致 **6/24 = 25%**（随机是 33%）。
- 因此「卡奖只看一个 one-hot、卡组直方图只到 3.11 个自由度」不再只是表征测量，它有了下游证据：**策略对候选卡的排序没有一个可测的正确性**。按 2026-10-31 的预注册判据（接近随机 ⇒ 结构合理），这授权了结构性改造。

## 1. 为什么需要地面真值

牌是这局的胜负手：100 局评测里 66 局死在 Boss 房；同一副 22 张牌未升级在 Act-2 Slavers 只赢 0.8%，全升级赢 80%。但「哪张牌更好」在项目里从未被独立测量过——卡奖决策的观测只有一个 one-hot（`train_coevolution.py:780-796`），而卡组进策略的通道是 `macro_scorer.py:348` 的 `Linear(220, 32)`，真实卡组在这条通道上只有 3.11 个自由度（天花板 6.34）。

所以在动三端结构之前先造一把尺子：给定一副真牌、一场真战斗，加一张牌的边际价值是多少。

## 2. 方法

1. `STS_DUMP_CARDREW=<path>` 让 trainer 在每个 CARD_REWARD 决策前写一行 `{deck, cands, scores, chosen}`（`slay_next/training/train_coevolution.py`，异常的放弃）。
2. `tools/probe_card_value.py` 取回放里最大的 N 副牌（一决策一副，按牌数排序去重），每副牌**只评它当时真被提供的那 3 张**。
3. Rust 端 `mcts::greedy_baseline::card_value_probe`（`slay_next/rust_engine/src/mcts.rs`）读 `STS_CARD_PROBE_IN` 的 spec，用 `Game::new` + `rollout_trace` 跑整场贪心：先 BASE（不加牌），再每张候选各加一张。
4. **每副牌自己挑对手**：在 `Cultist → JawWorm → GremlinNob → Hexaghost → SlimeBoss → Slavers` 这条难度阶梯上，用 20 局校准，选基础胜率最接近 50% 的那一场。理由见 §4。
5. **配对**：同一个 seed 下 with 与 base 各出一分，`score = 100·胜 + 剩余血量`，报的是配对差的均值与 SE。40 局的胜率自带 ±8pp 的 SE，比要找的效应还大，不能用。

## 3. 首轮数字

样本：8 局评测（ep12 权重、`data/confirm_seeds_100.json`、search、prior on）→ 160 个卡奖决策 → 评 24 副牌（28–30 张）× 3 张 × 300 局 = 21,600 场贪心。

选中的对手（每副牌自选）：Slavers 13 副（基础胜率 5%–60%）、GremlinNob 5 副（60%–70%）、Hexaghost 3 副（50%–60%）、SlimeBoss 1 副（75%）、Cultist 1 副（100%，已饱和，排名时应剔除）。

卡的价差（单副牌一条，n=1 时 SE 约 3–5 分）：

| 卡 | 均值 | | 卡 | 均值 |
| --- | --- | --- | --- | --- |
| Bludgeon | +26.1 | | Flex+ | −2.7 |
| Combust+ | +23.9 | | BodySlam | −3.1 |
| Hemokinesis+ | +22.3 | | SwordBoomerang | −9.0 |
| SwordBoomerang+ | +21.0 | | Clothesline+ | −10.5 |
| Anger+ | +20.8 | | TrueGrit+ | −11.4 |
| FiendFire | +18.2 | | BodySlam（另一副） | −12.3 |

同一张牌升级前后符号可以相反（`SwordBoomerang +21.0` vs `−9.0`）——这是升级是独立身份的又一次印证，也说明探针的分辨率够用。

策略 vs 引擎：

```
[RANK] decisions that could be scored: 24
[RANK] Kendall tau vs engine value: mean -0.083 median -0.333 (+ = agrees)
[RANK] top-1 agreement: 6/24 = 25.0%
```

## 4. 这个探针的边界（写清楚，免得后来者过度引用）

- **叶子是贪心，不是 pilot**。它评的是「这张牌让一个固定打法多赢多少」，不是「一个高手会怎么用」。所以它适合排序，不适合当绝对刻度。
- **一场战斗一副牌**。Act-2 的牌对 Act-2 的怪，跨幕的期望值（例如早期投资型牌）在这里会被低估。
- **单副牌一条**，n=1 时 SE 3–5 分；我报的是 24 副牌的聚合排序，不是单卡结论。
- **饱和要剔除**：Cultist 那副基础胜率 100%，所有候选都是 +0 附近的噪声。
- **为什么必须自选对手**：同一个探针对 Cultist 跑，全部卡片 delta 落在 ±0.3 分（SE 0.25）⇒ 完全测不出差别；对 Slavers 用起始 10 张牌跑，全部 card delta 落在 ±4pp 的噪声里（那副牌本来 0.8% 胜率）⇒ 也测不出差别。**没有难度匹配就没有分辨率**，这不是调参，是测量前提。

## 5. 它授权了什么

预注册判据（对用户公开过）：现网排序显著正相关 ⇒ 不改结构、去修 critic/回报；接近随机 ⇒ 结构合理。实测 25% 与随机不可区分、tau 轻微为负。因此：**卡这一路的信息确实没有到达策略**。

但改造不一定从三端开始。卡组进策略的输入是 220 维**直方图**，它保留了完整的「哪些牌各几张」，丢的只是「谁和谁一起」。当前用一条 `Linear(220→32)` 压它，实测只剩 3.11 个自由度、天花板 6.34 ⇒ 先把**这条通道**换成对 220 个槽位的集合编码（槽位嵌入 + 计数加权 + 池化），不动观测、不动 Java、不动 Rust、不需要新纪元。这是下一步，判据仍是两条：激活秩 ≥5.0，且 `data/confirm_seeds_100.json` 上配对 CI 排除 0 且 ≥+2 层。

## 6. 复现

```
# 1) 采决策（8 局就够 160 条；STS_DUMP_CARDREW 只在 trainer 的 CARD_REWARD 分支里生效）
STS_DUMP_CARDREW=scratch/cardrew.jsonl .venv/Scripts/python.exe tools/eval_sim_search.py \
    --games 8 --mode search --search-prior on --workers 4 \
    --macro-path scratch/ep12/latest_macro.pt --battle-path scratch/ep12/latest_battle.pt

# 2) 定价 + 对拍（内部会 cargo test --release --lib card_value_probe）
.venv/Scripts/python.exe tools/probe_card_value.py --dump scratch/cardrew.jsonl \
    --decks 24 --games 300 --rank-check
```

## 7. 状态

- 探针落地：Rust 测试（`card_value_probe`）+ trainer dump（`STS_DUMP_CARDREW`）+ 工具（`tools/probe_card_value.py`）+ 单测（`tests/test_probe_card_value.py`，5 passed）。
- 下一步：卡组集合编码（§5），开关默认关，同日 A/B。
## 5.1 这把尺子可信吗：分半信度

探针的价格是 300 场贪心 playout 的配对差，SE 3–5。如果同一副牌换一批种子就换一个排名，那
拿它当教师标签就是在蒸馏噪声。所以给探针加了 `--seed-base`，同一批 24 个决策用**不相交**的
种子区间（0 与 100000）各定一次价，比较两次排序：

`[SPLIT] decisions 24 | mean tau +0.556 | median +1.000 | agree 19/24`

- 14/24 决策完全一致（tau = +1.0），5 个部分一致（±0.33），5 个反号。
- 分歧集中在 delta 本身接近 0 的决策（例如 `d14` 三个候选分别是 −4.5/−1.3/−1.1 与 −3.6/+2.7/−3.1），
  也就是「两张牌差不多」的位置；而 `Bludgeon +26`、`FiendFire +18` 这类大效应两次都稳定。
- 判读：**300 场足以给「明显好/明显差」定价，不足以分辨差 1–2 分的邻居。** 作为教师标签它可用，
  条件是（a）只在两次都同号的决策上训练，（b）把标签当 pairwise 而不是绝对分数。放大到 1000 场
  可以把 SE 压到 2 以下，代价是采集时间 ×3。

## 5.2 卡的身份在策略里是几维

`tools/card_channel_rank.py`（新）量的是另一半：卡奖候选在描述子里是一个 256 宽 one-hot，
宏观网第一层把它乘成 `128×256` 的矩阵——**那本身就是一个学出来的按卡 embedding 表**。它的有效秩：

| 量 | ep12（当前部署权重） |
| --- | --- |
| 分块形状 | 128 × 256 |
| stable rank（权重） | **4.40 / 128** |
| participation ratio | 15.47 |
| stable rank（去掉均值方向） | 6.72 |
| 行范数 中位 / 最大 | 0.350 / 0.629 |

⇒ 108 张真实被提供的卡，只通过约 4.4 个方向到达策略（上限 128，去均值 6.7）。这和卡组直方图的
3.11 / 32、token 编码器的 1.98 / 32 是同一件事的三个观测：**卡身份与卡组这两条通道都被压到个位数自由度**。
训练 5500 局不改变卡组通道的秩（`docs/plans/2026-10-31-deck-representation.md` §2），说明这不是「还没学出来」，
而是当前目标/信用分配下梯度找不到区分卡的理由。

## 5.3 这个事实把下一步限定在哪里

1. **换更宽的编码器不会自动解决**：mlp（4.86）与 tokens（1.98）都不比 linear（3.56）带来楼层，
   tokens 甚至把秩压得更低——容量不是约束，信号才是。
2. **需要的是给「卡」一个稠密的、独立于终局的监督**：引擎定价 + 分半信度就是那个监督源。
   预注册（下一步）：① 卡通道 stable rank ≥ 12（现 4.4）；② 在**未参与训练**的真实决策上，
   top-1 与引擎一致率从 25% 提到 ≥55%；③ 只有①②都过，才谈楼层（配对 ≥ +2.0 层）。
3. 采集要规模化：现在只有 24 个决策的标签。批量采集（每个卡奖决策 ~8 秒单核）是这条路的
   真实成本，也是它必须先小规模验证再铺开的原因。

## 6. 400 个决策的复测（2026-11-01）：「25% ≈ 随机」是 n=24 的噪声

§0 与 §5.3 的结构性结论（「策略对候选卡的排序没有一个可测的正确性」）**建立在 24 个决策上**。
现在把 `scratch/cardrew_big.jsonl`（1,069 条真实卡奖决策）里最大的 400 副牌全部定价，
每个候选 200 场贪心 playout，并用**两个不相交的种子区间**（`--seed-base 0` 与 `500000`）各定一次价：

| 量 | 值 |
| --- | --- |
| 策略 top-1 与引擎一致 | **202/400 = 50.5%**（s0）、**186/400 = 46.5%**（s1）、合计 **48.5%** |
| 随机基线（3 候选） | 33.3% |
| 策略 vs 引擎 Kendall tau | **+0.226**（s0）、**+0.207**（s1） |
| 两次定价之间（标签信度） | tau **+0.682**（中位 1.000）、配对同号 **84.0%**（1184 对）、top-1 一致 **295/400 = 73.8%** |
| top1 与次优的中位差 | 6.80 delta 单位（单次定价 SE ≈ 5） |

判读：

1. **旧结论要撤回一半**：策略的排序**显著好于随机**（48.5% vs 33.3%，n=400 的 SE≈2.5pp，四个 SE 之外），
   tau 也是**正**的。§0 的「25% / tau −0.083」是 24 个决策的小样本噪声，不能作为「结构性改造授权」的唯一依据。
2. **但离 55% 的判据还差 6.5pp**，而且策略与真值的一致性只有一半多一点 —— 这条通道确实弱，
   只是没有原来写的那么弱。
3. **标签本身够用**：分半 tau 0.682、配对同号 84%、top-1 一致 73.8%，比 §5.1 的 24 决策版本（tau 0.556 / 19-24）
   更好。噪声集中在「两张牌差不多」的位置（中位 gap 6.8 ≈ 1.4 倍单次 SE），大效应稳定。
   ⇒ 作为**成对（pairwise）**监督它可用；作为绝对回归目标仍不行。
4. 因此 §5.3 的下一刀（卡通道集合编码 + 蒸馏）**仍有必要，但判据要改**：
   ① 卡通道 stable rank ≥ 12（现 4.4）；② 在未参与训练的决策上 top-1 ≥55%（现 48.5%）；
   ③ 只有①②都过才谈楼层。**不要**再以「策略是随机的」为前提去论证结构改造。

复现：

```bash
.venv/Scripts/python.exe tools/probe_card_value.py --dump scratch/cardrew_big.jsonl --decks 400 --games 200 \
  --spec-out C:/made_in_AI/slay/scratch/card_probe_s0_spec.json \
  --json-out C:/made_in_AI/slay/scratch/card_probe_s0.json \
  --labels-out C:/made_in_AI/slay/scratch/card_labels_s0.jsonl --rank-check
# 第二遍换 --seed-base 500000；对拍脚本 scratch/analyze_labels.py
```

**坑**：`--spec-out` 必须给绝对路径。Rust 端以 `slay_next/rust_engine` 为 cwd 读 `STS_CARD_PROBE_IN`，
相对路径会变成 `probe spec unreadable: Os { code: 3 }` 并让工具 `[ABORT] the probe printed no rows`。
