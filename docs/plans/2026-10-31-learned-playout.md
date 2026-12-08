# Learned playout: the leaf the teardown ranks #1

日期：2026-10-31。状态：实现完成、**已定价 —— 不发货**（探针 +11pp 但配对 A/B +0.01 ± 1.12 层，见 §5）。

## 0. 一句话

搜索的叶子一直是手写字典序（`mcts.rs::greedy_pick`）。2026-10-30 把它在两端都测穿了：
重排三项（上毒/虚弱、集火、药水门）得到 46.2% / 36.1% / 44.8%（基线 45.5%，n=5248），
位 8「只为止死付费」得到 47.9% —— **字典序这条路已经走到头**，而 spire-mentor 的
+4.67pp（p=3.6e-4）来自把同一位置的启发式换成**学出来的** playout。本轮把这条路做成
可测量的一刀：叶子改成线性打分 `w · phi(s, a)`，REINFORCE 在 playout 结局上拟合 `w`，
不设 `STS_PLAYOUT_W` 时**仍是原来的 greedy_pick**，设备行为零变化。

## 1. 为什么是线性打分而不是新网络

- 贪心占 rollout 的 70.7%（`[ROLLOUT-BREAKDOWN]`：greedy 29.52µs / apply 8.46µs / valid 3.77µs，
  rollout 37.72µs），单次打分必须留在 0.2µs 量级；一个 transformer 每候选一次前向，
  在 48 worker × 每决策 ~5 候选的规模上直接吃掉所有吞吐收益。
- 字典序失败的原因是**不能做权衡**（「击杀永远压过 8 点伤害」），这恰好是线性权重能表达的
  唯一一件事：把排序变成加权和。
- 特征沿用 greedy_pick 已经算出来的量，不引入新状态读取，所以唯一变化是决策规则。

## 2. 形态

`PLAYOUT_K = 11`，φ = 
`[kills, net_hp_saved/10, setup, debuff, dmg/10, -weakest_after/50, block_gain/10,
potion_used, unblocked_after/20, hp_diff/10, is_end_turn]`。

- 部署：`argmax w·φ`（平局随机，与 greedy 一致）。
- 学习：`softmax(w·φ/temp)` 采样，`g += (v - b)·(φ(a_t) - Σp φ)`，`b` 是回报滑动均值，
  `v` 是 `terminal_value`（与搜索**同一个**函数，2026-10-31 从 `rollout_trace` 里抽出来的，
  复制一份迟早会漂）。
- 开关：`STS_PLAYOUT_W`（11 个逗号分隔数）。个数不对就拒绝，不静默补零。
- 硬排除（不是学习目标）：自杀动作、药水门之外用掉药水。

## 3. 代码落点

| 位置 | 内容 |
| --- | --- |
| `slay_next/rust_engine/src/mcts.rs` | `PLAYOUT_K`、`parse_playout_weights`、`playout_weights_env`、`default_playout_weights`、`playout_ctx`、`playout_features`、`playout_candidates`、`weighted_pick`、`rollout_learned`、`learn_playout_weights`、`greedy_or_weighted` |
| `mcts.rs::rollout_trace` | 一行改成 `greedy_or_weighted`，这是唯一的调度点 |
| `mcts.rs::terminal_value` | 从 `rollout_trace` 抽出，学习器与搜索共用 |
| `py_binding.rs::learn_playout_weights_json` | 解析真实 snapshot → `Game` → 拟合 → 返回 weights/history |
| `tools/learn_playout.py` | 从 `snapdump.jsonl` 取真实决策（`--boss-only` 只取真 Boss）→ 拟合 → 写 `data/playout_weights.json` |
| `tests/test_learn_playout.py` | 过滤/去重/上限、pyd 暴露 learner |

## 4. 判据（预注册，先于测量写下）

1. `tools/probe_rollout_ends.py --n 32` 的 **act1 BOSS rollout 胜率**从 45.5% 起步，
   门槛是 ≥70%（拆解文档 §5 P0-3 的验收线）；Act-2 hallway 不得从 84.3% 掉下来。
2. 只有 (1) 过关才做 100 个 `data/confirm_seeds_100.json` 种子的 `--mode search` 配对 A/B，
   判据同所有叶子改动：配对差 CI 排除 0 且 ≥ +2.0 层。
3. 只改一件事：`STS_PLAYOUT_W` 是唯一变量，权重由 `--boss-only` 拟合，**不调 lr/temp 去找结果**。

## 5. 结果

### 5.1 拟合（`--boss-only --states 0 --iters 30 --rollouts 16`）

`_sts_instances/p1,p2/snapdump.jsonl` 里**唯一真 Boss 决策只有 165 条**（按整条 payload 去重；
早先按 `(act,floor,encounter,turn)` 去重只剩 3 条 —— 同一场战斗的每一回合都是不同状态，必须整条比）。
79,200 次 playout、约 40 秒，训练内胜率 9.2% → 12.1%（iter 4）→ 16.1%（13）→ 19.0%（22）→ **22.7%**（30）。
权重落在 `data/playout_weights.json`：

```
3.0077,1.0732,1.5144,0.7749,0.9465,-0.4384,0.0990,-0.4739,-0.0705,0.0954,-0.4383
```

相对默认 `3.0,1.0,1.5,0.6,0.5,0.0,0.1,-0.5,-0.3,0.1,0.0` 的变化：`dmg/10` 0.5→0.95（更看重伤害）、
`-weakest_after/50` 0.0→−0.44（**变成反号：不再偏爱打残血怪**）、`is_end_turn` 0.0→−0.44（早结束回合变便宜）、
`net_hp_saved` 1.0→1.07（几乎不动）。

### 5.2 探针：61.5% 没到，但确实涨了 11pp（且是 in-sample）

| 组 | 决策数 | greedy 基线 | `STS_PLAYOUT_W` = 拟合权重 |
| --- | --- | --- | --- |
| act1 BOSS/ELITE | 164 | 45.5% win / 54.5% death / mean −0.083 | **56.5%** / 43.5% / +0.285 |
| act1 hallway | 187 | 100.0% / 2.893 | 100.0% / 2.857 |
| act2 BOSS/ELITE | 14 | 0.0% / 100% / −1.823 | 0.0% / 100% / −1.822 |
| act2 hallway | 85 | 84.3% / 1.824 | 85.5% / 1.826 |

基线四行与 2026-10-29 的记录**逐位相同**（45.5 / 100.0 / 0.0 / 84.3）⇒ 探针口径没漂，这一栏可以当尺子。

但两个 caveat 必须写在数字旁边：

1. **判据 1 没过**：门槛 70%，实测 56.5%（差 13.5pp）。按预注册，A/B 本不该跑；见 5.3 为什么还是跑了。
2. **56.5% 是 in-sample 上界**：拟合用的 165 条 Boss 决策与探针的 act1 BOSS/ELITE 组是同一批快照。
   真实泛化要另找一场没见过的 Boss 战，而 `snapdump.jsonl` 里没有。

### 5.3 配对 A/B（100 个 `data/confirm_seeds_100.json` 种子，`--mode search --search-prior on`）

跑，是因为它便宜（两条臂各 1.5 分钟）且能回答一个更重要的问题：
**「rollout 胜率」是不是搜索需要优化的那个量**。

| 臂 | avg floor | act3 clear | act4 reach | heart |
| --- | --- | --- | --- | --- |
| greedy（无 `STS_PLAYOUT_W`） | **40.65** | 21% | 7% | 0 |
| 学出来的权重 | **40.66** | 18% | 3% | 1 |

配对：**+0.01 ± 1.12**（t=0.01，95% CI [−2.19, +2.21]），逐种子 a 优 33 / b 优 35 / 平 32；
`mcnemar act3_clear: a-only 10 | b-only 13 | p=0.68`、`act4_reach: 1 | 5 | p=0.22`。
⇒ **两臂逐位不同（说明权重确实生效了、不是漏传环境变量），但结果在噪声里**。

### 5.4 判读：叶子改的是「孤立 rollout 的胜率」，搜索要的是「根动作之间的排序」

+11pp 的 rollout 胜率没有变成 0 层以上，原因是这两个量不是一回事：

- rollout 从**战斗中途**开始，跑到终局最多 25 回合。同一个根状态下每个候选动作各跑一批，
  比较的是「这一手之后我自己继续贪心打下去，结局如何」。所有候选的续打都由**同一个**叶子驱动，
  所以叶子的系统性偏差在候选之间是**共模**的 —— 它抬高或压低整体胜率，不改变排序。
- 拟合出来的最大变化是 `-weakest_after` 变反号 + 「更看重伤害」。这恰好复现了 2026-10-30
  手测的位 2（集火）与位 8（只为止死付费）的失败方向：**在打不死的回合多打输出**并没有让搜索更准。
- 因此「把叶子拟合到更高的 rollout 胜率」是一个**代理目标**。要让它变成搜索质量，得让叶子输出
  **可比的、跨候选有区分度的价值**（同一状态下候选间的差值），而 REINFORCE 拟合的是绝对值。

### 5.5 结论与保留物

- **不发货**：`STS_PLAYOUT_W` 默认不设 ⇒ 设备与训练行为零变化（这条改动是安全的，可以留在树上）。
- 保留三样东西，因为它们是下一次尝试的**量具**：
  1. `terminal_value()` 现在是学习器与搜索共用的唯一打分（以前 `rollout_trace` 里内联一份，抄第二份迟早漂）。
  2. `rollout_learned` / `learn_playout_weights` / `learn_playout_weights_json`：能在 40 秒内把任何一批
     快照拟合成一组权重，下一刀（候选差值拟合、或神经网络叶子）可以直接复用这条管线。
  3. `tools/probe_rollout_ends.py` 的 `--pyd-dir`：候选 pyd 可以旁路验证，不必先污染六份副本。
- **下一刀的方向由此确定**：不要拟合「胜率」，要拟合「同状态下候选动作之间的价值差」
  （pairwise / 排序目标），或者干脆按拆解文档 §2.1 原样做他们的 `q(s)·k(a)`（他们也是线性，
  但训练目标是**胜局 CE on 根动作**，不是 playout 胜负）。这一条已记进 `docs/state` 的待办。

## 6. 第二刀：成对排序（2026-11-01）—— 也判负，这次失败在**特征集**上

§5.4 指定的下一刀是「拟合同状态下候选动作之间的价值差，而不是绝对值」。这一刀做了，也判负。

- 新 API `mcts.rs::learn_playout_rank(states, iters, samples, lr, temp, seed, margin)`：对每个决策枚举
  `playout_candidates`，每个候选「强制第一手 + 其余按当前 `w` 打完」得到 `v_i`；对所有 `(i, j)`，
  若 `v_hi > v_lo` 但 `w·φ_hi − w·φ_lo ≤ margin`，就把 `φ_hi − φ_lo` 累进梯度，最后
  `w += lr/violated · grad`（`/violated` 是跨状态归一，防止状态多的那批独占步长）。
  `PlayoutLearnReport` 因此多了 `pair_acc` 与 `pairs`；py 侧绑定 `learn_playout_rank_json`。
- 拟合（`tools/learn_playout.py --objective rank --boss-only --states 200 --iters 8 --rollouts 8 --temp 0.1 --margin 0.05`，
  `_sts_instances/p1,p2/snapdump.jsonl`）：77,184 次 playout，训练内胜率 27.1% → 32.3%，但
  **`pair_acc 42.2%`（低于 50%）**，权重
  `2.9976,0.9385,1.4958,0.5752,0.4343,-0.0833,0.0753,-0.4066,-0.2589,0.0663,-0.0394`。
- 探针 `tools/probe_rollout_ends.py --n 32`（450 决策）：act1 BOSS/ELITE **46.2%** win / mean 0.211
  （greedy 45.5% / 0.158）；Act-2 Slavers 仍 **0.0% 胜 / 100% 死**。判据 1 的门槛是 70%，差 24pp。
- 判读分两层：
  1. `pair_acc < 50%` 说明在 8 次 playout 的样本量下，**候选差值的标签本身就是噪声** —— 同 §5.1 的分半信度结论
     （tau 0.556，只有大效应稳定）。用噪声标签做 pairwise hinge，等于把 `w` 推向第一个特征的边界
     （`kills` 权重被顶到 2.9976，已接近 3.0 的量级），所以 8 个迭代就饱和了。
  2. 就算标签干净，能表达的上限也只有 +0.7pp。11 个手写特征里没有任何一个刻画
     「用 8 点血换 12 点伤害是否划算」：`net_hp_saved` 与 `dmg` 线性可加，**交换率被权重固定**，
     不能随局势变。⇒ 这条路不是目标函数的问题，是**特征集**的问题。
- 结论：阶段 3 两刀用完（REINFORCE 绝对值 + pairwise 差值），**关闭**。若再开，必须引入 `φ` 之外的新特征
  （每张卡的先验价值 `card_value[card_id]`，或神经叶子），那属于卡价表/表征的工作，不是 playout 的工作。
- 保留物：`--objective rank`、`pair_acc` 遥测、两个 Rust 单测（`rank_learner_is_a_no_op_when_no_pair_is_out_of_order`
  断言 margin=−1e6 时权重逐位不变，即学习器不动时不会污染发货权重）、以及 `tests/test_learn_playout.py`
  对两个 learner 的绑定测试。

