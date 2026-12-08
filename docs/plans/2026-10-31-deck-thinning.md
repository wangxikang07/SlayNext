# 卡组厚度：跳过卡奖是一个可测量的极端（2026-10-31）

状态：工具已就位（`--force-cardpick`），**未测量**。

## 0. 一句话

训练跑法在 73% 的卡奖里拿牌，一局结束卡组 23–26 张；而升级探针说同一副 22 张牌
未升级时打 Act-2 Slavers 只有 0.8% 胜率。既然**品质**压过数量，那么「少拿牌」可能比
「多拿牌」更好 —— 薄卡组更快抽到关键牌。这一条用两个极端来定价：永远跳过、永远拿第一张。

## 1. 为什么现在问这个

- 引擎**没有遗忘（purge）选项**，除非有 Peace Pipe（`campfire.rs::can_toke` 要求 peace_pipe），
  所以「卡组留存 3.35 张 Strike / 3.19 张 Defend」不是策略失误，是结构性约束。
  唯一能控制卡组厚度的旋钮就是**拿不拿卡奖**。
- 强制 smith 的实测是 **−5.06 ± 1.23 层**（`docs/plans/2026-10-31-upgrade-economy.md` §7）：
  血是真约束。既然升级买不起，那「少拿牌」就是仅剩的、能改善抽牌质量的免费选择。
- 卡奖的描述子极稀疏（`train_coevolution.py:780-808`：只写 `OFF_DTYPE + DT_CARD`、
  `OFF_CARD + card_idx(c)`，skip 只写 `OFF_PASS`），候选之间唯一差别是卡 one-hot ⇒
  卡的价值全靠 `card_embed` 与跨步信用分配学出来。若「跳过」本身更优，这就是一个
  **策略学不到的结构性错误**，值得用课程补。

## 2. 形态（已实现）

`tools/eval_sim_search.py`：

- `cardpick_hook(mode)`：`CARD_REWARD` 上把选择改写为固定动作。候选 id 由
  `build_choices` 决定 —— `0..n-1` 拿第 i 张，**`10` = 跳过**（`CARD_SKIP_ACTION`）。
- `combined_hook(force_campfire, force_cardpick)`：两个测量臂可以叠加，且都不碰
  其它相位（map / campfire / shop / chest 仍是策略自己的）。
- CLI `--force-cardpick {none,skip,pick}`，`none` 时行为逐位不变（production 路径无 hook）。
- 测试 `tests/test_force_campfire_hook.py` **11 passed**（含「插件不得凭空发明动作」与
  「按值取索引而不是按位置」两条回归锚）。

## 3. 预注册判据（测量之前写下）

三臂，同一批 100 个 `data/confirm_seeds_100.json` 种子、ep12 权重、`--mode search --search-prior on`、12 workers：

1. `none`（策略自己选）必须复现 A/A 零点 **40.65** —— 否则钩子有副作用，整组作废。
2. `skip` 与 `none` 配对：**CI 排除 0 且 ≥ +2.0 层**才算「薄卡组更好」。
3. `pick`（永远拿第一张，等于把卡的价值判断换成随机）与 `none` 配对：用来判断
   **策略的卡奖判断到底值多少层**。若 `pick` 与 `none` 不可区分，说明这一面的决策目前是噪声，
   那么「学卡奖」的收益上限也就被这一条量出来了。

## 4. 三种结果各自意味着什么

| 结果 | 含义 | 下一步 |
| --- | --- | --- |
| `skip` ≥ +2 层 | 拿牌是负收益，策略学错了结构 | 加 `--scaffold-cardpick skip` 退火课程（从全跳过退到自由），3000 局双臂 |
| `skip` 显著更差 | 卡牌的数值增长是承重的，薄卡组撑不到第三幕 | 这一面关闭，回到「升级/血」这条线 |
| `skip` 落在噪声内、`pick` 也落在噪声内 | 卡奖这一面在 100 局尺度上不可分辨 | 需要按「卡组质量」而不是楼层来测（例如 Boss 房胜率） |

## 5. 复现命令

```bash
PY=.venv/Scripts/python.exe
COMMON="--games 100 --mode search --search-prior on --seeds-file data/confirm_seeds_100.json \
  --macro-path scratch/ep12/latest_macro.pt --battle-path scratch/ep12/latest_battle.pt"
$PY tools/eval_sim_search.py $COMMON --force-cardpick none --dump scratch/cp_none.json
$PY tools/eval_sim_search.py $COMMON --force-cardpick skip --dump scratch/cp_skip.json
$PY tools/eval_sim_search.py $COMMON --force-cardpick pick --dump scratch/cp_pick.json
$PY tools/compare_evals.py scratch/cp_skip.json scratch/cp_none.json --mcnemar
$PY tools/compare_evals.py scratch/cp_pick.json scratch/cp_none.json --mcnemar
```

## 6. 状态

工具与测试已提交。实测已跑（见 §7）：`skip` −20.38 层、`pick` −12.35 层，两条预注册判据
都判「不成立」，薄卡组这条线关闭；顺带量出「策略的卡奖判断值 ≥ 12.35 层」这个下限。
实验在夜间链里与训练串行执行（`scratch/_night2_chain.py` 的第 ① 步），不与训练抢内存带宽。
## 7 结果（2026-10-31 21:0x 实测，100 种子 `data/confirm_seeds_100.json`，ep12 权重）

| 臂 | Avg Floor | 对 `none` 的配对差 | 逐种子 | act3 clear |
| --- | --- | --- | --- | --- |
| `none`（策略自己选） | **40.65**（= A/A 零点） | — | — | 21 |
| `skip`（从不拿卡） | **20.27** | **−20.38 ± 1.19**（t=−17.17） | 53 局更差 / 6 平 / 1 更好 | 0 |
| `pick`（永远拿第一张） | **28.30** | **−12.35 ± 1.27**（t=−9.75） | 46 更差 / 14 平 / 11 更好 | 2 |

`none` 逐位复现 A/A 零点 40.65（钩子确实是 no-op），所以三条臂共用一把尺子。

### 6.1 判读

预注册的判据 ② **失败且方向相反**：跳过所有卡奖赔掉 20 层，不是变薄而是饿死——
`skip` 臂 37 秒跑完 100 局（其余两臂 132 / 74 秒），因为它一进场就死。⇒ **卡牌的数值增长是
承重的，薄卡组这条线关闭**。

但判据 ③ 给出了一个之前没有的刻度：**策略自己在卡奖上的判断值至少 12.35 层**（对「永远拿第一
张」这条固定规则）。这有两个含义：

1. 卡奖这一面**不是噪声**，它在整局尺度上价值两位数楼层；
2. 与同晚的卡价值探针（`docs/plans/2026-10-31-card-value.md`，top-1 一致率 25%、tau −0.083）
   并不矛盾，而是互补：探针量的是**单场战斗**里的卡价值（贪心 pilot、一场一副牌），
   而这里的 12.35 层是**整局**价值（能量曲线、抽牌、成长、路线）。策略可以擅长后者、
   不擅长前者。⇒ 探针的「不一致」不能被读成「策略对卡一无所知」，只能读成「它对单场
   强度的排序与引擎不同」。

因此下一步不该是「教策略认单场强度」，而是**把卡组通道加宽**，让它能同时表达这两类信息
——`STS_DECK_EMBED=tokens` 的 A/B 正在队列里（`docs/plans/2026-10-31-deck-representation.md` §4.2）。

### 6.2 这条实验关闭了什么

- 「薄卡组更好」：关闭（−20.38 层，CI 远离 0）。
- 「卡奖可以用固定规则替代」：关闭（−12.35 层）。
- 「卡奖这一面是噪声、不值得投入」：关闭（12.35 层就是它的下限）。
