# 训练量的量级差：为什么 3000 局什么也证明不了（2026-10-31）

状态：用于决定「下一轮训练跑多大」，不是结论。

## 0. 一句话

拆解文档 §1 记着 spire-mentor 每战役 **14.4 万局**、采集期就用 250/1000 sims。我们至今每一次
「某杠杆无效」的判决，都是在 **3000 局**上做的 —— 那是他们的 **2%**。今天把这条换算成墙钟，
并把「多大的跑法才配得上一次判决」写下来。

## 1. 我们的实际训练预算（全部实测）

| 跑法 | 局数 | 墙钟 | 折算 g/h | 起点 | 结果（100 种子 confirm 或 sealed） |
| --- | --- | --- | --- | --- | --- |
| `ep12`（历史最佳） | 4612（`[RUN-CUM 4612/6012]` 被 NaN 打断） | — | — | `ep11_noruby` | sealed 40.98 / confirm 40.65 |
| `ep14` | 3000 | 82 分钟 | 2,220 | ep12 | **无晋升**（sealed 停在 40.98） |
| T3 臂 A | 3000 | 61 分钟 | 2,950 | ep12 | **无晋升**（sealed 40.35 / 40.10） |
| `cal_5`（5 sims） | 3000 | 21 分钟 | 8,570 | ep12 | confirm **41.01**（+0.36，噪声内） |
| `cal_80`（80 sims） | 512 | 13 分钟 | 2,363 | ep12 | confirm **41.24**（+0.59，噪声内） |
| `long20`（本轮） | 16,000 @ 20 sims | ~2.5 小时 | ~6,900 | ep12 | 运行中（`scratch/long20.log`） |

⇒ 我们有史以来最长的一次训练是 4612 局；而「无晋升」这个判决，每一次都是在 **47 次宏观优化器步**
（`--batch 64`、`--macro-epochs 1` ⇒ 每批 1 步）之后做出的。

## 2. 和他们的量级对照

| 量 | 他们 | 我们（ep12） | 倍数 |
| --- | --- | --- | --- |
| 每战役局数 | 144,000 | 4,612 | **31x** |
| 采集期每决策 sims | 250 / 1000 | 5（今天起 20） | 50–200x |
| 单局墙钟（他们的引擎 2430x） | 我们 0.12–0.4 s/局（5 sims） | 同上 | — |
| 一次完整战役墙钟 | 数小时（多机） | 4612 局 ≈ 40 分钟（旧配置）/ 30 分钟（fast） | — |

按今天的 fast 配置（6,900 g/h @ 20 sims）：

- 14.4 万局 ≈ **21 小时**；
- 5 万局 ≈ **7.2 小时**；
- 16,000 局（本轮）≈ 2.3 小时。

## 3. 结论：判决的粒度要跟着预算走

1. **小于 5000 局的跑法不能用来判决「杠杆无效」**，只能用来判决「这个改动把实机/仿真打崩了没有」。
   我们过去五次「无效」判决全部落在 3000 局，等于用 2% 的训练量去否定一个需要 100% 才能显形的改动。
2. 真正要问的问题不是「哪个旋钮更好」，而是「**在 2.1x 已经落地的今天，把局数拉到 5 万–14 万局，
   曲线会不会动**」。本轮 `long20`（16,000 局、每 512 局存 ckpt、每 2048 局 sealed）就是这条曲线的第一段。
3. 若 16,000 局的 sealed 曲线仍然是平的，下一步不是再换旋钮，而是**换信号**（课程/目标函数），
   因为「更多同样的梯度」已经被排除。

## 4. 怎么读 `scratch/long20.log`

```bash
.venv/Scripts/python.exe scratch/_long_curve.py scratch/long20.log
```

输出按 512 局抽样的 `pooled floor / Act3% / heart%` 与全部 `[GATE]` 行。注意两条口径：

- `[RUN-CUM] pooled` 只统计**完整跑法**（过滤掉分支/退火局），所以它比 sealed 高；两者不可相减。
- 本轮 sealed 用的是 `args.mcts_sims`（20），与 `tools/eval_sim_search.py` 的设备调度
  （80/150/200）**不是同一把尺子**，只能在自己的曲线内比较。
## 5. 仪器守卫：`--mcts-sims` 也是尺子的一部分（2026-10-31 落地）

`long20` 第一次 `[GATE 1]` 打印的是：`Caliber (30 seeds) reached 40.87 (threshold:
best_score=41.37, ...)`。两个数字**不是同一个仪器**：41.37 是 5 sims 时代记下的，
而本轮 `[EVAL-CALIBER]` 自己写着 `mcts_sims=20`。没有东西被错误加冕，但读数看起来
像「这一轮在退步」，而它可能只是换了一把尺子。

修法（同 `real_gate.py` 的基线身份守卫的思路）：新增纯函数
`caliber_instrument_mismatch(ckpt_caliber_sims, run_caliber_sims, explicit_best_score)`，
加载 checkpoint 时把 `eval_caliber_sims` 与本次 `--mcts-sims` 相比；不一致就打印
`[EVAL-CALIBER][WARN] inherited baselines were measured at N sims, this run evaluates at M
sims -> promotion is DISABLED ...`，并且 **Gate 1 直接跳过**（打印 `[GATE 1][DISABLED] ...
nothing is crowned this run`）。`--best-score` 显式给出时恢复晋升（操作者在说「这就是要打的数字」）。

实测：拿 `scratch/cal_80/latest_macro.pt`（`eval_caliber_sims=80`）跑 `--mcts-sims 5`，
守卫立刻打印上面那行；`tests/test_eval_instrument_guard.py` 7 passed（含「训练器真的用了它」
的源码断言与「每个 ckpt 都记录 sims」的断言）。

### 5.1 把尺子钉住：`--eval-caliber-sims`（同日稍后）

守卫只是**报警**，没解决「每换一次训练预算，best_score 就换一套含义」。所以加了开关：

- `--eval-caliber-sims 0`（默认）= 跟 `--mcts-sims`，历史行为不变；
- `--eval-caliber-sims N` = Gate 1 的 30 种子 caliber 与 Gate 2 的 100 种子 sealed **都用 N sims**
  评测（80 就是设备 Act-1 Boss 的预算），于是不同训练预算的跑法产出**可比较**的数字。

三处接线：caliber 任务派发、`run_sealed_eval(...)`、以及每个 checkpoint 记的
`eval_caliber_sims`（现在记的是**尺子**而不是训练预算）。冒烟实测：
`[EVAL-CALIBER] gate evaluates at 3 sims while training at 5 -> the recorded numbers are
comparable across training budgets`，且 DEFINITION 行里 `mcts_sims=3`。
`tests/test_eval_instrument_guard.py` 8 passed。
