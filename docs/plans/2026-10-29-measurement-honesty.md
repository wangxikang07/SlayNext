# 测量诚实性改造（2026-10-29）—— 六条意见的落地与实测

> 触发：用户批准了六条"让判定链路不再说谎"的改造意见（m00919）。
> 本文记录**每一条为什么存在、改成了什么、用什么实测数字支撑**，以及仍未做的部分。
> 与前一份 `2026-10-29-heart-search-is-blind.md` 是姊妹篇：那份是第 1 条的实验报告，这份是六条的索引与工程契约。

---

## 0. 一句话总览

| # | 缺陷（改造前） | 改成了什么 | 提交 |
|---|---|---|---|
| 1 | 心脏搜索 300 sims 0/16、2000 sims 0/8，被当成"算力不够" | 三个探针臂 + 部署 Q 复读 + 先验 A/B，判定**盲而非弱** | `d8de87a` |
| 2 | 纪元常量散落三处、AGENTS.md 指向退役训练器 | 单一真源 `slay_next/engine_version.py`，启动即对账，旧训练器上退役闸门 | `ee74f7c` |
| 3 | 判定链路依赖人类可读文本 + 位置正则（已被 utf-16 与组号错位咬过两次） | 训练同时写 `events.jsonl`，报告优先读结构化数据，正则降级为回退 | `80e6d56` |
| 4 | 门测 PASS 容差 0.5 层，而基线已五年纪未更新、且容差可能比噪声还窄 | 基线更到 42.98；每批记录 sd/SE/分位数/墙计数/act_score；判决块打印容差折合几个 SE 与"真·持平也会误判"的概率 | `4f5a16b` |
| 5 | 宏观侧无回放：碎心样本 1.7% 用一次就丢 | 优先回放缓冲（`--macro-replay`，默认关，强制 `--macro-is-ratio`） | `2210c9b` |
| 6 | deck φ 在线 AUC 只打印不行事（<0.5 是反信息时仍在塑造奖励） | 滞回门（0.55 关 / 0.60 开，min_n 200，默认关） | `843e77c` |

---

## 1. 心脏搜索是盲的，不是弱的

完整数据在 `docs/plans/2026-10-29-heart-search-is-blind.md`，这里只保留判决与它对**后续决策**的含义：

- 同一份心脏 leaf 集上，三个臂的"动作间极差"：rollout **0.014**（95% 的决策 <0.1）、hand 0.239、run_value **0.006**（249/249 全平）。
- 部署路径根 Q 极差均值 **0.027**，31% 的决策 <0.01，**100% 的决策 best-Q ≤ -1.5**（停在 rollout 超时地板），最热动作的 visit 份额 0.26 ≈ 均匀 0.22，且 visit 逐位等于先验（0.147 vs 0.146）。
- 同池同种子 A/B：`prior+MCTS` 3/24 = 12.5%，纯先验 argmax 2/23 = 8.7%，差异只来自 1 个 loadout（McNemar p=1.0）。而先验-free MCTS 是 0/16（300）与 0/8（2000）。
- ⇒ **能力全在先验里**；AGENTS.md 里"4 个赢家卡组回放 6/12"来自 `mcts_sims=5` 的 eval，赢的是那个策略，不是搜索。
- ⇒ 因此：不要再开 aux 势、不要再指望 `--battle-search-value run_value`（它的标签是"剩余楼层/55"，心脏处恒 0，结构性失效），心脏价值函数若要能用必须用**心胜标签**重训。

## 2. 纪元常量只有一个家

- `slay_next/engine_version.py`：`SIM_VERSION` 是唯一字面量；`engine_version()` 回读 `.pyd`；`assert_engine_matches(where)` 不符直接 `SystemExit`（训练启动第一行就调用）；`is_superseded()` 认 `SUPERSEDED_EPOCHS`，其中 `fidelity37-any` 是前缀规则（那一代发过多个 tag，只钉一个会让其余看起来可比）。
- `train_long_run.py` 加了退役闸门（无 `--i-accept-cross-epoch` 直接退出）：它停在 epoch2 的常量上，而 `scripts/launch_fidelity1[0-4]_locked.ps1` 这类旧臂在 epoch5 引擎上**不可能复现**，继续跑只会产出"看起来可比其实不可比"的数字。
- 门测记录必须带 mode/`build_tag`/`onnx_sha`（AGENTS.md §2.2）——现在还要带 `floor_sd`/`floor_se`/`act_score`。

## 3. 结构化遥测：日志是渲染，不是接口

被咬的两次：`run_report.py` 把 cp936 日志当 utf-16 解码（"解码成功"→半份文件变乱码→看起来那一级什么都没发生）；`CUM_RE` 加字段后组号错位，读出的键全错位。

- 训练侧：`configure_events()` 在日志旁写 `<log>.events.jsonl`（`--events-file` / `--no-events`），事件类型 step / battle / run_batch / run_cum / reward / deck_phi / aux。
- **单位规则（踩坑后定死）**：百分比字段一律发百分数（与日志行同尺度），`run_cum` 另带精确计数 `key_counts`。首版 events 发分数而正则发百分数，让 Act-3 EMA 显示成 0.2% vs 23.6%。
- 报告侧：`summarize(path, events_path="", prefer_events=True)`，events 不存在/为空才回退正则；输出带 `source`。`tests/test_run_report.py` 里有一条**两路一致性测试**，正是为了抓上面两个真 bug。

## 4. 实机门测：先测噪声，再谈判定

改造前：`BASELINE` 停在 `coevolve-202k-eval38-search-all-2x25`（34.92，2026-09-12），PASS 规则 `avg_floor >= base-0.5 且 boss_reach >= base-0.05`。后果有两个：**基线落后部署冠军 8 层**（谁来都 PASS），以及 **0.5 层的容差可能比噪声还窄**。

实测（`logs/real_gate_history.json`，n≥20，按 tag+mode+onnx 前缀分组）：

- 冠军族 2×25 复现差：43.04/42.92（差 0.12）、40.56/40.96（差 0.40）⇒ 0.5 层容差是噪声的 1.2–4 倍，**不在噪声内**。
- 全部 9 组同权重重复批（df=21）：**pooled within-group sd = 2.62 层**，最大组内极差 12.0（`coevolve-60k-goal` 六批 16.96→28.96）⇒ 对还在动的模型，0.5 层**完全在噪声内**。
- ⇒ 一个常数无法同时对两种 regime 诚实，所以按批打印。

现在的规则打印：

```
rule: PASS if avg_floor >= base - 0.50 AND boss_reach >= base - 0.05 | base is 2-batch mean 43.04/42.92
[STAT] delta -0.40 floors | batch sd 2.00 | SE 1.27 (n=50) -> z -0.31
[STAT] the 0.50-floor tolerance is 0.39 SE  << INSIDE THE NOISE
[STAT] a model at exact parity would fail this rule 35% of the time at this batch's SE
[STAT] quantiles p10/p50/p90 40.0/43.0/46.0 | walls 16: 1, 33: 2 | act_score 2.40/4
```

历史条目里同时记录**两种判决**：`verdict`（PASS/FAIL，策略护栏：不许发退步）与 `verdict_stat`（regression / improvement / indistinguishable，这批数据真正能分辨的东西）。这样以后引用历史时，"FAIL 但在噪声内"不会被当成退步的证据。

`act_score`（0..4 = 过幕数 + 碎心）是配套的**少删失**指标：楼层在 16/33/50/51 这些墙上饱和，act_score 还能继续计数。

## 5. 宏观优先回放（`--macro-replay`，默认关）

- 现状：宏观 learner 每批 64 局只见到一次就丢掉，而信号恰恰在稀有跑法上——2026-10-18 phase-1 实测 **1020 局里 220 个 Act-4 入口（8.3%）、17 次碎心（1.7%）**。
- 机制：`MacroReplayBuffer` 存**轨迹**（不存优势），回放时用**当前 critic 重算 GAE**（`compute_gae` 重算），所以旧价值估计不会搭便车进损失；优先级是稀有度权重 `1 + 8*act4 + 25*heart`（均匀回放仍会低估稀有事件）。
- 容量按**步预算**而非条数：一个宏观步带 423 维观测 ≈ 1.7 kB，45 层跑法 60–120 步，默认 `--macro-replay-steps 20000` ≈ 34 MB。
- 安全闸：回放是 off-policy，必须 `--macro-is-ratio`（clipped IS）；没有就打印 `[MACRO-REPLAY][WARN] ... replay stays OFF`，不偷偷有偏训练。
- 默认 0 = 逐位复现历史行为。每批打印 `[MACRO-REPLAY] sampled k trajs / m steps into the loss | pushed n | buffer N trajs / S steps | act4 x% | heart y%`。
- 接线冒烟（128 局、`--macro-replay 16 --macro-replay-steps 4000 --macro-is-ratio`，日志 `scratch/ep8_replay.log`）：第 1 批 `sampled 0`（缓冲是空的——推入发生在更新**之后**，避免把本批在自己的损失里算两次），第 2 批 `sampled 16 trajs / 995 steps`，缓冲 80 trajs / 3987 steps、act4 12%；数值无 NaN，吞吐 2630→4025 g/h（首批含预热）。
- **增益未验证**：这只是一次接线冒烟，不是收益证明。要判定它是否值得开，需要 150 代双臂（同起点同种子，`--macro-replay 0` vs `16`），用 `tools/paired_ab.py` 的配对 CI 排除 0。在那之前默认值保持 0。

## 6. deck φ 的滞回门（`--macro-deck-phi-gate auto`，默认关）

- 问题形态：`phi(deck)` 是在冠军池上拟合的回归，策一旦开始搭池子覆盖不到的卡组，在线 AUC 会漂到 0.5 附近或以下。PBRS 的 telescope 保证 episode 总和不变（不动最优策略），但**低于 0.5 的势是反信息**：它沿"卡组质量"这条轴把碎心奖金发到错的方向。已实测的同类构造（critic aux 头）：离线 AUC 0.393 / 在线 0.340，而赢 4/4 的卡组 φ 最低。
- 门：trailing-800 AUC < 0.55 关 shaping，≥ 0.60 重开（滞回，因为 n=800 时 AUC 的 SE ≈ 0.02，单阈值会让奖励每几批翻一次）；`min_n 200`、NaN 不改状态。
- 关键设计：**`P(heart|Act4)` 读数在 shaping 关闭时照常计算**——它是唯一能否决门的证据，门控它会让门变成单向。key potential 不受门控（它是对观测的计数，不会错）。
- 可观测性约束（实测踩到）：门的评估块只在 `len(_aux_hist) >= 200 且 batch_index % 4 == 0` 时执行，而 `_aux_hist` 只由**自然** Act-4 入口填充（`--scaffold-act4-prob` 的跳转分支被 `_full` 过滤掉）。按当前 ~15% 的 Act-4 率，需要 **≥1400 局**才可能看到 `[PHI/deck ... | gate on]` 或翻转行；短冒烟看不到是设计使然，不是没接线（逻辑由 `tests/test_deck_phi_gate.py` 7 条覆盖）。

---

## 7. 未做 / 需要真机才能做

- **实机门测**（要真 Steam 客户端）：`scripts/deploy_model.py --tag <TAG>` 后跑 `real_gate.py --dual 50 5 <TAG>`，新判决块应当打印 `[STAT]` 四行；PASS 仍是策略护栏。
- **Java BOSS_RELIC golden trace**（可选项）：三端一致性目前只有 javac 编译这一道；录一段真实 `BossRelicSelectScreen` 决策序列，用 Rust `step_macro` 回放断言同一动作，才能证明"实机读屏 → 编码 → 打分"三者逐位一致。
- **阶梯正式开跑**：`tools/run_ladder.py --start deck`。注意 epoch5 之后所有旧阶梯数字作废（见 AGENTS.md §2.4）。
