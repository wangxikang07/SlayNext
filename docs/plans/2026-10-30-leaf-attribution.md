# 2026-10-30 叶子第一刀：三项改动全部被测量否决

> 备忘录 §8.1 T1「明天第一刀」的执行记录。结论：**三项改动都不留**；默认回到旧叶子，
> 改动以 `STS_GREEDY_LEAF` 位开关保留（默认 0），供下一次候选在同一批决策上定价。

## 1. 方法与口径

- 工具：`tools/probe_rollout_ends.py --n 32`（450 条 p2/p1 真实决策，每条 32 次 playout）。
- 判据（备忘录 §8.1 T1）：Act-1 BOSS/ELITE 的 rollout **win ≥ 70%**、Act-2 Slavers **death ≤ 80%**。
- 归因：`slay_next/rust_engine/src/mcts.rs` 的 `leaf_features()` 读 `STS_GREEDY_LEAF`，
  位 1 = 上毒/虚弱层级优先，位 2 = 集火最弱目标，位 4 = 收紧药水门。分别与合并各测一次。

## 2. 结果（同一批 450 条决策，5248 次 playout / 组，win% 的标准误约 0.7pp）

| leaf | Act-1 BOSS win% | death% | mean | Act-2 BOSS(Slavers) win% | Act-1 hallway win% | Act-2 hallway win% |
| --- | --- | --- | --- | --- | --- | --- |
| 0 = 旧叶子（默认） | **45.5** | 54.5 | -0.083 | 0.0 | 100.0 | 84.3 |
| 1 = 上毒/虚弱优先 | 46.2 | 53.8 | -0.046 | 0.0 | 100.0 | 78.6 |
| 2 = 集火 | **36.1** | 63.9 | -0.302 | 0.0 | 100.0 | 86.1 |
| 4 = 药水门 | 44.8 | 55.2 | -0.019 | 0.0 | 100.0 | 84.3 |
| 7 = 三项全开 | 38.2 | 61.8 | -0.226 | 0.0 | 100.0 | 82.4 |

复现：

```bash
for f in 0 1 2 4 7; do
  echo "=== leaf $f"
  STS_GREEDY_LEAF=$f .venv/Scripts/python.exe tools/probe_rollout_ends.py --n 32 \
    | grep -E "act1 BOSS|act2 BOSS|act1 hall|act2 hall"
done
```

`leaf 0` 逐位复现了 2026-10-29 拆解文档记录的 45.5% / 54.5%，说明探针口径没漂；这比任何
单项数字都重要——没有这条对照，+/-1pp 的差别无从解释。

## 3. 判读

- **集火是明确的倒退（-9.4pp）**：`kills` 层已经奖励「这一击真的杀掉」，在打不死的回合里把伤害
  集中在最弱的怪身上只换来浪费（它本来下回合就会死），同时让最危险的那只多活一回合。
  旧行为是平局随机，反而更好。
- **上毒/虚弱优先在 Boss 上是噪声（+0.7pp），在 Act-2 走廊是倒退（-5.7pp）**：Shockwave/Bash
  抢在输出前面会丢节奏，而走廊战 100% 能赢的场子里任何节奏损失都是净损失。
- **药水门没有效果（-0.7pp）**：旧精英门（`unblocked_before > 0 || hp < 50%`）在实际战斗里
  很少触发，收紧它并不改变 playout 的走向。
- 三项合并 38.2%，比任何单项都差 ⇒ 层与层之间在互相掩护，不允许「打包上线再看」。

## 4. 结论与下一步

**字典序重排这条路线到不了 70%。** 问题不在排序，而在于「启发式 playout 打一场 4–6 回合的
Boss 战本来就大概率输」——这正是 spire-mentor 用学出来的 playout 网（不是调顺序）换到
+4.67pp 的原因。保留的东西：`leaf_features()` 位开关 + 本文件 + `leaf_refinements_are_off_by_default`
单测（钉死默认 0，谁想打开必须先跑探针）。

第二刀（学出来的 playout 网）要动的面：
1. `gen`：用当前策略在仿真里打 N 局，在每个被搜索的决策记录「每合法动作的 playout 结果 + 根节点
   访问分布」；
2. `train`：factorized softmax 拟合访问分布，写 JSON 权重；
3. 挂接：Rust 侧加载 JSON（文件不存在退回启发式，**加载失败必须大声报错**）；
4. 验收：同一批 450 条决策的 win%/death% + 100 种子配对 ≥ +2 层。达不到就不进设备。

## 5. 同批测到的编译/速度事实（备忘录 §8.2）

- `rollout_cost_baseline`（新增于 `mcts.rs`）：**37.72µs / rollout**（release，本机），
  `greedy_pick` 单次 1.61µs（68 次调用）。这两个数是「更便宜的叶子」唯一可比的口径。
- `RUSTFLAGS=-C target-cpu=native`：**37.10µs**（-1.6%，在噪声内）⇒ 本工作负载没有 SIMD 空间，
  S2 不值得进构建脚本（换机还要重建，代价大于收益）。
- PGO（S1）：**本机做不到，但原因不是网络**（2026-10-30 傍晚更正，见 `dec8962`）。
  `llvm-tools-preview` 用国内镜像 `RUSTUP_DIST_SERVER=https://rsproxy.cn` 几秒就装好，
  `llvm-profdata` 可执行；真正的墙是插桩构建要的 `profiler_builtins` 运行时在
  **宿主 gnu sysroot 里根本没有**（`-Cprofile-generate` 报 `error[E0463]: can't find crate for
  profiler_builtins`），而 msvc 路线缺 `link.exe`（`vswhere` 返回空）。
  `scripts/pgo_build.ps1` 因此带 preflight：找不到运行时打印三条原因并 `exit 2`，
  不会产出一个与 plain 一模一样的二进制。S1 关闭，直到装 VS C++ 生成工具或上 nightly。

## 6. 第二刀之前先测「交换率」的另一个端点（2026-10-30 深夜）

第一刀只动了字典序的**前半段**（杀 > 血 > 铺场 > 伤害）。真正的疑问不是排序，而是**血与输出的
兑换率**：默认叶子把「挡住的每一点伤害」都付钱（`net_hp_saved` 排在 `dmg` 前面），等于每回合
用能量买血。如果这个兑换率是缺陷，那么把它推到另一端应该会大幅改善。

因此加了 `STS_GREEDY_LEAF` **位 8 = 只为止死付费**：只有当这一回合的未格挡伤害真的会致死时，
格挡才算分；否则格挡一分不值，输出优先。

| leaf | Act-1 BOSS win% | death% | mean | Act-2 BOSS win% | Act-1 hallway | Act-2 hallway |
| --- | --- | --- | --- | --- | --- | --- |
| 0 = 默认（每点格挡都付钱） | 45.5 | 54.5 | -0.083 | 0.0 | 100.0 | 84.3 |
| 8 = 只为止死付费 | **47.9** | 52.1 | -0.037 | 0.0 | 100.0 | 83.5 |

两端都停在 **~46–48%**，离验收线 70% 差得远；方向相反的改动只挪了 2.4pp（在决策相关性造成的
有效标准误之内）。⇒ **兑换率不是缺陷，字典序这个空间（排序 + 兑换率）已经被两端测穿。**
默认保持 0，位 8 作为可复现开关保留（与位 1/2/4 同待遇，注释里带数字）。

## 7. 同一个叶子，换一副升级过的卡组：0.8% → 80%

「Act-2 BOSS 的 14 条真实决策 × 32 次 rollout = **448 次 playout 零胜**」是个 0.0%，而 0.0% 有两种
读法：那些决策本来就输定了，或者这场战斗在引擎里根本打不赢（那就是规则 bug）。于是直接量：
从**满血**起，用一副真实的 22 张铁甲战士卡组，让同一个贪心 playout 打完整场
（`mcts.rs` 的 `act2_boss_is_winnable_from_full_hp`，每格 120 局，种子固定）：

| 战斗 | 未升级卡组 | 同卡组全升级 |
| --- | --- | --- |
| Act-2 Slavers（SlaverBlue/Taskmaster/SlaverRed） | **0.8%** 胜（1/120，剩 3 HP） | **80.0%** 胜（剩 27.8 HP） |
| Act-1 Hexaghost | **0.0%** 胜（0/120） | **95.8%** 胜（剩 47.3 HP） |

- 引擎没坏：同一副牌升级后能赢 96%，说明战斗可打、叶子没死锁。
- **卡组升级度本身就是一阶杠杆**：升级只改数值（Strike 6→9、Defend 5→8），却把同一个叶子的整场
  胜率从 0.8% 抬到 80%。这也解释了搜索为何在 Boss 房长期给悲观值——它评估的那副牌**真的**赢不了。
- 由此得到一条此前完全没被观测的事实：训练器看不到「这副牌升级了几张」。2026-10-30 起 `[RUN]`
  的卡组段变成 `cards 892/1221 (73% picked) deck 26.2 upg 3.4`（`upgraded` 也进 run record 与
  `[RUN-CUM]`）。营地 smith 率 25% 到底有没有变成升级，从此是数字而不是猜测。
- 首测（4 局冒烟、ep12 权重、`--scaffold-keys 3`）：`deck 27.2 upg 6.8`、smith 11% ⇒ 大约四分之一
  的牌是升级过的，远不止 smith 次数那么少（事件/宝箱/遗物也给升级），但也远不是全升级。

复现（两段都在 release 单测里，只在 `STS_TRACE=1` 时打印，默认不产生噪声）：

```bash
cd slay_next/rust_engine
STS_TRACE=1 cargo test --release --lib act2_boss_is_winnable -- --nocapture
STS_TRACE=1 cargo test --release --lib trace_playout -- --nocapture   # 逐回合 trace
```

**下一步**：升级经济是新的候选一阶杠杆——先用 `upg` 遥测看训练出的卡组实际升级几张、什么时候
升级，再决定是否值得为「营地选择」做一次受控对照。
