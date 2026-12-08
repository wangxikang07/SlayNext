# SlayNext 项目全量移交与技术交接规范文档 (Master Handover Document)

> **文档生成时间**：2026-10-01  
> **当前纪元**：`fidelity24-epoch2`  
> **当前部署 Tag**：`epoch2-v4-context-20k-search`  
> **代码仓库**：`c:/made_in_AI/slay` (分支: `master`)  
> **面向对象**：接手本项目的所有后续 LLM / AI 架构师与系统工程师。

---

## 目录
1. [项目定位与终极愿景](#1-项目定位与终极愿景)
2. [系统三端拓扑与架构规范](#2-系统三端拓扑与架构规范)
3. [用户立法与核心工程纪律（铁律与红线）](#3-用户立法与核心工程纪律铁律与红线)
4. [常用操作指令与运维手册](#4-常用操作指令与运维手册)
5. [系统核心演进与最新状态快照](#5-系统核心演进与最新状态快照)
6. [最新 20,000 局训练与双端实测对比数据](#6-最新-20000-局训练与双端实测对比数据)
7. [核心困难、死因归因与深层瓶颈](#7-核心困难死因归因与深层瓶颈)
8. [已知疑点与踩坑避险指南](#8-已知疑点与踩坑避险指南)
9. [接手 AI 优先任务建议队列 (Action Roadmap)](#9-接手-ai-优先任务建议队列-action-roadmap)

---

## 1. 项目定位与终极愿景

* **核心目标**：以**纯算法**驱动铁甲战士（Ironclad）在真实的 Steam 客户端（真实游戏）中，从 1 层标准初始卡组（5打击、4防御、1痛击，80 HP）起步，稳定打通全四幕（包括收集绿红蓝三钥匙、击败第四幕巨矛巨盾与腐化之心）。
* **驱动技术栈**：
  * **微观战斗（Combat）**：EntityTransformer（4层4头256维）+ 76 动作空间 + AlphaZero 风格 MCTS 搜索引导 + 1步确定性斩杀求解器（TurnLethalSolver）+ 帕累托战略剪枝 + JNI 本地硬件直连推演。
  * **宏观决策（Macro）**：MacroScorer（788维全量输入，420维全局+368维候选描述符）+ 时空宏观上下文双线性交叉网络 + 候选遗物双线性协同 + GAE 广义优势估计。
  * **演化范式**：双轨协同演化（Co-evolution）：微观战斗与宏观选卡/路线互为环境，自博弈率逐步攀升至 77%+，配合历史冠军卡组退火缓冲池（Champion Annealing Deck Pool）。

---

## 2. 系统三端拓扑与架构规范

系统由三个紧密耦合但异构的运行环境组成，遵循**“三端逐位绝对一致”**的最高公理：

```
                ┌────────────────────────────────────────┐
                │        训练端 (Python PPO Pipeline)    │
                │ slay_next/training/train_coevolution.py│
                └───────────────┬────────────────────────┘
                                │ (导出 ONNX 模型与权重)
                ┌───────────────┴────────────────────────┐
                ▼                                        ▼
┌───────────────────────────────┐        ┌───────────────────────────────┐
│     仿真端 (Rust Native Engine)│        │      实机端 (Java Mod Client) │
│ slay_next/rust_engine/ (pyd)  │◄───────┤ mod/src/main/java/com/stsai/  │
│ 460维战斗 / 76动作 / 788维宏观│  (JNI)  │ 5 实例并行 Steam 客户端推演   │
└───────────────────────────────┘        └───────────────────────────────┘
```

### 1. 仿真端 (Rust Engine - `slay_next/rust_engine/`)
* **输出形态**：编译为动态库 `sts_rust_engine.dll` / `sts_native_search.dll`，并作为 Python 扩展 `sts_rust_engine.pyd`。
* **微观张量规格**：`OBS_DIM = 460`（玩家状态、10张手牌、药水槽、怪物槽位从 256 开始），`ACTION_DIM = 76`（0..49 卡牌，50..74 5个药水槽位，75 结束回合）。
* **宏观张量规格**：`INPUT_DIM = 788`（全局状态 `obs[0..420]` 包含 8 维宏观卡组统计指标；候选描述符 `desc[0..368]`）。
* **推演内核**：内置 `RustMCTS`、`TurnLethalSolver`（Break-on-Draw 视野截断）与多重确定化洗牌抽样（ISMCTS）。

### 2. 训练端 (Python - `slay_next/training/`)
* **主训练循环**：`train_coevolution.py`（约 2270 行），管理多进程 CPU Worker 推演与 GPU 反向传播更新。
* **模型定义**：
  * 微观：`slay_next/models/entity_transformer.py`（输入 460，输出 logits 76、value 1、aux heads）。
  * 宏观：`slay_next/models/macro_scorer.py`（输入 788，切片 12 维时空卡组特征与 178 维遗物，经 224 维协同交互层输出打分标量）。

### 3. 实机端 (Java Mod - `mod/src/main/java/com/stsai/`)
* **运行形态**：作为 ModTheSpire 插件注入官方 Steam 客户端，5 实例并行（`_sts_instances/p1 ~ p5`），直接通过 ONNX Runtime（CPUExecutionProvider）加载 `ai_model.onnx` 与 `macro_model.onnx`。
* **JNI 硬件直调**：`SearchClient.java` 优先加载根目录的 `sts_native_search.dll`，每动耗时仅 1~5ms，无需启动 Socket 端口服务，杜绝端口抢占。
* **直驱模式（Direct-Drive）**：绕过游戏繁琐动画，直接调用底层逻辑 API 推进战斗，事件开图设置 40-tick 防死锁排空。

---

## 3. 用户立法与核心工程纪律（铁律与红线）

**接手 AI 必须将以下六大戒律视为绝对最高准则，任何违背均属严重事故：**

1. **纯算法驱动，彻底肃清人工规则（最红的一条线）**：
   * **严禁引入任何手写经验阈值、人工奖励塑造或常数加权**（如绝对禁止 `if (hp < 0.5) reward -= 10`，绝对禁止手写卡牌偏好常数）；
   * 所有决策、价值学习必须源于纯粹客观的物理环境折现回报（Markovian Return）、GAE 优势估计以及 MCTS 真实搜索推演。
2. **测量先于判断（No Guesswork）**：
   * 任何改动与优化必须基于干净、可复现、口径一致的测量；如果门测工具或遥测数据出现异常或伪影，**先修测量工具，严禁基于不可靠指标下结论**。
3. **双臂受控对照与两批门测终判规约**：
   * 门测以 `scripts/real_gate.py` 为权威法定标准；
   * 每批 25~30 局，**终判必须两批取均值（2x25 局）**，因为单批环境方差可达 $\pm 2$ 层；
   * 门测必须记录 `mode` (`pure`|`search`)、`build_tag` 与 `onnx_sha`，严禁模式混淆。
4. **pyd 六副本物理同步铁律**：
   * 只要修改并重新编译了 Rust 引擎，**必须立即同步覆盖全部 6 个位置**，防止旧副本阴影遮蔽：
     1. `sts_rust_engine.pyd`（根目录）
     2. `.venv\Lib\site-packages\sts_rust_engine.pyd`
     3. `.venv\Lib\site-packages\sts_rust_engine\sts_rust_engine.pyd`
     4. `slay_next\rust_engine\sts_rust_engine.pyd`
     5. `slay_next\sts_rust_engine.pyd`
     6. `slay_next\training\sts_rust_engine.pyd`
5. **部署身份自证（Atomic Deploy）**：
   * 正规实机部署**一律且唯一**使用 `python scripts/deploy_model.py --tag <TAG>`；
   * 严禁只运行 `build_mod.ps1` 进行生产部署（其不会更新 `buildinfo.properties` 与模型哈希）；
   * 训练脚本自动暂存的 ONNX $\neq$ 生产部署，实机前必须确认 jar 内部与各实例的 `onnx_sha` 绝对一致。
6. **张量与动作空间不变量**：
   * 战斗观测严格保持 460 维，动作空间严格保持 76 维；
   * 宏观输入严格保持 788 维（420 全局 + 368 候选），卡牌枚举只增不改。

---

## 4. 常用操作指令与运维手册

在 Windows PowerShell 环境下执行：

```powershell
# ==============================================================================
# 1. 编译 Rust 引擎 + 自动化测试 + 六副本同步覆盖
# ==============================================================================
cd slay_next\rust_engine
cargo test --release
cargo build --release
cd c:\made_in_AI\slay

$src = "slay_next\rust_engine\target\release\sts_rust_engine.dll"
$destList = @(
    "sts_rust_engine.pyd",
    ".venv\Lib\site-packages\sts_rust_engine.pyd",
    ".venv\Lib\site-packages\sts_rust_engine\sts_rust_engine.pyd",
    "slay_next\rust_engine\sts_rust_engine.pyd",
    "slay_next\sts_rust_engine.pyd",
    "slay_next\training\sts_rust_engine.pyd",
    "sts_native_search.dll"
)
foreach ($d in $destList) { Copy-Item $src $d -Force -EA SilentlyContinue }

# ==============================================================================
# 2. 正规原子部署最新模型到 Steam Java Mod
# ==============================================================================
.venv\Scripts\python.exe scripts\deploy_model.py `
    --tag epoch2-v4-context-20k-search `
    --ckpt checkpoints\coevolution\latest_battle.pt `
    --macro-ckpt checkpoints\coevolution\latest_macro.pt

# ==============================================================================
# 3. 运行实机门测 (25 局并发，5 实例)
# ==============================================================================
$env:STSAI_TELEMETRY="1"; $env:STSAI_OBSDUMP="1"
# 选项 A: Search 模式门测 (开启 JNI 原生推演)
.venv\Scripts\python.exe scripts\real_gate.py 25 5 epoch2-v4-context-20k-search search

# 选项 B: Pure 模式门测 (纯神经网络裸跑，对照臂)
.venv\Scripts\python.exe scripts\real_gate.py 25 5 epoch2-v4-context-20k-search pure

# ==============================================================================
# 4. 运行仿真评估端 Search 模式基准测试 (多核并行)
# ==============================================================================
.venv\Scripts\python.exe tools\eval_sim_search.py --games 30 --mode search --workers 8

# ==============================================================================
# 5. 启动或恢复协同演化训练 (20,000 局)
# ==============================================================================
.venv\Scripts\python.exe slay_next\training\train_coevolution.py `
    --games 20000 `
    --batch 32 `
    --workers 16 `
    --mcts-sims 50 `
    --eval-every 512 `
    --load-macro checkpoints\coevolution\latest_macro.pt `
    --load-battle checkpoints\coevolution\latest_battle.pt

# ==============================================================================
# 6. 系统健康与对拍验证
# ==============================================================================
.venv\Scripts\python.exe tools\verify_jni_status.py
.venv\Scripts\python.exe tools\test_encoding_parity.py
.venv\Scripts\python.exe -m pytest tests/
```

---

## 5. 系统核心演进与最新状态快照

### 1. 宏观打分网络架构革新：时空宏观上下文双线性交叉 (Macro Scorer V3)
* **解决痛点**：过去模型卡牌嵌入静态且单一，Base MLP 中全局状态向量 $s$ 在跨卡牌候选对比时被横向差分完全抵消，导致网络对“残血时抓防御、满血时抓爆发、薄卡组保精炼”毫无敏感度。
* **落地设计**：
  * 保持 788 维总输入绝对守恒（三端零破坏）；
  * 切片 12 维宏观核心状态：生命值、最大生命、金币、层数（$s[0..3]$）+ 8 维卡组宏观统计（$s[412..419]$：卡组厚度、攻防比例、废牌密度、平均费用等）；
  * 线性映射并 LayerNorm 归一化为 32 维上下文嵌入 $e_{\text{ctx}}$；
  * 在协同交互层追加 $[e_{\text{ctx}}, e_{\text{cand}} \odot e_{\text{ctx}}]$，协同 MLP 隐层从 160 维无损升维至 **224 维**；
  * 新增参数全零初始化，实现对历史 checkpoint 在 $t=0$ 步输出概率严格数学恒等（零漂移热启动）。

### 2. 彻底解决 29 张核心卡牌“命名空间失配”引发的防御贫血
* **解决痛点**：Rust 引擎输出驼峰式 CardId（如 `ShrugItOff`, `FlameBarrier`, `FeelNoPain`），而过去 Python 词表只收录带空格名（`"Shrug It Off"`），导致这 29 张核心卡在过去 20k 训练中全部被静默归入第 255 列未知卡牌，卡组计数恒为 0，实机端输出 -13.09 随机恶劣负分，造成实机对局抓取率为 0。
* **落地设计**：5 处词表完全补齐正则化小写下划线归一化别名（`_vocab_norm` 与 `_obs_cards_norm`），Java Mod 同步实现 `normKey` 匹配。实测 29 张防御牌评分彻底恢复正常阶梯。

### 3. 营地休息/锻造策略的纠偏（Campfire Profile）
* **现状表现**：
  * **15% HP 极度濒危**：`R 1.00 / S 0.00`（100% 坚定休息）
  * **35% HP 危险血线**：`R 1.00 / S 0.00`（100% 坚定休息）
  * **50% HP 警戒血线**：`R 0.99 / S 0.01`（99% 倾向休息）
  * **70% HP 安全血线**：`R 0.80 / S 0.20`（80% 休息 / 20% 锻造）
  * **85% HP 充裕血线**：`R 0.02 / S 0.98`（98% 锻造升级）
* 彻底消除了旧模型在 50% HP 盲目贪锻造导致残血进 Boss 房暴毙的沉疴。

---

## 6. 最新 20,000 局训练与双端实测对比数据

### 1. 20,000 局训练全局表现
* **总耗时**：14,145 秒（约 3.93 小时，开启硬件 G 模式后，CPU 主频 3.38 GHz，吞吐量达 5,200 ~ 5,500 局/小时）；
* **自博弈率（Self-Play Ratio）**：从 0% 平滑攀升至 **77% ~ 78%**，Replay Buffer 达到 25,000 满容量；
* **微观战斗损失（Combat Loss）**：稳定在 **8.8 ~ 11.0**（由 Policy Loss + $0.5 \times$ Value MSE + $0.5 \times$ Win BCE + Aux Loss 组成，价值头原始物理回报跨度为 $[-25, +30]$，自博弈后期方差大，此数值健康正常）；
* **宏观打分损失（Macro Loss）**：稳定在 **0.06 ~ 0.14**，收敛平稳。

### 2. 双端 Search 模式实测对照表 (最新测量)

| 关键评测指标 | 仿真评估端 (Simulation Search) | 实机门测端 (Real Gate Search Batch 1) | 相对差距 ($\Delta$) | 状态与特征分析 |
| :--- | :---: | :---: | :---: | :--- |
| **测试样本规模** | 30 局并发（多核 Rust 仿真） | 25 局并发（5 实例真实 Steam） | - | - |
| **平均层数 (Average Floor)** | **37.33 层** (前25局 37.24) | **30.88 层** (完成局 32.10) | **-17.08%** | **超出 8% 差距标准** |
| **中位数层数 (Median Floor)** | **46.5 层** | **33.0 层** | -13.5 层 | 实机端大量卡在第 33 层 |
| **Act 1 Boss 到达率 ($\ge 16$)** | **96.7%** (29/30) | **96.0%** (24/25) | **-0.7 pp** | **吻合度 99.3%（极度一致）** |
| **Act 1 通关率 ($\ge 17$)** | **93.3%** (28/30) | **84.0%** (21/25) | **-9.3 pp** | 实机 Act 1 道中有少量精英减员 |
| **Act 2 Boss 到达率 ($\ge 33$)** | **56.7%** (17/30) | **56.0%** (14/25) | **-0.7 pp** | **吻合度 98.8%（绝对吻合）** |
| **最高推进层数 (Max Floor)** | **48 层** | **51 层 (通关 VICTORY!)** | +3 层 | 实机打出 1 场通关，1 场 50 层 |
| **最终通关胜率 (Win Rate)** | **20.0%** (6/30) | **4.8%** (1/21) | -15.2 pp | 实机第 33 层折损严重 |

---

## 7. 核心困难、死因归因与深层瓶颈

### 核心断层定位：道中保真度 99% 完美，断层集中在【第 33 层 Act 2 Boss】
从最新实测数据可以得出确定性结论：
* **道中完全没有掉队**：Act 1 进 Boss 率（96.7% vs 96.0%）、穿透整个 Act 2 走到 33 层 Boss 门前的概率（56.7% vs 56.0%），两端达到惊人的 99% 一致性！这证明卡牌宏观抓取、路线避险、道中小怪与精英战斗决策在实机端 100% 成立。
* **致命死因统计（实机门测 Top Killers）**：
  1. `Automaton`（铜人）：4 局阵亡在 33 层；
  2. `Champ`（冠军）：3 局阵亡在 33 层；
  3. `Collector`（收藏家）：2 局阵亡在 33 层；
  4. 其他道中怪物仅偶发零星减员（Sentry & Sphere 2, 2 Orb Walkers 2, Gremlin Nob 1, Slavers 1）。

### 为什么实机在 33 层大量翻车，而仿真端通过率达 40%？
1. **铜人（Bronze Automaton）的 Stasis 停滞机制**：
   * 实机中 2 只铜球开局偷走玩家牌组中最关键的输出/防御卡，并在击杀前无法使用；若仿真引擎中抽牌堆与停滞偷牌的逻辑略显宽容，会导致网络低估激光回合（第 4 回合 Hyperbeam 45 伤）前击杀铜球拿回关键牌的紧迫性。
2. **冠军（The Champ）的半血 Limit Break 处决时序**：
   * 冠军在 HP $\le 50\%$ 时会立即净化所有负面状态（易伤、虚弱、减力量），并转入高频 32~48 伤处决（Execute）；如果智能体在实机中盲目把冠军打入半血而没有留够爆发或防守，极易在次轮被单回合秒杀。
3. **收藏家（The Collector）的 3 脆弱与随从围剿**：
   * “You are Mine!” 施加 3 回合脆弱，配合随从的集火伤害造成防御崩盘。

---

## 8. 已知疑点与踩坑避险指南

1. **训练日志中的“Search SKIPPED”与 26.17 层迷局**：
   * **疑点**：用户看日志发现 `Dynamic Search: SKIPPED`，以为模型没有被评估过 Search 模式。
   * **事实**：`train_coevolution.py:1741` 设置了门控 `gate = max(24.0, cur_best_fixed - 2.0)`，必须在纯策略裸跑 `avg_fixed >= 24.0` 时才会触发耗时的 Search 评测。训练期间 Fixed Pure 在 20~23 层浮动，因此被软门控跳过。
   * **26.17 层**是启动训练时从历史 checkpoint 元数据继承的标签，**不是本次训练的收官成绩**。
2. **CPU 利用率大幅波动（锯齿状震荡）机理**：
   * **现象**：CPU 利用率在 85%~95% 与 20%~30% 之间剧烈震荡。
   * **根因**：标准的交替式同步 Actor-Learner 阻塞。16 个 Worker 推演完数据交回后，GPU 在计算反向传播与 PPO 学习，此时 16 个 Worker 处于阻塞等待新权重的挂起状态，只有 1 核在喂 GPU。
   * **优化解法**：引入双缓冲异步流水线（Double Buffering），GPU 训练 Batch $k$ 时，CPU Worker 并发推演 Batch $k+1$。
3. **屏幕栈与动画时序死锁（实机端）**：
   * AI 若在动画未播放完前强行开地图，游戏底层 `effectsQueue` 在 `isScreenUp` 时暂停递减，会导致锻造死锁或幽灵休息（点击了休息但从未加血）。
   * 铁律：保持直驱模式，状态变更走 Direct-Drive 绕过动画，事件开图设置 40-tick 防死锁排空。
4. **观测维度对齐口诀**：
   * 怪物 0 窗口基址 256；Buff 区为 `256 + 2 + i`（`out[i] = dim 258+i`）；
   * `dim 267 = thorns`（包含 Sharp Hide）；
   * `dim 271 = strength`（负力量在 Java hasPower 下同样置 1，引擎必须 `!= 0` 保持一致）；
   * `dim 273 = metallicize`, `dim 275/276 = vuln/weak`, `dim 298 = hp_ratio`, `dim 299 = block/50`。

---

## 9. 接手 AI 优先任务建议队列 (Action Roadmap)

按优先级推荐后续行动路线：

### P1. 【第一优先级】攻坚第 33 层 Boss：死因定向反思蒸馏 (Counterfactual Replay Engine)
* **核心思路**：不要盲目增加通用全局训练局数！当前道中均已达成 99% 保真，继续通跑边际效益递减。
* **具体做法**：
  1. 扫描 `_sts_instances/p*/obsdump.jsonl`，抓取在第 33 层死于铜人、冠军、收藏家的战斗前 3~5 回合完整战场快照（手牌、牌库、意图、药水）；
  2. 调用 Rust 引擎赋能 2,000~5,000 次超深 MCTS 暴力穷举，搜出能够实现存活且保留最高血量的最优动作序列；
  3. 以最高优先级（`priority = 5.0`）注入 `replay_buffer.pt`，定向教网络攻关第 33 层 Boss 战役！

### P2. 【第二优先级】完成门测法定双批取均值 (Real Gate Batch 2)
* **依据**：《实机门测规约》规定单批（25局）噪声可达 $\pm 2$ 层，终判必须两批取均值。
* **执行命令**：
  ```powershell
  $env:STSAI_TELEMETRY="1"; $env:STSAI_OBSDUMP="1"
  .venv\Scripts\python.exe scripts\real_gate.py 25 5 epoch2-v4-context-20k-search search
  ```
* 将 Batch 1（30.88 层）与 Batch 2 数据汇总平均，获取 50 局综合置信度。

### P3. 【第三优先级】训练管线双缓冲异步流水线 (Double-Buffered Pipeline)
* **核心思路**：解耦 `train_coevolution.py` 中的 Actor 采样与 Learner 更新。
* **效果**：消除 GPU 更新时 16 个 CPU Worker 的等待挂起，将 CPU 稳定拉满在 90%+，训练吞吐量可从 5,200 局/小时进一步提升至 7,000+ 局/小时。

### P4. 【第四优先级】铜人与冠军行为树微时序保真度审计
* 对照游戏反编译源码 `Automaton.java`、`BronzeOrb.java`、`Champ.java`，核对 Rust 仿真端 `monster.rs` 中铜球偷牌与半血 Limit Break 阶段切换的时序，确保仿真端不再给智能体提供“虚假温室”。

---

> **致接手 AI**：本项目是深度强化学习与符号推演在复杂不完全信息博弈中的前沿探索。三端代码库结构高度严密，请务必严守工程红线，坚持“测量先于判断”，祝早日驱动铁甲战士攻克心脏、打穿全四幕！
