# SlayNext 3.0 项目全量移交与技术交接规范文档 (Master Handover Document)

> **文档生成时间**：2026-10-18  
> **当前纪元版本**：`fidelity36-act4-heart-epoch2`  
> **代码仓库根目录**：`c:/made_in_AI/slay` (主分支: `fix/train-vs-real-parity` / `master`)  
> **面向对象**：接手本项目的所有后续 LLM / AI 架构师、强化学习算法研究员与系统工程师。

---

## 目录
1. [项目定位与终极愿景](#1-项目定位与终极愿景)
2. [系统三端拓扑与架构规范](#2-系统三端拓扑与架构规范)
3. [三端张量守恒与数据结构不变量](#3-三端张量守恒与数据结构不变量)
4. [核心工程纪律与红线（开发铁律）](#4-核心工程纪律与红线开发铁律)
5. [系统核心演进与最新里程碑](#5-系统核心演进与最新里程碑)
6. [核心待解难题：第四幕红钥匙 (Recall) 长程信用断层深度剖析](#6-核心待解难题第四幕红钥匙-recall-长程信用断层深度剖析)
7. [纯算法破局路线研讨与约束边界](#7-纯算法破局路线研讨与约束边界)
8. [常用运维、测试与复现实操手册](#8-常用运维测试与复现实操手册)

---

## 1. 项目定位与终极愿景

* **核心目标**：以**纯算法（Pure RL + MCTS 深度推演 + 自博弈协同演化）**驱动《杀戮尖塔》（Slay the Spire）铁甲战士（Ironclad），在真实的 Steam 客户端（真实原生游戏运行环境）中，从 1 层标准初始卡组（5打击、4防御、1痛击，80 HP）起步，稳定打通全四幕（集齐绿、蓝、红三钥匙，开启终局大门，击败第四幕巨盾巨矛双精英并**彻底击杀腐化之心 The Corrupt Heart 碎心通关**）。
* **驱动技术栈**：
  * **微观战斗 (Combat)**：`EntityTransformer`（4 层 4 头 256 维实体自注意力）+ 76 维动作空间 + AlphaZero 风格 MCTS 在线搜索引导 + 1 步确定性斩杀求解器（`TurnLethalSolver`，带 Break-on-Draw 视野截断）+ 帕累托战略剪枝 + JNI 本地硬件直连推演。
  * **宏观决策 (Macro)**：`MacroScorer`（791 维全量输入，423 维全局状态 + 368 维候选描述符）+ 时空宏观上下文双线性交叉网络（Cross-Synergy）+ 候选卡牌/遗物协同打分 + GAE 广义优势估计。
  * **演化范式**：双轨协同演化（Co-evolution）：微观战斗网络与宏观选卡/路线网络互为环境同步训练，配合历史冠军卡组退火缓冲池（Champion Deck Pool）防止灾难性遗忘。
* **开发最高红线**：
  * **绝对杜绝人工经验规则**：严禁在代码中硬编码任何单怪、单卡、单层的手写规则或人为动作干预（例如严禁编写 `if floor >= 45 and hp > 50%: action = Recall`，严禁硬编码卡牌加减分）。
  * **所有策略进化必须源于纯数学、强化学习物理环境奖励与因果表征。**

---

## 2. 系统三端拓扑与架构规范

系统由三个紧密耦合但底层异构的运行环境组成，遵循**“三端逐位绝对一致”**的三端铁律：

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
│ 460维战斗 / 76动作 / 791维宏观│  (JNI)  │ 5 实例并行 Steam 客户端推演   │
└───────────────────────────────┘        └───────────────────────────────┘
```

### 1. 仿真端 (Rust Engine - `slay_next/rust_engine/`)
* **输出形态**：编译为原生动态库 `sts_rust_engine.dll` / `sts_native_search.dll`，并作为 Python C 扩展 `sts_rust_engine.pyd`。
* **功能**：高保真模拟战斗物理、遗物状态机、48 个事件状态机、地图与全四幕游戏流程。单核每秒推演上万步。
* **推演内核**：内置 `RustMCTS`、`TurnSequencePlanner`、`TurnLethalSolver` 与多重确定化洗牌抽样（ISMCTS）。

### 2. 训练端 (Python - `slay_next/training/`)
* **主训练管线**：`train_coevolution.py`（约 4380 行），管理多进程 CPU Worker 推演与 GPU 反向传播更新。
* **模型定义**：
  * `slay_next/models/entity_transformer.py`：微观战斗网络（Actor-Critic + 实体注意力）。
  * `slay_next/models/macro_scorer.py`：宏观打分网络（MacroScorer + MacroCritic + 双线性交叉协同层）。

### 3. 实机端 (Java Mod - `mod/src/main/java/com/stsai/`)
* **输出形态**：`stsai-mod.jar`（部署于 Steam `SlayTheSpire/mods/` 目录）。
* **功能**：以 Mod 形式注入真实 Steam 客户端。直驱模式（Direct Drive）绕过原生动画与卡顿，多实例并发运行（通常 5 并行实例），通过 ONNX Runtime 或 JNI 原生推演做实时决策。

---

## 3. 三端张量守恒与数据结构不变量

### 3.1 微观战斗维度守恒
* **观测维度 `OBS_DIM = 460`**：
  * `obs[0..7]`：玩家基础状态（HP, MaxHP, Block, Energy 等）。
  * `obs[8..167]`：10 张手牌槽位嵌入（每张牌 16 维：卡牌 ID、升级、耗能、类型等）。
  * `obs[168..197]`：5 个药水槽位嵌入（每个 6 维）。
  * `obs[198..255]`：遗物与状态特征位。
  * `obs[256..459]`：怪物槽位窗口（怪物 0 基址 256；Buff 区为 `256 + 2 + i`，例如 `dim 267 = thorns`, `dim 271 = strength`, `dim 273 = metallicize`, `dim 275/276 = vuln/weak`, `dim 298 = hp_ratio`, `dim 299 = block/50`）。
* **动作空间 `ACTION_DIM = 76`**：
  * `0..49`：卡牌打出动作（10 张手牌 $\times$ 5 个目标怪物槽位）。
  * `50..74`：药水使用动作（5 个药水槽位 $\times$ 5 个目标）。
  * `75`：结束回合（End Turn）。

### 3.2 宏观打分维度守恒
* **输入维度 `INPUT_DIM = 791`**：由 **423 维全局状态向量** 与 **368 维候选动作描述符** 拼接而成（$423 + 368 = 791$）。
* **全局状态 `obs[0..422]` (423 维)**：
  * `obs[0..3]`：HP 比例、MaxHP、金币、当前层数。
  * `obs[4..411]`：遗物与卡组全局状态。
  * `obs[412..419]`：8 维宏观卡组统计特征（攻击牌比例、技能牌比例、平均耗能、废牌与初始牌比例 `starter_curse_ratio` 等）。
  * `obs[420]`：**Ruby Key（红钥匙，是否持有）**。
  * `obs[421]`：**Emerald Key（绿钥匙，是否持有）**。
  * `obs[422]`：**Sapphire Key（蓝钥匙，是否持有）**。
* **候选描述符 `desc[0..367]` (368 维)**：
  * `OFF_DTYPE = 0`（8 维 One-hot 动作类型：选卡、地图、商店、营地、宝箱等）。
  * `OFF_CARD = 8`（300 维卡牌/遗物/物品 One-hot 槽位）。
  * `OFF_REST = 308`（6 维营地动作：0 睡觉 Rest, 1 锻造 Smith, 2 回忆 Recall, 3 举重 Lift, 4 抽烟 Toke, 5 挖宝 Dig）。
  * `OFF_PASS = 345`（Pass / Skip / 离开标志位）。
  * `OFF_SPRICE = 346`（紧迫度 / 价格归一化特征）。
  * `OFF_SITEM = 350`（商店/物品槽位类别：0 购卡, 1 遗物/物品, 2 药水, 3 删牌, 4 离开）。
* **宝箱蓝钥匙 Dedicated Slot（关键不变量）**：
  * 蓝钥匙使用专属物品槽位 `SAPPHIRE_KEY_RELIC_SLOT = 178`。
  * 描述符严格设置为：`d[OFF_DTYPE + DT_SHOP] = 1.0`，`d[OFF_SITEM + 1] = 1.0`，`d[OFF_CARD + 178] = 1.0`，`d[OFF_SPRICE] = 0.0`，且**严格保证 `d[OFF_PASS] = 0.0`**（严禁与商店离开特征混淆）。

---

## 4. 核心工程纪律与红线（开发铁律）

1. **三执行纪律**：
   - **测量先于判断**：任何结论以干净、口径一致的测量为前提；门测字段或遥测出伪影时先修测量工具。
   - **双臂 + mode 入档**：仿真规则修复入训前必须跑受控双臂归因对照（150代，同起点、同评估种子）；门测记录必须包含 mode (`pure`|`search`)、`build_tag` 与 `onnx_sha`。
   - **相位末提交 Git**：阶段性验证或工单完成时立即提交 git。
2. **pyd 六副本同步铁律**：
   - 编译 Rust 引擎后必须同步到全部 6 个位置，防止旧副本遮蔽：
     1. `sts_rust_engine.pyd`（根目录）
     2. `.venv\Lib\site-packages\sts_rust_engine.pyd`
     3. `.venv\Lib\site-packages\sts_rust_engine\sts_rust_engine.pyd`
     4. `slay_next\rust_engine\sts_rust_engine.pyd`
     5. `slay_next\sts_rust_engine.pyd`
     6. `slay_next\training\sts_rust_engine.pyd`
3. **SIM_VERSION 纪元制**：
   - 仿真规则变更即新纪元，需同步修改 Python 标签与 Rust `lib.rs` 编译常量。跨纪元指标不可比。
   - 当前纪元：`fidelity36-act4-heart-epoch2`。
4. **部署身份自证**：
   - 正规部署一律使用 `python scripts/deploy_model.py --tag <TAG>`。
   - 严禁仅依赖 `build_mod.ps1` 进行生产部署（其不刷新 `buildinfo.properties`）。
   - 训练自动导出 ONNX $\neq$ 部署，实机运行前核对 jar 内 `onnx_sha`。
5. **纯强化学习无偏原则**：
   - 严禁硬编码单卡偏好、单怪特判或人工指定动作。所有行为偏好必须通过状态表征、状态空间设计与奖励函数自然涌现。

---

## 5. 系统核心演进与最新里程碑

### 5.1 已彻底攻克的历史技术难点
1. **三端 76 动作空间与 460/791 维观测 100% 逐位对齐**：通过 `tools/test_encoding_parity.py` 与 `tools/test_macro_feature_parity.py` 双重硬性自动化对拍验证。
2. **宝箱蓝钥匙特征混淆消除（100% 成功实证）**：
   - 旧实现：蓝钥匙被编码为 `OFF_PASS = 1.0`（与商店空手离开混淆），打分被历史严重惩罚（$-29.95$），导致评测抓取率恒为 **0.000%**。
   - 新实现：分配专属 `SAPPHIRE_KEY_RELIC_SLOT = 178`，`OFF_PASS = 0.0`。
   - **最新实测**：蓝钥匙拾取率从 **0.0% 飙升至 80.0%**（10 场标杆评测中 8 场自发选择蓝钥匙！）。
3. **绿钥匙（烈火精英）自主寻路与击败**：
   - 标杆评测中智能体自发寻路烈火精英并击杀获胜率达 **30.0%**。
4. **微观战斗能力**：
   - 标杆 30 种子评估均值达 **44.37 层**；
   - 关底 Boss 到达率 100%，第一幕通过率 90%~93%，第二幕通过率 60%~73%。
   - 巨盾巨矛（背刺朝向 1.5 倍倍率）与腐化之心（心跳反噬 Beat of Death、锁伤上限 Invincible）机制在 Rust 引擎中 100% 保真闭环。

---

## 6. 核心待解难题：第四幕红钥匙 (Recall) 长程信用断层深度剖析

### 6.1 核心问题现象
在刚刚结束的 20,000 局协同演化训练中：
* **Stage 1 (0 ~ 6k 局，预置 2 钥匙)**：由于开局预置了红+蓝钥匙，只需自主拿下绿钥匙，训练期第四幕到达率达 **10% ~ 14%**，标准卡组推进均值达 **44.8 层**，智能体经历了数千场第四幕实战。
* **Stage 2 (6k ~ 13k 局，预置 1 钥匙)**：按计划下调，第四幕到达率降至 **2% ~ 9%**。
* **Stage 3 (13k ~ 20k 局，预置 0 钥匙，100% 自主探索)**：第四幕到达率直接跌至 **0.0% ~ 0.1%**。在评测端（30 种子标杆评估），**无一局进入第四幕（0/30）**。

### 6.2 根因定位与对局复盘实证 (Seed 686579304)
对标杆种子 `686579304` 的完整对局追踪（该局已成功击杀烈火精英拿到绿钥匙，且在宝箱拿到蓝钥匙，持有 `Keys=(False, True, True)`）：

```
[Floor 48] 战胜大嘴怪，当前血量 64/77 HP (健康度高达 83.1%)
[Floor 49] 终局营地（Boss 前最后一个营地，也是拿红钥匙的最后机会）：
           候选打分: SMITH = +29.32  vs  RECALL = -18.42
           两者分差高达 47.74 分！模型确定性选择 SMITH（卡牌升级）！
[Floor 50] 击杀时光吞噬者 (Time Eater)
[Floor 51] 因缺少红钥匙，系统判定为普通第三幕通关 (VICTORY, Floor 51, Win=False)，无缘第四幕！
```

### 6.3 为什么强化学习会将 Recall 打压到 -18 ~ -44 分？（数学机理）
这是典型的**“马尔可夫决策过程长程延迟信用分配塌缩 (Credit Assignment Lag & Collapse)”**：

1. **即时确定性收益 vs 远期高风险收益**：
   * **锻造 (Smith)**：即时、稳定增强卡组战斗力（每打出一次多打 3 伤或多叠 3 防），降低后续战斗损血，在每一步 GAE 计算中均能获得即时正向优势。
   * **回忆 (Recall)**：在第 49 层点下 Recall，**即时战斗力提升为 0**（甚至相对少了一次强化卡牌的机会）。
2. **联合概率极度稀疏**：
   * Recall 能获得正向奖励的前提是最终**彻底击杀腐化之心**获取 `win_bonus = 3.0`。
   * 但在 0 钥匙自主探索中，该事件的联合概率为：
     $$P(\text{Final Win}) = P(\text{Green}) \times P(\text{Blue}) \times P(\text{Ruby}) \times P(\text{Clear Act 3}) \times P(\text{Kill Heart}) \approx 0.05\%$$
3. **负反馈死锁恶性循环**：
   * 在 99.9% 未能碎心的对局中，选了 Recall 的样本因为少了一次升级，后续对局略微劣于选了 Smith 的样本；
   * GAE 优势估计将这一劣势直接回传并扣减 Recall 的动作概率；
   * 训练循环不断降低 Recall 的 Logit（从初始的 -15 一路下滑至 -44 乃至更低）；
   * 最终在评估（$\arg\max$）中，Recall 永远不可能击败 Smith，导致自发进入第四幕的通道被模型自身**确定性封死**。

---

## 7. 纯算法破局路线研讨与约束边界

> **重要前提**：严禁硬编码人工规则（如写死第 49 层强制 Recall）。接手的 AI 需从**状态表征工程、强化学习目标函数、或经验回放分布**角度提出严谨的算法方案。

### 路线 1：宏观特征显式感知钥匙状态（Key-State Aware Feature Cross，推荐度：高）
* **理论缺陷**：当前 `MacroScorer` 在打分营地候选时，Recall 的描述符 `desc[OFF_REST + 2]` 与全局状态中的 `obs[420..422]`（已持有的钥匙状态）没有非线性交叉。
* **算法改造**：在 `MacroScorer` 的双线性协同层中，将营地候选嵌入 $\mathbf{e}_{\text{camp}}$ 与钥匙状态特征 $\mathbf{e}_{\text{keys}}$ 进行显式特征交叉：
  $$\mathbf{e}_{\text{synergy}} = \mathbf{e}_{\text{camp}} \odot \mathbf{W}_{\text{key}} \mathbf{s}_{\text{keys}}$$
* **物理因果**：让网络具有足够的表达能力去拟合：“当玩家手中已经集齐绿钥匙与蓝钥匙（`emerald=1, sapphire=1`）时，红钥匙是通往终局碎心大奖的唯一因果路径”；而在 0 钥匙状态下，Recall 保持低优先级。

### 路线 2：双钥匙关键分叉对局的定向优先回放（Targeted Counterfactual PER，推荐度：高）
* **理论机制**：在 Stage 1 和 Stage 2 训练中，系统通过脚手架生成了大量“持有双钥匙并在营地 Recall 最终进第 4 幕”的高质量轨迹。
* **算法改造**：将这些具备高价值信息的关键分叉样本打上高优先级标签（Priority Weight），在 Stage 3 训练中保证宏观网络每个 Batch 持续采样一定比例的双钥匙营地决策样本，打破稀疏反馈的恶性循环。

### 路线 3：基于目标导向的势能奖励塑造（Goal-Conditioned PBRS，推荐度：中）
* **理论机制**：根据 Ng et al. 的势能函数理论（Potential-Based Reward Shaping, PBRS），设计不改变最优策略的势能函数：
  $$\Phi(s) = \gamma \cdot \text{KeyCount}(s) \cdot \mathbb{I}(\text{Floor} \ge 35)$$
  $$F(s, a, s') = \gamma \Phi(s') - \Phi(s)$$
* **效果**：当在终局收集到关键钥匙时，提供与折扣因子相容的势能增量，使 Recall 在拿到钥匙的瞬间获得即时无偏马尔可夫激励。

---

## 8. 常用运维、测试与复现实操手册

### 8.1 快速复现测试命令 (PowerShell)

```powershell
# 1. 运行三端特征与编码对拍测试（修改任何张量后必须 100% 通过）
.venv\Scripts\python.exe tools\test_encoding_parity.py
.venv\Scripts\python.exe tools\test_macro_feature_parity.py

# 2. 运行第四幕专项零偏置单测
.venv\Scripts\python.exe -m pytest tests\test_act4_zero_bias.py -v

# 3. 运行 Rust 引擎全量测试套件 (197+ tests)
cd slay_next\rust_engine
cargo test --release
cd c:\made_in_AI\slay

# 4. 同步 Rust 引擎六副本 pyd (编译 Rust 后必须执行)
$src="slay_next\rust_engine\target\release\sts_rust_engine.dll"
foreach ($d in @("sts_rust_engine.pyd",".venv\Lib\site-packages\sts_rust_engine.pyd",".venv\Lib\site-packages\sts_rust_engine\sts_rust_engine.pyd","slay_next\rust_engine\sts_rust_engine.pyd","slay_next\sts_rust_engine.pyd","slay_next\training\sts_rust_engine.pyd")) { Copy-Item $src $d -Force -EA SilentlyContinue }

# 5. 编译打包 Java Mod (必须产出 Java 8 major 52 字节码)
powershell -ExecutionPolicy Bypass -File mod\build_mod.ps1

# 6. 正式部署 Jar 并刷新 buildinfo
.venv\Scripts\python.exe scripts\deploy_model.py --tag <TAG_NAME> --skip-export

# 7. 运行标杆搜索评估 (30 局固定种子)
.venv\Scripts\python.exe tools\eval_sim_search.py --games 30 --mode search --sims 50 --workers 8

# 8. 启动 20,000 局协同演化训练
.venv\Scripts\python.exe slay_next\training\train_coevolution.py --games 20000 --workers 12 --mcts-sims 50 --scaffold-keys 2 --scaffold-keys-decay-steps 6000 13000 --log-file logs/train_run.log
```

### 8.2 关键代码文件速查索引
* 训练主循环与宏观打分执行：`slay_next/training/train_coevolution.py` (重点关注 `build_choices()`、`game_loss()` 与 `play_coevolve_game()`)
* 宏观打分网络架构：`slay_next/models/macro_scorer.py` (重点关注 `MacroScorer`、双线性协同层 `synergy_mlp`)
* 战斗微观网络架构：`slay_next/models/entity_transformer.py`
* Rust 仿真引擎全流程：`slay_next/rust_engine/src/full_run.rs`、`game.rs`、`monster.rs`
* 实机端宏观编码与决策：`mod/src/main/java/com/stsai/MacroEncoder.java`、`MacroInference.java`
* 实机端战斗控制器：`mod/src/main/java/com/stsai/AIBattleController.java`
* 遗物资源字典：`mod/src/main/resources/macro_obs_relics.json` (蓝钥匙 slot 178)

---

> **致接手工程师 / AI 的寄语**：  
> SlayNext 项目的三端物理保真度（Rust 引擎、Python 训练、Java 客户端）已经完成了全面严密的工程闭环，且刚刚成功攻克了宝箱蓝钥匙的历史混淆。目前阻碍模型自主打穿全四幕并碎心的**最后一道技术屏障**，正是**“终局营地 Recall 动作的强化学习长程信用分配断层”**。希望您能基于纯算法与表征机制，给出具有优雅理论支撑的终极解法！
