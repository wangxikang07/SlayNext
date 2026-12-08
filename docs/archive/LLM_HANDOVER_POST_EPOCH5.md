# SlayNext 深度工程移交与技术演进路线图 (Epoch 5 收官版)

> **归档时间**：2026-10-29  
> **文档密级**：核心研发移交资料  
> **面向对象**：强化学习算法研究员 / 系统工程师 / 仿真架构师  
> **单一现状真源**：本文档与 [`docs/STATE.md`](file:///c:/made_in_AI/slay/docs/STATE.md)、[`docs/plans/2026-10-29-handover-tasklist.md`](file:///c:/made_in_AI/slay/docs/plans/2026-10-29-handover-tasklist.md) 保持逐位一致。

---

## 目录索引
1. [项目定位与不可逾越的五大红线](#一-项目定位与不可逾越的五大红线)
2. [当前系统已固化的可靠地基（接手底座）](#二-当前系统已固化的可靠地基接手底座)
3. [核心算法与机理痛点剖析与落地工单](#三-核心算法与机理痛点剖析与落地工单)
   - [痛点一：心胜价值头（T10）从离线高 AUC 到在线搜索的闭环落地 (P1)](#痛点一心胜价值头t10从离线高-auc-到在线搜索的闭环落地-p1)
   - [痛点二：微观平铺推演（Rollout）对高阶流派的认知盲区 (P2)](#痛点二微观平铺推演rollout对高阶流派的认知盲区-p2)
   - [痛点三：宏观卡组构建与三钥匙阶梯退火 (T11 · P0)](#痛点三宏观卡组构建与三钥匙阶梯退火-t11--p0)
   - [痛点四：仿真引擎保真度边缘死角补齐 (P2)](#痛点四仿真引擎保真度边缘死角补齐-p2)
   - [痛点五：真实 Steam 客户端活体实机门测闭环 (P0)](#痛点五真实-steam-客户端活体实机门测闭环-p0)
4. [架构与工程整洁度演进蓝图（可持续性维护 · P1）](#四-架构与工程整洁度演进蓝图可持续性维护--p1)
   - [1. `train_coevolution.py` 单文件巨石（Monolith）解耦方案](#1-train_coevolutionpy-单文件巨石monolith解耦方案)
   - [2. 测试体系金字塔化与分级 CI 优化](#2-测试体系金字塔化与分级-ci-优化)
   - [3. 数据与权重资产（Data Assets）生命周期治理](#3-数据与权重资产data-assets生命周期治理)
   - [4. 跨端导出符号与 C-ABI 边界隔离](#4-跨端导出符号与-c-abi-边界隔离)
5. [四阶段任务拓扑与实施排期](#五-四阶段任务拓扑与实施排期)
6. [标准工程命令速查表](#六-标准工程命令速查表)

---

## 一、 项目定位与不可逾越的五大红线

### 1. 项目终极目标
以**纯算法（PPO + MCTS 教师蒸馏 + 自博弈）驱动铁甲战士（Ironclad）**在真实 Steam 客户端打通全四幕（包括关底腐化心脏），**全流程零人工经验规则注入**。

### 2. 五大红线纪律（违者必撤）
1. **三端语义逐位绝对一致**：
   - 拓扑：**Rust 引擎**（仿真端） $\leftrightarrow$ **Python PPO**（训练端） $\leftrightarrow$ **Java Mod**（实机 Steam 客户端）。
   - **460 维战斗观测、76 维动作掩码、791 维宏观决策向量语义必须逐位完全一致**。严禁任一端使用其他两端无法计算的信息。
2. **测量先于判断（拒绝虚假高值）**：
   - 任何改动必须先修测量工具，以口径一致的数据为依据。
   - **严禁引用单个 64 局批次的瞬时高值**（单批标准差达 $\pm 3.84\%\sim 6.81\%$）。所有阶段终判必须按项目规约**两批以上合池（n $\ge$ 50）**并记录噪声指标。
3. **pyd 六副本同步铁律**：
   - 任何 Rust 引擎的修改，必须运行 `python scripts/build_engine.py` 自动同步并断言 8 处二进制副本一致性，严防旧代码静默遮蔽。
4. **SIM_VERSION 纪元制**：
   - 仿真规则变更即升级纪元（当前：`fidelity39-boss-relic-epoch5`）。跨纪元权重与指标不可比，历史基准分自动归零。
5. **绝对零人工规则先验**：
   - **严禁为了让模型学会 Recall 或宝箱取舍而人为加入任何偏置或规则奖励**。系统能力必须全部源自终局奖励的反向传播。

---

## 二、 当前系统已固化的可靠地基（接手底座）

接手人员无需重新排查历史遗留的低级环境问题，以下基础设施已 100% 验证达标：

```mermaid
flowchart TD
    subgraph S1["底层一致性与纪元对账"]
        G1["SIM_VERSION 单一真源<br>触及引擎 56 脚本 / 有效守卫 51 / 白名单 5"]
        G2["scripts/build_engine.py<br>8 处二进制哈希自动同步与断言"]
    end
    subgraph S2["严格前置自动化门禁"]
        P1["Precommit 五级门禁<br>哈希/Rust(634)/Python(352)/Java/Golden"]
        P2["Java Golden Parity<br>战斗/卡奖/Boss遗物 100% 逐位匹配"]
    end
    subgraph S3["算法与仿真升级 (Epoch 5)"]
        E1["Boss 遗物 RL 化<br>消除 19% 重复候选 Bug 与手写打分表"]
        E2["T10 心胜双头价值网络<br>5 折 CV AUC 达 0.7313，打破 0.006 盲区"]
    end
    S1 --> S2 --> S3
```

- **纪元守卫覆盖**：实测**触及引擎的脚本 56 个，其中有效守卫 51 个、白名单 5 个**（构建/同步/孤儿清理/自检类工具，各自带理由）；旧的「53 个入口 100% 接入」是数错的。[`tests/test_engine_guard_coverage.py`](file:///c:/made_in_AI/slay/tests/test_engine_guard_coverage.py) 用 AST（不是全文搜 `guard(`）判定模块级/main 块或被可达函数调用，注释与死函数不算数——改成 AST 判定时立刻抓出两个连 `py_compile` 都过不去的工具。
- **提交前五级门禁（Pre-commit Gate）**：执行 `python scripts/precommit.py` 可一键完成：六副本一致性 $\to$ Rust 634 测试全绿 $\to$ Python 352 测试全绿 $\to$ Java 编译 $\to$ Java 离线三相位 Golden 逐位对拍。
- **Boss 遗物强化学习化**：删除了 Rust 和 Java 端双份手写打分表，升级为标准 `RunPhase::BossRelic` 相位，修复了 `(rng+2)%15` 导致 19.11% 重复候选的严重环境 Bug。
- **T10 心胜双头价值网络研发完成**：训练出 5 折按局交叉验证 AUC 达 **0.7313 / 0.7232** 的双头模型（[`data/run_value_model.pt`](file:///c:/made_in_AI/slay/data/run_value_model.pt)），单步候选动作极差从 0.006 全平扩大至 0.042~0.051。

---

## 三、 核心算法与机理痛点剖析与落地工单

---

### 痛点一：心胜价值头（T10）从离线高 AUC 到在线搜索的闭环落地 (P1)

#### 1. 现象与根因
- **现状**：离线模型虽然 AUC 达 0.73 且在 `tools/probe_heart_discrimination.py` 中实现了 1/12 (8.3%) 的无先验碎心，但**它尚未接入生产训练主线 `train_coevolution.py`**。
- **危害**：在线 MCTS 教师推演依然使用旧的常数 rollout 启发式，导致教师网络在第四幕心脏房无法生成高质量的 MCTS 目标动作分布供学生网络蒸馏。

#### 2. 落地实施方案
- **改动文件**：[`slay_next/training/train_coevolution.py`](file:///c:/made_in_AI/slay/slay_next/training/train_coevolution.py)
- **改动步骤**：
  1. 在战斗搜索配置中正式开放 `--battle-search-value run_value` 并默认指向 `data/run_value_model.pt`；
  2. 验证多进程推理下（12 Worker）该模型在 CPU/GPU 上的显存占用与吞吐衰减（预期耗时增加应 $< 8\%$）；
  3. 执行 150 代受控双臂实验：
     - **Control 臂**：`--battle-search-value rollout`（当前主线）
     - **Treatment 臂**：`--battle-search-value run_value --run-value-path data/run_value_model.pt`
- **验收命令与判决标准**：
  ```powershell
  .venv\Scripts\python.exe tools\paired_ab.py --baseline <CTRL_CKPT> --candidate-weights <TREAT_CKPT> --games 50 --sims 25
  ```
  - **PASS 标准**：在保持前三幕通关率持平的前提下，第四幕进门后的碎心胜率显著提升，配对成对检验 95% 置信区间下界 $> 0$。

---

### 痛点二：微观平铺推演（Rollout）对高阶流派的认知盲区 (P2)

#### 1. 现象与根因
- **现状**：[`slay_next/rust_engine/src/mcts.rs:680`](file:///c:/made_in_AI/slay/slay_next/rust_engine/src/mcts.rs#L680) 中的平铺续演依靠手写 `greedy_pick`（击杀 > 净保血 > 铺场 > 伤害 > 格挡）。
- **瓶颈**：手写贪心规则存在三大流派认知盲区：
  1. **自残流**：不敢在健康血量主动打出《献祭》压血换费；
  2. **消耗流**：无法识别使用《恶魔之焰》彻底清空牌库换取下回合神抽的收益；
  3. **延迟斩杀**：无法在残局控怪血量以便利用《收割者》吸满血量。
- **警惕误区**：**严禁重新投入数周时间编写 C++ LibTorch 或内联 AVX2 小网络**。实测证明特征拼接 + 矩阵乘法耗时约 4.31 $\mu\text{s}$，相比贪心规则（4.15 $\mu\text{s}$）毫无速度优势，且引入跨平台崩溃风险。

#### 2. 落地实施方案
- **第一步：启发式上限实验（零工程代价）**：
  在 Python 评估端，直接使用已训练好的高性能战斗模型（`latest_battle.pt`）作为 rollout policy，与 `greedy_pick` 在 50 个高难度残局种子上对拍。
- **第二步：决策判定**：
  - 若大型神经网络作为 rollout policy 都未能显著优于 `greedy_pick`，说明**微观搜索不是核心约束，瓶颈依然在宏观卡组上**，彻底停止该方向投入；
  - 若大型网络显著压制贪心规则，则提取网络注意力的高维特征，作为轻量引导标记注入推演。

---

### 痛点三：宏观卡组构建与三钥匙阶梯退火 (T11 · P0)

#### 1. 现象与根因
- **现状**：第四幕腐化心脏是严格的“卡组质量检查”。虽然 64 局冒烟已经打通，但**纪元 5 阶梯长程训练（T11）尚未正式展开**。
- **核心难关**：
  1. **蓝钥匙（Sapphire Key）取舍**：历史宝箱拾取率仅 27%，AI 极度贪图即时普通遗物而错失第四幕入场券；
  2. **Recall 遗忘风险**：`keys=2 (no-sapphire)` 阶段必须确保 20% `rotate` 采样切实生效，防止营地红钥匙策略遗忘。

#### 2. 落地实施方案
- **执行命令**：
  ```powershell
  .venv\Scripts\python.exe tools\run_ladder.py --start deck --init scratch/ep4/latest_* --games 4000
  ```
- **关键阶段验收矩阵**：
  | 阶段 | 脚手架配置 | 核心攻坚机制 | 验收指标 (必须看 `[RUN-CUM]` 合池) |
  | :---: | :--- | :--- | :--- |
  | **Phase 1 (deck)** | `keys=3, rotate` | 纯卡组构建 + Boss 遗物自适应 | Act 3 通关率 $\ge 35\%$，碎心率 $\ge 8\%$ |
  | **Phase 2 (recall)**| `keys=2, no-ruby` | 营地 Recall 取舍 | 营地 Recall 拾取率稳定 $\ge 80\%$ |
  | **Phase 3 (chest)** | `keys=2, no-sapphire` | 宝箱普通遗物 vs 蓝钥匙取舍 | 宝箱蓝钥匙拾取率从 27% 提升至 $\ge 50\%$ |
  | **Phase 4 (keys1)** | `keys=1, no-ruby` | 双钥匙全自主获取 | 自发集齐三钥匙进四幕率 $\ge 20\%$ |
  | **Phase 5 (real)**  | `keys=0, rotate` | 100% 纯自主全流程 | 纯自主碎心胜率稳定突破 $10\%$ |

- **配套诊断**：每级阶梯结束后立即运行 `python tools/diag_key_credit.py --games 30 --workers 12 --mode search`，生成 2×2 信用诊断矩阵。

---

### 痛点四：仿真引擎保真度边缘死角补齐 (P2)

#### 1. 现象与根因
- **Boss 遗物池仍差 2 个达成 100% 完备**：当前池大小为 20（真实游戏为 22）。缺失：
  1. `SacredBark`（神圣树皮）：药水数值加倍效果未实现；
  2. `EmptyCage`（空鸟笼）：开箱瞬间删 2 张牌交互动作未实现。
- **怪物机制边缘审计**：Byrd（多段攻击击落昏厥）、Snecko（混乱费用随机重投时序）、Shelled Parasite（护甲盗取）尚未完全逐行核对。
- **Teacher/Rollout 残留启发式**：`events.rs:1464` 与 `full_run.rs:1784` 中仍有少量安全事件手写函数。

#### 2. 落地实施方案
- **工单 1**：在 Rust 引擎中为 `EmptyCage` 增加即时宏观删卡请求，将 Boss 遗物候选池扩充至 21/22 个；
- **工单 2**：对齐 Byrd 坠地与 Snecko 状态机，编写单元测试进入 `tests/test_act1_to_act4_fidelity.rs`；
- **纪元升级要求**：规则若发生语义变动，必须同步升级 `SIM_VERSION = "fidelity40-..."` 并重新跑通 Precommit 门禁。

---

### 痛点五：真实 Steam 客户端活体实机门测闭环 (P0)

#### 1. 现象与根因
- **现状**：Java Mod 目前仅在离线 Golden Parity 和单元编译上验证通过，**尚未在纪元 5 最新导出的模型下完成活体 Steam 客户端 50 局并发门测**。
- **潜在风险**：真实 Steam 游戏客户端存在动画栈竞争（如 `effectsQueue` 暂停）、弹窗渲染延迟等环境时序问题。

#### 2. 落地实施方案
- **执行命令**：
  ```powershell
  # 1. 部署模型并刷新 buildinfo.properties
  .venv\Scripts\python.exe scripts\deploy_model.py --tag epoch5-candidate --skip-export

  # 2. 启动 5 实例并发实机门测 (严格 2 批取均值，共 50 局)
  $env:STSAI_TELEMETRY="1"; $env:STSAI_OBSDUMP="1"
  .venv\Scripts\python.exe scripts\real_gate.py 25 5 epoch5-candidate pure
  ```
- **验收判决**：
  - 检查游戏内日志与快照，确认 Java 端拦截 `BossRelicSelectScreen` 界面时无异常点击穿透；
  - 终判必须满足策略护栏：`avg_floor >= 42.48` 且 `boss_reach >= 0.95`；
  - 判决块打印的容差 SE 折合比与置信区间必须入档 [`docs/STATE.md`](file:///c:/made_in_AI/slay/docs/STATE.md)。

---

## 四、 架构与工程整洁度演进蓝图（可持续性维护 · P1）

良好的软件工程架构是保证强化学习长期演化不“塌房”的关键。随着系统规模扩大，目前存在四大架构维护隐患：

```mermaid
flowchart TD
    Monolith["train_coevolution.py<br>7750+ 行单文件巨石"] --> S_Core["core/<br>PPO Learner / GAE / 双缓冲"]
    Monolith --> S_Data["data/<br>MacroReplay / BatchBuilder"]
    Monolith --> S_Ctrl["controllers/<br>LadderController / Scheduler / DeckGate"]
    Monolith --> S_Exp["export/<br>ONNX 导出 / 双门禁评估器"]
    
    CI["测试体系 (986 个用例)"] --> CI_T1["Tier 1: 秒级提交门禁 (<10s)"]
    CI --> CI_T2["Tier 2: 完整前置五级门禁 (1-2min)"]
    CI --> CI_T3["Tier 3: 夜间全量深度回归"]
```

### 1. `train_coevolution.py` 单文件巨石（Monolith）解耦方案

#### 现状隐患
- 主训练脚本 [`train_coevolution.py`](file:///c:/made_in_AI/slay/slay_next/training/train_coevolution.py) 目前已膨胀至 **7,750+ 行**，交织了 8 种正交的关注点：
  1. **网络定义与前向计算**（Actor/Critic/Scorer/EntityTransformer/辅助头）；
  2. **经验回放管理**（`MacroReplayBuffer` 轨迹管理、按步预算淘汰、加权采样）；
  3. **数据流水线与进程同步**（流式双缓冲 Double-Buffer、跨 Worker 同步、锁调度）；
  4. **PPO 与损失优化**（Clipped PPO、重要性采样比率、GAE 折现回报、熵正则）；
  5. **宏观自适应调度**（Decaying SGDR、温度退火、学习率退火、三钥匙阶梯状态机）；
  6. **势能函数与滞回门禁**（`deck_potential.json`、AUC 0.55/0.60 滞回门控）；
  7. **教师推演与门禁评估**（MCTS 树展开、Caliber 30 种子考核、Sealed 100 种子霸主晋级）；
  8. **ONNX 生产导出与遥测渲染**（差分精度对齐、Console 看板、结构化 JSONL 事件输出）。
- **严重风险**：局部变量与全局状态过多，主函数签名参数多达 35 个。开发人员在此文件进行任何细微实验修改，都极易引发未预期的全局隐式状态破坏。

#### 解耦目录蓝图
建议将 `train_coevolution.py` 拆解为具有高内聚、低耦合特性的模块化包结构：
```text
slay_next/training/
├── train_coevolution.py          # 顶层入口与管线组装（瘦身至 600-800 行）
├── core/
│   ├── ppo_learner.py            # PPO 损失计算、反向传播与梯度裁剪
│   ├── gae.py                    # 广义优势估计与步级折现回报重算
│   └── double_buffer.py          # 流式双缓冲调度、Worker 同步与文件锁调度
├── data/
│   ├── macro_replay.py           # MacroReplayBuffer 轨迹步预算管理与稀有度加权采样
│   └── batch_builder.py          # 从 Rollout 轨迹组装批次张量（战斗与宏观彻底解耦）
├── controllers/
│   ├── ladder_controller.py      # 三钥匙退火阶梯（SCAFFOLD_KEY_ORDER, 20% rotate 混合）
│   ├── scheduler.py              # Decaying SGDR、余弦温度与自适应探索率
│   └── deck_gate.py              # 宏观卡组势能评估器与 AUC 滞回门禁控制器
└── export/
    ├── onnx_exporter.py          # ONNX 模型导出、数值差分自检与 staging 归档
    └── evaluator.py              # Caliber 30 种子与 Sealed 100 种子双门禁评估器
```

#### 解耦安全红线（严格防退化）
- **差分测试先行**：在拆分任何代码前，先编写锁定脚本（如 `tests/test_train_pipeline_parity.py`），对单步梯度与网络权重更新做**逐位浮点差分断言**。重构过程中每抽离一个子模块，必须确保单步训练输出在 `1e-6` 误差范围内完全恒等！

---

### 2. 测试体系金字塔化与分级 CI 优化

#### 现状痛点
- 系统目前包含 **Rust 测试 634 个** 与 **Python 测试 352 个**（共 986 个测试用例）。
- 全量运行 `python scripts/precommit.py` 耗时约 **1 分 40 秒**。在快速迭代与微调时，过长的测试等待可能诱使开发者跳过预检，造成主干污染。

#### 落地优化措施
1. **建立三级门禁体系**：
   - **Tier 1 (秒级快速提交门禁，耗时 $< 10\text{s}$)**：
     - 只检查六副本二进制哈希一致性（`tests/test_engine_copies.py`）；
     - 检查 AST Import 语法守卫（`tests/test_engine_guard_coverage.py`）；
     - 检查核心模块单元逻辑。
   - **Tier 2 (提交前五级门禁，耗时 $\sim 1\text{min}$)**：
     - 现有 `scripts/precommit.py`（Rust 634 测 + Python 352 测 + Java 编译 + Java Golden 离线逐位推演）。
   - **Tier 3 (夜间/合并前深度回归，耗时 $\sim 10\text{min}$)**：
     - E2E 仿真长跑、高频残局 Fuzz 测试、实机回放重放。
2. **多进程并发测试加速**：
   - 在 Python 侧引入 `pytest -n auto`（基于 `pytest-xdist`），对纯 Python 单元测试实施进程级并发执行，将 Python 测试时间由目前的 40 秒缩减至 10 秒以内。

---

### 3. 数据与权重资产（Data Assets）生命周期治理

#### 现状痛点
- 仓库 `data/` 目录约 110MB，`checkpoints/` 达到 3.3GB。历史 checkpoints 散落在 `scratch/`、`checkpoints/` 各处，缺乏基于纪元的自动清理与淘汰机制，容易导致接手人员误加载已作废的旧纪元权重。

#### 落地优化措施
1. **自动归档与淘汰脚本**：
   编写 `scripts/prune_checkpoints.py`，根据 [`data/MANIFEST.json`](file:///c:/made_in_AI/slay/data/MANIFEST.json) 的元数据规则：
   - 自动保留每个纪元的最终冠军权重（`latest_macro.pt`, `latest_battle.pt`）与独立封存评估集；
   - 自动清理无用的中间临时 checkpoint；
   - 自动扫描清理无主的 `TRAINING_ACTIVE.lock` 与临时日志文件。
2. **训练产物纪元水印强制校验**：
   所有保存的 `.pt` 权重文件必须在字典头包含 `{"epoch": SIM_VERSION, "timestamp": ...}`，加载时若发现与当前引擎不符，立即拒绝启动。

---

### 4. 跨端导出符号与 C-ABI 边界隔离

#### 现状痛点
- Rust 引擎编译出的单个二进制同时承担两个角色：
  1. Python 的 C-Extension 动态库（`.pyd`，依赖 PyO3 运行时）；
  2. Java Mod 的 JNI 本地动态库（`sts_native_search.dll`，依赖 JNI C-ABI）。
- 两者共用同一个 crate，一旦 PyO3 依赖升级或编译器 ABI 选项变动，可能意外破坏 Java 端 JNI 导出函数的符号签名。

#### 落地优化措施
- 在 Rust 源码目录中彻底隔离接口模块：
  - `slay_next/rust_engine/src/py_binding.rs` 专职处理 PyO3 导出；
  - `slay_next/rust_engine/src/jni_binding.rs` 专职处理 `Java_com_stsai_*` 的 `extern "system"` 符号；
- 在自动化测试中增加导出符号白名单检查（使用 `dumpbin /EXPORTS`），断言对外暴露的 JNI 函数签名不变。

---

## 五、 四阶段任务拓扑与实施排期

接手团队应遵循以下因果拓扑开展工作，**切勿颠倒依赖次序**：

```mermaid
flowchart TD
    subgraph Stage1["第 1 阶段：生产算力先行 (今夜启动)"]
        T11["【P0】启动 T11 阶梯退火 (tools/run_ladder.py)<br>产出纪元 5 真正的卡组演化基线与权重"]
        RG1["【P0】挂载真机跑 1 批 real_gate.py<br>闭环排除 Java Mod 读屏物理风险"]
    end
    subgraph Stage2["第 2 阶段：信用测量与算法双臂 (第 2-3 天)"]
        T12["【P1】运行 diag_key_credit 诊断宝箱蓝钥匙取舍"]
        T10_AB["【P1】接入 T10 双头心胜网络进行 150 代受控双臂实验"]
    end
    subgraph Stage3["第 3 阶段：认知天花板与代码解耦 (第 4-5 天)"]
        EXP1["【P2】Rollout 策略认知上限实验 (大网络 vs greedy)"]
        EXP2["【P2】宏观优先回放 (--macro-replay) 150 代双臂归因"]
        REFACTOR["【P1】主训练管线 train_coevolution.py 解耦瘦身"]
    end
    subgraph Stage4["第 4 阶段：仿真保真度大收官 (第 2 周)"]
        FID["【P2】补全 EmptyCage/SacredBark 机制<br>清理 Teacher 路径启发式"]
        CLEAN["【P2】checkpoints 资产生命周期自动清理治理"]
    end
    Stage1 --> Stage2 --> Stage3 --> Stage4
```

---

## 六、 标准工程命令速查表

### 1. 提交前门禁与代码防退化 (每次修改代码必跑)
```powershell
# 运行全部五级前置拦截门禁 (六副本/Rust/Python/Java/Golden)
.venv\Scripts\python.exe scripts\precommit.py
```

### 2. 引擎编译与六副本全量同步
```powershell
.venv\Scripts\python.exe scripts\build_engine.py
```

### 3. 钥匙阶梯训练启动 (自动断点续跑)
```powershell
# 完整阶梯
.venv\Scripts\python.exe tools\run_ladder.py --start deck --init scratch/ep4/latest_*

# 仅跑特定阶段 (例如攻坚蓝钥匙)
.venv\Scripts\python.exe tools\run_ladder.py --only chest --games 4000
```

### 4. 钥匙决策诊断与实机门测
```powershell
# 运行 30 局轻量宝箱取钥匙决策诊断探针
.venv\Scripts\python.exe tools\diag_key_credit.py --games 30 --workers 12 --mode search

# Steam 实机门测 (5 实例并行，严格两批合池)
.venv\Scripts\python.exe scripts\real_gate.py 25 5 <BUILD_TAG> pure
```
