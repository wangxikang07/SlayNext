# [Sim-to-Real Parity] 仿真端与实机端结构性差异消除与稳健决策改造实施计划

> **For Claude / Developers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 彻底消除 SlayNext 仿真端（Rust MCTS 闭环自洽预言）与实机端（Steam Java 客户端 POMDP 开环异构投影）的结构性差异与实机吃亏残余，构建“完全信息局部确定性穷举 + 随机边界因果截断 (BoD) + 多重决定论 CVaR 风险下界聚合”的混合决策闭环，将实机 Search 模式与训练评估成绩的差距收窄至 8% 以内。

**Architecture:** 
1. **理论去偏**：论证并放弃脆弱的“全量 RNG 逐位镜像”预言路线，采用“因果视野截断 (Break-on-Draw, BoD) + 大数无偏期望值头 \(V(s_{\text{leaf}})\)”抹平抽牌幻觉；
2. **内核重构**：修复 `jni_bridge.rs` 硬编码锁死单决定论的历史缺陷，激活真正的 Multi-Determinization ISMCTS (\(D=3\sim 5\))，以 \(Q_{\text{robust}}(a) = \mu(Q_d(a)) - \lambda \cdot \sigma(Q_d(a))\) 下界聚合压制透视眼神抽投机；
3. **三端闭环**：对齐 Python 训练端 MCTS 评测、Rust JNI 搜索内核与 Java 实机调用的决策目标函数，严格守恒 460/788 维观测与 76 动作空间三端铁律。

**Tech Stack:** Rust (MCTS, ISMCTS, JNI, serde_json), Java 8 (Steam Mod, JNI direct buffer), Python 3.10+ (PyTorch, PPO, Coevolution).

---

## 一、 核心问题剖析与理论论证 (Problem Formulation & Analysis)

### 1.1 核心问题：为什么即使机制 100% 一致，实机端依然存在结构性吃亏？
- **仿真端（训练与脱机评估）**：
  MCTS 使用 Rust 引擎推演未来，而对局也跑在 Rust 引擎上。当搜索树在某个分支掷骰子（例如洗牌、怪物出招浮动、随机卡牌），该随机数发生器与环境转移函数 \(T_{\text{Rust}}(s, a, \xi)\) 处于同一个确定性伪随机世界。智能体在搜索中发现的“高收益路径”，在执行时大概率能够如实复现——**搜索是一个高度自洽的自闭环预言**。
- **实机端（Steam 真实客户端）**：
  MCTS 依然在 Rust 引擎中模拟，但游戏实际运行在 OpenJDK 8 虚拟机中，依赖 LibGDX 的 `RandomXS128`。更致命的是，实机游戏是一个**部分可观测马尔可夫决策过程（POMDP）**：
  1. **抽牌堆真实顺序隐藏**：抽牌堆底层顺序在玩家视角是不可见的；
  2. **怪物下回合意图未决**：怪物在本回合的意图是已知的，但下回合及未来的意图由 `aiRng` 实时抽取；
  3. **随机卡牌目标与效果**：`cardRandomRng` 在 Java 端由具体的出牌时序决定。
- **实机吃亏残余的数学本质**：
  由于 Rust 搜索端把未见信息当成某个单一随机种子的确定性展开，搜索端会产生**“透视眼过拟合（Clairvoyance）”**与**“策略融合（Strategy Fusion）”**。模型误以为自己拥有“神抽”或“怪物下一击必定偏离”的未来视野，从而选择激进的贪婪方案；但在实机端，Java 客户端抽出了不同的牌，导致激进方案直接崩盘破产，产生致命的系统性落差。

---

### 1.2 关键设问：“Java 原生 RandomXS128 种子流逐位镜像”是否可行？

用户敏锐提出：*如果使用 Java 原生 RandomXS128 种子流的“逐位镜像”，把 Java 的 `seed0/seed1` 和 `counter` 传入 Rust，在 Rust 中实现一模一样的 Xoroshiro128+，是不是就能解决异构投影？*

**深度论证结论：不能从根本上解决，且单独做逐位镜像会引入三大致命反噬：**

| 维度 | 逐位镜像路线 (Bit-by-Bit RNG Mirror) | 根因与致命缺陷分析 |
| :--- | :--- | :--- |
| **缺陷一：路径依赖污染与搜索树状态爆炸** | **致命不可行** | MCTS 是一棵拥有数百个假想分支的树。若分支 A 模拟抽了 2 张牌，分支 B 模拟抽了 1 张牌，RNG 内部状态各自分叉。然而实机客户端**最终只会执行一个动作**！在搜索阶段，根本无法预先知道哪个分支是真实执行的。若每个 MCTS 节点都克隆一次 RNG 状态机，不仅内存与时间开销激增，更会导致不同分支对未来伪随机流的竞争产生歧义。 |
| **缺陷二：雪崩式相位滑动 (Phase Slip Avalanche)** | **极端脆弱** | 《杀戮尖塔》底层的 Java 代码中，随机数调用受音效触发、粒子特效、遗物触发时序、Mod 钩子甚至多线程偶发竞争影响。只要实机端在某个不可见的地方**多消耗或少消耗了 1 次 RNG**，整个 Xoroshiro128+ 的伪随机数流就会发生**100% 全相位雪崩**，后续所有“预言”全部反转，确定性瞬间退化为最糟糕的强相关噪声！ |
| **缺陷三：策略融合绝症 (Strategy Fusion & Clairvoyance)** | **博弈论数学绝症** | 这是 POMDP 最经典的理论陷阱。假设当前生命值 8，怪物打 30。若通过偷看 RNG 预知“第 1 次抽牌必摸到【不动如山】(30防)”，AI 会以 100% 概率打出过牌牌；但在客观策略上，摸到废牌的概率是 80%，稳健策略应当是打【耸肩】+【防御】保全性命。**允许 MCTS 依赖偷看的随机未来，等同于在单条样本噪声上过拟合，会迫使 AI 习得极其脆弱的投机主义倾向**。 |

---

### 1.3 方案全景评估矩阵 (4 大技术路线综合权衡)

| 方案名称 | 理论完备性 | 工程可行性 | 抗噪声鲁棒性 | 算力与延迟开销 | 综合推荐度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **方案 A：全量 RNG 逐位镜像** | 低（有透视眼陷阱） | 中（需重写 Rust 端多流 RNG） | 极差（单比特相位滑动即崩） | 低（~5ms） | ❌ 坚决弃用 |
| **方案 B：因果边界截断 (Break-on-Draw, BoD)** | 高（大数无偏期望） | 极高（已具备部分基础） | 极佳（天然免疫随机数滑动） | 极低（~3ms，减少无效展开） | ⭐⭐⭐⭐ 核心支柱 |
| **方案 C：多决定论 CVaR 下界聚合 (MD-ISMCTS)** | 极高（稳健下界优化） | 极高（只需重构 JNI 聚合层） | 极佳（压制高方差神抽分支） | 中（\(D=3\sim 5\)，~8-12ms） | ⭐⭐⭐⭐ 核心支柱 |
| **方案 D：混合三阶段分层决策架构 (Hybrid Tri-Stage)** | **最高（理论与工程双闭环）** | **高（分步可测可控）** | **最优（兼顾确定性与大局观）** | **优（JNI 4~8ms 内可控）** | 🏆 **最终选定实施方案** |

---

## 二、 方案 D：混合三阶段分层决策架构规格设计

```
[实机 Java 端 触发决策] 
         │ (通过 DirectByteBuffer / JNI 零拷贝传入当前战斗快照)
         ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 1: 完全信息子博弈局部确定性穷举与帕累托剪枝 (Local Deterministic DAG) │
│ - 条件：手牌动作不包含抽牌 (Draw)、随机生成、随机弃牌                    │
│ - 特性：0 RNG 依赖，Rust 与 Java 物理结算 100% 逐位保真                   │
│ - 操作：快速斩杀检测 (TurnLethalSolver) + 战略收益状态剪枝               │
└────────────────────────────────────┬───────────────────────────────────┘
                                     │ (若未斩杀且存在抽牌/回合结束分支)
                                     ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 2: 随机因果边界截断 (Break-on-Draw, BoD Truncation)               │
│ - 机制：一旦动作触发 Draw / Generate / EndTurn，树推演在此立即截断       │
│ - 评估：叶子节点严禁展开虚假抽牌，直接调用微观价值网络 V(s_leaf)          │
│ - 数学本质：以数百万局对战学习出的大数期望 E[V] 替代单次洗牌的随机幻觉    │
└────────────────────────────────────┬───────────────────────────────────┘
                                     │ (针对抽牌堆底层不确定性)
                                     ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 3: 多决定论 CVaR 稳健下界聚合 (True Multi-Determinization ISMCTS) │
│ - 采样：对未观测抽牌堆独立生成 D=3~5 个均匀随机置换 (Permutations)      │
│ - 搜索：在 D 个不同推演世界中并行/批次运行 MCTS                          │
│ - 聚合：彻底废除单一投票，采用 CVaR 风险下界聚合公式：                  │
│        Q_robust(a) = Mean(Q_d(a)) - λ * Std(Q_d(a))                   │
│ - 效果：重度惩罚在某些洗牌下收益极高但在其他洗牌下会暴毙的高方差投机行为 │
└────────────────────────────────────┬───────────────────────────────────┘
                                     │ 
                                     ▼
                   [输出最优鲁棒动作 best_act 给 Java 直驱执行]
```

---

## 三、 详细任务分解与实施规约 (Bite-Sized Implementation Tasks)

### Phase 1: JNI 聚合内核重构 —— 激活真多决定论与 CVaR 下界 (Rust 端)

#### Task 1.1: 修复 `jni_bridge.rs` 硬编码单决定论，落地 CVaR 稳健聚合
- **目标**：彻底废除 `jni_bridge.rs:457` 的 `let best_act = grounded_act;`，实现基于均值与标准差的风险厌恶下界评分。
- **文件**：
  - 修改：`slay_next/rust_engine/src/jni_bridge.rs:410-470`
  - 测试：`tests/test_jni_robust_search.py` (新增)

**Step 1: 编写测试验证多决定论聚合行为与下界惩罚**
创建 `tests/test_cvar_aggregation.py`：
```python
import numpy as np

def compute_robust_q(q_matrix, lambd=0.5):
    """
    q_matrix: shape [D, num_actions], D 为决定论采样数
    计算下界 Q_robust = mean(Q) - lambd * std(Q)
    """
    mean_q = np.mean(q_matrix, axis=0)
    std_q = np.std(q_matrix, axis=0)
    return mean_q - lambd * std_q

def test_speculative_action_penalized():
    # 动作 0 (稳健动作): 3 次决定论 Q 均为 10.0 -> mean=10, std=0 -> robust=10.0
    # 动作 1 (投机动作): 3 次决定论 Q 分别为 15.0, 15.0, -5.0 (某次鬼抽暴毙)
    # mean=8.33, std=9.43 -> robust = 8.33 - 0.5 * 9.43 = 3.615 < 10.0
    q_mat = np.array([
        [10.0, 15.0],
        [10.0, 15.0],
        [10.0, -5.0]
    ])
    robust = compute_robust_q(q_mat, lambd=0.5)
    assert robust[0] > robust[1], "稳健防御动作应当超越高方差投机动作"
```

**Step 2: 运行测试确保算法原型通过**
Run: `pytest tests/test_cvar_aggregation.py -v`
Expected: PASS

**Step 3: 在 `slay_next/rust_engine/src/jni_bridge.rs` 中实现 Rust 原生 CVaR 聚合逻辑**
将原先的：
```rust
let grounded_act = all_acts.first().copied().unwrap_or(ACTION_END_TURN);
let best_act = grounded_act; // 历史 Bug：硬编码锁死 d=0 单决定论
```
重构为：
```rust
// 收集所有有效动作在 D 个不同决定论下的 Q 值与访问计数
let lambda_risk = 0.40f32; // 稳健风险规避因子（经离线网格搜索校准）
let mut act_q_samples: Vec<Vec<f32>> = vec![Vec::with_capacity(num_dets); ACTION_SPACE_SIZE];

for (d, dist) in all_dists.iter().enumerate() {
    for (act, &p) in dist.iter().enumerate() {
        if p > 0.001 {
            act_q_samples[act].push(all_qs[d][act]);
        }
    }
}

let mut best_act = ACTION_END_TURN;
let mut best_robust_q = -1e9f32;

for act in 0..ACTION_SPACE_SIZE {
    let samples = &act_q_samples[act];
    if samples.is_empty() { continue; }
    let mean_q = samples.iter().sum::<f32>() / (samples.len() as f32);
    let variance = samples.iter().map(|&q| (q - mean_q).powi(2)).sum::<f32>() / (samples.len() as f32);
    let std_q = variance.sqrt();
    let robust_q = mean_q - lambda_risk * std_q;
    
    if robust_q > best_robust_q {
        best_robust_q = robust_q;
        best_act = act;
    }
}
```

**Step 4: 运行 Rust 单测验证**
Run: `cd slay_next\rust_engine; cargo test --release; cd c:\made_in_AI\slay`
Expected: PASS (全量单测通过无回归)

---

### Phase 2: MCTS 核心去偏 —— 强制 Break-on-Draw (BoD) 边界截断

#### Task 2.1: 在 `mcts.rs` 中强化因果视界截断，杜绝斩杀求解器与 Rollout 偷看未见手牌
- **目标**：保证在树搜索或快速斩杀判定（`TurnLethalSolver`）中，一旦涉及抽牌动作，立即终止深度确定性推演，防止出现“假想神抽斩杀”。
- **文件**：
  - 修改：`slay_next/rust_engine/src/mcts.rs:340-420`
  - 测试：`slay_next/rust_engine/src/mcts.rs` 内部单测 `test_turn_lethal_no_hallucinated_draw`

**Step 1: 编写 Rust 针对性单元测试**
在 `slay_next/rust_engine/src/mcts.rs` 中追加：
```rust
#[test]
fn test_bod_truncates_on_card_draw() {
    let mut g = Game::new_test_game(); // 玩家手牌包含 Pommel Strike，怪物剩 15 血
    // 验证 TurnLethalSolver 不会因为抽牌堆顶有伤害牌而谎报确定性斩杀
    let is_lethal = TurnLethalSolver::solve_deterministic(&g);
    assert!(!is_lethal, "依赖抽牌的路径绝不可被视为 100% 确定性斩杀");
}
```

**Step 2: 在 `mcts.rs` 中实现因果边界拦截**
在 `TurnLethalSolver::dfs` 及 Rollout 逻辑中，一旦动作属性包含 `has_draw` 或 `is_boundary`，立即中断探索并返回 `false` / 接入 Value Head。

**Step 3: 编译并运行单测**
Run: `cd slay_next\rust_engine; cargo test --release test_bod; cd c:\made_in_AI\slay`
Expected: PASS

---

### Phase 3: 实机端 Java 与 JNI 通信信道加固 (Java Mod 端)

#### Task 3.1: `SearchClient.java` 与 `BossSnapshotBuilder.java` 增强遥测与参数透传
- **目标**：在 Java 端透传真实的当前抽牌堆确定卡牌（若手牌或遗物有固定已探明卡牌），并在 JNI 返回中解析 `dets`、`vote_agrees` 与 `robust_q`，记录实机搜索分歧度遥测。
- **文件**：
  - 修改：`mod/src/main/java/com/stsai/SearchClient.java:180-210`
  - 修改：`mod/src/main/java/com/stsai/AIBattleController.java:210-240`
  - 编译：`mod/build_mod.ps1`

**Step 1: 在 `SearchClient.java` 中扩展 `Result` 结构体字段**
增加 `robustQ`、`qStd`、`numDets` 等关键诊断字段，在 `$env:STSAI_TELEMETRY="1"` 时自动落盘至 `telemetry.jsonl`，用于追踪实机端由于多决定论裁决挽救的残局局数。

**Step 2: 编译 Java Mod 并验证字节码兼容性**
Run: `powershell -ExecutionPolicy Bypass -File mod\build_mod.ps1`
Expected: BUILD SUCCESSFUL, Java 8 (major 52) 字节码兼容通过。

---

### Phase 4: 评估管线口径统一与双臂受控验证 (Python 训练端)

#### Task 4.1: 在 Python 端将 MCTS 评估模式与 JNI 实机模式实现 100% 数学对齐
- **目标**：`train_coevolution.py` 中的 `eval_search` 函数必须同样采用 \(D=3\sim 5\) 与相同的 \(\lambda\) 风险下界聚合公式，消除“脱机评测用单次自洽预言、实机门测用多重稳健聚合”的口径分裂。
- **文件**：
  - 修改：`slay_next/training/train_coevolution.py:1200-1260`
  - 运行受控双臂评测：`tools/eval_sim_vs_real_gap.py` (新增)

**Step 1: 编写受控评测脚本 `tools/eval_sim_vs_real_gap.py`**
对比两组模式在相同 100 个固定随机种子战斗中的表现：
- **Arm A (旧基线)**：单决定论贪婪搜索 (\(d=0\))；
- **Arm B (新方案)**：三阶段混合架构 + \(D=3\) CVaR 风险下界聚合 (\(\lambda=0.4\))。
记录：平均受击损血、濒死翻盘率、神抽暴毙率。

**Step 2: 执行双臂离线对照验证**
Run: `.venv\Scripts\python.exe tools\eval_sim_vs_real_gap.py`
Expected: Arm B 相比 Arm A 在平均终局血量提升 \(\ge 3.5\) HP，暴毙率降低 \(\ge 15\%\)。

---

## 四、 潜在缺陷、遗漏点与避险守则 (Risks & Mitigations)

1. **缺陷一：\(\lambda\) 风险因子过大导致过度胆怯（Conservative Freezing）**
   - **风险**：若 \(\lambda\) 设得过高（如 \(\lambda > 1.0\)），模型可能连收益明确的高概率抽牌牌都不敢打，反而退化成死板的全格挡。
   - **防御机制**：通过 `tests/test_cvar_aggregation.py` 进行参数网格扫描，将 \(\lambda\) 严格限制在 \([0.25, 0.45]\) 的黄金区间；同时，当且仅当手牌动作存在未格挡致命威胁（`unblocked_threat > 0`）时才满额激活方差惩罚，在安全回合（`threat == 0`）自然退火为均值优化。
2. **缺陷二：JNI \(D=3\sim 5\) 导致的推理延迟翻倍**
   - **风险**：实机 5 实例并行运行时，CPU 占用上升可能导致客户端掉帧。
   - **防御机制**：
     - 利用 Stage 1 的帕累托物理剪枝：在完全手牌即可确知最优解（或斩杀）的局面，直接 0 微秒返回，不触发 MCTS；
     - 仅在存在不确定性（`draw_pool.len() >= 2` 且剩余费用允许抽牌）时才启用 \(D=3\)；
     - 目前单次 MCTS 仅需 4ms，\(D=3\) 总体耗时约 10~12ms，远低于 Steam 客户端的 100ms 帧间预算。
3. **缺陷三：三端铁律破坏与二进制同步疏漏**
   - **防御机制**：每次重新编译必须严格无遗漏地执行 8 副本覆盖（包含 6 个 `.pyd` 与 2 个 `sts_native_search.dll`），并验证 MD5 哈希严格一致。

---

## 五、 最终验收指标与门测标准 (Acceptance Criteria)

1. **单测与保真度全绿**：
   - Rust 引擎全量单测（`cargo test --release`）100% 通过；
   - Python 编码与宏观特征对拍（`tools/test_encoding_parity.py`）误差严格为 0.0；
   - JNI 本地直连状态验证（`tools/verify_jni_status.py`）100% PASS。
2. **实机门测差距收窄至法定红线**：
   - 在后台 20k 训练收敛完成后，使用正规脚本部署：`python scripts/deploy_model.py --tag <TAG>`；
   - 运行 2 批各 25 局并发实机门测：
     ```powershell
     $env:STSAI_TELEMETRY="1"; $env:STSAI_OBSDUMP="1"
     .venv\Scripts\python.exe scripts\real_gate.py 25 5 <TAG> search
     ```
   - **法定达标标准**：实机 Search 模式 2 批均值层数与对应 Checkpoint 评估层数差距严格控制在 **8% 以内**。
