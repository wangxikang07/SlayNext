# SlayNext：全流程纯算法强化学习系统技术架构设计

> **定位**：面向复杂非完全信息博弈（POMDP）、双时间尺度决策与实机真机环境闭环的端到端强化学习系统架构。  
> **核心原则**：纯算法自主驱动（Zero Hardcoded Heuristics），从微观单步出牌到宏观卡组构筑全部由深度神经网络、蒙特卡洛树搜索（MCTS）与物理演化统一闭环决策。

---

## 目录
1. [系统总体设计与架构拓扑](#一系统总体设计与架构拓扑)
2. [微观战斗系统架构 (Micro Combat System)](#二微观战斗系统架构-micro-combat-system)
3. [宏观长程演进决策体系 (Macro Progression System)](#三宏观长程演进决策体系-macro-progression-system)
4. [双轨协同演化训练范式 (Co-Evolution Framework)](#四双轨协同演化训练范式-co-evolution-framework)
5. [非完全信息与实机稳健决策机制 (Robust Sim-to-Real Architecture)](#五非完全信息与实机稳健决策机制-robust-sim-to-real-architecture)
6. [三端同构与实机直驱工程实现](#六三端同构与实机直驱工程实现)
7. [质量保障与科学归因准则](#七质量保障与科学归因准则)

---

## 一、系统总体设计与架构拓扑

### 1.1 问题建模与双时间尺度解耦
《杀戮尖塔》（Slay the Spire）是一个高度复杂的决策系统，其核心特征包括：
- **微观尺度（战斗回合内）**：高频即时决策。包含费用计算、卡牌指向、目标选择、药水使用及回合结束。涉及短期生存与敌方意图克制。
- **宏观尺度（整局生命周期）**：低频长程决策。包含地图寻路、战后选牌与跳过、营地休息/锻造、商店买卖与删牌、随机事件选择及 Boss 遗物抉择。涉及全局卡组构筑（Deck Building）的流派演化与势能积累。

SlayNext 采用**双层解耦网络协同演化**的拓扑结构：微观网络专注于战术最优解，宏观网络专注于全局构筑增益，二者在统一的状态与动作空间中紧密协作。

### 1.2 三端拓扑全景图

系统由三个在功能上解耦但在张量与语义上严格同构的节点组成：

```mermaid
flowchart TB
    subgraph TrainingNode ["1. 训练端 (Python / PyTorch)"]
        direction TB
        A["双缓冲 PPO 训练主管线<br/>train_coevolution.py"]
        B["微观战斗网络 (EntityTransformer)"]
        C["宏观构筑网络 (MacroScorer)"]
        D["历史冠军卡组退火缓冲池"]
        A --> B
        A --> C
        A --> D
        B -->|EMA 权重导出 ONNX| E["ai_model.onnx"]
        C -->|权重导出 ONNX| F["macro_model.onnx"]
    end

    subgraph SimulationNode ["2. 仿真端 (Rust Native Engine)"]
        direction TB
        G["高性能物理模拟引擎 (slay_next/rust_engine)"]
        H["460维微观 / 788维宏观状态编码器"]
        I["本地 MCTS 教师 / 确定性斩杀求解器"]
        G --> H
        G --> I
        G -->|PyO3 编译绑定| J["sts_rust_engine.pyd (提供给 Python 训练)"]
        G -->|C-ABI 动态链接库| K["sts_native_search.dll (提供给 Java JNI 直调)"]
    end

    subgraph ModNode ["3. 实机端 (Steam Java 8 Mod)"]
        direction TB
        L["Steam 官方客户端 (Java 8 / LibGDX)"]
        M["AIBattleController 顶级控制器"]
        N["StateEncoder (460/788 维逐位对齐)"]
        O["SearchClient (JNI 零拷贝直调 Native DLL)"]
        P["直驱模式 (Direct-Drive 无动画即时推演)"]
        L --> M
        M --> N
        M --> O
        M --> P
        E -.->|资源内嵌打包| L
        F -.->|资源内嵌打包| L
        K -.->|动态加载| O
    end
```

### 1.3 三端规范守恒
- **微观观测空间**：固定为 **460 维**浮点向量，涵盖玩家基础属性、手牌槽位、药水槽位、敌方槽位及状态 Buff 区。
- **微观动作空间**：闭环为 **76 维**离散空间（0..49 卡牌与指向、50..74 药水与指向、75 结束回合）。
- **宏观输入空间**：固定为 **788 维**（420 维全局时空特征 + 368 维候选实体描述符）。

---

## 二、微观战斗系统架构 (Micro Combat System)

### 2.1 实体级 Transformer 编码器 (EntityTransformer)
为了解决实体置换等变性（例如怪物位置改变、手牌排列变化）并捕捉多对多的克制关系，微观战斗网络采用非扁平的实体注意力结构。

```
输入张量 (460 维)
  ├── 全局上下文 Token (obs[0..96], obs[456..460]) ────> [MLP + LayerNorm] ───> Token 0 (d=256)
  ├── 10 张手牌 Token (obs[96..176], 10 x 8 维) ───────> [CardEmbed + MLP] ───> Token 1..10 (d=256)
  └── 4 个敌人 Token (obs[176..376], 4 x 50 维) ───────> [MonsterEmbed + MLP] ─> Token 11..14 (d=256)
```

1. **Token 表达方式**：
   - **全局 Token**：包含当前生命比、最大生命、能量、格挡、回合内受到未格挡伤害估算与核心玩家 Buff。
   - **手牌 Token**：结合 375 类卡牌 ID 的离散嵌入与 7 维物理标量（费用、基础伤害、格挡、升级标志、属性类型）。
   - **敌人 Token**：结合 68 类怪物 ID 嵌入、42 维多热状态 Buff 向量以及当前生命、格挡、意图多段攻击属性。
2. **多头交叉注意力 (Cross-Attention)**：
   - 经过 4 层 4 头 Transformer，手牌 Token 与怪物 Token 之间充分交互，自主识别打点收益、斩杀窗口与反伤规避。
3. **尺度不变余弦指针网络 (Cosine Pointer Network)**：
   - 针对指定敌人的卡牌动作，模型计算卡牌 Query 向量与存活敌人 Key 向量的余弦相似度：

```text
Score(c, m) = CosineSimilarity(Q_c, K_m) / τ
            = (Q_c · K_m) / (τ * ||Q_c|| * ||K_m||)
```

   - 该结构彻底消除了基于固定绝对槽位索引映射带来的泛化问题。

### 2.2 多任务学习输出头
微观网络联合输出三个预测目标：
1. **策略头 (Policy Logits, 76 维)**：经过动作掩码过滤（Action Masking）输出合法动作的概率分布。
2. **主价值头 (Value Head, 1 维)**：输出状态势能估值 `V(s) ∈ [-1, 1]`，预测从当前战场状态到全流程通关的折现预期。
3. **辅助动力学头 (Auxiliary Dynamics Head, 2 维)**：联合预测执行动作后本回合预计承受的净伤害 `ΔHP_player` 与对怪物的综合杀伤 `ΔHP_monster`，在稀疏胜负信号中提供强密度的物理表征约束。

### 2.3 树搜索教师蒸馏与行为克隆锚
在训练过程中，Python 策略网络（Student）通过高性能 Rust MCTS（Teacher）提供的搜索信息进行多目标优化：
- **KL 散度策略蒸馏**：教师 MCTS 通过根节点访问计数 `N(s, a)` 形成平滑分布，学生网络最小化两者之间的 KL 散度：

```text
π_target(a) = N(s, a)^(1/τ) / Σ_b N(s, b)^(1/τ)
```

- **行为克隆锚 (BC Anchor)**：引入交叉熵损失将策略网络轻度锚定在 MCTS 的最优离散动作上，并在训练过程中线性退火，确保在脱离教师阶段时策略稳定演进，避免陷入探索坍缩。

---

## 三、宏观长程演进决策体系 (Macro Progression System)

### 3.1 宏观架构与 788 维时空特征
宏观决策网络 [`MacroScorer`](file:///c:/made_in_AI/slay/slay_next/models/macro_scorer.py) 用于评估所有非战斗界面的候选选项，模型参数量约为 152k，保证了毫秒级的推理响应。

输入张量由两部分组成：
1. **420 维全局时空状态**：
   - 当前层数进度、生命状态、金币储备、路线钥匙收集；
   - 现有卡组全貌的分布式嵌入（220 维）；
   - 已持有 178 个遗物的感知状态向量；
   - 8 维全局卡组宏观统计属性（攻防卡比例、成长型卡牌密度、平均能量曲线等）。
2. **368 维候选实体描述符**：
   - 对应当前候选卡牌、候选遗物、购买项或路线分支的静态语义特征。

### 3.2 双线性交叉协同层 (Bilinear Cross-Synergy)
宏观决策的核心在于判断候选卡牌/遗物与**当前卡组已有构筑**是否具备良性协同（Synergy）。模型构建了显式的双线性交互层：

```text
e_synergy = Concat[
    e_cand,                  # 候选实体嵌入 (32维)
    e_deck,                  # 当前卡组嵌入 (32维)
    e_cand ⊙ e_deck,         # 候选卡与当前卡组的逐元素交互
    e_relic,                 # 遗物状态嵌入 (32维)
    e_cand ⊙ e_relic,        # 候选卡与已有遗物的逐元素交互
    e_ctx,                   # 全局上下文嵌入 (32维)
    e_cand ⊙ e_ctx           # 候选卡与全局时空状态的交互
]
```

- 将交互向量送入残差 MLP 输出候选得分标量，经过 Softmax 给出选择概率。
- 宏观 Critic 网络采用 GAE（广义优势估计）计算全局累积回报优势，指导宏观网络学习长期通关势能。

---

## 四、双轨协同演化训练范式 (Co-Evolution Framework)

### 4.1 互为环境的演化闭环
微观战术与宏观构筑是相互依存的：优秀的卡组需要正确的战斗出牌来展现上限，高超的打牌技巧需要合理的卡组作为载体。

```mermaid
sequenceDiagram
    participant Macro as 宏观网络 (MacroScorer)
    participant Sim as 仿真物理环境 (Rust)
    participant Micro as 微观网络 (EntityTransformer)

    Macro->>Sim: 决策选路、抓牌、删牌、购买
    Sim->>Sim: 构筑成型，进入战斗房间
    loop 回合内循环
        Sim->>Micro: 传入 460 维战斗快照
        Micro->>Sim: 输出最优出牌 / 药水 / 结束回合
    end
    Sim->>Macro: 战斗结算 (HP 损耗 / 存活回报)
    Sim->>Micro: MCTS 访问分布与胜负奖励
    Note over Macro,Micro: 双轨各自更新梯度，推动环境分布共同上升
```

1. **协同演进机制**：
   - 宏观网络自主构筑卡组并选路，为微观网络源源不断生成丰富真实的战斗场景；
   - 微观网络在真实战斗中给出实际物理结果（损耗生命值、战斗胜负），将干净的马尔可夫回报反馈给宏观网络；
   - 双方互为数据生成器与判别器，推动卡组适应性与微观解题能力螺旋上升。

### 4.2 历史冠军卡组退火缓冲池 (Champion Annealing Deck Pool)
为了保障训练稳定性并防止自博弈过程中的“灾难性遗忘”（例如智能体在演化后期特化于某一极端流派，从而丧失了通识应对能力），训练管线引入了冠军卡组缓冲池：
- 系统持续记录在评估测试中通关或达到高层数的优秀卡组；
- 以受控概率将缓冲池中的冠军卡组重置并注入战斗环境，迫使微观网络保持对各种经典流派（防战、力量、无限流等）的战术熟练度。

### 4.3 双缓冲与有界陈旧度流水线
训练管线采用异步双缓冲推演机制：
- 多进程 CPU 推演 Worker 在后台持续运行 Rust 仿真器并采样轨迹数据；
- GPU 训练主进程从共享双缓冲队列中消费数据并反向传播更新；
- 引入有界陈旧度控制（Bounded Staleness Barrier），确保采样数据与当前网络权重的代际偏差在安全范围内，保证 PPO 策略更新的严谨性。

---

## 五、非完全信息与实机稳健决策机制 (Robust Sim-to-Real Architecture)

### 5.1 理论挑战：POMDP 下的投机过拟合
在真实客户端中，抽牌堆的底层排列不可见，怪物的后续意图具有随机性。如果搜索算法在内部假想世界中使用单一确定性展开，会导致模型产生“神抽透视眼”，在单次幸运分支上过拟合，进而学到激进的高方差投机策略。

### 5.2 混合三阶段分层决策架构 (Hybrid Tri-Stage)
为了在无确定性透视的前提下实现稳健前瞻，系统在 JNI 原生搜索内核中设计了三阶段决策流：

```mermaid
flowchart TD
    A["Java 端触发决策点 (传入战场快照)"] --> B{"Stage 1: 确定性快速斩杀检测<br/>(TurnLethalSolver DAG)"}
    B -->|0 随机数分支 确保斩杀| C["立即执行动作序列 (0 延迟)"]
    B -->|无法即时斩杀| D["Stage 2: 因果边界截断<br/>(Break-on-Draw, BoD)"}
    D --> E["树推演在抽牌/随机生成/回合结束处强制截断<br/>由大数无偏价值网络 V(s_leaf) 直接评估叶节点"]
    E --> F["Stage 3: 多决定论 ISMCTS + CVaR 风险下界聚合"]
    F --> G["生成 D=3~5 个独立随机抽牌堆置换 (Permutations)"]
    G --> H["评估动作在各置换中的表现 Q_d(a) 与策略分布"]
    H --> I["CVaR 自适应风险厌恶聚合:<br/>Q_robust(a) = Mean(Q) - λ_risk * Std(Q)"]
    I --> J["输出最优稳健动作给实机执行"]
```

#### 1. 局部确定性穷举与剪枝 (TurnLethalSolver)
对于手牌中不含抽牌（Draw）、随机弃牌、随机生成的确定性子博弈，推演完全不依赖伪随机数。系统利用有向无环图（DAG）快速穷举所有合法出牌排列，若存在 100% 斩杀序列则直接输出，实现 0 误差毫秒级决断。

#### 2. 因果边界截断 (Break-on-Draw, BoD Truncation)
当动作涉及抽牌或随机卡牌生成时，树搜索推演在因果分叉点**立即截断**：
- 严禁树节点展开伪造的单次抽牌结果；
- 叶子节点直接调用神经网络价值头 `V(s_leaf)` 进行评估；
- **数学本质**：以数百万局训练习得的大数期望值 `E[V]` 替代单次采样的虚假幻觉，彻底斩断对“下一张必是神抽”的投机依赖。

#### 3. 多决定论 ISMCTS 与 CVaR 风险下界聚合
对未观测到的抽牌堆生成 `D = 3 ~ 5` 个独立均匀随机置换（Multi-Determinization），分别运行 MCTS 获得各决定论环境下的 Q 值与策略分布。最终决策采用风险下界评分：

```text
Q_robust(a) = Mean(P_d(a)) - λ_risk * Std(P_d(a))
```

- 聚合权重 `λ_risk` 动态自适应于敌方未阻挡威胁：
  ```rust
  let incoming_threat: i32 = state.monsters.iter()
      .filter(|m| m.alive && m.hp > 0)
      .map(|m| m.intent_damage * m.intent_hits.max(1))
      .sum();
  let unblocked_threat = (incoming_threat - state.player.block).max(0);
  let lambda_risk = if unblocked_threat > 0 { 0.40f32 } else { 0.15f32 };
  ```
- **核心成效**：重度惩罚在某些洗牌下收益极高但在其他洗牌下会暴毙的高方差投机动作，强力提升在所有可能洗牌下均能稳健保命的全局最优解。

---

## 六、三端同构与实机直驱工程实现

### 6.1 JNI 零拷贝本地直调链路
为了在多实例高并发实机推演中规避网络端口冲突与序列化开销，实机端采用 JNI 嵌入式动态链接库方案：
- Rust 引擎编译为原生动态库 `sts_native_search.dll`；
- Java 端 [`SearchClient`](file:///c:/made_in_AI/slay/mod/src/main/java/com/stsai/SearchClient.java) 预分配 Off-Heap 直接字节缓冲区（DirectByteBuffer），通过 JNI 接口进行内存级零拷贝通信；
- 单次完整树搜索推演延迟压制在 **1 ~ 5 ms** 范围内，兼具极速响应与零外部进程依赖。

### 6.2 状态机直驱模式 (Direct-Drive Mode)
在官方客户端中，很多交互逻辑强依赖前端视觉特效（Visual Effects）及 UI 动画帧递减。在自动化高速推演时，界面频繁切换容易导致原生动画队列挂起。

SlayNext 贯彻**直驱控制哲学**：
- 状态变更绕过动画表现层，直接调用底层逻辑 API（如直接修改数值、直接触发底层结算）；
- 对房间转场、事件退出设置有界排空保护（如 40-tick 防死锁排空机制），确保逻辑状态机在亚秒级平滑流转。

---

## 七、质量保障与科学归因准则

为保证算法演进与代码变更具备严谨的科学因果性，系统遵循四项核心工程纪律：

### 7.1 测量先于判断 (Measurement Precedes Judgment)
任何优化与性能判断必须以清洗、无偏差、口径一致的度量为前提。遥测或门测出现数据异动时，必须首先核验度量工具本身的客观性，严禁基于不可靠指标下结论。

### 7.2 双臂受控归因实验 (Two-Arm Attribution Experiments)
任何物理仿真机制的调整，在正式并入训练流程前，必须执行受控对照：
- 控制臂（Baseline）与实验臂（Treatment）采用相同的起始冻结检查点、相同的训练配方与固定的评估随机种子；
- 运行固定代数（如 150 代）进行并行评估对比；
- 只有在实验臂表现严格优于或平稳覆盖控制臂时，才推进版本并正式入训。

### 7.3 实机两批均值门测规约 (2x25 Real-Gate Protocol)
真实游戏单局受随机性影响，单批次平均层数方差可达 ±2 层。
- 实机门测以 [`scripts/real_gate.py`](file:///c:/made_in_AI/slay/scripts/real_gate.py) 为最终仲裁标准；
- 每次验收必须由 5 个并行实例运行 **两批（每批 25 局，共 50 局）**，取两批指标均值作为最终判定；
- 历史档案完整记录运行模式（`pure` 神经网络直出 / `search` 树搜索）、构建版本号及 ONNX 模型的 SHA256 哈希。

### 7.4 部署原子性与模型自证
- 生产环境部署严格使用自动化原子脚本 [`scripts/deploy_model.py`](file:///c:/made_in_AI/slay/scripts/deploy_model.py)；
- 部署脚本自动计算权重文件的 SHA256 并实时注入 Mod 的 `buildinfo.properties` 资源文件；
- 游戏启动与每局开始时，Mod 控制器自动校验内存模型哈希与磁盘文件，杜绝非预期的版本错配。
