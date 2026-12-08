# SlayNext 第四幕 (Act 4) 零人工偏置端到端完整可靠解决方案

> **文档版本**：v1.0 (2026-10-16)  
> **设计准则**：坚持强化学习第一性原理，彻底杜绝任何手写经验常数与硬编码规则，保证三端语义 100% 逐位一致。  
> **解决的核心问题**：
> 1. 宝箱房蓝钥匙决策通道缺失（导致有机对局 100% 断门）；
> 2. 宏观决策网络在第四幕的梯度更新为 0（因隔离守卫导致第 52/53 层无梯度）；
> 3. 420 维宏观观测缺少钥匙特征（POMDP 状态盲区，模型不知道自己有没有钥匙）；
> 4. 辅助存活头 `boss_head` 与 GAE 势能仍硬编码在 2 维（缺乏 Act 3 存活与碎心长程拉力）。

---

## 一、 顶层架构与第一性原理

```mermaid
flowchart TD
    subgraph MacroObs["宏观状态表征 (POMDP 完备性)"]
        BaseObs["420 维基础全局观测"] --> Merge["拼接 3 维客观钥匙位"]
        Keys["[has_ruby, has_emerald, has_sapphire]"] --> Merge
        Merge --> GlobalObs["423 维全局观测 (零漂移扩展)"]
    end

    subgraph DecisionChannels["五大 + 新增宝箱决策通道"]
        GlobalObs --> CardDraft["卡牌抓取 (DT_CARD)"]
        GlobalObs --> MapNav["地图寻路 (DT_MAP)"]
        GlobalObs --> Campfire["营地休整 (DT_REST，含回忆)"]
        GlobalObs --> ShopAction["商店消费 (DT_SHOP)"]
        GlobalObs --> EventChoice["事件抉择 (DT_EVENT)"]
        GlobalObs --> ChestChoice["宝箱抉择 (DT_CHEST: 遗物 vs 蓝钥匙)"]
    end

    subgraph GradientFlow["长程信用分配与梯度回传"]
        ChestChoice --> MacroPolicy["MacroScorer 纯策略打分"]
        MacroPolicy --> MacroTraj["宏观轨迹 (纳入第 52 层营地与第 53 层商店)"]
        MacroTraj --> GAE["4 维 GAE 连续势能场 Φ(s)"]
        TerminalWin["碎心终局胜负 (Heart Win)"] --> GAE
        GAE --> MacroBackprop["时序差分 TD 梯度自然反传至前三幕钥匙决策"]
    end
```

### 核心论证：为什么该方案能在“零人工偏置”下实现碎心收敛？
1. **消除信息不对称**：把玩家手上的三色钥匙客观布尔值送入全局状态向量，模型在营地（是否回忆）、地图（是否走烈火精英）、宝箱（是否拿蓝钥匙）决策时，输入特征完整包含前置因果条件；
2. **打通物理通道**：宝箱房由智能体自主在“获取即时战力遗物”与“获取第四幕门票”之间权衡打分，消除由代码强加的死规则；
3. **逆向战术先行，价值自然回传**：微观战斗网络通过 `jump_act4` 在盾矛与心脏对决中率先将终局胜率建立为 $V^*(\text{Heart Win}) > 0$；此时通过升级后的 4 维 GAE 连续势能场，客观的终局正向价值会沿着时序差分方程自然倒灌至第 1~3 幕的钥匙选择中，模型自发学会在残血充裕时拿钥匙，**全程不依赖任何人工手写加分**。

---

## 二、 四大支柱方案深度技术规范

### 支柱一：宝箱房无偏自主决策通道（Treasure Room Decision Channel）

#### 1. 动作空间与候选描述符设计
在宏观决策体系中，宝箱开箱面临两种可能：
- **普通宝箱（无钥匙选项）**：只有一个合法动作（领取遗物），直接结算，不消耗策略算力；
- **非关底宝箱（含蓝钥匙）**：呈现 2 个候选分支：
  - **分支 0（领取遗物）**：构建候选描述符 $d_{\text{relic}}$，复用现有的 Shop Relic 描述符编码机制，将该遗物的属性、槽位映射至 `d[OFF_CARD + relicSlot]`；
  - **分支 1（领取蓝钥匙）**：构建候选描述符 $d_{\text{key}}$，在保留描述符槽位（如 `d[OFF_SHOP + 4]` 或专属标识位）标记为蓝钥匙；
- **三端统一执行**：
  - **Python 训练端**：`build_choices()` 在检测到宝箱房时输出 2 个候选描述符，由 `MacroScorer` 输出 `scores`，训练阶段按 $\text{Softmax}(\text{scores}/T)$ 采样，推理阶段取 `argmax`；
  - **Rust 仿真端**：`FullRunEngine` 将 `resolve_treasure_chest()` 改造为接收外部动作索引 `action`（0: 遗物, 1: 蓝钥匙），彻底删除 `if self.act >= 3`；
  - **Java 实机端**：`AIBattleController.handleCombatRewards()` 检测到同时包含 `RELIC` 与 `SAPPHIRE_KEY` 时，由 `MacroEncoder` 构造两个候选向量，喂给 `macroModel.score()`，点击得分更高的一项。

---

### 支柱二：解除宏观第四幕备战决策的梯度封锁

#### 1. 严格区隔“卡牌抓取”与“终局备战”
前序实现之所以设立 `if not jump_act4: raw_macro_records.append(...)`，是为了防止 pre-baked 历史冠军卡组污染第 1~3 幕的卡牌抓取网络（避免防御贫血）。  
但第四幕（Floor $\ge 52$）**根本没有卡牌奖励房**，其宏观决策仅有两处：
- **第 52 层营地（RestRoom）**：生死攸关的最后一次休息回血或核心卡锻造；
- **第 53 层商店（ShopRoom）**：耗尽全部金币购买药水、关键战术遗物或最后删卡。

#### 2. 梯度放行逻辑重构
在 [`train_coevolution.py`](file:///c:/made_in_AI/slay/slay_next/training/train_coevolution.py) 中，将宏观记录守卫重构为：
```python
# 允许记录的条件：
# 1. 正常从第 1 层出发的标准对局（包含全流程所有宏观决策）；
# 2. jump_act4 跳关对局中第 52 层及以后的决策（营地休整与商店备战），该部分不包含卡牌抓取，
#    能直接为宏观网络提供第四幕关键筹备阶段的密集梯度！
is_valid_macro_step = (not initial_deck and not jump_act4) or (jump_act4 and floor >= 51 and ph in ("CAMPFIRE", "SHOP"))

if is_valid_macro_step:
    raw_macro_records.append((
        o, descs, chosen_idx, env.get_current_floor(),
        env.get_current_hp(), max(1, env.get_player_max_hp()),
        kind == "rest"
    ))
```
- **收益**：`MacroScorer` 和 `MacroCritic` 能够获得第 52 层营地与第 53 层商店的密集 PPO 策略梯度与时序差分更新，彻底消除第四幕宏观零梯度死区。

---

### 支柱三：消除钥匙可观测性盲区（420 -> 423 维无偏扩展）

#### 1. 张量定义与布局
保持候选描述符 368 维不变，将全局观测向量由 420 维平滑扩展为 423 维（总维度 788 $\to$ 791 维）：
- `obs[0..3]`：基础物理量（生命、上限、金币、层数）
- `obs[4..13]`：关底 Boss 标识（10 维）
- `obs[14..233]`：卡组卡牌分布（220 维）
- `obs[234..411]`：持有遗物特征（178 维）
- `obs[412..419]`：卡组统计指标（8 维）
- **`obs[420..422]`（新增 3 维客观钥匙位）**：
  - `obs[420] = 1.0` if 持有红钥匙 (Ruby Key) else `0.0`
  - `obs[421] = 1.0` if 持有绿钥匙 (Emerald Key) else `0.0`
  - `obs[422] = 1.0` if 持有蓝钥匙 (Sapphire Key) else `0.0`

#### 2. 权重零漂移嫁接（Zero-Drift Grafting）
在 [`macro_scorer.py`](file:///c:/made_in_AI/slay/slay_next/models/macro_scorer.py) 中，升级现有 `graft_scorer_state_dict()`：
```python
# 788 -> 791 升维嫁接：在全局观测末尾零填充 3 维钥匙位
if in_features == 788 and target_input_dim == 791:
    new_w = torch.zeros((out_features, 791), dtype=v.dtype, device=v.device)
    new_w[:, 0:420] = v[:, 0:420]       # 继承前 420 维全局观测权重
    new_w[:, 420:423] = 0.0             # 新钥匙槽位权重初始化为严格 0.0
    new_w[:, 423:791] = v[:, 420:788]   # 继承 368 维候选描述符权重
    new_sd[k] = new_w
```
- **数学恒等保证**：由于新增加的 3 个槽位权重为严格的 `0.0`，现有生产模型在加载后的 $t=0$ 步，其输出 Logits 与 Softmax 概率与旧模型**在数学上严格绝对恒等（浮点误差 $< 10^{-7}$）**，彻底杜绝模型破损。
- **三端对齐**：Java `MacroEncoder.java`、Rust `py_binding.rs`、Python `obs_vec` 同步在末尾追加 3 维钥匙布尔值。

---

### 支柱四：辅助存活头与 GAE 势能函数升级到 4 维

#### 1. 辅助预测目标多尺度定义
在 [`train_coevolution.py`](file:///c:/made_in_AI/slay/slay_next/training/train_coevolution.py) 中，将 `aux_dim` 扩展为 4 维：
```python
run_floor = r.get("floor", 0)
run_win = r.get("win", False)

# 4 尺度真实物理通过标签：
survived_act1 = 1.0 if (run_floor >= 17 or run_win) else 0.0
survived_act2 = 1.0 if (run_floor >= 34 or run_win) else 0.0
survived_act3 = 1.0 if (run_floor >= 51 or run_win) else 0.0
heart_win     = 1.0 if (run_win and r.get("is_heart_win", False)) else 0.0

step_target = [survived_act1, survived_act2, survived_act3, heart_win]
```

#### 2. 平滑门控损失（Smooth Curriculum BCE）
根据当前模型在训练批次中的滑动通过率（EMA），由浅入深逐步激活后序维度的辅助梯度：
$$\alpha_{\text{act2}} = \text{Gate}(\text{EMA}_{\text{act1}}), \quad \alpha_{\text{act3}} = \text{Gate}(\text{EMA}_{\text{act2}}), \quad \alpha_{\text{heart}} = \text{Gate}(\text{EMA}_{\text{act3}})$$
BCE 损失采用平滑加权：
```python
dim_weights = torch.tensor([1.0, alpha_act2, alpha_act3, alpha_heart], device=device)
loss_aux = (F.binary_cross_entropy_with_logits(boss_logit, boss_targets, reduction="none") * dim_weights).sum(dim=-1).mean()
```

#### 3. GAE 连续势能函数 $\Phi(s)$
GAE 中的势能函数扩展为 4 幕复合势能：
$$\Phi(s) = 0.2 \cdot \left[ w_1 \sigma(z_1) + w_2 \sigma(z_2) + w_3 \sigma(z_3) + w_4 \sigma(z_4) \right]$$
- **理论意义**：无需任何人工常数，当智能体推进并提升通关预期时，$\Phi(s_{t+1}) > \Phi(s_t)$ 天然产生势能增量 $\gamma \Phi(s_{t+1}) - \Phi(s_t)$，为长程跨幕决策提供符合最优策略不变性的密集梯度推力。

---

## 三、 详细任务分解与执行步骤 (Task Breakdown)

### Phase 1: 协议与观测扩展 (三端钥匙特征对齐)
- [ ] **Task 1.1**: 更新 `MacroEncoder.java`、`train_coevolution.py:obs_vec`、Rust `py_binding.rs`，在全局观测末尾增加 3 维钥匙槽位（`420 -> 423`，总长 `788 -> 791`）；
- [ ] **Task 1.2**: 在 `MacroScorer.py` 中更新 `obs_dim=423`，升级 `graft_scorer_state_dict()` 支持 788 $\to$ 791 零漂移嫁接，编写单元测试验证 $t=0$ 步误差 $< 10^{-7}$；
- [ ] **Task 1.3**: 更新 `MacroInference.java`，动态适配 791 维输入，打包并执行 ONNX Smoke Test。

### Phase 2: 宝箱房决策通道闭环 (无偏二选一)
- [ ] **Task 2.1**: 在 Rust `full_run.rs` 中重构 `resolve_treasure_chest`，支持由策略网络打分输入；
- [ ] **Task 2.2**: 在 Python `train_coevolution.py:build_choices` 中增加宝箱候选生成（`[Relic, SapphireKey]`），并接入决策执行链路；
- [ ] **Task 2.3**: 在 Java Mod `AIBattleController.java` 中接入宝箱房奖励打分选择，消除任何客户端死规则。

### Phase 3: 训练管线与辅助损失升级
- [ ] **Task 3.1**: 重构 `train_coevolution.py` 中的 `raw_macro_records` 记录条件，放行 `jump_act4` 中第 52 层营地与第 53 层商店决策；
- [ ] **Task 3.2**: 扩展 `boss_head` 为 4 维，重构多尺度目标、损失加权与 GAE 复合势能函数 $\Phi(s)$。

### Phase 4: 全量回归与对拍验证
- [ ] **Task 4.1**: 编译 Rust 引擎，通过全部单测，同步更新 8 副本二进制 MD5；
- [ ] **Task 4.2**: 运行 `tools/test_encoding_parity.py` 验证三端 791 维张量 100% 对齐；
- [ ] **Task 4.3**: 运行多进程训练测试，验证 2 个 worker 在新环境下正常生成轨迹并反传梯度；
- [ ] **Task 4.4**: 提交 Git，更新基线与文档。

---

## 四、 验收标准与交付物

1. **三端严格对齐**：
   - 运行 `python tools/test_encoding_parity.py` 100% 通过；
   - 8 副本二进制 MD5 严格绝对一致；
   - Java Mod 通过 Java 8 (major 52) 校验与 ONNX 791 维推理 Smoke Test。
2. **纯算法零偏置保证**：
   - 全代码库不包含任何针对特定钥匙的 `score +=` 或 `probs +=` 规则；
   - 宝箱房完全由网络自主打分选择；
   - 回报函数严格遵守客观物理环境量。
3. **第四幕链路完全畅通**：
   - 有机对局具备在三端自然拿齐三钥匙进入第四幕的物理前提；
   - `MacroScorer` 在第四幕获得正常的梯度反传。
