# SlayNext 跨纪元升级方案规划与实施方案 (Epoch 2 Implementation Plan)

> **纪元代号**：`fidelity23-epoch2` (承接 `fidelity22-2026-09-25`)  
> **核心突破**：  
> 1. **动作空间物理闭环**：66 动作空间全面扩充至 **76 动作空间**（完美支持 5 槽药水，无损切片嫁接热启动）；  
> 2. **宏观观测守恒重构**：788 维总维度严格守恒，引入去粗取精母特征 $\text{starter\_curse\_ratio}$，消除中后期删牌梯度钝化；  
> 3. **自博弈生态去偏**：彻底废除 `full_run.rs` 15 步随机乱打伪模拟，接入无偏价值评估与潘多拉魔盒真实卡牌转化；  
> 4. **部署身份自证加固**：`deploy_model.py` 全面纳管 `macro_model.onnx`，实现战斗/宏观双模型 SHA256 闭环校验。

---

## 0. 近期已根治高危机制漏洞与战术护栏归档 (Recently Mitigated P0 Vulnerabilities)

在 `fidelity22-2026-09-25` 纪元收官审查中，系统对此前潜藏的 4 大高危机制漏洞与隐蔽偏离进行了彻底清查与根治闭环，并建立了不可倒退的单测回归护栏：

### 0.1 【战术推演】TurnLethalSolver 消除“抽牌斩杀幻觉”（Draw-Hallucinated Lethal / BoD 截断）
* **隐患剖析**：此前 `TurnLethalSolver` 在 DFS 中使用裸 `sim.apply_action(a)`。当打出过牌牌（如剑柄打击、战意）或喝下混沌药水时，模拟器会从当前单次确定化的抽牌堆中抽进新牌；DFS 在下一层打出该新牌击杀怪物后，向外宣称找到了 100% 确定性斩杀并强制跳过 MCTS。然而在实机 POMDP 真实环境中，抽牌堆顺序未知，极易因“神抽幻觉”冒进出牌而导致玩家未防守猝死。
* **工程根治**：
  1. 在 1-step 快车道与 DFS 展开循环中，严格剔除具有顶堆不确定性出牌效果的动作（`CardId::Havoc`、`PotionId::DistilledChaos`）；
  2. 递归遍历改用 `sim.step_with_bod(a)`：一旦动作触发摸牌、生牌等破坏手牌封闭世界的边界（`step_trans.is_boundary == true`），该路径立即前向截断退出，决不允许依赖中途抽入的未知卡牌凑齐确定性斩杀；斩杀序列必须仅依赖起始已知手牌。
* **单测守护**：`test_fast_lethal_and_jni.rs::test_turn_lethal_solver_rejects_draw_hallucinated_lethal`。

### 0.2 【实机执行】喝“混沌药水（Entropic Brew）”后的槽位覆写竞态守卫
* **隐患剖析**：在 `AIBattleController.java:948` 中，AI 在 `pot.use(target)` 后盲目调用 `p.potions.set(slot, new PotionSlot(slot))`。而混沌药水的效果是“用随机药水填满所有空槽”，执行时会立即在该 slot 上生成一瓶新药水，紧接着下一行代码直接将刚生成的新药水无情覆盖为 Empty Slot。
* **工程根治**：注入实例非空守卫：
  ```java
  if (p.potions.get(slot) == pot) {
      p.potions.set(slot, new com.megacrit.cardcrawl.potions.PotionSlot(slot));
  }
  ```
  仅当槽位依然指向被消费的原药水实例时才置空，保护混沌药水即时生成的新药水。

### 0.3 【训练性能】`compute_gae` 消除冗余的二次 Critic 前向计算
* **隐患剖析**：在一条长度为 $T$ 的马尔可夫决策轨迹中，除最终步外，$t$ 步的 `next_obs` 与 $t+1$ 步的 `obs` 完全一致。原代码分别将 `obs_list` 与 `next_obs_list` 传给 Critic，造成了 2 次独立的全量前向计算。
* **工程根治**：在 `train_coevolution.py` 与 `train_macro.py` 中，将整条轨迹合并为单次前向：
  ```python
  all_obs = [item[0] for item in traj] + [traj[-1][4]]
  all_v = critic(torch.tensor(all_obs, dtype=dtype, device=device)).reshape(-1)
  values = all_v[:-1]
  next_values = all_v[1:]
  ```
  宏观 Critic 前向开销直接削减 50%，数学输出严格恒等。

### 0.4 【重大确定性偏离】第四幕盾矛（Spire Shield & Spear）初始朝向与真机完全反转修复
* **隐患剖析**：
  * **官方原生**：铁甲战士开局默认向右（`flipHorizontal == false`）；左侧的 Shield（索引 0）处于玩家背后，右侧的 Spear（索引 1）处于正面。第 1 回合 Spear 的多段攻击从正面打出（无背刺加成，$7 \times 3 = 21$ 伤害），Shield 在背后防守。
  * **仿真端此前**：Rust 默认将 `player_facing` 置为 0（面向 Shield，背向 Spear），导致第 1 回合 Spear 的刺击被误算了 1.5 倍背刺增伤（21 伤误算为 30 伤）；且 JNI 快照恢复未同步 `player_facing`，搜索端完全丢失实机朝向记忆。
* **工程根治**：
  1. **Rust 引擎**：在 `game.rs:148-154` 中，盾矛战开局默认 `player.player_facing = 1`（面向右侧 Spear），与原生 Ironclad 默认朝向完全一致；
  2. **Java Mod 快照端**：在 `BossSnapshotBuilder.java:99` 中导出 `"flip_horizontal": player.flipHorizontal`；
  3. **JNI & Sync 端**：在 `sync.rs:644` 与 `jni_bridge.rs:253-264` 中，动态解析并还原 `player_facing = if flip_horizontal { 0 } else { 1 }`，彻底修复朝向记忆丢失与背刺颠倒。
* **单测守护**：`test_adversarial_m2_act4.rs::test_adversarial_surrounded_facing_and_damage_scaling`。

---

## 1. 架构升级总览 (Architecture & Epoch 2 Overview)

```mermaid
flowchart TD
    subgraph Epoch2["SlayNext 新纪元 (fidelity23-epoch2)"]
        direction TB
        subgraph Micro["微观战斗动作空间 (66 -> 76)"]
            A1["动作 0..49: 手牌 10 槽 x 5 目标 (保持不变)"]
            A2["动作 50..74: 药水 5 槽 x 5 目标 (原 50..64 扩充 +10 维)"]
            A3["动作 75: 结束回合 (原 65 维精确移位)"]
            Graft["权重无损切片嫁接 (Grafting):<br/>t=0 步历史模型 logits 数学恒等无漂移"]
        end
        subgraph Macro["宏观观测表征重构 (788 维守恒)"]
            M1["420 维全局观测: 412 基础 + 8 维宏观卡组统计"]
            M2["重构特征 4: starter_curse_ratio = (打击+防御+诅咒) / 卡组厚度"]
            M3["368 维候选描述符 (保持不变)"]
            Grad["解决 Ratio Fallacy: 为 Act 2/3/4 商店删打击提供高线性无饱和梯度"]
        end
        subgraph Sim["自博弈生态去偏 (full_run.rs)"]
            S1["废除 15 步随机乱打: 接入轻量双线性价值打分"]
            S2["潘多拉魔盒修复: 真实执行卡牌转化, 恢复体系遗物战略价值"]
        end
        subgraph Deploy["部署自证闭环 (deploy_model.py)"]
            D1["双 ONNX 导出: ai_model.onnx + macro_model.onnx"]
            D2["buildinfo.properties: onnx.sha256 + macro_onnx.sha256"]
        end
    end

    Micro --> Sim
    Macro --> Sim
    Deploy --> Micro
    Deploy --> Macro
```

---

## 2. 详细改造规格设计 (Technical Specifications)

---

### 2.1 微观动作空间升级：66 $\to$ 76 维无损嫁接

#### 1. 物理动作空间映射表
| 动作区间 | 物理语义 | 覆盖范围 | 相对旧 66 空间变化 |
| :--- | :--- | :--- | :--- |
| **`0 .. 49`** | 手牌动作 (Cards) | 10 张手牌 $\times$ 5 个目标（单体 0-3，自身/全场 4） | 严格保持不变（1:1 直接映射） |
| **`50 .. 64`** | 药水槽 0~2 (Potions) | 3 个药水槽 $\times$ 5 个目标 | 严格保持不变（1:1 直接映射） |
| **`65 .. 74`** | **药水槽 3~4 (新增)** | 2 个新增药水槽 $\times$ 5 个目标（支持《药水腰带》） | **全新增补**（槽位 3: 65..69, 槽位 4: 70..74） |
| **`75`** | **结束回合 (End Turn)** | 结束玩家当前回合 | **精确移位**（旧动作 65 映射至 75） |

#### 2. 权重无损切片嫁接数学保证 (Zero-Loss Weight Grafting)
现有高分模型（如 `coevolve-202k-eval38.pt`）其 Actor 头为 $W_{\text{old}} \in \mathbb{R}^{66 \times H}, b_{\text{old}} \in \mathbb{R}^{66}$。  
我们设计专用嫁接算子 $\mathcal{G}(W_{\text{old}}, b_{\text{old}}) \to (W_{\text{new}}, b_{\text{new}})$：

```python
# tools/graft_battle_actor_76.py 算法逻辑：
W_new = torch.zeros(76, hidden_dim)
b_new = torch.zeros(76)

# 1. 卡牌权重无损拷贝 (0..50)
W_new[0:50] = W_old[0:50]
b_new[0:50] = b_old[0:50]

# 2. 前 3 槽药水权重无损拷贝 (50..65)
W_new[50:65] = W_old[50:65]
b_new[50:65] = b_old[50:65]

# 3. 新增槽位 3/4 (65..75) 采用前 3 槽对应目标的均值平滑初始化
for slot in (3, 4):
    for target in range(5):
        new_idx = 50 + slot * 5 + target
        # 对应前 3 个槽位相同目标动作的均值
        ref_indices = [50 + s * 5 + target for s in range(3)]
        W_new[new_idx] = W_old[ref_indices].mean(dim=0)
        b_new[new_idx] = b_old[ref_indices].mean()

# 4. 结束回合权重精确映射到 75
W_new[75] = W_old[65]
b_new[75] = b_old[65]
```

* **数学恒等证明**：
  在玩家未拾取《药水腰带》（槽位 3/4 为空）时，动作掩码严格保证 `mask[65..74] = 0.0`。  
  对于任意输入状态 $s$，合法动作集合 $\mathcal{A}_{\text{valid}} \subseteq [0..64] \cup \{75\}$：
  $$\forall a \in [0..64], \quad \text{logit}_{\text{new}}(a) = \text{logit}_{\text{old}}(a)$$
  $$\text{logit}_{\text{new}}(75) = \text{logit}_{\text{old}}(65)$$
  经 Masked Softmax 归一化后：
  $$\pi_{\text{new}}(a | s) \equiv \pi_{\text{old}}(a | s), \quad \forall a \in \mathcal{A}_{\text{valid}}$$
  **策略在迁移时刻 $t=0$ 达成 100% 绝对数学恒等，零性能波动，零冷启动震荡！**

#### 3. 药水槽位物理约束与动态动作掩码规则 (Dynamic Potion Slot Masking)
在原生 Slay the Spire 中，最大可用药水槽数受进阶等级与遗物动态制约：
* **进阶 A0 ~ A10**：基础为 3 槽；拾取《药水腰带》（Potion Belt）后扩充至 5 槽；
* **进阶 A11+**：基础为 2 槽（槽位 2 物理锁定）；拾取《药水腰带》后扩充至 4 槽（槽位 4 物理锁定）。

**掩码物理不变量**：
在 Java `StateEncoder.java` 与 Rust `game.rs` 中，必须严格查询 `player.potion_slots`（实际生效槽数）：
$$\forall \text{slot} \ge \text{player.potion\_slots}, \quad \text{mask}[50 + \text{slot} \times 5 \;..\; 50 + \text{slot} \times 5 + 4] \equiv 0.0f$$
对于未解锁或物理禁用的槽位，严格做零置位屏蔽，绝不向策略网络或 MCTS 展开暴露任何无效动作。

#### 4. 全系统硬编码 65 消除与全局常数规范化清单
当前工程在多处存在裸写 `65`（旧结束回合动作）的潜在断裂点。升级为 76 维动作空间必须全局消除魔法数字，统一由命名常数驱动：
* **核心宏定义**：
  * Rust: `pub const ACTION_SPACE_SIZE: usize = 76; pub const ACTION_END_TURN: usize = 75; pub const POTION_ACTION_BASE: usize = 50;`
  * Java: `public static final int ACTION_DIM = 76; public static final int END_TURN_ACTION = 75; public static final int POTION_BASE = 50;`
  * Python: `ACTION_DIM = 76; ACTION_END_TURN = 75; POTION_BASE = 50`
* **重构核查覆盖文件**：
  * Java 端：`StateEncoder.java`, `AIBattleController.java`, `SearchClient.java`
  * Rust 端：`game.rs`, `mcts.rs`, `turn_planner.rs`, `jni_bridge.rs`, `sync.rs`, `py_binding.rs`, `full_run.rs`
  * Python 端：`models/entity_transformer.py`, `export_onnx.py`, `train_long_run.py`, `train_coevolution.py`, `search_server.py`, `tools/test_encoding_parity.py`

---

### 2.2 宏观观测守恒重构：788 维去粗取精特征

#### 1. 维度结构守恒不变量
$$\text{INPUT\_DIM} = \underbrace{412 \text{ (Base Battle)} + 8 \text{ (Macro Deck Stats)}}_{420 \text{ (Global Obs)}} + \underbrace{368 \text{ (Candidate Card/Relic)}}_{\text{Candidate Descriptor}} = 788$$
总维度 788 绝对严格守恒，不改变任何网络层输入的 Tensor 形状。

#### 2. 8 维卡组宏观统计特征重构规范
| 索引 | 原特征名 | 新特征名 | 物理数学定义 | 重构理由 |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `deck_size_norm` | `deck_size_norm` | $\min(1.0, N / 50.0)$ | 衡量卡组总流动性母特征，保留 |
| `1` | `attack_ratio` | `attack_ratio` | $\text{count(Attack)} / N$ | 宏观攻防配比，保留 |
| `2` | `skill_ratio` | `skill_ratio` | $\text{count(Skill)} / N$ | 宏观攻防配比，保留 |
| `3` | `power_ratio` | `power_ratio` | $\text{count(Power)} / N$ | 构筑成长性指标，保留 |
| `4` | **`curse_status_ratio`** | **`starter_curse_ratio`** | $\frac{\text{count(Strike + Defend + Curse)}}{\max(1, N)}$ | **重大升级**：原本仅统计诅咒，样本稀疏；现升级为“基础劣质牌与诅咒密度”，为商店与事件删打击提供线性正向梯度！ |
| `5` | `upgrade_ratio` | `upgrade_ratio` | $\text{count(Upgraded)} / N$ | 铁匠铺锻造质量指标，保留 |
| `6` | `avg_cost` | `avg_cost` | $\min(1.0, \frac{\sum \text{cost}}{3.0 \times \text{playable}})$ | 卡组费用曲线，保留 |
| `7` | `draw_card_ratio` | `draw_card_ratio` | $\text{count(Draw)} / N$ | 卡组周转引擎指标，保留 |

#### 3. 数学去偏证明与梯度分析
- **旧指标病态（Ratio Fallacy）**：
  在卡组 $N=25$ 时（含 5 打击 4 防御），删除 1 张打击：
  - `attack_ratio` 从 $10/25=0.40$ 下降到 $9/24=0.375$（网络误以为输出能力被削弱）；
  - `curse_status_ratio` 保持 0.0 不变；
  - `deck_size_norm` 仅变动 $-0.02$。
  整体向量微弱扰动被 MLP 平滑后，$\Delta V < 10^{-4}$，被推断方差淹没，导致 AI 拒删打击。
- **新指标健康性（Non-vanishing Linear Gradient）**：
  新特征 `starter_curse_ratio` 从 $9/25 = 0.360$ 下降到 $8/24 = 0.333$（变化量 $\Delta = -0.027$）：
  $$\frac{\partial (\text{starter\_curse\_ratio})}{\partial (\text{Purge Starter})} = -\frac{N - C_{\text{starter}}}{N(N-1)} < 0$$
  在整个卡组厚度区间 $[10, 40]$ 内均具有明确的负向一阶导数，向神经网络传递极度清晰的“删除基础牌 = 降低杂质密度 = 提升周转质量”梯度信号。

#### 4. 热启动零扰动保证（Zero-Bias Column Initialization Algorithm）
- **分布冲击痛点（Distribution Shock）**：
  旧特征 `curse_status_ratio` 在大多数战斗初始阶段恒为 $0.0$；而新特征 `starter_curse_ratio` 在对局初始时（5 击 4 防 / 10 牌）高达 $\approx 0.90$。若直接加载旧权重，该列输入剧增将引入巨大的初始非零激活漂移：
  $$\Delta z_j = W_{j, 416} \cdot x_{416}^{\text{new}} \approx 0.90 \cdot W_{j, 416} \neq 0$$
  导致网络价值估计和策略分布在 $t=0$ 发生剧烈抖动与冷启动性能塌陷。
- **权重零化初始化算法**：
  在 `tools/graft_battle_actor_76.py` 模型嫁接脚本中，对消费宏观卡组统计特征的第一层全连接层执行对应列绝对置零：
  ```python
  dim_deck_stats = 412  # 全局基础战斗观测偏移
  target_col = dim_deck_stats + 4  # starter_curse_ratio 所在列

  # 将输入层中对应新特征的权重列置零
  with torch.no_grad():
      macro_net.fc1.weight[:, target_col] = 0.0
  ```
- **数学恒等保证**：
  $$\forall j, \quad \Delta z_j = W_{j, 416}^{\text{new}} \cdot x_{416}^{\text{new}} = 0.0 \cdot x_{416}^{\text{new}} \equiv 0.0$$
  由于权重列置零，在嫁接时刻 $t=0$，新特征对后续隐层的所有神经元激活量贡献为零，完全维持旧模型原有的推断输出。随着 PPO 在线收集新经验，优化器（Adam）将平滑累积一阶动量，让网络从严格无损的起点自然感知并利用删打击的梯度优势。

---

### 2.3 自博弈生态去偏：废除 `full_run.rs` 15 步伪模拟

#### 1. 改造方案
在 [`slay_next/rust_engine/src/full_run.rs:1153-1175`](file:///c:/made_in_AI/slay/slay_next/rust_engine/src/full_run.rs#L1153-L1175) 中：
1. **彻底移除** `let act = v[(self.rng.next_u32() as usize) % v.len()];` 15 步随机乱打循环；
2. **潘多拉魔盒真实卡牌转化**：
   - 检查候选遗物是否为 `"PandorasBox"`；若选中，则调用 `self.transform_strikes_and_defends()`，真实将卡组中的打击与防御替换为随机 Ironclad 卡牌；
3. **基于卡组特征与遗物协同的确定性评估**：
   - 使用轻量级双线性特征点积对候选遗物打分：
     - 若卡组含高费牌（$\ge 2$ 费多），提升能量遗物评分；
     - 若卡组含大量基础牌，提升《潘多拉魔盒》评分；
     - 若卡组拥有优质能力与防御牌，提升《符文金字塔》与《外卡钳》评分；
   - 彻底消灭因“随机乱出牌”导致的纯能量遗物虚标问题。

#### 2. 纯 Rust 遗物双线性打分规范与具体公式（Pure-Rust Relic Scoring Specification）
为彻底消除自博弈阶段在 `full_run.rs:1153` 处的 15 步随机出牌伪模拟（每局消耗数十毫秒且评价方差极大），建立纯 Rust 的 $O(1)$ 遗物-卡组协同双线性打分函数：
$$Score(R, D) = \text{BaseScore}(R) + \sum_{k} w_k \cdot \phi_k(D) + \text{Penalty}(R, D)$$

##### 2.1 核心遗物打分公式矩阵
| 遗物类型 | 遗物名称 | 打分公式与物理机理 |
| :--- | :--- | :--- |
| **卡组质变** | **《潘多拉魔盒》 (PandorasBox)** | $\text{Score} = 10.0 + 22.0 \times N_{\text{starter}}$<br>实测进阶 Act 1 Boss 未精简卡组通常含 8~9 张打击防御，得分高达 $186 \sim 208$ 分，确立魔盒对铁甲战士厚卡组的绝对统治地位；若卡组已深度精简（$N_{\text{starter}} \le 2$），得分骤降至 $< 54$ 分。 |
| **纯能量遗物** | **《诅咒钥匙》 / 《贤者之石》 / 《天鹅绒项圈》 / 《索玛》 / 《融合之锤》 / 《外星软泥》 / 《符文圆顶》** | $\text{Base} = 38.0 + 16.0 \times N_{\text{cost} \ge 2} - 8.0 \times N_{\text{cost} == 0} - \text{Penalty}(R)$<br>• **项圈 (VelvetChoker)**：$\text{Penalty} = 5.0 \times N_{\text{draw}} + 8.0 \times N_{\text{cost} \le 0}$（严惩过牌流/飞身踢等无限循环）；<br>• **索玛 (Sozu)**：$\text{Penalty} = 25.0 \times \mathbb{I}(\text{has\_potion\_relic}) + 10.0 \times \mathbb{I}(\text{potions\_full})$；<br>• **融合之锤 (FusionHammer)**：$\text{Penalty} = 24.0 \times (1.0 - \text{upgrade\_ratio})$（未敲完关键核心牌时重罚）；<br>• **诅咒钥匙 (CursedKey)**：$\text{Penalty} = 12.0 \times \mathbb{I}(\text{Omamori charges} == 0)$；<br>• **贤者之石 (PhilosophersStone)**：$\text{Penalty} = 14.0 \times \mathbb{I}(\text{act} == 1)$（Act 2 鸟群/刺客多段攻击严惩）；<br>• **外星软泥 (Ectoplasm)**：$\text{Penalty} = 35.0$ (Act 1) / $15.0$ (Act 2)；<br>• **符文圆顶 (RunicDome)**：$\text{Penalty} = 18.0 \times (1.0 - \text{block\_density})$。 |
| **运转质变** | **《斯纳科之眼》 (SneckoEye)** | $\text{Score} = 35.0 + 40.0 \times (\text{avg\_cost} - 1.2) + 18.0 \times N_{\text{cost} \ge 2} - 30.0 \times N_{\text{cost} == 0}$<br>若平均费用 $>1.5$ 且高费攻击/能力众多（如恶魔形态、重刃、金刚身），得分可突破 120 分；若轻量低费小循环卡组则大幅压低。 |
| **手牌控制** | **《符文金字塔》 (RunicPyramid)** | $\text{Score} = 45.0 + 25.0 \times \text{power\_ratio} + 15.0 \times N_{\text{retain/combo}} - 25.0 \times N_{\text{curse}}$<br>对带状态牌/诅咒牌的卡组施加重罚，对依赖组件积攒（如重刃+双倍发掘）的卡组赋予超高权值。 |
| **成长滚雪球** | **《黑星》 (BlackStar)** | $\text{Score} = 20.0 + 25.0 \times \max(0.0, \text{hp\_ratio} - 0.6) - 30.0 \times \max(0.0, 0.5 - \text{hp\_ratio})$<br>血量充裕且战力溢出时鼓励狩猎精英，劣势保命时严格规避。 |
| **点化与转化** | **《星盘》 (Astrolabe)** | $\text{Score} = 15.0 + 18.0 \times \min(3, N_{\text{starter}})$ |
| **开盲盒** | **《召集之钟》 (CallingBell)** | $\text{Score} = 28.0 - 15.0 \times \mathbb{I}(\text{Omamori charges} == 0)$ |

##### 2.2 算法实现不变量
1. **真实状态变更**：对于具有立即卡牌变更效应的遗物（如魔盒真实转化所有打击/防御、星盘升级并转化 3 张），在打分后选中时必须立即在 `self.deck` 执行物理转化，后续推演基于真实转化后的新卡组；
2. **零随机性与零漂移**：打分过程为纯函数计算，不消耗任何 RNG 熵源，确保训练回放的 100% 确定性可复现。

---

### 2.4 部署流水线加固：双 ONNX SHA256 闭环纳管

#### 1. 改造 [`scripts/deploy_model.py`](file:///c:/made_in_AI/slay/scripts/deploy_model.py)
1. 增加常量 `MACRO_ONNX_DEST = os.path.join(MOD_RES, "macro_model.onnx")`；
2. 新增可选参数 `--macro-ckpt`；若未显式指定，默认在 `--ckpt` 所在目录自动寻找 `best_macro.pt` 或 `latest_macro.pt`；
3. 若存在宏观 Checkpoint，自动调用 `export_macro_onnx` 刷新 `macro_model.onnx`；
4. 计算 `macro_onnx_sha = sha256_of(MACRO_ONNX_DEST)`；
5. 在 `buildinfo.properties` 中写入：
   ```properties
   build.tag=...
   build.timestamp=...
   onnx.sha256=<AI_MODEL_SHA>
   macro_onnx.sha256=<MACRO_MODEL_SHA>
   sim.version=fidelity23-epoch2
   ```
6. 在步骤 4 验证中，同时验证 jar 包内两份模型 SHA256 均与本地文件完全一致。

#### 2. Java Mod 日志对齐
在 [`STSAIMod.java:63-68`](file:///c:/made_in_AI/slay/mod/src/main/java/com/stsai/STSAIMod.java#L63-L68) 中，增加输出 `macro_onnx_sha256`。

---

### 2.5 JNI 原生通信演进：DirectByteBuffer 零拷贝二进制协议规划（Zero-Copy DirectByteBuffer Roadmap）

#### 1. 瓶颈诊断：JVM GC 停顿与跨语言开销
当前实机端 5 实例并行门测与 JNI 战术推演采用 JNI 字符串或多段浮点数组交互：
- 每回合 Java 侧构造 JSON 或序列化 `float[]` 观测向量，在 JNI 边界调用 `GetStringUTFChars` / `GetFloatArrayRegion`；
- 高并发实机推演（每局 50+ 回合，5 实例满载，每秒数十次交互）导致 HotSpot JVM 年轻代（Eden）产生数十 MB/s 的临时对象垃圾；
- 偶发的 Minor GC（5 ~ 20ms）引发 Steam 客户端跳帧甚至时序竞争超时。

#### 2. 512 字节紧凑二进制协议设计 (C-ABI `#[repr(C, packed)]`)
在 Java 堆外内存（Off-Heap）直接分配连续内存块，定义跨语言零拷贝内存布局：

```c
#pragma pack(push, 1)
typedef struct {
    // 0x00 .. 0x07: 控制报头 (8 字节)
    uint32_t magic;          // 0x53545331 ("STS1")
    uint8_t  version;        // 0x02 (Epoch 2)
    uint8_t  phase;          // 0: Battle, 1: Macro/Event, 2: Shop, 3: Rest
    uint8_t  potion_slots;   // 2 .. 5
    uint8_t  monster_count;  // 1 .. 5

    // 0x08 .. 0x0F: 会话与诊断 (8 字节)
    uint64_t step_counter;   // 战斗单步递增计数器

    // 0x10 .. 0x19: 76 位动作合法性位掩码 (10 字节 = 80 位)
    uint8_t  action_mask[10];// bit a = 1 (valid), bit a = 0 (invalid)

    // 0x1A .. 0x1F: 内存对齐填充 (6 字节)
    uint8_t  padding[6];

    // 0x20 .. 0x1FF: 密集观测载荷 (480 字节)
    // 容纳 120 个 float32 紧凑特征或指针指向超长特征缓存
    float    compact_features[120];
} NativeEvaluationRequest;

typedef struct {
    // 0x00 .. 0x07: 决策响应 (8 字节)
    uint8_t  chosen_action;  // 0 .. 75
    int8_t   chosen_target;  // -1 (None), 0..4 (Monster Slot)
    uint16_t solver_status;  // 0: Policy, 1: Lethal Solver, 2: Defensive Override
    float    policy_prob;    // 选中动作的概率

    // 0x08 .. 0x0F: 价值与置信度 (8 字节)
    float    value_estimate; // Critic 状态估值
    float    margin;         // 首选与次选 logit 边际差
} NativeEvaluationResponse;
#pragma pack(pop)
```

#### 3. JNI 零拷贝执行机制
1. **Java 端内存预分配**：
   在 `SearchClient.java` 初始化时调用 `ByteBuffer.allocateDirect(1024)`，常驻堆外内存，生命周期与客户端进程等长；
2. **零拷贝指针获取**：
   JNI 原生导出函数：
   ```c
   JNIEXPORT void JNICALL Java_com_stsai_SearchClient_evaluateDirect(
       JNIEnv *env, jclass clazz, jobject direct_buf, jobject resp_buf
   );
   ```
   在 Rust 端通过 `env.get_direct_buffer_address(direct_buf)` 直接获取裸指针 `*const NativeEvaluationRequest`：
   ```rust
   let req = unsafe { &*(raw_ptr as *const NativeEvaluationRequest) };
   ```
   耗时 $< 0.05 \mu\text{s}$，无内存分配，无垃圾回收，无 JNI 临界区死锁风险。

#### 4. 实施推进计划
- **Phase 1 (Epoch 2)**：实现 C 结构体与 Rust 零拷贝反序列化，在 `jni_bridge.rs` 新增 `evaluate_direct` 导出函数，双轨运行并进行结果位对拍；
- **Phase 2 (Epoch 2.5)**：全面淘汰旧 JNI 字符串协议，实机并行门测吞吐量提升预计 $> 30\%$，彻底根绝 GC 抖动。

---

## 3. 详细代码改动文件清单 (Proposed Changes)

### 3.1 部署工具与模型嫁接层 (Dependencies First)
* **[NEW] `tools/graft_battle_actor_76.py`**
  - 读取 66 动作空间的旧 Checkpoint；
  - 构造 `Linear(hidden, 76)` 新 Actor 头并执行无损切片嫁接；
  - 对消费宏观第 4 维特征（`starter_curse_ratio`，全局偏移 `412 + 4 = 416`）的第一层权重列执行零化置零（Zero-Bias Column Init）；
  - 导出新 Checkpoint 与 76 维 ONNX 模型；
  - 运行单元测试验证在 0-64 动作上的 logits 绝对恒等性（误差 $< 10^{-6}$）。
* **[MODIFY] [`scripts/deploy_model.py`](file:///c:/made_in_AI/slay/scripts/deploy_model.py)**
  - 纳管 `macro_model.onnx` 导出与校验；
  - 写入 `macro_onnx.sha256` 至 `buildinfo.properties`；
  - 升级 `sim.version` 默认值为 `fidelity23-epoch2`。

### 3.2 Java Mod 实机端
* **[MODIFY] [`mod/src/main/java/com/stsai/StateEncoder.java`](file:///c:/made_in_AI/slay/mod/src/main/java/com/stsai/StateEncoder.java)**
  - `ACTION_DIM = 76`；
  - `POTION_SLOTS = 5`（动作掩码生成支持 5 个槽位：`50 .. 74`）；
  - `ACTION_END_TURN = 75`；
  - 动态药水槽位掩码：`slot >= player.potion_slots` 强制全 0 屏蔽；
  - `fillDeckStats`：重构第 4 槽为 `starter_curse_ratio`（统计打击、防御与诅咒占比）。
* **[MODIFY] [`mod/src/main/java/com/stsai/AIBattleController.java`](file:///c:/made_in_AI/slay/mod/src/main/java/com/stsai/AIBattleController.java)**
  - 药水动作执行解码：`action >= 50 && action < 75`，槽位 `slot = (action - 50) / 5`（支持 0~4 槽）；
  - 结束回合动作判断：`action == 75`。
* **[MODIFY] [`mod/src/main/java/com/stsai/MacroEncoder.java`](file:///c:/made_in_AI/slay/mod/src/main/java/com/stsai/MacroEncoder.java)**
  - 8 维卡组统计特征第 4 位重构为 `starter_curse_ratio`，保持 788 维总维度不变。
* **[MODIFY] [`mod/src/main/java/com/stsai/SearchClient.java`](file:///c:/made_in_AI/slay/mod/src/main/java/com/stsai/SearchClient.java)**
  - 全局常数同步：`ACTION_DIM = 76`, `END_TURN_ACTION = 75`；
  - 引入 DirectByteBuffer 零拷贝堆外缓冲区（1024 字节），准备 Phase 1 零拷贝快车道接入。
* **[MODIFY] [`mod/src/main/java/com/stsai/STSAIMod.java`](file:///c:/made_in_AI/slay/mod/src/main/java/com/stsai/STSAIMod.java)**
  - 打印 `buildinfo.properties` 中的 `macro_onnx_sha256`。

### 3.3 Rust 仿真引擎层
* **[MODIFY] `slay_next/rust_engine/src/lib.rs`**
  - 升级编译纪元常量：`pub const SIM_VERSION: &str = "fidelity23-epoch2";`。
* **[MODIFY] `slay_next/rust_engine/src/game.rs`**
  - `pub const ACTION_DIM: usize = 76; pub const ACTION_END_TURN: usize = 75;`；
  - `valid_actions()` 与 `apply_action()` 升级支持 5 槽药水（带 `player.potion_slots` 动态硬屏蔽）与 `ACTION_END_TURN = 75`。
* **[MODIFY] `slay_next/rust_engine/src/mcts.rs`**
  - 更新动作常数：`ACTION_END_TURN = 75`，药水区间 `50..75`。
* **[MODIFY] `slay_next/rust_engine/src/turn_planner.rs`**
  - 更新动作常数与 BoD 药水动作截断区间（`50..75`）。
* **[MODIFY] `slay_next/rust_engine/src/jni_bridge.rs`**
  - 更新动作合法性掩码与结果输出（`ACTION_DIM = 76`）；
  - 定义 `NativeEvaluationRequest` / `NativeEvaluationResponse` 紧凑 C-ABI 结构体；
  - 导出 `evaluateDirect` 零拷贝 JNI 函数接口。
* **[MODIFY] `slay_next/rust_engine/src/full_run.rs`**
  - 彻底废除 15 步随机出牌；
  - 接入潘多拉魔盒真实卡牌物理转化；
  - 接入遗物-卡组协同双线性打分矩阵，实现确定性 $O(1)$ 宏观遗物评估。

### 3.4 Python 训练与导出层
* **[MODIFY] `slay_next/models/deck_stats.py`**
  - 特征 4 升级为 `starter_curse_ratio = count(Strike + Defend + Curse) / N`。
* **[MODIFY] `slay_next/export/export_onnx.py`**
  - `ACTION_DIM = 76`。
* **[MODIFY] `slay_next/training/train_coevolution.py`**
  - `ACTION_DIM = 76`，更新纪元标签与无损切片权重加载逻辑。

---

## 4. 验证与验收方案 (Verification Plan)

### 4.1 阶段性自动化测试命令
1. **嫁接恒等性单元测试**：
   ```powershell
   .venv\Scripts\python.exe -m pytest tests/test_graft_76.py -v
   ```
   - 验证 $t=0$ 步所有旧动作 logits 最大绝对误差 $< 10^{-6}$；
   - 验证 `starter_curse_ratio` 零化列未引入任何激活偏置。
2. **Rust 引擎全量测试与六副本同步**：
   ```powershell
   cd slay_next\rust_engine; cargo test --tests --release; cargo build --release; cd c:\made_in_AI\slay
   $src="slay_next\rust_engine\target\release\sts_rust_engine.dll"
   foreach ($d in @("sts_rust_engine.pyd",".venv\Lib\site-packages\sts_rust_engine.pyd",".venv\Lib\site-packages\sts_rust_engine\sts_rust_engine.pyd","slay_next\rust_engine\sts_rust_engine.pyd","slay_next\sts_rust_engine.pyd","slay_next\training\sts_rust_engine.pyd")) { Copy-Item $src $d -Force -EA SilentlyContinue }
   ```
   - 确保全量 325+ 测试用例 100% PASS（含魔盒转化测试、动态药水掩码单测）。
3. **三端 76 动作与 788 维观测逐位对拍与 JNI 零拷贝验证**：
   ```powershell
   .venv\Scripts\python.exe tools\test_encoding_parity.py
   .venv\Scripts\python.exe tools\verify_jni_status.py
   ```
   - 确保动作掩码与观测向量三端误差 $< 10^{-6}$；
   - 验证 DirectByteBuffer 原生通信延迟 $< 0.1\text{ms}$，无内存泄漏与 GC 波动。
4. **Java Mod 编译打包与 Smoke Test**：
   ```powershell
   powershell -ExecutionPolicy Bypass -File mod\build_mod.ps1
   ```
   - 确保 Java 8 字节码兼容与 ONNX Runtime 模型加载通过。

### 4.2 训练与实机门测验收
1. **150 代双臂受控对照归因实验**：
   - 对照组 A（旧 66 动作、旧随机 Boss 评估）vs 实验组 B（新 76 动作、无损嫁接、无偏 Boss 评估）；
   - 同评估种子评估 Act 1 通关率与平均到达层数，验证零退化。
2. **实机门测双批取均值（法定终判）**：
   ```powershell
   $env:STSAI_TELEMETRY="1"; $env:STSAI_OBSDUMP="1"
   .venv\Scripts\python.exe scripts\real_gate.py 25 5 epoch2-v1-init pure
   .venv\Scripts\python.exe scripts\real_gate.py 25 5 epoch2-v1-init search
   ```
   - 终判必须两批取均值；
   - 确立 `fidelity23-epoch2` 新时代权威门测基线。
