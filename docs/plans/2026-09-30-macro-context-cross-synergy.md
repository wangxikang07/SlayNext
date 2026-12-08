# 宏观卡牌静态嵌入钝感重构实施计划 (Macro Card Context Cross-Synergy Implementation Plan)

> **For Claude / Antigravity Agent:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task-by-task after user approval.

**Goal:** 彻底消除宏观选卡网络 `MacroScorer` 对卡牌静态嵌入的“钝感”与状态加性偏置陷阱，赋予模型在不同时空（层数/关底距离/血量）与宏观卡组攻防结构下自适应调整卡牌价值的动态双线性交叉表达能力，且 100% 守恒 788 维接口与历史权重无损热启动。

**Architecture:** 
1. 从现有 420 维全局观测中切片出 12 维客观时空宏观特征 $\mathbf{u}_{\text{ctx}} = [s[0..3], s[412..419]]$（生命值、金币、层数及 8 维卡组宏观统计）。
2. 经 `Linear(12, 32, bias=False)` 与 `LayerNorm(32)` 映射为上下文嵌入向量 $e_{\text{ctx}}$。
3. 在卡牌协同层中构建候选卡牌与时空上下文的双线性交叉项 $e_{\text{cand}} \odot e_{\text{ctx}}$，并接入 `synergy_mlp`。
4. 新增权重使用精确零初始化（Zero-Weight Init），并通过升级 `graft_scorer_state_dict()` 实现加载旧 20k 权重时 $t=0$ 步输出概率严格数学恒等（$|\Delta \pi| \equiv 0.0$）。

**Tech Stack:** PyTorch, ONNX Runtime, Python 3.10+, pytest, Java Mod (com.stsai).

---

## 方案评估与论证报告 (Scheme Evaluation & Analysis)

### 1. 核心病因：加性偏置陷阱 (The Additive Bias Trap)
在当前 `MacroScorer` 架构中：
$$\text{Score}(s, c) = \text{BaseMLP}([s \parallel d_c]) + \text{Synergy}(s, c) \cdot \mathbb{I}(\text{is\_card})$$
- **Base MLP 加性消除**：第一层为 $h_1 = \text{ReLU}(W_s s + W_c d_c + b_1)$。当在同一全局状态 $s$ 下横向比较两个候选卡牌 $c_1, c_2$ 时，全局状态 $s$ 贡献的加性项被差分相互抵消：
  $$\text{Score}(s, c_1) - \text{Score}(s, c_2) \approx \Delta \text{Bias}(c_1, c_2) + \Delta \text{Synergy}$$
- **协同层时空盲区**：目前的 `Synergy(s, c)` 仅包含 $[e_c, e_{\text{deck}}, e_c \odot e_{\text{deck}}, e_{\text{relic}}, e_c \odot e_{\text{relic}}]$。候选卡牌与环境时空（层数 `floor`、血量 `hp_ratio`、卡组攻防比 `attack_ratio`、平均费用 `avg_cost`）之间**没有任何直接的特征交叉项**！
- **后果**：第 1 层的狂战卡（如 Carnage）因初始高伤获得的高静态偏置，无法随层数提升或卡组攻防失衡而动态衰减；优质防御牌（如 Shrug It Off）在第 1 幕道中因缺乏交叉增益，评分长期受到压制。

---

### 2. 四大候选方案全面对比评估

| 评估维度 | 方案一：时空宏观上下文双线性交叉 ($e_{\text{cand}} \odot e_{\text{ctx}}$) [推荐] | 方案二：卡组宏观统计边际差分感知 ($\Delta S$) | 方案三：双塔交叉注意力架构 (Two-Tower Cross-Attention) | 方案四：按幕自适应探索熵 (Act-Adaptive Entropy) |
| :--- | :--- | :--- | :--- | :--- |
| **核心机制** | 切片 $s$ 中的 12 维时空统计量映射为 $e_{\text{ctx}}$，构建 $e_{\text{cand}} \odot e_{\text{ctx}}$ | 对每个候选牌前向计算加入该牌后的卡组 8 维指标扰动 $\Delta S$ | 状态塔输出 Query，候选塔输出 Key，经 Multi-Head Attention 计算交互 | 训练中按 Act 阶梯动态调整 PPO 策略熵系数 |
| **维度守恒性** | **100% 守恒**：输入依然保持 788 维（420 全局 + 368 描述符） | **破坏维度**：描述符增加 8 维，总维数膨胀为 796 维 | **破坏结构**：彻底改变网络拓扑与输入规格 | **守恒**：仅修改训练超参数 |
| **三端兼容性** | **三端零改动**：Java Mod 与 Rust 引擎无需修改编码与通信协议 | **三端破裂**：Java / Rust / Python 需全量重写候选描述符构建 | **三端重写**：Java ONNX 推理管道需全量重新适配 | **三端零改动** |
| **历史权重继承** | **100% 无损热启动**：新增交叉权重零初始化，加载旧模型 $t=0$ 步策略输出绝对恒等 | **无法热启动**：权重维度发生 mismatch，无法无损继承历史 20k 训练成果 | **无法继承**：需从零冷启动训练 | **可以继承** |
| **计算延迟影响** | 极小（参数增加 < 1.6%，推理延迟增幅 < 0.01ms） | 严重（在线每动需对所有候选牌克隆卡组并重新统计指标） | 较大（注意力矩阵计算导致实机推理耗时增加） | 无额外开销 |
| **根治钝感能力** | **彻底根治**：显式提供卡牌与环境时空/结构的二阶乘性交互 | **理论优秀**：直接提供边际增量 | **能力极强**：高阶交互拟合度高 | **无法根治**：仅增加探索随机性，无法改变表达瓶颈 |
| **综合结论** | **最佳方案（采纳）** | 风险过高，工程代价巨大 | 成本过高，无法继承资产 | 治标不治本 |

---

## 方案一技术设计规格 (Scheme 1 Technical Specification)

### 1. 特征切片与张量投影
从全局观测 $s \in \mathbb{R}^{420}$ 中无损切片出 12 维客观宏观时空向量：
$$\mathbf{u}_{\text{ctx}} = [s[0], s[1], s[2], s[3], s[412], s[413], s[414], s[415], s[416], s[417], s[418], s[419]]^T \in \mathbb{R}^{12}$$
- `s[0]`: `cur_hp / 200.0`
- `s[1]`: `max_hp / 200.0`
- `s[2]`: `gold / 1800.0`
- `s[3]`: `floor / 60.0`
- `s[412..419]`: 8 维卡组宏观统计特征 (`deck_size_norm`, `attack_ratio`, `skill_ratio`, `power_ratio`, `starter_curse_ratio`, `upgrade_ratio`, `avg_cost`, `draw_card_ratio`)

上下文嵌入层：
$$e_{\text{ctx}} = \text{LayerNorm}(W_{\text{ctx}} \mathbf{u}_{\text{ctx}}) \in \mathbb{R}^{32}, \quad W_{\text{ctx}} \in \mathbb{R}^{32 \times 12}$$

### 2. 扩展双线性交互层 (Bilinear Interaction)
在现有卡牌协同张量基础上扩展时空上下文交叉：
$$\text{inter} = [e_{\text{cand}} \parallel e_{\text{deck}} \parallel e_{\text{cand}} \odot e_{\text{deck}} \parallel e_{\text{relic}} \parallel e_{\text{cand}} \odot e_{\text{relic}} \parallel e_{\text{ctx}} \parallel e_{\text{cand}} \odot e_{\text{ctx}}] \in \mathbb{R}^{32 \times 7 = 224}$$
`synergy_mlp` 形状由 $\mathbb{R}^{160} \to \mathbb{R}^{32} \to \mathbb{R}^{1}$ 升级为：
$$\mathbb{R}^{224} \to \mathbb{R}^{32} \to \mathbb{R}^{1}$$

### 3. 严格历史权重零破坏无损热启动 (Zero-Drift Grafting Guarantee)
在加载旧 Checkpoint（输入维度为 160 维的 `synergy_mlp`）时：
$$W_{\text{syn}}[0, :, 0:160] = W_{\text{syn\_old}}[0, :, 0:160]$$
$$W_{\text{syn}}[0, :, 160:224] = 0.0$$
$$b_{\text{syn}}[0, :] = b_{\text{syn\_old}}[0, :]$$
$$W_{\text{ctx}} \sim \mathcal{N}(0, 0.01)$$
**数学保证**：由于新扩展的 64 列权重全为 0.0，输入张量前向传播在 $t=0$ 步时贡献精确为 0.0：
$$\text{Score}_{\text{new}}(s, c) \equiv \text{Score}_{\text{old}}(s, c), \quad \forall (s, c)$$
$$\Delta \pi(c \mid s) \equiv 0.0$$

---

## 实施任务清单 (Implementation Tasks)

### Task 1: 编写时空上下文双线性交叉专属测试 (TDD)
**Files:**
- Create: `tests/test_macro_context_synergy.py`

**Step 1: 编写测试用例**
- 验证 `MacroScorer` 接收 788 维输入并正确完成前向推理；
- 验证加载旧模型权重时，新模型的策略输出与老模型策略输出最大绝对误差 $< 10^{-6}$；
- 验证梯度在反向传播时能正确流入 $W_{\text{ctx}}$ 和 $e_{\text{cand}} \odot e_{\text{ctx}}$；
- 验证非卡牌动作（地图、营地等）受到 `is_card` 严格门控，协同得分为 0.0。

**Step 2: 运行测试验证失败**
- 运行：`pytest tests/test_macro_context_synergy.py -v`
- 预期：FAIL（模块尚未包含 `context_embed` 与 224 维 `synergy_mlp`）。

---

### Task 2: 改造 `MacroScorer` 架构与前向传播
**Files:**
- Modify: `slay_next/models/macro_scorer.py`

**Step 1: 新增上下文投影与归一化层**
- 在 `__init__` 中新增：
  ```python
  self.context_embed = nn.Linear(12, embed_dim, bias=False)
  self.context_norm = nn.LayerNorm(embed_dim)
  self.synergy_mlp = nn.Sequential(
      nn.Linear(embed_dim * 7, embed_dim),
      nn.ReLU(),
      nn.Linear(embed_dim, 1),
  )
  ```
**Step 2: 在 `forward()` 中切片 12 维宏观特征并拼接**
- 切片 `u_ctx = torch.cat([x[:, 0:4], x[:, 412:420]], dim=-1)`；
- 计算 `e_ctx = self.context_norm(self.context_embed(u_ctx))`；
- 扩展 `inter = torch.cat([e_cand, e_deck, e_cand * e_deck, e_relic, e_cand * e_relic, e_ctx, e_cand * e_ctx], dim=-1)`。

---

### Task 3: 升级权重嫁接函数与状态字典适配器
**Files:**
- Modify: `slay_next/models/macro_scorer.py:34-143, 427-465`

**Step 1: 适配 `graft_scorer_state_dict()`**
- 检测 `synergy_mlp.0.weight` 的输入列数：
  - 若为 $160$（`embed_dim * 5`），扩展为 $224$（`embed_dim * 7`），新列 $[160:224]$ 置 $0.0$；
  - 若为 $96$（`embed_dim * 3`），扩展为 $224$，新列 $[96:224]$ 置 $0.0$；
- 补充 `context_embed.weight` 与 `context_norm` 的默认参数。

**Step 2: 更新 `graft_legacy_weights()` 接口**
- 确保对 checkpoint 字典中 `net`、`ema` 的全自动无缝兼容。

---

### Task 4: 运行回归测试并验证零漂移数学恒等
**Files:**
- Test: `tests/test_macro_context_synergy.py`
- Test: `tests/test_deck_macro_spec.py`
- Test: `tests/test_relic_card_synergy.py`
- Test: `tests/test_macro_card_alignment.py`

**Step 1: 运行全量宏观测试套件**
- 运行：`pytest tests/test_macro_context_synergy.py tests/test_deck_macro_spec.py tests/test_relic_card_synergy.py tests/test_macro_card_alignment.py -v`
- 预期：全部 PASS，最大绝对误差 $< 10^{-6}$。

---

### Task 5: ONNX 导出验证与实机兼容性审查
**Files:**
- Script: `scripts/export_onnx.py`

**Step 1: 导出最新 ONNX 宏观模型**
- 运行：`python scripts/export_onnx.py --macro-only --tag fidelity24-epoch2`
- 验证 ONNX 输入输出维度严格为 `[batch, 788] -> [batch, 1]`。

**Step 2: 验证 Java Mod 字节码与 ONNX Runtime 兼容性**
- 运行 Java Mod Smoke Test，确认 ONNX 模型在 Java 端加载成功且推理正常。

---

### Task 6: 派发专职审计子代理 (Fidelity & Alignment Auditor)
**Agent Role:** Lead Systems Auditor & Verification Subagent
**Prompt & Verification Scope:**
1. 深入审查 `macro_scorer.py` 架构改动，确认是否严格守恒 788 维不变量；
2. 运行项目全量测试套件（`pytest tests/`，`cargo test --release`）；
3. 检查并确认实机 Java Mod 与 Rust 引擎三端一致性；
4. 提交 Git 并在完成后向主代理汇报审计报告。

---

## 风险与回退预案 (Risks & Rollback Plan)
1. **输入特征越界与 NaN 风险**：切片的 12 维特征中均已归一化（生命值、金币、层数、卡组指标），配合 `LayerNorm` 防止梯度弥散；
2. **回退保障**：若出现意外异常，可一键恢复 `git checkout slay_next/models/macro_scorer.py`，历史模型权重不受任何污染。
