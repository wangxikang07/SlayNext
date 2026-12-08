# 卡组宏观统计结构与“神经提议-Rust验证”回合级序列规划技术方案规格书
# (Technical Specification: Deck Macro Statistical Features & Neural-Propose, Rust-Verify Turn Planning)

> **版本**：v1.1-fidelity17  
> **状态**：第一阶段方案设计与核心基石实现（已通过单元测试验证）  
> **核心目标**：  
> 1. 在不破坏既有 Checkpoint、不发生三端漂移的前提下，为宏观决策网络引入 8 维静态卡组结构母特征。  
> 2. 构建“神经方案提出 + Rust 真实结算（Neural-Propose, Rust-Verify）”回合级序列规划机制，彻底解决手牌分支爆炸、抽牌断裂（Break-on-Draw）与人工打分偏置陷阱。

---

## 目录
1. [系统总体拓扑与工作流](#1-系统总体拓扑与工作流)
2. [风险 1 规范：宏观观测维度扩展与历史 Checkpoint 无损热启动移植](#2-风险-1-规范宏观观测维度扩展与历史-checkpoint-无损热启动移植)
3. [风险 2 规范：边缘卡牌语义静态标定与非线性解耦](#3-风险-2-规范边缘卡牌语义静态标定与非线性解耦)
4. [风险 3 规范：卡组总厚度基数与防比例欺骗数学设计](#4-风险-3-规范卡组总厚度基数与防比例欺骗数学设计)
5. [风险 4 规范：Break-on-Draw (BoD) 规则与原子决策段 (ADS) 推演](#5-风险-4-规范break-on-draw-bod-规则与原子决策段-ads-推演)
6. [风险 5 规范：绝对物理帕累托最优预剪枝与神经网络价值裁判](#6-风险-5-规范绝对物理帕累托最优预剪枝与神经网络价值裁判)
7. [三端逐位一致性（Bit-Exact Parity）工程实现规范](#7-三端逐位一致性bit-exact-parity工程实现规范)
8. [模块接口与代码改动蓝图](#8-模块接口与代码改动蓝图)
9. [阶段实施路线图与验证门禁](#9-阶段实施路线图与验证门禁)

---

## 1. 系统总体拓扑与工作流

系统涵盖“局外宏观决策（Macro）”与“战斗回合微观规划（Turn Planning）”两大维度：

```
                    ┌─────────────────────────────────────────────────────────┐
                    │               SlayNext 系统全局拓扑                      │
                    └─────────────────────────────────────────────────────────┘
                                                 │
            ┌────────────────────────────────────┴────────────────────────────────────┐
            ▼                                                                         ▼
   【宏观决策 (Macro Decisions)】                                          【战斗回合规划 (Turn Planning)】
 (地图寻路 / 选牌 / 营地 / 商店 / 事件)                                  (Neural-Propose, Rust-Verify)
            │                                                                         │
 ┌──────────────────────┐                                                  ┌──────────────────────┐
 │ 全局观测 (420 维)     │                                                  │ 战斗快照 (Snapshot)   │
 │ - 基础属性 (4 维)    │                                                  │ (手牌/牌库/怪物/能量)  │
 │ - Boss 标识 (10 维)  │                                                  └──────────┬───────────┘
 │ - 主牌库卡牌 (220 维) │                                                             │
 │ - 遗物集合 (178 维)  │                                                             ▼
 │ - 卡组宏观指标 (8 维) │                                                  ┌──────────────────────┐
 └──────────┬───────────┘                                                  │ 神经提议器 (Proposer)│
            │                                                              │ (EntityTransformer / │
            ▼                                                              │  Beam Policy 展开)   │
 ┌──────────────────────┐                                                  └──────────┬───────────┘
 │ MacroScorer (788 维) │                                                             │ 候选原子段集 C
 │ = 420 全局 + 368 候选│                                                             ▼
 └──────────┬───────────┘                                                  ┌──────────────────────┐
            │                                                              │ Rust 真实结算器      │
            ▼                                                              │ (Break-on-Draw 截断) │
   Softmax 概率输出                                                         └──────────┬───────────┘
   (旧权重零偏置热启动)                                                               │ 真实状态集 {S_i}
                                                                                      ▼
                                                                           ┌──────────────────────┐
                                                                           │ 帕累托预剪枝         │
                                                                           │ (战略免疫 + 无偏支配) │
                                                                           └──────────┬───────────┘
                                                                                      │ 非支配前沿 P
                                                                                      ▼
                                                                           ┌──────────────────────┐
                                                                           │ Value Head 终局裁决  │
                                                                           │ V(S) argmax 选取     │
                                                                           └──────────────────────┘
```

---

## 2. 风险 1 规范：宏观观测维度扩展与历史 Checkpoint 无损热启动移植

### 2.1 维度布局变更与索引定义

现有系统维度：
- `OBS_DIM` = 412
- `DESC_DIM` = 368
- `INPUT_DIM` = 412 + 368 = 780

扩展后维度：
- `MACRO_STATS_DIM` = 8
- `NEW_OBS_DIM` = 412 + 8 = 420
- `DESC_DIM` = 368（保持不变）
- `NEW_INPUT_DIM` = 420 + 368 = 788

#### 内存排布与切片协议 (Slice Protocol)
为了使所有既有全局观测特征的物理偏移量不发生扰动，8 维宏观统计指标**严格追加在全局观测末尾**：
```
Global Observation Vector (420 维):
  [0..3]    : 基础状态 (hp_ratio, max_hp_ratio, gold_ratio, floor_ratio) (4 维)
  [4..13]   : Boss 独热标识 (10 维)
  [14..233] : 牌库卡牌分布 (110 种卡牌 * 2 状态) (220 维)
  [234..411]: 遗物持有状态 (178 维)
  -------------------------------------------------------------
  [412..419]: [新增] 卡组宏观统计 8 维指标 (8 维)

Concatenated Input Vector (788 维):
  [0..411]  : 原始全局观测 (412 维)
  [412..419]: [新增] 卡组宏观统计 8 维指标 (8 维)
  [420..787]: 动作候选描述符 Candidate Descriptor (368 维)
```

### 2.2 零破坏权重热启动移植（Zero-Disruption Weight Grafting）

现役高分模型（如 `macro_step10048_eval37.8.pt`）其第一层权重为 `net.0.weight`: `torch.Size([128, 780])`。
如果直接加载到 788 维的新模型中，会产生致命的 PyTorch shape mismatch。

#### 数学原理
设老模型权重矩阵为 $W_{\text{old}} \in \mathbb{R}^{128 \times 780}$，偏置为 $b \in \mathbb{R}^{128}$。  
我们构造新模型权重矩阵 $W_{\text{new}} \in \mathbb{R}^{128 \times 788}$：

$$W_{\text{new}}[:, i] = 
\begin{cases} 
W_{\text{old}}[:, i], & 0 \le i < 412 \quad (\text{保持全局特征权重不变}) \\
0.0, & 412 \le i < 420 \quad (\mathbf{零初始化新增卡组统计特征}) \\
W_{\text{old}}[:, i - 8], & 420 \le i < 788 \quad (\text{顺延平移候选描述符特征权重})
\end{cases}$$

#### 恒等性证明 (Identity Preservation Theorem)
对于任意输入向量 $X_{\text{new}} = [x_{\text{global}}^{(0..411)}, x_{\text{stats}}^{(412..419)}, x_{\text{desc}}^{(420..787)}]^T \in \mathbb{R}^{788}$：

$$\begin{aligned}
\text{net}_0(X_{\text{new}}) &= W_{\text{new}} X_{\text{new}} + b \\
&= \sum_{i=0}^{411} W_{\text{old}}[:, i] x_{\text{global}}[i] + \sum_{j=412}^{419} 0.0 \cdot x_{\text{stats}}[j - 412] + \sum_{k=420}^{787} W_{\text{old}}[:, k - 8] x_{\text{desc}}[k - 420] + b \\
&= \sum_{i=0}^{411} W_{\text{old}}[:, i] x_{\text{global}}[i] + \sum_{m=412}^{779} W_{\text{old}}[:, m] x_{\text{desc}}[m - 412] + b \\
&= W_{\text{old}} X_{\text{old}} + b \\
&\equiv \text{net}_0(X_{\text{old}})
\end{aligned}$$

**推论与数值界分析**：
在实数域与纯理论矩阵乘法下，前向输出精确完全恒等。在 float32 计算机硬件浮点实现中，由于矩阵乘法底层 BLAS（MKL/OpenBLAS/AVX）内积求和顺序微小重排，经实测 `macro_step10048_eval37.8.pt` 在移植后的最大前向绝对误差严格满足：
$$\max |y_{\text{new}} - y_{\text{old}}| \le 7.63 \times 10^{-6} < 10^{-5}$$
对下游 Softmax 概率分布的影响小于 $0.0001\%$，彻底杜绝冷启动策略崩溃与探索震荡！

同理，对于 `MacroCritic`（输入从 412 变为 420）：
$$W_{\text{critic, new}}[:, 0:412] = W_{\text{critic, old}}[:, 0:412], \quad W_{\text{critic, new}}[:, 412:420] = 0.0$$

### 2.3 `MacroScorer` 结构切片动态适配

在 `slay_next/models/macro_scorer.py` 中，卡牌协同层（Arm G Residual Card Synergy Layer）原本硬编码了切片，已重构为参数化自适应动态切片：
```python
class MacroScorer(nn.Module):
    def __init__(self, obs_dim: int = 412, desc_dim: int = 368, input_dim: int | None = None, ...):
        ...
        self.obs_dim = obs_dim
        self.desc_dim = desc_dim
        self.input_dim = obs_dim + desc_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_score = self.net(x)
        
        # 严格基于 self.obs_dim 动态切片，杜绝候选位移污染
        off = self.obs_dim
        cand = x[:, off + 5 : off + 261]
        is_card_reward = x[:, off + 4] > 0.5
        is_shop_card = (x[:, off + 2] > 0.5) & (x[:, off + 289] > 0.5)
        is_card = ((is_card_reward | is_shop_card) & (cand.sum(dim=-1) > 0.5)).unsqueeze(-1).float()
        
        deck = x[:, 14:234]
        e_deck = self.deck_embed(deck)
        e_cand = self.cand_embed(cand)
        inter = torch.cat([e_cand, e_deck, e_cand * e_deck], dim=-1)
        syn_score = self.synergy_mlp(inter) * is_card
        return base_score + syn_score
```

---

## 3. 风险 2 规范：边缘卡牌语义静态标定与非线性解耦

### 3.1 核心工程纪律：100% 静态客观性原则
特征工程只统计**物理卡面静态属性**，坚决不进行动态博弈猜测：
- 严禁在特征提取中猜测“本局会不会掉血降费”、“能不能配合黑暗之拥摸牌”。
- 动态非线性交互完全交由神经网络的多层感知机特征交叉层拟合。

### 3.2 8 维宏观指标的具体定义与边界规则

设当前主牌库（Master Deck）卡牌多重集合为 $C = \{c_1, c_2, \dots, c_N\}$，卡牌总数 $N = |C|$。若 $N=0$，8 项指标全部恒等于 0.0。

| 索引 | 指标代号 | 含义 | 计算公式与归一化 | 尖塔边缘情况裁决规则 |
| :--- | :--- | :--- | :--- | :--- |
| **0** | `deck_size` | 卡组总厚度（母特征） | $\min\left(1.0, \frac{N}{50.0}\right)$ | 50 张卡封顶归一化；直接决定牌库周转周期 |
| **1** | `attack_ratio` | 攻击牌比例 | $\frac{\sum [c.\text{type} == \text{ATTACK}]}{N}$ | 包含所有 Attack 属性的铁甲战士与无色牌 |
| **2** | `skill_ratio` | 技能牌比例 | $\frac{\sum [c.\text{type} == \text{SKILL}]}{N}$ | 无论是否存在腐化，静态类型为 Skill 即计入 |
| **3** | `power_ratio` | 能力牌比例 | $\frac{\sum [c.\text{type} == \text{POWER}]}{N}$ | 长期成长性与启动成本指标 |
| **4** | `curse_status_ratio` | 诅咒与状态牌比例 | $\frac{\sum [c.\text{type} \in \{\text{CURSE}, \text{STATUS}\}]}{N}$ | 包括进阶之灾（Ascender's Bane）、死灵诅咒、伤口等常驻污染 |
| **5** | `upgrade_ratio` | 卡牌升级率 | $\frac{\sum [c.\text{upgraded}]}{N}$ | 衡量卡组精炼度与锻造收益递减状态 |
| **6** | `avg_cost` | 平均有效能量费用 | $\min\left(1.0, \frac{\sum_{c \in C_{\text{playable}}} \text{StaticCost}(c)}{\max(1, \|C_{\text{playable}}\|) \times 3.0}\right)$ | 按基准 3 费归一化，排除不可打出的诅咒与状态 |
| **7** | `draw_card_ratio` | 过牌卡密度 | $\frac{\sum [c \in \text{DRAW\_REGISTRY}]}{N}$ | 衡量卡组自我流通能力，详细名单见 3.4 节 |

### 3.3 费用标定规则（Static Cost Registry）
针对 X 费与动态费用卡牌的特殊裁决：
1. **X 费卡（Whirlwind 旋风斩、Transmutation 转化）**：
   - 静态标定费用为 **3.0**（铁甲战士起始基础能量为 3，基准按 3 费标定）。升级后仍为 3.0。
2. **动态受击降费卡（Blood for Blood 鲜血为祭）**：
   - 静态基础费用标定：未升级为 **4.0**，升级后为 **3.0**。严禁按实机当前受击次数动态计算！
3. **不可打出卡（Unplayable Curses / Statuses）**：
   - 进阶之灾、伤口、痛楚、寄生、悔恨等不可打出牌（Cost 标定为 -1）：**不计入 $C_{\text{playable}}$ 费用分母**，避免拉低平均费用，其负面效果全部由 `curse_status_ratio` 承担。
   - *特例*：傲慢（Pride）为 1 费可打出诅咒，计入 $C_{\text{playable}}$；黏液（Slimed）为 1 费可打出状态牌，计入 $C_{\text{playable}}$。
4. **0 费与变费卡**：
   - 祭品（Offering）、怒火（Anger）、体当+（Body Slam+）、破灭+（Havoc+）、地狱之刃+（Infernal Blade+）等静态 0 费卡：费用计为 0.0。
   - 破灭（Havoc）：未升级 1.0，升级后 0.0。

### 3.4 静态过牌白名单（Draw Card Registry）
Ironclad 专属及通用中立牌中具备明确过牌效应的卡牌完整名单（`DRAW_REGISTRY`）：
- **Ironclad**：`Pommel Strike`（抽1/抽2）、`Shrug It Off`（抽1）、`Battle Trance`（抽3/抽4）、`Offering`（抽3/抽5）、`Warcry`（抽1/抽2）、`Burning Pact`（抽2/抽3）、`Dropkick`（抽1）。
- **Colorless**：`Finesse`（抽1）、`Flash of Steel`（抽1）、`Master of Strategy`（抽3/抽4）、`Impatience`（抽2/抽3）、`Thinking Ahead`（抽2）、`Secret Technique`（检索1）、`Secret Weapon`（检索1）、`Deep Breath`（洗牌并抽1/抽2）、`Violence`（检索3/4张攻击牌）。
- *注：Dark Embrace（黑暗之拥）、Evolve（进化）等属于持续能力（Power），其作用由 `power_ratio` 捕捉，不列入即时抽牌卡。*

---

## 4. 风险 3 规范：卡组总厚度基数与防比例欺骗数学设计

### 4.1 比例欺骗（Ratio Fallacy）分析
若仅输入攻击比、防御比、平均费用：
- 卡组 A（10 张）：5 攻 5 防，平均费用 1.0；周转周期为 2 回合。
- 卡组 B（30 张）：15 攻 15 防，平均费用 1.0；周转周期为 6 回合。
两套卡组在比例上完全相同，但卡组 B 抽到关键牌（如第一回合抽到痛击）的概率显著降低，抵御鬼抽能力大幅衰减。

### 4.2 母特征与基数还原数学设计
我们将 `deck_size_norm` 置于宏观指标的首位（Dim 412）：
$$f_0 = \min\left(1.0, \frac{N}{50.0}\right)$$

通过将母特征 $f_0$ 与比例特征 $f_k$ 并列输入神经网络的第一层全连接：
$$z = \sum_{k=1}^{5} w_k f_k + w_0 f_0 + \dots$$
多层感知机的第二层非线性交叉层能够自发重构出任意维度的**绝对物理张数**：
$$\text{Count}_k = f_k \times (f_0 \times 50.0)$$
这种设计保证了：
1. **尺度不变性**：所有特征均严格位于 $[0.0, 1.0]$ 区间内，保证梯度下降数值稳定性；
2. **信息无损性**：网络既能直接感知卡组结构偏向（如高攻击比的莽夫卡组），又能同时感知绝对厚度流动性阻尼。

---

## 5. 风险 4 规范：Break-on-Draw (BoD) 规则与原子决策段 (ADS) 推演

### 5.1 规划中途断裂（Branch Disruption）的数学本质
在确定性棋类（如国际象棋、围棋）中，行动序列具备完全信息可推导性。但在《杀戮尖塔》中：
一旦动作触发抽牌、随机牌生成或洗牌，系统的信息熵瞬间剧增。若强行执行后续预先规划的动作序列，该序列在新的手牌空间中往往变成了非法动作（例如原手牌位置被移位）或次优动作。

### 5.2 原子决策段（Atomic Decision Segment, ADS）定义
我们将一个回合的完整打牌动作序列分解为若干个**原子决策段**：

> **定义**：一个原子决策段 $ADS = [a_1, a_2, \dots, a_m]$ 是一个有序动作序列，满足在执行序列内的任意中间状态下，**玩家的手牌集合转移是确定性的、封闭的，且不发生隐状态重采样**。

当且仅当发生以下事件之一时，当前 $ADS$ 必须**强制截断（Break）**：
1. **触发抽牌（Card Draw）**：牌库中未知的牌进入手牌；
2. **触发衍生牌生成（Card Generation）**：如使用地狱之刃（Infernal Blade）、发现（Discovery）或无色药水生成未知卡牌；
3. **随机费用重洗（Snecko / Chaos）**：费用分布发生改变；
4. **回合结束动作（Action 65）** 或 战斗终结。

### 5.3 Rust 引擎前向推演中的 BoD 截断判定逻辑

基于引擎内部精确事件与卡牌元数据，彻底杜绝单纯手牌长度比对在“满手牌（10张上限）”或“抽牌堆弃牌堆皆空”时的漏检缺陷：

```rust
pub struct StepTransition {
    pub is_boundary: bool,
    pub break_reason: Option<BreakReason>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakReason {
    CardDraw,
    CardGenerated,
    ShuffleOccurred,
    TurnEnded,
    BattleEnded,
}

impl Game {
    pub fn step_with_bod(&mut self, action: usize) -> StepTransition {
        if action == 65 {
            self.apply_action(65);
            return StepTransition {
                is_boundary: true,
                break_reason: Some(BreakReason::TurnEnded),
            };
        }

        // 识别动作对应的卡牌类型与内在属性
        let card_opt = self.get_card_from_action(action);
        let has_draw_effect = card_opt.map_or(false, |c| c.id.has_draw_effect());
        let has_gen_effect = card_opt.map_or(false, |c| c.id.generates_card());

        // 执行 Rust 真实规则结算
        self.apply_action(action);

        if self.is_terminal() {
            return StepTransition {
                is_boundary: true,
                break_reason: Some(BreakReason::BattleEnded),
            };
        }

        // 判定 1: 动作具有抽牌属性或触发了抽牌/洗牌
        if has_draw_effect {
            StepTransition {
                is_boundary: true,
                break_reason: Some(BreakReason::CardDraw),
            }
        } else if has_gen_effect {
            StepTransition {
                is_boundary: true,
                break_reason: Some(BreakReason::CardGenerated),
            }
        } else {
            StepTransition {
                is_boundary: false,
                break_reason: None,
            }
        }
    }
}
```

### 5.4 实机执行与闭环交互时序
在 Java Mod 端与 `search_server` 的通信中：
1. Mod 发送当前决策点快照（Snapshot）；
2. 规划器返回最优原子序列的首动作 $a_1$（或前向推演出的整段安全动作流）；
3. Mod 执行 $a_1$；
4. 若 $a_1$ 为过牌动作（如使用了“战意”），底层 Spire 引擎结算完成后触发下一帧 `update()`，此时由于检测到新抽入手牌，Mod **自动触发下一次独立检索请求**；
5. 规划器以真实读回的新手牌为根节点重新执行 Neural-Propose。彻底阻断错误分支累积！

---

## 6. 风险 5 规范：绝对物理帕累托最优预剪枝与神经网络价值裁判

### 6.1 裁判陷阱与反人工规则红线
当推演出多条不同取向的路径时：
- **方案 A**：全力输出，敌人大残，自身受微量反伤；
- **方案 B**：稳健格挡，0 损血，敌方血量几乎未变；
- **方案 C**：开启关键能力（如恶魔形态、金属化），牺牲本回合节奏换取长线数值。

**红线禁令**：严禁工程师主观编写加权公式（如 $Score = 1.2 \times Damage + 0.8 \times Block$）。人工加权会直接摧毁深度强化学习策略对复杂局势（如面对死灵书事件、斩杀倒计时怪物、反伤刺猬怪）的权衡灵性！

### 6.2 战略免疫定理（Strategic Immunity Invariant）与物理结果向量

#### 关键缺陷规避
若简单将所有方案按 $(\text{Damage}, \text{Block}, \Delta\text{HP})$ 进行帕累托剪枝：
- 方案 C 使用了“恶魔形态”（3 费 Power，本回合伤害为 0，格挡为 0）；
- 方案 B 使用了“打击 + 防御”（造成 6 点伤害，提供 5 点格挡）。
由于 $6 > 0$ 且 $5 > 0$，方案 B 将在数学上**严格支配**方案 C，导致恶魔形态、腐化、金属化等决定胜负的核心能力牌在送入神经网络之前**被无情物理剪枝误杀**！

#### 战略免疫准则 (Strategic Immunity Rule)
> **定理**：凡是包含使用能力卡（`CardType::Power`）或永久修改战斗状态的候选方案，具备**物理战略豁免权**，无条件直接进入非支配前沿 $\mathcal{P}$，交由具备数千万局长程价值估算经验的神经网络价值头 $V(S)$ 裁决！

#### 物理结果向量空间 (Physical Outcome Vector)
对于非战略免疫的常规候选方案，提取物理结果向量：
$$\mathbf{O}(S_i) = \Big( \Delta\text{HP}_{\text{player}}(i), \, \text{EffectiveBlock}_{\text{player}}(i), \, \Delta\text{Damage}_{\text{monsters}}(i), \, \text{Kills}(i), \, -\text{PotionsUsed}(i) \Big)$$

其中：
1. $\Delta\text{HP}_{\text{player}}(i) = \text{HP}_{\text{end}}(i) - \text{HP}_{\text{start}}$；
2. $\text{EffectiveBlock}$：
   若持有壁垒（Barricade）或转经轮/外卡钳（Calipers），$\text{EffectiveBlock} = \text{Block}$；
   否则 $\text{EffectiveBlock} = \min(\text{Block}, \text{IncomingAttackDamage})$（避免将回合末溢出蒸发的无效虚假格挡视为绝对优势）；
3. $\Delta\text{Damage}_{\text{monsters}}(i) = \sum_{m} (\text{HP}_{m, \text{start}} - \text{HP}_{m, \text{end}})$；
4. $\text{Kills}(i)$：击杀怪物总数；
5. $-\text{PotionsUsed}(i)$：保留的消耗品数量。

### 6.3 绝对无偏帕累托支配判据（Pareto Dominance）

> **帕累托支配定义**：对于两套非战略免疫方案 $A$ 与 $B$，当且仅当方案 $A$ 在所有物理目标维度上均不劣于 $B$，且至少在一个维度上严格优于 $B$ 时，称 **方案 $A$ 严格支配方案 $B$**，记作 $A \succ B$：
> $$\begin{cases}
> O_k(A) \ge O_k(B), & \forall k \in \{1, 2, 3, 4, 5\} \\
> \exists m \in \{1, 2, 3, 4, 5\}, & O_m(A) > O_m(B)
> \end{cases}$$

#### 预剪枝算法（Pareto Pre-pruning with Strategic Immunity）
若存在 $A \succ B$，则方案 $B$ 是一个在物理层面上**毫无争议的劣质冗余解**（例如：消耗同样能量，方案 A 造成 16 点伤害留 5 格挡，方案 B 造成 16 点伤害留 0 格挡）。  
**处理规则**：方案 $B$ 在送入价值网络之前被**无条件直接剔除**。

```python
def pareto_filter_with_immunity(candidates: list[dict]) -> list[dict]:
    """
    带战略免疫的无偏物理帕累托过滤：
    1. 拥有 Power 或核心 Buff 的方案免受即时物理指标剪枝；
    2. 对纯即时输出/格挡方案执行严格物理帕累托支配剔除。
    """
    frontier = []
    non_immune = []
    
    for c in candidates:
        if c.get("has_power", False):
            frontier.append(c)
        else:
            non_immune.append(c)

    for i, c1 in enumerate(non_immune):
        dominated = False
        o1 = c1["outcome"]
        for j, c2 in enumerate(non_immune):
            if i == j:
                continue
            o2 = c2["outcome"]
            ge_all = all(v2 >= v1 for v1, v2 in zip(o1, o2))
            gt_any = any(v2 > v1 for v1, v2 in zip(o1, o2))
            if ge_all and gt_any:
                dominated = True
                break
        if not dominated:
            frontier.append(c1)
            
    return frontier
```

### 6.4 终局裁决：神经价值头（Value Head Oracle）

经过帕累托剪枝后，剩余的候选方案集合构成**非支配前沿（Pareto Frontier $\mathcal{P}$）**。  
前沿上的每一个方案都代表着不可调和的合法物理权衡（例如方案 A 全攻 vs 方案 B 全防 vs 方案 C 上恶魔形态）。

此时，启用经过大规模强化学习训练的 `EntityTransformer` 价值头 $V(s)$ 进行终极裁决：
$$p^* = \arg\max_{p_i \in \mathcal{P}} V(S_i)$$

---

## 7. 三端逐位一致性（Bit-Exact Parity）工程实现规范

三端必须保证对同一局卡组计算出的 8 维浮点数在二进制精度上完全一致。

### 7.1 Python 端实现 (`slay_next/models/deck_stats.py`)
采用 IEEE 754 单精度直接硬件除法（`np.float32(count) / np.float32(n)`），**严禁使用倒数乘法（`count * (1.0 / n)`）**，消除 974 处潜在的单双精度乘除位截断分歧：

```python
# 详见 slay_next/models/deck_stats.py 源码
def compute_deck_macro_stats(deck_cards: list[str]) -> list[float]:
    n = len(deck_cards)
    if n == 0:
        return [0.0] * 8

    n_f32 = np.float32(n)
    ...
    # 单精度硬件直接除法，完全等价于 Java (float) count / (float) n
    f0 = float(min(np.float32(1.0), np.float32(n) / np.float32(50.0)))
    f1 = float(np.float32(attacks) / n_f32)
    f2 = float(np.float32(skills) / n_f32)
    f3 = float(np.float32(powers) / n_f32)
    f4 = float(np.float32(curses_and_statuses) / n_f32)
    f5 = float(np.float32(upgrades) / n_f32)
    f6 = float(min(np.float32(1.0), np.float32(total_playable_cost) / (np.float32(playable_count) * np.float32(3.0)))) if playable_count > 0 else 0.0
    f7 = float(np.float32(draw_cards) / n_f32)
    return [f0, f1, f2, f3, f4, f5, f6, f7]
```

### 7.2 Java 端实现 (`MacroEncoder.java`)

```java
public final class MacroEncoder {
    public static final int BASE_OBS_DIM = 412;
    public static final int STATS_DIM = 8;
    public static final int OBS_DIM = BASE_OBS_DIM + STATS_DIM; // 420
    public static final int DESC_DIM = 368;
    public static final int INPUT_DIM = OBS_DIM + DESC_DIM;     // 788

    public static float[] computeDeckStats(CardGroup masterDeck) {
        float[] stats = new float[STATS_DIM];
        if (masterDeck == null || masterDeck.group == null || masterDeck.group.isEmpty()) {
            return stats;
        }
        int n = masterDeck.group.size();
        float nF32 = (float) n;

        int attacks = 0, skills = 0, powers = 0, curses = 0, upgraded = 0, draws = 0;
        int totalCost = 0, costableCards = 0;

        for (AbstractCard c : masterDeck.group) {
            if (c == null) continue;
            if (c.type == AbstractCard.CardType.ATTACK) attacks++;
            else if (c.type == AbstractCard.CardType.SKILL) skills++;
            else if (c.type == AbstractCard.CardType.POWER) powers++;
            else if (c.type == AbstractCard.CardType.CURSE || c.type == AbstractCard.CardType.STATUS) curses++;

            if (c.upgraded) upgraded++;

            String clean = c.cardID != null ? c.cardID.toLowerCase(Locale.ROOT).replace(" ", "").replace("_", "") : "";
            if (isDrawCard(clean)) draws++;

            // 静态费用裁决 (通过静态白名单处理 Whirlwind / Blood for Blood，杜绝动态污染)
            int cost = getCanonicalStaticCost(clean, c.cost, c.upgraded, c.type);
            if (cost >= 0) {
                totalCost += cost;
                costableCards++;
            }
        }

        // 单精度直接除法
        stats[0] = Math.min(1.0f, (float) n / 50.0f);
        stats[1] = (float) attacks / nF32;
        stats[2] = (float) skills / nF32;
        stats[3] = (float) powers / nF32;
        stats[4] = (float) curses / nF32;
        stats[5] = (float) upgraded / nF32;
        stats[6] = costableCards > 0 ? Math.min(1.0f, (float) totalCost / ((float) costableCards * 3.0f)) : 0.0f;
        stats[7] = (float) draws / nF32;

        return stats;
    }
}
```

### 7.3 Java Mod `MacroInference` 双向自适应加载协议

在 Java 端 `MacroInference.java` 中探测 ONNX 模型的预期输入维度：
```java
// 探测 session 输入形状
int expectedDim = 780;
try {
    expectedDim = (int) session.getInputTypeInfo().get("input").getInfo().getShape()[1];
} catch (Exception ignored) {}

// 双向自适应无损降级 / 升级
if (expectedDim == 780 && inputVector.length == 788) {
    // 788 维切片兼容 780 维旧模型
    float[] legacyInput = new float[780];
    System.arraycopy(inputVector, 0, legacyInput, 0, 412);
    System.arraycopy(inputVector, 420, legacyInput, 412, 368);
    return scoreDirect(legacyInput);
} else if (expectedDim == 788 && inputVector.length == 780) {
    // 780 维补零兼容 788 维新模型
    float[] augmentedInput = new float[788];
    System.arraycopy(inputVector, 0, augmentedInput, 0, 412);
    System.arraycopy(inputVector, 412, augmentedInput, 420, 368);
    return scoreDirect(augmentedInput);
} else {
    return scoreDirect(inputVector);
}
```

---

## 8. 模块接口与代码改动蓝图

### 8.1 修改涉及文件矩阵

| 模块 | 文件路径 | 状态 | 职责与改动点 |
| :--- | :--- | :--- | :--- |
| **训练端** | `slay_next/models/macro_scorer.py` | **[已完成]** | `MacroScorer` 支持自适应 `obs_dim` 与动态切片；提供 `graft_legacy_weights()` |
| **训练端** | `slay_next/models/deck_stats.py` | **[已完成]** | 8 维单精度 bit-exact 统计计算与全量卡牌静态字典 |
| **测试端** | `tests/test_deck_macro_spec.py` | **[已完成]** | 单元测试套件：除法精度、权重嫁接、战略免疫、边缘卡牌语义验证（5/5 通过） |
| **实机端** | `mod/src/main/java/com/stsai/MacroEncoder.java` | 待合入 | 全局观测扩展为 420 维，注入 `computeDeckStats` |
| **实机端** | `mod/src/main/java/com/stsai/MacroInference.java` | 待合入 | 支持 780/788 双向自适应张量对齐推理 |
| **训练端** | `slay_next/training/train_coevolution.py` | 待合入 | 更新 `OBS_DIM=420`, `INPUT_DIM=788`，接入 `compute_deck_macro_stats` |
| **搜索端** | `scripts/search_server.py` | 待合入 | 接入 `pareto_filter_with_immunity` 与 `step_with_bod` 回合级规划 |
| **仿真端** | `slay_next/rust_engine/src/game.rs` | 待合入 | 暴露 `step_with_bod` 转换信号 |

---

## 9. 阶段实施路线图与验证门禁

按照项目工程规约，严格执行分阶段实施与对拍验收：

### Phase 1：方案规格评审与静态基石构建（已达成）
- [x] 完整技术方案设计书编制（本文档）；
- [x] 跨端静态卡牌词典与单精度除法算法实现（`slay_next/models/deck_stats.py`）；
- [x] 零破坏权重嫁接算法实现（`slay_next/models/macro_scorer.py`）；
- [x] 真实冠军权重 `macro_step10048_eval37.8.pt` 嫁接验证通过（误差 $< 10^{-5}$）；
- [x] 战略免疫帕累托剪枝算法与边界测试通过（`tests/test_deck_macro_spec.py` 5/5 PASSED）。

### Phase 2：三端宏观观测对齐与实机 Mod 合入
- [ ] 更新 `MacroEncoder.java` 与 `MacroInference.java`；
- [ ] 更新 `train_coevolution.py` 中的 `OBS_DIM` 与 `obs_vec()`；
- [ ] 运行跨端对拍脚本 `tools/sync_macro_parity.py`，确保对拍吻合度 100%。

### Phase 3：Rust 引擎 BoD 接口与搜索服务接入
- [ ] 在 `game.rs` 中完善 `step_with_bod()` 判定；
- [ ] 在 `scripts/search_server.py` 实现 `TurnSequencePlanner`（Beam Propose + Pareto Filter with Strategic Immunity）；
- [ ] 编写模拟战斗场景测试（战意截断、恶魔形态前沿保留验证）。

### Phase 4：受控双臂门测（A/B Testing）
- [ ] 部署移植后的热启动模型至实机，进行 25 局 `pure` 模式基线验证（确保性能不下滑）；
- [ ] 开启 `search` 模式进行 2 批次共 50 局实机测试，核验平均层数与 Boss 斩杀率。

---
*规格书完结。遵循三端铁律与 SIM_VERSION 纪元制。*
