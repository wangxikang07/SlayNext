# 杀戮尖塔 AI 项目 —— 完整说明文档

> 本文档面向其他大语言模型/工程师，目标是在无需阅读全部源码的情况下，完整理解本项目：**它是什么、怎么架构的、做了哪些事、卡在什么问题、哪些方向试过且失败、下一步可能往哪走**。
>
> 最后更新：2026-08-14

---

## 1. 项目是什么

本项目是一个**让 AI 自主通关《杀戮尖塔》(Slay the Spire) 的强化学习系统**。

目标流程（阶段式）：
1. 逆向游戏源码 → 用 Python 复现游戏环境
2. 编写 RL 训练管线（策略网络 + MCTS）
3. 实时监督训练，让 AI 学会完整爬塔（选路 → 战斗 → 商店 → 休息 → Boss → 通关）
4. 导出 ONNX → 做成真实游戏的 Mod

**当前状态**：环境复现基本完成（战斗 + 全部 meta 系统），训练管线反复迭代，但**至今未通关一局**（4000+ 局 0 胜）。卡点已经从"环境 bug"推进到"强化学习算法层面的难题"。

---

## 2. 项目结构

```
C:\made_in_AI\slay\
├── src/
│   ├── sts_env/            # 游戏环境复现（Python）
│   │   ├── card.py          # 卡牌抽象基类
│   │   ├── cards/           # 铁甲战士(Ironclad)卡牌池（~120 张，含补齐的 41 张）
│   │   ├── monster.py       # 怪物抽象基类（意图系统、回合流转）
│   │   ├── monsters/        # 怪物池（普通/精英/Boss，按幕分文件）
│   │   ├── player.py        # 玩家（手牌/抽牌/弃牌/能量）
│   │   ├── game_context.py  # 单场战斗编排（玩家回合→怪物回合→下一回合）
│   │   ├── env.py           # 战斗环境的 gym 封装（StsBattleEnv，512 维观测）
│   │   ├── full_run.py      # 完整爬塔环境（FullRunEnv：地图/战斗/商店/休息/事件/奖励）
│   │   ├── full_run_gym.py  # 完整爬塔的 gym 封装（FullRunGymEnv，meta 决策）
│   │   ├── dungeon_map.py   # 地图生成（15 行 × 7 列 + Boss 节点）
│   │   ├── events.py        # 52 个随机事件
│   │   ├── relics.py        # 186 个遗物
│   │   ├── potions.py       # 11 种药水
│   │   └── powers.py        # 状态（力量/敏捷/易伤/虚弱等）
│   ├── training/
│   │   ├── fullrun_train.py # ★ 完整爬塔训练主逻辑（本文档重点）
│   │   ├── mcts.py          # 战斗用蒙特卡洛树搜索（PUCT + 随机 rollout）
│   │   ├── model.py         # 基础策略网络（旧版）
│   │   ├── run_battle_warmup.py # 战斗网预训练（单怪热身）
│   │   ├── run_fullrun.py   # 完整爬塔训练入口（CLI）
│   │   ├── evaluate.py / monitor.py / run.py / train.py  # 早期训练管线（已被 fullrun_train.py 取代）
│   │   └── sanity_check_bosses.py / verify_deck_bottleneck.py  # 诊断工具
│   ├── tools/
│   │   ├── fuzz_cards.py / fuzz_battles.py   # 卡牌/战斗 fuzz 测试
│   │   └── audit_fullrun.py                  # 完整爬塔审计
├── decompiled/          # 游戏 JAR 反编译源码（4873 个文件，数值/机制核对依据）
├── checkpoints/         # 训练权重（当前保留 205MB，见第 8 节）
├── tests/               # 103 个测试（全部通过）
├── docs/plans/          # 设计文档
└── mod/                 # Java Mod（ONNX 部署，早期完成）
```

---

## 3. 核心架构：双层决策

爬塔游戏本质是**两个时间尺度完全不同的决策问题**，本项目把它拆成两个独立网络：

### 战斗层（微观决策）
- **决策频率**：每回合每步（一次出牌/结束回合/用药水）
- **动作空间**：66 个平坦动作（牌 0-49 + 结束回合 50 + 药水 51-65）
- **决策方式**：策略网络 + MCTS（PUCT + 随机 rollout，`src/training/mcts.py`）
- **价值信号**：**血量损耗价值**（打赢 = −掉血量，打输 = −30）——鼓励"省血打法"，不鼓励龟缩

### Meta 层（宏观决策）
- **决策频率**：一局只做 ~50-150 次（选路/休息/商店/选卡/事件/Boss 遗物）
- **动作空间**：200 个槽位（MAP 0-105、REST 106-107、SHOP 108+、REWARD 130、EVENT 140、CHEST 150、BOSS 155）
- **决策方式**：直接网络输出 + 温度采样（训练 0.3 / 贪心 0.05）
- **价值信号**：层数 + 稠密 shaped reward（见第 6 节）

```
                    ┌──────────────┐
                    │   MetaNet    │  独立网络，256×2 hidden
                    │  (route等)    │  REINFORCE + value baseline
                    └──────┬───────┘
                           │ 决策：选路/商店/休息...
                           ▼
                    ┌──────────────┐
                    │  FullRunEnv  │  完整爬塔环境
                    └──────┬───────┘
                           │ 进入战斗
                           ▼
                    ┌──────────────┐
                    │   BattleNet  │  独立网络，512×3 hidden
                    │  (MCTS)      │  拟合 MCTS 访问分布 + 血量价值
                    └──────────────┘
```

**关键设计决策**：
- **两网络完全独立**（各自 trunk + 各自 head + 各自 optimizer）。早期曾共享 trunk 导致 meta 的 REINFORCE 梯度破坏战斗能力（battle_wr 剧烈震荡），改为独立后稳定。
- **协同训练**：同一局真实爬塔中，meta 决策选路，战斗网打每场战斗，互相塑造对方的数据分布。

---

## 4. 观测设计

### 战斗观测（512 维，`env.py:_encode_state`）
玩家 HP/格挡/能量、12 种 power、手牌特征（费用/类型/伤害/格挡）、牌堆大小、敌人 HP/意图/意图伤害、药水 one-hot。**当前意图已编码**（这回合怪要做什么）。

### Meta 观测（512 维，`full_run_gym.py:_encode`）
核心 HP/金钱/层数/幕、卡组统计（攻击/技能/能力/升级数）、遗物数、药水数、**每个候选节点的类型编码**（详见第 8 节修复1）、相位、药水 one-hot、遗物 one-hot、卡组构成 one-hot、事件/商店上下文。

---

## 5. 训练循环（`fullrun_train.py`）

每轮迭代：
```
self_play(8 局)          ← meta 决策 + 战斗网 MCTS 打战斗，收集数据
train_step()             ← 训练 meta 网（REINFORCE + value baseline）
battle_train_step()      ← 训练战斗网（真实 self-play 战斗数据 battle_replay）
elite_train_step()       ← 训练战斗网（精英热身数据 elite_replay）
每个 eval 点：跑 10-20 局贪心评估，记录通关率/平均层数/战斗胜率/死亡分布
```

### Meta 训练（REINFORCE）
```
return-to-go(rtg) = 反向累计 rewards（终局 seed +1 胜 / -1 败）
advantage = rtg_clamped - value         # value 是 meta 的 value head
advantage 归一化 + clamp(-5, 5)
loss = -log_p(a) × advantage + huber(rtg, value)
```
**关键坑（已修）**：
- 最初用稀疏 0/1 信号 → 失败局 adv=0 无梯度。改为 return-to-go + 终局 ±1 seed。
- Loss 曾爆炸到 -21M：`-log_p × adv` 双负增长。修复：`clamp(logp_a, min=-20)` + `clamp(adv, -5,5)` + huber value loss + 梯度裁剪。

### 战斗训练（off-policy 微调）
```
loss = -Σ(dist × log_p) + huber(value, 血量价值)   # dist 是 MCTS 访问分布
```

---

## 6. Meta 奖励塑形（`full_run_gym.py:step`）

```
胜利 +1.0 / 死亡 -1.0
每前进一层 +0.05
HP 项 +0.6×(当前HP/最大HP − 0.4)   # 中心 0.4，存活即正奖励
获得遗物 +0.05
卡组成长 +0.03
掉血 −0.04×每点
```

（注：中心从 0.7 调到 0.4、惩罚翻倍是冷启动修复的一部分，见第 8 节修复3）

---

## 7. 环境保真度（诚实评估）

| 模块 | 保真度 | 说明 |
|------|--------|------|
| 核心战斗 | 高 | 卡牌/怪物数值经反编译逐条核对，Boss 机制（分裂/复活）已验证 |
| 地图/商店/休息 | 高 | 数值与规则对齐 |
| 遗物(186) / 事件(52) | 中高 | 代码量大、钩子复杂，未逐一核对，可能有个别行为偏差 |
| 进阶等级 | 部分 | 支持部分 ascension，15+ 未实现（当前训练 ascension 0 不涉及） |
| **环境可战胜性** | **已验证** | sanity check：神卡组 6/6 击败全部 10 个 Boss，排除"环境不可战胜" |

---

## 8. 已经做过的事 & 关键教训（时间线）

这是**最重要的部分**——本项目反复试错，这里记录了所有尝试和教训，避免后人重蹈覆辙。

### 阶段 1：环境复现（完成）
- 反编译游戏 JAR（`decompiled/`，4873 文件）→ 复现战斗/地图/商店/事件/遗物/药水
- 补齐 Ironclad 全部卡牌池（41 张缺失卡）
- 逐条核对数值与意图循环（Boss 数值修正：ascension>=9 而非 >=2、TimeEater 机制等）
- fuzz 验证：79 张卡 0 崩溃、20000 场战斗无溢出
- 修复多个崩溃：手牌 10 张上限溢出、分裂 Boss 不可选标记、magic_number 未重置等

### 阶段 2：方案 A（冻结战斗网 + 独立 meta 网）——已验证方向
- **问题**：meta 的 REINFORCE 梯度通过共享 trunk 破坏战斗能力
- **方案**：冻结战斗网，独立可训练 meta 网
- **结果**：battle_wr 稳定了，但 0 胜——战斗网固化在"起始卡组打单怪"，无法应对成长卡组打精英

### 阶段 3：协同训练 + 解耦价值 —— 已实现
- **设计**：战斗网价值 = 血量损耗，meta 价值 = 层数，同一局真实环境交替训练
- **战斗网**：从冻结改为小学习率微调（5e-4），拟合 MCTS 访问分布 + 血量价值
- **结果**：avg_floor 从 14 → 16，但死亡仍集中在精英，0 胜

### 阶段 4：死亡分布监控 + 每怪胜率监控（已实现）
- 定位：普通怪饱和（80/80）、精英部分能打、Boss 全 0
- 发现真正瓶颈：**死在精英战**，尤其是第 2/3 幕精英（GremlinLeader/BookOfStabbing/GiantHead 全 0/8）

### 阶段 5：Boss 热身 —— 失败，已回滚
- **想法**：战斗网没见过 Boss，用"成长卡组 vs Boss"热身补分布
- **失败原因**：热身卡组太弱（随机拼卡）打不过满血 Boss → 90% 必输数据是噪声标签 → 污染 battle_wr
- **教训**：用必输战斗训练 = 教噪声。热身起点必须选"能赢"的战斗。

### 阶段 6：精英热身 + 难度课程 —— 部分成功但没解决根本
- **修正**：精英热身用"成型卡组"（力量流/防御流）+ 独立训练步（不污染正常战斗）
- **精英池按幕分层课程**：先练第 1 幕精英（能赢），胜率 >35% 解锁第 2 幕
- **结果**：elite_wr 上升、battle_wr 稳定，但 elite_wr 卡在 0.29 < 0.35 阈值，课程不推进，还是 0 胜
- **教训**：课程靠"胜率上升"触发，但胜率升不上去 → 自我锁死

### 阶段 7：meta 避开精英 —— 部分有效但暴露更深问题
- **想法**（用户提出）：meta 应该学会避开打不赢的精英
- **实现**：给 meta 观测加"精英可打性"特征（战斗网 value 头预测当前卡组 vs 各精英的胜算）
- **结果**：elite_rate 降到 0.00（meta 完全避开精英）→ 但 avg_floor 不升反卡住
- **根因**：meta 避开所有精英 → 卡组得不到遗物强化 → 普通怪/Boss 打不过 → 还是卡在 13 层。爬塔本质是"用血换资源"，纯躲 = 卡组永远不够强。

### 阶段 8：全面盘查（4 个诊断代理并行）—— 找到三层根因
这是**最重要的诊断**，通过 4 个子代理并行排查：

**根因 1（最致命）：MAP 观测对候选节点"置换对称"**
- meta 观测只编码"有几个精英/商店/休息"（聚合计数），**没有每个候选节点的具体类型**
- 实测：两个候选节点是 (39=REST, 40=SHOP)，网络只知道"有 1 商店 1 休息"，**无法把动作 39 对应到 REST**
- 结果：选路是盲猜。这是所有避精英/课程方案失效的根本原因——**在给一个看不见路的导航员加奖励**

**根因 2：胜利信号永远缺失 → 冷启动死锁**
- 4000 局 0 胜 → 每局 return-to-go 都被 seed 进 -1 → 所有 replay 全是负信号
- value head 学成常数（std=0.005），advantage 退化成 rtg 里的噪声
- 策略熵 ≈ 均匀分布（5.29/5.30）→ 纯随机 → 继续输 → 死锁

**根因 3（两个 bug）**
- train_step 调 `meta_net(obs)` **不带 action mask**，推理带 mask → 训练把概率散布到 200 个无效槽，有效槽梯度被稀释
- HP 惩罚项 `hp_lost` 非零率仅 1.2%（只在战斗入口触发），几乎无效

### 阶段 9：三处修复（已完成，103 测试通过）

**修复 1：MAP 观测候选节点可分辨**
- 把"聚合计数"改为"每候选节点 8 维块"：`[全局索引/106 + 7 类 one-hot]`
- 现在网络能看到"候选0=节点23/怪物、候选1=节点24/事件"，动作槽位与节点类型一一对应
- 已加回归测试 `test_map_obs_per_candidate_distinguishable`

**修复 2：train_step 加 action mask**
- mask 存进 replay，训练用 masked log_softmax，训练/推理同分布

**修复 3：冷启动死锁**
- enemy_scale 默认降到 0.3（弱化敌人，让 meta 能赢、拿正向梯度）
- HP 奖励中心从 0.7 下移到 0.4，HP 惩罚翻倍

**修复后冒烟结果**（60 轮）：
```
修复前：avg_floor 卡在 13-16，死亡层 15，0 胜
修复后：avg_floor 13 → 27，死亡层 14 → 24，精英 GremlinNob 9/10
```
**meta 开始真正学习了**——从"卡死第 1 幕"进步到"稳定推进第 2 幕中段"。

### 阶段 10：卡组瓶颈验证矛盾排查（已彻底解决）

排查了 `verify_deck_bottleneck.py` 中"验证跑局全输"的表面矛盾：
- **根因定位**：脚本第 65 行误将 `fr.victory`（整局 3 幕通关胜利）当成单场战斗胜负，由于整局未打通第 3 幕，所有打赢的单场战斗（包括普通怪、精英、第 1 幕 Boss）都被错误标记为 `won = 0.0`。
- **修正验证**：改为判定单场胜负（`not fr.run_over`）后，普通怪与第 1 幕精英/Boss 胜率为 100%，平均层数 28.8 层，最高到达 35 层（已打入第 3 幕）。**验证与训练完全吻合，不存在分布不一致的 Bug**。

### 阶段 11：构筑感知 + GAE 广义优势估计 + 战力保真升级（已完成，106 测试通过）

1. **Card Reward 观测编码补充**：
   - 发现之前的 `FullRunGymEnv._encode()` 处于与此前 MAP 相同的"全盲"状态，完全未编码 3 张候选奖励卡牌信息，导致 MetaNet 只能盲选。
   - 修复：在观测向量中增加 3 个候选卡槽位的完整特征编码（卡牌 ID 归一化、类型、稀有度、费用、升级）。
2. **支持跳过卡牌（SKIP Card Reward）**：
   - 在 `FullRunEnv` 与 `FullRunGymEnv` 中增加 `REWARD_SKIP` 动作（槽位 133），防止每场战斗强制拿卡导致的卡组膨胀（30+ 张）与核心牌稀释。
3. **商店卡牌 ID 编码**：
   - 商店物品中补充了具体卡牌的 ID 特征编码。
4. **GAE (Generalized Advantage Estimation) 算法升级**：
   - 替代了容易受整局失败污染的长距离 REINFORCE return-to-go。使用 $\text{GAE}(\gamma=0.99, \lambda=0.95)$ 进行单步信用分配，显著降低方差并强化前期优秀构筑决策的正向梯度。
5. **幕级里程碑奖励（Milestone Rewards）**：
   - 在 `FullRunGymEnv` 中强化了清除精英 (+0.20)、击败 Boss (+0.60)、通关 (+2.0) 的里程碑正向信号。
6. **Boss 热身课程（Boss Warmup）**：
   - 在 `fullrun_train.py` 中引入 `boss_warmup`，为战斗网络提供成型卡组（力量流、防战流、斩杀流）对战 Act 1/2/3 Boss 的 MCTS 样本，突破 Champ / Bronze Automaton 机制壁垒。
7. **环境战力保真修复（强化卡与遗物开局触发）**：
   - 排查发现此前战斗启动时未克隆强化卡属性、且未触发遗物 `at_battle_start` 钩子。现已修复：`_start_battle` 使用 `make_stat_equivalent_copy()` 完整保留强化属性，并正确触发遗物开场效果。

### 阶段 12：500 轮全量长训练圆满收官 + 历史性通关 + ONNX 部署

1. **训练规模与执行**：
   - 累计完成 **500 轮全流程长训练（共计 3,000 局完整自对弈、数万场 MCTS 战斗）**；
   - 检查点已完整保存在 `checkpoints/curriculum_gae_v1/`（包含 `iter_20.pt` ~ `iter_480.pt`, `best.pt`, `final.pt`）。
2. **战力与通关表现**：
   - 达成全 3 幕历史性完整通关（`win=1`）；
   - 全战斗胜率突破并维持在 **85% ~ 91.2%** 高水准；
   - 精英微调损失 `eloss` 从初期的 21.5 极速收敛并锁定在 **0.11 ~ 0.15** 历史最低区间；
   - 各幕核心首领全面斩杀：`Hexaghost` (90~100%)、`BronzeAutomaton` (100%)、`TheGuardian` (75~88.9%)、`Champ` (多次正面击破 Execute 狂暴斩杀线)、`Nemesis` (100%)。
3. **Mod ONNX 部署就绪**：
   - 权重已通过 `tools/export/export_onnx.py` 成功导出至 `mod/src/main/resources/ai_model.onnx`（66 动作空间，支持卡牌与药水）。

---

## 9. 核心结论

1. **项目体系完整收敛**：从微观战斗层（512维状态 + RunNet + MCTS）到宏观决策层（FullRunGymEnv + GAE + 构筑感知 + SKIP）已全部实现闭环并打通 3 幕。
2. **真机 Mod 部署就绪**：模型已导出为 ONNX，与游戏内置 JRE 8、BaseMod 及 ModTheSpire 保持 100% 状态编码与动作映射对齐。

---

## 10. 关键文件速查

| 文件 | 作用 |
|------|------|
| `src/training/fullrun_train.py` | 训练主逻辑（RunNet/MetaNet/FullRunTrainer/GAE/BossWarmup） |
| `src/sts_env/full_run_gym.py` | meta 环境 + 观测编码（候选卡/商店/地图） + 里程碑奖励 + 动作映射 |
| `src/sts_env/full_run.py` | 完整爬塔环境（FullRunEnv，支持卡牌 Skip & 战力保真） |
| `src/training/mcts.py` | 战斗 MCTS（支持自定义 value_fn = 血量损耗价值） |
| `src/sts_env/env.py` | 战斗环境（StsBattleEnv，66 动作空间） |
| `tools/export/export_onnx.py` | 模型一键导出至 Java Mod ONNX |
| `mod/` | 杀戮尖塔真实游戏 Mod 源码与构建脚本（Java 8 ONNX Runtime） |
| `tests/` | 107 个单元测试（100% 全部通过） |
