# SlayNext 项目交接文档（LLM Handover）

> 写于 2026-09-04。目的：让接手的 LLM/开发者在**不读历史会话**的情况下，完整理解项目结构、
> 已建立的工程纪律、最近一轮（fidelity13→14 纪元 + 幽灵休息 + Guardian 专项 + 药水动作空间）
> 的全部改动、踩过的坑、以及当前待办工单的精确状态。
> 权威补充材料：`SLAY_AI_MASTER_HANDOVER_GUIDE.md`（根目录，更早的总纲）、`docs/plans/search_pilot.md`（搜索试点立项书）。

---

## 1. 项目是什么

**SlayNext**：杀戮尖塔（Slay the Spire）的 AI 玩家。目标是让 AI 在**真实游戏客户端**里打通全流程。
技术路线 = 仿真自博弈训练 + 实机部署验证闭环：

```
Rust 仿真引擎 (460维观测/66动作)          Java Mod (实机执行层)
        │  pyo3 → sts_rust_engine.pyd            │  ONNX Runtime
        ▼                                        ▼
Python PPO 训练管线 ──导出ONNX──► ai_model.onnx ──打包──► stsai-mod.jar ──► 5个并行游戏实例实机门测
        ▲                                        │
        └────── 保真度闭环：注入对拍/遥测/挖掘 ◄────┘
```

三端铁律：**训练仿真、实机编码、实机决策三者的观测/动作语义必须逐位一致**。
所有实机问题的排查都归结为：找到三端中哪一端偏离了另外两端。

## 2. 目录结构与关键文件

```
c:\made_in_AI\slay\
├── slay_next\rust_engine\src\       # Rust 仿真引擎（保真度的"仿真端"）
│   ├── lib.rs                       #   SIM_VERSION 编译期常量（归因对照开关，见 §5.2）
│   ├── monster.rs                   #   全部怪物走子状态机 + encode_monster_buffs（buff旗标区）
│   ├── game.rs                      #   战斗主循环/意图执行钩子/怪物回合/encode_state
│   ├── card.rs                      #   CardId 枚举（只增不改铁律）+ Card.cost_override + eff_cost()
│   ├── sync.rs                      #   实机状态注入（parse_intent/apply_monster_powers/清零守卫）
│   ├── player.rs                    #   encode_deck_stats（牌组统计口径）
│   ├── mcts.rs                      #   RustMCTS 教师 + greedy_pick  rollout
│   └── py_binding.rs                #   pyo3 绑定（RustBattleEnv/RustFullRunEnv/sync_battle_*）
├── slay_next\training\train_long_run.py   # 训练主管线（~1950行，一切训练语义在此）
├── mod\src\main\java\com\stsai\     # Java mod（实机执行层）
│   ├── AIBattleController.java      #   战斗驱动：全动作argmax(V7)/篝火直驱/幽灵休息修复/遥测钩子
│   ├── StateEncoder.java            #   实机观测编码（460维，必须与引擎encode_state逐位一致）
│   ├── ObsDumper.java               #   决策点转储（obs+mask+logits+实况快照，注入对拍的语料源）
│   ├── TelemetryLogger.java         #   预测-实测遥测（charter §6，本轮新建）
│   └── ONNXInference.java / EventOutcomeModel.java / ...
├── scripts\
│   ├── real_gate.py                 # 实机门测（25局×2批规约、BASELINE、PASS/FAIL判定、历史档案）
│   ├── parallel_real_run.py         # 5并行游戏实例驱动（STSAI_OBSDUMP/STSAI_TELEMETRY 环境变量转发）
│   ├── deploy_model.py              # 唯一正规部署入口（原子部署+buildinfo身份+onnx_sha溯源）
│   ├── launch_fidelity14_locked.ps1 # 纪元锁定启动器（带 train.lock 防双开）
│   └── launch_attribution_arm.ps1   # 双臂归因对照启动器
├── tools\
│   ├── sync_parity_real.py          # 注入对拍：实机转储→引擎重编码→逐位比对（保真度金标准）
│   ├── monster_move_regression.py   # 挖掘序列回归：实机意图序列 vs 引擎采样分布
│   ├── mine_act23_sequences.py      # Act2/3 怪物序列挖掘（本轮新建）
│   ├── telemetry_workorders.py      # 遥测工单查看器（本轮新建）
│   └── test_guardian_midturn.py     # Guardian V2 行为单测（本轮新建）
├── checkpoints\slaynext_fidelity14\ # 当前纪元检查点（best=iter 7250）
├── logs\real_gate_history.json      # 门测历史档案（每条含 mode/build_tag/onnx_sha）
├── _sts_instances\p1..p5\           # 5个游戏实例（obsdump.jsonl/telemetry.jsonl/stdout.log）
├── decompiled\                      # 反编译的游戏源码（一切保真定罪的地面真值）
└── docs\plans\search_pilot.md       # 搜索试点立项书（退出标准/遥测格式/同步协议已写死）
```

**pyd 六副本纪律**：引擎编译产物必须同步到全部 6 个位置，否则旧副本遮蔽新构建（历史事故）：
`sts_rust_engine.pyd`（根）、`.venv\Lib\site-packages\sts_rust_engine.pyd`、
`.venv\Lib\site-packages\sts_rust_engine\sts_rust_engine.pyd`、`slay_next\rust_engine\`、
`slay_next\`、`slay_next\training\`。（训练进程运行中会锁定部分副本——容忍滞后，运行进程自洽。）

## 3. 核心工程纪律（违反过都出过事故，全部是血的教训）

### 3.1 SIM_VERSION 纪元制
仿真规则任何变更 = 新纪元 = bump `SIM_VERSION`（Python 标签 + Rust `lib.rs` 常量双处）。
跨纪元指标不可比。续训自动触发：跨纪元警告、新鲜优化器、导出闸归零、BC 锚点重置（纪元绝对制，
**不要手动传 --epoch-start-iter**）。当前值：`fidelity14-2026-09-01`。

### 3.2 归因双臂对照（本轮建立，已入记忆）
仿真规则修复**入训前**必须过受控对照：Rust `SIM_VERSION` 常量做编译期规则门
（旧常量=控制臂二进制，新常量=治疗臂二进制），两臂从**同一冻结检查点**、同配方、同评估种子
各跑 150 代，逐评估点对比。判决规则预先写死：治疗臂不差于控制臂（噪声带内）→ 定罪成立。
本轮实测：Healer/Centurion 修复判**中性**（AvgFloor 24.83 vs 24.57）→ 放行 fidelity14。
**待办：Guardian V1-V6 也是仿真规则变更，下次开训前必须再跑一次双臂对照。**

### 3.3 实机门测规约（real_gate.py 头部注释为权威）
- 每批 25-30 局，**终判用两批取均值**（单批噪声 ±2 层，本轮实测同 build 两批 17.36/13.04）；
- PASS 条件：avg_floor ≥ baseline−0.5 且 boss_reach ≥ baseline−0.05；
- 每条历史记录 mode（pure|search）+ build_tag + onnx_sha（趋势线跨搜索引入不断裂）;
- **测量先于判断**：门统计字段坏掉（曾恒 0）必须先修再谈结论。
- 当前 BASELINE（real_gate.py 内）：`ghost-rest-fix1-2x25 {avg 16.24, boss 0.74, act1 0.22, max 33}`。

### 3.4 身份自证
每条实机转储/遥测记录嵌入 jar 的 `buildinfo.properties`（build.tag + timestamp）。
门测读**部署位置**的 jar 身份入档。**陷阱**：`mod\build_mod.ps1` 会自动部署但**不刷新 buildinfo**
——本轮曾因此部署了"内容是新的、身份是旧的"jar。正规部署一律走 `deploy_model.py --tag X`。

### 3.5 CardId 枚举只增不改
新卡追加到枚举末尾（`Unknown` 之前），保持全体 id 逐位不变；同步改 Java `StateEncoder.cards[]`
镜像表 + `UNKNOWN_CARD_ID`（当前 368）。

### 3.6 决策日志不许静默吞异常
历史事故：篝火价值推断异常被吞 → vRest==vSmith==-1e9 → 恒休息 → 45 局 0 升级被误判为模型问题。

## 4. 训练管线要点（train_long_run.py）

- **算法**：PPO + MCTS 教师蒸馏（KL 到访问分布，top-k+√温度+8%均匀混合）+ BC 辅助锚（对 MCTS argmax 的 CE，梯度不依赖重要性比，防吸收态崩溃）+ 净值伤害塑形 + vwin 头 + draft 对比损失。
- **BC 退火（纪元绝对制）**：`prog = min(1,(it−锚−1)/1000)`，`bc_w = max(0.3, 0.6−0.3·prog)`；
  锚=纪元起点。退火前=教师钳制期（策略被钉在 MCTS 水平，平台期是预期形态）；退火后=自博弈自由期
  （KL 上升=脱离教师的健康信号，也是漂移风险窗口）。**8200 代分水岭语义本轮已向用户解释并验证。**
- **beta（KL蒸馏系数）**：按**绝对代数**退火 0.3→0.2（`it/beta_anneal_iters`），fidelity14 已饱和恒 0.2。
- **守卫体系**（触发→ bc_w 强制 ≥0.8 持续 100 代）：
  1. EndTurn 率 <8% 或战斗一致率 <40%（fidelity4 崩溃守卫）；
  2. 策略熵 <0.60（fidelity12 熵守卫）；
  3. **基准胜率退化（本轮新增）**：boss 基准较纪元内高水位连续 3 评估点低 ≥10pp。
     起因：fidelity14 退火后 boss 基准 39.6%→18.8% 静默漂移 450 代，旧守卫全绿（详见 §6.3）。
- **配方（已验证，勿动）**：batch 1024 / ent-coef 0.03 / --compile 0（Windows 无 triton，aot_eager 反向硬崩）/ holdout-every-mult 2 / eval 96 局 / bench-repeats 8。
- **评估口径**：`_batched_student_runs` L978 `act = max(valid_actions, key=logits)` —— **全 66 动作空间掩码 argmax**（卡牌 0-49 + 药水 50-64 + EndTurn 65 同场竞技）。这是实机驱动必须逐字对齐的口径（V7 修复的依据）。10% 均匀探索去噪。
- **导出闸**：只有新纪元新纪录才导出 ONNX 到 `mod/src/main/resources/`；**自动导出≠部署**，门测前必须核对 jar 内 onnx_sha。

## 5. 实机执行层要点（mod/Java）

- **决策流**：`handleBattle` → 意图就绪守卫（DEBUG/null intent 帧跳过）→ `TelemetryLogger.onDecision` →
  encode obs/mask → ONNX logits → **全动作掩码 argmax（V7）** → 安全网（fidelity8 规则层，仅无牌/无能量+致死大额伤害时强喝防御药水）→ `ObsDumper.dump` → 执行。
- **直驱模式哲学**：凡是原生流程依赖"延时 effect + 屏幕栈 + 确认按钮"链路的交互，一律绕过链路直接改状态
  （与训练仿真同构），因为 AI 在 +0.15s 就开地图，原生 effect 的 duration 只在 `!isScreenUp` 时递减 → 被冻结永不执行。已直驱：锻造（fidelity11）、休息（本轮幽灵休息）、事件开图前有界排空 effectsQueue（本轮护栏，40 tick 上限）。
- **遥测（TelemetryLogger，本轮新建）**：END TURN 时快照预测（`StateEncoder.estimateIncomingDamage` 与 obs[456] 聚合同语义：力量折入/weak×0.75/vuln×1.5/逐hit求和），敌方行动后（moveHistory 增长检测）实测 HP，写 `telemetry.jsonl`（-Dstsai.telemetry=1，环境变量 STSAI_TELEMETRY）。
  已知测量伪影三类（工单分析时先排除）：①玩家回合内回血未计入；②敌方被晕/逃跑时结算时机错位；③**回合末格挡授予（Metallicize/Plated）发生在快照之后** → 预测系统性偏高。
- **门测统计字段**：smiths/rests/upgraded_cards 等曾因统计口径出过"零升级假象"，已修（直驱路径自己记账 metrics：`CardCrawlGame.metricData.campfire_rested++ / addCampfireChoiceData("REST")`）。

## 6. 本轮会话完成的工作（按时间序）

### 6.1 遥测落地 + Act2/3 审计第一波（fidelity13 暂停期间）
- `TelemetryLogger.java` + StateEncoder 三助手（intentBaseDmg/intentHits/estimateIncomingDamage）+ 控制器两处钩子 + parallel_real_run 转发。首批 175 条：93.7% 逐位吻合，4 工单（2 伪影 + 2 真实小偏差）。
- `mine_act23_sequences.py` 扫归档转储：**100 场深层战斗（17+层）、23 怪**。定罪修复：
  **Healer/Mystic**（实机开局 ATTACK_DEBUFF 7/9，治疗链主导 BUFF→BUFF×14；旧 sim 确定性交替且开局 BUFF 全错 → 改开局攻击 + 挖掘概率链：治疗后 70% 续疗/攻击后 80% 转疗，move_idx 做"上一步是否治疗"旗标）；
  **Centurion**（实机 ~40% 回合 DEFEND 15 格挡护治疗位，旧 sim 完全没有 DEFEND → 补 D→Slash(12)→Fury(6×3) 循环）。
  对照后无罪：Chosen（开局 Poke 16/17）、Snecko（开局 Gaze、STRONG_DEBUFF 旗标等价）、SnakePlant、Cultist。
  `parse_intent` 的 STRONG_DEBUFF→Debuff 映射已在（此前修过）。

### 6.2 归因双臂对照 → fidelity14 纪元
用户质问"每一步收益都有干净归因吗" → 盘点发现 Healer/Centurion 修复缺训练层证据 → 建立 §3.2 机制：
Rust `SIM_VERSION` 常量门（lib.rs），控制臂/治疗臂两个 pyd 物理隔离（staging_attr_control.dll / staging_attr_treat.dll），`launch_attribution_arm.ps1` 从冻结检查点 7200 各跑 150 代（eval-every 25）。
判决：中性（详见 §3.2）→ bump `fidelity14-2026-09-01`（Python+Rust 双处）→ `launch_fidelity14_locked.ps1`（7200→9250，锚自动重置，BCw 从 0.60 重退火）。

### 6.3 fidelity14 纪元年表（重要：漂移事件的完整记录）
- 7250：纪元最佳（Score 73.57，AvgFloor 25.1，bench 58.8/37.5）→ 自动导出 ONNX（**当前部署模型，sha 83dd02d6bc47b847**）。
- 7250-8400：AvgFloor 24-25 平台期（BC 钳制期，正常）；bench 钉死 58.8/37.5。
- 8200：BC 退火完成（锚 7200+1000）。KL 从 ~0.1 涨到 0.257 = 策略脱离教师（预期）。
- **8400→8750：bench 单调下滑 60.0/39.6 → 48.8/20.8（boss 胜率近乎腰斩），旧守卫全绿** —— "静默能力漂移"新故障模式。
- 9055：用户下令提前停。新增 bench 退化守卫（§4 守卫 3）。**最佳仍是 7250，导出闸保证漂移段从未污染部署链。**

### 6.4 幽灵休息（用户诊断，我落地验证）
**定罪**：REST 被点击、被记账，但 30% 回血大多从未发生。机制 = 锻造死锁同族：
`CampfireSleepEffect`（反编译核实）+0.5s 才 `player.heal()`、+1.5s 才置房间 COMPLETE，而 AI +0.15s 开地图冻结 effect。历史门测 rests:15-29 全是假账；实机血量经济与仿真（campfire.rs 即时 30% 回血）彻底分叉，是 15 层平台/Act1 Boss 死亡集中的支柱，且污染了旧"低血→休息理性→永不锻造"诊断链的前提。
**修复**（镜像 smith 直驱）：preferRest 分支不调 `useOption()`（否则双重记账+悬空 effect），直接
`healAmt=(int)(maxHealth*0.3f)`（RegalPillow.**ID**——注意不是 RELIC_ID，编译错误实锤过——再 +15）→ `p.heal(healAmt,false)` → 遍历遗物 `r.onRest()` → 自己记账 metrics → `somethingSelected=true; room.phase=COMPLETE`。Dream Catcher 限制注释留档。
Lift/Toke 兜底路径加响亮告警日志；**事件家族系统性护栏**：事件结束开图前有界排空 `AbstractDungeon.effectsQueue`（40 tick ≈6s 上限防死锁）。
**验证**：实机日志 `REST direct-healed 24 HP (47→71)/(24→48)/(65→80 封顶)`；双批门测同 onnx_sha 对照：
**修复前 15.20/70%/12% → 修复后 16.24/74%/22%（+1.04 层/+10pp Act1/+4pp boss）** → 基线推进为 ghost-rest-fix1-2x25。

### 6.5 Guardian 专项（三证并案 → V1-V6）
背景：四批门测 Guardian 杀 16/50 局（32%），是第一大杀手。证据源：175 条 Guardian 遥测 + 反编译 `TheGuardian.java` 全文 + 15k 条注入对拍语料。

| 定罪 | 内容 | 修复位置 |
|---|---|---|
| V1 | Vent Steam 真实意图 STRONG_DEBUFF（只亮减益旗标），sim 用 AttackDebuff 多亮攻击旗标 | monster.rs 开放环 hex2 → Intent::Debuff；game.rs 效果钩子条件同步改 |
| **V2 主罪** | **模式切换发生在玩家回合中途**（decompiled `damage()` 覆写 L268-285：isOpen && 累计 HP 损失 ≥ 阈值 → 立即 ChangeState）：+20 格挡（DEFENSIVE_BLOCK）+ 意图立即翻转为 Close Up(BUFF) + **取消待决的 32 伤猛击** + Mode Shift 力量移除。旧 sim 在怪物回合 roll_intent 时才切换 → 待决重击照落、盘起观测从不存在、格挡晚一回合。阈值 A0=30，每次盘起 +10（dmgThresholdIncrease）。Sharp Hide 在 Close Up **执行时**（怪物回合）才武装，不是切换时 | monster.rs take_damage 内加 mid-turn 切换钩子（不设 thorns）；roll_intent 防御环重排相：hex0→Roll 9（Close Up 已被执行）、hex≥1→Twin Slam 8×2；game.rs 加 Close Up 执行钩子（Buff+move_idx==2 → thorns=3）；重开钩子不变（Twin Slam 执行→block=0/thorns=0/move_idx=0/hex=3=Whirlwind/damage_since_act=0） |
| V3 | sync 力量映射只认 "thorns"，实机反伤力量叫 **"Sharp Hide"**（norm→"sharphide"）→ 注入的防御态 Guardian 反伤整个丢失 | sync.rs apply_monster_powers 加 `"sharphide" => m.thorns = *amt` |
| V4 | 清零守卫的 key 带空格（"curl up"/"spore cloud"/"plated armor"/"time warp"/"painful stabs"），而 `norm()` 去空格 → **永不匹配** → 有力量时构造器默认值也被误清零（Sentry 修复的镜像潜伏 bug） | sync.rs 全部改无空格 key；thorns 清零条件加 `&& !has("sharphide")` |
| V5 | Java 编码器 thorns 旗标（buff 区 out[9]，dim 267）只认 hasPower("Thorns")，实机 Sharp Hide 从不亮，而训练 sim 防御态一直亮 → 15k 语料 dim267 ×314 失配 | StateEncoder.java：`hasPower("Thorns") \|\| hasPower("Sharp Hide") \|\| spiker` |
| V6 | 力量旗标（out[13]，dim 271）语义：Java `hasPower("Strength")` **负值也亮**（Disarm −2），引擎 `>0` 才亮 → ×31 失配 | monster.rs encode_monster_buffs：`if self.strength != 0` |

**维度换算口诀**：怪物 0 窗口基址 256；buff 区从 256+2 起（`encode_monster_buffs` 的 out[i] = dim 258+i）；
dim 267=out[9]=thorns 旗标、271=out[13]=力量旗标、273=out[15]=metallicize、275/276=vuln/weak；
298=hp比、299=block/50、301=intent_hits相关、303/304/305=攻击/增益/减益意图旗标（off+47/48/49）。
**历史教训：本项目两次因维度下标差 2 位定错罪（273 曾被误判为 vuln 位），改任何旗标前先换算实证。**

**验证链**：`test_guardian_midturn.py` 行为单测 13/13 全绿（mid-turn 翻转/Close Up 零伤/反伤/Roll 预告/+20 格挡 dim299 +0.4 实锤）；cargo test 17/17；新采集语料注入对拍 **96.0% → 99.8%（823/825）**，怪物窗全清零，残余=已知牌组统计边界 dim70/71/72 ×2（fidelity13 遗留开放工单）。
新转储还拍到了教科书级 V2 实拍序列（steps 160-168：Vent Steam STRONG_DEBUFF → mid-turn BUFF+block20+Mode Shift 力量消失 → Sharp Hide 3 + ATTACK 预告）。

### 6.6 药水死代码根因（V7）
**表象**：门测 potion_runs 恒 0（100+ 局），记忆档案记载"已修过"（fidelity7/8 曾修 fallback 路径+安全网）。
**本轮诊断**：`DiagPotion: pots=2 potMaskSum=2 potLogit=-3.5 endTurnLogit=-2.4` —— 掩码活着，是**主选择循环只扫 0-49**（有牌可打时药水/EndTurn 从不进入比较），fallback（无牌/无能量）才轮到它们，而那时策略总选 EndTurn。
**训练端口径**（L978）：全 66 动作掩码 argmax。**两端决策规则不同 = 执行层偏离训练行为**。
**修复**：主循环改为单一全空间掩码 argmax（0..66）；fidelity8 安全网保留为唯一规则层（触发条件不变）；DiagEndTurn/DiagPotion 诊断保留。部署 `potion-parity1`（同 onnx_sha，纯执行层）。3 局行为验证：无卡死/无 CombatError。
**遗留结论**：新日志显示策略**仍然**不爱药水（potLogit 恒低于 endTurnLogit）→ 这是**训练侧工单**（MCTS 教师/价值信号对药水动作的覆盖不足），执行层已把机会给足。

## 7. 当前状态快照（2026-09-04）

| 项 | 状态 |
|---|---|
| 实机部署 jar | `potion-parity1`（含幽灵休息修复+V5 旗标+V7 全空间 argmax；onnx_sha 83dd02d6bc47b847 = fidelity14 iter-7250 best） |
| 引擎 pyd | V1-V6 已编译并同步全 6 副本；Rust SIM_VERSION 常量 = "fidelity14-2026-09-01" |
| 训练 | **停止**（fidelity14 提前收官于 9055/9250；best=7250；续载点 checkpoints/slaynext_fidelity14/slaynext_best.pt 或 slaynext_iter_7200.pt 起新纪元） |
| 门测基线 | ghost-rest-fix1-2x25：avg 16.24 / boss 74% / act1 22% / max 33 |
| 注入对拍 | 99.8%（新语料 825 条）；旧 15k 语料含 stale 编码（dim267 ×314 是旧 jar 产物，归档为 obsdump_pre_v5） |
| 遥测语料 | 3153+ 条（_sts_instances/p*/telemetry.jsonl，跨批累积，按 build 字段过滤） |
| sim vs 实机差距 | sim 评估 25.1 层 vs 实机 16.24 层（幽灵休息已拔掉一根支柱；剩余：Guardian 墙、Lagavulin 精英墙（批2死4局 层6/8/12）、药水策略、draft/遗物 RNG 口径差） |

## 8. 待办工单（按优先级）

1. **potion-parity1 双臂门测 2×25**（pure 模式）：量 V5/V7+幽灵休息的执行层合并收益。可证伪预期：potion_runs > 0、Guardian 死亡占比 < 32%、avg_floor ≥ 16.24−0.5。命令：
   `$env:STSAI_TELEMETRY="1"; $env:STSAI_OBSDUMP="1"; .venv\Scripts\python.exe scripts\real_gate.py 25 5 potion-parity1 pure`（跑两批，看双批均值）。
2. **Guardian V1-V6 + 任何后续仿真修复 → 双臂归因对照 → fidelity15 纪元**。流程照抄 §6.2：lib.rs 常量已是 fidelity14 门控点？——注意：V1-V6 **没有**加 SIM_VERSION 门（直接改了 fidelity14 语义），所以对照臂需要临时加门或用 git 历史构建控制臂二进制。启动器模板：launch_fidelity14_locked.ps1（改 resume/ckpt-dir/iterations；跨纪元安全机制全自动）。
3. **训练侧药水价值工单**：审计 Rust MCTS 教师是否枚举药水动作（mcts.rs valid_actions 覆盖）、引擎药水效果实现完整度（game.rs PotionId 分支）、蒸馏标签里药水动作的出现率。
4. **Act2/3 审计第二波**：Byrd 同伴死亡 STUN（挖掘实拍 ATTACK↔STUN ×8）、Snecko 随机化（sim 确定性交替 vs 实机混合）、Shelled Parasite 运行长度、Act3 全怪（语料还薄，需深层局遥测积累）。工具：mine_act23_sequences.py（可加 --min-floor 33 聚焦 Act3）。
5. **遥测加固**：预测快照补记 Metallicize/Plated/Barricade 层数与手中 Burn 数，消除三类伪影（§5 遥测段）；结算时机加"敌方未行动"检测（moveHistory 增长但 HP 零变化的 STUN 轮）。
6. **牌组统计残余**（dim 70/71/72 ×2，floor 1/3 均费/零费边界）：fidelity13 遗留，解剖线索在对拍日志 examples。
7. **搜索试点里程碑 3**（docs/plans/search_pilot.md）：Mod socket 客户端 + 校验回退 + Boss-only 搜索接线。载荷格式已就绪（`sync_battle_encode`/`sync_battle_valid_actions` + M3 费用覆盖通道）。**全程搜索的结论（已向用户论证）：不一步到位——搜索会系统性利用仿真不保真处；先 Boss-only 双臂门测实锤增益，再扩"高危决策集"（Boss+精英+斩杀线），全程须等 Act2/3 审计收官+单决策延迟 <2s。**

## 9. 坑与教训总表（含记忆档案沉淀）

**执行层/时序族（同一条河翻船两次）**：
- 屏幕栈时序竞争：AI +0.15s 开地图冻结一切原生延时 effect（duration 只在 !isScreenUp 递减）。锻造（fidelity11）、休息（本轮）先后中招；事件家族用 effectsQueue 有界排空护栏系统性兜底。**凡"点了但没发生"先怀疑 isScreenUp 冻结；诊断看日志选择行与生效行是否配对。**
- 构建不查编译器退出码 → 缺主类 jar 静默部署（build_mod.ps1 已有守卫）；build_mod.ps1 自动部署但带 stale buildinfo → 正规部署一律 deploy_model.py。
- 训练自动导出 ONNX ≠ 部署：门测前核对 jar 内 onnx_sha/buildinfo。
- pyd 多副本遮蔽：重建后必须同步全部 6 副本。
- 进程内重启新局 → 静态状态跨局污染：多局评估必须每局全新进程。
- GAE 跨局边界泄漏：done=true 强制。
- 训练并发：主线程与后台线程共享 Model 需 _model_lock；update 期间 update_gate 独占 GPU。

**保真度/编码族**：
- 维度下标差 2 位两次定错罪（buff 区从 off+2 起）。改旗标前先换算+实证。
- "读过反编译"≠保真：Guardian fidelity8 按反编译写的实现仍藏三处致命错；**只有实机挖掘/遥测对拍才是验收**。
- 力量/意图旗标语义要镜像 Java 的 hasPower 存在性（负值也亮），不是数值正负。
- 实机力量名与字段名不同族（"Sharp Hide"≠"Thorns"、"Weakened"≠"Weak"）；norm() 去空格小写，比较 key 必须无空格。
- CardId 只增不改；状态卡费用实测（Burn/Wound/Dazed/Void=0，Slimed=1）。
- 构造器默认 buff 注入时必须按实机力量列表清零（Sentry artifact ×13 教训），且清零 key 与映射 key 同规范。

**测量/归因族**：
- 门统计字段缺陷制造假象（upgraded_cards 恒 0 险误导方向）：测量先于判断。
- 单批 25 局噪声 ±2 层：终判必须双批均值；同 build 两批 17.36/13.04 是活教材。
- 仿真规则变更入训前必须双臂对照（§3.2），否则纪元涨跌无法归因。
- SIM_VERSION 纪元标记防跨阶段指标误比。
- 崩溃守卫要覆盖"静默能力漂移"（bench 退化），熵/ET/一致率全绿≠没坏。
- 遥测 delta 全负（预测偏高）先排三类伪影再立案（§5）。

**训练动力学族**：
- BC 钳制期平台是预期形态，退火完成点（锚+1000）才是分水岭；退火后 KL 上升=脱离教师（健康），但也是漂移窗口。
- 自博弈过早启动 → 策略偏置固化；弱锚输给攻击偏好化 PPO 优势（bc_w 地板 0.3 的由来）。
- 奖励塑形：净伤害双边对称形式；单边公式数学无效。
- ONNX 导出仅最佳学生（非最终模型）。

## 10. 常用命令速查（PowerShell，不支持 &&，用 ;）

```powershell
# 引擎：构建+测试+同步六副本
cd slay_next\rust_engine; cargo test --release; cargo build --release
cd c:\made_in_AI\slay
$src="slay_next\rust_engine\target\release\sts_rust_engine.dll"
foreach ($d in @("sts_rust_engine.pyd",".venv\Lib\site-packages\sts_rust_engine.pyd",
 ".venv\Lib\site-packages\sts_rust_engine\sts_rust_engine.pyd","slay_next\rust_engine\sts_rust_engine.pyd",
 "slay_next\sts_rust_engine.pyd","slay_next\training\sts_rust_engine.pyd")) { Copy-Item $src $d -Force -EA SilentlyContinue }

# Java mod：正规部署（身份+溯源自动嵌入；--skip-export 沿用已导出 ONNX）
.venv\Scripts\python.exe scripts\deploy_model.py --tag <TAG> --skip-export

# 门测（25局×5并行×2批；遥测+转储全开）
$env:STSAI_TELEMETRY="1"; $env:STSAI_OBSDUMP="1"
.venv\Scripts\python.exe scripts\real_gate.py 25 5 <TAG> pure

# 保真度工具
.venv\Scripts\python.exe tools\sync_parity_real.py        # 注入对拍（金标准，当前 99.8%）
.venv\Scripts\python.exe tools\monster_move_regression.py # 挖掘序列回归（Act1 四怪）
.venv\Scripts\python.exe tools\mine_act23_sequences.py    # Act2/3 序列挖掘
.venv\Scripts\python.exe tools\telemetry_workorders.py    # 遥测工单
.venv\Scripts\python.exe tools\test_guardian_midturn.py   # Guardian V2 行为单测

# 训练（新纪元模板：复制 launch_fidelity14_locked.ps1 改四处——resume/ckpt-dir/iterations/日志名）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\launch_fidelity14_locked.ps1
# 双臂归因对照
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\launch_attribution_arm.ps1 -Arm control -Target 7350

# 提交纪律：每个相位末 git 提交（用户三纪律之一）
git add -A; git -c user.name="SlayNext Dev" -c user.email="dev@localhost" commit -m "..."
```

## 11. 与用户协作的约定（重要）

- **用户风格**：深度技术型，会直接给出精确诊断与修复规格（幽灵休息即用户定罪、我验证落地）；重发同一条消息=网络重试，识别后继续未完成工作即可；"继续"=按当前 TODO 推进；"开工"=执行已提议的下一步队列。
- **三执行纪律（用户立法）**：①测量先于判断；②双臂+mode 入档；③相位末提交 git。
- **汇报格式偏好**：表格化定罪/验证/状态；诚实标注噪声与伪影；每个修复带可证伪预期；立账开放工单而不是掩盖。
- **决策红线**：仿真规则变更未过双臂对照不得入训；门测未双批不得下终判；部署必须走 deploy_model.py 带身份。

## 12. 记忆档案索引（本项目已沉淀的长期记忆标题，接手后可按题检索）

- project：杀戮尖塔AI项目概述 / SlayNext 训练管线演进 / 三端架构与结构不变量 / 模型无位置编码：OBS_DIM 扩窗可热启动 / 本地运行环境与启动命令
- pitfalls：屏幕栈时序竞争两连犯（锻造+幽灵休息，直驱+效应队列排空护栏）/ pyd 多副本遮蔽 / GAE 跨局泄漏 / 进程内重启污染 / 药水动作死代码与休息偏置链条（**注意：该记忆的修复描述已被 V7 深化——根因是主循环动作空间截断**）/ 门统计字段缺陷 / 自动导出≠部署 / 构建不查退出码
- decisions：仿真规则变更入训前必须双臂受控对照 / SIM_VERSION 纪元标记 / 实机验证门与端上搜索决策（实机指标为准对抗仿真过拟合）/ ONNX 仅导出最佳学生 / 净伤害塑形 / 势能塑形双边对称 / card_ Agreement 根因
- task summaries：Stage 2 全量落地（456 扩窗）/ Stage 2c 2000 轮（学生追平教师 24.5层/8.3%胜）/ P2 1000 轮收官与部署陷阱 / 实机基线修正（干净4局11.5层）/ 仿真保真度审计闭环（fidelity8 时代）

---
*本文档与 git 历史（最近提交：95ab5cd 归因对照+fidelity14 启动、5be50ad 基线推进、a96924c Guardian V1-V6、cd12cd8 V6、3b2cd9f V7 药水动作空间）共同构成完整交接。接手第一步建议：跑 §8.1 的 potion-parity1 双批门测。*
