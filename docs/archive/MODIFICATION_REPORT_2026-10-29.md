# 改造报告：Boss 遗物学习（纪元 5）+ 测量链路可信化

> **日期**：2026-10-29（工作跨度 2026-10-28 ~ 10-29）
> **范围**：`52962c8..2d1cb08`，12 个提交，31 个文件，+3240 / −516
> **上游文档**：`docs/plans/2026-10-28-epoch5-boss-relic-rl.md`（改造计划 v3）、`docs/plans/2026-10-29-heart-search-is-blind.md`、`docs/plans/2026-10-29-measurement-honesty.md`
> **验证**：Rust `cargo test --release` **634 passed / 0 failed**（纪元 4 基线 625）；Python `pytest tests` **325 passed / 1 skipped**；Java `javac --release 8` exit 0；四份短训练冒烟无 NaN
> **未部署**：**没有**运行 `scripts/deploy_model.py`、没有重打 jar、没有实机门测——本次只提交源码、重编译产物与文档。实机验证需要真 Steam 客户端，见 §7

---

## 1. 结论先行

这一轮做的是三件事，彼此有依赖次序：

1. **把一个藏在仿真里的手写规则变成可学习的决策**（纪元 5）。Boss 遗物选择此前是 `full_run.rs:evaluate_boss_relic_choice` 里的一张硬编码评分表，Java 端 `evaluateBossRelicChoice` 复制了同一张表。它不是环境，是**第四端策略**：每局最多执行两次，永远学不到，而且一旦两端漂移就没人知道哪边是对的。现在它是 `RunPhase::BossRelic` 相位：仿真出三个真候选 → 同一套 descriptor 编码 → 策略打分 argmax。Rust 删 227 行、Java 删 125 行手写规则。
2. **先修测量工具，再谈结论**（S0）。阶梯判定原本看单批 64 局，而碎心率的批间波动是 ±3.84pp；`[RUN]` 是唯一口径且没有合池行；`mcts` 的"贪心基线"计时把 6 次 `apply_action` 也包了进去（26.9µs/次 → 真实 3.22µs/次）；`run_ladder.py` 硬编码了一个已被实测证明是**反信息**的势函数系数 3.0。这些不修，后面所有"有没有变好"的判断都不成立。
3. **把六处会说谎的地方逐个修掉**（用户 2026-10-29 批准的六条意见）。其中两处**已经实际咬过**：`run_report.py` 把 cp936 日志当 utf-16 解码（"解码成功"，半份文件变乱码，看起来那一级什么都没发生）；`events.jsonl` 首版把百分比存成分数（Act-3 EMA 显示 0.2% vs 23.6%，差 100 倍）。

三条最有价值的**结论**（不是改动）：

- **心脏搜索是盲的，不是弱的**。同一份心脏 leaf 集上，动作间极差 rollout **0.014**、run_value **0.006**（249/249 全平）；部署路径 100% 的决策 best-Q 停在 rollout 超时地板 −1.5 以下，visit 逐位等于先验。A/B 证明能力**全在先验里**（prior+MCTS 3/24 vs 纯先验 2/23，差异只来自 1 个 loadout，McNemar p=1.0）。⇒ 不要再给心脏加 aux 势、不要指望 `--battle-search-value run_value`（它的标签是"剩余楼层/55"，心脏处恒 0，结构性失效）。
- **实机门测的 0.5 层容差比噪声还窄**。9 组同权重重复批合池 within-group sd **2.62 层**；一个真·持平的模型按现规则会有 35% 概率被判 FAIL（n=50）。容差不改（它是"不许发退步"的护栏），但判决块现在必须同时打印它折合几个 SE。
- **宏观回放的优先级是可验证的**：碎心轨迹在 2400 次抽样中占 **22.7%**，均匀抽样只有 6.25%。但**收益尚未证明**（只跑了接线冒烟，见 §5.5）。

---

## 2. 起点：交接文档复核 → 改造计划 v3

### 2.1 复核（未产生代码，产生判断）

交接文档（`slaynext_handover_measures_3_4_5.md`）提出三项措施。复核时用 `logs/` 下 191 批真实训练遥测对了一遍，发现文档里的数字与口径问题：

| 项 | 复核结果 |
|---|---|
| 碎心率 | 191 批统计 **9.53% ± 3.84%**；末 50 批合池 **9.49%**（247/2603）⇒ 单批读数不可用于判定 |
| Act-3 通关 | **35.81% ± 6.81%**（末 50 批 36.95%，962/2603） |
| 楼层 | **44.19 ± 1.89**（末 50 批 44.32） |
| "每次运行末批 16.36% / 49.1%" | 单批离群点，不能当趋势 |
| Boss 遗物 | **19.11%** 的局里，候选列表与已拥有遗物碰撞（硬编码表的 bug 来源） |
| 钥匙掉落 | 用 `(rng+2)%15` 决定，不是真实分布 |
| Recall 曝光 | `campfire.rs:30-32` 的 `can_recall = !has_ruby_key` 让 no-sapphire 阶梯流失 Recall 曝光 |
| 阶梯参数 | `run_ladder.py:96` 硬编码 `--macro-heart-potential 3.0`，与训练配置漂移 |
| 遥测缺口 | 完全没有宝箱/钥匙级计数（`chest_offers`/`key_offers`/`key_takes`） |

### 2.2 计划 v3 的十处修正

复核结论写进了 `docs/plans/2026-10-28-epoch5-boss-relic-rl.md`（307 行，标题即"改造计划 v3"）。相对 v2 的关键修正：

1. **执行次序改成"先修测量、再做纪元 5、最后跑阶梯"**——因为纪元 5 之后所有旧阶梯数字作废，阶梯必须排在它后面。
2. 措施三（性能微基准）**降级**为火焰图 + battle-net 上限探针：0.313/0.016/4.15/1.41/2.90/4.31µs 的微基准对训练吞吐几乎没有解释力，`include_bytes!` 自证还有盲区（AVX2 运行时分发只在启动时测一次）。
3. 措施五（钥匙阶梯）要求 **20% rotate 掺杂**，否则两个未被训练的钥匙机制会在数千局的 pinned 阶段退化。
4. Boss 遗物决策形态定为 **obs 423 + 3 个 descriptor 打分 argmax**，descriptor 复用 `MacroEncoder.encodeChestRelicCandidate` / `train_coevolution.py` 宝箱遗物的 `d[OFF_DTYPE+DT_SHOP]=1, d[OFF_SITEM+1]=1, d[OFF_CARD+relic_idx]=1`——**与宝箱遗物同构**，这样 Java 只需要一个编码器，不需要第二套语义。
5. 候选池必须补真实遗物 + 已拥有排除 + Black Blood 前置。

---

## 3. 纪元 5：Boss 遗物 RL 化（`487bb13`）

### 3.1 缺陷形态

`full_run.rs` 在 `pick_card_reward` 里直接调用 `evaluate_boss_relic_choice(...)` 对三个候选打分 argmax。三个后果：

- **不可学习**：Boss 遗物是最强的构建组件之一（SneckoEye / RunicPyramid / Astrolabe），但策略从来看不到这个决策。
- **两端重复**：Java 的 `evaluateBossRelicChoice` 是同一张表的复制品，任何一边改动都会三端不一致，而三端一致是本项目第一铁律。
- **19.11% 的碰撞 bug**：候选列表可能包含已拥有的遗物。

### 3.2 Rust：一个真实决策相位

| 组件 | 位置 | 说明 |
|---|---|---|
| `RunPhase::BossRelic` | `slay_next/rust_engine/src/full_run.rs:105` | 新相位；`phase_string` 映射为 `BOSS_RELIC`（`py_binding.rs:546`） |
| `BOSS_RELIC_POOL` | `full_run.rs:69` | 20 个 = 22 个 Boss 级遗物 − SacredBark（药水数值翻倍未实现）− EmptyCage（需要删卡动作面） |
| `roll_boss_relic_choices` | `full_run.rs:1173` | 部分 Fisher-Yates 抽 3 个不重复；过滤已拥有；BlackBlood 需 Burning Blood |
| `execute_boss_relic_choice(i)` | `full_run.rs` | 授予遗物 → `apply_relics_at_battle_start()` → 再推进幕（`BossAdvance::{NextAct, Act4}`）→ 相位回 `Map`；下标越界钳位；非 BossRelic 相位直接 return |
| `get_boss_relic_choices()` | `py_binding.rs:884` | 暴露给 Python/Java 对拍 |
| `step_macro` 分支 | `py_binding.rs:852` | 动作即候选下标 0..2 |

**顺序是关键**：真实游戏先开宝箱、给遗物，再换幕满血；TinyHouse 的 +5 max HP 必须在满血之前生效，否则满血只回到旧的 max。单测 `boss_relic_choice_grants_relic_before_advancing` 断言 `current_hp == max_hp == 85`。

### 3.3 顺带修掉的两个遗物语义 bug

写测例时暴露出来的，都属于"引擎里写了但触发条件错"：

| 遗物 | 原行为 | 现行为 |
|---|---|---|
| `SlaversCollar` | 无条件 +1 能量 | 只在精英/Boss 战 +1（`SlaversCollar.java` 的 `beforeEnergyPrep`）。为此 `Game::new` 把遗物 pass 移到怪物生成之后（`game.rs:147-154`），把 `is_elite || is_boss` 传进 `apply_relics_at_battle_start_ctx`（`player.rs:728`）；搬动是 RNG 中性的，因为 `Monster::new` 里三处遗物读取都在它之前 |
| `BustedCrown` | 只加能量，不给"少一个卡奖位"的代价 | `+1` 能量 + `generate_card_rewards` 只发 **1** 张（真实行为是用 2 个卡奖位换 1 能量） |

`apply_relics_at_battle_start()` 保留为薄壳（`player.rs:721`，转调 `_ctx(false)`），所以营地/商店/事件/宝箱那些不知道战斗构成的调用点语义不变。

### 3.4 三端编码契约

三个候选各编码成一条 `descriptor`（368 维），与宝箱遗物完全相同：

```
d[OFF_DTYPE + DT_SHOP] = 1        # 这是商店/宝箱类描述符
d[OFF_SITEM + 1]      = 1        # 单件物品
d[OFF_CARD + slot]    = 1        # 遗物槽位（0..177），178 是蓝钥匙专用
d[OFF_SPRICE]         = 0        # 无标价
```

- Python：`train_coevolution.py` 的 `build_choices` 新增 `BOSS_RELIC` 分支；`_relic_slot(name)` 先查 `_obs_relics`，再查归一化键（`SneckoEye` / `Snecko Eye` / `SNECKO_EYE` 都映射到 62）。
- Java：`MacroEncoder.encodeChestRelicCandidate(rid)` + `buildInputVector(encodeGlobalObs)` + `macroModel.score`，**与宝箱走同一个编码器**（`AIBattleController.java:1537`）。
- 之所以敢这么复用：descriptor 里没有"这是哪个界面"的位，只有"候选是什么"的位；Boss 遗物与宝箱遗物在决策上是同一类问题。

### 3.5 Java：不再有第二张评分表

`AIBattleController.handleBossRelicScreen`（`:1516`）重写为读屏 → 编码 → 打分 argmax，日志 `[STS-AI] Boss Relic Macro Decision -> Picked: %s (scores:%s)`。

`evaluateBossRelicChoice(...)` **整体删除**（125 行）。计划 v2 曾想把它留作兜底，实施时改成**不静默兜底**：模型不可用时打印

```
[STS-AI] !! macroModel unavailable: boss relic choice fell back to the first candidate (...)
```

并取第一个候选。理由写在 `docs/plans/2026-10-28-epoch5-boss-relic-rl.md` §7.6：留着那张表等于留一个第四端规则，而"静默降级"正是这类 bug 能活几个月的原因。

### 3.6 纪元常量与部署

- `SIM_VERSION = "fidelity39-boss-relic-epoch5"`（`slay_next/rust_engine/src/lib.rs:22`）。跨纪元指标不可比，因此阶梯与门测基线全部作废重来。
- `cargo build --release` → 同步**六副本**（根 `.pyd`、`.venv` site-packages 两处、`slay_next/rust_engine/`、`slay_next/`、`slay_next/training/`）+ `sts_native_search.dll`；最终 md5 `0069e4c5f43b11650fdabef831d90f0a`，六个位置一致。
- 回读验证：`import sts_rust_engine` → `SIM_VERSION` 为 `fidelity39-boss-relic-epoch5`；`RustFullRunEnv(1234,0.0).get_boss_relic_choices() == []`（相位外为空）。

### 3.7 测试契约更新

纪元 5 让 Boss 遗物相位成为换幕前门，**4 个纪元 4 时代的测试因此假失败**（run 卡在第 16 层）。修法都是同一个：走完卡奖后断言 `phase == BossRelic`、调 `execute_boss_relic_choice(0)`、再断言幕已推进。

| 文件 | 改动 |
|---|---|
| `full_run.rs` `full_run_acts_put_the_boss_on_16_33_50` | walker 加 `RunPhase::BossRelic => engine.execute_boss_relic_choice(0)` |
| `tests/test_act1_to_act4_fidelity.rs:543` | 同上，另 `current_hp == 80` → `current_hp == max_hp`（TinyHouse 会 +5 max） |
| `tests/test_adversarial_m2_act4.rs:271` | 同上 |
| `tests/test_adversarial_m2_invariants.rs:119` | 同上 |

新增测试：Rust 5 条（候选池不重复/不给自己已有的/BlackBlood 前置、授予先于幕推进与满血、Act4 路径进心脏且满血、越界钳位与错相位忽略、BustedCrown 单卡奖 + SlaversCollar 只在精英给能量），Python 6 条（`tests/test_boss_relic_phase.py`：三候选各有 descriptor、槽位与名字一致、拼写不敏感、无候选时安全、未知遗物名仍产 descriptor、新引擎无残留相位）。

### 3.8 冒烟实测

| 冒烟 | 配置 | 关键读数 |
|---|---|---|
| A（`scratch/ep5_smoke.log`） | 64 局，keys=3，rotate，20% 掺杂 | Act-3 通关 4 (6.2%)、Act-4 4、碎心 1/64、无 NaN；ONNX 数值校验 max\|Δlogits\| 7.27e-06 |
| B（`scratch/ep5_smoke2.log`） | 64 局，keys=2 缺 sapphire，掺杂 0 | **boss relics 71**（≈1.4/run，证明相位真的在跑）、chest **84/84** steps、key **43/84 taken（51%）**、sapphire 采集 83% |

B 是故意跑不是 keys=3 的配置：只有 pinned 一级才会暴露"宝箱取舍率"这个读数是否真有信息量（51% 说明策略在权衡，不是无脑拿钥匙）。

---

## 4. S0：先修测量工具（`14a6cb7`、`e850e94`）

### 4.1 `[RUN-CUM]` 合池行

训练日志原本只有逐批 `[RUN]`（每批 64 局）。碎心率批间 sd 是 3.84pp，单批 64 局看 1/64 vs 2/64 毫无意义——但阶梯判定一直在这么做。

现在 `train_coevolution.py` 维护 `_cum` 累加器（只存计数，不存 run dict：每个 run 带 `macro_traj`，几千个放不下），每批打印

```
[RUN-CUM 128/4000] pooled 8128 runs | mean floor 44.31 | Act3 clear 1702 (20.9%) | Act4 reach 1789 |
  HEART WIN 131/8128 (1.61%) | keys 82%/27%/2% | cards 5123/6001 | boss relics 183 | chest 1702/3400 | key 460/1702 taken
```

`tools/run_report.py` 新增 `CUM_RE`（必须先于 `RUN_RE` 匹配）与 `wilson(h, n)`，把 `pooled P(heart|A4)` 连 Wilson 95% 区间一起打印。

### 4.2 决策级遥测：宝箱与钥匙

原口径 `taken/treasure_steps` 会混入"这个宝箱没有钥匙位"的情况——这正是"真实采集率 27%"与 51% 差异的来源。新口径是**决策级**：

| 计数 | 含义 |
|---|---|
| `treasure_steps` | 进入 TREASURE 相位次数 |
| `chest_offers` | 有候选的宝箱次数（分母） |
| `key_offers` | 候选里真的出现钥匙的次数 |
| `key_takes` | 选择动作就是钥匙的次数 ⇒ **taken/offered 才是取舍率** |

实测 B 冒烟：`chest 84/84 | key 43/84 taken` ⇒ 51%，与"27%"是不同分母，不是策略变化。

### 4.3 计时范围：26.9µs → 3.22µs

`mcts.rs` 的 `greedy_pick_cost_and_choice_baseline` 原本把整个 battery（6 次 `Game` 克隆 + 6 次 `apply_action`）包在计时里，再除以调用次数。所以它报的 26.9µs/次**不是决策成本**，而且断言 `per_call_us > 1.0` 恒真（永远测不出退化）。

收窄到只包 `greedy_pick(&g, &v, &mut rng)` 后：`calls=68 pick_total=219us per_call=3.22us`。旧数字里约 88% 是测试脚手架。

### 4.4 阶梯参数诚实化（`tools/run_ladder.py`）

| 参数 | 原值 | 新值 | 理由 |
|---|---|---|---|
| `--macro-heart-potential` | 3.0 | **0.0** | 实测反信息：24 个真实 Act-3 通关 loadout × 4 局，φ 均值 0.0052 vs 实况 20.8%，AUC 0.393，Spearman −0.269；赢 4/4 的卡组 φ 最低。telescope 不改最优策略，但会沿"卡组质量"轴做**反向**信用分配 |
| `--battle-batch-size` | 256 | 512 | fp16 + 常驻 GPU 之后 learner 不再是瓶颈 |
| `--ckpt-every` | 4 | 8 | 阶梯每级几千局，4 批一存没有信息量 |
| `--eval-every` | 2000 | 1024 | 同上（评估不再占主要墙钟） |
| 新增 | — | `--scaffold-key-rotate-prob 0.2`（非 rotate 级） | 措施五的 20% 掺杂，防止两个未训练机制在 pinned 阶段退化 |

### 4.5 两个真实的测量 bug

| bug | 表现 | 修法 |
|---|---|---|
| `run_report.py` 解码 | utf-8 失败后落 `utf-16`——而真实日志是"ASCII + 少量 cp936 字节"（`max\|Δlogits\|` 的 Δ 是 GBK 0xA6 0xA4）。utf-16 对任意偶数长度都能"解码成功"，于是 7290 字节的日志被读成 3645 字符的乱码，工具打印 `(no [STEP] telemetry found)` ——看起来像"这一级什么都没跑" | utf-8 → **gbk** → utf-16 兜底（注释写明原因） |
| `CUM_RE` 组号 | 加字段后 `summarize` 的 group 编号全错位，读出的键错位 | 重编号，并在 `tests/test_run_report.py` 里对两种行形状 parametrize |

这两个不是笔误，是"用人类可读文本当接口"的必然结果——第 3 条意见（§5.3）因此存在。

---

## 5. 六条测量诚实性改造（2026-10-29 批准）

索引文档：`docs/plans/2026-10-29-measurement-honesty.md`。

### 5.1 心脏搜索是盲的，不是弱的（`d8de87a`）

**问题**：心脏战纯先验-free MCTS 300 sims 0/16、2000 sims 0/8，一直被记成「算力不够」。4 倍算力换不来 1 次胜利，更像估计器没有分辨力。

**工具**：`tools/probe_heart_discrimination.py`，两段式测量。

第一段在同一份 leaf 集（`get_battle_leaves`）上并排三个臂：`rollout`（未解 leaf 记 −2.0，即 `rollout_to_outcome` 超时行为）、`hand`（未解记 0.0，等价 `rollout_flat` 对照臂）、`run_value`（`RunValueNet` 打分全部 leaf）。12 局 / 300 sims / 24 池：

| 臂 | 动作间极差均值 | 极差 < 0.1 的决策 | 备注 |
|---|---|---|---|
| rollout | **0.014** | **236/249 = 95%** | 心脏 leaf 40.7% 在 horizon 内解决，其中胜利 0 次 |
| hand | 0.239 | — | 对照组：手工地板值反而有分辨力 |
| run_value | **0.006** | **249/249 = 100%** | 全部并列，均值 −0.006 |

`run_value` 的失效是结构性的：训练标签是「剩余楼层/55」，心脏在地板 55、剩 0 层 ⇒ 任何状态 V 都≈0。**这不是权重问题，`--battle-search-value run_value` 永远救不了心脏**。

第二段直接读**部署路径**的根 Q：复用 Rust 既有 `MCTS_DEBUG` 埋点（`mcts.rs:325`），用 `os.dup2` 临时重定向 fd 2 抓 `eprintln!`（Python 层换不掉 Rust 的 fd 2），同一 action id 重复出现即视为下一个确定化。3 局 / 16 个心脏决策：

- 根 Q 极差均值 **0.027**，31% 的决策 < 0.01；
- **100% 的决策 best-Q ≤ −1.5**：全部停在超时地板（心脏每回合 300 Invincible ⇒ `damage_ratio≈0` ⇒ 超时打分 `−2.0 + 1.5*damage_ratio ≈ −2`）；
- 最热动作 visit 份额 0.26（均匀 0.22），且 visit 逐位等于先验（0.147 vs 0.146）⇒ 搜索的偏好就是先验，Q 差是噪声。

第三段 A/B（同池 24 loadout、同种子、300 sims）：`prior+MCTS` **3/24 = 12.5%**（赢 lo#08/15/16），纯先验 argmax **2/23 = 8.7%**（赢 lo#08/16）；唯一差异是单局的 lo#15，McNemar p=1.0。

⇒ **能力全在先验里**。这也解释了 AGENTS.md 里「4 个赢家卡组回放 6/12」：那来自 `mcts_sims=5` 的 eval，赢的是那个策略，不是搜索。

### 5.2 纪元常量只有一个家（`ee74f7c`）

**问题**：`SIM_VERSION` 字面量曾散落三处（Rust `lib.rs`、Python 训练器、测试常量），而 `AGENTS.md:12` 把训练入口指向 `train_long_run.py` ——那个文件停在 epoch2 的常量上。

改法：新建 `slay_next/engine_version.py` 作为唯一真源：

- `SIM_VERSION`（唯一字面量）、`SUPERSEDED_EPOCHS`、`engine_version()`（回读 `.pyd`）、`assert_engine_matches(where)`（不符直接 `SystemExit`，`train_coevolution.py` 的 `main()` 第一行就调用）、`is_superseded(epoch)`。
- `fidelity37-any` 是**前缀规则**：那一代发过多个 tag，只钉一个会让其余看起来可比。
- `train_long_run.py` 加退役闸门：无 `--i-accept-cross-epoch` 直接退出并打印 `[DEPRECATED]`。理由：`scripts/launch_fidelity1[0-4]_locked.ps1` 那批旧臂在 epoch5 引擎上不可能复现，继续跑只会产出看起来可比、其实不可比的数字。
- `tests/test_engine_version.py` 7 条，其中一条真的用 subprocess 启动 `train_long_run.py`，断言非零退出且 stderr 含 `[DEPRECATED]`。

### 5.3 结构化遥测：日志是渲染，不是接口（`80e6d56`）

**问题**：所有判定都靠正则解析训练日志，而 §4.5 的两个 bug 都源于此。

改法：训练侧 `configure_events()` 在日志旁写 `<log>.events.jsonl`（`--events-file` / `--no-events` 可覆盖），7 类事件 `step / battle / run_batch / run_cum / reward / deck_phi / aux`；`emit_event(kind, **fields)` 每行一个 JSON，写失败只警告一次并降级。报告侧 `summarize(path, events_path="", prefer_events=True)`：优先 events，events 缺失或为空才回退正则，输出带 `source`。

**单位规则（踩坑后定死）**：百分比字段一律发**百分数**（与日志行同尺度），`run_cum` 另带精确计数 `key_counts`。首版 events 发分数而正则发百分数，让 Act-3 EMA 显示成 0.2% vs 23.6%。

`tests/test_run_report.py`（14 条）里有一条**两路一致性测试**：同一组数字下两条路径必须给出相同的 `act_ema_last`、`keys`、`floor`（容差 0.01）。这条测试就是为了抓上面那两个真 bug，不是为了覆盖率。

### 5.4 实机门测：先测噪声，再谈判定（`4f5a16b`）

**问题**：`BASELINE` 停在 `coevolve-202k-eval38-search-all-2x25`（34.92，2026-09-12），落后部署冠军 8 层 ⇒ 谁来都 PASS；而 PASS 规则 `avg_floor >= base − 0.5` 的容差可能比噪声还窄。

从 `logs/real_gate_history.json`（93 条记录，n≥20 的 72 条）实测：

| 证据 | 数字 |
|---|---|
| 冠军族 2×25 复现差 | 43.04 / 42.92（差 **0.12**）、40.56 / 40.96（差 **0.40**） |
| 9 组同权重重复批合池 within-group sd | **2.62 层**（df=21） |
| 最大组内极差 | 12.0（`coevolve-60k-goal` 六批 16.96 → 28.96） |
| n=50 时 SE | ≈ **1.27 层** ⇒ 0.5 层容差 = **0.39 SE** |
| 真·持平模型按现规则被判 FAIL 的概率 | **35%**（n=50） |

改法（判据不动，可观测性补齐）：

- `BASELINE` 更到 42.98（`coevolve-20k-step10240-fidelity-search-2x25`，两批 43.04/42.92），旧值保留为 `BASELINE_SUPERSEDED`。
- `analyze_latest` 新增 `floor_sd / floor_se / floor_p10 / floor_p50 / floor_p90 / act_score / censor`（对 16/33/50/51/55/56 这些墙计精确相等次数）；分位数用线性插值，不引入 scipy。
- `make_entry` 在 PASS/FAIL 之外**再记** `verdict_stat`（z<−1.96 regression / >1.96 improvement / 其余 indistinguishable）⇒ FAIL 但在噪声内不能被当成退步证据。
- 判决块新增四行 `[STAT]`：delta/sd/SE/z、容差折合几个 SE（<1 SE 时标 `<< INSIDE THE NOISE`）、真·持平也会误判的概率、分位数 + 墙计数 + `act_score`。
- `act_score`（0..4 = 过幕数 + 碎心）是配套的**少删失**指标：楼层在墙上饱和后它还能继续计数。
- **顺带修的真 bug**：`main` 把 `timeout=` 传给 `run_dual`，而 `run_dual` 没有该形参 ⇒ 推荐路径 `--dry-run --dual` 直接 `TypeError: run_dual() got an unexpected keyword argument 'timeout'`。已加 `timeout=None` 并透传给两臂。

`tests/test_real_gate_stats.py` 11 条（合成 `.run` JSON），覆盖分位数/act_score/墙计数、单局 sd=0 不崩、PASS 与 regression 并存的合法组合、`_norm_cdf` 三点校验、两条 dry-run 路径。

### 5.5 宏观优先回放（`2210c9b`）

**问题**：宏观 learner 每批 64 局只见到一次就丢掉，而信号恰恰在稀有跑法上——2026-10-18 phase-1 实测 **1020 局里 220 个 Act-4 入口（8.3%）、17 次碎心（1.7%）**。

`MacroReplayBuffer`（`train_coevolution.py:1382`）：

- 存**轨迹不存优势**：回放时用**当前 critic 重算 GAE**（`compute_gae`），旧价值估计不会搭便车进损失。
- 优先级是**稀有度**，不是拟合的 TD-error：`1 + 8*act4 + 25*heart`（均匀回放仍会低估稀有事件）。实测碎心轨迹占抽样 **22.7%**（545/2400）vs 均匀 6.25%。
- 容量按**步预算**而非条数：一个宏观步带 423 维观测 ≈1.7 kB，45 层跑法 60–120 步，默认 `--macro-replay-steps 20000` ≈ 34 MB；淘汰最旧，但**永不把唯一一条超长轨迹丢掉**。
- 安全闸：回放是 off-policy，必须 `--macro-is-ratio`（clipped IS）；没有就打印 `[MACRO-REPLAY][WARN] ... replay stays OFF`，不偷偷有偏训练。
- 默认 0 = 逐位复现历史行为。

接线冒烟（128 局，`--macro-replay 16 --macro-replay-steps 4000`，`scratch/ep8_replay.log`）：第 1 批 `sampled 0`（缓冲为空，推入发生在更新**之后**，避免把本批在自己的损失里算两次），第 2 批 `sampled 16 trajs / 995 steps`；缓冲 80 trajs / 3987 steps、act4 12%；无 NaN，吞吐 2630 → 4025 g/h（首批含预热）。

**增益未验证**：这只是一次接线冒烟。要判定值得开，需要 150 代双臂（同起点同种子，`--macro-replay 0` vs `16`）+ `tools/paired_ab.py` 配对 CI 排除 0。在那之前默认值保持 0。

### 5.6 deck φ 的滞回门（`843e77c`）

**问题**：`phi(deck)` 是在冠军池上拟合的回归；一旦策略开始搭池子覆盖不到的卡组，在线 AUC 会漂到 0.5 附近或以下。PBRS 的 telescope 保证 episode 总和不变（不动最优策略），但**低于 0.5 的势是反信息**：它沿卡组质量这条轴把碎心奖金发到错的方向。同类构造（critic aux 头）已实测离线 AUC 0.393 / 在线 0.340，而赢 4/4 的卡组 φ 最低。

门（`_DECK_PHI_GATE`，`train_coevolution.py:2436`）：trailing-800 AUC **< 0.55 关**、**≥ 0.60 重开**（滞回，因为 n=800 时 AUC 的 SE≈0.02，单阈值会让奖励每几批翻一次）；`min_n 200`、NaN 不改状态；`--macro-deck-phi-gate {off,auto}` 默认 **off**（历史行为逐位可复现）。

两条关键设计：

- **`P(heart|Act4)` 读数在 shaping 关闭时照常计算**——它是唯一能否决门的证据，门控它会让门变成单向（永远关不回来）。
- key potential 不受门控（它是对观测的计数，不会错）。

**可达性约束（实测踩到）**：门的评估块只在 `len(_aux_hist) >= 200 且 batch_index % 4 == 0` 时执行，而 `_aux_hist` 只由**自然** Act-4 入口填充——`--scaffold-act4-prob` 的跳转分支被 `_full` 过滤掉（`train_coevolution.py:7077-7079` 排除 `is_act4_branch`/`is_anneal`/`is_act3_entry`）。按 ~15% 的 Act-4 率，需要 **≥1400 局**才可能看到翻转；短冒烟看不到是设计使然，不是没接线（逻辑由 `tests/test_deck_phi_gate.py` 7 条覆盖）。据此杀掉了两个想用跳转分支喂满门的冒烟作业（1200 局与 400 局各一）。

---

## 6. 验证矩阵

| 项 | 命令 | 结果 |
|---|---|---|
| Rust 全量 | `cd slay_next/rust_engine && cargo test --release` | **634 passed / 0 failed**（纪元 4 基线 625） |
| Python 套件 | `.venv/Scripts/python.exe -m pytest tests -q` | **325 passed / 1 skipped**（27.8s；纪元 4 基线 218） |
| Java 编译 | `javac --release 8 -cp lib/*.jar -d build/_javac_check src/main/java/com/stsai/*.java` | exit 0（仅 deprecation 提示） |
| 引擎回读 | `python -c "import sts_rust_engine as E; print(E.SIM_VERSION)"` | `fidelity39-boss-relic-epoch5` |
| 六副本 | md5 对比 | 全为 `0069e4c5f43b11650fdabef831d90f0a` |
| 冒烟 A/B（纪元 5） | 64 局，keys=3 / keys=2 缺 sapphire | 详见 §3.8；boss relics 71、chest 84/84、key 43/84 |
| 冒烟 C（`ep6_smoke`） | 64 局 keys=3 | Act-3 20.3%、batch 20.8s、**11094 g/h**、两路报告一致 |
| 冒烟 D（`ep7_gate_smoke`） | deck φ + gate auto | `heart_potential=0.50 source=deck`；Act-4 仅 13 条 <200，`[PHI/deck]` 未触发（符合 `min_n`） |
| 冒烟 E（`ep8_replay`） | `--macro-replay 16` | 第 2 批 sampled 16/995；缓冲 80 trajs / 3987 steps |
| 心脏探针 | `probe_heart_discrimination.py --sims 300 --games 12` | 249 决策、886 leaves/决策，三臂极差见 §5.1 |

**一个操作教训**：不要在仓库根直接 `pytest`。`tools/`、`scratch/`、`mod/` 下还有 95 个非套件测试文件（e2e 对拍、压力脚本），collect 阶段会卡几分钟并可能触发构建；套件入口是 `pytest tests`。

---

## 7. 未做 / 需要真机或长跑

| 项 | 为什么没做 | 怎么做 |
|---|---|---|
| **实机门测** | 需要真 Steam 客户端 | `python scripts/deploy_model.py --tag <TAG>` 后 `python scripts/real_gate.py --dual 50 5 <TAG>`；判决块应打印 `[STAT]` 四行，日志里应有 `[STS-AI] Boss Relic Macro Decision`，且不应再出现 Bilinear |
| **阶梯正式开跑** | 纪元 5 之后旧阶梯数字全部作废，需从冠军权重热启动重跑 | `python tools/run_ladder.py --start deck` |
| **宏观回放的收益** | 只做了接线冒烟 | 150 代双臂 + `tools/paired_ab.py` 配对 CI |
| **deck φ 门的实测触发** | 需要 ≥1400 局 | 长跑，或提高自然 Act-4 率（不要用跳转分支） |
| **Java BOSS_RELIC golden trace** | 需要真实 `BossRelicSelectScreen` 录屏 | 录一段决策序列，用 Rust `step_macro` 回放断言同一动作——目前三端一致性只有 javac 编译这一道 |
| **措施三（性能）** | 已降级 | 火焰图 + battle-net 上限探针，不再做微基准 |

---

## 8. 附录

### 8.1 提交清单（`52962c8..2d1cb08`）

| 提交 | 内容 |
|---|---|
| `14a6cb7` | fix(measure): `[RUN-CUM]` 合池解析、阶梯参数诚实化、mcts 计时范围 |
| `487bb13` | feat(sim): 纪元 5 —— 三端可学习的 Boss 遗物相位 |
| `e850e94` | fix(measure): `run_report` 把 cp936 当 utf-16 解码、丢了半份文件 |
| `203b023` | docs: 纪元 5 验收结果 + 途中发现的两个测量缺陷 |
| `ee74f7c` | fix(epoch): `SIM_VERSION` 单一真源，退役 2026-09 训练器 |
| `80e6d56` | feat(measure): 结构化 `events.jsonl`，正则降级为回退 |
| `d8de87a` | feat(measure): 心脏搜索是盲的（leaf 三臂 + 部署 Q + 先验 A/B） |
| `843e77c` | feat(measure): deck 势按自身在线 AUC 门控（滞回，默认关） |
| `4f5a16b` | fix(measure): 实机门测现在打印它真正能分辨的东西 |
| `2210c9b` | feat(train): 宏观优先回放，默认关 |
| `c5868b4` | docs: 六条测量诚实性改造与其代价 |
| `2d1cb08` | docs: 记录回放冒烟测到了什么、没测到什么 |

### 8.2 新增文件

- `slay_next/engine_version.py` —— 纪元单一真源（75 行）
- `tools/probe_heart_discrimination.py` —— 心脏可分辨性探针（548 行）
- `tests/test_engine_version.py`、`tests/test_boss_relic_phase.py`、`tests/test_run_report.py`、`tests/test_real_gate_stats.py`、`tests/test_deck_phi_gate.py`、`tests/test_macro_replay.py`
- `docs/plans/2026-10-28-epoch5-boss-relic-rl.md`、`docs/plans/2026-10-29-heart-search-is-blind.md`、`docs/plans/2026-10-29-measurement-honesty.md`、本文

### 8.3 关键新增开关

| 开关 | 默认 | 作用 |
|---|---|---|
| `--scaffold-key-rotate-prob` | 0.0 | pinned 阶梯里回落到 rotate 的比例（按 `game_seed % 1000` 判定，可重放） |
| `--macro-deck-phi-gate {off,auto}` | off | deck 势滞回门 |
| `--macro-replay` | 0 | 每次宏观更新回放多少条历史轨迹 |
| `--macro-replay-steps` | 20000 | 回放缓冲的步预算 |
| `--macro-replay-act4-boost` / `--macro-replay-heart-boost` | 8.0 / 25.0 | 稀有度优先级权重 |
| `--events-file` / `--no-events` | 自动 | 结构化遥测输出路径 / 关闭 |
| `--i-accept-cross-epoch` | — | `train_long_run.py` 退役闸门的唯一放行方式 |

### 8.4 现在该跑什么

```bash
# 1) 阶梯第一级（纪元 5 首个数字，务必热启动自冠军权重）
python tools/run_ladder.py --start deck --init scratch/ep4/latest_*

# 2) 看合池统计（不要看单批）
python tools/run_report.py scratch/<ladder>.log

# 3) 实机门测（需要 Steam 客户端）
python scripts/deploy_model.py --tag ep5-ladder-deck
python scripts/real_gate.py --dual 50 5 ep5-ladder-deck
```
