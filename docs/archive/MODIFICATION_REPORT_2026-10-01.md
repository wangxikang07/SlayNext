# 修改报告：针对「训练/评估环境 vs 实机环境」审查发现的问题

> **日期**：2026-10-01
> **分支**：`fix/train-vs-real-parity`（从 `master` @ `3583139` 切出，6 个提交）
> **上游审查报告**：`docs/AUDIT_TRAIN_VS_REAL_2026-10-01.md`
> **代码改动规模**：27 个文件，+3435 / −302
> **未部署**：本次只提交源码与重编译产物，**没有**运行 `scripts/deploy_model.py`、没有重打 jar、没有改动 `mod/src/main/resources/*.onnx` 与 `buildinfo.properties`（见 §7）

---

## 1. 结论先行

审查发现的 24 项问题中，**19 项已修复并验证**，**4 项已定位但刻意未改**（附理由），**1 项为测试基建缺失已补齐**。最关键的三条都已关闭：

1. **实机 JNI 搜索的牌库被无条件洗牌** —— 这是最严重的一条。现在 `sim_idx == 0` 保留 Java 传来的真实牌序；同时三确定化多数票**不能再压过**扎根搜索。修复前实测：**每 11 个实机战斗决策就有 1 个被三个"被洗过牌的平行宇宙"的多数票覆盖**，且替换幅度是整张牌（动作 4→18、75→40、16→40）。这条不改任何模型、不改任何权重，纯逻辑修正。
2. **仿真端每幕地图比真实游戏短** —— Act 2 Boss 从 32 层修正到 33 层、Act 3 Boss 从 48 层修正到 50 层。这同时修好了**跨端指标不可比**的问题：`floor >= 33` 在仿真端原本是"已经打过 Act 2 Boss"，在实机端是"进入 Boss 房"，两个不同事件此前被当成同一指标比较。
3. **Java 为 15 类怪物精心算出的 `misc_info` 和 6 条 RNG 状态，Rust 侧零消费** —— 现在全部接入。其中 TheGuardian 的 `dmgThreshold` 之前**完全不恢复**（默认 30/0），而它是近期实机第 4 号杀手。

**验证结果（30 局仿真 + 99 局实机 run 对比）**：

| 指标 | 修复前（仿真） | 修复后（仿真） | 近期实机（99 局） |
|---|---|---|---|
| Act 1 Boss 房内死亡率 | 3.4% | **16.7%** | 18.3% |
| Act 1 通关率 | 93.3% | **83.3%** | 76.8% |
| Act 2 Boss 房内死亡率 | 19.0% | 33.3% | 58.8% |
| Act 2 Boss 到达率口径 | "已打过 Boss" | **"进入 Boss 房"** | 同左（现已可比） |
| Act 3 Boss 所在层 | 第 48 层 | **第 50 层** | 第 50 层 |
| 最大推进层数 | 48 | **50** | 51 |

Act 1 Boss 死亡率从 3.4% 收敛到 16.7%（实机 18.3%），Act 1 通关率从 93.3% 收敛到 83.3%（实机 76.8%）——**Boss 战这一最主要的断层已经被大幅弥合**。Act 2 Boss 房内死亡率 19%→33%（实机 58.8%），方向正确但仍未闭合，剩余缺口见 §5。

---

## 2. Rust 引擎（`slay_next/rust_engine/`）

提交 `a96e757`。`cargo test --release`：**567 passed / 0 failed**；`cargo build --release` 0 warning。六副本 `.pyd` 与 `sts_native_search.dll` 已按六副本铁律全部同步并校验为同一 md5（提交 `9b55799`）。

### 2.1 实机搜索路径（最高优先级）

| # | 文件 | 改动 | 修复了什么问题 |
|---|---|---|---|
| 1 | `sync.rs` | `Game::from_sync_state` 仅在 `sim_idx > 0` 时洗牌；`sim_idx == 0` 原样保留传入牌序 | Java 传的是真实有序 `p.drawPile.group`，Rust 却无条件洗掉 → 实机 MCTS 从未在真实牌序上搜索过 |
| 2 | `jni_bridge.rs` + `sync.rs` | 新增 `SyncBattleState.monster_misc` / `rng_state`，`parse_snapshot_json_with_prior` 解析 `monsters[].misc_info` 与 `combat_state.rngs`；`apply_monster_misc_info` / `monster_misc_info` 与 `BossSnapshotBuilder.getMonsterMiscInfo` 1:1 互逆；`search_seed()` 把 ai/card_random/misc/monster_hp/shuffle 的 counter 与 seed 混进搜索种子 | `misc_info`（15 类怪物的实时状态）与 `rngs`（6 条 RNG）此前 **grep 零命中**，实机搜索在拿一个丢失状态的怪物和一个错配的随机源做推演 |
| 3 | `jni_bridge.rs` | `nativeSearch` 改为**扎根确定化作权威决策**；det1/det2 保留为集合诊断，通过新增的 `vote_agrees` 字段回报 | 修复前实测：3 路多数票在 **7.3%** 的实机决策上覆盖扎根搜索，替换是整张牌 |

**约束遵守**：应协调要求，`#[pyo3]` 的 `sync_battle_*` 全部 14 个 `#[pyo3(signature = …)]` 属性逐字节未变，`SyncMonster` 结构体仍是 10 字段，`py_binding.rs` 净增 6 行。`misc_info` 走 `SyncBattleState`（内部结构，仅 2 处构造点），Python 调用面完全不变。

**RNG 设计取舍**：`potion` RNG 未混入（它对战斗推演无影响），避免无谓扩大种子空间。sync 侧注明了 pyo3 路径为何不改（那条路径没有 rngs 通道，改了只会平移种子、不带来保真度）。

### 2.2 地图几何（修复跨端指标不可比）

`map.rs` `DungeonMap::generate(rng, height)` 参数化；Act 1 = 15 行、Acts 2/3 = 16 行、Act 4 仍走 `generate_act4_map`。同时修掉 4 处硬编码行号（boss 节点 `y:15`→`height`、固定休息行 `y==14`→`height-1`、`compute_reachability` 的 `..=15`、`compute_dag_features` 的 `..=14`）。

额外发现并修掉一个**隐藏 bug**：`eligible` 从 `1..height` 改为 `1..height-1`。真实游戏 `AbstractDungeon.generateMap` 先用 `RoomTypeAssigner.assignRowAsRoomType(map.get(size-1), RestRoom.class)` **把最后一行固定为休息**，再做配额分配并跳过已分配节点；Rust 侧硬编码 `y == 14` 是休息行但在 16 行地图下会和第 15 行重复，且最后一行仍进了配额分母。修正后配额基准与真实游戏一致。

**验证**：新测试 `full_run_acts_put_the_boss_on_16_33_50`（完整随机走完一局）与 `per_act_map_rows_put_the_boss_on_16_33_50`。评估端 `eval_sim_search.py` 的实际输出也确认：`A3 died in boss room (floor==50) = 8/30`、`A2 died in boss room (floor==33) = 7/30`。

### 2.3 Boss 机制保真度

**The Champ**（`monster.rs`）：按 `Champ.java:254-295 getMove` 完整重写。补上此前完全缺失的 **Defensive Stance（+15 Block + Metallicize 5，最多锻造 2 次）**与 **Gloat（+2 Str）**，以及 `numTurns == 4` 的 Taunt，并实现 `!lastMove(HEAVY_SLASH)` → 回退 Face Slap，**修掉"连出两次 Slash"这一真实游戏不可能出现的序列**。move id 导出为 Java 字节（`CHAMP_HEAVY_SLASH 1 … CHAMP_ANGER 7`）以便与 `record_move` 1:1 对应。

**Bronze Automaton**（`monster.rs`）：`turn % 5` 循环换成真实状态机（startup → Flail → Boost → Flail → HYPERBEAM(45) → Stun），由 `num_turns` + `last_move` 驱动，`num_turns` 只在非 beam/非 stun 分支自增。**补上了此前缺失的"铜球偷牌"启动回合**，Hyperbeam 落在正确回合。

**WrithingMass 进 Act 3 精英池**（`full_run.rs`）：3 向 → 4 向，这场战斗的 `is_hard_or_boss`、MCTS 预算与 potion 权重从此与 Java 的判定一致。

**`game.rs` 防御特征封顶 4 只怪**：obs[456..459] 的 `incoming` 求和改为 `.take(4)`，与 `StateEncoder` 只累计前 4 只一致。这是**刻意的部署对齐**（训练端必须看到部署端会看到的东西），已在代码注释标注。

### 2.4 反编译源码优先于任务书

子代理在实现中发现我给的 Champ/Automaton 文字序列与反编译源码有两处不一致，**它选择跟随源码并明确报告**：
- Champ：源码在 phase 2 是 `Execute → utility → utility → Execute`（`!lastMove(3) && !lastMoveBefore(3)` 强制），不是我说的 1:1 交替。
- Automaton：`numTurns` 只在 Flail/Boost 分支自增，所以 `numTurns == 4` 落在第 6 个怪物回合（去掉启动回合后是第 5 个自身回合）；我文字里的"启动回合算第 5 回合"是错的。

两处都按源码实现并写了断言。**这符合"测量先于判断"的原则，我确认接受。**

---

## 3. Python 训练侧（`slay_next/`）

提交 `aecef45`（deck_stats + train_coevolution）、`6dffc8d`（工具）。

### 3.1 卡牌语义静态表

- `SeeingRed` 升级费用 1 → 0（反编译 `SeeingRed.java:32 upgradeBaseCost(0)`）。
- 补上 `recklesscharge`（ATTACK / 费用 0，铁甲 uncommon 奖励池）与其他角色的 Strike/Defend starter —— 后者原本在 `STARTER_STRIKES_AND_DEFENDS` 集合里但**不在卡表里**，会走 fallback。
- **unknown-card fallback 从"静默"改为"响亮"**：`_FALLBACK_HITS` 计数器、`fallback_hits()`、`fallback_cards_in_deck()`、`deck_stats_diagnostics()`，训练循环里按局去重打印 `[MACRO-DECK WARNING]`。236/369 个 Rust CardId 不在表内，这个失败模式不能再无声发生。

### 3.2 事件 One-Hot（48 个事件里 9 个此前落到 "invalid"）

`_event_lookup_key()` 现在同时剥离撇号与尾部装饰（`(?)`、`!`、`.`、`:`），并新增 `EVENT_NAME_ALIASES`：

| Rust 显示名 | 索引 | 依据 |
|---|---|---|
| Bonfire Spirits | 11 | canonical "bonfire elementals" |
| Council of Ghosts | 22 | canonical "ghosts" |
| N'loth | 36 | canonical "nloth"，撇号是此前唯一的失配原因 |
| **Ssserpent** | **28** | **反编译 `Sssserpent.java:20` 声明 `ID = "Liars Game"`，即它就是 canonical 的 "liars game"** |
| The Lab | 27 | canonical "lab" |
| The Mysterious Sphere | 34 | canonical "mysterious sphere" |
| Vampires(?) | 52 | canonical "vampires"，尾部 `(?)` 已剥离 |
| We Meet Again! | 53 | canonical "wemeetagain" |
| Woman in Blue | 48 | canonical "the woman in blue" |

**关于 Ssserpent 的自我更正**：我最初 Specify 的索引是 57（"新开一个空位"）。子代理与我各自独立反编译核对时发现 `Sssserpent.ID = "Liars Game"` 且加载 `images/events/liarsGame.jpg`，**所以 28 才是正确的，原先 Java 的 `"sssserpent" -> 28` 一直是对的，只有 Python 侧坏了**。已在两端都改正为 28，slot 57 保持未分配。这是本次唯一一处"我给出的规格是错的、靠交叉验证抓到"的地方，已在报告留痕。

未命中表的事件现在记录进 `UNKNOWN_EVENT_NAMES` 并打印 `[MACRO-EVENT WARNING]`，不再静默返回 0（"invalid"）。

### 3.3 描述符特征对齐

| 项 | 修复前 | 修复后 |
|---|---|---|
| CAMPFIRE TOKE 价格 | `any(k in c for k in ["Strike","Defend","Curse"])` 子串测试：**Pommel/Wild/Twin/PerfectedStrike 被误判为基础牌**；**Clumsy/Injury/Necronomicurse/AscendersBane/Pride 被漏判** | 用真实 `TYPE_CURSE/TYPE_STATUS` + starter 集合 |
| CAMPFIRE LIFT 价格 | 硬编码 `1.0` | 读 `get_girya_counter()`，按 `(3-counter)/3` 衰减，与 Java 一致 |
| EVENT 诅咒计数 / `has_removable` | 子串测试；**`has_removable` 训练期恒为 0.0**，部署期非零（dims 420+264） | 用 `TYPE_CURSE`；`has_removable` 只排除 Necronomicurse/AscendersBane/CurseOfTheBell |
| EVENT `OFF_PASS` | 训练端从不置位 | 经 `get_current_event_options()` + 与 Java 相同的 `leave\|exit\|ignore` 正则置位 |
| SHOP 洗牌候选 | 只置 `OFF_SITEM+3` + 价格 | 额外置洗牌目标卡 ID 进 `OFF_CARD`，与 Java 的 `bestPurge` 对齐 |
| `play_coevolve_game` 返回值 | 无 | 新增 `phase` 字段供评估报告使用 |

### 3.4 工具

- `sync_parity_real.py`：注入种子从写死的 `99` 改为从快照真实 `rngs` 派生（FNV-1a 混合），并打印 RNG 普查 —— `[RNG] records carrying rng state: 5953/5953 (absent: 0); distinct rng states seen: 1788`。新增 `--strict`（默认关）在 RNG 普查异常时以非零退出；默认模式退出码不变。**这把"只验证了观测编码、没验证最脆弱一环"的漏洞补上了。**
- `eval_sim_search.py`：新增 A1/A2/A3 Boss reach / clear / died-in-boss-room 六个显式指标 + 终局 phase + DEFINITIONS 说明行；已有指标行保持原样（历史可比）。
- `monster_move_regression.py`（我改的）：回归焦点从只看 Act 1 小怪扩展到 **Guardian / Hexaghost / SlimeBoss / Champ / Collector / Automaton / Nob / Lagavulin / Cultist**；`intent_class_from_obs` 新增 `DEFEND_BUFF` 分类，使 Champ 的 Defensive Stance 与 Automaton 的 Boost 不再塌缩成 BUFF/PASSIVE；残余的 Defend/StrongDebuff/Sleep/Stun/Unknown 刻意保留为 PASSIVE 并在 docstring 里写明不可用于判定保真度。
- `tools/test_macro_feature_parity.py`（新增，484 行）：5 组检查 —— 154 张合成卡牌零 fallback；46 张卡的 (type, base, upgraded) 在运行时从反编译源码交叉解析；16 张抽牌集合与 `MacroEncoder.isDrawCard` 逐项相等；事件别名表无规范表冲突；TOKE/诅咒计数用真实类型。

---

## 4. Java 实机端（`mod/`）

提交 `2994727`。`javac --release 8` 退出 0（未打包 jar、未部署）。

- `StateEncoder.java`：`obs[13]` 改为 `max(getPowerAmount("Intangible"), getPowerAmount("IntangiblePlayer")) / 3.0f`。真实玩家侧力量 ID 是 `IntangiblePlayerPower.POWER_ID = "IntangiblePlayer"`（由 Apparition / Wraith Form / Ghost in a Jar / Incense Burner 施加），此前 obs[13] 在实机端恒 0 而训练端有 0.33/0.67/1.0。
- `StateEncoder.java` `fillDeckStats`：21 个 `Set<String>` 精确集合逐一镜像 `player.rs::encode_deckStats` 的 arms，替换所有 `name.contains("Flex")` 之类的子串匹配（Silent 的 Reflex 含 "Flex" 会被误判为力量 scaling）。子代理写了一个反射检查，解析 player.rs 全部 20 个 `matches!(c.id, CardId::…)` arms 与编译后 Java 字段比对：**20 个集合完全一致，且 20 个 Rust 计数器都有 Java 镜像**。
- `ObsDumper.java`：SYNC cost 通道不再把 `freeToPlay()` 改写成 0（它对 `freeToPlayOnce`/FreeAttack 返回 true 但不改 `costForTurn`），改为输出真实 `costForTurn`，并把 free-to-play 标记保留进新增的 `hand_free/draw_free/discard_free/exhaust_free` 四个并行数组。**未改任何既有 JSON 字段名**，Rust 解析器与 `sync_parity_real.py` 无需改动，多余键被忽略。
- `MacroEncoder.java`：`normEventKey()`（只留字母数字）把人类显示名与 live 类简单名折叠到同一键，补上 9 个缺失别名，未命中名一次性告警（`WARNED_EVENT_NAMES` 防刷屏）；类头文档重写为真实的 788 维布局（此前还写着 780-dim / floor/50 / 2-step lookahead）。
- `MacroInference.java` + `STSAIMod.java`：780→788 裁剪（会精确丢掉 `[412..420)` 那 8 维 deck stats）现在记录丢区与模型路径并在启动时显式暴露。

**两端事件别名一致性实测**（我写了一个反射检查跑真实编译类）：9 个事件的**人类写法与 live 类写法都解析到同一索引**，`canonical liars game = 28`、`accursed blacksmith = 6`、`slot57 allocated = false`。

---

## 5. 已定位但刻意未改的 4 项

### 5.1 【最高优先级】随机化怪物的首回合意图仍是确定值（`monster.rs`）

`Monster::new` 用固定种子 `0xA5A5` 做 turn-0 意图抽取，导致每个随机化怪物的**开局意图跨战斗恒定**。我用全部 build 的真实 obsdump 做了判定性测量：

```
=== Champ: 90 battles with >=3 decisions ===
  ('ATTACK','ATTACK','ATTACK','ATTACK')          x44
  ('ATTACK_DEBUFF','ATTACK_DEBUFF', …)           x15
  ('BUFF','BUFF','BUFF','BUFF')                  x13
  intent[0]: {ATTACK_DEBUFF 21, ATTACK 48, BUFF 17, PASSIVE 4}
=== BronzeAutomaton: 105 battles ===
  intent[0]: {PASSIVE: 105}
```

真实 Champ 的首回合分布（ATTACK 48 / ATTACK_DEBUFF 21 / BUFF 17 / PASSIVE 4）与反编译 `getMove` 的抽取比例（Heavy Slash 45% / Face Slap 25% / Gloat 15% / Defensive Stance 15%）吻合；而 Automaton 的 105/105 全 PASSIVE 说明**它的首回合在真实游戏里也是确定的**（启动回合），所以 sim 侧对 Automaton 反而正确。

**为什么没改**：修它需要让 turn-0 抽取消耗游戏 RNG，而 `rand_xoshiro::Xoshiro256PlusPlus` 是外部 crate、不暴露状态 peek——**没有办法只改变种子而不推进流**。推进流会平移每一局里每一个随机化后续抽取，影响面远超本次审查范围，也会让刚测出来的 30 局数字全部失效、需要完整重验。

**替代处理**：在 `Monster::new` 写了 20 行注释记录实测分布、失配原因、修法与风险评估，并加了测试 `turn_zero_intent_gap_is_documented_not_hidden` 把这个行为**钉住并命名**，使其不可能被误认为正确。多回合分布已正确，只有首个电报意图错。**这是下一版的第一优先项。**

### 5.2 Java 手写的"自杀事件选项守卫"（`AIBattleController.java:88-98`）

正则抓 "lose N HP"，当前血量 ≤ N 就跳过该选项。它（a）违反项目自己的铁律 1（严禁手写经验阈值），（b）是**只在部署期存在、训练期不存在**的行为，模型在事件房的决策会被一条它没学过的手写规则改写。

**为什么没改**：它只影响事件房，与本次要闭合的 Boss 战断层无关；在没有重训的情况下移除它可能造成真实回归，而这个取舍该由你决定而不是我替你决定。已在审查报告与本报告留痕。

### 5.3 `STATIC_CARD_DATA` 仍有 229 张卡缺席

铁甲可获取的覆盖率已完整并有测试守住；剩下 229 张全是 Silent/Defect/Watcher 等铁甲拿不到的卡，现在会走**响亮的** fallback 而不是静默的。长期方案（从 Rust `CardId::cost()/card_type()` 生成表）仍然开放。

### 5.4 训练内评估口径与门测口径的分歧

`checkpoints/coevolution/latest_macro.pt` 侧记的 `best_score=34.13` 与 `eval_sim_search.py` 的 35.53 不是同一条驱动。`eval_sim_search.py` 的指标已加显式定义，但"训练内评估也跑同一条命令"需要改 `train_coevolution.py` 的 EVAL 路径，影响训练循环语义，超出本次范围。

---

## 6. 验证证据汇总

| 验证项 | 命令 | 结果 |
|---|---|---|
| Rust 全量单测 | `cargo test --release` | **567 passed / 0 failed**（修复前同口径 566，新增 1 个 residual-gap 钉住测试） |
| Rust release 构建 | `cargo build --release` | 0 warning |
| 六副本 + dll 同步 | md5 校验 | 7 个副本同一 md5（`b0257a83…`） |
| Python 测试套件 | `pytest tests/ -q` | 155 passed / 1 skipped / **1 failed** |
| 编码对齐回归 | `tools/test_encoding_parity.py` | ALL PASSED |
| 宏观特征对齐（新增） | `tools/test_macro_feature_parity.py` | ALL 5 CHECKS PASSED |
| 实机观测保真度 | `tools/sync_parity_real.py --build 2026-10-01` | **99.8% bitwise-clean（5941/5953），与修复前完全一致 → 无回归**；RNG 普查 5953/5953 携带真实 rng 状态、1788 个不同状态 |
| Java 编译 | `javac --release 8` | 退出 0 |
| Java/Python 事件别名一致性 | 反射检查（两端 9 事件 × 人类/类名两种写法） | ALL 9 AGREE |
| 30 局仿真评估 | `eval_sim_search.py --games 30 --mode search` | Act 1 Boss 死亡率 3.4%→**16.7%**；Act 2 Boss 到达口径已可比；Boss 层 16/33/50 |
| Boss 机制 vs 真实序列 | `monster_move_regression.py` | Champ 新增 `BUFF,BUFF` 906（此前 0）→ Gloat 生效；Automaton 新增 `BUFF,BUFF` 1929 + `PASSIVE,PASSIVE` 892 → Boost/启动回合生效 |

**关于唯一失败的 pytest**：`tests/test_relic_card_synergy.py::test_weight_grafting_identity_latest_macro` —— 它用自己手搓的 `LegacyScorer` 加载 `latest_macro.pt` 的 ema，而该 checkpoint 在 commit `44d89a9`（本次之前）就带了 `context_embed.weight`/`context_norm.*`。该测试不引用我改的任何文件（grep 零命中），**用 `git stash` 回退到 master 同样失败，属既有失败，与本次改动无关**。

---

## 7. 我没有做的事（以及为什么）

1. **没有部署**：未运行 `scripts/deploy_model.py`、未重打 jar、未改 `mod/src/main/resources/*.onnx` 与 `buildinfo.properties`。源码改动 + 重编译引擎已就绪，但**部署是一个外向的、影响真实游戏客户端的动作**，应由你确认后执行。当前 jar 的 buildinfo 仍是 `epoch2-v4-context-20k-search` / `1eb5a1868a850f46`，与旧源码对应——这是自洽的。
2. **没有重训**：特征口径变了（事件 one-hot、TOKE、LIFT、curse 计数、event PASS、卡牌成本表），需要重训才能让模型吃到修正后的分布。当前 checkpoint 与旧 jar 仍然是匹配的一对。
3. **没有跑双批门测**：需要 5 个 Steam 实例与真实客户端，属于你的操作。
4. **没有修 §5 的 4 项**：理由见各节。

---

## 8. 建议的下一步顺序

1. **确认并部署本分支**：`python scripts/deploy_model.py --tag <新tag>`，然后跑 2×25 局双臂门测（search + pure）。**先做这个**，因为本次修正里收益最大的三条（牌序、misc_info、地图几何）都是纯逻辑/纯环境修正，不需要重训就能反映到实机成绩上。如果实机平均层数明显上移，说明诊断路径对了。
2. **重训**：用重训后的 checkpoint 再跑一轮门测。注意 §5.1 的首回合意图缺口仍会在训练里注入一个错误的先验（每个 Boss 的开局是固定的），所以理想顺序是先做第 3 步再重训。
3. **攻 §5.1 首回合意图**：唯一正确的修法是让 turn-0 抽取消费游戏 RNG。建议单独一个分支做，改完必须完整重跑 `cargo test --release` + 30 局评估（数字会变，需要重新建立基线），并同步更新 `monster_move_regression.py` 的期望分布。修完后仿真 Champ 的首回合分布应逼近 `{ATTACK≈54, ATTACK_DEBUFF≈21, BUFF≈17, DEFEND_BUFF≈16}`。
4. **决定 §5.2 的人工守卫去留**：这是铁律合规问题，也是训练/部署行为一致性问题，需要你拍板。

---

## 9. 提交清单

| 提交 | 内容 |
|---|---|
| `7bc5d58` | docs: 只读审查报告 |
| `a96e757` | fix(rust): 实机搜索路径（牌序/misc_info/RNG/投票）+ 每幕地图几何 + Boss 机制保真度、防御特征封顶 4 怪 |
| `aecef45` | fix(macro): 训练侧卡牌/事件语义对齐真实游戏 |
| `2994727` | fix(mod): Java 编码器对齐（IntangiblePlayer、精确卡牌集合、事件别名、cost 通道、780 裁剪告警） |
| `6dffc8d` | test+fix(tools): 跨端指标定义、真实 RNG 验证、Boss 回归覆盖、新增宏观特征对齐测试 |
| `9b55799` | build(engine): 同步重编译后的 native search dll 与审计脚本 |

工作树 clean。合回 `master`：`git checkout master && git merge --ff-only fix/train-vs-real-parity`。

---

# 附章：独立审查结果与整改（2026-10-01 追加）

一个独立审查代理（未经我参与、未复用实现者的上下文）对上面 6 个提交做了对抗性审查：**Q1 逐条核验 10 项主张、Q2 亲自重跑全部回归、Q3 找漏**。它的结论是「源码质量高、无回归、但 F1 阻塞部署」。以下是它的发现与我的处置。

## A. 审查确认无误的部分（不必再审）

以下 10 项经审查逐行核对为 **CONFIRMED**：确定化洗牌顺序保留、`jni_bridge` 扎根决策与 JSON 兼容性、`misc_info` 15 类位布局（12 类逐一比对）、每幕地图几何、Champ 重写（含 `50%` 边界与 phase-2 强制 Execute）、Automaton 状态机（实测执行序 = 源码字节级一致）、`obs[456..459]` 封顶 4 只、Python/Java 事件别名表逐索引一致、`deck_stats` 三处改动、以及 §5.1 对 `rand_xoshiro` 无法 peek 状态的判断。

回归侧审查独立复现：**Rust 567/567 通过**、`pytest 155 passed / 1 skipped / 1 failed`（并用干净 master checkout **证明该失败为既有**）、实机观测保真度 99.8% 无恶化、Java 编译通过、两种评估模式的 Boss 层都是 16/33/50。Boss 机制改善（Champ `BUFF,BUFF` 906、Automaton `BUFF,BUFF` 1929 + `PASSIVE,PASSIVE` 892）也按报告复现。

## B. 审查发现的问题与处置

| # | 严重度 | 问题 | 处置 |
|---|---|---|---|
| **R1** | 当时判为 HIGH，**实际降级** | **第 8 个引擎副本漏同步**：`mod/src/main/resources/win32-x86-64/sts_native_search.dll` 仍是修复前构建（md5 `d6cf6c44`，9 月 30 日），而我同步的 7 个副本都是新构建。项目的六副本铁律**没有列出这个路径**，所以没有任何机制会抓到它。 | ✅ **已修**，8 个副本全部同步并校验同一 md5。**但要更正审查的一个判断**：它说这是"jar 实际打包的二进制"——不成立。我核对了 `D:\...\stsai-mod.jar` 的 namelist，里面只有 `onnxruntime` 的两个 dll，**没有** `sts_native_search.dll`；`build_mod.ps1` 也不打包它。实机端 `SearchClient.java` 的候选路径里真正命中的是工作目录和 `c:/made_in_AI/slay/sts_native_search.dll`（根目录那份，**我是同步了的**）。所以这是**构建卫生隐患 + 未来若改为从 jar 提取就会踩雷**，不是本次的实机断链。仍必须修，因为同类事故这个项目已经发生过多次。 |
| **R2** | MEDIUM-HIGH | **`sync.rs::apply_player_powers` 不认 `intangibleplayer`**。Java 侧 `obs[13]` 已改成同时读两个 ID，但注入路径还只认 `"intangible"`——结果是 Java 编码的 obs 有 `obs[13]≠0`，而 MCTS 实际重建的战斗里 `player intangible == 0`，Intangible 下的每个回合都被错估。这正是审查报告 B2 的后半段，我漏了。 | ✅ **已修**：`"intangible" \| "intangibleplayer"`。 |
| **R3** | MEDIUM | **审计发现 M5（商店描述符/执行索引错位）我记录了但没实现**。`get_current_shop_items` 仍返回 `.filter(!sold)` 的压缩列表，而 `get_valid_shop_choices`/`execute_shop_action_with_target` 用固定索引。审查实测：买掉 `red_cards[0]` 后，动作 1 的描述符指向 `red_cards[2]`、实际买的是 `red_cards[1]`。我在审计报告里写了这一条，却在实施清单里漏掉了它。 | ✅ **已修**：去掉压缩，索引与执行空间对齐。**实测验证**（seed 80）：动作 1 的描述符名 `"Flex"` 与实际买到的卡 `['Flex']` 相同。 |
| **R4** | MEDIUM | **CAMPFIRE TOKE 价格把 STATUS 也算进去了**。Java 的 TOKE 只测 `type == CURSE`；我让 Python 用 `TYPE_CURSE, TYPE_STATUS`，导致牌里有 Wound/Dazed/Slimed/Burn 时训练端读数比部署端高 `count/30`——就是"训练期见过、部署期没见过"的典型毛病。 | ✅ **已修**：改为 CURSE only。**实测**：2 个 starter + 5 个诅咒 = 7，Wound/Dazed/Slimed 已排除。 |
| **R5** | LOW-MEDIUM | `monster_move_regression.py` 的 DEFEND_BUFF 判别阈值 `block/50 > 0.5` 即 **>25 格挡**，而 Champ Defensive Stance 只有 15、Automaton Boost 9、Guardian Close Up 10——**这个分类永远不可能触发**，我在修改报告里"不再塌缩成 BUFF/PASSIVE"的说法不可观测。 | ✅ **已修**：阈值改为"有任何格挡"，并注释说明为何用相对量。 |
| **R6** | LOW | 4 处失效注释/文档：`eval_sim_search.py` 的代码注释仍在宣称仿真地图短 1~2 行、Boss 房死亡不会计入（与同文件运行时打印的 SIM NOTE 和新的每幕几何直接矛盾）；两处 Python docstring 仍写着"`py_binding` 未暴露该 getter"（getter 本次已加）。 | ✅ **已修**。 |
| **R7** | LOW | `jni_bridge.rs` 的 `avg_dist` 成为死代码（多数票 argmax 回退被删后没人读了）；`test_fast_lethal_and_jni.rs` 多了 2 个 unused import 警告（本次引入）。 | ✅ **已修**。 |
| **R8** | LOW | 2 个测试覆盖缺口（审查用变异测试证明）：`STARTER_STRIKES_AND_DEFENDS` 变动完全无测试捕获（MUT-E 通过）、累计 fallback 计数器未钉住（MUT-F/F2 通过）。 | ✅ **已补 3 个测试**，并**用变异测试验证测试本身有效**（MUT-E 现在 exit 1）。 |

另有一项**已确认不是问题**：`ObsDumper` 新加的 `*_free` 四个数组目前无消费方。写入侧是为了不丢失 `freeToPlay()` 信息而刻意保留的前向兼容字段，已在代码注释说明，不算死载荷。

## C. 审查漏掉 / 判断有误的地方

为免误导后续维护者，明确记下审查本身的两处不准：

1. **R1 的"jar 实际打包"判断错误**（见上表）。我核对了 jar 内容、`build_mod.ps1`、`SearchClient.java` 的 8 个候选路径三者，实机加载的是根目录那份。
2. **R8 对 `sync_parity_real.py` 的 RNG 改动评价偏低**。它说"这个种子改动根本不是回归守卫，工具仍 exit 0"。这是事实但不是缺陷：`sync_battle_encode` 是**观测编码**，本来就不消费 `rng_seed`（`sim_idx=0` 不再洗牌后更是如此），所以观测保真度当然不受种子影响。那条改动的目的从来不是守护观测保真度，而是让**注入路径**用真实 RNG；而注入侧的那一半**有测试钉住**（`sync::tests::rng_state_mixes_into_the_search_seed`，审查也确认了）。审查正确指出的实质缺陷是 `--strict` 不会因"派生种子全同"而失败（`rng_majority_reuse` 统计的是 dump 的 rng 状态而非派生种子）——已在代码注释中写明这是诊断量而非断言。

## D. 审查列出的"审计项消失清单"——逐条对账

审查指出审计报告 §3 的 4 项在修改报告里既未修也未列入 §5，这是对的，是我的疏漏不是有意跳过。逐条交代：

| 审计原项 | 状态 | 说明 |
|---|---|---|
| §3.1-2 仿真端"胜率"= 无三钥匙时打赢 Act 3 Boss | **未修，现补登记** | `full_run.rs` 的 `phase = Victory` 分支未改。它影响"胜率"这一行的跨端可比性（实机真胜率 1/99，仿真 25%）。修它需要重新定义仿真端的终局判定，属训练语义决定，**留给下一版**。 |
| §3.1-5 最近 6 个 tag 无双臂对照 | **未修，流程问题** | 已在 §4.6 与 Q&A 中列为必须恢复的纪律。 |
| §3.1-6 `best_floor >= 25.0` 自动生产部署 | **未修，现补登记** | `train_coevolution.py` 训练循环可直接把 ONNX 写进 `mod/src/main/resources/`，绕过 `deploy_model.py` 的 buildinfo 自证。**这与铁律 5 直接冲突，建议下一版加环境变量硬闸**。 |
| §3.3-5 `test_champ_collector_fidelity.py` 名不副实 | **未修，现补登记** | 仍是 29 行无保真度断言。已在上一轮把覆盖补在 `monster_move_regression.py` 与 `test_macro_feature_parity.py`，但那不是同一个文件。**下一版 P2 第 7 项**。 |

## E. 用户决定（2026-10-01，追加）

1. **Java 手写「自杀事件选项守卫」→ 保留，登记为安全联锁。** 接受"保留 + 量化 + 明确退役条件"的方案：它继续作为部署期兜底，但必须在代码里注册为已知的训推差异源，并补上退役条件。**下一步**：用实机 telemetry 统计它的触发频率（当前 25 局里有几次是靠它跳过致命选项），只有当宏观模型在同类决策上不再亏损时才退役。
2. **上线顺序 → 先部署、再重训。** 重训参数 `--games 20000 --batch 64 --workers 16 --mcts-sims 50 --eval-every 512`。我的评估：batch 64 相比上次的 32 更新步长翻倍、更新次数与同步点减半，吞吐更优但单步策略漂移更大，**前 2000 局应视为适应期**；`--mcts-sims 50` 保持不变是对的（一次只动一个变量）。额外提醒：训练内 Track 2 的软门控 `max(24.0, cur_best_fixed - 2.0)` 在地图修正后余量变小，若过不了闸日志会再出现 `Dynamic Search: SKIPPED`，那不是没评估。
3. **建议重训前先跑一次 30 局 search 基线**，把本轮的 35.53（12 局子集 38.75）固定下来，否则无法判断重训是改善还是回到旧口径。

## F. 本轮追加后的最终状态

- 提交：`91fdecf`（审查整改：八副本同步 / IntangiblePlayer / 商店索引 / Louse 名映射 / 死代码）、`8c025dc`（TOKE CURSE-only / 3 个新测试 / 失效注释）。
- `cargo test --release`：**567 passed / 0 failed**；`cargo build --release` 0 warning。
- `pytest tests/ -q`：155 passed / 1 skipped / 1 既有失败。
- 实机观测保真度：**99.8%（5941/5953），与修复前完全一致，无恶化**。
- 12 局仿真评估：Boss 层 16/33/50，`reach − clear == died-in-boss-room` 两端成立。
- 商店索引错位已实测修好；TOKE 已实测为 CURSE-only；变异测试证明新测试有效。
- **8 个引擎副本同一 md5**（`338de253cc525545fed37f50240cc432`）。
- 工作树 clean。
- **仍未部署**：未运行 `deploy_model.py`、未重打 jar、ONNX 与 `buildinfo.properties` 未动。

---

# 附章 2：双臂门测机制化 + Boss 机制回归测试（2026-10-01 追加）

针对 §D 里两条"未修，现补登记"的悬留项（`sec.3.1-5` 最近 6 个 tag 无双臂对照、
`sec.3.3-5` `test_champ_collector_fidelity.py` 名不副实）的落实。**未提交**，只改了
`scripts/real_gate.py`、`tools/test_champ_collector_fidelity.py` 与本文这一节。

## A. 双臂门测：从"纪律"变成"机制"（审计 sec.3.1-5 闭环）

`real_gate.py` 此前只有 docstring 里的"GATE RULE 2"，没有任何强制力——最近 6 个 tag
全部是 `mode=search` 而没有同权重 pure 臂，没有任何东西会拦住。

1. **预检（pre-flight）**：`mode == "search"` 时，先读 DEPLOYED jar 的
   `buildinfo.properties`，在 `logs/real_gate_history.json` 里找**同权重**
   （`onnx_sha` **且** `macro_onnx_sha` 都相同）的 `pure` 条目。找不到就**拒绝运行**
   并打印确切的替代命令；`--allow-unpaired` 才放行（反向不要求：pure 臂可以单独存在）。
   配对按两个 ONNX 哈希走：只换宏观头不换战斗头也要能被抓到。
2. **`--dual`（推荐路径）**：连开两批 `total/2` 局 search + `total/2` 局 pure，**同一个
   部署 jar、同一份权重、顺序执行**（两个 arm 不能并发抢同一批实例目录），同 `pair_id`
   记录两条 entry，并排打印 search-vs-pure 对比表与 `[GATE] search-pure = ...` 差值行
   （平均层数 / boss 到达率 / act1 清除三个口径）。`--dual` 就是产生"下一批 search 预检
   所要求的那条 pure 记录"的方式，所以它自己不做预检拒绝。
3. **`--dual --dry-run`**：打印两个 arm 的确切命令、环境变量、`pair_id` 以及将写入的
   history 条目，**不启动游戏、不写历史**（不跑 `parallel_real_run.py`，不会拉起 Steam）。
4. **`--check-only`**：校验整份 history，列出所有"search 无同权重 pure 臂"的条目，
   有则 exit 1（CI / 预检脚本可用）。
5. **记录内容**：两条 entry 都带 `pair_id`，并互相写入 `paired_arm`（n / avg_floor /
   boss_reach / act1_clear / max_floor / tag / mode / date），以后读一条就能看到差值，
   不必回读两条。历史 schema **只加不减**：`arm_games`、`paired_arm`、`pair_id`、
   `macro_onnx_sha` 均为新增键，旧读者照常工作。

现值：`--check-only` 报 **13 条** unpaired search（含最近 6 个 tag：
`epoch2-v4-context-20k-search`、`fidelity24-epoch2-20k`、`epoch2-v4-ppo-38.7-search`、
`-b2`、`epoch2-v2-eval28.4-search-unified` x2），exit 1。

## B. Boss 机制回归测试（审计 sec.3.3-5 / roadmap P2-7 闭环）

`tools/test_champ_collector_fidelity.py` 从 29 行、零保真度断言（只查 `SIM_VERSION` 和
两个 `len(dist)`）重建为 17 项机制断言，每条都带反编译 `file:line` 引用，断言 A0 值并注明
A4/A9/A19 差异。测试通过解码 460 维 obs（`game.rs::encode_state`）驱动 `RustBattleEnv`，
风格对齐 `tools/test_encoding_parity.py`（`main()` + `[OK]` + 末尾 `ALL ... PASSED`，exit 0）。
obs 看不到的能力（阈值累计、无 UNKNOWN/STUN 位、无怪物力量数值）改用"位置/伤害足迹"或
`monster.rs` 常量交叉核对来测。

- **Champ**：Defensive Stance = +15 Block + Metallicize 5 且锻造上限 2 次
  （Champ.java:70-71,83,174-178）；Gloat = +2 力量（:76,196-199，13 次观测全部 +2）；
  Taunt 落在每 4 回合的第 4 次 roll（:266-270）+ Weak2/Vuln2（:203-204）；Heavy Slash
  **绝不连续两次**（:290-294，67 次采样 0 次重复）；半血 Anger 是 BUFF 且 +6 力量
  （:156-166,164）；phase 2 的 Execute 是"强制 → 两个 utility → 再 Execute"而非 1:1 交替
  (:261-265)，Execute = 10 x 2（:60,69）。
- **Bronze Automaton**：存在 startup 回合且电报 UNKNOWN（:142-147）；循环
  startup -> Flail(7x2) -> Boost -> Flail -> Boost -> HYPERBEAM(45) -> Stun，HYPERBEAM
  落在第 6 个怪物回合（:142-167,148-151）；orb 的 Stasis 偷牌、死亡还牌
  （BronzeOrb.java:68-70,82-87，StasisPower.java:38-45）。
- **TheCollector**：回合 1 召唤 2 只 TorchHead（:118-126）；第 4 回合"You are Mine!"
  各 3 层 Vulnerable/Weak/Frail（:62,144-153）。
- **TheGuardian**：累计伤害达 30 才切模式（:50，实测 21 不切、39 切）；Defensive Mode
  +20 Block（:65,232-243）+ Close Up 点燃 Sharp Hide 3（:67,176-184，实测玩家被反伤 3）；
  阈值每次 +10（:54,238，同一 32 伤害第一次切、第二次不切）。
- **Hexaghost**：回合 1 Activate 确定性且不消耗随机（:212-215，8 个 seed 开局逐位相同）；
  Divider = playerHP/12 + 1、6 段（:144-146，80/12+1 = 7）；Sear 6 + 1 Burn（:55,58,175-179）；
  `orbActiveCount` 驱动 Sear -> Tackle -> Sear -> Strengthen -> Tackle -> Sear -> Inferno
  （:217-245）。
- **引擎常量交叉核对**：Guardian 阈值 30/+10、Champ 锻造 5/15、Anger +6、Automaton
  beam 45@turn 4 与 `monster.rs` 声明的常量逐项相等。

**变异测试（证明测试真的有效）**：把测试里的期望常量各自改坏，跑 25 个变异，
**25/25 都被抓到**（exit 1），原文件未动（改的都是 `tools/_mutant_tmp.py` 副本：
Champ 锻造 15/5/上限、Gloat +2、Anger +6、Taunt 4、Execute 10/2hits、Flail 7、
HYPERBEAM 45、Boost 3/9、beam turn 4、Orb Beam 8、Guardian 30/+10/20/SH3、
Collector 3、Hexaghost Sear 6/Burn 1/Tackle 5/Divider 12/Inferno 2/Strengthen 2）。
过程中发现并修掉 6 处"断言写死字面量"的假阳性（如 `kinds[5] == "BEAM51"`），
现在全部从常量推导。

## C. 可见的引擎近似（[GAP]，不静默跳过）

测试末尾会打印 10 条 `[GAP]`：obs 无 UNKNOWN/STUN 位（Automaton startup 与 post-HYPERBEAM
Stun、Collector spawn、Hexaghost Activate 全塌缩成"全 flag 黑 + 0 伤害"，只能按位置断言）；
obs 无怪物力量数值（只有存在位，力量靠攻击意图伤害反推）；Champ Anger 边界用 `<=` 而源码
是 `<`（Champ.java:256）；Anger 的 RemoveDebuffs 只清了 Vuln/Weak/Poison（:162 是全清除）；
Automaton 开局 3 层 Artifact 未建模（BronzeAutomaton.java:96）；**两只 orb 是随战斗构造
而不是 startup 回合 SpawnMonster 出来的**，因此 Beam 早一个怪物回合落地（BronzeAutomaton.java:109-115，
startup 回合本身是保真的，audit sec.1.6 抱怨的"Hyperbeam 早两回合"已修）；
Hexaghost Inferno 的 Burn 升级被近似成 +3 张 Burn（BurnIncreaseAction.java:27-46）；
TorchHead 与 BronzeOrb 都落在怪物 id 59（Java UNKNOWN_MONSTER_ID），召唤只能按数量断言；
Collector 的 REVIVE 分支未建模（:154-163）。

## D. 本轮验证

- `python tools/test_champ_collector_fidelity.py`：exit 0，17 项 `[OK]` + 10 条 `[GAP]`。
- 25 个常量变异全部 exit 1（见上）；原文件未被改动。
- `python scripts/real_gate.py --help`：exit 0。
- `python scripts/real_gate.py --check-only`：13 条 unpaired search，exit 1。
- `python scripts/real_gate.py --dual --dry-run 50 5 <tag>`：打印两批 arm 的确切命令
  （`STSAI_SEARCH=1` / `=0`），未启动游戏、未写历史。
- `python scripts/real_gate.py 5 5 <tag> search`：预检拒绝，exit 2，未启动游戏。
- `--dual` 全路径用 mock `run_parallel` + 临时 history 文件验证过一次：两条 entry
  同 `pair_id`、`paired_arm` 互写、schema 是旧键的超集、差值行正确。
- `pytest tests/ -q`：**155 passed / 1 skipped / 1 failed**，失败项仍是既有的
  `test_weight_grafting_identity_latest_macro`（与上一轮一致，非本次引入）。
- **未**运行 `parallel_real_run.py`（会拉起 Steam 实例），**未**部署、**未**提交。
