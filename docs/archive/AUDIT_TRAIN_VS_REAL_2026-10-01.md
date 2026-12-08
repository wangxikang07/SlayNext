# 训练/评估环境 vs 实机环境 一致性审查报告

> **审查人**：Claude（代码审查 + 实测，未修改任何源码）
> **日期**：2026-10-01
> **对象 Tag**：`epoch2-v4-context-20k-search`（构建时间 2026-10-01 12:51:16，onnx_sha `1eb5a1868a850f46` / macro `ace142cb1fd3843a`）
> **代码基线**：`master` @ `3583139`
> **交付物**：本文档（只读审查报告 + 建议，无代码改动）

---

## 0. 结论摘要（TL;DR）

用户的两个核心假设都需要拆分回答：

**假设 2（"实机端读不到和训练一样多的数据"）→ 基本不成立。**
我用 5,953 条实机决策点（当前部署 jar 产出）做了全维度对比：**Rust 引擎对同一实机状态的 460 维战斗观测复编码，458/460 维与 Java 实机编码完全一致**，且部署的 ONNX 与训练端 EMA 权重在 3,000 条真实观测上最大偏差 0.0037（仅为 dump 的 4 位有效字精度造成）。也就是说：**模型在实机端读到的数据量、维度和数值与训练评估端是一致的**，宏观 788 维的输入布局、归一化常数、卡牌/遗物/事件词表也是逐位对齐的。真正的问题不在"读不到数据"。

**假设 1（"训练评估环境和实机不同"）→ 成立，而且是主因，但要害不在观测，而在"环境本身的几何"和"搜索走的是另一条代码路径"。**

我用 30 局仿真评估 + 99 局近期实机 run 做了对比，发现三层递进的问题：

1. **仿真端的每一幕地图比真实游戏短**。仿真端 `DungeonMap::generate` 固定 15 行，第 2 幕 Boss 在第 **32** 层、第 3 幕 Boss 在第 **48** 层；而真实游戏（5,953 条实机观测 + 1,389 个 run 文件实证）第 2 幕 Boss 在 **33** 层、第 3 幕 Boss 在 **50** 层。这直接导致一个**测量口径事故**：`floor >= 33` 这个指标在仿真端的含义是"已经打过第 2 幕 Boss"，在实机端的含义是"进入第 2 幕 Boss 房"——**两个不同的事件被当成同一个指标比较**，这就是交接文档表格里"Act 2 Boss 到达率 56.7% vs 56.0%，吻合度 98.8%"这种假象的来源。
2. **Boss 战死亡率实测差 2～5 倍**（详见 §1.4）。这是 37.33 层 vs 30.88 层的真正缺口所在。
3. **实机 JNI 搜索路径与仿真搜索路径是两套语义**。实机端每一动都在把一个**被随机洗过牌的牌库**和**一个丢失了 `misc_info` 的怪物**喂给 MCTS；仿真端搜的是真实牌序、真实状态的确定性对局。实测：**8.9% 的实机战斗决策，三种确定化投票出来的动作与"单次扎根搜索"给出的动作不同，且替换幅度很大**（如动作 4→18、75→40、16→40）。

---

## 1. 第一部分：训练/评估环境 vs 实机环境

### 1.1 已实测：战斗观测 460 维 —— 三端编码是干净的

**方法**：取 `_sts_instances/p*/obsdump.jsonl` 中当前部署 jar（build `epoch2-v4-context-20k-search|2026-10-01 12:51:16`）产出的 5,953 条真实决策记录（每条含 Java 实机写入 ONNX 的完整 460 维 obs、mask、logits、state snapshot），用 `sts_rust_engine.sync_battle_encode` 走"Java 快照 → SYNC 协议 → Rust 重建 → encode_state"的全链路复编码，逐维对比。

```
[RESULT] checked=5953 bitwise-clean=5941 (99.8%) mask-divergent=0
[RESULT] most-mismatched dims:
    dim  71 [deck-stats   ] x12
    dim 121 [card-window  ] x1
    dim 113 [card-window  ] x1
```

历史全量 183,514 条只有 54.0% 干净率，但那是**旧 jar 的污染**（旧 jar 只写 3 个药水位、把 Time Warp 写成二值 1.0、不点 DEFEND_BUFF 的 buff 标志）。**只有新 tag 的 5,953 条反映当前源码**。

结论：460 维战斗观测的三端布局、区域划分、归一化常数（/5 energy、/100 block、/20 str-dex、/5 vuln-weak-frail、/3 dark_embrace、/367 card id、/50 block、/5 hits、整套 0.04~1.00 药水阶梯、32 位遗物模式链）完全一致，动作 mask 也一致。

**残留 2 处已确认缺陷（影响小但方向明确）：**

| 编号 | 维度 | Rust | Java | 实测影响 |
|---|---|---|---|---|
| B1 | 456..459（防御特征） | 对**所有存活怪物**求和 `incoming` | 只对**前 4 只**存活怪物求和 | 5 只以上存活怪物的战斗（183,514 条中 503 条，0.27%，集中在 Act 1 第 4~14 层的史莱姆/虱群）两端求和差 1 只怪的伤害。训练端读到的威胁值偏高。示例：real 0.1389 vs sim 0.2083。 |
| B2 | 13（玩家 Intangible/3） | `player.intangible` 由 Apparition / Wraith Form / Incense Burner 置位 | `getPowerAmount(player, "Intangible")`，而**真实玩家侧力量 ID 是 `IntangiblePlayer`**（见 `decompiled/.../powers/IntangiblePlayerPower.java:16`） | obs[13] 在实机端**恒为 0**，训练端却有 0.33/0.67/1.0。这是典型的"训练期有、部署期永不出"的单边盲特征。JNI 注入路径 `sync.rs::apply_player_powers` 同样只认 `"intangible"`。 |
| B3 | 70/71/72 + 手牌 cost 位 | — | Java 读 `c.costForTurn`，而 SYNC 协议（`ObsDumper.costList`）写 `freeToPlay() ? 0 : c.costForTurn`；`freeToPlay()` 对 `freeToPlayOnce`/FreeAttack 返回 true 但不改 `costForTurn` | 12/5,953 条（0.2%）只影响**注入/搜索路径**，不影响训练。 |

另外 Java `fillDeckStats`（StateEncoder.java:705-712）用 `.contains(...)` 子串匹配卡牌 ID，Rust 用精确枚举匹配：`"Reflex"` 含 `"Flex"` 会被 Java 误判为力量 scaling 牌（obs[73] +0.10）。当前纯铁甲 run 未触发，是潜伏雷。

### 1.2 已实测：模型权重与 ONNX 的训推一致性 —— 干净

对 3,000 条真实观测做了三方对比：

```
PyTorch(EMA) - Java(ONNX at runtime)   mean|d|=0.00010  max|d|=0.00367
ONNX file  - Java(ONNX at runtime)     mean|d|=0.00010  max|d|=0.00365
PyTorch(EMA) - ONNX file               mean|d|=0.00000  max|d|=0.00006
argmax agreement ONNX vs Java: 99.93%
```

且 `deploy_model.py` 导出的是 `ckpt["ema"]`，`eval_sim_search.py` 加载的也是 `ck_m["ema"]`——**两端用的是同一份权重**。jar 内 `ai_model.onnx` / `macro_model.onnx` 与 `mod/src/main/resources/` 逐字节一致，`buildinfo.properties` 的 sha 与文件 sha 一致。**部署链路没有问题，训练端与部署端跑的是同一个网络。**

唯一值得记的一点：argmax 上，PyTorch 与 Java logits 的一致率 85.67%、ONNX 与 Java 99.93%。差值本身只有 6e-5，说明**大量决策点的 top-1/top-2 logits 差异极小**——这解释了为什么后面 §1.5 的搜索扰动会造成这么大的动作翻转。

### 1.3 【核心发现 · 测量口径】仿真端每一幕比真实游戏短，导致跨端指标不可比

**仿真端几何**（`slay_next/rust_engine/src/map.rs:38` `let height = 15;` + `full_run.rs:527` `self.current_floor += 1`，每选中一个节点 +1 层）：
- Act 1：层 1..15，Boss 在 **16**
- Act 2：层 17..31，Boss 在 **32**
- Act 3：层 33..47，Boss 在 **48**

**真实游戏几何**（实测自 obsdump，5,953 条）：
- Act 1：战斗层 1..14，Boss 在 **16**，`floors_to_boss = (16-floor)/16`（floor 13→0.1875、14→0.125、16→0 ✓）
- Act 2：战斗层 18..31，Boss 在 **33**（floor 31→0.125、33→0 ✓）
- Act 3：战斗层 35..49，Boss 在 **50**（floor 35→0.9375、50→0 ✓）

即 **Act 2 差 1 层、Act 3 差 2 层**。（说明：真实游戏侧 `AbstractDungeon.MAP_HEIGHT` 也是 15，多出来的层来自幕间过渡/Boss 奖励房占用的 `floorNum`，本次未继续深挖其机制；以上是**实测层数**，不是推测。）后果：

1. **`floor >= 33` 这个指标两端是两个不同事件。** 仿真端跑 `eval_sim_search.py` 输出 `Act 2 Boss Reach: 56.7% (floor>=33)`，含义是"已经杀死 Act 2 Boss"（因为仿真端 Act 2 Boss 在 32 层，死在里面记为 32）；实机门测的 `act2_boss_reach` / 交接文档的 `>= 33` 含义是"进入 Act 2 Boss 房"（死在房里也记 33）。**所以交接文档 §6 表格里"Act 2 Boss 到达率 56.7% vs 56.0%，吻合度 98.8%（绝对吻合）"是一个巧合，不证明任何保真度。**
2. 仿真端 run 更短 → 同样的"技术进度"，仿真端层数天然偏低。**37.33 vs 30.88 这个 17% 的差距是被低估的，不是高估的。**
3. `floors_to_boss`（战斗 obs[25]）与 `obs[3]=floor/60`（宏观）、营地 `OFF_SPRICE`（recall = floor/50）在两端用的是**同一套常数（16/33/50/56）**，而这套常数只对真实游戏正确。仿真端自己的 Act 2/3 Boss 在 32/48，所以训练期这个特征在 Boss 房里永远不落到 0（会在 32 层拿 0.0625、48 层拿 0.125），部署期却正确落到 0。**训练特征存在系统性偏移。**
4. 仿真端 Act 3 被砍掉两层，意味着"Act 3 道中练得更少"。

### 1.4 【核心发现 · 实测】Boss 战死亡率差 2～5 倍

我把当前 checkpoint 用交接文档给出的同一条命令复跑了 30 局：**avg 37.33 / median 46.5 / win 6/30 / A1 clear 93.3% / (>=33) 56.7%**，与交接文档完全一致 → 仿真端数字可复现，不是偶然。然后和近期 99 局实机 run（>= 2026-09-29，avg 29.45 / median 33.0）对齐比较：

| 事件 | 仿真端（30 局） | 实机端（99 局） | 差距 |
|---|---|---|---|
| 进入 Act 1 Boss 房 | 29 局 | 93 局 | — |
| **死在 Act 1 Boss 房** | 1（3.4%） | 17（18.3%） | **5.4×** |
| Act 1 通关率（>=17） | **93.3%** | **76.8%** | −16.5pp |
| 进入 Act 2 Boss 房 | 21 局 | 51 局 | — |
| **死在 Act 2 Boss 房** | 4（19.0%） | **30（58.8%）** | **3.1×** |
| 通过 Act 2 Boss | 17 局 | 21 局 | — |
| 进入 Act 3 Boss 房 | 15 局 | 8 局 | — |
| **死在 Act 3 Boss 房** | 9（60.0%） | 7（87.5%） | 1.5×（实机样本小） |
| 最终胜率 | 20.0% | **1.0%**（1/99） | 20× |

实机端 33 层 30 连死的元凶：`Automaton` 12 / `Collector` 10 / `Champ` 8；Act 1 Boss 死因：`The Guardian` 7 / `Hexaghost` 6 / `Slime Boss` 4。

**道中是完全对得上的**（Act 1 进 Boss 率 96.7% vs 94%，Act 3 道中死亡率两端同量级），**断层全部压在 Boss 房内**。这是"训练评估环境与实机不同"最直接的实证。

### 1.5 【核心发现 · 实测】实机 JNI 搜索路径与仿真搜索路径是两套语义

这是我最想让你注意的一条。仿真端（以及训练期的 DAgger teacher）调用 `py_binding.rs:587 get_battle_mcts` → `mcts.search_with_prior(b, seed, prior)`，`b` 是引擎**自己的活战斗状态**，牌库是玩家**真实的、有序的**牌库。

实机端走 `nativeSearch`（`jni_bridge.rs:324`）：
```rust
let num_dets = if state.draw_pool.len() >= 2 { 3 } else { 1 };
let sims_per_det = n_sims;              // 每个确定化都跑满 simulations
for d in 0..num_dets {
    let game = Game::from_sync_state(&state, d as u64);   // ← 每次都重洗牌库
    ...mcts.search_with_outcome(&game, d_seed, prior.as_deref());
}
// 三票多数决；不过半则退回平均访问分布 argmax
```

而 `sync.rs:494-497`：
```rust
// DETERMINIZATION: shuffle the unknown-card pool with this sim's seed.
let mut draw: Vec<Card> = s.draw_pool.iter().map(|c| c.card()).collect();
draw.shuffle(&mut rng);                  // ← 连 sim_idx == 0 也洗
player.draw_pile = draw.into();
```

**Java 明明把真实有序的 `p.drawPile.group` 原样传进来了**（`BossSnapshotBuilder.build` 的 `"draw_pile"`），Rust 却无条件把它洗掉。于是实机端的 MCTS **从来没有在真实牌序上搜索过**，三种确定化投票中只有 1/3 权重落在"恰好等于真实牌序"的那个上（而洗牌后命中的概率也远低于 1/3）。

**实测影响**（在 90 条真实战斗中重放实机 JNI 的完整逻辑）：

```
determinizations disagree on the chosen action : 15 / 90 (16.7%)
3-way majority vote != single grounded search  :  8 / 90 ( 8.9%)
最常见的动作替换：1→42, 42→43, 4→0, 5→4, 16→40, 75→40, 42→16, 4→18
```

即**每 11 个实机战斗决策里就有 1 个，是多数票压过了单次扎根搜索给出的动作，且替换幅度往往是整张牌**（不是平手微调）。仿真端则是确定性的、扎根于真实状态的。这是训练/评估端与部署端在**同一个 search 名字下**最实质的行为差异，也解释了为什么实机在 Boss 房这种"差一张关键张就死"的场景里系统性吃亏。

另外两条同源的死通道：

| 死通道 | 现状 | 后果 |
|---|---|---|
| `misc_info`（`BossSnapshotBuilder.java:217`） | Java 为 **15 类怪物**精心计算了状态位（Champ 的 phase2 + 锻造次数、TimeEater 的 usedHaste、BronzeOrb 的 usedStasis、Automaton 的 numTurns、AwakenedOne 的 phase2、TheGuardian 的 dmgThreshold、Louse/Darkling 的 rolled 伤害、BookOfStabbing 的 stabCount、GremlinWizard 的 charge、Spiker 的 thornsCount、Mugger/Looter 的 stolenGold、Hexaghost 的 Divider、RedSlaver 的 usedEntangle、WrithingMass 的 usedImplant），序列化进 JSON —— **Rust 端 `grep -rn misc_info slay_next/rust_engine/src/` 零命中** | 实机 MCTS 重建出的怪物是另一个怪物。`from_sync_state` 只做了部分自救（Guardian/Automaton/Champ/Collector/TimeEater 的 move_idx 按 intent 反推），但 **TheGuardian 的 `damage_since_act` 和 `guardian_threshold` 完全不恢复**（默认 30/0），它恰是近期实机第 7 号杀手。 |
| `rngs`（`BossSnapshotBuilder.java:123-130, 482-487`） | Java 把 aiRng / cardRandomRng / miscRng / monsterHpRng / potionRng / shuffleRng 的 counter + 双 seed 全量序列化 —— **Rust 端同样零命中** | 实机 MCTS 只用 `Settings.seed` 重新播种自己的 Xoshiro，完全不复刻 Java Random。仿真端的搜索是**自洽的**（它预测的就是仿真引擎自己将要做的），实机端的搜索**预测的不是真实游戏将要做的**。这属于跨语言 RNG 复刻的硬骨头，短期无法根治，但幅度可观。 |

### 1.6 代码审查：仿真端部分 Boss 机制弱于真实游戏

用 `RustBattleEnv` 打出 Rust 引擎的 Boss 意图序列，与反编译源码逐条比对：

**The Champ**（实机 33 层 8 死）
- 仿真端实测序列：`Slash(16) → FaceSlap(12) → Taunt → Slash(16) → Slash(16) → …`
- 真实（`decompiled/.../city/Champ.java:254-295`）：`getMove(num)` 里 `num` 是 aiRng roll，会走 **Defensive Stance（+15 Block + **Metallicize 5**）、Gloat（**+2 Str**）、Face Slap、Heavy Slash**，并有 `!lastMove(...)` 约束**绝不连续两次 Heavy Slash**。
- **Rust 端完全没有 Defensive Stance（锻造）和 Gloat**（`monster.rs:1633-1663` 只有 Slash/Taunt/FaceSlap/Execute），并且实测第 4、5 回合连出两次 Slash——这是真实 Champ 做不出来的。
- 真实 Champ 上限可获得 2 次锻造（Metallicize 5 × 2）+ 1 次 Gloat(+2 Str) + 半血 Anger(+6 Str)，力量可堆到 +8；仿真端只有 +6 且无 Metallicize。**真实 Champ 比仿真端 Champ 更硬、每下更痛。**

**Bronze Automaton**（实机 33 层 12 死）
- 仿真端实测：`Boost(t1) → Flail 10×2(t2) → HYPERBEAM 48(t3)`
- 真实（`decompiled/.../city/BronzeAutomaton.java:142-167`）：`startup(t1，偷牌) → Flail(t2) → Boost(t3) → Flail(t4) → HYPERBEAM(t5) → Stun(t6) → Flail(t7) → Boost(t8)…`
- Rust 用 `turn % 5` 选动作（`monster.rs:1685-1720`），**少了 startup 回合，Hyperbeam 提前 2 个回合到来，循环相位整体错位**。
- （好消息：BronzeOrb 的 Stasis 偷牌是建模了的，`game.rs:2239-2280`、死亡还牌 `2831-2833`。交接文档里的疑点 1 不成立。）

**Hexaghost / SlimeBoss / Guardian**：常量基本对得上（Divider=(玩家HP/12)+1 两端一致、SlimeBoss SLAM 35 一致、Guardian `DEFENSIVE_BLOCK=20` 一致）。Guardian 的 `dmgThreshold` 恢复问题见 §1.5。

**Act 3 精英池缺 WrithingMass**：`full_run.rs:590-597` 的 Act 3 精英池只有 `{Nemesis, GiantHead, Reptomancer}`，而真实游戏 Act 3 精英池含 **WrithingMass**（它在仿真端只以普通怪出现，`full_run.rs:563`）。后果：仿真端该战斗 `is_hard_or_boss=false`（怪 type 不是精英节点）→ MCTS 预算按普通怪给（30/50/70 而非 50/120/180）、战斗价值函数 `pot_weight` 用 0.35 而非 0.05、且不掉精英遗物；实机端 Java 判定为精英 → 一切反过来。**同一场战斗两端连搜索预算和价值函数都不一样。**

---

## 2. 第二部分：模型在实机端能否读到与训练评估同样量的数据

### 2.1 战斗层：能（已实测，见 §1.1）

### 2.2 宏观层：输入布局与词表逐位对齐，但存在"训练态永不出现 / 训练态指向错误"的特征

宏观 788 维（420 全局 + 368 候选）的三端结构是干净对齐的：`obs_vec` 与 `MacroEncoder.encodeGlobalObs` 索引逐位一致（hp/200、max_hp/200、gold/1800、floor/60、Boss one-hot 顺序、 decks 14..233 的 1/7 增量与 110 slot 过滤、relics 234..411、deck stats 412..419）；`normKey` 与 `_norm_card_key` 是同一个变换；`getRoomTypeIndex` == Rust `RoomType` == Python `ROOM_*` == M/E/R/$/?/T/B = 0..6；`computeDagFeatures` 与 `map.rs:compute_dag_features` 算法完全相同（BFS 可达商店/休息数、min dist 封顶 15、min/max 精英 DP 封顶 5、/15 与 /4 归一化、第 7 位补零）。

**7 处特征级差异，全部指向"训练期这个特征的值是错的或根本不出现"：**

| 编号 | 位置 | 训练端（Python） | 实机端（Java） | 性质 |
|---|---|---|---|---|
| M1 | `[420+295..420+359]` 事件 One-Hot | **48 个事件里 9 个映射到 index 0 = "invalid"**：`Bonfire Spirits`、`Council of Ghosts`、`N'loth`（撇号未剥离）、`Ssserpent`、`The Lab`、`The Mysterious Sphere`、`Vampires(?)`（尾随 `(?)`）、`We Meet Again!`（尾随 `!`）、`Woman in Blue`（canonical 是 `the woman in blue`） | Java 用 `event.getClass().getSimpleName()` 归一化，有别名表：Woman in Blue→48、Vampires→52、WeMeetAgain→53、Nloth→36、TheLab→27、MoaiHead→47；另有 5 个事件两端**都**落空（Council of Ghosts / Bonfire / Ssserpent Head / Mysterious Sphere → 全零） | **近 20% 的事件房，模型看到的是训练期从未出现的 one-hot（或反之）** |
| M2 | `[420+367]` OFF_PASS | 训练端 EVENT 分支**从不**给任何选项置 PASS | Java 对含 "leave"/"exit"/"ignore" 的按钮置 `d[OFF_PASS]=1` | 部署期亮起一个 `net.0` 权重上零训练的输入位 |
| M3 | `[420+294]` TOKE 价格 | `any(k in c for k in ["Strike","Defend","Curse"])` —— 子串测试 | `hasTag(STARTER_STRIKE) \|\| hasTag(STARTER_DEFEND) \|\| type==CURSE` | **PommelStrike / WildStrike / TwinStrike / PerfectedStrike 被训练端误判为"基础牌"**；**Clumsy / Injury / Necronomicurse / AscendersBane 被训练端漏判为诅咒**（`"Curse"` 大写敏感） |
| M4 | `[420+263]` 事件诅咒计数 / `[420+264]` hasRemovableCurse | `"Curse" in c or c in (8 个清单)` → **has_removable 恒为 0.0** | 统计所有 `type==CURSE` 且非 Necronomicurse/AscendersBane/CurseOfTheBell | `[264]` 是**结构性的训练态恒零 / 部署态非零**特征 |
| M5 | SHOP 候选描述符 | `get_current_shop_items` 返回 `.filter(|i| !i.sold)` 的**压缩列表**，而 `get_valid_shop_choices` / `execute_shop_action_with_target` 用**固定索引**。买掉 `red_cards[0]` 后：动作 1 的描述符指向 `red_cards[2]`、执行的却是 `red_cards[1]`；colorless 3/4、relic 5/6、potion 8/9 全部错位；action 0 会静默空转。训练循环 SHOP 阶段最多允许 10 连步（`train_coevolution.py:864-870`） | Java 每次从 live `ShopScreen` 重建候选，自洽 | **商店里第 2 次以后的购买，训练信号与描述符指向的不是同一张牌**（卡牌识别与价格被污染） |
| M6 | SHOP 洗牌候选 `[420+5..]` | 只置 `OFF_SITEM+3` + price | 额外置 `OFF_CARD + getCardVocabIndex(bestPurge)` | 部署期注入训练期未给的洗牌目标卡 ID |
| M7 | `deck_stats` 平均费用 `[418]` + 三张类型比例 | 静态表 `STATIC_CARD_DATA`，缺项 fallback `(TYPE_SKILL, cost=1)`；`"seeingred": (TYPE_SKILL, 1, 1)` 但反编译 `SeeingRed.java:32` 是 `upgradeBaseCost(0)` | 读 live `AbstractCard.cost` / `type`，永不走 fallback | 106 张铁甲可获取卡中 **1 张（RecklessCharge）走 fallback**（真实是 ATTACK cost 0）+ SeeingRed 升级费用错 1。影响幅度小，但**方向是训练端的 avg_cost 系统性偏高**。另：`STATIC_CARD_DATA` 缺 236/369 个 Rust CardId，只因当前是铁甲纯局才没爆——一旦引入其他角色就是 64% 的牌被当成"1 费技能"。 |

宏观侧共性是：**训练端在用一套静态/字符串启发式推断卡牌语义，实机端在用 live 对象。** 每条单项影响都不大，但它们叠加在同一个 420+368 维向量上，且方向一致地让"训练端看到的世界"比"实机端的世界"更乐观、更规整。

---

## 3. 第三部分：其他疑点

### 3.1 测量口径与门测规约本身的漏洞

1. **`floor >= 33` / `floor >= 17` 的语义两端不同**（见 §1.3）。交接文档 §6 表格里若干"吻合度 98%+"的行是在比较不同事件。**在修好地图几何之前，这些行不能作为保真度证据。**
2. **仿真端"胜率 20%"的口径**：`full_run.rs:1195-1214` 在没有三把钥匙时，打赢 Act 3 Boss 就直接 `phase = Victory`。所以仿真端 20% 里有相当部分是"打完 Act 3 没钥匙"，而实机端 `victory` 是真正的腐化之心击杀（1/99）。**这一行同样不是同一个量。**
3. **训练日志 `ckpt.best_score=34.13` 与独立评估 37.33 不是同一个口径**：训练期内部的 EVAL 走 `train_long_run` 的另一套驱动，且 search 模式被 `gate = max(24.0, cur_best_fixed - 2.0)` 软门控跳过（交接文档疑点 1 已经解释过）。建议把"训练内评估"和"门测评估"用同一个 `eval_sim_search.py` 口径归一。
4. **`tools/sync_parity_real.py` 用 `rng_seed=99` 而不是 dump 里真实的 `rngs`**（`sync_parity_real.py:98`）。它的 "FULL PARITY" 只验证了**观测编码**，完全没有验证搜索路径用的 RNG 与确定化。把它当作"注入通道已验收"的证据会高估保真度——而这个通道恰恰是 §1.5 出问题的地方。
5. **当前 tag 缺同权重 pure 对照臂**：`real_gate_history.json` 里最近 6 个 tag 全是 mode=search，没有同权重的 pure 臂，违反项目自己的门测规约第 2 条（双臂受控对照）。无法判断 30.88 层里有多少来自搜索、多少来自策略。
6. **审批链条里的 `best_floor >= 25.0` 自动生产部署**（`train_coevolution.py:1333`）会把 ONNX 直接写进 `mod/src/main/resources/`，绕过 `deploy_model.py` 的 buildinfo 自证。交接文档铁律 5 就是为了防这个；目前靠纪律而非机制。

### 3.2 违背项目自身铁律的人工规则

`AIBattleController.java:88-98` 有一段手写的"自杀事件选项守卫"（正则抓 "lose N HP"，当前血量 <= N 就跳过该选项）。这直接违反交接文档铁律 1（"严禁引入任何手写经验阈值"），且**它是一个只在部署期存在、训练期不存在的行为**——模型在事件房的决策被一条它没学过的手写规则改写。同类还有 `EventOutcomeModel.evalSafeButtonChoice`（宏观模型不可用时的兜底）。

### 3.3 工程卫生

1. **第三份 deck stats 实现**：`player.rs:152 encode_deck_stats` 是战斗观测用的 32 维版本（`n/40` 归一化），与宏观的 8 维 `deck_stats.py` / `MacroEncoder.computeDeckStats` 是三份独立实现，彼此没有交叉校验。
2. **`FillMacroObs` 的 460 维输出被误用的风险**：`full_run.rs:1737 fill_macro_obs` 写的是 460 维战斗格式 obs，只服务 battle net 的 stage-2 估值；它的 obs[0..3] 语义（hp 比、floor/50、act/3、gold/500）与宏观 420 维完全不同，Boss one-hot 顺序也不同（Guardian/Hexaghost/SlimeBoss/Champ/…）。交接文档把它和 460/788 混在一起叙述，容易误导后来的维护者。
3. **`MacroInference.java:74-85` 的 780↔788 裁剪是潜伏陷阱**：若部署的 ONNX 报 input dim 780，会把 788 剪成 780，**精确丢掉 [412..420] 那 8 维 deck stats**。当前 ONNX 是 788 所以未触发；但一旦用了旧的 780 维模型就会静默清空整个 deck-stats 特征组（保真度仍在，信息全丢）。建议加断言。
4. **`MacroEncoder` 类头文档还是 780-dim / floor/50 / 2-step lookahead**，与代码实际（floor/60、DAG 特征）不一致。
5. **`tools/test_champ_collector_fidelity.py` 名不副实**：里面没有任何 Champ/Collector 的保真度断言，只有 SDK 冒烟测试。建议补成真正的机制回归测试。

---

## 4. 意见与建议

### 4.1 我的判断

这个项目的工程纪律（六副本同步、原子部署、门测记录、测量先于判断）在**部署链路和观测编码**这两块做得相当好，实机链路也是干净的——这部分不用再投入。**当前 6.5 层的实机缺口，几乎全部来自"仿真端对世界的建模"而不是"模型读不到数据"。** 具体比值上，我认为贡献排序大致是：

1. **实机 JNI 搜索路径的确定化 / RNG / misc_info 丢失**（约 8.9% 的战斗决策被随机牌序投票改写，且 Boss 怪的内部状态丢失）——**这是"仿真 37 层、实机 31 层"最直接的机制**，也是投入产出比最高的修复点。
2. **Boss 机制保真度**（Champ 缺锻造/Gloat、Automaton 周期相位、WrithingMass 精英池、Act 2/3 少层）。
3. **宏观特征级的训练态污染**（8 项，方向一致地让训练端更乐观）。
4. **测量口径**（不改代码也会持续误导你的判断）。

### 4.2 P0：先修测量，否则后续所有努力都无法被正确评估

| 项 | 做法 | 为什么是 P0 |
|---|---|---|
| 修地图几何 | 让 Act 2 / Act 3 的地图行数与真实世界一致（或至少在 `eval_sim_search.py` 与 `real_gate.py` 里把两端层数归一到同一坐标系后比较） | 现在跨端的所有层数指标都不可比 |
| 归一三个层数指标的定义 | 显式定义 `reached_boss(k)` / `cleared_boss(k)` / `died_in_boss(k)`，两端用同一套 | §3.1-1 的假吻合会误导方向 |
| 独立评估口径统一 | 门测只认 `eval_sim_search.py` + `real_gate.py`，训练内评估也跑同一条命令 | 34.13 vs 37.33 的历史分歧 |
| `sync_parity_real.py` 接真 RNG | 用 dump 里的 `snap["rngs"]` 而不是硬编码 99，并把"搜索动作一致性"纳入验收 | 现在的"FULL PARITY"结论漏掉了最脆弱的一环 |

### 4.3 P1：实机搜索路径的三处结构性修复（预期收益最大）

1. **取消对已知牌序的洗牌**：`sync.rs:494-497` 只在牌库长度或内容与 hand+discard+exhaust 不一致（真正未知）时才 determinize；Java 传过来的 `draw_pile` 是有序的，`sim_idx == 0` 应该直接按传入顺序使用。这一条不改任何模型、不改任何权重，纯逻辑修正，按 §1.5 的实测量级，应能直接回收相当一部分实机决策质量。
2. **接上 `misc_info`**：`jni_bridge` 的 monster 解析加上这 15 个状态位，并在 `from_sync_state` 里恢复 `guardian_threshold` / `damage_since_act` / `stab_count` / `numTurns` 等。Guardian 是近期实机第 4 号杀手而它的阈值完全不恢复。
3. **把 `rngs` 接到搜索里**：至少让怪物的 move roll 和洗牌用真实 RNG 的剩余状态播种（如果不想实现 Java Random，最小可行方案是把 `monsterHpRng`/`aiRng` 的 counter 混进 seed，降低相位错配）。
   → 修完之后，**实机端和仿真端的 MCTS 才真正是同一个算法**，届时再比较 37 层 vs 31 层才有意义。

### 4.4 P2：环境保真度补课（定向，不要全局刷局）

按实机死因排序，逐个对齐，每对齐一个就用 2×25 局双批门测验证：

1. **Champ**：补 Defensive Stance（+15 Block + Metallicize 5，最多 2 次）与 Gloat（+2 Str），并把 `getMove` 改成"跟随 lastMove/forge/rng"而不是 `turn % 4/6`（至少修掉连续两次 Slash）。
2. **Bronze Automaton**：把 cycle 改成状态机（startup → Flail → Boost → Flail → BEAM → Stun），而不是 `turn % 5`。
3. **WrithingMass 进 Act 3 精英池**，同时统一 `is_hard_or_boss` 的判定口径（仿真端按地图节点、实机端按怪物 type，建议统一成"房间是精英房"）。
4. **仿真端 Act 3 比真实游戏少两层**（48 vs 50）一并处理；同时核对 Act 4 的 `current_floor = 51` 与真实层的对应关系（`full_run.rs:1195-1214`），因为实机端"通关"记录在第 51 层。

同时把 `tools/test_champ_collector_fidelity.py` 改造成**真正的机制回归测试**：断言 Champ 会锻造、Automaton 的 BEAM 落在第 5 回合、Guardian 阈值 +10 —— 这些是目前完全没人守的。

### 4.5 P3：宏观特征卫生（低成本、一次性）

按 M1..M7 逐一改：事件归一化函数两端统一（含撇号/`!`/`(?)`），并补齐别名；事件 leave 选项要么训练端也置 PASS、要么 Java 不置；TOKE 与 curse-count 用真实 type/tag 而不是子串；`get_current_shop_items` 去掉 `.filter(!sold)` 压缩（或让 `execute_shop_action` 也用压缩索引）；补 SHOP 洗牌候选的 OFF_CARD；LIFT 价格读 Girya counter；`STATIC_CARD_DATA` 改为从 Rust `CardId::cost()/card_type()` 生成，彻底消掉 236 张卡的 fallback 风险（并顺手修掉 SeeingRed）。

### 4.6 P4：流程建议

1. **恢复双臂门测**。最近 6 个 tag 全是 search 单臂，你现在无法回答"这一版的 30.88 层里搜索贡献了多少、策略退化了多少"。建议每个 tag 固定跑 `search` + `pure` 各 25 局。
2. **建一个"实机失败复盘"通道**：obsdump 已经有全量数据，可以自动抽取"33 层死于 Boss"的战斗前 3~5 回合，用**修好 §4.3-1 之后的实机同款搜索**去重放，看修复后的搜索能不能给出生存动作。这是交接文档 P1 规划的前置条件——在搜索路径修好之前做反事实蒸馏，会蒸馏到一个错误的搜索上。
3. **把 `misc_info` / `rngs` 的死通道纳入验收清单**：Java 侧每加一个遥测字段，就在 Rust 侧加一个消费它的测试，否则"发了没人读"会长期存在。

---

## 附录 A：本次审计用到的实测命令（可复现）

审查用的三个一次性脚本已放在 `scratch/` 下（`scratch/` 不在版本控制内，纯审计产物，未动项目代码）：

- `scratch/audit_onnx_vs_pytorch_parity.py` —— 部署 ONNX vs 训练 EMA 权重 vs Java 运行时 logits
- `scratch/audit_determinization_divergence.py` —— 实机 JNI 三确定化投票 vs 单次扎根搜索
- `scratch/audit_boss_intent_sequence.py` —— Rust 引擎 Boss 意图序列抽取

```powershell
# 1. 实机 460 维观测保真度（只统计当前部署 jar）
.venv/Scripts/python.exe tools/sync_parity_real.py --build 2026-10-01

# 2. ONNX / EMA / Java 运行时 logits 三方一致（3000 条真实观测）
$env:LIMIT="3000"; .venv/Scripts/python.exe scratch/audit_onnx_vs_pytorch_parity.py

# 3. 实机 JNI 搜索路径 vs 仿真搜索路径的确定化分歧
$env:MAXN="120"; .venv/Scripts/python.exe scratch/audit_determinization_divergence.py

# 4. 仿真端 30 局 search 基准（复现交接文档的 37.33）
.venv/Scripts/python.exe tools/eval_sim_search.py --games 30 --mode search --sims 50 --workers 10

# 5. Boss 意图序列抽取（与反编译源码对照）
.venv/Scripts/python.exe scratch/audit_boss_intent_sequence.py Champ BronzeAutomaton TheCollector TheGuardian Hexaghost SlimeBoss

# 6. 部署身份自证（jar buildinfo vs 资源文件 sha）
.venv/Scripts/python.exe -c "import zipfile,hashlib;z=zipfile.ZipFile('D:/SteamLibrary/steamapps/common/SlayTheSpire/mods/stsai-mod.jar');print(z.read('buildinfo.properties').decode())"
```

## 附录 B：本次审计未修改任何源码的确认

`git status --short` 输出仅有本报告（`?? docs/AUDIT_TRAIN_VS_REAL_2026-10-01.md`），项目源码、配置、checkpoint 均未改动。
