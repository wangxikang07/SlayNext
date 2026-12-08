# Epoch 13+ 后续改造备忘录（吞吐/编译优化 + 铁甲高频内容补齐）

> **立档日期**：2026-12-01（2026-12-02 增补：外部 15 项全栈审查评估与路线图）  
> **核查范围**：`slay_next/training/train_unified.py`、`slay_next/models/unified_net.py`、`slay_next/training/async_collector.py`、`slay_next/rust_engine/src/{player.rs,events.rs,full_run.rs,shop.rs,game.rs,sync.rs,preview.rs,is_tree_search.rs}`、`mod/src/main/java/com/stsai/{UnifiedEncoder,CombatAgentDriver,ObsDumper,SearchClient}.java` 及 `docs/STATE.md` 历史实测记录。  
> **同步记录**：同步归档于 `epoch13_transfer_plan.md` §四。

---

## 一、采纳的训练吞吐与编译无损优化（仅保留通过代码核查与硬件红线的项）

1. **✅ [已完成 2026-12-02 · P0 · 无损必修] 修复 Reanalyze 教师 `eval_net` 漏编译 Bug**：
   - **已改**：`train_unified.py::_configure_torch_compile` 已补充编译 `eval_net`（`eval_blocks=1`）并打印日志；RTX 4060 WSL2 260s 实测 Reanalyze `re=` 从 `~4,700ms` 降至 **`398–447ms`**，同窗稳态中位吞吐由 `1,003.9` 升至 **`1,564.1 dec/s`**（峰值 `1,820.2`），峰值显存 **`3.981 GB`**、`skip_nf=0`。
2. **✅ [已完成 2026-12-02 · P0/P1 · 无损编译扩展与误报更正]**：
   - **已采纳并上线**：将 Epoch 13 固定形状 `_compute_pw_mv_core_delta_pair` 注册为 `_compiled_fns["pw_mv"]`（仅稀疏路径且 `(self.training or B >= 128)` 触发，CUDA Graph `force_dense=True` 保持 eager），并通过 `CUDA_PARITY dLog <= 5.859e-3` 零漂移验收。
   - **误报更正**：`_cand_score_merged` 经历史提交 `4105500` 与 `tests/test_lossless_speedup_parity.py` 实证因候选数量 `N_val` 步步变化导致编译反慢而**刻意保留 eager**，不再注册进 `_compiled_fns`。
   - **额外捕获修复**：补齐 CPU `is_tree.py`、`GpuInferServer` ORT、`tools/run_overhaul_gates_p1.py`、`async1` `_annotate_vtrace_rhos` 与 `macro_replay.py` 漏传 `pw_ints/pw_feats/mv_ints/mv_feats` 的问题。
   - **明确不做的反模式**：不扩 CUDA Graph 桶至 `128/256`（实测 `0.90×/0.46×` 倒慢）、不做整网稠密编译（实测慢 `3.0×`）。
3. **[P1 · 长训配置开关] 2–4 小时正式长训开启 `--batch-stage-schedule 0.50:2`**：
   - Phase 1 同款 `384/6` 已验证 `bm=1->2` 零重编译、`+18.2%` 决策量（`1,495 -> 1,721–2,338 dec/s`）、峰值显存 `3.95 GB`、`skip_nf=0`。
   - **明确不启用的开关**：保持 `--pipeline sync`（24-SM 单卡 `async1` 实测更慢，且现版 `async_collector.py` 缺 `V_res`/`L_pair`/`frontier_run_snaps` 且 `train_unified.py:1766` 会静默丢弃 `re_ep`）与 `--minibatch 2048`（避免 `mb=4096` 冲破 8GB RTX 4060 `~4.5 GB` WDDM 换页悬崖）。

---

## 二、[P0/P1 高优先 · 缩小 Sim-to-Real 保真差距] 铁甲战士日常可获得缺失通用药水、高频遗物与无色卡补齐清单

> **纪律约束**：凡涉及引擎规则/掉落池/新药水枚举变更，须按工程规约单开小纪元或合并为一个统一的「铁甲内容补全纪元」`epoch14-ironclad-content-parity`，同步更新 Rust + Python `content_table.py` + Java `UnifiedEncoder`/`BossSnapshotBuilder`/`StateEncoder` + 6 `.pyd`/2 `.dll`/5 `.so` + `lockstep_parity_audit` 零差验证。

### 1. 缺失通用药水（6 瓶 + 1 项语义修正）
*(代码位置：`player.rs:17-52`、`events.rs:2228`、`shop.rs`、`sync.rs:850`、`preview.rs`、`UnifiedEncoder.java`)*

当前 `PotionId` 共 27 种，铁甲实机可获得的 33 瓶原版药水中缺失以下 6 瓶（目前在实机全部落入 `PotionId::Other` 失效）：
- **`SwiftPotion`（Common）**：抽 3 张牌（Sacred Bark ×2）。
- **`FlexPotion` / `SteroidPotion`（Common）**：本回合 +5 力量、回合末 -5 力量（配合 Artifact 永久留力）。
- **`DexterityPotion` vs `SpeedPotion` 语义拆正**：当前 `player.rs:27` 将 `SpeedPotion` 错写为永久 `+2` 敏捷；须拆分为 **`DexterityPotion`（Common，永久 +2 敏捷）** 与 **`SpeedPotion`（Common，临时 +5 敏捷，回合末 -5 敏捷）** 并对齐 `sync.rs`/`UnifiedEncoder.java` 别名映射。
- **`BlessingOfTheForge`（Common）**：本场战斗升级当前所有手牌。
- **`LiquidMemories`（Uncommon）**：从弃牌堆选 1 张牌（Sacred Bark 选 2 张）0 费回手（复用已有 `DEC_COMBAT_SELECT`）。
- **`SneckoOil`（Rare）**：抽 5 张牌并随机化手牌费用 `0..3`。

### 2. 高频缺失遗物（按 `full_run.rs:25-89` 掉落池与 `shop.rs:277-309` 商店池核对，分两批落地）

- **第一批（高频纯状态机 / 高影响力，优先补齐）**：
  - *Common*：`BloodVial`（战初+2 HP）、`Nunchaku`（10 攻击+1 费）、`AncientTeaSet`（营地后下战+2 费）、`PotionBelt`（+2 药水格）、`ToyOrnithopter`（喝药+5 HP）、`MealTicket`（进店+15 HP）、`Omamori`（挡 2 次诅咒）、`WarPaint`（升 2 技能）、`Whetstone`（升 2 攻击）、`CeramicFish`（拿牌+9 金）、`Boot`（未格挡伤害<5 提至 5）、`JuzuBracelet`（问号不遇普通怪）。
  - *Uncommon*：`MoltenEgg` / `ToxicEgg` / `FrozenEgg`（掉落攻击/技能/能力自动升级）、`GremlinHorn`（击杀+1 费抽 1）、`InkBottle`（10 牌抽 1）、`EternalFeather`（每 5 张牌进营地回 3 HP）、`QuestionCard`（卡奖+1 选项）、`SingingBowl`（跳过卡奖+2 MaxHP）、`TheCourier`（商店 8 折+补货，需入掉落池）、`BlueCandle`（诅咒掉 1 HP 可打出消耗）、`LetterOpener`（同回合 3 技能打 5 AOE）、`StrikeDummy`（带 Strike 牌+3 伤）。
  - *Shop（当前 `SHOP_RELICS` 仅 2 个）*：`MembershipCard`（入商店池，5 折）、`LeesWaffle`（+7 MaxHP 并回满）、`OrangePellets`（同回合打攻/技/能清全部负面状态）、`ChemicalX`（X 费牌 +2）、`TheAbacus`（洗牌+6 格挡）、`SlingOfCourage`（精英战+2 力量）、`Orrery`（连开 5 次卡奖）、`DollysMirror`（复制 1 张牌，复用 `DEC_DECK_SELECT`）、`Toolbox`（战初 3 选 1 无色牌）、`StrangeSpoon`（消耗牌 50% 不消耗）、`HandDrill`（破盾给 2 易伤）、`Cauldron`（酿 5 瓶药水）。
  - *Rare*：`GamblingChip`（第 1 回合免费重抽任意手牌）、`LizardTail`（致死回 50% HP 一次）、`Ginger`（免疫虚弱）、`Turnip`（免疫脆弱）、`PrayerWheel`（普通怪掉 2 次卡奖）、`OldCoin`（+300 金）、`BirdFacedUrn`（打能力牌回 2 HP）。
- **第二批（需新增交互/选牌态，次优先）**：
  - `BottledFlame` / `BottledLightning` / `BottledTornado`（入局绑定固定手牌，需 `DeckSelect` + 固有机制）、`WingBoots`（3 次跨路线飞图）、`Matryoshka` / `TinyChest` / `DreamCatcher` / `MawBank` / `DarkstonePeriapt`。

### 3. 缺失与空实现无色卡（`game.rs:2594-2605` & `shop.rs:233-258` 核查）

- **修正 10 张空壳无色技能/能力实现（当前在 `game.rs:2594-2605` 全为空操作 no-op，外加 `Magnetism`/`Mayhem` 掉进 `_ => {}`）**：
  - 高优先实战卡：**`Purity`**（选最多 3/5 张手牌消耗，复用 `DEC_COMBAT_SELECT`）、**`Discovery`**（3 选 1 任意职业牌 0 费入本场手牌）、**`Madness`**（手牌随机 1 张本场降为 0 费）、**`Enlightenment`**（手牌费用降为 1）、**`TheBomb`**（3 回合后 40/50 AOE）、**`Mayhem`**（回合初自动打抽牌堆顶牌）、**`Forethought`**（选牌 0 费放抽牌堆底）、**`JackOfAllTrades`**（加 1/2 张随机无色牌）、**`Magnetism`**（每回合初加 1 张随机无色牌）、**`Transmutation`** / **`Chrysalis`** / **`Metamorphosis`**。
- **修正商店无色池（`shop.rs:233-258`）**：
  - 补入已实现但漏在商店池的 S 级核心牌 **`DarkShackles`**，以及 `Impatience`、`Purity`、`DeepBreath`、`DramaticEntrance`、`SwiftStrike`、`Madness`、`Forethought`、`Enlightenment`、`JackOfAllTrades`（Uncommon）和 `Magnetism`、`Transmutation`、`Violence`（Rare）；并将错放在 Uncommon 池的 `Panache`、`SadisticNature` 归位至 Rare 池。


---

## 三、研究方法论与评估纪律升级（采纳自外部审查 #1–#5）

1. **区分「冒烟验证」与「正式算法裁决」——固定长训协议与学习曲线 AUC**：
   - **问题实证**：`docs/STATE.md` §16 R10 已证明短窗会系统性误判（`384/6` 在 `step=250` 时 `-0.29 fl`，到 `45m` 翻为 `+0.60 fl`）；Epoch 13 首训 45m 仅 `353` 步、`~307 万` 决策，`IS-Tree(32)` 与 `V_pub` 尚来不及收敛。
   - **新规**：
     - `160s–15m` 跑法**仅允许验证编译、`dec/s`、VRAM、数值稳定（`skip_nf=0`）及零漂移/梯度活性**，不得用作算法优劣裁决。
     - **正式架构/算法 A/B**：固定长训协议（日常对比 3–8 小时、重要架构升级 8–24 小时过夜，配 `--batch-stage-schedule 0.50:2` 与 `--pool-every`），每轮少开臂、每臂跑透。
     - **学习曲线下面积（AUC）**：对 `pool/step_*.pt`（配合 `--pool-min-gap`）抽样多时间点评估，按学习曲线 AUC 而非单终点选优，避免末窗噪声或过拟合单点。

2. **统计诚实、实验前预注册与封存终检面板（Sealed Holdout）**：
   - **问题实证**：`N=1,000` 上 `z=+1.85` 对应双侧 `p≈0.064`（未达 `|z|≥1.96` 显著门槛）；且 `202801+302801` 面板已在 Wave 4 / R1–R10 / Phase 1 / Epoch 13 反复用于选优与复核，存在多重比较与面板过拟合风险。（`STATE.md:579` 与 `HANDOFF.md:4` 夸大定性已于 2026-12-02 即刻修正。）
   - **新规**：
     - **封存终检留出面板（Sealed Holdout）**：基于 `make_gate_seeds.py` 生成独立未用高进阶面板（如 `N=1,200` 或 `N=2,000`），仅用于「候选晋级真实 Steam 门测前」的一次性最终验收，**严禁用于开发期超参或特性挑选**；一旦使用即作废登记（衔接 `docs/gate-panel.md` 制度）。
     - **实验前预注册 + 统一结论模板**：开跑前写清对比臂、主判据、样本量与 Go/No-Go 阈值并入档；汇报强制采用统一模板：`Δ = +X.XXX ± Y.YYY, z = ±Z.ZZ, W/L/T = a/b/c, McNemar p = ..., Verdict = PASS/INDISTINGUISHABLE/FAIL`。**严禁对 `|z| < 1.96` 使用「显著」「突破」「大涨」等定性词**。

3. **双层评估指标体系（纠正 A0 饱和与 A0–A20 混匀稀释）**：
   - **问题实证**：A0 仿真均层已达 `50.0–50.7 / 56` 接近天花板，把 A0–A20 混匀求平均会掩盖目标进阶的碎心提升与高阶生死墙。
   - **新规**：
     - **北极星主指标**：按目标进阶（A0 / A5 / A10 / A15 / A20）**分别报告** **碎心率（`Heart%`）**、**Act-3 通关率（`Win%`）**（配对显著性用 McNemar 检验）以及 **分幕生存分析（Act 1–4 死亡率与条件通过率 `P(clear Act_k | enter Act_k)`）**。
     - **辅助指标**：分进阶均层仅作低方差辅助与高进阶零碎心阶段（如 A15/A20）的梯度指示，不再以 A0–A20 混匀均层作唯一主判据。

4. **低方差双组件基准库（Combat Bench & Macro Bench）**：
   - **动机**：整局层数受地图/掉落抽样方差极大，导致 45m 实验只能读整局噪声。拆出战斗与构筑两套离线无随机抽样基准，可让短训快速、低方差地定位改进来自「打牌」还是「构筑」：
     - **固定战斗库（`Combat Bench`）**：从真实实机对局与仿真对局抽取数千个标准战斗起点（覆盖 Act-1 精英、Act-2 奴隶贩子/Boss、Act-3 双怪/Boss、Act-4 矛盾与心脏），固定 CRN 种子跑 `PURE` 与 `IS-Tree`，度量分档胜率、残血期望及搜索收益 `S-P`。
     - **固定宏观库（`Macro Bench`）**：存下标准卡奖、商店、营地与 Boss 遗物决策点，配 `MacroVine` 多 rollout 精算真值作参照，度量 Top-1 一致率、期望 Regret 与 `V_pub` 排序 Kendall-$\tau$。

5. **实机 Steam 门测扩样新规（降 SE 至 ~1 层）**：
   - **现状与可行性**：Wave 5（13 实例 + 共享 `GpuInferServer`）实测 50 局双臂仅 **`7.4` 分钟**，单批 25 局虽快但 `SE ≈ 3` 层，作为晋级判据统计功效严重不足。
   - **新规**：25 局仅保留为上线健康度/无崩溃冒烟；**正式实机晋级门测统一改为「全新未花过的 100–200 种子面板」同面板配对**（每臂 100–200 局，合计 200–400 局仅需 ~30–60 分钟），将配对 SE 压低至 `~1.0–1.2` 层，同时全程监控 RTX 4060 温度 `< 80°C`（防 Dell G15 在 85°C 触发 30W 降频墙）。

---

## 四、仿真到实机保真度数据驱动闭环（采纳自外部审查 #6–#8）

1. **Java Mod 未知实体命中率遥测（数据驱动 `epoch14` 与验收）**：
   - 在 `UnifiedEncoder.java` 中所有卡牌/药水/遗物/能力映射落入 `Unknown` / `Other` 的分支增加轻量计数与 ID 频次统计，随对局摘要写入日志并由 `scripts/real_gate.py` 汇总打印门测字段（`unknown_card_hits / other_potion_hits / unknown_relic_hits / unknown_power_hits` 及 Top-K ID）。
   - 用实机真实遭遇频率 × 战斗影响排出 `epoch14` 优先级，并在补齐后以此遥测趋近于 `0` 作为实机闭环验收条件。

2. **真实对局 → 仿真状态转移对拍（`Real-to-Sim Transition Parity Audit`）**：
   - **问题界定**：当前 `tools/lockstep_parity_audit.py` 只验特征编码对齐，`tools/transition_parity_audit.py` 只验仿真内自洽，两者都不验证「同一实机状态 + 同一动作在真实 StS 与 Rust 引擎是否转移到同一后继状态」。
   - **实现路径**：复用现有 `ObsDumper.java`（`snapdump.jsonl`）基础设施，在 13 实例门测中采样录制 `(sync_state_t, action_t, sync_state_{t+1})` 三元组；离线脚本在 Rust 侧调用 `Game::from_sync_state(sync_state_t)` + `step(action_t)` 重放，**严格过滤含抽牌顺序、随机目标或下回合随机意图掷骰的转移，仅比对纯确定性步的确定性字段**（玩家/怪物 HP、Block、Energy、Powers、手牌/弃牌/消耗堆去向、确定性意图切换），自动输出按发生频次排序的「真实-仿真规则分歧 Top-K 榜」。

3. **大样本 Sim-to-Real 偏差重标定（含技术纠偏）**：
   - **技术澄清**：经核实 `full_run.rs:314`，Rust 引擎使用 `Xoshiro256PlusPlus`，而真实 Steam StS 使用 libGDX `RandomXS128`，**同一整数种子在两端并不会生成同一地牢地图与掉落**！因此 §16 中同 25 个种子编号下 Rust `46.32` vs 实机 `34.52` 混杂了两块独立 25 局面板的抽样方差，并非纯规则偏差。
   - **正确标定方案**：在 `epoch14` 内容补齐前后，针对 A0 / A5 / A10 使用统一权重与同一 `IS-Tree(32)` 配置，跑 **Sim `N=500–1,000` vs Real `N=200`** 的**大样本独立均差 + 分幕死亡率曲线**，重新标定可靠的 Sim-to-Real 期望落差区间。

---

## 五、架构债清理、文档自动化与工程治理（采纳自外部审查 #9–#12）

1. **三端编码重复清理（分两步稳健推进）**：
   - **P1 优先落地 —— Schema 单一真源代码生成**：建立唯一数据源 `schema/unified_schema.json`，由代码生成器自动产出 Rust / Python / Java 三端的 `CardId`、Power 规范表、Relic/Potion 枚举、`VOCAB_SIZE`、`UNIFIED_WIRE_BYTES` 与特征槽偏移常量，并在生成器内**结构性强制「`CardId` 只增不改、新卡追加于 `Unknown` 之前」**，在 `epoch14` 扩容时彻底根除手工对齐税。
   - **中期收口 —— 战斗态实时编码 JNI 化**：当前 `UnifiedEncoder.java`（~208KB）与 `BossSnapshotBuilder` 最大的脆弱点是与 `preview.rs` 平行维护战斗状态/预览特征；中期可直接复用已有 JNI `SyncState` 通道将战斗 Wire 编码下沉至 Rust `preview.rs` 返回 `17,804B` 字节流（延迟仅微秒级）。
   - **远期（暂不强推）—— 宏观态编码 JNI 化**：核查 `jni_bridge.rs` 13 个符号均为战斗态接口，尚无 Map/Shop/Event/CardReward 的宏观 `SyncState` 协议；短期宏观变化频率低且可用 Schema + 锁步对拍守住，暂不新建整套宏观 JNI 序列化。

2. **引擎二进制精简与防遮蔽/防漂移**：
   - **Python 侧单副本化**：改为 `maturin develop`（或单份 venv `site-packages`）安装，清理仓库内散落的 6 `.pyd` / 5 `.so` 遮蔽源，保留显式 `STS_ENGINE_DIR` 覆盖机制，并将 `tests/test_engine_copies.py` 改为断言仓库根目录与包目录下**不存在残留遮蔽二进制**。
   - **Java 侧说明**：Windows Java Mod（`SearchClient.java`）依赖的 `sts_native_search.dll`（Mod resources / 游戏目录）无法由 `maturin` 替代，仍由构建脚本单独同步打包。
   - **WSL2 防漂移自检**：在 `slay_next/rust_engine/build.rs` 编译期注入 `GIT_SHA` / `BIN_HASH`，升级 `assert_engine_matches()` 在启动时一并核验加载路径、`MD5` 与 `GIT_SHA`，阻断 WSL2 `~/slay` 独立克隆的隐式漂移。

3. **训练开关治理、Recipe 固化与旧管线归档**：
   - **現状核实**：`slay_next/training/train_unified.py` 已有 `116` 个 `add_argument`，旧 `slay_next/training/config.py` 有 `179` 个，且已出现 `async1` 静默丢 `re_ep`、缺 `V_res`/`L_pair`、`eval_net` 漏编、`hl_beta` 锁死等组合交互 Bug。
   - **治理四步**：
     1. **P0 Fail-Fast 组合守卫**：在 `train_unified.py` 启动解析后直接 `parser.error` 拒绝已知不兼容组合（如 `--pipeline async1` 配 `--reanalyze-every > 0` / `--use-combat-res-head` / `--macro-vine-pair-coef > 0`，或未经适配的新特征与未维护路径），严禁静默跳过或降级。
     2. **Recipe 版本化**：正式长训采用签入仓库的 `configs/recipes/*.json`，将其规范化 SHA256 写入 checkpoint `provenance`。
     3. **开关生命周期**：已证伪或临时消融的 opt-in 开关设定两周复审期限，逾期未晋升默认即删除清理。
     4. **旧 Coevolution 管线成套归档（~488KB）**：`rollout_worker.py` / `macro_ppo.py` / `battle_ppo.py` / `train_coevolution.py` / `playout_coevolve.py` 虽与现役 `train_unified.py` 解耦，但代码核查发现仓库内仍有 `112` 处 `train_coevolution` 引用（主要在旧单测与退役工具中）。必须在打 Git 归档 Tag 后**连同其专属 legacy 测试与旧工具一并归档或移除**，严禁裸删文件导致 `precommit.py` 中断。

4. **文档单一真源与自动化防漂移**：
   - **P0 即刻修复**：已于 2026-12-02 同步更新 [`AGENTS.md`](file:///c:/made_in_AI/slay/AGENTS.md)、[`GEMINI.md`](file:///c:/made_in_AI/slay/GEMINI.md)、[`docs/STATE.md`](file:///c:/made_in_AI/slay/docs/STATE.md)（首部纪元/字节数/ONNX 输入数及 §18 统计措辞）与 [`docs/HANDOFF.md`](file:///c:/made_in_AI/slay/docs/HANDOFF.md)。
   - **P0 自动化门禁测试**：新增 `tests/test_doc_constants_sync.py` 接入 `scripts/precommit.py`，自动解析 `AGENTS.md`/`GEMINI.md`/`HANDOFF.md`/`STATE.md` 顶部当前状态栏中的 `SIM_VERSION`、`UNIFIED_WIRE_BYTES`、`VOCAB_SIZE` 与 ONNX 公开输入数，与代码常量逐一比对，不一致即 Fail。
   - **P2 结构治理**：将 `AGENTS.md` 瘦身至 `~150` 行纯工程红线与指针（删除过时待办与旧快照）；将 `STATE.md`（当前 ~171KB）中的历史章节归档至 `docs/PROJECT_HISTORY.md`，使 `STATE.md` 回归真正「当前状态」；升级 `tools/gen_state.py` 面向 `UnifiedNet` 与 WSL2 状态生成 `docs/STATE_AUTO.md`（当前该文档仍停在 2026-11-01）。

---

## 六、算力管理与算法/搜索方向（采纳自外部审查 #13–#15，含技术纠偏）

1. **算力预算按 `dec/s` 定价 + 原生 Linux / 云 GPU 评估（含对大小模型分离的纠偏）**：
   - **采纳**：① 每项结构或目标改动必须明码标注 `dec/s` 价格与同墙钟（iso-wall）对照结果；② 为突破 RTX 4060 8GB `~4.5 GB` WDDM 换页悬崖与笔记本 `85°C` 30W 降频限制，评估将正式长训（8–24h 级）迁至原生 Linux 或按需租用单卡云 GPU（如 24GB 级显存，彻底解放 `k_envs`/`minibatch` 与整图加速）。
   - **技术纠偏（不建议在 PPO 内直接「小模型采集大模型学习」）**：异构模型产生的行为概率 $\mu \neq \pi$ 会导致 PPO/V-trace 严重截断与高方差；若利用大小模型差异，仅考虑离线 **周期性 Kickstart / DAgger 蒸馏**（大教师蒸馏小演员），而非混入每步 on-policy PPO 采样。

2. **摊销卡组强度价值网络 `V_deck(deck, relics, act, asc)`（关键纠偏：严禁以贪心 playout 为老师）**：
   - **动机认同**：全升级 `0.8% -> 80%`、单卡回归 `tau=+0.450` 均证实构筑 50 层稀疏信用分配是核心上限。
   - **关键技术纠偏**：绝对**不能**直接复用现有 `slay_next/training/deck_cf_oracle.py`（它基于旧贪心 `batch_rollout_scores`，而 `STATE.md` §2.3 第 92 行 600 种子已实证贪心卡价表接入反而导致 `-4.19 / -4.34` 层退步，因为贪心策略看不懂 Scaling/过牌配合）。
   - **正确实施路线**：使用当前最强 **`UnifiedNet`（EMA 批量纯策略 rollout）**，在 Rust 引擎里大量模拟 `卡组 × 当前幕精英/Boss 池` 生成低方差胜率/残血标签，监督训练轻量摊销网络 `V_deck(deck, relics, act, asc)`；先在 §三.4 的 `Macro Bench` 离线验证 AUC / Top-1 / Kendall-$\tau$ 显著超越现策略后，再作为先验/密集辅助或与现有 `MacroVine L_pair` 互补接入。

3. **搜索预算分层利用 + P0 反千里眼公开信息不变量单测**：
   - **预算分层 A/B（零代码改造即可开测）**：核查 `CombatAgentDriver.java:41-50`（`STSAI_IS_TREE_{BOSS,ELITE,HALL}_SIMS`）与 `tools/eval_is_tree.py:520-521`（`--elite-sims` / `--boss-sims`）**已内置分层预算接口**，只是默认均为 32；可在 `N=1,000` 离线面板与实机（GPU 服务仅占 ~10% 算力）直接评测 `Hall=16/32, Elite=64, Boss=64–128` 的纯增益与延迟；宏观搜索则等待上述 `V_deck` 成熟后再试点。
   - **P0 必加 —— IS-Tree 端到端公开信息不变量回归单测**：核查目前 `is_tree_search.rs:1903` 仅测了 `PublicSig`，`test_is_tree_search.py:57` 仅测了 `priv_proj` 隔离，**缺少端到端篡改 `Game` 隐藏态后的输出不变性测试**。须新增 Rust + Python 回归单测：保持公开状态与搜索 `seed` 相同，**同时篡改 `Game.rng` 状态、打乱非 `Frozen Eye` 时的 `draw_pile` 顺序、以及在 `Runic Dome` 下篡改怪物真实隐藏意图**，断言单局 `IsTreeSession` 与批量 `run_is_tree_batch_rust` 返回的 `root_pi`、`root_q` 及 `best_action` 必须**逐位完全一致**，彻底封死任何隐藏信息泄漏进搜索蒸馏路径的可能。

---

## 七、综合执行优先级总表（P0 → P1 → P2）

| 优先级 | 工单 | 预期收益 / 解决痛点 | 纪元影响 |
| :--- | :--- | :--- | :--- |
| **✅ P0（已完成 12-02）** | 修复 `eval_net` Reanalyze 漏编译 + 注册 `pw_mv` 编译子图（`cand_score` 经 `4105500` 证伪保留 eager）+ 补全 CPU/ORT/V-trace/PPG `pw/mv` 缺口 | `re=` `~4.7s → 398–447ms`，同窗中位 `1,003.9 → 1,564.1 dec/s`，`3.981 GB` | 保持 `epoch13` |
| **✅ P0（已完成 12-02）** | 新增 IS-Tree 端到端公开信息不变量单测 + 根除 `determinize_game`/`mcts`/`sync` 抽牌序泄漏 | 当场捕获并彻底封死固定种子 `draw_pile` 置换与 `RunicDome` 隐藏信息泄漏 | 保持 `epoch13` |
| **✅ P0（已完成 12-02）** | `train_unified.py` 增加 `validate_train_args` Fail-Fast 守卫（含 `--resume` 后二次校验） | 消除 `async1` 与 `reanalyze/V_res/L_pair`、`isolated` 空池等静默失效 | 保持 `epoch13` |
| **✅ P0（已完成 12-02）** | 新增 `tests/test_doc_constants_sync.py` 并接入 `precommit.py`（顶部矛盾已于 12-02 修清） | 防止 AI 代理被过时纪元/输入数误导 | 保持 `epoch13` |
| **P1** | 开启 `--batch-stage-schedule 0.50:2` 跑 `epoch13` 长训 + `pool/` 曲线 AUC + Sealed Holdout 评测 | 让 `IS-Tree(32)`/`V_pub` 追上并超过 `start_e13` | 保持 `epoch13` |
| **✅ P1（已完成 12-02）** | `epoch14-ironclad-content-parity`（6 缺失药水 + `SpeedPotion` 拆正 + Batch-1 高频遗物 + 14 无色卡/商店池）+ `schema/unified_schema.json` 单一真源 + Java Mod 未知实体遥测 | 消除高危 `Unknown/Other` 盲区与三端手工对齐税（零漂移热启 `epoch13` 检查点 `skip_nf=0`） | 升 **`epoch14`** |
| **P1** | 实机扩样晋级新规（13 实例 100–200 局同面板配对）+ **真实→仿真转移对拍（确定性步 Top-K 分歧）** + 独立样本重标定 | 将实机 SE 压至 ~1 层并数据驱动抓规则 Bug | 保持 / 跨纪元验收 |
| **P1** | 构建低方差 `Combat Bench` & `Macro Bench` 双组件基准 + 现成开关分层搜索预算 A/B（Boss/Elite 加 sims） | 分离战斗与构筑信号、充分利用 90% 闲置 GPU | 保持 / 跨纪元验收 |
| **P2** | Python 引擎单副本化（`maturin develop` + `GIT_SHA` 校验）+ 战斗编码 JNI 下沉 Rust + 旧 Coevolution 5 文件连同专属测试打 Tag 归档 | 根除二进制遮蔽、削减 `UnifiedEncoder.java` 维护面与 488KB 死代码 | 工具/构建层 |
| **P2** | `AGENTS.md` 瘦身（~150 行）+ `STATE.md` 历史拆分 + `tools/gen_state.py` 适配 `UnifiedNet` | 降低代理上下文污染 | 文档层 |
| **P2** | 基于 `UnifiedNet` 批量 rollout 训练摊销 `V_deck(deck, relics, act, asc)`（严禁复用旧贪心 oracle）+ 评估原生 Linux / 云 GPU 长训 | 攻克 50 层稀疏构筑信用分配与 8GB WDDM 显存墙 | 研究/算力层 |
