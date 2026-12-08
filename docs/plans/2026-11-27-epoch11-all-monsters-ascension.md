# Epoch 11 全 65 怪物与全进阶机制精修报告 (`epoch11-ascension-fidelity`)

> 日期：2026-11-28  
> 纪元常量：`SIM_VERSION = "epoch11-ascension-fidelity"`（前序纪元 `"epoch10-fidelity-mechanics"` 已加入 `SUPERSEDED_EPOCHS`）  
> 基线参考：A5 Steam (`n=25`) Search `38.96 ± 2.54` (`32%` Win) / Pure `39.16 ± 2.58` (`28%` Win)；A0 Steam (`n=50`) Search `45.96 ± 1.42` (`62%`) / Pure `46.64 ± 1.30` (`62%`)。

---

## 1. 背景与审查方法

在 Phase A3 实机 A5 探针出现 `Search 38.96` vs `Epoch-10 Sim 42.73`（`-3.77` 层、`z=-1.49`）及多进阶高难度边界疑问后，退出蜂群模式并直接以原版 `mod/lib/desktop-1.0.jar` 反编译字节码（`javap -c -p`）为唯一真源，对 **全部 65 个怪物实体、全局 A1–A20 规则、事件（A15）、商店（A16）、遇敌池与 Java 实机编码端** 做逐怪逐条精修，同时保持神经网络结构、`UNIFIED_WIRE_BYTES = 16396` 零拷贝线协议及 ONNX 9 公开 / 0 私有契约不变。

---

## 2. 核心修复清单（Rust 仿真 + Java Mod）

### 2.1 全 65 怪物 A0–A20 精确数值、初始能力与 AI 表（`monster.rs` / `game.rs` / `sync.rs`）
1. **移除双重缩放与伪造初始能力**：
   - `apply_ascension_intent_scaling()` 对全部 65 个已知怪物显式旁路，彻底消除已在 `roll_intent_body` 按进阶查表却被二次加伤的双重缩放（例如 `Cultist` Dark Strike 全进阶固定 `6`，仅 Ritual 在 `A2->4 / A17->5` 缩放）。
   - 移除 6 处无原版依据的伪造初始能力，并修正原版进阶能力门槛：如 `SpireShield`/`SpireSpear` Artifact 在 `<A18` 为 `1`（`A18+` 为 `2`）、`CorruptHeart` Invincible `A19+` 为 `200`、Guardian Thorns `A19+` 为 `4`、`Deca` `A19+` 获得 `+3` Plated Armor、`TimeEater` Haste `A19+` 额外获得 `32` 格挡与 Frail/Slimed 精确逻辑。
2. **关键怪物机制补全与纠偏**：
   - **Act 1**：`SlimeBoss` 启用回合前 `split_armed_before_turn`、无截断分裂为 `[SpikeSlime_L, AcidSlime_L]` 且主动怪上限 `<5`；`Hexaghost` Inferno 在弃牌堆与抽牌堆升级现有 `Burn` 并向弃牌堆加 `3 Burn+`；`Byrd` / `Cultist`（`ritual_skip_first`）/ `GremlinTsundere`（随机单友方格挡）/ `Sentry`（A18+ 3 Dazed）对齐。
   - **Act 2**：`GremlinLeader`（`Buff|AttackDefend` Encourage 及 Boss 死亡后存活小弟触发 `Escape`）与 `Champ`（A9+ Forge=6、`blockAmt` 15/18/20）对齐；`Centurion` 随机单友方格挡；`Healer`/`Mystic`；`BronzeOrb`（浮动 HP、`12` 格挡与 Stasis）；`TorchHead` 浮动 HP 与 `7` 伤。
   - **Act 3**：`JawWormHard`（Act 3 `JawWormHorde` 专用硬模式构造器，并于 `sync.rs` 对 `act == 3 || floor >= 35` 自动识别）；`AwakenedOne`（Void 与二阶段复活清除 `move_history`，且死亡后存活邪教徒触发 `Escape`，`Curiosity` 在 A19+ 为 `+2`）；`WrithingMass`（`charge_count=1` 与 `sampled_move_chains`）；`Reptomancer`（A18+ 召唤 2 Daggers）；`Exploder`（`explosive=3`）、`Transient`（`fading=5/6`）、`SpireGrowth`、`OrbWalker`、`Repulsor`、`Darkling`（等待回合）。
   - **Act 4**：`SpireShield`（`<A18` Smash 格挡口径）、`SpireSpear`（A18+ 将 `Burn` 塞入抽牌堆**顶**即 `draw_pile.push`）。
3. **非攻击伤害链路对齐**：`game.rs` 在 Charon's Ashes、Combust、Omega、Poison、Corpse Explosion、Mercury Hourglass、Flame Barrier、Thorns 处统一调用 `take_non_attack_damage`。

### 2.2 全局进阶、遇敌池、商店、事件与实机 Java 对齐
- **全局与遇敌池 (`full_run.rs`)**：将普通战计数 `act_normal_battles_fought` 与精英/事件隔离并在换幕与跳转时重置；修正 `Sentry_Left`、`3Darklings`、`3Shapes!=4Shapes`、`JawWormHorde`×3 遇敌；A12 卡牌升级概率由 `250/500` 对半修正为 `125/250` permille；房间金币按原版 `10..20 / 25..35 / 95..105` 及 A13 Boss 金币 `round(0.75x)`；追踪 `parasite_added`。
- **商店 (`shop.rs`)**：A16 `1.1×` 涨价与删牌价格 `purge_cost` 分离（删牌维持 `75` 起步，`.round() as i32`）。
- **事件 (`events.rs` / `py_binding.rs`)**：补全 `resolve_choice_with_target_and_ascension` 及全套 `_with_ascension` 入口；对齐 `WorldOfGoop`（`75g`、`-11hp`、Leave 丢 `-20..50`/`-35..75`）、`FaceTrader`（`50g`/`0` 伤）、`ForgottenAltar`（先四舍五入掉血再 `+5 maxHP`）、`Mausoleum`（`50%`/`100%` Writhe）、`KnowingSkull`、`MindBloom`（A13+ `25g`）、`WomanInBlue`、`SsserpentHead`、`CouncilOfGhosts`、`Nest`、`TheLibrary`、`CursedTome`、`TheLab`。
- **Java Mod (`BossSnapshotBuilder.java` / `EventOutcomeModel.java`)**：补齐 A0–A20 怪物预告格挡 `intentBlockForAscension` 与预告黏液 `intentSlimedKnown`，并增加 `safeAscensionLevel()` 防止离线无 LibGDX 单测触发 `AbstractDungeon.<clinit>` 崩溃；`EventOutcomeModel` 接入 `getAscensionLevel()` 对齐 `WorldOfGoop` / `FaceTrader` / `ForgottenAltar` / A13 / A15。

---

## 3. 全栈测试与跨端验证结果

1. **Rust 发行版测试套件 (`cargo test --release`)**：全部通过，0 失败。
   - `--lib`：`217 passed`（`1 ignored`）
   - 集成测试全绿：包含新增 [`test_epoch11_all_monsters_ascension.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_epoch11_all_monsters_ascension.rs)（`5/5`）、[`test_act1_to_act4_fidelity.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_act1_to_act4_fidelity.rs)（`226/226`）、[`test_e2e_relics_events.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_e2e_relics_events.rs)（`124/124`）、[`test_fast_lethal_and_jni.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_fast_lethal_and_jni.rs)（`33/33`）、[`test_adversarial_campfire_pandora.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_adversarial_campfire_pandora.rs)（`23/23`）、[`test_relics.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_relics.rs)（`21/21`）、[`test_adversarial_m1_monsters.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_adversarial_m1_monsters.rs)（`19/19`）、[`test_events.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_events.rs)（`18/18`）、[`test_adversarial_m2_act4.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_adversarial_m2_act4.rs)（`16/16`）、[`test_epoch9_subselect_and_ascension.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_epoch9_subselect_and_ascension.rs)（`11/11`）、[`test_adversarial_m2_invariants.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_adversarial_m2_invariants.rs)（`6/6`）、[`test_adversarial_events_fuzz.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_adversarial_events_fuzz.rs)（`5/5`）、[`test_epoch7_fidelity_and_mcts.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_epoch7_fidelity_and_mcts.rs)（`5/5`）、[`test_midgame_entry.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_midgame_entry.rs)（`5/5`）、[`test_act3_boss_chest.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_act3_boss_chest.rs)（`3/3`）、[`test_heart_a0_fidelity.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_heart_a0_fidelity.rs)（`3/3`）、[`test_champ_execute_horizon.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_champ_execute_horizon.rs)（`1/1`）、[`test_f50_combat_trace.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_f50_combat_trace.rs)（`1/1`）、[`test_step270_debug.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_step270_debug.rs)（`1/1`）、[`test_vulnerable_timing.rs`](file:///c:/made_in_AI/slay/slay_next/rust_engine/tests/test_vulnerable_timing.rs)（`1/1`）。
2. **Pre-commit 门禁 (`scripts/precommit.py`)**：6 关全过——Windows 6 `.pyd` + 2 `.dll` 一致性（并已同步 Steam `sts_native_search.dll`）、Rust 测试、`pytest tests -q`（`886 passed, 9 skipped`）、Java `javac --release 8` 编译与 `GoldenParityRunner` 全量执行。
3. **编码对拍 (`tools/test_encoding_parity.py`)**：全部通过（`368` 卡槽、`60` 怪映射、`109` 项事件分支结果与 Java 模型逐一吻合）。

---

## 4. WSL2 `epoch11` A0 / A5 / A10 离线评估结果（`A1_relax`：`sims=32, gate=0.98, kl=0.02, root=4, auto_end_turn=1`）

### 4.1 综合表

| 检查点 | 难度 & 面板 | `PURE` 均层 / Act1 / Act2 / 胜率 (碎心) | `IS-Tree(32)` 均层 / Act1 / Act2 / 胜率 (碎心) | 配对 Δ (`TREE-PURE`, W/L/T) | 时延 & Gate Skip |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`best_pure_unified.pt`](file:///c:/made_in_AI/slay/checkpoints/epoch10_v1_overhaul/best_pure_unified.pt) (`overhaul`) | **A0** · Panel A+B (`150`) | `47.65 ± 0.63` / `98.7%` / `87.3%` / `69.3%` (`0`) | **`48.29 ± 0.58`** / `98.7%` / `90.0%` / **`76.7%`** (`0`) | `+0.64 ± 0.66` (`22/14/114`) | `2.35 ms` / `61.6%` |
| [`best_pure_unified.pt`](file:///c:/made_in_AI/slay/checkpoints/epoch10_v1_overhaul/best_pure_unified.pt) (`overhaul`) | **A5** · Panel A+B (`150`) | `43.53 ± 0.97` / `94.0%` / `74.0%` / `54.7%` (`0`) | **`44.11 ± 0.96`** / `93.3%` / `75.3%` / **`57.3%`** (`0`) | `+0.59 ± 0.66` (`27/17/106`) | `2.53 ms` / `62.4%` |
| [`best_pure_unified.pt`](file:///c:/made_in_AI/slay/checkpoints/epoch10_v1_overhaul/best_pure_unified.pt) (`overhaul`) | **A10** · Panel A+B (`150`) | `38.39 ± 1.17` / `86.7%` / `58.7%` / `37.3%` (`0`) | **`39.75 ± 1.16`** / `86.7%` / `63.3%` / **`45.3%`** (`0`) | **`+1.35 ± 0.73`** (`36/19/95`) | `2.84 ms` / `63.6%` |
| [`latest_unified.pt`](file:///c:/made_in_AI/slay/checkpoints/epoch10_heart_v2/latest_unified.pt) (`heart_v2`) | **A0** · Panel A (`100`) | `46.64 ± 1.34` / `92.0%` / `82.0%` / `43.0%` (`17`, `17.0%`) | **`48.49 ± 1.15`** / `95.0%` / `86.0%` / **`45.0%`** (`21`, **`21.0%`**) | `+1.85 ± 1.01` (`17/8/75`) | `2.62 ms` / `63.7%` |
| [`latest_unified.pt`](file:///c:/made_in_AI/slay/checkpoints/epoch10_heart_v2/latest_unified.pt) (`heart_v2`) | **A5** · Panel A (`100`) | `41.36 ± 1.54` / `86.0%` / `66.0%` / `23.0%` (`6`, `6.0%`) | **`43.72 ± 1.43`** / `88.0%` / `73.0%` / **`36.0%`** (`10`, **`10.0%`**) | **`+2.36 ± 1.12`** (`34/16/50`) | `2.93 ms` / `64.3%` |

*(分面板明细：`overhaul` A5 Panel A `100` 种子 `PURE 45.34 / TREE 45.63`，Panel B `50` 种子 `PURE 39.90 / TREE 41.08`；A0 Panel A `PURE 47.87 / TREE 48.33`，Panel B `PURE 47.20 / TREE 48.20`；A10 Panel A `PURE 38.19 / TREE 39.35`，Panel B `PURE 38.80 / TREE 40.54`。)*

### 4.2 Sim-to-Real 诚实归因与发现
1. **去掉双重缩放与伪造初始能力后，仿真基准反而小幅上升，且 `IS-Tree(32)` 随难度升高增益放大**：
   - `overhaul` 在移除 Epoch 10 前的 `apply_ascension_intent_scaling` 误加伤与 6 处伪造初始能力后，A0/A5 均层由 `46.40 / 42.73` 变为 `48.29 / 44.11`；`heart_v2` 的自然碎心率达到 **A0 `21.0%`（Act-4 入口 `47.0%`）、A5 `10.0%`（Act-4 入口 `25.0%`）**，`IS-Tree(32)` 在 A5 上带来 `+2.36 ± 1.12` 层与 `34/16/50` 的优势。
2. **为何 A5 Steam（`38.96 ± 2.54`）仍低于 150 种子均值（`44.11`）**：
   - **随机面板方差不可忽视**：即便同在 Epoch 11 仿真内，`overhaul` A5 在 Panel B (`50` 种子) 为 `39.90 / 41.08`，而在 Panel A (`100` 种子) 为 `45.34 / 45.63`——面板自身落差已达 `5.4` 层；Steam A5 仅 `n=25`（95% CI `[33.99, 43.93]`）尚未做**同种子实机 vs 仿真配对**。
   - **策略自身与 Mod 时序因素**：`overhaul` 在旧规则下训练，实机 A5 25 局死因集中在 Act-2 精英/小怪与 Act-3 Boss；实机侧也刚合入 Epoch 11 `BossSnapshotBuilder` / `EventOutcomeModel` A0–A20 预告同步与新版 `sts_native_search.dll`。
3. **下一步建议**：先在 `epoch11-ascension-fidelity` 上基于同批 `25` 或 `50` 种子跑一次 **Epoch-11 Mod vs 仿真 A5 同种子配对对照**（确认去面板方差后的真实残差），再开启 Epoch-11 多进阶续训（尤其提升 A5–A10 与碎心稳定度）。
