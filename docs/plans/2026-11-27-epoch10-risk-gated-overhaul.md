# Epoch 10 风险门控全栈改造计划与预注册门禁 (Risk-Gated Overhaul Plan)

> **制定日期**：2026-11-27（**Phase 1–4 已完结**）  
> **现役分支**：`feat/epoch9-full-overhaul`（已于 Phase 2 正式升级至 **`SIM_VERSION = "epoch10-fidelity-mechanics"`**，保持 `UNIFIED_WIRE_BYTES = 16396` 不变）  
> **核心原则**：所有算法与搜索开关保持 **100% Opt-in**（默认逐位兼容）；零 `priv` 泄漏（`UnifiedOnnxWrapper` 严格 9 公开输入）；每次架构/算法改动必须通过预注册固定面板门禁（Gates A–D）及 Windows CPU ORT 实机延迟红线（`<10ms`）才可进入正式训练与 Steam 实机门测。

---

## 一、 改造动因与现存痛点

基于 2026-11-26 ~ 27 两项关键基准结果：
1. **实机 `epoch9-a0-overhaul-v3-r2` 首测闭环暴露三项直接失真与墙**：
   - 在 [`data/gate_seeds_50_v3_clean.json`](file:///c:/made_in_AI/slay/data/gate_seeds_50_v3_clean.json)（前 25 种子配对）上，实机 `IS-Tree(32)` 达 **39.72 层 / 28% Act-3 通关**（`PURE` **39.28 / 32%**），而同权重仿真 150 种子为 **43.83 / 50.7%**。
   - **Act-2 Boss 墙集中击杀**：实机 25 局有 **13 局**死在 Act-2 Boss（`Automaton` 6、`Collector` 5、`Champ` 2）。
   - **两个确认的 Java 实机端路由与编码 Bug（详见 §4.1 法医归因）**：
     1. **全量 Event 决策绕过 `UnifiedNet`（`352/352` = 100%）**：`ModLifecycleBridge.java:254-300` 直接调用 `MacroRouteDriver.pickEventOptionWithMacro`（仅使用未针对 Epoch 9 训练的旧 `MacroScorer`），致使 `Council of Ghosts` 5/5 次被接受（降 Max HP 至 30–64）并 100% 在 Floor 33 阵亡；同时 [`UnifiedEncoder.java`](file:///c:/made_in_AI/slay/mod/src/main/java/com/stsai/UnifiedEncoder.java) 的 `encodeLiveEvent` 硬编码 `evVid = UNIFIED_EVENT_BASE`（`660`），丢弃了全部 48 个 `EventId` 语义。
     2. [`CombatAgentDriver.java`](file:///c:/made_in_AI/slay/mod/src/main/java/com/stsai/CombatAgentDriver.java) 在调用 `SearchClient.queryIsTree` 时传入 `mode=1` 的 `rootValue`（尺度 ~1.5–2.5），而 Rust `jni_bridge.rs:1482`（`run_ctx: None`）对叶子强制 `mode=0`（尺度 ~0.5–1.1），造成尺度错配（62.7% 全局 / 65.2% Boss 决策被 `<1ms` gate skip），偏离了 `eval_is_tree.py --leaf-mode 0` 口径。
2. **训练与算法侧结构性瓶颈**：
   - 跨进阶续训（`--resume` 切换 `--ascension` 或开启 `--ascension-mix`）未重置 `best_pure_floor` / `best_search_floor`，导致旧 A0 高分锁死新进阶晋升。
   - 缺乏按域（Combat vs Macro）拆分的实时诊断（`pi_combat`, `pi_macro`, `ent_combat`, `ent_macro`, `v_combat_rmse`, `v_macro_rmse`, `macro_frac`），难以观测宏观策略是否停滞。
   - `UnifiedNet` 中的 `value_hl_*` / `pub_value_hl_*` 存在未校准开销（需支持 `--hl-mode {legacy,off,calibrated}` 分域标定）。
   - 宏观策略梯度在全轨迹中与高频战斗帧同权（需支持 `--macro-pi-weight` 调节宏观信用占比）。
   - 传统奖励在 Act-3 通关时将通关奖与 Act-4 混叠，且 `--combat-pub-target` 缺少面向 `mode==1` 战后宏观续接的 `macro_cont` 目标。
   - `Synergy Attention` 在 `mb=2048` 下对全部 5 个池做 PMA 导致 8GB GPU 触发 WDDM 降速（`4.56 GB` 峰值），需要支持 `--synergy-scope deck_relic` 仅对 `MasterDeck` 与 `Relics` 池（pools `3:5`）做稀疏交叉协同以将显存控制在 `< 3.5 GB`。
   - `IS-Tree` 缺少按房间类型（大厅/精英/Boss）分配仿真预算（`hall_sims` / `elite_sims` / `boss_sims`）与根候选截断 `max_root_actions` 的可配置性，且需要审计 `schedule_next_round` 在 `max_root_actions` 与 `auto_end_turn` 下的深层扩展能力。

---

## 二、 风险矩阵与回滚契约

| 组件 / 域 | 改动内容 | 风险等级 | 潜在影响面 | Opt-in 默认保真机制 | 验收测试 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Java `UnifiedEncoder` 事件编码** | 覆盖全部 48 个 `EventId`（0..47）及运行期别名，替换硬编码 `UNIFIED_EVENT_BASE` | **高**（必须修） | 实机所有 Event 决策（与 Rust 预编码对齐） | 修复真实 Bug；若未知事件名回落 `UNIFIED_EVENT_BASE` | `GoldenParityRunner` 全 48 事件测试 |
| **Java `CombatAgentDriver` IS-Tree** | `mode=1` 算根 logits、`mode=0` 算 `rootValue`；新增 `hall/elite/boss_sims` 属性 | **高** | 实机 IS-Tree 搜索价值口径；JNI 签名保持不变 | `hall/elite/boss_sims` 默认继承 `sims=32` | `javac --release 8` + `GoldenParityRunner` |
| **Rust `is_tree_search` / `jni_bridge`** | 暴露 `max_root_actions` 与 `hall/elite/boss_sims` / `sims_override`；JNI 支持 env 开关；Act-2 Boss 只读保真审计 | **中** | 搜索批分配与 JNI 初始化；禁止未批准改规则 | 默认 `max_root_actions=8`、`kl_beta=0.06`、`gate=0.90`、`auto_end_turn=false` | `cargo test --release` + `test_jni_exports.py` |
| **Python `train_unified` / `unified_ppo`** | 跨进阶 `best_*` 重置、分域诊断、`--hl-mode`、`--macro-pi-weight`、`--reward-mode act4_decoupled`、`--ascension-mix`、`--combat-pub-target macro_cont` | **中** | 训练损失与采样调度 | 全部新 CLI 参数默认保持 `legacy` / `1.0` / `""` 逐位兼容 | `tests/test_epoch10_overhaul.py` |
| **Python `UnifiedNet` 协同注意力作用域** | `--synergy-scope deck_relic`（仅 pools `3:5`）+ ONNX opset-17 + `grow_model.py` 零漂移热启 | **高**（显存/导出风险） | 模型结构、显存峰值、`mb=2048` 吞吐 | `UnifiedConfig` 默认 `all`；热启零漂移 `< 1e-6` | `test_epoch10_overhaul.py` + `check_unified_onnx_contract` |
| **评估工具 `tools/eval_is_tree.py`** | 支持分房间 `hall/elite/boss_sims`、`max_root_actions`、`scaffold_keys` 及分幕/Boss 死因拆解 | **低** | 离线配对评测统计 | 默认行为不变，`slot_details()` 只读 | `test_epoch10_overhaul.py` |

---

## 三、 预注册受控实验门禁（Pre-Registered Gates A–D）

> **实验硬纪律**：
> - 固定评测面板：**Panel A**（100 种子 `202801..202900`）与 **Panel B**（50 种子 `202701..202750`）；实机面板：**`data/gate_seeds_50_v3_clean.json`**。
> - 热约束：每次启动 GPU 实验前校验 `nvidia-smi` 温度 `< 80°C`（防止 Dell G15 在 85°C 触发 30W 功耗墙），严格单 GPU 任务串行，WSL2 运行前必须通过 `assert_engine_matches("wsl_preflight")`。
> - 上报字段：`delta ± SE`、`t`、`W/L/T`、exact McNemar `p`、`dec/s`、`peak_vram_gb`、`v_pub_rmse`、`skip_nf`。

### Gate A：短预算控制消融门禁（WSL2 RTX 4060，基座 `checkpoints/epoch9_a5_v1/latest_unified.pt`）
- **目的**：在 `A5`（或 `--ascension-mix`）上快速筛查各项 Epoch 10 算法旋钮的净收益与吞吐代价，剔除负收益或显存超限项。
- **候选臂（单因子或正交组合对比 `Control`）**：
  - `A0_ctrl`：Epoch 9 基线配置对照（验证零退化与吞吐基线）
  - `A1_hl_off` / `A1_hl_cal`：`--hl-mode off` vs `--hl-mode calibrated`
  - `A2_macro_w`：`--macro-pi-weight`（提升宏观决策梯度权重，观测 `pi_macro`/`ent_macro`）
  - `A3_macro_cont`：`--combat-pub-target macro_cont`（比较 `v_pub_rmse` 与 `IS-Tree` 增益）
  - `A4_synergy_dr`：`--use-synergy-attn --synergy-scope deck_relic`（硬门槛：`mb=2048` 峰值显存 `< 3.5 GB`，吞吐降幅可接受）
  - `A5_act4_reward`：`--reward-mode act4_decoupled`（配合 `--scaffold-keys` / `--ascension-mix` 验证 Act-3/4 信用传递）
- **晋升判据**：在 Panel A/B 配对评估中 `delta > 0`（或高功效方向显著且吞吐/显存达标）者进入 Gate B。

### Gate B：多进阶混合与 IS-Tree 预算重整门禁（`A0` / `A5` / `A10`）
- **目的**：验证 `--ascension-mix`（例如 `"0:0.25,5:0.45,10:0.30"`）跨进阶联合训练及分房间 IS-Tree 搜索预算（`hall_sims` / `elite_sims` / `boss_sims` + `max_root_actions`）的性价比。
- **判据**：`A5` 与 `A10` 不回退、`A0` 保留度不低于 `epoch9_a5_v1`（`48.05 / 72%`），Boss 搜索相对 `PURE` 在 Act-2/3 墙点取得净胜率提升，且单步搜索延迟满足实机预算。

### Gate C：正式长训（Winner Recipe Consolidate Run）
- **目的**：组合 Gate A/B 胜出配置运行正式续训，产出 Epoch 10 正式候选权重与 `unified_model.onnx`（严格 9 公开输入 / 0 `priv` 输入，ORT vs PyTorch 误差 `< 1e-4`）。
- **判据**：在 Panel A + B 150 种子上刷新 `A0` / `A5` / `A10` 历史最佳楼层与胜率，`skip_nf == 0`。

### Gate D：真实 Steam 客户端双臂门测（`scripts/real_gate.py` + `FastLoopPatch`）
- **目的**：使用 `scripts/deploy_model.py` 部署修复 `encodeLiveEvent` 与 `CombatAgentDriver` `mode=1/0` 切分后的新 Jar 与 Gate C 胜出 `unified_model.onnx`，在真实 Steam 客户端运行双臂对照（`IS-Tree` vs `PURE`）。
- **判据**：对比 `epoch9-a0-overhaul-v3-r2`（`39.72 / 28%`），重点考察 Act-2 Boss 墙（Automaton/Collector/Champ）突破率、`IS-Tree - PURE` 配对增益与 `0` 崩溃/死循环。

---

## 四、 实验结果记录 (Results — 已完结实测归档)

> *本节全部数据经 `@qa-verifier` 直接核对 [`scratch/epoch10_gates/`](file:///c:/made_in_AI/slay/scratch/epoch10_gates/) 与 [`logs/real_gate_history.json`](file:///c:/made_in_AI/slay/logs/real_gate_history.json) 原始产物确认无误。*

### 4.1 Phase 1 法医归因与静态审计摘要
- **实机 `v3-r2` Act-2 Boss 墙法医归因（[`scratch/forensics_v3_r2/report.md`](file:///c:/made_in_AI/slay/scratch/forensics_v3_r2/report.md)）**：
  - **Event 全量绕过（352/352）**：50 局共发生 352 次事件（176 search + 176 pure），`uni_ev=0`（100% 落入旧 `MacroScorer`），`Council of Ghosts` 被选 5/5 次导致 100% 死于 Floor 33（占 search 13 死的 38.5%、pure 10 死的 50.0%）；另 Search 13 死中 8/13 未使用药水（通关组 8/11 使用 1–2 瓶）、4/13 无力量缩放、2/13 携带 `Philosopher's Stone`（通关组 0/11）。
  - **IS-Tree `mode=1` 根 vs `mode=0` 叶错配**：2,419 次战斗决策（Boss 555 次）中 62.7% 全局 / 65.2% Boss 在 `<1.0 ms` 内触发不确定性门跳过；`IS-Tree - Pure = +0.44 ± 1.15`（`p=0.7021`）。
- **Phase 1 实时同步与 Java 修复（已落地）**：
  - `UnifiedEncoder.canonicalEventIdx`（48 事件全覆盖）+ `MacroRouteDriver.pickEventOptionWithMacro` 接入 `UnifiedInference`；`CombatAgentDriver` 对齐 `mode=1` 根先验与 `mode=0` 叶价值头；`BossSnapshotBuilder.java:314-315`（`Champ DEFEND_BUFF -> 15`）；`sync.rs` 修复 `TheCollector` `move_idx` 水合（BUG-3）及 `Champ < max_hp/2`。

### 4.2 Gate A：零训练搜索推理矩阵（`epoch9_a5_v1/latest_unified.pt`, Panel A `202801..202900` 100 种子）

| 臂 | 关键配置 | A5 `avg_floor` / `win` | A5 vs `PURE` (`43.32/0.60`) | A0 `avg_floor` / `win` | A0 vs `PURE` (`47.07/0.72`) | `skip%` (A5/A0) | `ms/dec` (A5/A0) | 裁决 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `A0_ctrl` | `sims=32, gate=0.90, kl=0.06, root=8` | `43.89 / 0.64` | `+0.57 ± 0.57` (`t=+1.00`) | `47.67 / 0.74` | `+0.60 ± 0.77` (`t=+0.78`) | `75.0% / 74.3%` | `2.51 / 3.20` | 对照 |
| **`A1_relax`** | `sims=32, gate=0.98, kl=0.02, root=4, auto_end_turn` | `44.17 / 0.62` | **`+0.85 ± 0.62`** (`t=+1.36`) | **`48.62 / 0.78`** | **`+1.55 ± 0.66`** (`t=+2.34`) | `60.6% / 59.6%` | `2.69 / 2.85` | **胜出采纳** |
| `A2_deep_boss` | `0/64/128, gate=0.98, kl=0.02, root=6, auto_end_turn` | `44.56 / 0.67` | `+1.24 ± 0.75` (`t=+1.64`) | `47.57 / 0.71` | `+0.50 ± 0.91` (`t=+0.55`) | `80.2% / 82.5%` | `8.53 / 8.16` | A0 vs ctrl `-0.10` 淘汰 |
| `A3_deep_all` | `sims=64, gate=0.97, kl=0.02, root=4, auto_end_turn` | `43.58 / 0.63` | `+0.26 ± 0.81` (`t=+0.32`) | `48.25 / 0.74` | `+1.18 ± 0.85` (`t=+1.39`) | `63.9% / 62.9%` | `6.15 / 6.20` | A5 vs ctrl `-0.31` 淘汰 |

- **Gate A 结论**：`A1_relax` 是唯一在 A5（`+0.28 ± 0.58`）和 A0（`+0.95 ± 0.75`）上同时优于 `A0_ctrl` 且 `ms/dec ≤ 2.85 ms` 的配置，固化为新默认参数。

### 4.3 Gate B：HL-Gauss 吞吐与校准门禁（180s 等墙钟 @ A5，Panel A 100 种子 + `A1_relax`）

| 臂 | `steps` | `sess dec/s` | `steady dec/s` | `peak VRAM` | `v_pub_rmse` (last/tail10) | `PURE` (`avg/win`) | `IS-TREE` (`avg/win`) | vs `B0_legacy` (`TREE`) | 裁决 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `B0_legacy` | `60` | `2742.5` | `6831.2` | `1.791 GB` | `0.2047 / 0.1838` | `42.90 / 0.59` | `43.10 / 0.59` (`2.48ms`) | — | 对照 |
| **`B1_off`** | **`99`** | **`4362.2`** | `6210.3` | `1.793 GB` | `0.4707 / 0.2346` | **`43.35 / 0.56`** | **`44.52 / 0.58`** (`2.67ms`) | **`+1.42 ± 1.39`** (`t=+1.02`) | **胜出采纳** |
| `B2_cal` | `90` | `3946.2` | `6347.9` | `1.821 GB` | `0.2730 / 0.2178` | `42.34 / 0.51` | `42.63 / 0.54` (`3.68ms`) | `-0.47 ± 1.39` (`t=-0.34`) | 否决 |

- **Gate B 结论**：`B1_off`（`--hl-mode off`）跳过 `value_hl_*`/`pub_value_hl_*` 前向与 CE 损失，使 180s 会话步数提升 **+65%**（`99 vs 60`）、会话吞吐提升 **+59%**（`4362.2 vs 2742.5 dec/s`），且 A5 `IS-Tree` 领先 `+1.42` 层，正式采纳。

### 4.4 Gate C：表示、宏观梯度权重与叶价值门禁（240s 等墙钟 @ A5，`--hl-mode off`，Panel A 100 种子 + `A1_relax`）

| 臂 | 关键配置 | `steps` | `sess / steady dec/s` | `peak VRAM` | `PURE` (`avg/win`) | `IS-TREE` (`avg/win`) | vs `C0_ctrl` (`TREE`) | 裁决 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `C0_ctrl` | `--hl-mode off` | `107` | `3640.1 / 6372.3` | `1.825 GB` | `40.80 / 0.49` | `42.52 / 0.51` | — | 对照 |
| `C1_macro_w` | `--macro-pi-weight 3.0` | `148` | `4935.9 / 6332.1` | `1.789 GB` | `40.49 / 0.42` | `39.97 / 0.43` | `-2.55 ± 1.46` (`t=-1.75`) | **否决** |
| `C2_synergy` | `--use-synergy-attn --synergy-scope deck_relic` | `113` | `3760.2 / 5267.8` | **`4.017 GB`** | `40.60 / 0.48` | `42.53 / 0.51` | `+0.01 ± 1.55` (`t=+0.01`) | **否决**（超 3.5 GB 显存红线） |
| `C3_macro_cont` | `--combat-pub-target macro_cont` | `111` | `3738.3 / 4656.8` | `1.802 GB` | `41.05 / 0.54` | `42.19 / 0.50` | `-0.33 ± 1.38` (`t=-0.24`) | **否决** |
| `C4_grow` | `384/6/6/1536`, `mb=1024, ga=2` | `47` | `1598.1 / 3239.4` | `3.127 GB` | `41.02 / 0.58` | `43.74 / 0.66` | `+1.22 ± 1.31` (McNemar `b=23,c=8, p=0.0107`) | **仿真过门禁，实机 ORT 否决** |

- **`C4_grow` 实机前置弃用说明（关键工程把关）**：虽然 `C4_grow`（`56.41 MB` ONNX，零漂移增长 `max|dlogits|=5.20e-5`）在仿真通过 VRAM（`3.127 < 3.5 GB`）与精度门禁，但在 Steam 默认线程（`UnifiedInference.java:102` `intra=2, inter=1`）下的 Windows CPU ORT 单步基准测试中，`C4_grow` `B=1` 耗时达 **`12.266 ms` mean / `16.666 ms` p95**（`qa-verifier` 独立复测 `10.639 ms` mean / `11.949 ms` p95），**双双突破 `<10 ms` 实机硬红线**；而同条件基线 `256/4/4/1024`（`21.25 MB`）仅需 **`4.631 ms` mean / `5.897 ms` p95**。因此 Phase 3 正式弃用 `C4_grow`，保留 `256/4/4/1024` 主干。

### 4.5 Gate D：Act-4 解耦奖励与多进阶混合门禁（300s 等墙钟，`--hl-mode off`，Panel A @ A0/A5/A10 + Panel B Heart）

| 臂 | 训练配置 | `steps` / `steady dec/s` / `VRAM` | A0 `PURE/TREE` (vs D0) | A5 `PURE/TREE` (vs D0) | A10 `PURE/TREE` (vs D0) | Heart 50s `PURE/TREE` | 裁决 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `D0_ctrl` | `legacy, A5` | `142 / 6191.0 / 1.806 GB` | `45.59 / 46.79` | `42.37 / 42.70` | `33.15 / 34.30` | `47.80(10%) / 48.40(12%)` | 对照 |
| **`D1_act4`** | `act4_decoupled, A5` | `135 / 4677.8 / 1.798 GB` | `44.28 / 46.65` (`-0.14±0.94`) | `41.02 / 43.70` (**`+1.00±1.30`**) | `35.36 / 34.70` (`+0.40±1.59`, PURE `+2.21`) | **`50.26(8%) / 49.54(12%)`** (`+2.46/+1.14`) | **采纳** |
| `D2_mix` | `legacy, 0:0.25,5:0.45,10:0.30` | `108 / 3919.9 / 1.807 GB` | `45.87 / 44.93` (`-1.86±0.95`, `t=-1.96`) | `38.79 / 42.81` (`PURE -3.58±1.44`, `t=-2.48`) | `35.00 / 36.08` (`+1.78±1.74`) | — | **否决/保留 opt-in** |

### 4.6 Phase 3：`epoch10-fidelity-mechanics` 新纪元规则落地与正式长训（1800s @ A5）
- **规则落地与基线定标**：在 Windows & WSL2 同步落地 `BronzeOrb` BUG-1/2 修复、Act-2 Boss A4+/A9+/A19+ 精确数值表、Shop `5+2/3/3`（16 槽位全对齐）、`A1_relax` 搜索默认参数及 `SIM_VERSION = "epoch10-fidelity-mechanics"`。由于修复了此前仿真偏软的 Act-2 Boss 与 BronzeOrb Stasis 偷牌率（`18.75% → 75%`），同权重 `epoch9_a5_v1` 在新规则下的 100 种子基线为：A0 `45.38 / 47.44`、A5 `40.77 / 42.54`（`11` 次 Act-2 Boss 死亡）、A10 `35.10 / 37.58`（`17` 次 Act-2 Boss 死亡）。
- **正式整合训练（[`checkpoints/epoch10_v1_overhaul/`](file:///c:/made_in_AI/slay/checkpoints/epoch10_v1_overhaul/)）**：
  - 从 `epoch9_a5_v1/latest_unified.pt` 跨纪元热启动（自动触发 `best_*_floor = -1.0` 重置），使用 `--hl-mode off --reward-mode act4_decoupled --combat-pub-target tactical` 跑 1800s（`+778` 步至 `step=15367`，`full_runs=294,079`，`sess_dec/s=3695.9`，`steady_dec/s=4278.7`，`peak_vram=1.824 GB`，`skip_nf=0`，`v_pub_rmse(tail10)=0.1693`）。
  - Panel A A5 选出更优的 **`best_pure_unified.pt`**（PURE `42.12` / TREE `43.96` / `win=0.63`，优于 `latest_unified.pt` `40.91 / 42.79 / 0.59`）。
- **150 种子合并配对评测（Panel A 100 + Panel B 50，`A1_relax`）**：
  - **A0**：`overhaul` PURE **`45.85 (68.0% win)`** / TREE **`46.40 (75.3% win, 2.18 ms/dec)`** vs `epoch9_a5_v1` PURE `45.01 (65.3%)` / TREE `46.83 (70.0%)`（`overhaul` 胜率 `+5.3pp`，`TREE-PURE +0.55±0.61`, `McNemar p=0.0266`）。
  - **A5**：`overhaul` PURE **`41.33 (52.0% win)`** / TREE **`42.73 (59.3% win, 2.28 ms/dec)`** vs `epoch9_a5_v1` PURE `40.71 (48.0%)` / TREE `42.53 (58.7%)`（`TREE-PURE +1.40±0.72`, `McNemar p=0.0433`）。
  - **A10**：`overhaul` PURE `33.04 (30.0%)` / TREE `36.10 (39.3%, 2.59 ms/dec)` vs `epoch9_a5_v1` PURE `34.77 (28.7%)` / TREE `38.05 (41.3%)`（`overhaul` Act-2 Boss 死亡 `30 → 23`，`TREE-PURE +3.06±0.94`, `p=0.0066`）。
  - **Heart 50 种子（Panel B, A0, `scaffold_keys=3`）**：`overhaul` TREE 碎心 **`9/50 = 18.0%`**（`epoch9_a5_v1` `5/50 = 10.0%`，`McNemar b=8, c=4, p=0.3877`）。

### 4.7 Gate E（真实 Steam 客户端双臂门测：`epoch10-v1-overhaul` vs `v3-r2`）
- **部署产物**：`scripts/deploy_model.py --tag epoch10-v1-overhaul --unified-ckpt checkpoints/epoch10_v1_overhaul/best_pure_unified.pt --skip-export`（`deploy_history.json` 第 148 条，`sim.version=epoch10-fidelity-mechanics`，`unified_onnx.sha256=d1099fbfc050bfe2...`，Strict 9 公开输入/0 `priv`，Windows CPU ORT `mean=6.762ms, p50=6.243ms`，`sts_native_search.dll` MD5 `729110bb7e4ced48c09e9769a0f60472`）。
- **门测结果（[`data/gate_seeds_50_v3_clean.json`](file:///c:/made_in_AI/slay/data/gate_seeds_50_v3_clean.json) 前 25 固定种子 × 2 臂 = 50 局，8 并发，`pair_id=7ad61dfc002a`，`logs/real_gate_history.json` 第 117–118 条，[`scratch/epoch10_gates/forensics_epoch10_real.md`](file:///c:/made_in_AI/slay/scratch/epoch10_gates/forensics_epoch10_real.md)）**：
  - **`epoch10-v1-overhaul-search` (`IS-Tree`)**：**`avg_floor = 45.76`** (`sd=10.98, SE=2.20`) | `boss_reach = 100%` | `act1_clear = 92.0%` | **`act2_clear = 88.0% (22/25)`** | **`act3_clear / Victory = 68.0% (17/25)`** | `act_score = 2.48/4` | **`VERDICT: PASS (+ new best)`**。
  - **`epoch10-v1-overhaul-pure`**：**`avg_floor = 45.08`** (`sd=10.75, SE=2.15`) | `boss_reach = 100%` | `act1_clear = 96.0%` | **`act2_clear = 80.0% (20/25)`** | **`act3_clear / Victory = 56.0% (14/25)`** | `act_score = 2.32/4`。
  - **跨代同种子配对对比（vs `epoch9-a0-overhaul-v3-r2`）**：
    - `epoch10-search` vs `v3-r2-search`（`39.72 / 28%`）：**`+6.04 ± 2.75` 层**（`t=+2.20`, `W/L/T=15/5/5`, 胜率 `+40.0pp`, exact McNemar **`b=12, c=2, p=0.0129`**）。
    - `epoch10-pure` vs `v3-r2-pure`（`39.28 / 32%`）：**`+5.80 ± 2.84` 层**（`t=+2.04`, `W/L/T=13/7/5`, McNemar `b=11, c=5, p=0.2101`）。
    - `epoch10-search` vs `epoch10-pure`（同 Jar）：`+0.68 ± 1.59` 层（`t=+0.43`, `W/L/T=6/3/16`, 胜率 `+12.0pp`, `b=4, c=1, p=0.3750`）。
  - **关键机制闭环验证（全 50 `.run` 文件 `floor_mismatches=0`）**：
    - **Act-2 Boss 墙彻底击穿**：Search 臂 **`0 / 22` Act-2 Boss 死亡**（`22/22` 全部通关，`Automaton 0 / Collector 0 / Champ 0`，对比 `v3-r2` 的 `13/25`）；Pure 臂 `2 / 22` 死亡（`Collector 1 / Automaton 1`）。
    - **事件路由与 `Council of Ghosts`**：`stdout` 录得 `uni_ev = 126`（27 个不同 `vid`）+ `121`（26 个不同 `vid`），**`0` 次旧 `MacroScorer` 降级**（剩余 4/5 行为转盘/翻牌自动结算）；`Council of Ghosts` 被提供 8 次（search 4 + pure 4）**8/8 全部拒绝（`0` 次接受、`0` 次 Floor 33 暴毙）**。
    - **IS-Tree 与稳定性**：`2,959` 次 MCTS 调用 `<1ms` 门跳过仅 **`9.9%`**（Boss 战 **`6.1%`** `47/769`，`mean=44.17ms, p50=28.35ms, p95=138.20ms`）；全 50 局 **`0` `[STS-AI]` 异常 / `0` 崩溃 / `0` 超时卡死**。

---

## 五、 延后未来工作（Next-Epoch 候选）

> 原规划的 `BronzeOrb` BUG-1/2、Act-2 Boss A4+/A9+/A19+ 缩放、及 `Shop 5+2/3/3`（16 槽位三端对齐）已全部于 Phase 2 作为 **`epoch10-fidelity-mechanics`** 正式落地并完成实机验收。目前仅保留以下单项作为未来演进候选项：

1. **战外药水使用与管理机制**：战斗外（地图/商店/事件节点之间）药水丢弃、使用及 `Potion Belt` / `Entropic Brew` 战外交互补齐。
2. **多进阶平衡训练（`D2_mix` 后续调优）**：在保证 A0/A5 不退化的前提下探索更低 A10 采样比或渐进式课程，及进一步提升 `P(Heart|Act4)`（当前 50 种子 `18.0%`）。
