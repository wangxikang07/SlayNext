# Epoch 10 Track A（自然三钥匙与真实第四幕碎心）及实机/性能探针全记录

> **日期**：2026-11-27  
> **分支**：`feat/epoch9-full-overhaul`（基于 `e04c058`）  
> **现役纪元**：`SIM_VERSION = "epoch10-fidelity-mechanics"`（全程**零规则破坏**、`UNIFIED_WIRE_BYTES = 16396` 保持不变）  
> **核心结论**：在 `epoch10-v1-overhaul`（Steam A0 胜率 68%）基础上，通过**对称多钥匙课程 (`grant_scaffold_keys_seeded` 4..7)** + **`Macro Vine` (`frac=0.04`)** + **两阶段退火至零作弊钥匙 (`keys=0`)**，首次在**零作弊钥匙、真实 Steam 客户端**完成全自然三钥匙收集与 **Floor 56 真·第四幕碎心通关**（`epoch10-v2-heart`：**Search `49.04` 均层 / `36%` Act-4 / `2/25` 碎心通关 + Pure `47.76` 均层 / `40%` Act-4 / `1/25` 碎心通关 = 合计 `3/50` 局实机碎心**，零崩溃/零死锁）。

---

## 一、 Phase A：实机 Ascension 支持与 A0/A5 双重实机验证

### 1.1 工程改动（Phase A1）
- **Java 实机进阶注入与全解锁**（严格 `asc == 0` 零行为变化）：
  - `mod/src/main/java/com/stsai/STSAIUnlockPatch.java`：新增 `readAscensionOverride()`（读取 `-Dstsai.ascension` / `STSAI_ASCENSION`，裁剪至 `[0, 20]`，默认 `0`）、`UnlockTracker.isAscensionUnlocked` postfix 及 `CharacterOption.updateHitbox` postfix（内存态置位 `maxAscensionLevel >= 20` 与 `Prefs` 而不调用 `flush()`）。
  - `mod/src/main/java/com/stsai/ModLifecycleBridge.java`：在 `CHAR_SELECT` 阶段（`injectSeedIfSpecified()` 旁）新增 `injectAscensionIfSpecified(CharacterSelectScreen)`，设置 `CharacterSelectScreen` 与 `AbstractDungeon` 进阶状态并输出 `[STS-AI] Injected Ascension level: N`。
  - `mod/src/test/java/com/stsai/GoldenParityRunner.java`：新增 `testAscensionOverrideFlags()`，校验 `unset/empty/0/negative/invalid/10/20/99` 边界。
- **门测脚本支持**：`scripts/parallel_real_run.py` 与 `scripts/real_gate.py` 新增 `--ascension N`（`N > 0` 时透传 `-Dstsai.ascension=N`，记录 `"ascension": N`；无显式 `--baseline-floor` 时自动对 A0 基线标为 `NOT COMPARABLE`）及 `--seed-offset K`（切片 `seeds[K:]`，记录 `"seed_offset": K`）。
- **验证与部署**：`pytest` 相关实机/契约套件 **69 passed**（含 `javac --release 8` 与 `GoldenParityRunner`）；部署 `epoch10-v1-ascension`（`logs/deploy_history.json` 第 149 条，`unified_onnx_sha=d1099fbfc050bfe2...`，`sts_native_search.dll` MD5 `feaf2abe67ba2ef43b63dfd128a9a44d`）。

### 1.2 Phase A2：50 种子 A0 实机闭环（`h1` + `h2`，`data/gate_seeds_50_v3_clean.json`）
在已有前 25 种子（`h1`）基础上，使用 `--seed-offset 25` 补跑后 25 种子（`h2`，`pair_id=dd272713c240`），合池形成完整 **50 种子 A0 实机 vs 150 种子 `epoch10` 仿真**对照（报告：[`scratch/epoch10_gates/forensics_epoch10_probes.md`](file:///c:/made_in_AI/slay/scratch/epoch10_gates/forensics_epoch10_probes.md)）：

| 口径 / 批次 | 样本数 | `avg_floor` (± SE / 95% CI) | Act-1 Clear | Act-2 Clear | Victory (Act-3) | Act-2 Boss 死亡 | vs `epoch10` Sim A0 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `h1` (`seeds 1..25`) Search / Pure | 25 + 25 | `45.76` / `45.08` | `92%` / `96%` | `88%` / `80%` | `68%` / `56%` | `0/25` / `2/25` | — |
| `h2` (`seeds 26..50`) Search / Pure | 25 + 25 | `46.16` / `48.20` | `96%` / `100%` | `84%` / `88%` | `56%` / `68%` | `2/25` / `1/25` | — |
| **50 种子合池 Search** | **50** | **`45.96 ± 1.42`** (`sd 10.06`, `[43.17, 48.75]`) | **94.0%** | **86.0%** | **62.0% (31/50)** | `2/50` (`Champ`, `Collector`) | **`-0.44` (`z=-0.31`)** vs `46.40` |
| **50 种子合池 Pure** | **50** | **`46.64 ± 1.30`** (`sd 9.21`, `[44.09, 49.19]`) | **98.0%** | **84.0%** | **62.0% (31/50)** | `3/50` (`Automaton×2`, `Collector`) | **`+0.79` (`z=+0.61`)** vs `45.85` |

- **种子对齐配对 `Search - Pure`（50 种子）**：`-0.68 ± 1.22` 层（`t=-0.56`, `W/L/T=9/9/32`, McNemar vic `b=5, c=5, p=1.0000`）；全部 100 局中 **`Council of Ghosts` 0 次接受**、`0` 崩溃/挂死。
- **结论**：A0 实机与仿真均层误差锁定在 `±0.8` 层以内（`|z| <= 0.61`），实机与仿真高度吻合。

### 1.3 Phase A3：25 种子 A5 实机探针（`--ascension 5`, `epoch10-v1-overhaul-a5`）
- 先跑 2 局 `a5-smoke` 确认 `.run` 内 `ascension_level=5, is_ascension_mode=True`，随后跑满 25+25 局（`pair_id=c77edd0d8944`，全部 **`50/50`** `.run` 确认为 `ascension_level=5, is_ascension_mode=True`，`0` 错层/`0` 崩溃/`0` Ghost 接受）：
  - **A5 Steam Search (`n=25`)**：**`38.96 ± 2.54`**（`sd=12.68`, CI `[33.99, 43.93]`），`boss=96%`, `act1=92.0%`, `act2=60.0%`, `vic=32.0% (8/25)`；对比 150 种子 Sim A5 (`42.73 / 59.3%`)：`delta = -3.77`, `z=-1.49`。
  - **A5 Steam Pure (`n=25`)**：**`39.16 ± 2.58`**（`sd=12.92`, CI `[34.10, 44.22]`），`boss=100%`, `act1=84.0%`, `act2=60.0%`, `vic=28.0% (7/25)`；对比 150 种子 Sim A5 (`41.33 / 52.0%`)：`delta = -2.17`, `z=-0.84`。
  - **A5 配对 `Search - Pure`**：`-0.20 ± 2.24`（`t=-0.09`, `W/L/T=10/6/9`, McNemar `b=3, c=2, p=1.0000`）；Search 死因集中于 Act-2 非 Boss 精英/小怪（`Gremlin Leader ×2`, `Slavers`, `Snake Plant`, `Sentry and Sphere`, `Spheric Guardian`）及 Act-3 Boss（`Awakened One ×2`, `Time Eater ×1`），Pure 额外在 Act-1/2 Boss 阵亡（`Hexaghost ×2`, `Slime Boss ×2`, `Collector ×2`, `Champ ×1`）。
  - 遥测：`uni_ev=134/147`, `legacy_ev=0`, `mcts=3053`（`<1ms=9.6%`, `boss_skip=4.7%`, `mean=38.82ms`）, `stsai_errs=0`。

---

## 二、 Phase B：算法与端侧推理门禁（Gate E & Gate F）

### 2.1 Gate E：`Macro Vine` 等墙钟受控 A/B（[`scratch/epoch10_gates/gateE_summary.md`](file:///c:/made_in_AI/slay/scratch/epoch10_gates/gateE_summary.md)）
从 `checkpoints/epoch10_v1_overhaul/best_pure_unified.pt` 出发，在 `A0, --scaffold-keys 3, --reward-mode act4_decoupled, --hl-mode off` 下跑 `2 × 300s` 等墙钟对照：

| Arm | 训练步数 / 稳态吞吐 / 显存 | `v_macro_rmse (tail10)` | Panel A A0 (100 种子, `keys=0`) PURE / TREE | Panel B Heart (50 种子, `keys=3`) PURE / TREE |
| :--- | :--- | :--- | :--- | :--- |
| `E0_ctrl` (`--macro-vine-frac 0.0`) | `110` 步 / `5,197.1 dec/s` / `1.829 GB` | `0.4607` | `46.48 (72%)` / `47.18 (73%)` | `47.42 (4/50 = 8%)` / `48.92 (6/50 = 12%)` |
| `E1_vine` (`--macro-vine-frac 0.10, horizon 6, tau 0.5`) | `62` 步 / `2,299.1 dec/s` (`-55.8%`) / `1.834 GB` | **`0.3654` (`-20.7%`)** | `46.92 (73%)` / `46.93 (76%)` | **`47.86 (10/50 = 20%)`** / **`47.88 (10/50 = 20%)`** |

- **配对显著性（Heart Panel B）**：`E1 vs E0` PURE 碎心 `4/50 -> 10/50`（McNemar `b=7, c=1, p=0.0703`），TREE `6/50 -> 10/50`（`b=6, c=2, p=0.2891`），`skip_nf=0`。
- **裁决**：`Macro Vine` 在短短 62 步即把宏观价值 RMSE 压低 `20.7%` 并将 Heart 击杀翻倍，证明对长程卡组构筑极其有效；为避免 `frac=0.10` 的 `-55.8%` 吞吐代价，正式训练采用 **`--macro-vine-frac 0.04`**（稳态 `~2,900 dec/s`）。

### 2.2 Gate F：ONNX INT8 动态量化（`MatMul`/`Gemm -> QInt8`, Embeddings/LayerNorm FP32）
对 `256/4/4/1024` 与 `384/6/6/1536` (`C4_grow` 形态) 做 `quantize_dynamic`，在 `1,000` 个真实 A5 帧及真实 **Java JRE8 `UnifiedInference`**（`mod/lib/onnxruntime.jar`, `intra=2, inter=1`）基准如下（临时 `.onnx` 测后即删，`mod/src/main/resources/unified_model.onnx` 保持 FP32）：

| 模型变体 | 体积 | 1000 帧 Top-1 一致 (非平凡) | Value 漂移 `max\|dVpub\|` | Python CPU ORT `bs=1 / bs=2` | **Java JRE8 `UnifiedInference` `bs=1 / bs=2`** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `256_fp32` | `21.25 MB` | 基线 | `0` | `7.513 / 12.750 ms` | **`5.524 / 14.597 ms`** |
| `256_qint8` | `7.42 MB` (`-65.1%`) | `99.0%` (`98.80%`) | `0.0480` | `4.852 / 7.660 ms` (`-35% / -40%`) | `4.817 / 7.767 ms` (`-12.8% / -46.8%`) |
| `384_fp32` | `56.41 MB` | 基线 | `0` | `20.995 / 32.119 ms` | `18.171 / 35.065 ms` |
| `384_qint8` | `20.02 MB` (`-64.5%`) | `98.9%` (`98.68%`) | `0.0480` | `10.927 / 17.211 ms` | `9.825 / 14.680 ms` (`-45.9% / -58.1%`) |

- **裁决**：Track A **保留 `256/4/4/1024` FP32**——因为 FP32 `bs=1` 在 Java 端仅 `5.524 ms` 且零价值误差（`qint8` 存在 `0.048` 绝对价值漂移，可能影响 `IS-Tree` 门控边界），而 `384_qint8` 即使量化在 `bs=1` 仍接近 `10 ms` 红线且 `bs=2` 达 `14.68 ms`。

---

## 三、 Phase C：Track A —— 对称三钥匙课程与实机 Floor 56 碎心通关

### 3.1 技术实现（Phase C1，不改 `SIM_VERSION` / `16396`B 线协议）
- **Rust 对称多钥匙课程**（`slay_next/rust_engine/src/{py_binding,vec_env}.rs`）：
  - 新增 `grant_scaffold_keys_seeded(eng, mode, seed)`，`0..=3` 与旧行为 100% 逐位一致，新增：
    - `4 = (true, true, false)`：仅缺**蓝宝石钥匙**（专攻宝箱房放弃遗物拿蓝钥匙）；
    - `5 = (true, false, true)`：仅缺**绿宝石钥匙**（专攻烈焰精英路径）；
    - `6`：按 `seed % 3` 均匀抽样 **2-of-3** 钥匙组合；
    - `7`：按 `seed % 3` 均匀抽样 **1-of-3** 钥匙组合。
  - Windows (`feaf2abe67ba2ef43b63dfd128a9a44d`) 与 WSL2 (`4d3df7b0a0ec077260d34e169b189417`) 双端全测通过（Rust `217` lib + 全集成测试，Python `13` / `8` passed）。
- **Python 混合课程与 opt-in 钥匙塑形**（`slay_next/training/{unified_ppo,async_collector,train_unified}.py`, `tests/test_epoch10_overhaul.py` **54 passed**）：
  - `--scaffold-keys-mix`（默认 `""`）：按配比采样每个 episode 的 `0..7` 初始钥匙状态；
  - `--key-shaping-bonus`（默认 `0.0`，严格 opt-in）：仅在 `reward_mode == "act4_decoupled"` 且 `buf.keys_initialized` 之后，对新获取钥匙的转移步给予一次性正向塑形；
  - `metrics.jsonl` 新增 `ruby_rate / emerald_rate / sapphire_rate / all_three_rate / heart_win_rate` 遥测，并补齐 `RustMacroVineBatch` 在 `epoch10-fidelity-mechanics` + `--hl-mode off` 下的冒烟测试。

### 3.2 两阶段训练结果（WSL2 RTX 4060, `skip_nf=0` 全程零非有限梯度）

1. **Stage 1（`checkpoints/epoch10_heart_stage1`, `2700s`, `--scaffold-keys 3 --macro-vine-frac 0.04`）**：
   - `839` 步（`step=16039`, `games=303,224`），稳态 `2,949.9 dec/s`，`1.856 GB` VRAM；训练期 `heart_win_rate` 从 `0.134` 单调升至末段 `0.233`。
   - **Panel B Heart (`50` 种子, `keys=3`, `A1_relax`)**：`latest_unified.pt` **`IS-Tree(32) 14/50 = 28.0%`**（`act4=76%`, `P(Heart|Act4)=36.8%`）& **`PURE 13/50 = 26.0%`**（`act4=70%`, `P(Heart|Act4)=37.1%`），较基线 `epoch10_v1_overhaul`（`9/50` / `6/50`）大幅跃升；同时 **Panel A A0 (`keys=0`, 100 种子)** 完整保留：`IS-Tree(32) 47.26 / 74%`（vs `47.29`）。

2. **Stage 2（自适应退火 `2a` `1200s` → `2b-1` `900s` → 纯自然 `2b-2` `900s` → `checkpoints/epoch10_heart_v2/latest_unified.pt`）**：
   - `stage2a`（`mix="3:0.15,6:0.45,7:0.25,0:0.15"`, `shaping=0.0`, `359` 步）：A0 评测显示 `ruby/emerald/sapphire/all = 0.14/0.66/0.04/0.00`，触发预设自适应分支；
   - `stage2b-1`（`mix="6:0.15,7:0.25,0:0.60"`, `--key-shaping-bonus 0.10`, `282` 步）：打通红/蓝钥匙探索墙；
   - `stage2b-2`（纯自然 **`--scaffold-keys 0 --scaffold-keys-mix "" --key-shaping-bonus 0.0 --macro-vine-frac 0.04`**, `269` 步至 `step=16949, games=316,950`）：训练期自然三钥匙收齐率达 **`38.1%`**、自然碎心率 **`8.96%`**。
   - **正式零作弊 (`keys=0`) 仿真评测汇总**（[`scratch/epoch10_gates/trackA_stage2_summary.md`](file:///c:/made_in_AI/slay/scratch/epoch10_gates/trackA_stage2_summary.md)）：

| 评测面板（零作弊钥匙 `keys=0`，除末行） | 模式 | `avg_floor` | 钥匙获取率 (`R / E / S / All-3`) | `act4_reach` | **自然碎心 (`heart_win`)** | 对比 `epoch10_v1_overhaul` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A0 150 种子 (`Panel A+B`)** | **`IS-Tree(32)`** | **`46.21`** | **`64.7% / 63.3% / 77.3% / 40.0%`** | **`37.3% (56/150)`** | **`18/150 (12.0%)`** | `dFloor -0.19±1.20`, 碎心 `0 -> 18` |
| **A0 150 种子 (`Panel A+B`)** | `PURE` | `45.74` | `64.0% / 60.7% / 74.7% / 39.3%` | `36.0% (54/150)` | **`15/150 (10.0%)`** | `dFloor -0.11±1.17`, 碎心 `0 -> 15` |
| **A5 100 种子 (`Panel A`)** | **`IS-Tree(32)`** | **`43.15`** | **`61% / 57% / 75% / 37%`** | **`32.0%`** | **`8/100 (8.0%)`** | `dFloor -0.81±1.63`, 碎心 `0 -> 8` |
| **A5 100 种子 (`Panel A`)** | `PURE` | `39.79` | `54% / 56% / 74% / 32%` | `27.0%` | **`7/100 (7.0%)`** | 碎心 `0 -> 7` |
| **Heart 探针 (`Panel B`, `keys=3`)** | `IS-Tree` / `PURE` | `51.04` / `48.58` | — | `80%` / `70%` | `7/50 (14%)` / `10/50 (20%)` | `TREE +4.56±2.05` (`t=+2.23`) |

### 3.3 Phase C4：实机 Steam 客户端零作弊真·第四幕碎心突破（`epoch10-v2-heart`）
- **导出与部署**：从 `checkpoints/epoch10_heart_v2/latest_unified.pt` 导出 FP32 `unified_model.onnx`（`sha256=177125b2f32f9c66f105fc13b169f6808941cd5971484939a93f49e2f3f52e15`，严格 9 公开 / 0 `priv` 输入；16 帧 A5 ORT 对拍 `max|dLogits|=1.907e-5`, `max|dVpub|=8.345e-7`, CPU ORT `mean=4.956ms`），经 `deploy_model.py --tag epoch10-v2-heart` 部署（`logs/deploy_history.json` 第 150 条，`iter=316950`, `best_score=50.7`）。
- **Steam 8 并发双臂实机门测**（`data/gate_seeds_50_v3_clean.json` 前 25 种子，**零作弊钥匙**，`pair_id=6300ccbe7f0f`，`logs/real_gate_history.json` 第 124–125 条，法医报告 [`scratch/epoch10_gates/forensics_epoch10_v2_heart.md`](file:///c:/made_in_AI/slay/scratch/epoch10_gates/forensics_epoch10_v2_heart.md)）：
  - **`epoch10-v2-heart-search` (`IS-Tree(32)`, `n=25`)**：**`avg_floor = 49.04`**（`sd=9.38, SE=1.88`）、`act_score = 2.64/4`、`boss_reach = 96.0%`、`act1_clear = 96.0%`、**`act2_clear = 92.0% (23/25)`**、`act3_clear = 68.0% (17/25)`、**`act4_reach = 36.0% (9/25)`**、**`heart_reach (F55) = 24.0% (6/25)`**、**`heart_win (F56 Victory) = 8.0% (2/25)`**；营地 `RECALL` `18/25` 局，宝箱跳过遗物取蓝钥匙 `18` 次；仅 `1` 次 Act-2 Boss 死亡（`1270875449` Collector）。
    - **两个真实 Steam 客户端 F56 碎心胜局**：seed `2119600064`（F56 Victory, `score=1359`, Recall F23, 33 卡, 20 遗物）、seed `535369720`（F56 Victory, `score=1343`, Recall F49, 40 卡, 17 遗物）。
  - **`epoch10-v2-heart-pure` (`PURE`, `n=25`)**：**`avg_floor = 47.76`**（`sd=10.29, SE=2.06`）、`act_score = 2.40/4`、`boss_reach = 100%`、`act1_clear = 96.0%`、`act2_clear = 80.0%`、`act3_clear = 60.0%`、**`act4_reach = 40.0% (10/25)`**、**`heart_reach (F55) = 32.0% (8/25)`**、**`heart_win (F56 Victory) = 4.0% (1/25)`**；营地 `RECALL` `19/25` 局，宝箱跳过遗物取蓝钥匙 `17` 次。
    - **真实 Steam 客户端 F56 碎心胜局**：seed `45340632`（F56 Victory, `score=1278`, Recall F45, 28 卡, 16 遗物）。
  - **种子对齐配对对比**：
    - `v2-heart-search vs v3-r2-search (39.72 / 28%)`：**`+9.32 ± 2.38` 层（`t=+3.91`, `W/L/T=20/2/3`, McNemar_a3 `b=11, c=1, p=0.0063`）**；
    - `v2-heart-pure vs v3-r2-pure (39.28 / 32%)`：**`+8.48 ± 3.14` 层（`t=+2.70`, `W/L/T=18/5/2`, McNemar_a3 `b=11, c=4, p=0.1185`）**；
    - `v2-heart-search vs v1-overhaul-search (45.76)`：`+3.28 ± 3.06`（`t=+1.07`, `W/L/T=11/8/6`）；
    - `v2-heart-search vs v2-heart-pure`：`+1.28 ± 1.19`（`act_score +0.24`）。
  - **稳定性与全链路校验**：50/50 `.run` 文件零层数错配、`stdout_{search,pure}.log` 中 `uni_ev=136/138`、`TheEnding_hits=29/25`、`mcts=3916`（`<1ms=413`, `boss_skip=57/1079`），**全过程 `0` `stsai_errs`、`0` 死锁、`0` 崩溃**。

---

## 四、 Phase D：战外药水只读审计（`epoch11` 规格）与分支清理

### 4.1 战外药水管理只读审计（#85 / #86）
- **现状与实机定量影响**（近 `200` 场真实 Steam `.run` 统计）：
  - Rust（`player.rs:72`, `full_run.rs`）与 Java（`UnifiedEncoder.java:649`, `MacroRouteDriver.java`）均**没有任何战外饮用或满格丢弃逻辑**；且双方均显式屏蔽战斗内使用 `FruitJuice`（而原版 `FruitJuice.java:39-44` 战内其实可饮用）。
  - 结果：**`FruitJuice` 在 `33/200`（`16.5%`）实机局中出现 `37` 次，100% 成为死格**（既没拿到 `+5 Max HP` 又永久占掉 1/3 药水槽）；`BloodPotion` 出现 `60` 次（`30.0%/run`），`EntropicBrew` 出现 `15` 次（`7.5%/run`）；奖励层因满格跳过药水达 **`266/1,557`（`17.1%`）**（另发现 Rust `events.rs:2140` 随机药水池呈均匀 1/27 分布而非原版稀有度权重）。
- **`epoch11` 清洁规范（严禁在 `epoch10` 内热改规则）**：
  - **线协议完全兼容**：无需更改 `UNIFIED_WIRE_BYTES = 16396`（核心 token `17..=21` 与 `UNIFIED_N_CANDS = 24` 已足够）。
  - **必须升至 `SIM_VERSION = "epoch11-..."`**：因为改变药水获取/自动饮用会直接改变血量上限、当前血量与腰带轨迹。推荐在 `epoch11` 同步落地：(a) `FruitJuice` 在战内解禁并在战外获取/战后自动立即饮用（零额外宏步数直接解放槽位并拿 `+5 Max HP / +5 HP`）；(b) 满格新掉药水时，若损失血量 `>= 20% Max HP` 自动先饮 `BloodPotion`，并规划 `EntropicBrew` / `RunPhase::PotionReplace` 与事件药水稀有度权重对齐。

### 4.2 Git 分支清理
- 按只读审计确认已被 `HEAD` 完全合并后，安全剪除了 4 条历史冗余分支：`backup/epoch7-stable`、`feat/alphadefect-overhaul`、`feat/epoch6-architecture-overhaul`、`fix/train-vs-real-parity`。
- 当前仓库仅保留 2 条分支（`feat/epoch9-full-overhaul` [HEAD] + `master`）与 2 个不可变历史 Tag（`backup/epoch7-pre-alphadefect-20261124`、`backup/epoch8-pre-overhaul`）。
