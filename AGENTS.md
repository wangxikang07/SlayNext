# SlayNext 核心项目记忆与工程规约 (Project Memory & Engineering Directives)

> 镜像链接自 `GEMINI.md`。系统实时状态唯一真源见 [`docs/STATE.md`](file:///c:/made_in_AI/slay/docs/STATE.md)，全量演进史见 [`docs/PROJECT_HISTORY.md`](file:///c:/made_in_AI/slay/docs/PROJECT_HISTORY.md)，此刻交接见 [`docs/HANDOFF.md`](file:///c:/made_in_AI/slay/docs/HANDOFF.md)，近期改造规划见 [`docs/plans/2026-12-01-epoch13-backlog-memo.md`](file:///c:/made_in_AI/slay/docs/plans/2026-12-01-epoch13-backlog-memo.md)。

---

## 1. 项目定位与三端铁律

- **项目目标**：纯算法（PPO + IS-Tree 搜索蒸馏 + 自博弈）驱动铁甲战士（Ironclad）在真实 Steam 客户端打通全四幕（A0–A20 碎心）。
- **三端拓扑（Epoch 8+ 现役 `UnifiedNet` 架构）**：
  1. **仿真端**：Rust 引擎（`slay_next/rust_engine/`，`SIM_VERSION = "epoch16-fidelity-flywheel"`，详见 `slay_next/engine_version.py`），提供 `RustVecUnifiedEnv`（`17,804` 字节零拷贝线协议 `UNIFIED_WIRE_BYTES = 17804`、`VOCAB_SIZE = 1024`）、`IsTreeSession` 闭环信念树搜索与 `A0–A20` 进阶缩放；启动即经 `assert_engine_matches()` 对账。
  2. **训练端（唯一现役入口）**：`slay_next/training/train_unified.py`（调度 `UnifiedNet`、`unified_ppo.py`、`muon.py`、`macro_replay.py`、`macro_vine.py`，双模式公私不对称 Critic，支持 `--recipe` 与 WSL2 Triton `compile=on`）。历史 `train_coevolution.py` / `train_long_run.py` / `train_macro.py` / `train_slaynext.py` 已退役，严禁作现役入口。
  3. **实机端**：Java Mod（`mod/src/main/java/com/stsai/`，`UnifiedEncoder` + `UnifiedInference` + `CombatAgentDriver` + `MacroRouteDriver` + `SearchClient` JNI `IsTreeSession` + `FastLoopPatch` 13 实例并发 + Wave 5 共享 GPU 推理服务，ONNX Runtime，严格 13 公开输入 / 0 `priv` 输入）。
- **三端铁律**：**训练仿真、实机编码、实机决策三者的观测与动作语义必须逐位一致**。任何跨端问题，先跑 `tools/lockstep_parity_audit.py` 与 `GoldenParityRunner` 定位哪一端偏离。

---

## 2. 用户立法与核心工程纪律（红线）

1. **三执行纪律**：
   - **测量先于判断**：不以 <15m 短窗或未控混淆作算法优劣定论；短窗仅验吞吐/显存/稳定性，正式对比看固定长训与学习曲线 AUC，且禁止对 `|z| < 1.96` 夸大为“显著/突破”。
   - **双臂 + 同面板 + 身份入档**：离线/实机对比一律同面板同权重或同起点配对比较，记 `mode`、`build_tag`、`onnx_sha`、`sim_version` 与 `z / McNemar p`。
   - **相位末提交 Git**：工单或阶段验证完成即通过 `scripts/precommit.py` 并提交 Git。
2. **实机门测规约（`scripts/real_gate.py`）**：
   - 使用未花过的固定种子面板同面板配对（推荐 `--dual` 每臂 ≥50 局、`--gpu-server --gpu-bf16`）；绝不跨纪元或跨面板直接相减 `avg_floor`。
   - `real_gate.py` 会校对 Jar 内 `buildinfo.properties` 身份并聚合 `unknown_entities.jsonl`（`[UNKNOWN]`）。
3. **二进制副本同步铁律（Windows `.pyd`/`.dll` + WSL2 `.so`）**：
   - 编译 Rust 后**一律通过 `python scripts/build_engine.py`** 同步 Windows 6 处 `.pyd` + 2 处 `sts_native_search.dll`，同步 WSL2 `~/slay` 后在 WSL2 重跑 `scripts/build_engine.py` 同步 5 处 `.so`，并由 `tests/test_engine_copies.py` 持续门控。
4. **SIM_VERSION 纪元制 & Schema 单一真源**：
   - 当前纪元：`epoch16-fidelity-flywheel`（真源在 `slay_next/engine_version.py` 与 `slay_next/rust_engine/src/lib.rs`）。
   - 三端词表与线常量单一真源为 `schema/unified_schema.json`，由 `scripts/sync_unified_schema.py --check`、`tests/test_unified_schema_sync.py` 与 `tests/test_doc_constants_sync.py` 自动门控。
5. **部署身份自证**：
   - `mod/build_mod.ps1` 第 2b 步运行 `scripts/check_onnx_contract.py --for-build` 校验 `unified_model.onnx`（严格 **13 个公开输入 / 0 `priv` 输入**），第 2c 步运行 `scripts/stamp_buildinfo.py` 从实际字节生成 `buildinfo.properties`（不签入 git）。
   - 正规发版一律走 `python scripts/deploy_model.py --tag <TAG> --unified-ckpt <PT>`。
6. **结构不变量**：
   - `CardId`（当前 369）、`PotionId`（34）、`CANONICAL_RELICS`（168）、`CANONICAL_POWERS`（91）只增不改（新卡追在 `Unknown` 前），严禁破坏既有词表索引；决策流严禁静默吞掉异常。
7. **本地 RTX 4060 8GB 训练默认**：
   - 保持 `--pipeline sync --compile on --k-envs 512 --target-decisions 8192 --minibatch 2048 --epochs 2 --batch-stage-schedule 0.50:2`（避开 `async1` 与 8GB WDDM `~4.5 GB` 换页悬崖）；**禁止在跑 WSL2 训练的同时启动 Windows 13 实例 `--gpu-server`**。

---

## 3. 关键踩坑与避险手册

- **屏幕栈与直驱时序**：原生 `effectsQueue` 在 `isScreenUp` 时暂停；状态变更走直驱，事件开图前设 40 tick 有界排空；避免 `ObsDumper` 把合成计数器写进 unknown power 遥测。
- **反千里眼红线**：`determinize_game` / `IsTreeSession` 与 `compute_public_sig` 严禁依赖真实隐藏 `draw_pile` 顺序或 `RunicDome` 隐藏意图，同时不得混入 Java `SyncState` 未同步的死字段，以免破坏 `try_re_root`。
- **遗留观测偏移（旧 492 路径对照）**：怪物 0 基址 256（Buff `258+i`，`267=thorns/sharphide`、`271=strength`、`273=metallicize`、`275/276=vuln/weak`、`298=hp_ratio`、`299=block/50`），76 动作空间严禁有牌时截断药水 `50..74`。
- **Shell 与环境禁忌**：PowerShell 5.1 无 `&&`（改用 `; if ($LASTEXITCODE -eq 0) { ... }`）；禁止在仓库根目录盲扫 `.venv`/`target`。

---

## 4. 常用验证命令（详情与现况见 `docs/STATE.md`）

```powershell
# 1. 编译同步引擎（Win / WSL2）
.venv\Scripts\python.exe scripts\build_engine.py
powershell -ExecutionPolicy Bypass -File scripts\sync_wsl_repo.ps1 -Direction to-wsl

# 2. Schema / 文档同步 / 提交前五级门禁 / 三端锁步
.venv\Scripts\python.exe scripts\sync_unified_schema.py --check
.venv\Scripts\python.exe scripts\precommit.py
.venv\Scripts\python.exe tools\lockstep_parity_audit.py

# 3. 正式部署与实机门测
.venv\Scripts\python.exe scripts\deploy_model.py --tag <TAG> --unified-ckpt checkpoints\<run>\latest_unified.pt
.venv\Scripts\python.exe scripts\real_gate.py --dual --gpu-server --gpu-bf16 --seeds data\gate_seeds_100_e14_a10.json --ascension 10 100 13 <TAG>
```
