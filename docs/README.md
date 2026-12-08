# SlayNext 文档索引与 Git 仓库治理看板

> **最后更新**：2026-11-27  
> **现役分支**：`feat/epoch9-full-overhaul`（`SIM_VERSION = "epoch10-fidelity-mechanics"`）

---

## 一、 核心文档索引

### 1. 现役真相与实时交接（必须原地保留）
| 文件 | 用途 | 维护方式 |
| :--- | :--- | :--- |
| [`docs/STATE.md`](file:///c:/made_in_AI/slay/docs/STATE.md) | **唯一系统现状真源**：现役纪元、训练管线、实机部署与最新门测基线 | 随里程碑手工严格更新 |
| [`docs/STATE_AUTO.md`](file:///c:/made_in_AI/slay/docs/STATE_AUTO.md) | 机器生成的实时快照（Git/进程/检查点/评测 dump），运行 `python tools/gen_state.py --out docs/STATE_AUTO.md` 刷新 | 自动生成（勿手改） |
| [`docs/HANDOFF.md`](file:///c:/made_in_AI/slay/docs/HANDOFF.md) | **此刻交接手册**：当前在跑什么、续训/部署/门测命令与已知踩坑 | 每次会话交接更新 |
| [`docs/PROJECT_HISTORY.md`](file:///c:/made_in_AI/slay/docs/PROJECT_HISTORY.md) | **全量技术编年史**：覆盖 2026-08-11 ~ 11-27 共 590 提交、全纪元定量演进表与经典负面结果 | 阶段里程碑追加 |
| [`docs/gate-panel.md`](file:///c:/made_in_AI/slay/docs/gate-panel.md) | **门测种子面板登记处**：防复花登记表、面板方差校准、1200 种子面板约定（被 `scripts/real_gate.py` 与 `tests/test_gate_panel_spent.py` 引用） | 每次使用新面板前预登记 |
| [`docs/obs_layout.json`](file:///c:/made_in_AI/slay/docs/obs_layout.json) | 跨端观测/描述符维度布局契约（被 `tests/test_obs_layout_parity.py` 强制断言） | 契约文档 |
| [`AGENTS.md`](file:///c:/made_in_AI/slay/AGENTS.md) / [`GEMINI.md`](file:///c:/made_in_AI/slay/GEMINI.md) | 仓库级工程铁律、三端守恒规约、踩坑手册与常用命令 | 同步 `docs/STATE.md` |

### 2. 逆向规则文档（[`docs/rules/`](file:///c:/made_in_AI/slay/docs/rules/)）
- [`docs/rules/battle-flow.md`](file:///c:/made_in_AI/slay/docs/rules/battle-flow.md) — 战斗回合流转、伤害与格挡管线
- [`docs/rules/ironclad-cards-powers.md`](file:///c:/made_in_AI/slay/docs/rules/ironclad-cards-powers.md) — 铁甲战士卡牌与 Power 语义
- [`docs/rules/meta-systems.md`](file:///c:/made_in_AI/slay/docs/rules/meta-systems.md) — 地图、营地、商店、事件、遗物与宝箱系统
- [`docs/rules/monster-ai.md`](file:///c:/made_in_AI/slay/docs/rules/monster-ai.md) — 怪物 AI 状态机、意图分支与进阶数值

### 3. 设计方案与实验记录（[`docs/plans/`](file:///c:/made_in_AI/slay/docs/plans/)）
共收录 70+ 篇专项设计与实验验尸报告，近期重点包括：
- **现役计划与验收报告**：
  - [`docs/plans/2026-11-27-epoch10-risk-gated-overhaul.md`](file:///c:/made_in_AI/slay/docs/plans/2026-11-27-epoch10-risk-gated-overhaul.md)（Epoch 10 风险门控全栈改造计划与 Gates A–D）
  - [`docs/plans/2026-11-27-trackA-act4-heart-and-probes.md`](file:///c:/made_in_AI/slay/docs/plans/2026-11-27-trackA-act4-heart-and-probes.md)（Track A 自然三钥匙 & 实机 F56 碎心通关、50 种子 A0 / 25 种子 A5 实机探针、Gate E `Macro Vine`、Gate F INT8 ORT 及 `epoch11` 战外药水审计）
- **外部基准拆解**：[`2026-10-29-spire-mentor-teardown.md`](file:///c:/made_in_AI/slay/docs/plans/2026-10-29-spire-mentor-teardown.md)、[`2026-11-02-spirestrategist-teardown.md`](file:///c:/made_in_AI/slay/docs/plans/2026-11-02-spirestrategist-teardown.md)
- **关键方法论与负结果归档**：[`2026-10-19-negative-results.md`](file:///c:/made_in_AI/slay/docs/plans/2026-10-19-negative-results.md)、[`2026-10-29-measurement-honesty.md`](file:///c:/made_in_AI/slay/docs/plans/2026-10-29-measurement-honesty.md)、[`2026-11-01-flat-clairvoyance.md`](file:///c:/made_in_AI/slay/docs/plans/2026-11-01-flat-clairvoyance.md)、[`2026-11-01-search-caliber-saturation.md`](file:///c:/made_in_AI/slay/docs/plans/2026-11-01-search-caliber-saturation.md)

### 4. 历史交接与旧报告归档（[`docs/archive/`](file:///c:/made_in_AI/slay/docs/archive/)）
存放已由 [`docs/STATE.md`](file:///c:/made_in_AI/slay/docs/STATE.md) 与 [`docs/PROJECT_HISTORY.md`](file:///c:/made_in_AI/slay/docs/PROJECT_HISTORY.md) 吸收取代的早期单次交接报告、旧版技术架构图（`EntityTransformer` + `MacroScorer` 时代）及过时入门文档（共 18 个文件，均经全仓 grep 确认无运行时代码或测试读取依赖）。

---

## 二、 Git 分支与仓库卫生审计表（2026-11-27 清理后实测）

> **说明**：本仓库为本地单机仓库（`git remote -v` 为空，`git stash list` 为空，总提交数 `591+`）。4 条已被 `HEAD` 完全合并的历史冗余分支（`backup/epoch7-stable`, `feat/alphadefect-overhaul`, `feat/epoch6-architecture-overhaul`, `fix/train-vs-real-parity`）已于本轮安全剪除，现仅保留活跃分支与不可变历史 Tag。

| 分支 / Tag | 类型 | 指向 Commit | 日期 | 相对 `HEAD` (`e04c058+`) | 合并状态 | 维护状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`feat/epoch9-full-overhaul`** | Branch (`HEAD`) | `e04c058+` | 2026-11-27 | `0 ahead / 0 behind` | **现役主开发分支** | 保持活跃；验收完成后可快进合并至 `master` |
| `master` | Branch | `3583139` | 2026-10-01 | `0 ahead / 401 behind` | **已完全合并入 `HEAD`**（`merge-base = 3583139`） | Epoch 2 基线锚点；待人类确认后可用 `--ff-only` 快进对齐主线 |
| `backup/epoch8-pre-overhaul` | Tag | `f16776e` | 2026-11-24 | — | 不可变历史快照 | **永久保留**（Epoch 8 里程碑锚点） |
| `backup/epoch7-pre-alphadefect-20261124` | Annotated Tag | `7984197` (`-> 32cbce6`) | 2026-11-24 | — | 不可变历史快照 | **永久保留**（Epoch 7 收官锚点） |

### 仓库卫生改进项（2026-11-27）
- **`.gitignore` 补齐 `*.so`**：WSL2 Linux 编译生成的 `sts_rust_engine.so` 副本现已被 `.gitignore` 忽略，防止 WSL2 同步后污染工作区未跟踪文件列表。
- **`docs/` 根目录整洁化**：将 18 个历史交接/架构/过时报告通过 `git mv` 归入 [`docs/archive/`](file:///c:/made_in_AI/slay/docs/archive/)，根目录仅保留现役真源文档与索引。
- **跨文档真源统一**：同步消除 [`docs/STATE.md`](file:///c:/made_in_AI/slay/docs/STATE.md)、[`docs/HANDOFF.md`](file:///c:/made_in_AI/slay/docs/HANDOFF.md)、[`AGENTS.md`](file:///c:/made_in_AI/slay/AGENTS.md) 与 [`GEMINI.md`](file:///c:/made_in_AI/slay/GEMINI.md) 中仍指向 `train_coevolution.py` 为唯一活入口的陈旧表述，明确区分 **Epoch 9+ 现役 `train_unified.py` (`UnifiedNet`)** 与 **已退役 `train_coevolution.py` (Epoch 5–7)**。
