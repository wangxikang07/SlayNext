# SlayNext 核心项目记忆与工程规约 (Project Memory & Engineering Directives)

> 本文件是 Antigravity 在当前工作区内的核心记忆体，遵循 `AGENTS.md` 中的用户立法与工程纪律。系统实时状态唯一真源见 `docs/STATE.md`，全量演进史见 `docs/PROJECT_HISTORY.md`，文档索引见 `docs/README.md`，此刻交接见 `docs/HANDOFF.md`。在所有会话中自动生效。

---

## 1. 项目定位与三端铁律

- **项目目标**：以纯算法（PPO + MCTS/IS-Tree 搜索蒸馏 + 自博弈）驱动铁甲战士（Ironclad）在真实 Steam 客户端打通全四幕。
- **三端拓扑（Epoch 8/9/10+ 现役 `UnifiedNet` 体系）**：
  1. **仿真端**：Rust 引擎（`slay_next/rust_engine/`，`SIM_VERSION = "epoch16-fidelity-flywheel"`，`UNIFIED_WIRE_BYTES = 17804`、`VOCAB_SIZE = 1024`、`RustVecUnifiedEnv`、`IsTreeSession`）。
  2. **训练端（唯一现役入口）**：`slay_next/training/train_unified.py`（调度 `UnifiedNet`、`unified_ppo.py`、`async_collector.py`、`muon.py`、`macro_replay.py`、`macro_vine.py`；纪元常量在 `slay_next/engine_version.py`，启动即与 `.pyd`/`.so` 对账）。`train_coevolution.py` 属于已退役的 Epoch 5–7 双模型体系；`train_long_run.py` / `train_macro.py` / `train_slaynext.py` 均已加 `--i-accept-cross-epoch` 退役闸门，**不要再把它们当入口**。
  3. **实机端**：Java Mod（`mod/src/main/java/com/stsai/`，`UnifiedEncoder`、`UnifiedInference`、`CombatAgentDriver`、`MacroRouteDriver`、`SearchClient` JNI、`FastLoopPatch` 13 实例并发 + Wave 5 共享 GPU 推理服务，ONNX Runtime，严格 13 公开输入 / 0 `priv` 输入）。
- **三端铁律**：**训练仿真、实机编码、实机决策三者的观测与动作语义必须逐位一致**。所有实机问题的排查，归结为找出哪一端偏离了另外两端。

---

## 2. 用户立法与核心工程纪律（红线）

1. **三执行纪律**：
   - **测量先于判断**：任何结论以干净、口径一致的测量为前提；门测字段或遥测出伪影时先修测量工具。
   - **双臂 + mode 入档**：仿真规则修复入训前必须跑受控双臂归因对照（150代，同起点、同评估种子）；门测记录必须包含 mode (`pure`|`search`)、`build_tag` 与 `onnx_sha`。
   - **相位末提交 Git**：阶段性验证或工单完成时立即提交 git。
2. **实机门测规约（`real_gate.py` 为权威）**：
   - 每批 25-30 局，**终判必须两批取均值**（单批噪声可达 $\pm 2$ 层）。
   - PASS 标准：`avg_floor >= baseline - 0.5` 且 `boss_reach >= baseline - 0.05`。
   - 当前基线：`coevolve-20k-step10240-fidelity-search-2x25 {avg 42.98, boss 1.00, act1 0.98, act2 0.72, win_rate 0.40, max 51}`（原基线 `coevolve-20k-step10240-search-2x25 {avg 40.76, boss 1.00, act1 0.92, act2 0.64, win_rate 0.16, max 51}`）。
3. **二进制副本同步铁律（Windows `.pyd`/`.dll` + WSL2 `.so`）**：
   - 编译 Rust 引擎后一律通过 `python scripts/build_engine.py` 同步全部副本，防止旧副本遮蔽（Windows 6 `.pyd` + 2 `.dll`，WSL2 `.so` 已列入 `.gitignore`）：
     1. `sts_rust_engine.pyd`（根目录）
     2. `.venv\Lib\site-packages\sts_rust_engine.pyd`
     3. `.venv\Lib\site-packages\sts_rust_engine\sts_rust_engine.pyd`
     4. `slay_next\rust_engine\sts_rust_engine.pyd`
     5. `slay_next\sts_rust_engine.pyd`
     6. `slay_next\training\sts_rust_engine.pyd`
4. **SIM_VERSION 纪元制**：
   - 仿真规则变更即新纪元，需同步修改 Python 标签与 Rust `lib.rs` 编译常量。跨纪元指标不可比。
   - 当前纪元：`epoch16-fidelity-flywheel`（以 `slay_next/engine_version.py` 与 `docs/STATE.md` 为准）。
5. **部署身份自证**：
   - 正规部署一律使用 `python scripts/deploy_model.py --tag <TAG>`（UnifiedNet 传 `--unified-ckpt <PT>`，配合 `export_unified_onnx` + `check_unified_onnx_contract` 校验 13 公开输入 / 0 `priv` 输入；遗留资源核对 `492 / 860 / {420, 423, 491}` ONNX 契约，打包 `card_roles.json` / `playout_weights.json` / `buildinfo.properties`）。
   - 严禁仅依赖 `build_mod.ps1` 进行生产部署。
   - 训练自动导出 ONNX $\neq$ 部署，实机运行前核对 jar 内 `onnx_sha`。
6. **结构不变量**：
   - `CardId` 枚举只增不改，新卡追加在 `Unknown`（当前 368）之前，同步更新 Java `StateEncoder.cards[]`。
   - 决策流严禁静默吞掉异常。

---

## 3. 关键踩坑与避险手册

- **屏幕栈与时序竞争（直驱模式）**：
  - AI 在 +0.15s 开地图，原生 `effectsQueue` 在 `isScreenUp` 时暂停递减，导致锻造死锁、幽灵休息（点击了休息但从未加血）。
  - 原则：状态变更走直驱绕过动画；事件开图前设置有界排空（40 tick 上限）。
- **观测维度对齐口诀**：
  - 怪物 0 窗口基址 256；Buff 区为 `256 + 2 + i`（out[i] = dim 258+i）。
  - `dim 267 = out[9] = thorns`（包含 Sharp Hide）；
  - `dim 271 = out[13] = strength`（负力量在 Java hasPower 下同样置 1，引擎必须 `!= 0` 保持一致）；
  - `dim 273 = metallicize`, `dim 275/276 = vuln/weak`, `dim 298 = hp_ratio`, `dim 299 = block/50`。
  - **严谨验算**：修改任何特征位前必须通过反编译与语料对拍双重实证，严防偏移 2 位定错罪。
- **动作空间口径（76 动作空间闭环）**：
  - 决策为主循环全 76 动作空间掩码 argmax（0-49 卡牌，50-74 药水 5 槽，75 结束回合），严禁在有牌时截断药水候选。
- **Guardian 专项机理（V2）**：
  - 模式切换在玩家回合内 `take_damage()` 中途触发（A0 阈值 30，每次 +10），立即获得 20 格挡、翻转意图为 Close Up (BUFF)、**取消待决的 32 伤重击**、移除 Mode Shift 力量。Sharp Hide 在 Close Up 执行时生效。

---

## 4. 历史快照（2026-10-15，勿作现状引用，当前唯一真源见 docs/STATE.md）

- **实机部署 Jar（历史记录）**：`coevolve-20k-step10240`（方案 B 余弦循环温度 + 教师分幕陪伴 + Decaying SGDR + 100 种子双门禁演化终极大冠军 + 保真度时序完全闭环：真实 Steam 并发实测两批 50 局综合均值 42.98 层，通关率 40.0%，Act 1 Clear 98.0%，Act 2 Clear 72.0%，单批 43.04 / 42.92 层，关底 Boss 胜率 76.9%，时光吞噬者/觉醒者 0 暴毙；`onnx_sha: a533a4ab9306...`，`macro_onnx_sha: 8514f393a613...`）。
- **引擎 pyd（历史记录）**：全量 170+ 铁甲战士可用遗物状态机 + 48 个全事件池与安全宏观决策 + 76 动作空间与动态药水槽屏蔽 + 潘多拉魔盒物理转化（注：旧双线性遗物手写评分已于纪元 5 commit 487bb13 彻底废除并升级为三端可学习 BossRelic 相位），并通过全量单测，已同步六副本与 `sts_native_search.dll`。
- **实机对拍吻合度**：三端 76 动作与 460/788 维观测 100% 逐位对齐，JNI 本地推演 100% PASS。
- **历史门测基准**：`coevolve-20k-step10240-fidelity-search` (单批 1: 43.04, 单批 2: 42.92, 两批综合均值 Avg: 42.98, Boss reach: 100%, Act1 clear: 98.0%, Act2 clear: 72.0%, Max floor: 51, Win rate: 40.0%)。

---

## 5. 待办工单队列 (按优先级)

> **唯一权威队列在 `AGENTS.md` §5**（本文件长期未与之同步，2026-10-18 起不再重复维护，避免两处条目互相矛盾）。
> 当前要点：P0 = 碎心能力（入口满血修正后 p=6.7% 已越过 Recall 翻正阈值 5.9%，正在做密集心脏课程）、
> P1 = 宏观目标函数/估计器/冠军退火三项的 150 代双臂门禁；其后依次是在线搜索双臂对照、保真审计第二波、遥测加固、搜索试点 M3。

---

## 6. 常用自动化命令 (PowerShell 5.1 — 无 &&)

```powershell
# 1. 编译引擎 + 全量单测 + 同步副本 (Windows 6 pyd + 2 dll; WSL2 .so)
.venv\Scripts\python.exe scripts\build_engine.py
cd slay_next\rust_engine; cargo test --release; cd c:\made_in_AI\slay

# 2. 正规部署 UnifiedNet Jar
.venv\Scripts\python.exe scripts\deploy_model.py --tag <TAG> --unified-ckpt checkpoints\<run>\latest_unified.pt --skip-export

# 3. 离线评估与实机双臂门测
.venv\Scripts\python.exe tools\eval_is_tree.py --ckpt checkpoints\<run>\latest_unified.pt --seed-base 202801 --seeds 100 --sims 32
.venv\Scripts\python.exe scripts\real_gate.py --dual --seeds data\gate_seeds_50_v3_clean.json 50 8 <TAG>

# 4. 提交前五级门禁与全量 Python 套件
.venv\Scripts\python.exe scripts\precommit.py
.venv\Scripts\python.exe -m pytest tests -q

# 5. Git 提交
git add -A; git -c user.name="SlayNext Dev" -c user.email="dev@localhost" commit -m "<msg>"
```
