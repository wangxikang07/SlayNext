# SlayNext — 消费级单卡《杀戮尖塔》端到端强化学习与实时信息集树搜索 AI

SlayNext 是一个面向《杀戮尖塔》（*Slay the Spire*，铁甲战士 Ironclad，Ascension 0–20 碎心）的端到端深度强化学习与实时搜索系统，围绕 **单张消费级 GPU（RTX 4060 8GB）**、**全自研高保真 Rust 仿真引擎** 与 **真实 Steam 客户端毫秒级并发闭环评测** 构建。

> 当前引擎纪元：`SIM_VERSION = "epoch16-fidelity-flywheel"` · 零拷贝线协议 `UNIFIED_WIRE_BYTES = 17804` · `VOCAB_SIZE = 1024` · ONNX 严格 **13 个公开输入 / 0 `priv` 输入**。

---

## 核心特性与三端架构

SlayNext 通过**三端逐位一致**的协议把仿真、训练与真机连接为完整闭环：

1. **高保真 Rust 仿真与推理搜索核心**（[`slay_next/rust_engine/`](slay_next/rust_engine/)）
   - 基于源码规则对齐重写铁甲战士全战斗、地图、商店、篝火、事件、遗物、药水与 Act 4 流程，覆盖 **`369` 卡牌 / `168` 遗物 / `34` 药水 / `91` 能力**。
   - 提供 `RustVecUnifiedEnv` 向量化零拷贝线协议（`17,804` 字节）与 `IsTreeSession` 信息集信念树搜索（支持 PyO3 训练期批搜索与 Java JNI 实机直连）。
   - **严格反千里眼隔离**：`determinize_game` / `IsTreeSession` 通过规范排序与状态屏蔽保证不泄漏隐藏抽牌堆顺序与 `RunicDome` 隐藏意图。
2. **PyTorch / Triton `UnifiedNet` 训练管线**（[`slay_next/training/train_unified.py`](slay_next/training/train_unified.py)、[`slay_next/models/`](slay_next/models/)）
   - 支持 `UnifiedNet` v1 与 v2（`384×6` Entity Transformer，QK-RMSNorm / SwiGLU / 2-Query PMA / Cross-Attn / Ascension FiLM，双模式公私不对称 Critic，Muon + AdamW 优化器）。
   - 集成 `ppo_reservoirs` 死亡回溯与后期前沿分叉经验池、`MacroVine` 同随机种子（CRN）反事实分支、以及因子化条件价值基线（`p_win * (1 + dv)`）。
   - 在 WSL2 + Triton `torch.compile` + RTX 4060 8GB 下，稳态吞吐可达 `~689–1,564 dec/s`，峰值显存控制在 `~3–4 GB`。
3. **真实 Steam 客户端 Java Mod 与共享 GPU 微批服务**（[`mod/src/main/java/com/stsai/`](mod/src/main/java/com/stsai/)）
   - ModTheSpire + BaseMod 实机代理 Mod，内置 `UnifiedEncoder`、`UnifiedInference`、`CombatAgentDriver`、`MacroRouteDriver` 与 JNI `IsTreeSession`。
   - **13 实例并发 + Wave 5 共享 GPU 推理服务**（[`scripts/gpu_infer_server.py`](scripts/gpu_infer_server.py)）：通过 `FastLoopPatch`、内存瘦身与 `127.0.0.1` CUDA BF16/FP32 微批服务端，真机门测 50 局双臂仅需 **7.4 分钟**（推理 `p50 ~ 9–14 ms`）。

---

## 实测基准（真机 Steam & 离线 Rust 引擎）

> 不同引擎纪元（`SIM_VERSION`）与不同固定种子面板**不可跨纪元直接横向相减**；下表严格注明尺子版本、种子面板与配对统计结果（详见 [`docs/STATE.md`](docs/STATE.md) 与 [`docs/HANDOFF.md`](docs/HANDOFF.md)）。

### 1. 真实 Steam 客户端实机门测（零作弊钥匙 `keys=0`，13 实例并发 + JNI IS-Tree）

| 实验 / Tag | 纪元 & 难度 | 固定种子面板 | `PURE` 均层 / 胜率 (碎心) | `IS-Tree(32)` 均层 / 胜率 (碎心) | 关键实证 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`epoch10-v2-heart`** | `epoch10` · **A0** | `v3_clean[:25]` | `47.76` / Act4 `40%` / 碎心 **`4.0%` (`1/25`)** | **`49.04`** / Act2 `92%` / Act3 `68%` / 碎心 **`8.0%` (`2/25`)** | 首次真实 Steam F56 碎心通关（双臂合计 **`3/50`**） |
| **`epoch12-w2-stage1-a5`** | `epoch12` · **A5** | `v3_clean[:25]` | `33.28 ± 2.93` / Act3 `16%` | **`42.56 ± 2.28`** / Act1 `96%` / Act2 `72%` / 碎心 **`4.0%` (`1/25`)** | `Search − Pure = +9.28 ± 3.77 (p = 0.0137)` |
| **`epoch12-champ-w5-fast13-a5`** | `epoch12` · **A5** | `v3_clean[:25]` | **`40.00 ± 2.84`** / Act2 `60%` | **`39.88 ± 3.06`** / Act3 `44%` / 碎心 **`4.0%` (`1/25`)** | 13 实例 + Wave 5 GPU 服务：`7.4 min` / `132,594` 帧 `0` 错误 |
| **`epoch16-spirenet-7h-a10`** | `epoch16` · **A10** | `gate_seeds_100_e16_a10[:50]` | `34.86 ± 1.69` / Act2 `34%` / Win `14.0%` | **`41.94 ± 1.36`** / Act1 **`98%`** / Act2 `64%` / Win `22.0%` | `Search − Pure = +7.08 ± 1.60 (z = +4.41)`, `p50=9.64ms` |
| **`epoch16-spirenet-a10-dirA`** | `epoch16` · **A10** | `gate_seeds_100_e16_a10[50:100]` | **`38.18 ± 1.60`** / Act2 `44%` / Win `20.0%` | **`39.98 ± 1.63`** / Act1 `92%` / Act2 `56%` / Win **`26.0%`** | `Search − Pure = +1.80 ± 0.86 (z = +2.08, p = 0.0371)` |

### 2. 离线 Rust 引擎配对评测

| 检查点 | 纪元 & 难度 | 未见种子面板 | `PURE` 均层 / 胜率 | `IS-Tree(32)` 均层 / 胜率 | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`epoch12_champ`** (FiLM) | `epoch12` · **A0/A5/A10/A15/A20** | 各 `200` 种子 (`N=1,000`) | `48.65 / 42.48 / 38.88 / 35.47 / 26.29` | **`49.99 (H 20%) / 44.43 / 40.88 / 37.15 (W 22%) / 28.38`** | 单模型多进阶 FiLM 覆盖 A0–A20 |
| **`epoch16_spirenet_a10_dirA`** | `epoch16` · **A10** (`k=0`) | `eval200 + sealed200` (`N=400`) | `37.69 / 38.96` (`22.3%`) | `39.12 / 40.45` · 分层 `32/64/96` 达 **`40.66` (`32.5%`)** | 分层搜索 vs `dirA Pure`：`+1.70 ± 0.56 (z = +3.00)` |
| **`epoch16_ab_routeA15_ctrl`** (`B0`) | `epoch16` · **A10** (`k=0`) | `eval_seeds_600_e16_routeA15` (`N=600`) | `39.432 ± 0.513` (`32.33%`) | **`41.158 ± 0.492`** (`Act1 94.5% / Act2 62.2% / Win 38.67%`) | Route A 1.5 A10 均层基线 |
| **`epoch16_ab_routeA15_truevpub`** (`B1`) | `epoch16` · **A10** (`k=0`) | `eval_seeds_600_e16_routeA15` (`N=600`) | `39.050 ± 0.528` (`35.17%`) | `40.750 ± 0.511` (`Win 39.67%`) | 宏观 `within_act_tau=0.6257`, `pair_acc=83.79%` |
| **`epoch16_a20_heart_s1`** *(研究进行中)* | `epoch16` · **A20** (`k=3 / k=0`) | `202901..203100` (`N=200`) | `28.115` (`Act1 74.5%`) | `32.225 (k3, Act1 84.5%, Heart 1/200)` / `29.245 (k0)` | 正在推进纯 A20 碎心专项迭代 |

---

## 工程质量与可复现保障

- **Schema 单一真源**：[`schema/unified_schema.json`](schema/unified_schema.json) 统一约束 Rust / Python / Java 词表与线协议，由 [`scripts/sync_unified_schema.py`](scripts/sync_unified_schema.py) 与 `tests/test_unified_schema_sync.py` 自动门控。
- **三端逐位锁步对拍**：[`tools/lockstep_parity_audit.py`](tools/lockstep_parity_audit.py) 与 Java `GoldenParityRunner` 实现 `0` 整数错位 / `max_abs_diff = 0.0` 离线对齐校验。
- **部署身份与 ONNX 契约门禁**：[`scripts/deploy_model.py`](scripts/deploy_model.py) 与 [`mod/build_mod.ps1`](mod/build_mod.ps1) 自动校验 `13` 公开输入 / `0` 特权输入并从实际字节签发 `buildinfo.properties`。
- **五级提交门禁**：[`scripts/precommit.py`](scripts/precommit.py) 一键跑通引擎多副本同步、`cargo test --release`、`pytest tests -q`、`javac --release 8` 编译与 Java Golden Parity。
- **防复花种子面板纪律**：所有正式门测种子面板与消耗记录在 [`docs/gate-panel.md`](docs/gate-panel.md) 登记防泄漏。

---

## 仓库结构

```text
slay/
├── slay_next/
│   ├── rust_engine/        # Rust 高保真引擎、VecEnv 零拷贝接口与 JNI IS-Tree 搜索
│   ├── models/             # UnifiedNet v1 / v2 模型定义与 ONNX 导出包装
│   ├── training/           # PPO + Muon + MacroVine + 经验回放主训练管线 (train_unified.py)
│   └── search/             # IS-Tree Python 绑定与搜索评测工具
├── mod/                    # Steam 客户端 Java Mod (ModTheSpire + BaseMod + ORT + JNI)
├── schema/                 # 三端统一词表与线协议单一真源 (unified_schema.json)
├── configs/recipes/        # 各阶段可复现训练配方 JSON
├── data/                   # 评估种子面板、内容先验与统计基线表 (MANIFEST.json)
├── scripts/                # 编译同步、ONNX 契约检查、模型部署、GPU 推理服与真机门测脚本
├── tools/                  # 离线 IS-Tree 评估、组件基准测试、三端锁步审计与诊断工具
├── tests/                  # Python 单元测试、契约门禁与端到端一致性测试
└── docs/                   # 系统现状真源 (STATE.md)、全史 (PROJECT_HISTORY.md) 与逆向规则文档
```

---

## 快速开始

### 1. 环境准备
- **Rust 工具链**（`cargo` / `rustc`）与 C++ 构建工具（Windows MSVC 或 Linux `build-essential`）
- **Python 3.12+**（推荐配合 `uv` 或 `.venv`，安装 `requirements.txt` 与对应平台的 PyTorch CUDA）
- *(可选，仅实机真机门测)* **Java JDK 8**、正版《杀戮尖塔》与 ModTheSpire / BaseMod / `onnxruntime.jar`

### 2. 编译 Rust 引擎与运行核心校验

```powershell
# 编译 Rust 引擎并同步 Windows (.pyd / .dll) 或 Linux (.so) 副本
.venv\Scripts\python.exe scripts\build_engine.py

# 运行 Rust 引擎单元测试
cd slay_next\rust_engine; cargo test --release; cd ..\..

# 检查三端 Schema / 常量同步与核心 Python 门禁
.venv\Scripts\python.exe scripts\sync_unified_schema.py --check
.venv\Scripts\python.exe -m pytest tests/test_doc_constants_sync.py tests/test_unified_schema_sync.py tests/test_engine_copies.py -q

# 运行三端锁步对拍审计
.venv\Scripts\python.exe tools\lockstep_parity_audit.py
```

### 3. 启动训练与离线评估

```powershell
# 按配方启动 UnifiedNet 训练（支持 --resume 断点续训）
.venv\Scripts\python.exe -u slay_next\training\train_unified.py --recipe configs\recipes\epoch16_a20_power_k3.json

# 使用固定种子面板运行离线 PURE vs IS-Tree(32) 配对评测
.venv\Scripts\python.exe tools\eval_is_tree.py --ckpt checkpoints\<run>\latest_unified.pt --seed-base 202801 --seeds 100 --sims 32
```

### 4. 部署 Mod 至本地客户端（需自备游戏与依赖 Jar）

```powershell
# 导出 ONNX、校验 13 公开输入契约并打包 stsai-mod.jar
.venv\Scripts\python.exe scripts\deploy_model.py --tag <TAG> --unified-ckpt checkpoints\<run>\latest_unified.pt

# 启动 13 实例并发 + 共享 GPU 微批服务真机门测
.venv\Scripts\python.exe scripts\real_gate.py --dual --gpu-server --gpu-bf16 --seeds data\gate_seeds_100_e16_a10.json --ascension 10 100 13 <TAG>
```

---

## 文档导航

- [`docs/STATE.md`](docs/STATE.md)：系统实时状态、各阶段实验与真机基线唯一真源
- [`docs/HANDOFF.md`](docs/HANDOFF.md)：当前交接快照、基准坐标系与常用命令
- [`docs/PROJECT_HISTORY.md`](docs/PROJECT_HISTORY.md)：完整开发编年史与负面实验归档
- [`docs/gate-panel.md`](docs/gate-panel.md)：未花测试面板登记表与统计口径规约
- [`docs/rules/`](docs/rules/)：战斗、卡牌/能力、怪物 AI 与元系统规则文档

---

## 许可证与免责声明

本项目原创代码与文档以 [MIT License](LICENSE) 开源，法律声明与第三方归属见 [NOTICE.md](NOTICE.md)。
**免责声明**：《杀戮尖塔》（*Slay the Spire*）版权归 Mega Crit Games 所有；本仓库不包含任何游戏本体文件、游戏美术资源或反编译源码。
