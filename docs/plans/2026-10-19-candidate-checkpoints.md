# 候选权重与评测口径（2026-10-19 收尾）

## 1. 权重在哪

`scratch/` 是临时目录，所以三个候选已复制到 **`data/candidates/`**（`data/*.pt` 被 gitignore，
但文件在磁盘上）：

| 候选 | macro | battle |
| --- | --- | --- |
| `hold1` | `data/candidates/hold1_macro.pt` | `data/candidates/hold1_battle.pt` |
| `is1` | `data/candidates/is1_macro.pt` | `data/candidates/is1_battle.pt` |
| `elite1` | `data/candidates/elite1_macro.pt` | `data/candidates/elite1_battle.pt` |

## 2. 谁最好，用什么口径判的

**跨模型比较必须用 `tools/eval_sim_search.py` 的独立种子集**（`20261001+7i`，30 局，search）。
训练器内部的 30 个 caliber 种子（sha256 `fad146d8`）是**部署权重被挑选时用过的**，
对 `checkpoints/coevolution/best_*` 有选择偏差 —— 在那套种子上部署权重是 44.37，
而在独立种子上只有 **37.87**。

| 权重 | 独立种子集平均楼层 | Act-3 通关（36 局） | 三钥匙 | Boss 胜率 | 实测真实通关 |
| --- | --- | --- | --- | --- | --- |
| 实机部署 `best_*` | 37.87 | 5/24 = 20.8% | 0/24 | — | 0/24 |
| **`hold1`** | 39.97 | **11/36 = 30.6%** | **16.7%** | **78.4%** | **1/36** |
| `is1`（hold1 + `--macro-is-ratio`） | **41.77** | 8/36 = 22.2% | 16.7% | 71.3% | 0/36 |
| `elite1` | 40.97 | 8/36 = 22.2% | 13.9% | 94.4%\* | 0/36 |

\* elite1 的 Boss 胜率是在另一批 36 局上测的（94.6%），与这列的其它行不完全同批。

- **要「最能通关」**：`hold1`（唯一测到真实通关、Act-3 通关最高、Boss 胜率最高）。
- **要「楼层最高」**：`is1`。
- 36 局对 5–8% 的事件太粗（±5pp），相邻候选之间的差别基本在噪声里；
  要分辨必须把 diag 提到 ≥96 局，或改用 `eval_act4_heart.py` 的 24-loadout 配对口径。

## 3. 部署候选的门测流程（需要活着的客户端，本轮无法执行）

```powershell
# 1. 选定候选，导出 ONNX 并重建 mod（正规路径，会刷新 buildinfo.properties）
.venv\Scripts\python.exe scripts\deploy_model.py --tag epoch4-hold1 `
    --ckpt data\candidates\hold1_battle.pt --macro-ckpt data\candidates\hold1_macro.pt

# 2. 实机门测：两批 25–30 局，均值判定（单批噪声可达 ±2 层）
.venv\Scripts\python.exe scripts\real_gate.py --batches 2 --games 25
```

PASS 标准（`real_gate.py` 为权威）：`avg_floor >= 42.48` 且 `boss_reach >= 0.95`
（相对基线 `coevolve-20k-step10240-fidelity-search-2x25 {avg 42.98, boss 1.00}`）。

**注意**：`hold1` 在独立种子集上的楼层（39.97）**低于**部署权重的真实机器实测（42.98），
但两者口径不同（仿真 search vs 真实机器 search），不能直接比。门测必须实机跑。

## 4. 一个已知的流程问题：门禁挡住了更好的模型

训练器的 `best_score` 门槛是 44.37（caliber 种子），而本轮所有臂的 caliber 只有 38–43，
所以 **`best_macro.pt` / `best_battle.pt` 从未被写出**，`checkpoints/coevolution/best_*`
仍然是 epoch-2 的模型。同时 caliber 种子对部署权重有选择偏差（见上）。
⇒ 更换纪元或更换种子集时，`--best-score` 需要显式重新基线化，否则门禁会一直拒绝晋级。
