# 训练墙钟：启动 123 秒全在 spawn 的 params pickle，learner 占每批九成

2026-11-01。计划里阶段 S 的第一刀是「把训练速度提上去」。S0 只做测量，不改行为。
全部数字来自 `slay_next/training/train_coevolution.py` 新增的 `[INIT]` 分段与
`worker-s/game` 遥测，日志 `scratch/s0_probe.log`、`scratch/s4_pricing.log`。

## 0. 结论先行

| 问题 | 实测 | 判读 |
|---|---|---|
| 启动 300 秒的猜测 | **123.0 秒**，其中 `workers spawned` **112.8 秒** | 不是 eval 网、不是读 checkpoint |
| 每个 worker 的建网成本 | `[INIT][WORKER] median 0.1s` | 建网免费；112.8 秒是 **48 次 pickle 5 个 nn.Module**（§1.1） |
| spawn 成本随 worker 数 | w48 = 112.8s，w24 = 56.5s | **严格线性 2.35 s/worker**，与 torch import 无关 |
| 每批时间构成 | `batch 13.1s = rollout 0.4s + learner 12.7s` | **learner 占 97%**（稳定态 battle 10.8 + macro 1.8） |
| 16 倍搜索预算的采集成本 | 5 sims 0.13–0.31 s/局 → 20 sims 2.1–4.1 → 80 sims 5.0–14.4 | 80 sims 每批 rollout 13.2s（w24）/ 约 6.6s（w48） |

所以：**唯一的墙钟大头是 learner，不是采集、不是启动**。这直接决定后续两笔刀的顺序——
`--battle-epochs 3→2`（S2）比任何采集端优化值钱，而「惰性建网」这个原本的第一刀实测只值 0.1 s/worker。

## 1. 启动分段（256 局，`--preset fast` 默认，48 workers）

```
[INIT] +   2.0s  (+  2.0s)  args parsed, preset applied
[INIT] +   2.3s  (+  0.2s)  checkpoints + replay buffer + counterfactual data loaded
[INIT] +  10.1s  (+  7.8s)  seed sets + pools ready
[INIT] + 122.9s  (+112.8s)  workers spawned
[INIT] + 123.0s  (+  0.2s)  ready: first batch starts
```

- `checkpoints + replay + counterfactual` 只值 0.2 秒，说明「300 秒里大半是读盘」这个假设是错的。
- `seed sets + pools` 的 7.8 秒是 300 个 sealed/caliber 种子各自的 pool 构建，可接受。
- `workers spawned` 的 112.8 秒 ÷ 48 = 2.35 s/worker，w24 的对照臂（`scratch/s4_sims20_w24.log`）是 56.5 秒，
  **严格线性 2.35 s/worker**。

### 1.1 这 2.35 秒不是 import torch（三个探针把它钉住了）

| 探针 | 子进程数 | `p.start()` 单次 | 全部就绪 | 判读 |
|---|---|---|---|---|
| 空 target | 8 | 0.008s | 0.08s | 创建进程本身是免费的 |
| 子进程 `import torch` | 14 | 0.006s | 5.8s | 并行 import，**不是**串行 |
| 子进程 `import train_coevolution` | 8 | 0.006s | 4.0s | 整个 trainer 模块的 import 也是并行的 |
| **args 里带 5 个 `nn.Module`（share_memory 后）** | 12 | **2.1s** | **27.2s** | **线性，就是它** |
| args 里带 1 个 32 MB 共享 tensor | 8 | 0.006s | 3.8s | 共享 tensor 的句柄传递是免费的 |

所以启动那 112.8 秒是 **spawn 的 args 里那 5 个模型对象被 pickle 的代价**（每个 Module 几百个
Parameter，每个都走一次 storage 的 `_share_filename_cpu_`），不是解释器、不是 torch import、也不是建网
（`[INIT][WORKER] median 0.1s`）。探针脚本：`scratch/_spawn_probe.py`、`_spawn_torch.py`、
`_spawn_trainer.py`、`_spawn_nets.py`、`_spawn_buf.py`。

两个可选的修法（本轮都没做，因为收益 2% 且要动共享内存的接线）：
1. **把 5 个网压成一个扁平共享 buffer 传参**，子进程按 view 重建 Parameter 的 storage（`_spawn_buf.py`
   已证明单共享 tensor 的 start 是 0.006s）。权重同步从 5 次 `load_state_dict` 变成 1 次 memcpy。
2. 什么都不改，短臂用 `--workers 24`（启动 56.5s），长臂容忍 112.8s（5000 局跑 77 分钟时占 2.4%）。

## 2. 每批分解与 worker-seconds

同一批 64 局、48 workers、5 sims：

```
[STEP 128/256] ... | batch 13.1s = rollout 0.4s + learner 12.7s (battle 10.8s + macro 1.8s) | worker-s/game 0.31
[STEP 256/256] ... | batch  9.6s = rollout 0.2s + learner  9.4s (battle  8.2s + macro 1.2s) | worker-s/game 0.13
```

**但这是 macro_epochs=1、IS 关掉时的 learner**。带满整套训练配置（`--macro-is-ratio --macro-epochs 4`）时
learner 是 **25.4 秒**（battle 15.0 + macro 10.2），对照 `scratch/t3_vol3.log` 的 20.4–29.3 秒同量级。
⇒ 两个可定价的旋钮：`--macro-epochs 4→1` 省 8.4 秒/批（1.45x，改学习动态），
`--battle-epochs 3→2` 省约 5 秒/批（1.24x）。前者比后者便宜且更大，两者都必须过 5000 局门测。

`worker-s/game = rollout 墙钟 × workers ÷ 局数`，是采集的真实 CPU 成本。5 sims 时 0.13–0.31 秒/局，
意味着采集**几乎免费**：48 个 worker 在同一批里只忙 0.4 秒，其余时间在等 learner。

## 3. 搜索预算的定价（S4，也是 E1 的前置）

`--mcts-sims` 在训练里缩放搜索预算（`scale = mcts_sims / 50`，走廊 30×scale、精英/Boss 50/120/180×scale）。
三臂都是 256 局、热启同一份冠军权重，只差预算与 worker 数：

| 臂 | 启动 | 每批（稳定态） | worker-s/game |
|---|---|---|---|
| 5 sims, w24（S0 基线是 w48） | 123s / 112.8s spawn | 9.6–13.1s（rollout 0.2–0.4） | 0.13–0.31 |
| 20 sims, w24 | 60.0s / 56.5s | 16.9s = rollout 5.7 + learner 11.3 | 2.1–4.1 |
| 80 sims, w24 | — | 23.8s = rollout 13.2 + learner 10.6 | 5.0–14.4 |

判读：**16 倍的搜索预算，每批只贵 1.8–2.5 倍**，因为 learner 是常数项。
按 w48 换算（rollout 减半），80 sims 的每批约 17 秒 vs 基线 10 秒 ⇒ 部署强度训练（阶段 E1）
是**负担得起的**，5000 局约 25–30 分钟一臂，而不是先前按「贵 5 倍」估的一天。

## 4. 处置

- **S1 的靶子换了**：惰性建 eval 网只值 0.1 s/worker，不改；真正的启动成本是每个 worker 一次 `import torch`，
  只能靠减少 worker 数（短臂用 w24，长臂用 w48 因为采集变贵）。此项目前按「已量化、不优化」记录。
- **S2 是唯一还占大头的刀**：`--battle-epochs 3→2` 把 learner 的 10.8 秒削到约 7.2 秒，整批 13.1 → 9.6 秒（1.36x）。
  它改的是学习动态，必须用 5000 局两臂 + 600b 面板判，不能只看墙钟。
- `[INIT]` 分段与 `worker-s/game` 留在代码里（零成本，且下一个想优化墙钟的人不必再猜）。

## 5. 复现

```bash
# 启动分段 + 每批分解
.venv/Scripts/python.exe slay_next/training/train_coevolution.py --games 256 --batch 64 \
  --mcts-sims 5 --eval-every 999999 --ckpt-every 0 --no-export --ckpt-dir scratch/s0_probe \
  --load-macro checkpoints/coevolution/best_macro.pt --load-battle checkpoints/coevolution/best_battle.pt
# 预算定价（20 与 80 sims，各 256 局）
bash scratch/s4_pricing.sh
```

注意：`--reset-campfire-action-bias` 的「不偏置」是**空字符串**（`choices=["", "all", "recall"]`），
不是 `none`；`--help` 里写作 `{,all,recall}`。