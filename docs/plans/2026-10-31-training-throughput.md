# 训练吞吐：先量出每批墙钟的构成，再买第一个 1.4x

> 2026-10-31。触发：用户说「训练速度太慢了」，并拿 spire-mentor 作对照（其 README 声称 ~1,500x 于一核 headless 游戏逻辑）。
> 本文件记录**测量**、**已采纳的第一刀**、以及**按性价比排序的下一步**。所有数字都能用 §7 的命令复现。

## 0. 结论先行

1. **同一批局数下，`--battle-batch-size` 128 → 512 值 1.40x 墙钟**（512 局：781s → 556s），battle learner 本身快 2.3x（2.3k → 8.5k samples/s）。学习效果**没有可测损失**：sealed 100 种子 39.28 → 39.84，且 512 那臂的 Act-3 通关率与 Act-4 到达数**更高**（14.6% vs 12.6%、64 vs 54）⇒ 不是「局变短了所以变快」。
2. **1024/2048 只再快 5%**（531s / 525s）。learner 已经撞到 kernel 每步地板：150ms/step、63 步，总 ~9s，与批大小无关。再大只是把同一段 GPU 时间切成更少的步。
3. **采集侧现在是大头**：一批 64 局里 rollout 19–39s vs learner 9–11s。而一局里收费的是**单样本前向**（4.3ms/决策）：引擎 API + Python 胶水合计只有 **~50–100µs/决策**，cProfile 分类下我们的 Python 代码只占 worker 自身时间的 **3.8%**。⇒ **不是 Python 慢，是每决策一次单样本前向贵。**
4. **12 workers 是这台机器的最优点**（14 物理核）：8 → 1.34x 慢，16/20 反而退化。`--double-buffer` 在同步管线里更慢（抢 CPU），`--battle-search-dets 1` 也没换来时间。
5. **和 spire-mentor 的差距不是旋钮差距，也不是「Python 太慢」**。他们的形状是「规则全 Rust + 进程内跨局批量推理」；我们能拿到的对应物是**批量推理**，而批量推理在 Python 侧就能做（推理服务 + 共享内存），不需要重写采集循环（重写循环本身只值 ~1.05x，因为 Python 只占 3.8%）。他 README 的「1000x」是相对 **headless Java 游戏**、且是脚本策略的 fights/s，不含每决策一次 4 层 transformer——不能当作我们的目标倍数。

6. **三档叠加的最终配置（§8.10）**：`--policy-server cuda --workers 48 --policy-window-ms 0.5 --policy-max-batch 96 --eval-every 2048` 让 3000 局从 **45.4 分钟降到 21.6 分钟（2.10x）**，学习指标（Act-3 通关 13.9%→14.1%、sealed100 40.74→40.30）在噪声内没有退化。拆开看：批量推理值 1.41x，评测节奏再值 1.50x。
7. **批量推理服务已落地并定价（§8）**：它不给单个 worker 加速，它把 worker 数变成旋钮。12 workers 时 0 收益（27.3s vs 27.5s 每批），24 → 18.0s，**48 workers → 14.8s/批 = 15,550 g/h，对基线 off12 是 1.85x 折算**；同 512 局六臂 floor 36.06–37.17，全在噪声内。

## 1. 怎么量的

- **每批分解**：训练器自己打印 `[PERF] batch Xs = rollout Ys + learner Zs (battle + macro)`。
- **每局成本**：临时在 `daemon_worker_coevolve` 里以 `STS_PROFILE_WORKER=<path>` 为守卫插 cProfile + atexit dump，并打印每局 `[PROF-GAME] pid seed wall cpu dec floor`（每局 wall、**process_time**（避开其它 worker 争抢）、决策数、楼层）。跑完立即 revert，代码里没有留下。
- **单点成本**：`scratch/_probe_decision_cost.py` 逐 API 计时；`scratch/_bench_learner*.py` / `_bench_parts.py` / `_bench_f16.py` 量 learner；`scratch/_bench_mha.py` 量单样本前向。
- **吞吐判据（重要）**：吞吐数字必须**固定局数**并同时看 `dec/局` 与 `floor`，否则「局变短了」会被误记成提速。本轮四臂都按这个口径核过。

## 2. 四臂对照（同 512 局预算、同起点 `scratch/ep12/latest_*`、同架构，只改 `--battle-batch-size`）

| mb | 墙钟 | 局/小时 | sealed100 | caliber | battle learner |
| --- | --- | --- | --- | --- | --- |
| 128（旧默认） | **781s** | 2,360 | 39.28 | 40.50 | 40–53s/批，55.85ms/step × 948 步，2,290–3,104 samples/s |
| **512（新默认）** | **556s** | 3,315 | 39.84 | 42.40 | 9.6–17.1s/批，64.2ms/step × 267 步，7,929–13,450 samples/s |
| 1024 | 531s | 3,471 | 38.51 | 42.07 | 8.9–11.1s/批，87.9ms/step × 126 步 |
| 2048 | 525s | 3,511 | 40.09 | 43.53 | 8.9–9.5s/批，151.3ms/step × 63 步 |

四臂的 sealed 跨 **1.58 层**，而 A/A 噪声底是单块 100 种子 SE = **1.13 层**（`docs/gate-panel.md` §2.3）⇒ 这四臂在学习效果上**不可区分**。选 512 是因为它拿走了 1.40x 里的绝大部分，同时是离标准 PPO 惯例更近的那一档；1024/2048 的数字留在这里备查。

## 3. 一局 4.1s 花在哪

64 局 / 12 workers / mcts 5 / keys=3 / mb 512 的一批：**每局 wall 4.19s、process_time 4.11s、331 个战斗决策、floor 35.0**。

- **单样本前向 4.3ms**（`slay_next/models/entity_transformer.py:140`，25 token × d_model 256 × 4 层 ≈ 80 MFLOP）⇒ 单核 24 GFLOPS，**已接近单核上限**，不是 bug。批内会摊薄：bs=32 时 1.75ms/样本。
- **每决策 MCTS 2.8ms**（5 sims × 3 dets = 15 条 rollout，37.72µs/条）。其中 `Game::clone()` 占 rollout 的 44%，但它是 memcpy 型（`SmallVec` 全内联、`Card` 是 8 字节 Copy），`clone_from` 没有收益，只能上 undo log。
- **但 Python 不收费**（2026-10-31 复测，干净机器）：引擎 API + Python 胶水合计只有 **~50–100µs/决策**（`get_battle_obs` 7–9µs、`valid_actions` 1µs、`step_battle` 9–13µs、mask 3–8µs、加建 token/argmax/记账）。cProfile 分类（4 局 worker）里我们的 Python 代码 self time **0.58s / 15.3s = 3.8%**（且被 profiler 膨胀过）⇒ **收费的是单样本前向，不是解释器**。唯一显著的 Python 热点是 `best_purge_card_index`（`slay_next/training/train_coevolution.py:624`）：**34ms/次**、每局约 2 次 = 0.07s（1.7%）。

## 4. 并行度与启动成本

- 机器：**14 物理核 / 20 逻辑核 / 2.6GHz / 64GB**；显卡 RTX 4060 Laptop 8GB。
- workers（64 局一批）：8 → rollout 39.3s、**12 → 29.4s（最优）**、16 → 74s 墙钟、20 → 76s。
- **进程启动 ≈35s**（torch import + 12 个 worker spawn + 每 worker 4 张网 + 反事实 616 条 + sealed set）。长跑可摊薄；**短跑与评测会系统性低估吞吐**，报数字时必须给局数。
- `--double-buffer`（异步管线）：`batch 44.6s = rollout 35.1s + learner 9.5s`，比同步更慢 —— learner 变快后采集端没空可抢。这条以前否过一次，现在理由更硬了。

## 5. 已采纳的改动

`slay_next/training/train_coevolution.py`：`--battle-batch-size` 默认 **128 → 512**，注释里带上面四个批大小的 samples/s 与「步时被固定开销主导（512 步只比 128 步贵 1.04x）」的理由。

没有采纳的：1024/2048（+5%，不值得再动一次默认值）、`--double-buffer`（更慢）、`--battle-search-dets 1`（没换来时间，而且会改搜索质量）、PGO（gnu sysroot 缺 `profiler_builtins`）、`target-cpu=native`（−1.6%，噪声内）、`torch.compile`（无 triton，`Cannot find a working triton installation`）。

## 6. 下一步（按性价比排序）

> **2026-10-31 更新：这一节写于批量推理服务之前，排序已过期。** 第 1 项已做完（§8）。第 2/3/4 项打的是「采集侧」，而采集侧现在是**一批的 3%**（原 40%）——给 3% 的行提速 10%，整批只快 0.3%，暂时不值得动。第 4 项（把整个采集循环搬进 Rust）仍然是对的方向，但要等「采集重新变成瓶颈」时才有价值，也就是 learner 变快一个数量级之后。

**现在的瓶颈（3000 局 cuda48 的 1937s）**：训练批次 834s（43%）｜评测 ≈ 800–900s（约 6 次，每次 30 种子 caliber + 突破后 100 种子 sealed，约 140s）｜启动 ≈ 190–300s（48 个 worker 各建 5 张网）。

| # | 刀 | 预期 | 代价 / 风险 |
| --- | --- | --- | --- |
| 1 | **评测与训练重叠**（评测跑在独立进程，训练不等它） | 整跑再快 **1.3–1.5x**（消掉 800–900s 中的大部分） | 晋升决策要延后到评测回来；需要两个 GPU 上下文或让评测走 CPU |
| 2 | **worker 按需加载**（eval 网不在启动时建；有 policy-server 时根本不建本地 battle net） | 启动 190–300s 砍掉一大半 | 小、安全 |
| 3 | **`--battle-epochs` 3→2** | learner −33%（约 270s） | 改学习，必须门测配对定价 |
| 4 | undo log 取代 `Game::clone()` | 采集侧 −10% ⇒ 整批 ~0.3% | 改设备行为，风险高，**现在不做** |

排序理由：1 是唯一还能拿 1.3x 以上的，且不碰学习；2 是顺手；3 要花一次门测；4 已经不在关键路径上。

## 7. 复现命令

```bash
# 每批分解（训练器自己打印 [PERF]）
.venv/Scripts/python.exe slay_next/training/train_coevolution.py --games 64 --batch 64 \
  --workers 12 --mcts-sims 5 --scaffold-keys 3 --macro-hp-mode delta \
  --macro-heart-potential 0 --eval-every 999999 --ckpt-every 0 --no-export \
  --load-macro scratch/ep12/latest_macro.pt --load-battle scratch/ep12/latest_battle.pt

# 四臂吞吐+学习对照：scratch/_mb_ab.sh（128/512）、scratch/_mb_sweep2.sh（1024/2048）

# 单点成本
.venv/Scripts/python.exe scratch/_probe_decision_cost.py
.venv/Scripts/python.exe scratch/_bench_learner.py
cd slay_next/rust_engine && cargo test --release --lib rollout_phase_breakdown -- --nocapture
```

## 8. 批量推理服务（已落地：`slay_next/training/policy_server.py`）

§6 的第 1 项已实现并测过。结论：**它不加速单个 worker，它把「worker 数」变成可用旋钮。**

### 8.1 两个把第一版卡死的 bug（值得记住，都是 Windows 特有）

1. **accept 与 ready 的顺序死锁**：服务端先 `listener.accept()` 等控制连接、父进程却要等 `ready_q` 才去 connect ⇒ `_queue.Empty`，而 `daemon=True` 让子进程的 traceback 静默消失。修法：**先** `ready_q.put({"port", "device"})` 再 accept；`_serve_entry` 外层 try/except 把 traceback 塞回队列，`Handle` 收到 `{"error"}` 直接抛。
2. **`multiprocessing.connection.wait()` 在 Windows 上永远等不到 AF_INET socket**：它走 `_winapi.WaitForMultipleObjects`（内核 handle），socket 不是 handle。症状是对端 `ConnectionResetError: [WinError 10054]`。⇒ 传输层改成 **裸 socket + 4 字节大端长度前缀 + pickle + `select.select`**。

### 8.2 形态

- `PolicyServer`：一个进程一块 GPU，`max_batch` + `window_ms` 两个旋钮（窗口期收 straggler），`_reply` 把整批拼成一次前向再切片回寄；`weights` / `stats` / `stop` 三类控制消息走单独控制连接。
- `PolicyServerHandle`：串起 spawn 子进程 + 端口发现 + `update_weights(state_dict)` + `stop()`。
- `RemoteBattleNet`：worker 侧 drop-in shim，`parameters()/eval()/to()/load_state_dict()` 全部兼容（`load_state_dict` 故意 no-op，权重在服务端），`return_aux`/`return_vwin` 抛 `NotImplementedError`（那两个头只有 learner 的本地网有）。
- 训练器：`--policy-server {off,cpu,cuda}`（默认 off，同权重同种子可 A/B）、`--policy-max-batch`（48）、`--policy-window-ms`（2.0）；每批一次权重推送（15MB loopback ≈10ms）。

### 8.3 合成基准（线程客户端，`scratch/_bench_server.py`）

| 配置 | samples/s | ms/样本 | p50 | p95 |
| --- | --- | --- | --- | --- |
| cuda batch=16 clients=12 | 1,934 | 0.52 | 5.90 | 8.87 |
| cuda batch=48 clients=48 | 6,745 | 0.15 | 5.94 | 10.35 |
| cuda batch=96 clients=48 | 6,814 | 0.15 | 6.08 | 10.10 |
| cpu batch=48 clients=12 | 495 | 2.02 | 24.00 | 27.32 |
| cpu batch=96 clients=48 | 1,019 | 0.98 | 41.41 | 67.79 |

每样本成本随并发掉两个数量级，但**延迟恒定在 ~6ms**（大于本机 batch-1 前向 4.3ms）——这就是下面那条 12-worker 无收益的根因。

### 8.4 真训练器 A/B（512 局、mb 512、keys=3、起点 ep12）

| arm | 服务 | workers | window/maxbatch | 墙钟 | 平均 batch | 折算 | floor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| off12 | off | 12 | 2.0/48 | 489s | 27.5s | 8,388 g/h | 36.06 |
| cuda12 | cuda | 12 | 2.0/48 | 493s | 27.3s | 8,434 g/h | 36.62 |
| cuda24 | cuda | 24 | 2.0/48 | 424s | 18.0s | 12,800 g/h | 37.17 |
| off24 | off | 24 | 2.0/48 | 484s | 24.6s | 9,379 g/h | 36.28 |
| cuda24w05 | cuda | 24 | 0.5/64 | 425s | 18.4s | 12,544 g/h | 36.90 |
| cuda48w05 | cuda | 48 | 0.5/96 | 427s | **14.8s** | **15,550 g/h** | 36.51 |

三条判读：

1. **12 workers + 服务 = 0 收益**（27.3 vs 27.5s）。worker 是串行的，每次决策都要等结果，6ms 的服务延迟 > 4.3ms 的本地前向 ⇒ 延迟换不到吞吐。
2. **24/48 workers + 服务 = 1.5–1.85x**，而「单纯把 worker 加到 24」只值 9,379 g/h（off24）⇒ 收益来自「宽批 × 高并发」，两个必须一起上。
3. 服务模式下 `[STEP ...] rollout Ys` **不可信**（0.2–11.8s 乱跳）：worker 阻塞在 socket 上，计时只覆盖派发与收集。**判据统一用「平均 batch 时间 + 固定局数」，不用 rollout 段。**

6 臂 floor 36.06–37.17 全在 A/A 噪声内（单块 100 种子 SE ≈ 1.13 层）⇒ 512 局尺度上看不到学习退化，但这不是定论，见 §8.5。

### 8.5 3000 局长跑对照

512 局的墙钟被启动（~35–60s）与 sealed/caliber 评测摊薄得很不公平，所以真正的定价是两条 3000 局臂（`scratch/_ps_long.sh` → `scratch/ps_long.out`，目录 `scratch/pslong_off12` / `scratch/pslong_cuda48`），同起点、同配置，只改 `--policy-server/--workers`。

| 臂 | 墙钟 | 局/小时（含开销） | 每批 | 采集 | learner | sealed100 | Act-3 通关 | 碎心 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off12（12 workers，本地网） | **2723s = 45.4 min** | **3,966** | ~40s | ~18s | ~20s | 40.74 | 13.9% | 1.84% |
| cuda48（48 workers，批量推理） | **1937s = 32.3 min** | **5,576** | ~20s | **~0.3s** | ~20s | 40.92 | 15.4% | 1.77% |

三条结论：

1. **3000 局的真实墙钟是 1.41x**（2723s → 1937s）。512 局 A/B 看到的 1.85x 是训练循环的比值（每批 40s → 20s）；整跑被**评测**摊薄——`--eval-every 512` 的 6 次 eval 在两条臂上是同样的绝对开销（约 840s，占 off12 墙钟的 31%），它不随训练变快而变快。**所以「训练提速」和「整跑提速」必须分开报。**
2. **学习没有可测差异**：sealed100 **40.74 vs 40.92**（差 0.18 层，同批 100 种子的 SE 是 1.36–1.45），Act-3 通关 13.9% vs 15.4%，碎心 1.84% vs 1.77%，合池楼层 36.92 vs 37.00。两臂都是 `GATE 2 REJECT`（起点 ep12 本身没被超越），这是预期的——3000 局不够，问题是「快的臂学得是不是一样多」，答案是**一样多**。
3. **采集侧已经不是瓶颈**：cuda48 的一批里 `rollout 0.3s + learner 20s`。48 个 worker × 批量推理把 331 决策/局的前向成本压到几乎为零，**现在一批的时间 = PPO 更新的时间**。⇒ 下一个 1.3x 只能从 learner 那边拿（更少的 PPO epoch、更大的梯度批、或把 learner 的 torch 线程数从与 worker 抢核的状态里解放出来），而不是从采集侧。

### 8.6 采集侧免费之后：worker 数与梯度批的扫描（见 `scratch/_ps_sweep.sh`）

既然 learner 独占一批，**worker 数就不再是「越多越好」，而是「够用就少」**——少给 learner 让核。扫描矩阵（512 局、`--eval-every 999999`、window 0.5ms）覆盖 workers ∈ {12,24,48,96} × battle batch ∈ {512,1024}，判据仍是「每批时间」+ 固定局数。

| 臂 | workers | battle batch | 每批 | 采集 | learner | 512 局墙钟 | 局/小时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| w12 | 12 | 512 | 26.9s | 11.5s | 15.4s | 291s | 6,334 |
| **w24** | 24 | 512 | **14.0s** | 0.6s | 13.4s | **225s** | **8,192** |
| w48 | 48 | 512 | 12.7s | 0.2s | 12.5s | 237s | 7,777 |
| w96 | 96 | 512 | **10.6s** | 0.2s | 10.4s | 317s | 5,815 |
| w48bb1024 | 48 | 1024 | 12.9s | 0.2s | 12.7s | 230s | 8,014 |
| w24bb1024 | 24 | 1024 | 15.3s | 1.1s | 14.3s | 228s | 8,084 |

三条：

1. **采集侧彻底不收费了**：24 workers 时一批的采集 **0.6s**、48/96 workers 时 **0.2s**（本地网时代是 11.5–18s）。⇒ 一批的时间现在≈ PPO 更新的时间。
2. **worker 数不再是「越多越好」，而是「够用就少」**：512 局的墙钟在 24–48 之间是平的（225/237s），96 workers 因为 **spawn 开销**（96 个进程、每个要载 4 张网）反而退到 317s。**短跑看墙钟选 24，长跑看每批时间可以到 48。**
3. **梯度批 1024 不再有收益**（12.9 vs 12.7s）——learner 的每步成本已经被 replay 混批（`n_replay = min(len(cur_batch), len(replay_buffer))`，取一半 replay）和自我注意力的固定开销吃住，继续加大只是把同一步切得更少。


### 8.8 长跑里每批花在哪（`[STEP]` 行的算术）

三条 3000 局臂的每批分解（47 批，`scratch/_long_analyze.py`）：

| 臂 | 47 批合计 | 每批 | 采集 | learner | 训练循环相对 off12 |
| --- | --- | --- | --- | --- | --- |
| off12 | 1484s | 31.6s | 587s (40%) | 897s (60%) | 1.00x |
| cuda48 | **834s** | **17.7s** | **27s (3%)** | 807s (97%) | **1.78x** |
| w24 | 951s | 20.2s | 164s (17%) | 788s (83%) | 1.56x |

⇒ 服务把采集从 40% 压到 3%，**learner 变成唯一的大头**（807s，两条臂几乎相同——同起点同局数，样本量一样）。首尾批差很大（cuda48 首批 30.5s、末批 9.8s），因为楼层越练越高 ⇒ 每局决策数增加 ⇒ 每批样本从 24k 涨到 42k，learner 变贵。**这解释了「训练越久越慢」不是错觉。**

### 8.9 learner 的 dtype 不是杠杆（bf16 实测更慢）

新增 `--battle-amp-dtype {fp16,bf16}`（默认 fp16）并在真 learner 上 A/B（256 局、mb 512、四次更新的 ms/step）：

| dtype | 51步 | 231步 | 210步 | 213步 |
| --- | --- | --- | --- | --- |
| fp16 | 58.0 | 55.1 | 54.2 | **35.8** |
| bf16 | 60.2 | 56.5 | 55.5 | 37.4 |

bf16 在 4060 上稳定慢约 3%（8.4k vs 9.2k samples/s）⇒ **保持 fp16**。开关留着，换卡再测。（小批量的合成基准里 bf16 更快，真 learner 的 mb 512 上不成立——这类结论只能在真 learner 上做。）

### 8.10 评测是现在最大的一行固定成本

3000 局的墙钟里：训练批次 834s（cuda48）+ **启动/初始化 ≈ 300s** + **评测 ≈ 800–900s**（`--eval-every 512` 的 6 次，每次约 150s，含 sealed 100 种子与 caliber 30 种子 search 局）。⇒ **评测占了 57%**，而且它是唯一「不改学习、只改检查频率」的旋钮。

实测（同臂、只把 `--eval-every 512` 改成 2048）：

| 臂 | 墙钟 | 局/小时 | 相对 off12 | 学习 |
| --- | --- | --- | --- | --- |
| off12 / eval 512（旧默认） | 2723s = 45.4 min | 3,966 | 1.00x | Act3 13.9% / sealed 40.74 |
| cuda48 / eval 512 | 1937s = 32.3 min | 5,576 | 1.41x | Act3 15.4% / sealed 40.92 |
| **cuda48 / eval 2048** | **1294s = 21.6 min** | **8,346** | **2.10x** | Act3 14.1% / sealed 40.30 |

⇒ **不改一行训练代码，只把检查点晋升的检查频率减半，整跑再快 1.50x**（32.3 → 21.6 min）。代价是真实的：`--eval-every 2048` 在 3000 局里只跑 1 次 caliber（41.60，1 次 eval）而 512 那档跑 5 次 ⇒ **晋升的机会少了**，换来的是「同样的墙钟能跑 2.1 倍的局」。两者要一起看：如果目标是「更多局」，2048 明显更好；如果目标是「更早发现退步」，512 更密。sealed100 40.30 与另外两臂（40.74 / 40.92）的差在 1.13 层面板 SE 以内。

### 8.7 结论与推荐配置

- **这已经是默认（2026-10-31 下午）**：`--preset fast` = `--policy-server cuda --workers 48 --policy-window-ms 0.5 --policy-max-batch 96 --eval-every 2048` —— 3000 局 **21.6 分钟 / 8,346 局每小时**，是 off12 旧默认（45.4 分钟 / 3,966）的 **2.10x**，学习指标在噪声内不变。规则：命令行显式给的 flag 永远压过 preset（`--eval-every 512` 看起像默认值，但它仍然是你要求的）；`--games` 小于 worker 数时自动把 worker 降到局数（48 个 torch import 去跑 16 局是纯亏）；没有 CUDA 就 abort，不会静默退化成 CPU 服务。`--preset none` 回到 2026-10-31 之前的行为。若只想训练循环的极限而不动评测节奏，用 `--eval-every 512`（32.3 分钟，1.41x）。
- **收益口径**：训练循环 **1.4–2.1x**（26.9s → 12.7–14.0s 每批），3000 局整跑 **1.41x**（45.4 → 32.3 min）。整跑倍数小是因为 `--eval-every 512` 的 6 次评测是固定成本（≈840s），它不随训练变快。
- **下一个杠杆不在采集侧**：learner 现在独占一批。可选（按风险）：`--battle-epochs 3 → 2`（改学习，必须门测）、learner 与 48 个 worker 抢核的解耦（把 learner 钉到固定核 / 提高它的 torch 线程数）、把 macro 更新挪出关键路径。

### 8.6 复现

```bash
# 合成基准
.venv/Scripts/python.exe scratch/_bench_server.py

# 512 局 A/B 两轮
bash scratch/_ps_ab.sh && bash scratch/_ps_ab2.sh && .venv/Scripts/python.exe scratch/_ps_analyze.py

# 3000 局长跑（off12 vs cuda48）
bash scratch/_ps_long.sh

# 单臂手动跑（服务开）
.venv/Scripts/python.exe slay_next/training/train_coevolution.py --games 3000 --batch 64 \
  --workers 48 --mcts-sims 5 --policy-server cuda --policy-window-ms 0.5 --policy-max-batch 96 \
  --scaffold-keys 3 --macro-hp-mode delta --macro-heart-potential 0 --battle-batch-size 512 \
  --load-macro scratch/ep12/latest_macro.pt --load-battle scratch/ep12/latest_battle.pt
```
