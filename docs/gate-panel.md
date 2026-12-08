# 门测种子面板登记处 (Gate Seed Panels)

> **规矩：绝不在已经花过的面板上比较两个网络。**
> 一个面板只回答一次「A 和 B 谁更好」；问第二次时，选谁已经部分由这块面板决定了。
> 依据：spire-mentor 实测**同一套权重**在两个面板上的通关率是 **43.1% vs 47.2%（~2.9σ）**——
> 面板自己的方差比要判的改进还大。见 `docs/plans/2026-10-29-open-work-memo.md` §T5。

## 1. 为什么

- 一个面板 = 一批固定的地牢。面板和模型不交互，两个网络在同一面板上的差就是**关卡抽样噪声**加上**策略差异**；换一块面板，前者整块换掉。
- 用同一块面板连续筛 N 个候选，这 N 个里最好的那个是**面板**挑出来的：面板事实上变成了训练集（selection on the panel），报出的提升不可复现。
- 所以门测的对象是「一块事先声明的面板上的一个事先声明的问题」：判据、面板、基线在 sweep 之前写进文档并**提交**（pre-registration）。

## 2. 已花掉的面板

| 文件 | 种子数 | 来源 / 可复现性 | 谁花掉的 |
|---|---|---|---|
| `data/gate_seeds_50.json` | 50 | `scripts/make_gate_seeds.py`，`master=20261029`，splitmix64 可复现（`--check` 可验） | **已花** 2026-10-29：实机双档门测三连（下详） |
| `scratch/seeds1_25.json` | 25 | 上面这 50 的**前半**（同 `master`） | 同上；拆成 2×25 两批时用（34.08） |
| `scratch/seeds26_50.json` | 25 | 上面这 50 的**后半**（`generator` 自述 "second half of data/gate_seeds_50.json"） | 同上（36.28） |
| `data/gate_seeds_50_ep5b.json` | 50 | `master=20261030`，splitmix64 可复现 | **已花** 2026-10-30：`coevolve-ep12-epoch5` 校准基线（2×25，下详） |
| `data/gate_seeds_25_ep5b_h1.json` | 25 | 上面这 50 的**前 25**（`master=20261030`，offset 0，可 `--check`） | 同上第一批（35.12 / 25.04） |
| `data/gate_seeds_25_ep5b_h2.json` | 25 | 上面这 50 的**后 25**（`derived_from.offset=25`，可 `--check`） | 同上第二批 |
| `data/gate_seeds_50_ep5c.json` | 50 | `master=20261031`，splitmix64 可复现 | **已花** 2026-10-30 晚：prior 默认翻回 on 之后的校准基线（2×25，下详） |
| `data/gate_seeds_25_ep5c_h1.json` | 25 | 上面这 50 的**前 25**（offset 0） | 同上第一批（42.96） |
| `data/gate_seeds_25_ep5c_h2.json` | 25 | 上面这 50 的**后 25**（offset 25） | 同上第二批（33.44） |
| `data/gate_seeds_50_v3.json` | 50（前 25） | `master=20261128`，splitmix64 可复现 | **已花** 2026-11-26：`epoch9-a0-overhaul-v3` 首轮双臂门测（前 25，暴露 7 怪物越界 Bug，`pair_id=97b3fb2f47da`） |
| `data/gate_seeds_50_v3_clean.json` | 50（前 25） | `master=20261129`，splitmix64 可复现 | **已花（前 25）** 2026-11-26：`epoch9-a0-overhaul-v3-r2` 修后双臂校准门测（`39.72 search / 39.28 pure`，`pair_id=a37dff9412de`；后 25 备用） |
| `data/eval_seeds_200_e16_a10.json` | 200 | `master=20261205`，splitmix64 可复现（`--check` 可验） | **已花** 2026-12-05：Epoch 16 A10 `spirenet_7h` / `waveC` / `dirA` 离线 200 种子配对 & 对齐参数重测、`32/64/96` & `32/96/128` 探针（仿真口径） |
| `data/gate_seeds_100_e16_a10.json` | 100（前 50 / 后 50） | `master=20261206`，splitmix64 可复现（`--check` 可验） | **已花（全 100）** 2026-12-05/06：前 50（`0..49`）用于 `epoch16-spirenet-7h-a10` `--dual`；后 50（`50..99`）用于 `epoch16-spirenet-a10-dirA` `--dual`（`39.98/38.18`）与 `t326496` 仪器对照（`38.36`） |
| `data/sealed_holdout_e14_a10_200.json` | 200 | `master=20261202`，splitmix64 可复现（`--check` 可验） | **已花** 2026-12-06：Epoch 16 A10 对齐参数下 `dirA` vs `spirenet_7h` 独立 200 种子终检（`40.66 / Win 32.5%`） |
| 仿真面板 `20261001 + 7i` | 100（`--games` 默认 30 ⇒ 前 30） | `tools/eval_sim_search.py:186`：`play_seeds = [20261001 + i * 7 for i in range(n_games)]` | **已花** 2026-10-29 起：ep9 / ep11 / ep12 / 冠军四方对照（100 局） |

展开：

- `data/gate_seeds_50.json`（`master=20261029`, `n=50`）服务 `scripts/real_gate.py --dual`：两臂各 25 局、**同一批前 25 个种子**，两批取均值。花掉它的三次：
  - `ep9-43-noprior`（2×25：34.08 + 36.28 ⇒ 固定种子基线 **35.18**）；
  - `ep11-rung1`（`--dual 50 5 ep11-rung1`：search 35.60 / pure 22.96）；
  - `ep12-is4`（`--dual 50 5 ep12-is4`：search 36.48 / pure 22.92）。
  日志与判决见 `docs/plans/2026-10-29-deploy-gate-and-recall-ladder.md` §6 / §8.2。
- 仿真的 `20261001 + 7i` 是**家族**（前 k 个）。默认 30 局 = 前 30 个，2026-10-29 的四方对照用前 100 个 ⇒ **前 100 个已花**，前 30 个当然也已花。
- 面板本身可复现：`.venv/Scripts/python.exe scripts/make_gate_seeds.py --check data/gate_seeds_50.json` 会重算整套并拒绝被手改过的文件。

### 2.1 仪器对照为什么复用了已花的面板（2026-10-30）

搜索结构（tree 的 PUCT 计数 vs flat 的逐动作均匀 rollout）在仿真里同权重同种子差 **+8.06 ± 1.35 层**，这件事必须在实机上验，而实机上唯一能配对的口径就是 ep5b 面板。所以 `coevolve-ep12-epoch5-flatsearch-h1` **按预注册**复用了 `data/gate_seeds_25_ep5b_h1.json`：

- 问的是**一个**问题（同一套权重、同一批 25 个种子，只差搜索结构），不与任何候选选择混在一起；
- 判决只认**配对差**（`tools/compare_gate_batches.py --a 102 --b <新索引> --mcnemar`），绝对楼层与 34.68 的差不可用；
- 代价是**多重比较**：这块面板至今服务过 3 个问题（校准 / flat 仪器），单看某一次 p 值偏乐观，故结论按配对 z 与 pooling 判，不追 p 的第三位小数。

⇒ **选网络（谁的权重更好）依然必须换新面板**；复用只允许「仪器/口径」对照，且必须预注册、只问一个问题。


## 2.2 同一块面板的两半可以差 9.5 层（2026-10-30 晚，实测）

面板 `data/gate_seeds_50_ep5c.json`（`master=20261031`）在**同一套权重、同一个 jar、同一个开关**下跑完两半：

| 半 | 种子 | avg floor | act1 clear | act2 clear | act3 clear | 最快/最慢墙钟 |
|---|---|---|---|---|---|---|
| h1 | 1-25 | **42.96** | 100% | 68% | 24% | 143.7s/局 |
| h2 | 26-50 | **33.44** | 92% | 32% | 8% | 141s/局 |
| 合池 | 50 | 38.20 | 96% | 50% | 16% | — |

**两半差 9.52 层。** 25 局批次的 SE 约 2 层（sd≈9-11），而这个差是 4.7 个 SE ⇒ 它不可能来自漂移（两半之间没有改过任何东西），只能来自**地牢抽样**：同一块面板的前半和后半是两套不同的地图/精英/卡奖/宝箱。

这条实测把两件事钉死了：

1. **AGENTS.md 里「单批噪声可达 ±2 层，必须两批取均值」的 ±2 是批次内部的 SE，不是批次的偏移。** 两批均值也消不掉 9.5 层的面板/半面板偏移，只能靠**同面板配对**消（每个种子两边都跑，逐种子求差）。
2. **「38.20 vs 34.68 是 +3.5」这种读法是错的**（面板不同、模型不同）。关于 prior 开关本身的唯一证据是 ep5b 那块面板上的**配对** `34.68 → 36.62（+1.53 ± 1.72，n=47）`。

⇒ 判模型的规矩（本轮起）：**一次门测 = 一块新面板 + 两条臂都在它上面跑**（各 2×25，共 4 批），判决只认 `tools/compare_gate_batches.py` 的配对差。`BASELINE_FIXED_SEED` 里的数只作为「同面板时的参照物」，跨面板不可相减。

## 2.3 尺子的零点（2026-10-30 夜，A/A 实测）

同权重、同开关、ep12 权重，在**两块互斥的 100 种子面板**上各跑一次（`--mode search --search-prior on`）：

| 臂 | 面板 | 均值 | sd | 备注 |
|---|---|---|---|---|
| A 第一次 | `data/confirm_seeds_100.json` | **40.65** | 11.71 | 逐位确定 |
| A 第二次（同面板重跑） | 同上 | **40.65** | 11.71 | **100/100 个种子楼层完全相同** |
| B | `data/confirm_seeds_100_b.json`（master 20261101） | **41.21** | 11.26 | 与 A 无交集 |

- **仿真评测是确定的**：批内噪声为零，不存在「同配置两次不同结果」。所以「噪声」只有一个来源——**抽到哪 100 个种子**。
- **单块 100 种子均值的 SE = 1.13 层**；两块互斥面板的偏移实测 **−0.56 层**（在这条线以内）。
- ⇒ 互斥面板比较的分辨率约 **±1.6 层**；同面板配对才是 **±1.0–1.4 层**（历史实测）。**小于 2 层的差不要当成结论。**

## 3. 与基线的关系（两个口径别混）

- **当前基线 38.20** 属于 `coevolve-ep12-epoch5`（`onnx_sha 69749b010a81` / `macro 69af47037400`）+ **prior 默认 on**（`coevolve-ep12-epoch5-prior` jar），面板 `data/gate_seeds_50_ep5c.json`（`master=20261031`），两半：42.96 / 33.44 ⇒ 38.20，boss reach 100%，act1 96%，act2 50%，act3 16%。日志 `scratch/gate_prior_h1c.log` / `scratch/gate_prior_h2c.log`。**它带着 ±4.7 层的半面板偏移（见 §2.2），只用于同面板配对，不要当「涨了 3.5 层」读。**
- **上一代 34.68** 属于同一套权重但 prior **默认 off**（`coevolve-ep12-epoch5` jar），面板 `data/gate_seeds_50_ep5b.json`（`master=20261030`），两半 35.12 / 34.24。它就是 prior 开关 A/B 的对照臂（配对 +1.53 ± 1.72），面板已花完。
- **上一代 35.18** 属于 `ep9-43-noprior`（`cfbab6e164ebf2c9` / `5e5df4845ce987b0`），面板 `data/gate_seeds_50.json`（`master=20261029`）。**换 jar 后它自动失效**，必须用同一批种子重测基线再判 —— 2026-10-30 部署新 jar 后即按此法重测出 34.68。两个数**不可相减**（不同权重 + 不同地牢）。
- 42.98 是**随机种子**口径（两批 25-30 局取均值），和本表无关：它和固定种子批次的差是「不同地牢」的差，不可相减。

## 4. 下一个面板（约定）

50 个现在已花完，下一轮门测按这四步走：

1. **生成**：`.venv/Scripts/python.exe scripts/make_gate_seeds.py --n 50 --master <新的八位日期，如 20261031> --out data/gate_seeds_50_<master>.json`
   - `--master` 一换就是全新种子，且文件自带 master/n/generator ⇒ 可重建；
   - **不要**用 `--force` 覆盖已花掉的那份，那会毁掉历史条目的可复现性。
2. **登记**：在上表加一行（文件 / 种子数 / master / 打算花它的人）。
3. **预注册**：动第一局之前，把判据、面板、基线写进当轮文档并提交 git。
4. **只判一次**：同一面板上再比第三个网络，就退回第 1 步。

**TODO**

- ~~history 加 `panel` 字段并在第二次出现时告警~~ **已完成（`d07d3e7`）**：`make_entry` 记 `panel={file, master, n}`；`warn_spent_panel()` 对 2026-10-30 之前的条目（没有 `panel` 字段）退回**种子交集**判定并打印 `k/50 seeds overlap`——那些老条目`seeds` 存的是种子列表本身，交集是唯一能认出它们花过哪块面板的办法。
- **半面板必须是可复现的切片（`11e063f`）**：2×25 协议要拿同一块 50 面的一半，早先的 `scratch/seeds26_50.json` 只写 `generator` 自述、没有 master，`--check` 无法验。现在 `make_gate_seeds.py --offset 25` 生成 `derived_from.offset`，`--check` 会重算 `master` 取 `[offset:offset+n]` 对拍；offset 写错就是「重跑已花的面板」，直接 FAIL。
- `tools/eval_sim_search.py --seeds-file` 能读同一份 50，但仿真与实机是**两把尺子**（`docs/STATE.md` §2 的三种口径）：同一份文件不等于同一块面板，跨口径的差不能当同一个比较。

## 2.4 1200 种子仿真面板（2026-10-31 起，尺子换大口径）

§2.3 实测 100 种子均值的 **SE = 1.13 层**，配对半宽 ±1.0–1.4 层：这意味着过去所有「1–2 层改进被判无效」的结论里，有一部分是**功效不足**，不是方向错。仿真评测是逐位确定的（同面板重跑 100/100 完全相同），所以唯一噪声来源就是「抽到哪几个种子」——那就多抽。

| 文件 | 种子数 | master | 状态 |
|---|---|---|---|
| `data/eval_seeds_1200.json` `[0:600]` | 600 | 20261101 | **已花** 2026-12-06：Epoch 16 Reward Shaping 单因素受控双臂 A/B（`dirA` 起点 `40.02 [29.17%]` vs Arm 0 保留 shaping `40.64 [32.67%]` vs Arm 1 去 shaping `39.40 [33.00%]`，**Arm 1 否决** `dFloor=-1.243±0.521, z=-2.387, p=0.0170`） |
| `data/eval_seeds_1200.json` `[600:1200]` | 600 | 20261101 | **已花** 2026-12-06：Epoch 16 Route A Level 1 受控双臂 A/B（`Start` `40.85 [34.83%]` vs `Arm A0` 控制 `41.425 [37.17%]` vs `Arm A1` 纯 MC `V_pub` `40.757 [33.17%]`，`dFloor=-0.668±0.489, z=-1.368`, `Act2 -5.00pp p=0.0267`） |
| `data/eval_seeds_600_e16_routeA15.json` | 600 | 20261207 | **已花** 2026-12-07：Epoch 16 Route A Level 1.5 受控双臂 A/B（`Start` `40.935 [38.67%]` vs `Arm B0` `41.158 [38.67%]` vs `Arm B1` Level 1.5 `40.750 [39.67%]`，`B1-B0 dFloor=-0.408±0.541, z=-0.755`） |
| `data/eval_seeds_400_e16_a20_heart.json` | 400 | 20261208 | **未花** 2026-12-07：Epoch 16 A20 碎心专项预留面板（Stage 1/2/3 正式门测用；切片 `[0:200]` / `[200:400]`） |

- **2026-12-06 预注册（单因素受控 A/B：`arm0_ctrl` vs `arm1_trueobj`）→ 实证完赛与否决归档**：
  - **统一起点与算力锁步**：均从 `checkpoints/epoch16_spirenet_a10_dirA/best_pure_unified.pt`（step `3305`）出发，在 WSL2 同一配对配方下严格运行 `--max-session-steps 300`（`seed=1042`, `k_envs=512`, `batch_stage_schedule="0.50:2"`, `keep_inner_steps`, 实测决策数 Arm 0 `3,807,147` vs Arm 1 `3,814,732` [`+0.20%`]，同在 `step 3456` 切 `bm=2`, `skip_nf=0`）。
  - **固定共用机制**：两条臂同时启用修复后的分 Act 条件方差门控（`factored_cv_alpha=-1.0` + 历史断点平滑热启动 `ema_vmacro_r2=0.1375 -> alpha=0.35`，`train_unified.py` `218363c`）。
  - **双臂唯一自变量（单因子：是否对中间 shaping 退火）**：
    - **Arm 0 (`configs/recipes/epoch16_ab_reward_arm0_ctrl.json`)**：保留 `dirA` 中间奖励（`shaping_end_scale=1.0`, `shaping_anneal_until_frac=1.0`）。
    - **Arm 1 (`configs/recipes/epoch16_ab_reward_arm1_trueobj.json`)**：中间奖励线性退火归零（`shaping_end_scale=0.0`, `shaping_anneal_until_frac=0.35`，在 `step 3411` 归零并保留 `act3_clear_bonus=1.0` / `act4_elite_bonus=0.3` / `heart_win_bonus=1.5`）。
  - **零选择偏置主判据（`latest_unified.pt` step `3605` EMA，`N=600`，A10 `keys=0`，对齐 `IS-Tree(32) 4/0.02/0.98/True`）**：
    - `dirA_start`：`PURE 38.205±0.489 (Win 24.33%)` / `IS-Tree(32) 40.015±0.464 (Act1 94.83%, Act2 55.33%, Win 29.17%)`。
    - `Arm 0`：`PURE 38.910±0.499 (Win 26.33%)` / **`IS-Tree(32) 40.638±0.480 (Act1 94.83%, Act2 58.83%, Win 32.67%)`**（`Macro pair_acc 81.68%→84.00%`, 幕内 `τ=0.5676`）。
    - `Arm 1`：`PURE 37.848±0.521 (Win 24.00%)` / `IS-Tree(32) 39.395±0.515 (Act1 91.17%, Act2 55.33%, Win 33.00%)`（`Macro pair_acc 80.84%`, 幕内 `τ=0.5689`, 全局 `τ=0.6874` 系 Act 符号翻转伪影）。
    - **主对比 `Arm 1 − Arm 0`**：`IS-Tree(32)` **`dFloor = -1.243 ± 0.521`（`z = -2.387, p = 0.0170, W/L/T = 164/224/212`）**、`Win 33.00% vs 32.67%`（`b/c=91/89, McNemar p=0.9406`）、`Act1 91.17% vs 94.83%`（`-3.67pp, b/c=14/36, McNemar p=0.0026`）；`PURE` `dFloor = -1.062 ± 0.514`（`z = -2.064, p = 0.0390`）。按预注册 Bonferroni 阈值（`z <= -2.24`）**明确否决中间 shaping 归零（`shaping_end_scale=0.0`）**。
    - **对照参考 `Arm 0 − dirA_start`**：`IS-Tree(32) +0.623 ± 0.500`（`z=+1.246, p=0.2129, Win 32.67% vs 29.17% [+3.50pp, p=0.1170]`）、`PURE +0.705 ± 0.465`（`z=+1.517`）；正向趋势验证分 Act `R^2` 门控修复有效但 300 步尚在统计功效边缘。
- **2026-12-06 Route A Level 1 受控 A/B（`epoch16_ab_routeA_ctrl` vs `epoch16_ab_routeA_truevpub`，`dbb4606`）**：
  - **统一起点与算力锁步**：均自 `checkpoints/epoch16_ab_reward_arm0_ctrl/latest_unified.pt`（step `3605`）在 WSL2 跑满 `300` 步至 step `3905`（`seed=1042`, `skip_nf=0`, 决策数 `Arm A0 3,811,105` vs `Arm A1 3,803,575`）；`Arm A1` 启用 `pub_macro_target="true_terminal"`（不自举无折扣真实胜负 MC 回报 `pub_ret`）+ `vpub_rel_dv_eps=0.20`（经 `combat_bench_a10` 离线扫描选定）。
  - **`N=600`（`[600:1200]`）零选择偏置主判据（A10 `keys=0`, 对齐 `IS-Tree(32) 4/0.02/0.98/True`）**：
    - `Start (Arm 0 step 3605)`：`PURE 38.882±0.496 (Win 27.33%)` / `IS-Tree(32) 40.847±0.476 (Act1 94.67%, Act2 59.00%, Win 34.83%)`（`Macro within_act_tau=0.5676`）。
    - **`Arm A0 (Control step 3905)`**：`PURE 39.143±0.500 (Win 27.00%)` / **`IS-Tree(32) 41.425±0.471 (Act1 95.00%, Act2 62.33%, Win 37.17%)`**（`Macro within_act_tau=0.5801`, `Combat S-P=+1.48±0.577 HP`, 新 A10 最高离线基线）。
    - `Arm A1 (Route A step 3905)`：`PURE 39.572±0.482 (Act1 93.17%, Act2 53.50%, Win 29.83%)` / `IS-Tree(32) 40.757±0.464 (Act1 94.67%, Act2 57.33%, Win 33.17%)`（`Combat IS-Tree 17.39 HP`, `Macro within_act_tau=0.4695`, `v_pub_by_act=(0.210, 0.218, 0.557)`）。
    - **主对比 `Arm A1 − Arm A0`**：`PURE +0.428±0.531 (z=+0.807, p=0.4198)`；`IS-Tree(32) dFloor=-0.668±0.489 (z=-1.368, p=0.1713, W/L/T=165/187/248)`、`Act2 -5.00pp (b/c=71/101, McNemar p=0.0267)`、`Win -4.00pp (b/c=71/95, p=0.0739)`。虽无 Act 1 失血且 `PURE` 更优，但纯无自举 0/1 MC 目标推高 `v_pub_macro` 方差并损伤树搜索叶子排序（`within_act_tau 0.5801→0.4695`），**暂不晋升纯 MC `V_pub`，晋升 `Arm A0`（step `3905`）为新基线**；`eval_seeds_1200` 两半已全部用尽。

- 生成：`.venv/Scripts/python.exe scripts/make_gate_seeds.py --n 1200 --master 20261101 --out data/eval_seeds_1200.json`；`--check` 可重算验证。

### 2.5 Epoch 16 Route A Level 1.5 受控双臂预注册与评测（`data/eval_seeds_600_e16_routeA15.json`, 2026-12-07）

- 生成：`.venv/Scripts/python.exe scripts/make_gate_seeds.py --n 600 --master 20261207 --out data/eval_seeds_600_e16_routeA15.json`（`--check` 验证 600 种子、`master=20261207`）。
- 预注册对比：统一起点 `checkpoints/epoch16_ab_routeA_ctrl/latest_unified.pt`（step `3905`），WSL2 顺序 300 步续训（`step 3906..4205`, `seed=1042`），主对比 `Arm B1`（`configs/recipes/epoch16_ab_routeA15_truevpub.json`: `ema_net` 自举 `TD(λ)` `0.95` + `MacroVine` CRN `true_pair_out` + `101` 桶最大熵指数先验 + `--pub-macro-head-lr-mult 10.0` + 加法 `vpub_rel_dv_eps=0.0`）vs `Arm B0`（`configs/recipes/epoch16_ab_routeA15_ctrl.json`: 同起点同架构控制臂）；固定 `A10, keys=0, IS-Tree(32), --vpub-rel-dv-eps 0.0` 同面板同口径评测（另附 `Start` 及 `eval_component_benches.py`）。
- Gate 1（50 步 WSL2 诊断）：v1 因高斯先验悬崖失败（`hl_loss=25.5->10.0, mc_r2=-0.0849`）；[`b4b5e68`](file:///c:/made_in_AI/slay/slay_next/models/v1/compat.py) 修复后 v2 通过（`skip_nf=0, peak_vram_gb=2.985, hl_loss=9.8747->8.1527, pairs=94.83/step, ema_vmacro_r2=0.4484, ema_vmacro_mc_r2=0.11227, eval=38.58`）。
- **Gate 2 结果（已花 2026-12-07, `N=600`）**：
  - `Start`：`PURE 39.238±0.518 (Act1 91.50%, Act2 55.33%, Win 31.00% [186])` / `IS-Tree(32) 40.935±0.498 (Act1 93.17%, Act2 61.00%, Win 38.67% [232], Tree-Pure=+1.697±0.344 z=+4.931)`；`Macro Bench within_act_tau=0.5800`。
  - `Arm B0`：`PURE 39.432±0.513 (Act1 92.83%, Act2 56.00%, Win 32.33% [194])` / `IS-Tree(32) 41.158±0.492 (Act1 94.50%, Act2 62.17%, Win 38.67% [232], Tree-Pure=+1.727±0.341 z=+5.062)`；`Macro Bench within_act_tau=0.5305`。
  - `Arm B1`：`PURE 39.050±0.528 (Act1 90.83%, Act2 54.17%, Win 35.17% [211])` / `IS-Tree(32) 40.750±0.511 (Act1 92.50%, Act2 60.50%, Win 39.67% [238], Tree-Pure=+1.700±0.329 z=+5.160)`；`Macro Bench` **`within_act_tau=0.6257, v_pub_tau=0.6661, pair_acc=0.8379`**。
  - **配对对比 `Arm B1 − Arm B0`**：`PURE dFloor=-0.382±0.560 (z=-0.682, p=0.4954, Win +2.83pp p=0.2290)`、`IS-Tree(32) dFloor=-0.408±0.541 (z=-0.755, p=0.4502, W/L/T=174/183/243)`、`Act1 -2.00pp (b/c=21/33, p=0.1337)`、`Act2 -1.67pp (b/c=81/91, p=0.4927)`、`Win +1.00pp (b/c=96/90, p=0.7140)`；`B0 − Start IS-Tree +0.223±0.513 (z=+0.435, p=0.6636)`。`Arm B1` 显著改善 `V_pub` 排序/校准并取得最高通关率，但 Act 1 失利抵消后程优势，均层差在统计噪声带内，**暂不晋升 `Arm B1` 替代 A10 均层基线**；`eval_seeds_600_e16_routeA15.json` 已花完。
- 分辨率（sd≈11.7）：SE **≈0.34 层**，95% 半宽 **±0.66 层**；要分辨 +1.0 层需约 1075 个配对种子，1200 够用。
- 纪律：**仿真 A/B 一律用这块面板（或它的切片）配对 1200 局**。工具现在自己打印尺子：`[POWER] n=... se=... floors | 95% CI half-width ±... | a true 1.0-floor effect needs ~N seeds for 80% power`；`tools/compare_evals.py --power` 用同一个常数（`tests/test_eval_power.py` 断言两处不漂移）。
- 面板复用仍受 §1 约束：同一块面板上筛多个候选要 p<0.01 并预注册；一旦它被用来「挑冠军」，就作废、换新 master。
