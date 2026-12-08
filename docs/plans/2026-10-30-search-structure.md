# 搜索结构：同一套权重，flat 比 tree 多 8 层（2026-10-30）

> 一句话（2026-10-30 晚更正）：仿真里 flat 比 tree 多 8.06 ± 1.35 层，但**搬到实机后这个差消失了**（同面板 25 局配对 −1.00 ± 2.03）。所以结论不是「flat 是杠杆」，而是「**仿真的 flat 臂比实机乐观约 6 层**，在查清原因之前任何 flat 的仿真数字都不能当成实机收益」。本文件记录证据、移植、门测结果与这个仪器差异。

## 1. 起点：搜索预算买不到楼层，那什么能买到

`tools/eval_search_scale.py --games 40 --scales 1,2,4`（ep12 权重，种子 20261001+7i）：

| 预算 | 楼层 | 相对 1x |
|---|---|---|
| 1x | 40.85 | — |
| 2x | 42.35 | +1.50 ± 1.83 |
| 4x | 38.52 | −2.33 ± 1.87 |

⇒ 加 sims 不单调，4x 反而更差（与 STATE 2026-10-29 的结论一致）。同时注意：这 40 个种子给 40.85，而 `data/confirm_seeds_100.json` 只给 34.61 ⇒ **种子集效应可达 6 层**，跨种子集不可相减。

## 2. 四格矩阵：仪器比预算值 8 层

同权重、同 100 个 `data/confirm_seeds_100.json` 种子、`--mode search`（设备同档调度 80/150/200，`--sims` 在 search 模式本来就被忽略）、12 workers：

| 权重 | tree（PUCT + 3-det 鲁棒投票） | flat（每根动作均分 rollout，取均值） | 差 |
|---|---|---|---|
| `scratch/long1/best_*`（2026-10-21 冠军，当年 caliber 43.57 / sealed 44.02 / confirm 45.51） | 34.91 | 40.80 | +5.89 |
| `scratch/ep12/latest_*`（2026-10-30 部署中的权重） | 34.61 | **42.67** | **+8.06** |

配对检验（`tools/compare_evals.py scratch/eval_ep12_flat_100.json scratch/eval_ep12_rollout_100.json --mcnemar`）：

- paired diff **+8.06 ± 1.35**（t=5.98，95% CI [+5.42, +10.70]），逐种子 a 优 55 / b 优 13 / 平 32；
- funnel：act3 clear **30 vs 13**（McNemar p=0.0005）、act4 reach 9 vs 2（p=0.0156）、heart win 2 vs 0（p=0.5）、mean hp 13.9 vs 7.4；
- `verdict: a is better`。

两条推论：

1. **历史数字的口径与今天不是同一把尺子**：同一批 10-21 老权重今天用 tree 只有 34.91，当年 flat 口径报 45.51。（更正：不能因此说「退步的是仪器」。当年 flat 仿真 45.51 与同期实机随机种子口径 42.98 是接近的；今天同样两把尺子（flat 42.67 / 实机 36.40）差 6.3 层 —— 分歧**在扩大**，见 §8.2。谁退步了仍要一次同权重、同面板、同仪器的实机测量才能定。）
2. **epoch5 确实伤到了老冠军**：老权重的 flat 从 45.51（epoch4 时代）掉到 40.80（epoch5），约 −4.7 层；而新权重（ep12）在 flat 下 42.67。

## 3. flat 与 tree 的差别不是 horizon

tree 的 rollout 本来就是 `MAX_ROLLOUT_TURNS=25` / `MAX_ROLLOUT_STEPS=200`（`mcts.rs:25-26`），所以不是「flat 看得更远」。差别在**预算形状**：

- **tree**：`RustMCTS::search_with_outcome` 建 PUCT 树，根动作的访问计数决定分布；3 个 determinization 后用 `robust_score = mean_p − lambda_risk·std_p`（有未挡伤害 0.40，否则 0.15）投票。
- **flat**：`mcts::rollout_leaves` 把 n_sims 均匀轮转分给每个根动作（`let a = valid[sim % valid.len()]`），每个 rollout 贪心打到真终局，取每动作的**均值**。

⇒ 树在大分支因子下把预算摊薄到深层节点，而心战/精英战真正需要的恰好是「每个候选动作各打几局、直接比终局」。

## 4. 搬到实机（本次改造）

实机的搜索入口是 JNI（`slay_next/rust_engine/src/jni_bridge.rs` 的 `search_sync_state`），不是 Python 的 `search_value`，所以 flat 必须重新实现一遍：

- **Rust**：新增 `search_sync_state_flat(state, simulations)`（num_dets=3、每 det `Game::from_sync_state(state, d)`、`rollout_leaves(&game, sims, 25, 200, seed, true)`、`terminal.unwrap_or(0.0)` 按 `VALUE_CLIP=(-2,3)` 夹取后求均值、平局先看样本数再看动作 id）与 `run_native_search_flat`（返回与 tree 同形的 JSON，多一个 `"mode":"flat"`）。
- **JNI 导出**：`Java_com_stsai_SearchClient_nativeSearchFlat`。`tests/test_jni_exports.py` 的 `EXPECTED` 同步加一个符号（该测试同时校验 Rust 导出集与 Java `native` 声明集必须相等，否则实机是 UnsatisfiedLinkError）。
- **Java**：`SearchClient.nativeSearchFlat` + `FLAT_SEARCH` 开关（`-Dstsai.search.flat=1` 或环境变量 `STSAI_SEARCH_FLAT=1`，与门测已有的 `STSAI_SEARCH` / `STSAI_SEARCH_MODE` 同一条通道），默认关闭；加载时打印 `[STS-AI] SEARCH MODE: flat roll-out ...` / `puct tree (default)`，让日志自己证明跑的是哪一档。
- **退化输入**：无合法动作时不返回 `-inf`（非法 JSON），而是 `END_TURN` + 0.0。

成本：tree 每 det 跑 `sims` 次搜索，flat 每 det 跑 `sims` 次整场 rollout，**同一个数量级**，不需要为 flat 加时间预算。

## 5. 门测协议（实机唯一的证据）

同权重、同 jar、同种子面板，只换搜索结构：

- 面板：`data/gate_seeds_25_ep5b_h1.json`（offset 0）与 `..._h2.json`（offset 25）。tree 的两半**已经测过**：35.12 / 34.24（`coevolve-ep12-epoch5`，2026-10-30 15:14 与 16:46）。
- flat 用 `STSAI_SEARCH_FLAT=1 python scripts/real_gate.py 25 5 <tag> search --seeds <half> --calibrate`。必须 `--calibrate`：仪器换了，与 34.68 基线不可比。
- 配对：`python tools/compare_gate_batches.py --a <tree 索引> --b <flat 索引> --mcnemar`。该工具把 history 里的 `seed_runs` 转成 `eval_sim_search --dump` 的形状再交给 `tools/compare_evals.py`，所以配对 t 与 McNemar 只有一份实现。
- 判据：paired CI 排除 0 才算证据；单批 25 局的 SE ≈ 2.7 层，对 +8 层的预期足够（对 <2 层不够，那时要两批）。

## 6. 已知风险与不解之处

- 实机 flat 与仿真 flat 的差别：仿真 flat 的根状态来自训练环境，实机来自 `Game::from_sync_state` 的重建。两者的观测/动作已逐位对齐（JNI parity 测试），但 `from_sync_state` 对隐藏牌序的处理（d=0 用真实顺序、d>0 重排）与训练侧的 determinization 不完全同源。
- flat 在「有明确斩杀」的局面上会与 tree 一致偏好击杀（终局分更高），但在长局（心脏战）上均分预算可能不如树深挖。这一点只能由门测回答。
- 若实机 flat 掉层而仿真 flat 涨层，第一嫌疑是 `from_sync_state` 的 3-det 重排（实机 hidden-info 假设比训练侧更强），第二嫌疑是设备侧 `sims` 调度（80/150/200）与仿真调度不同名同义。

## 7. 复现命令

```bash
# 仿真四格（约 6 分钟 tree / 14 分钟 flat，100 局）
.venv/Scripts/python.exe tools/eval_sim_search.py --games 100 --mode search --workers 12 \
  --seeds-file data/confirm_seeds_100.json \
  --macro-path scratch/ep12/latest_macro.pt --battle-path scratch/ep12/latest_battle.pt \
  --dump scratch/eval_ep12_flat_100.json

# 实机 flat（单臂、半面板、校准）
STSAI_SEARCH_FLAT=1 .venv/Scripts/python.exe scripts/real_gate.py 25 5 \
  coevolve-ep12-epoch5-flatsearch-h1 search \
  --seeds data/gate_seeds_25_ep5b_h1.json --calibrate

# 配对
.venv/Scripts/python.exe tools/compare_gate_batches.py --list 8
.venv/Scripts/python.exe tools/compare_gate_batches.py --a 102 --b <flat 索引> --mcnemar
```

## 8. 结果回填：实机上差不存在（2026-10-30 18:43）

同 jar（`coevolve-ep12-epoch5-flat`，`onnx_sha 69749b010a81` / `macro 69af47037400`）、同 25 个种子面板 `data/gate_seeds_25_ep5b_h1.json`，只换搜索结构：

| 臂 | 楼层 | sd | Boss reach | Act-1 clear | Act-2 clear | 通关 | max |
|---|---|---|---|---|---|---|---|
| tree（`[102]`，15:14） | 35.12 | 13.84 | 92% | 88% | 40% | 8% | 51 |
| flat（`[107]`，18:43） | **36.40** | 12.68 | 96% | 88% | 44% | 4% | 51 |

配对（`tools/compare_gate_batches.py --a 102 --b 107 --mcnemar`，24 个共同种子）：**paired diff −1.00 ± 2.03 层**（95% CI [−4.98, +2.98]），逐种子 tree 优 6 / flat 优 6 / 平 12；funnel act3 clear 2 vs 1（p=1.0）、act4 reach 0 vs 0、heart 0 vs 0。⇒ **flat 在实机上与 tree 不可区分**（中心值甚至略差），而仿真预测的是 +8。墙钟 flat 119.5s/局，与 tree 同档。

判决按 `--calibrate` 入档（无前驱），并附一条对 `[STAT]` 的提醒：单批 SE≈2.5 层，CI 只能排除「+5 层以上」这样的巨幅收益，排除不了 +3 层；但既然仿真预测 +8、实测 −1，**该假设已被证伪，不值得再花一批面板去缩小 CI**。

### 8.1 为什么不是「horizon 摊平了差距」

复核过这个解释并排除：把 tree 臂显式跑成 `--horizon-turns 25 --horizon-steps 200`（`scratch/eval_ep12_rollout_h25200_100.log`）给出的仍是 **34.61**，与默认参数的 34.61 逐位相同 —— 因为 `--horizon-*` 只作用于 `leaf_decision`（`run_value` / `rollout_flat` 控制臂），而 tree 臂走的是 Rust `RustMCTS`，其 rollout 常量本来就是 25 回合 / 200 步（`mcts.rs:25-26`）。两臂在仿真里**都是深 playout**，所以 8 层差不是深度差。

### 8.2 真正的发现：仿真的 flat 臂比实机乐观约 6 层

| 结构 | 仿真（100 种子 `confirm_seeds_100`） | 实机（ep5b 面板 25 种子） |
|---|---|---|
| tree | 34.61 | 35.12 |
| flat | **42.67** | **36.40** |

tree 两把尺子吻合（差 0.5 层，且种子集不同），flat 两把尺子差 **6.3 层**。⇒ 这台仿真器对 tree 是可信的，对 flat 是乐观的。两个候选机制，都还没查：

1. **确定化来源不同**：实机 `Game::from_sync_state(state, d)` 从快照重建牌堆（d=0 用真实顺序，d>0 重排），仿真的 `b.clone()` 从训练环境内存里克隆。若两者对「未知牌」的建模不同，flat 的逐动作均值会把它放大（tree 有 PUCT 先验项压住）。
2. **flat 更会利用规则缝隙**：flat 的目标就是「打到真终局看谁赢」，所以任何伤害/死亡/药水判定与真游戏的小偏差，都会被它比 tree 更用力地利用；tree 的访问计数与 `lambda_risk` 惩罚会削弱这种利用。

规则：**在查清之前，flat 的仿真数字不能当成实机收益的证据**；反之 tree 的仿真数字可以（这一条今天两次都对上了）。

**2026-11-01 已查清，两个候选都错，答案是第三个**：仿真 playout 从 `Game::clone()` 出发，连 `game.rng`（未来重洗牌与怪物掷骰）一起复制；实机 `Game::from_sync_state` 每次重新播种。100 配对种子只改这一点：flat **42.44 → 34.35**（−8.09 ± 1.14，CI [−10.33,−5.85]），把抽牌顺序也洗掉只多 0.2 层 ⇒ 泄漏源是 rng。信息集对齐后 **flat 比 tree 差 4.81 ± 1.34 层**，所以 §7 的「+8.06 层」应读成「+8.09 层是信息集差异」。证据与命令见 `docs/plans/2026-11-01-flat-clairvoyance.md`；树侧同一 A/B（`STS_HIDDEN_INFO=reseed`）见该文 §3。

### 8.3 这一刀留下了什么

- 保留了实机的 flat 入口（`-Dstsai.search.flat=1` / `STSAI_SEARCH_FLAT=1`，默认 tree），因为它是**唯一能把「仿真器是否乐观」这个问题在实机上量出来的第二把尺子**，且已测：默认关闭、不影响部署行为。
- 保留 `tools/compare_gate_batches.py`：这是第一次能对两条实机批次做配对检验，今后每次「同面板两批」都能用它。
- 结论对主线的影响：**搜索结构与搜索预算都不是杠杆**（预算 1x/2x/4x 与 tree/flat 都测过了）。要涨楼层只能从**决策质量**（macro 卡组课程、Boss 遗物拣选、战斗先验）里找，而不是从搜索里找。
