# 部署、新基线、Recall 阶梯（2026-10-29 执行计划）

> 本文件是**执行计划**，不是结论。数字随实测回填；口径铁律见 docs/STATE.md §2
> （训练 5 sims / 评测固定 80-150-200 / 实机 2x25，三者禁止相减）。

## 0. 为什么现在必须先做这一步

今天之前仓库里有三个"真相不一致"，其中两个已修（身份守卫 927d87e、构建期宽度门 cb30be1 /
buildinfo 生成化 38d8c81），但它们把一件更硬的事暴露出来：

| 事实 | 值 | 来源 |
| --- | --- | --- |
| 盘上实机 jar | `coevolve-20k-step8192-act4` / `fidelity36-act4-heart-epoch2` / ai `315fcbcce0d8` | jar 内 buildinfo（mtime 2026-10-18 01:28） |
| 记录基线 42.98 层 | `coevolve-20k-step10240` / `fidelity30-scaling-powers` / ai `a533a4ab9306` | logs/gate_history |
| 树内引擎 | `fidelity39-boss-relic-epoch5` | rust_engine/src/lib.rs:22 |

三者是**三个不同的实验**。因此 "42.98 是基线" 这句话在今天只能当历史记录用：
它既不是盘上权重的成绩，也不是当前规则的仿真成绩。在重测出一个属于
（epoch5 规则 + 某个明确 sha 的权重）的新基线之前，任何 ladder PASS/FAIL 都是噪声。

## 1. 步骤 A：从 ep10 选出冠军（已完成的部分见 §4）

```
# 100 个固定种子（20261001 + 7i, i<100），与既有 30 种子 dump 是子集关系，可配对
.venv/Scripts/python.exe tools/eval_sim_search.py --mode search --games 100 \
    --macro-path scratch/ep10/latest_macro.pt --battle-path scratch/ep10/latest_battle.pt \
    --dump scratch/eval_ep10.json
.venv/Scripts/python.exe tools/compare_evals.py scratch/eval_ep9_100.json scratch/eval_ep10.json \
    --label-a ep9 --label-b ep10
```

判据：`mean_diff` 的 95% CI 排除 0 才算"变了"；否则按持平处理，**优先选更新、规则一致的那份**。

## 2. 步骤 B：部署（唯一合法路径 scripts/deploy_model.py）

```
.venv/Scripts/python.exe scripts/deploy_model.py --tag ep10-<score> \
    --ckpt scratch/ep10/latest_battle.pt --macro-ckpt scratch/ep10/latest_macro.pt
```

要点：
- export 的宽度从 state dict 推导（bf6d886 修好），macro=791 / critic=423 / ai=460，
  契约门在**打包前**断言（scripts/check_onnx_contract.py）。
- buildinfo 由 build_mod 第 2c 步从**即将打包的字节**生成：`build.tag` 来自 deploy，
  `sim.version` 永远是本 jar 的规则纪元，`ckpt.sim_version` 单独记录权重训练纪元。
- 部署后 deploy 第 4 步会核对 jar 内 sha 与 5 个实例可见性。
- **不要**用 build_mod.ps1 单独发布（它会 stamp 成 `local-build`，不是部署身份）。

## 3. 步骤 C：同种子实机门测（建立新基线）

```
.venv/Scripts/python.exe scripts/real_gate.py --dual --seeds data/gate_seeds_50.json 25 5 <tag> search
```

- `--seeds` 固定种子 + `--dual` 两次 25 局：既满足"两批取均值"的规约，又消掉种子方差。
- 首跑没有可比基线，输出会带 `[NOT COMPARABLE: ...]` 或直接无 baseline 行——**这就是新基线**，
  把它连同 `onnx_sha`/`macro_onnx_sha`/`sim_version` 三元组写回 `scripts/real_gate.py:112-115`。
- 分辨率：n=25 时层数 SE≈1.0、碎心 ±13.7pp；50 局合并后层数可分辨约 ±0.7。

## 4. 步骤 D：进入 Recall 阶梯（本轮训练的实际瓶颈）

ep10 的 [RUN-CUM] 实测 `recall 0/2222 campfire`：keys=3 把所有钥匙白送，Recall 机制**从未被训练**。
而在真实游戏里 emerald/sapphire/ruby 的采集率是 82% / 27% / **2%**（AGENTS §5），
所以不做这一步，实机永远进不了第四幕，心脏胜率再高也没用。

下一级配置（docs/plans/2026-10-18-deck-building-curriculum.md 的阶梯）：

```
--scaffold-keys 2 --scaffold-key-mode no-ruby --scaffold-key-rotate-prob 0.2
```

- `no-ruby` 把"缺红钥匙"钉死，Recall 样本量约为 rotate 的 3 倍。
- `rotate-prob 0.2` 保留 20% 的对称轮换，防止另外两个机制在长跑中衰减。
- 门槛按**机制自身**判（tools/run_ladder.py）：`campfire_steps>=150` 且
  `recall_takes/campfire_steps>=10%`；白送钥匙能把 Act-4 ratio 抬上去，所以 ratio 不能单独用。
- 每次换 rung 必须从上一级冠军**热启动**，并且评测口径固定为 `--mode search` 100 种子。

## 5. 仍未解决的（不在本计划的范围内）

模型容量与卡组表征（docs/plans/2026-10-29-model-capacity-and-deck-representation.md §11）：
32 维 deck_embed 对卡组云只保留 20% 的有效秩，critic 无法区分好卡组与坏卡组，
这是"心脏胜率 ~2%"的结构性原因。它需要一次**输入语义变更 + 新纪元 + 冷启动 A/B**，
不能和本计划的部署/基线混在一起做。

## 6. 执行记录（2026-10-29 晚，rung 1 = keys 2 / no-ruby）

起跑 `scratch/ep11_noruby`（从 `scratch/ep9_verify/latest_*` 热启动，`--resume` 读 ckpt-dir 里的 latest_*）：

```
.venv/Scripts/python.exe slay_next/training/train_coevolution.py --games 2500 --batch 64 --workers 12 \
  --mcts-sims 5 --eval-every 512 --ckpt-every 8 --ckpt-dir scratch/ep11_noruby --resume \
  --scaffold-keys 2 --scaffold-key-mode no-ruby --scaffold-key-rotate-prob 0.2 \
  --macro-hp-mode delta --macro-heart-potential 0 --champion-loadout relics
```

93 分钟跑完 3012 局（每局 2.5 秒，比 ep10 慢一倍，因为缺一把钥匙后跑法更长）。pooled 2045 局：

| 指标 | ep11 (keys=2) | ep10 (keys=3) |
|---|---|---|
| mean floor | 34.63 | 34.9-35.7 |
| Act-3 clear | 11.2% (230) | 12-15% |
| Act-4 reach | 175 (8.6%) | 220 (10.8%) |
| heart win | 0.68% (14) | 1.84% (8/435 批口径) |
| **recall taken** | **840/12878 = 6.5%** | 0/2222 = 0% |
| key taken (chest) | 95/183 = 52% | - |
| ruby key rate | 55% | 100%（白送）|

**判读（关键，改了下游计划）**：

- Recall 从 0 → 6.5%，机制确实学起来了（`campfire RECALL 4%`，[RUN] 里 recall 与 rest/smith 并列出现在动作分布里）。
- 但**没过 10% 的台阶门槛**，而且这不是收敛慢，是**奖励结构让 Recall 在这一级理性为负**：
  按 AGENTS §5 记的口径 `Recall EV = 0.073 + 3.0 * P(heart win)`，ep10 在 7.7% 碎心率时 EV=0.30 > 成本 0.25；
  ep11 只有 0.68% 碎心率 ⇒ EV = 0.073 + 3.0*0.0068 = **0.093 << 0.25**。少一把红钥匙把 3.0 的奖金几乎切断，
  模型只在该赌的时候赌（6.5%），这是**正确行为**，不是训练不足。
- ⇒ 台阶门槛必须改口径：要么 (a) 在 `--scaffold-keys 3` 上测 recall（那里 heart 1.84%，但白送钥匙会让 recall 无必要），
  要么 (b) 给 recall 一个显式的 shaping 奖励（一次 -0.25 的成本换 +0.25 的固定回扣），要么 (c) 接受 6.5% 并把判据改成
  「ruby key rate 上升」而不是 campfire 取率。**在改之前不要把 rung 2（keys=1）排上去**，那一级 EV 更负。

评测（`--mode search --search-prior off`，100 固定种子 `20261001+7i`，12 workers，`scratch/eval_ep11_100.json`）：

- ep11 **36.00** 层 vs ep9 **36.27** 层：配对差 **-0.27 +- 0.54**（t=-0.50，95% CI [-1.32, +0.78]，7 胜 / 6 负 / **87 平**），
  funnel act3 14 vs 13、act4 4 vs 2、heart 0 vs 0、mean hp 5.1 vs 5.5。⇒ **楼层完全没变**，训练买到的是 Recall 机制而不是楼层。
**对上面「Recall 学起来了」的更正（同轮自我审计，重要）**：ep11 这一跑**没有**加 `--reset-campfire-action-bias recall`（该参数默认 `""`，见 `train_coevolution.py:4953`），也就是说网络里那根「营地动作 2 一文不值」的陈旧常数偏置（实测 Recall 得分 **-35.9**，见 `reset_campfire_action_bias` 的 docstring）**还在**。营地 ε=0.30（`train_coevolution.py:2809`，仅在 Recall 可用时抬到 0.30）均匀撒在 7 个选项上 = **4.3% 地板**，再加上 70% 贪心（贪心几乎不选 Recall，因为偏置 -35）⇒ 实测 6.5%（末期批次 4%）**与「纯 ε 采样」同量级**。所以准确说法是：**Recall 被执行了 6.5%，其中绝大部分是探索注入，不能据此宣称策略学会了 Recall**；要判「学会」，必须先 `--reset-campfire-action-bias recall`（live net 与 EMA shadow 同时清零那一列）再跑，并把取率与 ε 地板一起报。

- 训练内部的 caliber 40.93 / sealed 40.60 是**先验开**口径（训练进程不设 `STSAI_SEARCH_PRIOR`），与 device 的 prior-off 不可相减。
- `[GATE 2 PAIRED]` 100 密封种子 +1.48 +- 0.97，下界 -0.11 ⇒ REJECT（冠军未换，`best_score` 仍 40.43）。

部署 `ep11-rung1`（`ai f9d1c4cf2397` / `macro d71d459cc4a1` / `critic b6a1c31b8d4e`，SMOKE value 36.18），
实机门测走 `--dual`（GATE RULE 2 会拒绝没有同权重 pure 对照的 search 批）。

实机双档门测（2026-10-29 19:23–20:41，`.venv/Scripts/python.exe scripts/real_gate.py --dual --seeds data/gate_seeds_50.json 50 5 ep11-rung1`，两臂各 25 局、同一批前 25 个固定种子，日志 `scratch/gate_ep11_dual.log`）：

| 臂 | avg floor | sd | Act-1 clear | 通关 | max |
|---|---|---|---|---|---|
| search（默认，先验 0） | **35.60** | 12.87 | 84% | 2/25 | 51 |
| pure 对照 | **22.96** | 11.50 | 56% | 0/25 | 50 |

- **配对差（24 个共同种子）= +12.92 ± 2.41 层（t=5.36，95% CI [+8.19, +17.64]，19 胜 / 0 负 / 5 平）** ⇒ 搜索在实机上是真增益（这一轮唯一的大杠杆），不是仿真幻觉。
- 换 jar 的边际收益很小：同 25 个种子对 `ep9-43-noprior` 是 search **+1.52**（34.08→35.60）、pure **+2.2**（20.76→22.96）⇒ rung 1 的训练几乎全花在「机制」上，楼层靠搜索。
- 判决行仍是 `[NOT COMPARABLE: a different model is deployed]`（基线 35.18 是 ep9-43 的 jar），`[STAT]` 同时打印 `verdict_stat`。

**工具事故与修复（同轮）**：这批两臂跑完、在 `append_history` 之前，`run_dual` 的 T3 seed-parity 断言抛了
`AssertionError: [GATE] Paired seeds mismatch between dual arms! ... Symmetric difference: ['-2635145494376840560', '1881089404']`
—— 两个客户端各带回一个不在任务表里的种子（续档/重启各一条），25 vs 25 只差 2 条，却让 50 局成绩一条都没入档。
修法：`seed_parity()` 把漂移**记录**进两条 entry 的 `seed_parity`（n_search/n_pure/n_common/search_only/pure_only），
配对统计只用交集（`compute_paired_stats` 本来就按 seed 取交集），**只有交集为空才 raise**；两条 entry 已按日志重建入库
（`pair_id=recovered11a`，带 `recovered_from` 说明来源是日志而非一次正常写入）。回归测试 `tests/test_gate_seed_parity.py`。
## 7. 搜索预算弹性：实测否定（2026-10-29 21:00）

先验关掉之后，实机 search 的动作完全由 MCTS + 引擎 rollout 启发式决定（`mcts.rs` 的 `rollout_to_outcome` / `greedy_pick`），
战斗网在 search 模式下不参与决策，所以「加算力」成了唯一不依赖训练的可疑杠杆。用 `tools/eval_search_scale.py`
（`STSAI_SEARCH_PRIOR=0`，ep11 权重，仿真 100 固定种子按 seed 配对，日志 `scratch/scale_ep11_100.log`）实测：

| scale | avg floor | Act-3 clear | boss win | elite win | 配对差 vs 1 |
|---|---|---|---|---|---|
| 1.0（默认） | 36.00 | 14/100 | 144/204 = 71% | 138/153 = 90% | - |
| 2.0 | 37.18 | 20/100 | 154/215 = 72% | 140/151 = 93% | **+1.18 ± 1.30**（t=0.91）|
| 4.0（仅 30 局预筛） | 31.73 | 2/30 | 65% | 89% | -3.40 ± 2.36 |

- 100 局的 2x 预算只买到 **+1.18 层、SE 1.30**（噪声内）；4x 在 30 局预筛里甚至是负的（-3.40 ± 2.36）。
- 与早前决策级 A/B 一致：同一批 214 条真实决策上，80 / 200 / 400 / 1200 sims 的同动作率 86.0% / 84.1% / 85.0%，
  叶值均值 1.5408 -> 1.5573（+1%），延迟 p50 6.03 -> 76.93 ms。**加预算买不到质量**，不值得在实机上翻倍延迟。
- ⇒ 剩余杠杆只有宏观策略（卡奖/遗物/路线）本身，也就是训练；仿真 100 种子 2.5 分钟可筛，够便宜。

## 8. 执行记录（2026-10-29 夜，ep12 = 修好估计器再接 rung 2）

rung 1 买到的是机制不是楼层（§6），而它的训练遥测暴露了另一件事：宏 actor 每 64 局批**只有 1 次优化器步**，
损失还是 β 混合行为策略的朴素梯度。ep12 就是把这台机器修好再跑：

```
cp scratch/ep11_noruby/latest_{macro,battle}.pt scratch/ep12/
.venv/Scripts/python.exe slay_next/training/train_coevolution.py --games 3000 --batch 64 --workers 12 \
  --mcts-sims 5 --eval-every 512 --ckpt-every 8 --ckpt-dir scratch/ep12 --resume \
  --scaffold-keys 2 --scaffold-key-mode no-ruby --scaffold-key-rotate-prob 0.2 \
  --macro-hp-mode delta --macro-heart-potential 0 --champion-loadout relics \
  --macro-is-ratio --macro-epochs 4 --reset-campfire-action-bias recall
```

- **`--macro-is-ratio --macro-epochs 4` 第一次真的跑起来**。IS 代理健康：`IS ratio: mean 0.993 [0.000,4.446] clip 6.9%`，
  即行为分布与评分分布几乎重合、裁剪只咬 6.9%。宏 actor 每批从 1 步升到 4 步（满负荷每批 macro 11.4s，battle 25.5s）。
- **`--reset-campfire-action-bias recall` 清掉了 -35.9 的陈旧偏置**（live net + EMA shadow 一起清），
  但 Recall 取率仍只有 **544/7720 = 7.0%**（ε 地板 4.3%）⇒ 上一轮的判断被独立复现：**在 keys=2 的奖励结构下 Recall 理性为负**，
  不是偏置也不是训练不足。
- **训练口径遥测（pooled 1276 局，`scratch/train_ep12.log`）**：mean floor 33.53、Act-3 clear 9.4%、
  **heart win 17/1276 = 1.33%（ep11 同口径 0.68%，翻倍）**、拿牌率 14859/20433 = 73%、chest key 51/114 = 45%、
  relic picks PhilosophersStone 204 / SlaversCollar 203 / Sozu 186 + Ectoplasm 183（22% 仍是老毛病）。
- **仿真 100 固定种子、prior off 四方对照**（同引擎、同种子、`tools/compare_evals.py` 配对）：

| 权重 | avg floor | Act-3 clear | Act-4 reach | mean hp |
|---|---|---|---|---|
| `scratch/ep12/latest_*` | **37.35** | 17/100 | 3 | 5.5 |
| `checkpoints/coevolution/best_*`（冠军） | 36.48 | 14/100 | 2 | 5.8 |
| `scratch/ep11_noruby/latest_*` | 36.00 | 14/100 | 4 | 5.1 |
| `scratch/ep9_verify/latest_*` | 36.27 | 14/100 | 4 | 5.5 |

  配对差：ep12 − ep11 = **+1.35 ± 0.85（t=1.59，95% CI [−0.32,+3.02]）**，ep12 − 冠军 = **+0.87 ± 0.81（t=1.07）**。
  方向一致、每次都比对手好一点，但 100 种子的配对分辨率约 1.7 层 ⇒ **只能算「没退步且有微弱正信号」，不能算改进**。
  要判定 +1.3 层需要约 250 个配对种子。
- **崩溃与修复（提交 34a918a）**：step 4612 的 `mb_loss.backward()` 触发
  `Loss.cu:106 Assertion input_val >= zero && input_val <= one failed`。事后检查权重：**0 个非有限张量、max |w| 11.9**
  ⇒ 毒在批量数据不在模型。新增 `sanitize_battle_arrays()` 把非有限 obs/mask/targets 置 0、把 BCE 目标夹到 [0,1]，
  并打印 `[BATTLE-DATA][WARN]`（字段 / 计数 / 峰值有限值），BCE 的入参与目标也加固了；`tests/test_battle_data_sanitize.py` 6 条。
  **教训**：这类 CUDA 断言只报 kernel 不报样本，多小时的训练不该被一条数据杀掉。
- **部署**：`scripts/deploy_model.py --tag ep12-is4 --ckpt scratch/ep12/latest_battle.pt --macro-ckpt scratch/ep12/latest_macro.pt`
  → ai `88d8ba3c13ef` / macro `b36abb43302a` / critic `974df191c42a`，`sim.version=fidelity39-boss-relic-epoch5`，
  SMOKE value 40.52，deploy_history 第 139 条。权重是 **ep12 latest**（37.35）而不是冠军（36.48），因为 device 口径的就是它。

### 8.1 顺手修掉「冠军永远不换人」（`gate2_decision`）

ep10/ep11/ep12 三轮的 `[GATE 2 PAIRED]` 全部是 REJECT，把每一轮的数字排出来就看得出问题不在候选：

| 轮次 | 配对差 | SE | 单侧 95% 下界 | 判决 |
|---|---|---|---|---|
| ep10 ×6 | −0.61 … −2.14 | 0.87–1.10 | 全为负 | REJECT |
| ep11 | **+1.48** | 0.97 | **−0.11** | REJECT（差 0.11 层）|
| ep12 | −2.03 | 1.16 | −3.95 | REJECT |

原判据是「证明更好」：`(mean diff − 1.645·SE) > 0`。配对差 sd ≈ 9–12 层、n=100 ⇒ SE ≈ 1.0 层，
**一个真实 +1.5 层的改进只有约 40% 的机会过关**。于是冠军从 ep11 起就没再变过，而 latest 一直在动；
任何「直接导出冠军」的流水线会永远部署一轮之前的策略（这正是本仓库部署血统曾落后三纪元的同型问题）。

改成**非劣检验**：`(mean diff − 1.645·SE) > −0.5` 即通过（候选人不能被证明「更差超过半层」），
外加一条**绝对护栏** `avg_sealed >= best_sealed_floor − 0.5` —— 否则连续晋升会沿着 0.5 的余量一路随机游走下沉。
`GATE2_INFERIORITY_MARGIN = 0.5`，判定逻辑抽成纯函数 `gate2_decision()`，`tests/test_gate2_non_inferiority.py` 7 条钉住：
ep11 那种 +1.48/SE 0.97 现在会 PASS，ep12 那种 −2.03 仍然 REJECT。

### 8.2 实机双档门测（`ep12-is4`，2026-10-29 22:47–23:11）

`.venv/Scripts/python.exe scripts/real_gate.py --dual --seeds data/gate_seeds_50.json 50 5 ep12-is4`，两臂各 25 局、同一批前 25 个固定种子：

| 臂 | 平均层 | sd | Boss reach | Act-1 clear | Act-2 reach/clear | 通关 | p10/p50/p90 |
|---|---|---|---|---|---|---|---|
| search | **36.48** | 12.75 | 96% | 84.0% | 76% / 48.0% | 1/25 | 16/33/50 |
| pure | **22.92** | 11.90 | 80% | 52.0% | 28% / 12.0% | 0/25 | 10/19/33 |

`[PAIRED] n=24 mean diff +13.88±13.65 floors (SE 2.79) z=+4.98 (p=0.0000) | act_score diff +0.75` ⇒
**13.56 层来自搜索，22.92 层是策略本身**。判决行 `VERDICT: PASS (+ new best, baseline candidate) [NOT COMPARABLE: a different model is deployed]`。

与 ep11-rung1 同 25 种子对照（这是本轮唯一有意义的比较）：search **35.60 → 36.48**（+0.88，噪声内）、pure **22.96 → 22.92**（−0.04，持平）、search−pure **+12.92 → +13.88**。

三个工程事实被这一跑验证：

1. `--macro-is-ratio` + `--macro-epochs 4` 第一次上实机，IS 遥测健康（`mean 0.993 [0.000,4.446] clip 6.9%`）；
2. `seed_parity()` 第一次自动生效 —— 两臂各漂一个种子（`search-only ['7596443836131331439']` / `pure-only ['1881089404']`），
   配对自动退到 24 个共同种子，50 局成绩**照常入库**（history 102 条，`pair_id=1c6705e00f75`），不再重演 19:23 那次「两臂跑完却一条没进档」；
3. 绝对判决不再是唯一判据：`[STAT] delta +1.30 floors | SE 2.55 -> z +0.51` 与三行身份警告同时存在，护栏不参与结论。

### 8.3 又一次 3000 局没买到楼层 —— 这意味着什么

ep11（2500 局）与 ep12（约 4600 局、含估计器两项修复）在**同一批实机种子上**的 pure 臂是 22.96 / 22.92，
search 臂是 35.60 / 36.48（+0.88，配对 sd 12 层、n=24 ⇒ 噪声）。
结合 §7（预算弹性）、决策级 A/B（80→1200 sims 同动作率 86%/84%/85%）与先验实验（~~先验开 = 18.67，关 = 34+~~
——更正 2026-10-30：18.67 是 `history[94]` 的 **n=3** 残批；同面板 50 局重测是 prior-on **36.62** vs prior-off
**34.68**，配对 +1.53±1.72，先验已默认开，见 `2026-10-29-search-prior-is-poison.md` §7），
ladder 这条线自 ep9-43 之后的收益是 **0±1 层**。这不是「训练没生效」，而是**训练的对象在设备上不是决策者**：

- 设备 search 模式下，每步动作由 **MCTS + Rust rollout 启发式**（`mcts.rs:519 rollout_to_outcome` / `:680 greedy_pick`）投票决定，
  战斗网只提供 prior（已关闭）—— 战斗网 1500 万参数在设备上**不参与决策**；
- 战斗网影响的只有 pure 臂（22.9 层），而 pure 不是部署形态；
- 于是设备楼层 ≈ 宏观策略（路线/卡奖/遗物/营地）+ **固定的 rollout 启发式**。

⇒ 后面的杠杆只有两条，且都不在「再训 3000 局」上：
(a) 把网络真正接进设备搜索（叶值或降温先验），让 1500 万参数参与决策；
(b) 提升 rollout 启发式本身（它就是设备上的「飞行员」）。两条都要先仿真筛选（100 种子 ≈ 2.5 分钟/臂）。
