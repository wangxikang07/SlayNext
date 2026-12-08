# 备忘：待办、下个纪元与踩坑清单（2026-10-29 夜）

> 触发：2026-10-29 23:38 停电，用户要求把未完成事项写成备忘录。
> 本文件是**执行清单**，不是分析报告；每条都带「为什么」和「怎么验」。
> 相关：`docs/STATE.md`（当前真相）、`docs/plans/2026-10-29-deploy-gate-and-recall-ladder.md`（阶梯与门测全表）、
> `docs/plans/2026-10-29-search-prior-is-poison.md`（先验毒杀搜索）、`docs/plans/2026-10-29-epoch5-curriculum-verdict.md`（口径错觉）、
> `docs/plans/2026-10-29-spire-mentor-teardown.md`（外部对照拆解）。
> **明天统一改造的完整清单在 §8（T1–T9 效果 / S1–S6 速度 / 批次表 / 不做清单）。**

---

## 0. 断电时刻的状态快照（下次开机先核对这一节）

| 项 | 值 |
|---|---|
| 分支 / HEAD | `fix/train-vs-real-parity` / `7c8cdbb`（`37d40a7` 叶子探针 + `7c8cdbb` 拆解文档），工作树干净 |
| 盘上部署 jar | `ep12-is4`：ai `88d8ba3c13ef` / macro `b36abb43302a` / critic `974df191c42a`，dims 460/791/423，sim `fidelity39-boss-relic-epoch5`，deploy_history 第 139 条 |
| 部署权重来源 | `scratch/ep12/latest_{battle,macro}.pt`（21:33 那份） |
| 最后一个训练检查点 | `scratch/ep12/latest_{battle,macro}.pt`，23:25，step ≈ 5572 / 目标 7612（ep13 续训被停电终止） |
| 实机双档门测（ep12-is4） | search **36.48** / pure **22.92**，配对 **+13.88 ± 13.65（SE 2.79, n=24, z=+4.98）** |
| 最后一次全量 pytest | **489 passed, 1 skipped**（之后只改过文档） |
| `scripts/precommit.py` 全量 | **今晚没跑**（占 CPU，建议找一次不赶时间的窗口跑完） |

---

## 1. P0：把评测尺子对齐设备（约 1 小时，纯代码+测试）

### 1.1 问题不是猜测，是实测

| 权重 | 先验**开**（训练内部 Gate 1/2 用的口径） | 先验**关**（设备默认口径） | 差 |
|---|---|---|---|
| 冠军 `checkpoints/coevolution/best_*` | **41.11** | 36.48 | **+4.63** |
| ep12 latest | 38.84 | 37.35 | +1.49 |
| ep9 latest（ep9_verify） | 41.05 | 36.27 | +4.78 |

先验在老权重上白送 4.6–4.8 层，在新权重上只白送 1.5 层（策略变平 ⇒ 先验不再峰值）。
因此记在检查点里的 `best_sealed_floor = 40.98` 是**先验开**测出来的虚高数，而设备跑的是**先验关**；
按设备口径 ep12（37.35）其实**优于冠军（36.48）**。Gate 2 一直在用一把偏向「先验峰值」的尺子筛「设备上谁更强」。

### 1.2 要做的事

1. `slay_next/training/train_coevolution.py` 新增 `--eval-search-prior {on,off}`，**默认 off**（跟设备默认一致）。
   - Windows 用 `spawn` 建池，**不能**靠池创建后改 `os.environ` 切换；必须把这个开关放进 eval 任务元组 / `ev` 字典，或在 worker 内针对该次 eval 设环境变量。
   - 参照现成机制：`caliber_needs_explicit_baseline()`（train_coevolution.py:4769）、`sealed_baseline_reset()`（:4800）已用 `eval_caliber_search_value` / `best_sealed_search_value` 做 provenance，照抄这一套加 `*_search_prior`。
2. 切换开关必须**自动作废旧基线**（与 `sim_version` 切换同型），否则新口径会拿旧口径的数当门槛。
3. 测试（新建 `tests/test_eval_search_prior.py`）：默认 off；显式 on 回到旧行为；provenance 变化时 `sealed_baseline_reset` 返回 reset 且 reason 提到 prior；源码锚点保证 `battle_search_decision` 仍尊重 `STSAI_SEARCH_PRIOR`（`tools/eval_sim_search.py` 依赖它）。
4. 落地后**重测一次 sealed 基线**（100 种子 ≈ 3 分钟），让冠军晋升链在新口径下运转。
5. 文档铁律：「跨口径 / 跨先验开关的数字不得放进同一张比较表」。
---

## 2. P0：续训（可随时做，但**别**再带那个 flag）

```
cd C:/made_in_AI/slay
.venv/Scripts/python.exe slay_next/training/train_coevolution.py --games 3000 --batch 64 --workers 12 ^
  --mcts-sims 5 --eval-every 512 --ckpt-every 8 --ckpt-dir scratch/ep12 --resume ^
  --scaffold-keys 2 --scaffold-key-mode no-ruby --scaffold-key-rotate-prob 0.2 ^
  --macro-hp-mode delta --macro-heart-potential 0 --champion-loadout relics ^
  --macro-is-ratio --macro-epochs 4 > scratch/train_ep14.log 2>&1
```

- **不要**再加 `--reset-campfire-action-bias recall`：`train_coevolution.py:5231-5238` 在 resume 载入**之后**清零 live net 与 EMA shadow 的 128 个权重，每次 resume 都会再清零一次，等于反复抹掉刚学到的营地偏好。它只在「第一次开新课」时用。
- 续训前先做第 1 节，否则 Gate 2 仍用先验开的尺子。
- 训练期间**不许**并行开实机门测（`mod/src/main/java/com/stsai/AIBattleController.java:761 timeoutMs = 1500` 会静默回退到策略，制造假 FAIL，2026-10-29 已被咬过一次）。

---

## 3. P1：真正的杠杆在「谁在做设备上的决策」

### 3.1 已量化的事实（不要再重复测量）

- 设备 `search` 模式下，动作 = MCTS 在 **Rust rollout 启发式**（`slay_next/rust_engine/src/mcts.rs:519 rollout_to_outcome` + `:680 greedy_pick`）上的投票；
- 战斗网（1500 万参数）只贡献 **prior**，而 prior 在设备上已关闭（`AIBattleController.java:738` 默认 `-Dstsai.search.prior=0`）；
- 预算饱和：80/200/400/1200 sims 同动作率 86%/84%/85%，叶值只涨 ~1%；实机 2× 预算 100 种子配对 **+1.18 ± 1.30**（噪声内）；
- 因此 ep9-43 之后所有训练收益是 **0 ± 1 层**（ep11 pure 22.96 → ep12 pure 22.92；search 35.60 → 36.48）。

### 3.2 两条可走的路（都先在仿真筛，100 种子 ≈ 2.5 分钟/臂）

**路 A：把网络接进设备搜索（叶值或降温先验）**

- 现成零件：`train_coevolution.py:3060 battle_search_decision` 的 `search_value ∈ {rollout, run_value, rollout_flat}`；`run_value` 走 `leaf_decision`（2 回合贪婪 playout + 3-det ISMCTS，每个叶子用 `RunValueNet` 打分），`rollout_flat` 是同结构的**控制臂**（用 Rust 手写终局分）。
- 第一件事：`--battle-search-value rollout_flat` vs `rollout` 的 100 种子 A/B（只换搜索结构，不换价值来源）。若 flat 结构不输，才值得谈把网络塞进设备。
- `RunValueNet` 标签有已知缺陷：**floor 55 的标签恒 0**，必须分段训练，否则会把「碎心=0」学成事实。
- 设备接线代价：JNI 搜索内部要能取叶值 ⇒ 要么 Rust 侧跑 ONNX（重），要么 Java 侧批量喂叶子状态（架构改动）。**先拿到仿真证据再谈工程**。

**路 B：提升 rollout 启发式本身**

- 它是设备上的「飞行员」，也是唯一无需重新训练就能改的东西。
- 第一件事：测「boss 战决策里 rollout 的胜率」。若 Act-2 boss 决策上几乎所有 rollout 都输（叶值 p50 Act-1 boss −0.27、Act-2 boss −1.76 已经暗示），搜索就只是在挑「最不坏的输法」，那么改 greedy_pick（格挡/斩杀顺序、药水时机、集火顺序）比调预算有意义。
- 改 `mcts.rs` 属**搜索启发式**变更，不改游戏规则；但会改变评测可比性 ⇒ 必须重测同种子基线，并在文档里写清「这是 searcher 变了，不是规则变了」。
---

## 4. P1：卡组/宏观层面仍未解的坑

1. **Boss 遗物仍偏爱永久伤害遗物**：ep12 早期 64 局里 Sozu 12 + Ectoplasm 8 = 20/91（22%）。不是编码 bug（descriptor 能区分 20 个候选），是信用分配（这些决策离楼层回报太远）。
2. **Recall 的 EV 当前为负**：`EV = 0.073 + 3.0·P(heart win)`；ep11 碎心 0.68% ⇒ EV 0.093 ≪ 成本 0.25 ⇒ `tools/run_ladder.py` 的 `MIN_RECALL_TAKE_RATE=0.10` 在 keys=2 上**不可达**。要么改判据（用 ruby key rate），要么给 Recall 一个显式 shaping 回扣；**在那之前不要排 rung 2（keys=1）**。
3. **卡奖可能静默丢弃**：`AIBattleController.java:1398-1412` 的 CARD 分支在 `r.cards` 为空时 `isDone/ignoreReward`。实机取率 73%（Claimed 35 / SKIPPED 13）与仿真 67% 同量级 ⇒ 不是主因，但**未定论**。
4. ~~**先验机制仍开放**：设备上 −15 层（18.67 → 34.08）~~ —— **已关闭（2026-10-30，提交 `1b00763`）**：18.67 是 `history[94]` 一条 **n=3** 的被打断批次（floors 16/24/16）。同 jar 同面板重测 50 局：prior-off **34.68** vs prior-on **36.62**，配对 **+1.53 ± 1.72**（优 18 / 平 18 / 劣 11，两半同号）。离线重放 40 条真实决策：prior 改写了 37.5% 的动作、自己的 top-1 命中 60% ⇒ 机制在，效果中性偏正。**部署默认已翻回 ON**；prior 不再是一个待办。
5. **Act-2 才是墙**：search 臂 Act-1 clear 84%、Act-2 clear 48%；死亡集中在 Automaton / Collector / Champ / Donu&Deca。任何新杠杆都应先看它是否抬高 Act-2 clear。

---

## 5. 下个纪元（epoch 6）要做什么 / 什么情况下才开

**触发条件（任一）**：

1. 路 A 落地（网络参与设备搜索，或搜索结构改变）；
2. 路 B 改动 `mcts.rs` 的 rollout/greedy 并经仿真验证有效；
3. 发现当前引擎规则与真实游戏不一致的实证（`tools/probe_snapshot_fidelity.py` 报出 >1e-4 的差异）。

**开纪元的固定动作（缺一不可）**：

- `slay_next/rust_engine/src/lib.rs` 的 `SIM_VERSION` 升到 `fidelity40-...`，Python 侧同步；
- 六副本同步：`.venv/Scripts/python.exe scripts/build_engine.py`（Rust 改过就不要 `--skip-build`）；
- 三端对拍：`tests/test_golden_parity.py`（460 维值断言，容差 1e-4）+ `tools/test_encoding_parity.py`（791 维宏编码 + 178 蓝钥匙位）+ `tools/probe_snapshot_fidelity.py`（快照重建）；
- 重测同种子基线：`scripts/real_gate.py --dual --seeds data/gate_seeds_50.json 50 5 <tag>`，结果写进 `docs/STATE.md` §3 与阶梯文档的执行记录；
- 训练侧 sealed/caliber 基线会因 `sim_version` 变化自动作废（`sealed_baseline_reset`），**不要**手工搬运旧数。

**注意**：搜索启发式改动**不改** `SIM_VERSION` 的语义（它是规则纪元），但会改变评测口径 ⇒ 文档里要分开记，并在同一次提交里给出「旧 searcher vs 新 searcher」的 100 种子配对结论。
---

## 6. 踩坑清单（每一条都真实发生过）

1. **部署会改签入资源**：`scripts/deploy_model.py` 把 `mod/src/main/resources/*.onnx` 换成部署权重，`tests/test_purge_priority_parity.py::test_macro_critic_onnx_parity` 随之变红。每次部署后用 `.venv/Scripts/python.exe scratch/_reexport_res.py` 从 `checkpoints/coevolution/best_*` 重导（ai 15,212,261 B `212bdef5ab0c0245` / macro 664,724 B `df4d20ecccdf7c0a` / critic 251,220 B `05d4523a641096a7`）。
2. **六副本同步会被孤儿 worker 锁住**：`WinError 32` 时先杀 `parent_pid=...` 的 multiprocessing 子进程，再 `scripts/build_engine.py --skip-build`。
3. **门测期间不许并行训练/评测**：CPU 争用 ⇒ 1500 ms 超时 ⇒ 静默回退策略 ⇒ 假 FAIL。
4. **口径不能相减**：训练 `[RUN]`（5 sims）/ 仿真评测（固定 80/150/200）/ 实机门测（2×25 两批），再加第四条 **先验开 vs 先验关**。
5. **`tools/eval_sim_search.py` 默认权重不是部署权重**：默认读 `checkpoints/coevolution/best_*`。要比部署或比最新，必须显式 `--macro-path ... --battle-path ...`；dump 里有 `macro_sha/battle_sha/search_prior`，`tools/compare_evals.py` 会打 `[WARN] provenance`。
6. **`BASELINE_FIXED_SEED` 只属于它记的那个 jar**（ep9-43-noprior，35.18/2×25）。换 jar 后判决行必然 `NOT COMPARABLE`，这是设计如此，有意义的只有 search−pure 配对差。
7. **噪声**：25 局 batch sd ≈ 13 层 ⇒ SE ≈ 2.6 层；100 种子仿真配对 SE ≈ 1.0 层 ⇒ 分辨率 1.7 层。小于这个量级的差别不要宣布胜利。
8. **工具链细节**：`ops_bash` 前台 120 s 死线（长任务 `run_in_background`）；PowerShell 必须 `powershell -NoProfile -Command`；`git commit -m` 里传换行会写成字面量（改用 `-F 文件`）；`tools.edit` 的 `old_string` 必须逐字符一致且编辑前先 `read`。
9. **`tools/run_report.py` 的 `CUM_RE` 依赖 `[RUN-CUM]` 行末位置**：往该行加字段要追加在末尾（2026-10-29 遗物直方图就是这么加的）。
10. **`GoldenParityRunner` 的输入必须是整条记录**：只传 `snap` 会漏掉 energy/relics/floors_to_boss，造成 10/460 维假差异。
11. **写 markdown 时**：JS 模板串里的 `\t` 会被当成 TAB（`\textbf` 事故）、反引号会让 `run_code` 解析失败；长文档用 `cat >> 文件 <<'EOF'` 分段写最稳。

---

## 7. 还没做的收尾

- [ ] 全量 `scripts/precommit.py` 跑一次（六道门：六副本哈希 / cargo test / pytest / javac 主源 / javac GoldenParityRunner / 实跑 runner）。
- [ ] ep13/ep14 日志（`scratch/train_ep13.log`）里 Gate 2 已按新非劣判据跑过一次 REJECT（sealed 38.84 vs champ 40.98，配对 −2.14 ± 1.36）—— 第 1 节修好口径后必须重测，结论可能翻转。
- [ ] `docs/plans/2026-10-29-deploy-gate-and-recall-ladder.md` §8.3 已写清「训练战斗网买到的是 β」；路 A/B 有结论后回填该节。
- [ ] 若重启训练，优先做第 1 节再续训（否则冠军晋升链仍用错尺子）。

---

## 8. 明天统一改造：从 spire-mentor 借来的「训练效果 + 训练速度」清单（2026-10-30）

> 来源：`spire-mentor-main`（杀戮尖塔 2 的 Rust 引擎 + PPO/MCTS，A10 约 30% 胜率）。
> 拆解见 `docs/plans/2026-10-29-spire-mentor-teardown.md`（§2 六条秘诀 / §7 根规则与叶子实测）。
> 本节是**执行清单**：每项都写「依据 / 改哪里 / 怎么验 / 预期 / 成本 / 风险」。明天按 §8.3 的批次顺序做。

### 8.0 先划清口径（读任何数字之前先读这节）

- 他们的胜率全部是「**仿真器内** + A10 + 4000/16000 sims/决策 + 400 局面板」：Ironclad 冠军 A10 30.0%（95% CI 25.7–34.7），A0 96.0%。
- 我们的 35–36 层是「**真实 Steam 客户端** + 先验关 + 80/200 sims + 25 局/批」。
- 两边**不可相减、不可互引**。可借的是机制与纪律，不是数字。
- 量级参考：他们一个战役 ≈ **14.4 万局**（960 局/迭代 × 150 迭代，采集 250/1000 sims）；我们每次 **3000 局**、采集 **5 sims**。
- 所以「他们 30% 而我们 8% 通关」主要不是算法差，而是**采集体量差一个数量级 + 叶子质量差一档**。明天的清单按这个判断排序。

### 8.1 训练效果（T1–T9，按明天能落地 + 预期收益排序）

#### T1 叶子：设备上唯一被证实的决策来源（最高优先）

**依据**：他们的 `rollout_net.rs` 模块注释原话大意——启发式 playout 每回合把牌打完，**长 Boss 战里几乎从不获胜 ⇒ 搜索拿不到胜利信号 ⇒ pilot 打得像这仗已经输了**（GH #777 human-bank audit）；换成学出来的 playout 后全流程 **+4.67pp**（1200 配对局，McNemar p=3.6e-4，A9 33.5→43.5%）。

**我们同型症状（已实测，见拆解文档 §7.2）**：act1 Boss 决策 rollout win **45.5% / death 54.5%**；Act-2 Slavers **win 0% / death 100%**（搜索在该战排序等于噪声）；act1 小怪 win **100%**、叶值饱和在 2.89（无判别力）。而设备 search 模式下动作**完全由 rollout 投票决定**（先验已关），所以这是唯一的设备杠杆。

**第一刀已执行并被测量否决（2026-10-30，见 `docs/plans/2026-10-30-leaf-attribution.md`）**：
- 三件事都实现了，但按位单独定价（`STS_GREEDY_LEAF` 位开关，默认 0）的结果是 act1 Boss
  rollout win：旧叶子 45.5%（逐位复现拆解文档），上毒/虚弱 46.2%（噪声内，且 act2 走廊
  84.3%→78.6%），**集火 36.1%（-9.4pp，真倒退）**，药水门 44.8%，三项全开 38.2%。
- 结论：**字典序重排到不了 70% 的门槛，三项都不留**，默认回到旧叶子；开关与单测保留，供
  下一次候选在同一批决策上定价（`leaf_refinements_are_off_by_default` 钉死默认 0）。
- 学到的机理：`kills` 层已经奖励「这一击真的杀掉」，在打不死的回合里集火最弱的怪只会浪费伤害
  并让最危险的那只多活一回合；药水门收紧在实战里几乎不触发（旧精英门很少生效）。

**第二刀的第一件事也做完了：兑换率的另一端被测量否决（2026-10-30 深夜，同文档 §6）**：
加了 `STS_GREEDY_LEAF` 位 8（只为止死付费，其余格挡一分不值）——方向与默认相反、把「用能量买血」
彻底关掉。结果 act1 BOSS win **47.9%**（默认 45.5%）、act2 hallway 83.5%（84.3%）、act2 BOSS 仍 0.0%。
**两端都在 46–48%** ⇒ 排序 + 兑换率这个空间测穿了，剩下的只有「学出来的 playout」。

**并且顺手找到了比叶子更硬的一阶杠杆（同文档 §7）**：同一个贪心 playout，从满血起打整场，
Act-2 Slavers 用**未升级**的真实 22 张卡组 **0.8%** 胜，用**全升级**的同一副牌 **80.0%** 胜；
Act-1 Hexaghost **0.0% → 95.8%**。⇒ 引擎没坏、叶子没死锁；**卡组升级度本身决定这场仗能不能赢**，
搜索在 Boss 房的悲观值大部分是在如实报告「这副牌赢不了」。因此训练器从 2026-10-30 起在 `[RUN]`
里报 `upg`（最终卡组里带 `+` 的牌数），先用它量「营地 smith 25% 到底换来了几张升级」，再决定要不要
为营地选择做受控对照。

**原来的验收标准（保留作为第二刀的门槛）**：
- `tools/probe_rollout_ends.py` 复测**同一批 450 条** p2 真实决策：act1 Boss win ≥ **70%**、Slavers death ≤ **80%**（现在是 100%）；
- `tools/eval_sim_search.py --mode search --search-prior off --games 100` 配对：**CI 排除 0 且 act2_clear 上升**（Act-2 才是墙：search 臂 act1 clear 84%、act2 clear 48%）。

**第二刀（要训练，排在第一刀之后）**：学出来的 playout 网。最小可行 = 他们的 `rollout_learn.py` 前两步，**不做 rl**：
- `gen`：用当前策略在仿真里打 N 局，在每个被搜索的决策记录「每合法动作的 playout 特征 + 根节点访问分布」。我们不重造 32×24 特征表，直接用现成 460 维 obs 的相关切片 + 动作 one-hot/代价，先跑通再说；
- `train`：factorized softmax 拟合访问分布，写 JSON 权重；
- 挂接：Rust 侧加载 JSON（照他们的 `STS2_ROLLOUT_NET` 机制：文件不存在就退回启发式，**加载失败必须大声报错**），`get_battle_mcts` 的 rollout 策略从 greedy 换成 net 打分；
- **验收**：同第一刀两道 + 100 种子配对 ≥ **+2 层**。达不到就不要进设备（我们预算只有 80–200 sims，学出来的 playout 必须显著更好才有意义）。

**不做**：神经叶值（他们的 `leaf-eval seam ~INERT`，0/5912 截断叶用到它；他们自己都放弃了）。

#### T2 评测尺子 + 检查点 provenance（= 本文件 §1，这里只补他们那条纪律）

- 每个 checkpoint 必须自带 provenance：`sim_version / search_prior / mcts_sims / pyd_md5 / git_sha / 数据局数`；任一字段变化**自动作废** sealed 基线（照 `sealed_baseline_reset` 的现成机制）。
- 他们的做法更硬：`champions.toml` 是部署冠军唯一真源，所有消费方从它派生，`sha256` 字段强制「ship 被 gate 扫过的那个 onnx」，并有 `just check-champions` 逐字节比对。我们的对应物是 `scripts/deploy_model.py` + `buildinfo.properties`（已是生成物），**不要再出现第二处手抄冠军表**。

#### T3 数据体积优先，不要盲目加 sims（iso-compute 纪律）

**依据**：他们同墙钟对比 250/1000 sims × 960 局 vs 1000/4000 × 256 局 = **+2.50pp**（2200 配对 cell，p=0.028）；而同体积高质量对照只 **+0.14pp**（p=0.93）⇒ 当前约束是**数据体积/梯度方差**，不是标签质量。他们的信条原话：**保持墙钟、乘局数，不要保持局数、省时间**。

**对我们的直接含义**：不要为了「更准的标签」把 `--mcts-sims` 从 5 提到 50——那会用 10 倍墙钟换更少的局数。
**但**先花 1 小时做一个 iso-compute 两臂，确认 5 sims 没有低到引入偏差：
- 臂 A：5 sims × 3000 局；臂 B：20 sims × 750 局（同墙钟）；两臂都从 `scratch/ep12/latest_*` 热启动，跑完各做 100 种子配对评测；
- **验收**：若 B 不优于 A ⇒ 锁死「体积优先」，把这句写进 `--mcts-sims` 的 help 与训练默认值注释。

#### T4 奖励：base 每决策都有定义 + 望远镜化塑形 + 单测断言恒等式

**他们的设计**：`r = Φ(s') − Φ(s)`，`Φ = base + shape`；`base = 0.5·floors/45 + 0.5·win`，**每个决策都有定义**（含终局；非胜利终局只按 base ⇒ 死得深严格优于死得浅），且**刻意不 clip 到 1.0**（Golden Compass 把下一幕换成 18 行，205 局里 8 局 floor 47 ⇒ clip 会在走得最远的 run 末尾造平台，恰好破坏「深死优于浅死」）。`γ=1` + 终端不塑形 ⇒ 望远镜化 ⇒ 最优策略不变（Ng/Harada/Russell 1999），并有单测断言该恒等式精确成立。

**他们给的一条理论洞见（写进我们的文档）**：若 critic 收敛到 `V(s) = m(s) − Φ(s)`，每个 TD 残差化简为 `m(s') − m(s)` ⇒ `A_λ` 在任意 λ 下与塑形系数无关 ⇒ **塑形只能通过 critic 失配起作用**。这解释了为什么我们 `--macro-hp-mode {level,delta,none}` 的差别可能很小。

**明天做（1–2 小时，纯测试+报表，风险低）**：
1. 新增单测：断言我们宏观 reward 的 telescope 性质（episode 总和 = `Φ(终) − Φ(初) + win_bonus·win`，容差 1e-6）；
2. `[REWARD]` 行加「hp 项占宏观回报比例」（曾实测 83.0%，floor 17.0%、碎心 0%）——这是判断目标配比的唯一在线指标；
3. 检查 floor 归一化是否 clip 到 1.0（不 clip 才符合他们的理由；若 clip 了，heart win 那条 runway 会被压平）。

#### T5 门禁统计：McNemar + 预注册 + 新面板

**他们的规矩**：晋升 iff pooled delta > 0 **且 McNemar exact p < 0.01** **且没有任何单层回归 > 5.0pp**；A/A 纯噪声 RMS **1.72pp**（1024 种子）；**每次 gate 换全新种子面板**，绝不在已花过的面板上跨网络比胜率（同一权重在两个面板 43.1% vs 47.2%，~2.9σ）；判据、面板、基线必须在 sweep 之前写进文档并**提交**（pre-registration）。

**我们现状**：`tools/compare_evals.py` 用配对 t 检验（楼层是连续量），但 `act3_clear / act4_reach / heart_win` 是二值，用 t 不合适。

**明天做**：
1. `tools/compare_evals.py` 加 `--mcnemar`：对二值 funnel 指标做 exact 双侧检验，报告 discordant 对数（a-only / b-only）与 p；楼层仍报配对 t；
2. 新增 `docs/gate-panel.md`：登记已花过的种子面板（哪个文件、多少种子、给谁用过），并规定「新 gate 必须用新面板」；`real_gate` 与 `eval_sim_search` 的默认面板从现在起分池；
3. **验收**：单测 4 条（全一致时 p=1、全向一侧时 p 极小、缺字段不乱、面板文档存在且被测试引用）。

#### T6 pre-flight：每个决策面是否**真的被呈现**（他们靠这条抓到 +15.7pp 的 bug）

**他们的故事**：22/22 个「未绑定」事件房只给 1 个动作 ⇒ 被当 single-option 自动解掉 ⇒ 策略从未见过事件 ⇒ 症状是 **`emb_event` 漂移恰好 0.000000**（五个冠军、3/71 行都读 0）；修复后事件决策从 1.22 → 6.66 次/局，**pooled +7.5pp / 单性格 +15.7pp**（p=1.1e-10）。

**我们极可能同型**：AGENTS.md 写「48 个全事件池与**安全宏观决策**」——如果事件由硬编码安全策略解，那模型从未学过事件，而事件是 Act-1/2 的主要资源来源之一。

**明天做两件（各 1 小时）**：
1. `dec_per_run` 表：训练前 64 局按决策类型统计次数（path / card_reward / campfire / shop / chest / boss_relic / **event** / potion / …），**任何类型 = 0 就 ABORT 并打印是哪一面**。他们有两套粒度（粗：path/card-pick/event/shop/rest/treasure；细：card-reward/card-remove/card-upgrade/card-transform/card-enchant/card-grant/card-smith/boss-relic/relic-reward），两者是 **overlay 不是 partition，不要相加**。
2. `tools/check_embedding_drift.py`：比较两个 checkpoint 每张 embedding 行的权重漂移中位数。判据：**全行均匀 = weight decay（不是学习）；只有被走到的行集中漂移 = 学到**。他们修复前 `emb_event` 恰好 0.000000、修复后 0.0676（48/71 行）；对照 `emb_relic` 0.069 / `emb_potion` 0.073；留一个从没被碰过的表做负对照（`emb_upg` 0.00000）。我们已有同族证据：`deck_embed` 有效秩 7.3 → **1.1–1.5 / 32**（见 `tools/probe_deck_representation.py`）。
3. **验收**：3 条单测（全零面被报出、正常面不被报、负对照恒 0）+ 在 ep11 vs ep12 上复现 deck_embed 塌缩。

#### T7 崩溃行不能当失败行

**依据**：他们实测把崩溃当失败会让 **+4.60pp 反转为 −8.31pp**（结论被翻转）。我们 ep12 崩过 BCE NaN（已修 `sanitize_battle_arrays`），但遥测里没有区分。
**明天做**（0.5 小时）：`[RUN]` 与 run record 加 `crashed` 字段；`tools/run_report.py` 与 `real_gate` 把 crashed 单列、不计入楼层均值，并在门上打印样本数（`n=25, crashed=0`）。

#### T8 旋钮纪律：一次一个 + 静默默认要变大声

**依据**：他们四旋钮同改（熵 2.5×、decay start、decay steps、epochs 2→4）跑了 44 小时 **−13.27pp**（p=4.6e-17）；`--lr-anneal-final` 默认 1.0 = **静默 OFF**（提前 return），漏掉丢 ~6pp（43.1→49.1%，p=4.3e-07）；`--init-ckpt`（只载权重、新优化器）与 `--resume-from-iter`（带优化器与 adv 统计）**不可互换**，隔离单超参必须用后者。

**我们的同型坑（已存在）**：`train_coevolution.py:6973-6978`，`--macro-epochs > 1` 若不配 `--macro-is-ratio` 会**静默退回 1**，只打一行 WARN。
**明天做**：改成 argparse 硬错误（消息写清为什么：多 epoch 重放必须有 IS 比率，否则是重复用同一批旧 logp）；顺手审计 `--champion-loadout / --scaffold-* / --macro-hp-mode` 组合里还有没有别的静默退化；最后打印一行 `[KNOBS] 非默认项...` 并写进 checkpoint（配合 T2）。
**验收**：3 条单测（单独传 macro-epochs → SystemExit 且消息含 `--macro-is-ratio`；正常组合通过；KNOBS 行含全部非默认值）。

#### T9 卡组表示（中期，排在 T1/T2 之后，不要与 T1 同批动）

**他们的表示**：卡组是**可置换的卡身份 embedding 袋**（token 序列里每张卡一枚），不是计数向量；观测是「1 state + 每张卡/遗物/药水/地图节点各一枚 + 每候选一枚」的 token 序列。**我们的是** 220 维计数向量 + `Linear(220, 32)`，实测学到的投影有效秩 **1.1–1.5 / 32**，而输入云只需 7.3 维 ⇒ 宽度不是瓶颈，塌缩才是。
**明天只做判据与脚手架**：给 `tools/probe_deck_representation.py` 加 `--max-rank-target`，并在训练里加每 N 批一行 `[DECK-RANK]`（复用同一函数），让塌缩变成可见指标；表示改造（deep-sets / 多头注意力 over card embeddings）单独立项，**必须带「有效秩朝 7.3 上升」的验收**。

### 8.2 训练速度（S1–S6）

#### S1 PGO + pin（最高性价比，明早第一个做）
**他们**：同一批 6 个 run，plain 5.02s → PGO **3.91s（+28%）**；整轮迭代 208s 里采集占 174s，所以这 28% 几乎全进训练速度。配套三件事：`build_info()['pgo']` 写进每个 checkpoint；worker 每迭代校验构建一致（不一致该批不训练）；把校验过的 wheel **pin** 进 `save/sts2_rs-pin/<sha16>/` 并以它重启（防训练中途重编或降级）。
**我们**：`slay_next/rust_engine/Cargo.toml` 的 `[profile.release]` 已是 `opt-level = 3 / lto = true / codegen-units = 1`（已核对），但**没有 PGO**。Windows MSVC 可用 `cargo-pgo`（llvm-pgo）或 `/GENPROFILE` + `/USEPROFILE` 两阶段。
**落地**：`scripts/build_engine.py` 加 `--pgo`：阶段一用 200 局真实 rollout 采集 `.profraw`，阶段二重建；`pyd_md5` 与 `pgo=1` 写进 buildinfo 与 checkpoint；构建后仍走六副本同步。
**验收**：同 64 局 rollout 墙钟 **−20% 以上**，且 100 种子评测结果**逐位相同**（决策不变 ⇒ 只是快了）。

**实测结论（2026-10-30 傍晚）：这台机器上做不到，原因是工具链不是网。** `llvm-tools-preview` 已经装好（`RUSTUP_DIST_SERVER=https://rsproxy.cn` 几秒完成，不需要 VPN）、`scripts/pgo_build.ps1` 五步也写好了，但插桩构建在编译完 20 个依赖之后死在 `error[E0463]: can't find crate for `profiler_builtins`` —— `-Cprofile-generate` 要从**目标** sysroot 里取 LLVM profiler 运行时，而宿主 `x86_64-pc-windows-gnu` 的 sysroot 里没有（`~/.rustup/toolchains/*/lib/rustlib/*/lib/libprofiler_builtins*.rlib` 只命中 msvc 那一份）。换 msvc 宿主同样走不通：`vswhere -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64` 返回空，本机没有 link.exe。脚本因此加了 preflight（sysroot 里找 profiler 运行时，找不到就打印原因并 `exit 2`），并且**不**在无提示的情况下产出一个与 plain 一模一样的二进制。要越过只能装 VS C++ 生成工具走 msvc，或上 nightly + `-Z build-std=std,panic_abort` 自己编运行时——两条都不划算，S1 关闭。

#### S2 target-cpu
**他们不加**（`opt-level 3, fat LTO, codegen-units 1, no target-cpu` —— 因为要分发到多台机器）。**我们只服务本机 Steam 客户端 + 本机 JNI dll**，可以试 `RUSTFLAGS=-C target-cpu=native`，量完再决定是否进默认。**风险**：换机器必须重建 pyd + dll，要写进 AGENTS.md 的六副本铁律旁边。

#### S3 搜索内层热点（真正的 8.5× 差距）
**数字**：我们 sim 级 **117–136 μs**、act1 Boss 单 rollout **60.5 μs**；他们 sim 级 **13.7 μs**（1000 sims = 13.7 ms）、单动作 **766 ns**（6520 指令、IPC 2.07）。动作级我们只慢约 2×，sim 级慢 8.5× ⇒ 差额一半在 rollout、一半在每次 sim 的 `Game::clone()`。
**第一刀**：`mcts.rs:723` 的 `greedy_pick` 里**每候选动作都 clone 一次 Game** —— 改成「先收集候选评分、只克隆最终选中的那个」（或 undo-log 增量回滚）。**验收**：microbench 单 rollout < **35 μs**，且 100 种子评测逐位一致。
**2026-10-30 实测回填（这条工单被重新定价）**：`rollout_phase_breakdown` 把一次 rollout 拆开 —— 27.5 个动作、20.9 次 greedy、4.8 候选/次、**100.6 次 clone**；greedy 29.52µs（70.7%）、apply 8.46µs、valid 3.77µs，而 **clone 0.182µs × 100.6 = 18.26µs = 全场 44%**。但 `Player` 的 hand/draw/discard/exhaust 都是内联 `SmallVec`、`Card` 是 `Copy` 8 字节 ⇒ clone 是 **memcpy 不是分配**，`clone_from` 复用容量无收益；要把这 44% 拿回来只能上 undo log（改设备行为、静默 desync 风险），是独立工单。另：`target-cpu=native` 只值 −1.6%（噪声内），PGO 在 gnu 宿主上**不可得**（sysroot 不带 `profiler_builtins`，msvc 无 link.exe）。⇒ 本工单在「不改设备行为」的前提下**没有低成本入口**，不是批 2 该做的事。
**第二刀**：expand 阶段的整份 `Game::clone()` 换增量快照 / arena 容量复用；目标 sim < 60 μs。**注意**：这与「预算无用」（+1.18±1.30）不冲突——加速的用途是**同样墙钟多跑局数**（T3），不是多跑 sims。

#### S4 单动作短路（他们明确说这部分收益「不算引擎的」）
我们已有短路：`train_coevolution.py:3376-3397`，`len(valid_actions)==1` 直接 `action_to_play = only_aid`。他们有 26/65 决策是单选项自动解。**要做的是记账而不是提速**：被短路的决策也要按面计数，并标注「策略未参与」——否则 T6 的 `dec_per_run` 会把自动解误读成学到了。

#### S5 并行度（已于 2026-10-30 夜实测，结论：12 已饱和）
我们 12 workers / 20 核；他们 46 workers / 24 核（48 硬件线程只再 +3% ⇒ 超订无益）。**实测**（64 局、同批种子、mcts 5、batch 64）：
12 → **77s / 2,992 g/h**；16 → 76s / 3,032（+1.3%，噪声内）；20 → 80s / 2,880（−3.7%，超订）。
另外 4 局只要 36s ⇒ **固定启动开销 ≈34s，占 64 局基准的 44%**，边际 ≈0.68s/局（≈5,270 g/h）。
⇒ 默认保持 12，不必再调；**报吞吐必须同时给局数与墙钟**，否则短跑会系统性低估。

#### S6 iso-compute 报表（已落地 2026-10-30）
任何更快的改动都必须用**固定墙钟比较局数**（T3 同款）。`tools/eval_sim_search.py --report-gph` 已实现：
打印 `[GPH] N games in X s = Y games/hour`，并把 `wall_s / games_per_hour / workers` 写进 dump；
`tests/test_eval_gph_report.py` 钉住它。仍**未做**的只有 T3 本身（数据体积 vs 每局 sims 的 iso-compute 双臂），
它要占机器两夜，排在仪表与叶子之后。

#### S7 learner 批大小（2026-10-31 实测：已经拿到 1.40x，已改默认）
不在原清单里——这是「先量每批墙钟构成」时顺手发现的：PPO 的 `--battle-batch-size` 128 一直在为**每步固定开销**付费（512 样本的一步只比 128 样本贵 1.04x）。
四臂同预算（512 局、同起点 ep12、同架构、只改这一项）：

| mb | 墙钟 | 局/小时 | sealed100 | battle learner |
| --- | --- | --- | --- | --- |
| 128（旧默认） | **781s** | 2,360 | 39.28 | 40–53s/批（2.3k samples/s）|
| **512（新默认）** | **556s** | 3,315 | 39.84 | 9.6–17.1s/批（8.5k）|
| 1024 | 531s | 3,471 | 38.51 | 8.9–11.1s/批 |
| 2048 | 525s | 3,511 | 40.09 | 8.9–9.5s/批（kernel 地板 150ms/step）|

⇒ **128 → 512 = 1.40x 墙钟、learner 2.3x，学习效果在 1.58 层内（A/A 单块 100 种子 SE = 1.13 层）**；512 以上只再快 5%。已把默认改成 512。
**采集侧现在是大头**（rollout 8.7–29.4s vs learner 9–11s），下一个大杠杆是**批量化前向**（12 个 worker 各算 1 个样本 → 一次 bs≈12 的 GPU 前向，实测 0.87ms/样本，预期采集侧 1.3–1.5x），代价是 IPC 改造。
全部分解与排序见 `docs/plans/2026-10-31-training-throughput.md`。

### 8.3 明天的批次与顺序（每批一提交 + 门禁）

| 批次 | 内容 | 预计 | 验收 |
|---|---|---|---|
| 批 1（上午） | T2 provenance + T5 McNemar/面板文档 + T6(a) dec_per_run + T7 crashed + T8 argparse + T4 telescope 测试 | 2–3 h，不训练 | `pytest tests -q` 全绿 + `scripts/precommit.py` |
| 批 2（上午末） | S1 PGO + S5 并行度 + S3 第一刀（greedy_pick 索引化） | 1–2 h | 64 局墙钟 −20% + 100 种子逐位一致 |
| 批 3（下午） | **T1 第一刀**（greedy 顺序/防御/集火）+ `probe_rollout_ends` 复测 + 100 种子配对 | 2–3 h | Boss win ≥70%、Slavers death ≤80%、配对 CI 排除 0 |
| 批 4（傍晚） | 带新仪表开 ep14（§2 的命令，**不带** `--reset-campfire-action-bias`） | 4–6 h 后台 | `dec_per_run` 无零面、`[DECK-RANK]` 与 IS ratio 正常、Gate 2 走新口径 |
| 批 5（夜） | 若 T1 有效 → 部署 + `--dual` 同种子门测更新基线；无效 → 回滚该刀（默认仍是 visits + 旧 greedy） | 1.5 h | 双档 + 配对差 |

**批 1–5 的实测结果回填（2026-10-30 当天完成）**：

| 批次 | 结果 |
|---|---|
| 批 1 | 全部落地并提交（`9b70122`/`5ce722c`/`7bef87a`），真实训练里首次见到 `[PREFLIGHT]` 输出 |
| 批 2 | 基准落地：37.72 µs/rollout、1.61 µs/greedy；`target-cpu=native` 37.10 µs（噪声）⇒ 不留；PGO 本机不可得（无 llvm-tools，`static.rust-lang.org` 挂死）；**后经 rsproxy 镜像装好 `llvm-tools-preview`，但 PGO 实测不可得**（宿主 gnu sysroot 无 `profiler_builtins`，msvc 无 link.exe）⇒ `scripts/pgo_build.ps1` 带 preflight 并把结论入档 |
| 批 3 | **否决并回滚**（`01caf95`）：旧叶子 45.5%、上毒 46.2%、集火 36.1%、药水门 44.8%、三项全开 38.2%，见 `docs/plans/2026-10-30-leaf-attribution.md` |
| 批 4 | 3000 局 82 分钟跑完，**无晋升**：`best_floor` 停在 40.98、`best_score` 停在 41.37（都是 ep12 的数）；合池 2441 局 floor 35.94 / Act3 12.9% / 碎心 0.90%，且合池曲线从 37.25 单调降到 35.94。同种子 50 局配对：ep12 **37.00** vs ep14 **34.82**，配对差 +2.18±1.89（CI [−1.52, +5.88]，落在噪声内，逐种子 17:9）。⇒ 这一级（keys=2 no-ruby + `--macro-is-ratio --macro-epochs 4`）**没买到楼层** |
| 批 5 | 部署 **ep12** 权重（两臂里更好的那个）：`coevolve-ep12-epoch5`，ai 460 / macro 791 / critic 423，5 实例可见；新加的 `--calibrate` 模式跑**两批**校准（新面板 `master=20261030`，两半 `h1`/`h2` 各 25 局）：search **35.12 / 34.24 ⇒ 34.68**、boss reach 94%、pure **25.04 / 23.96 ⇒ 24.50**、search−pure **+10.12 / +10.43**（z 3.24 / 4.61）⇒ 新基线入档，旧 35.18 退役；**结论：epoch5 + Boss 遗物 descriptor 决策头没有把实机打崩，但也没买到楼层** |

**批 5 的一个附带事实**：两批校准之间差了 0.88 层（sd≈13），而 search−pure 在两批上都是 +10 层——**面板抖动 vs 机制增益**正好又一次被同一批数据同时演出来。另外：`--calibrate` 加 `--seeds` 的组合会在日志第一行打出「panel already spent」，这是设计如此（同一面板第二次出现要有人负责）。

**批 4 的两个附带发现**：(a) `[PREFLIGHT]` 显示 **TREASURE 面每局真打分 0.03 次、自动解 2.33 次**，宝箱取舍根本没被策略决策过——这正是 T6a 要抓的漏；(b) Boss 遗物拣选偏 Ectoplasm/Sozu（各 400+ 次），但遥测没有按幕拆分，分不清是 Act-1 早拣（有害）还是 Act-3 晚拣（无害），**下一步给 `boss_relic_picks` 加 act 维度**。

**硬约束**：批 3 与批 5 改设备行为，**必须与实机门测串行**（并行会触发 `timeoutMs=1500` 静默回退，制造假 FAIL，已被咬过一次）。批 4 训练期间不许开门测。

### 8.4 明确不做（以及为什么）

1. **4000/16000 sims**：预算弹性已实测否定（80/200/400/1200 sims 同动作率 86/84/85%，100 种子配对 +1.18±1.30），且我们每 sim 比他们贵 8.5×。
2. **神经叶值（leaf evaluation）**：他们自己的数字是 INERT（0/5912 截断叶用到它）——把网络放在叶子上不产生梯度信号。
3. **根节点 qband 规则**：我们已实测 −0.08 层（90/100 平）与纯 argmax Q 的 −1.31 层 ⇒ **叶子先行**，根规则在 Q 可信之前无用。
4. **照搬熵/退火四旋钮**：他们的 −13.27pp 教训；我们训练侧的 temp 是 0.70 → 0.81 的 cosine，没有他们的旋钮结构，硬搬只会引入不可归因变量。
5. **统一 A0–A10 课程**：我们没有 ascension 维度，改造成本远超收益（他们的理由是要让课程与产出基线的配置逐项相同）。
6. **加参数扩容**：有效秩已证明宽度不是瓶颈（输入云 7.3 维、学到的投影 1.1–1.5/32），先修表示（T9）再加宽度。

### 8.5 一句话总结

他们的 30% 不是某个技巧，而是三件事相加：**引擎快 28%（PGO）+ 快在关键处（叶子是学出来的 playout，不是贪心启发式）+ 数据体积一个数量级更大**。能立刻拿到的顺序是 **PGO 与热点（快）→ 叶子（对）→ 体积（多）**；而评测口径（T2/T5）必须在这三件之前对齐，否则所有比较都不可信。
