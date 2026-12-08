# 下一阶段执行计划与验收协议（operator 授权，2026-10-02）

> 本文件是自主执行的工作单。Operator 已授权并去休息，验收标准明确：
> **仿真评估端 vs 实机门测端的 Average Floor 相对差距 < 8%**；不通过即视为仿真端
> 仿真效果较差，必须排查原因。

## 当前状态（基线）

- 分支：`fix/train-vs-real-parity`
- 仿真端 30 局 search（修复后、重训前）：**avg 35.53 / median 33 / win 16.7%**
  - A1 Boss 房内死亡 16.7%（实机 18.3% —— 已基本闭合）
  - A2 Boss 房内死亡 33.3%（实机 58.8% —— **仍开放，是当前主要缺口**）
- 实机门测最近一批（`epoch2-v4-context-20k-search`）：**avg 30.88 / n=25**
- 层数坐标系已统一（Boss 层 16/33/50 两端一致，`reach − clear == died-in-boss-room` 两端成立）
- 差距 ≈ (35.53−30.88)/35.53 = **13.1%** → 远超 8%

## 执行顺序

### 阶段 1：收尾三个并行任务
1. 等 `double-buffered pipeline` 与 `two-arm gate + 机制回归测试` 两个子代理回报。
2. 审查其产出，**rebuild + 八副本同步 + 全量回归**，分别提交。

### 阶段 2：环境一致性终检（训练前，最高杠杆）
用一个新子代理做**逐机制 diff**，只聚焦会影响胜率/层数的部分，重点是 Boss 战
（因为剩余缺口全在 Boss 房）。必须核对：
1. `roll_intent` 里仍是"确定性 `turn % N` 近似"、而真实 `getMove` 按 `num`/`aiRng`
   分支的怪物：FuzzyLouseNormal/Defensive、AcidSlime_S/M/L、SpikeSlime_*、FungiBeast、
   SlaverBlue、SphericGuardian、Nemesis、TimeEater、GiantHead、Maw、Reptomancer…
   （普查文档里 RANDOMIZED 但引擎退化的一律列出）
2. Champ 的 4 类分布仍差 ±12pp 的两类（BUFF 6%→31%、ATTACK 55%→43%）——
   按用户判据"必须贴上去"，需要排查 `Champ.java` 与引擎 move table 的差异。
3. 伤害/层数侧：怪物 HP 带、伤害值、力量/易伤/虚弱的施加与衰减时长、格挡保留、
   多hit 意图、Stasis/Split 等特殊机制。
4. 训练侧奖励与真实物理量：HP 损失→终止回报的口径、金币/遗物/事件收益是否对齐。
5. 实机端搜索与仿真端搜索的最后几处不一致：`simulations` 的 `currEnergy==0 && validCount<=2`
   降档（Java 有、仿真 eval 无）、Java RNG 无法逐位复刻的影响面。
**每一项产出必须是"已对齐 / 已修复 / 已登记为残余差距并说明影响量级"三态之一。**

### 阶段 3：训练
```powershell
.venv\Scripts\python.exe slay_next\training\train_coevolution.py `
  --games 20000 --batch 64 --workers 16 --mcts-sims 50 --eval-every 512
```
- 先跑一次 30 局 search 基线并记录（35.53），否则无法归因。
- batch 64 单步策略漂移更大，前 2000 局视为适应期。
- 训练内 Track 2 软门控余量变小，可能出现 `Dynamic Search: SKIPPED`，不是没评估。

### 阶段 4：实机门测（双臂，按恢复的纪律）
```powershell
$env:STSAI_TELEMETRY="1"; $env:STSAI_OBSDUMP="1"
.venv\Scripts\python.exe scripts\deploy_model.py --tag <TAG> --ckpt ... --macro-ckpt ...
.venv\Scripts\python.exe scripts\real_gate.py 25 5 <TAG> search   # 第 1 批
.venv\Scripts\python.exe scripts\real_gate.py 25 5 <TAG> pure     # 同权重对照臂
.venv\Scripts\python.exe scripts\real_gate.py 25 5 <TAG> search   # 第 2 批
```
终判取两批 search 均值（单批噪声 ±2 层），同时记录 pure 臂以分离"搜索贡献 vs 策略贡献"。

### 阶段 5：验收
用 `tools/eval_sim_search.py --games 30 --mode search` 与门测两批均值比：
```
gap = (sim_avg - real_avg) / sim_avg
通过：gap < 8%
```
**不通过时的排查顺序**（按先验概率）：
1. 按层数分解差距：A1 Boss 房内死亡率 / A2 / A3 / 道中，哪一段贡献了差距。
2. 按死因分解：取 `_sts_instances/p*/runs/IRONCLAD/*.run` 的 `killed_by`，
   与仿真端同种子对局的死因对比。
3. 取实机 obsdump 里死于 Boss 的战斗前 3~5 回合，用**修好之后的实机同款 JNI 搜索**
   重放，看新搜索能否给出生存动作——若不能，说明搜索仍有缺陷。
4. 若搜索没问题，则是模型泛化（仿真端过拟合到仿真 Boss），需定向反事实蒸馏。

## 纪律
- 不部署未提交/未验证的改动。
- 任何测量数字必须给出来自哪条命令、哪个批次。
- 单一变量原则：搜索预算、训练 batch、环境机制不要同时动三个以上。

---

# 更新 2026-10-02 09:20（训练已暂停）

## 训练暂停状态
- 停在 **STEP 2816/20000**（约 14%），最后存档 `done=2560`（08:19）
- 存档完好：`latest_macro.pt` / `latest_battle.pt` / `replay_buffer.pt`
- 可用 `--resume` 续跑

## 慢的原因已查明（实测，非猜测）
被暂停的训练跑出 **863 局/小时**，而交接文档记录同机器 **5,200 局/小时**。
干净机器上实测（`tools/bench_double_buffer.py`，单 arm）：

| 配置 | 干净机器 | 被竞争时 |
|---|---|---|
| batch 64 | **2377 局/小时** | 863 |
| batch 32 | 1890 局/小时 | — |

**慢的主因是我的子代理在并发跑 cargo test / eval / 基准**（双缓冲代理自己警告过这个混淆，move-table 代理还在主工作树跑过一次 `cargo test --release`）。batch 64 反而比 batch 32 快——之前那个"A/B 显示双缓冲略慢"的结论同样被竞争污染，已写入修改报告。
→ **重跑前不要并发任何重活。**

## 合并了什么
`bc47973` 把此前隔离的 move-table 大批次合入（15 个怪物，583 测试全绿、7/7 变异测试可证伪），并提升 `SIM_VERSION` 到 `fidelity25-move-tables`。此前该批次的"MATCHED"分布是预测值不是测量值，已由第二个子代理重测修正。

## ⚠ 一个必须先理解的指标陷阱
合并后同权重 30 局基线 **36.87 → 39.00**，但这是保真度改善导致的：
- 多个怪物原先在仿真端**比真实游戏凶得多**（FungiBeast 分支反了、WrithingMass 22.7 伤/回合 vs 真实 16），修正后仿真端变简单；
- Boss 房死亡率反而更贴近真实：Act 1 **16.7%→3.3%**（实机 5%）、Act 3 **36.7%→43.3%**（实机 50%）；
- 实机端 30.88 这一数字**不会因为这个合并而变**（实机一直面对真实怪物）。

**所以"层数差距"不能单独作为保真度判据**：修正偏差可能让仿真端层数升高、差距变大，而保真度其实更好了。8% 验收必须配合 Boss 房死亡率/道中死亡率的逐段对齐一起看。

## 下一步（等确认后执行）
1. 干净机器上重跑 20,000 局（约 8.4 小时，batch 64 实测 2377 局/小时）。期间**不要**并发任何重活。
2. 训练后 30 局 search 复测。
3. `deploy_model.py --tag <新tag>` → `real_gate.py --dual 50 5 <tag>`（双臂，纪律已机制化）。
4. 验收看两个口径：(a) 层数相对差距 <8%；(b) Boss 房死亡率逐段对齐。
