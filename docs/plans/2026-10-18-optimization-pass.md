# 优化改造 pass：度量、开关与结果（2026-10-18）

本文件记录本轮"提高训练速度 / 提高训练效果"的落地改造：**先测量、再改造、改造后可复现**。
所有数字都来自本仓库可重跑的命令；凡是"估计/推断"的地方都明确标注。

配套的前置工作（Act-4 Recall 根因）见
`docs/plans/2026-10-18-act4-recall-root-cause-and-fix.md`。本轮不再重复那部分的结论。

---

## 0. 一句话结论

| 发现 | 状态 | 证据 |
|---|---|---|
| 宏观目标里 **83% 的回报是"每步保血"**，进第四幕只值 0.0727 ≈ 一个宏观步 | 已实测 | `tools/measure_objective_mix.py` |
| 宏观策略梯度与"它声称优化的策略"**几乎正交**（cos = 0.195） | 已实测 | `tools/measure_estimator_bias.py` |
| 冠军退火局**不戴遗物**，配对差 **+11.58 层**（0/12 → 6/12 清 Act 3） | 已实测 | `tools/measure_champion_loadout.py` |
| 两个手写正则项在现权重下**基本失效**（0.006x 梯度 / 精确 0） | 已实测（**修正了我上一轮的判断**） | `tools/measure_macro_regularizers.py` |
| **eval+search 的 `--sims` 是空操作**：被 Java-parity 固定调度覆盖 | 已实测（新发现） | `eval_sim_search.py --sims 25` vs `100`：同层数、同耗时 |
| 训练日志从不打印吞吐、也无法区分"本次运行最佳"与"载入 checkpoint 的最佳" | 已修复 | `[STEP ... 2949 g/h]` / `[DONE] THIS RUN best` |

---

## 1. 速度（A 组）

### A1 并发污染（已实测，最大单项）

项目记录：同一训练配置在**空载机器 2377 局/小时**，在有 cargo build / 评测 / 第二条训练并发时
**863 局/小时**（2.75×）。这个损失在旧日志里完全不可见。

**改造**
- `train_coevolution.py` 启动时写 `TRAINING_ACTIVE.lock`（退出时删除），并打印
  `[PERF] training lock: ... (Concurrent heavy jobs measured to cost 2377 -> 863 games/hour)`；
- 每 10 个 batch 调一次 `tasklist` 统计重型进程（`_heavy_process_report`），多出来的会打印
  `[PERF][WARN] N extra heavy process(es) competing: [...]`；
- 每个 `[STEP]` 行都带 `NNNN g/h`，吞吐从此是一条可读的时间序列而不是传说。

### A2/A3 batch 与 MCTS（测量结论 + 未做完的部分）

- 本轮有界 A/B 两臂实测（batch 64、12 workers、mcts_sims 25，含冷启动）：第 1 批 2010/1740 g/h，
  稳态 3897/3708 g/h。**吞吐从此是可读的时间序列**，而不是只有一次实测的传说。
- **`--sims` 在 eval+search 下无效（重要测量陷阱）**：`play_coevolve_game` 的 eval+search 分支会把
  `curr_sims` 覆盖成 Java-parity 固定调度（精英/Boss 80/150/200，走廊 40-60/80-120/100-140），
  传入的 `--mcts-sims` 被丢弃。实测：同一模型 20 局、`--sims 25` 与 `--sims 100` 得到**逐位相同的层数**
  （39.50，sd 11.77）与相同耗时（32.9s vs 32.8s）。这条是**故意**的（要与实机一致），但它意味着：
  **任何用 `--sims` 扫描来"提高评测强度"的实验都是无效的**。已在 `eval_sim_search.py` 与
  `paired_ab.py` 加显式 WARN，训练端的 staged 预算不受影响。
- 搜索成本占比（同一模型、20 局、8 workers）：`pure` 0.87 s/局（20.75 层），
  `search` 1.65 s/局（39.50 层）—— 每层耗时几乎相同（0.042 vs 0.042 s/层）。
- **直接分解（`tools/profile_rollout_cost.py`，cProfile 会计时 Rust builtin，3 局训练 rollout，
  1091 次搜索调用）**：
  ```
  total 14.89s / 3 games = 4.96 s/game (单进程)
  get_battle_mcts        1091 calls   5.865s  39.4%   5.38 ms/call
  battle-net forward     1110 calls   ~6.7s   ~45%    (encode 26.2% + linear 7.3% + gelu 5.3% + ln 3.4% + forward 2.7%)
  其余 Python 循环/引擎访问器            ~15%
  ```
  所以**搜索占 39%、战斗网络前向占 45%**。这**修正**了我上一轮"搜索占比很低、跨环境批处理 MCTS
  收益有限"的推断（那个推断是从 pure/search 两个墙钟总数反推出来的，被"每层 0.042s"的巧合误导）。
  现在的正确说法是：**两条都要优化，而且前向的 45% 更便宜**（每 action 一次 batch=1 前向，
  1110 次 368µs/次，其中 `nn.Module.__getattr__` 被调用 37 万次、`_call_impl` 5.9 万次）。
- 因此本轮**没有**改 worker 的搜索循环：在没有测准之前重写它，等于用工程风险换一个未验证的猜测。

### A4 批次级时间分解（2026-10-18 晚，本轮新增并已修一处的就是这里）

`[STEP]` 行现在逐批打印 `batch X s = rollout Y s + learner Z s (battle .. + macro ..)`。
同一配置（batch 64、12 workers、mcts_sims 25、scaffold-act4-prob 0.35）实测：

| | batch 墙钟 | rollout 等待 | learner | battle PPO | macro 更新 |
|---|---|---|---|---|---|
| 第 1 批（冷启动） | 79.7s | 37.2s | 42.5s | 22.1s | 20.3s |
| 第 4 批（稳态，修前） | 21.0s | 0.1s | 20.9s | 13.8s | **7.1s** |
| 第 4 批（稳态，修后） | **16.6s** | 0.2s | 16.4s | 14.7s | **1.6s** |
| 课程激活时（A4 reach 9%，修后） | 15.9s | 0.1s | 15.7s | 14.4s | 1.3s |

三条结论：
1. **worker 已经不是瓶颈**：稳态下 rollout 等待只有 0.1–0.2s，说明 `in_flight_cap=64` 的流水线
   把 rollout 完全藏在 learner 后面（64 局 × 2.7s / 12 workers ≈ 14.4s ≈ learner 15.7s，两侧刚好平衡）。
   因此在这个配置下**跨环境批处理 MCTS 的即时收益≈0**（又一次推翻了上一轮的猜测，这次有数）。
2. **learner 里最大项是战斗 PPO（14–31s，占 batcher 的 85–95%）**，它属于"改了会影响学习"的
   旋钮（replay 混合比 / epochs / 单次更新采样量），必须 150 代双臂，不能当免费优化。
3. **macro 更新是纯工程开销，已修**：`game_loss` 原来对每个宏观决策单独调一次
   `MacroScorer.score()`（~3,000 次/批），现在新增 `MacroScorer.score_many()` 把所有候选行
   拼成**一次**前向（`tests/test_macro_score_many.py` 钉死"与逐决策结果一致"）。
   **实测 7.1s → 1.6s（4.4x），整批 21.0s → 16.6s（+27% 吞吐）**，且数值语义不变。
   即 batch 64 的稳态瞬时吞吐从 ~10,970 g/h 提到 ~13,900 g/h。

---

## 2. 训练效果（B 组）

### B1 宏观目标的项配比（已实测）

`macro_step_rewards` 现在拆成 `macro_reward_terms`，返回 `{"floor", "hp", "win"}` 三项，
`macro_step_rewards` 是三项之和（单一真源，训练端 / 反事实分支 / 遥测共用）。

**测量**（`tools/measure_objective_mix.py --games 6 --mcts-sims 25`，301 个宏观步）：

```
hp_mode=level  total 23.493 | floor 4.000 (17.0%)  hp 19.493 (83.0%)  win 0.000 (0.0%)  per-step: floor 0.0133 / hp 0.0648
hp_mode=delta  total  3.623 | floor 4.000 (110.4%) hp -0.377 (-10.4%) win 0.000 (0.0%)  per-step: floor 0.0133 / hp -0.0013
hp_mode=none   total  4.000 | floor 4.000 (100%)   hp  0.000 (0%)      win 0.000 (0.0%)
```

关键对照：**进第四幕在层数项里值 4/55 = 0.0727，而旧 hp 项一个宏观步值 0.0648** —— 也就是说
"多打一层/进下一幕"的收益，和"在满血状态多停留一个决策点"几乎等价。营地 Recall 的取舍就是在
这个价格体系里被评价的，这解释了为什么它长期被判为负收益（前一份文档实测 Recall ≈ ±0.10）。

**改造**
- `--macro-hp-mode {level,delta,none}`（默认 `level`，与旧目标逐位一致）；
- `--macro-hp-coef`（默认 0.08）；
- 每个 batch 打印 `[REWARD]`：三项绝对值 + 占比 + gauge loss 值 + （若开启）IS ratio 统计。

`delta` 的定义是 `coef * (Φ(s_{t+1}) − Φ(s_t))`，`Φ = hp_ratio`：其和等于**净血量变化**，
决策点数量不再影响总量（单测钉死）。注意它在 γ=0.995 下**不是**严格 policy-invariant 的
PBRS（严格的 `γΦ(s')−Φ(s)` 形式求和为常数、不携带任何信号），所以文档里不声称这一性质。

### B2 冠军退火局不戴遗物（已实测，已修）

`ChampionDeckPool` 只存卡组，`play_coevolve_game` 于是给冠军局只留初始遗物 —— 每批约 20% 的
样本训练在"1 层卡组 + 零遗物"这种真实对局不存在的状态上。这和之前 Act-4 课程的
"jump_to_act4 只带初始遗物（2/16 vs 14/16）"是同一类缺陷。

**测量**（`tools/measure_champion_loadout.py --games 12`，纯采样 eval，同种子三臂）：

| 臂 | 平均层 | 终局 HP | 清 Act 3 |
|---|---|---|---|
| none（旧行为，仅初始遗物） | 36.17 (sd 5.57) | 6.7 | 0/12 |
| relics（卡组 + 真实 Act-3 遗物） | 47.75 (sd 7.40) | 33.0 | 6/12 |
| full（再加 max_hp/hp/gold） | 48.83 (sd 5.32) | 43.7 | 4/12 |

配对差 `relics − none` = **+11.583 层（SE 2.291）**，11 胜 1 负。旧行为下这些冠军局平均死在
Act 2–3 且只剩 6.7 HP。

**改造**
- 池格式 2：`{"deck": [...], "relics": [...], "max_hp", "hp", "gold"}`；旧格式（纯列表）仍可读；
- 注册时把对局终局 loadout 一起存入（`register_deck(..., loadout=...)`）；
- rollout 时按 `--champion-loadout {relics,full,none}`（默认 `relics`：只给遗物，HP/金币保持
  一层默认值，因为"从 1 层重放 Act-3 卡组"是退火课程，不是真实对局）。

### B3 宏观估计器（已实测，已修）

行为策略是 `softmax(score/T)` 再按 ε 混合（营地有 Recall 时 ε=0.30、无则 0.06；宝箱 0.40/0.60），
而损失用的是 `-Σ log π(a)·A` —— 那是**行为策略 μ** 的策略梯度，不是 π 的。

**测量**（`tools/measure_estimator_bias.py --seed 20265004`，40 个宏观决策）：

```
log(π/μ): mean -1.4186, min -57.66, max +0.3567
π/μ      : mean 1.0011, min 0.0000, max 1.4286
梯度范数 : 朴素 5.43e+00 / IS 1.92e+00 (0.353x)
cos(朴素, IS) = +0.1950   -> 两个梯度几乎正交
clip 比例（±0.2）: 10.0%
```

`min log(π/μ) = −57.7` 的含义：ε 混合把 π 认为概率 ~1e-25 的动作塞进了样本，朴素形式会为这些
动作**付巨额正梯度**（`-logπ(a)` 极大），也就是把探索噪声学成策略。cos=0.195 说明这不是小偏差。

**改造**
- rollout 记录**行为策略**对采样动作的 log-prob（`raw_macro_records` 第 8 项 / `macro_traj` 第 9 项）；
- `game_loss(use_is_ratio=...)` 走 clipped importance-ratio surrogate
  `-min(r·A, clip(r,1−c,1+c)·A)`，`r=π/μ`；
- `--macro-is-ratio`、`--macro-clip-ratio`（默认 0.2）；缺 logp 时自动退回朴素形式（并在遥测里
  标 `is_ratio_enabled=False`），所以老数据/老轨迹不会静默改变解释；
- 遥测：`IS ratio: mean/min/max, clip%`。

### B4 两个手写正则项（测量结果**修正**了上一轮的判断）

`--macro-campfire-gauge-coef` / `--macro-card-gauge-coef` 现在可独立置 0，并打印其数值。

**测量**（`tools/measure_macro_regularizers.py --steps 200`，一条真实 rollout，40 个宏观决策）：

```
actor loss +0.254582        | grad norm 5.54e+00
campfire gauge +0.000050    | grad norm 3.37e-02 | 0.006x actor | cos +0.004
card gauge     +0.000000    | grad norm 0.00e+00 | 0.000x actor | cos  0.000
营地 gauge 单独优化 200 步： R:0.69/S:0.08/Rec:0.02  ->  R:0.66/S:0.09/Rec:0.03
```

**结论（诚实修正）**：在现权重下这两项**不是**主要干扰源 —— 营地 gauge 只有 actor 梯度的 0.6%，
卡牌 gauge 精确为 0（无违反）。我上一轮说"它们在压制学到的分支偏好"属于**过度断言**。
保留开关的理由变成：
1. 它们确实是手写先验（红线禁止），且在策略变尖锐时会**二次增长**（loss 是 score 偏差的平方），
   现在失效不等于以后失效；
2. 有开关才能做双臂归因，而不是只能争论。

所以 B4 的定位从"疑似元凶"降级为"可关闭、需 A/B 的常数项"，报告里不再给它记功。

---

## 3. 评测与度量（C 组）

### C1 配对种子 A/B（新工具 `tools/paired_ab.py`）

- 两臂/多臂跑**同一批种子**，逐局差分 + 配对 SE + t 分布 95% CI + 胜/平/负；
- 同时打印"朴素（非配对）比较会给出多宽的 SE"作为对照；
- **配对到底省多少算力（已实测，修正我上一轮的估计）**：本轮 20 种子 × 3 臂的实测里，
  两两配对的 SE 只比非配对 SE 紧 **1.33–1.57 倍**（等价于省掉约 1/3–1/2 的局数，而不是一个数量级）。
  原因可算出来：两层政策在同一 seed 上的层数相关系数 ρ≈0.6，配对带来的方差缩减是 `1/(1-ρ)`。
  我上一轮把"零漂移复检时 30/30 逐局一致"当成了通用增益，那是**同一策略**的特例；
  不同策略之间只有 ρ≈0.6。这条写进报告是为了避免用错工具下结论。
- 同臂对同臂的冒烟（`--arm base == --arm same`）给出逐位一致的 0 差值 → 纯策略评测是**确定性**的，
  因此"用同种子对比"确实能给出严格可复现的差分，而不是近似。
- 用法：
  ```
  python tools/paired_ab.py --games 30 --mode search --workers 8 \
      --arm "base|checkpoints/coevolution/best_macro.pt|checkpoints/coevolution/best_battle.pt" \
      --arm "cand|scratch/abB_reform/latest_macro.pt|scratch/abB_reform/latest_battle.pt" \
      --baseline base
  ```

### C3 "本次运行最佳"与"载入 checkpoint 的最佳"分离

旧行为：`best_score` 从 checkpoint 载入，一次只退不进的运行结束时仍然打印"best 45.00"，
把回归伪装成"最佳未变"（上轮 20k 就是这样：Act EMA 96/80/61 → 83/35/6，而 best 未变）。
现在额外维护 `run_best_caliber / run_best_fixed / run_best_sealed / run_eval_count`，
在 `[EVAL-CALIBER]` 行和 `[DONE]` 行显式输出 `THIS RUN best`。

---

## 4. 本轮改造清单（文件 → 变更）

| 文件 | 变更 |
|---|---|
| `slay_next/training/train_coevolution.py` | `macro_reward_terms` 分解 + `hp_mode`；`macro_reward_summary`；`macro_traj` 记录行为 logp；`game_loss` 增加 clipped IS surrogate 与 `diag`；`compute_campfire/card_gauge_loss` 权重改为 CLI；`play_coevolve_game` 的 loadout 应用不再限于 `jump_act4`，并返回 `start_loadout`/`loadout`/`reward_terms`；新增 `_heavy_process_report`/`_acquire_train_lock`；`[REWARD]`/`[PERF]`/`THIS RUN best` 遥测；新增 8 个 CLI 开关 |
| `slay_next/training/champion_deck_pool.py` | 格式 2（deck + loadout）、`sample_entry`、向后兼容旧格式、`register_deck(loadout=)` |
| `tools/paired_ab.py` | 新：多臂配对种子 A/B（配对 CI、非配对对照、Act3+ 子集） |
| `tools/measure_objective_mix.py` | 新：同轨迹上三种 hp 模式的回报分解 |
| `tools/measure_estimator_bias.py` | 新：π/μ 失配与梯度夹角 |
| `tools/measure_champion_loadout.py` | 新：冠军局 遗物 none/relics/full 三臂配对测量 |
| `tools/measure_macro_regularizers.py` | 新：两个手写正则项的价值/梯度占比与"单独优化会怎样" |
| `tests/test_macro_objective_and_estimator.py` | 新：8 个测试（旧公式逐位一致、三项求和、telescoping、时长不变性、IS 梯度一致、clip 有界、缺 logp 回退） |
| `tests/test_champion_loadout_pool.py` | 新：5 个测试（格式 2 往返、旧格式兼容、去重、容量、train 门控） |

---

## 5. 有界 A/B 实测结果（**不是**验收结论）

项目规约：仿真/目标面改动必须 150 代双臂（同起点、同评估种子）。本轮在会话内跑了
**每臂 512 局（8 × batch 64）** 的有界 A/B，两臂都从同一个 `best_*` 起点出发，然后用
`tools/paired_ab.py` 在 **同一批 20 个种子上**做三臂配对评测（search，Java-parity 调度）：

| 臂 | 平均层 | 清 Act 3 | 心 |
|---|---|---|---|
| pretrain（起点） | 39.50 (sd 12.08) | 7/20 | 0/20 |
| armA（旧目标：level + 朴素 PG + gauge 0.005 + 冠军局无遗物） | 37.05 (sd 13.88) | 6/20 | 0/20 |
| armB（新目标：delta + IS clip + 关 gauge + 冠军局戴遗物） | 37.30 (sd 13.17) | 5/20 | 0/20 |

配对差分（vs pretrain）：

```
armA - pretrain: -2.450 层, SE 2.628, 95% CI [-7.943, +3.043] -> NOT significant（4 胜 11 平 5 负）
armB - pretrain: -2.200 层, SE 3.009, 95% CI [-8.489, +4.089] -> NOT significant（4 胜 10 平 6 负）
```

**怎么读（重要，避免自欺）**
1. **两臂都没赢**：512 局训练后，无论新旧目标都比起点低约 2.2–2.5 层，且**都不显著**。
   这不是"新目标更差"，而是"这点训练量（8 个 PPO 步、LR 仍在 1e-5 warmup 段）在 20 种子配对
   评测的分辨率下根本测不出来"。它同时复现了上一轮的观察：在这个数据量级上继续训练会**漂移**，
   而不是稳定变强。
2. **armA 与 armB 之间的直接差只有 +0.25 层**（37.30 − 37.05），远在该测试的 SE（约 2.6）之下。
   所以本轮**不宣称**新目标更好，只宣称：**新目标/新估计器/遗物修复端到端可跑、数值健康、
   遥测正确、且与旧臂在同一分辨率下不可区分**。
3. 因此三个修复的**效果判定一律留待 150 代双臂**（命令见下），本轮交付的是"可测的开关 + 可复现的
   测量工具 + 一条已确认的机制（遗物 +11.58 层，纯采样口径，不在这个 20 种子评测里）"。

正式验收命令：

```
# Arm A（旧目标）
python slay_next/training/train_coevolution.py --games 9600 --batch 64 --workers 12 \
    --ckpt-dir scratch/abA_150 --no-export --macro-hp-mode level --champion-loadout none
# Arm B（新目标/新估计器/关掉手写正则）
python slay_next/training/train_coevolution.py --games 9600 --batch 64 --workers 12 \
    --ckpt-dir scratch/abB_150 --no-export --macro-hp-mode delta --macro-is-ratio \
    --macro-campfire-gauge-coef 0 --macro-card-gauge-coef 0 --champion-loadout relics
# 配对比较（CI 排除 0 才算改进）
python tools/paired_ab.py --games 30 --mode search --workers 8 \
    --arm "A|scratch/abA_150/latest_macro.pt|scratch/abA_150/latest_battle.pt" \
    --arm "B|scratch/abB_150/latest_macro.pt|scratch/abB_150/latest_battle.pt" --baseline A
```

> 注：`--champion-loadout relics` 只有在池里存在格式 2 条目（带遗物）时才生效；旧池（纯列表）
> 会被安全跳过（空遗物列表不会把初始遗物也清掉，这一点有专门的守卫与注释）。

---

## 6. 下一步（按收益/风险排序）

1. **冠军局遗物修复的 150 代验证**（改动已落地、机制已实测 +11.58 层，只差长跑归因）；
2. **`--macro-is-ratio` 的 150 代验证**（cos=0.195 说明这是结构性偏差，不是调参问题）；
3. **奖励配比取舍**：`delta` vs `level` vs `none+终局血量` 三臂；
4. **先测再改 MCTS**：本轮已测出"每层成本在引擎/循环，不在搜索"，所以下一步应先用
   `cProfile`/计时把一次 `get_battle_mcts` 的占比量出来，再决定是否做跨环境批处理；
   同时注意 **eval 的 `--sims` 无效**，不要用它做搜索强度的 A/B。
5. Act-4/碎心阈值（见前一份文档的 P0）—— 本轮的所有开关都以"不强行让模型按 Recall"为前提。

---

## 7. 本轮被测量推翻/修正的判断（自我审计）

写在这里是为了下次不要再犯，而不是为了记账：

| 上一轮的说法 | 测量结果 | 修正后的说法 |
|---|---|---|
| "两个手写 gauge 正则在压制学到的偏好（包括 Recall）" | 营地 gauge 梯度 = actor 的 **0.006x**，cos≈0，200 步单独优化只把 Recall margin 从 0.02 推到 0.03；卡牌 gauge **精确为 0** | 现权重下**基本失效**，不是主因；保留开关 + 二次增长的风险说明，但不再记功 |
| "配对种子可把方差降一个数量级" | 实测配对 SE 只紧 **1.33–1.57x**（ρ≈0.6）；一个数量级只在"同一策略"的零漂移复检里成立 | 配对仍然值得做（省 1/3–1/2 局数 + 逐位可复现），但不是万能药 |
| "跨环境批处理 MCTS 是最大未开发算力" | pure 0.87 s/局、search 1.65 s/局，但**每层耗时相同**（0.042 s/层） | 先据此认为搜索占比低；**随后被 `profile_rollout_cost.py` 直接推翻**：搜索 39.4%、战斗网络前向 ~45%（见 §1）。两个墙钟总数的巧合不能代替分解 |
| （未提及）eval 的 `--sims` | 被 Java-parity 固定调度覆盖，**完全无效** | 新发现的测量陷阱，已在两个工具里显式 WARN |
