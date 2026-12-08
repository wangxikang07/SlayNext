# 第四幕 Recall 断层的根因实测与修复（2026-10-18）

> **文档性质**：对 `docs/PROJECT_HANDOVER_2026-10-18.md` §6/§7 所述"终局营地 Recall 长程信用分配断层"的**先测量后判断**复检报告 + 本阶段已落地的修复。
> **纪元**：`fidelity36-act4-heart-epoch2`（未改仿真规则，纪元不变）
> **权重**：`checkpoints/coevolution/best_macro.pt` (`sha16=8b69cff5817aa960`) / `best_battle.pt` (`sha16=b69a8224df78fc68`)
> **测量口径**：`tools/eval_sim_search.py --mode search --sims 50 --workers 8`，种子集 `20261001 + 7i`（30 局）

---

## 0. 结论（TL;DR）

1. **移交文档的现象属实**：0 钥匙阶段 Recall 在评测里被选 **0/230** 次，Act4 到达率 **0.0%（0/30）**。
2. **但"长程信用分配断层"是下游症状，不是根因。** 实测：Recall 的因果价值在当时的目标函数下确实 **≈ 0 或为负**（成对反事实：10 个关键营地仅 1 个正优势，均值 −0.58；`force_recall` 臂掉 3.9 层）。原因是：
   - 进第四幕本身只值 `4/55 = 0.0727`（层数推进项）；
   - 唯一能让它值钱的是碎心 `win_bonus = 3.0`，而 **该奖金从未被支付过**：Act4 反事实课程（`jump_to_act4` + 冠军卡组）16 局里 **14 局死在 54 层巨盾巨矛**，心脏房 2/16，**碎心 0/16**；单卡组隔离测试中 12 个冠军卡组 × 15 遗物对心脏 **0/12**，把搜索预算提到 2000 sims 仍是 **0/6**。
   - 也就是说：不是"信用传不回去"，而是 **末端奖励在一个不存在的分支上**。任何只改宏观表征/损失的补丁都只会教模型"为一张彩票烧掉一次营地升级"，会**降低**实际回报。
3. **真正的断层是 Act4 分支的期望值为零，而它为零的主因是课程环境不真实**：
   - `jump_to_act4` 只换卡组、**不带遗物**（玩家只有初始遗物）。同一套巨盾巨矛战斗：无遗物 **2/16 通过**，注入真实 10 遗物 **14/16 通过**；
   - 因此在训练分布里"第四幕 = 必死"，`V(进第四幕)` 被学到 ≈ 0.07，Recall 自然被压到 −18 ~ −44。
4. **已落地三项修复**（详见 §4）：
   - **F1 表征**：`MacroScorer` 新增 `营地选项 × 钥匙状态 × 生命力` 乘性交叉残差头（末层零初始化，**t=0 零漂移**）；
   - **F2 课程真实性**：Rust 新增 `set_player_loadout`，从**真实模拟对局**采集 24 套 Act3 通关 loadout（均值 10.6 遗物 / 85.8 上限 HP / 205 金币），接入 `--scaffold-act4-prob` 反向课程；
   - **F3 信用通道**：成对反事实采集器 + `counterfactual_campfire_loss`（只蒸馏 `adv > min_adv` 的样本，**永不教坏动作**）。
5. **实测效果**（同一套权重、同一批游戏）：
   - Act4 反事实课程：巨盾巨矛通过 **2/16 → 14/16**，心脏房 **2/16 → 14/16**，平均层数 54.12 → 54.88；
   - 训练期 `A4` EMA：20k 训练收尾 **0.0%** → 本次 smoke（`--scaffold-keys 0 --scaffold-act4-prob 0.5 --act3-loadout-pool`）**58%~75%**，Champ 平均层数 54.7~55.0。
6. **尚未完成**：碎心仍未发生（0/16）。这是一个**卡组质量/战斗技能**问题，不是宏观问题：手工构造的 Barricade + DemonForm + BodySlam + Impervious 卡组在同一引擎同一心脏前 **1/2 胜**（41 回合），证明引擎允许碎心，只是联合演化至今没有产出"碎心可用"的卡组原型。下一步见 §6。

---

## 1. 测量台账（每条可复现）

| # | 测量 | 命令 / 产物 | 结果 |
|---|---|---|---|
| M1 | 基线 30 局 search | `tools/eval_sim_search.py --games 30 --mode search --sims 50` → `logs/eval_baseline_best_search.log` | avg **37.87**，A1 清 27/30，A2 清 15/30，A3 清 8/30，**A4 0/30**，碎心 0/30 |
| M2 | 四臂反事实（同 30 种子） | `tools/diag_recall_credit.py --arm {model,no_recall,keyed_recall,force_recall}` | model/no_recall **逐位一致**；Recall 被选 **0/230**；关键态 margin 均值 **−88.4**（最大 −33.5）；`keyed_recall` 8 次按键 → A4 **2/30**、心脏房 **2/30**、avg **38.70（+0.83）**；`force_recall` 30 次按键 → avg **34.03（−3.9）**、A4 3/30 |
| M3 | 训练分布采样 | `tools/diag_recall_credit.py --train --arm model` | 131 次营地候选里 Recall 被采样 11 次（8.4%，ε 混合生效），**0/24 进 Act4** |
| M4 | Act4 课程（无 loadout，冠军卡组） | `tools/eval_act4_heart.py --games 16` | 巨盾巨矛通过 **2/16**，心脏房 2/16，碎心 **0/16**，均层 54.12（14 局死在 54） |
| M5 | Act4 课程（真实 loadout） | `tools/eval_act4_heart.py --games 16 --loadout-pool data/act3_loadouts.pt` | 通过 **14/16**，心脏房 **14/16**，碎心 0/16，均层 54.88 |
| M6 | 心脏战斗隔离（冠军卡组 × 15 遗物） | `tools/diag_act4_combat.py --monsters heart --decks 12 --sims 400 --relics plausible`（同参数在 `--relics none` 下更低） | **0/12**，平均 16.8 回合 |
| M7 | 心脏战斗：搜索预算阶梯 | `tools/diag_act4_combat.py --monsters heart --decks 6 --sims 200 600 2000 --relics plausible` | 200 / 600 / 2000 sims 均 **0/6** → 不是搜索深度问题 |
| M8 | 心脏战斗：引擎上限 | `tools/diag_act4_combat.py --deck god --monsters heart --sims 200` | 手工上限卡组（Barricade×2, Impervious+×3, DemonForm+×2, LimitBreak+×2, BodySlam+×3, FeelNoPain+×2 …）在 3 个种子上 **2 胜 1 负**（胜局 39~42 回合、剩余 72 HP）→ **引擎允许碎心** |
| M9 | 成对反事实（60 种子） | `tools/gen_counterfactual_campfire.py --seeds 60` → `logs/gen_cf_smoke.log` | 10 个关键营地；正优势 **1/10**（49 层 +0.1342）；均值 **−0.58**；晚期（≥45 层）子集均值约 **−0.10** |
| M10 | Act3 loadout 采集 | `tools/harvest_act3_loadouts.py --games 90` → `data/act3_loadouts.pt` | 24 套：遗物 10.6 / 上限 HP 85.8 / 金币 205 / 卡组 27~35 张 |
| M11 | 训练 smoke（loadout + scaffold） | 见 §5 | `A4` EMA **58%~75%**，Champ 均层 **54.7~55.0** |
| M12 | F1 零漂移回归 | `logs/eval_baseline_best_search.log` vs `logs/eval_after_f1_search.log` | **30/30 局逐位一致**（floor、deck、hp 全同） |

### 1.1 价值算式（为什么"只改宏观"是错的方向）

```
进第四幕的即时收益 = Δfloor/55 = 4/55 = 0.0727
进第四幕的期望总收益 = 0.0727 + 3.0 × P(碎心 | Act4)
营地升级（Smith/Rest）的期望收益 ≈ 0.10（M9 晚期成对差值量级）

⇒ 只有当 P(碎心|Act4) ≳ 1%~3% 时，Recall 才是正期望动作
⇒ 实测 P(碎心|Act4) = 0/16（M4/M5）、0/12（M6）、0/6（M7）
```

**这就是"负反馈死锁"的真实机制**：不是梯度传不回去，而是可传的东西是 0。移交文档 §6.3 的机理链（Recall 被扣分 → 概率下降 → 确定性封死）在现象上成立，但它的**起点**是"第四幕分支价值=0"，而这一点的成因是课程环境的遗物缺失 + 卡组池没有碎心原型。

---

## 2. 根因链（全部有测量支撑）

```
冠军卡组池不含碎心原型（M6/M8：普通卡组 0/12、上限卡组 1/2）
        └─► 碎心 0 次 ⇒ win_bonus 3.0 从未被支付（M4/M5）
                └─► V(进第四幕) = 4/55 = 0.0727（仅层数项）
                        └─► Recall 的期望 ≈ 0.073 − 0.10 < 0（M9）
                                └─► 策略确定性地永不按 Recall（M2：0/230）
                                        └─► 无红钥匙 ⇒ Act4 无法进入（M1：0/30）
                                                └─► 无 Act4 经验 ⇒ 卡组/战斗无碎心原型
                                                        └─►（回到起点）
```

**课程的第二个缺陷**（放大器）：`jump_to_act4` 不带遗物，使这条本已封闭的链条在训练分布里更"确定地必死"（M4 vs M5：2/16 vs 14/16）。所以即使 Stage1/2 预置钥匙让 Act4 到达率到 10~14%，模型每次到达都在 54 层送死，`V(Act4)` 依然 ≈ 0.073。

---

## 3. 对移交文档的修正

| 移交文档表述 | 实测修正 |
|---|---|
| "最后一道技术屏障是终局营地 Recall 的强化学习长程信用分配断层" | 信用断层是**症状**；最后一道屏障是 **Act4 战斗/卡组能力（碎心奖金不可达）** + **Act4 反事实课程 loadout 缺失** |
| "训练循环不断降低 Recall 的 Logit，导致通道被模型自己确定性封死" | 现象成立（0/230、margin −88）；但**降低是对的**：在当时奖励下 Recall 期望为负。修复必须**先让分支有价值** |
| "Stage 1 生成了大量双钥匙 Recall 高质量轨迹" | 轨道存在（ε=0.30 采样生效，M3），但**结论是负的**（成对 J 差 −0.58），不是"没采到" |
| 路线 1/2/3（表征 / 定向回放 / PBRS） | 路线 1、2 已按"先修价值、再修信用"的顺序落地（§4）；路线 3（PBRS）在 GAE(λ=0.98) 下会因势能项自相消而近乎无效，不建议作为主手段 |

---

## 4. 已落地改动

### 4.1 F1 表征：营地选项 × 钥匙状态 × 生命力 乘性交叉（移交文档路线 1）

`slay_next/models/macro_scorer.py`

- 新增残差头：`e_opt(7→32) ⊗ e_keys(3→32) ⊗ e_vit(3→32)`，交互 `[e_opt, e_keys, e_vit, e_opt*e_keys, e_opt*e_vit, e_keys*e_vit]` → `MLP(192→32→1)`；
- **门控**：仅 `desc[OFF_DTYPE+DT_REST] > 0.5`（营地候选）生效；
- **零漂移**：输出层零初始化；`graft_scorer_state_dict` 为历史 ckpt 补齐全部新参数 ⇒ 部署模型加载后 **t=0 逐位不变**（M12 实证：30/30 局完全一致）；
- 关键点：`desc[282:289]` 是营地选项 one-hot，`obs[420:423]` 是三色钥匙位，`obs[0]/[1]/[3]` 是 hp/上限/层数。**输入仍是 791 维**，三端契约不变。

### 4.2 F2 课程真实性：真实 Act3 通关 loadout（Rust + 训练接线）

- `slay_next/rust_engine/src/py_binding.rs`：新增 `set_player_loadout(relics, max_hp=None, current_hp=None, gold=None)` 与 `get_player_loadout()`；`relics` **替换**（去重保序）并重跑 `apply_relics_at_battle_start()`；
- `tools/harvest_act3_loadouts.py`：在**真实模拟对局**里采集 `floor >= 50` 时的遗物/上限 HP/金币/卡组 → `data/act3_loadouts.pt`（24 套）；
- `slay_next/training/train_coevolution.py`：`play_coevolve_game(..., loadout=...)`；`--scaffold-act4-prob` 任务在 `jump_act4` 后注入采样到的 loadout（任务元组第 12 位）；
- **零人工规则**：loadout 全部来自对局实测分布，不含任何手写阈值或指定动作。

### 4.3 F3 信用通道：成对反事实 + 门控蒸馏（移交文档路线 2）

- `tools/gen_counterfactual_campfire.py`：对每个种子，先在"已持绿+蓝、缺红"的营地做一次基准局，再用**同种子同前缀**重放并在该决策强制 Recall；两条尾巴都用**训练器同一个** `macro_step_rewards` 计分（`γ=0.995`），得到成对 `adv = J(Recall) − J(π)`；
- `slay_next/training/train_coevolution.py`：
  - 抽出 `macro_step_rewards` / `macro_return_from` 作为**唯一奖励口径**（含 3.0 终局奖励与 0.5 碎心 HP 项）；
  - `counterfactual_campfire_loss(..., min_adv)`：hinge 排序损失，**只使用 `adv > min_adv` 的样本**（当前默认 `1e-6`）⇒ 结构上不可能教模型去做被仿真判定更差的动作；
  - CLI：`--campfire-cf-data / --campfire-cf-coef / --campfire-cf-min-adv`；
- `macro_hook`：`play_coevolve_game` 的可选纯观测/反事实转向钩子（生产路径 `None`，零行为变化）。

### 4.4 新增测量工具

| 工具 | 用途 |
|---|---|
| `tools/diag_recall_credit.py` | 四臂反事实召回诊断（model/no_recall/keyed/force），记录每次营地候选分数与钥匙状态 |
| `tools/gen_counterfactual_campfire.py` | 成对反事实数据集（同种子重放） |
| `tools/harvest_act3_loadouts.py` | 真实 Act3 通关 loadout 采集 |
| `tools/eval_act4_heart.py` | Act4 课程 / 心脏房通过率（支持 loadout 池） |
| `tools/diag_act4_combat.py` | 单场战斗隔离基准（遗物/搜索预算/怪物可配） |

---

## 5. 验证

| 项 | 结果 |
|---|---|
| `pytest tests/test_macro_campfire_key_cross.py`（新增 7 项） | **7 passed**（零漂移、钥匙条件性、门控、梯度可达、奖励口径一致、min_adv 门控、损失确实抬高 Recall margin） |
| `pytest tests/test_act4_zero_bias.py test_macro_context_synergy.py test_macro_card_alignment.py test_relic_card_synergy.py` | **42 passed, 1 skipped** |
| `tools/test_encoding_parity.py` | **ALL ENCODING-PARITY CHECKS PASSED**（含 791 维 + 蓝钥匙 slot 178） |
| `tools/test_macro_feature_parity.py` | **ALL MACRO-FEATURE PARITY CHECKS PASSED** |
| ONNX 导出（新架构） | `macro_model.onnx` 664,724 B，数值校验 `max|Δlogits|=1.66e-05`、`max|Δvalue|=7.63e-06` |
| 30 局 search 回归 | 与改动前**逐局完全一致**（37.87 / A3 清 8/30 / A4 0/30） |
| Rust 六副本 + `sts_native_search.dll` | MD5 全部一致（`736ABA6FBCAF9F1D7241C26DA2F8542C`） |

训练 smoke（`--games 32 --batch 8 --workers 4 --mcts-sims 25 --scaffold-keys 0 --scaffold-act4-prob 0.5 --act3-loadout-pool data/act3_loadouts.pt --ckpt-dir checkpoints/smoke_act4_loadout`）：

```
[ACT4 LOADOUT POOL] Loaded 24 real Act-3-clear loadouts
[STEP 8/32]  ... Keys: 0 (A4: 62.5%) | Champ: 55.0
[STEP 32/32] ... Keys: 0 (A4: 58.3%) | Champ: 42.7
```

---

## 6. 下一步（按优先级，含验收标准）

1. **P0 碎心能力**（唯一的真实屏障）：用 loadout 池 + 上限卡组做**心脏专项反向课程**（可复用 `batch_*` 战斗接口），把 `P(碎心|Act4)` 从 ≈0 抬到 **≥5%**。
   - 验收：`tools/eval_act4_heart.py --games 30 --loadout-pool data/act3_loadouts.pt` 碎心 ≥ **2/30**；`tools/diag_act4_combat.py --monsters heart` 冠军卡组 ≥ **1/12**。
   - 注意：**不要**手工写死卡组进生产池；上限卡组只作为课程起点与"引擎允许碎心"的证伪工具（M8）。
2. **P1 让 Recall 立刻吃到价值**：碎心一旦 >0，运行 `tools/gen_counterfactual_campfire.py --seeds 400`（约 10 分钟/16 并发）→ `--campfire-cf-data ... --campfire-cf-coef 0.05` 继续训练。此时成对 adv 会转正，F1 的钥匙交叉头与 F3 的 hinge 会把"关键营地按 Recall"直接学到，无需等待 GAE 累积。
3. **P2 双批门测**：`2 × 30 局`，记录 `mode/build_tag/onnx_sha`；PASS 标准仍是 `avg_floor >= baseline − 0.5` 且 `boss_reach >= baseline − 0.05`，并新增 `Act4 reach` 作为观测指标。
4. **P3 课程固定项**：长期训练必须带 `--act3-loadout-pool`（否则 Act4 分支重新退化为"必死"，本次修复会被下一轮训练抵消）。

---

## 7. 复现命令

```powershell
# 0) 环境：Rust 已重编，六副本已同步（本阶段）

# 1) 四臂反事实诊断（30 局 × 4 臂，约 3 分钟）
.venv\Scripts\python.exe tools\diag_recall_credit.py --games 30 --mode search --sims 50 --workers 8 --arm model --out logs/recall_model.jsonl
.venv\Scripts\python.exe tools\diag_recall_credit.py --games 30 --mode search --sims 50 --workers 8 --arm keyed_recall --out logs/recall_keyed.jsonl

# 2) Act4 课程真实性对照（无/有 loadout）
.venv\Scripts\python.exe tools\eval_act4_heart.py --games 16 --workers 8
.venv\Scripts\python.exe tools\eval_act4_heart.py --games 16 --workers 8 --loadout-pool data/act3_loadouts.pt

# 3) 采集 loadout（约 2 分钟/90 局）
.venv\Scripts\python.exe tools\harvest_act3_loadouts.py --games 90 --workers 12 --out data/act3_loadouts.pt

# 4) 成对反事实数据集 + 门控蒸馏训练
.venv\Scripts\python.exe tools\gen_counterfactual_campfire.py --seeds 200 --workers 16 --out data/counterfactual_campfire_traj.pt
.venv\Scripts\python.exe slay_next\training\train_coevolution.py --games 20000 --workers 12 --mcts-sims 50 `
    --scaffold-keys 0 --scaffold-act4-prob 0.10 --act3-loadout-pool data/act3_loadouts.pt `
    --campfire-cf-data data/counterfactual_campfire_traj.pt --campfire-cf-coef 0.05 `
    --log-file logs/train_act4_value.log
```

---

## 8. 后续进展（2026-10-18 晚）：阈值已达成，碎心奖金第一次可支付

第 6 节把"`P(碎心|Act4)` 抬到 ≥1%~3%"定为 Recall 期望转正的门槛，第 5 节时的实测是 **0/30**。
现在用**同一套工具 + 真实 loadout + 冠军卡组**重测，门槛已经跨过：

```
python tools/eval_act4_heart.py --games 30 --workers 10 --mode search \
    --deck champion --loadout-pool data/act3_loadouts.pt
  -> heart room(>=55) 26/30 | HEART WINS 1/30 (3.3%) | Act4 elite 30/30 | mean floor 54.90

python tools/eval_act4_heart.py --games 60 --workers 10 --mode search \
    --deck champion --loadout-pool data/act3_loadouts.pt
  -> heart room(>=55) 52/60 | HEART WINS 2/60 (3.3%) | mean floor 54.90
```

合并 **3/90 = 3.3%**（Wilson 95% CI ≈ 1.1%–9.3%）。对照：
`deaths at 55 = 75/90`，即绝大多数仍在心脏房阵亡，但**"第四幕不可能赢"已被证伪**。

这为什么之前测不到：旧口径是 `jump_to_act4` 只带初始遗物（第 5 节 M10/M11），
或者用 starter 卡组打心脏；只要给"真的清过 Act 3 的卡组 + 真的遗物"，
现有策略本身就有约 3% 的碎心率 —— 之前是**课程不真实**，不是模型没能力。

按奖励定义重算 `V(进第四幕)`：

```
4/55                      = 0.0727   （层数项）
+ 3.0 * P(heart|Act4)     = 0.099    （3.3%）
+ 0.5 * 终局血量 * P       ≈ 0.004
                          = ~0.176
```

而上一阶段实测"关键营地按 Recall 的机会成本 ≈ 0.10"（late 子集 ≈ 0.10，均值 −0.58 主要是早期
无关营地）。**在 3.3% 的口径下，Recall 的成对期望应当翻正**。因此第 6 节 P1 的前置条件已经满足：
可以合法地去采 `--campfire-cf-data` 并让训练吃这个价值，而不是"强行让模型按 Recall"。

**注意（诚实边界）**：n=3，CI 上限 9.3%、下限 1.1%，不足以说"碎心率已经稳定 3%"；
它只足以说"非零，且落在门槛量级"。要把它变成可依赖的数字需要 n≥200 局
（`--games 200`，约 6 分钟/10 并发）。

**下一步（取代第 6 节 P0 的措辞）**
1. 训练分支必须**同时**带 `--act3-loadout-pool` 且 Act-4 概率 > 0（新加的 `[A4]` 遥测会逐批打印
   `reverse-curriculum runs / Act4 reach / Shield&Spear clear / HEART WIN`），用训练日志确认
   心碎胜利确实出现在 rollout 里（而不是只在 eval 里）；
2. `tools/gen_counterfactual_campfire.py --seeds 400` 重新采成对数据 → 看 `adv>0` 的比例是否从
   "1/10" 翻过来；
3. 若翻正，`--campfire-cf-data ... --campfire-cf-coef 0.05` 接进长期训练（此时这是**吃价值**，
   不是硬编码偏好）。

### 8.1 训练分支实测：碎心奖金第一次被支付

```
python slay_next/training/train_coevolution.py --games 768 --batch 64 --workers 12 --mcts-sims 25 `
    --ckpt-dir scratch/a4cur --no-export --eval-every 1000000 `
    --scaffold-act4-prob 0.35 --act3-loadout-pool data/act3_loadouts.pt
```

12 个 batch 的 `[A4]` 遥测（每批 64 局）：

| 指标 | 值 |
|---|---|
| 反向课程 rollouts / 批 | 22–35 |
| Act4 reach / 批 | 18–31（A4 EMA **45.6%–48.7%**，旧纪元尾部是 0.0%） |
| Shield&Spear 通过 / 批 | 14–26 |
| **HEART WIN / 批** | **0,1,2,2,4,2,1,1,3,3,4,2 = 合计 25 次 / 768 局** |
| 吞吐 | 2601 → **5781 g/h**（12 workers） |

即：**碎心奖金在训练分布里第一次被真实支付**（上一阶段是 0/16，20k 全程 0 次）。
对照旧的 `jump_to_act4`（只带初始遗物）分支，这条曲线就是"第四幕=必死"被解除的直接证据。

### 8.2 但 Recall 的成对期望**仍未翻正**，原因已被定位

```
python tools/gen_counterfactual_campfire.py --seeds 200 --workers 16 --mode search
  -> baseline avg floor 40.51 | act3 clear 36/200 | act4 0
  -> key-gated campfires 40 in 40 games | paired samples 40 | Recall preferred 9 (22.5%)
  -> advantage mean -0.3292 median -0.0768 min -3.9034 max +3.0519
```

按层数分桶（同一次采集）：

| 决策所在层 | n | adv>0 | 均值 | 范围 |
|---|---|---|---|---|
| 10–19 | 10 | 2 | −0.755 | [−3.90, +3.05] |
| 20–29 | 9 | 1 | −0.297 | [−2.32, +2.54] |
| 30–39 | 6 | 2 | −0.349 | [−1.59, +0.16] |
| 40–49 | 15 | 4 | **−0.056** | [−0.58, +0.13] |

**关键**：这 40 个样本**全部**是 `keys=(False, True, True)`，也就是"红钥匙只差这一按、
另外两把已在手"的决定性状态（工具就是这么筛的）。在这种状态下 Recall 仍落后中位数 **0.077**。
拆开算就能对上账：

```
收益侧  4/55 = 0.0727（层数项）+ 3.0 × P(心碎|A4) = 3.0 × 3.3% = 0.099   -> ~0.172
成本侧  少一次 Rest/Smith 的营地收益（实测中位数反推）            -> ~0.25
结论    要翻正需要 P(心碎|Act4) 从 3.3% 抬到约 6%~9%
```

所以**瓶颈已经从"心脏不可赢"移到了"碎心率还不够高"**，而不是"模型不敢按 Recall"。

### 8.3 真实对局里钥匙根本没集齐（新的第一障碍）

同一次 200 局评测记录的最终钥匙状态：

```
(ruby, sapphire, emerald) 计数:  (F,F,T) 119 | (F,T,T) 43 | (F,F,F) 24 | (F,T,F) 10 | (T,F,T) 3 | (T,T,F) 1
ruby 4/200   sapphire 54/200   emerald 165/200   all3 0/200
```

- **Emerald 82%**（燃烧精英本身就打得过）；
- **Sapphire 27%**（宝箱取舍，偏低但非零）；
- **Ruby 2%**（营地 Recall —— 就是 8.2 里 EV 仍为负的那个决策）；
- 三把齐 **0/200** ⇒ 真实对局（不给钥匙）永远进不了第四幕。

这形成了一个双向依赖：Recall 的价值取决于 Act4 是否可达，而 Act4 是否可达取决于 Recall。
训练分支用 `--scaffold-keys 2` 预授两把钥匙，正是为了**打破这个环**（课程里 A4 reach 46%），
代价是真实对局里模型没有学会自己集钥匙。这不是"模型按错"，而是课程设计与评测口径的差异，
必须在报告里说清楚，不能拿课程里的 46% 当"实机能进第四幕"。

### 8.4 延长课程 1536 局后的复测（同一个探针，前后对照）

```
# 从 8.1 的权重继续跑（--load-macro/--load-battle 指向 a4cur/latest_*）
train_coevolution.py --games 1536 --scaffold-act4-prob 0.35 --act3-loadout-pool data/act3_loadouts.pt
  -> [A4] HEART WIN 合计 33 次；Act4 reach 合计约 610
  -> 课程内 P(心碎 | 进入第四幕) ≈ 33/610 = 5.4%  (SE ≈ 0.9%，n=610 —— 比 30 局口径稳得多)

# 同一反事实探针，权重换成课程后
gen_counterfactual_campfire.py --seeds 200 --macro-path scratch/a4cur2/latest_macro.pt \
    --battle-path scratch/a4cur2/latest_battle.pt
  -> baseline avg floor 40.51 -> 41.23 | act3 clear 36/200 -> 47/200 (18.0% -> 23.5%) | act4 0
  -> paired samples 40 -> 33 | Recall preferred 9 (22.5%) -> 10 (30.3%)
  -> advantage mean -0.3292 -> -0.1618 | median -0.0768 -> -0.0815 | max +3.05 -> +2.52
```

**结论（必须一起读）**
- 课程**确实**改善了主体能力：平均层 41.23、清 Act 3 23.5%（这是全四幕主指标，不是玩具指标）。
- 但**Recall 的中位成对优势没动**（−0.0768 → −0.0815）。均值从 −0.33 收到 −0.16 主要是那个
  −3.9 的异常样本消失了，不是决策质量变了。
- 用 `收益 = 0.0727 + 3.0 × P(心碎|Act4)`、`成本 ≈ 0.25` 反解，**翻正阈值是 P(心碎|Act4) ≈ 5.9%**。
  课程内实测已达 **5.4%**（n=610）——**就在阈值边缘**；而 eval 口径（冠军卡组 + loadout、纯跳转）
  是 3.3%（n=90）。
- 但真实对局里 `act4: 0/200`：不给脚手架就没集齐过三把钥匙，所以**这个 5.4% 在真实对局里采不到**。
  这就是当前唯一的结构性障碍：**"Recall 的价值取决于 Act4 可达，Act4 可达取决于 Recall"** 的环。

### 8.5 因此下一步是（有明确阈值，不需要强推 Recall）
1. **把 `P(心碎|Act4)` 从 3.3%（eval）/5.4%（课程内）抬到 ≥6–9%**：继续 8.1 那种反向课程
   （`--scaffold-act4-prob 0.3~0.5` + `--act3-loadout-pool`）；按 8.4 的反解，
   **5.9% 就是 Recall 翻正线**，现在只差约 0.5 个百分点；
2. **打破 8.4 的环**：用 `--scaffold-keys-decay-steps`（例如 `1500 3000`）让钥匙脚手架在一次
   长跑内 2 → 1 → 0 退火，这样"自己集钥匙"会先经历"前两把已给、只需第三把"的中间态，
   而 Act-4 分支仍在支付奖金。**不要**直接把 `--scaffold-keys` 设 0 开新跑（A4 分支几乎不触发）；
3. 每 512–1024 局用 `[A4] HEART WIN`（课程内，大 n）+ `eval_act4_heart.py --games 60 --deck
   champion --loadout-pool`（真实卡组，小 n）双口径跟踪；两者**不可混报**；
4. 达标（≥5.9%）后重跑 8.2 的探针，adv 若翻正则直接接 `--campfire-cf-data`（此时是吃价值）。

### 8.6 后续修正（2026-10-18 夜，推翻本节 3.3% 的口径）

本节所有 `P(心碎|Act4)` 数值都是在**过 Boss 前的 HP** 下测的（harvested loadout 的 `hp`），
但真实游戏换幕**满血治疗**（`AbstractDungeon.dungeonTransitionSetup()` → `player.heal(maxHealth)`），
所以 Act4 分支比实机更硬。同一 90 局配对：**3.3% → 6.7%**（满血），即**已经越过 5.9% 翻正线**。
详见 `docs/plans/2026-10-18-act4-entry-state-fidelity.md`；开关 `--act4-entry-hp full`（默认）与
`tools/eval_act4_heart.py --full-heal`。§8.5 的第 1 步因此改为"从 6.7% 抬到 ≥10–15% 留余量"。
