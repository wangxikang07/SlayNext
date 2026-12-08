# 项目移交报告 2026-10-21

> 前序交接：`docs/LLM_HANDOVER_2026-09.md`（系统全貌）、`docs/PROJECT_HANDOVER_2026-10-18.md`。
> 本报告覆盖 2026-10-18 之后至今的改动、测量、教训与计划。**先读「0. 接手必读」，再读「6. 思路与计划」。**
> 详细证据链在 `docs/plans/*.md`，每条结论都有对应文档。

---

## 0. 接手必读（30 秒版）

- **项目**：SlayNext —— 纯算法（PPO + MCTS 教师蒸馏 + 自博弈）驱动铁甲战士（Ironclad）打穿《杀戮尖塔》四幕。三端铁律：Rust 仿真 / Python 训练 / Java 实机 Mod 的动作与观测必须逐位一致。
- **当前纪元**：`SIM_VERSION = fidelity38-act4-heart-epoch4`（仿真规则未动，搜索结构变了，纪元不变）。
- **当前在跑**：`scratch/long1` 长训（keys=2 scaffold、`--no-teacher-anneal`、**平铺搜索教师** h25/s200、`--battle-batch-size 512`，用户 20:07 亲自续的）。目标 36288 局，从 16896 续（19:57 检查点）。约 1000–2000 局/时。断电 23:30 会自动丢最多 512 局；`scratch/resume_train.ps1` 手动续，`AUTO_RESUME.flag` 未创建（登录自启现在是空操作）。
- **冠军（2026-10-21 16:27 已更替，arm-local）**：`scratch/long1/best_{macro,battle}.pt` —— caliber(30 独立) **43.57**（2/30 碎心）、sealed(100) **44.02 / 2-of-100**、search_value=rollout_flat。**官方 `checkpoints/coevolution/best_*.pt` 尚未同步**（仍是旧仪器 39.80/41.25）—— 交接后建议尽快同步（见 §6 计划 1）。`deployed_macro.pt` 与 Mod ONNX 未被触碰（部署身份保持）。
- **测量铁律**：任何结论以干净、口径一致的测量为前提；成对种子比较 + 单侧 95% 下界 > 0 才算改进；记录 `mode/build_tag/onnx_sha/仪器`；训练 EMA 只是过程音频，不是能力。
- **当前最大教训（2026-10-21 刚踩的）**：**门禁/评测必须和教师用同一个搜索器**，否则门禁测的不是被蒸馏的那个智能体（本次差 21 层）。

---

## 1. 我做了什么（总览）

按主题分六块，每一块都遵循「先测 → 再改 → 复测 → 入档」：

| 主题 | 核心结论 | 关键 commit |
|---|---|---|
| A. 门禁与仪器 | 仪器会骗人；成对种子门禁、纪元戳、搜索仪器入档 | `272fefb` `d66d486` `6a3247b` `0c19cad` |
| B. 目标函数 | deck 势函数曾经是死代码；hp 项是惩罚不是可刷项 | `26fae5a` `49e4f6a` `5e5f544` |
| C. 教师与搜索 | 退火是漂移元凶；学出来的价值打不过手调值（-17~-25 层）；**平铺搜索 +5.96 层是真改进** | `49e40cf` `b62b541` `5007073` |
| D. 训练结构 | macro 被训练 500× 少；冠军退火局曾经不带遗物 | `8cc792d` `26fae5a` |
| E. 吞吐与运维 | amp + GPU 常驻 3.3×；孤儿进程、断电续训 | `3f7ce95` `bbe7a29` |
| F. 工具 | 10+ 个测量/拟合/诊断工具（见 §4） | — |

---

## 2. 改动详情（为什么改 → 改了什么 → 验证 → 结论）

### A. 门禁与仪器（本阶段最重要的纪律修复）

**A1. caliber 种子污染（`272fefb`）**
- 为什么：冠军 `best_score=44.37` 是在**选择冠军用的那一组种子上**测的（冠军在那组 44.37，独立种子上 37.87）。拿它当门槛，所有真实改进都会被挡在门外 —— 这个门禁**从未晋升过任何候选**。
- 改了什么：`--caliber-seeds {checkpoint,independent}` + `--caliber-seed-base/step/count`（默认 20261001/7/30，与 `eval_sim_search.py` 完全一致）。`caliber_needs_explicit_baseline()` 强制：换独立种子集且加载的检查点不是独立仪器时，必须给 `--best-score`。检查点写 `eval_caliber_instrument`。
- 验证：`tests/test_caliber_instrument.py`（7 条）。

**A2. sealed 基线纪元污染（`272fefb`）**
- 为什么：`best_sealed_floor=45.0` 是 epoch-2 测的，但每个臂保存时会重写 `sim_version`，于是 epoch-4 的臂继承了一个"看似 epoch-4"的基线，门禁永远过不去。
- 改了什么：`best_sealed_epoch` 出处戳 + `sealed_baseline_reset()`：戳缺失或纪元不符 → 归零重新 bootstrap。
- 验证：`tools/sealed_baseline.py` 与 `--write`，100 种子成对 per-seed 落盘。

**A3. Gate 2 从「均值差」改成「成对单侧 95% 下界」（`d66d486` `6a3247b`）**
- 为什么：曾把 +0.35 层 / 1/100 碎心的噪声臂晋升了。种子方差是楼层方差的主体（100 种子 SD≈11）。
- 改了什么：`best_sealed_per_seed` 落盘；`compare_sealed.py` 输出成对均值差 + 单侧 95% 下界（下界 > 0 才 PROMOTE）。未配对时需 +1.0 层或 >2pp 碎心。
- 验证：确认 shaped1 的晋升不成立（38.98 vs 39.23，CI [−3.29, +2.79]）。

**A4. eval-every 单位陷阱（`d66d486`）**
- 为什么：`--eval-every` 单位是**局数**而 `done` 按 batch 前进；`--eval-every 4/8` 实际是"每批都评"，评测消耗 20–30× 一局训练，champ1/shaped1 只有 850–2500 局/时。
- 改了什么：`[EVAL-CADENCE][WARN]` 当 `--eval-every < batch`。

**A5. 搜索仪器入档 + 教师/门禁同搜索器（`0c19cad`，2026-10-21）**
- 为什么（两起事故）：(1) 手调值有两份拷贝（训练用 `rollout_to_outcome`，部署 server 用 `rollout_leaves`+网络 value head），两者从未在楼层口径上对过；(2) 我加 `--battle-search-value` 时 EVAL 任务只传了 value、**没传 horizon** → 教师跑 25 回合/200 步、门禁跑默认 2 回合/12 步 → `rollout_flat` 在浅 playout 下几乎不结算 → 所有动作并列 0.0 → 门禁测 20.80 层而离线同权重 41.97 层（差 21 层）。
- 改了什么：`parse_eval_task()` 把 value/horizon/steps/dets 全部带进 EVAL 任务元组（`tests/test_eval_task_instrument.py` 9 条回归）；检查点写 `eval_caliber_search_value`/`best_sealed_search_value`，换搜索器强制重新基线；`rollout_flat` + `horizon_steps<50` 直接拒绝启动（未结算叶子给 0.0 的退化保护）；启动横幅打印门禁实际用的搜索器。
- 教训固化：**仪器 = 种子集 + 搜索结构 + 纪元 + 权重口径**，四者必须全程一致并写进检查点。

### B. 目标函数（宏观）

**B1. deck 势函数死代码（`26fae5a`，重要！）**
- 为什么：`--macro-deck-potential` 的 apply 调用只在 `elif` 辅助分支里，**主分支从未执行** → 几周内"deck 势函数"只是遥测，从未进 `step_rewards`；`--macro-heart-potential` 完全是死参数；据此得出的「冻结 vs 重拟合」结论作废。
- 改了什么：单点应用 `apply_heart_potential`（deck 分支真的生效），`phi_source`/`phi_coef` 入档，`[REWARD]` 打印实际生效的来源。
- 验证：deck potential A/B = 不显著（n.s.）；`--macro-heart-potential` 的 aux 头实测反信息（AUC 0.393 / Spearman −0.269）→ 关闭。

**B2. 目标配比审计（`5e5f544`）**
- 为什么：`level` 模式下 hp 项占宏观回报 83%（层数仅 17%、碎心 0%）。
- 结论：`delta` 模式下 floor 112% / hp −12%（hp 是惩罚项，不可刷）；`level` 是 floor 17% / hp 83%。宏观回报本身：`delta_floor/55 + hp-delta*0.08 + 3.0 heart bounty (+0.5 final hp ratio)`，GAE γ 0.995 λ 0.98。

**B3. 宏观 critic 审计（`5e5f544` + `tools/critic_r2.py`）**
- 结论：critic 与 return 相关 +0.53、均值 0.406 vs 0.216、斜率 0.51 —— 有信号、偏置、过分散，但按批做 advantage 归一化后无害。

### C. 教师与搜索（本阶段最大的一块）

**C1. DAgger 退火 = 漂移元凶（`49e40cf`）**
- 为什么：教师退火（cos 1.00→0.20）开启时 Act-1/2/3 EMA 单调恶化（86.6→85.8 / 56.2→55.0 / 24.1→21.1）；关闭时反而提升（86.9→88.9 / 55.5→57.1 / 23.6→23.0）。这是唯一不恶化的配置。
- 改了什么：`--no-teacher-anneal`，长跑改为纯 RL（no anneal）。
- 验证：`docs/plans/2026-10-20-teacher-anneal-drift.md`。

**C2. 教师强度不是关键（`6895f70` `c826995`）**
- 教师 2× → Gate 2 −0.15 (SE 0.89) REJECT；0.4× 持平。评估搜索 4× → −1.75 (SE 3.76)。⇒ 老师「强度」不是瓶颈，价值**形状**才是。

**C3. 学出来的价值替换手调值 —— 被否决（`b62b541` `5007073`，2026-10-21）**
- 用户指令：老师的价值函数换成「用真实对局结果回归出来的价值」。
- 做了什么：采集 3000 局（44.5 万决策行，`--grant-keys` 覆盖第四幕，`tools/collect_run_value_data.py`）；拟合 `V(s)=E[(final_floor−floor)/55]`（`RunValueNet`，`tools/fit_run_value.py`，按 run 分组 5 折 CV）。准入判据全过：OOF R² 0.340 vs 楼层基线 0.282、残差 R² +0.081、corr(hp,V)=+0.543、决策内分辨率 1.7–2.7 层。
- 结果（100 sealed 种子成对）：2 回合 horizon **15.79**（−25.46，REJECT）、25 回合/200 步 **24.41**（−16.84，REJECT）。同结构对照臂 `rollout_flat`（手调终端分）**44.15**。
- 为什么：**问题在价值，不在结构**（同结构同深度，唯一变量是价值，差 +19.7 层）。手调值有效的本质是**把「留血」放大成 2.3 以上的动态范围**（人为方差放大器）；而「剩余层数」在单场战斗内信号只有 ~0.08，分辨率小一个数量级，搜索被噪声淹没，最后比纯策略先验还差。
- 教训：`--macro-heart-potential` 的教训重演 —— 跨局回归这条路信噪比不够；要回归的是**局内成对反事实的排序**，不是剩余层数。

**C4. 平铺搜索结构 = 真改进（`5007073`，已复现）**
- `rollout_flat`：对每个根动作独立平均 N 次整场贪心模拟的结局（去掉了 PUCT 树的 UCB 选择偏差和跨确定化 `lambda_risk` 鲁棒惩罚）。代价慢 ~3.4×。
- 测量：100 sealed +2.90（下界 +0.78）；30 独立 +1.63（n.s.）；**100 全新确认集 +5.96（下界 +3.84，50 胜/29 平/21 负）**。
- 现状：`--battle-search-value rollout_flat` 已成为**教师与门禁共用**的搜索器（`scratch/resume_train.ps1` 已改）。

### D. 训练结构

**D1. macro 被训练 500× 少（`8cc792d`）**：`--macro-epochs` 让卡组构建策略获得应有的优化步数（deck 策略每个 batch 的更新次数比战斗少两个数量级）。

**D2. 冠军退火局不带遗物（`26fae5a`）**：每批 ~20% 样本在"卡组 1 层 + 零遗物"上训练；`--champion-loadout {relics,full,none}`（默认 relics，池格式 2 存 loadout）。修复后配对 **+11.58 层**（清 Act 3 0/12 → 6/12）。

**D3. 已测负结果（详见 §3）**：`--battle-boss-oversample 3`、`--scaffold-elite-prob`（买了精英熟练度没买出勤率）、`--scaffold-act3-prob 0.35`、`jump_to_act 3` 中盘课程。

### E. 吞吐与运维

- battle PPO fp16 autocast（`d5c3514`）+ 整个 update 常驻 GPU（`82d3b34`）：learner 45s→18–35s，`[BATTLE]` 逐批遥测。
- 孤儿进程：杀 trainer 会留下 multiprocessing 子进程，36 个孤儿把吞吐从 4000 砍到 1800 局/时、且破坏 `sync_pyd.py`。`tools/kill_orphan_workers.py --kill` 必杀。
- 断电续训：`scratch/resume_train.ps1`（`--resume` 续 `done`、调度从 `done` 继续）+ 登录 Startup 项 + `AUTO_RESUME.flag` 开关（删 flag 即停自动化）。`Register-ScheduledTask` 被拒（需管理员），用 Startup 文件夹代替。

### F. 工具清单（`tools/`）

| 工具 | 用途 |
|---|---|
| `sealed_baseline.py` | 100 sealed 种子测量/`--write` 基线（EMA 权重、search） |
| `compare_sealed.py` | 成对 sealed 判定（单侧 95% 下界） |
| `collect_run_value_data.py` / `fit_run_value.py` | 学出来价值的采集与拟合（已证伪，留着做反例） |
| `probe_search_value.py` / `diag_run_value_q.py` | 搜索价值诊断（决策内 spread、教师一致率、Q 明细） |
| `critic_r2.py` | 宏观 critic 信息量 |
| `deck_shape.py` / `diag_potions.py` | 卡组形态 / 药水使用 |
| `eval_search_scale.py` | 搜索预算成对扫描（4× = 负结果） |
| `kill_orphan_workers.py` | 孤儿进程清理 |
| `train_status.py` | 战况大屏（注意：冠军框仍显示旧仪器数值，见 §6-1） |

---

## 3. 负结果清单（别再踩）

| 假设 | 结果 | 证据 |
|---|---|---|
| 评估搜索 4× 更强 | −1.75 层 (SE 3.76) | `6895f70` |
| 教师 2× / 0.4× 影响能力 | 无差别 / 持平 | `c826995` |
| 学出来的剩余层数价值 | −17 ~ −25 层 | `5007073`（对照臂证明是价值问题） |
| deck 势函数 shaping | n.s.（且曾是死代码） | `26fae5a` `7360347` |
| key 势函数 W=1.0 | −0.51 层 (SE 0.82)，成对 sealed REJECT | `a5897d3` |
| `--macro-heart-potential`（aux 头 φ） | 反信息：AUC 0.393 / Spearman −0.269 | `probe_aux_potential.py` |
| `--battle-boss-oversample 3` | 负 | `cbd27ce` `e0ff16d` |
| `--scaffold-elite-prob` | 精英胜率 83.3→94.4%，出勤率不动 | `4f38850` `62b7fe5` |
| `--scaffold-act3-prob 0.35` | 负 | `9712d0e` |
| 中盘课程 jump_to_act 3 | 负 | `c3c3759` `59987e0` `9712d0e` |
| 门禁测的搜索器 ≠ 教师搜索器 | 差 21 层（20.80 vs 41.97） | `0c19cad` |

---

## 4. 关键数据快照（能力口径，2026-10-21）

**冠军（旧仪器）**：`checkpoints/coevolution/best_{macro,battle}.pt` — caliber(30 独立) **39.80**、sealed(100) **41.25 / 2-of-100**、纯策略 22.80、`eval_caliber_instrument=independent`。`deployed_macro.pt` 与 Mod ONNX 未动（部署身份保持）。

**冠军（新仪器 rollout_flat h25/s200，同一套权重）**：caliber(30 独立) **41.43**、sealed(100) **44.15**、确认集(100 全新种子) **45.51**；`scratch/long1@8192` 同仪器 caliber **41.97**（接手时 41.97 也用作长跑门禁基线）。

**训练漏斗（冠军，30 局 search）**：A1 93.3% → A2 63.3% → A3 10%；终点分布：Act1 10% / Act2 23.3% / Act3 40% / Act-3 boss 23.3% / heart 3.3%。钥匙：ruby 63.3% / emerald 33.3% / sapphire 76.7% / 三钥 10%。觉醒者 = Act-3 死亡的 5/12。boss 战 80% 胜 / 41 HP 损失，精英 92.7%，走廊 99.2%。

**长跑 `scratch/long1`（当前，20:07 用户续跑中）**：keys=2（no-ruby）、`--no-teacher-anneal`、`rollout_flat` 教师、batch 512。从 16896 续，目标 36288。Act EMA 在 16:27 晋升时 ~[94.3%, 71.9%, 33.8%]（载入时 [89.9, 60.2, 24.8]）—— Act-2/3 EMA 是本会话所有臂最高。ruby 74–86%（≥90% 后降 keys=1）。A4 入口 EMA ~30%，训练流碎心 4–12%/批（scaffold 下）。

**门禁首次完整周期（2026-10-21，仪器修复后的第一批次）**：
- 第 1 次门禁：caliber **43.57**（2/30 碎心）→ Gate 2 → sealed **44.02**（2/100）→ **晋升**（bootstrap 基线 0.00，任何正分都过）。
- 第 2 次门禁：caliber 42.53 → Gate 2 → sealed **44.00**（1/100）vs 基线 44.02 → 成对差值 **−0.02**（下界 −1.16）→ **REJECT**（"Winner's Curse" 拦截生效：30 种子看着更高，100 种子并不更好）。
- 这是成对门禁设计第一次走完「晋升 → 拒绝」完整周期，证明 21 层仪器修复后门禁回到了正确的行为。

**P 值里程碑**：deck 大小 18.8 卡（median 18）、3.2 升级、0.8 钥匙卡；`card_offers == 胜场数`（小卡组是早死的结果不是保真 bug）；药水在纯评估里用了 16.2% 合法步（约 3/局）→「从不喝药水」排除。

---

## 5. 教训（每条对应真实事故）

1. **仪器会骗人，且骗得毫无征兆**：种子集污染（44.37 vs 37.87）、纪元重写（45.0 永生）、搜索器不一致（20.80 vs 41.97）、eval-every 单位（评测 20–30× 训练）。**任何"改进没效果"的结论，先怀疑仪器，再怀疑假设。**
2. **死代码比错误更隐蔽**：deck 势函数 weeks 的"结论"基于从未执行的代码。**改动生效前先验证它真的进了损失**（`[REWARD]` 打印实际来源）。
3. **测量先于判断，且要留反例**：学出来的价值全过准入判据（R²、corr 都对）却在楼层口径上 −17 层。**拟合指标 ≠ 能力指标**；必须做同结构对照臂，否则归因错误。
4. **手写常数不能删，除非有更好的替代**：手调值的"动态范围放大"是它的功能，不是缺陷。删掉 = −20 层，已量化。
5. **操作事故**：`Set-Content -Encoding utf8` 写 BOM（`$args` 是保留变量）；孤儿进程；`Register-ScheduledTask` 需管理员。
6. **门禁一致性**：教师与门禁必须同一个搜索器、同一纪元、同一权重口径；换任何一个都必须重新基线并写戳。

---

## 6. 我的思路与计划

**当前判断**：搜索侧已比策略侧强（同一权重 +5.96 层），瓶颈转移到「蒸馏是否把搜索的能力吸收进纯策略」和「第三幕」。

**计划（按优先级）**：

1. **同步/重录冠军基线（新仪器）**：arm-local 新冠军（caliber 43.57 / sealed 44.02）已在 `scratch/long1/best_*`，但**官方 `checkpoints/coevolution/best_*.pt` 仍是旧仪器数值**。把 `scratch/long1/best_*` 复制到 `checkpoints/coevolution/`（或跑一次 `tools/sealed_baseline.py --battle-search-value rollout_flat --horizon-turns 25 --horizon-steps 200 --write` 重录），并修 `train_status.py` 的旧数字，否则所有看数据的人被误导。注意 `resume_train.ps1` 里 `--best-score 41.97` 已过期（新阈值 43.57；成对 sealed 门禁才是硬判定，caliber 只是触发阈值，故风险低但应修）。
2. **验证蒸馏吸收**（半天）：等下一次门禁（~14336）确认修复生效；然后 30 独立种子跑 **pure 模式**，对比冠军纯策略 22.80。pure 在涨 → 路线对；不动 → 教师再强也没用，改蒸馏目标（teacher_dist 形状 / teacher 样本权重）。
3. **钥匙阶梯下一级**：ruby ≥90% 后 `--scaffold-keys 1`。通往真实实机的必经台阶，纯课程改动。
4. **替换最后一处手写规则**：平铺搜索的续演策略 `greedy_pick`（击杀>伤害>格挡>保血）现在是战斗回路里最大的手写先验；换网络续演只改"叶子在哪"、不碰分数量纲（不像价值替换会撞量纲）。判据：100 确认集成对。
5. **实机门测**：被「无 Steam/Java 进程」阻塞，需用户开实机端。`scripts/parallel_real_eval.py setup 5` + `scripts/real_gate.py 50 5 <tag> search`。
6. **明确不做**：不再试 run_value（除非换回归目标）；不动已测负结果的开关；不在长跑中途改教师配置。

---

## 7. 接手命令速查

```powershell
# 续训（断电后、或手动续）
powershell -NoProfile -ExecutionPolicy Bypass -File scratch\resume_train.ps1
# 建自动化续训（可选；删 flag 即停）
New-Item scratch\long1\AUTO_RESUME.flag

# 能力测量（独立 30 种子，search 模式）
.venv\Scripts\python.exe tools\eval_sim_search.py --mode search --games 30 --workers 12
# 100 sealed 成对基线 + 判定
.venv\Scripts\python.exe tools\sealed_baseline.py --workers 12 --dump scratch\sealed_x.json
.venv\Scripts\python.exe tools\compare_sealed.py scratch\sealed_x.json

# 全量测试（改动后必跑）
.venv\Scripts\python.exe -m pytest tests -q
cd slay_next\rust_engine; cargo test --release

# Rust 改动后：同步 6 个 pyd 副本（否则旧副本遮蔽新行为）
.venv\Scripts\python.exe tools\sync_pyd.py

# 杀 trainer 后必清孤儿（否则吞吐减半、sync_pyd 报错）
.venv\Scripts\python.exe tools\kill_orphan_workers.py --kill
```

**注意**：
- `tools/eval_sim_search.py --sims` 在 search 模式被**忽略**（固定 Java 对拍调度 80/150/200，40–60/80–120/100–140）；想探搜索强度用 `--search-sims-scale`。
- 楼层语义：`floor>=52` 才是唯一合法的「进过第四幕」标签；boss 房间内死亡记在该 boss 楼层。
- 三端 460/423/368 维观测与 76 动作空间是逐位对齐的；改任何特征位必须先做反编译 + 语料对拍双重实证。
- `sts_native_search.dll` 在根目录与 `mod/src/main/resources/win32-x86-64/` 各有一份，`sync_pyd.py` 会一起刷；Mod 的 jar 未动。

---

## 8. 风险与未解决

- **冠军基线未重录**（§6-1）：现在 `best_sealed_per_seed` 是旧仪器，Gate 2 会把它当基线 → 新臂要么重置要么误比。
- **断电**：23:30 断电，最多丢 512 局；`AUTO_RESUME.flag` 未建。
- **6 个非项目 python 进程**（AzurLaneAutoScript / MuMu 模拟器）在跑，吃 CPU，解释吞吐方差。
- **实机门测阻塞**：无 Steam/Java 进程，`_sts_instances/` 冻结在 10-04。
- **未测**：纯策略是否吸收了平铺搜索的 +6 层（计划 2）。
- **遗留红线债**：手调值常数仍在（`rollout_to_outcome`/`rollout_leaves` 的 0.8/2.2/0.35/0.05/1.5/0.2 与 25 回合上限）；`greedy_pick` 续演是手写先验；Boss 遗物选择用硬编码评分表（P1 工单，需 Java 端面板先落地）。

---

## 9. 与我这次会话相关的 commit 清单（按时间）

```
8f4061f..49e40cf  教师退火漂移 → 长跑纯 RL
6895f70 c826995   搜索预算 / 教师强度负结果
26fae5a 49e4f6a   deck 势函数死代码修复 + 生效来源遥测
8cc792d           --macro-epochs
272fefb d66d486 6a3247b   仪器修复三连（独立种子 / 纪元戳 / 成对 Gate 2）
bbe7a29 62b2af7  a5897d3  药水/钥匙遥测 + eval 节奏警告
49e40cf cfd2645   冠军出处（lifetime games / parent checkpoint）
3799aed           手调价值证据 → 计划
b62b541 5007073   学出来的价值被否决；平铺搜索 +5.96 晋升
0a9e390 0c19cad   搜索仪器遥测修复 + EVAL 任务携带搜索器（21 层仪器事故）
```

**给接手的你**：先跑 `git log --oneline` 看上下文，读 §0 和 §3，再决定下一步。不要删任何"看起来没用"的开关——每个负结果都付过真金白银的机时。
