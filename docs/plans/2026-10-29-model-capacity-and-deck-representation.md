# 2026-10-29 模型容量与卡组表征改造计划

> 起因：对比一个"约 1080 万参数 / 6 层 Transformer / 全实体编码 + 战斗·局外双头 / 真引擎纯 PPO 自博弈"的项目，问本项目模型是不是太小太简陋。
> 本文只回答三件事：**要不要为容量动手、怎么动、动完凭什么判成败**。目标函数与课程的工作不在这里（见 `docs/plans/2026-10-18-optimization-pass.md`、`docs/plans/2026-10-18-deck-building-curriculum.md`）。
> 纪律：本文每个数字都可复现；每个阶段都带**可证伪判据**；任一判据不过即停止，不往下做。

---

## 0. TL;DR

- 现状 **3,973,665** 参数（战斗 3,756,317 + 宏观 155,139 + 宏观 critic 62,209），4 层 / d=256 / 4 头。
- 规模小是事实，但"简陋"不成立：实体 token（25 个）、余弦指针网络、双网、7 个辅助头、宏观网 5 个专用嵌入都在。
- 判断不变：**该扩的是表征，不是层数**。顺序 **P0 判据 → P1 卡组集编码器（+13K，ONNX 契约不变）→ P2 战斗网宽度（11.9M，CPU 1.6x）→ P3 条件触发（MCTS 叶值的 20 卡窗口）**。
- **复核已做（§11，2026-10-29）**：六处必改（J1 打分器选错、P1b 没有空位且是新纪元、P2 延迟口径、J3 样本量、J1 真值成本、词表数字），并新增实测——deck 分支把输入云的有效秩 **7.3 压到 1.1–1.5**（保留 15–20%），**瓶颈是学到的投影在塌缩，不是 32 维宽度**。
- 上一轮我说"宏观网只有 id/367 标量、没有卡组身份表征"——**这是错的**，纠正见 §1.3。真正审出来的三个口子都很小（1.7% 卡牌被静默丢弃、整包卡组压成 32 维、计数 1/7 饱和），没有一个是"简陋"级缺陷。

---

## 1. 现状核对（2026-10-29 现场实测）

### 1.1 参数与延迟

| 网络 | 参数量 | 形状 | fp32 | CPU 前向 |
|---|---|---|---|---|
| 战斗网 `ai_model.onnx`（盘上部署） | **3,756,317** | 460 → 76 | 15.21 MB | ORT batch1 **1.78 ms** / batch8 6.68 ms |
| 战斗网 `checkpoints/coevolution/latest_battle.pt` | 3,823,648 | 114 tensors | — | torch 4 线程 8.54 ms |
| 宏观网 `macro_model.onnx`（盘上，**788 维残骸**） | 155,139 | 788 → 1 | 0.62 MB | — |
| 宏观网 staging（791 维，正确形状） | 155,523 | 791 → 1 | 0.62 MB | < 0.1 ms |
| 宏观 critic `macro_critic.onnx` | 62,209 | 420 → 1 | 0.25 MB | — |
| **合计（部署口径）** | **3,973,665** | | 15.9 MB | |

参数量按 ONNX initializer 元素和计（BN stats 不计）；ONNX 比 `.pt` 少 67,331 / 4,260，差的都是导出时被 DCE 剪掉的未用头（`aux_hp_head` / `aux_dmg_head` / `vwin_head` / `nontarget_head` / `pointer_proj_*` / 宏观 `boss_head=4,260`）。**盘上实际能力 = ONNX，不是 .pt**。

扩容的延迟标价（torch CPU 4 线程，batch1，同机实测）：

| 配置 | 参数 | 相对 | 前向 |
|---|---|---|---|
| 4L / 256 / dff1024 / h4（现状） | 3,823,648 | 1.00x | 8.54 ms |
| 6L / 256 / dff1024 / h4 | 5,403,168 | 1.41x | 10.70 ms |
| **6L / 384 / dff1536 / h8** | **11,883,168** | **3.11x** | **13.49 ms（1.58x）** |
| 6L / 512 / dff2048 / h8 | 20,886,304 | 5.46x | 15.25 ms（1.79x） |

> 口径警告（复核补）：上表是 **torch CPU 4 线程**，而部署是 **ORT 1.78 ms batch1**（同一模型差 6 倍）。扩容后要用 ORT 实测，大约会落在 2.5–3 ms；不要拿 torch 的 13.49 ms 去对 15 ms 的实机预算下判断。见 §11.2 (c5)。

### 1.2 架构（带行号）

- `slay_next/models/entity_transformer.py:7` `EntityTransformer(obs_dim=460, action_dim=76, d_model=256, n_heads=4, n_layers=4, d_ff=1024, dropout=0, n_cards=375, n_monsters=68, n_buffs=45)`
  - 25 个实体 token = 1 全局 + 20 手牌/牌堆窗口 + 4 怪物；transformer 主干 **3,159,040**（占 83%）；`card_emb = Embedding(375, 256)` = 96,000；余弦指针网络 `pointer_proj_card/monster` + 温度；头：`nontarget_head` / `potion_head(25)` / `end_turn_head` / `value_head` / `aux_hp_head` / `aux_dmg_head` / `vwin_head`。
- `slay_next/models/macro_scorer.py:296` `MacroScorer(obs_dim=423, desc_dim=368, input_dim=791, arch=(128,128), embed_dim=32, aux_dim=4)`
  - 主体 `net` = 118,017；专用嵌入：`deck_embed=Linear(220,32)`（obs[14:234] 卡组计数）、`cand_embed=Linear(256,32)`、`relic_embed=Linear(178,32)`（obs[234:412]）、`relic_cand_embed=Linear(178,32)`、`context_embed=Linear(12,32)`；交互 `synergy_mlp = Linear(7*32 → 32 → 1)`、`relic_synergy_mlp = Linear(3*32 → 32 → 1)`；`boss_head`；另有 campfire × keys 的 Recall 残差通道。零初始化保证 t=0 逐位不变，`graft_*` 支持 788→791 / 780→791 / 420→423。
- 尺寸全部**硬编码、无 CLI flag**：`train_coevolution.py:5134`（主入口）、`:4228`、`:4233`、`:4400`、`:5870`、`:5878`；`slay_next/export/export_onnx.py:96`；另有 `train_long_run.py:357-363,452-453`、`benchmark_speedup.py:130,152,160`、`battle_benchmark.py:119`。

### 1.3 纠错：卡组身份表征**是有的**

上一轮我看的是 `slay_next/rust_engine/src/full_run.rs:2300` 的 `fill_macro_obs`——写的是 **460 宽战斗布局**（deck stats 在 64..96、20 卡窗口 96..256 用 `id/367` 标量），那是 **MCTS 叶值 / 战斗网**吃的观测，不是 `MacroScorer` 的输入。

`MacroScorer` 真正吃的是 423 维（`docs/obs_layout.json` + `mod/src/main/java/com/stsai/MacroEncoder.java:336-401` + `slay_next/training/train_coevolution.py:209-212,680-728` 三处一致）：

| 区间 | 内容 |
|---|---|
| [0:4) | hp / maxhp / gold / floor（各归一化） |
| [4:14) | boss one-hot（heart = 9） |
| **[14:234)** | **卡组计数 220 槽 = 110 张卡 × 2（基础 / 升级）** |
| [234:412) | 遗物 multi-hot 178 |
| [412:420) | 8 维 deck stats（`compute_deck_macro_stats`） |
| [420:423) | ruby / emerald / sapphire keys |

编码点 `train_coevolution.py:701-703`：
`if slot is not None and 0 <= slot < 110: idx = 14 + slot*2 + (1 if upgraded else 0)`；`o[idx] = min(1.0, o[idx] + 1.0/7.0)`。

所以今天是"卡组以 220 维计数向量进入网络"，不是"没有卡组身份"。审出来的真实口子只有三条，且都可测：

**(a) 整包卡组被一个线性层压成 32 维。** `deck_embed = Linear(220, 32)` 在计数空间上的秩 ≤ 32，零空间维度 ≥ 188 —— 存在大族**不同卡组**映射到同一个 32 维向量，卡组分支本身分不开它们；卡与卡之间在池化前没有任何非线性交互（交互只能靠后面的 `synergy_mlp` 从 7×32 拼出来的特征里再去撬）。

**(b) 110 槽上限 vs 133 条词表映射。** `mod/src/main/resources/macro_obs_cards.json` 有 544 个键、**133 个不同槽（0..132）**，其中 **91 个原始键落在槽 ≥110（归并为 23 个槽，110..132）**：Apparition(110) / Bite(111) / JAX(112) / RitualDagger(113) / AscendersBane(114) / Clumsy(115) / CurseOfTheBell(116) / ... / Regret(121) / Writhe / Parasite / Necronomicurse / Pain / Shame / Normality 等。Python（`train_coevolution.py:701`）与 Java（`MacroEncoder.java:372`）两侧都有 `slot < 110` 守卫，所以这些牌**在两端都被静默丢弃**，卡片文件里那 23 个槽是死映射。

今日实测（`checkpoints/coevolution/champion_decks.json`，150 个冠军卡组、5139 张牌）：**被丢 86 张 = 1.7%**，构成 `Regret 52 / RitualDagger 14 / Writhe 14 / Parasite 6`。数量小，但丢的正好是"卡组质量"这条轴上最该被看见的**诅咒**——而碎心瓶颈已被证明是卡组检查。

**(c) 计数 `+1/7` 且 cap 1.0。** 同一批 150 个冠军卡组里**没有一次**某张牌计数达到 7（最大约 6），所以饱和**今天不构成损失**；它是 40 张以上卡组 / 多复制卡组的未来隐患，不是现行缺陷。不要把它写成元凶。

### 1.4 卡组形状（决定编码器怎么设计）

150 个冠军卡组：**平均 34.3 张**（中位 34、最大 42），**100% > 20 张**；去重后**平均 20.7 种**（最大 26）。

两个直接推论：

1. 卡组是一个 **~21 元素的集合**，不是 220 维稠密向量 ⇒ 集编码器只需处理 ≤32 个 token，成本可以做到可忽略。
2. MCTS 叶值只看前 20 张（`full_run.rs:2300` `for c in deck.iter().take(20)`；`mod/src/main/java/com/stsai/StateEncoder.java:36` `MAX_DECK_WINDOW = 20`、`:419-437` 的裁剪/补齐逻辑）⇒ 在实战卡组上**结构性只能看到 59% 的牌**，越到后期越瞎。这是 P3 的唯一理由。

---

## 2. 判断与判据

### 2.1 为什么默认答案不是"加参数"

已实测的四组反证（细节见 `docs/plans/2026-10-18-act4-heart-deck-not-pilot.md`）：

| 反证 | 数据 |
|---|---|
| 同权重换卡组 | 含 `SneckoEye`/`DemonForm+`/`Reaper+` 的 4 组 **6/12 = 50%**；其余 20 组 **0/74**、held-out 18 池 **0/90**、手搓强卡组 **0/36** |
| 曝光量 | 1773 次 Act-4 分支、47 批碎心率 **4.34% 全平** |
| 加搜索 | 300 sims **0/16**、2000 sims **0/8** |
| 目标函数 | hp 项占宏观回报 **83%**、`cos(朴素, IS) = 0.195`、退火不带遗物 **−11.58 层** |

⇒ 在这些反证被推翻之前，容量改造是**并行的低成本下注**，不是主线。

### 2.2 什么证据才算"容量/表征是瓶颈"（可证伪）

三条判据，任一成立才继续下一阶段：

- **J1 表征可判别性**：在 150 个冠军卡组 + 20 个 held-out 真实卡组上，构造"同源卡组 ± 一张关键牌"的配对（如 `+SneckoEye` vs `+Clash`），送进 `MacroScorer` 打分，要求打分差的**方向**与实测胜率差方向一致（Spearman ≥ 0.5，≥24 对）。若接近随机 ⇒ 卡组表征不足以承载"卡组检查"这条因果链。
- **J2 离线拟合上限**：用同一批宏解决策样本做监督 top-1 拟合，比较 ①现行 791→128 ②只加宽（256×2）③P1 集编码器。①≈② ⇒ 容量不是瓶颈；③ 显著高 ⇒ 表征是瓶颈。**这一步比任何 RL 实验便宜三个数量级**，先做。
- **J3 在线配对**：150 代双臂、同起点、**固定种子配对**，`tools/paired_ab.py` / `tools/compare_evals.py` 判定，配对差 CI 排除 0 且 ≥ **+0.5 层**才算过。

**口径纪律（写死）**：训练 `[RUN]` 用 5 sims、评测用 80/150/200，同权重两口径差 7–8 层（`docs/plans/2026-10-29-epoch5-curriculum-verdict.md`）。任何跨口径相减都是假退步；所有对比必须同 sims、同固定种子、成对。

---

## 3. P0 口径与判据（0.5 天，不改模型）

交付两个探针，先量再改：

0. ~~`tools/probe_deck_representation.py`（J1a）~~ **已交付**（2026-10-29）：150 个真实冠军卡组 × 三个检查点，量 deck 分支的有效秩 / 距离保真 / 单卡敏感度，秒级。结论见 §11.3（红灯：只保留 15–20%）。
1. `tools/probe_macro_deck_discrimination.py`（J1b）：从 `champion_decks.json` + held-out 真实卡组生成 ±1 张的配对，输出逐对打分差、Spearman、"打分区间的重叠度"。**验收**：24 对以上、报告 Spearman 与 95% CI。
2. `tools/fit_macro_offline.py`（J2）：若训练日志不含 obs，则用 300 局 rollout 现场采集宏解决策（< 10 min），拟合三个候选架构，输出 top-1 / NLL。**验收**：三行表格，差值带配对 CI。

**反例**：若 J1 已 ≥0.5 且 J2 显示①≈②（加宽无收益），则 P1 降级、直接进 P2 或整个计划收摊——把"容量非瓶颈"写进 `docs/STATE.md`。

---

## 4. P1 卡组集编码器（1 天实现 + 1 夜双臂；**ONNX 契约不变**）

### 4.1 设计

把 `deck_embed = Linear(220, 32)` 换成三个可独立消融的通道（都只读 `obs[14:234]`）：

- **A 通道（DeepSets 存在性）**：`slot_ids = arange(220)` 注册为 buffer（导出成常量 initializer）；`E = Embedding(220, 16)` = 3,520；每槽 MLP `[E(16), c(1)] → Linear(17,32) → ReLU → Linear(32,32)` = 1,632；`mask = c > 0`；mean 池化 + max 池化（空槽用 `Where` 置 −1e4 再 `ReduceMax`）→ `Linear(64,32)` = 2,080。作用：让"有没有这张牌"成为逐牌的非线性阈值特征，而不是线性系数。
- **B 通道（双线性丰度交互）**：`v = counts @ U`（U: 220×8，1,760），`v @ vᵀ` 上三角 = 36 维，再 `Linear(36,32)` = 1,184。作用：把"SneckoEye × 抽牌密度"这类**成对丰度交互**变成显式特征，成本 1.4 万 FLOPs。
- 两通道 + 原 32 维线性 → concat 96 → `Linear(96, 32)`（3,104）进原 `synergy_mlp` 的第 1 组。

合计新增 **约 13.3K**（+8.5%），宏观网 155,523 → ~169K；每候选前向 +约 0.5 MFLOP（候选 3–20 个、宏观决策约 48 次/局）⇒ 仍是微秒级，不影响实机。

### 4.2 兼容性（必须满足，否则不能热启）

- 新通道输出投影**零初始化**（沿用 `macro_scorer.py` 现有 `zeros_` 模式）⇒ t=0 打分逐位不变，可从 `best_macro.pt` / `latest_macro.pt` 热启；`graft_*` 扩一个"旧 220→32 → 新三分支"的分支。
- ONNX 算子为 `Gather / Concat / MatMul / Relu / Greater / Cast / Where / ReduceMean / ReduceMax`，与 `ai_model.onnx` 已有算子同类，Java ORT 支持风险低；但**必须实测**（见 4.3）。

### 4.3 验收（按顺序）

```bash
python -m pytest slay_next/tests -q                      # 218+ passed
python tools/test_macro_feature_parity.py                # 三端特征位对拍
python -m slay_next.export.export_onnx --ckpt ...        # MAX_EXPORT_DIFF 2e-3 / SANITY 5e-1
python scripts/check_onnx_contract.py --for-build        # 必须 ai 460 / macro 791 / critic 420
python tools/paired_ab.py ...                            # J3，150 代双臂
```

外加：Java 侧用 golden 三候选做 ORT 打分对拍（容差 1e-4），确认新算子不掉精度、不抛异常。

### 4.4 反例与止损

J3 配对差 CI 含 0 ⇒ 关掉该通道（A/B 独立消融），把额度转给 P2，并把结论写进 `docs/STATE.md`。**不要**因为"参数变多了"就留着。

### 4.5 词表死槽（P1b，独立臂，不与 P1 混）

槽数**不能就地放宽**：`220 = 110×2` 已经把 `[14:234)` 占满，槽 110 会写进遗物区（234..），三端都会脏。合法做法只有两种：

- (i) **重排词表**：把 23 个死槽（诅咒/特殊牌）塞进 110 槽内。**没有空位可用**：槽 0..109 共 110 个、每个都至少有一枚牌名，而且是跨角色共用同一槽号（槽 10 同时是 `BRUTALITY` 与 `BULLET_TIME`）；150 个冠军卡组只触及其中 74 个槽，所以"挤掉从未被选过的槽"是可行的置换规则，但那是**换信息**而不是腾挪。并且改词表 = 同一个位现在代表另一张牌 = **obs 语义变更 ⇒ 同样要新纪元**（不是"obs 语义不变"），必须独立臂。
- (ii) **不管它**：改由 8 维 deck stats 覆盖诅咒计数（先确认 `compute_deck_macro_stats` 是否有 curse 维；若无则加一维，同样动 obs 语义，需新纪元）。

**建议**：(i) 只有在 J1 显示"诅咒牌对打分有判别力"时才做；否则记录为已知缺口，不做。

---

## 5. P2 战斗网宽度（1.5 天 + 2 夜）

目标配置：**6L / 384 / dff1536 / h8 = 11,883,168**（3.11x），fp32 **47.5 MB**，ORT CPU 13.49 ms（+1.58x）。

前置（必须同批做，否则扩不起来）：**arch 单点化**

- 新增 `slay_next/models/arch.py`：`BATTLE_ARCH = {...}` + `resolve_arch(name)`；
- `train_coevolution.py` 增 `--battle-arch {d256l4,d384l6,d512l6}`，checkpoint 写入 `arch` 字典；
- `slay_next/export/export_onnx.py:96` 改为读 checkpoint 的 `arch`；
- 清掉 §1.2 列出的 14 处硬编码（`benchmark_speedup.py` / `battle_benchmark.py` / `train_long_run.py` 一并改）。

训练代价估算：现状 batch 86.7 s = rollout 52.2 + learner 34.5（battle 32.5），3.1x 参数 ⇒ learner 约 70–95 s，**每批 125–150 s，吞吐 2441 → ~1500 games/h**。

门禁：

1. J3（150 代双臂、配对）过；
2. **实机延迟门**：5 实例并行下 p95 ≤ 15 ms/step（用现有 Java 推理路径实测，不是 torch）；不过则退回 `6L/256 = 5.40M`（1.41x，延迟 10.70 ms）。

反例：参数 ×3.1 但 J3 CI 含 0 ⇒ 停止扩容，写"容量非瓶颈"结论，转做 §10 的并行工单。

---

## 6. P3 条件触发：MCTS 叶值的 20 卡窗口（3 天 + 整夜重训）

现状：34.3 张的卡组，叶值只看前 20 张（`full_run.rs:2300`），后 14 张对价值完全不可见；而后期强卡（`DemonForm+`、`SneckoEye`）恰恰常在 20 张之后。

**触发条件（不满足不做）**：J1 通过 **且** 新探针显示 MCTS 叶值误差随 |deck| 单调上升（按 |deck| 桶统计 MSE）。

做法（需要新纪元，因为 460 观测语义变了）：把 `[96:256)` 的 20 卡窗口改成"20 卡 id + 剩余卡片的聚合摘要槽"——例如用窗口内 4 个槽承载"剩余牌按 8 个类别的计数"，其余 16 槽保留卡牌 id。改动面：Rust `fill_macro_obs` + Java `StateEncoder:419-437` + Python `engine_version` 与 `SIM_VERSION`，**六副本同步**，全量重测基线（42.98 那套身份三元组作废）。

这是全计划里最贵的一步，所以排在最后、且只在有证据时做。

---

## 7. 三端与契约影响

| 阶段 | Python | Rust 引擎 | Java Mod | ONNX 契约 | 新纪元 | 需重测基线 |
|---|---|---|---|---|---|---|
| P0 | 新探针 | — | — | — | — | 否 |
| P1 / P1b | 改模型 + graft | — | （P1b 才动词表） | 不变 460/791/420 | 否（P1b 若动 stats 则**是**） | 否 |
| P2 | arch 单点化 | — | — | 宽度不变 460/791/420 | 否 | 否（换权重血统需同种子重测） |
| P3 | 观测布局 | **是** | **是** | 460 → 460+（或窗口重定义） | **是** | **是** |

---

## 8. 工时与排期

| 阶段 | 实现 | 验证 | 墙钟 |
|---|---|---|---|
| P0 | 0.5 d | 探针报告 | 0.5 d |
| P1 | 1 d | 1 夜双臂（约 4 h/臂） | 1.5 d |
| P1b | 0.5 d | 1 夜双臂 | 1 d |
| P2 | 1.5 d | 2 夜双臂 + 实机延迟 | 2.5 d |
| P3 | 3 d | 1 夜整夜训练 + 两批门测 | 4 d |

合计约 6–8 天 + 4 夜，且 P2/P3 都取决于 P0/P1 的判据。

---

## 9. 不做清单（默认拒绝，除非有新证据）

- **不加层数**：25 个 token 的序列，4→6 层只 +41% 参数、+25% 延迟，表征不变。对比表见 §1.1。
- **不加 dropout / weight decay**：数据由自博弈持续生成，正则不是瓶颈（`macro_scorer.py` 现 `dropout=0` 是有意的）。
- **不在实机加搜索**：5 实例共享 CPU，实机 1.78 ms 的预算会被 300+ sims 吃光。
- **不在 P1 里顺手改词表/改 stats**：一次只动一个变量，否则 J3 无法归因。
- **不为了让 Recall 出现而加先验**（既有红线）。

---

## 10. 与其它工单的关系

- 与 `2026-10-18-optimization-pass.md` 三项（宏观 hp 项、IS 估计器、冠军 loadout）**并行且互不阻塞**；若那三项给出大改善，P2 顺延。
- 与 T10（心胜价值头，`docs/plans/2026-10-29-handover-tasklist.md`）**正交**：T10 改目标，P1/P2 改容量。
- 每个阶段结束立即 git commit（三执行纪律"相位末提交"）。

---

## 附录 A：本文引用的实测数据（可复现）

| 事实 | 值 | 来源 |
|---|---|---|
| 部署 tag / 纪元 | `coevolve-20k-step8192-act4` / `fidelity36-act4-heart-epoch2` | `mod/src/main/resources/buildinfo.properties` |
| 战斗网参数 / 延迟 | 3,756,317 / 1.78 ms（ORT CPU batch1） | ONNX initializer 求和 |
| 宏观网参数 | 155,139（788 残骸）/ 155,523（791） | 同上 |
| 冠军卡组规模 | 150 个，均值 34.3 张（中位 34、max 42），**100% > 20** | `checkpoints/coevolution/champion_decks.json` |
| 去重卡种 | 均值 20.7、最大 26 | 同上 |
| 词表死槽 | 133 个槽（0..132）；**91 个原始键**归并为 **23 个槽 ≥ 110**，0..109 全部被占用 | `mod/src/main/resources/macro_obs_cards.json` |
| 被静默丢弃的牌 | 86 / 5139 = **1.7%**（Regret 52 / RitualDagger 14 / Writhe 14 / Parasite 6） | 同上 |
| 计数饱和 | 150 个卡组中 **0 次** 达到 7 | 同上 |
| 扩容延迟标价 | 6L/384 = 11.88M / 13.49 ms（1.58x） | torch CPU 4 线程实测 |

## 附录 B：本轮否定掉的候选（写下来免得下次重做）

| 候选 | 否掉的理由 |
|---|---|
| 加层（4→6，宽度不变） | +41% 参数只换来 +25% 延迟，25 token 用不到更深 |
| 把宏观网 128→512 | J2 离线拟合先验：791 维输入上 128 宽已接近线性上限，先量再加 |
| 直接扩卡组观测到全 133 槽 | 220 槽已占满 `[14:234)`，就地放宽会覆盖遗物区 |
| 给卡组加手工 synergy 特征 | 违反"不加先验"红线；B 通道是**可学习**的双线性，不是查表 |

---

## 11. 复核（2026-10-29 12:57，实施前；数字全部本轮复算）

### 11.1 核对成立的部分

| 断言 | 复算结果 |
|---|---|
| 参数 3,756,317 / 155,139 / 62,209 = 3,973,665 | 是 —— ONNX initializer 元素和，逐位一致 |
| `deck_embed = Linear(220, 32)` | 是 —— `slay_next/models/macro_scorer.py:348` |
| `slot < 110` 两端守卫 | 是 —— `train_coevolution.py:701`、`:2556`、`MacroEncoder.java:372` |
| 冠军卡组 150 个 / 5139 张 / 均值 34.26 / 100% > 20 | 是 —— 中位 34、max 42 |
| 被静默丢弃 86 张 = 1.67%（Regret 52 / Writhe 14 / RitualDagger 14 / Parasite 6） | 是 —— 逐张重算 |
| 单卡最多 6 份，未达 +1/7 的 cap 1.0 | 是 |
| MCTS 叶值只看 20 张 | 是 —— `full_run.rs:2300` `for c in deck.iter().take(20)`，写 obs[96..256]（20×8） |
| 硬编码 arch 7 处 + `export_onnx.py:96` | 是 —— 另有 `train_long_run.py` 与两个 benchmark（§1.2 已列） |

### 11.2 必须改的六处

**(c1) 词表数字要写准。** 不是"26 条映射"：是 **91 个原始键**（大小写/拼写变体）落在槽 ≥110，归并为 **23 个槽（110..132）**。已在上文 §1.3(b) 与附录 A 改正。

**(c2) P1b(i) 的"压进空位"不成立，而且它同样是新纪元。** 槽 0..109 共 110 个，**每个槽都至少有一枚牌名**，且跨角色共用槽号（槽 10 同时是 `BRUTALITY` 与 `BULLET_TIME`）；150 个冠军卡组只触及其中 74 个槽。所以只能"挤掉从未被选中的槽"——那是**换信息**，不是腾挪。更要紧的是：改词表意味着同一个位现在代表另一张牌，**obs 语义变了**，与 §4.2 的"obs 语义不变"矛盾，必须按新纪元处理（否则又是一次 788/791 式的血统混用）。已在上文 §4.5 改正。

**(c3) J1 的打分器选错了。** `MacroScorer` 是 **candidate-conditional** 打分器，输入 (obs, descriptor)，**没有"给这个卡组打分"这种输出**。要测卡组价值只能用 ① `macro_critic` 的 V(obs)（420 维，比 423 少 3 个 key），并且 ② 把 hp/gold/floor/relic 固定在同一个上下文，否则量到的是遗物和血量，不是卡组。J1 应写成"固定上下文下 V(obs) 的配对差"，并承认它继承 critic 的 83%-hp 目标偏差。

**(c4) J1 的真值成本没有定价。** 24 对 × 30 个配对种子 ≈ **8 小时仿真**，而今天真正有"实测胜率差"的只有两组：`+SneckoEye` 的 0/90 → 2/36（Fisher p≈0.43）与 4/24 赢家池 6/12。§2.2 的"Spearman ≥ 0.5，≥24 对"用现有真值凑不出来。建议拆成：
- **J1a（表征，已交付，0 成本）**：不碰仿真，只量表征是否塌缩 → `tools/probe_deck_representation.py`；
- **J1b（仿真真值）**：只在 J1a 红灯、且愿意付 8 小时时做；pair 数降到 8–12、每对 30 种子，报配对 CI 而不是 Spearman。

**(c5) P2 的延迟表混了口径，还漏了三条更便宜的路。** 8.54 / 13.49 ms 是 **torch CPU 4 线程**，部署是 **ORT 1.78 ms batch1**（同模型差 6 倍）；"实机 p95 ≤ 15 ms"相对 1.78 ms 的现状松到等于没门。P2 之前必须先做：① 把候选 arch 导出 ONNX、**用 Java 推理路径**测 p95；② 先量 ORT graph-opt / fp16 / `intra_op_num_threads` 能白拿多少——若 fp16 给 1.5–2x，11.9M 参数可能直接落回今天 1.78 ms 附近，"3.11x 参数换 1.58x 延迟"这个前提就不成立。

**(c6) J3 的样本量写不出 +0.5 层。** 30 个固定种子的配对分辨率是 **5.7 层**（`2026-10-29-epoch5-curriculum-verdict.md` §7：配对 sd 12 层）；2 层要 ~280 个种子，0.5 层要 ~4000 个。150 代双臂天天跑也只能分辨 ≥6 层。所以 J3 的判据要改成**可测的二值 funnel 配对**：100 个种子下 `act3_clear` / `heart_win` 的 ±10pp 量级变化 + 同向 `mean_floor`，写成"CI 是否排除 0"，不是"+0.5 层"。容量类改动的判据不许单独放宽。

### 11.3 增：本轮实测出的、决定 P1 形态的关键事实

新增探针 `tools/probe_deck_representation.py`（配套 `tests/test_deck_representation_probe.py`，6 passed），在 150 个真实冠军卡组 + 三个检查点上实测：

| 检查点 | deck_embed 有效秩 | 输入云有效秩 | 卡组云有效秩 | 保留比例 | spread/mean |
|---|---|---|---|---|---|
| `checkpoints/coevolution/best_macro.pt` | 12.0 / 32 | 7.3 / 220 | **1.5 / 32** | **20%** | 62% |
| `checkpoints/coevolution/latest_macro.pt`（部署血统） | 3.5 / 32 | 7.3 / 220 | **1.1 / 32** | **15%** | 33% |
| `scratch/ep9_verify/latest_macro.pt` | 12.0 / 32 | 7.3 / 220 | **1.5 / 32** | **20%** | 62% |

有效秩 = 参与率 `(Σs²)²/Σs⁴`，在**去中心化**的云上算（不去中心化会得到恒等于 1 的假结论：所有卡组共享 5 张打击 4 张防御这个大公共分量）。

四条结论：

1. **瓶颈不是 32 这个宽度。** 输入云有效秩只有 7.3，`deck_embed` 矩阵本身的有效秩是 3.5–12 —— 32 维理论上装得下 7.3 维，实测却只保住 15–20%，说明**是学到的投影在塌缩**，不是维度不够。⇒ P1 验收必须加**表征判据**（"deck 分支有效秩朝 7.3 上升"，秒级可测）；否则 J3 无差异时你分不清"表征够用"还是"表征没被用起来"，而三通道（+13.3K）很可能在同样的塌缩动力学下继续塌缩。
2. **诅咒确实恒等于 0。** `+Regret` 让卡组向量移动 **0.0000**（槽 121 被 `slot<110` 丢掉）。这就是"1.7% 被丢弃"的硬证据：网络今天对诅咒完全盲。
3. **`SneckoEye` 是遗物，不在卡组分支里。** 它走 `obs[234:412]` 的 relic 通道。"给 0/90 的卡组补 SneckoEye → 2/36"这条实验**不能**用来论证卡组分支容量，它是遗物通道的收益；§1.3 推论与 §2.1 反证表都没把这两条分开写，容易误归因。
4. 反向信号：`+DemonForm` 只让卡组向量移动 0.14× 中位卡组间距离，`+Clash` 0.09×、`+Impervious` 0.09×、`+Reaper` 0.10× —— 定义性单卡比垃圾卡只显眼 1.5 倍。但 ±1 张在 34 张里只占 3% 质量，"位移小"本身不算缺陷；真正要看的是**排序能否把好卡组排前面**，那需要 J1b 真值。

### 11.4 并入本轮改造的方式

- **已并入（本轮交付）**：P0 的一半 —— `tools/probe_deck_representation.py` + `tests/test_deck_representation_probe.py`（6 passed），三个检查点实测如上，结论进 `docs/STATE.md`。
- **P1 形态改为**"DeepSets 通道 + 有效秩验收"：除 J2/J3 外加表征门（有效秩 ≥ 5），否则三通道会重复今天的塌缩。
- **P1b 明确为新纪元**，且排在 P1 过 J3 之后，不是 J1 之后。
- **P2 前置改为"先量 ORT 与 fp16 / graph-opt"**，把 torch 的 13.49 ms 从判据里删掉。
- **P3 不动**（仍是"有证据才做"；但 460 观测语义变更 + 六副本 + golden 重生成需要活游戏，3 天估低了）。
- 定位：本计划**不抢 GPU**（P0 全 CPU、秒级），可与 T11 训练长跑、同种子基线重测并行；真正抢 GPU 的是 P1/P2 的双臂。
