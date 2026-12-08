# 卡组表征：220 个卡数槽进来，3 个自由度出去

状态：**诊断完成，改造未开工**（2026-10-31 夜）。判据已预注册在 §4，代码改动排在
今晚 6 万局长跑之后，避免与它抢 CPU、也避免污染正在跑的那条曲线。

## 0 一句话

宏观策略看卡组的唯一通道是 `slay_next/models/macro_scorer.py:348` 的一层
`nn.Linear(220, 32)`，作用在 `obs[14:234]`（220 个卡数槽）。实测这层在 1182 个真实
卡组上的输出只有 **3.11 个有效自由度**（输入自身有 6.34 个），而训练 5000+ 局之后
这个数字**一点没变**（4.12 / 3.11）。也就是说「卡组质量是墙」这件事，在表征层面
有一个可以指认的机制：策略根本没有足够的分辨率去区分一个好卡组和一个坏卡组。

## 1 怎么量的

`tools/deck_repr_rank.py <checkpoint> --dumps 1200`：

1. 读 ckpt 的 `deck_embed.weight`（32×220），算 stable rank（‖W‖_F² / ‖W‖₂²）与
   participation ratio（(Σσ²)²/Σσ⁴）；
2. 从 `_sts_instances/p*/obsdump.jsonl` 取真实决策的 `obs[14:234]`，去重得到 1182 个
   不同的真实卡组；
3. 把卡组直方图过一遍 `deck_embed`，对中心化后的 32 维嵌入再算 stable rank / PR /
   前 1、2、4 方向的方差占比；
4. 对**输入本身**做同样的谱分解，给出天花板 —— 如果输入只有 2 个方向，投影塌缩就
   不是 bug。

## 2 结果（2026-10-31 实测）

| 量 | `scratch/ep12/latest_macro.pt` | `scratch/long20/latest_macro.pt` |
| --- | --- | --- |
| deck_embed 权重 stable rank（满分 32） | 4.11 | 4.12 |
| 权重 participation ratio | 11.91 | 11.98 |
| 1182 个真实卡组的嵌入 stable rank | **3.11** | **3.11** |
| 嵌入 participation ratio | 6.59 | 6.63 |
| 嵌入 top-1 方差占比 | 32.2% | 32.1% |
| 嵌入 top-4 方差占比 | 62.7% | 62.4% |
| 输入自身 stable rank（天花板） | 6.34 | 6.34 |
| 输入自身 participation ratio | 15.70 | 15.70 |
| 直方图方差 → 嵌入方差 | 4.796 → 0.364（保留 7.6%） | 4.796 → 0.362（保留 7.5%） |

三条判读：

- **不是完全塌缩**（不是 1 维），但 32 维里实际在动的只有 3 个方向，且第一个方向
  独占约三分之一的方差。卡组以「大致三个数」的身份进入策略。
- **训练不会改变它**：ep12（4612 局）与 long20（5500+ 局，20 sims）的四个数字几乎
  逐位相同 ⇒ 这不是「还没学出来」，是这层结构的重参数化自由度被任务梯度用不到。
- **输入的天花板是 6.34**，所以 3.11 不是数据的极限；把 220→32 换成能吃非线性、
  并且被鼓励张开的方向，理论上还有约一倍的分辨率。

与既有证据链的关系：Epoch 4 的分解早就把瓶颈指到「卡组构建，不是操作」
（`docs/plans/2026-10-18-deck-building-curriculum.md`）；同一副 22 张牌未升级在
Act-2 Slavers 0.8% vs 全升级 80%（`docs/plans/2026-10-30-leaf-attribution.md` §7 /
`2026-10-31-upgrade-economy.md`）。这两条说的是「卡组很重要」，本节说的是「策略
看不清卡组」。

## 3 不是结论的部分（必须说清）

- 相关系数未知：没有测过「嵌入的秩」与「分层数」的关系。秩低可以是因为任务只需要
  三件事（比如卡组大小、平均费用、攻防比），也可以是梯度懒惰。§4 的干预就是去分辨
  这两种解释。
- `obs[14:234]` 是卡数直方图，本身丢掉了卡与卡之间的协同（比如 Demon Form +
  Snecko Eye 是两件单独都平庸、合起来很强的组合）。加宽嵌入**不能**恢复被直方图
  丢掉的组合信息；要那条路得换表示（DeepSets / 组合特征），成本高一个量级。本文件
  只处理「现有表示没被用满」。
- 32 维嵌入之后还有 `concept`/`deck_stat` 之类的其他输入，本文件只量了 deck_embed 一条
  通道；它是不是唯一的卡组信息通道，要看 `macro_scorer.py` 的 forward 拼装。

## 4 预注册（写于 2026-10-31，改动前；同日按实现修正一次）

干预：**环境变量 `STS_DECK_EMBED`**（默认 `linear`，与现状逐位相同）。`mlp` =
`Linear(220,128) → GELU → LayerNorm(128) → Linear(128,32, bias=False)`，约 3.3 万
额外参数。用环境变量而不是 CLI flag，是因为 `MacroScorer` 有 **6 个构造点**（train /
eval / shared / export / critic 侧），逐个透传会让这个开关散在 6 个地方；环境变量对
`spawn` 出来的 worker 自动继承，且已写进 checkpoint 的 `provenance.deck_embed`
（`training_provenance()`），所以两条臂「命令行相同但结构不同」这件事不会静默。

原计划的 `--deck-rank-weight` 正交化惩罚**推迟**：先把「结构」这一个变量测干净，
再谈正则。一次只动一个东西。

判据分两步，**第一步不过就不跑第二步**：

1. **表征**：从 `scratch/ep12` 热启、3000 局、20 sims、其余与今晚长跑同配置；跑完用
   `tools/deck_repr_rank.py` 量新 ckpt，激活 stable rank 必须 **≥ 5.0**（linear 现状
   3.11–3.70，输入天花板 6.34）。不过线 ⇒ 说明这个结构本身不是瓶颈，写进 §5 收工。
2. **楼层**：跑同一个 3000 局配方的 `linear` 对照臂（同起点、同种子、同局数），两条臂
   各用 `tools/eval_sim_search.py --games 100 --mode search --search-prior on
   --seeds-file data/confirm_seeds_100.json` 评测，判据 = 配对差 CI 排除 0 且
   **≥ +2.0 层**（A/A 噪声底是 1.1 层，见 `docs/gate-panel.md`）。

两条纪律：只改 `STS_DECK_EMBED` 一个变量；3000 局的对照只能判「有没有打崩、方向对不对」，
要判决「值多少层」需要 ≥ 2 万局（`docs/plans/2026-10-31-training-budget.md`）。

### 4.1 落地时顺手量到的一件事（不是结论，是上界感）

随机初始化（未训练）的 mlp 编码器在同样 298 个真实卡组上给 **4.64**（linear 同一批
3.70），且输出保留的直方图方差从 0.076 升到 0.78（后者含 LayerNorm 的尺度效应，不可
直接比）。⇒ 结构本身在**训练之前**就能张开到 4.6，5.0 的门槛不是空想；但也就差一点，
所以这条实验是「值不值得再投入」的判据，而不是必胜的赌注。
## 4.3 判决：三条臂都没过判据 ①，编码器宽度不是瓶颈（2026-11-01 回填实测）

三条臂在 2026-10-31 21:07–21:42 跑完（各 2000 局，同一 `[KNOBS]`：`games=2000 batch=64 workers=48
policy_server=cuda mcts_sims=20 load_macro=scratch/ep12/latest_macro.pt macro_hp_mode=delta
scaffold_keys=3`，只有 `STS_DECK_EMBED` 不同），各评 100 个 `data/confirm_seeds_100.json` 种子、
量秩、配对：

| 臂 | 激活 stable rank（判据 ≥5.0） | 楼层 | vs linear 配对差 |
| --- | --- | --- | --- |
| `linear`（现状） | **3.56** | **40.72** | — |
| `mlp` | **4.86** | 39.52 | **−1.20 ± 1.17**（t=−1.03，95% CI [−3.49,+1.09]） |
| `tokens` | **2.29** | 40.06 | **−0.66 ± 0.98**（t=−0.68，CI [−2.57,+1.25]） |

（秩在 4000 条真实决策 / 3858 个不同卡组上量，输入天花板同批为 7.70；`linear` 同批 3.56、
`docs/plans/2026-10-31-card-value.md` 里的 3.11 是 1182 卡组那一批，口径差 0.45，同一回事。）

判读四条：

1. **判据 ① 三条全不过**：mlp 4.86 差 0.14，tokens 2.29 比线性更窄。mlp 的第一层权重秩是 42.26/128
   （随机初始化就能到 4.64），说明**容量确实张开了，是输出又被压回 32 维里的 4.9 个方向**。
2. **楼层点估计两条都更差**（−1.20 / −0.66），虽然都在 100 种子的噪声内（SE≈1.1 层），
   但 `mlp` 的 Act-3 通关 McNemar 是 **p=0.0525 且方向不利于 mlp**（6 vs 16）。
   ⇒ 没有任何一条支持「换宽编码器」。
3. **口径不变地第二次印证同一件事**：训练 2000 局之后 linear 的**激活**秩仍是 3.56（诊断批 3.11、
   long20 5500 局 3.11；注意 4.11–4.12 是**权重**秩，与激活秩不是同一个量）——**换结构不改秩，加训练也不改秩**。
4. 所以「卡组以约三个自由度到达策略」是**目标函数**的性质，不是这层网络的容量性质。
   要它张开，必须给卡通道一个**直接的监督信号**（卡价/卡组价），而不是换更宽的层。
   这条与同日复测的卡值标签（策略 top-1 48.5%、离线 per-card 表能到 56.5%）拼在一起才完整：
   见 `docs/plans/2026-10-31-card-value.md` §6。

**状态：换宽编码器这条线关闭**（`STS_DECK_EMBED` 保留，默认 `linear` 不变，供后来者复现）。
复现命令：

```
.venv/Scripts/python.exe tools/deck_repr_rank.py scratch/n2_decklin/latest_macro.pt  --dumps 4000
.venv/Scripts/python.exe tools/deck_repr_rank.py scratch/n2_deckmlp/latest_macro.pt  --dumps 4000
.venv/Scripts/python.exe tools/deck_repr_rank.py scratch/n2_decktokens/latest_macro.pt --dumps 4000
.venv/Scripts/python.exe tools/compare_evals.py scratch/n2_deckmlp.json scratch/n2_decklin.json --mcnemar --power
```

日志：`scratch/n2_decklin.log` / `n2_deckmlp.log` / `n2_decktokens.log` / `n2_rank_{lin,mlp}.log` /
`n2_decktokens_rank.log` / `n2_cmp_deck.log` / `n2_decktokens_vs_{lin,mlp}.log`。

## 5 复现

```
.venv/Scripts/python.exe tools/deck_repr_rank.py scratch/ep12/latest_macro.pt --dumps 1200
.venv/Scripts/python.exe tools/deck_repr_rank.py scratch/long20/latest_macro.pt --dumps 1200
```

## 6 状态

- 2026-10-31：诊断工具与本文落地。
- 2026-10-31 夜：`STS_DECK_EMBED` 与 mlp 编码器落地（`slay_next/models/macro_scorer.py`：
  `deck_embed_mode()` / `build_deck_embed()` / `graft_scorer_state_dict(deck_mode=...)`），
  跨结构热启双向都能 strict load（`tests/test_deck_embed_modes.py` 5 条）；两条 3000 局
  的臂排在今晚的队列里（`scratch/_deck_ab_chain.py`：等卡组厚度三臂跑完 → linear → mlp →
  各评 100 种子 → 量秩 → 配对），结果回填到 §5 之后新增的 §4.2。
## 4.2 第三种编码器：把 220 个槽位当集合读（2026-10-31 夜，待 A/B）

`STS_DECK_EMBED=tokens`（`DeckSetEncoder`，`slay_next/models/macro_scorer.py`）：每个槽位一个
学到的嵌入，加一个对 `log1p(count)` 的线性投影，得到 220 个 token；再用一个学到的 query 做
掩码注意力池化（只对计数 > 0 的槽位），与最大值池化拼接，过一层 `Linear(128 -> 32, bias=False)`。
参数 220×64 + 64 + 小头，远小于主干。

它与 linear/mlp 的关键区别不是容量，而是**归纳偏置**：Linear 只能沿训练数据实际变化过的方向
张开口子（这就是 3.11 的来源）；token 化之后每个槽位有独立参数、可以两两交互，池化也不再
把 32 个输出挤在直方图的主成分上。

**它为什么现在才做**：2026-10-31 的卡价值探针给出下游证据——宏观策略对候选卡的排序与引擎
定价的 top-1 一致率只有 6/24 = 25%（随机 33%），Kendall tau 均值 −0.083。也就是说卡这一路
的信息确实没有到达策略，问题不在「训练不够」而在「通道太窄」。见
`docs/plans/2026-10-31-card-value.md`。

**判据不变**（预注册）：① 激活 stable rank ≥ 5.0（`tools/deck_repr_rank.py` 会打印，且已支持
识别 token 编码器）；② `data/confirm_seeds_100.json` 上配对 CI 排除 0 且 ≥ +2.0 层。只改
`STS_DECK_EMBED` 一个变量，其余配置与两条既有臂逐字相同。

**已验证**：跨结构热启双向 strict load（6 条单测）、8 局冒烟端到端跑通、ONNX 导出成功
（`macro_model.onnx` 716,457 字节，数值校验通过）。
