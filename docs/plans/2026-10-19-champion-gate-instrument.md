# 冠军门禁的仪器修复：有偏口径 + 跨纪元封存基线 (2026-10-19)

## 0. 结论先行

这一轮把「为什么 epoch 4 从来没有产出过新冠军」查清了，是**两个测量仪器缺陷**，不是模型不行：

1. **口径有偏**：记录在案的 `best_score`（44.37）测的是 checkpoint 里持久化的 30 个 caliber 种子，而这套种子**当初就是用来挑选现在这个部署冠军的**。同一批权重换个从没参与过选择的独立种子集（`20261001+7*i`）就变成 **37.87**；而所有后代臂在独立集上反而比冠军高。
2. **跨纪元比较**：`best_score` 有 `best_score_epoch` 守卫，但 100 种子的 sealed 基线**没有**。部署冠军 checkpoint 里带着 `best_sealed_floor=45.0`（在 `fidelity36-act4-heart-epoch2` 下测的），而每个臂保存时都会把 `sim_version` 重新盖成当前纪元，于是这个 45.0 变成了「epoch 4 的测量值」，Gate 2 要求 `avg_sealed > 45.0` —— epoch 4 下没有任何模型能过。

两处都已修：新增 `--caliber-seeds independent`（且强制显式 `--best-score` 重新基线化）+ `best_sealed_epoch` 溯源戳与自动复位。

## 1. 实测证据：独立种子上 is1 显著强于部署冠军

`tools/paired_ab.py --games 30 --workers 12 --mode search`（同一批 30 个配对种子，search 模式固定 Java-parity 调度，所以臂间等强）：

| 臂 | 平均楼层 | Act-3 通关 | Act-4 入口 | 碎心 |
|---|---|---|---|---|
| deployed (`checkpoints/coevolution/best_*`) | 37.87 | 8/30 | 0/30 | 0/30 |
| hold1 | 39.97 | 7/30 | 1/30 | 0/30 |
| **is1** | **41.77** | 6/30 | 1/30 | 0/30 |
| me4 | 40.47 | 6/30 | 0/30 | 0/30 |
| clean1 | 39.67 | 7/30 | 2/30 | **2/30** |

配对检验（vs deployed）：

- **is1: +3.900 层，SE 1.568，95% CI [+0.686, +7.114] → 显著**（per-seed 优 14 / 平 9 / 劣 7）
- me4 +2.600，CI [−0.487, +5.687] → 不显著
- hold1 +2.100，CI [−2.491, +6.691] → 不显著
- clean1 +1.800，CI [−3.452, +7.052] → 不显著（但拿到 2 次真实碎心，30 局无钥匙赠与）

⇒ **我们手上已经有统计上强于部署冠军的权重，只是被有偏门禁挡住了**。注意 is1 的 Act-3 通关数（6/30）并不比冠军（8/30）高，它是靠「走得更深」赢的；**目标口径（碎心）上 clean1 反而是唯一有胜场的臂**。所以本轮只把「仪器」修好，冠军是否替换留给下一次门禁 + 实机门测裁决。

## 2. 修复内容

### 2.1 `--caliber-seeds {checkpoint,independent}`

- `independent` 用 `--caliber-seed-base/step/count`（默认 `20261001`/`7`/`30`）生成种子，和 `tools/eval_sim_search.py`、`tools/paired_ab.py` **完全同一批种子**，记录下来的 `best_score` 可以直接和离线配对 A/B 证据对照。
- 使用 `--caliber-seeds independent` 时**必须**显式给 `--best-score`，否则 argparse 直接报错退出：防止把「有偏口径的数」和「无偏口径的数」悄悄混进同一个门禁。
- 例外：从**已经**以 independent 口径记录过的 checkpoint 继续训练时（`eval_caliber_instrument == "independent"`）不必再给 `--best-score`，因为基线随 checkpoint 一起加载，仍在同一仪器上。
- checkpoint 新增 `eval_caliber_instrument` 字段；继承时保持独立口径，不会被「顺手」写回 checkpoint 口径。

### 2.2 sealed 基线纪元溯源

- 每个保存点新增 `best_sealed_epoch: SIM_VERSION`（共 10 处）。
- 载入时若 `best_sealed_epoch != SIM_VERSION`（含缺失 = 来源不明）且基线非零 → 复位成 `0.0/0.0` 并打印原因。Gate 2 于是自动「引导」出该纪元的第一个冠军，而不是永远和跨纪元数字比较。
- 决策抽成纯函数 `sealed_baseline_reset(floor, win_rate, ck_sealed_epoch, sim_version) -> (floor, win_rate, reason)`，单测 `tests/test_caliber_instrument.py`（6 项）。

## 3. 附带的观测：为什么长跑普遍掉 Act-3

15 条长跑日志的首/末三分之一 Act-3 EMA（`tools/run_report.py`）：

```
deck4   54.5 -> 37.6 (-16.9)    clean1 25.2 -> 16.8 (-8.4)    me4 25.8 -> 18.3 (-7.5)
ep4     36.4 -> 29.5 (-6.9)     elite1 31.7 -> 27.2 (-4.5)    deck6 35.5 -> 31.5 (-4.0)
recall3 29.3 -> 26.3 (-3.0)     elite4 26.8 -> 24.5 (-2.3)    is1  26.5 -> 24.3 (-2.2)
hold1   27.0 -> 25.9 (-1.1)     hold2  25.8 -> 24.9 (-0.9)    elite2 27.6 -> 26.7 (-0.9)
elite3  26.8 -> 26.7 (-0.1)     boss1  26.4 -> 26.2 (-0.2)    ep6(run2) 32.2 -> 31.2 (-1.0)
```

几乎每条长跑都在掉，掉幅与跑法与长度相关，最强的掉幅出现在 `--macro-is-ratio` 臂（clean1 −8.4、me4 −7.5）；而 `hold1/hold2/elite2/elite3/boss1`（冻结 deck-φ、无 IS）基本持平。**这不等于「能力退化」**：同一批权重在独立种子 search 评估里 me4 40.47 / clean1 39.67 都还在冠军之上。训练期 EMA 是**无搜索的自博弈口径**，会随探索温度、教师比例、ε 混合一起漂移，拿它当能力指标会误判。⇒ 今后判断能力一律用独立种子 search 评估（`tools/paired_ab.py`），训练 EMA 只当过程音量。

## 4. 附带的观测：药剂确实在用

新增 `[RUN]` 的 `potions played/legal` 遥测与 `tools/diag_potions.py`。冒烟测量（deployed，pure 模式 2 局）：Act 1 有 37 次「药水可用」的战斗决策，实际喝了 6 次（16.2%），每局约 3 瓶。**「智能体不会喝药」这个假设被排除**，不需要为它做专门课程。测量口径：动作 50..74 是 5 槽 × 5 种药水，75 是结束回合，所以 mask 是唯一真值。

## 5. 顺带发现的第二个「仪器假账」：deck 潜力从未进入奖励

在读奖励组装代码时发现：当 `--macro-deck-potential` 被配置时，`play_coevolve_game` 走的是 `if _deck_phi is not None` 分支，它算出了每一步的 `phi(deck)`、写进 `P_aux@Act4` / `[PHI/deck]` 遥测——**然后什么也没做**。真正把 φ 写进 `step_rewards` 的 `apply_heart_potential()` 调用只存在于 `elif`（aux 头）分支里。

后果：

- 所有「带 deck 潜力」的臂实际训练目标是 `floor + hp + 稀疏 +3.0`，**没有任何塑形**；
- `[REWARD] ... heart_potential=3.00 source=deck` 与 `[PHI/deck]` 遥测都在声称一个不存在的奖励项；
- 「冻结 vs 中途中拟合」（hold1 vs elite4）**比较的是两个完全相同的目标函数**，所以 `2026-10-18-learned-deck-potential.md` 里「冻结更好」的结论无效（那是噪声）；
- `--macro-heart-potential` 在配置了 deck 潜力时是死的。

已修：deck 分支现在同样调用 `apply_heart_potential()`（`phi(s) = coef * P(heart|deck)`，终止项 `coef` 在碎心时），并写入 `reward_terms["phi_source"] = "deck"`。`--macro-heart-potential 0` 仍是保留读数、关闭塑形的对照开关。

单测 `tests/test_deck_potential_shaping.py` 钉住三件事：deck 分支确实设了 `phi_source`；塑形后的步奖励与未塑形的 `floor+hp+win` 不逐位相同；差值恰好等于 `γφ(s') − φ(s)`（telescope 不变式）。

## 6. 部署身份快照：`deployed_macro.pt`

晋升新冠军会立刻打破 `tests/test_purge_priority_parity.py::test_macro_critic_onnx_parity`——它拿 `mod/src/main/resources/macro_critic.onnx` 去比 `checkpoints/coevolution/best_macro.pt`，而这两者只在「刚部署完」时才一致。冠军和部署是两个事件，混在一起会让「晋升冠军」这个机制本身被测试禁止。

改为比对部署快照 `checkpoints/coevolution/deployed_macro.pt`（部署时从当时冠军复制），缺失时才回退到 `best_macro.pt`。实测：快照与 mod 内 ONNX 的 `max|Δ| = 3.8e-06`，即当前 mod 资源确实是纪元 2 冠军导出的。

## 8. 复现命令


```powershell
# 独立种子上做多臂配对 A/B（冠军裁决的唯一权威仪器）
.venv\Scripts\python.exe tools\paired_ab.py --games 30 --workers 12 --mode search `
  --baseline deployed `
  --arm "deployed|checkpoints\coevolution\best_macro.pt|checkpoints\coevolution\best_battle.pt" `
  --arm "is1|scratch\is1\latest_macro.pt|scratch\is1\latest_battle.pt"

# 用独立口径跑训练，让门禁能真正记录冠军
.venv\Scripts\python.exe slay_next\training\train_coevolution.py ... `
  --caliber-seeds independent --best-score 37.87

# 药剂使用率
.venv\Scripts\python.exe tools\diag_potions.py --games 30 --workers 6 --mode pure `
  --arm "deployed|checkpoints\coevolution\best_macro.pt|checkpoints\coevolution\best_battle.pt"
```

## 9. 下一步

1. `scratch/champ1`（1024 局，热启动 is1，独立口径，`--best-score 37.87`，`--eval-every 4`）：第一次 eval 若 >37.87 则 Gate 2（100 sealed 种子，基线已复位 → 自动通过）会写下**纪元 4 的第一个冠军**。
2. 冠军写入后必须过实机门测（`scripts/deploy_model.py --tag` + `scripts/real_gate.py --batches 2 --games 25`）才算部署。
3. 长跑 Act-3 掉点的机制仍需归因：`--macro-is-ratio` 是首要嫌疑（clean1/me4 掉幅最大），但它同时是 is1 拿下独立种子 +3.90 的原因 —— 需要用「IS 臂 vs 非 IS 臂」的**独立种子配对 A/B** 裁决，不能只看训练 EMA。
