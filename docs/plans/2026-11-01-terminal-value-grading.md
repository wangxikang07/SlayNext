# 终局值分级：第一次测量是坏的，第二次才配叫测量

2026-11-01。状态：实现完成、单测齐备；**第一版结论（「逐位相同 ⇒ 行为上不存在」）已作废**，
因为它比较的是同一份二进制。重测（同二进制、env 切换、100 配对种子）给出 **+1.17 ± 1.29 层**，
600 种子判定在跑（本文件 §4 给判据，跑完回填）。

## 0. 结论先行

| 版本 | 怎么做 | 结果 | 可信度 |
| --- | --- | --- | --- |
| v1（已作废） | 两个 pyd 目录各跑 1200 局 | 40.47 vs 40.47，`tied 1200` | **无效**：`tools/eval_sim_search.py` 在 worker 里重新把 ROOT 插到 `sys.path` 最前，`scratch/run_eval_staged.py` 指定的引擎被遮蔽，两臂是同一份二进制（`docs/plans/2026-11-01-flat-clairvoyance.md` §4） |
| v2（已作废） | 想用 `STS_TERMINAL_VALUE=legacy` 分两臂，但**漏了 env 前缀** | 39.16 vs 39.16，`tied 100` | **无效**：又一次同二进制。已在工具里加 `[SIM-EVAL] switches:` 自证行 |
| v3（有效） | 同一份 pyd，`STS_TERMINAL_VALUE=legacy` / 默认，100 个 `data/confirm_seeds_100.json` 配对种子 | **39.16 vs 37.99，配对 +1.17 ± 1.29**（CI [−1.36, +3.70]，32 胜 / 31 负 / 37 平，act3 clear 16 vs 18，mean hp 5.6 vs 8.9） | 有效但**功效不足**（100 种子的 CI 半宽 ±2.5 层），只能读出「方向为正」 |

⇒ 先说清楚：**我上一次给出的「1200 局逐位相同、序保持、已被证否」是错的**，错在测量工具，不在结论本身。
新值在这里**不是**旧值的序保持变换，见 §2。

## 1. 为什么第一次是坏的（两个 bug，都在工具里）

1. **staged 引擎臂从来没被用上**。`tools/eval_sim_search.py:17-19` 先把 `ROOT` 插到 `sys.path` 最前再
   `import sts_rust_engine`；`--workers` 用 `ProcessPoolExecutor`（Windows spawn），每个 worker 重新 import
   该脚本又把 ROOT 插到最前 ⇒ `scratch/run_eval_staged.py` 加的候选目录被挤掉。修法：脚本自己认
   `STS_ENGINE_DIR`（在 import 之前插入）并打印 `[ENGINE] <path>`，每个 worker 自证。
   这次实验里 5 个单元（flat_ground / flat_reseed / flat_shuffle / tree_ground / tree_reseed）
   **输出逐位相同**（42.44/42.44/42.44/39.16/39.16），正是这么暴露的。
2. **第二次 A/B 忘了 env 前缀**。命令里写了 `STS_TERMINAL_VALUE=legacy` 才算数，我在编排两臂时漏了，
   于是又是同二进制对比，`tied 100`。修法：`[SIM-EVAL] switches: engine_dir=... terminal_value=...
   hidden_info=... leaf_det0=...` 每次运行打印一次，任何一臂忘记开关都会出现在自己的日志里。

两条教训合并成一条纪律：**任何 A/B 必须先看到「两臂确实不同」的自证行，再看数字**。

## 2. 它不是序保持（代数 + 一个被实验抓到的反例）

旧值与新值都只依赖 `(hp_kept, damage_ratio, turns, self_hp)`，但**权重变了**：

| 情形 | 旧 | 新 | 同序？ |
| --- | --- | --- | --- |
| 赢 | `0.8 + 2.2·kept` | `1.0 + 0.5·kept` | 是（`kept` 单调） |
| 输 / 截断 | `−2.0 + 0.5·dr + 0.2·(t/T)` | `−1.0 + 0.8·(0.6·dr + 0.25·self_hp + 0.15·t/(t+8))` | **否**：`dr` 权重 0.5→0.48、`t` 由线性变饱和、且新增 `self_hp·0.2` |
| 赢 vs 输 | 赢 ≥ 0.8 > 输 ≤ −1.3 | 赢 ≥ 1.0 > 输 ≤ −0.2 | 是 |

反例（被单测抓到，不是推演）：`mcts::greedy_baseline::test_mcts_search_on_guardian_defensive`
—— 玩家 80 HP、守护者 200 HP、Sharp Hide 3、玩家手牌 2×Strike + 2×Defend、100 sims。
**旧值选 Defend，新值选 Strike（action 0）**：新损失项把「3 点血换 6 点伤害」判成正收益，
旧的水平线项（`dr` 权重 1.5）不这么判。原来的断言（「不许裸撞荆棘」）因此改成按刻度分别钉住；
真正该守的不变量（**荆棘会致死时绝不撞**）搬到新测试
`test_mcts_search_blocks_when_thorns_would_kill`（玩家 2 HP），两种刻度下都通过。

⇒ 「分级只加了 self_hp 这一项信息、所以排序不变」这句话本身是错的：**权重重排本身就是信息**。

## 3. v3 的有效测量（100 配对种子）

```
mean floor: graded 39.16 | legacy 37.99 | paired diff +1.17 +- 1.29 (t=0.91) | 95% CI [-1.36, +3.70]
per-seed: a better 32, b better 31, tied 37
funnel: act3 clear 16/18 | act4 reach 7/5 | heart win 0/0 | mean hp 5.6/8.9
verdict: inside the noise
```

同一份 `graded` 数字（39.16）与之前 `tree_ground`（39.16）完全一致，说明这条链路是自洽的：
`--mode search` 的树臂确实走 `terminal_value`。

## 4. 判决（600 种子，已完成）

- 面板：`data/eval_seeds_600.json`（`--master 20261102`，600 种子，未花过）。两条臂同一份 pyd，只差
  `STS_TERMINAL_VALUE=legacy`：`scratch/tv4_graded_600.json` / `scratch/tv4_legacy_600.json`。
- 结果：**graded 40.24 vs legacy 40.60，配对 −0.35 ± 0.48**（t=−0.74），95% CI **[−1.28, +0.58]**，
  170 胜 / 189 负 / 241 平，act3 clear **113 vs 119**（McNemar p=0.6510）、act4 reach 17 vs 18（p=1.0）、
  heart win 1 vs 4（p=0.25），mean hp 10.7 vs 11.8。`verdict: inside the noise`。
- 功效：配对差的 sd 11.64 ⇒ 要分辨真值 +1.0 层需要约 **1064** 配对种子；600 局的 CI 半宽 ±0.93 层。
- **结论**：v3（100 种子）读出的「方向为正 +1.17」**没有复现**，600 种子上点估计翻到 −0.35，两次都
  在噪声内。诚实的说法只有一句：**在现有功效下，分级终局值对楼层没有可测效应**（不是「零效应」，
  是上界约 ±1.0 层）。
- 处置：**保留实现**（形状测试、不变量测试、`STS_TERMINAL_VALUE=legacy` 回滚开关都在），默认仍是
  graded；但**不再**对外声称它提楼层，且历史数字（legacy 刻度）与本轮（graded 刻度）之间的差
  已知上限 ≤ ~0.6 层，可以放心并排引用。

## 5. 代码与回滚

- `mcts::terminal_value` 是 `rollout_trace` 与 `learn_playout_*_json` 共用的**唯一**打分口。
- `STS_TERMINAL_VALUE=legacy` 逐字保留旧公式（`legacy_terminal_value`），用 `OnceLock` 缓存（rollout 热路径）。
- 三个形状单测（`terminal_value_grades_wins_within_half_a_point` /
  `terminal_value_grades_losses_by_damage_self_hp_and_length` / `terminal_value_has_no_value_collapse`）
  在新刻度下断言，在 legacy 下跳过；荆棘致死的不变量两刻度都断言。
- 回滚成本一次 `cargo build`：默认值仍是新刻度，`STS_TERMINAL_VALUE=legacy` 即旧行为。

## 6. 复现

```bash
# 两臂同一份 pyd，只差一个环境变量（必须看到 [SIM-EVAL] switches: 行）
STS_TERMINAL_VALUE=legacy .venv/Scripts/python.exe tools/eval_sim_search.py --games 600 \
  --mode search --search-prior on --workers 12 --seeds-file data/eval_seeds_600.json \
  --dump scratch/tv4_legacy_600.json
.venv/Scripts/python.exe tools/eval_sim_search.py --games 600 \
  --mode search --search-prior on --workers 12 --seeds-file data/eval_seeds_600.json \
  --dump scratch/tv4_graded_600.json
.venv/Scripts/python.exe tools/compare_evals.py scratch/tv4_graded_600.json \
  scratch/tv4_legacy_600.json --mcnemar --power
```