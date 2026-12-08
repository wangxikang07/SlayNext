# 卡价表的行为臂：教师排序在「坏选择」上有效，在策略自己的选择上是负的

> 2026-11-01。上游：`docs/plans/2026-10-31-card-value.md`（卡值可离线学出来，held-out top-1 56.5% vs 策略 48.5%）。
> 数据：`data/card_price_table.json`（144 卡、in-sample R2 0.5128，由 `tools/emit_card_price_table.py` 从两份引擎定价复现）。
> 面板：`data/eval_seeds_600.json`（`--master 20261102`，600 配对种子，此前未花过）。四条臂全部 `--mode search --search-prior on --workers 12`，同一份权重、同一份引擎、同一批种子。

## 0. 结论先行

| 臂 | 卡奖怎么决定 | 楼层 | 对控制臂 | 卡组张数 | Act-3 通关 |
| --- | --- | --- | --- | --- | --- |
| 控制（策略自己） | 策略 argmax（拿卡率 73%） | **40.24** | — | 25.50 | 113/600 = 18.8% |
| `reorder` | **沿用策略的拿与不拿，只换拿哪张** | **36.05** | **-4.19 +- 0.48**（t=-8.72，CI [-5.13,-3.25]） | 24.05 | 49/600 = 8.2%（p=1.6e-10） |
| `price` | 拿价格最高的那张，几乎不再跳过 | **35.90** | **-4.34 +- 0.53**（t=-8.13，CI [-5.39,-3.30]） | 29.58 | 44/600 = 7.3%（p=2.9e-10） |
| `pick` | 永远拿第一张，从不跳过 | **28.88** | **-11.36 +- 0.54**（t=-20.89） | — | 11/600 = 1.8%（p=2.7e-25） |
| `legacy-tv`（刻度对照） | 策略自己 | 40.60 | +0.35 +- 0.48 | 25.74 | 119/600 = 19.8% |

**一句话**：这张卡价表**比「随便拿一张」好 7.0 层，比「策略自己挑」差 4.2 层**。

三点可以直接引用的结论：

1. **「几乎每轮都拿牌」本身就值 11.4 层**（`pick` 28.88 vs 控制 40.24，CI 半宽 0.54）。卡组膨胀是这里的一阶变量，任何只改「拿哪张」的改动都会被它掩盖，所以必须有一个不改拿与不拿的臂。
2. **`price` 对 `pick` 是 +7.02 +- 0.53**（Act-3 通关 44 vs 11，p=3.4e-06），即表里的排序确实带真实信息、不是噪声；`price` 的 -4.34 是两个相反效应相减：+7.0（排序更好）加上 -11.4（几乎不跳过）。
3. **把拿与不拿交还给策略后（`reorder`，卡组 24.05 vs 25.50，基本不变），教师排序仍然输 4.19 +- 0.48 层。** 即**「与引擎定价一致」不是「会构建卡组」**。我们上一轮测出的「教师 top-1 56.5% > 策略 48.5%」是**在引擎自己的尺子上**量的，而引擎的定价（每个候选 200 场贪心 playout 的边际价值）本身就不是赢楼层的目标。

## 1. 为什么 `price` 会几乎不跳过：表里没有「不拿」这个价

训练出的价格是**引擎对候选卡的边际价值**：起始卡（`Strike_R`/`Defend_R`/`Bash`，从不出现在候选里）落在截距 **1.846**，也就是说表里任何一张被提供过的卡的价格都是正的。臂的规则是「在可定价的候选里取最大」，于是它只在「一个候选都定不了价」时才放手，实际效果就是拿卡率接近 100%。这不是表错了，是**臂的问法**错了：表只回答「这几张里哪张更值」，不回答「这一轮该不该拿」。`reorder` 就是为这个缺口造的臂。

## 2. `reorder` 臂：固定拿与不拿，只换排序

- 实现：`tools/eval_sim_search.py` 的 `cardpick_hook("reorder", table)`。读 ctx 里的 `chosen_idx`（策略选中的 `exec_actions` 下标）；若策略选的是 `CARD_SKIP_ACTION`（10）就**保持跳过**；若策略决定拿卡，则在该轮可定价的候选里取价格最高者；一个都定不了价时返回 `None`（不介入，保持策略原选）。
- 注意「卡组张数不变」只是近似：换了拿的牌会改变后续战斗结果与商店/事件机会，实测 24.05 vs 25.50（少 1.45 张），所以读数里仍有一点卡组差，但它比 `price`（29.58）小一个量级。
- **判决：-4.19 +- 0.48，CI 排除 0，方向为负**，即卡价表**不**能当蒸馏目标接进训练；卡通道不加参数。这条线到此关闭，除非换标签（见 §6）。

## 3. 顺带修掉的工具 bug：`--help` 一直是崩的

`argparse` 会对 help 字符串做 `%` 格式化，字符串里裸写 `56.5%` 会让 `--help` 直接抛 `ValueError: unsupported format character` 或 `TypeError: %o format`。仓库里三条 help（卡价 `price` 的说明、`--force-boss-relic`、`--force-shop`）都踩了；前一条是我在 562bc7e 引入的，后两条更早就在。现在全部写成 `%%`，并加了**只在真跑 `--help` 时**才会失败的回归测试 `tests/test_card_price_arm.py::test_help_flag_survives_the_percent_signs`。

## 4. 复现

```bash
cd /c/made_in_AI/slay
# 控制臂（策略自己决定卡奖）
.venv/Scripts/python.exe tools/eval_sim_search.py --games 600 --mode search --search-prior on --workers 12 --seeds-file data/eval_seeds_600.json --dump scratch/tv4_graded_600.json
# 教师排序 + 几乎不跳过
.venv/Scripts/python.exe tools/eval_sim_search.py --games 600 --mode search --search-prior on --workers 12 --seeds-file data/eval_seeds_600.json --force-cardpick price --dump scratch/price_600.json
# 永远拿第一张（把「不跳过」单独定价）
.venv/Scripts/python.exe tools/eval_sim_search.py --games 600 --mode search --search-prior on --workers 12 --seeds-file data/eval_seeds_600.json --force-cardpick pick --dump scratch/pick_600.json
# 只换排序、不动拿与不拿
.venv/Scripts/python.exe tools/eval_sim_search.py --games 600 --mode search --search-prior on --workers 12 --seeds-file data/eval_seeds_600.json --force-cardpick reorder --dump scratch/reorder_600.json
# 判决
.venv/Scripts/python.exe tools/compare_evals.py scratch/reorder_600.json scratch/tv4_graded_600.json --mcnemar --power
```

## 5. 已排除的解释

- **不是价格表坏了**：`price` 对 `pick` 的 +7.02 +- 0.53 说明表里的序包含真实信息。
- **不是面板噪声**：CI 半宽 0.48-0.54 层（600 配对种子，配对差 sd 约 11.8），三个负效应都远超噪声。
- **不是引擎刻度变了**：同一面板上 `legacy-terminal-value` 与默认只差 +0.35 +- 0.48。
- **不是臂把拿与不拿改了**（对 `reorder`）：卡组张数 24.05 vs 25.50，且方向仍为负。

## 6. 这个负结果真正否掉的是什么

它否掉的是**标签**，不是「卡组可以用搜索或评分改进」这件事本身。被否掉的标签是：

「一张卡值多少 = 在假设贪心叶子的 playout 里，把它加进卡组能多打多少血、多活多久」。

这个量是**局部的、单步的**，而楼层是**整副牌 30 多张加遗物加升级**的联合函数（`docs/STATE.md` 已记：同一副 22 张牌未升级打 Act-2 Slavers 0.8%，全升级 80%）。所以：

- 与引擎定价对齐（56.5%）说明我们学到了这个局部量，**但局部量的排序不等于整副牌的价值排序**；
- 想继续用「蒸馏卡价」这条路，标签必须换成**与楼层相关**的量（例如同一决策下两条支线的最终楼层差），而那个量需要成对整场模拟，成本比现在的 200 场 playout 每候选高一到两个数量级；
- 在拿到这样的标签之前，卡通道**保持现状**（不加参数、不加先验）。这条结论与 `docs/STATE.md` 里「卡组编码器 A/B 三条臂全不过」互相印证：卡通道的问题不是容量，也不是「缺一个局部教师」。
