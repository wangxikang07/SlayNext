# 目标对齐与地图分母：撤掉碎心脚手架不掉分，随机地图掉 7.4 层

2026-11-01。用户把目标从「碎心」改成「平均层数」（m13476）之后，为进 Act-4 服务的三件套
（`--scaffold-keys`、`--reset-campfire-action-bias recall`、碎心奖金 3.0）就没有存在理由了。
这一轮回答两个问题：撤掉它们要付多少代价？宏观层到底值多少层？

## 0. 结论先行（面板 `data/eval_seeds_600b.json` 600 配对种子，`--mode search --search-prior on`）

| 臂 | 楼层 | 对冠军 | 判读 |
|---|---|---|---|
| 冠军 `checkpoints/coevolution/best_*.pt` | **39.56** | — | 600b 面板的基线（同一权重在旧 600 面板上是 40.24） |
| E0 目标对齐（keys 0 / 无 recall 偏置 / 无碎心奖金，5000 局） | **39.94** | **+0.37 ± 0.53**，CI [−0.66,+1.40]，t=0.71 | 噪声内。**撤掉碎心脚手架不掉分** |
| E2 随机地图（冠军权重，`--force-map random`） | **32.18** | **−7.38 ± 0.68**，CI [−8.71,−6.05]，t=−10.89 | **CI 排除 0**：地图策略值 7.4 层 |

两条一起看：**宏观层里最贵的是地图，而不是卡组**。随机地图比不学地图少 7.4 层，
而把卡奖换成「按价格表重新排序」只少 4.19 层（`docs/plans/2026-11-01-card-price-arms.md`）。

## 1. E0 目标对齐（keys 0 / 无 recall 偏置 / 无碎心奖金）

配置（`scratch/e0_keys0`，从冠军热启，5000 局）：

```
--games 5000 --batch 64 --workers 48 --mcts-sims 5
--scaffold-keys 0 --reset-campfire-action-bias ""
--macro-hp-mode delta --macro-heart-potential 0 --macro-is-ratio --macro-epochs 4
--macro-campfire-gauge-coef 0 --macro-card-gauge-coef 0 --champion-loadout relics
--eval-every 100000 --ckpt-every 500 --no-export
--load-macro checkpoints/coevolution/best_macro.pt --load-battle checkpoints/coevolution/best_battle.pt
```

训练侧（`[RUN-CUM 5000/5000]`，5 sims 的 rollout 口径，**不是**评测口径）：mean floor 33.30、
Act-3 clear 8.4%、碎心 8/3978、钥匙自然采集率 47%/16%/68%、每局宏观决策次数
`MAP 15.19 / CARD_REWARD 16.01 / CAMPFIRE 6.26 / SHOP 4.79 / EVENT 3.38 / TREASURE 1.61 / BOSS_RELIC 1.23`。

评测判决：`+0.37 ± 0.53`，逐种子 243 胜 / 189 负 / 168 平，**CI 含 0**。但漏斗指标方向上更好：
`act3_clear 122 vs 96`（McNemar a-only 83 / b-only 57，**p=0.0342**）、act4 21 vs 17、mean hp 11.1 vs 9.4。

诚实读法：这 5000 局本身值多少？夜间实测训练量的斜率是**每千局 +0.15 层（搜索口径）/ +0.2 层（纯策略口径）**
（`docs/plans/2026-11-01-search-caliber-saturation.md`），5000 局 ≈ +0.75 层。所以 `+0.37` 不能证明 E0 更好，
只能证明**撤掉三件套没有代价**——而这正是重新定义目标时需要的确认。

## 2. E2 随机地图：宏观层的第一把真实尺子

工具：`tools/eval_sim_search.py --force-map random`（本轮的 `map_hook`，确定性哈希选择，与 `--workers` 无关；
日志里的 `[SIM-EVAL][FORCED]` 会打印 `map_steers` 与 `map_overrides`）。

为什么这个数字重要：此前所有宏观消融都是「把某个决策换成手写规则」，结果全负（卡奖 −4.19 / −4.34 / −11.36、
商店移除 −1.55、营地 smith −5.06、rest −3.71）。那些负号说的是「手写规则不如策略」。随机地图是**第一个下界**，
它给出「策略在这条通道上到底值多少」的量级：**7.4 层**。

| 宏观通道 | 干预 | 楼层变化 | 出处 |
||---|---|---|---|
| 地图 | 随机选（本臂） | **−7.38 ± 0.68** | §0 |
| 卡奖 | 保留拿/不拿、只重排（`reorder`） | −4.19 ± 0.48 | `2026-11-01-card-price-arms.md` |
| 卡奖 | 只按价格表拿（`price`） | −4.34 ± 0.53 | 同上 |
| 卡奖 | 永远拿第一张（`pick`） | −11.36 ± 0.54 | 同上 |
| 营地 | 强制 smith | −5.06 ± 1.23 | `2026-10-31-upgrade-economy.md` §7 |
| 营地 | 强制 rest | −3.71 ± 1.15 | 同上 |
| 商店 | 强制买移除（`purge`） | −1.55 ± 0.51 | `2026-11-01-shop-purge-arm.md` |
| Boss 遗物 | 未测 | — | 需要 `--force-boss-relic` 的第三个取值 |

注意这张表**不能横向相加**（每一条都是单独干预、单独面板、单独功效），但它定出了优先级：地图和卡组
同量级（7.4 / 4.2–11.4 层），营地和商店次之（3.7–5.1 / 1.6 层）。

## 3. 下一步：E1 训练在部署强度

外部项目（`sts-rl-agent`）训练时战斗固定 2000 sims = 部署强度，伙伴稳定；我们训练 5 sims、部署 80–200 sims，
且 battle 网同时在更新。E1 就在测这件事：同样 5000 局，把训练搜索从 5 sims 抬到 20 与 80。

墙钟定价（本轮实测，`docs/plans/2026-11-01-speed-wallclock.md`）：5 sims 0.13–0.31 s/局、20 sims 2.1–4.1、
80 sims 5.0–14.4（worker-seconds），而 learner 是常数项 ~25s/批 ⇒ 16 倍搜索预算每批只贵 1.8–2.5 倍。
在跑的臂：`scratch/e1_sims20`（20 sims，5000 局），完成后接 `scratch/e1_sims80`。

## 4. 复现命令

```bash
# 冠军（600b 面板）
.venv/Scripts/python.exe tools/eval_sim_search.py --games 600 --mode search --search-prior on \
  --workers 12 --seeds-file data/eval_seeds_600b.json --dump scratch/evalb_champ.json
# E0
.venv/Scripts/python.exe tools/eval_sim_search.py --games 600 --mode search --search-prior on \
  --workers 12 --seeds-file data/eval_seeds_600b.json --dump scratch/evalb_e0.json \
  --macro-path scratch/e0_keys0/latest_macro.pt --battle-path scratch/e0_keys0/latest_battle.pt
# 随机地图
.venv/Scripts/python.exe tools/eval_sim_search.py --games 600 --mode search --search-prior on \
  --workers 12 --seeds-file data/eval_seeds_600b.json --dump scratch/evalb_maprand.json --force-map random
# 判决
.venv/Scripts/python.exe tools/compare_evals.py scratch/evalb_e0.json scratch/evalb_champ.json --mcnemar --power
.venv/Scripts/python.exe tools/compare_evals.py scratch/evalb_maprand.json scratch/evalb_champ.json --mcnemar --power
```