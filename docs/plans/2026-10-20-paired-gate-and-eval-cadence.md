# 门禁的第二次加固：成对 Gate 2、评估节律陷阱、孤儿 worker (2026-10-20)

本轮全部是「同一件事的延续」：把冠军选择变成一件**可信**的事，并把新发现的几个静默失真源钉死。

## 1. Gate 2 之前在晋升噪声（已修）

原判据是「sealed 均值只要比历史最好大一点点就通过」。100 局 sealed 的楼层标准差约 11，均值的 SE ≈ 1.1 层 —— 于是 **+0.35 层、胜场 1/100 也被晋升**（`scratch/shaped1` 在 step 256 就这样被写下 `best_*`）。

修法（`d66d486`）：

- `run_sealed_eval` 现在返回**逐种子楼层**，冠军 checkpoint 存 `best_sealed_per_seed`；
- Gate 2 若两边都有逐种子记录 → 做**成对**比较，要求单侧 95% 下界 > 0（种子方差抵消，这是 n=100 的主要方差）；
- 没有成对基线时退化为「必须高出 `SEALED_PROMOTION_MARGIN = 1.0` 层」或「胜率提升 > 2pp」。

**实锤它确实在晋升噪声**：把 shaped1 的 `best` 拿来和正式冠军做 40 种子配对 A/B：

```
champ          mean floor 39.23 (sd 12.08) | Act3 clear 8/40 | Act4 reach 3/40 | heart 0/40
shaped_best    mean floor 38.98 (sd 11.73) | Act3 clear 4/40 | Act4 reach 1/40 | heart 0/40
paired shaped_best - champ: -0.250 层, SE 1.522, 95% CI [-3.294, +2.794] -> 不显著
```

⇒ **deck 潜力塑形（第一次真正生效的那 256 局）没有可测收益**，因此没有把 shaped1 写进正式冠军位置。这也是「deck 潜力 = 真正的奖励项」的第一个干净 A/B：**结果为中性**。

## 2. `--eval-every` 的单位陷阱（已加警告）

`--eval-every` 的单位是**局数**，而 `done` 每次前进一个 batch（64 局）。所以 `--eval-every 4/8` 实际含义是「**每批都评估**」。一次评估 = 30 caliber + 30 rolling + 30 dynamic-search（+ 过一次 Gate 1 就再 100 sealed），全是 search 强度，约等于 20–30 局训练的开销。

实测代价：`champ1`/`shaped1` 只有 850–2500 局/小时，而本机纯训练约 4000 局/小时。现在启动时会打印 `[EVAL-CADENCE][WARN]`，建议 `--eval-every >= 4*batch`。

## 3. 孤儿 worker：静默 2.2x 降速 + pyd 同步失败

杀掉 trainer（`Stop-Process -Id`）**不会**杀掉它的 `multiprocessing` 子进程。本轮实测：三个已死父进程留下 **36 个孤儿 worker**，把训练吞吐从 ~4000 压到 ~1800 局/小时（看起来就像「模型变慢了」），并且 `tools/sync_pyd.py` 报 "Not all copies match" —— 因为活着的孤儿进程占着 `sts_rust_engine.pyd`。

新增 `tools/kill_orphan_workers.py`：找出「父进程已消失的 spawn_main 进程」，默认只报告，`--kill` 才动手；活的 trainer 及其子进程永远不碰。

## 4. 新的奖励项：`--macro-key-potential W`（PBRS，可关闭）

动机（冠军实测，`tools/diag_key_credit.py`，30 局 search）：

| 决策 | 提供次数 | 实际采纳 | 分数边际 |
|---|---|---|---|
| 营地 Recall（总） | 182 | 19（10.4%） | 均值 −28.1 |
| 营地 Recall（**另外两把钥匙已在手**，n=18） | 18 | **1** | 均值 −41.3 |
| 宝箱钥匙 | 57 | 23（40.4%） | 均值 −2.0 |

最贵的那种情况——「拿了这把红钥匙就能进第四幕」——被拒绝了 17/18 次。这不是偏好问题，是**时间信用分配**问题：+3.0 的碎心奖金在期望上相当于 ~30 层，但要把信用跨过 ~40 个宏观决策传回来，而它显然传不回来。

修法：`phi_key(s) = W · keys_held(s)/3` 与原有潜力**相加后只做一次 telescope**（`key_phi_values` 直接读观测的 420/421/422 三个 one-hot，不可能与环境失同步）。

- **不会改变最优策略**：Ng et al. 1999，episode return 只差常数 `−phi(s_0)`；钥匙是一次性计数器（拿到就不会失去），无法被刷。
- 因此**不是**「手写 Recall 先验」：它没有给任何动作额外的价值，只是把奖金已经许诺的信用挪到产生它的那一步。
- 顺带修掉一个真 bug：终止潜力改为直接取 `reward_terms["win"][-1]`（真实奖金），否则「只有 key 潜力、`--macro-heart-potential 0`」时 **+3.0 奖金会被悄悄丢掉**。

## 5. 当前冠军（纪元 4 第一个）

`checkpoints/coevolution/best_{macro,battle}.pt`，双门禁验证：

- caliber（30 独立种子，search）= **39.80**
- sealed（100 独立种子）= **41.25 层，Act1 100/100，2 次真实碎心**
- `eval_caliber_instrument=independent`、`best_score_epoch`/`best_sealed_epoch` = 纪元 4
- `best_macro` sha256 `9b70ad9831741f4c…`，`best_battle` sha256 `aa0b3989ff1fe057…`
- 旧冠军归档 `archive/best_*_epoch2_done8192.pt`

## 6. 正在跑

`scratch/key1`（3072 局，热启动冠军，`--macro-key-potential 1.0`、`--macro-heart-potential 0`（只测 key 潜力）、`--eval-every 512`）：前 192 局 Act-3 通关 26.0%、Act-4 入口 19.5%、碎心 4.5%/局（23.3% 的 Act-4 入口）。判定仍要等独立种子配对 A/B。

## 7. 判据备忘（本轮新增）

1. **能力**只看独立种子 search 评估（`tools/paired_ab.py`，配对 CI 排除 0）；训练期 EMA 只当过程音量。
2. **冠军晋升**必须通过成对 Gate 2；单次 30 局 caliber 的 +1 层不算证据。
3. 任何「新奖励项」上线必须同时有：`source` 遥测、幅度遥测（`[REWARD] phi shaped`）、以及 `=0` 的精确对照。
4. 杀 trainer 之后必须跑 `tools/kill_orphan_workers.py --kill`。
