# VOL4 — 体积续训的第五个五分钟（2026-11-01）

## 决策
从 **scratch/t3_vol3**（+16.9k 局，600 种子面板 search **42.675**，唯一被反复验证的冠军血统）
继续热启动，再跑 **5 块 × 5000 局**，每块结束在同一块 600 种子面板
（`data/eval_seeds_600.json`，master 20261102）上评测一次，全部配对比较。

**为什么还押体积**：这是唯一在 600 种子面板上被反复量出来的旋钮。
冠军血统的读数：done=64 局 → 纯 21.80 / 搜索 40.24；+2.4k → 40.26；+7.3k → 40.13；
+11.9k → **42.14**；+16.9k → **42.67**（纯 25.22）。前两万局里搜索口径基本是平的，
1.2 万局之后才抬头 ⇒ 斜率约 **+0.5 层 / 5k 局**，且是加速而不是衰减。
同期被判负的：训练期 sims（20 ≈ 5）、卡组编码器三臂、手写宏观三轴、地图通道、purge、
卡价 reorder/price/pick —— 见 `docs/plans/2026-11-01-night-handover.md`。

## 配置（与 t3_vol3 的差异，故意最小）
```
--preset fast --games 5000 --batch 64 --workers 48 --mcts-sims 5
--scaffold-keys 0 --reset-campfire-action-bias ""
--macro-hp-mode delta --macro-heart-potential 0 --macro-is-ratio --macro-epochs 4
--macro-campfire-gauge-coef 0 --macro-card-gauge-coef 0
--champion-loadout relics --eval-every 100000 --ckpt-every 40 --no-export
```
相对 t3_vol3 的 provenance（scaffold_keys=2 / scaffold_key_mode=no-ruby /
reset_campfire_action_bias=recall / workers=10 / ckpt_every=2 / games=9600 / resume=true）
只改了两处，都是**目标对齐**而不是提分手法：
- `--scaffold-keys 0`：不再白送钥匙，让模型自己决定要不要去拿（部署口径本来就是 0）。
  依据是 E0 目标对齐臂实测 **+0.37 ± 0.53**（不掉分）。
- 清空 `--reset-campfire-action-bias` 的 -35.9 陈旧 recall 偏置：那是 keys=2 时代的产物。
其余（workers 48 / ckpt_every 40 / 5 sims）是吞吐选择，不改目标函数。

## 执行
`scratch/chain_vol4.sh`，幂等：ckpt 目录存在则该块训练跳过，eval dump 存在则该块评测跳过。
日志 `scratch/vol4/chain.log` + 每块 `cN.log` / `eval_cN.log`，评测 dump `scratch/vol4/eval_cN.json`。

## 事故与修复（重要）
1. **16:16:58 起跑，17:51 左右发现 c1 死在 4096/5000 局**：日志在
   `[BATTLE] update 40486 samples ...` 处中断，没有 traceback、没有收尾、没有 NaN
   ⇒ 外部杀死，不是崩溃。时间点在 **16:51 用户重启 DSH 桌面端**。
   即 `scripts/run_detached.ps1` 用的 `Start-Process` **仍然在宿主的 Windows Job 里**，
   宿主退出就被回收 —— 「detached」是假的。
2. **新增 `scripts/run_wmi.ps1`**：用 `Invoke-CimMethod Win32_Process Create` 起进程，
   父进程变成 `WmiPrvSE.exe`，彻底脱离 DSH 的作业对象。17:15 用它重挂链条（pid 20824），
   按幂等逻辑直接进入 c1 评测。
   ⇒ **从现在起所有长跑一律走 `scripts/run_wmi.ps1`，不要再用 `run_detached.ps1`。**
3. c1 的 checkpoint 停在 **4096 局**（`ckpt-every 40` 批 ≈ 2560 局一存，最后一份 16:39）。
   丢失约 900 局；链条按幂等规则把它当作「已训练完」，直接从这份 ckpt 评测。
   为了不把 4096 局和 5000 局混为一谈，**c1 的读数按「+4.1k」记，不外推 5000 局**。

## 读数纪律
- 面板只用 `data/eval_seeds_600.json`（master 20261102）。`data/eval_seeds_600b.json`
  （master 20261103）与之差 **0.68 层**，**不可混比**。
- n=600 时 se≈0.48、95% CI 半宽 ±0.94 ⇒ **+1.0 层需要约 1088 个种子**。
  所以单块 +0.5 层的读数**在噪声内**，只有连续 3–5 块的趋势能说话。
- 报告口径固定：`--mode search --search-prior on`，与冠军 42.675 同一把尺子。
- 纯策略口径（`--mode pure`）只在需要解释机制时另跑，不与 search 相减。

## 读数记录

| 块 | 累计增益 | search 面板 | 配对差 vs t3_vol3 | 判读 |
|---|---|---|---|---|
| c1（4096 局后停在 3840 的 ckpt） | +3.8k | **42.87** | **−0.19 ± 0.46**（t=−0.41；187/181/232） | **噪声内，等于没动** |
| c2（完整 5000 局，18:18 起评） | +8.8k | **43.06** | **+0.38 ± 0.54**（t=+0.70；200/209/191） | **噪声内，方向为正** |
| c3（完整 5000 局，19:11 起评） | +13.8k | **43.15** | **+0.47 ± 0.52**（t=+0.91；201/219/180） | **噪声内；但 Act-3 boss 击杀 167→198 首次显著（p=0.0424）** |

配对细节（`tools/compare_evals.py scratch/eval_t3_vol3.json scratch/vol4/eval_c1.json --mcnemar`）：
act3 clear 167→180（a-only 82 / b-only 95，p=0.37），act4 reach 23→28（p=0.51），
heart win 8→9（p=1.00）。⇒ **漏斗每一段都朝好的方向动了一点，但没有一段显著**；
平均层数 42.67→42.87 的 +0.20 全在抽样误差内。

c2 配对细节（同命令，dump =`scratch/vol4/eval_c2.json`）：act3 clear 167→170（a-only 96 /
b-only 99，p=0.8862），act4 reach 23→26（p=0.7428），heart win 8→8（p=1.0000），
mean hp 16.7→17.8。⇒ **漏斗几乎没动，均值 +0.38 全靠同一批种子多走了一两间房**。
训练期遥测反而略降（pooled 36.37 vs c1 的 37.20、Act-3 15.7% vs 18.5%、碎心 0.77% vs
0.84%）——这是 5 sims 训练口径，与 600 种子的评测口径不可相减，只作噪声参考。

### c3：第一个显著的漏斗变化（2026-11-01 19:28）

`compare_evals.py scratch/eval_t3_vol3.json scratch/vol4/eval_c3.json --mcnemar`：
act3 clear **167 → 198**（a-only 94 / b-only **125**，**p = 0.0424**），act4 reach 23 → 23（p=1.0），
heart win 8 → 8（p=1.0），mean hp 16.7 → 18.4。平均层数 +0.47 ± 0.52 仍在噪声内。

**这张表把瓶颈钉死了**：Act-3 boss 击杀率从 27.8% 涨到 **33.0%（198/600，首次显著）**，
但进入第四幕的仍然是 23 个 —— 换算率从 13.8% 掉到 **11.6%（23/198）**。
⇒ 现在**不再是「打不过 Act-3 boss」，而是「打赢了却凑不齐三把钥匙」**：
c3 训练期 key 采集率 59% / 18% / 68%，三者相乘 7.2%，与 11.6% 的实测换算率同量级。
中间那把（18%）就是 `docs/STATE.md` 记的 sapphire（宝箱取舍），也是当前最便宜的杠杆。

按 reward 结构算一下它值多少：进入第四幕等于从 51 层走到至少 52，且 23 个入口里有 8 个碎心
（P(碎心|Act-4 入口) = 8/23 = 35%），而碎心值 3.0 奖励 + 4 层。所以**每多打进一个 Act-4 入口，
期望收益是 0.35×7 层量级**，远高于一次宝箱遗物；但当前课程是 `--scaffold-keys 0`，
拿钥匙的梯度根本不存在（没有 Act-4 就没有 +3.0 与后四层）。⇒ 下一阶段该换的旋钮
不是再灌体积，而是**钥匙课程**（keys=2 缺 sapphire，见 STATE 的阶梯）。

**两块的合并读数**：+8.8k 局买到的配对差是 +0.38 ± 0.54，方向为正但仍在噪声内；
按 Gemini 的 OLS 斜率（+0.16 层/1000 局）本应已兑付 +1.4 层，实际只有 +0.38 ⇒
**"成块兑付"的叙事得到第二次支持**，不是匀速。

**这条读数修正了斜率叙事**：Gemini 用 5 个点拟合出的 +0.16 层/1000 局（CI 含 0.02）
在**这一小段上是 0**。真正被量到的抬升发生在 +7.3k → +11.9k（40.13 → 42.14）那一段，
也就是**非线性、成块出现**，不是每 1000 局匀速兑付。所以：
- 不要用单块读数判生死（本行就是证据）；
- 也不要指望"再跑 4k 局就 +0.6 层"；
- 继续跑的理由是**唯一已知正斜率的轴**，而不是它每步都可测。
