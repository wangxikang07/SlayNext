# 钥匙阶梯运行手册（2026-10-19）

给下一段训练用的固定流程。每个阶段**串行**跑（并发重任务实测 2377 → 863 局/小时，
2.75× 代价），每阶段热启动上一阶段的 `latest_*`，判据只看 `tools/run_report.py` 的
同一套口径。

## 0. 每次开跑前的准备

```powershell
cd C:\made_in_AI\slay
New-Item -ItemType Directory -Force -Path scratch\<PHASE> | Out-Null
Copy-Item <上一个阶段>/champion_decks.json scratch\<PHASE>\champion_decks.json -Force
# 卡组势函数（只有 keys=3 的池才有正确标签，见下）
.venv\Scripts\python.exe tools\fit_deck_potential.py --pool scratch/ep3/champion_decks.json scratch/ep4/champion_decks.json scratch/ep5/champion_decks.json scratch/deck5/champion_decks.json scratch/deck6/champion_decks.json --save data/deck_potential.json
```

**池的合法性**：`--scaffold-keys < 3` 的跑法里，Act-3 通关**但没拿到 Ruby 钥匙**时直接是
Victory、`is_win=False`，所以那些卡组是**假阴性**，不能喂给 `fit_deck_potential.py`。
统一规则：**只认 `floor >= 52`（真的进了第四幕）**。`floor == 51` 只在三钥匙全给时才等价。
`--deck-log`、`load_champion_pool_rows` 的默认值、工具默认值都已经是 52。
另外 `--deck-log` 是**追加**的：跨阶段复用同一个文件时，前面阶段写进去的行仍在，
如果前面阶段的键集与当前不同，要么换文件，要么人工过滤。

## 0.5 吞吐：默认开 double-buffer

2026-10-19 在当前配置（batch 64 / 12 workers / 卡组势函数 / keys=3）上重测：

| 臂 | games/hour |
| --- | --- |
| `--no-double-buffer`（同步） | 4885 |
| `--double-buffer --staleness 1` | **6387（1.31×）** |

旧的"双重缓冲无收益（0.87×）"结论是 batch 32 时代的产物；现在 learner 占每批 55s 里的
33s，worker 在那段时间全空转，重叠终于有收益。GPU 仍 ~82% 空闲、CPU ~42%
⇒ 剩余瓶颈是 **rollout 尾延迟**，不是算力。后续臂一律带 `--double-buffer --staleness 1`。

## 1. 阶段 A：卡组构建（keys=3）—— 已在跑

```powershell
.venv\Scripts\python.exe slay_next\training\train_coevolution.py --games 4000 --batch 64 `
  --workers 12 --mcts-sims 25 --scaffold-keys 3 --scaffold-keys-decay-steps 100000 `
  --scaffold-act4-prob 0 --macro-hp-mode delta `
  --macro-deck-potential data/deck_potential.json --macro-heart-potential 3.0 `
  --macro-deck-potential-refit-every 0   # frozen: mid-run refits make the objective non-stationary (see 2026-10-18-learned-deck-potential.md §7) `
  --macro-deck-potential-pool scratch/ep3/champion_decks.json scratch/ep4/champion_decks.json scratch/deck5/champion_decks.json scratch/deck6/champion_decks.json `
  --battle-batch-size 256 --battle-amp --ckpt-every 4 `
  --load-macro <prev>/latest_macro.pt --load-battle <prev>/latest_battle.pt `
  --ckpt-dir scratch/<PHASE> --eval-every 2000 --no-export --reward-report-every 200
```

**判据**：`P(碎心|Act-4 入口)` 上升（Wilson95 区间不重叠才算真提升）；
`Act-3 通关` 不掉；配对 `eval_sim_search --mode search` 楼层不低于 39.5。

## 2. 阶段 B：学 Recall（keys=2，钉死缺 Ruby）

```powershell
... --scaffold-keys 2 --scaffold-key-mode no-ruby --macro-explore symmetric --macro-explore-eps 0.15 ...
```

**为什么用 `--macro-explore symmetric`**：legacy 探索在"Recall 可用"时把 ε 抬到
0.30/0.15（否则 0.06），这就是**针对 Recall 的手写先验**，P0 明令禁止。
symmetric 对所有多选营地/宝箱一律用同一个 ε，Recall 只能靠回报自己浮起来。

**判据**：`[RUN]` 里的 **`campfire ... recall` 百分比**上升（这是新加的遥测，legacy 时代
它是 2% 左右）；更硬的判据是 **Act-4 入口 / Act-3 通关** 的比值从 ~0.37 往上走。
注意 Recall 一旦被选走，Ruby 钥匙就到手、后续营地里它不再出现，所以这个百分比天然被
稀释（一局最多贡献 1 次 recall）—— 看趋势，不看绝对值。
**如果 Recall 起不来**：如实记录为负结果，**不得**回退加先验。

## 3. 阶段 C：学宝箱（keys=2，缺 Sapphire）

```powershell
... --scaffold-keys 2 --scaffold-key-mode no-sapphire --macro-explore symmetric ...
```

真实采集率 27%（200 局实测），是第二瓶颈。

## 4. 阶段 D/E：keys=1 → keys=0

`--scaffold-keys 1`（`no-ruby` 或 `no-sapphire` 钉死）→ `--scaffold-keys 0`（真实跑法）。

## 5. 阶段 F：实机门测

只走 `python scripts/deploy_model.py --tag <TAG>`，两批 25-30 局取均值，
PASS = `avg_floor >= 42.48` 且 `boss_reach >= 0.95`。

## 6. 看板

```powershell
.venv\Scripts\python.exe tools/run_report.py scratch/<PHASE>/run.log
```

一条命令给出：吞吐（中位批时长，避免被睡死的那一档带偏）、Act-1/2/3 EMA 首末、
`P(碎心|Act4)` 及 Wilson 区间、前后半段趋势、奖励配比、aux 头在线 AUC、φ 重拟合历史。

## 7. 已知坑

- **电池供电会慢 3 倍**（CPU/GPU 都掉档）。开跑前确认 `(Get-CimInstance Win32_Battery).BatteryStatus -eq 2`（AC）。
- **机器休眠会把某一批的墙钟拉成几小时**（实测 14094s/批），看吞吐必须用中位数。
- `--ckpt-every 4`：硬关机最多丢 4 批。
- 训练进程被 kill 不会存盘，只有到检查点才写。
