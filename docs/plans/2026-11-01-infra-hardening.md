# 2026-11-01 基础设施加固：让每一小时机器时间可追溯

> 触发：接手当晚发现三处结构性缺口——**跑起来的东西没人记账、断了自己不知道、
> 仿真尺子和实机尺子没有定期对表**。本文记录这三件的落地方式与验收口径。
> 决策人：DeepSeek 主代理；实现：见各节"实现"。

## 0. 为什么先做基础设施，而不是先调参

当晚两笔可计量的损失：

1. **80-sim 臂**：为了判"训练期 sims 是否有效"独占机器 4.4 小时，而 20-sim 已经
   与 5-sim 打平（39.915 vs 39.935）⇒ 该臂的信息价值≈0，机会成本是一整晚的训练量。
2. **vol4 c1 被外部杀死**：`Start-Process` 起的"detached"仍在 DSH job object 内，
   用户重启桌面端时连带杀死，丢 ~900 局、25 分钟后才被发现。

两笔都不是算法问题，是**没有台账、没有监督者**。调参只能在"知道什么试过了、
知道东西还在跑"的前提下才有意义。

## 1. 实验台账（`tools/exp_ledger.py`）

**问题**：所有"哪套配置得多少分"的知识散在 `docs/plans/*.md` 的散文里。
同一个问题会被重新问一遍（当晚 Gemini 就提了两个已被实测否定的方案）。工具都
在（`compare_evals` / `paired_ab` / `real_gate`），但没有统一入口，每次手敲。

**实现**：把 `scratch/**/*.json` 里所有评测 dump 收敛成一份
`data/exp_ledger.jsonl`（每行一个评测身份），并提供三个子命令：

```bash
python tools/exp_ledger.py harvest          # 幂等：重复跑不产生重复行
python tools/exp_ledger.py list --panel-master 20261102 --top 12
python tools/exp_ledger.py pair A.json B.json   # 跨面板直接拒绝，除非 --force
```

**关键设计**：身份 = `panel_master|mode|search_prior|dets|macro_sha|battle_sha` 的
sha1。同一身份多次评测只保留最新。**跨 panel.master 的配对比较在工具层直接拒绝**
——600 与 600b 面板差 0.68 层，这件事不该靠人记。

## 2. 作业运行器（`scripts/jobrun.py`）

**问题**：链条是手写 shell，幂等靠"文件存不存在"，"detached"是假的。
没有进程监督、没有心跳、没有"这个任务死了"的判定。

**实现**：~330 行 stdlib 的监督器。

```bash
python scripts/jobrun.py launch --name vol6 --bash scratch/chain_vol6.sh
python scripts/jobrun.py status      # state / pid / age / heartbeat / rc
python scripts/jobrun.py health      # 日志停滞检测（20 分钟不动 = STALLED）
python scripts/jobrun.py logs --name vol6 --tail 5
python scripts/jobrun.py kill --name vol6
```

- **detach**：用 `Invoke-CimMethod Win32_Process Create`，父进程变 WmiPrvSE，
  DSH 重启不受影响（`scripts/run_wmi.ps1` 的同一机制）。
- **单训练互斥**：class `train` 全局锁，第二个 launch 排队等待；锁带 pid 与心跳，
  死掉的持有者在 120 s 后被抢占，不会把队列永久卡死。
- **防重复训练**：launch 前扫描已有 `train_coevolution` 进程，机器上已有训练就拒绝
  （`--force` 显式越过）。
- **argv 走 JSON spec 文件**，不进 shell：把 `python -c "...'` 塞进 PowerShell 字符串
  是这条路径最常见的腐坏方式（第一次实现就踩了）。
- **health** 的口径：链条日志 20 分钟没动 = STALLED；末行以 `waiting` 开头的是排队
  循环，不算停滞；**链条已经走到下一块时，上一块的 `c1.log`/`eval_c1.log` 标
  `retired` 而不是 STALLED**——否则每跑完一块就多一行永久告警，真正停滞的那行会
  被淹没（首版就是这样，实测一次报出 2 个假 STALLED）。`active_stage()` 用链条日志
  里最后一条 `train c2 start` / `eval c1 start` 判定当前阶段。

## 3. 生成式状态（`tools/gen_state.py` → `docs/STATE_AUTO.md`）

**问题**：`docs/HANDOFF.md` 写"在跑的东西：无"而实际有 detached 链在跑；记录的
HEAD 与盘上相差多个提交。手写文档必然漂移，人只该写"解释"，不该写"状态"。

**实现**：一个脚本，实时生成 git 状态、活着的训练/评测进程、最新 checkpoint 表、
最近 10 条评测 dump、链条日志尾部。

## 4. 每周实机门测（`scripts/gate_weekly.ps1`）

**问题**：所有优化都发生在仿真里，而历史记录里两把尺子能差到**符号相反**
（先验在仿真 +4.8 层、在实机 −15 层）。项目目标是实机打通四幕，但"仿真能不能代表
实机"这件事只在想起来的时候测一次。

**实现**：preflight（部署 jar 身份、最新 ckpt、游戏进程、种子文件）→ 双档门测
（`real_gate.py --dual`，25 search + 25 pure 同一批种子）→ 追加进
`logs/real_gate_history.json`。游戏没起就在花掉一局之前停下。

```bash
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/gate_weekly.ps1 -NoRun   # 只体检
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/gate_weekly.ps1 -Tag vol5c3
```

**注意**：`--seeds` 口径的判决需要同一批种子上、上一个 jar 的 `--baseline-floor`，
否则 `real_gate` 按设计打 NOT COMPARABLE。跨面板层数永不可相减。

## 5. 尚未落地（明确记账，避免"看起来都做了"）

- ~~**行为回归测试**~~：**已落地**，见 §7（`scripts/golden_gate.py`）。625 Rust +
  218 Python 测试保证"算得对"，它保证"算出来的分没变"。
- **吞吐 profiler**：learner ~18 s/批、macro 4 epoch ~11 s，没有预算表。
- **目标函数 spec**：`--macro-hp-mode delta` / `--macro-is-ratio` / gauge 归零 /
  `scaffold-keys 0` 这些"为了训得动"的妥协散在 CLI 里，没有一份文档说明本纪元
  在优化什么。

## 6. 验收记录（2026-11-01 18:0x，全部是实测输出，不是设计意图）

| 件 | 验收命令 | 结果 |
|---|---|---|
| 台账 | `exp_ledger.py harvest` ×2 | 340 文件 → 47 dump → **19 个唯一身份**；第二次 "0 new; no new unique identities"（幂等） |
| 台账 | `list --panel-master 20261102` | 42.87 c1 / 42.67 t3_vol3 / 42.14 t3_mid / 40.26 t3_vol / 40.24 champ / 40.13 vol2 / 39.91 sims2；pure 25.22…22.26 |
| 台账 | `pair eval_t3_vol3.json vol4/eval_c1.json` | 与 `compare_evals.py` **逐位一致**：−0.19 ± 0.46、t=−0.41、187/181/232、mcnemar 7/8 p=1.0000，另加 provenance WARN |
| 台账 | `pair … evalb_e0.json`（20261102 vs 20261103） | 打印 REFUSAL 并 **exit 1**；`--force` 才放行 |
| 台账 | `pytest tests/test_exp_ledger.py` | **9 passed** |
| 运行器 | `pytest tests/test_jobrun.py` | **11 passed**（锁独占/死锁抢占/活锁不抢/STALLED/waiting/记录往返/旧阶段日志 retired） |
| 运行器 | launch→status→logs→kill | rc=0，日志文本正确；并发 launch 第二个呈 `queued` |
| 状态 | `gen_state.py --out docs/STATE_AUTO.md` | 3 条活进程（chain_vol4/chain_vol5/train，去重后）、eval dump 表按 panel master 分组 |
| 门测 | `gate_weekly.ps1 -NoRun` | 打印 sim.version=fidelity39-boss-relic-epoch5、最新 ckpt、无游戏进程则 exit 2 |

| golden | `pytest tests/test_golden_gate.py` | **10 passed** |
| golden | `record -n 5` → `check -n 5`（同 ckpt 同口径） | record exit 0；check **PASS**，delta +0.00，**5/5 逐种子完全一致**（⇒ search 口径逐种子确定性成立，这是这门能成立的前提） |
| golden | 篡改 baseline `mean_floor += 2.0` | **FAIL / exit 1**，`|diff| 2.00 > 1.00` |
| golden | 篡改 per-seed 交替 ±10（均值不变） | **FAIL / exit 1**，per-seed diff stdev 10.95 > 阈值 6.00 ⇒ 均值过不了关的那类漂移也抓得到 |
| golden | 换口径 `--search-prior off` 查 `on` 的 baseline | **exit 2，0.30 s**（在 key 阶段就拒绝，不花一局评测） |

进程去重是我在 Gemini 版本上加的一处补丁：`bash wrapper` 与它 re-exec 的
`bash`、`venv python.exe` 与它 re-exec 的基座 `anaconda python` 是同一个作业，
按"解释器之后的 argv"做 key 折叠（否则一次训练在表里出现两个 PID，看起来像
"同时跑了两个训练"）。

## 7. 行为回归门：`scripts/golden_gate.py`（第五件，Gemini 写，我改）

**它防的不是"算错"，是"分变了"**。625 个 Rust 测试 + 218 个 Python 测试只证明引擎按
规格算；引擎规格本身被改动（观测编码、动作掩码、事件池、卡价、boss 遗物池）时它们照样
全绿，而分数会掉几层。这门的作用是：固定一套权重 + 固定一批种子，跑出来的层数必须与
记录的 baseline 一致，否则 exit 1。

```bash
# 建立/扩展 baseline（只在"认定这套权重+口径是对的"时执行）
python scripts/golden_gate.py record -n 40 --checkpoint checkpoints/golden_20261101_c2 \
    --search-prior on --workers 8 --golden-file data/golden_gate.json
# 日常：改完引擎/编码后跑一遍，exit 0 才算没退化（~4.5 min @8 workers，可与训练并行）
python scripts/golden_gate.py check  -n 40 --checkpoint checkpoints/golden_20261101_c2 \
    --search-prior on --workers 8 --golden-file data/golden_gate.json
```

**已钉住的 baseline（2026-11-01 19:20 录制并复验）**

| 项 | 值 |
|---|---|
| 权重 | vol4 c2，拷到 `checkpoints/golden_20261101_c2/`（macro_sha `e7828d2b82c08c59` / battle_sha `a8adf6a2a0f6c931`） |
| 口径 | `data/gate_seeds_50.json` 前 40 个种子；`--mode search --search-prior on`；`sim_version fidelity39-boss-relic-epoch5` |
| baseline | **mean 45.95，SE 1.418**（40 个 gate 种子的均值；与 600 种子面板的 43.06 不是同一批种子，不可相减） |
| 复验 | 立刻重跑一次：**40/40 逐种子完全一致**，delta +0.00 ⇒ 逐种子确定性在 n=40 也成立 |
| 单次成本 | 4 min 32 s（8 workers，与 c3 训练并行；独占机器更快） |

`checkpoints/` 在 .gitignore 里，所以钉住的权重是**本地工件**、不是签入真相：JSON 里记了两个 sha 与 sim_version，
换机器时按 sha 重新放置即可。放不回去也没有害处——key 不匹配就 exit 2，不会静默 PASS。
判决口径：`|current_mean − baseline_mean| <= tolerance`（默认 1.0 层，存在 baseline 里可覆盖）
**且** per-seed 协议检查通过（种子覆盖完整、楼层值合法、逐种子差的标准差 ≤ max(6, 4×tol)）。
exit 0 = PASS，1 = FAIL，2 = 没有对应 baseline（key 不匹配或文件缺失）。

**key = sha256(口径标签 + 种子文件字节 + 权重字节)**。口径标签是我加的一处修正：
起初 key 只含种子 + 权重，于是"prior off 录的 baseline"可以被"prior on 的 check"匹配上，
而这正是本仓库三令五申禁止的跨口径相减（同一权重 5 sims 与 200 sims 差 7–8 层）。
现在改 mode/prior 就换 key，查不到就直接 exit 2、一局评测都不花（实测 0.30 s 拒绝）。

实现上还有两处 Windows 坑，是 Gemini 自己踩到并写进 assumptions 的：`eval_sim_search.py`
实际接受的是 `--macro-path/--battle-path`（不是训练侧的 `--load-*`）；子进程 `text=True`
在 Windows 走 cp936，评测报告里的 `碎心率` 会 UnicodeDecodeError ⇒ 它改成收原始 bytes
再按 utf-8 解。
