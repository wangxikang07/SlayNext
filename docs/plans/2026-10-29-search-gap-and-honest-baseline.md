# 实机部署 ep9-41、pure 基线，以及「搜索为什么不增益」（2026-10-29 实测）

> 所有数字都标了口径与样本量。口径铁律见 docs/STATE.md §2：训练 5 sims / 仿真评测固定 80-150-200 / 实机 2x25，三者禁止相减。

## 0. 结论先行

1. **pure 口径三端首次对齐**：同一批 25 个固定种子，实机 20.64 层（n=25），仿真 21.04 层（同 25 种子）——差 0.4 层。这是目前唯一可以拿来做决策的口径。
2. **实机 search 不增益**：同一批种子在仿真里 search 41.05 层，实机 search 死在第 16 层（3 个种子，重复 2 次，全部 Act-1 Boss 前）。
3. **决策级证据**（356 条配对决策）：实机搜索并不等于策略 argmax（只有 52.5% 一致），引擎复现 mod 实际决策 90.4%（接线正确），但**叶值饱和**：p50=2.68、max=3.00，而 3.00 就是「满血打赢」的上限 ⇒ 几乎每个候选都被判成满血胜利 ⇒ 搜索没有判别力，最终由先验/访问计数决定。
4. **42.98 层基线作废**（不是坏了，是不同实验）：那是 `fidelity30-scaling-powers` 规则 + `coevolve-20k-step10240` 权重。scripts/real_gate.py 的身份守卫已经会自动打 `[NOT COMPARABLE: ...]`，本轮实测正好触发（见 §1 末）。
5. **模型选择指标要换成 pure**：search 口径当前比实机高估 ~20 层，用它选冠军会把「仿真搜索强」当成「模型强」。
6. **epoch2 老权重不值得回滚**：50 个 gate 种子上 pure 21.76 vs ep9 21.74（持平）；只在头 25 个种子上看起来高 2.2 层（8 胜 10 负，配对噪声），不构成证据。

## 1. 数据

| 实验 | 权重 | 口径 | n | 结果 |
| --- | --- | --- | --- | --- |
| 部署 | ep9_verify/latest（ai `cfbab6e164eb` / macro `5e5df4845ce9` / critic `68620374772f`） | 实机 pure，固定种子 | 25 | **20.64 层**，sd 12.92，SE 2.58，Act-1 清 56%，p10/p50/p90 = 8/16/40.8 |
| 同批种子仿真 | 同上 | 仿真 pure | 25 | **21.04 层** |
| 50 种子仿真 | 同上 | 仿真 pure | 50 | 21.74 层 |
| 仿真搜索 | 同上 | 仿真 search（80/150/200） | 100 | **41.05 层**（`--dets 1` 与 `3` 完全相同） |
| 实机搜索 | 同上 | 实机 search | 3 种子 x2 | 16 / 16 / 16 层（全部死于 Act-1 Boss） |
| 老权重仿真 | checkpoints/coevolution/latest*（部署血统，epoch2） | 仿真 pure | 50 / 25 | 21.76 / 23.24 层 |
| 老权重仿真 | checkpoints/coevolution/best_macro*（epoch4 冠军） | 仿真 pure | 100 | 20.86 层 |

实机门测的判决行（自动触发身份守卫，正好演示它工作）：

```
[STAT][WARN] model identity: battle weights: baseline a533a4ab9306e109, deployed cfbab6e164ebf2c9
[STAT][WARN] model identity: sim version: baseline fidelity30-scaling-powers, deployed fidelity39-boss-relic-epoch5
[STAT] delta -22.34 floors | batch sd 12.92 | SE 2.58 (n=25) -> z -8.65
[STAT] the 0.50-floor tolerance is 0.19 SE  << INSIDE THE NOISE
VERDICT: FAIL  [NOT COMPARABLE: fixed seeds vs random seeds + a different model is deployed]
```

## 2. 决策级诊断是怎么做出来的

两条新管子（本轮新增，均为纯诊断、默认关闭）：

1. `mod/src/main/java/com/stsai/ObsDumper.java` 的 `dumpSearchState()`：当 `-Dstsai.obsdump=1` 时把**送给 JNI 的原始 JSON** 追加到 `snapdump.jsonl`。之前只有 `obsdump.jsonl`（obs/mask/logits/chosen），看不到解析前的字节，所以搜索这条线一直是黑箱。`AIBattleController` 在 `SearchClient.query` 前调用它。
2. `tools/diagnose_search_gap.py`：把 `snapdump.jsonl` 与 `obsdump.jsonl` 按时间戳配对（1:1，窗口 500 ms），对每条决策算三件事：mod 实际动作、策略 argmax（masked logits）、引擎回放（`sts_rust_engine.jni_search(json, sims)`）。

实机复现：`STSAI_OBSDUMP=1 python scripts/real_gate.py --seeds scratch/seeds3.json 3 3 ep9-41dbg search`。

```
[DUMP] snapshots=356 obs=394 build~ep9-41dbg
[DUMP] paired decisions=356
  mod played the policy argmax      :  52.5% (187/356)
  engine replay == mod's action     :  90.4% (322/356)   (wiring check)
  engine replay == policy argmax    :  55.1% (196/356)   (inert check)
  search leaf value  min/p50/max    : -1.950 / 2.682 / 3.000
```

读法：

- 52.5% ⇒ 搜索**确实在改决策**，不是 argmax 回放（排除「搜索没接上」）。
- 90.4% ⇒ 同一份 JSON 在 Python 里回放能复现 mod 的动作（剩下 10% 是实际预算按幕/威胁在 40–200 之间浮动，而回放固定 40 sims）。接线没问题。
- 3.00 是 `mcts.rs::rollout_to_outcome` 的上限：`0.8 + 2.2 * (hp_retained * hp_weight + pot_retention * pot_weight)`，满血胜利正好 3.0。p50 2.68 / max 3.00 ⇒ 大多数候选分支的 rollout 都以「满血赢」收场。

## 3. 机制：叶值饱和 ⇒ 判别信号为零

`rollout_to_outcome` 用 `greedy_pick` + `turn_planner` 把残局**打到真结局**（mcts.rs:519-590）。这套脚本策略比实际策略强得多（它对整副牌、遗物、怪物意图有完整信息），所以在 Act-1 这种小战斗里，**几乎每个候选动作的 rollout 都会赢且几乎不掉血**。于是：

- 每个动作的 Q 都 ≈ 3.0，差值落在噪声里；
- PUCT 的探索项与先验就成了唯一的区分来源；
- 「搜索」退化成一个按先验采样的 argmax，偶尔因为访问计数的抖动换一个动作（这就是那 47% 的偏离）。

这也解释了两件看似矛盾的事：**为什么仿真 search 高 20 层** 与 **为什么实机 search 不高**。仿真那条路（`battle_search_decision`，train_coevolution.py:2993）与实机用的是同一个 `mcts.rs`，但**仿真里策略本身与 rollout 策略的差距小得多**（仿真评测时策略也在用同样的搜索预算），而实机面对的是真实 Steam 的完整状态。换句话说，仿真 search 的 41 层里有相当一部分是「搜索替策略打了补丁」，而实机 snapshot→Game 这条路补不了同样的漏洞。**这一条目前只是最省事的一致解释，还不是定论**——要证死，需要 §4(c) 的快照保真度对拍。

## 4. 下一步（按性价比排序）

(a) **校准叶值**（根治）。可选：用策略先验驱动的 rollout 取代 `greedy_pick`，或把叶值换成 battle net 的 value head（需要引擎在搜索中调用 ONNX 或预先编译成叶子表）。判据：`sim search - sim pure` 的 20 层差距在**实机**复现 ≥10 层，否则不算修好。

(b) **把 pure 定为门测口径**（立刻可做）。既然实机 search 现在等于 pure，继续用 search 门测只是在花 3 倍 CPU 换噪声。改成 `mode=pure` 并把基线重测成 pure 三连（2x25 均值），同时保留 search 档作为「修复后必须超过」的目标。

(c) **快照保真度对拍**（证死 §3 的推测）。用 `snapdump.jsonl` 里的真实 JSON 走 `Game::from_sync_state` → `encode_state`，与同一决策点的 Java obs（`obsdump.jsonl`）逐维比对。现在 `step_snapshot_json` 已经能从 Python 走这条路，只差一个「解析后立刻编码、不先 step」的入口。

(d) **门测/训练不许并跑**（已写入纪律）。本轮第一版 search 门测是在 ep11 训练同时跑的情况下做的，5 个 JVM 抢 12 个 worker，`timeoutMs = 1500` 的搜索超时会静默回退到策略——这会把「搜索无效」和「搜索被饿死」混在一起。

## 5. 本轮改动清单

- `mod/src/main/java/com/stsai/ObsDumper.java`：新增 `dumpSearchState(String)`。
- `mod/src/main/java/com/stsai/AIBattleController.java`：`SearchClient.query` 前一行调用（try/catch，永不阻断战斗）。
- `tools/diagnose_search_gap.py`：新工具，见 §2。
- `tools/eval_sim_search.py`：新增 `--seeds-file`，让仿真可以打**和实机门测同一批种子**（否则两者是两个不同的随机变量，永远无法配对）。同时删掉函数内的 `import json`（它遮蔽了模块级 import）。
- 部署：`ep9-41`（14:55，ai `cfbab6e164eb`/macro `5e5df4845ce9`/critic `68620374772f`，sim.version `fidelity39-boss-relic-epoch5`，ckpt.sim_version 同纪元）；`ep9-41dbg` 是同一份权重 + 上面的诊断钩子。

## 6. 复现命令

```bash
# 实机 pure 门测（固定种子，25 局）
.venv/Scripts/python.exe scripts/real_gate.py --seeds data/gate_seeds_50.json 25 5 ep9-41 pure
# 仿真打同一批种子（gate-parity）
.venv/Scripts/python.exe tools/eval_sim_search.py --mode pure --games 50 --workers 6 \
    --seeds-file data/gate_seeds_50.json \
    --macro-path scratch/ep9_verify/latest_macro.pt \
    --battle-path scratch/ep9_verify/latest_battle.pt \
    --dump scratch/eval_gate_ep9_pure.json
# 决策级诊断（需要 -Dstsai.obsdump=1 跑出来的 dump）
.venv/Scripts/python.exe tools/diagnose_search_gap.py --build ep9-41dbg
```