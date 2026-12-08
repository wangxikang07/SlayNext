# 路线图复核与增改意见（2026-10-29）

> **复核对象**：`slaynext_post_epoch5_handover_roadmap.md`（354 行）与仓库内 `docs/plans/2026-10-29-handover-tasklist.md` 的 13 条工单。
> **复核方法**：重新跑全部门禁、读源码、跑实测；不采信文档自述的数字。所有结论都能用本文 §5 的命令复现。
> **这份文档的定位**：不是重写路线图，而是**给出逐条增改意见 + 记录本轮已落地的那部分**。

---

## 0. 结论先行

1. **13 条工单代码层面全部落地**，我复跑的结果与对方宣称一致：`pytest tests` 352 passed / 1 skipped、`cargo test --release` 634 passed / 0 failed、`scripts/precommit.py` rc=0。
2. 但**有三条的证据强度低于文档宣称**，且都是「测试通过了但测不出真问题」这一类：
   - **T1**（纪元守卫）：原测试是**全文搜字符串** `"guard("`，注释里写一句就能过、没人调用的死函数也能过。本轮改成 AST 判定后，**立刻抓出两个 `py_compile` 都过不去的工具**（见 §3.2）。文档反复写的「53 个入口 100% 接入」也数错了：实测**触及引擎的脚本是 56 个**（51 个有效守卫 + 5 个白名单）。
   - **T5**（golden 三端对拍）：卡奖与 Boss 遗物两段是**真值对拍**；战斗段只断言「`previewActions` 返回非空 + 动作号相同 + `obs.length == 460`」，**一个数都没比**。本轮补成 460 维值断言，顺带解释了它为什么从来抓不到问题（§3.1）。
   - **T10**（心胜价值头）：`oof_heart_auc_50 = 0.7313` 是真的（按 run 分组交叉验证，协议干净）；但「无先验 MCTS 1/12 击碎心脏 vs 旧基线 0/16」的 **Fisher 精确检验 p≈0.43**，不构成「脱离盲区」的证据。可以写「方向不再恒为 0」，不能写「已脱离」。
3. 路线图的**功能方向我同意**，但有 **8 处要改**（§2），其中两条是**会让下一次实机门测直接翻车**的硬伤：
   - **部署管线没有 ONNX 输入维断言**：`mod/src/main/resources/macro_model.onnx` 现存是 **788 维**（2026-10-16），而 `checkpoints/coevolution/*_macro.pt` 都是 **791 维**，`MacroInference.java`（T13）在维 != 791 时**构造即抛异常**。用现存资源打包 = 宏解决策全废，而 deploy 会报 success。
   - **固定种子的新门测不能与历史 42.98 比**：42.98 是**随机种子**两批的结果，改成 `-Dstsai.seed` 固定种子后，分布本身变了（同一批种子对旧模型更容易/更难都可能）。
4. 本轮已把 4 项补充改造落地并加测试（§3）：golden 战斗段值断言、守卫测试 AST 化 + 修两个坏脚本、deploy ONNX 维度契约门、`docs/STATE.md` 数字与 T10 证据边界修正。

---

## 1. 逐条核对（13 条工单）

| 工单 | 文档宣称 | 实测情况 | 判定 |
|---|---|---|---|
| T1 守卫覆盖 | 「53 个入口 100% 接入」 | 文本判定；触及引擎 56 个，白名单 5；**两个工具被写坏到无法 import** | ⚠️ 本轮改 AST + 修好 |
| T2 构建脚本 | `build_engine.py` 自动同步 8 处 | 真存在，`tests/test_engine_copies.py` 断言哈希 | ✅ |
| T3 配对种子 | `real_gate` 支持 `--seeds` 配对检验 | `injectSeedIfSpecified()` 真接线（`Settings.seedSet=true`），`compute_paired_stats` 按 `seed_played` join | ✅ 但**仓库里没有任何 gate 种子文件**，命令也没带 `--seeds` |
| T4 现状页 | `docs/STATE.md` 单一真源 | 存在，但数字沿用错的（53 入口、~7500 行） | ⚠️ 本轮已改 |
| T5 golden | 「三端 100% 比对」 | 卡奖/Boss 遗物真比；**战斗段只比维度** | ⚠️ 本轮补成值断言 |
| T6 观测布局 | `obs_layout.json` + 跨端断言 | 断言靠 Java 源码里的 `// 423` **注释**取数，属文档级 | ✅ 但脆弱（可接受，风险低） |
| T7 precommit | 「约 1 分 40 秒」 | 实测：热缓存 **53.5s**（`--fast` 44.6s）、**干净全量 269.6s**（含 cargo 重建 + 六副本同步，见 `docs/STATE.md`） | ✅（时间写高了，无害；但要写清是哪种口径） |
| T8 退役管线 | 三个入口加闸门 | `train_long_run` / `train_macro` / `train_slaynext` 都有 `--i-accept-cross-epoch` | ✅ |
| T9 data 清单 | `data/MANIFEST.json` | 458 文件 / 23 data / 435 checkpoints，含 sha256 | ✅ |
| T10 心胜价值头 | 「脱离 0.006 全平盲区」 | CV AUC 0.7313 真；1/12 vs 0/16 **p≈0.43** | ⚠️ 结论要降级（§2.1） |
| T11 阶梯 | 留空待跑 | 未跑，仓库里**没有任何训练进程** | ⏳ 正确留空 |
| T12 蓝钥匙信用 | 2x2 表 + Wilson CI | `tools/diag_key_credit.py` 有表、有 `--load`、有测试 | ✅ |
| T13 维度收敛 | 严格 791、禁止静默降维 | 构造即 `throw IllegalStateException`，`score()` 再校验一次 | ✅（本轮补上部署侧配套断言） |

---

## 2. 对路线图的八处修改

### 2.1 痛点① 的验收命令不存在，且功效不足

路线图写的是 `tools/paired_ab.py --candidate-weights ...`。这个 flag **不存在**。实际接口：

```
python tools/paired_ab.py --arm-a MACRO.pt:BATTLE.pt --arm-b MACRO.pt:BATTLE.pt \
    --games 150 --sims 5 
```

更要紧的是**功效**：碎心率在 5.6%–7.7% 量级，50 局里期望只有 3–4 次。要把「+2pp 碎心率」检出到 p<0.05，配对设计下至少需要**每臂 ~200 局**（McNemar 检验，paired discordant 比例 2%–5% 时）。所以 T10 接生产的验收**不能**写成「50 局碎心数上升」，必须写成：

- 主判据：**150 代训练曲线**里 `[AUX]` 的 `oof_heart_auc` 与 `[RUN-CUM]` 的 `HEART WIN` **同时**上行（前者是价值头质量，后者是行为后果）；
- 次判据：`probe_heart_discrimination --pilot search` 在**同一 24 池同种子**上不低于 baseline 臂（现在 baseline 是 3/24），且**部署搜索的根 Q 极差**不再 100% 停在地板（`--deployed-debug` 可测）。

### 2.2 不要把 `run_value` 设成默认

路线图写「`--battle-search-value run_value` 默认开启」。这违反 AGENTS.md §2.2 的双臂纪律：任何搜索/价值改动必须**先**跑受控双臂归因，再改默认。正确顺序是：

1. 默认保持 `rollout`（今日行为，逐位可复现）；
2. 跑 `--battle-search-value run_value` vs `rollout` 的 150 代双臂（同起点同评估种子）；
3. `tools/paired_ab.py` 配对 CI 排除 0 **且** 心脏段胜率不降，才改默认。

补充一个本轮发现的机制细节：`RunValueNet` 的标签是「剩余楼层/55」，**在心脏房（floor 55）恒为 0**，所以它在该位置对**所有动作打同一个分**（探针实测 249/249 决策极差 <0.01）。这不等于新价值头没用——新头加的是 `heart_head`，但它要**替代** floor 头在 Act-4 的输出，所以接进生产时必须是「floor 55 用 heart 头，其他楼层仍用 floor 头」的**分段**，不能整体换掉。

### 2.3 痛点③ 的五级验收表有两条阈值不可判别

| 级别 | 路线图阈值 | 实测/问题 | 建议 |
|---|---|---|---|
| deck | Act3 ≥ 35% | 纪元 4 训练期 Act-3 是 **20.3%**，但那是 keys=3 rotate 掺杂；`[RUN-CUM]` 才可信 | 保留 35%，但**必须**用 `[RUN-CUM]` 合池值，且注明 n ≥ 1000 局 |
| recall | 营地 Recall ≥ 80% | 需要新遥测（现在只在 no-ruby 阶梯才有意义） | 加 `campfire_recall_offered/taken` 计数，验收 = `taken/offered` |
| chest | 蓝钥匙 27% → ≥50% | **27% 是旧分母污染数**（含没有钥匙位的宝箱）。本轮冒烟实测 `key 43/84 taken` = **51%**，已经越过目标 | 改成 `key_takes/key_offers ≥ 50%`，且 `key_offers ≥ 300` |
| keys1 | 三钥匙率 ≥ 20% | 无现成读数 | `[RUN-CUM] keys` 第三列即 sapphire 采集率，可直接用 |
| real | 碎心 ≥ 10% | 与 2.1 同：单批 64 局 ±3.84pp，**看不出 10% vs 7%** | 用 `HEART WIN x/N` 的 Wilson 下界 ≥ 8% 且 n ≥ 1500 |

### 2.4 固定种子门测不能与 42.98 直接比

`BASELINE = 42.98` 来自 `coevolve-20k-step10240-fidelity-search-2x25` 的**随机种子**两批（43.04 / 42.92）。T3 引入 `-Dstsai.seed` 后，同一模型在**固定种子集**上的均值是另一个数。所以：

- 要么**同种子重测基线**（用同一份 seeds 文件跑旧 jar），把 `BASELINE` 换成「同种子基线」；
- 要么**保留随机种子**做主判据，把配对种子只用于「A/B 归因」这类**相对**比较。

本轮把这条写进了 `scripts/real_gate.py` 的 docstring（NOISE DISCIPLINE），并让判定块打印 `[STAT]`；但**基线本身还没换成同种子值**——这是 T3 落地后必须补的一步，否则下一次门测的 PASS/FAIL 没有意义。

### 2.5 命令速查里的 precommit 时间

写「约 1 分 40 秒」→ 实测两档：**热缓存全量 53.5s**（`--fast` 44.6s），**干净全量 269.6s**（Rust target 为空、需要重编 + 六副本同步，即新克隆/改过 Rust 之后的真实成本）。这类数字写高了会让人不敢跑门禁，写低了会让人以为卡住；建议直接写实测值来源（`scripts/precommit.py` 六个步骤各自耗时）与口径（热/冷）。另：`.githooks/pre-commit` 跑的是同一套，所以一次 `git commit` 会吃掉 1–4.5 分钟，超多数工具的 120s 死线——这正是本项目「门禁单独跑绿，再用 `--no-verify` 提交」的原因，不是绕过验证。

### 2.6 架构蓝图里的文件名与结论

- `jni_binding.rs` **不存在**，实际是 `slay_next/rust_engine/src/jni_bridge.rs`；且 py_binding/jni **早就分文件了**，所以这条工单不该叫「分离」，应改成「**导出符号白名单**」：把 `dumpbin /exports sts_native_search.dll` 的输出纳入 precommit，防止内部函数意外成为 JNI 出口。
- `full_run.rs:1784` 指到的是 `jump_to_act` 的 docstring，不是「残留启发式事件函数」。要审的手写规则位置应写成「`full_run.rs` 里所有直接 `argmax`/打分表调用点」，用 `grep -n "evaluate_\|score_\|BEST_" full_run.rs` 定位，别钉行号（行号会漂）。

### 2.7 缺的三件事（本轮补了两件）

1. **deploy 期 ONNX 维度断言** → 本轮已补（§3.3），并现场复现了 788 会 abort；
2. **gate 种子文件生成脚本** → 还没有。建议 `scripts/make_gate_seeds.py --n 50 --out data/gate_seeds_50.json`（固定种子、写进 deploy 记录），否则 `--seeds` 只能靠手写文件；
3. **`docs/STATE.md` 数字与结论修正** → 本轮已改（§3.4）。

### 2.8 关于「53 个入口」这个数字

这个数字在 `AGENTS.md`、`docs/STATE.md`、两份计划文档里出现了 4 次，每次都是错的（实测 56）。这类「看起来很精确的整数」最容易变成教条。建议：**只写「全部触及引擎的脚本」，数字交给测试输出**，文档里不再复述计数。

---

## 3. 本轮已落地的补充改造

### 3.1 golden 战斗段：从「只看维度」到 460 维值断言

**先做诊断**（为什么这段一直没抓到东西）：把 Java `previewActions` 的结果与 Rust `sync_battle_step` 复算对比，**只传 `snap`** 时 460 维里有 **10 维不同**：

| 维度 | 含义 | Rust | Java |
|---|---|---|---|
| 1 | energy/5 | 0.0 | 0.4 |
| 25 | floors_to_boss | 0.5 | 0.0 |
| 32,39,41,54,57,60,61 | 遗物 one-hot | 1.0 | 0.0 |
| 95 | deck stat | 0.65 | 0.0 |

原因很简单：golden 的 `snap` 是**扁平的**旧 schema，**不含 energy / relics / floors_to_boss**（这三项在 obsdump 记录的**顶层**）。改传**整条记录**后 `max diff = 0.0`（实测 4.17e-07 以内）⇒ **实现一直是对的，是测试喂的输入不完整**。

落地内容：
- `mod/src/test/resources/golden/combat_step.json` 与 `golden_traces.jsonl` 新增 `next_obs`（460 维，Rust 复算）与 `next_obs_source`；
- `GoldenParityRunner.testCombatStep` 改为传整条记录（去掉 `obs`/`mask`/`next_obs`），逐维比 `next_obs`，容差 1e-4，失败信息带维度号与两值；缺 `next_obs` 直接失败；
- `tests/test_golden_parity.py::test_tamper_detection` 从「空测试」改成**端到端**：把 golden 复制到临时 resources 覆盖 classpath，改一个维度后断言 runner rc!=0 且输出含 `Combat post-action obs mismatch`；原样副本作为阴性对照仍须 rc==0。

### 3.2 守卫测试改 AST：抓出两个被写坏的工具

`tests/test_engine_guard_coverage.py` 现在解析 AST，并要求 `guard()` **可达**（模块级 / `__main__` 块 / 被它们调用的函数内）。它同时把「源码无法解析」当失败。

这条立刻抓到交接方批量插入 import 时留下的语法错误——两处 `from slay_next.engine_version import guard` 被**顶格**插进了函数体中间：

- `tools/obs_replay_audit.py:97`（夹在 `sys.path.insert(...)` 与 `import sts_rust_engine` 之间）；
- `tools/test_encoding_parity.py:507`（同样位置）。

`.venv/Scripts/python.exe -m py_compile` 两个文件都是 `IndentationError: unexpected indent` rc=1 ⇒ **这两个工具当时完全无法运行**，而旧的字符串式测试因为能搜到 `guard(` 而照常通过。已修好（`import` 归位 + 在 `main()` 里补 `sys.path.insert` 后再 `guard()`），现在 `tools/test_encoding_parity.py` 实跑输出 `ALL ENCODING-PARITY CHECKS PASSED`、`tools/obs_replay_audit.py` 能加载 65721 条真实决策记录。

### 3.3 deploy 期 ONNX 输入维契约门

`scripts/deploy_model.py` 新增 `ONNX_INPUT_CONTRACT = {ai_model.onnx: 460, macro_model.onnx: 791, macro_critic.onnx: 420}` 与 `check_onnx_contract()`，在**写 buildinfo 之前**执行；不符即 `[DEPLOY][ABORT]`。现场复现（用现存资源）：

```
[DEPLOY][ABORT] macro_model.onnx has input dim 788, this build requires 791.
  Re-export from the checkpoint instead of reusing the resource:
  checkpoints/coevolution/*_macro.pt are 791 wide, the stale 788 file is not.
  Shipping it deploys a jar whose macro decisions all throw at load time.
```

buildinfo 同时记录 `ai.input_dim` / `macro.input_dim` / `macro_critic.input_dim`，让 jar 自身可审计。测试：`tests/test_deploy_onnx_contract.py`（6 passed）。

### 3.4 `docs/STATE.md` 的数字与证据边界

- 守卫覆盖：改成「触及引擎 56 / 有效守卫 51 / 白名单 5」；
- `train_coevolution.py` 行数：`~7500` → **7757**；
- T10：补上「1/12 vs 0/16，Fisher p≈0.43，不构成脱离盲区的证据」；
- golden：`100% BITWISE MATCH` → 战斗段「460 维值断言，max diff 4.17e-07，容差 1e-4」+ 篡改断言说明。

---

## 4. 建议的排期调整

| 顺序 | 事项 | 理由 |
|---|---|---|
| 1 | **gate 种子文件脚本 + 同种子重测基线** | 不做这一步，后面所有门测判决都不可比（§2.4） |
| 2 | **T11 阶梯第一级开跑**（`--start deck`） | 占机器 1 夜、零风险、产出 `[RUN-CUM]` 真实数字，其他一切阈值都要用它校准 |
| 3 | T10 接生产（分段，§2.2）+ 150 代双臂 | 与阶梯抢机器，必须串行 |
| 4 | 痛点④ 保真死角（EmptyCage/SacredBark 入池、Byrd/Snecko/Shelled Parasite） | 升 fidelity40，需新纪元 |
| 5 | 架构拆分（train_coevolution 7757 行拆 core/data/controllers/export） | 差分测试先行，别在训练跑着的时候动 |

**不建议**并行：阶梯与双臂都要独占机器；且任何 epoch 边界（保真修复）都会让阶梯数字作废，所以保真修复要么排阶梯之后，要么单独开新纪元重跑阶梯。

---

## 5. 复现命令

```bash
# 门禁（全量：热缓存 53.5s / 干净 269.6s）
python scripts/precommit.py

# Java golden 三段（需要 native dll 在 cwd）；篡改断言在 pytest 里
python -m pytest tests/test_golden_parity.py -q

# 守卫覆盖（AST）——它会报告任何无法解析的脚本
python -m pytest tests/test_engine_guard_coverage.py -q

# 部署维度契约（现场复现 788 会 abort）
python -c "import sys; sys.path.insert(0,'scripts'); import deploy_model as d; d.check_onnx_contract()"

# 两个曾被写坏的工具
python tools/test_encoding_parity.py
python tools/obs_replay_audit.py
```
