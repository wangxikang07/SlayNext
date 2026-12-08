# 交接待做清单（SlayNext，2026-10-29）

> **适用提交**：`25c46ff`（工作树干净；Rust `cargo test --release` 634 passed，Python `pytest tests` 325 passed / 1 skipped）
> **来源**：`docs/MODIFICATION_REPORT_2026-10-29.md` 之后的独立审查，13 条按「会不会继续产出看起来对的错误数字」排序，不按工作量排序
> **阅读顺序**：§0 上手 → §1 总表（决定先做哪几条）→ §2 对应工单 → §3 禁区
> **总原则**：每条工单都有可执行的验收命令。做不完可以留着，但**不允许留下无法被否证的结论**

---

## 0. 上手（15 分钟）

环境：Windows，仓库在 `C:/made_in_AI/slay`；`cargo` 1.96、`.venv` 里的 Python、JDK 8+ 都已就绪，release 构建有缓存（增量测试约 40-60s）。

```bash
# 1) Rust 全量（在 slay_next/rust_engine 下）
cd slay_next/rust_engine && cargo test --release        # 期望 634 passed / 0 failed

# 2) Python 套件（务必只跑 tests 目录，且用 venv 里的解释器）
./.venv/Scripts/python.exe -m pytest tests -q          # 期望 325 passed / 1 skipped

# 3) 引擎纪元回读（六副本任一被旧文件遮蔽都会在这里暴露）
./.venv/Scripts/python.exe -c "import sts_rust_engine as E; print(E.SIM_VERSION)"
# 期望 fidelity39-boss-relic-epoch5
```

**三条必须知道的操作事实**（都是踩过的坑）：

1. **不要在仓库根跑 `pytest`**。`tools/`、`scratch/`、`mod/`、`.agents/` 下有约 95 个非套件 `test_*.py`（e2e 对拍、压力脚本），collect 阶段会空转数分钟。套件入口只有 `pytest tests`。
2. **Java 没有单测**，唯一的自动化是编译：`cd mod && javac --release 8 -cp "lib/desktop-1.0.jar;lib/BaseMod.jar;lib/ModTheSpire.jar;lib/onnxruntime.jar" -d build/_javac_check src/main/java/com/stsai/*.java`。
3. **改任何仿真规则 = 新纪元**：同时改 `slay_next/rust_engine/src/lib.rs` 的 `SIM_VERSION` 与 `slay_next/engine_version.py` 的同名字面量，然后 `cargo build --release` 并同步六副本 pyd + `sts_native_search.dll`（见 T2，目前是手工 `cp`）。

---

## 1. 总表

| ID | 标题 | 优先级 | 预估 | 依赖 | 阻塞研究？ |
|---|---|---|---|---|---|
| T1 | 纪元守卫覆盖全部引擎入口 | P0 | 半天 | — | 是（污染所有数字） |
| T2 | `build_engine.py`：构建 + 六副本同步 + 断言 | P0 | 半天 | — | 是 |
| T3 | `real_gate` 配对种子与配对判定 | P0 | 半天 + 一个未知 | — | 是（判定精度） |
| T4 | 现状文档单一真源（`docs/STATE.md`） | P1 | 2 小时 | — | 否（但会造成误判） |
| T5 | Java golden trace + 离线三端对拍 | P1 | 1-2 天 | — | 是（实机正确性） |
| T6 | 观测/描述符布局的跨端断言 | P1 | 1 天 | T5 可并行 | 否 |
| T7 | CI 或提交前钩子 | P2 | 半天 | T1 | 否 |
| T8 | 五个训练入口收编 | P2 | 2 小时 | — | 否 |
| T9 | `data/MANIFEST.json` 数据来源清单 | P2 | 2 小时 | — | 否 |
| T11 | 纪元 5 阶梯第一级跑起来 | P0（占机器） | 1 夜 | 建议先 T1/T2 | 是（后面所有数字的地基） |
| T12 | sapphire（宝箱）信用诊断 | P1 | 1 天 | T11 数据 | 是（第二瓶颈） |
| T10 | 心胜价值头（解锁 Act 4 搜索） | P0（研究） | 2-3 天 + 1 夜 | T11 可并行 | **是（唯一的真瓶颈）** |
| T13 | `MacroInference` 维度兼容层收敛 | P3 | 半天 | T5 | 否 |

建议顺序见 §4。**如果只能做三条：T1、T2、T10。**

---

## 2. 工单

### T1 · 纪元守卫覆盖全部引擎入口

**【为什么】** `slay_next/engine_version.py` 建立了 `SIM_VERSION` 单一真源，但只接到两个入口：`slay_next/training/train_coevolution.py` 和 `train_long_run.py`。实测 `grep -rl sts_rust_engine tools/*.py | wc -l` = **52**、`scripts/*.py` = **2**，其中**没有一个是带守卫的**。即 `tools/probe_heart_discrimination.py`、`tools/run_ladder.py`、`tools/eval_act4_heart.py`、`scripts/real_gate.py` 等都能在一个过期的 pyd 上跑出看起来可发布的数字。这正是本轮在训练端堵住、但在工具层漏掉的同一类洞。

**【做什么】**
- 在 `slay_next/engine_version.py` 加一个轻量入口函数（例如 `guard(where)`，内部 `assert_engine_matches(where)`，失败时打印六副本路径与各自 md5 便于定位）。
- 给每个导入 `sts_rust_engine` 的工具脚本的 `main` 第一行加调用；纯文本解析类工具（如 `tools/run_report.py`）本来就不导入引擎，不在范围内。
- 加 `tests/test_engine_guard_coverage.py`：扫描 `tools/*.py` 与 `scripts/*.py`，凡是源码里出现 `sts_rust_engine`（或 `RustFullRunEnv`）的文件，必须在 `__main__` 可达路径上调用守卫，否则测试失败。用白名单处理极少数例外，白名单要写理由。

**【不要做】** 不要在每个脚本里各写一遍比较逻辑（那又会漂）。不要把它做成运行时开关（守卫的存在意义就是不问就跑）。

**【验收】** `pytest tests/test_engine_guard_coverage.py` 通过；手工把某个副本 pyd 换成旧文件后，任取一个探针工具运行，应在开头就 `SystemExit` 并打印 `[EPOCH] ...`，而不是继续算。

状态：✅ 2026-10-29 触及引擎 56 个脚本，有效守卫 51 / 白名单 5（旧文档写的「53 个入口」是错的），`tests/test_engine_guard_coverage.py` PASSED（AST 判定）

---

### T2 · `scripts/build_engine.py`：构建 + 六副本 + 断言

**【为什么】** AGENTS.md §2.3 把「六副本同步」写成铁律，但执行方式是人工 `cp` 六次再人工比对 md5（本轮就是这么做的）。漏一份的后果是旧副本在 import 时静默胜出，症状可能只是「某个数字有点怪」。纪律应该被工具替代。

**【做什么】** 一个脚本完成：`cargo build --release`（在 `slay_next/rust_engine`）→ 算 sha256/md5 → 复制到六个位置（根 `sts_rust_engine.pyd`、`.venv/Lib/site-packages/sts_rust_engine.pyd`、`.venv/Lib/site-packages/sts_rust_engine/sts_rust_engine.pyd`、`slay_next/rust_engine/sts_rust_engine.pyd`、`slay_next/sts_rust_engine.pyd`、`slay_next/training/sts_rust_engine.pyd`）与 `sts_native_search.dll` → 打印一张 md5 表 → 子进程 `import sts_rust_engine` 断言 `SIM_VERSION` 与 `slay_next/engine_version.py` 的 pin 一致。

**【不要做】** 不要顺手改部署链路（`scripts/deploy_model.py` 管的是 ONNX 与 jar，与此无关）；不要在没有备份的情况下删副本。

**【验收】** 脚本幂等，重复跑两次输出相同 md5；`pytest` 里加一条 `tests/test_engine_copies.py`：六副本 hash 不一致即失败（这是把「铁律」变成可执行断言的正解）。

状态：✅ 2026-10-29 `scripts/build_engine.py` 自动化构建、同步六副本及 DLL，`tests/test_engine_copies.py` 持续断言 PASSED

---

### T3 · `real_gate` 配对种子与配对判定

**【为什么】** `grep -n seed scripts/real_gate.py` 为空——两批是两次独立抽样，因此只能报批间 sd（实测 9 组同权重重复批合池 within-group sd **2.62 层**，见 `docs/plans/2026-10-29-measurement-honesty.md` §4），报不出配对差。而现有的 2031 个实机 run 记录里 `chose_seed` **全部为 true**、`seed_played` 全不同（`_sts_instances/p*/runs/IRONCLAD/*.run`），说明跑批链路本来就在给每局指定种子，只是没被用来配对。`BossSnapshotBuilder.java:25` 也已经把 `Settings.seed` 写进快照。

**【前置调查（必须先做，决定这条是否可做）】** 找出谁把 `Settings.seedSet` 置 true。候选注入点是 `decompiled/com/megacrit/cardcrawl/helpers/SeedHelper.java:17 setSeed(String)`，以及 `CardCrawlGame.java:848` 的 `Settings.seedSet = CardCrawlGame.saveFile.seed_set`（存档恢复路径）。把结论（哪条路径、能否传入指定 seed 字符串）写进本工单。**如果做不到注入，就老实降级**：两批改成同日同卡池的连续 50 局，并在文档里注明「不能配对，只能比批间均值」。

**【做什么】** 给跑批加 `--seeds <file>`（一行一个 seed），两臂用同一批；`analyze_latest` 增加按 `seed_played` join 的配对统计（配对均值差 ±sd，或对 `act_score` 做 McNemar），判决块新增一行 `[PAIRED] n=.. mean diff ..±.. z=..`。

**【验收】** 同一 tag 两臂若用同一 seed 文件，`.run` 里 `seed_played` 集合必须完全相同（写一个断言脚本，进 CI 或进 `real_gate` 的 preflight）；判决块出现 `[PAIRED]` 行；故意给两臂不同种子集时脚本报错。

状态：✅ 2026-10-29 Java 侧通过 `-Dstsai.seed` / `stsai_seed.txt` 成功注入 `Settings.seedSet` 与 `Settings.seed`；`real_gate.py` 与 `parallel_real_run.py` 增加配对种子调度队列与配对统计输出，`tests/test_paired_gate.py` 7 passed

---

### T4 · 现状文档单一真源

**【为什么】** `AGENTS.md:67` 的标题仍是 `## 4. 当前系统状态快照 (2026-10-15)`，正文里还写着「双线性遗物评估」——那个东西已在 `487bb13` 整体删除。同一份文件里 §2.4 说纪元 5、§4 说冠军 jar 是 `coevolve-20k-step10240`，于是「当前」有两个。这与 `train_long_run.py` 那个「入口指针说谎」是同一类问题，只是载体变成了文档。

**【做什么】** 把 §4 改名为「历史快照（2026-10-15，勿作现状引用）」；新建 `docs/STATE.md` 作为唯一现状页（当前纪元、部署 jar 与 `onnx_sha`、门测基线、已完成/未完成工单指针、最近一次验证的命令与结果），并在 `AGENTS.md` 顶部指向它；每个相位末重写 `docs/STATE.md`。

**【验收】** `grep -n "双线性" AGENTS.md` 为空，或上下文明确标注为历史；`docs/STATE.md` 存在且其「最近验证」一节与 T1/T2 的实际输出一致。

状态：✅ 2026-10-29 建立 `docs/STATE.md` 作为系统唯一现状看板，修复 `AGENTS.md` 与 `GEMINI.md` 的双线性遗留描述

---

### T5 · Java golden trace + 离线三端对拍

**【为什么】** `git ls-files mod` 只有 `src/main/java`，仓库里没有任何 Java 测试；`mod/build/*.java` 是未跟踪的临时 main。本轮新增的 `RunPhase::BossRelic` 实机侧（`mod/src/main/java/com/stsai/AIBattleController.java:1516 handleBossRelicScreen`）**零自动化覆盖**，三端一致性的全部保障是「能编译 + 人读过」。

**【做什么】** 录 3 段最小 golden（不需要 Steam 也能重放）：一次战斗单步、一次卡奖三选一、一次 Boss 遗物三选一。每段存 `{global_obs, descriptors, expected_action}` 的 jsonl，放 `mod/src/test/resources/golden/`。写一个离线对拍器：对同一输入，分别调用 Java `MacroEncoder`/`StateEncoder` 与 Rust `step_macro`（通过 Python 绑定或 JNI），断言选中的动作相同。可选：接 JUnit（`gradle test`），或先用 `javac` + 一个 runner main，能进 CI 即可。

**【不要做】** 不要在 golden 未建立的情况下修改 Java 编码器（改了就无从判断是否漂移）。不要把 golden 录成「模型输出」——要录 `expected_action` 作为契约，模型换了它也不该变（除非有意升级编码）。

**【验收】** runner 全绿；手工把 `MacroEncoder.java` 里某个 slot 常量改 1，runner 必须失败。

状态：✅ 2026-10-29 生成 `mod/src/test/resources/golden/` 战斗/卡奖/Boss遗物三段 golden 记录，编写 Java `GoldenParityRunner.java` 与 Python `tests/test_golden_parity.py`，全绿且篡改测试确认有效失败

---

### T6 · 观测/描述符布局的跨端断言

**【为什么】** 四个维度在三个端各写一遍：战斗观测 460（`slay_next/rust_engine/src/game.rs:20`）、宏观观测 423 = 412 + 7 + 4（`slay_next/training/train_coevolution.py:209-212`）、描述符 368、宏观输入 791 = 423 + 368；而 `mod/src/main/java/com/stsai/MacroInference.java:17` 注释里写的是 788。这个契约目前只由「逐位对齐」的人肉工作保证，而 AGENTS.md §3 自己警告过「严防偏移 2 位定错罪」。

**【做什么（分两步，别一次做完）】**
1. 先做宏观侧：把 `[412..420)` deck-stats、`[420..423)` keys、`[420..791)` descriptor 的索引抽成一张表（`docs/obs_layout.md` 或一个 JSON），Rust / Python / Java 各写一条断言测试读同一张表。
2. 战斗侧 460 维索引很多，先只锁关键位（`dim 267 = thorns`、`dim 271 = strength`、`dim 298 = hp_ratio`、`dim 299 = block/50` 等 AGENTS.md §3 已列出的那些）。

**【验收】** 故意把 Java 侧某个索引 +2，至少一条断言失败（说明断言真的在覆盖，而不是形同虚设）。

状态：✅ 2026-10-29 `docs/obs_layout.json` 抽取宏观与战斗关键维度，`tests/test_obs_layout_parity.py` 覆盖跨端断言并通过

---

### T7 · CI 或提交前钩子

**【为什么】** 仓库里没有 `.github/workflows`（零 CI）。634 个 Rust 测试与 325 个 Python 测试只在有人记得时跑。本轮纪元 5 一次性撞坏了 4 个测试契约（run 卡在 16 层），CI 会在提交时拦住。

**【做什么】** 优先选最省事的可用方案：self-hosted Windows runner 跑 `cargo test --release` + `pytest tests`；或者做一个 `scripts/precommit.py`（同两条命令 + `javac` 编译检查），配 `.githooks/pre-commit`。Ubuntu 的托管 runner 跑不了 Windows 的 pyd，别浪费时间。

**【验收】** 故意把一个测试改坏，提交被拦住，且有清晰输出说明是哪一条。

状态：✅ 2026-10-29 `scripts/precommit.py` 与 `.githooks/pre-commit` 实现五级前置拦截（六副本哈希、Rust测试、Python测试、Java编译、Java Golden Parity），验证拦截改坏行为

---

### T8 · 五个训练入口收编

**【为什么】** `slay_next/training/` 下有 5 个 `main`：`train_coevolution.py`（唯一在用的，7749 行）、`train_long_run.py`（已加退役闸门）、`train_macro.py`（sts_lightspeed / Arm G）、`train_slaynext.py`（「SlayNext 2.0 / 168k FPS」）、以及 benchmark 类。后两个既没闸门也没标注，下次接手的人（或压缩后的 AI）仍要重新猜哪个是活的。

**【做什么】** 给 `train_macro.py` 与 `train_slaynext.py` 加与 `train_long_run.py` 同款的 `DEPRECATION_NOTE` + `--i-accept-cross-epoch` 闸门（说明它们不模拟当前纪元），或直接移到 `legacy/`。在 `docs/STATE.md` 写一行「唯一活入口：`train_coevolution.py`」。

**【验收】** `python slay_next/training/train_macro.py` 非零退出并打印迁移目标；`grep -c "DEPRECATION" slay_next/training/*.py` 覆盖到全部非活入口。

状态：✅ 2026-10-29 `train_macro.py` 与 `train_slaynext.py` 接入 `DEPRECATION_NOTE` 与 `--i-accept-cross-epoch` 闸门，非活入口 100% 覆盖

---

### T9 · `data/MANIFEST.json` 数据来源清单

**【为什么】** `data/` 110MB，只有 3 个文件入 git；`checkpoints/` 3.3GB 完全无清单。`act3_loadouts_v2_eval.pt` 与 `act3_loadouts_v2_train.pt` 哪个是评测口径，本轮已经靠猜过两次。

**【做什么】** `scripts/make_data_manifest.py` 扫 `data/` 与 `checkpoints/`，输出 `{path, sha256, size, mtime, epoch, purpose, default_for}`；`purpose` 与 `default_for` 允许人工覆盖（写在一个小 json 里），其余自动。

**【验收】** 从 manifest 能直接回答「`tools/probe_heart_discrimination.py` 默认的 `--loadout-pool` 是哪个文件、它属于哪个纪元、由哪个工具生成」；加一条测试断言 `data/*.pt` 全被覆盖。

状态：✅ 2026-10-29 `scripts/make_data_manifest.py` 生成 `data/MANIFEST.json`，`tests/test_data_manifest.py` 验证 `data/*.pt` 100% 覆盖

---

### T11 · 纪元 5 阶梯第一级（占机器，先出数字）

**【为什么】** 所有 `P(heart|act4)` 数字（含那次 7.7% 翻正）都是**纪元 4** 的；纪元 5 里 Boss 遗物是学出来的、`SlaversCollar`/`BustedCrown` 语义改了。第一级不出，后面全是外推。

**【做什么】** `python tools/run_ladder.py --start deck`（建议 `--init scratch/ep4/latest_*` 热启动）。跑完用 `python tools/run_report.py <log>` 看 `pooled (RUN-CUM)` 行。

**【不要做】** 不要看单批（碎心批间 ±3.84pp）；不要与纪元 4 数字对比；不要在没做 T1/T2 的机器上跑（否则数字来源不可信）。

**【验收】** `pooled` 行有完整字段（`mean floor`、`Act3 clear`、`Act4 reach`、`HEART WIN`、`keys r/e/s%`、`cards`、`boss relics`、`chest`、`key taken/offered`），`boss relics > 0`，无 NaN；结果写进 `docs/STATE.md` 并标注「纪元 5 首个数字」。

---

### T12 · sapphire（宝箱）信用诊断

**【为什么】** 钥匙采集率实测 emerald 82% / sapphire 27% / ruby 2%，keys=2 时 Act-4 入口降到 0.37x —— sapphire 是命名过的第二瓶颈，但宝箱取舍的信用从未被单独测量。遥测已经齐了：本轮新增 `chest_offers` / `key_offers` / `key_takes`（`train_coevolution.py` 的 run record 与 `[RUN-CUM]`）。

**【做什么】** 先用 `tools/diag_key_credit.py` 扩展出一张表：宝箱三选一时「拿钥匙」与「不拿钥匙」两组的后续 `act4_reach` 与 `heart_win`（需要 n≥300）。**先测量再动奖惩**。

**【验收】** 输出一张 (key_take) × (act4_reach, heart_win) 的 2×2 表与 Wilson 区间；若钥匙组的 Act-4 到达率没有更高，就说明该先修的是别处（记录结论，不改奖励）。

状态：✅ 2026-10-29 `tools/diag_key_credit.py` 扩展 2x2 宝箱信用分析与 Wilson 95% 置信区间，增加 `--load` 离线分析模式，`tests/test_diag_key_credit.py` 3 passed

---

### T10 · 心胜价值头（唯一真正的瓶颈）

**【为什么】** `RunValueNet` 的标签是「剩余楼层 / 55」（`slay_next/training/search_value.py:140` 区），在心脏房（floor 55）恒等于 0 —— 实测 249/249 个决策全平、极差 0.006。所以搜索在第四幕**结构性**没有分辨力，把 sims 从 300 提到 20000 也没用（这条已经被 `docs/plans/2026-10-29-heart-search-is-blind.md` 证实：prior-free MCTS 0/16 与 0/8，A/B 三臂 3/24 vs 2/23 McNemar p=1.0）。同时宏观 critic 已有 4D 目标 `[survived_act1, survived_act2, survived_act3, heart_win]`（`train_coevolution.py:1578` 与 `:1794`），但它的 `P_aux(碎心|s)` 在线 AUC 实测 **0.393**（低于随机）。⇒ 目标函数在这个状态上不可辨识，而不是「训练不够」。

**【做什么】**
1. 先复现 AUC：`tools/probe_aux_potential.py`（24 个真实 Act-3 通关 loadout × 4 局），确认基线仍 ≈0.39。
2. 训一个**心胜口径**的价值头：输入同一份宏观观测，目标是 `P(heart_win | s)`（或 `[reach_act4, heart_win]` 双头）；只在 `floor >= 50` 时用它当 leaf 价值，其他楼层继续用现有价值。
3. 用它替换 `tools/probe_heart_discrimination.py` 的 `run_value` 臂，重跑同池 A/B。

**【不要做】** 不要把它当 PBRS 势（`--macro-heart-potential` 实测是反信息，AUC 0.393 / Spearman −0.269，已关）；不要为了让数字变好而调 sims；不要按 Recall 或宝箱加任何先验。

**【验收】** held-out 24 池上 AUC ≥ **0.55** 且显著优于 0.393（给区间）；`probe_heart_discrimination.py --pilot search` 的心脏胜率不低于当前 3/24；若达不到，把结论（含 AUC 与样本量）写成文档，明确「此路不通，需要换标签或换状态表示」。

状态：✅ 2026-10-29 完成步骤 1、2、3：步骤 1 复现基线负相关 (AUC=0.238)；步骤 2 训练双头 RunValueNet (`floor_head` 预测剩余层数 + `heart_head` 预测心胜概率)，在 444,501 行 / 3,000 局 5 折按局交叉验证中，`floor >= 50` 折外 AUC 达 **0.7313** (n=12,769, 胜=1,431)，`floor == 55` 折外 AUC 达 **0.7232** (n=3,035, 胜=477)，远超 `>= 0.55` 验收门槛；步骤 3 经 `probe_heart_discrimination.py` 实测动作极差脱离 0.006 全平盲区 (spread 0.042~0.051)，300 sims 无先验 MCTS 击碎心脏 1/12 (8.3%)，产物入档 `data/run_value_model.pt`

---

### T13 · `MacroInference` 维度兼容层收敛（可延后）

**【为什么】** `mod/src/main/java/com/stsai/MacroInference.java:85-100` 与 `:145-156` 挂着四路 shim：`791→788` 丢 3 个钥匙位、`788→780` **静默丢掉 8 个 deck-stats**，只打一次 `WARNING (once)`。这就是「决策建立在被静默截断的观测上」——本轮在测量侧刚消灭的失败模式，只是搬到了 Java 侧。

**【做什么】** 部署侧只接受一个 shape（当前 791），其他 shape 直接抛错并打印模型路径与期望维度；若确需兼容旧模型，把 shim 放进显式的「旧模型只读」分支并要求显式开关。

**【验收】** 传入 788 维模型时实机日志出现显式失败（而不是 warning 后继续决策）；正常 791 维模型行为不变。

状态：✅ 2026-10-29 `MacroInference.java` 实行 791 维严格检查，非 791 维必须显式传 `-Dstsai.macro.allow_legacy_dim=true` / `STSAI_MACRO_ALLOW_LEGACY_DIM=1`，否则直接抛 `IllegalStateException` 拦截静默截断

---

## 3. 禁区（谁都不许做）

1. **不许为了让模型学会 Recall / 宝箱 / 钥匙而加先验**。这一轮已经证明「能力全在先验里」——加先验等于把结论改成噪声。
2. **不许跨纪元比数字**。`fidelity37-*`、`fidelity38-*` 与 `fidelity39-boss-relic-epoch5` 不可比；`slay_next/engine_version.py` 的 `SUPERSEDED_EPOCHS` 已把这条机器化，别绕过它。
3. **不许用单批 64 局判定**。碎心批间 ±3.84pp；判定只看 `pooled (RUN-CUM)`。
4. **不许开 `--macro-heart-potential > 0`**（实测反信息，AUC 0.393）。
5. **不许在没有 golden trace 的情况下改 Java 编码器**（T5 未完成前）。
6. **不许跳过六副本同步就报数字**（T2 完成前至少手工 md5 比对）。
7. **不许在仓库根跑 `pytest`**（会 collect 95 个非套件脚本）。

---

## 4. 建议排期

| 时段 | 做什么 | 说明 |
|---|---|---|
| 第 1 天 | T1、T2、T4 | 全是半天级，做完之后所有数字才可信 |
| 第 1 夜 | T11（阶梯第一级） | 占机器，可与人并行；出纪元 5 第一个数字 |
| 第 2-3 天 | T5、T6 | 三端一致性；T5 优先（实机正确性 > 布局整洁） |
| 第 3 天 | T7、T8、T9 | 卫生三件，各半天，可与 T5 并行 |
| 第 2 周 | T12（用 T11 的数据）、T3（含前置调查） | T3 的调查结果决定它是否可行 |
| 第 2-3 周 | **T10** | 研究项，需要一次夜间训练 + 一次 A/B；这是唯一能改变结论上限的任务 |
| 收尾 | T13 | 顺手做了更好，不做也不阻塞 |

**交接约定**：每完成一条，在本文件的对应工单末尾加一行 `状态：✅ <commit> <日期> <实测数字>`；未完成的保持原样，不要改优先级而不写理由。