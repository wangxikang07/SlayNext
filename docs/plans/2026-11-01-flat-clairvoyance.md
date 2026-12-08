# flat 结构的「+8 层」是仿真器的千里眼，不是搜索结构（2026-11-01）

## 0. 结论先行

- `docs/plans/2026-10-30-search-structure.md` §7 记录的「flat 结构在仿真里 +8.06 ± 1.35 层」**已被证伪**：那 8 层全部来自仿真器泄漏给 playout 的**未来随机数流**，不是搜索结构本身。
- 100 个配对种子（`data/confirm_seeds_100.json`），同一权重、同一 `[RUN]` 参数、同一 pyd，只改 playout 拿到的信息集：

| 臂 | 平均楼层 | 相对基准 |
|---|---|---|
| flat，仿真默认（playout 继承真实 `game.rng`） | **42.44** | 基准 |
| flat，playout 换成陌生 rng（= 实机信息集） | **34.35** | **−8.09 ± 1.14**（CI [−10.33, −5.85]，t = −7.08） |
| flat，陌生 rng + 连抽牌顺序也洗掉 | 34.55 | −7.89（与上一行只差 0.2 层，说明泄漏的是 rng，不是牌序） |
| tree（PUCT），仿真默认 | 39.16 | 基准 |

- **信息集对齐之后 flat 比 tree 差 4.81 ± 1.34 层**（CI [−7.44, −2.18]，act3 clear 8 vs 16）。实机上测到的 flat ≈ tree（−1.00 ± 2.03）从一开始就和这条线一致：**实机本来就是「陌生 rng」那一列**，所以它从来不显示仿真里的那 8 层。
- 因此 §8.2 的「仿真的 flat 臂比实机乐观 6.3 层」不是统计谜团，是一条能指到代码行的机制：**仿真 `Game::clone()` 把活 game 的 rng 一起复制进了 playout，实机 `Game::from_sync_state()` 每次重建都重新播种**。

## 1. 机制（代码行）

- 实机：`slay_next/rust_engine/src/sync.rs:871 pub fn from_sync_state(s: &SyncBattleState, sim_idx: u64) -> Self` 第一行 `let mut rng = Xoshiro256PlusPlus::seed_from_u64(s.search_seed(sim_idx));`，`sim_idx == 0` 保留真实抽牌顺序但仍然给一个**陌生** rng。于是设备端的 playout 不知道未来的重洗牌顺序，也不知道怪物后续行动的掷骰。
- 仿真：`slay_next/rust_engine/src/py_binding.rs:687 pub fn get_battle_leaves`（flat 臂）里 `let mut sim_game = b.clone();`；`slay_next/rust_engine/src/mcts.rs:305 let mut sim_game = root_game.clone();`（tree 臂）同理 —— `Game::clone` 连 `pub rng: Xoshiro256PlusPlus`（`game.rs:85`）一起复制，而 `apply_action` 内部的重洗牌与怪物掷骰用的就是这个 `game.rng`，不是搜索自己的 `rng` 参数。同一份「未来」被 3 个 determinization 共享，逐动作均值因此系统性偏高。
- tree 受影响小，是因为 PUCT 的访问计数与先验项把叶子均值压住了（先验强的动作不给均值偏差翻盘机会），flat 是「谁的平均终局分高就选谁」，把偏差 100% 吃进去。
- 新增测量开关 `slay_next/rust_engine/src/mcts.rs: pub fn reseed_hidden_rng(sim_game: &mut Game, seed: u64)`，由 `STS_HIDDEN_INFO=reseed` 打开，默认关闭（逐位等于旧行为）；调用点在 `mcts.rs` 的 PUCT 主循环与 Pareto 播种循环。flat 臂另有一个更细的开关 `STS_LEAF_DET0` 取 `grounded` / `reseed` / `shuffle`（`py_binding.rs:708-739`）。

## 2. 对既有结论的处置

1. **搜索结构不是杠杆**这条结论得到加强，而且理由变了：不是「实机上没测出收益」，而是「仿真里的收益本来就是泄漏」。flat 入口（`-Dstsai.search.flat=1`）保持默认关闭，不要复活。
2. `docs/plans/2026-10-30-search-structure.md` §7/§8.3 的「+8.06 ± 1.35 层」必须读成「+8.09 层是信息集差异」；该文其它结论（实机 flat −1.00 ± 2.03、horizon 不是解释）不受影响。
3. 任何今后的「搜索 / 叶子 / 结构」对照，**必须**在 `STS_HIDDEN_INFO=reseed` 下测，否则测的是千里眼。

## 3. 还没回答的那一半：tree 的 teacher 也是千里眼

- tree 臂也从 clone 出发做深 playout（`mcts.rs:305`），所以**训练侧的搜索教师同样在偷看未来**。这条还没量化：`scratch/hon_tree_ground.json` vs `scratch/hon_tree_reseed.json` 就是它的 A/B（100 配对种子，同一权重）。
- 如果 tree 的诚实值低于 39.16，那么本仓所有仿真数字（含 1200 种子的 40.47 基线）都带一份「教师偷看」溢价，仿真/实机那 −2 层的差就有一部分能归到这里；如果两者相同，说明树对这些信息不敏感（先验与计数已把它压住），仿真基线可以继续当尺子。
- 这一条决定的是**要不要把 reseed 设成默认**（改默认 = 所有历史仿真数字进入新口径，须按纪元处理），因此本轮只给测量，不动默认。

## 4. 顺带修掉的测量工具 bug：staged 引擎从来没被 worker 用上

- 现象：用 `scratch/run_eval_staged.py <engine_dir>` 跑出来的「新引擎臂」与旧引擎臂**逐位相同**。原因不是实验设计，是进程模型：`tools/eval_sim_search.py:18-19` 先 `sys.path.insert(0, ROOT)` 再 `import sts_rust_engine`，而 `--workers` 走 `ProcessPoolExecutor`（Windows = spawn），每个 worker 重新 import 该脚本并**重新把 ROOT 插到 sys.path 最前**，于是 staged 目录被遮蔽，父子进程实际加载的都是仓库根目录的 pyd。
- 修法：`tools/eval_sim_search.py` 增加 `STS_ENGINE_DIR` 支持（在 `import sts_rust_engine` 之前插入该目录，并在生效时打印 `[ENGINE] <path>`，让每个 worker 自证），`scratch/run_eval_staged.py` 保留作兼容入口。
- **受影响的既有结论**：`scratch/eval_tv_1200.json`（阶段 2 终局值分级的 1200 种子臂）就是 staged 跑的，「1200 局逐位相同」的实际含义是「两臂是同一个 pyd」。**重测已完成且结论反转**：用 `STS_TERMINAL_VALUE` 同二进制开关，100 配对种子 **+1.17 ± 1.29 层**（方向为正、功效不足），而且新值并不序保持——`test_mcts_search_on_guardian_defensive` 在两种刻度下答案不同。详见 `docs/plans/2026-11-01-terminal-value-grading.md`。

## 5. 复现命令

```bash
# 1) 造一份带开关的引擎（默认行为逐位不变）
cd slay_next/rust_engine && cargo build --release --lib
mkdir -p ../../scratch/engine_honest
cp target/release/sts_rust_engine.dll ../../scratch/engine_honest/sts_rust_engine.pyd

# 2) flat：默认 vs 诚实信息集（各 100 配对种子）
E=C:/made_in_AI/slay/scratch/engine_honest
C=--games 100 --mode search --search-prior on --workers 12 --seeds-file data/confirm_seeds_100.json
F=--battle-search-value rollout_flat --horizon-turns 25 --horizon-steps 200
STS_HIDDEN_INFO=grounded STS_ENGINE_DIR=$E .venv/Scripts/python.exe tools/eval_sim_search.py $C $F --dump scratch/hon_flat_ground.json
STS_HIDDEN_INFO=reseed STS_ENGINE_DIR=$E .venv/Scripts/python.exe tools/eval_sim_search.py $C $F --dump scratch/hon_flat_reseed.json

# 3) 配对检验
.venv/Scripts/python.exe tools/compare_evals.py scratch/hon_flat_reseed.json scratch/hon_flat_ground.json --mcnemar --power
```

## 6. 落盘轨迹

- `scratch/ld2_flat_ground.log` / `ld2_flat_reseed.log` / `ld2_flat_shuffle.log` / `ld2_tree_ground.json`（100 种子，data/confirm_seeds_100.json），以及第一轮**无效**的 `scratch/leafdet_*.log`（worker 加载的是 ROOT pyd，五个单元全同 —— 正是这个「全同」暴露了工具 bug）。
- `scratch/hon_tree_ground.json` / `hon_tree_reseed.json` / `hon_flat_reseed.json`（§3 的 A/B）。