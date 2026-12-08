# SlayNext 改造计划 v3：Boss 遗物 RL 化（纪元 5）+ 测量可信化 + 钥匙阶梯（措施四 / 五 / 三 修订版）

> **归档时间**：2026-10-28
> **取代**：本文件的 v2（修订版 v2，250 行）。v3 是**可执行工单**，不是评审纪要：每一步都带源码坐标、验收命令与回滚点。
> **同文镜像**：`docs/plans/2026-10-28-epoch5-boss-relic-rl.md`（仓库内）与本文件内容一致。
> **前置基线（v2 已确立，v3 不重复论证）**：191 批 12,224 局统计 碎心 9.53%±3.84% / 三幕 35.81%±6.81% / 44.19±1.89 层；末 50 批合池 9.49%(247/2603)、36.95%(962/2603)、44.32；单批 sd 3.8–6.8pp，**任何终判只认合池**。
> **当前纪元**：`fidelity38-act4-heart-epoch4`；HEAD `52962c8`；本轮结束后升级为 **`fidelity39-boss-relic-epoch5`**。

---

## 零、v2 → v3 的十处修正（先读这一节）

v2 的**方向**（措施四 P0 → 措施五 P1 → 措施三 P2）成立。但 v2 把"造池"这件事当成"把 22 个遗物塞进数组"，实际核对反编译与引擎后，有十处必须改：

| # | v2 的写法 | 事实 | v3 的改法 |
|---|---|---|---|
| 1 | 候选池 = 现有 15 + 补 7（含 Orrery） | `decompiled/.../relics/Orrery.java` 是 `RelicTier.SHOP`，**根本不是 Boss 遗物**（onEquip 连开 4 次卡奖）。铁甲 BOSS 级遗物共 **22** 个。 | 删 Orrery；池 = 15 + 5 = **20**（见 §1.2） |
| 2 | 22 个遗物都可入池 | `SacredBark` 的"药水数值翻倍"要改 `game.rs:476-660` 约 15 个分支；`EmptyCage` 需要"交互式删 2 张卡"的决策面。两者本轮不实现。 | 池 = 20，剩下 2 个登记为**已知保真缺口**（§7） |
| 3 | 只补池 | `player.rs:741` 把 `slaverscollar` 放在**无条件 +1 能量**分支里——真机是**只在精英/Boss 战**加能量（`SlaversCollar.beforeEnergyPrep`）。这是先于本改造就存在的保真 bug，会让它在 20 池里**被系统性高估**。 | 修 `SlaversCollar` 条件能量（属于 epoch5 的一部分） |
| 4 | 抽 3 个用 `(rng+2)%15` / `(rng+4)%15` | 那是"位置偏置"的假保真：真机是 `returnRandomRelic` 三次**从池中移除**（无重复、无固定错位）。 | 改成**无放回抽样**（部分 Fisher–Yates），并做 canSpawn 过滤 |
| 5 | 删 `evaluateBossRelicChoice`（Java） | 删干净后，`macroModel` 未就绪（onnx 缺失/加载失败）时 AI 会**卡死在 Boss 遗物屏**——这是实机死锁，不是洁癖问题。 | Rust 端删；Java 端**保留为兜底**（主路径走 macro，与 `evaluateCardDraft` 的 value-head 兜底同构） |
| 6 | 只加 chest_offers/key_offers/key_takes | 三个数必须**分别**落在 TREASURE 相位上，否则分不清"没遇到宝箱"和"遇到了但不拿钥匙"。 | 见 §3.6 的精确计数口径 |
| 7 | `[RUN]` 逐批看碎心率 | `[RUN]` 的 `full runs` 是**单批 64 局**（`train_coevolution.py:6658` 过滤 `is_act4_branch/is_anneal/is_act3_entry` 后的余量），碎心 ±3.8pp/1000 局量级；阶梯每级只有几千局，逐批看必被噪声戏弄。 | 新增 `[RUN-CUM]` **累计合池**行，阶梯判定只用它 |
| 8 | 措施三按"AVX2 分发 + include_bytes! 自证"排期 | `mcts.rs:896` 的 `greedy_pick_cost_and_choice_baseline` 计时**包住了 `Game::new` + 6 次 `apply_action`**（26.9µs/次），断言 `per_call_us > 1.0` 恒真 ⇒ 任何微基准"收益"都无法被证伪。 | 措施三降级：**先修计时范围**，只做火焰图 + battle-net 上限探针（§5） |
| 9 | `run_ladder.py` 直接串阶梯 | `tools/run_ladder.py:96` 硬编码 `--macro-heart-potential 3.0`，而该潜力函数已实测为**反信息**（AUC 0.393 / Spearman −0.269）且现配置是 0；另有 `--battle-batch-size`/`--ckpt-every`/`--eval-every` 与 epic 配置漂移。 | 阶梯脚本对齐到 §4.2 的确定参数，且**只跑在 epoch5 之后** |
| 10 | 42.98 基线继续用于门测 | epoch5 改了 Boss 遗物发放（含 SlaversCollar 修 bug），**旧实机基线全部作废**。 | epoch5 上线后先重测实机基线（两批 ×25），再谈阶梯 |

---

## 一、目标、契约与验收

### 1.1 目标
把"Boss 遗物 3 选 1"从**写在仿真里的手写打分表**改成**三端一致的 RL 决策**，使梯度穿过它；同时把测量工具修到"能证伪"。

- 现状（`full_run.rs:1470-1492`、`:1512-1525`）：`evaluate_boss_relic_choice()` 手写表 argmax。每局最多 2 次（Act1→2、Act2→3 各一次；带三钥匙时 Act3→4 再 1 次）。
- 目标：`RunPhase::BossRelic` 新相位 → 3 个候选 → Python 打分 → Java 点选，行为由网络决定。

### 1.2 候选池（20，权威）
真机池 = `RelicLibrary.populateRelicPool(bossRelicPool, RelicTier.BOSS, Ironclad)` ∩ `canSpawn()`。铁甲 BOSS 级共 22 个：

```
BlackStar Astrolabe BlackBlood BustedCrown CallingBell CoffeeDripper CursedKey
Ectoplasm EmptyCage FusionHammer MarkOfPain PandorasBox PhilosopherStone
RunicCube RunicDome SacredBark RunicPyramid SlaversCollar SneckoEye Sozu
TinyHouse VelvetChoker
```

**入池 20 = 上述 22 − {SacredBark, EmptyCage}**（理由见 §7）。
引擎现状核对：`MarkOfPain`（`player.rs:745-750`，+1 能量 + 2 张 Wound）、`BlackBlood`（`full_run.rs:876-895` 胜利回 12，且**不移除 Burning Blood**——`BlackBlood.java` 只有 `canSpawn` 检查，没有 loseRelic，别自作聪明删它）、`RunicCube`（`player.rs:974/1033/1064`，掉血抽牌）**已实现**；`BustedCrown`（+1 能量 + 卡奖 3→1）、`SlaversCollar`（条件能量）**需实现/修**。
`canSpawn`：`BlackBlood` 要求 `has_relic("Burning Blood")`（铁甲恒真，但代码里要真的写，别假定）。
遗物名 → 观测槽位：`mod/src/main/resources/macro_obs_relics.json`（906 别名 / 槽位 0..178，**178 = Sapphire Key 保留位**，177 = WingedGreaves）。20 个候选名全部在表内（MarkOfPain 114 / BlackBlood 85 / BustedCrown 98 / SlaversCollar 127 / RunicCube 56 / PandorasBox 156 / SneckoEye 62 …）。

### 1.3 三端接口契约（唯一真相）
- **观测不新增维度**：候选遗物**只通过 descriptor 表达**，宏观 obs 仍是 `obs_vec()`；因此 `OBS_DIM`/`INPUT_DIM`/`StateEncoder` 不动（这是本轮风险最低的关键）。
- **descriptor 形态**（与宝箱遗物完全一致，复用 `MacroEncoder.encodeChestRelicCandidate`）：
  `d[OFF_DTYPE + DT_SHOP] = 1`，`d[OFF_SITEM + 1] = 1`，`d[OFF_CARD + relic_slot] = 1`，`d[OFF_SPRICE] = 0`。
- **决策**：`macro_net.score(obs, descs)` 的 3 路 softmax argmax（**不加 ε**，与 SHOP/CARD_REWARD 一致；ε 只用于 CAMPFIRE/TREASURE）。
- **相位串**：`"BOSS_RELIC"`（`phase_string()`、`lib.rs` 无改动）。

### 1.4 验收（全部为可执行命令，不是口号）
1. `cargo test --release --manifest-path slay_next/rust_engine/Cargo.toml` 全绿（原有 625 项 + 新增 ≥6 项）。
2. `python -m pytest slay_next/training/tests -q` 全绿（原有 218 项）。
3. 新单测 `test_boss_relic_phase_contract`：进入 `BossRelic` 后 `valid_macro_actions()` 返回 `[0,1,2]`，`execute_boss_relic_choice(0..2)` 都只发 1 个遗物且**不重复**，之后相位为 `Map` 且幕/楼层正确（act1→2 层 16、act2→3 层 33、act3→4 层 51）。
4. 新单测 `test_busted_crown_single_card_reward`：给 BustedCrown 的 Boss 战后 `current_rewards.len() == 1`，无则 `== 3`。
5. 新单测 `test_slavers_collar_energy_conditional`：普通战 `max_energy == 3`，精英/Boss 战 `== 4`。
6. 短训练冒烟（≤400 局，`--scaffold-keys 3`）：日志里出现 `BOSS_RELIC` 计数、`[RUN-CUM]` 行、`chest/key offers`，且 `macro_traj` 非空（说明新相位进了梯度）。
7. 实机：`BossRelicSelectScreen` 出现时日志为 `Boss Relic Macro -> <name> (score ...)`，不再出现 `Bilinear`。

---

## 二、执行次序（严格串行，每步都有回滚点）

```
S0 测量修复（不训练、不改规则）→ 提交
S1 Rust 引擎（BossRelic 相位 + 20 池 + BustedCrown/SlaversCollar）→ cargo test → 提交
S2 py_binding + Python build_choices（BOSS_RELIC）→ pytest → 提交
S3 Java 拦截 BossRelicSelectScreen → 编译 → 提交
S4 SIM_VERSION = epoch5 + pyd 六副本 + AGENTS.md → 提交
S5 全量回归（cargo + pytest + 400 局冒烟）→ 提交
S6 实机基线重测（两批 ×25）→ 之后才允许开阶梯（措施五）
```
**红线**：S0 不落地就不得开 S1——没有任何一天能靠"看起来更快"的微基准说服自己。

---

## 三、S0/S1/S2/S3 详规：措施四（本轮主体）

### 3.1 S0 测量修复（先做，独立提交）
1. **`[RUN-CUM]` 累计合池行**（`train_coevolution.py`，插在 `:6715` 的 `[RUN ...]` 之后）：
   - 持久累加器放在 `:5573` `_aux_hist` 旁（跨批存活区），**只存计数，不存 dict**（run dict 含 `macro_traj`，几万局会吃光内存）。
   - 字段：`n / floor_sum / act3 / act4 / heart / keys[3] / card_offers / card_picks / chest_offers / key_offers / key_takes / treasure_steps`。
   - 打印：`[RUN-CUM {done}/{args.games}] pooled runs N | mean floor | Act3 clear x (p%) | heart x (p%) | keys r/e/s% | chest offered/taken | key offered/taken`。
   - **阶梯判定只看这一行**。
2. **决策级遥测**（`train_coevolution.py:3452-3469` 旁，与 `campfire_ids`/`card_offers` 同层）：
   - `ph == "TREASURE"` 时：`treasure_steps += 1`；若 `len(exec_actions) >= 1` → `chest_offers += 1`；若 `1 in exec_actions` → `key_offers += 1`；若被选中且 `exec_actions[chosen_idx] == 1` → `key_takes += 1`。
   - 这三个数**必须**进 run record（`:3672-3720` 的 dict），否则 `[RUN-CUM]` 拿不到。
   - 口径陷阱：`TREASURE` 的 `exec_actions` 是 `[0, 1]`（遗物=0，钥匙=1）；钥匙只有在 `1 in acts` 时才是候选。
3. **`mcts.rs:896` 计时范围**：把 `greedy_pick_cost_and_choice_baseline` 的 `Instant::now()` 挪到只包 `greedy_pick(...)`，并断言 `per_call_us > 1.0` 这条**只在真实单步上**成立（当前包住 `Game::new` + 6 次 `apply_action`）。
4. **`tools/run_ladder.py:96`**：`--macro-heart-potential 3.0` → `0`；补 `--battle-batch-size 512`、`--ckpt-every 8`、`--eval-every 1024`；并在注释里写死"阶梯只跑 epoch5 之后"。

### 3.2 S1 Rust 引擎
文件：`slay_next/rust_engine/src/full_run.rs`、`player.rs`、`game.rs`。

(a) **新相位 + 字段**
- `RunPhase`（`:77-87`）加 `BossRelic`。
- 字段：`pub current_boss_relics: Vec<String>`（`:97+` 结构体里，`new()` `:256-291` 初始化为空）。
- **不需要** `pending_act_advance`：幕推进（act+1 / 进 Act4）与遗物选择**互不依赖**（相位推进期间不发生任何战斗，`apply_relics_at_battle_start` 在授予时再调），所以**先做幕推进、再进 BossRelic 相位**，比 v2 设想的"挂起 pending"少一半状态机。

(b) **`pick_card_reward`（`:1429-1556`）改造**
- act<3 分支（`:1437-1495`）：保留 act+=1 / `act_rows` / 地图重生成 / flame elite / boss_pool / 满血，**删掉** `:1472-1493` 的"15 池 + (rng+2)(rng+4) + argmax + grant + apply + phase=Map`，改成：
  ```rust
  let n = self.sample_boss_relics(3);   // 无放回抽样，填充 current_boss_relics
  debug_assert!(n > 0);
  self.phase = RunPhase::BossRelic;
  return;
  ```
- act==3 且三钥匙齐（`:1496-1546`）：同样保留 act=4 / floor 51 / act4 地图 / `CorruptHeart` / 满血，再抽样 → `BossRelic`。
- act==3 无钥匙：**保持** `:1541-1546` 的 `floor=51; phase=Victory`，**不抽遗物**（无 Act4，遗物对结局零影响，建模它只是白送一次决策）。
- act==4 打完：保持 `:1547-1552`。

(c) **新方法**
```rust
/// 真机 BossChest: returnRandomRelic(BOSS) × 3，无放回，canSpawn 过滤。
pub fn sample_boss_relics(&mut self, k: usize) -> usize {
    let mut pool: Vec<&'static str> = BOSS_RELIC_POOL
        .iter().copied()
        .filter(|r| *r != "BlackBlood" || self.player.has_relic("Burning Blood") || self.player.has_relic("BurningBlood"))
        .collect();
    let k = k.min(pool.len());
    for i in 0..k {                       // 部分 Fisher-Yates
        let j = i + (self.rng.next_u32() as usize) % (pool.len() - i);
        pool.swap(i, j);
    }
    self.current_boss_relics = pool[..k].iter().map(|s| s.to_string()).collect();
    k
}

pub fn boss_relic_choices(&self) -> Vec<String> { self.current_boss_relics.clone() }

pub fn execute_boss_relic_choice(&mut self, idx: usize) {
    let Some(name) = self.current_boss_relics.get(idx).cloned() else { return; };
    self.current_boss_relics.clear();
    self.grant_relic(&name);
    self.player.apply_relics_at_battle_start_out_of_battle();  // 见 (e)
    self.phase = RunPhase::Map;
}
```
- `BOSS_RELIC_POOL` 常量（20 条）替换原 `:51-57` 的 `BOSS_RELICS`（18 条，多出 `RunicCube/BlackBlood/MarkOfPain`，且与 15 池不同步——两套池子是本 bug 的温床，**只留一套**）。
- `valid_macro_actions()`（`:293-352`）加：`RunPhase::BossRelic => (0..self.current_boss_relics.len()).collect()`。

(d) **删手写表**：删 `evaluate_boss_relic_choice`（`:2516-2674`）与单测 `test_evaluate_boss_relic_scoring_matrix`（`:3107-3170`）；`grep -rn "evaluate_boss_relic_choice"` 必须为 0。

(e) **`SlaversCollar` 条件能量**（`player.rs:717-776`）
- 现状：`:741` 与 `philosophersstone/cursedkey/sozu/ectoplasm/velvetchoker` 同组**无条件** +1 能量。
- 改法：把它移出该组，改为
  ```rust
  "slaverscollar" => { if in_elite_or_boss { self.max_energy = (self.max_energy + 1).max(4); self.energy = self.energy.max(self.max_energy); } }
  ```
- 签名：新增 `apply_relics_at_battle_start_ctx(&mut self, in_elite_or_boss: bool)`，原 `apply_relics_at_battle_start()` 变成 `self.apply_relics_at_battle_start_ctx(false)` 的薄壳。**13 个现有调用点一行都不用改**（`full_run.rs:246/587/953/972/1590/1748/2083/2985/2992`、`game.rs:3525`、`py_binding.rs:960`），只有真战斗入口换成 ctx 版。
- 真战斗入口：`game.rs:98-110` 的 `Game::new`。**必须把 `:110` 的 `player.apply_relics_at_battle_start()` 挪到建怪之后**（`:146` 之后），因为要读 `monster.is_elite || monster.is_boss`：
  ```rust
  let in_elite_or_boss = monsters.iter().any(|m| m.is_elite || m.is_boss);
  player.apply_relics_at_battle_start_ctx(in_elite_or_boss);
  ```
  安全性：`apply_relics_at_battle_start` **不用 rng**，建怪只读遗物名（PreservedInsect/BagOfMarbles/PhilosophersStone），故重排不改任何随机流、不改怪物数值。

(f) **`BustedCrown`**
- `player.rs:741` 的能量组加 `"bustedcrown"`（它真机确实 +1 能量）。
- `full_run.rs:1125-1176` `generate_card_rewards`：`for _ in 0..3` → `let n = if self.player.has_relic("BustedCrown") || self.player.has_relic("Busted Crown") { 1 } else { 3 };`，`Vec::with_capacity(n)`。注意这会同时改变 rng 消耗与 `card_blizz_offset` 更新次数——**与真机一致**（真机也只 roll 1 张）。

(g) **反射/观测不变**：`player.rs:117-118` 的 burning/black blood 槽位映射已存在，不动。

### 3.3 S2 py_binding（`py_binding.rs`）
- `phase_string()`（`:535-547`）加 `RunPhase::BossRelic => "BOSS_RELIC"`。
- `step_macro()`（`:842-874`）加 `RunPhase::BossRelic => self.engine.execute_boss_relic_choice(action)`。
- 新方法 `#[pyo3] fn get_boss_relic_choices(&self) -> Vec<String>`（紧邻 `:1074` `get_chest_relic`）。

### 3.4 S2 Python（`train_coevolution.py`）
- `build_choices`（`:656-922`）在 `TREASURE` 分支后加：
  ```python
  if ph == "BOSS_RELIC":
      names = env.get_boss_relic_choices() if hasattr(env, "get_boss_relic_choices") else []
      if len(names) < 2:                 # 相位不完整时让上层兜底，绝不静默单候选
          return (ph, [], [])
      for i, r_name in enumerate(names):
          d = _blank()
          d[OFF_DTYPE + DT_SHOP] = 1.0
          d[OFF_SITEM + 1] = 1.0
          slot = _relic_slot(r_name)      # 抽出 TREASURE 里 901-905 的查表逻辑为函数
          if slot is not None and 0 <= slot < VOCAB_CAP:
              d[OFF_CARD + slot] = 1.0
          d[OFF_SPRICE] = 0.0
          descs.append(d); exec_actions.append(i)
      return ("boss_relic", descs, exec_actions)
  ```
- 主循环无需改：`len(descs)>=2` 走打分，`_execute_macro_choice(exec_actions[chosen])` 即 `step_macro(i)`；`macro_traj` 自动带上新相位。
- **不要把 `BOSS_RELIC` 加进 `macro_explore_eps`**（`:2576`）：它只在 `("CAMPFIRE","TREASURE")` 生效，保持不动。
- `_relic_slot(name)` 抽函数时顺手替换 `:786`/`:901` 两处重复查表（`:630`/`:2332` 语境不同，不动）。

### 3.5 S3 Java（`AIBattleController.java` / `MacroEncoder.java`）
- `handleBossRelicScreen()`（`:1516-1563`）：把 `:1522-1531` 的 bilinear 循环换成宏打分主路径：
  ```java
  float[] globalObs = MacroEncoder.encodeGlobalObs(player);
  AbstractRelic best = null; float bestScore = -1e9f;
  for (AbstractRelic r : relics) {
      float[] d = MacroEncoder.encodeChestRelicCandidate(r.relicId);   // 与 Python 同一 descriptor
      float s = macroModel.score(MacroEncoder.buildInputVector(globalObs, d));
      if (s > bestScore) { bestScore = s; best = r; }
  }
  ```
- **保留** `evaluateBossRelicChoice`（`:1592+）作为 `macroModel == null || !isReady()` 的兜底，日志区分 `Boss Relic Macro` / `Boss Relic Fallback`（理由见 §0-5）。
- `relicId` 带撇号（`"Slaver's Collar"` / `"Philosopher's Stone"` / `"Pandora's Box"`）：`encodeChestRelicCandidate` 已做 `OBS_RELIC_MAP` → `normKey` 双查，JSON 里两种拼写都在（`:790-805`），无需改。
- 不改 `MacroEncoder` 的 `OBS_DIM`/`DESC_DIM`。

### 3.6 遥测口径（写进上面的 S0）
| 字段 | 含义 | 陷阱 |
|---|---|---|
| `treasure_steps` | 进入过 TREASURE 相位的次数 | 宝箱相位每局最多 1 次/幕 |
| `chest_offers` | 宝箱给出"遗物"候选的次数 | 恒等于 `treasure_steps`（遗物永远是候选 0） |
| `key_offers` | 蓝钥匙**作为候选**出现的次数 | 仅当 `1 in acts`；无钥匙位时**不算 offer** |
| `key_takes` | 实际拿了钥匙的次数 | `key_takes / key_offers` 才是"宝箱取舍率"，`/ treasure_steps` 会把"没钥匙位"混进来 |

---

## 四、措施五（钥匙阶梯）：**必须排在 epoch5 之后**

### 4.1 为什么必须靠后
epoch5 改了 Boss 遗物发放与 SlaversCollar 能量，`42.98` 与阶梯各级历史数字全部作废。阶梯的意义是"在**当前**规则下测 Recall/宝箱的学习曲线"，规则一动，曲线不可比。

### 4.2 阶梯参数（确定版，替换 `run_ladder.py` 的漂移）
- 每级：`--macro-hp-mode delta`、`--macro-heart-potential 0`、`--scaffold-keys 3`（除被考察的那把钥匙）、`--battle-batch-size 512`、`--ckpt-every 8`、`--eval-every 1024`、逐级热启动。
- 级序：**keys=2 缺 Ruby**（`--scaffold-key-mode no-ruby`，学 Recall）→ **keys=2 缺 Sapphire**（学宝箱取舍）→ keys=1 → keys=0 → 实机门测。
- **20% rotate 掺杂**：`key_mode` 按批轮换 20% 的局到相邻级，防止把某把钥匙的样本饿死；但**判定统计只取本级的局**（用 run record 里的 tag 过滤，别混进合池）。
- 判定：`[RUN-CUM]` 的 `key_offers/key_takes`（宝箱）与 `campfire recall%`（红钥匙）必须是**单调向上**，且 `keys%` 三列同步抬升；否则不上下一级。

---

## 五、措施三（降级为"修表 + 观察"）

- **只做三件事**：(1) 修 `mcts.rs:896` 的计时范围（S0 已含）；(2) `cargo flamegraph` 抓一次 `apply_action` 热点，确认当前 `per_call_us` 真值；(3) battle-net 单次 forward 上限探针（batch=1/8/64 的 µs/样本），确认"是否值得做 AVX2"。
- **不做**（本轮）：AVX2 运行时分发、`include_bytes!` 自证改造、并行搜索（MCTS 目前不是瓶颈，策略瓶颈在卡组）。
- 判据：若修好计时后 `per_call_us` 仍 < 2µs，则措施三**结案**（v2 的微基准表 0.313/0.016/4.15/1.41/2.90/4.31µs 全部是在错误计时口径下产出的，不可引用）。

---

## 六、测试矩阵（S5）

| 层 | 命令 | 通过判据 |
|---|---|---|
| Rust 单测 | `cargo test --release --manifest-path slay_next/rust_engine/Cargo.toml` | 0 failed（原 625 + ≥6 新） |
| Rust 相位契约 | `cargo test boss_relic` | 见 §1.4-3/4/5 |
| Python 单测 | `python -m pytest slay_next/training/tests -q` | 0 failed |
| Python 相位契约 | 新增 `tests/test_boss_relic_phase.py` | `build_choices` 返回 3 个 descriptor，`DT_SHOP`/`SITEM+1`/`relic_slot` 各命中 1 |
| 短训练冒烟 | `python slay_next/training/train_coevolution.py --games 400 --scaffold-keys 3 --ckpt-every 8 ...` | 日志含 `BOSS_RELIC` 计数、`[RUN-CUM]`、`chest/key offers`，无 NaN |
| 实机 | `python scripts/deploy_model.py --tag ep5-smoke` + 2 批 ×25 | `Boss Relic Macro` 日志出现，无 `Bilinear`；`avg_floor >= 42.98 - 0.5` 且 `boss_reach >= 0.95` |

---

## 七、明确不做 / 已知保真缺口（必须写进文档，防止未来误判为 bug）

1. **`SacredBark`（不移除，不入池）**：真机 `onEquip` 对全部药水 `initializeData()`（数值翻倍）。引擎药水是 `game.rs:476-660` 的扁平 switch + 字面数值，需改约 15 个分支（FirePotion 20→40、BlockPotion 12→24、StrengthPotion 2→4、SpeedPotion 2→4、EnergyPotion 2→4、ExplosivePotion 10→20、WeakPotion 3→6、FearPotion 3→6、BloodPotion 20%→40% …）。**登记为 P1 缺口**，实现后入池 = 21。
2. **`EmptyCage`（不移除，不入池）**：需要"删 2 张卡"的交互决策面（新动作空间），本轮不做。
3. **Act3 无钥匙时不给 Boss 遗物**：真机开箱后 Proceed 即 Victory，遗物对结局无影响；模型化它只是白送一次无梯度决策。
4. **`BlackBlood` 不移除 `Burning Blood`**：反编译里确实没有 `loseRelic`，两者并存、胜利回血 6+12。**不要"修正"成移除**。
5. **`Orrery` 不是 Boss 遗物**（`RelicTier.SHOP`）：v2 的"缺 Orrery"是错判，永久删除该条。
6. **`evaluateBossRelicChoice`（Java）已整体删除（实施时改判）**：原计划留作兜底，但它与 Rust 的 `evaluate_boss_relic_choice` 是同一张手写评分表，留着等于第四端规则、且会在 macro 未就绪时静默把三选一降级成"手写经验"。实施改为：macro 不可用时**取第一个候选并打印显式告警** `[STS-AI] !! macroModel unavailable: boss relic choice fell back to the first candidate (...)`，把"降级"暴露在日志里而不是藏在分数里（呼应 §2.6 "决策流严禁静默吞掉异常"）。

---

## 八、S5 验收结果（2026-10-28 实测）

| 项 | 结果 |
|---|---|
| Rust 单测 | `cargo test --release` **634 passed / 0 failed**（epoch4 基线 625 + 新增 5 条 BossRelic 契约 + 重构用例） |
| Python | `pytest tests -q` **286 passed / 1 skipped**（epoch4 基线 218；新增 `test_boss_relic_phase.py` 6 条、`test_run_report.py` 5 条） |
| 引擎 | `SIM_VERSION = fidelity39-boss-relic-epoch5`（pyd 六副本 + `sts_native_search.dll` 已同步，import 实测回读一致） |
| Java | `javac --release 8` 全包编译 exit 0；`evaluateBossRelicChoice` 已从源码消失 |
| 冒烟 A（keys=3, 64 局） | `[RUN-CUM]` 正常打印；Act4 reach 4、碎心 1、无 NaN；ONNX 导出数值校验通过（7.27e-06 / 2.67e-05） |
| 冒烟 B（keys=2 缺 sapphire, 64 局） | **boss relics 71**（≈1.4/run，相位在跑）、**chest 84/84 steps**、**key 43/84 taken**（宝箱取舍率 51%）、sapphire 采集 83% |

### 8.1 期间修掉的两个**测量**缺陷（都不是 epoch5 引入的，但会遮蔽 epoch5 的判定）

1. **`tools/run_report.py` 把 cp936 日志当 utf-16 解码**：真实训练日志是"ASCII + 少量 cp936 字节"（ONNX 校验行里的 Δ），`read_text` 在 utf-8 失败后落到 utf-16 分支——任何偶数长度缓冲区都能"解码成功"，于是整份日志变成乱码，工具打印 *no [STEP] telemetry found*。**这正是阶梯判定最不能承受的失败**（看起来像"这一级什么都没发生"）。修复：utf-8 → gbk → utf-16 兜底；`CUM_RE` 同时兼容新增的 `| boss relics N` 段。回归测试 `tests/test_run_report.py`。
2. **Boss 遗物相位缺遥测计数**：`[RUN]`/`[RUN-CUM]` 新增 `boss relics N`。相位是每次换幕的前置门，若被跳过 run 会卡在 16/33/50 层且其它指标只会显示"楼层低"，无法定位。

### 8.2 复核时对原计划的修正（已落地，与 v3 文本不同处）

- Java `evaluateBossRelicChoice` **删除而非保留兜底**（见 §7.6）。
- 新增 `--scaffold-key-rotate-prob`（默认 0，阶梯在 pinned 级用 0.2）：v3 只说"20% rotate 掺杂"，但 `run_ladder.py` 原来是靠 `scaffold_key_mode != rotate` 完全不掺杂，长 pinned 段会让另外两把钥匙的机制退化。
- `[RUN-CUM]` 增加 `boss relics`、`chest`、`key taken/offered`；后两者只在有宝箱候选时出现（keys=3 时结构性为 0，不要误读为"宝箱没被走到"）。

**未纳入本计划的已知队列**（AGENTS.md §5）：宏观目标配比 / IS 估计器 / 冠军退火遗物三项双臂（P0 工单 1）、在线搜索双臂（工单 2）、Act2/3 怪物保真第二波（工单 3）、Metallicize 回合末伪影（工单 4）、Boss-only 搜索试点（工单 5）。

---

## 八、变更记录

### v3（2026-10-28）相对 v2
- 修正候选池：22 = 铁甲 BOSS 级全量；**入池 20**（删 Orrery；暂缓 SacredBark/EmptyCage）；新增 RunicCube/MarkOfPain/BlackBlood（已实现）与 BustedCrown/SlaversCollar（需实现/修）。
- 抽取改**无放回**（部分 Fisher–Yates），弃用 `(rng+2)/(rng+4)` 位置偏置。
- **取消 `pending_act_advance`**：幕推进先做、遗物选择后做，状态机减半。
- Act3 无钥匙**不抽遗物**。
- Java 保留 bilinear 为兜底；Rust 删干净。
- 新增 S0 测量修复（`[RUN-CUM]` 合池、treasure/chest/key 计数、`mcts.rs:896` 计时、`run_ladder.py` 参数漂移）。
- 措施三降级：只修表 + 火焰图 + battle-net 上限探针，AVX2 不做；v2 微基准表作废。
- 明确 `apply_relics_at_battle_start_ctx` 薄壳方案（13 个调用点零改动）+ `Game::new` 重排安全性论证（无 rng、怪物只读遗物名）。
- 补"明确不做/已知缺口"清单（SacredBark、EmptyCage、Act3 无钥匙、BlackBlood 并存、Orrery、Java 兜底）。
