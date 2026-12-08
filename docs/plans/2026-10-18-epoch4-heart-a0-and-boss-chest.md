# Epoch 4 `fidelity38-act4-heart-epoch4`：A0 心脏数值 + 第三幕 Boss 宝箱

日期：2026-10-18
状态：已实现、已通过全量测试、已入训
前序：`2026-10-18-epoch3-heart-a0-fidelity.md`（只修了心脏的**被动能力**，没修**数值/行动序**）

---

## 1. 为什么要开新纪元

Epoch 2/3 的心脏战是**两个不同错误方向叠加**的产物，导致我们测出来的
`P(碎心 | Act4) ≈ 4.3%…20%` 这个数字**不代表真实游戏**：

| 项 | epoch ≤ 3 仿真 | 真实游戏（A0，反编译实证） | 偏差方向 |
| --- | --- | --- | --- |
| Echo（回响重击）| 45 | **40** | 仿真更难 |
| Blood Shots（血弹）| 15 × 2 | **12 × 2** | 仿真更难 |
| 行动序 | 固定 Script（Debilitate→Blood→Echo→Buff→…）| **随机**（`getMove` 用 `rng.random(99) < 50` 在两种攻击里选）| 仿真可预测 |
| 多段攻击 `Hits` 语义 | —— | Echo 两段同值 | —— |
| 第 3/4/5 次 Buff 的增益 | 固定序列 | `(turn/3 - 1)` 索引进递增表 | —— |

同时 epoch ≤ 3 还缺一个**结构性**收益：真实游戏在**每个**幕 Boss 之后都开
Boss 宝箱（卡奖 + Boss 遗物），第三幕也不例外；而仿真的 Act3→Act4 转换直接写在
`pick_card_reward` 里，**没有发 Boss 遗物**。于是每一次仿真进 Act4 都比实机少一个
遗物（可能是 SneckoEye / Astrolabe / Runic Dome 级别的强度）。

一个"更难的数值 + 可预测的行动序 + 少一个遗物"的心脏，教出来的策略既过度保守
又低估卡组收益。**修完再测，之前所有碎心率都要重测。**

## 2. 改动

### 2.1 心脏 A0 数值与行动序（`monster.rs`）

- `roll_intent(player_hp, rng)`：phase 0 用 `rng.next_u32() & 1` 在 Blood Shots / Echo
  之间选；phase 1 用 `move_idx != 2` 选"另一个"。
- A0 伤害表：Echo 40、Blood 12×2（phase 0/1/2 三张表齐备，沿用 A4/A9/A19 外推规则
  以外的真实值）。
- Buff 执行（`game.rs`）：`strength = max(0, strength) + 2`，再按
  `buff_idx = (turn/3).saturating_sub(1)` 索引 0→Artifact +2 / 1→BoD +1 /
  2→`painful_stabs = true` / 3→+10 力量 / 4+→+50 力量。
- 出生能力：`beat_of_death = 1`、`invincible = invincible_max = 300`、**无 Artifact**。

### 2.2 第三幕 Boss 宝箱（`full_run.rs`）

集齐三钥匙后，Act-3 Boss 的卡奖流程在切到 Act4 之前先走一遍 Boss 遗物选择：
与 Act-1/2 完全相同的 15 个候选池 + 同一个 `evaluate_boss_relic_choice` 启发式。
（该启发式本身仍是手写规则，属 P1 工单；这里只保证"发一个遗物"这件事不再缺失。）

## 3. 验证

- `tests/test_heart_a0_fidelity.rs`（新，3 个）：出生 powers、A0 伤害表 × 两种行动序
  跨 24 seeds、Buff 调度到第 5 次。
- `tests/test_act3_boss_chest.rs`（新，2 个）：三钥匙 → 发遗物且 `act == 4`；
  缺钥匙 → Victory 且不发遗物。
- 三个旧测试曾把**错误的**心脏写进断言，已改为真实值：
  `test_act1_to_act4_fidelity::test_tier2_feat11_turn4_buff_increments_beat_of_death`、
  `test_adversarial_m2_act4::test_adversarial_corrupt_heart_turn1_debilitate_and_turn4_buff`、
  `test_adversarial_m2_invariants::test_invariant_corrupt_heart_turn_rotation_and_scaling`。
- 全量 Rust：**625 passed / 0 failed**（18 个测试二进制）。
- 全量 Python：**216 passed / 1 skipped**。
- 六副本 pyd + `sts_native_search.dll` 同步，SHA256 `da8e03df…`；
  `sts_rust_engine.SIM_VERSION == train_coevolution.SIM_VERSION == fidelity38-act4-heart-epoch4`。

## 4. 跨纪元不可比

`P(碎心|Act4)` 在 epoch 3 下的测量值是 **20.2%**（`scratch/ep3`，512 局全流程，
22/109 Act-4 入口）。epoch 4 的心脏更弱、又多一个 Boss 遗物，所以：
**这个数字只能作为 epoch 4 的下界参考，不能当作回归判据。**

## 5. 入训配置（`scratch/ep4`）

```
--scaffold-keys 3 --scaffold-keys-decay-steps 100000   # 全程三钥匙：先把卡组这座墙推倒
--macro-hp-mode delta --macro-heart-potential 3.0
--battle-batch-size 256 --battle-amp --ckpt-every 8
--load-macro scratch/deck4/latest_macro.pt --load-battle scratch/deck4/latest_battle.pt
```

课程阶梯（后续串行，各自热启动）：

1. **keys=3**（本次）：最大化 Act-4 曝光 → 直接优化真正终局，梯度穿过整条建卡链。
2. **keys=2，缺 Ruby**：学 `Recall`（营地第 6 项）。
3. **keys=2，缺 Sapphire**：学宝箱取舍（真实采集率 27%）。
4. **keys=1**：两条同时学。
5. **keys=0**：真实跑法，进实机门测。

第 2/3 步需要 `--scaffold-missing-key` 这样的**钉死缺哪把钥匙**的开关；现有的
`--scaffold-keys 2` 是**对称轮换**（三分之一的局缺 Ruby），所以单机制的样本被稀释
3 倍。这是下一个要加的开关（不影响本次跑法）。
