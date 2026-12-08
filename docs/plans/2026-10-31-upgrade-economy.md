# 升级经济：每一次 smith 值多少（2026-10-31）

## §0 结论先行

1. **升级不是「锦上添花」，是当前作业点附近的一阶杠杆。** 同一副 22 张卡组、同一个贪心叶子，Act-2 Slavers 在 0/22 升级时胜率 **1.7%**，4 张 **10.0%**，8 张 **33.3%**，12 张 **65.0%**；Hexaghost 是 0% → 5.0% → 58.3% → 88.3%。拐点在 **8–12 张**。
2. **训练跑法正停在拐点的脚下**：T3 臂 A（1280/3000 局）`deck 24.8 upg 5.4`，ep14 合池是 `deck 23.5 upg 4.2`。按上表，这几张的边际价值是每次 smith **≈ +6pp（Slavers）/ +13pp（Hexaghost）** 的 Boss 房胜率。
3. **策略把 75% 的营地用来休息、23% 用来 smith**，且行为与血量强相关：HP < 40% 时 smith 17%、40–70% 时 **0%**、> 70% 时 47%。也就是说它已经知道「伤重就休息」，但**中间血量一律休息**——而中间血量恰好是最常出现的营地状态。
4. 升级信息**不是表征盲区**：引擎在 `game.rs:3262` 的手牌 token 写 `if c.upgraded`，`player.rs:152 encode_deck_stats` 的 `out[5] = upgraded/n` 进 obs 69；宏观测的卡组块（`deck_obs_block`、`DECK_PHI_CARD_OFF + slot*2 + upgraded`）把每张卡的升级态编码成独立槽位。缺的只有**遥测与信用分配**，不是可观测性。

## §1 数据

### 1.1 升级阶梯（新增探针 `mcts.rs::upgrade_marginal_value`，`STS_PROBE=1`）

同一副卡组逐级升级，按真实玩家的 smith 顺序（Bash → Uppercut → Heavy Blade → Shrug ×2 → Flame Barrier → Inflame → Metallicize → Shockwave → Pommel → Twin Strike → Cleave → Iron Wave → Battle Trance → Dropkick → True Grit → Strike ×3 → Defend ×3），每格 60 局整场贪心 playout：

| 已升级 | Slavers 胜率 | 剩余 HP | Hexaghost 胜率 | 剩余 HP |
| --- | --- | --- | --- | --- |
| 0/22 | 1.7% | 3.0 | 0.0% | — |
| 4/22 | 10.0% | 9.2 | 5.0% | 11.3 |
| 8/22 | 33.3% | 16.6 | 58.3% | 26.0 |
| 12/22 | 65.0% | 22.7 | 88.3% | 37.8 |
| 16/22 | 78.3% | 24.5 | 90.0% | 41.4 |
| 22/22 | 76.7% | 29.4 | 96.7% | 46.5 |

补回 `act2_boss_is_winnable_from_full_hp` 的两个极端（0.8% / 80.0%），可见**阶梯在前半段最陡**，而训练跑法正在前半段。

### 1.2 策略实际的营地行为（新遥测 `campfire_ctx`）

- 冒烟 6 局（keys=3、ep12 权重）：`campfire rest/smith/... 75%/25% (n=32) | smith% by hp low 17% (n=6) mid 0% (n=11) high 47% (n=15) | upg@smith 0.6 upg@rest 3.2`。
- T3 臂 A（1046 局合池）：`campfire ... 75%/23%/0%/0%/0%/2% (n=265)`、`upg 5.4`。
- `upg@smith 0.6` vs `upg@rest 3.2` 说明它**在没升级时更愿意升级、在已升级后更愿意休息**——这个方向本身是对的，缺的是「中间血量也值得升级」这一步。

### 1.3 为什么中间血量一律休息可能不对

一次 Rest 大约回 30% 上限的血。一次 Smith 在拐点附近值 +6–13pp 的 Boss 房胜率（上表）。当前跑法的常见终局是**在 Act-2 Boss 房死掉 30%**（100 种子仿真评测的漏斗），而 Act-2 Boss 恰好是 8–12 张升级才稳的房间。所以争议点很具体：**把中间血量的营地换成 smith，能否用「更少的血进 Boss 房」换「Boss 房更高的胜率」**。

## §2 判读与三条 caveat

- 探针用的是**贪心叶子**，不是实机 pilot（search）；它测的是「这副牌在这个叶子上能不能赢」，用来给升级定价可以，直接换算成层数不行。
- 卡组是 stock 22（含 Act-1 奖励卡），不是真跑法合出来的 24.8 张；真卡组里高价值卡更多，边际可能更陡也可能更平——所以 §3 的判据是在**真权重真种子**上量的。
- 胜率 ≠ 层数。Boss 房胜率提高要经过 Act-3、Act-4 才能变成层数，中间还有其它漏斗。

## §3 预注册：先做干预测量，再谈训练

顺序固定，前一步不过就不做后一步。

**步骤 1（干预，不训练）**：给 `tools/eval_sim_search.py` 加一个只用于测量的开关 `--force-campfire {none,smith,rest}`，在 100 个 `data/confirm_seeds_100.json` 种子上跑同权重三臂（none / always-smith / always-rest），`--mode search --search-prior on`。
- **判据**：`always-smith` 的配对层数差 **≥ +2.0 层**且 CI 排除 0（用 `tools/compare_evals.py`）⇒ 升级经济确认为可干预的一阶杠杆，进步骤 2；落在 ±2 层内或为负 ⇒ **这条线关掉**，写进 `docs/STATE.md` 的负结果。
- 预期方向：`always-rest` 应该更差（血多但牌弱），`always-smith` 应该更好；**若 always-smith 反而更差，说明「血」才是那条真约束，升级是被血锁住的**，那么真正该动的是战斗侧（少掉血），不是营地侧。

**步骤 2（只改一件事的训练，仅在步骤 1 为正时）**：3000 局同起点双臂（同 seeds、同 batch、同 workers、同墙钟），臂 B 只加一件：`--scaffold-upgrades N`（开局送 N 次免费升级，逐级退火到 0），用来让「升级过的牌更强」这件事进入价值头。判据同门测：同面板配对 ≥ +2 层，且退火到 0 之后仍成立（否则只是送分，不是学会）。

**步骤 3（只有当步骤 2 也成立）**：把营地选择做成真正被搜索评估的决策（现在是宏策略先验 argmax），这才是「决策质量」层面的改动，成本远高于 1/2。

## §4 明确不做

- **不给 smith 加手写 prior**（例如「HP > 70% 就强制 smith」）。这正是本项目反复否决的做法：`reset_campfire_action_bias` 的教训是营地 one-hot 的手写偏置会把 Recall 学成没价值。
- **不给「升级数」加奖励项**。升级数是单调不减的状态量，对它的逐步奖励在一条轨迹上求和是常数，只会改常数不改最优策略；能改策略的只有「哪一次营地做 smith」的选择，而那是营地决策本身。

## §5 复现

```bash
# 升级阶梯（每次 ~0.1s，60 局/格）
cd slay_next/rust_engine && STS_PROBE=1 cargo test --release --lib upgrade_marginal_value -- --nocapture --test-threads=1
# 营地上下文遥测（任意一次训练或冒烟日志的 [RUN] 行）
.venv/Scripts/python.exe slay_next/training/train_coevolution.py --games 6 --batch 6 --workers 1 \
  --mcts-sims 5 --eval-every 512 --ckpt-every 8 --ckpt-dir scratch/smoke_campctx \
  --load-macro scratch/ep12/latest_macro.pt --load-battle scratch/ep12/latest_battle.pt \
  --scaffold-keys 3 --macro-hp-mode delta --macro-heart-potential 0
```

## §6 状态

- 2026-10-31：阶梯探针 + `campfire_ctx` 遥测已落地。
- 2026-10-31 傍晚：**步骤 1 已跑完，判据失败且方向相反 ⇒ 步骤 2、3 不做。**结果见 §7。

## §7 步骤 1 的实测结果（2026-10-31，100 种子、ep12 权重、prior on、search）

命令模板（三臂只有 `--force-campfire` 不同）：

```bash
for arm in none smith rest; do
  .venv/Scripts/python.exe tools/eval_sim_search.py --games 100 --mode search --search-prior on \\
    --seeds-file data/confirm_seeds_100.json --workers 12 --force-campfire $arm \\
    --macro-path scratch/ep12/latest_macro.pt --battle-path scratch/ep12/latest_battle.pt \\
    --dump scratch/fc_${arm}_ep12.json > scratch/fc_${arm}_ep12.log 2>&1
done
```

| 臂 | 平均楼层 | 相对 none 的配对差 | t | 95% CI | act3 clear | act4 reach |
| --- | --- | --- | --- | --- | --- | --- |
| `none`（策略自己选） | **40.65** | — | — | — | 21/100 | 7/100 |
| `smith`（每次营地都升级） | **35.59** | **−5.06 ± 1.23** | −4.11 | [−7.48, −2.64] | 15/100 | 0/100 |
| `rest`（每次营地都休息） | **36.94** | **−3.71 ± 1.15** | −3.23 | [−5.96, −1.46] | 14/100 | 5/100 |

两个极端都显著更差，CI 都排除 0，且优于 100 个种子里的多数（smith 优 17 劣 54，rest 优 13 劣 40）。

**钩子可信度**：`--force-campfire none` 在 ep12 权重上复现出 **40.65**，与 A/A 零点（同面板同权重、两遍逐位相同）一致 ⇒ 钩子在 `none` 下确实是 no-op，三臂的差异只能来自强制内容。

**一个必须先说清的坑**：`scratch/_force_campfire_3arms.sh` 最初没传 `--macro-path/--battle-path`，`tools/eval_sim_search.py` 于是读了 `checkpoints/coevolution/best_*.pt`（陈旧残骸，macro SHA `4cc41698901d6a9f` 而非 ep12 的 `17fe3bc1e274a0e5`），得到 none 37.99 / smith 33.98 / rest 35.98。三臂同权重所以内部仍可比（方向与重跑一致），但 `none` 因此锚不上 A/A 零点；脚本已补显式路径。

### 7.1 判读：血是真约束，升级被血锁住

§3 的预注册写了「若 always-smith 反而更差，说明血才是那条真约束」——正是这个结果。机理很直接：一局只有约 **6.5 次营地**（`dec CAMPFIRE ≈ 6.5`），全砍掉休息就没有回血渠道，而跑法的死因集中在 Act-2 Boss 房（100 局里 30 局死在 boss 房）与走廊战；血量短缺会把「多升的 4–5 张牌」的收益全部吃掉。

这与 §1.1 的阶梯**不矛盾**：同一副牌 0.8% → 全升级 80% 说的是「升级过的牌值多少」，而本节说的是「能不能靠不休息去换」。答案是**不能**。

### 7.2 结论

- 升级经济**不是**可干预的一阶杠杆（至少不是「多 smith」这一维）。步骤 2（`--scaffold-upgrades`）与步骤 3（营地做成搜索决策）**不做**。
- 营地策略本身**已经优于两个极端**（40.65 vs 35.59 / 36.94），不要再往它身上加手写规则或偏置。
- 真约束是血 ⇒ 该动战斗侧：少掉血（叶子的取血/输出兑换率已在 `docs/plans/2026-10-30-leaf-attribution.md` §6 测穿两端 46–48%）或**卡组质量**（少挨打），以及「中间血量的营地」这条具体争议点已随本实验关闭。