# Boss 战神经搜索试点 —— 立项文档（fidelity12）

> 本文档在立项时写死全部纪律条款。**没有退出标准的脚手架会变成永久建筑**——
> 退出标准（§5）与遥测格式（§6）是立项的一部分，不是事后补的。

## 1. 目标与范围

- 在**实机**为 Boss 战接入推理时搜索：Mod 将战斗状态同步给独立进程的 Rust 引擎，
  引擎跑神经引导搜索（学生价值头叶评估 + 终局推演），回传动作。
- **仅 Boss 战开启**：状态边界干净（单场战斗）、价值密度最高（当前到 Boss 全败，
  赢一场 = +1 幕）、同步面最小。
- 同步置信度低（状态校验不一致）→ **自动回退纯策略**，宁可弱不可错。

## 2. 架构：子进程 + socket

```
[游戏 JVM / Mod]                      [stsai-engine 子进程]
 状态采集(每决策点) --JSON/socket-->  状态注入 → 决定化抽牌堆
                    <--动作+遥测--   神经引导搜索(终局+价值叶)
 动作执行 + 预测-实测遥测记录
```

- **选子进程而非内嵌（JNA）**：隔离性是试点的生命线——引擎崩溃不带走跑局，
  回退路径天然存在。决策间隔 0.15s，socket 5-20ms 无感。
  协议验证完毕后才考虑 JNA 内嵌省序列化开销（**试点阶段不做**）。
- 引擎进程生命周期：Mod 启动时拉起，watchdog 心跳（2s），死亡即重拉并强制
  纯策略模式直到下一次校验通过。

## 3. 同步协议（状态注入）

每个决策点发送一条 `SYNC`（JSON）：

```json
{
  "v": 1,                        // 协议版本，不匹配即拒绝
  "epoch": "fidelity12-...",     // 引擎校验与模型同纪元，否则拒绝
  "turn": 7,
  "player": {"hp": 43, "max_hp": 80, "block": 5, "energy": 2,
             "strength": 1, "dexterity": 0, "weak": 0, "vulnerable": 1,
             "powers": {...}},
  "hand":   [{"id": "Strike_R", "up": false}, ...],
  "draw_count": 12,              // 只传数量，不传顺序（不可见信息）
  "draw_pool": ["Strike_R", ...],// 未知牌多重集（主牌组-手牌-弃牌-消耗）
  "discard": [...], "exhaust": [...],
  "monsters": [{"name": "Hexaghost", "hp": 180, "max_hp": 250, "block": 0,
                "intent": "Attack", "intent_damage": 12, "intent_hits": 6,
                "strength": 0, "weak": 0, "vulnerable": 0}],
  "rng_seed": 123456
}
```

- **决定化（核心工作量）**：抽牌堆顺序对 AI 不可见。引擎每次仿真从 `draw_pool`
  随机重洗填充（用 `rng_seed + sim_idx` 派生），多仿真平均掉牌序运气——
  这正是 ISMCTS 本义。需要引擎新增 `sync_battle_state()` 中途注入接口。
- **校验回退**：引擎注入后回传 `ACK` + 关键不变量（双方血量/手牌数/怪物数），
  Mod 比对；任何字段不一致 → 本场战斗剩余回合**纯策略**，并记一条
  `SYNC-MISMATCH` 遥测（§6）。

## 4. 双臂门测协议（归因纪律）

- 每次搜索门测**必须**同时跑同权重纯模型批次（同 ONNX、同纪元、最好同种子配对）。
- 历史条目带 `mode: pure|search`（real_gate_history.json 已支持），趋势永不断档。
- 判据沿用门规：25-30 局/批，正式裁决双批取均值，同种子配对降方差。
- **禁止**"搜索 + 新训练权重"混跑——收益归因必须干净。

## 5. 退出标准（立项即写死）

**当纯策略实机达到：均层 ≥ 18 且 Boss 到达率 ≥ 60%，撤除搜索，回归轻部署。**

- 当前纯策略基线：15.93 层 / 67% Boss（fidelity11-v6）。Boss 条件已达，
  层数未达——两条件 AND。
- 触发后：搜索进程退役，门测回到纯臂，搜索代码冻结保留（不合入主部署路径）。
- 每轮搜索门测报告必须对照本条检查并写明距退出标准的差距。

## 6. 预测-实测遥测（第一个持续的实机保真度数据源）

搜索的副产品是项目首个**前瞻性**保真度数据——此前所有保真度审计都靠死亡回放
反推，这个遥测是预测在先、结算在后，攒起来就是下一轮仿真修复的直接工单清单。

**格式（每回合一条，JSONL → `_sts_instances/pN/telemetry/*.jsonl`）**：

```json
{"run": "1788018326", "turn": 7, "battle": "Hexaghost",
 "predicted": {"incoming_damage": 72, "intent": "Attack", "lethal": false,
               "hp_after_enemy": 31},
 "actual":    {"incoming_damage": 68, "intent": "Attack",
               "hp_after_enemy": 35},
 "delta":     {"damage": 4, "hp": 4, "intent_match": true},
 "sync_mode": "search", "fallback": false}
```

- 字段纪律：`predicted` 必须是引擎在动作前的原始预测；`actual` 是实机结算后读回；
  `delta` 由 Mod 计算。`sync_mode`: search|pure；`fallback`: 本回合是否回退。
- 消费方式（后续纪元开工单用）：按怪物名聚合 `delta` 分布，|delta|≥3 的回合
  抽样回放 → 定位怪物意图/伤害/状态结算的仿真失真。
- **遥测在纯策略模式下同样记录**（预测来自引擎对当前状态的评估）——
  数据源不依赖搜索开关。

## 7. 实施里程碑

1. 门规与统计修复 —— **已完成**（25 局默认、mode 入档、坏字段修复）
2. 引擎 `sync_battle_state()` + 决定化 + `battle_leaves` 复用 —— **引擎侧已完成**
   （`sync.rs`：SyncBattleState + Game::from_sync_state + 每仿真决定化重洗；
   注入保真测试通过：重建态与源战斗编码逐位一致。py_binding 暴露与搜索接线在里程碑 3）
3. Mod 同步采集 + socket 客户端 + 校验回退 —— 前置件已就位（ObsDumper 的快照字段即 SYNC 词汇表）
4. 遥测记录（§6 格式）
5. 双臂门测（25-30 局 × 2 批，同种子配对）
6. 对照 §5 退出标准出裁决报告
