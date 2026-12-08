# 怪物 AI / 意图机制规范（逆向自反编译源码）

## 一、回合流程

1. 战斗开始 init() 调 rollMove() 预选第一回合意图
2. 每只怪 takeTurn() 末尾 addToBot(RollMoveAction)
3. RollMoveAction → rollMove() → getMove(aiRng.random(99)) → setMove → 写 moveHistory + EnemyMoveInfo
4. createIntent() 把 move 同步到 intent/nextMove

## 二、moveHistory / getMove AI

- `setMove(byte nextMove, ...)`：nextMove != -1 时 append 进 moveHistory；moveHistory 永不重置
- 辅助方法：
  - `lastMove(move)`：上一个是 move
  - `lastMoveBefore(move)`：上上个是 move
  - `lastTwoMoves(move)`：上两个都是 move
- `rollMove()`：`getMove(aiRng.random(99))` → [0,99] 均匀随机，用阈值分支（num<25 等）+ lastMove 约束 + 内部 randomBoolean(p)

## 三、意图枚举（17 个）

ATTACK, ATTACK_BUFF, ATTACK_DEBUFF, ATTACK_DEFEND, BUFF, DEBUFF, STRONG_DEBUFF, DEBUG, DEFEND, DEFEND_DEBUFF, DEFEND_BUFF, ESCAPE, MAGIC, NONE, SLEEP, STUN, UNKNOWN

## 四、怪物数值与 AI 细则

### 4.1 Cultist（邪教徒）
- HP 48-54（A7 50-56）；攻击 6 固定；蓄力力量 A2-:3 / A2+:4 / A17+:5
- AI：首回合必蓄力（BUFF），此后永远平砍 6
- 蓄力机制：RitualPower atEndOfRound 每轮末叠力量，skipFirst 首轮跳过

### 4.2 GremlinNob（精英，怒气）
- HP 82-86（A3+ 85-90）；rushDmg 14（A3+ 16）；bashDmg 6（A3+ 8）；Anger 2（A18+ 3）
- AI：首回合必咆哮（BUFF）；之后 num<33 头槌（ATTACK_DEBUFF +易伤2），lastTwoMoves(猛冲) 则必头槌，否则猛冲
- **AngerPower.onUseCard**：玩家打技能牌 → 怪 +2 力量（A18+ +3）【Python 钩子】

### 4.3 JawWorm（大颚虫）
- HP 40-44；chompDmg 11/12；thrashDmg 7；thrashBlock 5；bellowStr 3/4/5；bellowBlock 6/9
- AI：首回合必噬咬；num<25 有约束；25-55 有约束；≥55 lastMove(2) 约束，多段二次随机

### 4.4 LouseNormal（红虱）& LouseDefensive（绿虱）
- 红：HP 10-15；绿：HP 11-17；biteDamage rng(5,7)/rng(6,8)
- 战前 CurlUpPower（卷缩）：受击时消耗一层抵消伤害；asc<7: rng(3,7) / A7: rng(4,8) / A17: rng(9,12)
- 红 AI：25% 蓄力（+力量3，A17+ 4），否则攻击；lastTwoMoves 防连击
- 绿 AI：25% 减益（Weak 2），否则攻击

## 五、Ritual（蓄力）机制

- 玩家侧：atEndOfTurn +amount 力量
- 怪物侧：atEndOfRound 每轮末 +amount 力量，skipFirst 首轮跳过（即首轮蓄力当轮不加，下一轮开始每轮+）
- Cultist 时序示例（ritualAmount=3）：
  - 第1回合蓄力：+0（skipFirst 关闭）
  - 第2回合末：+3 力量
  - 第3回合攻击 6+3=9，第3回合末 +3=6
  - 每轮末 +ritualAmount

## 六、死亡 / halfDead

- die()：currentHealth<=0 → isDying=true，deathTimer 递减后 isDead=true
- halfDead 仅多阶段 BOSS（Darkling/AwakenedOne）使用，普通怪默认 false
- 逃跑：isEscaping → escapeTimer → escaped

## 七、怪物伤害计算

```
tmp = baseDamage
for power in monster.powers:  tmp = atDamageGive(tmp, NORMAL)   # 力量/虚弱
for power in player.powers:   tmp = atDamageReceive(tmp, NORMAL) # 易伤
tmp = player.stance.atDamageReceive(...)
if backAttack: tmp *= 1.5
for power in monster.powers:  tmp = atDamageFinalGive(...)
for power in player.powers:   tmp = atDamageFinalReceive(...)
intentDmg = max(floor(tmp), 0)
```

## 八、Python 重写要点

1. init() 预 roll；takeTurn 后 RollMoveAction 排队选下个意图
2. getMove(aiRng.random(99)) + lastMove/lastMoveBefore/lastTwoMoves 约束 + randomBoolean(p)
3. moveHistory 永不重置；首个动作 byte 也写入
4. 蓄力 atEndOfRound 每轮末触发（非 atEndOfTurn）
5. 普通怪无 halfDead
6. Nob：玩家打技能牌时 +力量
7. 虱子：CurlUpPower 受击消耗层数抵消伤害
