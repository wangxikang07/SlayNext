# 战斗回合流程规范（逆向自反编译源码）

> 来源：`decompiled/com/megacrit/cardcrawl/` 反编译源码逐行阅读。供 Python 重写使用。

## 一、回合开始（玩家下一回合，精确顺序）

主循环在 `GameActionManager.getNextAction()`。回合开始实际顺序：

1. `applyStartOfTurnRelics()`：stance.atStartOfTurn → relics atTurnStart → blights atTurnStart（**此时未抽牌未给能量**）
2. `applyStartOfTurnPreDrawCards()`：手牌每张 atTurnStartPreDraw
3. `applyStartOfTurnCards()`：drawPile → hand → discardPile 每张 atTurnStart
4. `applyStartOfTurnPowers()`：玩家 powers atStartOfTurn
5. `applyStartOfTurnOrbs()`
6. turn+=1，turnHasEnded=false，清该回合临时计数
7. **清格挡**：Barricade/Blur power → 保留不清；Calipers relic → loseBlock(15)；否则 loseBlock() 全清
8. 若战斗未结束：抽 gameHandSize 张（DrawCardAction endTurnDraw=true，创建 PlayerTurnEffect）
9. applyStartOfTurnPostDrawRelics() + applyStartOfTurnPostDrawPowers()
10. 启用结束回合按钮

**能量重置**：PlayerTurnEffect 中 `energy.recharge()` = 设为 energyMaster（Ice Cream/Conserve 则叠加保留），然后 onEnergyRecharge + atEnergyGain。

## 二、回合结束（玩家点结束 → 怪物行动）

链：EndTurnButton → player.endTurnQueued → AbstractRoom.endTurn()：

1. player.applyEndOfTurnTriggers()（powers atEndOfTurn，毒伤结算等）
2. ClearCardQueueAction()
3. DiscardAtEndOfTurnAction()（见第四节）
4. 所有卡 resetAttributes()（恢复基础值）
5. EndTurnAction → turnHasEnded=true → WaitAction → 若 !skipMonsterTurn → MonsterStartTurnAction
6. 怪物阶段：queueMonsters → 逐怪 takeTurn() → applyTurnPowers()
7. 怪物回合末：monsters.applyEndOfTurnPowers()（atEndOfRound 触发，虚弱/易伤/仪式在此衰减）
8. 回到玩家回合开始

## 三、出牌步骤（玩家打出一张卡）

1. 检查 canUse：STATUS 卡 costForTurn<-1 且无 Medical Kit 不能出；CURSE 同理需 Blue Candle；目标存在；hasEnoughEnergy
2. 触发 onPlayCard 全链（玩家 powers、怪物 powers、relics、stance、blights、所有手牌卡）
3. `calculateCardDamage(target)` 计算当前伤害/格挡
4. `card.use(player, target)` 入队效果（DamageAction/ApplyPowerAction/GainEnergyAction 等）
5. UseCardAction 入队（结算卡去向）
6. **hand.removeCard(card)** 立即离开手牌
7. 扣能量：costForTurn>0 且 !freeToPlay() 且 !isInAutoplay → energy.use(costForTurn)（Corruption 下技能卡不耗能）
8. 卡去向：exhaust→消耗堆；POWER 类型→消耗；rebound→回抽牌堆；shuffleBack→抽牌堆顶；returnToHand→回手；默认→弃牌堆

## 四、抽牌 / 洗牌 / 手牌上限

- 抽牌：drawPile 非空取 getTopCard（**列表末尾=牌堆顶**），triggerWhenDrawn → hand.addToHand → removeTopCard；空则放弃
- **抽空堆**：DrawCardAction 先抽光当前堆 → EmptyDeckShuffleAction（弃牌堆洗成新抽牌堆）→ 继续抽
- **手牌上限 10**：抽到 10 即停；已超 10 不强制丢
- **回合末丢牌**：retain/selfRetain 卡移入 limbo 下回合放回；无 Runic Pyramid 遗物且无 Equilibrium power → 默认全部手牌随机丢弃到弃牌堆

## 五、伤害结算完整公式

### A. 玩家攻击伤害 `calculateCardDamage(monster)`：

```
tmp = baseDamage
for relic in player.relics:  tmp = relic.atDamageModify(tmp, card)
for power in player.powers:  tmp = power.atDamageGive(tmp, NORMAL, card)   # 力量+amount / 虚弱×0.75
tmp = player.stance.atDamageGive(tmp, NORMAL, card)                        # 姿态加成
for power in enemy.powers:   tmp = power.atDamageReceive(tmp, NORMAL, card) # 易伤×1.5
for power in player.powers:  tmp = power.atDamageFinalGive(tmp, ...)
for power in enemy.powers:   tmp = power.atDamageFinalReceive(tmp, ...)
tmp = max(tmp, 0); damage = floor(tmp)
```

### B. 格挡 `applyPowersToBlock()`：

```
tmp = baseBlock
for power in player.powers:  tmp = power.modifyBlock(tmp, card)      # 敏捷 +amount
for power in player.powers:  tmp = power.modifyBlockLast(tmp, card)
block = max(floor(tmp), 0)
```

### C. 实际承伤 `AbstractCreature.damage()`：

1. damageAmount = info.output；<0 → 0
2. IntangiblePlayer 且 damageAmount>1 → damageAmount=1（实体化）
3. **decrementBlock**：type!=HP_LOSS 且 currentBlock>0 才吸收：
   - damage > block：溢出=damage-block，格挡清0，返回溢出
   - damage == block：格挡归0，承伤0
   - damage < block：loseBlock(damage)，承伤0
4. **HP_LOSS 类型直接无视格挡**
5. currentHealth -= damageAmount；钳到 ≥0；≤0 → 死亡
6. 格挡吸收后溢出伤害才扣 HP；不会把溢出转成回复

### D. 格挡获得 `addBlock(int)`：

```
tmp = blockAmount
if player:  for relic: tmp = relic.onPlayerGainedBlock(tmp)
            for power: tmp = power.onGainedBlock(tmp)
currentBlock += floor(tmp)；上限钳 999
```

### E. 关键乘数

| 效果 | 修正 | 时机 |
|------|------|------|
| 力量 Strength | 攻击 +amount | atDamageGive，仅 NORMAL |
| 虚弱 Weak | 攻击 ×0.75（Paper Crane ×0.6） | atDamageGive，仅 NORMAL |
| 易伤 Vulnerable | 承伤 ×1.5（Odd Mushroom ×1.25 / Paper Frog ×1.75） | atDamageReceive，仅 NORMAL |
| 敏捷 Dexterity | 格挡 +amount（下限0） | modifyBlock |
| HP_LOSS | 无视格挡，不吃力量/虚弱/易伤 | — |
| THORNS | 荆棘反伤，不吃力量/易伤 | — |

## 六、能量

- 回合充值 = energy.recharge()：设为 energyMaster（满能量重置），Ice Cream/Conserve 叠加保留
- 耗能 = energy.use(cost)：totalCount -= cost，钳 ≥0
- 上限 999
- X 费卡（cost==-1）：打出能量 = energyOnUse（面板剩余）

## 七、关键常量速查

- 格挡上限 999，手牌上限 10，能量上限 999
- 易伤 ×1.5，虚弱 ×0.75，力量每点+1攻击，敏捷每点+1格挡
- 实体化：伤害>1 → 强制=1
- Calipers 遗物：回合初格挡掉到最多剩15
- 回合末默认丢弃全部手牌（除非 Runic Pyramid / Equilibrium）
