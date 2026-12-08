# Ironclad 卡牌与 Power 规范（逆向自反编译源码）

## 一、AbstractCard 关键字段

- 枚举：CardType{ATTACK, SKILL, POWER, STATUS, CURSE}；CardTarget{ENEMY, ALL_ENEMY, SELF, NONE, SELF_AND_ENEMY, ALL}；DamageType{NORMAL, THORNS, HP_LOSS}
- 数值字段：baseDamage/baseBlock/baseMagicNumber（基础），damage/block/magicNumber（施放时修正后值）
- **施放时用修正后的 damage/block/magicNumber，不是 base**
- 升级：upgradeName()/upgradeDamage(n)/upgradeBlock(n)/upgradeMagicNumber(n)/upgradeBaseCost(n)
- makeStatEquivalentCopy()：新建实例重放升级

## 二、Power 精确规则

| Power | ID | 规则 | 衰减 |
|-------|-----|------|------|
| 力量 | Strength | 攻击+amount（NORMAL），可为负 | 不衰减 |
| 敏捷 | Dexterity | 格挡+amount（下限0） | 不衰减 |
| 易伤 | Vulnerable | 承伤×1.5（Odd Mushroom×1.25/Paper Frog×1.75） | 每轮-1，justApplied 首轮跳过 |
| 虚弱 | Weakened | 造成伤×0.75（Paper Crane×0.6） | 每轮-1，justApplied 首轮跳过 |
| 中毒 | Poison | 回合开始 HP_LOSS 扣 amount，扣后-1 | 每回合-1 |
| 再生 | Regeneration | 回合结束 heal(amount)，玩家则-1 | 玩家每回合-1 |
| 荆棘 | Thorns | 被攻击时反 THORNS 伤 | 不衰减 |
| 铁甲 | Metallicize | 回合结束+amount格挡 | 不衰减 |
| 仪式 | Ritual | 怪物每轮末+力量，skipFirst 首轮跳过 | 不衰减 |
| 恶魔形态 | Demon Form | 每回合抽牌后+力量 | 不衰减 |
| 镀甲 | Plated Armor | 回合结束+amount格挡；受真实HP损失时-1 | 受击-1 |

## 三、Ironclad 卡牌（首批实现）

| 卡牌 | 费用 | 类型 | 目标 | 基础 | 升级 |
|------|------|------|------|------|------|
| Strike_Red（打击） | 1 | ATTACK | ENEMY | 6伤 | 9伤 |
| Defend_Red（防御） | 1 | SKILL | SELF | 5格挡 | 8格挡 |
| Bash（重击） | 2 | ATTACK | ENEMY | 8伤+2易伤 | 10伤+3易伤 |
| Anger（愤怒） | 0 | ATTACK | ENEMY | 6伤+弃牌堆放副本 | 8伤 |
| Cleave（顺劈） | 1 | ATTACK | ALL_ENEMY | 8伤全体 | 11伤 |
| SwordBoomerang（剑回旋镖） | 1 | ATTACK | ALL_ENEMY | 3次×3伤随机 | 4次×3伤 |
| Uppercut（上勾拳） | 2 | ATTACK | ENEMY | 13伤+虚弱1+易伤1 | +虚弱易伤各2 |
| PommelStrike（剑柄打击） | 1 | ATTACK | ENEMY | 9伤+抽1 | 10伤+抽2 |
| IronWave（铁斩波） | 1 | ATTACK | ENEMY | 5伤+5格挡 | 7伤+7格挡 |
| BodySlam（肉搏） | 1 | ATTACK | ENEMY | 伤害=当前格挡 | 费用0 |
| Clash（冲突） | 0 | ATTACK | ENEMY | 14伤（手牌须全攻击） | 18伤 |
| Offering（献祭） | 0 | SKILL | SELF | 失6HP+2能量+抽3（耗尽） | 抽5 |
| Inflame（烈焰） | 1 | POWER | SELF | +2力量 | +3力量 |
| DemonForm（恶魔形态） | 3 | POWER | NONE | 每回合+2力量 | 每回合+3力量 |

## 四、状态牌

- Dazed（眩晕）：cost=-2，isEthereal=true，回合结束自动耗尽
- Wound（伤口）：cost=-2，纯占手牌
- Burn（灼烧）：cost=-2，回合结束时对自己造成2点 THORNS 伤害

## 五、伤害计算要点

1. 玩家攻击单目标：baseDamage → 遗物 atDamageModify → 玩家 powers atDamageGive（力量+/虚弱×0.75）→ stance → 敌方 powers atDamageReceive（易伤×1.5）→ 玩家 atDamageFinalGive → 敌方 atDamageFinalReceive → max(0, floor)
2. 格挡：baseBlock → powers modifyBlock（敏捷+）→ max(0, floor)
3. 回合末清格挡；力量/敏捷持续；易伤/虚弱/中毒每轮-1（新加首轮跳过）；铁甲/镀甲回合末补格挡
4. 荆棘/灼烧走 THORNS 类型不吃力量易伤
5. **虚弱（Weak）在施法端，易伤（Vulnerable）在受击端**
