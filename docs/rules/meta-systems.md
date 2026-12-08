# Meta 层系统规范（逆向自反编译源码，供 Python 完整爬塔重写）

> 来源：`decompiled/com/megacrit/cardcrawl/` 四个并行逆向 agent 的精确提炼。

## 一、地图与楼层流程

- 地图：15 行（y=0..14）× 7 列 + Boss（y=15）。y=0 起点，y=14 顶部。
- 必现行：y=0 战斗、y=8 宝箱、y=14 休息处。
- 房间概率：商店 5%、休息 12%、宝箱 0%、事件 22%、精英 8%、战斗 53%。
- 约束：Rest/Elite 不放 y≤4；Rest 不放 y≥13。
- 幕间治疗：A5+ 只回 75%，否则回满。
- 每幕开始重新生成地图；floorNum 每进房间 +1。
- 三幕 Boss：Exordium（Guardian/Hexaghost/SlimeBoss）、City（Champ/Automaton/Collector）、Beyond（Awakened One/Time Eater/Donu+Deca）。

## 二、卡牌奖励

- 3 选 1（Question Card +1，Busted Crown -2）。
- 稀有度：普通怪 3/37/60（稀/罕/普）；精英 10/40/50；Boss 必稀有。
- 同次奖励不重复；cardBlizzard 机制偏向久未出稀有。
- 升级概率：第一幕 0%；第二幕 25%（A12+ 12.5%）；第三幕 50%（A12+ 25%）。

## 三、商店

- 商品：5 张有色卡（1 张促销半价）+ 2 张无色 + 3 遗物（第3个SHOP池）+ 3 药水 + 移除卡服务。
- 卡牌价：COMMON 50 / UNCOMMON 75 / RARE 150（无色 ×1.2）。
- 遗物价：COMMON 150 / UNCOMMON 250 / RARE 300 / SHOP 150。
- 药水价：COMMON 50 / UNCOMMON 75 / RARE 100。
- 移除卡：75，每次 +25；SmilingMask 固定 50。
- 折扣：Courier ×0.8、MembershipCard ×0.5、A16+ ×1.1。

## 四、药水（战斗内使用）

- COMMON：FirePotion(20伤)、BlockPotion(12格挡)、StrengthPotion(2力)、BloodPotion(回20)、SwiftPotion(抽3)、EnergyPotion(2能量)、ExplosivePotion(全体10伤)、PoisonPotion(6毒)、DexterityPotion(2敏捷)、FearPotion(3易伤)、WeakenPotion(3虚弱)
- UNCOMMON：Elixir(耗尽手牌)、RegenPotion(5再生)、LiquidBronze(3荆棘)、DistilledChaosPotion
- RARE：Ambrosia(神格)、EntropicBrew(填满药水槽)
- 玩家默认 3 药水槽。

## 五、遗物

- 起始：BurningBlood（战斗胜利回 6 HP）。
- Boss 掉落 3 选 1；精英掉 1（50%常见/33%罕见/17%稀有）；商店第3个固定SHOP池。
- 关键遗物（精确效果见逆向报告）：
  - Common：Vajra(+1力)、Akabeko(首攻+8)、Anchor(首回合+10格挡)、BagOfPreparation(首回合抽2)、PenNib(第10攻×2)、OddlySmoothStone(+1敏捷)、Lantern(首回合+1能量)、BronzeScales(+3荆棘)、BloodVial(战斗开始回2)、Strawberry(+7maxHP)、Boot(<5伤→5)、SmilingMask(移除50)、PreservedInsect(精英-25%HP)
  - Boss：CoffeeDripper(+1能量禁回血)、Sozu(+1能量禁药水)、Ectoplasm(+1能量禁金币)、PhilosopherStone(+1能量敌人+1力)、RunicPyramid(不弃手牌)、PandorasBox(移起始牌换随机)、BustedCrown(+1能量奖励-2卡)、FusionHammer(+1能量禁锻造)、MarkOfPain(+1能量塞2伤口)、SneckoEye(抽2费用随机)

## 六、事件（第一幕代表）

- Big Fish：吃香蕉回 maxHP/3；吃甜甜圈+5maxHP；开盒得诅咒Regret+遗物
- Cleric：35金回25%；50金移除卡（A15+ 75）
- Dead Adventurer：25%遇敌（A15+ 35%），可搜3次得金/无/遗物
- Golden Idol：得遗物，然后三选一（诅咒/扣25%/扣8%maxHP）
- Living Wall：移除/变形/升级 1 张牌
- Mushrooms：战斗（得Odd Mushroom）/ 吃蘑菇回25%+诅咒Parasite
- Shining Light：扣20%HP（A15+ 30%），随机升级2张
- 圣池：Transmogrifier(变形)、Duplicator(复制)、AccursedBlacksmith(免费锻造/得Pain+WarpedTongs)

## 七、休息处

- Rest：回 maxHP×30%（RegalPillow +15）
- Smith：升级 1 张可升级牌
- CoffeeDripper 禁 Rest；FusionHammer 禁 Smith

## 八、战斗奖励

- 金币：普通 10-20、精英 25-35、Boss 95-105（A13 ×0.75）
- 药水 40% 掉落（Boss 不掉）
- 普通不掉遗物；精英掉 1；Boss 掉 1 稀有卡 + 3 选 1 Boss 遗物

## 九、Boss 数值（第一幕）

- SlimeBoss：HP140（A9 150）；Tackle 9/10；Slam 35/38；首回合塞3 Slimed；HP≤50%分裂成 SpikeSlime_L + AcidSlime_L（继承HP）
- TheGuardian：HP240（A9 250）；双阶段；FierceBash 32/36；Roll 9/10；Whirlwind 5×4；TwinSlam 8×2；防御态+20格挡+荆棘3/4
- Hexaghost：HP250（A9 264）；6球机制；Divider（HP/12+1）×6；Sear 6+Burn；Inferno 2×6

## 十、Ironclad 初始

- 牌组：5×Strike_R + 4×Defend_R + 1×Bash
- HP 80/80，能量 3，金币 99
- 起始遗物：BurningBlood
