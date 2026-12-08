"""Comprehensive audit of full-run element coverage: which core STS systems
are implemented vs missing in the training environment."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import random
from sts_env.full_run import FullRunEnv
from sts_env.relics import create_relic

env = FullRunEnv(seed=1)
print("=" * 60)
print("完整爬塔要素覆盖审计")
print("=" * 60)

# 1. 地图
print("\n[1] 地图: 15行x7列 + Boss")
print(f"    节点数: {len(env.current_map.nodes)}")
rt_counts = {}
for n in env.current_map.nodes:
    rt_counts[n.room_type.name] = rt_counts.get(n.room_type.name, 0) + 1
print(f"    房间分布: {rt_counts}")

# 2. 卡牌池
print("\n[2] 卡牌池: 可用卡牌")
from sts_env.cards.ironclad import create_card
test_cards = ["Strike_R", "Defend_R", "Bash", "Anger", "Cleave", "SwordBoomerang",
              "PommelStrike", "IronWave", "BodySlam", "Clash", "HeavyBlade",
              "PerfectedStrike", "ShrugItOff", "Uppercut", "Inflame", "BattleTrance",
              "Disarm", "Shockwave", "FlameBarrier", "GhostlyArmor", "SecondWind",
              "FeelNoPain", "DarkEmbrace", "Entrench", "SearingBlow", "Bludgeon",
              "Offering", "DemonForm", "Barricade", "Corruption", "Immolate", "Feed", "Berserk"]
missing_cards = []
for cid in env.card_pool:
    try:
        create_card(cid)
    except Exception as e:
        missing_cards.append((cid, str(e)))
print(f"    卡池声明: {len(env.card_pool)} 张, 不可创建: {missing_cards if missing_cards else '无'}")

# 3. 遗物
print("\n[3] 遗物: 池 + 可创建")
all_relics = env.relic_pool_common + env.relic_pool_uncommon + env.relic_pool_rare + env.relic_pool_boss + env.relic_pool_shop
missing_rel = []
for rid in set(all_relics):
    try:
        create_relic(rid, env.player)
    except Exception as e:
        missing_rel.append((rid, str(e)))
print(f"    遗物池: {len(set(all_relics))} 种, 不可创建: {missing_rel if missing_rel else '无'}")

# 4. 怪物池
print("\n[4] 怪物池: 各幕")
for act in [1, 2, 3]:
    weak = env.monster_pool_weak.get(act, [])
    elite = env.elite_pool.get(act, [])
    boss = env.boss_pool.get(act, [])
    print(f"    第{act}幕: 普通{len(weak)} 精英{len(elite)} Boss{len(boss)}")

# 5. 药水
print("\n[5] 药水: 池 + 是否有效果实现")
from sts_env.potions import *
potion_names = env.potion_pool
try:
    from sts_env import potions
    potion_classes = [n for n in dir(potions) if 'Potion' in n]
    print(f"    potions.py 类: {potion_classes}")
except ImportError as e:
    print(f"    potions.py 不存在: {e}")
print(f"    药水池: {potion_names}")

# 6. 事件
print("\n[6] 事件")
print(f"    事件种类: {list(env.event_defs.keys())}")

# 7. 商店
print("\n[7] 商店")
env._setup_shop()
item_types = {}
for it in env.shop_items:
    item_types[it['type']] = item_types.get(it['type'], 0) + 1
print(f"    商品构成: {item_types}")

# 8. 药水在战斗中的可用性
print("\n[8] 战斗中药水动作")
g = env.battle_env.game if env.battle_env else None
if g:
    valid = g.valid_actions()
    print(f"    战斗动作数: {len(valid)} (纯卡牌+结束回合)")
    print(f"    药水动作存在: {'是' if any('pot' in str(a) for a in valid) else '否'}")
