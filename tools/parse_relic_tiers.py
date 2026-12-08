import glob, re

tier_map = {}
for f in glob.glob("decompiled/com/megacrit/cardcrawl/relics/*.java"):
    with open(f, "r", encoding="utf-8", errors="ignore") as fp:
        content = fp.read()
    m_id = re.search(r'public static final String ID = "([^"]+)";', content)
    m_tier = re.search(r'RelicTier\.([A-Z_]+)', content)
    if m_id and m_tier:
        name = m_id.group(1).replace(" ", "").replace("-", "").replace("'", "")
        tier = m_tier.group(1)
        tier_map[name] = tier

print(f"Total relics mapped: {len(tier_map)}")

relics = [
    "BagOfMarbles", "BagOfPreparation", "ArtOfWar", "CentennialPuzzle",
    "HappyFlower", "MagicFlower", "PaperPhrog", "PreservedInsect",
    "RegalPillow", "SmilingMask", "Sundial", "Torii", "TungstenRod",
    "WhiteBeastStatue", "Brimstone", "ChampionBelt", "CharonsAshes",
    "Strawberry", "Pear", "Mango", "Orichalcum", "MercuryHourglass",
    "Vajra", "Anchor", "BronzeScales", "ThreadAndNeedle", "Lantern",
    "ClockworkSouvenir", "OddlySmoothStone", "FossilizedHelix", "DuVuDoll",
    "RedSkull", "SelfFormingClay", "PenNib", "IncenseBurner", "Calipers",
    "DeadBranch", "IceCream", "Pocketwatch", "MummifiedHand", "Akabeko",
    "StoneCalendar", "Kunai", "Shuriken", "OrnamentalFan", "HornCleat",
    "CaptainsWheel", "UnceasingTop", "MeatOnTheBone", "Pantograph",
    "Girya", "PeacePipe", "Shovel"
]

by_tier = {}
for r in relics:
    key = r
    if key == "PaperPhrog": key = "PaperFrog"
    if key == "WhiteBeastStatue": key = "WhiteBeast"
    t = tier_map.get(key)
    if not t:
        # try matching substrings or stripped
        for k in tier_map:
            if k.lower() == r.lower() or r.lower() in k.lower():
                t = tier_map[k]
                break
    by_tier.setdefault(t or "UNKNOWN", []).append(r)

for t, lst in sorted(by_tier.items()):
    print(f"{t} ({len(lst)}): {lst}")
