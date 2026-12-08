"""Auto-generated from `schema/unified_schema.json` by `scripts/sync_unified_schema.py`.

DO NOT EDIT BY HAND. Update `schema/unified_schema.json` and run:
    python scripts/sync_unified_schema.py --emit-python
"""
from __future__ import annotations

VOCAB_SIZE: int = 1024
CONTENT_DIM: int = 24
UNIFIED_WIRE_BYTES: int = 17804
PUBLIC_ONNX_INPUTS: int = 13
PRIV_ONNX_INPUTS: int = 0

UNIFIED_CARD_BASE: int = 1
UNIFIED_MONSTER_BASE: int = 370
UNIFIED_POTION_BASE: int = 440
UNIFIED_RELIC_BASE: int = 480
UNIFIED_EVENT_BASE: int = 660
UNIFIED_ROOM_BASE: int = 730
UNIFIED_BOSS_BASE: int = 740
UNIFIED_ACTION_BASE: int = 760
UNIFIED_POWER_BASE: int = 768

CANONICAL_POTIONS: tuple[str, ...] = (
    "BloodPotion", "ElixirPotion", "HeartOfIron", "FirePotion", "BlockPotion",
    "StrengthPotion", "SpeedPotion", "EnergyPotion", "ExplosivePotion", "FearPotion",
    "WeakPotion", "AttackPotion", "SkillPotion", "PowerPotion", "ColorlessPotion",
    "RegenPotion", "DuplicationPotion", "DistilledChaos", "LiquidBronze", "GamblersBrew",
    "EssenceOfSteel", "AncientPotion", "CultistPotion", "FairyInABottle", "FruitJuice",
    "EntropicBrew", "SmokeBomb", "UnknownPotion", "DexterityPotion", "SwiftPotion",
    "FlexPotion", "BlessingOfTheForge", "LiquidMemories", "SneckoOil",
)

CANONICAL_POWERS: tuple[str, ...] = (
    "strength", "dexterity", "vulnerable", "weak", "frail", "barricade", "demonform", "feelnopain",
    "darkembrace", "corruption", "flamebarrier", "juggernaut", "rupture", "combust", "rage", "doubletap",
    "losestrength", "losedexterity", "vigor", "blur", "duplication", "energized", "drawcardnextturn", "evolve",
    "firebreathing", "brutality", "berserk", "nodraw", "thorns", "artifact", "buffer", "intangible",
    "noblock", "ritual", "regen", "nextturnblock", "metallicize", "platedarmor", "drawreduction", "hex",
    "confused", "entangled", "constricted", "poison", "curlup", "sporecloud", "enrage", "flight",
    "malleable", "painfulstabs", "curiosity", "timewarp", "corpseexplosion", "talktothehand", "lockon", "angry",
    "beatofdeath", "invincible", "slow", "shackled", "explosive", "fading", "shifting", "minion",
    "strengthup", "modeshift", "burst", "noxiousfumes", "equilibrium", "focus", "echoform", "electrodynamics",
    "selfrepair", "sadisticnature", "panache", "omega", "wrath", "calm", "divinity", "lifelink",
    "thievery", "split", "unawakened", "stasis", "compulsive", "backattack", "surrounded", "mayhem",
    "magnetism", "pennib", "thebomb",
)

CANONICAL_RELICS: tuple[str, ...] = (
    "burningblood", "blackblood", "crackedcore", "ringsnake", "puredwater",
    "akabeko", "anchor", "ancientteaset", "artofwar", "astrolabe",
    "bagofmarbles", "bagofpreparation", "birdfacedurn", "blackstar", "bloodvial",
    "bloodyidol", "bluecandle", "bottledflame", "bottledlightning", "bottledtornado",
    "brimstone", "bronzescales", "bustedcrown", "calipers", "callingbell",
    "captainswheel", "centennialpuzzle", "ceramicfish", "championbelt", "charonsashes",
    "chemicalx", "cloakclasp", "clockworksouvenir", "coffeedripper", "cursedkey",
    "darkstoneperiapt", "datadisk", "deadbranch", "dreamcatcher", "duvudoll",
    "ectoplasm", "emptycage", "enchiridion", "eternalfeather", "faceofcleric",
    "fossilizedhelix", "frozencore", "frozenegg2", "frozeneye", "fusionhammer",
    "gamblingchip", "ginger", "girya", "goldeneye", "goldenidol",
    "gremlinhorn", "gremlinvisage", "handdrill", "happyflower", "horncleat",
    "hoveringkite", "icecream", "incenseburner", "inkbottle", "inserter",
    "juzubracelet", "kunai", "lantern", "letteropener", "lizardtail",
    "magicflower", "mango", "markofpain", "markofthebloom", "matryoshka",
    "mawbank", "meatonthebone", "medicalkit", "melange", "membershipcard",
    "mercuryhourglass", "moltenegg2", "mummifiedhand", "mutagenicstrength", "necronomicon",
    "neowslament", "nilryscodex", "nlothsgift", "nlothshungryface", "nunchaku",
    "oddmushroom", "oddlysmoothstone", "oldcoin", "omamori", "orangepellets",
    "orichalcum", "ornamentalfan", "orrery", "pandorasbox", "pantograph",
    "papercrane", "paperphrog", "peacepipe", "pear", "pennib",
    "philosophersstone", "pocketwatch", "potionbelt", "prayerwheel", "preservedinsect",
    "prismaticshard", "questioncard", "redmask", "redskull", "regalpillow",
    "runiccapacitor", "runiccube", "runicdome", "runicpyramid", "sacredbark",
    "selfformingclay", "shovel", "shuriken", "singingbowl", "slaverscollar",
    "slingofcourage", "smilingmask", "sneckoeye", "sneckoskull", "sozu",
    "spiritpoop", "ssserpenthead", "stonecalendar", "strangespoon", "strawberry",
    "strikedummy", "sundial", "symbioticvirus", "theabacus", "theboot",
    "thecourier", "thespecimen", "threadandneedle", "tingsha", "tinychest",
    "tinyhouse", "toolbox", "torii", "toughbandages", "toxicegg2",
    "toyornithopter", "tungstenrod", "turnip", "unceasingtop", "vajra",
    "velvetchoker", "violetlotus", "waffle", "warpaint", "warpedtongs",
    "whetstone", "whitebeaststatue", "wingboots", "wristblade", "dugfresh",
    "mealticket", "cauldron", "dollysmirror",
)

RELIC_ALIASES: dict[str, str] = {
    "philosopherstone": "philosophersstone",
    "paperfrog": "paperphrog",
    "captainwheel": "captainswheel",
    "smoothstone": "oddlysmoothstone",
    "abacus": "theabacus",
    "boot": "theboot",
    "leeswaffle": "waffle",
    "sling": "slingofcourage",
    "courier": "thecourier",
    "moltenegg": "moltenegg2",
    "toxicegg": "toxicegg2",
    "frozenegg": "frozenegg2",
    "wingedgreaves": "wingboots",
    "neowsblessing": "neowslament",
    "gremlinmask": "gremlinvisage",
    "nlothsmask": "nlothshungryface",
    "snakeskull": "sneckoskull",
}
