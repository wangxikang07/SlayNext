package com.stsai;

import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.map.MapEdge;
import com.megacrit.cardcrawl.map.MapRoomNode;
import com.megacrit.cardcrawl.monsters.AbstractMonster;
import com.megacrit.cardcrawl.potions.AbstractPotion;
import com.megacrit.cardcrawl.potions.PotionSlot;
import com.megacrit.cardcrawl.powers.AbstractPower;
import com.megacrit.cardcrawl.relics.AbstractRelic;
import com.megacrit.cardcrawl.rooms.EventRoom;
import com.megacrit.cardcrawl.rooms.MonsterRoom;
import com.megacrit.cardcrawl.rooms.MonsterRoomBoss;
import com.megacrit.cardcrawl.rooms.MonsterRoomElite;
import com.megacrit.cardcrawl.rooms.RestRoom;
import com.megacrit.cardcrawl.rooms.ShopRoom;
import com.megacrit.cardcrawl.rooms.TreasureRoom;
import com.megacrit.cardcrawl.shop.ShopScreen;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.LongAdder;

/**
 * Epoch 8 Unified Entity Transformer Encoder (Java 8, lockstep parity with Rust {@code preview.rs} + {@code map.rs}).
 */
public final class UnifiedEncoder {
    public static final int UNIFIED_VOCAB_SIZE = 1024;
    public static final int N_CORE = 36;
    public static final int TOK_FEAT_DIM = 32;
    public static final int N_POOLS = 5;
    public static final int POOL_CAP = 48;
    public static final int POOL_FEAT_DIM = 4;
    public static final int N_CANDS = 76;
    public static final int CAND_FEAT_DIM = 16;
    public static final int PW_CAP = 32;
    public static final int PW_FEAT_DIM = 4;
    public static final int MV_CAP = 16;
    public static final int MV_FEAT_DIM = 8;
    public static final int UNIFIED_WIRE_BYTES = 17804;
    public static final int ACTION_END_TURN = 75;
    public static final int POTION_ACTION_BASE = 50;
    public static final int POTION_SLOTS = 5;

    public static final int UNIFIED_CARD_BASE = 1;
    public static final int UNIFIED_MONSTER_BASE = 370;
    public static final int UNIFIED_POTION_BASE = 440;
    public static final int UNIFIED_RELIC_BASE = 480;
    public static final int UNIFIED_EVENT_BASE = 660;
    public static final int UNIFIED_ROOM_BASE = 730;
    public static final int UNIFIED_BOSS_BASE = 740;
    public static final int UNIFIED_ACTION_BASE = 760;
    public static final int UNIFIED_POWER_BASE = 768;

    public static final int KIND_PAD = 0;
    public static final int KIND_GLOBAL = 1;
    public static final int KIND_PLAYER_PREVIEW = 2;
    public static final int KIND_HAND_CARD = 3;
    public static final int KIND_MONSTER = 4;
    public static final int KIND_POTION = 5;
    public static final int KIND_ROUTE_SUMMARY = 6;
    public static final int KIND_MACRO_OPT = 7;

    public static final int DEC_COMBAT = 0;
    public static final int DEC_MAP = 1;
    public static final int DEC_CAMPFIRE = 2;
    public static final int DEC_SHOP = 3;
    public static final int DEC_EVENT = 4;
    public static final int DEC_CARD_REWARD = 5;
    public static final int DEC_TREASURE = 6;
    public static final int DEC_BOSS_RELIC = 7;
    public static final int DEC_COMBAT_SELECT = 8;
    public static final int DEC_DECK_SELECT = 9;
    public static final int DEC_NEOW = 10;
    public static final int DEC_DECK_REMOVE = 11;

    // RoomType indices matching Rust py_binding.rs::route_dp_from_edges
    public static final int RT_MONSTER = 0;
    public static final int RT_ELITE = 1;
    public static final int RT_REST = 2;
    public static final int RT_SHOP = 3;
    public static final int RT_EVENT = 4;
    public static final int RT_TREASURE = 5;
    public static final int RT_BOSS = 6;

    // CardType constants matching CARD_TYPES table
    private static final int CT_ATTACK = 0;
    private static final int CT_SKILL = 1;
    private static final int CT_POWER = 2;
    private static final int CT_CURSE = 3;
    private static final int CT_STATUS = 4;

    private UnifiedEncoder() {}

    public static final class UnifiedFrame {
        public final int[][] tokInts = new int[N_CORE][4];
        public final float[][] tokFeats = new float[N_CORE][TOK_FEAT_DIM];
        public final int[][] poolIds = new int[N_POOLS][POOL_CAP];
        public final float[][][] poolFeats = new float[N_POOLS][POOL_CAP][POOL_FEAT_DIM];
        public final float[] poolCounts = new float[N_POOLS];
        public final int[][] candRefs = new int[N_CANDS][4];
        public final float[][] candFeats = new float[N_CANDS][CAND_FEAT_DIM];
        public final float[] candMask = new float[N_CANDS];
        public int mode = 1;
        public int decisionType = DEC_COMBAT;
        public final int[][] pwInts = new int[PW_CAP][2];
        public final float[][] pwFeats = new float[PW_CAP][PW_FEAT_DIM];
        public final int[][] mvInts = new int[MV_CAP][2];
        public final float[][] mvFeats = new float[MV_CAP][MV_FEAT_DIM];

        public UnifiedFrame() {
            for (int a = 0; a < N_CANDS; a++) {
                Arrays.fill(candRefs[a], -1);
            }
        }
    }

    public static final class CardData {
        public String name;
        public boolean upgraded;
        public Integer costOverride;
        public int misc;
        public int timesUpgraded;

        public CardData(String name, boolean upgraded, Integer costOverride) {
            this(name, upgraded, costOverride, 0, upgraded ? 1 : 0);
        }

        public CardData(String name, boolean upgraded, Integer costOverride, int misc) {
            this(name, upgraded, costOverride, misc, upgraded ? 1 : 0);
        }

        public CardData(String name, boolean upgraded, Integer costOverride, int misc, int timesUpgraded) {
            this.name = name == null ? "" : name;
            this.timesUpgraded = Math.max(timesUpgraded, upgraded ? 1 : 0);
            this.upgraded = this.timesUpgraded > 0 || upgraded;
            this.costOverride = costOverride;
            this.misc = misc;
        }
    }

    public static final class MonsterData {
        public String name = "";
        public int hp;
        public int maxHp;
        public int block;
        public boolean alive = true;
        public String intent = "UNKNOWN";
        public int intentDamage;
        public int intentHits;
        public int intentBlock;
        public int intentSlimed;
        public int lastMove = 255;
        public int secondLastMove = 255;
        public final Map<String, Integer> powers = new HashMap<>();
    }

    public static final class CombatData {
        public int hp = 80;
        public int maxHp = 80;
        public int block = 0;
        public int energy = 3;
        public int maxEnergy = 3;
        public int turn = 1;
        public int act = 1;
        public int floor = 0;
        public int gold = 0;
        public int ascensionLevel = 0;
        public String bossName = "";
        public boolean hasRunCtx = false;
        public Boolean isHardOrBoss = null;
        public Float floorsToBoss = null;
        public int playerFacing = -1;
        public boolean rubyKey = false;
        public boolean emeraldKey = false;
        public boolean sapphireKey = false;
        public final Map<String, Integer> playerPowers = new HashMap<>();
        public final List<String> potions = new ArrayList<>();
        public final List<String> relics = new ArrayList<>();
        public final Map<String, Integer> relicCounters = new HashMap<>();
        public final List<CardData> hand = new ArrayList<>();
        public final List<CardData> drawPile = new ArrayList<>();
        public final List<CardData> discardPile = new ArrayList<>();
        public final List<CardData> exhaustPile = new ArrayList<>();
        public final List<CardData> masterDeck = new ArrayList<>();
        public final List<MonsterData> monsters = new ArrayList<>();
        public final List<float[]> routeAheadFeats = new ArrayList<>();
        public final List<Integer> routeAheadRoomTypes = new ArrayList<>();
        public final List<Boolean> routeAheadFlame = new ArrayList<>();
    }

    private static final String[] CANONICAL_RELICS = new String[] {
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
        "mealticket", "cauldron", "dollysmirror"
    };

    private static final Map<String, Integer> CANONICAL_RELIC_POS = new HashMap<>();
    static {
        for (int i = 0; i < CANONICAL_RELICS.length; i++) {
            CANONICAL_RELIC_POS.put(CANONICAL_RELICS[i], i);
        }
    }

    private static final String[] CANONICAL_BOSSES = new String[] {
        "theguardian", "hexaghost", "slimeboss",
        "champ", "bronzeautomaton", "thecollector",
        "timeeater", "awakenedone", "donu", "corruptheart"
    };

    public static final String[] CANONICAL_POWERS = new String[] {
        "strength", "dexterity", "vulnerable", "weak", "frail", "barricade", "demonform", "feelnopain",
        "darkembrace", "corruption", "flamebarrier", "juggernaut", "rupture", "combust", "rage", "doubletap",
        "losestrength", "losedexterity", "vigor", "blur", "duplication", "energized", "drawcardnextturn",
        "evolve", "firebreathing", "brutality", "berserk", "nodraw", "thorns", "artifact", "buffer",
        "intangible", "noblock", "ritual", "regen", "nextturnblock", "metallicize", "platedarmor",
        "drawreduction", "hex", "confused", "entangled", "constricted", "poison", "curlup", "sporecloud",
        "enrage", "flight", "malleable", "painfulstabs", "curiosity", "timewarp", "corpseexplosion",
        "talktothehand", "lockon", "angry", "beatofdeath", "invincible", "slow", "shackled",
        "explosive", "fading", "shifting", "minion", "strengthup", "modeshift", "burst", "noxiousfumes",
        "equilibrium", "focus", "echoform", "electrodynamics", "selfrepair", "sadisticnature", "panache",
        "omega", "wrath", "calm", "divinity",
        "lifelink", "thievery", "split", "unawakened", "stasis", "compulsive", "backattack", "surrounded",
        "mayhem", "magnetism", "pennib", "thebomb"
    };

    private static final Map<String, Integer> CANONICAL_POWER_POS = new HashMap<>();
    static {
        for (int i = 0; i < CANONICAL_POWERS.length; i++) {
            CANONICAL_POWER_POS.put(CANONICAL_POWERS[i], i);
        }
        CANONICAL_POWER_POS.put("sharphide", CANONICAL_POWER_POS.get("thorns"));
        CANONICAL_POWER_POS.put("flex", CANONICAL_POWER_POS.get("losestrength"));
        CANONICAL_POWER_POS.put("strengthdown", CANONICAL_POWER_POS.get("losestrength"));
        CANONICAL_POWER_POS.put("dexteritydown", CANONICAL_POWER_POS.get("losedexterity"));
        CANONICAL_POWER_POS.put("dexloss", CANONICAL_POWER_POS.get("losedexterity"));
        CANONICAL_POWER_POS.put("genericstrengthuppower", CANONICAL_POWER_POS.get("strengthup"));
        CANONICAL_POWER_POS.put("genericstrengthup", CANONICAL_POWER_POS.get("strengthup"));
        CANONICAL_POWER_POS.put("drawcard", CANONICAL_POWER_POS.get("drawcardnextturn"));
        CANONICAL_POWER_POS.put("notdraw", CANONICAL_POWER_POS.get("nodraw"));
        CANONICAL_POWER_POS.put("nodrawpower", CANONICAL_POWER_POS.get("nodraw"));
        CANONICAL_POWER_POS.put("noblockpower", CANONICAL_POWER_POS.get("noblock"));
        CANONICAL_POWER_POS.put("duplicationpower", CANONICAL_POWER_POS.get("duplication"));
        CANONICAL_POWER_POS.put("energizedblue", CANONICAL_POWER_POS.get("energized"));
        CANONICAL_POWER_POS.put("intangibleplayer", CANONICAL_POWER_POS.get("intangible"));
        CANONICAL_POWER_POS.put("regenerate", CANONICAL_POWER_POS.get("regen"));
        CANONICAL_POWER_POS.put("regeneration", CANONICAL_POWER_POS.get("regen"));
        CANONICAL_POWER_POS.put("weakened", CANONICAL_POWER_POS.get("weak"));
        CANONICAL_POWER_POS.put("confusion", CANONICAL_POWER_POS.get("confused"));
        CANONICAL_POWER_POS.put("anger", CANONICAL_POWER_POS.get("angry"));
        CANONICAL_POWER_POS.put("echo", CANONICAL_POWER_POS.get("echoform"));
        CANONICAL_POWER_POS.put("sadistic", CANONICAL_POWER_POS.get("sadisticnature"));
        CANONICAL_POWER_POS.put("retainhand", CANONICAL_POWER_POS.get("equilibrium"));
        CANONICAL_POWER_POS.put("stancewrath", CANONICAL_POWER_POS.get("wrath"));
        CANONICAL_POWER_POS.put("stancecalm", CANONICAL_POWER_POS.get("calm"));
        CANONICAL_POWER_POS.put("stancedivinity", CANONICAL_POWER_POS.get("divinity"));
        CANONICAL_POWER_POS.put("regrow", CANONICAL_POWER_POS.get("lifelink"));
        CANONICAL_POWER_POS.put("reactive", CANONICAL_POWER_POS.get("compulsive"));
    }

    private static final ConcurrentHashMap<String, LongAdder> UNKNOWN_ENTITY_COUNTS = new ConcurrentHashMap<>();

    private static void recordUnknownEntity(String kind, String raw) {
        String norm = normalizeKey(raw);
        if (norm.isEmpty()) return;
        if ("unknown".equals(norm) || "unknownpotion".equals(norm)) return;
        UNKNOWN_ENTITY_COUNTS.computeIfAbsent(kind + ":" + norm, k -> new LongAdder()).increment();
    }

    public static Map<String, Long> snapshotAndResetUnknownEntities() {
        Map<String, Long> out = new TreeMap<>();
        for (Map.Entry<String, LongAdder> e : UNKNOWN_ENTITY_COUNTS.entrySet()) {
            long v = e.getValue().sumThenReset();
            if (v > 0L) out.put(e.getKey(), v);
        }
        UNKNOWN_ENTITY_COUNTS.entrySet().removeIf(e -> e.getValue().sum() == 0L);
        return out;
    }

    public static Map<String, Long> getUnknownEntityCounts() {
        Map<String, Long> out = new TreeMap<>();
        for (Map.Entry<String, LongAdder> e : UNKNOWN_ENTITY_COUNTS.entrySet()) {
            long v = e.getValue().sum();
            if (v > 0L) out.put(e.getKey(), v);
        }
        return out;
    }

    public static int canonicalPowerVocabId(String name) {
        if (name == null || name.isEmpty()) return -1;
        String nk = normalizeKey(name);
        // Synthetic internal counters inserted by buildLiveCombatData, not real StS powers.
        if ("cardsplayedthisturn".equals(nk) || "timesdamaged".equals(nk)) return -1;
        if (nk.startsWith("thebomb")) {
            nk = "thebomb";
        }
        Integer pos = CANONICAL_POWER_POS.get(nk);
        if (pos == null) {
            recordUnknownEntity("power", name);
            return -1;
        }
        return UNIFIED_POWER_BASE + pos;
    }

    private static boolean isBooleanCanonicalPowerVid(int vid) {
        switch (vid - UNIFIED_POWER_BASE) {
            case 5:
            case 9:
            case 27:
            case 39:
            case 40:
            case 41:
            case 49:
            case 51:
            case 52:
            case 62:
            case 63:
            case 68:
            case 71:
            case 76:
            case 77:
            case 78:
            case 79:
            case 81:
            case 82:
            case 83:
            case 84:
            case 85:
            case 86:
            case 89:
                return true;
            default:
                return false;
        }
    }

    private static int intentToMoveTypeId(String intent) {
        if (intent == null) return 10;
        String u = intent.toUpperCase(Locale.ROOT);
        if ("ATTACK".equals(u)) return 1;
        if ("DEFEND".equals(u)) return 2;
        if ("BUFF".equals(u) || "DEFEND_BUFF".equals(u)) return 3;
        if ("DEBUFF".equals(u) || "STRONG_DEBUFF".equals(u) || "DEFEND_DEBUFF".equals(u)) return 4;
        if ("ATTACK_DEFEND".equals(u)) return 5;
        if ("ATTACK_BUFF".equals(u)) return 6;
        if ("ATTACK_DEBUFF".equals(u)) return 7;
        if ("SLEEP".equals(u)) return 8;
        if ("STUN".equals(u)) return 9;
        return 10;
    }

    // Exact 0..47 ordinals matching slay_next/rust_engine/src/events.rs::EventId
    private static final String[] CANONICAL_EVENTS = new String[] {
        "scrapooze", "goldenwing", "worldofgoop", "livingwall", "bigfish",
        "shininglight", "thecleric", "mushrooms", "deadadventurer", "matchandkeep",
        "womaninblue", "goldenidol", "facetrader", "ssserpenthead", "accursedblacksmith",
        "bonfirespirits", "duplicator", "purifier", "upgradeshrine", "wheelofchange",
        "thelab", "councilofghosts", "vampires", "drugdealer", "nest",
        "thelibrary", "themausoleum", "colosseum", "thejoust", "maskedbandits",
        "forgottenaltar", "cursedtome", "backtobasics", "knowingskull", "mindbloom",
        "sensorystone", "falling", "windinghalls", "moaihead", "themysterioussphere",
        "tombredmask", "secretportal", "transmorgrifier", "fountainofcleansing", "designer",
        "nloth", "beggar", "wemeetagain"
    };

    private static final Map<String, Integer> CANONICAL_EVENT_POS = new HashMap<>();
    static {
        for (int i = 0; i < CANONICAL_EVENTS.length; i++) {
            CANONICAL_EVENT_POS.put(CANONICAL_EVENTS[i], i);
        }
        // Slay the Spire runtime class simple names, Event.ID, Event.NAME, and aliases
        CANONICAL_EVENT_POS.put("gooppuddle", 2);
        CANONICAL_EVENT_POS.put("cleric", 6);
        CANONICAL_EVENT_POS.put("gremlinmatchgame", 9);
        CANONICAL_EVENT_POS.put("thewomaninblue", 10);
        CANONICAL_EVENT_POS.put("goldenidolevent", 11);
        CANONICAL_EVENT_POS.put("ssserpent", 13);
        CANONICAL_EVENT_POS.put("sssserpent", 13);
        CANONICAL_EVENT_POS.put("sssserpenthead", 13);
        CANONICAL_EVENT_POS.put("liarsgame", 13);
        CANONICAL_EVENT_POS.put("theaccursedblacksmith", 14);
        CANONICAL_EVENT_POS.put("bonfire", 15);
        CANONICAL_EVENT_POS.put("bonfireelementals", 15);
        CANONICAL_EVENT_POS.put("purificationshrine", 17);
        CANONICAL_EVENT_POS.put("gremlinwheelgame", 19);
        CANONICAL_EVENT_POS.put("lab", 20);
        CANONICAL_EVENT_POS.put("ghosts", 21);
        CANONICAL_EVENT_POS.put("augmenter", 23);
        CANONICAL_EVENT_POS.put("thenest", 24);
        CANONICAL_EVENT_POS.put("library", 25);
        CANONICAL_EVENT_POS.put("mausoleum", 26);
        CANONICAL_EVENT_POS.put("colosseump1", 27);
        CANONICAL_EVENT_POS.put("colosseump2", 27);
        CANONICAL_EVENT_POS.put("colosseumpart2", 27);
        CANONICAL_EVENT_POS.put("joust", 28);
        CANONICAL_EVENT_POS.put("themoaihead", 38);
        CANONICAL_EVENT_POS.put("mysterioussphere", 39);
        CANONICAL_EVENT_POS.put("tomboflordredmask", 40);
        CANONICAL_EVENT_POS.put("transmogrifier", 42);
        CANONICAL_EVENT_POS.put("fountainofcurseremoval", 43);
        CANONICAL_EVENT_POS.put("designerinspire", 44);
        CANONICAL_EVENT_POS.put("designerinspireshop", 44);
        CANONICAL_EVENT_POS.put("thebeggar", 46);
    }

    /** Map live StS / Rust event ID or name to canonical vocab id UNIFIED_EVENT_BASE + ordinal (660..707). */
    public static int canonicalEventIdx(String eventId) {
        if (eventId == null || eventId.isEmpty()) return UNIFIED_EVENT_BASE;
        Integer ord = CANONICAL_EVENT_POS.get(normalizeKey(eventId));
        return ord != null ? (UNIFIED_EVENT_BASE + ord) : UNIFIED_EVENT_BASE;
    }

    private static final int UNKNOWN_CARD_IDX = 368;
    private static final String[] CARD_ENUM_NAMES = {
        "Strike_R", "Defend_R", "Bash", "Cleave", "IronWave", "PommelStrike", "TwinStrike", "HeavyBlade", "BodySlam", "Headbutt",
        "Thunderclap", "Clothesline", "WildStrike", "PerfectedStrike", "Clash", "Anger", "Havoc", "SwordBoomerang", "ShrugItOff", "TrueGrit",
        "Warcry", "Flex", "Armaments", "Uppercut", "Carnage", "Hemokinesis", "Pummel", "Dropkick", "Rampage", "SearingBlow",
        "SeverSoul", "Whirlwind", "BloodForBlood", "SpotWeakness", "Disarm", "GhostlyArmor", "PowerThrough", "SecondWind", "Entrench", "FlameBarrier",
        "DualWield", "SeeingRed", "BattleTrance", "Bloodletting", "Shockwave", "Intimidate", "Rage", "InfernalBlade", "Inflame", "Metallicize",
        "Combust", "DarkEmbrace", "Evolve", "FeelNoPain", "FireBreathing", "Rupture", "Bludgeon", "Feed", "FiendFire", "Immolate",
        "Reaper", "Impervious", "Offering", "Exhume", "DoubleTap", "LimitBreak", "Barricade", "DemonForm", "Corruption", "Juggernaut",
        "Brutality", "Berserk", "Strike_G", "Defend_G", "Neutralize", "Survivor", "Bane", "DaggerSpray", "DaggerThrow", "FlyingKnee",
        "PoisonedStab", "QuickSlash", "Slice", "SneakyStrike", "SuckerPunch", "Acrobatics", "Backflip", "CloakAndDagger", "DeadlyPoison", "Deflect",
        "DodgeAndRoll", "Outmaneuver", "Prepared", "BladeDance", "AllOutAttack", "Backstab", "Choke", "Dash", "EndlessAgony", "Eviscerate",
        "Finisher", "Flechettes", "HeelHook", "MasterfulStab", "Predator", "RiddleWithHoles", "Skewer", "UnderhandedStrike", "Blur", "BouncingFlask",
        "CalculatedGamble", "Catalyst", "CripplingPoison", "Distraction", "EscapePlan", "Expertise", "LegSweep", "Reflex", "Setup", "Tactician",
        "Terror", "PiercingWail", "Accuracy", "Caltrops", "Footwork", "InfiniteBlades", "NoxiousFumes", "WellLaidPlans", "AThousandCuts", "DieDieDie",
        "GlassKnife", "GrandFinale", "Unload", "Adrenaline", "Alchemize", "BulletTime", "Burst", "CorpseExplosion", "Doppelganger", "Malaise",
        "Nightmare", "PhantasmalKiller", "StormOfSteel", "AfterImage", "Envenom", "ToolsOfTheTrade", "WraithForm", "Strike_B", "Defend_B", "Zap",
        "Dualcast", "BallLightning", "Barrage", "BeamCell", "ColdSnap", "CompileDriver", "Claw", "GoForTheEyes", "Rebound", "Streamline",
        "SweepingBeam", "Coolheaded", "ConserveBattery", "Hologram", "Leap", "SteamBarrier", "Turbo", "Stack", "Blizzard", "Bullseye",
        "DoomAndGloom", "FTL", "GeneticAlgorithm", "LockOn", "Melter", "RipAndTear", "Scrape", "Sunder", "Aggregate", "AutoShields",
        "BootSequence", "Chaos", "Chill", "Consume", "Darkness", "DoubleEnergy", "Equilibrium", "ForceField", "Fusion", "Glacier",
        "Overclock", "Recycle", "ReinforcedBody", "Reprogram", "Skim", "Tempest", "WhiteNoise", "Capacitor", "Defragment", "Heatsinks",
        "HelloWorld", "Loop", "SelfRepair", "StaticDischarge", "Storm", "AllForOne", "CoreSurge", "Hyperbeam", "MeteorStrike", "ThunderStrike",
        "Amplify", "Fission", "MultiCast", "Rainbow", "Reboot", "Seek", "BiasedCognition", "Buffer", "CreativeAI", "EchoForm",
        "Electrodynamics", "MachineLearning", "Strike_P", "Defend_P", "Eruption", "Vigilance", "BowlingBash", "Consecrate", "CrushJoints", "CutThroughFate",
        "EmptyFist", "FlurryOfBlows", "FlyingSleeves", "FollowUp", "JustLucky", "SashWhip", "Crescendo", "EmptyBody", "Evaluate", "Halt",
        "PressurePoints", "Prostrate", "Protect", "ThirdEye", "Tranquility", "CarveReality", "Conclude", "FearNoEvil", "ReachHeaven", "SandsOfTime",
        "SignatureMove", "TalkToTheHand", "Tantrum", "Wallop", "WaveOfTheHand", "Weave", "WheelKick", "WindmillStrike", "Collect", "DeceiveReality",
        "EmptyMind", "ForeignInfluence", "Indignation", "InnerPeace", "Meditate", "Perseverance", "Pray", "Sanctity", "SimmeringFury", "Swivel",
        "Worship", "WreathOfFlame", "BattleHymn", "Establishment", "Fasting", "Foresight", "LikeWater", "MentalFortress", "Nirvana", "Study",
        "Rushdown", "Recursion", "Brilliance", "LessonLearned", "Ragnarok", "Alpha", "Blasphemy", "ConjureBlade", "DeusExMachina", "Judgement",
        "Omniscience", "Scrawl", "Vault", "Wish", "DevaForm", "Devotion", "MasterReality", "SpiritShield", "Apparition", "Bite",
        "Jax", "RitualDagger", "SadisticNature", "Panache", "MindBlast", "DarkShackles", "DeepBreath", "Discovery", "DramaticEntrance", "Enlightenment",
        "Finesse", "FlashOfSteel", "Forethought", "GoodInstincts", "Impatience", "JackOfAllTrades", "Madness", "PanicButton", "Purity", "SwiftStrike",
        "Trip", "Blind", "BandageUp", "Apotheosis", "Chrysalis", "HandOfGreed", "Magnetism", "MasterOfStrategy", "Mayhem", "Metamorphosis",
        "Panacea", "SecretTechnique", "SecretWeapon", "TheBomb", "ThinkingAhead", "Transmutation", "Violence", "Shiv", "Smite", "Safety",
        "Insight", "Miracle", "Beta", "Omega", "Expunger", "ThroughViolence", "Dazed", "Wound", "Burn", "Slimed",
        "Void", "AscendersBane", "Clumsy", "CurseOfTheBell", "Decay", "Doubt", "Injury", "Necronomicurse", "Normality", "Pain",
        "Parasite", "Pride", "Regret", "Shame", "Writhe", "RecklessCharge", "Sentinel", "BurningPact", "Unknown"
    };
    private static final int[] CARD_TYPES = {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 0, 1, 0, 2, 2, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 2, 0, 0, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 1, 1, 1};
    private static final int[] CARD_COST_BASE = {1, 1, 2, 1, 1, 1, 1, 2, 1, 1, 1, 2, 1, 2, 0, 0, 1, 1, 1, 1, 0, 0, 1, 2, 2, 1, 1, 1, 1, 2, 2, -1, 4, 1, 1, 1, 1, 1, 2, 2, 1, 1, 0, 0, 2, 0, 0, 1, 1, 1, 1, 2, 1, 1, 1, 1, 3, 1, 2, 2, 2, 2, 0, 1, 1, 1, 3, 3, 3, 2, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 2, 2, 1, 1, 1, 1, 1, 1, 1, 2, -1, 1, 1, 2, 1, 1, 2, 1, 0, 1, 2, -2, 1, -2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 3, 1, 2, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 2, 0, 1, 1, 1, 1, 1, 3, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 0, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 5, 1, 1, 0, -1, 1, 1, 0, 1, 1, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 2, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 1, 2, 2, 0, 0, 0, 2, 0, -1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1};
    private static final int[] CARD_COST_UPG = {1, 1, 2, 1, 1, 1, 1, 2, 0, 1, 1, 2, 1, 2, 0, 0, 0, 1, 1, 1, 0, 0, 1, 2, 2, 1, 1, 1, 1, 2, 2, -1, 3, 1, 1, 1, 1, 1, 1, 2, 1, 0, 0, 0, 2, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 2, 2, 2, 2, 0, 0, 1, 1, 2, 3, 2, 2, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 2, 2, 1, 1, 1, 1, 1, 1, 1, 2, -1, 1, 1, 2, 1, 1, 2, 1, 0, 1, 2, -2, 1, -2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 3, 1, 2, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 2, 0, 1, 1, 1, 1, 1, 3, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 0, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 5, 1, 1, 0, -1, 1, 1, 0, 1, 1, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 2, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 1, 1, 1, 2, 0, 0, 0, 2, 0, -1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1};
    private static final int[] CARD_FLAGS = {96, 0, 96, 0, 96, 112, 96, 96, 96, 96, 0, 96, 96, 96, 96, 96, 3, 0, 16, 0, 19, 0, 0, 96, 108, 96, 99, 112, 96, 96, 96, 0, 96, 96, 99, 12, 0, 0, 0, 0, 0, 3, 16, 0, 3, 3, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 96, 99, 99, 0, 3, 3, 19, 3, 0, 1, 0, 0, 0, 0, 0, 0, 96, 0, 96, 0, 96, 0, 96, 96, 96, 112, 96, 96, 96, 16, 16, 3, 96, 0, 0, 0, 16, 3, 0, 99, 96, 96, 3, 96, 96, 96, 96, 96, 112, 96, 96, 0, 0, 0, 16, 99, 96, 3, 0, 16, 0, 0, 0, 0, 99, 3, 0, 0, 0, 0, 0, 0, 0, 3, 96, 0, 0, 19, 3, 0, 3, 99, 3, 99, 3, 3, 3, 0, 0, 0, 0, 96, 0, 0, 0, 96, 0, 96, 96, 112, 96, 96, 96, 96, 16, 16, 0, 0, 0, 0, 0, 0, 0, 96, 0, 16, 3, 96, 96, 0, 0, 96, 0, 0, 3, 0, 3, 0, 96, 0, 0, 0, 3, 0, 19, 3, 0, 0, 16, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 99, 3, 0, 0, 3, 19, 0, 3, 19, 3, 0, 0, 0, 4, 0, 0, 96, 0, 96, 0, 96, 0, 96, 112, 96, 0, 96, 96, 0, 96, 3, 0, 16, 0, 0, 0, 0, 0, 3, 3, 0, 96, 96, 96, 96, 96, 96, 96, 96, 0, 112, 96, 0, 3, 16, 3, 0, 16, 3, 0, 3, 16, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 16, 16, 0, 0, 99, 0, 3, 3, 3, 3, 99, 3, 19, 3, 3, 0, 0, 0, 0, 7, 96, 0, 99, 0, 0, 96, 99, 16, 1, 3, 0, 16, 112, 0, 0, 16, 3, 3, 3, 3, 96, 32, 32, 3, 3, 3, 96, 0, 19, 0, 3, 3, 17, 17, 0, 17, 3, 19, 3, 99, 3, 19, 3, 0, 0, 96, 99, 15, 0, 0, 3, 15, 12, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 96, 0, 16, 0};
    private static final Map<String, Integer> CARD_ALIASES = new HashMap<>();
    static {
        for (int i = 0; i < CARD_ENUM_NAMES.length; i++) {
            if (i == 107 || i == 169) continue; // Mirror Rust CardId::from_str exact mapping
            String nm = CARD_ENUM_NAMES[i];
            CARD_ALIASES.put(nm.toLowerCase(java.util.Locale.ROOT), i);
            CARD_ALIASES.put(normalizeKey(nm), i);
        }
        CARD_ALIASES.put("a thousand cuts", 128);
        CARD_ALIASES.put("after image", 143);
        CARD_ALIASES.put("all for one", 205);
        CARD_ALIASES.put("all-out attack", 94);
        CARD_ALIASES.put("ascender's bane", 351);
        CARD_ALIASES.put("auto-shields", 179);
        CARD_ALIASES.put("ball lightning", 151);
        CARD_ALIASES.put("bandage up", 322);
        CARD_ALIASES.put("battle hymn", 272);
        CARD_ALIASES.put("battle trance", 42);
        CARD_ALIASES.put("beam cell", 153);
        CARD_ALIASES.put("biased cognition", 216);
        CARD_ALIASES.put("blade dance", 93);
        CARD_ALIASES.put("blood for blood", 32);
        CARD_ALIASES.put("body slam", 8);
        CARD_ALIASES.put("bouncing flask", 109);
        CARD_ALIASES.put("bowling bash", 226);
        CARD_ALIASES.put("bullet time", 135);
        CARD_ALIASES.put("burning pact", 367);
        CARD_ALIASES.put("calculated gamble", 110);
        CARD_ALIASES.put("carve reality", 245);
        CARD_ALIASES.put("cloak and dagger", 87);
        CARD_ALIASES.put("cold snap", 154);
        CARD_ALIASES.put("compile driver", 155);
        CARD_ALIASES.put("conjure blade", 287);
        CARD_ALIASES.put("conserve battery", 162);
        CARD_ALIASES.put("core surge", 206);
        CARD_ALIASES.put("corpse explosion", 137);
        CARD_ALIASES.put("creative ai", 218);
        CARD_ALIASES.put("crippling poison", 112);
        CARD_ALIASES.put("crush joints", 228);
        CARD_ALIASES.put("curse of the bell", 353);
        CARD_ALIASES.put("cut through fate", 229);
        CARD_ALIASES.put("dagger spray", 77);
        CARD_ALIASES.put("dagger throw", 78);
        CARD_ALIASES.put("dark embrace", 51);
        CARD_ALIASES.put("dark shackles", 305);
        CARD_ALIASES.put("deadly poison", 88);
        CARD_ALIASES.put("deceive reality", 259);
        CARD_ALIASES.put("deep breath", 306);
        CARD_ALIASES.put("defend", 1);
        CARD_ALIASES.put("demon form", 67);
        CARD_ALIASES.put("deus ex machina", 288);
        CARD_ALIASES.put("deva form", 294);
        CARD_ALIASES.put("die die die", 129);
        CARD_ALIASES.put("dodge and roll", 90);
        CARD_ALIASES.put("doom and gloom", 170);
        CARD_ALIASES.put("double energy", 185);
        CARD_ALIASES.put("double tap", 64);
        CARD_ALIASES.put("dramatic entrance", 308);
        CARD_ALIASES.put("dual wield", 40);
        CARD_ALIASES.put("echo form", 219);
        CARD_ALIASES.put("empty body", 237);
        CARD_ALIASES.put("empty fist", 230);
        CARD_ALIASES.put("empty mind", 260);
        CARD_ALIASES.put("endless agony", 98);
        CARD_ALIASES.put("escape plan", 114);
        CARD_ALIASES.put("fear no evil", 247);
        CARD_ALIASES.put("feel no pain", 53);
        CARD_ALIASES.put("fiend fire", 58);
        CARD_ALIASES.put("fire breathing", 54);
        CARD_ALIASES.put("flame barrier", 39);
        CARD_ALIASES.put("flash of steel", 311);
        CARD_ALIASES.put("flurry of blows", 231);
        CARD_ALIASES.put("flying knee", 79);
        CARD_ALIASES.put("flying sleeves", 232);
        CARD_ALIASES.put("follow-up", 233);
        CARD_ALIASES.put("force field", 187);
        CARD_ALIASES.put("foreign influence", 261);
        CARD_ALIASES.put("genetic algorithm", 172);
        CARD_ALIASES.put("ghostly", 298);
        CARD_ALIASES.put("ghostly armor", 35);
        CARD_ALIASES.put("glass knife", 130);
        CARD_ALIASES.put("go for the eyes", 157);
        CARD_ALIASES.put("good instincts", 313);
        CARD_ALIASES.put("grand finale", 131);
        CARD_ALIASES.put("hand of greed", 325);
        CARD_ALIASES.put("heavy blade", 7);
        CARD_ALIASES.put("heel hook", 102);
        CARD_ALIASES.put("hello world", 200);
        CARD_ALIASES.put("infernal blade", 47);
        CARD_ALIASES.put("infinite blades", 125);
        CARD_ALIASES.put("inner peace", 263);
        CARD_ALIASES.put("iron wave", 4);
        CARD_ALIASES.put("j.a.x.", 300);
        CARD_ALIASES.put("jack of all trades", 315);
        CARD_ALIASES.put("just lucky", 234);
        CARD_ALIASES.put("leg sweep", 116);
        CARD_ALIASES.put("lesson learned", 283);
        CARD_ALIASES.put("like water", 276);
        CARD_ALIASES.put("limit break", 65);
        CARD_ALIASES.put("lock-on", 173);
        CARD_ALIASES.put("machine learning", 221);
        CARD_ALIASES.put("master of strategy", 327);
        CARD_ALIASES.put("master reality", 296);
        CARD_ALIASES.put("masterful stab", 103);
        CARD_ALIASES.put("mental fortress", 277);
        CARD_ALIASES.put("meteor strike", 208);
        CARD_ALIASES.put("mind blast", 304);
        CARD_ALIASES.put("multi-cast", 212);
        CARD_ALIASES.put("noxious fumes", 126);
        CARD_ALIASES.put("panic button", 317);
        CARD_ALIASES.put("perfected strike", 13);
        CARD_ALIASES.put("phantasmal killer", 141);
        CARD_ALIASES.put("piercing wail", 121);
        CARD_ALIASES.put("poisoned stab", 80);
        CARD_ALIASES.put("pommel strike", 5);
        CARD_ALIASES.put("power through", 36);
        CARD_ALIASES.put("pressure points", 240);
        CARD_ALIASES.put("quick slash", 81);
        CARD_ALIASES.put("reach heaven", 248);
        CARD_ALIASES.put("reckless charge", 365);
        CARD_ALIASES.put("reinforced body", 192);
        CARD_ALIASES.put("riddle with holes", 105);
        CARD_ALIASES.put("rip and tear", 175);
        CARD_ALIASES.put("ritual dagger", 301);
        CARD_ALIASES.put("sadistic nature", 302);
        CARD_ALIASES.put("sands of time", 249);
        CARD_ALIASES.put("sash whip", 235);
        CARD_ALIASES.put("searing blow", 29);
        CARD_ALIASES.put("second wind", 37);
        CARD_ALIASES.put("secret technique", 331);
        CARD_ALIASES.put("secret weapon", 332);
        CARD_ALIASES.put("seeing red", 41);
        CARD_ALIASES.put("self repair", 202);
        CARD_ALIASES.put("sever soul", 30);
        CARD_ALIASES.put("shrug it off", 18);
        CARD_ALIASES.put("signature move", 250);
        CARD_ALIASES.put("simmering fury", 268);
        CARD_ALIASES.put("sneaky strike", 83);
        CARD_ALIASES.put("spirit shield", 297);
        CARD_ALIASES.put("spot weakness", 33);
        CARD_ALIASES.put("static discharge", 203);
        CARD_ALIASES.put("steam barrier", 165);
        CARD_ALIASES.put("storm of steel", 142);
        CARD_ALIASES.put("strike", 0);
        CARD_ALIASES.put("sucker punch", 84);
        CARD_ALIASES.put("sweeping beam", 160);
        CARD_ALIASES.put("swift strike", 319);
        CARD_ALIASES.put("sword boomerang", 17);
        CARD_ALIASES.put("talk to the hand", 251);
        CARD_ALIASES.put("the bomb", 333);
        CARD_ALIASES.put("thinking ahead", 334);
        CARD_ALIASES.put("third eye", 243);
        CARD_ALIASES.put("through violence", 345);
        CARD_ALIASES.put("thunder strike", 209);
        CARD_ALIASES.put("tools of the trade", 145);
        CARD_ALIASES.put("true grit", 19);
        CARD_ALIASES.put("twin strike", 6);
        CARD_ALIASES.put("wave of the hand", 254);
        CARD_ALIASES.put("well-laid plans", 127);
        CARD_ALIASES.put("wheel kick", 256);
        CARD_ALIASES.put("white noise", 196);
        CARD_ALIASES.put("wild strike", 12);
        CARD_ALIASES.put("windmill strike", 257);
        CARD_ALIASES.put("wraith form", 146);
        CARD_ALIASES.put("wreath of flame", 271);
    }

    public static String normalizeKey(String raw) {
        if (raw == null) return "";
        StringBuilder sb = new StringBuilder(raw.length());
        for (int i = 0; i < raw.length(); i++) {
            char c = raw.charAt(i);
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) {
                sb.append(Character.toLowerCase(c));
            }
        }
        return sb.toString();
    }

    private static String normNoSpace(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (!Character.isWhitespace(c)) {
                sb.append(Character.toLowerCase(c));
            }
        }
        return sb.toString();
    }

    public static int resolveCardIdx(String name) {
        if (name == null || name.isEmpty()) return UNKNOWN_CARD_IDX;
        String clean = name;
        while (clean.endsWith("+")) {
            clean = clean.substring(0, clean.length() - 1);
        }
        Integer v = CARD_ALIASES.get(clean.toLowerCase(Locale.ROOT));
        if (v != null) return v;
        v = CARD_ALIASES.get(normalizeKey(clean));
        if (v != null) return v;
        recordUnknownEntity("card", name);
        return UNKNOWN_CARD_IDX;
    }

    public static CardData parseCardToken(String tok, Integer costOverride) {
        if (tok == null) return new CardData("", false, costOverride);
        int pos = tok.lastIndexOf('+');
        if (pos > 0 && pos + 1 < tok.length()) {
            boolean allDigits = true;
            for (int i = pos + 1; i < tok.length(); i++) {
                char ch = tok.charAt(i);
                if (ch < '0' || ch > '9') {
                    allDigits = false;
                    break;
                }
            }
            if (allDigits) {
                int upgN = Integer.parseInt(tok.substring(pos + 1));
                return new CardData(tok.substring(0, pos), upgN > 0, costOverride, 0, upgN);
            }
        }
        return new CardData(tok, false, costOverride, 0, 0);
    }

    private static String canonicalRelicKey(String name) {
        String norm = normalizeKey(name);
        if ("philosopherstone".equals(norm)) return "philosophersstone";
        if ("paperfrog".equals(norm)) return "paperphrog";
        if ("captainwheel".equals(norm)) return "captainswheel";
        if ("smoothstone".equals(norm)) return "oddlysmoothstone";
        if ("abacus".equals(norm)) return "theabacus";
        if ("boot".equals(norm)) return "theboot";
        if ("leeswaffle".equals(norm)) return "waffle";
        if ("sling".equals(norm)) return "slingofcourage";
        if ("courier".equals(norm)) return "thecourier";
        if ("moltenegg".equals(norm)) return "moltenegg2";
        if ("toxicegg".equals(norm)) return "toxicegg2";
        if ("frozenegg".equals(norm)) return "frozenegg2";
        if ("wingedgreaves".equals(norm)) return "wingboots";
        if ("neowsblessing".equals(norm)) return "neowslament";
        if ("gremlinmask".equals(norm)) return "gremlinvisage";
        if ("nlothsmask".equals(norm)) return "nlothshungryface";
        if ("snakeskull".equals(norm)) return "sneckoskull";
        return norm;
    }

    public static int canonicalRelicVocabId(String name) {
        String aliased = canonicalRelicKey(name);

        Integer pos = CANONICAL_RELIC_POS.get(aliased);
        if (pos != null) {
            return UNIFIED_RELIC_BASE + pos;
        }
        if (!aliased.isEmpty()) {
            recordUnknownEntity("relic", name);
        }
        int base = CANONICAL_RELICS.length;
        int rem = Math.max(1, 180 - base);
        long h = 2166136261L;
        byte[] bytes = aliased.getBytes(StandardCharsets.UTF_8);
        for (int i = 0; i < bytes.length; i++) {
            h ^= (bytes[i] & 0xFFL);
            h = (h * 16777619L) & 0xFFFFFFFFL;
        }
        return UNIFIED_RELIC_BASE + base + (int) (h % rem);
    }

    public static int canonicalBossIdx(String bossKey) {
        String norm = normalizeKey(bossKey);
        if (norm.isEmpty()) {
            return UNIFIED_BOSS_BASE + 10;
        }
        for (int i = 0; i < CANONICAL_BOSSES.length; i++) {
            if (norm.equals(CANONICAL_BOSSES[i]) || norm.contains(CANONICAL_BOSSES[i])) {
                return UNIFIED_BOSS_BASE + i;
            }
        }
        // Live Slay the Spire AbstractDungeon.bossKey aliases ("Automaton", "Collector", "The Heart", etc.)
        if (norm.contains("guardian") && !norm.contains("spheric")) return UNIFIED_BOSS_BASE + 0;
        if (norm.contains("automaton")) return UNIFIED_BOSS_BASE + 4;
        if (norm.contains("collector")) return UNIFIED_BOSS_BASE + 5;
        if (norm.contains("deca")) return UNIFIED_BOSS_BASE + 8;
        if (norm.contains("heart")) return UNIFIED_BOSS_BASE + 9;
        return UNIFIED_BOSS_BASE + 10;
    }

    public static int canonicalPotionIdx(String rawName) {
        return canonicalPotionIdxImpl(rawName, true);
    }

    private static int canonicalPotionIdxNoRecord(String rawName) {
        return canonicalPotionIdxImpl(rawName, false);
    }

    private static int canonicalPotionIdxImpl(String rawName, boolean recordUnknown) {
        if (rawName == null) return -1;
        String t = rawName.trim();
        if (t.isEmpty() || "Potion Slot".equalsIgnoreCase(t) || "none".equalsIgnoreCase(t)) return -1;
        String n = normNoSpace(t);
        if ("bloodpotion".equals(n)) return 0;
        if ("elixir".equals(n) || "elixirpotion".equals(n)) return 1;
        if ("heartofiron".equals(n)) return 2;
        if ("firepotion".equals(n)) return 3;
        if ("blockpotion".equals(n)) return 4;
        if ("strengthpotion".equals(n)) return 5;
        if ("speedpotion".equals(n)) return 6;
        if ("energypotion".equals(n)) return 7;
        if ("explosivepotion".equals(n)) return 8;
        if ("fearpotion".equals(n)) return 9;
        if ("weakpotion".equals(n) || "weakenpotion".equals(n)) return 10;
        if ("attackpotion".equals(n)) return 11;
        if ("skillpotion".equals(n)) return 12;
        if ("powerpotion".equals(n)) return 13;
        if ("colorlesspotion".equals(n)) return 14;
        if ("regenpotion".equals(n)) return 15;
        if ("duplicationpotion".equals(n)) return 16;
        if ("distilledchaos".equals(n) || "distilledchaospotion".equals(n)) return 17;
        if ("liquidbronze".equals(n)) return 18;
        if ("gamblersbrew".equals(n)) return 19;
        if ("essenceofsteel".equals(n)) return 20;
        if ("ancientpotion".equals(n)) return 21;
        if ("cultistpotion".equals(n)) return 22;
        if ("fairyinabottle".equals(n) || "fairypotion".equals(n)) return 23;
        if ("fruitjuice".equals(n)) return 24;
        if ("entropicbrew".equals(n)) return 25;
        if ("smokebomb".equals(n)) return 26;
        if ("dexteritypotion".equals(n)) return 28;
        if ("swiftpotion".equals(n)) return 29;
        if ("flexpotion".equals(n) || "steroidpotion".equals(n)) return 30;
        if ("blessingoftheforge".equals(n)) return 31;
        if ("liquidmemories".equals(n)) return 32;
        if ("sneckooil".equals(n)) return 33;
        if (recordUnknown) recordUnknownEntity("potion", rawName);
        return 27;
    }

    private static final float[] POTION_ENCODED_VALS = new float[] {
        0.04f, 0.08f, 0.12f, 0.16f, 0.20f, 0.24f, 0.28f, 0.32f, 0.36f, 0.40f,
        0.44f, 0.48f, 0.52f, 0.56f, 0.60f, 0.64f, 0.68f, 0.72f, 0.76f, 0.80f,
        0.84f, 0.88f, 0.92f, 0.96f, 0.98f, 0.99f, 1.00f, 0.16f,
        0.29f, 0.46f, 0.26f, 0.58f, 0.74f, 0.94f
    };

    private static boolean potionRequiresTarget(int potIdx) {
        return potIdx == 3 || potIdx == 9 || potIdx == 10;
    }

    private static boolean potionCanUseInCombat(int potIdx, boolean isBoss, boolean isSurrounded, int hp, int maxHp) {
        if (potIdx == 23) return false; // Fairy in a Bottle only triggers on lethal
        if (potIdx == 26) return !isBoss && !isSurrounded;
        if (potIdx == 0) return hp < maxHp;
        return potIdx >= 0;
    }

    public static int getMonsterIdByName(String name) {
        if (name == null) return 59;
        String clean = name.replace(" ", "").toLowerCase(Locale.ROOT);
        if (clean.contains("cultist")) return 0;
        else if (clean.contains("jawworm")) return 1;
        else if (clean.contains("lousenormal") || clean.equals("louse")) return 2;
        else if (clean.contains("lousedefensive")) return 3;
        else if (clean.contains("acidslime_s") || clean.equals("acidslimes")) return 4;
        else if (clean.contains("acidslime_m") || clean.equals("acidslimem")) return 5;
        else if (clean.contains("acidslime_l") || clean.equals("acidslimel")) return 6;
        else if (clean.contains("spikeslime_s") || clean.equals("spikeslimes")) return 7;
        else if (clean.contains("spikeslime_m") || clean.equals("spikeslimem")) return 8;
        else if (clean.contains("spikeslime_l") || clean.equals("spikeslimel")) return 9;
        else if (clean.contains("slaverred") || clean.equals("redslaver")) return 10;
        else if (clean.contains("slaverblue") || clean.equals("blueslaver")) return 11;
        else if (clean.contains("fungibeast") || clean.equals("fungi")) return 12;
        else if (clean.contains("looter")) return 13;
        else if (clean.contains("mugger")) return 14;
        else if (clean.contains("gremlinfat")) return 15;
        else if (clean.contains("gremlinsneaky")) return 16;
        else if (clean.contains("gremlinwizard")) return 17;
        else if (clean.contains("gremlinangry") || clean.contains("gremlinwarrior")) return 18;
        else if (clean.contains("gremlintsundere") || clean.contains("shieldgremlin")) return 19;
        else if (clean.contains("gremlinnob") || clean.equals("nob")) return 20;
        else if (clean.contains("lagavulin")) return 21;
        else if (clean.contains("sentry") || clean.contains("sentries")) return 22;
        else if (clean.contains("slimeboss")) return 23;
        else if (clean.contains("theguardian") || clean.equals("guardian")) return 24;
        else if (clean.contains("hexaghost")) return 25;
        else if (clean.contains("byrd")) return 26;
        else if (clean.contains("chosen")) return 27;
        else if (clean.contains("shelledparasite") || clean.contains("parasite")) return 28;
        else if (clean.contains("sphericguardian") || clean.contains("spheric")) return 29;
        else if (clean.contains("snakeplant")) return 30;
        else if (clean.contains("snecko")) return 31;
        else if (clean.contains("centurion")) return 32;
        else if (clean.contains("healer") || clean.contains("mystic")) return 33;
        else if (clean.contains("bookofstabbing")) return 34;
        else if (clean.contains("gremlinleader")) return 35;
        else if (clean.contains("taskmaster")) return 36;
        else if (clean.contains("champ")) return 37;
        else if (clean.contains("bronzeautomaton") || clean.contains("automaton")) return 38;
        else if (clean.contains("thecollector") || clean.contains("collector")) return 39;
        else if (clean.contains("darkling")) return 40;
        else if (clean.contains("orbwalker")) return 41;
        else if (clean.contains("exploder")) return 42;
        else if (clean.contains("spiker")) return 43;
        else if (clean.contains("repulsor")) return 44;
        else if (clean.contains("maw")) return 45;
        else if (clean.contains("spiregrowth") || clean.contains("spheregirl") || clean.contains("spheres")) return 46;
        else if (clean.contains("transient")) return 47;
        else if (clean.contains("writhingmass")) return 48;
        else if (clean.contains("gianthead")) return 49;
        else if (clean.contains("nemesis")) return 50;
        else if (clean.contains("reptomancer")) return 51;
        else if (clean.contains("timeeater")) return 52;
        else if (clean.contains("awakenedone") || clean.contains("awakened")) return 53;
        else if (clean.contains("donu")) return 54;
        else if (clean.contains("deca")) return 55;
        else if (clean.contains("spireguard") || clean.contains("shield")) return 56;
        else if (clean.contains("spirespear") || clean.contains("spear")) return 57;
        else if (clean.contains("corruptheart") || clean.contains("heart")) return 58;
        return 59;
    }

    private static boolean isMonsterBossName(String name) {
        return "SlimeBoss".equals(name) || "TheGuardian".equals(name) || "Hexaghost".equals(name)
            || "Champ".equals(name) || "BronzeAutomaton".equals(name) || "TheCollector".equals(name)
            || "TimeEater".equals(name) || "AwakenedOne".equals(name) || "Donu".equals(name)
            || "Deca".equals(name) || "CorruptHeart".equals(name);
    }

    private static boolean isMonsterEliteName(String name) {
        return "GremlinNob".equals(name) || "Lagavulin".equals(name)
            || "Sentries".equals(name) || "Sentry_Left".equals(name) || "Sentry_Right".equals(name) || "Sentry_Mid".equals(name)
            || "BookOfStabbing".equals(name) || "GremlinLeader".equals(name) || "Taskmaster".equals(name)
            || "Nemesis".equals(name) || "GiantHead".equals(name) || "Reptomancer".equals(name)
            || "SpireShield".equals(name) || "SpireSpear".equals(name);
    }

    private static boolean isMinionMonster(MonsterData m) {
        if (getPower(m.powers, "minion") != 0) return true;
        return "Dagger".equals(m.name) || "BronzeOrb".equals(m.name) || "TorchHead".equals(m.name);
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    private static int clampInt(int v, int lo, int hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    private static boolean hasRelic(List<String> relics, String key) {
        String target = canonicalRelicKey(key);
        for (int i = 0; i < relics.size(); i++) {
            if (canonicalRelicKey(relics.get(i)).equals(target)) return true;
        }
        return false;
    }

    private static int getPower(Map<String, Integer> map, String... keys) {
        if (map == null || map.isEmpty()) return 0;
        for (Map.Entry<String, Integer> e : map.entrySet()) {
            String nk = normNoSpace(e.getKey());
            for (int i = 0; i < keys.length; i++) {
                if (nk.equals(keys[i])) {
                    return e.getValue() == null ? 0 : e.getValue();
                }
            }
        }
        return 0;
    }

    private static boolean hasPower(Map<String, Integer> map, String... keys) {
        return getPower(map, keys) != 0;
    }

    private static int cardBaseCost(int cid, boolean upgraded) {
        return upgraded ? CARD_COST_UPG[cid] : CARD_COST_BASE[cid];
    }

    private static boolean cardExhausts(int cid, boolean upgraded) {
        int bit = upgraded ? 2 : 1;
        return (CARD_FLAGS[cid] & bit) != 0;
    }

    private static boolean cardEthereal(int cid, boolean upgraded) {
        int bit = upgraded ? 8 : 4;
        return (CARD_FLAGS[cid] & bit) != 0;
    }

    private static boolean cardHasDraw(int cid) {
        return (CARD_FLAGS[cid] & 16) != 0;
    }

    private static boolean cardTargetRequired(int cid, boolean upgraded) {
        int bit = upgraded ? 64 : 32;
        return (CARD_FLAGS[cid] & bit) != 0;
    }

    private static int hpLostCount(CombatData d) {
        return Math.max(0, getPower(d.playerPowers, "timesdamaged"));
    }

    private static int cardEffectiveCostForPlay(CombatData d, CardData c, int cid, boolean corruption, boolean blueCandle, boolean medKit) {
        int ct = CARD_TYPES[cid];
        if (ct == CT_CURSE && blueCandle) return 0;
        if (ct == CT_STATUS && cid != 349 /* Slimed */ && medKit) return 0;
        if (corruption && ct == CT_SKILL) return 0;
        if (c.costOverride != null) return c.costOverride;
        int base = cardBaseCost(cid, c.upgraded);
        if (cid == 32 /* BloodForBlood */) {
            return Math.max(0, base - hpLostCount(d));
        }
        return base;
    }

    private static int cardRawEffCostForPool(CardData c, int cid, boolean corruption) {
        if (corruption && CARD_TYPES[cid] == CT_SKILL) return 0;
        if (c.costOverride != null) return c.costOverride;
        return cardBaseCost(cid, c.upgraded);
    }

    private static int stanceCode(CombatData d) {
        if (hasPower(d.playerPowers, "wrath", "stance_wrath")) return 2;
        if (hasPower(d.playerPowers, "divinity", "stance_divinity")) return 3;
        if (hasPower(d.playerPowers, "calm", "stance_calm")) return 1;
        return 0;
    }

    private static boolean isPenNibActive(CombatData d) {
        if (!hasRelic(d.relics, "PenNib")) return false;
        if (hasPower(d.playerPowers, "pennib")) return true;
        Integer cnt = d.relicCounters.get("pennib");
        return cnt != null && cnt == 9;
    }

    private static boolean isNecronomiconActive(CombatData d) {
        if (!hasRelic(d.relics, "Necronomicon")) return false;
        Integer cnt = d.relicCounters.get("necronomicon");
        return cnt == null || (cnt != 0 && cnt != -2);
    }

    private static int applyAttackDamageMultipliers(
        CombatData d,
        int preMultDmg,
        MonsterData target,
        Integer slowOverride
    ) {
        float fDmg = (float) Math.max(0, preMultDmg);
        if (getPower(d.playerPowers, "weak", "weakened") > 0) {
            fDmg *= 0.75f;
        }
        int sc = stanceCode(d);
        if (sc == 2) {
            fDmg *= 2.0f;
        } else if (sc == 3) {
            fDmg *= 3.0f;
        }
        if (target != null && getPower(target.powers, "vulnerable") > 0) {
            float mult = hasRelic(d.relics, "PaperPhrog") ? 1.75f : 1.5f;
            fDmg *= mult;
        }
        if (isPenNibActive(d)) {
            fDmg *= 2.0f;
        }
        if (target != null) {
            int mSlow = getPower(target.powers, "slow");
            if ("GiantHead".equals(target.name) || mSlow > 0) {
                int slowCnt;
                if (slowOverride != null) {
                    slowCnt = slowOverride.intValue();
                } else {
                    int cardsPlayed = Math.max(0, getPower(d.playerPowers, "cardsplayedthisturn"));
                    slowCnt = Math.max(cardsPlayed, mSlow);
                }
                if (slowCnt > 0) {
                    fDmg *= (1.0f + ((float) slowCnt * 0.10f));
                }
            }
        }
        return (int) Math.floor((double) fDmg);
    }

    private static int playerAttackDmg(CombatData d, int base, int extraStr, MonsterData target) {
        return playerAttackDmgWithSlow(d, base, extraStr, target, null);
    }

    private static int playerAttackDmgWithSlow(CombatData d, int base, int extraStr, MonsterData target, Integer slowOverride) {
        if (base <= 0) return 0;
        int strBonus = getPower(d.playerPowers, "strength") + extraStr;
        int vigor = getPower(d.playerPowers, "vigor");
        if (vigor > 0) strBonus += vigor;
        return applyAttackDamageMultipliers(d, base + strBonus, target, slowOverride);
    }

    private static int searingBlowDamage(int upgrades) {
        int n = Math.max(0, upgrades);
        return 12 + (n * (n + 7)) / 2;
    }

    static int[] calcCardDamagePreview(CombatData d, CardData c, int cid, MonsterData target) {
        return calcCardDamagePreviewExt(d, c, cid, target, 0, null);
    }

    private static boolean isStrikeCard(int cid) {
        return cid == 0 || cid == 5 || cid == 6 || cid == 12 || cid == 13
            || cid == 72 || cid == 83 || cid == 147 || cid == 208
            || cid == 209 || cid == 222 || cid == 257 || cid == 319;
    }

    private static int[] calcCardDamagePreviewExt(
        CombatData d, CardData c, int cid, MonsterData target, int extraPlayerStr, Integer slowOverride
    ) {
        if (CARD_TYPES[cid] != CT_ATTACK) return new int[] {0, 0, 0};
        boolean u = c.upgraded;
        boolean corruption = hasPower(d.playerPowers, "corruption");
        int effectiveCost;
        if (corruption && CARD_TYPES[cid] == CT_SKILL) {
            effectiveCost = 0;
        } else if (c.costOverride != null) {
            effectiveCost = c.costOverride;
        } else {
            effectiveCost = cardBaseCost(cid, u);
            if (cid == 32) effectiveCost = Math.max(0, effectiveCost - hpLostCount(d));
        }
        int xE = Math.max(0, d.energy);
        int chemX = hasRelic(d.relics, "ChemicalX") ? 2 : 0;

        int base = u ? 12 : 8;
        int hits = 1;
        int extraStr = 0;
        boolean isAoe = false;
        boolean skipStrengthFn = false;

        if (cid == 0 || cid == 72 || cid == 147 || cid == 222) { base = u ? 9 : 6; }
        else if (cid == 2) { base = u ? 10 : 8; }
        else if (cid == 3) { base = u ? 11 : 8; isAoe = true; }
        else if (cid == 4) { base = u ? 7 : 5; }
        else if (cid == 5) { base = u ? 10 : 9; }
        else if (cid == 6) { base = u ? 7 : 5; hits = 2; }
        else if (cid == 7) {
            int mult = u ? 5 : 3;
            base = 14;
            extraStr = (getPower(d.playerPowers, "strength") + extraPlayerStr) * (mult - 1);
        }
        else if (cid == 8) {
            base = d.block + getPower(d.playerPowers, "strength") + Math.max(0, getPower(d.playerPowers, "vigor")) + extraPlayerStr;
            skipStrengthFn = true;
        }
        else if (cid == 9) { base = u ? 12 : 9; }
        else if (cid == 10) { base = u ? 7 : 4; isAoe = true; }
        else if (cid == 11) { base = u ? 14 : 12; }
        else if (cid == 12) { base = u ? 17 : 12; }
        else if (cid == 13) {
            int nStrike = 0;
            List<CardData> allPiles = new ArrayList<>();
            allPiles.addAll(d.hand);
            allPiles.addAll(d.drawPile);
            allPiles.addAll(d.discardPile);
            for (int i = 0; i < allPiles.size(); i++) {
                int scid = resolveCardIdx(allPiles.get(i).name);
                if (isStrikeCard(scid)) {
                    nStrike++;
                }
            }
            base = 6 + (u ? 3 : 2) * nStrike;
        }
        else if (cid == 14) { base = u ? 18 : 14; }
        else if (cid == 15) { base = u ? 8 : 6; }
        else if (cid == 17) { base = 3; hits = u ? 4 : 3; isAoe = true; }
        else if (cid == 23) { base = 13; }
        else if (cid == 24) { base = u ? 28 : 20; }
        else if (cid == 25) { base = u ? 20 : 15; }
        else if (cid == 26) { base = 2; hits = u ? 5 : 4; }
        else if (cid == 27) { base = u ? 8 : 5; }
        else if (cid == 28) { base = u ? 10 : 8; }
        else if (cid == 29) { base = searingBlowDamage(Math.max(c.timesUpgraded, u ? 1 : 0)); }
        else if (cid == 30) { base = u ? 22 : 16; }
        else if (cid == 31) { base = u ? 8 : 5; hits = xE + chemX; isAoe = true; }
        else if (cid == 32) { base = u ? 22 : 18; }
        else if (cid == 56) { base = u ? 42 : 32; }
        else if (cid == 57) { base = u ? 12 : 10; }
        else if (cid == 58) { base = u ? 10 : 7; hits = Math.max(0, d.hand.size() - 1); }
        else if (cid == 59) { base = u ? 28 : 21; isAoe = true; }
        else if (cid == 60) { base = u ? 5 : 4; isAoe = true; }
        else if (cid == 365) { base = u ? 10 : 7; }
        else if (cid == 299) { base = u ? 8 : 7; }
        else if (cid == 301) { base = Math.max(15, c.misc); }
        else if (cid == 304) { base = d.drawPile.size(); }
        else if (cid == 308) { base = u ? 12 : 8; isAoe = true; }
        else if (cid == 311) { base = u ? 6 : 3; }
        else if (cid == 319) { base = u ? 10 : 7; }
        else if (cid == 325) { base = u ? 25 : 20; }
        else if (cid == 337) { base = u ? 6 : 4; }
        else if (cid == 338) { base = u ? 16 : 12; }

        if (!skipStrengthFn && isStrikeCard(cid) && hasRelic(d.relics, "StrikeDummy")) {
            base += 3;
        }

        if (hits <= 0) return new int[] {0, 0, isAoe ? 1 : 0};

        int playMult = 1;
        if (getPower(d.playerPowers, "doubletap") > 0) playMult++;
        if (getPower(d.playerPowers, "duplication", "duplicationpower") > 0) playMult++;
        if (isNecronomiconActive(d) && (effectiveCost >= 2 || (effectiveCost < 0 && xE >= 2))) {
            playMult++;
        }

        int rawHit;
        if (skipStrengthFn) {
            rawHit = applyAttackDamageMultipliers(d, base, target, slowOverride);
        } else if (isAoe) {
            int best = 0;
            for (int i = 0; i < d.monsters.size(); i++) {
                MonsterData m = d.monsters.get(i);
                if (m.alive && m.hp > 0) {
                    best = Math.max(best, playerAttackDmgWithSlow(d, base, extraStr + extraPlayerStr, m, slowOverride));
                }
            }
            rawHit = best;
        } else {
            rawHit = playerAttackDmgWithSlow(d, base, extraStr + extraPlayerStr, target, slowOverride);
        }

        return new int[] {Math.max(0, rawHit), hits * playMult, isAoe ? 1 : 0};
    }

    private static int[] hpLossOnMonster(MonsterData m, int hitDmg, int hits, int extraBlock) {
        return hpLossOnMonster(m, hitDmg, hits, extraBlock, 0, false);
    }

    private static int[] hpLossOnMonster(MonsterData m, int hitDmg, int hits, int extraBlock, int ascLevel) {
        return hpLossOnMonster(m, hitDmg, hits, extraBlock, ascLevel, false);
    }

    private static int[] hpLossOnMonster(MonsterData m, int hitDmg, int hits, int extraBlock, int ascLevel, boolean hasBoot) {
        if (!m.alive || m.hp <= 0 || hitDmg <= 0 || hits <= 0) return new int[] {0, 0};
        int effHit = hitDmg;
        if (getPower(m.powers, "intangible") > 0) effHit = Math.min(effHit, 1);
        if (getPower(m.powers, "flight") > 0) effHit /= 2;
        if (effHit <= 0) return new int[] {0, 0};
        int totalRaw;
        if (hasBoot) {
            int remBlk = Math.max(0, m.block + extraBlock);
            int acc = 0;
            for (int hi = 0; hi < hits; hi++) {
                int h = effHit;
                if (remBlk >= h) {
                    remBlk -= h;
                    h = 0;
                } else {
                    h -= remBlk;
                    remBlk = 0;
                    if (h >= 1 && h <= 4) h = 5;
                }
                acc += h;
            }
            totalRaw = acc;
        } else {
            int blk = Math.max(0, m.block + extraBlock);
            totalRaw = Math.max(0, effHit * hits - blk);
        }
        if (hasPower(m.powers, "invincible") || m.name.toLowerCase(Locale.ROOT).contains("heart")) {
            int invMax = ascLevel >= 19 ? 200 : 300;
            int inv = hasPower(m.powers, "invincible") ? getPower(m.powers, "invincible") : invMax;
            totalRaw = Math.min(totalRaw, Math.max(0, inv));
        }
        int lost = Math.min(totalRaw, Math.max(0, m.hp));
        boolean curiosity = hasPower(m.powers, "curiosity");
        boolean killed = (lost >= m.hp) && (m.hp > 0) && !curiosity;
        return new int[] {lost, killed ? 1 : 0};
    }

    private static int calcCardBlockPreview(CombatData d, int cid, boolean upgraded) {
        if (getPower(d.playerPowers, "noblock", "no block") > 0) return 0;
        int dex = getPower(d.playerPowers, "dexterity");
        boolean frail = getPower(d.playerPowers, "frail") > 0;
        int base = 0;
        if (cid == 1 || cid == 73 || cid == 148 || cid == 223) base = upgraded ? 8 : 5;
        else if (cid == 4) base = upgraded ? 7 : 5;
        else if (cid == 18) base = upgraded ? 11 : 8;
        else if (cid == 39) base = upgraded ? 16 : 12;
        else if (cid == 61) base = upgraded ? 40 : 30;
        else if (cid == 339) base = upgraded ? 16 : 12;
        else if (cid == 310) base = upgraded ? 4 : 2;
        else if (cid == 313) base = upgraded ? 9 : 6;
        else if (cid == 19) base = upgraded ? 9 : 7;
        else if (cid == 22) base = 5;
        else if (cid == 35) base = upgraded ? 13 : 10;
        else if (cid == 36) base = upgraded ? 20 : 15;
        else if (cid == 366) base = upgraded ? 8 : 5;
        else if (cid == 317) base = upgraded ? 40 : 30;
        else if (cid == 37) {
            int nonAtk = 0;
            for (int i = 0; i < d.hand.size(); i++) {
                if (CARD_TYPES[resolveCardIdx(d.hand.get(i).name)] != CT_ATTACK) nonAtk++;
            }
            base = (upgraded ? 7 : 5) * Math.max(0, nonAtk - 1);
        }

        int total = 0;
        if (cid == 38) {
            total = Math.max(0, d.block);
        } else if (base > 0) {
            int b = base + dex;
            if (frail) b = (int) ((float) b * 0.75f);
            total = Math.max(0, b);
        }

        int ct = CARD_TYPES[cid];
        int rage = getPower(d.playerPowers, "rage");
        if (ct == CT_ATTACK && rage > 0) total += rage;

        int fnp = getPower(d.playerPowers, "feelnopain", "feel nopain");
        if (fnp > 0) {
            int exCnt = 0;
            boolean corrSkill = hasPower(d.playerPowers, "corruption") && ct == CT_SKILL;
            if (cardExhausts(cid, upgraded) || corrSkill) exCnt++;
            if (cid == 37 || cid == 30) {
                int nonAtk = 0;
                for (int i = 0; i < d.hand.size(); i++) {
                    if (CARD_TYPES[resolveCardIdx(d.hand.get(i).name)] != CT_ATTACK) nonAtk++;
                }
                exCnt += Math.max(0, nonAtk - 1);
            } else if (cid == 58) {
                exCnt += Math.max(0, d.hand.size() - 1);
            } else if ((cid == 19 || cid == 367) && d.hand.size() > 1) {
                exCnt++;
            }
            total += exCnt * fnp;
        }
        if (ct == CT_ATTACK && hasRelic(d.relics, "OrnamentalFan")) {
            int attacks = 0;
            Integer fanC = d.relicCounters.get("ornamentalfan");
            if (fanC != null && fanC >= 0) attacks = Math.max(attacks, fanC);
            Integer shuC = d.relicCounters.get("shuriken");
            if (shuC != null && shuC >= 0) attacks = Math.max(attacks, shuC);
            Integer kunC = d.relicCounters.get("kunai");
            if (kunC != null && kunC >= 0) attacks = Math.max(attacks, kunC);
            if ((attacks + 1) % 3 == 0) {
                total += 4;
            }
        }
        return Math.max(0, total);
    }

    private static final class EndTurnOut {
        int incomingDmg;
        int unblockedHpLoss;
        int survivingHp;
        boolean survives;
        int endBlock;
        int eotSelfDmg;
    }

    private static boolean isAttackIntent(String intent) {
        String u = intent == null ? "" : intent.toUpperCase(Locale.ROOT);
        return "ATTACK".equals(u) || "ATTACK_DEFEND".equals(u) || "ATTACK_BUFF".equals(u) || "ATTACK_DEBUFF".equals(u);
    }

    private static EndTurnOut predictEndOfTurn(
        CombatData d,
        int extraBlock,
        int killedMask,
        int extraWeakMask,
        int[] extraStrDelta,
        int extraSelfLoss,
        int skipHandIdx
    ) {
        int eotBlock = d.block + extraBlock;
        if (hasRelic(d.relics, "Orichalcum") && eotBlock == 0) eotBlock += 6;
        int met = getPower(d.playerPowers, "metallicize");
        if (met > 0) eotBlock += met;
        int plated = getPower(d.playerPowers, "platedarmor");
        if (plated > 0) eotBlock += plated;

        int directHpLoss = extraSelfLoss;
        if (getPower(d.playerPowers, "combust") > 0) directHpLoss += 1;
        int remainingHand = Math.max(0, d.hand.size() - (skipHandIdx >= 0 ? 1 : 0));
        int blockedEotSelf = Math.max(0, getPower(d.playerPowers, "constricted"));
        int ethCount = 0;
        for (int idx = 0; idx < d.hand.size(); idx++) {
            if (idx == skipHandIdx) continue;
            CardData hc = d.hand.get(idx);
            int cid = resolveCardIdx(hc.name);
            if (cardEthereal(cid, hc.upgraded)) ethCount++;
            if (cid == 362 /* Regret */) directHpLoss += remainingHand;
            else if (cid == 354 /* Decay */) blockedEotSelf += 2;
            else if (cid == 348 /* Burn */) blockedEotSelf += hc.upgraded ? 4 : 2;
        }
        // Ethereal EOT exhaust triggers Feel No Pain after Orichalcum check
        if (ethCount > 0) {
            int fnp = getPower(d.playerPowers, "feelnopain", "feel nopain");
            if (fnp > 0) eotBlock += ethCount * fnp;
        }

        int eotKilledMask = killedMask;
        boolean hasCharon = hasRelic(d.relics, "CharonsAshes");
        if (hasCharon && ethCount > 0) {
            int relK = 0;
            for (int i = 0; i < d.monsters.size(); i++) {
                MonsterData m = d.monsters.get(i);
                if (!m.alive || m.hp <= 0) continue;
                int bitIdx = Math.min(7, relK);
                if ((eotKilledMask & (1 << bitIdx)) == 0) {
                    int[] hl = hpLossOnMonster(m, 3, ethCount, 0, d.ascensionLevel);
                    if (hl[1] != 0) eotKilledMask |= (1 << bitIdx);
                }
                relK++;
            }
        }

        boolean hideIntents = hasRelic(d.relics, "RunicDome");
        int incomingEnemyDmg = 0;
        int currentLiving = 0;
        {
            int relC = 0;
            for (int i = 0; i < d.monsters.size(); i++) {
                MonsterData m = d.monsters.get(i);
                if (!m.alive || m.hp <= 0) continue;
                if ((eotKilledMask & (1 << Math.min(7, relC))) == 0) currentLiving++;
                relC++;
            }
        }

        if (!hideIntents) {
            boolean pVuln = getPower(d.playerPowers, "vulnerable") > 0;
            boolean pIntang = getPower(d.playerPowers, "intangible", "intangibleplayer") > 0;
            int sc = stanceCode(d);
            int pf = d.playerFacing >= 0 ? d.playerFacing : 1;
            int relM = 0;
            for (int mIdx = 0; mIdx < d.monsters.size(); mIdx++) {
                MonsterData m = d.monsters.get(mIdx);
                if (!m.alive || m.hp <= 0) continue;
                int bitIdx = Math.min(7, relM);
                boolean isKilled = (eotKilledMask & (1 << bitIdx)) != 0;
                boolean isWeak = getPower(m.powers, "weak", "weakened") > 0 || (extraWeakMask & (1 << bitIdx)) != 0;
                int mStrDelta = relM < 5 ? extraStrDelta[relM] : 0;
                relM++;
                if (isKilled) continue;
                String intentU = m.intent == null ? "" : m.intent.toUpperCase(Locale.ROOT);
                if (!isAttackIntent(intentU)
                    || ("Hexaghost".equals(m.name) && "ATTACK_BUFF".equals(intentU))
                    || ("GremlinLeader".equals(m.name) && m.intentDamage == 0)) {
                    continue;
                }
                int hits = Math.max(1, m.intentHits);
                float dmgF = Math.max(0, m.intentDamage + getPower(m.powers, "strength") + mStrDelta);
                if (isWeak) dmgF *= 0.75f;
                if (currentLiving > 1 && ("SpireShield".equals(m.name) || "SpireSpear".equals(m.name)) && mIdx != pf) {
                    dmgF *= 1.5f;
                }
                if (pVuln) dmgF *= 1.5f;
                if (sc == 2) dmgF *= 2.0f;
                int perHit = pIntang ? Math.min(1, (int) Math.floor(dmgF)) : (int) Math.floor(dmgF);
                incomingEnemyDmg += Math.max(0, perHit) * hits;
            }
        }

        int totalBlockable = incomingEnemyDmg + blockedEotSelf;
        int blockLeft = Math.max(0, eotBlock - totalBlockable);
        int unblockedBlockable = Math.max(0, totalBlockable - eotBlock);
        if (unblockedBlockable > 0 && hasRelic(d.relics, "Torii") && incomingEnemyDmg >= 2 && incomingEnemyDmg <= 5) {
            unblockedBlockable = 1;
        }
        if (unblockedBlockable > 0 && getPower(d.playerPowers, "buffer") > 0) {
            unblockedBlockable = 0;
        }
        int totalLoss = directHpLoss + unblockedBlockable;
        if (totalLoss > 0 && hasRelic(d.relics, "TungstenRod")) {
            totalLoss = Math.max(0, totalLoss - 1);
        }

        int survHp = Math.max(0, d.hp - totalLoss);
        boolean hasMark = hasRelic(d.relics, "MarkOfTheBloom");
        boolean hasFairy = false;
        if (!hasMark) {
            for (int i = 0; i < d.potions.size(); i++) {
                if (canonicalPotionIdx(d.potions.get(i)) == 23) hasFairy = true;
            }
        }
        Integer lizardCnt = d.relicCounters.get("lizardtail");
        boolean lizardUsed = (lizardCnt != null && lizardCnt == -2);
        boolean hasLizardTail = !hasMark && !lizardUsed && hasRelic(d.relics, "LizardTail");
        boolean survives = survHp > 0 || hasFairy || hasLizardTail;

        EndTurnOut res = new EndTurnOut();
        res.incomingDmg = incomingEnemyDmg + blockedEotSelf;
        res.unblockedHpLoss = totalLoss;
        res.survivingHp = survHp;
        res.survives = survives;
        res.endBlock = blockLeft;
        res.eotSelfDmg = directHpLoss + blockedEotSelf;
        return res;
    }

    private static void computeMonsterKnapsack(CombatData d, float[] outDmg, boolean[] outLethal) {
        boolean hasNormality = false;
        for (int i = 0; i < d.hand.size(); i++) {
            if (resolveCardIdx(d.hand.get(i).name) == 358) { hasNormality = true; break; }
        }
        boolean hasChoker = hasRelic(d.relics, "VelvetChoker");
        int played = Math.max(0, getPower(d.playerPowers, "cardsplayedthisturn"));
        int kcap = hasNormality ? Math.max(0, 3 - played) : (hasChoker ? Math.max(0, 6 - played) : 10);
        if (kcap == 0 || hasPower(d.playerPowers, "entangled")) return;

        int maxE = clampInt(d.energy, 0, 12);
        int kLim = Math.min(kcap, 10);
        boolean blueCandle = hasRelic(d.relics, "BlueCandle");
        boolean medKit = hasRelic(d.relics, "MedicalKit");
        boolean corruption = hasPower(d.playerPowers, "corruption");

        int handAttacks = 0;
        boolean handHasNonAtk = false;
        for (int i = 0; i < Math.min(10, d.hand.size()); i++) {
            int cid = resolveCardIdx(d.hand.get(i).name);
            if (CARD_TYPES[cid] == CT_ATTACK) handAttacks++;
            else handHasNonAtk = true;
        }

        boolean hideIntents = hasRelic(d.relics, "RunicDome");
        int maxHp = Math.max(1, d.maxHp);
        boolean hasRedSkull = !hasPower(d.playerPowers, "redskull")
            && hasRelic(d.relics, "RedSkull")
            && d.hp > maxHp / 2;

        List<int[]> regular = new ArrayList<>(); // [handIdx, cid, cost]
        List<int[]> xCards = new ArrayList<>();  // [handIdx, cid]
        List<int[]> ffCards = new ArrayList<>(); // [handIdx, cid]
        // [boosterCost, boosterStr, requiresAttackingTarget (0/1), extraE]
        List<int[]> globalBoosters = new ArrayList<>();
        int energyGains = 0;

        int handTake = Math.min(10, d.hand.size());
        for (int idx = 0; idx < handTake; idx++) {
            CardData hc = d.hand.get(idx);
            int cid = resolveCardIdx(hc.name);
            if (cid == 117 || cid == 119 || cid == 288 || cid == UNKNOWN_CARD_IDX) continue;
            if (cid == 14 && handHasNonAtk) continue;
            if (cid == 250 && handAttacks != 1) continue;
            int cost = cardEffectiveCostForPlay(d, hc, cid, corruption, blueCandle, medKit);
            int posCost = Math.max(0, cost);
            if ((cid == 41 || cid == 43 || cid == 62) && posCost <= maxE) {
                int gain = ((cid == 43 && hc.upgraded) ? 3 : 2) - cost;
                if (gain > 0) energyGains += gain;
            }
            if (cid == 21) { // Flex
                globalBoosters.add(new int[] {posCost, hc.upgraded ? 4 : 2, 0, 0});
            } else if (cid == 48) { // Inflame
                globalBoosters.add(new int[] {posCost, hc.upgraded ? 3 : 2, 0, 0});
            } else if (cid == 65 && getPower(d.playerPowers, "strength") > 0) { // LimitBreak
                globalBoosters.add(new int[] {posCost, getPower(d.playerPowers, "strength"), 0, 0});
            } else if (cid == 33 && !hideIntents) { // SpotWeakness
                globalBoosters.add(new int[] {posCost, hc.upgraded ? 4 : 3, 1, 0});
            } else if (cid == 43 && hasRedSkull && (d.hp - 3) <= maxHp / 2) { // Bloodletting RedSkull
                globalBoosters.add(new int[] {posCost, 3, 0, 0});
            } else if (cid == 62 && hasRedSkull && (d.hp - 6) <= maxHp / 2) { // Offering RedSkull
                globalBoosters.add(new int[] {posCost, 3, 0, 0});
            } else if (cid == 300 && hasRedSkull && (d.hp - 3) <= maxHp / 2) { // Jax RedSkull
                globalBoosters.add(new int[] {posCost, 3, 0, 0});
            }
            if (CARD_TYPES[cid] != CT_ATTACK) continue;
            if (cost < 0) xCards.add(new int[] {idx, cid});
            else if (cid == 58) ffCards.add(new int[] {idx, cid});
            else if (posCost <= maxE + Math.max(0, energyGains)) regular.add(new int[] {idx, cid, posCost});
        }

        // O(1) fast prune when hand has zero playable attacks
        if (regular.isEmpty() && xCards.isEmpty() && ffCards.isEmpty()) {
            return;
        }

        int effE = Math.min(12, maxE + Math.max(0, energyGains));
        int sumRegCost = 0;
        for (int ri = 0; ri < regular.size(); ri++) {
            sumRegCost += regular.get(ri)[2];
        }

        int relM = 0;
        for (int mIdx = 0; mIdx < d.monsters.size() && relM < 5; mIdx++) {
            MonsterData m = d.monsters.get(mIdx);
            if (!m.alive || m.hp <= 0) continue;
            int bestDmg = solveKnapsackForMonster(d, m, effE, kLim, 0, regular, xCards, ffCards, sumRegCost);
            if (kLim >= 2 && !globalBoosters.isEmpty()) {
                boolean mAtk = !hideIntents && isAttackIntent(m.intent);
                int bestBoostE = -1;
                int bestBoostStr = 0;
                for (int bi = 0; bi < globalBoosters.size(); bi++) {
                    int[] b = globalBoosters.get(bi);
                    if (b[2] != 0 && !mAtk) continue;
                    int netE = effE - b[0] + b[3];
                    if (netE < 0 || b[1] <= 0) continue;
                    if (bestBoostE < 0 || b[1] > bestBoostStr) {
                        bestBoostE = Math.min(12, netE);
                        bestBoostStr = b[1];
                    }
                }
                if (bestBoostE >= 0 && bestBoostStr > 0) {
                    int bDmg = solveKnapsackForMonster(d, m, bestBoostE, kLim - 1, bestBoostStr, regular, xCards, ffCards, sumRegCost);
                    if (bDmg > bestDmg) bestDmg = bDmg;
                }
            }
            boolean hasInv = hasPower(m.powers, "invincible") || m.name.toLowerCase(Locale.ROOT).contains("heart");
            int invDefault = d.ascensionLevel >= 19 ? 200 : 300;
            int capped = hasInv ? Math.min(bestDmg, hasPower(m.powers, "invincible") ? getPower(m.powers, "invincible") : invDefault) : bestDmg;
            boolean lethal = (capped >= m.hp + m.block) && m.hp > 0 && !hasPower(m.powers, "curiosity");
            outDmg[relM] = (float) capped;
            outLethal[relM] = lethal;
            relM++;
        }
    }

    private static int solveKnapsackForMonster(
        CombatData d,
        MonsterData m,
        int eBud,
        int kBud,
        int extraStr,
        List<int[]> regular,
        List<int[]> xCards,
        List<int[]> ffCards,
        int sumRegCost
    ) {
        if (kBud <= 0) return 0;
        int mSlow = getPower(m.powers, "slow");
        boolean isSlow = "GiantHead".equals(m.name) || mSlow > 0;
        boolean hasBoot = hasRelic(d.relics, "TheBoot");
        int chemX = hasRelic(d.relics, "ChemicalX") ? 2 : 0;
        if (isSlow) {
            int cardsPlayed = Math.max(0, getPower(d.playerPowers, "cardsplayedthisturn"));
            int baseSlow = Math.max(cardsPlayed, mSlow);
            List<int[]> slowItems = new ArrayList<>(); // [handIdx, cid, cost, d0]
            for (int ri = 0; ri < regular.size(); ri++) {
                int hIdx = regular.get(ri)[0];
                int cid = regular.get(ri)[1];
                int cost = regular.get(ri)[2];
                if (cost > eBud) continue;
                CardData hc = d.hand.get(hIdx);
                int[] pv0 = calcCardDamagePreviewExt(d, hc, cid, m, extraStr, 0);
                int d0 = hpLossOnMonster(m, pv0[0], pv0[1], 0, d.ascensionLevel, hasBoot)[0];
                slowItems.add(new int[] {hIdx, cid, cost, d0});
            }
            Collections.sort(slowItems, new Comparator<int[]>() {
                @Override
                public int compare(int[] a, int[] b) {
                    int cmp = Integer.compare(a[3], b[3]);
                    return cmp != 0 ? cmp : Integer.compare(a[2], b[2]);
                }
            });
            int[][] dp = new int[13][11];
            for (int e = 0; e <= 12; e++) {
                Arrays.fill(dp[e], -1);
                if (e <= eBud) dp[e][0] = 0;
            }
            for (int si = 0; si < slowItems.size(); si++) {
                int hIdx = slowItems.get(si)[0];
                int cid = slowItems.get(si)[1];
                int cost = slowItems.get(si)[2];
                CardData hc = d.hand.get(hIdx);
                for (int e = eBud; e >= cost; e--) {
                    for (int k = kBud; k >= 1; k--) {
                        int prev = dp[e - cost][k - 1];
                        if (prev < 0) continue;
                        int stepSlow = baseSlow + (k - 1);
                        int[] pvS = calcCardDamagePreviewExt(d, hc, cid, m, extraStr, stepSlow);
                        int dmgS = hpLossOnMonster(m, pvS[0], pvS[1], 0, d.ascensionLevel, hasBoot)[0];
                        int cand = prev + dmgS;
                        if (cand > dp[e][k]) dp[e][k] = cand;
                    }
                }
            }
            int best = 0;
            for (int k = 0; k <= kBud; k++) {
                if (dp[eBud][k] > best) best = dp[eBud][k];
            }
            for (int xi = 0; xi < xCards.size(); xi++) {
                CardData xc = d.hand.get(xCards.get(xi)[0]);
                for (int eLeft = 1; eLeft <= eBud; eLeft++) {
                    for (int kBefore = 0; kBefore < kBud; kBefore++) {
                        int prev = dp[eBud - eLeft][kBefore];
                        if (prev < 0) continue;
                        int perHit = playerAttackDmgWithSlow(d, xc.upgraded ? 8 : 5, extraStr, m, baseSlow + kBefore);
                        int xdmg = hpLossOnMonster(m, perHit, eLeft + chemX, 0, d.ascensionLevel, hasBoot)[0];
                        if (prev + xdmg > best) best = prev + xdmg;
                    }
                }
            }
            for (int fi = 0; fi < ffCards.size(); fi++) {
                CardData ffc = d.hand.get(ffCards.get(fi)[0]);
                int fcid = ffCards.get(fi)[1];
                int fc = Math.max(0, ffc.costOverride != null ? ffc.costOverride : cardBaseCost(fcid, ffc.upgraded));
                if (fc <= eBud && kBud >= 1) {
                    for (int kBefore = 0; kBefore < kBud; kBefore++) {
                        int prev = dp[eBud - fc][kBefore];
                        if (prev < 0) continue;
                        int perHit = playerAttackDmgWithSlow(d, ffc.upgraded ? 10 : 7, extraStr, m, baseSlow + kBefore);
                        int remHand = Math.max(0, d.hand.size() - (1 + kBefore));
                        int fdmg = hpLossOnMonster(m, perHit, remHand, 0, d.ascensionLevel, hasBoot)[0];
                        if (prev + fdmg > best) best = prev + fdmg;
                    }
                }
            }
            return best;
        }

        // Knap29Maybe O(1) prune when every regular attack is affordable with no special finishers
        if (xCards.isEmpty() && ffCards.isEmpty() && extraStr == 0 && sumRegCost <= eBud && regular.size() <= kBud) {
            int total = 0;
            for (int ri = 0; ri < regular.size(); ri++) {
                CardData hc = d.hand.get(regular.get(ri)[0]);
                int[] pv = calcCardDamagePreview(d, hc, regular.get(ri)[1], m);
                total += hpLossOnMonster(m, pv[0], pv[1], 0, d.ascensionLevel, hasBoot)[0];
            }
            return total;
        }

        int[][] dp = new int[13][11];
        for (int ri = 0; ri < regular.size(); ri++) {
            int hIdx = regular.get(ri)[0];
            int cid = regular.get(ri)[1];
            int cost = regular.get(ri)[2];
            if (cost > eBud) continue;
            CardData hc = d.hand.get(hIdx);
            int[] pv = calcCardDamagePreviewExt(d, hc, cid, m, extraStr, null);
            int dmgOnM = hpLossOnMonster(m, pv[0], pv[1], 0, d.ascensionLevel, hasBoot)[0];
            if (dmgOnM <= 0) continue;
            for (int e = eBud; e >= cost; e--) {
                for (int k = kBud; k >= 1; k--) {
                    int cand = dp[e - cost][k - 1] + dmgOnM;
                    if (cand > dp[e][k]) dp[e][k] = cand;
                }
            }
        }
        int bestDmg = dp[eBud][kBud];
        for (int xi = 0; xi < xCards.size(); xi++) {
            CardData xc = d.hand.get(xCards.get(xi)[0]);
            int perHit = playerAttackDmg(d, xc.upgraded ? 8 : 5, extraStr, m);
            for (int eLeft = 1; eLeft <= eBud; eLeft++) {
                int baseD = dp[eBud - eLeft][Math.max(0, kBud - 1)];
                int xdmg = hpLossOnMonster(m, perHit, eLeft + chemX, 0, d.ascensionLevel, hasBoot)[0];
                if (baseD + xdmg > bestDmg) bestDmg = baseD + xdmg;
            }
        }
        for (int fi = 0; fi < ffCards.size(); fi++) {
            CardData ffc = d.hand.get(ffCards.get(fi)[0]);
            int fcid = ffCards.get(fi)[1];
            int fc = Math.max(0, ffc.costOverride != null ? ffc.costOverride : cardBaseCost(fcid, ffc.upgraded));
            if (fc <= eBud && kBud >= 1) {
                int perHit = playerAttackDmg(d, ffc.upgraded ? 10 : 7, extraStr, m);
                for (int kBefore = 0; kBefore < kBud; kBefore++) {
                    int remHand = Math.max(0, d.hand.size() - (1 + kBefore));
                    int fdmg = hpLossOnMonster(m, perHit, remHand, 0, d.ascensionLevel, hasBoot)[0];
                    int total = dp[eBud - fc][kBefore] + fdmg;
                    if (total > bestDmg) bestDmg = total;
                }
            }
        }
        return bestDmg;
    }

    private static void monsterNextMoveProbs(MonsterData m, int turnIdx, boolean hideIntents, float[] out) {
        if (!m.alive || m.hp <= 0) {
            out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 0.0f;
            return;
        }
        int mTurn = Math.max(0, turnIdx - 1);
        int predTurn = hideIntents ? mTurn : (mTurn + 1);
        int pubLast = m.lastMove & 0xFF;
        int pubSecond = m.secondLastMove & 0xFF;
        if ("Cultist".equals(m.name)) {
            if (predTurn == 0) { out[0] = 0.0f; out[1] = 1.0f; out[2] = 0.0f; out[3] = 0.0f; }
            else { out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 6.0f / 50.0f; }
            return;
        }
        if ("JawWorm".equals(m.name)) {
            if (predTurn == 0) {
                out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 11.0f / 50.0f;
            } else if (pubLast == 1) {
                out[0] = 0.409375f; out[1] = 0.590625f; out[2] = 0.0f; out[3] = (7.0f * 0.409375f) / 50.0f;
            } else if (pubLast == 3 && pubSecond == 3) {
                out[0] = 0.3571f; out[1] = 0.6429f; out[2] = 0.0f; out[3] = (11.0f * 0.3571f) / 50.0f;
            } else if (pubLast == 2) {
                out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = (11.0f * 0.4372f + 7.0f * 0.5628f) / 50.0f;
            } else {
                out[0] = 0.55f; out[1] = 0.45f; out[2] = 0.0f; out[3] = (11.0f * 0.25f + 7.0f * 0.30f) / 50.0f;
            }
            return;
        }
        if ("GremlinNob".equals(m.name)) {
            if (predTurn == 0) { out[0] = 0.0f; out[1] = 1.0f; out[2] = 0.0f; out[3] = 0.0f; }
            else if (pubLast == 1 && pubSecond == 1) { out[0] = 1.0f; out[1] = 0.0f; out[2] = 1.0f; out[3] = 6.0f / 50.0f; }
            else { out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.33f; out[3] = (6.0f * 0.33f + 14.0f * 0.67f) / 50.0f; }
            return;
        }
        if ("Lagavulin".equals(m.name)) {
            if (!hideIntents && "SLEEP".equalsIgnoreCase(m.intent) && mTurn < 2) { out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 0; }
            else if (hideIntents && mTurn == 0) { out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 0; }
            else if (hideIntents) { out[0] = 0.67f; out[1] = 0.0f; out[2] = 0.33f; out[3] = 12.0f / 50.0f; }
            else if (pubLast == 3 && pubSecond == 3) { out[0] = 0.0f; out[1] = 0.0f; out[2] = 1.0f; out[3] = 0.0f; }
            else { out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 18.0f / 50.0f; }
            return;
        }
        if ("TheGuardian".equals(m.name)) {
            switch (pubLast) {
                case 6: out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 32.0f / 50.0f; return;
                case 2: out[0] = 0.0f; out[1] = 0.0f; out[2] = 1.0f; out[3] = 0.0f; return;
                case 7: out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 20.0f / 50.0f; return;
                case 5: out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 0.0f; return;
                case 1: out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 9.0f / 50.0f; return;
                case 3: out[0] = 1.0f; out[1] = 1.0f; out[2] = 0.0f; out[3] = 16.0f / 50.0f; return;
                case 4: out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 20.0f / 50.0f; return;
                default:
                    if (predTurn == 0) { out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 0.0f; }
                    else { out[0] = 0.65f; out[1] = 0.15f; out[2] = 0.20f; out[3] = 18.0f / 50.0f; }
                    return;
            }
        }
        if ("SlimeBoss".equals(m.name)) {
            int rem = predTurn % 3;
            if (rem == 0) { out[0] = 0; out[1] = 0; out[2] = 1.0f; out[3] = 0; }
            else if (rem == 1) { out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 0; }
            else { out[0] = 1.0f; out[1] = 0; out[2] = 0; out[3] = 35.0f / 50.0f; }
            return;
        }
        if ("Hexaghost".equals(m.name)) {
            if (predTurn == 0) { out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 0; }
            else if (predTurn == 1) { out[0] = 1.0f; out[1] = 0; out[2] = 0; out[3] = 30.0f / 50.0f; }
            else {
                int orb = (predTurn - 2) % 7;
                if (orb == 0 || orb == 2 || orb == 5) { out[0] = 1.0f; out[1] = 0.0f; out[2] = 1.0f; out[3] = 6.0f / 50.0f; }
                else if (orb == 1 || orb == 4) { out[0] = 1.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 10.0f / 50.0f; }
                else if (orb == 3) { out[0] = 0.0f; out[1] = 1.0f; out[2] = 0.0f; out[3] = 0.0f; }
                else { out[0] = 1.0f; out[1] = 0.0f; out[2] = 1.0f; out[3] = 12.0f / 50.0f; }
            }
            return;
        }
        if ("CorruptHeart".equals(m.name)) {
            if (predTurn == 0) { out[0] = 0; out[1] = 0; out[2] = 1.0f; out[3] = 0; }
            else {
                int sub = (predTurn - 1) % 3;
                if (sub == 0) { out[0] = 1.0f; out[1] = 0; out[2] = 0; out[3] = 32.0f / 50.0f; }
                else if (sub == 1) {
                    if (pubLast == 1) { out[0] = 1.0f; out[1] = 0; out[2] = 0; out[3] = 40.0f / 50.0f; }
                    else if (pubLast == 2) { out[0] = 1.0f; out[1] = 0; out[2] = 0; out[3] = 24.0f / 50.0f; }
                    else { out[0] = 1.0f; out[1] = 0; out[2] = 0; out[3] = 32.0f / 50.0f; }
                } else { out[0] = 0; out[1] = 1.0f; out[2] = 0; out[3] = 0; }
            }
            return;
        }
        if ("BronzeAutomaton".equals(m.name)) {
            if (predTurn == 0 || pubLast == 2) { out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 0; }
            else if (pubLast == 3 || pubLast == 4) { out[0] = 1.0f; out[1] = 0; out[2] = 0; out[3] = 14.0f / 50.0f; }
            else {
                int cyc = (predTurn - 1) % 6;
                if (cyc == 0 || cyc == 2) { out[0] = 1.0f; out[1] = 0; out[2] = 0; out[3] = 14.0f / 50.0f; }
                else if (cyc == 1 || cyc == 3) { out[0] = 0; out[1] = 1.0f; out[2] = 0; out[3] = 0; }
                else if (cyc == 4) { out[0] = 1.0f; out[1] = 0; out[2] = 0; out[3] = 45.0f / 50.0f; }
                else { out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 0; }
            }
            return;
        }
        if ("TimeEater".equals(m.name)) {
            if (pubLast == 2 && pubSecond == 2) { out[0] = 0.62f; out[1] = 0; out[2] = 1.0f; out[3] = 16.12f / 50.0f; }
            else if (pubLast == 4) { out[0] = 0.681f; out[1] = 0; out[2] = 0.319f; out[3] = (21.0f * 0.681f) / 50.0f; }
            else if (pubLast == 3) { out[0] = 1.0f; out[1] = 0; out[2] = 0.43f; out[3] = (21.0f * 0.57f + 26.0f * 0.43f) / 50.0f; }
            else { out[0] = 0.80f; out[1] = 0; out[2] = 0.55f; out[3] = (21.0f * 0.45f + 26.0f * 0.35f) / 50.0f; }
            return;
        }
        if ("Reptomancer".equals(m.name)) {
            if (predTurn == 0) { out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 0; }
            else if (pubLast == 1) { out[0] = 0.5075f; out[1] = 0; out[2] = 0; out[3] = (30.0f * 0.5075f) / 50.0f; }
            else if (pubLast == 2 && pubSecond == 2) { out[0] = 1.0f; out[1] = 0; out[2] = 0.34f; out[3] = (26.0f * 0.66f + 30.0f * 0.34f) / 50.0f; }
            else if (pubLast == 3) { out[0] = 0.50f; out[1] = 0; out[2] = 0.50f; out[3] = (26.0f * 0.50f) / 50.0f; }
            else { out[0] = 0.67f; out[1] = 0; out[2] = 0.33f; out[3] = (26.0f * 0.33f + 30.0f * 0.34f) / 50.0f; }
            return;
        }
        if ("AwakenedOne".equals(m.name)) { out[0] = 0.75f; out[1] = 0.25f; out[2] = 0; out[3] = 22.0f / 50.0f; return; }
        if ("GiantHead".equals(m.name)) {
            if (predTurn >= 4) { out[0] = 1.0f; out[1] = 0; out[2] = 0; out[3] = (float) (30 + Math.max(0, predTurn - 4) * 5) / 50.0f; }
            else { out[0] = 0.5f; out[1] = 0; out[2] = 0.5f; out[3] = 13.0f / 50.0f; }
            return;
        }
        float pAtk = hideIntents ? 0.65f : (isAttackIntent(m.intent) ? 0.70f : 0.60f);
        out[0] = pAtk; out[1] = 0.20f; out[2] = 0.20f; out[3] = 10.0f / 50.0f;
    }

    private static final class MoveBranch {
        final int moveType;
        final float prob;
        final int baseDmg;
        final int hits;
        final int blk;
        final boolean isDebuff;
        final boolean isBuff;

        MoveBranch(int moveType, float prob, int baseDmg, int hits, int blk, boolean isDebuff, boolean isBuff) {
            this.moveType = moveType;
            this.prob = prob;
            this.baseDmg = baseDmg;
            this.hits = hits;
            this.blk = blk;
            this.isDebuff = isDebuff;
            this.isBuff = isBuff;
        }
    }

    private static void monsterNextMoveBranches(MonsterData m, int turnIdx, boolean hideIntents, MoveBranch[] out) {
        MoveBranch empty = new MoveBranch(0, 0.0f, 0, 0, 0, false, false);
        out[0] = empty;
        out[1] = empty;
        if (!m.alive || m.hp <= 0) return;
        int mTurn = Math.max(0, turnIdx - 1);
        int predTurn = hideIntents ? mTurn : (mTurn + 1);
        int pubLast = m.lastMove & 0xFF;
        int pubSecond = m.secondLastMove & 0xFF;
        if ("Cultist".equals(m.name)) {
            if (predTurn == 0) out[0] = new MoveBranch(3, 1.0f, 0, 0, 0, false, true);
            else out[0] = new MoveBranch(1, 1.0f, 6, 1, 0, false, false);
            return;
        }
        if ("JawWorm".equals(m.name)) {
            if (predTurn == 0) { out[0] = new MoveBranch(1, 1.0f, 11, 1, 0, false, false); }
            else if (pubLast == 1) { out[0] = new MoveBranch(3, 0.590625f, 0, 0, 6, false, true); out[1] = new MoveBranch(7, 0.409375f, 7, 1, 5, false, false); }
            else if (pubLast == 3 && pubSecond == 3) { out[0] = new MoveBranch(3, 0.6429f, 0, 0, 6, false, true); out[1] = new MoveBranch(1, 0.3571f, 11, 1, 0, false, false); }
            else if (pubLast == 2) { out[0] = new MoveBranch(5, 0.5628f, 7, 1, 5, false, false); out[1] = new MoveBranch(1, 0.4372f, 11, 1, 0, false, false); }
            else { out[0] = new MoveBranch(3, 0.45f, 0, 0, 6, false, true); out[1] = new MoveBranch(5, 0.30f, 7, 1, 5, false, false); }
            return;
        }
        if ("GremlinNob".equals(m.name)) {
            if (predTurn == 0) out[0] = new MoveBranch(3, 1.0f, 0, 0, 0, false, true);
            else if (pubLast == 1 && pubSecond == 1) out[0] = new MoveBranch(7, 1.0f, 6, 1, 0, true, false);
            else { out[0] = new MoveBranch(1, 0.67f, 14, 1, 0, false, false); out[1] = new MoveBranch(7, 0.33f, 6, 1, 0, true, false); }
            return;
        }
        if ("Lagavulin".equals(m.name)) {
            if ((!hideIntents && "SLEEP".equalsIgnoreCase(m.intent) && mTurn < 2) || (hideIntents && mTurn == 0)) {
                out[0] = new MoveBranch(8, 1.0f, 0, 0, 0, false, false);
            } else if (hideIntents) {
                out[0] = new MoveBranch(1, 0.67f, 18, 1, 0, false, false);
                out[1] = new MoveBranch(4, 0.33f, 0, 0, 0, true, false);
            } else if (pubLast == 3 && pubSecond == 3) {
                out[0] = new MoveBranch(4, 1.0f, 0, 0, 0, true, false);
            } else {
                out[0] = new MoveBranch(1, 1.0f, 18, 1, 0, false, false);
            }
            return;
        }
        if ("TheGuardian".equals(m.name)) {
            switch (pubLast) {
                case 6: out[0] = new MoveBranch(1, 1.0f, 32, 1, 0, false, false); return;
                case 2: out[0] = new MoveBranch(4, 1.0f, 0, 0, 0, true, false); return;
                case 7: out[0] = new MoveBranch(1, 1.0f, 5, 4, 0, false, false); return;
                case 5: out[0] = new MoveBranch(2, 1.0f, 0, 0, 9, false, false); return;
                case 1: out[0] = new MoveBranch(1, 1.0f, 9, 1, 0, false, false); return;
                case 3: out[0] = new MoveBranch(6, 1.0f, 8, 2, 0, false, true); return;
                case 4: out[0] = new MoveBranch(1, 1.0f, 10, 2, 0, false, false); return;
                default:
                    if (predTurn == 0) out[0] = new MoveBranch(2, 1.0f, 0, 0, 9, false, false);
                    else { out[0] = new MoveBranch(1, 0.65f, 18, 1, 0, false, false); out[1] = new MoveBranch(4, 0.20f, 0, 0, 0, true, false); }
                    return;
            }
        }
        if ("SlimeBoss".equals(m.name)) {
            int rem = predTurn % 3;
            if (rem == 0) out[0] = new MoveBranch(4, 1.0f, 0, 0, 0, true, false);
            else if (rem == 1) out[0] = new MoveBranch(10, 1.0f, 0, 0, 0, false, false);
            else out[0] = new MoveBranch(1, 1.0f, 35, 1, 0, false, false);
            return;
        }
        if ("Hexaghost".equals(m.name)) {
            if (predTurn == 0) out[0] = new MoveBranch(10, 1.0f, 0, 0, 0, false, false);
            else if (predTurn == 1) out[0] = new MoveBranch(1, 1.0f, 5, 6, 0, false, false);
            else {
                int orb = (predTurn - 2) % 7;
                if (orb == 0 || orb == 2 || orb == 5) out[0] = new MoveBranch(7, 1.0f, 6, 1, 0, true, false);
                else if (orb == 1 || orb == 4) out[0] = new MoveBranch(1, 1.0f, 5, 2, 0, false, false);
                else if (orb == 3) out[0] = new MoveBranch(3, 1.0f, 0, 0, 12, false, true);
                else out[0] = new MoveBranch(7, 1.0f, 2, 6, 0, true, false);
            }
            return;
        }
        if ("CorruptHeart".equals(m.name)) {
            if (predTurn == 0) out[0] = new MoveBranch(4, 1.0f, 0, 0, 0, true, false);
            else {
                int sub = (predTurn - 1) % 3;
                if (sub == 0) out[0] = new MoveBranch(1, 1.0f, 2, 12, 0, false, false);
                else if (sub == 1) {
                    if (pubLast == 2) out[0] = new MoveBranch(1, 1.0f, 2, 12, 0, false, false);
                    else out[0] = new MoveBranch(1, 1.0f, 40, 1, 0, false, false);
                } else {
                    out[0] = new MoveBranch(3, 1.0f, 0, 0, 0, false, true);
                }
            }
            return;
        }
        if ("BronzeAutomaton".equals(m.name)) {
            if (predTurn == 0 || pubLast == 2) out[0] = new MoveBranch(3, 1.0f, 0, 0, 0, false, true);
            else if (pubLast == 3 || pubLast == 4) out[0] = new MoveBranch(1, 1.0f, 7, 2, 0, false, false);
            else {
                int cyc = (predTurn - 1) % 6;
                if (cyc == 0 || cyc == 2) out[0] = new MoveBranch(1, 1.0f, 7, 2, 0, false, false);
                else if (cyc == 1 || cyc == 3) out[0] = new MoveBranch(3, 1.0f, 0, 0, 9, false, true);
                else if (cyc == 4) out[0] = new MoveBranch(1, 1.0f, 45, 1, 0, false, false);
                else out[0] = new MoveBranch(9, 1.0f, 0, 0, 0, false, false);
            }
            return;
        }
        if ("TimeEater".equals(m.name)) {
            if (pubLast == 2 && pubSecond == 2) { out[0] = new MoveBranch(7, 0.62f, 26, 1, 0, true, false); out[1] = new MoveBranch(4, 0.38f, 0, 0, 0, true, false); }
            else if (pubLast == 4) { out[0] = new MoveBranch(1, 0.681f, 7, 3, 0, false, false); out[1] = new MoveBranch(4, 0.319f, 0, 0, 0, true, false); }
            else if (pubLast == 3) { out[0] = new MoveBranch(1, 0.57f, 7, 3, 0, false, false); out[1] = new MoveBranch(7, 0.43f, 26, 1, 0, true, false); }
            else { out[0] = new MoveBranch(1, 0.45f, 7, 3, 0, false, false); out[1] = new MoveBranch(7, 0.35f, 26, 1, 0, true, false); }
            return;
        }
        if ("Reptomancer".equals(m.name)) {
            if (predTurn == 0) out[0] = new MoveBranch(3, 1.0f, 0, 0, 0, false, true);
            else if (pubLast == 1) { out[0] = new MoveBranch(1, 0.5075f, 30, 1, 0, false, false); out[1] = new MoveBranch(3, 0.4925f, 0, 0, 0, false, true); }
            else if (pubLast == 2 && pubSecond == 2) { out[0] = new MoveBranch(7, 0.66f, 13, 2, 0, true, false); out[1] = new MoveBranch(1, 0.34f, 30, 1, 0, false, false); }
            else if (pubLast == 3) { out[0] = new MoveBranch(7, 0.50f, 13, 2, 0, true, false); out[1] = new MoveBranch(3, 0.50f, 0, 0, 0, false, true); }
            else { out[0] = new MoveBranch(1, 0.34f, 30, 1, 0, false, false); out[1] = new MoveBranch(7, 0.33f, 13, 2, 0, true, false); }
            return;
        }
        if ("AwakenedOne".equals(m.name)) {
            out[0] = new MoveBranch(1, 0.75f, 20, 1, 0, false, false);
            out[1] = new MoveBranch(3, 0.25f, 0, 0, 0, false, true);
            return;
        }
        if ("GiantHead".equals(m.name)) {
            if (predTurn >= 4) out[0] = new MoveBranch(1, 1.0f, 30 + Math.max(0, predTurn - 4) * 5, 1, 0, false, false);
            else { out[0] = new MoveBranch(1, 0.5f, 13, 1, 0, false, false); out[1] = new MoveBranch(4, 0.5f, 0, 0, 0, true, false); }
            return;
        }
        float pAtk = hideIntents ? 0.65f : (isAttackIntent(m.intent) ? 0.70f : 0.60f);
        out[0] = new MoveBranch(1, pAtk, 10, 1, 0, false, false);
        out[1] = new MoveBranch(3, 1.0f - pAtk, 0, 0, 0, false, true);
    }

    private static void appendPowersFromMap(Map<String, Integer> map, int ownerSlot, List<int[]> out) {
        if (map == null || map.isEmpty()) return;
        for (Map.Entry<String, Integer> e : map.entrySet()) {
            int raw = e.getValue() == null ? 0 : e.getValue();
            if (raw == 0) continue;
            int vid = canonicalPowerVocabId(e.getKey());
            if (vid < UNIFIED_POWER_BASE) continue;
            out.add(new int[] {ownerSlot, vid, raw});
        }
    }

    private static void encodePowersAndMoves(
        CombatData d,
        boolean hideIntents,
        List<int[]> livingIdxAndObjPos,
        int totalLiving,
        UnifiedFrame f
    ) {
        List<int[]> pwEntries = new ArrayList<>(PW_CAP);
        appendPowersFromMap(d.playerPowers, 1, pwEntries);
        int pfIdx = d.playerFacing >= 0 ? d.playerFacing : 1;
        int turn = Math.max(1, d.turn);
        int mvIdx = 0;
        MoveBranch[] branches = new MoveBranch[2];

        for (int li = 0; li < livingIdxAndObjPos.size(); li++) {
            int mIdx = livingIdxAndObjPos.get(li)[0];
            int relM = livingIdxAndObjPos.get(li)[1];
            MonsterData m = d.monsters.get(mIdx);
            int mSlot = 12 + relM;
            appendPowersFromMap(m.powers, mSlot, pwEntries);

            if (!hideIntents && mvIdx < MV_CAP) {
                int mt = intentToMoveTypeId(m.intent);
                int mStr = getPower(m.powers, "strength");
                boolean isAtk = isAttackIntent(m.intent);
                int idmg = isAtk ? Math.max(0, m.intentDamage + mStr) : 0;
                if (totalLiving > 1 && ("SpireShield".equals(m.name) || "SpireSpear".equals(m.name)) && mIdx != pfIdx) {
                    idmg = idmg + idmg / 2;
                }
                int hits = idmg > 0 ? Math.max(1, m.intentHits) : 0;
                int tot = idmg * hits;
                String iu = m.intent == null ? "" : m.intent.toUpperCase(Locale.ROOT);
                boolean isDebuff = "DEBUFF".equals(iu) || "STRONG_DEBUFF".equals(iu) || "DEFEND_DEBUFF".equals(iu)
                    || "ATTACK_DEBUFF".equals(iu) || m.intentSlimed > 0;
                boolean isBuff = "BUFF".equals(iu) || "DEFEND_BUFF".equals(iu) || "ATTACK_BUFF".equals(iu);
                f.mvInts[mvIdx][0] = mSlot;
                f.mvInts[mvIdx][1] = mt;
                f.mvFeats[mvIdx][0] = 1.0f;
                f.mvFeats[mvIdx][1] = 1.0f;
                f.mvFeats[mvIdx][2] = clamp((float) idmg / 50.0f, 0.0f, 3.0f);
                f.mvFeats[mvIdx][3] = clamp((float) hits / 5.0f, 0.0f, 3.0f);
                f.mvFeats[mvIdx][4] = clamp((float) tot / 60.0f, 0.0f, 3.0f);
                f.mvFeats[mvIdx][5] = clamp((float) Math.max(0, m.intentBlock) / 30.0f, 0.0f, 2.0f);
                f.mvFeats[mvIdx][6] = isDebuff ? 1.0f : 0.0f;
                f.mvFeats[mvIdx][7] = isBuff ? 1.0f : 0.0f;
                mvIdx++;
            }

            monsterNextMoveBranches(m, turn, hideIntents, branches);
            int mStr = getPower(m.powers, "strength");
            for (int bi = 0; bi < 2; bi++) {
                MoveBranch br = branches[bi];
                if (mvIdx >= MV_CAP || br.moveType <= 0 || br.prob <= 0.0f) continue;
                int edmg = br.baseDmg > 0 ? Math.max(0, br.baseDmg + mStr) : 0;
                if (totalLiving > 1 && ("SpireShield".equals(m.name) || "SpireSpear".equals(m.name)) && mIdx != pfIdx) {
                    edmg = edmg + edmg / 2;
                }
                int ehits = edmg > 0 ? Math.max(1, br.hits) : 0;
                int tot = edmg * ehits;
                f.mvInts[mvIdx][0] = mSlot;
                f.mvInts[mvIdx][1] = br.moveType;
                f.mvFeats[mvIdx][0] = clamp(br.prob, 0.0f, 1.0f);
                f.mvFeats[mvIdx][1] = 0.0f;
                f.mvFeats[mvIdx][2] = clamp((float) edmg / 50.0f, 0.0f, 3.0f);
                f.mvFeats[mvIdx][3] = clamp((float) ehits / 5.0f, 0.0f, 3.0f);
                f.mvFeats[mvIdx][4] = clamp((float) tot / 60.0f, 0.0f, 3.0f);
                f.mvFeats[mvIdx][5] = clamp((float) Math.max(0, br.blk) / 30.0f, 0.0f, 2.0f);
                f.mvFeats[mvIdx][6] = br.isDebuff ? 1.0f : 0.0f;
                f.mvFeats[mvIdx][7] = br.isBuff ? 1.0f : 0.0f;
                mvIdx++;
            }
        }

        Collections.sort(pwEntries, new Comparator<int[]>() {
            @Override
            public int compare(int[] a, int[] b) {
                int cmp = Integer.compare(a[0], b[0]);
                if (cmp != 0) return cmp;
                cmp = Integer.compare(a[1], b[1]);
                return cmp != 0 ? cmp : Integer.compare(a[2], b[2]);
            }
        });
        // Collapse duplicate canonical IDs mapped from synonymous keys (e.g. "sharphide" + "thorns")
        int dst = 0;
        for (int i = 0; i < pwEntries.size() && dst < PW_CAP; i++) {
            int[] e = pwEntries.get(i);
            int slot = e[0];
            int vid = e[1];
            int rawAmt = e[2];
            int amt = isBooleanCanonicalPowerVid(vid) ? (rawAmt != 0 ? 1 : 0) : rawAmt;
            if (dst > 0 && f.pwInts[dst - 1][0] == slot && f.pwInts[dst - 1][1] == vid) {
                continue;
            }
            float sign = amt > 0 ? 1.0f : (amt < 0 ? -1.0f : 0.0f);
            f.pwInts[dst][0] = slot;
            f.pwInts[dst][1] = vid;
            f.pwFeats[dst][0] = clamp((float) amt / 10.0f, -3.0f, 3.0f);
            f.pwFeats[dst][1] = sign;
            f.pwFeats[dst][2] = clamp((float) (Math.log1p((double) Math.abs(amt)) / 5.0), 0.0f, 2.0f);
            f.pwFeats[dst][3] = 1.0f;
            dst++;
        }
    }

    private static float[] previewCombatCandidate(CombatData d, int action, EndTurnOut baselineEot) {
        float[] feats = new float[CAND_FEAT_DIM];
        if (action == ACTION_END_TURN) {
            feats[9] = 0.0f;
            feats[10] = clamp((float) baselineEot.unblockedHpLoss / 50.0f, 0.0f, 3.0f);
            feats[11] = baselineEot.survives ? 1.0f : 0.0f;
            return feats;
        }

        if (action >= POTION_ACTION_BASE && action < ACTION_END_TURN) {
            int slot = (action - POTION_ACTION_BASE) / 5;
            int relT = (action - POTION_ACTION_BASE) % 5;
            if (slot >= d.potions.size()) return feats;
            int potIdx = canonicalPotionIdx(d.potions.get(slot));
            if (potIdx < 0) return feats;
            int targetMIdx = nthLivingMonsterIdx(d, relT);

            int singleHit = 0, hits = 0, totalDmg = 0, kills = 0, blk = 0, heal = 0, draw = 0, energyDelta = 0;
            int extraWeakMask = 0, killedMask = 0;
            boolean endsCombat = false;
            int potMult = hasRelic(d.relics, "SacredBark") ? 2 : 1;

            if (potIdx == 3) {
                int dmg = 20 * potMult;
                singleHit = dmg; hits = 1;
                if (targetMIdx >= 0) {
                    int[] hl = hpLossOnMonster(d.monsters.get(targetMIdx), dmg, 1, 0, d.ascensionLevel);
                    totalDmg = hl[0];
                    if (hl[1] != 0) { kills = 1; killedMask |= (1 << Math.min(7, relT)); }
                }
            } else if (potIdx == 8) {
                int dmg = 10 * potMult;
                singleHit = dmg; hits = 1;
                int relM = 0;
                for (int i = 0; i < d.monsters.size(); i++) {
                    MonsterData m = d.monsters.get(i);
                    if (m.alive && m.hp > 0) {
                        int[] hl = hpLossOnMonster(m, dmg, 1, 0, d.ascensionLevel);
                        totalDmg += hl[0];
                        if (hl[1] != 0) { kills++; killedMask |= (1 << Math.min(7, relM)); }
                        relM++;
                    }
                }
            } else if (potIdx == 4) blk = 12 * potMult;
            else if (potIdx == 0) heal = (int) ((float) d.maxHp * 0.2f * (float) potMult);
            else if (potIdx == 24) heal = 5 * potMult;
            else if (potIdx == 7) energyDelta = 2 * potMult;
            else if (potIdx == 10 && targetMIdx >= 0) {
                if (getPower(d.monsters.get(targetMIdx).powers, "artifact") == 0) {
                    extraWeakMask |= (1 << Math.min(7, relT));
                }
            } else if (potIdx == 26) endsCombat = true;
            else if (potIdx == 19) draw = d.hand.size();
            else if (potIdx == 17) draw = 3 * potMult;
            else if (potIdx == 29) draw = 3 * potMult;
            else if (potIdx == 33) draw = 5 * potMult;

            int aliveNow = 0;
            for (int i = 0; i < d.monsters.size(); i++) {
                MonsterData m = d.monsters.get(i);
                if (m.alive && m.hp > 0 && !isMinionMonster(m)) aliveNow++;
            }
            if (kills > 0 && kills >= aliveNow) endsCombat = true;

            EndTurnOut postEot;
            if (endsCombat) {
                postEot = new EndTurnOut();
                postEot.survives = true;
                postEot.unblockedHpLoss = 0;
            } else {
                postEot = predictEndOfTurn(d, blk, killedMask, extraWeakMask, new int[5], 0, -1);
            }
            int threatRed = Math.max(0, baselineEot.unblockedHpLoss - postEot.unblockedHpLoss);
            feats[0] = clamp((float) singleHit / 50.0f, 0.0f, 4.0f);
            feats[1] = clamp((float) hits / 5.0f, 0.0f, 3.0f);
            feats[2] = clamp((float) totalDmg / 100.0f, 0.0f, 4.0f);
            feats[3] = clamp((float) kills / 5.0f, 0.0f, 1.0f);
            feats[4] = clamp((float) blk / 50.0f, 0.0f, 3.0f);
            feats[6] = clamp((float) (d.energy + energyDelta) / 10.0f, 0.0f, 2.0f);
            feats[7] = clamp((float) draw / 10.0f, 0.0f, 1.5f);
            feats[9] = endsCombat ? 1.0f : 0.0f;
            feats[10] = clamp((float) postEot.unblockedHpLoss / 50.0f, 0.0f, 3.0f);
            feats[11] = postEot.survives ? 1.0f : 0.0f;
            feats[12] = clamp((float) threatRed / 50.0f, 0.0f, 3.0f);
            feats[13] = clamp((float) heal / 50.0f, 0.0f, 1.5f);
            return feats;
        }

        if (action < 50) {
            int handIdx = action < 40 ? (action / 4) : (action - 40);
            int relT = action < 40 ? (action % 4) : -1;
            if (handIdx >= d.hand.size()) return feats;
            CardData card = d.hand.get(handIdx);
            int cid = resolveCardIdx(card.name);
            boolean u = card.upgraded;
            boolean blueCandle = hasRelic(d.relics, "BlueCandle");
            boolean medKit = hasRelic(d.relics, "MedicalKit");
            boolean corruption = hasPower(d.playerPowers, "corruption");
            int effCost = cardEffectiveCostForPlay(d, card, cid, corruption, blueCandle, medKit);
            int spentE = effCost < 0 ? Math.max(0, d.energy) : effCost;
            int gainedE = 0;
            if (cid == 41) gainedE = 2;
            else if (cid == 43) gainedE = u ? 3 : 2;
            else if (cid == 62) gainedE = 2;
            else if (cid == 133) gainedE = u ? 2 : 1;
            else if (cid == 27 && relT >= 0) {
                int ti = nthLivingMonsterIdx(d, relT);
                if (ti >= 0 && getPower(d.monsters.get(ti).powers, "vulnerable") > 0) gainedE = 1;
            }
            int energyAfter = Math.max(0, d.energy - spentE + gainedE);

            int targetMIdx = relT >= 0 ? nthLivingMonsterIdx(d, relT) : -1;
            MonsterData targetM = targetMIdx >= 0 ? d.monsters.get(targetMIdx) : null;
            int[] pv = calcCardDamagePreview(d, card, cid, targetM);
            int singleHit = pv[0], hits = pv[1];
            boolean isAoe = pv[2] != 0;
            int blk = calcCardBlockPreview(d, cid, u);

            int totalDmg = 0, kills = 0, killedMask = 0, extraWeakMask = 0;
            int[] extraStrDelta = new int[5];

            int[] mHp = new int[8];
            int[] mBlk = new int[8];
            int[] mInv = new int[8];
            boolean[] mHasInv = new boolean[8];
            boolean[] mIntang = new boolean[8];
            boolean[] mFlight = new boolean[8];
            boolean[] mCuriosity = new boolean[8];
            boolean[] mIsMinion = new boolean[8];
            boolean[] mIsBoss = new boolean[8];
            boolean[] mKilled = new boolean[8];
            int nLiving = 0;
            for (int i = 0; i < d.monsters.size(); i++) {
                MonsterData m = d.monsters.get(i);
                if (!m.alive || m.hp <= 0) continue;
                if (nLiving >= 8) break;
                mHp[nLiving] = Math.max(0, m.hp);
                mBlk[nLiving] = Math.max(0, m.block);
                boolean hasInv = hasPower(m.powers, "invincible") || (m.name != null && m.name.toLowerCase(Locale.ROOT).contains("heart"));
                mHasInv[nLiving] = hasInv;
                if (hasInv) {
                    int invMax = d.ascensionLevel >= 19 ? 200 : 300;
                    mInv[nLiving] = hasPower(m.powers, "invincible") ? Math.max(0, getPower(m.powers, "invincible")) : invMax;
                }
                mIntang[nLiving] = getPower(m.powers, "intangible") > 0;
                mFlight[nLiving] = getPower(m.powers, "flight") > 0;
                mCuriosity[nLiving] = hasPower(m.powers, "curiosity");
                mIsMinion[nLiving] = isMinionMonster(m);
                mIsBoss[nLiving] = isMonsterBossName(m.name);
                nLiving++;
            }

            boolean hasBoot = hasRelic(d.relics, "TheBoot");
            if (hits > 0) {
                if (isAoe) {
                    int relM = 0;
                    for (int i = 0; i < d.monsters.size() && relM < nLiving; i++) {
                        MonsterData m = d.monsters.get(i);
                        if (!m.alive || m.hp <= 0) continue;
                        int[] mp = calcCardDamagePreview(d, card, cid, m);
                        int effHit = mp[0];
                        if (effHit > 0 && !mKilled[relM] && mHp[relM] > 0) {
                            if (mIntang[relM]) effHit = Math.min(effHit, 1);
                            if (mFlight[relM]) effHit /= 2;
                            if (effHit > 0) {
                                int unblk;
                                if (hasBoot) {
                                    int acc = 0;
                                    for (int hi = 0; hi < hits; hi++) {
                                        int h = effHit;
                                        if (mBlk[relM] >= h) {
                                            mBlk[relM] -= h;
                                            h = 0;
                                        } else {
                                            h -= mBlk[relM];
                                            mBlk[relM] = 0;
                                            if (h >= 1 && h <= 4) h = 5;
                                        }
                                        acc += h;
                                    }
                                    unblk = acc;
                                } else {
                                    int rawTotal = effHit * hits;
                                    int blocked = Math.min(rawTotal, mBlk[relM]);
                                    mBlk[relM] -= blocked;
                                    unblk = Math.max(0, rawTotal - blocked);
                                }
                                if (mHasInv[relM]) {
                                    unblk = Math.min(unblk, Math.max(0, mInv[relM]));
                                    mInv[relM] -= unblk;
                                }
                                int lost = Math.min(unblk, Math.max(0, mHp[relM]));
                                mHp[relM] -= lost;
                                totalDmg += lost;
                                if (mHp[relM] <= 0 && !mCuriosity[relM]) {
                                    mKilled[relM] = true;
                                    kills++;
                                    killedMask |= (1 << Math.min(7, relM));
                                }
                            }
                        }
                        relM++;
                    }
                } else if (targetM != null && relT >= 0 && relT < nLiving) {
                    int effHit = singleHit;
                    if (effHit > 0 && !mKilled[relT] && mHp[relT] > 0) {
                        if (mIntang[relT]) effHit = Math.min(effHit, 1);
                        if (mFlight[relT]) effHit /= 2;
                        if (effHit > 0) {
                            int unblk;
                            if (hasBoot) {
                                int acc = 0;
                                for (int hi = 0; hi < hits; hi++) {
                                    int h = effHit;
                                    if (mBlk[relT] >= h) {
                                        mBlk[relT] -= h;
                                        h = 0;
                                    } else {
                                        h -= mBlk[relT];
                                        mBlk[relT] = 0;
                                        if (h >= 1 && h <= 4) h = 5;
                                    }
                                    acc += h;
                                }
                                unblk = acc;
                            } else {
                                int rawTotal = effHit * hits;
                                int blocked = Math.min(rawTotal, mBlk[relT]);
                                mBlk[relT] -= blocked;
                                unblk = Math.max(0, rawTotal - blocked);
                            }
                            if (mHasInv[relT]) {
                                unblk = Math.min(unblk, Math.max(0, mInv[relT]));
                                mInv[relT] -= unblk;
                            }
                            int lost = Math.min(unblk, Math.max(0, mHp[relT]));
                            mHp[relT] -= lost;
                            totalDmg = lost;
                            if (mHp[relT] <= 0 && !mCuriosity[relT]) {
                                mKilled[relT] = true;
                                kills = 1;
                                killedMask |= (1 << Math.min(7, relT));
                            }
                        }
                    }
                }
            }
            // Only the card's own attack damage/kills count for Reaper heal & Feed fatal check.
            int attackDmg = totalDmg;
            int attackKills = kills;

            boolean skillCorr = corruption && CARD_TYPES[cid] == CT_SKILL;
            int exCnt = (cardExhausts(cid, u) || skillCorr) ? 1 : 0;
            if (cid == 37 || cid == 30) {
                int nonAtk = 0;
                for (int i = 0; i < d.hand.size(); i++) {
                    if (CARD_TYPES[resolveCardIdx(d.hand.get(i).name)] != CT_ATTACK) nonAtk++;
                }
                exCnt += Math.max(0, nonAtk - 1);
            } else if (cid == 58) exCnt += Math.max(0, d.hand.size() - 1);
            else if ((cid == 19 || cid == 367) && d.hand.size() > 1) exCnt++;

            // Charon's Ashes +3 non-attack AOE per exhaust (non-Reaper)
            if (exCnt > 0 && hasRelic(d.relics, "CharonsAshes")) {
                for (int r = 0; r < nLiving; r++) {
                    if (mKilled[r] || mHp[r] <= 0) continue;
                    int effHit = 3;
                    if (mIntang[r]) effHit = Math.min(effHit, 1);
                    if (mFlight[r]) effHit /= 2;
                    if (effHit <= 0) continue;
                    int rawTotal = effHit * exCnt;
                    int blocked = Math.min(rawTotal, mBlk[r]);
                    mBlk[r] -= blocked;
                    int unblk = Math.max(0, rawTotal - blocked);
                    if (mHasInv[r]) {
                        unblk = Math.min(unblk, Math.max(0, mInv[r]));
                        mInv[r] -= unblk;
                    }
                    int lost = Math.min(unblk, Math.max(0, mHp[r]));
                    mHp[r] -= lost;
                    totalDmg += lost;
                    if (mHp[r] <= 0 && !mCuriosity[r]) {
                        mKilled[r] = true;
                        kills++;
                        killedMask |= (1 << Math.min(7, r));
                    }
                }
            }

            // Juggernaut direct damage when deterministic (single living non-minion monster remaining, non-Reaper)
            int juggAmt = getPower(d.playerPowers, "juggernaut");
            if (blk > 0 && juggAmt > 0) {
                int remCount = 0;
                int soleR = 0;
                for (int r = 0; r < nLiving; r++) {
                    if (!mKilled[r] && mHp[r] > 0) {
                        remCount++;
                        soleR = r;
                    }
                }
                if (remCount == 1 && !mIsMinion[soleR]) {
                    int effHit = juggAmt;
                    if (mIntang[soleR]) effHit = Math.min(effHit, 1);
                    if (mFlight[soleR]) effHit /= 2;
                    if (effHit > 0) {
                        int blocked = Math.min(effHit, mBlk[soleR]);
                        mBlk[soleR] -= blocked;
                        int unblk = Math.max(0, effHit - blocked);
                        if (mHasInv[soleR]) {
                            unblk = Math.min(unblk, Math.max(0, mInv[soleR]));
                            mInv[soleR] -= unblk;
                        }
                        int lost = Math.min(unblk, Math.max(0, mHp[soleR]));
                        mHp[soleR] -= lost;
                        totalDmg += lost;
                        if (mHp[soleR] <= 0 && !mCuriosity[soleR]) {
                            mKilled[soleR] = true;
                            kills++;
                            killedMask |= (1 << Math.min(7, soleR));
                        }
                    }
                }
            }

            int baseDraw = 0;
            if (cid == 5) baseDraw = u ? 2 : 1;
            else if (cid == 18 || cid == 20 || cid == 310 || cid == 311) baseDraw = (cid == 20 && u) ? 2 : 1;
            else if (cid == 367) baseDraw = u ? 3 : 2;
            else if (cid == 42 || cid == 327) baseDraw = u ? 4 : 3;
            else if (cid == 62) baseDraw = u ? 5 : 3;
            int deAmt = getPower(d.playerPowers, "darkembrace");
            int draw = baseDraw + (deAmt > 0 ? exCnt * deAmt : 0);

            int painInHand = 0;
            for (int i = 0; i < d.hand.size(); i++) {
                if (i != handIdx && resolveCardIdx(d.hand.get(i).name) == 359 /* Pain */) painInHand++;
            }
            int selfLoss = painInHand;
            if (CARD_TYPES[cid] == CT_CURSE && blueCandle) selfLoss += 1;
            if (cid == 25) selfLoss += 2;
            else if (cid == 62) selfLoss += 6;
            else if (cid == 43) selfLoss += 3;
            else if (cid == 300) selfLoss += 3;
            int bod = 0;
            for (int i = 0; i < d.monsters.size(); i++) {
                MonsterData m = d.monsters.get(i);
                if (m.alive && m.hp > 0) {
                    int mb = hasPower(m.powers, "beatofdeath")
                        ? getPower(m.powers, "beatofdeath")
                        : (m.name.toLowerCase(Locale.ROOT).contains("heart") ? (d.ascensionLevel >= 19 ? 2 : 1) : 0);
                    bod += mb;
                }
            }
            if (bod > 0) selfLoss += Math.max(0, bod - blk);

            if ((cid == 11 || cid == 23) && targetMIdx >= 0 && relT >= 0) extraWeakMask |= (1 << Math.min(7, relT));
            else if (cid == 45 || cid == 44) extraWeakMask = 0xFF;
            else if (cid == 34 && targetM != null && relT >= 0 && getPower(targetM.powers, "artifact") == 0) {
                extraStrDelta[Math.min(4, relT)] -= (u ? 3 : 2);
            }
            // Enrage triggers on ANY Skill (independent of Disarm / Intimidate / Shockwave above)
            if (CARD_TYPES[cid] == CT_SKILL) {
                int relM = 0;
                for (int i = 0; i < d.monsters.size() && relM < 5; i++) {
                    MonsterData m = d.monsters.get(i);
                    if (m.alive && m.hp > 0) {
                        int enr = getPower(m.powers, "enrage");
                        if (enr > 0) extraStrDelta[relM] += enr;
                        relM++;
                    }
                }
            }

            int heal = 0;
            if (cid == 60) heal = attackDmg;
            else if (cid == 299) heal = u ? 3 : 2;
            else if (cid == 57 && attackKills > 0) heal = u ? 4 : 3;
            else if (cid == 322) heal = u ? 6 : 4;

            int aliveNonMinion = 0;
            boolean hasAliveBoss = false;
            boolean allNonMinionKilled = true;
            for (int r = 0; r < nLiving; r++) {
                if (!mIsMinion[r]) {
                    aliveNonMinion++;
                    if (!mKilled[r]) allNonMinionKilled = false;
                }
                if (mIsBoss[r]) hasAliveBoss = true;
            }
            boolean endsCombat = kills > 0 && (kills >= nLiving || (hasAliveBoss && aliveNonMinion > 0 && allNonMinionKilled));
            EndTurnOut postEot;
            if (endsCombat) {
                postEot = new EndTurnOut();
                postEot.survives = true;
                postEot.unblockedHpLoss = 0;
            } else {
                postEot = predictEndOfTurn(d, blk, killedMask, extraWeakMask, extraStrDelta, selfLoss, handIdx);
            }
            int threatRed = Math.max(0, baselineEot.unblockedHpLoss - postEot.unblockedHpLoss);
            boolean redundant = (cid == 66 && hasPower(d.playerPowers, "barricade"))
                || (cid == 68 && corruption)
                || (cid == 65 && getPower(d.playerPowers, "strength") <= 0);

            feats[0] = clamp((float) singleHit / 50.0f, 0.0f, 4.0f);
            feats[1] = clamp((float) hits / 5.0f, 0.0f, 3.0f);
            feats[2] = clamp((float) totalDmg / 100.0f, 0.0f, 4.0f);
            feats[3] = clamp((float) kills / 5.0f, 0.0f, 1.0f);
            feats[4] = clamp((float) blk / 50.0f, 0.0f, 3.0f);
            feats[5] = clamp((float) selfLoss / 50.0f, 0.0f, 2.0f);
            feats[6] = clamp((float) energyAfter / 10.0f, 0.0f, 2.0f);
            feats[7] = clamp((float) draw / 10.0f, 0.0f, 1.5f);
            feats[8] = clamp((float) exCnt / 10.0f, 0.0f, 1.5f);
            feats[9] = endsCombat ? 1.0f : 0.0f;
            feats[10] = clamp((float) postEot.unblockedHpLoss / 50.0f, 0.0f, 3.0f);
            feats[11] = postEot.survives ? 1.0f : 0.0f;
            feats[12] = clamp((float) threatRed / 50.0f, 0.0f, 3.0f);
            feats[13] = clamp((float) heal / 50.0f, 0.0f, 1.5f);
            feats[14] = redundant ? 1.0f : 0.0f;
            feats[15] = clamp((float) (spentE - gainedE) / 5.0f, -1.0f, 2.0f);
        }
        return feats;
    }

    private static int nthLivingMonsterIdx(CombatData d, int nth) {
        int seen = 0;
        for (int i = 0; i < d.monsters.size(); i++) {
            MonsterData m = d.monsters.get(i);
            if (m.alive && m.hp > 0) {
                if (seen == nth) return i;
                seen++;
            }
        }
        return -1;
    }

    private static List<Integer> computeValidCombatActions(CombatData d, boolean isBoss, boolean isSurrounded) {
        List<Integer> valid = new ArrayList<>();
        int livingCount = 0;
        for (int i = 0; i < d.monsters.size(); i++) {
            if (d.monsters.get(i).alive && d.monsters.get(i).hp > 0) livingCount++;
        }
        if (livingCount == 0) {
            valid.add(ACTION_END_TURN);
            return valid;
        }
        boolean hasNormality = false;
        boolean handHasNonAtk = false;
        int handAtkCount = 0;
        for (int i = 0; i < d.hand.size(); i++) {
            int cid = resolveCardIdx(d.hand.get(i).name);
            if (cid == 358) hasNormality = true;
            if (CARD_TYPES[cid] == CT_ATTACK) handAtkCount++;
            else handHasNonAtk = true;
        }
        int cardsPlayed = Math.max(0, getPower(d.playerPowers, "cardsplayedthisturn"));
        boolean cannotPlayCards = (hasRelic(d.relics, "VelvetChoker") && cardsPlayed >= 6)
            || (hasNormality && cardsPlayed >= 3);

        if (!cannotPlayCards) {
            boolean blueCandle = hasRelic(d.relics, "BlueCandle");
            boolean medKit = hasRelic(d.relics, "MedicalKit");
            boolean corruption = hasPower(d.playerPowers, "corruption");
            boolean entangled = hasPower(d.playerPowers, "entangled");
            boolean drawHasAtk = false;
            boolean drawHasSkill = false;
            for (int i = 0; i < d.drawPile.size(); i++) {
                int ct = CARD_TYPES[resolveCardIdx(d.drawPile.get(i).name)];
                if (ct == CT_ATTACK) drawHasAtk = true;
                else if (ct == CT_SKILL) drawHasSkill = true;
            }
            for (int h = 0; h < Math.min(10, d.hand.size()); h++) {
                CardData hc = d.hand.get(h);
                int cid = resolveCardIdx(hc.name);
                int ct = CARD_TYPES[cid];
                if (entangled && ct == CT_ATTACK) continue;
                if (ct == CT_CURSE && !blueCandle) continue;
                if (ct == CT_STATUS && cid != 349 && !medKit) continue;
                int effCost = cardEffectiveCostForPlay(d, hc, cid, corruption, blueCandle, medKit);
                if (effCost >= 0 && effCost > d.energy) continue;
                if (cid == 117 || cid == 119 || cid == 288 || cid == UNKNOWN_CARD_IDX) continue;
                if (cid == 14 && handHasNonAtk) continue;
                if (cid == 250 && handAtkCount != 1) continue;
                if (cid == 332 && !drawHasAtk) continue;
                if (cid == 331 && !drawHasSkill) continue;
                if (cid == 131 && !d.drawPile.isEmpty()) continue;

                if (cardTargetRequired(cid, hc.upgraded)) {
                    int lim = Math.min(4, livingCount);
                    for (int t = 0; t < lim; t++) valid.add(h * 4 + t);
                } else {
                    valid.add(40 + h);
                }
            }
        }

        int basePotSlots = d.ascensionLevel >= 11 ? 2 : 3;
        int maxSlots = Math.min(POTION_SLOTS, basePotSlots + (hasRelic(d.relics, "PotionBelt") ? 2 : 0));
        for (int slot = 0; slot < Math.min(maxSlots, d.potions.size()); slot++) {
            int potIdx = canonicalPotionIdx(d.potions.get(slot));
            if (potIdx < 0) continue;
            if (!potionCanUseInCombat(potIdx, isBoss, isSurrounded, d.hp, d.maxHp)) continue;
            if (potionRequiresTarget(potIdx)) {
                int lim = Math.min(4, livingCount);
                for (int t = 0; t < lim; t++) valid.add(POTION_ACTION_BASE + slot * 5 + t);
            } else {
                valid.add(POTION_ACTION_BASE + slot * 5 + 0);
                valid.add(POTION_ACTION_BASE + slot * 5 + 4);
            }
        }
        valid.add(ACTION_END_TURN);
        return valid;
    }

    private static float writeSortedCardPool(
        List<CardData> cards,
        boolean corruption,
        int[] outIds,
        float[][] outFeats
    ) {
        if (cards == null || cards.isEmpty()) return 0.0f;
        final int n = cards.size();
        int[][] items = new int[n][4]; // [cid, upgInt, effCost, cardType]
        for (int i = 0; i < n; i++) {
            CardData c = cards.get(i);
            int cid = resolveCardIdx(c.name);
            int cost = cardRawEffCostForPool(c, cid, corruption);
            items[i][0] = cid;
            items[i][1] = c.upgraded ? 1 : 0;
            items[i][2] = cost;
            items[i][3] = CARD_TYPES[cid];
        }
        Arrays.sort(items, new Comparator<int[]>() {
            @Override
            public int compare(int[] a, int[] b) {
                if (a[0] != b[0]) return Integer.compare(a[0], b[0]);
                if (a[1] != b[1]) return Integer.compare(a[1], b[1]);
                return Integer.compare(a[2], b[2]);
            }
        });
        int take = Math.min(POOL_CAP, n);
        for (int i = 0; i < take; i++) {
            outIds[i] = UNIFIED_CARD_BASE + items[i][0];
            outFeats[i][0] = items[i][1] != 0 ? 1.0f : 0.0f;
            outFeats[i][1] = clamp((float) Math.max(0, items[i][2]) / 5.0f, 0.0f, 2.0f);
            int ct = items[i][3];
            outFeats[i][2] = ct == CT_ATTACK ? 0.25f : (ct == CT_SKILL ? 0.50f : (ct == CT_POWER ? 0.75f : 1.0f));
            outFeats[i][3] = 1.0f;
        }
        return (float) n;
    }

    private static float relicLiveCounter(CombatData d, boolean inCombat, String relicName) {
        String norm = normalizeKey(relicName);
        Integer c = d.relicCounters.get(norm);
        if ("happyflower".equals(norm)) return (c == null ? 0 : c) / 3.0f;
        if ("incenseburner".equals(norm)) return (c == null ? 0 : c) / 6.0f;
        if ("pennib".equals(norm)) return (c == null ? 0 : c) / 10.0f;
        if ("nunchaku".equals(norm)) return (c == null ? 0 : c) / 10.0f;
        if ("inkbottle".equals(norm)) return (c == null ? 0 : c) / 10.0f;
        if ("sundial".equals(norm)) return (c == null ? 0 : c) / 3.0f;
        if ("girya".equals(norm)) return (c == null ? 0 : c) / 3.0f;
        if ("omamori".equals(norm)) return (c == null ? 0 : c) / 2.0f;
        if ("akabeko".equals(norm)) return 0.0f;
        if ("necronomicon".equals(norm)) return (inCombat && isNecronomiconActive(d)) ? 1.0f : 0.0f;
        return 0.0f;
    }

    private static float writeRelicPool(CombatData d, boolean inCombat, int[] outIds, float[][] outFeats) {
        if (d.relics.isEmpty()) return 0.0f;
        final int n = d.relics.size();
        int[] vids = new int[n];
        float[] cnts = new float[n];
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            vids[i] = canonicalRelicVocabId(d.relics.get(i));
            cnts[i] = relicLiveCounter(d, inCombat, d.relics.get(i));
            order[i] = i;
        }
        Arrays.sort(order, new Comparator<Integer>() {
            @Override
            public int compare(Integer a, Integer b) {
                return Integer.compare(vids[a], vids[b]);
            }
        });
        int take = Math.min(POOL_CAP, n);
        for (int i = 0; i < take; i++) {
            int oi = order[i];
            outIds[i] = vids[oi];
            outFeats[i][0] = cnts[oi];
            outFeats[i][3] = 1.0f;
        }
        return (float) n;
    }

    private static float computeFloorsToBoss(CombatData d) {
        if (d.floorsToBoss != null) return d.floorsToBoss;
        if (d.floor > 0) {
            int act = d.act > 0 ? d.act : (d.floor <= 16 ? 1 : (d.floor <= 33 ? 2 : (d.floor <= 50 ? 3 : 4)));
            int abf = act == 1 ? 16 : (act == 2 ? 33 : (act == 3 ? 50 : 55));
            return clamp((float) (abf - d.floor) / 16.0f, 0.0f, 1.0f);
        }
        return 0.0f;
    }

    private static boolean computeIsHardOrBoss(CombatData d) {
        if (d.isHardOrBoss != null) return d.isHardOrBoss;
        if (d.floor == 16 || d.floor == 33 || d.floor == 50 || d.floor == 56) return true;
        for (int i = 0; i < d.monsters.size(); i++) {
            String n = normalizeKey(d.monsters.get(i).name);
            if (n.contains("gremlinnob") || n.contains("lagavulin") || n.contains("sentry")
                || n.contains("bookofstabbing") || n.contains("gremlinleader")
                || n.contains("taskmaster") || n.contains("slaverboss")
                || n.contains("gianthead") || n.contains("nemesis") || n.contains("reptomancer")
                || (n.contains("guardian") && !n.contains("spheric"))
                || n.contains("hexaghost") || n.contains("slimeboss")
                || n.contains("champ") || n.contains("automaton") || n.contains("collector")
                || n.contains("timeeater") || n.contains("awakened")
                || n.contains("donu") || n.contains("deca") || n.contains("heart")) {
                return true;
            }
        }
        return false;
    }

    public static UnifiedFrame encodeCombatFromData(CombatData d, int mode) {
        UnifiedFrame f = new UnifiedFrame();
        f.mode = mode;
        f.decisionType = DEC_COMBAT;

        int maxHp = Math.max(1, d.maxHp);
        int actVal = d.hasRunCtx ? d.act : 1;
        int floorVal = d.hasRunCtx ? d.floor : 0;
        int goldVal = d.hasRunCtx ? d.gold : 0;
        float floorsToBoss = computeFloorsToBoss(d);
        boolean hardOrBoss = computeIsHardOrBoss(d);
        int turn = Math.max(1, d.turn);

        // Slot 0: GLOBAL
        f.tokInts[0][0] = KIND_GLOBAL;
        f.tokInts[0][1] = d.hasRunCtx ? canonicalBossIdx(d.bossName) : (UNIFIED_BOSS_BASE + 10);
        float[] gf = f.tokFeats[0];
        gf[0] = (float) d.hp / (float) maxHp;
        gf[1] = (float) d.hp / 120.0f;
        gf[2] = (float) maxHp / 120.0f;
        gf[3] = (float) d.energy / 5.0f;
        gf[4] = (float) Math.max(1, d.maxEnergy) / 5.0f;
        gf[5] = (float) Math.max(0, d.block) / 100.0f;
        gf[6] = (float) getPower(d.playerPowers, "strength") / 20.0f;
        gf[7] = (float) getPower(d.playerPowers, "dexterity") / 20.0f;
        gf[8] = (float) getPower(d.playerPowers, "vulnerable") / 5.0f;
        gf[9] = (float) getPower(d.playerPowers, "weak", "weakened") / 5.0f;
        gf[10] = (float) getPower(d.playerPowers, "frail") / 5.0f;
        gf[11] = hasPower(d.playerPowers, "barricade") ? 1.0f : 0.0f;
        gf[12] = (float) getPower(d.playerPowers, "demonform") / 5.0f;
        gf[13] = (float) getPower(d.playerPowers, "feelnopain", "feel nopain") / 5.0f;
        gf[14] = (float) getPower(d.playerPowers, "darkembrace") / 3.0f;
        gf[15] = hasPower(d.playerPowers, "corruption") ? 1.0f : 0.0f;
        gf[16] = (float) getPower(d.playerPowers, "intangible", "intangibleplayer") / 3.0f;
        gf[17] = clamp((float) getPower(d.playerPowers, "artifact") / 5.0f, 0.0f, 2.0f);
        gf[18] = clamp((float) getPower(d.playerPowers, "buffer") / 3.0f, 0.0f, 2.0f);
        gf[19] = clamp((float) getPower(d.playerPowers, "thorns") / 10.0f, 0.0f, 2.0f);
        gf[20] = clamp((float) getPower(d.playerPowers, "metallicize") / 10.0f, 0.0f, 2.0f);
        gf[21] = clamp((float) getPower(d.playerPowers, "platedarmor") / 10.0f, 0.0f, 2.0f);
        gf[22] = hasPower(d.playerPowers, "entangled") ? 1.0f : 0.0f;
        gf[23] = hardOrBoss ? 1.0f : 0.0f;
        gf[24] = floorsToBoss;
        gf[25] = (float) actVal / 4.0f;
        gf[26] = (float) floorVal / 55.0f;
        gf[27] = (float) goldVal / 500.0f;
        gf[28] = (float) turn / 20.0f;
        int twCount = 0;
        for (int i = 0; i < d.monsters.size(); i++) {
            int tw = getPower(d.monsters.get(i).powers, "timewarp");
            if (tw != 0) twCount = tw;
        }
        gf[29] = (float) twCount / 12.0f;
        gf[30] = (float) Math.max(0, getPower(d.playerPowers, "cardsplayedthisturn")) / 10.0f;
        int keyCnt = (d.rubyKey ? 1 : 0) + (d.emeraldKey ? 1 : 0) + (d.sapphireKey ? 1 : 0);
        gf[31] = (float) keyCnt / 3.0f;

        // Slot 1: PLAYER_PREVIEW
        boolean hideIntents = hasRelic(d.relics, "RunicDome");
        EndTurnOut eot = predictEndOfTurn(d, 0, 0, 0, new int[5], 0, -1);
        int eotInc = hideIntents ? 0 : eot.incomingDmg;
        int eotLoss = hideIntents ? 0 : eot.unblockedHpLoss;
        f.tokInts[1][0] = KIND_PLAYER_PREVIEW;
        float[] pf = f.tokFeats[1];
        pf[0] = clamp((float) eotInc / (float) maxHp, 0.0f, 2.0f);
        pf[1] = clamp((float) eotLoss / (float) maxHp, 0.0f, 2.0f);
        pf[2] = (!hideIntents && !eot.survives) ? 1.0f : 0.0f;
        pf[3] = eotInc > 0 ? clamp((float) Math.max(0, d.block) / (float) eotInc, 0.0f, 1.5f) : 0.0f;
        pf[4] = clamp((float) eot.endBlock / 50.0f, 0.0f, 2.0f);
        pf[5] = clamp((float) eot.eotSelfDmg / 20.0f, 0.0f, 2.0f);
        pf[6] = (float) d.drawPile.size() / 30.0f;
        pf[7] = (float) d.discardPile.size() / 30.0f;
        pf[8] = (float) d.exhaustPile.size() / 20.0f;
        pf[9] = (float) d.hand.size() / 10.0f;
        int painCount = 0;
        for (int i = 0; i < d.hand.size(); i++) {
            if (resolveCardIdx(d.hand.get(i).name) == 359) painCount++;
        }
        pf[10] = (float) painCount / 3.0f;
        pf[11] = hasPower(d.playerPowers, "nodraw", "no draw") ? 1.0f : 0.0f;
        pf[12] = (float) getPower(d.playerPowers, "juggernaut") / 10.0f;
        pf[13] = (float) getPower(d.playerPowers, "combust") / 10.0f;
        pf[14] = (float) getPower(d.playerPowers, "rupture") / 5.0f;
        pf[15] = (float) getPower(d.playerPowers, "doubletap") / 3.0f;
        pf[16] = clamp((float) d.ascensionLevel / 20.0f, 0.0f, 1.0f);

        // Slots 2..11: HAND (max 10 cards)
        boolean corruption = hasPower(d.playerPowers, "corruption");
        int firstAliveIdx = nthLivingMonsterIdx(d, 0);
        MonsterData firstAliveM = firstAliveIdx >= 0 ? d.monsters.get(firstAliveIdx) : null;
        for (int hi = 0; hi < Math.min(10, d.hand.size()); hi++) {
            CardData hc = d.hand.get(hi);
            int cid = resolveCardIdx(hc.name);
            int slot = 2 + hi;
            int effCost = Math.max(0, cardRawEffCostForPool(hc, cid, corruption));
            if (!corruption || CARD_TYPES[cid] != CT_SKILL) {
                if (hc.costOverride == null && cid == 32) {
                    effCost = Math.max(0, cardBaseCost(cid, hc.upgraded) - hpLostCount(d));
                }
            }
            f.tokInts[slot][0] = KIND_HAND_CARD;
            f.tokInts[slot][1] = UNIFIED_CARD_BASE + cid;
            f.tokInts[slot][2] = hi;
            f.tokInts[slot][3] = hc.upgraded ? 1 : 0;
            float[] cf = f.tokFeats[slot];
            cf[0] = (float) effCost / 5.0f;
            cf[1] = hc.upgraded ? 1.0f : 0.0f;
            cf[2] = CARD_TYPES[cid] == CT_ATTACK ? 1.0f : 0.0f;
            cf[3] = CARD_TYPES[cid] == CT_SKILL ? 1.0f : 0.0f;
            cf[4] = CARD_TYPES[cid] == CT_POWER ? 1.0f : 0.0f;
            cf[5] = (CARD_TYPES[cid] == CT_CURSE || CARD_TYPES[cid] == CT_STATUS) ? 1.0f : 0.0f;
            cf[6] = cardEthereal(cid, hc.upgraded) ? 1.0f : 0.0f;
            cf[7] = cardExhausts(cid, hc.upgraded) ? 1.0f : 0.0f;
            cf[8] = cardHasDraw(cid) ? 1.0f : 0.0f;
            cf[9] = 1.0f;
            int[] pv = calcCardDamagePreview(d, hc, cid, firstAliveM);
            cf[10] = clamp((float) pv[0] / 50.0f, 0.0f, 3.0f);
            cf[11] = clamp((float) pv[1] / 5.0f, 0.0f, 2.0f);
            cf[12] = clamp((float) calcCardBlockPreview(d, cid, hc.upgraded) / 50.0f, 0.0f, 3.0f);
            cf[13] = (float) Math.min(Math.max(hc.timesUpgraded, hc.upgraded ? 1 : 0), 10) / 10.0f;
        }

        // Slots 12..16: MONSTERS + Knapsack DP + Next-move probs
        float[] knapDmg = new float[5];
        boolean[] knapLethal = new boolean[5];
        computeMonsterKnapsack(d, knapDmg, knapLethal);

        int relM = 0;
        int totalLiving = 0;
        boolean hasBoss = false;
        boolean hasShieldSpear = false;
        for (int i = 0; i < d.monsters.size(); i++) {
            MonsterData m = d.monsters.get(i);
            if (m.alive && m.hp > 0) totalLiving++;
            if (isMonsterBossName(m.name)) hasBoss = true;
            if ("SpireShield".equals(m.name) || "SpireSpear".equals(m.name)) hasShieldSpear = true;
        }
        int pfIdx = d.playerFacing >= 0 ? d.playerFacing : 1;
        float[] nxtBuf = new float[4];
        List<int[]> livingList = new ArrayList<>();
        for (int mIdx = 0; mIdx < d.monsters.size() && relM < 5; mIdx++) {
            MonsterData m = d.monsters.get(mIdx);
            if (!m.alive || m.hp <= 0) continue;
            int slot = 12 + relM;
            livingList.add(new int[] {mIdx, relM});
            int monId = getMonsterIdByName(m.name);
            boolean mBoss = isMonsterBossName(m.name);
            boolean mElite = isMonsterEliteName(m.name);
            f.tokInts[slot][0] = KIND_MONSTER;
            f.tokInts[slot][1] = UNIFIED_MONSTER_BASE + monId;
            f.tokInts[slot][2] = relM;
            f.tokInts[slot][3] = mBoss ? 2 : (mElite ? 1 : 0);

            int mMaxHp = Math.max(1, m.maxHp);
            int mStr = getPower(m.powers, "strength");
            float[] mf = f.tokFeats[slot];
            mf[0] = (float) m.hp / (float) mMaxHp;
            mf[1] = (float) Math.log1p((double) Math.max(0, m.hp)) / 7.0f;
            mf[2] = (float) Math.max(0, m.block) / 50.0f;
            mf[3] = (float) mStr / 20.0f;
            mf[4] = (float) getPower(m.powers, "vulnerable") / 5.0f;
            mf[5] = (float) getPower(m.powers, "weak", "weakened") / 5.0f;
            mf[6] = (float) getPower(m.powers, "poison") / 20.0f;
            mf[7] = (float) getPower(m.powers, "artifact") / 5.0f;
            mf[8] = (float) Math.max(getPower(m.powers, "thorns"), getPower(m.powers, "sharphide")) / 10.0f;
            mf[9] = (float) getPower(m.powers, "metallicize") / 10.0f;
            mf[10] = (float) getPower(m.powers, "platedarmor") / 20.0f;
            mf[11] = (float) getPower(m.powers, "ritual") / 5.0f;
            mf[12] = (float) getPower(m.powers, "intangible") / 3.0f;
            if (hasPower(m.powers, "invincible") || m.name.toLowerCase(Locale.ROOT).contains("heart")) {
                int invMax = d.ascensionLevel >= 19 ? 200 : 300;
                int invAmt = hasPower(m.powers, "invincible") ? getPower(m.powers, "invincible") : invMax;
                mf[13] = (float) invAmt / (float) invMax;
            }
            mf[14] = (float) getPower(m.powers, "flight") / 4.0f;
            mf[15] = hasPower(m.powers, "curiosity") ? 1.0f : 0.0f;
            int enr = getPower(m.powers, "enrage");
            mf[16] = enr > 0 ? (float) enr / 5.0f : 0.0f;
            mf[17] = hasPower(m.powers, "timewarp") ? ((float) twCount / 12.0f) : 0.0f;
            mf[18] = hasPower(m.powers, "barricade") ? 1.0f : 0.0f;
            mf[19] = 1.0f;

            if (!hideIntents) {
                String iu = m.intent == null ? "" : m.intent.toUpperCase(Locale.ROOT);
                boolean isAtk = isAttackIntent(iu);
                int idmg = isAtk ? Math.max(0, m.intentDamage + mStr) : 0;
                if (totalLiving > 1 && ("SpireShield".equals(m.name) || "SpireSpear".equals(m.name)) && mIdx != pfIdx) {
                    idmg = idmg + idmg / 2;
                }
                mf[20] = (float) idmg / 50.0f;
                mf[21] = idmg > 0 ? ((float) m.intentHits / 5.0f) : 0.0f;
                mf[22] = idmg > 0 ? 1.0f : 0.0f;
                mf[23] = ("BUFF".equals(iu) || "DEFEND_BUFF".equals(iu) || "ATTACK_BUFF".equals(iu)) ? 1.0f : 0.0f;
                mf[24] = ("DEBUFF".equals(iu) || "STRONG_DEBUFF".equals(iu) || "DEFEND_DEBUFF".equals(iu) || "ATTACK_DEBUFF".equals(iu)) ? 1.0f : 0.0f;
                mf[25] = (float) m.intentBlock / 30.0f;
            }

            mf[26] = clamp(knapDmg[relM] / 100.0f, 0.0f, 3.0f);
            mf[27] = knapLethal[relM] ? 1.0f : 0.0f;
            monsterNextMoveProbs(m, turn, hideIntents, nxtBuf);
            mf[28] = nxtBuf[0];
            mf[29] = nxtBuf[1];
            mf[30] = nxtBuf[2];
            mf[31] = nxtBuf[3];
            relM++;
        }
        encodePowersAndMoves(d, hideIntents, livingList, totalLiving, f);

        // Slots 17..21: POTIONS
        boolean isSurrounded = totalLiving > 1 && hasShieldSpear;
        for (int sp = 0; sp < Math.min(POTION_SLOTS, d.potions.size()); sp++) {
            int potIdx = canonicalPotionIdx(d.potions.get(sp));
            if (potIdx < 0) continue;
            int coreI = 17 + sp;
            f.tokInts[coreI][0] = KIND_POTION;
            f.tokInts[coreI][1] = UNIFIED_POTION_BASE + potIdx;
            f.tokInts[coreI][2] = sp;
            f.tokInts[coreI][3] = 0;
            f.tokFeats[coreI][0] = POTION_ENCODED_VALS[potIdx];
            f.tokFeats[coreI][1] = potionCanUseInCombat(potIdx, hasBoss, isSurrounded, d.hp, maxHp) ? 1.0f : 0.0f;
            f.tokFeats[coreI][2] = potionRequiresTarget(potIdx) ? 1.0f : 0.0f;
            f.tokFeats[coreI][3] = 1.0f;
        }

        // Slots 22..28: ROUTE_SUMMARY if present
        if (d.hasRunCtx && !d.routeAheadFeats.isEmpty()) {
            for (int k = 0; k < Math.min(7, d.routeAheadFeats.size()); k++) {
                int slot = 22 + k;
                int rt = k < d.routeAheadRoomTypes.size() ? d.routeAheadRoomTypes.get(k) : RT_MONSTER;
                boolean fl = k < d.routeAheadFlame.size() && d.routeAheadFlame.get(k);
                f.tokInts[slot][0] = KIND_ROUTE_SUMMARY;
                f.tokInts[slot][1] = UNIFIED_ROOM_BASE + rt;
                f.tokInts[slot][2] = k;
                f.tokInts[slot][3] = fl ? 1 : 0;
                float[] r20 = d.routeAheadFeats.get(k);
                System.arraycopy(r20, 0, f.tokFeats[slot], 0, Math.min(20, r20.length));
                f.tokFeats[slot][20] = fl ? 1.0f : 0.0f;
                f.tokFeats[slot][23] = 1.0f;
            }
        }

        // Pools 0..4 (sorted / order-blind)
        f.poolCounts[0] = writeSortedCardPool(d.drawPile, corruption, f.poolIds[0], f.poolFeats[0]);
        f.poolCounts[1] = writeSortedCardPool(d.discardPile, corruption, f.poolIds[1], f.poolFeats[1]);
        f.poolCounts[2] = writeSortedCardPool(d.exhaustPile, corruption, f.poolIds[2], f.poolFeats[2]);
        if (d.hasRunCtx) {
            f.poolCounts[3] = writeSortedCardPool(d.masterDeck, false, f.poolIds[3], f.poolFeats[3]);
        }
        f.poolCounts[4] = writeRelicPool(d, true, f.poolIds[4], f.poolFeats[4]);

        // Candidates 0..75
        List<Integer> valid = computeValidCombatActions(d, hasBoss, isSurrounded);
        for (int vi = 0; vi < valid.size(); vi++) {
            int a = valid.get(vi);
            if (a < 0 || a >= N_CANDS) continue;
            f.candMask[a] = 1.0f;
            f.candFeats[a] = previewCombatCandidate(d, a, eot);
            if (a < 40) {
                int h = a / 4;
                int t = a % 4;
                int cid = h < d.hand.size() ? (UNIFIED_CARD_BASE + resolveCardIdx(d.hand.get(h).name)) : 0;
                f.candRefs[a][0] = a; f.candRefs[a][1] = 2 + h; f.candRefs[a][2] = 12 + t; f.candRefs[a][3] = cid;
            } else if (a < 50) {
                int h = a - 40;
                int cid = h < d.hand.size() ? (UNIFIED_CARD_BASE + resolveCardIdx(d.hand.get(h).name)) : 0;
                f.candRefs[a][0] = a; f.candRefs[a][1] = 2 + h; f.candRefs[a][2] = -1; f.candRefs[a][3] = cid;
            } else if (a < ACTION_END_TURN) {
                int ps = (a - POTION_ACTION_BASE) / 5;
                int pt = (a - POTION_ACTION_BASE) % 5;
                int potIdx = ps < d.potions.size() ? canonicalPotionIdx(d.potions.get(ps)) : -1;
                int pid = potIdx >= 0 ? (UNIFIED_POTION_BASE + potIdx) : 0;
                int mRef = (pt < 4 && potionRequiresTarget(potIdx)) ? (12 + pt) : -1;
                f.candRefs[a][0] = a; f.candRefs[a][1] = 17 + ps; f.candRefs[a][2] = mRef; f.candRefs[a][3] = pid;
            } else {
                f.candRefs[a][0] = a; f.candRefs[a][1] = 1; f.candRefs[a][2] = -1; f.candRefs[a][3] = UNIFIED_ACTION_BASE;
            }
        }
        return f;
    }

    // =========================================================================
    // Reverse Topological Route Summary DP (exact port of map.rs)
    // =========================================================================

    private static final class RouteSummary {
        float paths = 0.0f;
        final int[] minCnt = new int[5];
        final int[] maxCnt = new int[5];
        final int[] restByElite = new int[] {0, -1, -1, -1};
        final int[] covered = new int[2];
        final int[] allCovered = new int[2];
        int toRest = -1;
        int toShop = -1;
        int elitesToRest = 0;
        int fightsToRest = 0;
    }

    private static int routeKind(int rt) {
        if (rt == RT_MONSTER) return 0;
        if (rt == RT_ELITE) return 1;
        if (rt == RT_EVENT) return 2;
        if (rt == RT_SHOP) return 3;
        if (rt == RT_REST) return 4;
        return -1;
    }

    public static float[][] computeRouteSummaryDP(
        int width,
        int height,
        int[] roomTypes,
        int[][] edges,
        int[] queryNodes,
        boolean fireSinceElite
    ) {
        final int n = roomTypes.length;
        final int[] ys = new int[n];
        @SuppressWarnings("unchecked")
        final List<Integer>[] children = new List[n];
        for (int idx = 0; idx < n; idx++) {
            children[idx] = new ArrayList<>();
            int rt = roomTypes[idx];
            ys[idx] = (rt == RT_BOSS && idx >= width * height) ? height : (idx / Math.max(1, width));
        }
        if (edges != null) {
            for (int i = 0; i < edges.length; i++) {
                int u = edges[i][0];
                int v = edges[i][1];
                if (u >= 0 && u < n && v >= 0 && v < n && !children[u].contains(v)) {
                    children[u].add(v);
                }
            }
        }
        int bossIdx = Math.max(0, n - 1);
        for (int idx = n - 1; idx >= 0; idx--) {
            if (roomTypes[idx] == RT_BOSS) { bossIdx = idx; break; }
        }

        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, new Comparator<Integer>() {
            @Override
            public int compare(Integer a, Integer b) {
                int cy = Integer.compare(ys[b], ys[a]);
                return cy != 0 ? cy : Integer.compare(b, a);
            }
        });

        RouteSummary[] memo = new RouteSummary[n];
        for (int oi = 0; oi < n; oi++) {
            int idx = order[oi];
            RouteSummary r = new RouteSummary();
            int rt = roomTypes[idx];
            if (idx == bossIdx || rt == RT_BOSS || children[idx].isEmpty()) {
                r.paths = 1.0f;
                if (idx != bossIdx && rt != RT_BOSS) {
                    int own = routeKind(rt);
                    if (own >= 0) {
                        r.minCnt[own] = 1;
                        r.maxCnt[own] = 1;
                        if (own == 4) r.toRest = 1;
                        if (own == 3) r.toShop = 1;
                    }
                }
                memo[idx] = r;
                continue;
            }

            List<Integer> vc = children[idx];
            int[] tab = new int[] {-1, -1, -1, -1};
            for (int ci = 0; ci < vc.size(); ci++) {
                RouteSummary c = memo[vc.get(ci)];
                r.paths += c.paths;
                for (int k = 0; k < 5; k++) {
                    if (ci == 0) {
                        r.minCnt[k] = c.minCnt[k];
                        r.maxCnt[k] = c.maxCnt[k];
                    } else {
                        r.minCnt[k] = Math.min(r.minCnt[k], c.minCnt[k]);
                        r.maxCnt[k] = Math.max(r.maxCnt[k], c.maxCnt[k]);
                    }
                }
                for (int e = 0; e < 4; e++) {
                    tab[e] = Math.max(tab[e], c.restByElite[e]);
                }
            }

            int own = routeKind(rt);
            boolean isElite = (own == 1);
            boolean isRest = (own == 4);

            for (int f = 0; f < 2; f++) {
                int fin = isRest ? 1 : (isElite ? 0 : f);
                int cov = -1;
                int all = -1;
                for (int ci = 0; ci < vc.size(); ci++) {
                    RouteSummary c = memo[vc.get(ci)];
                    cov = Math.max(cov, c.covered[fin]);
                    all = Math.max(all, c.allCovered[fin]);
                }
                r.covered[f] = (cov < 0 ? 0 : cov) + ((isElite && f == 1) ? 1 : 0);
                r.allCovered[f] = ((isElite && f == 0) || all < 0) ? -1 : (all + (isElite ? 1 : 0));
            }

            if (own >= 0) {
                r.minCnt[own] += 1;
                r.maxCnt[own] += 1;
            }

            if (isRest) {
                r.toRest = 1;
            } else {
                int best = -1;
                for (int ci = 0; ci < vc.size(); ci++) {
                    int v = memo[vc.get(ci)].toRest;
                    if (v >= 0 && (best < 0 || v < best)) best = v;
                }
                r.toRest = best < 0 ? -1 : best + 1;
            }

            if (own == 3) {
                r.toShop = 1;
            } else {
                int best = -1;
                for (int ci = 0; ci < vc.size(); ci++) {
                    int v = memo[vc.get(ci)].toShop;
                    if (v >= 0 && (best < 0 || v < best)) best = v;
                }
                r.toShop = best < 0 ? -1 : best + 1;
            }

            if (isRest) {
                r.elitesToRest = 0;
                r.fightsToRest = 0;
            } else {
                int minEl = Integer.MAX_VALUE;
                int minFg = Integer.MAX_VALUE;
                for (int ci = 0; ci < vc.size(); ci++) {
                    RouteSummary c = memo[vc.get(ci)];
                    if (c.elitesToRest < minEl) minEl = c.elitesToRest;
                    if (c.fightsToRest < minFg) minFg = c.fightsToRest;
                }
                r.elitesToRest = (minEl == Integer.MAX_VALUE ? 0 : minEl) + (isElite ? 1 : 0);
                r.fightsToRest = (minFg == Integer.MAX_VALUE ? 0 : minFg) + ((own == 0 || own == 1) ? 1 : 0);
            }

            Arrays.fill(r.restByElite, -1);
            for (int e = 0; e < 4; e++) {
                if (tab[e] < 0) continue;
                int ne = isElite ? Math.min(3, e + 1) : e;
                int nr = tab[e] + (isRest ? 1 : 0);
                r.restByElite[ne] = Math.max(r.restByElite[ne], nr);
            }
            memo[idx] = r;
        }

        int fire = fireSinceElite ? 1 : 0;
        float[][] out = new float[queryNodes.length][20];
        for (int q = 0; q < queryNodes.length; q++) {
            int qid = queryNodes[q];
            if (qid < 0 || qid >= n) continue;
            RouteSummary r = memo[qid];
            out[q][0] = (float) Math.max(0, height - ys[qid]) / 15.0f;
            out[q][1] = (float) (Math.log(Math.max(0.0f, r.paths) + 1.0f) / Math.log(2.0)) / 10.0f;
            for (int k = 0; k < 5; k++) out[q][2 + k] = (float) r.maxCnt[k] / 10.0f;
            out[q][7] = (float) r.minCnt[0] / 10.0f;
            out[q][8] = (float) r.minCnt[1] / 10.0f;
            out[q][9] = (float) r.minCnt[4] / 10.0f;
            out[q][10] = (float) Math.max(0, r.covered[fire]) / 5.0f;
            out[q][11] = r.allCovered[fire] < 0 ? -0.2f : ((float) r.allCovered[fire] / 5.0f);
            for (int e = 0; e < 4; e++) {
                out[q][12 + e] = r.restByElite[e] < 0 ? -0.2f : ((float) r.restByElite[e] / 5.0f);
            }
            out[q][16] = r.toRest < 0 ? -0.1f : ((float) r.toRest / 15.0f);
            out[q][17] = r.toShop < 0 ? -0.1f : ((float) r.toShop / 15.0f);
            out[q][18] = (float) r.elitesToRest / 5.0f;
            out[q][19] = (float) r.fightsToRest / 10.0f;
        }
        return out;
    }

    /** Unpack one 16396-byte little-endian public UnifiedFrame emitted by Rust JNI IS-Tree leaves. */
    public static UnifiedFrame readWireFrame(ByteBuffer buf) {
        buf.order(ByteOrder.LITTLE_ENDIAN);
        UnifiedFrame f = new UnifiedFrame();
        for (int i = 0; i < N_CORE; i++) {
            for (int j = 0; j < 4; j++) f.tokInts[i][j] = buf.getInt();
        }
        for (int i = 0; i < N_CORE; i++) {
            for (int j = 0; j < TOK_FEAT_DIM; j++) f.tokFeats[i][j] = buf.getFloat();
        }
        for (int p = 0; p < N_POOLS; p++) {
            for (int c = 0; c < POOL_CAP; c++) f.poolIds[p][c] = buf.getInt();
        }
        for (int p = 0; p < N_POOLS; p++) {
            for (int c = 0; c < POOL_CAP; c++) {
                for (int j = 0; j < POOL_FEAT_DIM; j++) f.poolFeats[p][c][j] = buf.getFloat();
            }
        }
        for (int p = 0; p < N_POOLS; p++) f.poolCounts[p] = buf.getFloat();
        for (int a = 0; a < N_CANDS; a++) {
            for (int j = 0; j < 4; j++) f.candRefs[a][j] = buf.getInt();
        }
        for (int a = 0; a < N_CANDS; a++) {
            for (int j = 0; j < CAND_FEAT_DIM; j++) f.candFeats[a][j] = buf.getFloat();
        }
        for (int a = 0; a < N_CANDS; a++) f.candMask[a] = buf.getFloat();
        f.mode = buf.getInt();
        f.decisionType = buf.getInt();
        for (int i = 0; i < PW_CAP; i++) {
            f.pwInts[i][0] = buf.getInt();
            f.pwInts[i][1] = buf.getInt();
        }
        for (int i = 0; i < PW_CAP; i++) {
            for (int k = 0; k < PW_FEAT_DIM; k++) f.pwFeats[i][k] = buf.getFloat();
        }
        for (int i = 0; i < MV_CAP; i++) {
            f.mvInts[i][0] = buf.getInt();
            f.mvInts[i][1] = buf.getInt();
        }
        for (int i = 0; i < MV_CAP; i++) {
            for (int k = 0; k < MV_FEAT_DIM; k++) f.mvFeats[i][k] = buf.getFloat();
        }
        return f;
    }

    // =========================================================================
    // Live Slay the Spire adapters
    // =========================================================================

    private static CombatData buildLiveCombatData(AbstractPlayer p) {
        CombatData d = new CombatData();
        d.hp = p.currentHealth;
        d.maxHp = Math.max(1, p.maxHealth);
        d.block = p.currentBlock;
        d.energy = com.megacrit.cardcrawl.ui.panels.EnergyPanel.getCurrentEnergy();
        d.maxEnergy = p.energy != null ? p.energy.energyMaster : 3;
        d.turn = AbstractDungeon.actionManager != null ? Math.max(1, AbstractDungeon.actionManager.turn) : 1;
        d.act = AbstractDungeon.actNum;
        d.floor = AbstractDungeon.floorNum;
        d.gold = p.gold;
        d.ascensionLevel = AbstractDungeon.ascensionLevel;
        d.bossName = AbstractDungeon.bossKey == null ? "" : AbstractDungeon.bossKey;
        d.hasRunCtx = true;
        d.rubyKey = com.megacrit.cardcrawl.core.Settings.hasRubyKey;
        d.emeraldKey = com.megacrit.cardcrawl.core.Settings.hasEmeraldKey;
        d.sapphireKey = com.megacrit.cardcrawl.core.Settings.hasSapphireKey;

        if (p.powers != null) {
            for (AbstractPower pw : p.powers) {
                if (pw != null && pw.ID != null) d.playerPowers.put(pw.ID, pw.amount);
            }
        }
        if (p.stance != null && p.stance.ID != null
            && !"Neutral".equals(p.stance.ID) && !"None".equals(p.stance.ID)) {
            d.playerPowers.put(p.stance.ID, 1);
        }
        int cardsPlayed = (AbstractDungeon.actionManager != null && AbstractDungeon.actionManager.cardsPlayedThisTurn != null)
            ? AbstractDungeon.actionManager.cardsPlayedThisTurn.size() : 0;
        d.playerPowers.put("cardsplayedthisturn", cardsPlayed);
        d.playerPowers.put("timesdamaged", p.damagedThisCombat);

        if (p.potions != null) {
            for (AbstractPotion pot : p.potions) {
                d.potions.add((pot == null || pot instanceof PotionSlot) ? "" : (pot.ID != null ? pot.ID : ""));
            }
        }
        if (p.relics != null) {
            for (AbstractRelic r : p.relics) {
                if (r != null && r.relicId != null) {
                    d.relics.add(r.relicId);
                    d.relicCounters.put(normalizeKey(r.relicId), r.counter);
                }
            }
        }
        if (p.hand != null && p.hand.group != null) {
            for (AbstractCard c : p.hand.group) d.hand.add(new CardData(c.cardID, c.upgraded, c.freeToPlayOnce ? 0 : c.costForTurn, c.misc, c.timesUpgraded));
        }
        if (p.drawPile != null && p.drawPile.group != null) {
            for (AbstractCard c : p.drawPile.group) d.drawPile.add(new CardData(c.cardID, c.upgraded, c.freeToPlayOnce ? 0 : c.costForTurn, c.misc, c.timesUpgraded));
        }
        if (p.discardPile != null && p.discardPile.group != null) {
            for (AbstractCard c : p.discardPile.group) d.discardPile.add(new CardData(c.cardID, c.upgraded, c.freeToPlayOnce ? 0 : c.costForTurn, c.misc, c.timesUpgraded));
        }
        if (p.exhaustPile != null && p.exhaustPile.group != null) {
            for (AbstractCard c : p.exhaustPile.group) d.exhaustPile.add(new CardData(c.cardID, c.upgraded, c.freeToPlayOnce ? 0 : c.costForTurn, c.misc, c.timesUpgraded));
        }
        if (p.masterDeck != null && p.masterDeck.group != null) {
            for (AbstractCard c : p.masterDeck.group) d.masterDeck.add(new CardData(c.cardID, c.upgraded, null, c.misc, c.timesUpgraded));
        }
        boolean liveHideIntents = hasRelic(d.relics, "RunicDome");
        if (AbstractDungeon.getMonsters() != null && AbstractDungeon.getMonsters().monsters != null) {
            for (AbstractMonster m : AbstractDungeon.getMonsters().monsters) {
                if (m == null) continue;
                MonsterData md = new MonsterData();
                md.name = m.id != null ? m.id : (m.name != null ? m.name : "");
                md.hp = m.currentHealth;
                md.maxHp = m.maxHealth;
                md.block = m.currentBlock;
                md.alive = !m.isDeadOrEscaped() && m.currentHealth > 0;
                md.intent = m.intent != null ? m.intent.name() : "UNKNOWN";
                md.intentDamage = Math.max(0, m.getIntentBaseDmg());
                md.intentHits = StateEncoder.intentHits(m);
                if (m.moveHistory != null && !m.moveHistory.isEmpty()) {
                    int visSize = m.moveHistory.size();
                    if (liveHideIntents && m.nextMove != -1) {
                        Byte tail = m.moveHistory.get(visSize - 1);
                        if (tail != null && tail.byteValue() == m.nextMove) {
                            visSize = visSize - 1;
                        }
                    }
                    if (visSize >= 1) {
                        Byte b1 = m.moveHistory.get(visSize - 1);
                        if (b1 != null) md.lastMove = b1.byteValue() & 0xFF;
                    }
                    if (visSize >= 2) {
                        Byte b2 = m.moveHistory.get(visSize - 2);
                        if (b2 != null) md.secondLastMove = b2.byteValue() & 0xFF;
                    }
                }
                if (m.powers != null) {
                    for (AbstractPower mp : m.powers) {
                        if (mp != null && mp.ID != null) md.powers.put(mp.ID, mp.amount);
                    }
                }
                d.monsters.add(md);
            }
        }
        return d;
    }

    static boolean computeVisitedRestSinceElite(List<String> pathTaken) {
        if (pathTaken == null || pathTaken.isEmpty()) return false;
        for (int i = pathTaken.size() - 1; i >= 0; i--) {
            String sym = pathTaken.get(i);
            if (sym == null) continue;
            if ("R".equals(sym)) return true;
            if ("E".equals(sym) || "B".equals(sym) || "BOSS".equalsIgnoreCase(sym)) return false;
        }
        return false;
    }

    /**
     * Computes live upcoming route summary tokens (up to 7 slots) into caller-provided buffers.
     * Single source of truth shared by {@link #populateLiveRoutes} and {@link BossSnapshotBuilder#writeDirectV3}.
     */
    static int fillLiveRouteTokens(int[][] tokIntsOut, float[][] tokFeatsOut) {
        if (AbstractDungeon.map == null || AbstractDungeon.map.isEmpty()) return 0;
        int height = AbstractDungeon.map.size();
        int width = AbstractDungeon.map.get(0).size();
        int totalNodes = width * height + 1;
        int[] rts = new int[totalNodes];
        Arrays.fill(rts, RT_MONSTER);
        rts[totalNodes - 1] = RT_BOSS;
        List<int[]> edgeList = new ArrayList<>();
        for (int y = 0; y < height; y++) {
            ArrayList<MapRoomNode> row = AbstractDungeon.map.get(y);
            for (int x = 0; x < Math.min(width, row.size()); x++) {
                MapRoomNode nd = row.get(x);
                if (nd == null) continue;
                int u = y * width + x;
                rts[u] = mapRoomType(nd);
                for (MapEdge ed : nd.getEdges()) {
                    if (ed != null) {
                        int v = (ed.dstY >= height) ? (totalNodes - 1) : (ed.dstY * width + ed.dstX);
                        if (v >= 0 && v < totalNodes) edgeList.add(new int[] {u, v});
                    }
                }
            }
        }
        List<MapRoomNode> nexts = liveNextMapNodes();
        if (nexts.isEmpty()) return 0;
        int take = Math.min(7, nexts.size());
        int[] q = new int[take];
        for (int i = 0; i < take; i++) {
            MapRoomNode n = nexts.get(i);
            q[i] = n.y >= height ? (totalNodes - 1) : (n.y * width + n.x);
        }
        boolean visitedRestSinceElite = CardCrawlGame.metricData != null
            && computeVisitedRestSinceElite(CardCrawlGame.metricData.path_taken);
        float[][] rfeats = computeRouteSummaryDP(width, height, rts, edgeList.toArray(new int[0][]), q, visitedRestSinceElite);
        for (int k = 0; k < take; k++) {
            MapRoomNode n = nexts.get(k);
            int rt = mapRoomType(n);
            tokIntsOut[k][0] = KIND_ROUTE_SUMMARY;
            tokIntsOut[k][1] = UNIFIED_ROOM_BASE + rt;
            tokIntsOut[k][2] = k;
            tokIntsOut[k][3] = n.hasEmeraldKey ? 1 : 0;
            System.arraycopy(rfeats[k], 0, tokFeatsOut[k], 0, 20);
            tokFeatsOut[k][20] = n.hasEmeraldKey ? 1.0f : 0.0f;
            tokFeatsOut[k][21] = (float) n.x / 7.0f;
            tokFeatsOut[k][22] = (float) n.y / 16.0f;
            tokFeatsOut[k][23] = 1.0f;
        }
        return take;
    }

    private static void populateLiveRoutes(CombatData d, UnifiedFrame f) {
        int[][] rInts = new int[7][4];
        float[][] rFeats = new float[7][24];
        int take = fillLiveRouteTokens(rInts, rFeats);
        for (int k = 0; k < take; k++) {
            System.arraycopy(rInts[k], 0, f.tokInts[22 + k], 0, 4);
            System.arraycopy(rFeats[k], 0, f.tokFeats[22 + k], 0, 24);
        }
    }

    /**
     * Wave 3B-2 (Audit M2/L1): Exact O(V+E) bottom-up 3-key reachability DP over a DAG map.
     * Mirrors Rust {@code map.rs::compute_key_reachability} 1:1.
     * Returns {@code [queryIdx][0=canFlame(0/1), 1=maxRests, 2=canTreasure(0/1)]}.
     */
    static int[][] computeMapKeyReachabilityRaw(
        int width,
        int height,
        int[] rts,
        int[][] edges,
        int flameIdx,
        int[] queries
    ) {
        int totalNodes = width * height + 1;
        @SuppressWarnings("unchecked")
        List<Integer>[] children = new List[totalNodes];
        for (int i = 0; i < totalNodes; i++) children[i] = new ArrayList<>(3);
        if (edges != null) {
            for (int[] e : edges) {
                if (e != null && e.length >= 2 && e[0] >= 0 && e[0] < totalNodes && e[1] >= 0 && e[1] < totalNodes) {
                    children[e[0]].add(e[1]);
                }
            }
        }
        int[] canFlame = new int[totalNodes];
        int[] maxRests = new int[totalNodes];
        int[] canTreas = new int[totalNodes];
        for (int idx = totalNodes - 1; idx >= 0; idx--) {
            int cf = (idx == flameIdx) ? 1 : 0;
            int ownRest = (rts != null && idx < rts.length && rts[idx] == RT_REST) ? 1 : 0;
            int childMaxRest = 0;
            int ct = (rts != null && idx < rts.length && rts[idx] == RT_TREASURE) ? 1 : 0;
            for (int cid : children[idx]) {
                if (canFlame[cid] > 0) cf = 1;
                if (maxRests[cid] > childMaxRest) childMaxRest = maxRests[cid];
                if (canTreas[cid] > 0) ct = 1;
            }
            canFlame[idx] = cf;
            maxRests[idx] = ownRest + childMaxRest;
            canTreas[idx] = ct;
        }
        int qn = queries != null ? queries.length : 0;
        int[][] out = new int[qn][3];
        for (int i = 0; i < qn; i++) {
            int u = queries[i];
            if (u >= 0 && u < totalNodes) {
                out[i][0] = canFlame[u];
                out[i][1] = maxRests[u];
                out[i][2] = canTreas[u];
            }
        }
        return out;
    }

    /** Wave 3B-2: Live 3-key reachability DP for upcoming map nodes {@code nextNodes}. */
    static int[][] computeLiveMapKeyReachability(List<MapRoomNode> nextNodes) {
        if (AbstractDungeon.map == null || AbstractDungeon.map.isEmpty() || nextNodes == null || nextNodes.isEmpty()) {
            return new int[0][3];
        }
        int height = AbstractDungeon.map.size();
        int width = AbstractDungeon.map.get(0).size();
        int totalNodes = width * height + 1;
        int[] rts = new int[totalNodes];
        Arrays.fill(rts, RT_MONSTER);
        rts[totalNodes - 1] = RT_BOSS;
        int flameIdx = -1;
        List<int[]> edgeList = new ArrayList<>();
        for (int y = 0; y < height; y++) {
            ArrayList<MapRoomNode> row = AbstractDungeon.map.get(y);
            for (int x = 0; x < Math.min(width, row.size()); x++) {
                MapRoomNode nd = row.get(x);
                if (nd == null) continue;
                int u = y * width + x;
                rts[u] = mapRoomType(nd);
                if (nd.hasEmeraldKey) {
                    flameIdx = u;
                }
                for (MapEdge ed : nd.getEdges()) {
                    if (ed != null) {
                        if (ed.dstY < 0 || (ed.dstY < height && (ed.dstX < 0 || ed.dstX >= width))) {
                            continue;
                        }
                        int v = (ed.dstY >= height) ? (totalNodes - 1) : (ed.dstY * width + ed.dstX);
                        if (v >= 0 && v < totalNodes) edgeList.add(new int[] {u, v});
                    }
                }
            }
        }
        int take = Math.min(7, nextNodes.size());
        int[] q = new int[take];
        for (int i = 0; i < take; i++) {
            MapRoomNode n = nextNodes.get(i);
            q[i] = n.y >= height ? (totalNodes - 1) : (n.y * width + n.x);
        }
        return computeMapKeyReachabilityRaw(width, height, rts, edgeList.toArray(new int[0][]), flameIdx, q);
    }

    private static int mapRoomType(MapRoomNode n) {
        if (n == null || n.room == null) return RT_MONSTER;
        if (n.room instanceof MonsterRoomBoss) return RT_BOSS;
        if (n.room instanceof MonsterRoomElite) return RT_ELITE;
        if (n.room instanceof RestRoom) return RT_REST;
        if (n.room instanceof ShopRoom) return RT_SHOP;
        if (n.room instanceof EventRoom) return RT_EVENT;
        if (n.room instanceof TreasureRoom) return RT_TREASURE;
        return RT_MONSTER;
    }

    private static List<MapRoomNode> liveNextMapNodes() {
        List<MapRoomNode> nextNodes = new ArrayList<>();
        if (AbstractDungeon.map == null || AbstractDungeon.map.isEmpty()) return nextNodes;
        MapRoomNode curr = AbstractDungeon.currMapNode;
        if (curr == null || !AbstractDungeon.firstRoomChosen) {
            for (MapRoomNode n : AbstractDungeon.map.get(0)) {
                if (n != null && n.hasEdges()) nextNodes.add(n);
            }
        } else {
            for (MapEdge edge : curr.getEdges()) {
                if (edge != null && edge.dstY >= 0 && edge.dstY < AbstractDungeon.map.size()) {
                    ArrayList<MapRoomNode> row = AbstractDungeon.map.get(edge.dstY);
                    if (edge.dstX >= 0 && edge.dstX < row.size() && row.get(edge.dstX) != null) {
                        nextNodes.add(row.get(edge.dstX));
                    }
                }
            }
        }
        return nextNodes;
    }

    public static UnifiedFrame encodeLiveCombat(AbstractPlayer p, int mode) {
        CombatData d = buildLiveCombatData(p);
        UnifiedFrame f = encodeCombatFromData(d, mode);
        populateLiveRoutes(d, f);
        return f;
    }

    private static UnifiedFrame beginLiveMacroFrame(AbstractPlayer p, int decisionType) {
        return beginLiveMacroFrameWithOverrides(p, decisionType, p.gold, null, null, null, null);
    }

    private static UnifiedFrame beginLiveMacroFrameWithOverrides(
        AbstractPlayer p,
        int decisionType,
        int goldOverride,
        List<AbstractCard> addCards,
        AbstractCard removeCard,
        List<String> addRelics,
        List<String> addPotions
    ) {
        return beginLiveMacroFrameWithOverrides(p, decisionType, goldOverride, addCards, removeCard, null, addRelics, addPotions);
    }

    public static int liveShopRemovalCount(AbstractCard removeCard) {
        int purges = 0;
        if (CardCrawlGame.metricData != null) {
            purges = Math.max(purges, CardCrawlGame.metricData.purchased_purges);
        }
        if (ShopScreen.purgeCost > 75) {
            purges = Math.max(purges, (ShopScreen.purgeCost - 75) / 25);
        }
        if (removeCard != null) {
            purges += 1;
        }
        return Math.max(0, purges);
    }

    private static UnifiedFrame beginLiveMacroFrameWithOverrides(
        AbstractPlayer p,
        int decisionType,
        int goldOverride,
        List<AbstractCard> addCards,
        AbstractCard removeCard,
        java.util.Set<AbstractCard> excludedCards,
        List<String> addRelics,
        List<String> addPotions
    ) {
        UnifiedFrame f = new UnifiedFrame();
        f.mode = 1;
        f.decisionType = decisionType;
        f.tokInts[0][0] = KIND_GLOBAL;
        f.tokInts[0][1] = canonicalBossIdx(AbstractDungeon.bossKey);
        f.tokInts[1][0] = KIND_PLAYER_PREVIEW;
        f.tokFeats[1][16] = clamp((float) AbstractDungeon.ascensionLevel / 20.0f, 0.0f, 1.0f);
        int maxHp = Math.max(1, p.maxHealth);
        float[] gf = f.tokFeats[0];
        gf[0] = (float) p.currentHealth / (float) maxHp;
        gf[1] = (float) p.currentHealth / 120.0f;
        gf[2] = (float) maxHp / 120.0f;
        gf[4] = p.energy != null ? ((float) p.energy.energyMaster / 5.0f) : 0.6f;
        gf[25] = (float) AbstractDungeon.actNum / 4.0f;
        gf[26] = (float) AbstractDungeon.floorNum / 55.0f;
        gf[27] = (float) goldOverride / 500.0f;
        gf[28] = (float) liveShopRemovalCount(removeCard) / 5.0f;
        gf[29] = com.megacrit.cardcrawl.core.Settings.hasRubyKey ? 1.0f : 0.0f;
        gf[30] = com.megacrit.cardcrawl.core.Settings.hasEmeraldKey ? 1.0f : 0.0f;
        gf[31] = com.megacrit.cardcrawl.core.Settings.hasSapphireKey ? 1.0f : 0.0f;

        int extraPotIdx = 0;
        int nPot = p.potions != null ? Math.min(POTION_SLOTS, p.potions.size()) : POTION_SLOTS;
        for (int sp = 0; sp < nPot; sp++) {
            AbstractPotion pot = p.potions != null ? p.potions.get(sp) : null;
            int pid = -1;
            if (pot != null && !(pot instanceof PotionSlot)) {
                pid = canonicalPotionIdx(pot.ID);
            } else if (addPotions != null && extraPotIdx < addPotions.size()) {
                pid = canonicalPotionIdx(addPotions.get(extraPotIdx++));
            }
            if (pid >= 0) {
                f.tokInts[17 + sp][0] = KIND_POTION;
                f.tokInts[17 + sp][1] = UNIFIED_POTION_BASE + pid;
                f.tokInts[17 + sp][2] = sp;
                f.tokFeats[17 + sp][0] = POTION_ENCODED_VALS[pid];
                f.tokFeats[17 + sp][3] = 1.0f;
            }
        }
        CombatData d = new CombatData();
        if (p.masterDeck != null && p.masterDeck.group != null) {
            boolean removedOne = false;
            for (AbstractCard c : p.masterDeck.group) {
                if (excludedCards != null && excludedCards.contains(c)) {
                    continue;
                }
                if (!removedOne && removeCard != null && c == removeCard) {
                    removedOne = true;
                    continue;
                }
                d.masterDeck.add(new CardData(c.cardID, c.upgraded, null, c.misc, c.timesUpgraded));
            }
        }
        if (addCards != null) {
            for (AbstractCard ac : addCards) {
                if (ac != null) d.masterDeck.add(new CardData(ac.cardID, ac.upgraded, null, ac.misc, ac.timesUpgraded));
            }
        }
        if (p.relics != null) {
            for (AbstractRelic r : p.relics) {
                if (r != null && r.relicId != null) {
                    d.relics.add(r.relicId);
                    d.relicCounters.put(normalizeKey(r.relicId), r.counter);
                }
            }
        }
        if (addRelics != null) {
            for (String ar : addRelics) {
                if (ar != null && !ar.isEmpty()) d.relics.add(ar);
            }
        }
        populateLiveRoutes(d, f);
        f.poolCounts[3] = writeSortedCardPool(d.masterDeck, false, f.poolIds[3], f.poolFeats[3]);
        f.poolCounts[4] = writeRelicPool(d, false, f.poolIds[4], f.poolFeats[4]);
        return f;
    }

    /** Encode hypothetical post-leave DEC_MAP state after a shop bundle purchase. */
    public static UnifiedFrame encodeLiveHypotheticalShopLeave(
        AbstractPlayer p,
        int remGold,
        List<AbstractCard> addCards,
        AbstractCard purgeCard,
        List<String> addRelics,
        List<String> addPotions
    ) {
        UnifiedFrame f = beginLiveMacroFrameWithOverrides(p, DEC_MAP, remGold, addCards, purgeCard, addRelics, addPotions);
        List<MapRoomNode> nextNodes = liveNextMapNodes();
        for (int i = 0; i < Math.min(7, nextNodes.size()); i++) {
            MapRoomNode n = nextNodes.get(i);
            int rtId = UNIFIED_ROOM_BASE + mapRoomType(n);
            int opt = 29 + i;
            f.tokInts[opt][0] = KIND_MACRO_OPT; f.tokInts[opt][1] = rtId; f.tokInts[opt][2] = i;
            System.arraycopy(f.tokFeats[22 + i], 0, f.tokFeats[opt], 0, 20);
            f.tokFeats[opt][20] = 1.0f;
            f.candMask[i] = 1.0f;
            f.candRefs[i][0] = i; f.candRefs[i][1] = 22 + i; f.candRefs[i][2] = opt; f.candRefs[i][3] = rtId;
            f.candFeats[i][0] = f.tokFeats[opt][0];
            f.candFeats[i][1] = f.tokFeats[opt][3];
            f.candFeats[i][2] = f.tokFeats[opt][6];
            f.candFeats[i][3] = f.tokFeats[opt][16];
            f.candFeats[i][4] = f.tokFeats[opt][17];
            f.candFeats[i][5] = f.tokFeats[opt][19];
            f.candFeats[i][6] = n.hasEmeraldKey ? 1.0f : 0.0f;
        }
        return f;
    }

    public static UnifiedFrame encodeLiveMap(AbstractPlayer p, List<MapRoomNode> nextNodes) {
        UnifiedFrame f = beginLiveMacroFrame(p, DEC_MAP);
        for (int i = 0; i < Math.min(7, nextNodes.size()); i++) {
            MapRoomNode n = nextNodes.get(i);
            int rtId = UNIFIED_ROOM_BASE + mapRoomType(n);
            int opt = 29 + i;
            f.tokInts[opt][0] = KIND_MACRO_OPT; f.tokInts[opt][1] = rtId; f.tokInts[opt][2] = i;
            System.arraycopy(f.tokFeats[22 + i], 0, f.tokFeats[opt], 0, 20);
            f.tokFeats[opt][20] = 1.0f;
            f.candMask[i] = 1.0f;
            f.candRefs[i][0] = i; f.candRefs[i][1] = 22 + i; f.candRefs[i][2] = opt; f.candRefs[i][3] = rtId;
            f.candFeats[i][0] = f.tokFeats[opt][0];
            f.candFeats[i][1] = f.tokFeats[opt][3];
            f.candFeats[i][2] = f.tokFeats[opt][6];
            f.candFeats[i][3] = f.tokFeats[opt][16];
            f.candFeats[i][4] = f.tokFeats[opt][17];
            f.candFeats[i][5] = f.tokFeats[opt][19];
            f.candFeats[i][6] = n.hasEmeraldKey ? 1.0f : 0.0f;
        }
        return f;
    }

    public static UnifiedFrame encodeLiveCardReward(AbstractPlayer p, List<AbstractCard> cards, boolean allowSkip) {
        UnifiedFrame f = beginLiveMacroFrame(p, DEC_CARD_REWARD);
        for (int i = 0; i < Math.min(6, cards.size()); i++) {
            AbstractCard c = cards.get(i);
            int cid = resolveCardIdx(c.cardID);
            int vid = UNIFIED_CARD_BASE + cid;
            int sameCnt = 0;
            if (p.masterDeck != null && p.masterDeck.group != null) {
                for (AbstractCard mc : p.masterDeck.group) {
                    if (resolveCardIdx(mc.cardID) == cid) sameCnt++;
                }
            }
            int opt = 29 + i;
            f.tokInts[opt][0] = KIND_MACRO_OPT; f.tokInts[opt][1] = vid; f.tokInts[opt][2] = i; f.tokInts[opt][3] = c.upgraded ? 1 : 0;
            f.tokFeats[opt][0] = (float) Math.max(0, c.cost) / 5.0f;
            f.tokFeats[opt][1] = c.upgraded ? 1.0f : 0.0f;
            f.tokFeats[opt][2] = (float) sameCnt / 5.0f;
            f.tokFeats[opt][3] = 1.0f;
            f.candMask[i] = 1.0f;
            f.candRefs[i][0] = i; f.candRefs[i][1] = opt; f.candRefs[i][2] = -1; f.candRefs[i][3] = vid;
            f.candFeats[i][0] = f.tokFeats[opt][0];
            f.candFeats[i][1] = f.tokFeats[opt][1];
            f.candFeats[i][2] = f.tokFeats[opt][2];
        }
        if (allowSkip) {
            int skipI = Math.min(6, cards.size());
            int opt = 29 + skipI;
            f.tokInts[opt][0] = KIND_MACRO_OPT; f.tokInts[opt][1] = UNIFIED_ACTION_BASE + 5; f.tokInts[opt][2] = skipI;
            f.tokFeats[opt][3] = 1.0f;
            f.candMask[skipI] = 1.0f;
            f.candRefs[skipI][0] = skipI; f.candRefs[skipI][1] = opt; f.candRefs[skipI][2] = -1; f.candRefs[skipI][3] = UNIFIED_ACTION_BASE + 5;
            f.candFeats[skipI][3] = 1.0f;
        }
        return f;
    }

    public static UnifiedFrame encodeLiveCampfire(AbstractPlayer p, int[] optionIds) {
        UnifiedFrame f = beginLiveMacroFrame(p, DEC_CAMPFIRE);
        for (int i = 0; i < Math.min(7, optionIds.length); i++) {
            int act = optionIds[i];
            int vocab = UNIFIED_ACTION_BASE + (act == 0 ? 1 : (act == 1 ? 2 : (act == 2 ? 3 : 7)));
            int opt = 29 + i;
            f.tokInts[opt][0] = KIND_MACRO_OPT; f.tokInts[opt][1] = vocab; f.tokInts[opt][2] = act;
            f.tokFeats[opt][0] = (float) act / 5.0f;
            if (act == 0) {
                int heal = Math.min(Math.max(0, p.maxHealth - p.currentHealth),
                    (int) (p.maxHealth * 0.30f) + (p.hasRelic("Regal Pillow") ? 15 : 0));
                f.tokFeats[opt][1] = (float) heal / (float) Math.max(1, p.maxHealth);
            }
            f.tokFeats[opt][2] = 1.0f;
            f.candMask[i] = 1.0f;
            f.candRefs[i][0] = i; f.candRefs[i][1] = opt; f.candRefs[i][2] = -1; f.candRefs[i][3] = vocab;
            f.candFeats[i][0] = f.tokFeats[opt][1];
            f.candFeats[i][1] = act == 1 ? 1.0f : 0.0f;
            f.candFeats[i][2] = act == 2 ? 1.0f : 0.0f;
        }
        return f;
    }

    public static UnifiedFrame encodeLiveTreasure(AbstractPlayer p, String relicId) {
        UnifiedFrame f = beginLiveMacroFrame(p, DEC_TREASURE);
        int rVid = canonicalRelicVocabId(relicId);
        int kVid = UNIFIED_ACTION_BASE + 6;
        int[] vids = new int[] {rVid, kVid};
        for (int i = 0; i < 2; i++) {
            int opt = 29 + i;
            f.tokInts[opt][0] = KIND_MACRO_OPT; f.tokInts[opt][1] = vids[i]; f.tokInts[opt][2] = i;
            f.tokFeats[opt][0] = 1.0f;
            f.candMask[i] = 1.0f;
            f.candRefs[i][0] = i; f.candRefs[i][1] = opt; f.candRefs[i][2] = -1; f.candRefs[i][3] = vids[i];
            f.candFeats[i][0] = i == 1 ? 1.0f : 0.0f;
        }
        return f;
    }

    public static UnifiedFrame encodeLiveBossRelics(AbstractPlayer p, List<String> relicIds) {
        UnifiedFrame f = beginLiveMacroFrame(p, DEC_BOSS_RELIC);
        for (int i = 0; i < Math.min(7, relicIds.size()); i++) {
            int vid = canonicalRelicVocabId(relicIds.get(i));
            int opt = 29 + i;
            f.tokInts[opt][0] = KIND_MACRO_OPT; f.tokInts[opt][1] = vid; f.tokInts[opt][2] = i;
            f.tokFeats[opt][0] = 1.0f;
            f.candMask[i] = 1.0f;
            f.candRefs[i][0] = i; f.candRefs[i][1] = opt; f.candRefs[i][2] = -1; f.candRefs[i][3] = vid;
        }
        return f;
    }

    private static void populateEventCandidates(UnifiedFrame f, String eventId, int nOptions) {
        int evVid = canonicalEventIdx(eventId);
        int count = Math.min(7, Math.max(1, nOptions));
        for (int i = 0; i < count; i++) {
            int opt = 29 + i;
            f.tokInts[opt][0] = KIND_MACRO_OPT; f.tokInts[opt][1] = evVid; f.tokInts[opt][2] = i;
            f.tokFeats[opt][0] = (float) i / 5.0f;
            f.tokFeats[opt][1] = 1.0f;
            f.candMask[i] = 1.0f;
            f.candRefs[i][0] = i; f.candRefs[i][1] = opt; f.candRefs[i][2] = -1; f.candRefs[i][3] = evVid;
            f.candFeats[i][0] = (float) i / 5.0f;
        }
    }

    /** Offline pure-data event encoding for parity tests (shares candidate encoding with {@link #encodeLiveEvent}). */
    public static UnifiedFrame encodeEventFromData(CombatData d, String eventId, int nOptions) {
        UnifiedFrame f = new UnifiedFrame();
        f.mode = 1;
        f.decisionType = DEC_EVENT;
        f.tokInts[0][0] = KIND_GLOBAL;
        f.tokInts[0][1] = canonicalBossIdx(d != null ? d.bossName : "");
        f.tokInts[1][0] = KIND_PLAYER_PREVIEW;
        if (d != null) {
            f.tokFeats[1][16] = clamp((float) d.ascensionLevel / 20.0f, 0.0f, 1.0f);
            int maxHp = Math.max(1, d.maxHp);
            f.tokFeats[0][0] = (float) d.hp / (float) maxHp;
            f.tokFeats[0][1] = (float) d.hp / 120.0f;
            f.tokFeats[0][2] = (float) maxHp / 120.0f;
            f.tokFeats[0][4] = (float) d.maxEnergy / 5.0f;
            f.tokFeats[0][25] = (float) d.act / 4.0f;
            f.tokFeats[0][26] = (float) d.floor / 55.0f;
            f.tokFeats[0][27] = (float) d.gold / 500.0f;
            f.poolCounts[3] = writeSortedCardPool(d.masterDeck, false, f.poolIds[3], f.poolFeats[3]);
            f.poolCounts[4] = writeRelicPool(d, false, f.poolIds[4], f.poolFeats[4]);
        }
        populateEventCandidates(f, eventId, nOptions);
        return f;
    }

    public static UnifiedFrame encodeLiveEvent(AbstractPlayer p, String eventId, int nOptions) {
        UnifiedFrame f = beginLiveMacroFrame(p, DEC_EVENT);
        populateEventCandidates(f, eventId, nOptions);
        return f;
    }

    private static void populateShopCandidates(UnifiedFrame f, int[] vocabIds, int[] prices, int gold) {
        populateShopCandidates(f, vocabIds, prices, gold, null, null, null, null, 0);
    }

    private static void populateShopCandidates(
        UnifiedFrame f,
        int[] vocabIds,
        int[] prices,
        int gold,
        boolean[] cardUpgraded,
        int[] cardCosts,
        int[] sameCnts
    ) {
        populateShopCandidates(f, vocabIds, prices, gold, cardUpgraded, cardCosts, sameCnts, null, 0);
    }

    private static void populateShopCandidates(
        UnifiedFrame f,
        int[] vocabIds,
        int[] prices,
        int gold,
        boolean[] cardUpgraded,
        int[] cardCosts,
        int[] sameCnts,
        boolean[] onSale,
        int emptyPotSlots
    ) {
        if (vocabIds == null || prices == null) return;
        int count = Math.min(16, Math.min(vocabIds.length, prices.length));
        float emptyPotNorm = (float) Math.max(0, Math.min(5, emptyPotSlots)) / 5.0f;
        for (int i = 0; i < count; i++) {
            int vid = vocabIds[i];
            int price = prices[i];
            boolean isLeave = (vid == UNIFIED_ACTION_BASE + 5);
            boolean isPurge = (vid == UNIFIED_ACTION_BASE + 4);
            boolean isCard = (vid >= UNIFIED_CARD_BASE && vid < UNIFIED_MONSTER_BASE);
            boolean isPotion = (vid >= UNIFIED_POTION_BASE && vid < UNIFIED_RELIC_BASE);
            boolean isRelic = (vid >= UNIFIED_RELIC_BASE && vid < UNIFIED_EVENT_BASE);
            boolean upg = (cardUpgraded != null && i < cardUpgraded.length) && cardUpgraded[i];
            int cCost = (cardCosts != null && i < cardCosts.length) ? Math.max(0, cardCosts[i]) : 0;
            int sCnt = (sameCnts != null && i < sameCnts.length) ? Math.max(0, sameCnts[i]) : 0;

            float goldAfterNorm = (float) Math.max(0, gold - price) / 500.0f;
            float priceGoldRatio = gold > 0 ? clamp((float) price / (float) gold, 0.0f, 1.0f) : 0.0f;
            float isCardF = isCard ? 1.0f : 0.0f;
            float isRelicF = isRelic ? 1.0f : 0.0f;
            float isPotionF = isPotion ? 1.0f : 0.0f;
            float isPurgeF = isPurge ? 1.0f : 0.0f;
            float upgF = upg ? 1.0f : 0.0f;
            float sameNorm = (float) sCnt / 5.0f;
            float costNorm = (float) cCost / 5.0f;
            float onSaleF = (onSale != null && i < onSale.length && onSale[i]) ? 1.0f : 0.0f;

            // Epoch 12 Wave 2A: first 7 options in 29..35, remaining 9 options in idle macro core slots 2..10.
            int opt = i < 7 ? (29 + i) : (2 + (i - 7));
            f.tokInts[opt][0] = KIND_MACRO_OPT;
            f.tokInts[opt][1] = vid;
            f.tokInts[opt][2] = i;
            f.tokInts[opt][3] = upg ? 1 : 0;
            f.tokFeats[opt][0] = (float) price / 500.0f;
            f.tokFeats[opt][1] = gold >= price ? 1.0f : 0.0f;
            f.tokFeats[opt][2] = goldAfterNorm;
            f.tokFeats[opt][3] = priceGoldRatio;
            f.tokFeats[opt][4] = isCardF;
            f.tokFeats[opt][5] = isRelicF;
            f.tokFeats[opt][6] = isPotionF;
            f.tokFeats[opt][7] = isPurgeF;
            f.tokFeats[opt][8] = upgF;
            f.tokFeats[opt][9] = sameNorm;
            f.tokFeats[opt][10] = costNorm;
            f.tokFeats[opt][11] = onSaleF;
            f.tokFeats[opt][12] = emptyPotNorm;

            f.candMask[i] = 1.0f;
            f.candRefs[i][0] = i; f.candRefs[i][1] = opt; f.candRefs[i][2] = -1; f.candRefs[i][3] = vid;
            f.candFeats[i][0] = (float) price / 500.0f;
            f.candFeats[i][1] = isLeave ? 1.0f : 0.0f;
            f.candFeats[i][2] = goldAfterNorm;
            f.candFeats[i][3] = priceGoldRatio;
            f.candFeats[i][4] = isCardF;
            f.candFeats[i][5] = isRelicF;
            f.candFeats[i][6] = isPotionF;
            f.candFeats[i][7] = isPurgeF;
            f.candFeats[i][8] = upgF;
            f.candFeats[i][9] = sameNorm;
            f.candFeats[i][10] = costNorm;
            f.candFeats[i][11] = onSaleF;
            f.candFeats[i][12] = emptyPotNorm;
        }
    }

    /** Offline pure-data shop encoding for parity tests (shares candidate layout with {@link #encodeLiveShop}). */
    public static UnifiedFrame encodeShopFromData(CombatData d, int[] vocabIds, int[] prices, int gold) {
        return encodeShopFromData(d, vocabIds, prices, gold, null, null, null, null);
    }

    public static UnifiedFrame encodeShopFromData(
        CombatData d,
        int[] vocabIds,
        int[] prices,
        int gold,
        boolean[] cardUpgraded,
        int[] cardCosts,
        int[] sameCnts
    ) {
        return encodeShopFromData(d, vocabIds, prices, gold, cardUpgraded, cardCosts, sameCnts, null);
    }

    public static UnifiedFrame encodeShopFromData(
        CombatData d,
        int[] vocabIds,
        int[] prices,
        int gold,
        boolean[] cardUpgraded,
        int[] cardCosts,
        int[] sameCnts,
        boolean[] onSale
    ) {
        UnifiedFrame f = new UnifiedFrame();
        f.mode = 1;
        f.decisionType = DEC_SHOP;
        f.tokInts[0][0] = KIND_GLOBAL;
        f.tokInts[0][1] = canonicalBossIdx(d != null ? d.bossName : "");
        f.tokInts[1][0] = KIND_PLAYER_PREVIEW;
        int emptyPotSlots = 0;
        if (d != null) {
            f.tokFeats[1][16] = clamp((float) d.ascensionLevel / 20.0f, 0.0f, 1.0f);
            int maxHp = Math.max(1, d.maxHp);
            f.tokFeats[0][0] = (float) d.hp / (float) maxHp;
            f.tokFeats[0][1] = (float) d.hp / 120.0f;
            f.tokFeats[0][2] = (float) maxHp / 120.0f;
            f.tokFeats[0][4] = (float) d.maxEnergy / 5.0f;
            f.tokFeats[0][25] = (float) d.act / 4.0f;
            f.tokFeats[0][26] = (float) d.floor / 55.0f;
            f.tokFeats[0][27] = (float) gold / 500.0f;
            f.poolCounts[3] = writeSortedCardPool(d.masterDeck, false, f.poolIds[3], f.poolFeats[3]);
            f.poolCounts[4] = writeRelicPool(d, false, f.poolIds[4], f.poolFeats[4]);
            if (!hasRelic(d.relics, "Sozu")) {
                int maxSlots = Math.max(1, Math.min(5, (d.ascensionLevel >= 11 ? 2 : 3) + (hasRelic(d.relics, "PotionBelt") ? 2 : 0)));
                for (int s = 0; s < maxSlots; s++) {
                    if (s >= d.potions.size() || canonicalPotionIdxNoRecord(d.potions.get(s)) < 0) emptyPotSlots++;
                }
            }
        }
        populateShopCandidates(f, vocabIds, prices, gold, cardUpgraded, cardCosts, sameCnts, onSale, emptyPotSlots);
        return f;
    }

    /** Encode Shop decision candidates matching preview.rs SHOP slot layout; last slot is Leave. */
    public static UnifiedFrame encodeLiveShop(AbstractPlayer p, int[] vocabIds, int[] prices, int gold) {
        return encodeLiveShop(p, vocabIds, prices, gold, null, null, null, null);
    }

    public static UnifiedFrame encodeLiveShop(
        AbstractPlayer p,
        int[] vocabIds,
        int[] prices,
        int gold,
        boolean[] cardUpgraded,
        int[] cardCosts,
        int[] sameCnts
    ) {
        return encodeLiveShop(p, vocabIds, prices, gold, cardUpgraded, cardCosts, sameCnts, null);
    }

    public static UnifiedFrame encodeLiveShop(
        AbstractPlayer p,
        int[] vocabIds,
        int[] prices,
        int gold,
        boolean[] cardUpgraded,
        int[] cardCosts,
        int[] sameCnts,
        boolean[] onSale
    ) {
        UnifiedFrame f = beginLiveMacroFrame(p, DEC_SHOP);
        int emptyPotSlots = 0;
        if (p != null && p.potions != null && !p.hasRelic("Sozu")) {
            for (AbstractPotion pot : p.potions) {
                if (pot == null || pot instanceof PotionSlot) emptyPotSlots++;
            }
        }
        populateShopCandidates(f, vocabIds, prices, gold, cardUpgraded, cardCosts, sameCnts, onSale, emptyPotSlots);
        return f;
    }

    /** Encode DEC_COMBAT_SELECT = 8 secondary combat card selection over candidate list. */
    public static UnifiedFrame encodeLiveCombatSelect(
        AbstractPlayer p,
        List<AbstractCard> candidates,
        int kindCode,
        boolean isPositive,
        boolean fromHand
    ) {
        return encodeLiveCombatSelect(p, candidates, kindCode, isPositive, fromHand, false);
    }

    public static UnifiedFrame encodeLiveCombatSelect(
        AbstractPlayer p,
        List<AbstractCard> candidates,
        int kindCode,
        boolean isPositive,
        boolean fromHand,
        boolean allowStop
    ) {
        CombatData d = buildLiveCombatData(p);
        UnifiedFrame f = encodeCombatFromData(d, 1);
        populateLiveRoutes(d, f);
        f.decisionType = DEC_COMBAT_SELECT;
        Arrays.fill(f.candMask, 0.0f);
        for (int a = 0; a < N_CANDS; a++) {
            Arrays.fill(f.candRefs[a], -1);
            Arrays.fill(f.candFeats[a], 0.0f);
        }
        boolean corruption = hasPower(d.playerPowers, "corruption");
        float kindNorm = (float) kindCode / 6.0f;
        float posFlag = isPositive ? 1.0f : 0.0f;
        int maxCands = allowStop ? (N_CANDS - 1) : N_CANDS;
        int nCand = Math.min(maxCands, candidates.size());
        for (int i = 0; i < nCand; i++) {
            AbstractCard ac = candidates.get(i);
            CardData cd = new CardData(ac.cardID, ac.upgraded, ac.freeToPlayOnce ? 0 : ac.costForTurn, ac.misc, ac.timesUpgraded);
            int cid = resolveCardIdx(cd.name);
            int vid = UNIFIED_CARD_BASE + cid;
            int effCost = Math.max(0, cardRawEffCostForPool(cd, cid, corruption));
            int handIdx = -1;
            if (fromHand && p.hand != null && p.hand.group != null) {
                for (int hi = 0; hi < Math.min(10, p.hand.group.size()); hi++) {
                    if (p.hand.group.get(hi) == ac) {
                        handIdx = hi;
                        break;
                    }
                }
            }
            int refA;
            if (handIdx >= 0) {
                refA = 2 + handIdx;
            } else if (i < 7) {
                int opt = 29 + i;
                f.tokInts[opt][0] = KIND_MACRO_OPT;
                f.tokInts[opt][1] = vid;
                f.tokInts[opt][2] = i;
                f.tokInts[opt][3] = ac.upgraded ? 1 : 0;
                f.tokFeats[opt][0] = (float) effCost / 5.0f;
                f.tokFeats[opt][1] = ac.upgraded ? 1.0f : 0.0f;
                f.tokFeats[opt][2] = (CARD_TYPES[cid] == CT_CURSE || CARD_TYPES[cid] == CT_STATUS) ? 1.0f : 0.0f;
                f.tokFeats[opt][3] = 1.0f;
                refA = opt;
            } else {
                refA = -1;
            }
            f.candMask[i] = 1.0f;
            f.candRefs[i][0] = i; f.candRefs[i][1] = refA; f.candRefs[i][2] = -1; f.candRefs[i][3] = vid;
            f.candFeats[i][0] = (float) effCost / 5.0f;
            f.candFeats[i][1] = ac.upgraded ? 1.0f : 0.0f;
            f.candFeats[i][2] = CARD_TYPES[cid] == CT_ATTACK ? 1.0f : 0.0f;
            f.candFeats[i][3] = CARD_TYPES[cid] == CT_SKILL ? 1.0f : 0.0f;
            f.candFeats[i][4] = CARD_TYPES[cid] == CT_POWER ? 1.0f : 0.0f;
            f.candFeats[i][5] = (CARD_TYPES[cid] == CT_CURSE || CARD_TYPES[cid] == CT_STATUS) ? 1.0f : 0.0f;
            f.candFeats[i][6] = cardEthereal(cid, ac.upgraded) ? 1.0f : 0.0f;
            f.candFeats[i][7] = cardExhausts(cid, ac.upgraded) ? 1.0f : 0.0f;
            f.candFeats[i][8] = kindNorm;
            f.candFeats[i][9] = posFlag;
        }
        if (allowStop && nCand < N_CANDS) {
            int opt = nCand < 7 ? (29 + nCand) : -1;
            if (opt >= 29) {
                f.tokInts[opt][0] = KIND_MACRO_OPT;
                f.tokInts[opt][1] = UNIFIED_ACTION_BASE + 5;
                f.tokInts[opt][2] = nCand;
                f.tokInts[opt][3] = 0;
                f.tokFeats[opt][3] = 1.0f;
            }
            f.candMask[nCand] = 1.0f;
            f.candRefs[nCand][0] = nCand;
            f.candRefs[nCand][1] = opt;
            f.candRefs[nCand][2] = -1;
            f.candRefs[nCand][3] = UNIFIED_ACTION_BASE + 5;
            f.candFeats[nCand][3] = 1.0f;
            f.candFeats[nCand][8] = kindNorm;
            f.candFeats[nCand][9] = posFlag;
        }
        return f;
    }

    public static UnifiedFrame encodeLiveCombatDiscovery(AbstractPlayer p, List<AbstractCard> cards) {
        CombatData d = buildLiveCombatData(p);
        UnifiedFrame f = encodeCombatFromData(d, 1);
        populateLiveRoutes(d, f);
        f.decisionType = DEC_CARD_REWARD;
        Arrays.fill(f.candMask, 0.0f);
        for (int a = 0; a < N_CANDS; a++) {
            Arrays.fill(f.candRefs[a], -1);
            Arrays.fill(f.candFeats[a], 0.0f);
        }
        for (int opt = 29; opt < 35; opt++) {
            Arrays.fill(f.tokInts[opt], 0);
            Arrays.fill(f.tokFeats[opt], 0.0f);
        }
        boolean corruption = hasPower(d.playerPowers, "corruption");
        int nCand = cards == null ? 0 : Math.min(6, cards.size());
        for (int i = 0; i < nCand; i++) {
            AbstractCard c = cards.get(i);
            CardData cd = new CardData(c.cardID, c.upgraded, c.freeToPlayOnce ? 0 : c.costForTurn, c.misc, c.timesUpgraded);
            int cid = resolveCardIdx(cd.name);
            int vid = UNIFIED_CARD_BASE + cid;
            int sameCnt = 0;
            if (p.masterDeck != null && p.masterDeck.group != null) {
                for (AbstractCard mc : p.masterDeck.group) {
                    if (resolveCardIdx(mc.cardID) == cid) sameCnt++;
                }
            }
            int effCost = Math.max(0, cardRawEffCostForPool(cd, cid, corruption));
            int opt = 29 + i;
            f.tokInts[opt][0] = KIND_MACRO_OPT;
            f.tokInts[opt][1] = vid;
            f.tokInts[opt][2] = i;
            f.tokInts[opt][3] = c.upgraded ? 1 : 0;
            f.tokFeats[opt][0] = (float) effCost / 5.0f;
            f.tokFeats[opt][1] = c.upgraded ? 1.0f : 0.0f;
            f.tokFeats[opt][2] = (float) sameCnt / 5.0f;
            f.tokFeats[opt][3] = 1.0f;
            f.candMask[i] = 1.0f;
            f.candRefs[i][0] = i;
            f.candRefs[i][1] = opt;
            f.candRefs[i][2] = -1;
            f.candRefs[i][3] = vid;
            f.candFeats[i][0] = f.tokFeats[opt][0];
            f.candFeats[i][1] = f.tokFeats[opt][1];
            f.candFeats[i][2] = f.tokFeats[opt][2];
        }
        if (nCand == 0) {
            f.candMask[0] = 1.0f;
            f.candRefs[0][0] = 0;
            f.candRefs[0][1] = 0;
            f.candRefs[0][2] = -1;
            f.candRefs[0][3] = UNIFIED_ACTION_BASE + 5;
        }
        return f;
    }

    /** Shared Epoch 12 Wave 2A deduplicated 22-slot DeckSelect encoder (first 7 distinct -> 29..35, next 15 -> 2..16). */
    private static void populateDeckSelectCandidates(
        UnifiedFrame f,
        int[] cardIds,
        boolean[] upgraded,
        int[] effCosts,
        int[] sameCounts,
        int kindCode,
        int remaining
    ) {
        float kindNorm = (float) kindCode / 4.0f;
        float remNorm = (float) remaining / 3.0f;
        int nCand = Math.min(N_CANDS, cardIds.length);
        int[] seenKey = new int[22];
        int[] seenSlot = new int[22];
        int nDistinct = 0;
        for (int i = 0; i < nCand; i++) {
            int cid = cardIds[i];
            int vid = UNIFIED_CARD_BASE + cid;
            boolean upg = upgraded[i];
            int key = (cid << 1) | (upg ? 1 : 0);
            int refOpt = -1;
            for (int k = 0; k < nDistinct; k++) {
                if (seenKey[k] == key) {
                    refOpt = seenSlot[k];
                    break;
                }
            }
            if (refOpt < 0 && nDistinct < 22) {
                int opt = nDistinct < 7 ? (29 + nDistinct) : (2 + (nDistinct - 7));
                f.tokInts[opt][0] = KIND_MACRO_OPT;
                f.tokInts[opt][1] = vid;
                f.tokInts[opt][2] = nDistinct;
                f.tokInts[opt][3] = upg ? 1 : 0;
                f.tokFeats[opt][0] = (float) Math.max(0, effCosts[i]) / 5.0f;
                f.tokFeats[opt][1] = upg ? 1.0f : 0.0f;
                f.tokFeats[opt][2] = (float) sameCounts[i] / 5.0f;
                f.tokFeats[opt][3] = 1.0f;
                seenKey[nDistinct] = key;
                seenSlot[nDistinct] = opt;
                nDistinct++;
                refOpt = opt;
            }
            f.candMask[i] = 1.0f;
            f.candRefs[i][0] = i; f.candRefs[i][1] = refOpt; f.candRefs[i][2] = -1; f.candRefs[i][3] = vid;
            f.candFeats[i][0] = (float) Math.max(0, effCosts[i]) / 5.0f;
            f.candFeats[i][1] = upg ? 1.0f : 0.0f;
            f.candFeats[i][2] = (float) sameCounts[i] / 5.0f;
            f.candFeats[i][3] = CARD_TYPES[cid] == CT_ATTACK ? 1.0f : 0.0f;
            f.candFeats[i][4] = CARD_TYPES[cid] == CT_SKILL ? 1.0f : 0.0f;
            f.candFeats[i][5] = CARD_TYPES[cid] == CT_POWER ? 1.0f : 0.0f;
            f.candFeats[i][6] = (CARD_TYPES[cid] == CT_CURSE || CARD_TYPES[cid] == CT_STATUS) ? 1.0f : 0.0f;
            f.candFeats[i][7] = kindNorm;
            f.candFeats[i][8] = remNorm;
        }
    }

    /** Offline pure-data DEC_DECK_SELECT encoder for parity tests (shares layout with {@link #encodeLiveDeckSelect}). */
    public static UnifiedFrame encodeDeckSelectFromData(
        CombatData d,
        List<CardData> eligible,
        int kindCode,
        int remaining
    ) {
        int decType = (kindCode == 2 || kindCode == 3) ? DEC_DECK_REMOVE : DEC_DECK_SELECT;
        UnifiedFrame f = new UnifiedFrame();
        f.mode = 1;
        f.decisionType = decType;
        f.tokInts[0][0] = KIND_GLOBAL;
        f.tokInts[0][1] = canonicalBossIdx(d != null ? d.bossName : "");
        f.tokInts[1][0] = KIND_PLAYER_PREVIEW;
        if (d != null) {
            f.tokFeats[1][16] = clamp((float) d.ascensionLevel / 20.0f, 0.0f, 1.0f);
            int maxHp = Math.max(1, d.maxHp);
            f.tokFeats[0][0] = (float) d.hp / (float) maxHp;
            f.tokFeats[0][1] = (float) d.hp / 120.0f;
            f.tokFeats[0][2] = (float) maxHp / 120.0f;
            f.tokFeats[0][4] = (float) d.maxEnergy / 5.0f;
            f.tokFeats[0][25] = (float) d.act / 4.0f;
            f.tokFeats[0][26] = (float) d.floor / 55.0f;
            f.tokFeats[0][27] = (float) d.gold / 500.0f;
            f.poolCounts[3] = writeSortedCardPool(d.masterDeck, false, f.poolIds[3], f.poolFeats[3]);
            f.poolCounts[4] = writeRelicPool(d, false, f.poolIds[4], f.poolFeats[4]);
        }
        int nCand = Math.min(N_CANDS, eligible != null ? eligible.size() : 0);
        int[] cids = new int[nCand];
        boolean[] upgs = new boolean[nCand];
        int[] costs = new int[nCand];
        int[] sameCnts = new int[nCand];
        for (int i = 0; i < nCand; i++) {
            CardData c = eligible.get(i);
            cids[i] = resolveCardIdx(c.name);
            upgs[i] = c.upgraded;
            costs[i] = c.costOverride != null ? Math.max(0, c.costOverride) : Math.max(0, cardBaseCost(cids[i], c.upgraded));
            int sc = 0;
            if (d != null && d.masterDeck != null) {
                for (CardData mc : d.masterDeck) {
                    if (resolveCardIdx(mc.name) == cids[i]) sc++;
                }
            }
            sameCnts[i] = sc;
        }
        populateDeckSelectCandidates(f, cids, upgs, costs, sameCnts, kindCode, remaining);
        return f;
    }

    /** Encode DEC_DECK_SELECT = 9 interactive deck-level card selection. */
    public static UnifiedFrame encodeLiveDeckSelect(
        AbstractPlayer p,
        List<AbstractCard> eligible,
        int kindCode,
        int remaining
    ) {
        return encodeLiveDeckSelect(p, eligible, kindCode, remaining, java.util.Collections.emptySet());
    }

    /** Encode DEC_DECK_SELECT = 9 with already-chosen cards excluded from master-deck features. */
    public static UnifiedFrame encodeLiveDeckSelect(
        AbstractPlayer p,
        List<AbstractCard> eligible,
        int kindCode,
        int remaining,
        java.util.Set<AbstractCard> excludedFromDeck
    ) {
        int decType = (kindCode == 2 || kindCode == 3) ? DEC_DECK_REMOVE : DEC_DECK_SELECT;
        UnifiedFrame f = beginLiveMacroFrameWithOverrides(p, decType, p.gold, null, null, excludedFromDeck, null, null);
        int nCand = Math.min(N_CANDS, eligible.size());
        int[] cids = new int[nCand];
        boolean[] upgs = new boolean[nCand];
        int[] costs = new int[nCand];
        int[] sameCnts = new int[nCand];
        for (int i = 0; i < nCand; i++) {
            AbstractCard c = eligible.get(i);
            int cid = resolveCardIdx(c.cardID);
            int sameCnt = 0;
            if (p.masterDeck != null && p.masterDeck.group != null) {
                for (AbstractCard mc : p.masterDeck.group) {
                    if (excludedFromDeck != null && excludedFromDeck.contains(mc)) continue;
                    if (resolveCardIdx(mc.cardID) == cid) sameCnt++;
                }
            }
            cids[i] = cid;
            upgs[i] = c.upgraded;
            costs[i] = Math.max(0, c.cost);
            sameCnts[i] = sameCnt;
        }
        populateDeckSelectCandidates(f, cids, upgs, costs, sameCnts, kindCode, remaining);
        return f;
    }

    static int[] parseNeowOptionCodes(String rawText) {
        String msg = rawText == null ? "" : rawText.toLowerCase(Locale.ROOT);
        int dbCode = 0;
        if (msg.contains("lose") && msg.contains("max hp")) {
            dbCode = 1;
        } else if (msg.contains("take") && msg.contains("damage")) {
            dbCode = 2;
        } else if (msg.contains("lose all gold")) {
            dbCode = 3;
        } else if (msg.contains("obtain a curse") || msg.contains("gain a curse") || msg.contains("curse")) {
            dbCode = 4;
        }

        int code;
        int vid;
        if (msg.contains("boss relic") || msg.contains("starting relic")) {
            code = 10; vid = canonicalRelicVocabId("BurningBlood");
        } else if (msg.contains("1 hp") || msg.contains("lament")) {
            code = 2; vid = canonicalRelicVocabId("NeowsLament");
        } else if (msg.contains("remove 2") || msg.contains("remove two")) {
            code = 11; vid = UNIFIED_ACTION_BASE + 4;
        } else if (msg.contains("transform 2") || msg.contains("transform two")) {
            code = 12; vid = UNIFIED_ACTION_BASE + 7;
        } else if (msg.contains("rare relic")) {
            code = 13; vid = UNIFIED_ACTION_BASE + 7;
        } else if (msg.contains("250 gold")) {
            code = 14; vid = UNIFIED_ACTION_BASE + 7;
        } else if (msg.contains("upgrade")) {
            code = 6; vid = UNIFIED_ACTION_BASE + 2;
        } else if (msg.contains("remove")) {
            code = 7; vid = UNIFIED_ACTION_BASE + 4;
        } else if (msg.contains("transform")) {
            code = 8; vid = UNIFIED_ACTION_BASE + 7;
        } else if (msg.contains("potion")) {
            code = 5; vid = UNIFIED_ACTION_BASE + 7;
        } else if (msg.contains("common relic")) {
            code = 4; vid = UNIFIED_ACTION_BASE + 7;
        } else if (msg.contains("max hp +") || (msg.contains("max hp") && !msg.contains("lose"))) {
            code = 1; vid = UNIFIED_ACTION_BASE + 1;
        } else if (msg.contains("gold") && !msg.contains("lose all gold")) {
            code = 3; vid = UNIFIED_ACTION_BASE + 7;
        } else {
            code = 9; vid = UNIFIED_ACTION_BASE + 7;
        }
        return new int[] {code, vid, dbCode};
    }

    /** Encode DEC_NEOW = 10 Floor-0 Neow blessing selection. */
    public static UnifiedFrame encodeLiveNeow(AbstractPlayer p, List<String> optionTexts) {
        UnifiedFrame f = beginLiveMacroFrame(p, DEC_NEOW);
        int count = Math.min(7, optionTexts.size());
        for (int i = 0; i < count; i++) {
            int[] parsed = parseNeowOptionCodes(optionTexts.get(i));
            int code = parsed[0];
            int vid = parsed[1];
            int dbCode = parsed[2];
            int optSlot = 29 + i;
            float codeNorm = (float) code / 14.0f;
            f.tokInts[optSlot][0] = KIND_MACRO_OPT;
            f.tokInts[optSlot][1] = vid;
            f.tokInts[optSlot][2] = code;
            f.tokInts[optSlot][3] = dbCode;
            f.tokFeats[optSlot][0] = codeNorm;
            f.tokFeats[optSlot][1] = 1.0f;
            f.tokFeats[optSlot][2] = (dbCode == 1) ? 1.0f : 0.0f;
            f.tokFeats[optSlot][3] = (dbCode == 2) ? 1.0f : 0.0f;
            f.tokFeats[optSlot][4] = (dbCode == 3) ? 1.0f : 0.0f;
            f.tokFeats[optSlot][5] = (dbCode == 4) ? 1.0f : 0.0f;
            f.candMask[i] = 1.0f;
            f.candRefs[i][0] = i; f.candRefs[i][1] = optSlot; f.candRefs[i][2] = -1; f.candRefs[i][3] = vid;
            f.candFeats[i][0] = codeNorm;
            f.candFeats[i][1] = (code == 10) ? 1.0f : 0.0f;
            f.candFeats[i][2] = (dbCode == 1) ? 1.0f : 0.0f;
            f.candFeats[i][3] = (dbCode == 2) ? 1.0f : 0.0f;
            f.candFeats[i][4] = (dbCode == 3) ? 1.0f : 0.0f;
            f.candFeats[i][5] = (dbCode == 4) ? 1.0f : 0.0f;
            f.candFeats[i][6] = (dbCode > 0) ? 1.0f : 0.0f;
        }
        return f;
    }
}
