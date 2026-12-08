package com.stsai;

import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.cards.CardGroup;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.map.MapEdge;
import com.megacrit.cardcrawl.map.MapRoomNode;
import com.megacrit.cardcrawl.relics.AbstractRelic;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.rooms.*;
import com.megacrit.cardcrawl.ui.campfire.AbstractCampfireOption;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.*;

/**
 * Encodes the live game state and candidate decisions into the MacroScorer
 * (Epoch 6 Multi-Head architecture) input vector.
 *
 * Input Layout (860 dims = 491 global + 369 candidate descriptor):
 *   Global Observation (491 dims):
 *     [0..3]:    Scalars (cur_hp/200, max_hp/200, gold/1800, floor/60)
 *     [4..13]:   Boss Identity (10 bosses one-hot)
 *     [14..293]: Card counts in Master Deck (280 slots = 140 unique x 2)
 *     [294..471]: Relics owned (178 relic slots)
 *     [472..479]: Master Deck Macro Statistics (8 dims, see computeDeckStats)
 *     [480..482]: Keys owned (3 dims: Ruby, Emerald, Sapphire)
 *     [483..490]: Decayed Role Saturation Coverage (8 dims, see computeDeckRoleFeatures)
 *   Candidate Descriptor (369 dims):
 *     [0..4]:    Decision Type One-Hot (MAP=0, REST=1, SHOP=2, EVENT=3, CARD=4)
 *     [5..260]:  Card Vocabulary (256 dims, card reward & shop cards)
 *     [261..267]: Target Room Type (7 dims: M, E, R, $, ?, T, B)
 *     [268..274]: 1-step lookahead child room counts (7 dims)
 *     [275..281]: MLA2 (7 dims): DAG reachability features + flame elite flag
 *     [282..288]: Rest options (rest=0, smith=1, recall=2, lift=3, toke=4, dig=5, leave=6)
 *     [289..293]: Shop item types (card=0, relic=1, potion=2, purge=3, skip=4)
 *     [294]:     Shop item price / 999.0 (rest option value for REST/SMITH/...)
 *     [295..358]: Event ID One-Hot (64 events, indices 0..63)
 *     [359..366]: Event Option Index One-Hot (8 options)
 *     [367]:     Generic Skip/Pass/Leave flag
 *     [368]:     Candidate Card Upgraded flag (1.0 if upgraded, else 0.0)
 */
public final class MacroEncoder {

    public static final int OBS_CARD_CAP = 140;
    public static final int RELIC_BASE = 294;
    public static final int BASE_OBS_DIM = 472;
    public static final int STATS_DIM = 8;
    public static final int KEY_DIM = 3;
    public static final int ROLE_DIM = 8;
    public static final int OBS_DIM = BASE_OBS_DIM + STATS_DIM + KEY_DIM + ROLE_DIM; // 491
    public static final int OFF_CARD_UPG = 368;
    public static final int DESC_DIM = 369;
    public static final int INPUT_DIM = OBS_DIM + DESC_DIM;     // 860

    // Candidate Decision Types
    public static final int DT_MAP = 0;
    public static final int DT_REST = 1;
    public static final int DT_SHOP = 2;
    public static final int DT_EVENT = 3;
    public static final int DT_CARD = 4;

    // Descriptor Offsets
    public static final int OFF_DTYPE = 0;
    public static final int OFF_CARD = 5;
    public static final int VOCAB_CAP = 256;
    public static final int OFF_MROOM = OFF_CARD + VOCAB_CAP; // 261
    public static final int OFF_MLA1 = OFF_MROOM + 7;         // 268
    public static final int OFF_MLA2 = OFF_MLA1 + 7;          // 275
    public static final int OFF_REST = OFF_MLA2 + 7;          // 282
    public static final int OFF_SITEM = OFF_REST + 7;         // 289
    public static final int OFF_SPRICE = OFF_SITEM + 5;       // 294
    public static final int OFF_EVID = OFF_SPRICE + 1;        // 295
    public static final int OFF_EOPT = OFF_EVID + 64;         // 359
    public static final int OFF_PASS = OFF_EOPT + 8;          // 367

    private static final Map<String, Integer> CARD_VOCAB = new HashMap<>();
    private static final Map<String, Integer> CARD_VOCAB_NORM = new HashMap<>();
    private static final Map<String, Integer> EVENT_INDICES = new HashMap<>();
    /** Event names that failed to resolve and have already been reported. Guards
     *  the "unresolved event" warning so it is printed once per name, not once
     *  per decision frame. */
    private static final Set<String> WARNED_EVENT_NAMES = new HashSet<>();
    private static final Map<String, Integer> OBS_CARD_MAP = new HashMap<>();
    private static final Map<String, Integer> OBS_CARD_MAP_NORM = new HashMap<>();
    private static final Map<String, Integer> OBS_RELIC_MAP = new HashMap<>();
    private static final Map<String, Integer> OBS_RELIC_MAP_NORM = new HashMap<>();
    private static final Map<String, Integer> POTION_INDICES = new HashMap<>();
    private static final Map<String, int[]> CARD_ROLES_MAP = new HashMap<>();
    private static final double[] ROLE_TAUS = new double[]{3.0, 1.5, 3.5, 2.0, 2.5, 1.5, 2.0, 2.0};

    static {
        loadCardVocab();
        initEventIndices();
        loadObsCardMap();
        loadObsRelicMap();
        initPotionIndices();
        loadCardRoles();
    }

    private MacroEncoder() {}

    private static String normKey(String key) {
        if (key == null) return "";
        String base = key.split("\\+")[0].trim();
        return base.replace(" ", "").replace("_", "").replace("-", "").replace("'", "").replace(".", "").toLowerCase(Locale.ROOT);
    }

    private static void loadCardVocab() {
        try (InputStream is = MacroEncoder.class.getResourceAsStream("/macro_card_vocab.json")) {
            if (is != null) {
                BufferedReader r = new BufferedReader(new InputStreamReader(is, StandardCharsets.UTF_8));
                StringBuilder sb = new StringBuilder();
                String line;
                while ((line = r.readLine()) != null) sb.append(line);
                String json = sb.toString().trim();
                json = json.replace("{", "").replace("}", "").replace("\"", "");
                for (String entry : json.split(",")) {
                    String[] kv = entry.split(":");
                    if (kv.length == 2) {
                        String k = kv[0].trim();
                        int idx = Integer.parseInt(kv[1].trim());
                        CARD_VOCAB.put(k, idx);
                        CARD_VOCAB_NORM.put(normKey(k), idx);
                    }
                }
                System.out.println("[STS-AI] MacroEncoder loaded " + CARD_VOCAB.size() + " card vocab entries (" + CARD_VOCAB_NORM.size() + " norm).");
            }
        } catch (Throwable t) {
            System.out.println("[STS-AI] Warning: Could not load macro_card_vocab.json: " + t);
        }
    }

    private static void loadObsCardMap() {
        try (InputStream is = MacroEncoder.class.getResourceAsStream("/macro_obs_cards.json")) {
            if (is != null) {
                BufferedReader r = new BufferedReader(new InputStreamReader(is, StandardCharsets.UTF_8));
                StringBuilder sb = new StringBuilder();
                String line;
                while ((line = r.readLine()) != null) sb.append(line);
                String json = sb.toString().trim();
                json = json.replace("{", "").replace("}", "").replace("\"", "");
                for (String entry : json.split(",")) {
                    String[] kv = entry.split(":");
                    if (kv.length == 2) {
                        String k = kv[0].trim();
                        int idx = Integer.parseInt(kv[1].trim());
                        OBS_CARD_MAP.put(k, idx);
                        OBS_CARD_MAP_NORM.put(normKey(k), idx);
                    }
                }
                System.out.println("[STS-AI] MacroEncoder loaded " + OBS_CARD_MAP.size() + " obs card map entries (" + OBS_CARD_MAP_NORM.size() + " norm).");
            }
        } catch (Throwable t) {
            System.out.println("[STS-AI] Warning: Could not load macro_obs_cards.json: " + t);
        }
    }

    private static void loadObsRelicMap() {
        try (InputStream is = MacroEncoder.class.getResourceAsStream("/macro_obs_relics.json")) {
            if (is != null) {
                BufferedReader r = new BufferedReader(new InputStreamReader(is, StandardCharsets.UTF_8));
                StringBuilder sb = new StringBuilder();
                String line;
                while ((line = r.readLine()) != null) sb.append(line);
                String json = sb.toString().trim();
                json = json.replace("{", "").replace("}", "").replace("\"", "");
                for (String entry : json.split(",")) {
                    String[] kv = entry.split(":");
                    if (kv.length == 2) {
                        String k = kv[0].trim();
                        int idx = Integer.parseInt(kv[1].trim());
                        OBS_RELIC_MAP.put(k, idx);
                        OBS_RELIC_MAP_NORM.put(normKey(k), idx);
                    }
                }
                System.out.println("[STS-AI] MacroEncoder loaded " + OBS_RELIC_MAP.size() + " obs relic map entries (" + OBS_RELIC_MAP_NORM.size() + " norm).");
            }
        } catch (Throwable t) {
            System.out.println("[STS-AI] Warning: Could not load macro_obs_relics.json: " + t);
        }
    }

    private static void loadCardRoles() {
        try (InputStream is = MacroEncoder.class.getResourceAsStream("/card_roles.json")) {
            if (is != null) {
                com.google.gson.JsonObject root = new com.google.gson.JsonParser()
                        .parse(new InputStreamReader(is, StandardCharsets.UTF_8))
                        .getAsJsonObject();
                com.google.gson.JsonObject rolesObj = root.getAsJsonObject("roles");
                if (rolesObj != null) {
                    for (Map.Entry<String, com.google.gson.JsonElement> entry : rolesObj.entrySet()) {
                        com.google.gson.JsonArray arr = entry.getValue().getAsJsonArray();
                        int[] vec = new int[ROLE_DIM];
                        for (int i = 0; i < Math.min(ROLE_DIM, arr.size()); i++) {
                            vec[i] = arr.get(i).getAsInt();
                        }
                        CARD_ROLES_MAP.put(entry.getKey(), vec);
                    }
                }
                System.out.println("[STS-AI] MacroEncoder loaded " + CARD_ROLES_MAP.size() + " card role vectors.");
            }
        } catch (Throwable t) {
            System.out.println("[STS-AI] Warning: Could not load card_roles.json: " + t);
        }
    }

    public static int getLoadedCardRolesCount() {
        return CARD_ROLES_MAP.size();
    }

    /** Event-name key: lowercase letters/digits only.
     *
     *  Must collapse BOTH spellings of an event onto one key, because the caller
     *  hands us the live class simple name while the training engine keys off the
     *  human display name:
     *    "Bonfire Spirits" (Rust display)  == "BonfireSpirits" (Java class)
     *    "Vampires(?)" / "We Meet Again!"   == "Vampires" / "WeMeetAgain"
     *    "N'loth" / "The Moai Head"         == "Nloth" / "MoaiHead"
     *  Stripping every non-alphanumeric character does that in one place instead
     *  of enumerating punctuation variants in the alias table. */
    private static String normEventKey(String key) {
        if (key == null) return "";
        String lower = key.toLowerCase(Locale.ROOT);
        StringBuilder sb = new StringBuilder(lower.length());
        for (int i = 0; i < lower.length(); i++) {
            char ch = lower.charAt(i);
            if (Character.isLetterOrDigit(ch)) sb.append(ch);
        }
        return sb.toString();
    }

    private static void initEventIndices() {
        String[] events = {
            "invalid", "monster", "rest", "shop", "treasure", "neow event",
            "accursed blacksmith", "addict", "back to basics", "beggar", "big fish",
            "bonfire elementals", "colosseum", "cursed tome", "dead adventurer", "designer",
            "drug dealer", "duplicator", "face trader", "falling", "forgotten altar",
            "fountain of cleansing", "ghosts", "golden idol", "golden shrine", "golden wing",
            "knowing skull", "lab", "liars game", "living wall", "masked bandits",
            "match and keep", "mindbloom", "mushrooms", "mysterious sphere", "nest", "nloth",
            "note for yourself", "purifier", "scrap ooze", "secret portal", "sensory stone",
            "shining light", "the cleric", "the joust", "the library", "the mausoleum",
            "the moai head", "the woman in blue", "tomb of lord red mask", "transmorgrifier",
            "upgrade shrine", "vampires", "wemeetagain", "wheel of change", "winding halls",
            "world of goop"
        };
        // Canonical slots are 0..56; the Rust one-hot has 64 slots, so 57..63 are
        // spare and currently unallocated (Ssserpent shares slot 28 - see below).
        for (int i = 0; i < events.length; i++) {
            EVENT_INDICES.put(normEventKey(events[i]), i);
        }

        // Aliases for Java class simple names (event.getClass().getSimpleName()).
        EVENT_INDICES.put("gooppuddle", 56);
        EVENT_INDICES.put("cleric", 43);
        EVENT_INDICES.put("bonfire", 11);
        EVENT_INDICES.put("goldenidolevent", 23);
        EVENT_INDICES.put("goldshrine", 24);
        EVENT_INDICES.put("gremlinmatchgame", 31);
        EVENT_INDICES.put("gremlinwheelgame", 54);
        EVENT_INDICES.put("moaihead", 47);
        EVENT_INDICES.put("purificationshrine", 38);
        EVENT_INDICES.put("tombredmask", 49);
        EVENT_INDICES.put("transmogrifier", 50);
        EVENT_INDICES.put("womaninblue", 48);
        EVENT_INDICES.put("fountainofcurseremoval", 21);
        EVENT_INDICES.put("neow", 5);
        EVENT_INDICES.put("neowreward", 5);

        // ---- Human (Rust display-name) spellings -----------------------------
        // These are the display names the Rust engine puts on the same events
        // (slay_next/rust_engine/src/events.rs). Each one MUST land on the same
        // slot as the matching Java class simple name above, otherwise one side
        // encodes a slot the other side never saw in training (audit M1: 9 of 48
        // event rooms fell through to an all-zeros one-hot).
        //
        // Kept in lock-step with EVENT_NAME_ALIASES in
        // slay_next/training/train_coevolution.py — change both together.
        EVENT_INDICES.put("bonfirespirits", 11);       // EventId::BonfireSpirits == canonical "bonfire elementals"
        EVENT_INDICES.put("councilofghosts", 22);      // EventId::CouncilOfGhosts  == canonical "ghosts"
        EVENT_INDICES.put("nloth", 36);                // "N'loth"                == canonical "nloth"
        EVENT_INDICES.put("thelab", 27);               // EventId::TheLab         == canonical "lab"
        EVENT_INDICES.put("themysterioussphere", 34);  // EventId::TheMysteriousSphere == canonical "mysterious sphere"
        EVENT_INDICES.put("vampires", 52);             // "Vampires(?)"           == canonical "vampires"
        EVENT_INDICES.put("wemeetagain", 53);          // "We Meet Again!"       == canonical "wemeetagain"
        EVENT_INDICES.put("womaninblue", 48);          // "Woman in Blue"        == canonical "the woman in blue"
        EVENT_INDICES.put("colosseumpart2", 12);       // "Colosseum Part 2"     == canonical "colosseum"

        // Ssserpent: verified in
        // decompiled/com/megacrit/cardcrawl/events/exordium/Sssserpent.java:20,
        // which declares `ID = "Liars Game"` (image images/events/liarsGame.jpg).
        // The Rust engine's SsserpentHead event therefore IS the canonical Liars
        // Game event, so all four spellings share slot 28:
        //   "Ssserpent"      (Rust display name, 3 s)  -> sssserpent
        //   "SsserpentHead"  (Rust EventId)            -> sssserpenthead
        //   "Sssserpent"     (live Java class)         -> sssserpent
        // The previous "sssserpent" -> 28 alias was ALREADY CORRECT; only the
        // Rust/training side was broken (it emitted slot 0 = "invalid"). Slot 57
        // is deliberately left unallocated.
        EVENT_INDICES.put("ssserpent", 28);
        EVENT_INDICES.put("sssserpent", 28);
        EVENT_INDICES.put("ssserpenthead", 28);
        EVENT_INDICES.put("sssserpenthead", 28);
    }

    private static void initPotionIndices() {
        String[] potions = {
            "bloodpotion", "elixirpotion", "heartofiron", "firepotion", "blockpotion",
            "strengthpotion", "speedpotion", "energypotion", "explosivepotion", "fearpotion",
            "weakpotion", "attackpotion", "skillpotion", "powerpotion", "colorlesspotion",
            "regenpotion", "duplicationpotion", "distilledchaos", "liquidbronze", "gamblersbrew",
            "essenceofsteel", "ancientpotion", "cultistpotion", "fairyinabottle", "fruitjuice",
            "entropicbrew", "smokebomb", "unknownpotion",
            "dexteritypotion", "swiftpotion", "flexpotion", "blessingoftheforge",
            "liquidmemories", "sneckooil"
        };
        for (int i = 0; i < potions.length; i++) {
            POTION_INDICES.put(potions[i], i);
        }
        POTION_INDICES.put("steroidpotion", 30);
        POTION_INDICES.put("fairypotion", 23);
    }

    public static int getPotionIndex(String potionId) {
        if (potionId == null) return -1;
        String norm = potionId.replace(" ", "").replace("_", "").toLowerCase(Locale.ROOT);
        Integer idx = POTION_INDICES.get(norm);
        return idx != null ? idx : -1;
    }

    public static int getCardVocabIndex(String cardName) {
        if (cardName == null) return VOCAB_CAP - 1;
        Integer idx = CARD_VOCAB.get(cardName);
        if (idx != null) return idx;
        String cleanName = cardName.split("\\+")[0].trim();
        idx = CARD_VOCAB.get(cleanName);
        if (idx != null) return idx;
        idx = CARD_VOCAB_NORM.get(normKey(cleanName));
        if (idx != null) return idx;
        return VOCAB_CAP - 1;
    }

    public static int getCardVocabIndex(AbstractCard card) {
        if (card == null) return VOCAB_CAP - 1;
        if (card.cardID != null) {
            int idx = getCardVocabIndex(card.cardID);
            if (idx != VOCAB_CAP - 1) return idx;
        }
        return getCardVocabIndex(card.name);
    }

    public static int getRoomTypeIndex(AbstractRoom room) {
        if (room instanceof MonsterRoomElite) return 1;
        if (room instanceof RestRoom) return 2;
        if (room instanceof ShopRoom) return 3;
        if (room instanceof EventRoom) return 4;
        if (room instanceof TreasureRoom) return 5;
        if (room instanceof MonsterRoomBoss) return 6;
        return 0; // Standard MonsterRoom or default
    }

    public static float[] encodeGlobalObs(AbstractPlayer p) {
        return encodeGlobalObsWithoutCard(p, null);
    }

    public static float[] encodeGlobalObsWithoutCard(AbstractPlayer p, AbstractCard cExcluded) {
        float[] obs = new float[OBS_DIM];
        if (p == null) return obs;

        obs[0] = Math.min(1.0f, (float) p.currentHealth / 200.0f);
        obs[1] = Math.min(1.0f, (float) p.maxHealth / 200.0f);
        obs[2] = Math.min(1.0f, (float) p.gold / 1800.0f);
        obs[3] = Math.min(1.0f, (float) AbstractDungeon.floorNum / 60.0f);

        // Boss identity [4..13]
        String bKey = AbstractDungeon.bossKey != null ? AbstractDungeon.bossKey.toLowerCase(Locale.ROOT).replace(" ", "").replace("_", "") : "";
        int bossIdx = -1;
        if (bKey.contains("slime")) bossIdx = 0;
        else if (bKey.contains("hexaghost")) bossIdx = 1;
        else if (bKey.contains("guardian")) bossIdx = 2;
        else if (bKey.contains("champ")) bossIdx = 3;
        else if (bKey.contains("automaton")) bossIdx = 4;
        else if (bKey.contains("collector")) bossIdx = 5;
        else if (bKey.contains("timeeater")) bossIdx = 6;
        else if (bKey.contains("donu")) bossIdx = 7;
        else if (bKey.contains("awakened")) bossIdx = 8;
        else if (bKey.contains("heart")) bossIdx = 9;
        if (bossIdx >= 0) {
            obs[4 + bossIdx] = 1.0f;
        }

        // Master Deck Cards [14..293] (280 slots: 140 unique cards * 2 (unupgraded/upgraded))
        if (p.masterDeck != null && p.masterDeck.group != null) {
            boolean excluded = false;
            for (AbstractCard c : p.masterDeck.group) {
                if (c == null) continue;
                if (!excluded && c == cExcluded) {
                    excluded = true;
                    continue;
                }
                Integer slot = null;
                if (c.cardID != null) slot = OBS_CARD_MAP.get(c.cardID);
                if (slot == null && c.name != null) slot = OBS_CARD_MAP.get(c.name);
                if (slot == null && c.cardID != null) slot = OBS_CARD_MAP_NORM.get(normKey(c.cardID));
                if (slot == null && c.name != null) slot = OBS_CARD_MAP_NORM.get(normKey(c.name));
                if (slot != null && slot >= 0 && slot < OBS_CARD_CAP) {
                    int encodeIdx = 14 + slot * 2 + (c.upgraded ? 1 : 0);
                    obs[encodeIdx] = Math.min(1.0f, obs[encodeIdx] + (1.0f / 7.0f));
                }
            }
        }

        // Relics [294..471] (178 slots)
        if (p.relics != null) {
            for (AbstractRelic r : p.relics) {
                if (r == null) continue;
                Integer rSlot = null;
                if (r.relicId != null) rSlot = OBS_RELIC_MAP.get(r.relicId);
                if (rSlot == null && r.relicId != null) rSlot = OBS_RELIC_MAP_NORM.get(normKey(r.relicId));
                if (rSlot == null && r.name != null) rSlot = OBS_RELIC_MAP.get(r.name);
                if (rSlot == null && r.name != null) rSlot = OBS_RELIC_MAP_NORM.get(normKey(r.name));
                if (rSlot != null && rSlot >= 0 && rSlot < 178) {
                    obs[RELIC_BASE + rSlot] = 1.0f;
                }
            }
        }

        // Master Deck Macro Statistics [472..479] (8 dims)
        if (p.masterDeck != null) {
            float[] stats = computeDeckStatsWithoutCard(p.masterDeck, cExcluded);
            System.arraycopy(stats, 0, obs, BASE_OBS_DIM, STATS_DIM);
        }

        // Keys Owned [480..482] (3 dims: Ruby, Emerald, Sapphire)
        int keyBase = BASE_OBS_DIM + STATS_DIM;
        obs[keyBase] = Settings.hasRubyKey ? 1.0f : 0.0f;
        obs[keyBase + 1] = Settings.hasEmeraldKey ? 1.0f : 0.0f;
        obs[keyBase + 2] = Settings.hasSapphireKey ? 1.0f : 0.0f;

        // Decayed Role Saturation Coverage [483..490] (8 dims)
        if (p.masterDeck != null) {
            float[] roles = computeDeckRoleFeaturesWithoutCard(p.masterDeck, cExcluded);
            System.arraycopy(roles, 0, obs, keyBase + KEY_DIM, ROLE_DIM);
        }

        return obs;
    }

    public static float[] computeDeckRoleFeaturesWithoutCard(CardGroup masterDeck, AbstractCard cExcluded) {
        float[] out = new float[ROLE_DIM];
        if (masterDeck == null || masterDeck.group == null || masterDeck.group.isEmpty()) {
            return out;
        }
        double[] sums = new double[ROLE_DIM];
        boolean excluded = false;
        for (AbstractCard c : masterDeck.group) {
            if (c == null) continue;
            if (!excluded && c == cExcluded) {
                excluded = true;
                continue;
            }
            String clean = c.cardID != null ? normKey(c.cardID) : (c.name != null ? normKey(c.name) : "");
            int[] rVec = CARD_ROLES_MAP.get(clean);
            if (rVec == null) continue;
            double w = c.upgraded ? 1.3 : 1.0;
            for (int r = 0; r < ROLE_DIM; r++) {
                if (rVec[r] != 0) {
                    sums[r] += w;
                }
            }
        }
        for (int r = 0; r < ROLE_DIM; r++) {
            out[r] = (float) (1.0 - Math.exp(-sums[r] / ROLE_TAUS[r]));
        }
        return out;
    }

    public static float[] computeDeckRoleFeaturesByNames(Collection<String> cardNames) {
        float[] out = new float[ROLE_DIM];
        if (cardNames == null || cardNames.isEmpty()) {
            return out;
        }
        double[] sums = new double[ROLE_DIM];
        for (String name : cardNames) {
            if (name == null || name.isEmpty()) continue;
            String clean = normKey(name);
            int[] rVec = CARD_ROLES_MAP.get(clean);
            if (rVec == null) continue;
            double w = name.contains("+") ? 1.3 : 1.0;
            for (int r = 0; r < ROLE_DIM; r++) {
                if (rVec[r] != 0) {
                    sums[r] += w;
                }
            }
        }
        for (int r = 0; r < ROLE_DIM; r++) {
            out[r] = (float) (1.0 - Math.exp(-sums[r] / ROLE_TAUS[r]));
        }
        return out;
    }

    private static final Set<String> STARTER_STRIKES_AND_DEFENDS = new HashSet<>(Arrays.asList(
        "striker", "strikeg", "strikeb", "strikep", "strike",
        "defendr", "defendg", "defendb", "defendp", "defend"
    ));

    public static float[] computeDeckStats(CardGroup masterDeck) {
        return computeDeckStatsWithoutCard(masterDeck, null);
    }

    public static float[] computeDeckStatsWithoutCard(CardGroup masterDeck, AbstractCard cExcluded) {
        float[] stats = new float[STATS_DIM];
        if (masterDeck == null || masterDeck.group == null || masterDeck.group.isEmpty()) {
            return stats;
        }
        int totalCards = masterDeck.group.size();
        int n = cExcluded != null ? Math.max(1, totalCards - 1) : totalCards;
        float nF32 = (float) n;

        int attacks = 0, skills = 0, powers = 0, starterAndCurse = 0, upgraded = 0, draws = 0;
        int totalCost = 0, costableCards = 0;

        boolean excluded = false;
        for (AbstractCard c : masterDeck.group) {
            if (c == null) continue;
            if (!excluded && c == cExcluded) {
                excluded = true;
                continue;
            }
            boolean isCurseOrStatus = (c.type == AbstractCard.CardType.CURSE || c.type == AbstractCard.CardType.STATUS);
            if (c.type == AbstractCard.CardType.ATTACK) attacks++;
            else if (c.type == AbstractCard.CardType.SKILL) skills++;
            else if (c.type == AbstractCard.CardType.POWER) powers++;

            if (c.upgraded) upgraded++;

            String clean = c.cardID != null ? c.cardID.toLowerCase(Locale.ROOT).replace(" ", "").replace("_", "").replace("-", "").replace("'", "").replace(".", "") : "";
            boolean isStarter = STARTER_STRIKES_AND_DEFENDS.contains(clean);
            if (isStarter || isCurseOrStatus) {
                starterAndCurse++;
            }

            if (isDrawCard(clean)) draws++;

            int cost = getCanonicalStaticCost(clean, c.cost, c.upgraded, c.type);
            if (cost >= 0) {
                totalCost += cost;
                costableCards++;
            }
        }

        stats[0] = Math.min(1.0f, (float) n / 50.0f);
        stats[1] = (float) attacks / nF32;
        stats[2] = (float) skills / nF32;
        stats[3] = (float) powers / nF32;
        stats[4] = (float) starterAndCurse / nF32;
        stats[5] = (float) upgraded / nF32;
        stats[6] = costableCards > 0 ? Math.min(1.0f, (float) totalCost / ((float) costableCards * 3.0f)) : 0.0f;
        stats[7] = (float) draws / nF32;

        return stats;
    }

    private static boolean isDrawCard(String clean) {
        return clean.equals("pommelstrike") || clean.equals("shrugitoff") || clean.equals("battletrance")
            || clean.equals("offering") || clean.equals("warcry") || clean.equals("burningpact")
            || clean.equals("dropkick") || clean.equals("finesse") || clean.equals("flashofsteel")
            || clean.equals("masterofstrategy") || clean.equals("impatience") || clean.equals("thinkingahead")
            || clean.equals("secrettechnique") || clean.equals("secretweapon") || clean.equals("deepbreath")
            || clean.equals("violence");
    }

    private static int getCanonicalStaticCost(String clean, int rawCost, boolean upgraded, AbstractCard.CardType type) {
        if (clean.equals("whirlwind") || clean.equals("transmutation")) return 3;
        if (clean.equals("bloodforblood")) return upgraded ? 3 : 4;
        if (clean.equals("havoc")) return upgraded ? 0 : 1;
        if (clean.equals("infernalblade")) return upgraded ? 0 : 1;
        if (type == AbstractCard.CardType.CURSE || type == AbstractCard.CardType.STATUS) {
            if (clean.equals("pride") || clean.equals("slimed")) return 1;
            return -1;
        }
        return Math.max(0, rawCost);
    }

    public static class ReachabilityResult {
        public int elites = 0;
        public int rests = 0;
        public int shops = 0;
        public int monsters = 0;
        public int events = 0;
        public int pathCount = 0;
    }

    public static ReachabilityResult computeReachability(MapRoomNode startNode) {
        ReachabilityResult res = new ReachabilityResult();
        if (startNode == null || AbstractDungeon.map == null) return res;

        Set<MapRoomNode> visited = new HashSet<>();
        Queue<MapRoomNode> queue = new ArrayDeque<>();
        visited.add(startNode);
        queue.add(startNode);

        while (!queue.isEmpty()) {
            MapRoomNode curr = queue.poll();
            if (curr.room instanceof MonsterRoomElite) res.elites++;
            else if (curr.room instanceof RestRoom) res.rests++;
            else if (curr.room instanceof ShopRoom) res.shops++;
            else if (curr.room instanceof EventRoom) res.events++;
            else if (curr.room instanceof MonsterRoom) res.monsters++;

            for (MapRoomNode child : getChildren(curr)) {
                if (child != null && !visited.contains(child)) {
                    visited.add(child);
                    queue.add(child);
                }
            }
        }

        Map<MapRoomNode, Integer> paths = new HashMap<>();
        paths.put(startNode, 1);
        for (int y = startNode.y; y < AbstractDungeon.map.size(); y++) {
            ArrayList<MapRoomNode> row = AbstractDungeon.map.get(y);
            if (row == null) continue;
            for (MapRoomNode node : row) {
                if (node == null) continue;
                int p = paths.getOrDefault(node, 0);
                if (p > 0) {
                    for (MapRoomNode child : getChildren(node)) {
                        paths.put(child, paths.getOrDefault(child, 0) + p);
                    }
                }
            }
        }
        int totalToTop = 0;
        if (!AbstractDungeon.map.isEmpty()) {
            ArrayList<MapRoomNode> topRow = AbstractDungeon.map.get(AbstractDungeon.map.size() - 1);
            if (topRow != null) {
                for (MapRoomNode tn : topRow) {
                    totalToTop += paths.getOrDefault(tn, 0);
                }
            }
        }
        res.pathCount = totalToTop;
        return res;
    }

    public static float[] buildInputVector(float[] globalObs, float[] desc) {
        float[] full = new float[INPUT_DIM];
        System.arraycopy(globalObs, 0, full, 0, OBS_DIM);
        System.arraycopy(desc, 0, full, OBS_DIM, DESC_DIM);
        return full;
    }

    public static float[] encodeMapCandidate(MapRoomNode targetNode) {
        float[] d = new float[DESC_DIM];
        d[OFF_DTYPE + DT_MAP] = 1.0f;
        if (targetNode == null) return d;

        int ri = getRoomTypeIndex(targetNode.room);
        d[OFF_MROOM + ri] = 1.0f;

        // 1-step lookahead children
        List<MapRoomNode> children = getChildren(targetNode);
        for (MapRoomNode c : children) {
            int cri = getRoomTypeIndex(c.room);
            d[OFF_MLA1 + cri] += 1.0f;
        }

        // Resolution 3: Pure DAG topological reachability features (Zero-bias graph facts)
        // Losslessly replaces old myopic 2-step lookahead at OFF_MLA2 [275..281]
        float[] dagFeats = computeDagFeatures(targetNode);
        for (int i = 0; i < 6; i++) {
            d[OFF_MLA2 + i] = dagFeats[i];
        }
        d[OFF_MLA2 + 6] = (targetNode != null && targetNode.hasEmeraldKey) ? 1.0f : 0.0f;
        return d;
    }

    public static float[] computeDagFeatures(MapRoomNode startNode) {
        float[] feats = new float[6];
        if (startNode == null || AbstractDungeon.map == null) return feats;

        int startY = startNode.y;
        Set<MapRoomNode> visited = new HashSet<>();
        Queue<MapRoomNode> queue = new ArrayDeque<>();
        visited.add(startNode);
        queue.add(startNode);

        int reachableShops = 0;
        int reachableRests = 0;
        int minShopDist = 15;
        int minRestDist = 15;

        while (!queue.isEmpty()) {
            MapRoomNode curr = queue.poll();
            int rt = getRoomTypeIndex(curr.room);
            int dist = Math.max(0, curr.y - startY);
            if (rt == 3) { // Shop
                reachableShops++;
                if (dist < minShopDist) minShopDist = dist;
            } else if (rt == 2) { // Rest
                reachableRests++;
                if (dist < minRestDist) minRestDist = dist;
            }
            for (MapRoomNode child : getChildren(curr)) {
                if (child != null && visited.add(child)) {
                    queue.add(child);
                }
            }
        }

        // Backward DP for min/max elites ahead
        Map<MapRoomNode, Integer> minElites = new HashMap<>();
        Map<MapRoomNode, Integer> maxElites = new HashMap<>();

        int maxFloor = AbstractDungeon.map.size(); // typically 15
        for (int y = maxFloor - 1; y >= startY; y--) {
            ArrayList<MapRoomNode> row = AbstractDungeon.map.get(y);
            if (row == null) continue;
            for (MapRoomNode node : row) {
                if (node == null || !visited.contains(node)) continue;
                int isElite = (getRoomTypeIndex(node.room) == 1) ? 1 : 0;
                List<MapRoomNode> validChildren = new ArrayList<>();
                for (MapRoomNode child : getChildren(node)) {
                    if (child != null && visited.contains(child)) {
                        validChildren.add(child);
                    }
                }
                if (validChildren.isEmpty()) {
                    minElites.put(node, isElite);
                    maxElites.put(node, isElite);
                } else {
                    int cMin = Integer.MAX_VALUE;
                    int cMax = 0;
                    for (MapRoomNode c : validChildren) {
                        cMin = Math.min(cMin, minElites.getOrDefault(c, 0));
                        cMax = Math.max(cMax, maxElites.getOrDefault(c, 0));
                    }
                    minElites.put(node, isElite + (cMin == Integer.MAX_VALUE ? 0 : cMin));
                    maxElites.put(node, isElite + cMax);
                }
            }
        }

        int minE = minElites.getOrDefault(startNode, 0);
        int maxE = maxElites.getOrDefault(startNode, 0);

        feats[0] = Math.min(1.0f, (float) minE / 5.0f);
        feats[1] = Math.min(1.0f, (float) maxE / 5.0f);
        feats[2] = Math.min(1.0f, (float) minShopDist / 15.0f);
        feats[3] = Math.min(1.0f, (float) minRestDist / 15.0f);
        feats[4] = Math.min(1.0f, (float) reachableShops / 4.0f);
        feats[5] = Math.min(1.0f, (float) reachableRests / 4.0f);

        return feats;
    }

    private static List<MapRoomNode> getChildren(MapRoomNode node) {
        List<MapRoomNode> list = new ArrayList<>();
        if (node == null || node.getEdges() == null || AbstractDungeon.map == null) return list;
        for (MapEdge edge : node.getEdges()) {
            if (edge.dstY >= 0 && edge.dstY < AbstractDungeon.map.size()) {
                ArrayList<MapRoomNode> row = AbstractDungeon.map.get(edge.dstY);
                if (row != null && edge.dstX >= 0 && edge.dstX < row.size()) {
                    MapRoomNode target = row.get(edge.dstX);
                    if (target != null && target.room != null) {
                        list.add(target);
                    }
                }
            }
        }
        return list;
    }

    public static float[] encodeCardCandidate(AbstractCard card, boolean isSkip) {
        float[] d = new float[DESC_DIM];
        d[OFF_DTYPE + DT_CARD] = 1.0f;
        if (isSkip || card == null) {
            d[OFF_PASS] = 1.0f;
            return d;
        }
        int idx = getCardVocabIndex(card);
        d[OFF_CARD + idx] = 1.0f;
        d[OFF_CARD_UPG] = card.upgraded ? 1.0f : 0.0f;
        return d;
    }

    public static float[] encodeCardCandidateByName(String cardName, boolean isSkip) {
        float[] d = new float[DESC_DIM];
        d[OFF_DTYPE + DT_CARD] = 1.0f;
        if (isSkip || cardName == null || "SKIP".equalsIgnoreCase(cardName)) {
            d[OFF_PASS] = 1.0f;
            return d;
        }
        int idx = getCardVocabIndex(cardName);
        d[OFF_CARD + idx] = 1.0f;
        d[OFF_CARD_UPG] = cardName.contains("+") ? 1.0f : 0.0f;
        return d;
    }

    public static int getCampfireOptionIndex(AbstractCampfireOption opt) {
        if (opt == null) return -1;
        String name = opt.getClass().getSimpleName();
        if (name.equals("RestOption")) return 0;
        if (name.equals("SmithOption")) return 1;
        if (name.equals("RecallOption")) return 2;
        if (name.equals("LiftOption")) return 3;
        if (name.equals("TokeOption")) return 4;
        if (name.equals("DigOption")) return 5;
        return -1;
    }

    public static float[] encodeRestCandidate(int optionIdx, AbstractPlayer p) {
        float[] d = new float[DESC_DIM];
        d[OFF_DTYPE + DT_REST] = 1.0f;
        if (optionIdx >= 0 && optionIdx < 7) {
            d[OFF_REST + optionIdx] = 1.0f;
        }
        if (p != null && p.maxHealth > 0) {
            if (optionIdx == 0) { // REST
                float heal = Math.min(1.0f, Math.max(0.0f, (float)(p.maxHealth - p.currentHealth) / (float)p.maxHealth));
                d[OFF_SPRICE] = heal;
            } else if (optionIdx == 1) { // SMITH
                int upgradable = 0;
                int total = (p.masterDeck != null && p.masterDeck.size() > 0) ? p.masterDeck.size() : 1;
                if (p.masterDeck != null && p.masterDeck.group != null) {
                    for (AbstractCard c : p.masterDeck.group) {
                        if (c != null && c.canUpgrade()) upgradable++;
                    }
                }
                d[OFF_SPRICE] = Math.min(1.0f, (float) upgradable / (float) total);
            } else if (optionIdx == 2) { // RECALL (Ruby Key)
                d[OFF_SPRICE] = Math.min(1.0f, (float) AbstractDungeon.floorNum / 50.0f);
            } else if (optionIdx == 3) { // LIFT (Girya)
                AbstractRelic girya = p.getRelic("Girya");
                int count = (girya != null) ? girya.counter : 0;
                d[OFF_SPRICE] = Math.max(0.0f, (3.0f - count) / 3.0f);
            } else if (optionIdx == 4) { // TOKE (Peace Pipe)
                int basic = 0;
                int total = (p.masterDeck != null && p.masterDeck.size() > 0) ? p.masterDeck.size() : 1;
                if (p.masterDeck != null && p.masterDeck.group != null) {
                    for (AbstractCard c : p.masterDeck.group) {
                        if (c != null && (c.hasTag(AbstractCard.CardTags.STARTER_STRIKE) || c.hasTag(AbstractCard.CardTags.STARTER_DEFEND) || c.type == AbstractCard.CardType.CURSE)) {
                            basic++;
                        }
                    }
                }
                d[OFF_SPRICE] = Math.min(1.0f, (float) basic / (float) total);
            } else if (optionIdx == 5) { // DIG (Shovel)
                d[OFF_SPRICE] = 1.0f;
            }
        }
        return d;
    }

    public static float[] encodeRestCandidate(int optionIdx) {
        return encodeRestCandidate(optionIdx, AbstractDungeon.player);
    }

    public static float[] encodeShopCandidate(int itemType, AbstractCard card, int price, boolean isLeave) {
        return encodeShopCandidate(itemType, card, null, null, price, isLeave);
    }

    public static float[] encodeShopCandidate(int itemType, AbstractCard card, String relicName, String potionId, int price, boolean isLeave) {
        float[] d = new float[DESC_DIM];
        d[OFF_DTYPE + DT_SHOP] = 1.0f;
        if (isLeave) {
            d[OFF_SITEM + 4] = 1.0f; // SKIP/LEAVE
            d[OFF_PASS] = 1.0f;
            return d;
        }
        if (itemType >= 0 && itemType < 5) {
            d[OFF_SITEM + itemType] = 1.0f;
        }
        // Universal entity slot in OFF_CARD [5..260] (256-dim space):
        if (itemType == 0 && card != null) {
            int idx = getCardVocabIndex(card);
            d[OFF_CARD + idx] = 1.0f;
            d[OFF_CARD_UPG] = card.upgraded ? 1.0f : 0.0f;
        } else if (itemType == 1 && relicName != null) {
            Integer rIdx = OBS_RELIC_MAP.get(relicName);
            if (rIdx == null) {
                rIdx = OBS_RELIC_MAP_NORM.get(normKey(relicName));
            }
            if (rIdx != null && rIdx >= 0 && rIdx < VOCAB_CAP) {
                d[OFF_CARD + rIdx] = 1.0f;
            }
        } else if (itemType == 2 && potionId != null) {
            int pIdx = getPotionIndex(potionId);
            if (pIdx >= 0 && pIdx < VOCAB_CAP) {
                d[OFF_CARD + pIdx] = 1.0f;
            }
        } else if (itemType == 3 && card != null) {
            int idx = getCardVocabIndex(card);
            d[OFF_CARD + idx] = 1.0f;
            d[OFF_CARD_UPG] = card.upgraded ? 1.0f : 0.0f;
        }
        d[OFF_SPRICE] = Math.min(1.0f, Math.max(0.0f, (float) price / 999.0f));
        return d;
    }

    public static float[] encodeChestRelicCandidate(String relicName) {
        float[] d = new float[DESC_DIM];
        d[OFF_DTYPE + DT_SHOP] = 1.0f;
        d[OFF_SITEM + 1] = 1.0f; // Relic item
        if (relicName != null) {
            Integer rIdx = OBS_RELIC_MAP.get(relicName);
            if (rIdx == null) {
                rIdx = OBS_RELIC_MAP_NORM.get(normKey(relicName));
            }
            if (rIdx != null && rIdx >= 0 && rIdx < VOCAB_CAP) {
                d[OFF_CARD + rIdx] = 1.0f;
            }
        }
        d[OFF_SPRICE] = 0.0f;
        return d;
    }

    public static final int SAPPHIRE_KEY_RELIC_SLOT = 178;

    public static float[] encodeChestKeyCandidate() {
        float[] d = new float[DESC_DIM];
        d[OFF_DTYPE + DT_SHOP] = 1.0f;
        d[OFF_SITEM + 1] = 1.0f; // Relic/Item reward choice in treasure chest
        d[OFF_CARD + SAPPHIRE_KEY_RELIC_SLOT] = 1.0f; // Dedicated Sapphire Key feature bit (slot 178)
        d[OFF_SPRICE] = 0.0f;
        // OFF_PASS is strictly 0.0f (NOT a pass/skip, but claiming the key)
        return d;
    }

    public static float[] encodeEventCandidate(String eventName, int optionIdx, boolean isLeave) {
        return encodeEventCandidate(eventName, optionIdx, isLeave, AbstractDungeon.player);
    }

    public static float[] encodeEventCandidate(String eventName, int optionIdx, boolean isLeave, AbstractPlayer p) {
        float[] d = new float[DESC_DIM];
        d[OFF_DTYPE + DT_EVENT] = 1.0f;
        if (isLeave) {
            d[OFF_PASS] = 1.0f;
        }
        if (eventName != null) {
            String norm = normEventKey(eventName);
            Integer evIdx = EVENT_INDICES.get(norm);
            if (evIdx != null && evIdx >= 0 && evIdx < 64) {
                d[OFF_EVID + evIdx] = 1.0f;
            } else if (WARNED_EVENT_NAMES.add(norm)) {
                // Audit M1: a missing alias used to silently produce an all-zeros
                // event one-hot (a feature value the network never saw in
                // training). Warn ONCE per name so it is visible in the game log
                // without spamming it every frame.
                System.out.println("[STS-AI] MacroEncoder: UNRESOLVED event name \"" + eventName
                        + "\" (key=\"" + norm + "\") -> all-zeros event one-hot; add an alias to "
                        + "initEventIndices() and keep it in lock-step with EVENT_NAME_ALIASES in "
                        + "slay_next/training/train_coevolution.py");
            }
        }
        if (optionIdx >= 0 && optionIdx < 8) {
            d[OFF_EOPT + optionIdx] = 1.0f;
        }

        // Contextual survival injection into idle slice [261..288] (28 dims):
        if (p != null) {
            float curHp = p.currentHealth;
            float maxHp = Math.max(1, p.maxHealth);
            d[261] = Math.min(1.0f, Math.max(0.0f, curHp / maxHp)); // hp_ratio
            d[262] = Math.min(1.0f, Math.max(0.0f, (float) p.gold / 1800.0f)); // gold_ratio

            int curseCount = 0;
            boolean hasRemovableCurse = false;
            boolean[] curseFlags = new boolean[12];
            if (p.masterDeck != null) {
                for (AbstractCard c : p.masterDeck.group) {
                    if (c.type == AbstractCard.CardType.CURSE) {
                        curseCount++;
                        if (!"Necronomicurse".equals(c.cardID) && !"AscendersBane".equals(c.cardID) && !"CurseOfTheBell".equals(c.cardID)) {
                            hasRemovableCurse = true;
                        }
                        String cid = c.cardID;
                        if ("Pain".equals(cid)) curseFlags[0] = true;
                        else if ("Regret".equals(cid)) curseFlags[1] = true;
                        else if ("Doubt".equals(cid)) curseFlags[2] = true;
                        else if ("Shame".equals(cid)) curseFlags[3] = true;
                        else if ("Writhe".equals(cid)) curseFlags[4] = true;
                        else if ("Decay".equals(cid)) curseFlags[5] = true;
                        else if ("Clumsy".equals(cid)) curseFlags[6] = true;
                        else if ("Parasite".equals(cid)) curseFlags[7] = true;
                        else if ("CurseOfTheBell".equals(cid)) curseFlags[8] = true;
                        else if ("Normality".equals(cid)) curseFlags[9] = true;
                        else if ("Injury".equals(cid)) curseFlags[10] = true;
                        else if ("Necronomicurse".equals(cid)) curseFlags[11] = true;
                    }
                }
            }
            d[263] = Math.min(1.0f, (float) curseCount / 10.0f);
            d[264] = hasRemovableCurse ? 1.0f : 0.0f;
            d[265] = p.hasRelic("Omamori") ? 1.0f : 0.0f;
            d[266] = p.hasRelic("Golden Idol") ? 1.0f : 0.0f;
            d[267] = p.hasRelic("Red Mask") ? 1.0f : 0.0f;
            d[268] = p.hasRelic("Mark of the Bloom") ? 1.0f : 0.0f;

            for (int i = 0; i < 12; i++) {
                if (curseFlags[i]) {
                    d[270 + i] = 1.0f;
                }
            }
        }
        return d;
    }
}
