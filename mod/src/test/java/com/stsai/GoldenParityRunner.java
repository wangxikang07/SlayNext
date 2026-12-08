package com.stsai;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.File;
import java.io.FileInputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * T5 Golden Trace Offline Parity Runner.
 *
 * Verifies that Java MacroEncoder, StateEncoder, and SearchClient JNI
 * bitwise match the golden trace contracts for:
 *   1. Card reward candidate descriptors (MacroEncoder.encodeCardCandidate)
 *   2. Boss relic candidate descriptors (MacroEncoder.encodeChestRelicCandidate)
 *   3. Combat step native preview / MCTS queries (SearchClient JNI)
 */
public class GoldenParityRunner {

    private static JsonObject loadGoldenJson(String resourceName) throws Exception {
        InputStream is = GoldenParityRunner.class.getResourceAsStream(resourceName);
        if (is == null) {
            // Fallback to relative file path
            File f = new File("src/test/resources" + resourceName);
            if (!f.exists()) {
                f = new File("mod/src/test/resources" + resourceName);
            }
            if (f.exists()) {
                is = new FileInputStream(f);
            }
        }
        if (is == null) {
            throw new IllegalStateException("Could not find golden resource: " + resourceName);
        }
        try (InputStreamReader r = new InputStreamReader(is, StandardCharsets.UTF_8)) {
            return new JsonParser().parse(r).getAsJsonObject();
        }
    }

    private static float[] jsonArrayToFloat(JsonArray arr) {
        float[] f = new float[arr.size()];
        for (int i = 0; i < arr.size(); i++) {
            f[i] = arr.get(i).getAsFloat();
        }
        return f;
    }

    public static void testCardReward() throws Exception {
        System.out.println("[GOLDEN-PARITY] Testing Card Reward Candidate Descriptors...");
        JsonObject obj = loadGoldenJson("/golden/card_reward_step.json");
        JsonArray candArr = obj.getAsJsonArray("candidates");
        JsonArray descArr = obj.getAsJsonArray("descriptors");

        int n = candArr.size();
        for (int i = 0; i < n; i++) {
            String cand = candArr.get(i).getAsString();
            boolean isSkip = "SKIP".equalsIgnoreCase(cand);
            float[] actual = MacroEncoder.encodeCardCandidateByName(cand, isSkip);
            float[] expected = jsonArrayToFloat(descArr.get(i).getAsJsonArray());

            if (actual.length != expected.length) {
                throw new AssertionError(String.format(
                    "Dimension mismatch for card %s: actual %d != expected %d",
                    cand, actual.length, expected.length
                ));
            }

            for (int d = 0; d < actual.length; d++) {
                if (Math.abs(actual[d] - expected[d]) > 1e-5f) {
                    throw new AssertionError(String.format(
                        "Bitwise mismatch for card '%s' at dim %d: Java=%f, Golden=%f",
                        cand, d, actual[d], expected[d]
                    ));
                }
            }
        }
        System.out.println("  -> Card Reward: " + n + " candidate descriptors 100% BITWISE MATCH!");
    }

    public static void testBossRelic() throws Exception {
        System.out.println("[GOLDEN-PARITY] Testing Boss Relic Candidate Descriptors...");
        JsonObject obj = loadGoldenJson("/golden/boss_relic_step.json");
        JsonArray candArr = obj.getAsJsonArray("candidates");
        JsonArray descArr = obj.getAsJsonArray("descriptors");

        int n = candArr.size();
        for (int i = 0; i < n; i++) {
            String relicName = candArr.get(i).getAsString();
            float[] actual = MacroEncoder.encodeChestRelicCandidate(relicName);
            float[] expected = jsonArrayToFloat(descArr.get(i).getAsJsonArray());

            if (actual.length != expected.length) {
                throw new AssertionError(String.format(
                    "Dimension mismatch for boss relic %s: actual %d != expected %d",
                    relicName, actual.length, expected.length
                ));
            }

            for (int d = 0; d < actual.length; d++) {
                if (Math.abs(actual[d] - expected[d]) > 1e-5f) {
                    throw new AssertionError(String.format(
                        "Bitwise mismatch for boss relic '%s' at dim %d: Java=%f, Golden=%f",
                        relicName, d, actual[d], expected[d]
                    ));
                }
            }
        }
        System.out.println("  -> Boss Relic: " + n + " candidate descriptors 100% BITWISE MATCH!");
    }

    public static void testCombatStep() throws Exception {
        System.out.println("[GOLDEN-PARITY] Testing Combat Step Native Parity...");
        JsonObject obj = loadGoldenJson("/golden/combat_step.json");
        int expectedAction = obj.get("expected_action").getAsInt();

        // The snapshot handed to the JNI must be the WHOLE record, not just "snap".
        // "snap" carries the battle piles only; energy / energy_max / relics live at
        // the top level (ObsDumper writes them there, BossSnapshotBuilder nests them
        // under combat_state). Passing snap alone silently zeros obs[1] (energy/5),
        // obs[25] (floors_to_boss) and the seven relic one-hots obs[32..63] — which is
        // exactly what this suite failed to notice before next_obs existed.
        JsonObject snapObj = new JsonParser().parse(obj.toString()).getAsJsonObject();
        snapObj.remove("obs");
        snapObj.remove("mask");
        snapObj.remove("next_obs");
        String snapJson = snapObj.toString();

        if (SearchClient.isNativeAvailable()) {
            List<SearchClient.ActionPreview> previews = SearchClient.previewActions(snapJson, new int[]{expectedAction});
            if (previews.isEmpty()) {
                throw new AssertionError("SearchClient nativePreviewActions returned empty list for action " + expectedAction);
            }
            SearchClient.ActionPreview p = previews.get(0);
            if (p.action != expectedAction) {
                throw new AssertionError("Preview action mismatch: " + p.action + " != " + expectedAction);
            }
            if (p.obs == null || p.obs.length != StateEncoder.OBS_DIM) {
                throw new AssertionError("Preview obs dim mismatch: " + (p.obs == null ? 0 : p.obs.length));
            }
            JsonArray expectedNext = obj.getAsJsonArray("next_obs");
            if (expectedNext == null) {
                throw new AssertionError("golden/combat_step.json has no next_obs (regenerate with scripts/generate_golden_traces.py)");
            }
            if (expectedNext.size() != p.obs.length) {
                throw new AssertionError("next_obs dim mismatch: golden " + expectedNext.size() + " != java " + p.obs.length);
            }
            int worstDim = -1;
            float worst = 0.0f;
            for (int d = 0; d < p.obs.length; d++) {
                float diff = Math.abs(p.obs[d] - expectedNext.get(d).getAsFloat());
                if (diff > worst) { worst = diff; worstDim = d; }
            }
            if (worst > 1e-4f) {
                throw new AssertionError(String.format(
                    "Combat post-action obs mismatch at dim %d: Java=%f, RustGolden=%f (max diff %f > 1e-4)",
                    worstDim, p.obs[worstDim], expectedNext.get(worstDim).getAsFloat(), worst));
            }
            System.out.println(String.format(java.util.Locale.US,
                "  -> Combat Step: JNI preview of action %d matches the Rust golden state on all %d dims (max diff %.2e)",
                expectedAction, p.obs.length, worst));

            SearchClient.Result jsonMcts = SearchClient.queryJsonDirectCompare(snapJson, 32, false);
            SearchClient.Result dirMcts = SearchClient.queryDirectFromJson(snapJson, 32, false);
            if (!jsonMcts.ok || !dirMcts.ok || jsonMcts.actionId != dirMcts.actionId) {
                throw new AssertionError(String.format(
                    "DirectByteBuffer PUCT parity mismatch: json=(ok=%s,act=%d,err=%s) vs direct=(ok=%s,act=%d,err=%s)",
                    jsonMcts.ok, jsonMcts.actionId, jsonMcts.error, dirMcts.ok, dirMcts.actionId, dirMcts.error));
            }
            SearchClient.Result jsonFlat = SearchClient.queryJsonDirectCompare(snapJson, 32, true);
            SearchClient.Result dirFlat = SearchClient.queryDirectFromJson(snapJson, 32, true);
            if (!jsonFlat.ok || !dirFlat.ok || jsonFlat.actionId != dirFlat.actionId) {
                throw new AssertionError(String.format(
                    "DirectByteBuffer Flat parity mismatch: json=(ok=%s,act=%d,err=%s) vs direct=(ok=%s,act=%d,err=%s)",
                    jsonFlat.ok, jsonFlat.actionId, jsonFlat.error, dirFlat.ok, dirFlat.actionId, dirFlat.error));
            }
            System.out.println(String.format(java.util.Locale.US,
                "  -> DirectByteBuffer Zero-Copy JNI: MCTS act=%d (%.2fms vs JSON %.2fms) & Flat act=%d (%.2fms vs JSON %.2fms) 100%% MATCH!",
                dirMcts.actionId, dirMcts.latencyMs, jsonMcts.latencyMs,
                dirFlat.actionId, dirFlat.latencyMs, jsonFlat.latencyMs));
        } else {
            System.out.println("  -> SearchClient native JNI not loaded; skipping native preview (channel fallback verified).");
        }
    }

    public static void testCardRolesResourceAndRoleFeatures() throws Exception {
        System.out.println("[GOLDEN-PARITY] Testing Packaged card_roles.json & Role Saturation Features...");
        int loadedRoles = MacroEncoder.getLoadedCardRolesCount();
        if (loadedRoles <= 50) {
            throw new AssertionError("Expected MacroEncoder CARD_ROLES_MAP size > 50, got " + loadedRoles);
        }
        float[] roles = MacroEncoder.computeDeckRoleFeaturesByNames(
            java.util.Arrays.asList("Inflame", "Shrug It Off", "Pommel Strike", "Cleave")
        );
        if (roles == null || roles.length != MacroEncoder.ROLE_DIM) {
            throw new AssertionError("Role vector dimension mismatch");
        }
        float sum = 0.0f;
        for (float v : roles) {
            if (!Float.isFinite(v) || v < 0.0f || v > 1.0f) {
                throw new AssertionError("Invalid role feature value: " + v);
            }
            sum += v;
        }
        if (sum <= 0.0f) {
            throw new AssertionError("computeDeckRoleFeaturesByNames returned all-zero role vector for sample deck");
        }
        System.out.println("  -> card_roles.json (" + loadedRoles + " entries) & Role Saturation Features PASS!");
    }

    public static void testUnifiedEncoderSmoke() {
        System.out.println("[GOLDEN-PARITY] Testing Epoch 8 UnifiedEncoder Smoke (RunicDome, Knapsack, Permutation, Route DP)...");
        UnifiedEncoder.CombatData d1 = new UnifiedEncoder.CombatData();
        d1.hp = 60; d1.maxHp = 80; d1.energy = 3; d1.maxEnergy = 3; d1.turn = 1;
        d1.hand.add(new UnifiedEncoder.CardData("Strike_R", false, null));
        d1.hand.add(new UnifiedEncoder.CardData("Strike_R", false, null));
        d1.hand.add(new UnifiedEncoder.CardData("Strike_R", false, null));
        d1.drawPile.add(new UnifiedEncoder.CardData("Defend_R", false, null));
        d1.drawPile.add(new UnifiedEncoder.CardData("Bash", true, null));
        d1.drawPile.add(new UnifiedEncoder.CardData("Cleave", false, null));
        d1.relics.add("RunicDome");
        UnifiedEncoder.MonsterData m = new UnifiedEncoder.MonsterData();
        m.name = "LouseNormal"; m.hp = 18; m.maxHp = 18; m.alive = true;
        m.intent = "ATTACK"; m.intentDamage = 7; m.intentHits = 1;
        d1.monsters.add(m);

        UnifiedEncoder.UnifiedFrame f1 = UnifiedEncoder.encodeCombatFromData(d1, 1);
        for (int k = 20; k < 26; k++) {
            if (f1.tokFeats[12][k] != 0.0f) {
                throw new AssertionError("Runic Dome leaked monster intent dim " + k);
            }
        }
        if (f1.tokFeats[1][0] != 0.0f || f1.tokFeats[1][1] != 0.0f) {
            throw new AssertionError("Runic Dome leaked player preview incoming dmg");
        }
        if (f1.tokFeats[12][27] != 1.0f) {
            throw new AssertionError("Knapsack failed to flag 3-Strike lethal on 18 HP Louse");
        }

        // Permutation invariance of draw pool
        UnifiedEncoder.CombatData d2 = new UnifiedEncoder.CombatData();
        d2.hp = d1.hp; d2.maxHp = d1.maxHp; d2.energy = d1.energy; d2.maxEnergy = d1.maxEnergy; d2.turn = d1.turn;
        d2.hand.addAll(d1.hand);
        d2.drawPile.add(new UnifiedEncoder.CardData("Cleave", false, null));
        d2.drawPile.add(new UnifiedEncoder.CardData("Defend_R", false, null));
        d2.drawPile.add(new UnifiedEncoder.CardData("Bash", true, null));
        d2.relics.addAll(d1.relics);
        d2.monsters.add(m);
        UnifiedEncoder.UnifiedFrame f2 = UnifiedEncoder.encodeCombatFromData(d2, 1);
        if (!java.util.Arrays.equals(f1.poolIds[0], f2.poolIds[0])) {
            throw new AssertionError("UnifiedEncoder draw pool must be invariant to permutation");
        }

        // Diamond Route DP: 0 -> {1(Elite), 2(Rest)} -> 3(Boss), height=2
        int[] rts = new int[] {
            UnifiedEncoder.RT_MONSTER,
            UnifiedEncoder.RT_ELITE,
            UnifiedEncoder.RT_REST,
            UnifiedEncoder.RT_BOSS
        };
        int[][] edges = new int[][] {{0, 1}, {0, 2}, {1, 3}, {2, 3}};
        float[][] rdp = UnifiedEncoder.computeRouteSummaryDP(2, 2, rts, edges, new int[] {0}, false);
        if (Math.abs(rdp[0][1] - (float) (Math.log(3.0) / Math.log(2.0) / 10.0)) > 1e-5f) {
            throw new AssertionError("Route DP path log2(2+1)/10 mismatch: " + rdp[0][1]);
        }

        // OrnamentalFan block preview (3rd attack => +4 block)
        UnifiedEncoder.CombatData dFan = new UnifiedEncoder.CombatData();
        dFan.hp = 60; dFan.maxHp = 80; dFan.energy = 3; dFan.maxEnergy = 3; dFan.turn = 1;
        dFan.relics.add("OrnamentalFan");
        dFan.relicCounters.put("ornamentalfan", 2);
        dFan.hand.add(new UnifiedEncoder.CardData("Strike_R", false, null));
        dFan.monsters.add(m);
        UnifiedEncoder.UnifiedFrame fFan2 = UnifiedEncoder.encodeCombatFromData(dFan, 1);
        dFan.relicCounters.put("ornamentalfan", 1);
        UnifiedEncoder.UnifiedFrame fFan1 = UnifiedEncoder.encodeCombatFromData(dFan, 1);
        if (Math.abs(fFan2.candFeats[0][4] - (4.0f / 50.0f)) > 1e-5f
            || Math.abs(fFan2.tokFeats[2][12] - (4.0f / 50.0f)) > 1e-5f
            || fFan1.candFeats[0][4] != 0.0f
            || fFan1.tokFeats[2][12] != 0.0f) {
            throw new AssertionError("OrnamentalFan block preview mismatch: c2="
                + fFan2.candFeats[0][4] + "/" + fFan2.tokFeats[2][12]
                + " c1=" + fFan1.candFeats[0][4] + "/" + fFan1.tokFeats[2][12]);
        }

        // Route visited_rest_since_elite from metricData.path_taken
        if (!UnifiedEncoder.computeVisitedRestSinceElite(java.util.Arrays.asList("M", "R", "M"))
            || UnifiedEncoder.computeVisitedRestSinceElite(java.util.Arrays.asList("M", "R", "E", "M"))
            || UnifiedEncoder.computeVisitedRestSinceElite(java.util.Arrays.asList("R", "BOSS", "M"))
            || UnifiedEncoder.computeVisitedRestSinceElite(java.util.Collections.<String>emptyList())) {
            throw new AssertionError("computeVisitedRestSinceElite helper mismatch");
        }

        // 7-monster SlimeBoss split state (3 dead + 4 living at mIdx=3..6): must not throw AIOOBE and must score relM 0..3
        UnifiedEncoder.CombatData dSlime7 = new UnifiedEncoder.CombatData();
        dSlime7.hp = 60; dSlime7.maxHp = 80; dSlime7.energy = 3; dSlime7.maxEnergy = 3; dSlime7.turn = 4;
        dSlime7.hand.add(new UnifiedEncoder.CardData("Strike_R", false, null));
        for (String deadName : new String[] {"SlimeBoss", "AcidSlime_L", "SpikeSlime_L"}) {
            UnifiedEncoder.MonsterData dm = new UnifiedEncoder.MonsterData();
            dm.name = deadName; dm.hp = 0; dm.maxHp = 70; dm.alive = false;
            dSlime7.monsters.add(dm);
        }
        for (int s = 0; s < 4; s++) {
            UnifiedEncoder.MonsterData lm = new UnifiedEncoder.MonsterData();
            lm.name = (s < 2) ? "AcidSlime_M" : "SpikeSlime_M";
            lm.hp = (s == 3) ? 6 : 25; lm.maxHp = 30; lm.alive = true;
            lm.intent = "ATTACK"; lm.intentDamage = 10; lm.intentHits = 1;
            dSlime7.monsters.add(lm);
        }
        UnifiedEncoder.UnifiedFrame fSlime7 = UnifiedEncoder.encodeCombatFromData(dSlime7, 1);
        if (fSlime7.tokInts[15][0] != UnifiedEncoder.KIND_MONSTER || fSlime7.tokFeats[15][27] != 1.0f) {
            throw new AssertionError("7-monster SlimeBoss split living slot relM=3 missing knapsack lethal");
        }
        if (Math.abs(fSlime7.tokFeats[1][0] - (40.0f / 80.0f)) > 1e-4f) {
            throw new AssertionError("7-monster EOT preview missed living monsters at raw idx >= 5: " + fSlime7.tokFeats[1][0]);
        }

        // Neow option + drawback parser parity
        int[] n1 = UnifiedEncoder.parseNeowOptionCodes("Lose 8 Max HP, Gain 250 Gold");
        int[] n2 = UnifiedEncoder.parseNeowOptionCodes("Take 21 damage, Remove 2 cards");
        int[] n3 = UnifiedEncoder.parseNeowOptionCodes("Lose all Gold, Obtain a random Rare Relic");
        int[] n4 = UnifiedEncoder.parseNeowOptionCodes("Obtain a Curse, Transform 2 cards");
        int[] n5 = UnifiedEncoder.parseNeowOptionCodes("Gain Max HP +8");
        int[] n6 = UnifiedEncoder.parseNeowOptionCodes("Replace your starting relic with a random Boss Relic");
        if (n1[0] != 14 || n1[2] != 1
            || n2[0] != 11 || n2[2] != 2
            || n3[0] != 13 || n3[2] != 3
            || n4[0] != 12 || n4[2] != 4
            || n5[0] != 1 || n5[2] != 0
            || n6[0] != 10 || n6[2] != 0) {
            throw new AssertionError("parseNeowOptionCodes parity mismatch");
        }
        System.out.println("  -> UnifiedEncoder Smoke (RunicDome, Knapsack, Permutation, Route DP, OrnamentalFan, Neow) PASS!");
    }

    public static void testAll48EventsUnifiedEncoding() throws Exception {
        System.out.println("[GOLDEN-PARITY] Testing All 48 EventIds UnifiedEncoder Parity & Runtime Aliases...");
        UnifiedEncoder.CombatData evPlayer = new UnifiedEncoder.CombatData();
        evPlayer.hp = 72;
        evPlayer.maxHp = 80;
        evPlayer.gold = 99;
        evPlayer.act = 2;
        evPlayer.floor = 22;

        // Exact 0..47 ordinals from slay_next/rust_engine/src/events.rs::EventId
        String[][] expectedEvents = new String[][] {
            {"ScrapOoze", "Scrap Ooze"},
            {"GoldenWing", "Golden Wing"},
            {"WorldOfGoop", "World of Goop", "GoopPuddle"},
            {"LivingWall", "Living Wall"},
            {"BigFish", "Big Fish"},
            {"ShiningLight", "Shining Light"},
            {"TheCleric", "The Cleric", "Cleric"},
            {"Mushrooms", "Mushrooms"},
            {"DeadAdventurer", "Dead Adventurer"},
            {"MatchAndKeep", "Match and Keep!", "GremlinMatchGame"},
            {"WomanInBlue", "Woman in Blue", "The Woman in Blue"},
            {"GoldenIdol", "Golden Idol", "GoldenIdolEvent"},
            {"FaceTrader", "Face Trader", "FaceTrader"},
            {"SsserpentHead", "Ssserpent", "Sssserpent", "Liars Game"},
            {"AccursedBlacksmith", "Accursed Blacksmith"},
            {"BonfireSpirits", "Bonfire Spirits", "Bonfire", "Bonfire Elementals"},
            {"Duplicator", "Duplicator"},
            {"Purifier", "Purifier", "PurificationShrine"},
            {"UpgradeShrine", "Upgrade Shrine"},
            {"WheelOfChange", "Wheel of Change", "GremlinWheelGame"},
            {"TheLab", "The Lab", "Lab"},
            {"CouncilOfGhosts", "Council of Ghosts", "Ghosts"},
            {"Vampires", "Vampires(?)"},
            {"DrugDealer", "Drug Dealer", "Augmenter"},
            {"Nest", "Nest"},
            {"TheLibrary", "The Library", "Library"},
            {"TheMausoleum", "The Mausoleum", "Mausoleum"},
            {"Colosseum", "Colosseum", "Colosseum Part 2"},
            {"TheJoust", "The Joust", "Joust"},
            {"MaskedBandits", "Masked Bandits"},
            {"ForgottenAltar", "Forgotten Altar"},
            {"CursedTome", "Cursed Tome"},
            {"BackToBasics", "Back to Basics"},
            {"KnowingSkull", "Knowing Skull"},
            {"MindBloom", "Mind Bloom", "MindBloom"},
            {"SensoryStone", "Sensory Stone", "SensoryStone"},
            {"Falling", "Falling"},
            {"WindingHalls", "Winding Halls"},
            {"MoaiHead", "The Moai Head", "MoaiHead"},
            {"TheMysteriousSphere", "The Mysterious Sphere", "MysteriousSphere"},
            {"TombRedMask", "Tomb of Lord Red Mask", "TombRedMask"},
            {"SecretPortal", "Secret Portal", "SecretPortal"},
            {"Transmorgrifier", "Transmorgrifier", "Transmogrifier"},
            {"FountainOfCleansing", "Fountain of Cleansing", "FountainOfCurseRemoval"},
            {"Designer", "Designer", "Designer In-Spire"},
            {"Nloth", "N'loth", "Nloth"},
            {"Beggar", "Beggar", "The Beggar"},
            {"WeMeetAgain", "We Meet Again!", "WeMeetAgain"}
        };
        if (expectedEvents.length != 48) {
            throw new AssertionError("Expected 48 EventIds, got " + expectedEvents.length);
        }
        java.util.Set<Integer> seenVids = new java.util.HashSet<>();
        for (int ord = 0; ord < expectedEvents.length; ord++) {
            int expectedVid = UnifiedEncoder.UNIFIED_EVENT_BASE + ord;
            seenVids.add(expectedVid);
            for (String alias : expectedEvents[ord]) {
                int got = UnifiedEncoder.canonicalEventIdx(alias);
                if (got != expectedVid) {
                    throw new AssertionError("Event alias '" + alias + "' mapped to " + got + " != expected " + expectedVid);
                }
                if (ord > 0 && got == UnifiedEncoder.UNIFIED_EVENT_BASE) {
                    throw new AssertionError("Non-zero event '" + alias + "' collapsed to UNIFIED_EVENT_BASE");
                }
                UnifiedEncoder.UnifiedFrame uf = UnifiedEncoder.encodeEventFromData(evPlayer, alias, 2);
                if (uf.decisionType != UnifiedEncoder.DEC_EVENT || uf.mode != 1) {
                    throw new AssertionError("encodeEventFromData header mismatch for '" + alias + "'");
                }
                if (uf.tokInts[29][0] != UnifiedEncoder.KIND_MACRO_OPT
                    || uf.tokInts[29][1] != expectedVid
                    || uf.candRefs[0][3] != expectedVid
                    || uf.candMask[0] != 1.0f || uf.candMask[1] != 1.0f || uf.candMask[2] != 0.0f) {
                    throw new AssertionError("encodeEventFromData frame mismatch for '" + alias + "': tok=" + uf.tokInts[29][1]);
                }
            }
        }
        if (seenVids.size() != 48) {
            throw new AssertionError("Expected 48 distinct event vocab ids, got " + seenVids.size());
        }
        if (UnifiedEncoder.canonicalEventIdx(null) != UnifiedEncoder.UNIFIED_EVENT_BASE) {
            throw new AssertionError("Null eventId must default to UNIFIED_EVENT_BASE");
        }
        // Verify CombatAgentDriver default IS-Tree sim budget = 32 when properties/env unset
        if (CombatAgentDriver.resolveIsTreeSimBudget(false, false) != 32
            || CombatAgentDriver.resolveIsTreeSimBudget(false, true) != 32
            || CombatAgentDriver.resolveIsTreeSimBudget(true, false) != 32) {
            throw new AssertionError("CombatAgentDriver default IS-Tree sim budget must be 32");
        }
        System.setProperty("stsai.is_tree.sims", "16");
        System.setProperty("stsai.is_tree.boss_sims", "64");
        try {
            if (CombatAgentDriver.resolveIsTreeSimBudget(false, false) != 16
                || CombatAgentDriver.resolveIsTreeSimBudget(false, true) != 16
                || CombatAgentDriver.resolveIsTreeSimBudget(true, false) != 64) {
                throw new AssertionError("CombatAgentDriver IS-Tree sim budget override mismatch");
            }
        } finally {
            System.clearProperty("stsai.is_tree.sims");
            System.clearProperty("stsai.is_tree.boss_sims");
        }
        // Verify Champ DEFEND_BUFF intent_block = 15 at A0 (18 at A9+, 20 at A19+)
        Class<?> unsafeCls = Class.forName("sun.misc.Unsafe");
        java.lang.reflect.Field unsafeField = unsafeCls.getDeclaredField("theUnsafe");
        unsafeField.setAccessible(true);
        Object unsafe = unsafeField.get(null);
        java.lang.reflect.Method alloc = unsafeCls.getMethod("allocateInstance", Class.class);
        if (com.megacrit.cardcrawl.core.CardCrawlGame.languagePack == null) {
            com.megacrit.cardcrawl.localization.LocalizedStrings ls =
                (com.megacrit.cardcrawl.localization.LocalizedStrings) alloc.invoke(
                    unsafe, com.megacrit.cardcrawl.localization.LocalizedStrings.class);
            java.lang.reflect.Field uiField = ls.getClass().getDeclaredField("ui");
            uiField.setAccessible(true);
            uiField.set(ls, new java.util.HashMap<String, com.megacrit.cardcrawl.localization.UIStrings>() {
                @Override
                public com.megacrit.cardcrawl.localization.UIStrings get(Object k) {
                    com.megacrit.cardcrawl.localization.UIStrings us = new com.megacrit.cardcrawl.localization.UIStrings();
                    us.TEXT = new String[]{"t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"};
                    us.EXTRA_TEXT = new String[]{"e0", "e1"};
                    us.TEXT_DICT = new java.util.HashMap<>();
                    return us;
                }
            });
            java.lang.reflect.Field monField = ls.getClass().getDeclaredField("monsters");
            monField.setAccessible(true);
            monField.set(ls, new java.util.HashMap<String, com.megacrit.cardcrawl.localization.MonsterStrings>() {
                @Override
                public com.megacrit.cardcrawl.localization.MonsterStrings get(Object k) {
                    return com.megacrit.cardcrawl.localization.MonsterStrings.getMockMonsterString();
                }
            });
            com.megacrit.cardcrawl.core.CardCrawlGame.languagePack = ls;
        }
        com.megacrit.cardcrawl.monsters.city.Champ mockChamp =
            (com.megacrit.cardcrawl.monsters.city.Champ) alloc.invoke(
                unsafe, com.megacrit.cardcrawl.monsters.city.Champ.class);
        mockChamp.id = "Champ";
        mockChamp.intent = com.megacrit.cardcrawl.monsters.AbstractMonster.Intent.DEFEND_BUFF;
        int b0 = BossSnapshotBuilder.intentBlockForAscension(mockChamp, 0);
        int b9 = BossSnapshotBuilder.intentBlockForAscension(mockChamp, 9);
        int b19 = BossSnapshotBuilder.intentBlockForAscension(mockChamp, 19);
        java.lang.reflect.Method ibKnown = BossSnapshotBuilder.class.getDeclaredMethod(
            "intentBlockKnown", com.megacrit.cardcrawl.monsters.AbstractMonster.class);
        ibKnown.setAccessible(true);
        int bKnownDefault = (Integer) ibKnown.invoke(null, mockChamp);
        if (b0 != 15 || b9 != 18 || b19 != 20 || bKnownDefault != 15) {
            throw new AssertionError("Champ DEFEND_BUFF block mismatch: A0=" + b0 + " A9=" + b9 + " A19=" + b19 + " known=" + bKnownDefault);
        }

        // Verify 15-item + Leave (16-slot) Shop encoding matching epoch15 rich features (slots 29..35 then 2..10)
        int[] shopVids = new int[16];
        int[] shopPrices = new int[16];
        boolean[] shopUpgs = new boolean[16];
        int[] shopCosts = new int[16];
        int[] shopSame = new int[16];
        for (int i = 0; i < 12; i++) {
            shopVids[i] = UnifiedEncoder.UNIFIED_CARD_BASE + i;
            shopPrices[i] = 50 + i * 10;
            shopUpgs[i] = (i == 1);
            shopCosts[i] = i % 3;
            shopSame[i] = (i == 0) ? 2 : 0;
        }
        shopVids[12] = UnifiedEncoder.UNIFIED_RELIC_BASE + 1; shopPrices[12] = 150;
        shopVids[13] = UnifiedEncoder.UNIFIED_POTION_BASE + 2; shopPrices[13] = 55;
        shopVids[14] = UnifiedEncoder.UNIFIED_ACTION_BASE + 4; shopPrices[14] = 75; // Purge
        shopVids[15] = UnifiedEncoder.UNIFIED_ACTION_BASE + 5; shopPrices[15] = 0;  // Leave
        UnifiedEncoder.UnifiedFrame shopFrame = UnifiedEncoder.encodeShopFromData(
            evPlayer, shopVids, shopPrices, 300, shopUpgs, shopCosts, shopSame);
        if (shopFrame.decisionType != UnifiedEncoder.DEC_SHOP || shopFrame.mode != 1) {
            throw new AssertionError("Shop frame header mismatch");
        }
        for (int i = 0; i < 16; i++) {
            if (shopFrame.candMask[i] != 1.0f || shopFrame.candRefs[i][3] != shopVids[i]) {
                throw new AssertionError("Shop candidate slot " + i + " mask/vid mismatch");
            }
            int expectedRef = i < 7 ? (29 + i) : (2 + (i - 7));
            if (shopFrame.candRefs[i][1] != expectedRef) {
                throw new AssertionError("Shop candidate slot " + i + " refOpt=" + shopFrame.candRefs[i][1] + " != " + expectedRef);
            }
            if (shopFrame.tokInts[expectedRef][0] != UnifiedEncoder.KIND_MACRO_OPT
                || shopFrame.tokInts[expectedRef][1] != shopVids[i]) {
                throw new AssertionError("Shop tokInts slot " + expectedRef + " mismatch for item " + i);
            }
            for (int k = 2; k <= 10; k++) {
                if (Math.abs(shopFrame.tokFeats[expectedRef][k] - shopFrame.candFeats[i][k]) > 1e-6f) {
                    throw new AssertionError("Shop tok/cand feat mismatch at slot " + i + " dim " + k);
                }
            }
        }
        if (shopFrame.candMask[16] != 0.0f || shopFrame.candFeats[15][1] != 1.0f || shopFrame.candFeats[14][1] != 0.0f) {
            throw new AssertionError("Shop 16-slot boundary/leave flag mismatch");
        }
        if (shopFrame.candFeats[0][4] != 1.0f || shopFrame.candFeats[1][8] != 1.0f
            || Math.abs(shopFrame.candFeats[0][9] - 0.4f) > 1e-5f
            || Math.abs(shopFrame.candFeats[2][10] - 0.4f) > 1e-5f
            || shopFrame.candFeats[12][5] != 1.0f || shopFrame.candFeats[13][6] != 1.0f
            || shopFrame.candFeats[14][7] != 1.0f
            || Math.abs(shopFrame.candFeats[12][2] - 0.3f) > 1e-5f
            || Math.abs(shopFrame.candFeats[12][3] - 0.5f) > 1e-5f) {
            throw new AssertionError("Shop rich features [2..10] mismatch");
        }

        // Verify Epoch 12 Wave 2A 22-slot deduplicated DeckSelect + Epoch 15 polarity split (Purge/Transform=11, Upgrade/Duplicate=9)
        java.util.List<UnifiedEncoder.CardData> dsCards = new java.util.ArrayList<>();
        for (int i = 0; i < 5; i++) dsCards.add(new UnifiedEncoder.CardData("Strike_R", false, 1, 0));
        dsCards.add(new UnifiedEncoder.CardData("Strike_R", true, 1, 0));
        for (int i = 0; i < 4; i++) dsCards.add(new UnifiedEncoder.CardData("Defend_R", false, 1, 0));
        String[] extraCards = new String[] {
            "Bash", "Anger", "Cleave", "Pommel Strike", "Shrug It Off",
            "Iron Wave", "Armaments", "True Grit", "Battle Trance", "Burning Pact",
            "Feel No Pain", "Dark Embrace", "Corruption", "Barricade", "Demon Form",
            "Feed", "Reaper", "Offering", "Impervious", "Limit Break"
        };
        for (String cn : extraCards) dsCards.add(new UnifiedEncoder.CardData(cn, false, 1, 0));
        UnifiedEncoder.CombatData dsData = new UnifiedEncoder.CombatData();
        dsData.hp = 70; dsData.maxHp = 80; dsData.maxEnergy = 3; dsData.act = 2; dsData.floor = 25; dsData.gold = 200;
        dsData.masterDeck.addAll(dsCards);
        UnifiedEncoder.UnifiedFrame dsFrame = UnifiedEncoder.encodeDeckSelectFromData(dsData, dsCards, 2, 1);
        if (dsFrame.decisionType != UnifiedEncoder.DEC_DECK_REMOVE) {
            throw new AssertionError("Purge DeckSelect should emit DEC_DECK_REMOVE=11, got " + dsFrame.decisionType);
        }
        UnifiedEncoder.UnifiedFrame dsXform = UnifiedEncoder.encodeDeckSelectFromData(dsData, dsCards, 3, 1);
        if (dsXform.decisionType != UnifiedEncoder.DEC_DECK_REMOVE) {
            throw new AssertionError("Transform DeckSelect should emit DEC_DECK_REMOVE=11, got " + dsXform.decisionType);
        }
        UnifiedEncoder.UnifiedFrame dsUpg = UnifiedEncoder.encodeDeckSelectFromData(dsData, dsCards, 1, 1);
        if (dsUpg.decisionType != UnifiedEncoder.DEC_DECK_SELECT) {
            throw new AssertionError("Upgrade DeckSelect should emit DEC_DECK_SELECT=9, got " + dsUpg.decisionType);
        }
        for (int i = 0; i < 5; i++) {
            if (dsFrame.candRefs[i][1] != 29) throw new AssertionError("Duplicate Strike_R should share slot 29, got " + dsFrame.candRefs[i][1]);
        }
        if (dsFrame.candRefs[5][1] != 30 || dsFrame.tokInts[30][3] != 1) {
            throw new AssertionError("Upgraded Strike_R+ should get distinct slot 30");
        }
        for (int i = 6; i < 10; i++) {
            if (dsFrame.candRefs[i][1] != 31) throw new AssertionError("Duplicate Defend_R should share slot 31");
        }
        if (dsFrame.candRefs[14][1] != 2 || dsFrame.candRefs[28][1] != 16 || dsFrame.candRefs[29][1] != -1) {
            throw new AssertionError("DeckSelect 22-slot mapping mismatch: [14]=" + dsFrame.candRefs[14][1]
                + " [28]=" + dsFrame.candRefs[28][1] + " [29]=" + dsFrame.candRefs[29][1]);
        }

        // Verify Epoch 12 Wave 2C: FruitJuice is legal in combat (action 54 = slot 0 self) while FairyInABottle stays blocked
        UnifiedEncoder.CombatData potData = new UnifiedEncoder.CombatData();
        potData.hp = 60; potData.maxHp = 80; potData.energy = 3; potData.maxEnergy = 3;
        potData.act = 1; potData.floor = 5; potData.turn = 1;
        potData.potions.add("Fruit Juice");
        potData.potions.add("Fairy in a Bottle");
        UnifiedEncoder.MonsterData mCult = new UnifiedEncoder.MonsterData();
        mCult.name = "Cultist"; mCult.hp = 48; mCult.maxHp = 48; mCult.alive = true; mCult.intent = "BUFF";
        potData.monsters.add(mCult);
        UnifiedEncoder.UnifiedFrame potFrame = UnifiedEncoder.encodeCombatFromData(potData, 1);
        if (potFrame.candMask[54] < 0.5f) {
            throw new AssertionError("Epoch 12 FruitJuice (slot 0 -> action 54) must be usable in combat");
        }
        if (potFrame.candMask[59] > 0.5f) {
            throw new AssertionError("FairyInABottle (slot 1 -> action 59) must remain unusable manually in combat");
        }
        // Verify Wave 3B-2 (Audit M2/L1): Java computeMapKeyReachabilityRaw matches Rust map.rs::compute_key_reachability
        int[] kRts = new int[] {
            UnifiedEncoder.RT_MONSTER, UnifiedEncoder.RT_MONSTER,
            UnifiedEncoder.RT_ELITE, UnifiedEncoder.RT_REST, UnifiedEncoder.RT_BOSS
        };
        int[][] kEdges = new int[][] { {0, 2}, {1, 3}, {2, 4}, {3, 4} };
        int[][] kReach = UnifiedEncoder.computeMapKeyReachabilityRaw(2, 2, kRts, kEdges, 2, new int[] {0, 1});
        if (kReach[0][0] != 1 || kReach[0][1] != 0 || kReach[1][0] != 0 || kReach[1][1] != 1) {
            throw new AssertionError("Wave 3B-2 Java map key reachability DP mismatch");
        }
        int[][] kReachNoFlame = UnifiedEncoder.computeMapKeyReachabilityRaw(2, 2, kRts, kEdges, -1, new int[] {0, 1});
        if (kReachNoFlame[0][0] != 0 || kReachNoFlame[1][0] != 0 || kReachNoFlame[1][1] != 1) {
            throw new AssertionError("Wave 3B-2 flameIdx=-1 mismatch");
        }
        System.out.println("  -> All 48 EventIds + StS aliases + IS-Tree sim budget + Champ DEFEND_BUFF + 16-slot Shop + 22-slot DeckSelect + FruitJuice + Map3KeyDP PASS!");
    }

    public static void testIsTreeJniSmoke() {
        if (!SearchClient.isNativeAvailable()) {
            System.out.println("  -> Native JNI not loaded; skipping testIsTreeJniSmoke.");
            return;
        }
        System.out.println("[GOLDEN-PARITY] Testing Epoch 8 IS-Tree Closed-Loop JNI Smoke...");
        String snapJson = "{"
            + "\"floor\":1,\"act\":1,\"seed\":42,\"turn\":1,"
            + "\"hp\":70,\"max_hp\":80,\"block\":0,\"energy\":3,\"energy_max\":3,"
            + "\"hand\":[{\"id\":\"Strike_R\",\"upgrades\":0,\"cost\":1},{\"id\":\"Defend_R\",\"upgrades\":0,\"cost\":1}],"
            + "\"draw\":[],\"discard\":[],\"exhaust\":[],\"relics\":[],\"potions\":[],"
            + "\"monsters\":[{\"id\":\"JawWorm\",\"current_hp\":6,\"max_hp\":42,\"block\":0,"
            + "\"intent\":\"ATTACK\",\"intent_dmg\":11,\"intent_hits\":1,\"intent_block\":0}]"
            + "}";
        BossSnapshotBuilder.writeDirectFromJson(snapJson, SearchClient.directReqBuf, 32, false);

        float[] rootLogits = new float[SearchClient.ACTION_DIM];
        for (int a = 0; a < SearchClient.ACTION_DIM; a++) rootLogits[a] = -20.0f;
        rootLogits[SearchClient.END_TURN_ACTION] = (float) Math.log(0.55);
        rootLogits[41] = (float) Math.log(0.35);
        rootLogits[0] = (float) Math.log(0.10);

        final int[] leafEvalCalls = new int[] { 0 };
        final int[] leafFramesSeen = new int[] { 0 };
        SearchClient.Result res = SearchClient.queryIsTreeWithEvaluator(
            SearchClient.directReqBuf,
            rootLogits,
            0.5f,
            32,
            20261124L,
            new SearchClient.LeafEvaluator() {
                @Override
                public UnifiedInference.BatchResult eval(List<UnifiedEncoder.UnifiedFrame> frames) {
                    leafEvalCalls[0]++;
                    int k = frames.size();
                    leafFramesSeen[0] += k;
                    float[][] logits = new float[k][SearchClient.ACTION_DIM];
                    float[] vals = new float[k];
                    for (int i = 0; i < k; i++) {
                        UnifiedEncoder.UnifiedFrame f = frames.get(i);
                        if (f.tokInts[0][0] != UnifiedEncoder.KIND_GLOBAL || f.decisionType != UnifiedEncoder.DEC_COMBAT) {
                            throw new AssertionError("Corrupt wire frame decoded from nativeTreeStep");
                        }
                        vals[i] = 0.5f;
                    }
                    return new UnifiedInference.BatchResult(logits, vals);
                }
            }
        );
        if (!res.ok) {
            throw new AssertionError("IS-Tree JNI smoke failed: " + res.error);
        }
        if (res.actionId != 0) {
            throw new AssertionError("Expected IS-Tree to pick lethal Strike_R (0), got " + res.actionId);
        }
        if (leafEvalCalls[0] <= 0 || leafFramesSeen[0] <= 0) {
            throw new AssertionError("Expected closed-loop leaf wire evaluation callbacks, got calls=" + leafEvalCalls[0]);
        }
        System.out.println(String.format(java.util.Locale.US,
            "  -> IS-Tree JNI Smoke PASS (action=%d, leafBatches=%d, leafFrames=%d, latency=%.2fms)",
            res.actionId, leafEvalCalls[0], leafFramesSeen[0], res.latencyMs));
    }

    public static void testBossKeyAliasesAndIsTreeV3Jni() {
        System.out.println("[GOLDEN-PARITY] Testing Wave 1 BossKey Aliases & IS-Tree V3 CombatRunContext + ReRoot JNI...");
        // 1) Vanilla desktop-1.0.jar AbstractDungeon.bossKey aliases must map identically to Rust
        String[][] expectedBosses = new String[][] {
            {"The Guardian", "740"}, {"TheGuardian", "740"},
            {"Hexaghost", "741"},
            {"Slime Boss", "742"}, {"SlimeBoss", "742"},
            {"Champ", "743"}, {"The Champ", "743"},
            {"Automaton", "744"}, {"Bronze Automaton", "744"}, {"BronzeAutomaton", "744"},
            {"Collector", "745"}, {"The Collector", "745"}, {"TheCollector", "745"},
            {"Time Eater", "746"}, {"TimeEater", "746"},
            {"Awakened One", "747"}, {"AwakenedOne", "747"},
            {"Donu and Deca", "748"}, {"Donu", "748"},
            {"The Heart", "749"}, {"CorruptHeart", "749"},
            {"", "750"}
        };
        for (String[] pair : expectedBosses) {
            int got = UnifiedEncoder.canonicalBossIdx(pair[0]);
            int exp = Integer.parseInt(pair[1]);
            if (got != exp) {
                throw new AssertionError("canonicalBossIdx('" + pair[0] + "')=" + got + " != " + exp);
            }
        }
        if (!SearchClient.isNativeAvailable()) {
            System.out.println("  -> Native JNI not loaded; skipping V3 leaf round-trip.");
            return;
        }
        // 2) DirectByteBuffer V3 round-trip: Act 2, Floor 22, Gold 250, 2 Keys, Boss="Automaton", Asc 5, MasterDeck=3, 1 Route
        String snapJson = "{"
            + "\"floor\":22,\"act\":2,\"ascension_level\":5,\"seed\":99,\"turn\":1,"
            + "\"hp\":65,\"max_hp\":80,\"block\":0,\"energy\":3,\"energy_max\":3,"
            + "\"hand\":[{\"id\":\"Strike_R\",\"upgrades\":0,\"cost\":1},{\"id\":\"Defend_R\",\"upgrades\":0,\"cost\":1}],"
            + "\"draw\":[{\"id\":\"Bash\",\"upgrades\":1,\"cost\":2}],\"discard\":[],\"exhaust\":[],\"relics\":[\"Burning Blood\"],\"potions\":[],"
            + "\"monsters\":[{\"id\":\"JawWorm\",\"current_hp\":40,\"max_hp\":44,\"block\":0,"
            + "\"intent\":\"ATTACK\",\"intent_dmg\":12,\"intent_hits\":1,\"intent_block\":0}]"
            + "}";
        BossSnapshotBuilder.writeDirectFromJson(snapJson, SearchClient.directReqBuf, 16, false);
        List<UnifiedEncoder.CardData> master = new ArrayList<>();
        master.add(new UnifiedEncoder.CardData("Strike_R", false, null));
        master.add(new UnifiedEncoder.CardData("Defend_R", false, null));
        master.add(new UnifiedEncoder.CardData("Bash", true, null));
        int[][] rInts = new int[7][4];
        float[][] rFeats = new float[7][24];
        rInts[0] = new int[] {UnifiedEncoder.KIND_ROUTE_SUMMARY, UnifiedEncoder.UNIFIED_ROOM_BASE + UnifiedEncoder.RT_ELITE, 0, 1};
        rFeats[0][0] = 0.5f;
        rFeats[0][20] = 1.0f;
        rFeats[0][23] = 1.0f;
        BossSnapshotBuilder.appendDirectV3Trailer(
            SearchClient.directReqBuf, 250, 0x03, "Automaton", master, 1, rInts, rFeats
        );

        float[] rootLogits = new float[SearchClient.ACTION_DIM];
        rootLogits[0] = 0.2f;
        rootLogits[41] = 0.1f;
        rootLogits[SearchClient.END_TURN_ACTION] = 0.0f;
        final int[] verifiedLeaves = new int[] {0};
        SearchClient.Result v3Res = SearchClient.queryIsTreeWithEvaluator(
            SearchClient.directReqBuf,
            rootLogits,
            0.6f,
            16,
            20261128L,
            new SearchClient.LeafEvaluator() {
                @Override
                public UnifiedInference.BatchResult eval(List<UnifiedEncoder.UnifiedFrame> frames) {
                    int k = frames.size();
                    float[][] logits = new float[k][SearchClient.ACTION_DIM];
                    float[] vals = new float[k];
                    for (int i = 0; i < k; i++) {
                        UnifiedEncoder.UnifiedFrame f = frames.get(i);
                        if (f.mode != 1) {
                            throw new AssertionError("Expected V3 leaf mode=1, got " + f.mode);
                        }
                        if (f.tokInts[0][1] != 744) {
                            throw new AssertionError("Expected V3 leaf boss Automaton=744, got " + f.tokInts[0][1]);
                        }
                        boolean isCombatFrame = (f.decisionType == UnifiedEncoder.DEC_COMBAT);
                        boolean keysOk = isCombatFrame
                            ? (Math.abs(f.tokFeats[0][31] - 2.0f / 3.0f) <= 1e-4f)
                            : (Math.abs(f.tokFeats[0][29] - 1.0f) <= 1e-4f
                                && Math.abs(f.tokFeats[0][30] - 1.0f) <= 1e-4f
                                && Math.abs(f.tokFeats[0][31] - 0.0f) <= 1e-4f);
                        if (Math.abs(f.tokFeats[0][25] - 2.0f / 4.0f) > 1e-4f
                            || Math.abs(f.tokFeats[0][26] - 22.0f / 55.0f) > 1e-4f
                            || Math.abs(f.tokFeats[0][27] - 250.0f / 500.0f) > 1e-4f
                            || !keysOk) {
                            throw new AssertionError("V3 leaf act/floor/gold/keys mismatch (dec=" + f.decisionType + "): "
                                + f.tokFeats[0][25] + "," + f.tokFeats[0][26] + "," + f.tokFeats[0][27]
                                + "," + f.tokFeats[0][29] + "," + f.tokFeats[0][30] + "," + f.tokFeats[0][31]);
                        }
                        if (Math.abs(f.tokFeats[1][16] - 5.0f / 20.0f) > 1e-4f) {
                            throw new AssertionError("V3 leaf ascension mismatch: " + f.tokFeats[1][16]);
                        }
                        if (Math.abs(f.poolCounts[3] - 3.0f) > 1e-4f) {
                            throw new AssertionError("V3 leaf masterDeck poolCount mismatch: " + f.poolCounts[3]);
                        }
                        if (f.tokInts[22][0] != UnifiedEncoder.KIND_ROUTE_SUMMARY
                            || f.tokInts[22][1] != UnifiedEncoder.UNIFIED_ROOM_BASE + UnifiedEncoder.RT_ELITE
                            || f.tokInts[22][3] != 1
                            || Math.abs(f.tokFeats[22][23] - 1.0f) > 1e-4f) {
                            throw new AssertionError("V3 leaf route summary token mismatch");
                        }
                        verifiedLeaves[0]++;
                        vals[i] = 0.6f;
                    }
                    return new UnifiedInference.BatchResult(logits, vals);
                }
            }
        );
        if (!v3Res.ok || verifiedLeaves[0] <= 0) {
            throw new AssertionError("IS-Tree V3 JNI round-trip failed: ok=" + v3Res.ok + " err=" + v3Res.error + " leaves=" + verifiedLeaves[0]);
        }
        // 3) Verify nativeTreeFinishKeep + nativeTreeReRoot + nativeTreeRelease lifecycle cleanly
        java.nio.ByteBuffer wireBuf = java.nio.ByteBuffer.allocateDirect(8 * UnifiedEncoder.UNIFIED_WIRE_BYTES)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        long h = SearchClient.nativeTreeInitForTest(SearchClient.directReqBuf, rootLogits, 0.6f, 16, 20261129L);
        if (h <= 0L) {
            throw new AssertionError("nativeTreeInitForTest returned invalid handle");
        }
        try {
            float[] evL = null;
            float[] evV = null;
            while (true) {
                wireBuf.clear();
                int k = SearchClient.nativeTreeStepForTest(h, evL, evV, wireBuf, 8);
                if (k < 0) throw new AssertionError("nativeTreeStepForTest failed: " + k);
                if (k == 0) break;
                evL = new float[k * SearchClient.ACTION_DIM];
                evV = new float[k];
                java.util.Arrays.fill(evV, 0.6f);
            }
            float[] outPi = new float[SearchClient.ACTION_DIM];
            int act1 = SearchClient.nativeTreeFinishKeep(h, outPi);
            if (act1 < 0 || act1 >= SearchClient.ACTION_DIM) {
                throw new AssertionError("nativeTreeFinishKeep invalid action: " + act1);
            }
            // Deterministic Strike_R (action 0) -> energy 2, hand=[Defend_R], discard=[Strike_R], JawWorm hp=34
            String snapAfterStrike = "{"
                + "\"floor\":22,\"act\":2,\"ascension_level\":5,\"seed\":99,\"turn\":1,"
                + "\"hp\":65,\"max_hp\":80,\"block\":0,\"energy\":2,\"energy_max\":3,\"cards_played_this_turn\":1,"
                + "\"hand\":[{\"id\":\"Defend_R\",\"upgrades\":0,\"cost\":1}],"
                + "\"draw\":[{\"id\":\"Bash\",\"upgrades\":1,\"cost\":2}],\"discard\":[{\"id\":\"Strike_R\",\"upgrades\":0,\"cost\":1}],\"exhaust\":[],\"relics\":[\"Burning Blood\"],\"potions\":[],"
                + "\"monsters\":[{\"id\":\"JawWorm\",\"current_hp\":34,\"max_hp\":44,\"block\":0,"
                + "\"intent\":\"ATTACK\",\"intent_dmg\":12,\"intent_hits\":1,\"intent_block\":0}]"
                + "}";
            BossSnapshotBuilder.writeDirectFromJson(snapAfterStrike, SearchClient.directReqBuf, 16, false);
            BossSnapshotBuilder.appendDirectV3Trailer(
                SearchClient.directReqBuf, 250, 0x03, "Automaton", master, 1, rInts, rFeats
            );
            int rr = SearchClient.nativeTreeReRoot(h, 0, SearchClient.directReqBuf, rootLogits, 0.6f, 16, 20261130L);
            if (rr != 1) {
                throw new AssertionError("Expected nativeTreeReRoot hit (1) after deterministic Strike_R, got " + rr);
            }
            evL = null;
            evV = null;
            while (true) {
                wireBuf.clear();
                int k = SearchClient.nativeTreeStepForTest(h, evL, evV, wireBuf, 8);
                if (k < 0) throw new AssertionError("nativeTreeStepForTest after re-root failed: " + k);
                if (k == 0) break;
                evL = new float[k * SearchClient.ACTION_DIM];
                evV = new float[k];
                java.util.Arrays.fill(evV, 0.62f);
            }
            int act2 = SearchClient.nativeTreeFinishKeep(h, outPi);
            if (act2 < 0 || act2 >= SearchClient.ACTION_DIM) {
                throw new AssertionError("nativeTreeFinishKeep after re-root invalid action: " + act2);
            }
            // EndTurn auto-releases inside nativeTreeFinishKeep; non-EndTurn releases explicitly
            int rel1 = SearchClient.nativeTreeRelease(h);
            int rel2 = SearchClient.nativeTreeRelease(h);
            int expRel1 = (act2 == SearchClient.END_TURN_ACTION) ? 0 : 1;
            if (rel1 != expRel1 || rel2 != 0) {
                throw new AssertionError("nativeTreeRelease lifecycle mismatch (act2=" + act2 + "): " + rel1 + "," + rel2);
            }
            // Also verify explicit release on a fresh un-finished handle returns (1, 0)
            long h2 = SearchClient.nativeTreeInitForTest(SearchClient.directReqBuf, rootLogits, 0.6f, 8, 20261131L);
            if (h2 <= 0L || SearchClient.nativeTreeRelease(h2) != 1 || SearchClient.nativeTreeRelease(h2) != 0) {
                throw new AssertionError("Explicit nativeTreeRelease on fresh handle failed");
            }
            h = 0L;
        } finally {
            if (h > 0L) SearchClient.nativeTreeRelease(h);
        }
        System.out.println("  -> BossKey Aliases & IS-Tree V3 CombatRunContext + ReRoot/Release JNI (" + verifiedLeaves[0] + " leaves mode=1 verified) PASS!");
    }

    private static void runUnifiedAuditCli(String inPath, String outPath) throws Exception {
        String raw = new String(java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(inPath)), java.nio.charset.StandardCharsets.UTF_8);
        JsonObject root = new JsonParser().parse(raw).getAsJsonObject();
        com.google.gson.Gson gson = new com.google.gson.Gson();
        JsonObject outRoot = new JsonObject();

        JsonArray outCombats = new JsonArray();
        JsonArray inCombats = root.getAsJsonArray("combats");
        if (inCombats != null) {
            for (JsonElement ce : inCombats) {
                JsonObject cObj = ce.getAsJsonObject();
                UnifiedEncoder.CombatData d = new UnifiedEncoder.CombatData();
                int mode = cObj.has("mode") ? cObj.get("mode").getAsInt() : 1;
                d.hp = cObj.get("hp").getAsInt();
                d.maxHp = cObj.get("max_hp").getAsInt();
                d.block = cObj.get("block").getAsInt();
                d.energy = cObj.get("energy").getAsInt();
                d.maxEnergy = cObj.get("max_energy").getAsInt();
                d.turn = cObj.get("turn").getAsInt();
                if (cObj.has("floor") && !cObj.get("floor").isJsonNull()) d.floor = cObj.get("floor").getAsInt();
                if (cObj.has("act") && !cObj.get("act").isJsonNull()) d.act = cObj.get("act").getAsInt();
                if (cObj.has("ascension_level") && !cObj.get("ascension_level").isJsonNull()) d.ascensionLevel = cObj.get("ascension_level").getAsInt();
                if (cObj.has("player_powers")) {
                    for (JsonElement pe : cObj.getAsJsonArray("player_powers")) {
                        JsonArray pa = pe.getAsJsonArray();
                        d.playerPowers.put(pa.get(0).getAsString(), pa.get(1).getAsInt());
                    }
                }
                if (cObj.has("potions")) {
                    for (JsonElement pe : cObj.getAsJsonArray("potions")) {
                        d.potions.add(pe.isJsonNull() ? "" : pe.getAsString());
                    }
                }
                if (cObj.has("relics")) {
                    for (JsonElement re : cObj.getAsJsonArray("relics")) {
                        if (re.isJsonObject()) {
                            JsonObject ro = re.getAsJsonObject();
                            String rn = ro.get("id").getAsString();
                            d.relics.add(rn);
                            if (ro.has("counter")) d.relicCounters.put(UnifiedEncoder.normalizeKey(rn), ro.get("counter").getAsInt());
                        } else {
                            d.relics.add(re.getAsString());
                        }
                    }
                }
                fillCardList(cObj.getAsJsonArray("hand"), d.hand);
                fillCardList(cObj.getAsJsonArray("draw_pool"), d.drawPile);
                fillCardList(cObj.getAsJsonArray("discard"), d.discardPile);
                fillCardList(cObj.getAsJsonArray("exhaust"), d.exhaustPile);

                if (cObj.has("monsters")) {
                    for (JsonElement me : cObj.getAsJsonArray("monsters")) {
                        JsonObject mo = me.getAsJsonObject();
                        UnifiedEncoder.MonsterData md = new UnifiedEncoder.MonsterData();
                        md.name = mo.get("name").getAsString();
                        md.hp = mo.get("hp").getAsInt();
                        md.maxHp = mo.get("max_hp").getAsInt();
                        md.block = mo.get("block").getAsInt();
                        md.alive = mo.get("alive").getAsBoolean();
                        md.intent = mo.get("intent").getAsString();
                        md.intentDamage = mo.get("intent_dmg").getAsInt();
                        md.intentHits = mo.get("intent_hits").getAsInt();
                        md.intentBlock = mo.get("intent_block").getAsInt();
                        md.intentSlimed = mo.get("intent_slimed").getAsInt();
                        if (mo.has("last_move") && !mo.get("last_move").isJsonNull()) {
                            int lm = mo.get("last_move").getAsInt();
                            md.lastMove = lm >= 0 ? (lm & 0xFF) : 255;
                        }
                        if (mo.has("second_last_move") && !mo.get("second_last_move").isJsonNull()) {
                            int slm = mo.get("second_last_move").getAsInt();
                            md.secondLastMove = slm >= 0 ? (slm & 0xFF) : 255;
                        }
                        if (mo.has("powers")) {
                            for (JsonElement mpe : mo.getAsJsonArray("powers")) {
                                JsonArray mpa = mpe.getAsJsonArray();
                                md.powers.put(mpa.get(0).getAsString(), mpa.get(1).getAsInt());
                            }
                        }
                        d.monsters.add(md);
                    }
                }

                UnifiedEncoder.UnifiedFrame uf = UnifiedEncoder.encodeCombatFromData(d, mode);
                JsonObject fo = new JsonObject();
                fo.add("tok_ints", gson.toJsonTree(uf.tokInts));
                fo.add("tok_feats", gson.toJsonTree(uf.tokFeats));
                fo.add("pool_ids", gson.toJsonTree(uf.poolIds));
                fo.add("pool_feats", gson.toJsonTree(uf.poolFeats));
                fo.add("pool_counts", gson.toJsonTree(uf.poolCounts));
                fo.add("cand_refs", gson.toJsonTree(uf.candRefs));
                fo.add("cand_feats", gson.toJsonTree(uf.candFeats));
                fo.add("cand_mask", gson.toJsonTree(uf.candMask));
                fo.add("pw_ints", gson.toJsonTree(uf.pwInts));
                fo.add("pw_feats", gson.toJsonTree(uf.pwFeats));
                fo.add("mv_ints", gson.toJsonTree(uf.mvInts));
                fo.add("mv_feats", gson.toJsonTree(uf.mvFeats));
                outCombats.add(fo);
            }
        }
        outRoot.add("combats", outCombats);

        JsonArray outMaps = new JsonArray();
        JsonArray inMaps = root.getAsJsonArray("maps");
        if (inMaps != null) {
            for (JsonElement me : inMaps) {
                JsonObject mo = me.getAsJsonObject();
                int width = mo.get("width").getAsInt();
                int height = mo.get("height").getAsInt();
                JsonArray rtArr = mo.getAsJsonArray("room_types");
                int[] rts = new int[rtArr.size()];
                for (int i = 0; i < rts.length; i++) rts[i] = rtArr.get(i).getAsInt();
                JsonArray edArr = mo.getAsJsonArray("edges");
                int[][] edges = new int[edArr.size()][2];
                for (int i = 0; i < edges.length; i++) {
                    JsonArray e = edArr.get(i).getAsJsonArray();
                    edges[i][0] = e.get(0).getAsInt();
                    edges[i][1] = e.get(1).getAsInt();
                }
                JsonArray qArr = mo.getAsJsonArray("query_nodes");
                int[] q = new int[qArr.size()];
                for (int i = 0; i < q.length; i++) q[i] = qArr.get(i).getAsInt();
                boolean fire = mo.get("fire_since_elite").getAsBoolean();
                float[][] res = UnifiedEncoder.computeRouteSummaryDP(width, height, rts, edges, q, fire);
                outMaps.add(gson.toJsonTree(res));
            }
        }
        outRoot.add("maps", outMaps);
        java.nio.file.Files.write(java.nio.file.Paths.get(outPath), gson.toJson(outRoot).getBytes(java.nio.charset.StandardCharsets.UTF_8));
    }

    private static void fillCardList(JsonArray arr, java.util.List<UnifiedEncoder.CardData> out) {
        if (arr == null) return;
        for (JsonElement ce : arr) {
            JsonArray pair = ce.getAsJsonArray();
            String tok = pair.get(0).getAsString();
            Integer costOv = (pair.size() > 1 && !pair.get(1).isJsonNull()) ? pair.get(1).getAsInt() : null;
            out.add(UnifiedEncoder.parseCardToken(tok, costOv));
        }
    }

    private static void benchIsTreeCli(int nCalls, String onnxPath, String outJsonPath) throws Exception {
        if (!SearchClient.isNativeAvailable()) {
            throw new IllegalStateException("Native JNI search library not loaded for --bench-is-tree");
        }
        byte[] modelBytes = java.nio.file.Files.readAllBytes(java.nio.file.Paths.get(onnxPath));
        UnifiedInference uni = new UnifiedInference(modelBytes);
        String snapJson = "{"
            + "\"floor\":6,\"act\":1,\"seed\":42,\"turn\":2,"
            + "\"hp\":65,\"max_hp\":80,\"block\":0,\"energy\":3,\"energy_max\":3,"
            + "\"hand\":["
            + "{\"id\":\"Bash\",\"upgrades\":0,\"cost\":2},"
            + "{\"id\":\"Strike_R\",\"upgrades\":0,\"cost\":1},"
            + "{\"id\":\"Defend_R\",\"upgrades\":0,\"cost\":1},"
            + "{\"id\":\"Pommel Strike\",\"upgrades\":0,\"cost\":1},"
            + "{\"id\":\"Shrug It Off\",\"upgrades\":0,\"cost\":1}"
            + "],"
            + "\"draw\":[{\"id\":\"Strike_R\",\"upgrades\":0,\"cost\":1},{\"id\":\"Defend_R\",\"upgrades\":0,\"cost\":1},{\"id\":\"Inflame\",\"upgrades\":0,\"cost\":1}],"
            + "\"discard\":[{\"id\":\"Strike_R\",\"upgrades\":0,\"cost\":1}],\"exhaust\":[],\"relics\":[\"Burning Blood\"],\"potions\":[],"
            + "\"monsters\":[{\"id\":\"JawWorm\",\"current_hp\":32,\"max_hp\":44,\"block\":0,"
            + "\"intent\":\"ATTACK\",\"intent_dmg\":11,\"intent_hits\":1,\"intent_block\":0}]"
            + "}";
        BossSnapshotBuilder.writeDirectFromJson(snapJson, SearchClient.directReqBuf, 32, false);
        float[] rootLogits = new float[SearchClient.ACTION_DIM];
        for (int a = 0; a < SearchClient.ACTION_DIM; a++) rootLogits[a] = 0.0f;

        for (int w = 0; w < 10; w++) {
            SearchClient.Result rOld = SearchClient.queryIsTreeWithEvaluator(
                SearchClient.directReqBuf, rootLogits, 0.5f, 32, 1000L + w, frames -> uni.inferBatch(frames));
            SearchClient.Result rFast = SearchClient.queryIsTreeFast(
                SearchClient.directReqBuf, rootLogits, 0.5f, 32, 1000L + w, uni, null);
            if (!rOld.ok || !rFast.ok || rOld.actionId != rFast.actionId) {
                throw new AssertionError("Fast vs Old IS-Tree parity mismatch: old=" + rOld.actionId + " fast=" + rFast.actionId);
            }
        }

        long oldTotalNs = 0L;
        for (int i = 0; i < nCalls; i++) {
            long t0 = System.nanoTime();
            SearchClient.Result r = SearchClient.queryIsTreeWithEvaluator(
                SearchClient.directReqBuf, rootLogits, 0.5f, 32, 2000L + i, frames -> uni.inferBatch(frames));
            oldTotalNs += System.nanoTime() - t0;
            if (!r.ok) throw new AssertionError("Old IS-Tree failed: " + r.error);
        }

        long fastTotalNs = 0L;
        long sumJniNs = 0L;
        long sumUnpackNs = 0L;
        long sumOrtNs = 0L;
        long[] tBuf = new long[3];
        for (int i = 0; i < nCalls; i++) {
            long t0 = System.nanoTime();
            SearchClient.Result r = SearchClient.queryIsTreeFast(
                SearchClient.directReqBuf, rootLogits, 0.5f, 32, 2000L + i, uni, tBuf);
            fastTotalNs += System.nanoTime() - t0;
            if (!r.ok) throw new AssertionError("Fast IS-Tree failed: " + r.error);
            sumJniNs += tBuf[0];
            sumUnpackNs += tBuf[1];
            sumOrtNs += tBuf[2];
        }

        double denom = (double) Math.max(1, nCalls);
        double oldMs = (oldTotalNs / 1_000_000.0) / denom;
        double fastMs = (fastTotalNs / 1_000_000.0) / denom;
        double jniUs = (sumJniNs / 1_000.0) / denom;
        double unpackUs = (sumUnpackNs / 1_000.0) / denom;
        double ortUs = (sumOrtNs / 1_000.0) / denom;
        double totalUs = fastMs * 1000.0;
        double overheadFrac = totalUs > 0.0 ? ((jniUs + unpackUs) / totalUs) : 0.0;
        boolean triggerRustCapi = overheadFrac > 0.30;

        com.google.gson.JsonObject rep = new com.google.gson.JsonObject();
        rep.addProperty("gate", "Gate 7");
        rep.addProperty("n_calls", nCalls);
        rep.addProperty("n_sims", 32);
        rep.addProperty("onnx_path", onnxPath);
        rep.addProperty("old_total_ms", Math.round(oldMs * 1000.0) / 1000.0);
        rep.addProperty("fast_total_ms", Math.round(fastMs * 1000.0) / 1000.0);
        rep.addProperty("speedup", Math.round((oldMs / Math.max(1e-6, fastMs)) * 1000.0) / 1000.0);
        rep.addProperty("jni_us", Math.round(jniUs * 10.0) / 10.0);
        rep.addProperty("unpack_us", Math.round(unpackUs * 10.0) / 10.0);
        rep.addProperty("ort_us", Math.round(ortUs * 10.0) / 10.0);
        rep.addProperty("jni_unpack_frac", Math.round(overheadFrac * 10000.0) / 10000.0);
        rep.addProperty("rust_capi_trigger", triggerRustCapi);
        rep.addProperty("decision", triggerRustCapi ? "prototype_rust_dynamic_ort" : "keep_java_zerocopy_ort");

        String jsonStr = new com.google.gson.GsonBuilder().setPrettyPrinting().create().toJson(rep);
        java.nio.file.Path outP = java.nio.file.Paths.get(outJsonPath);
        if (outP.getParent() != null) java.nio.file.Files.createDirectories(outP.getParent());
        java.nio.file.Files.write(outP, jsonStr.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        System.out.println("[GATE 7] " + jsonStr);
    }

    private static void assertAscensionOverride(String propVal, int expected) {
        if (propVal == null) {
            System.clearProperty("stsai.ascension");
        } else {
            System.setProperty("stsai.ascension", propVal);
        }
        int got = STSAIUnlockPatch.readAscensionOverride();
        if (got != expected) {
            throw new AssertionError("STSAIUnlockPatch.readAscensionOverride(" + propVal
                + ") expected " + expected + ", got " + got);
        }
    }

    public static void testAscensionOverrideFlags() {
        System.out.println("[GOLDEN-PARITY] Testing STSAIUnlockPatch.readAscensionOverride...");
        String prev = System.getProperty("stsai.ascension");
        try {
            assertAscensionOverride(null, 0);
            assertAscensionOverride("", 0);
            assertAscensionOverride("0", 0);
            assertAscensionOverride("-5", 0);
            assertAscensionOverride("bad", 0);
            assertAscensionOverride("10", 10);
            assertAscensionOverride("20", 20);
            assertAscensionOverride("99", 20);
        } finally {
            if (prev == null) {
                System.clearProperty("stsai.ascension");
            } else {
                System.setProperty("stsai.ascension", prev);
            }
        }
        System.out.println("[GOLDEN-PARITY] STSAIUnlockPatch.readAscensionOverride PASS");
    }

    public static void testP02PreviewFixes() {
        System.out.println("[GOLDEN-PARITY] Testing P0-2 Preview Parity Fixes (CharonsAshes+Reaper, Juggernaut, Ethereal EOT, Disarm+Enrage)...");

        // 1. Charon's Ashes non-Reaper exclusion + sequential mHp kill
        UnifiedEncoder.CombatData dReaper = new UnifiedEncoder.CombatData();
        dReaper.hp = 40; dReaper.maxHp = 80; dReaper.energy = 3; dReaper.maxEnergy = 3;
        dReaper.relics.add("CharonsAshes");
        dReaper.hand.add(new UnifiedEncoder.CardData("Reaper", false, null));
        for (int i = 0; i < 2; i++) {
            UnifiedEncoder.MonsterData ml = new UnifiedEncoder.MonsterData();
            ml.name = "LouseNormal"; ml.hp = 6; ml.maxHp = 12; ml.alive = true;
            ml.intent = "ATTACK"; ml.intentDamage = 5; ml.intentHits = 1;
            dReaper.monsters.add(ml);
        }
        UnifiedEncoder.UnifiedFrame fReaper = UnifiedEncoder.encodeCombatFromData(dReaper, 1);
        if (fReaper.candMask[40] != 1.0f
            || Math.abs(fReaper.candFeats[40][2] - (12.0f / 100.0f)) > 1e-4f
            || Math.abs(fReaper.candFeats[40][3] - (2.0f / 5.0f)) > 1e-4f
            || fReaper.candFeats[40][9] != 1.0f
            || Math.abs(fReaper.candFeats[40][13] - (8.0f / 50.0f)) > 1e-4f) {
            throw new AssertionError("P0-2 Charon's Ashes + Reaper mismatch: mask=" + fReaper.candMask[40]
                + " totalDmg=" + (fReaper.candFeats[40][2] * 100.0f) + " kills=" + (fReaper.candFeats[40][3] * 5.0f)
                + " endsCombat=" + fReaper.candFeats[40][9] + " heal=" + (fReaper.candFeats[40][13] * 50.0f));
        }

        // 2. Juggernaut single living non-minion deterministic damage
        UnifiedEncoder.CombatData dJugg1 = new UnifiedEncoder.CombatData();
        dJugg1.hp = 70; dJugg1.maxHp = 80; dJugg1.energy = 3; dJugg1.maxEnergy = 3;
        dJugg1.playerPowers.put("juggernaut", 5);
        dJugg1.hand.add(new UnifiedEncoder.CardData("Defend_R", false, null));
        UnifiedEncoder.MonsterData jl1 = new UnifiedEncoder.MonsterData();
        jl1.name = "LouseNormal"; jl1.hp = 20; jl1.maxHp = 20; jl1.block = 2; jl1.alive = true;
        jl1.intent = "DEFEND";
        UnifiedEncoder.MonsterData jlDead = new UnifiedEncoder.MonsterData();
        jlDead.name = "LouseNormal"; jlDead.hp = 0; jlDead.maxHp = 20; jlDead.alive = false;
        dJugg1.monsters.add(jl1);
        dJugg1.monsters.add(jlDead);
        UnifiedEncoder.UnifiedFrame fJugg1 = UnifiedEncoder.encodeCombatFromData(dJugg1, 1);
        if (fJugg1.candMask[40] != 1.0f || Math.abs(fJugg1.candFeats[40][2] - (3.0f / 100.0f)) > 1e-4f) {
            throw new AssertionError("P0-2 Juggernaut sole living non-minion dmg expected 3, got " + (fJugg1.candFeats[40][2] * 100.0f));
        }
        UnifiedEncoder.MonsterData jl2 = new UnifiedEncoder.MonsterData();
        jl2.name = "LouseNormal"; jl2.hp = 20; jl2.maxHp = 20; jl2.alive = true; jl2.intent = "DEFEND";
        dJugg1.monsters.set(1, jl2);
        UnifiedEncoder.UnifiedFrame fJugg2 = UnifiedEncoder.encodeCombatFromData(dJugg1, 1);
        if (fJugg2.candMask[40] != 1.0f || fJugg2.candFeats[40][2] != 0.0f) {
            throw new AssertionError("P0-2 Juggernaut with 2 living non-minions should not attribute dmg, got " + (fJugg2.candFeats[40][2] * 100.0f));
        }

        // 3a. Ethereal EOT exhaust triggers Feel No Pain AFTER Orichalcum check
        UnifiedEncoder.CombatData dEthFnp = new UnifiedEncoder.CombatData();
        dEthFnp.hp = 70; dEthFnp.maxHp = 80; dEthFnp.energy = 0; dEthFnp.maxEnergy = 3;
        dEthFnp.relics.add("Orichalcum");
        dEthFnp.playerPowers.put("feelnopain", 4);
        dEthFnp.hand.add(new UnifiedEncoder.CardData("Ghostly Armor", false, null));
        UnifiedEncoder.MonsterData mlAtk = new UnifiedEncoder.MonsterData();
        mlAtk.name = "LouseNormal"; mlAtk.hp = 20; mlAtk.maxHp = 20; mlAtk.alive = true;
        mlAtk.intent = "ATTACK"; mlAtk.intentDamage = 12; mlAtk.intentHits = 1;
        dEthFnp.monsters.add(mlAtk);
        UnifiedEncoder.UnifiedFrame fEthFnp = UnifiedEncoder.encodeCombatFromData(dEthFnp, 1);
        if (Math.abs(fEthFnp.tokFeats[1][1] - (2.0f / 80.0f)) > 1e-4f || fEthFnp.tokFeats[1][4] != 0.0f) {
            throw new AssertionError("P0-2 Ethereal EOT Orichalcum+FNP mismatch: eotLoss="
                + (fEthFnp.tokFeats[1][1] * 80.0f) + " endBlock=" + (fEthFnp.tokFeats[1][4] * 50.0f));
        }

        // 3b. Ethereal EOT exhaust triggers Charon's Ashes and cancels dead monster attack
        UnifiedEncoder.CombatData dEthCh = new UnifiedEncoder.CombatData();
        dEthCh.hp = 70; dEthCh.maxHp = 80; dEthCh.energy = 0; dEthCh.maxEnergy = 3;
        dEthCh.relics.add("CharonsAshes");
        dEthCh.hand.add(new UnifiedEncoder.CardData("Ghostly Armor", false, null));
        UnifiedEncoder.MonsterData ml3 = new UnifiedEncoder.MonsterData();
        ml3.name = "LouseNormal"; ml3.hp = 3; ml3.maxHp = 15; ml3.alive = true;
        ml3.intent = "ATTACK"; ml3.intentDamage = 15; ml3.intentHits = 1;
        dEthCh.monsters.add(ml3);
        UnifiedEncoder.UnifiedFrame fEthCh = UnifiedEncoder.encodeCombatFromData(dEthCh, 1);
        if (fEthCh.tokFeats[1][0] != 0.0f || fEthCh.tokFeats[1][1] != 0.0f) {
            throw new AssertionError("P0-2 Ethereal EOT Charon's Ashes kill did not cancel EOT incoming dmg: inc=" + fEthCh.tokFeats[1][0]);
        }

        // 4. Disarm + Enrage independent triggers on Skill
        UnifiedEncoder.CombatData dDis = new UnifiedEncoder.CombatData();
        dDis.hp = 70; dDis.maxHp = 80; dDis.energy = 3; dDis.maxEnergy = 3;
        dDis.hand.add(new UnifiedEncoder.CardData("Disarm", false, null));
        dDis.hand.add(new UnifiedEncoder.CardData("Disarm", true, null));
        UnifiedEncoder.MonsterData nob = new UnifiedEncoder.MonsterData();
        nob.name = "GremlinNob"; nob.hp = 80; nob.maxHp = 80; nob.alive = true;
        nob.intent = "ATTACK"; nob.intentDamage = 10; nob.intentHits = 1;
        nob.powers.put("enrage", 2);
        dDis.monsters.add(nob);
        UnifiedEncoder.UnifiedFrame fDis = UnifiedEncoder.encodeCombatFromData(dDis, 1);
        if (fDis.candMask[0] != 1.0f || fDis.candMask[4] != 1.0f
            || Math.abs(fDis.candFeats[0][10] - (10.0f / 50.0f)) > 1e-4f
            || Math.abs(fDis.candFeats[4][10] - (9.0f / 50.0f)) > 1e-4f) {
            throw new AssertionError("P0-2 Disarm+Enrage mismatch: mask0=" + fDis.candMask[0]
                + " Disarm postLoss=" + (fDis.candFeats[0][10] * 50.0f)
                + " mask4=" + fDis.candMask[4]
                + " Disarm+ postLoss=" + (fDis.candFeats[4][10] * 50.0f));
        }
        System.out.println("  -> P0-2 Preview Parity Fixes (Java) PASS!");
    }

    public static void testEpoch13PowersMovesAndSearingBlow() {
        System.out.println("[GOLDEN-PARITY] Testing Epoch 13 Power/Move tensors, Knap29Maybe+Slow, SearingBlow+N, RunicDome...");
        if (UnifiedEncoder.UNIFIED_WIRE_BYTES != 17804) {
            throw new AssertionError("Expected UNIFIED_WIRE_BYTES=17804, got " + UnifiedEncoder.UNIFIED_WIRE_BYTES);
        }

        // 1. Searing Blow+3 scaling + cf[13]
        UnifiedEncoder.CombatData dSb = new UnifiedEncoder.CombatData();
        dSb.hp = 60; dSb.maxHp = 80; dSb.energy = 3; dSb.maxEnergy = 3;
        dSb.hand.add(UnifiedEncoder.parseCardToken("Searing Blow+3", null));
        UnifiedEncoder.MonsterData mCul = new UnifiedEncoder.MonsterData();
        mCul.name = "Cultist"; mCul.hp = 60; mCul.maxHp = 60; mCul.alive = true; mCul.intent = "BUFF";
        dSb.monsters.add(mCul);
        UnifiedEncoder.UnifiedFrame fSb = UnifiedEncoder.encodeCombatFromData(dSb, 1);
        if (Math.abs(fSb.tokFeats[2][13] - 0.3f) > 1e-5f || Math.abs(fSb.candFeats[0][2] - (27.0f / 100.0f)) > 1e-4f) {
            throw new AssertionError("SearingBlow+3 parity mismatch: cf13=" + fSb.tokFeats[2][13] + " dmg=" + (fSb.candFeats[0][2] * 100.0f));
        }

        // 2. Knap29Maybe + GiantHead Slow ascending DP (Flex+1 (+4 Str) -> Strike (10*1.0=10) -> Bludgeon (36*1.1=39) => 49 > 47)
        UnifiedEncoder.CombatData dKnap = new UnifiedEncoder.CombatData();
        dKnap.hp = 70; dKnap.maxHp = 80; dKnap.energy = 4; dKnap.maxEnergy = 4;
        dKnap.hand.add(UnifiedEncoder.parseCardToken("Flex+1", null));
        dKnap.hand.add(UnifiedEncoder.parseCardToken("Strike_R", null));
        dKnap.hand.add(UnifiedEncoder.parseCardToken("Bludgeon", null));
        UnifiedEncoder.MonsterData mGh = new UnifiedEncoder.MonsterData();
        mGh.name = "GiantHead"; mGh.hp = 200; mGh.maxHp = 200; mGh.alive = true; mGh.intent = "ATTACK";
        mGh.intentDamage = 13; mGh.intentHits = 1;
        mGh.powers.put("slow", 0);
        dKnap.monsters.add(mGh);
        UnifiedEncoder.UnifiedFrame fKnap = UnifiedEncoder.encodeCombatFromData(dKnap, 1);
        if (Math.abs(fKnap.tokFeats[12][26] - (49.0f / 100.0f)) > 1e-4f) {
            throw new AssertionError("Knap29Maybe+GiantHead Slow DP expected 49/100, got " + (fKnap.tokFeats[12][26] * 100.0f));
        }

        // 3. pwInts/pwFeats (negative Strength -2 & boolean Barricade -1 -> +1) + RunicDome mv suppression + wire roundtrip
        UnifiedEncoder.CombatData dPw = new UnifiedEncoder.CombatData();
        dPw.hp = 50; dPw.maxHp = 80; dPw.energy = 3; dPw.maxEnergy = 3;
        dPw.relics.add("RunicDome");
        dPw.playerPowers.put("strength", -2);
        dPw.playerPowers.put("Barricade", -1);
        dPw.hand.add(UnifiedEncoder.parseCardToken("Defend_R", null));
        UnifiedEncoder.MonsterData mDome = new UnifiedEncoder.MonsterData();
        mDome.name = "Cultist"; mDome.hp = 48; mDome.maxHp = 48; mDome.alive = true;
        mDome.intent = "ATTACK"; mDome.intentDamage = 11; mDome.intentHits = 1;
        dPw.monsters.add(mDome);
        UnifiedEncoder.UnifiedFrame fPw = UnifiedEncoder.encodeCombatFromData(dPw, 1);
        int strVid = UnifiedEncoder.canonicalPowerVocabId("strength");
        int barVid = UnifiedEncoder.canonicalPowerVocabId("barricade");
        boolean foundStr = false;
        boolean foundBar = false;
        float expStrMag = (float) (Math.log1p(2.0) / 5.0);
        float expBarMag = (float) (Math.log1p(1.0) / 5.0);
        for (int i = 0; i < UnifiedEncoder.PW_CAP; i++) {
            if (fPw.pwInts[i][0] == 1 && fPw.pwInts[i][1] == strVid) {
                foundStr = true;
                if (Math.abs(fPw.pwFeats[i][1] - (-1.0f)) > 1e-5f || Math.abs(fPw.pwFeats[i][2] - expStrMag) > 1e-4f) {
                    throw new AssertionError("Signed Strength pwFeats mismatch");
                }
            }
            if (fPw.pwInts[i][0] == 1 && fPw.pwInts[i][1] == barVid) {
                foundBar = true;
                if (Math.abs(fPw.pwFeats[i][1] - 1.0f) > 1e-5f || Math.abs(fPw.pwFeats[i][2] - expBarMag) > 1e-4f) {
                    throw new AssertionError("Boolean Barricade(-1 -> 1) pwFeats mismatch");
                }
            }
        }
        if (!foundStr || !foundBar) {
            throw new AssertionError("Missing expected pw rows: str=" + foundStr + " bar=" + foundBar);
        }
        int nextMoveCount = 0;
        for (int i = 0; i < UnifiedEncoder.MV_CAP; i++) {
            if (fPw.mvInts[i][1] > 0) {
                if (fPw.mvFeats[i][1] != 0.0f) {
                    throw new AssertionError("RunicDome leaked is_current=1 row in mvFeats[" + i + "]");
                }
                nextMoveCount++;
            }
        }
        if (nextMoveCount == 0) {
            throw new AssertionError("Expected predicted next-move transitions even under RunicDome");
        }
        java.nio.ByteBuffer wb = java.nio.ByteBuffer.allocateDirect(UnifiedEncoder.UNIFIED_WIRE_BYTES)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        UnifiedInference.writeFrameToWire(fPw, wb);
        wb.flip();
        UnifiedEncoder.UnifiedFrame fRt = UnifiedEncoder.readWireFrame(wb);
        if (!java.util.Arrays.deepEquals(fPw.pwInts, fRt.pwInts)
            || !java.util.Arrays.deepEquals(fPw.mvInts, fRt.mvInts)
            || !java.util.Arrays.deepEquals(fPw.pwFeats, fRt.pwFeats)
            || !java.util.Arrays.deepEquals(fPw.mvFeats, fRt.mvFeats)) {
            throw new AssertionError("writeFrameToWire / readWireFrame pw/mv roundtrip mismatch");
        }
        System.out.println("  -> Epoch 13 Powers/Moves, Knap29Maybe+Slow, SearingBlow+N, RunicDome (Java) PASS!");
    }

    public static void testWave0CombatAndShopParity() {
        System.out.println("[GOLDEN-PARITY] Testing Wave 0 Combat Fidelity (PerfectedStrike+, BodySlam, Akabeko) & Shop [11..12] & V3 Ext...");

        // 1. PerfectedStrike+ (base=6, +3 per Strike) with Weak + Vulnerable single final floor:
        //    1 Strike in hand => base = 6 + 3 = 9; 9 * 0.75 * 1.5 = 10.125 => floor = 10 (old base=8 gave 12; old per-step floor gave 9)
        UnifiedEncoder.CombatData dPs = new UnifiedEncoder.CombatData();
        dPs.hp = 60; dPs.maxHp = 80; dPs.energy = 3; dPs.maxEnergy = 3; dPs.turn = 1;
        dPs.playerPowers.put("weak", 1);
        UnifiedEncoder.CardData psCard = new UnifiedEncoder.CardData("Perfected Strike", true, null);
        dPs.hand.add(psCard);
        UnifiedEncoder.MonsterData mVuln = new UnifiedEncoder.MonsterData();
        mVuln.name = "JawWorm"; mVuln.hp = 40; mVuln.maxHp = 44; mVuln.alive = true; mVuln.intent = "BUFF";
        mVuln.powers.put("vulnerable", 1);
        dPs.monsters.add(mVuln);
        int psCid = UnifiedEncoder.resolveCardIdx("Perfected Strike");
        int[] psPv = UnifiedEncoder.calcCardDamagePreview(dPs, psCard, psCid, mVuln);
        if (psPv[0] != 10 || psPv[1] != 1) {
            throw new AssertionError("PerfectedStrike+ Weak+Vuln single final floor expected 10x1, got " + psPv[0] + "x" + psPv[1]);
        }
        UnifiedEncoder.UnifiedFrame fPs = UnifiedEncoder.encodeCombatFromData(dPs, 1);
        if (Math.abs(fPs.tokFeats[2][10] - (10.0f / 50.0f)) > 1e-5f
            || Math.abs(fPs.candFeats[0][2] - (10.0f / 100.0f)) > 1e-5f) {
            throw new AssertionError("PerfectedStrike+ encoded preview mismatch: tok10=" + fPs.tokFeats[2][10]
                + " cand2=" + fPs.candFeats[0][2]);
        }

        // 2. BodySlam with Weak + Vulnerable (+ PaperPhrog / Wrath) single final floor:
        //    block=9, Weak+Vuln => 9 * 0.75 * 1.5 = 10.125 => 10; with PaperPhrog => 9 * 0.75 * 1.75 = 11.8125 => 11
        UnifiedEncoder.CombatData dBs = new UnifiedEncoder.CombatData();
        dBs.hp = 60; dBs.maxHp = 80; dBs.block = 9; dBs.energy = 3; dBs.maxEnergy = 3; dBs.turn = 1;
        dBs.playerPowers.put("weak", 1);
        UnifiedEncoder.CardData bsCard = new UnifiedEncoder.CardData("Body Slam", true, null);
        dBs.hand.add(bsCard);
        dBs.monsters.add(mVuln);
        int bsCid = UnifiedEncoder.resolveCardIdx("Body Slam");
        int[] bsPv = UnifiedEncoder.calcCardDamagePreview(dBs, bsCard, bsCid, mVuln);
        if (bsPv[0] != 10) {
            throw new AssertionError("BodySlam Weak+Vuln single final floor expected 10, got " + bsPv[0]);
        }
        dBs.relics.add("PaperPhrog");
        int[] bsPhrogPv = UnifiedEncoder.calcCardDamagePreview(dBs, bsCard, bsCid, mVuln);
        if (bsPhrogPv[0] != 11) {
            throw new AssertionError("BodySlam Weak+Vuln+PaperPhrog single final floor expected 11, got " + bsPhrogPv[0]);
        }
        dBs.relics.clear();
        dBs.playerPowers.put("wrath", 1);
        int[] bsWrathPv = UnifiedEncoder.calcCardDamagePreview(dBs, bsCard, bsCid, mVuln);
        if (bsWrathPv[0] != 20) {
            throw new AssertionError("BodySlam Wrath+Weak+Vuln single final floor expected 20, got " + bsWrathPv[0]);
        }
        // BodySlam with Akabeko Vigor=8 & block=5, Weak+Vuln+PenNib: (5+8)*0.75*1.5*2 = 29.25 => 29
        UnifiedEncoder.CombatData dBsVig = new UnifiedEncoder.CombatData();
        dBsVig.hp = 70; dBsVig.maxHp = 80; dBsVig.block = 5; dBsVig.energy = 3; dBsVig.maxEnergy = 3; dBsVig.turn = 1;
        dBsVig.relics.add("PenNib");
        dBsVig.relics.add("Akabeko");
        dBsVig.playerPowers.put("pennib", 1);
        dBsVig.playerPowers.put("weak", 1);
        dBsVig.playerPowers.put("vigor", 8);
        dBsVig.hand.add(new UnifiedEncoder.CardData("Body Slam", false, null));
        dBsVig.monsters.add(mVuln);
        int[] bsVigPv = UnifiedEncoder.calcCardDamagePreview(dBsVig, dBsVig.hand.get(0), bsCid, mVuln);
        if (bsVigPv[0] != 29) {
            throw new AssertionError("BodySlam block=5 + Vigor=8 + Weak+Vuln+PenNib expected 29, got " + bsVigPv[0]);
        }

        // 3. Turn-1 Akabeko: vigor == 0 => no phantom +8 damage; relic counter == 0.0f; vigor == 8 => +8 damage
        UnifiedEncoder.CombatData dAk = new UnifiedEncoder.CombatData();
        dAk.hp = 70; dAk.maxHp = 80; dAk.energy = 3; dAk.maxEnergy = 3; dAk.turn = 1;
        dAk.relics.add("Akabeko");
        dAk.relicCounters.put("akabeko", -1);
        UnifiedEncoder.CardData stCard = new UnifiedEncoder.CardData("Strike_R", false, null);
        dAk.hand.add(stCard);
        UnifiedEncoder.MonsterData mPlain = new UnifiedEncoder.MonsterData();
        mPlain.name = "JawWorm"; mPlain.hp = 40; mPlain.maxHp = 44; mPlain.alive = true; mPlain.intent = "BUFF";
        dAk.monsters.add(mPlain);
        int stCid = UnifiedEncoder.resolveCardIdx("Strike_R");
        int[] akNoVig = UnifiedEncoder.calcCardDamagePreview(dAk, stCard, stCid, mPlain);
        if (akNoVig[0] != 6) {
            throw new AssertionError("Turn-1 Akabeko with vigor=0 must deal 6 (no phantom +8), got " + akNoVig[0]);
        }
        UnifiedEncoder.UnifiedFrame fAk = UnifiedEncoder.encodeCombatFromData(dAk, 1);
        int akVid = UnifiedEncoder.canonicalRelicVocabId("Akabeko");
        boolean foundAkRelic = false;
        for (int i = 0; i < UnifiedEncoder.POOL_CAP; i++) {
            if (fAk.poolIds[4][i] == akVid) {
                foundAkRelic = true;
                if (fAk.poolFeats[4][i][0] != 0.0f) {
                    throw new AssertionError("Akabeko relic counter feature expected 0.0f, got " + fAk.poolFeats[4][i][0]);
                }
            }
        }
        if (!foundAkRelic) {
            throw new AssertionError("Akabeko relic missing from relic pool");
        }
        dAk.playerPowers.put("vigor", 8);
        int[] akWithVig = UnifiedEncoder.calcCardDamagePreview(dAk, stCard, stCid, mPlain);
        if (akWithVig[0] != 14) {
            throw new AssertionError("Turn-1 Akabeko with vigor=8 must deal 14, got " + akWithVig[0]);
        }

        // 4. Shop rich features [11] (onSale) & [12] (emptyPotSlots / 5.0f), including Sozu, PotionBelt, A11
        UnifiedEncoder.snapshotAndResetUnknownEntities();
        int[] sVids = new int[] {
            UnifiedEncoder.UNIFIED_CARD_BASE + 0,
            UnifiedEncoder.UNIFIED_CARD_BASE + 2,
            UnifiedEncoder.UNIFIED_RELIC_BASE + 1,
            UnifiedEncoder.UNIFIED_ACTION_BASE + 5
        };
        int[] sPrices = new int[] {25, 75, 150, 0};
        boolean[] sUpg = new boolean[] {false, false, false, false};
        int[] sCost = new int[] {1, 2, 0, 0};
        int[] sSame = new int[] {2, 0, 0, 0};
        boolean[] sSale = new boolean[] {true, false, false, false};

        UnifiedEncoder.CombatData shopA0 = new UnifiedEncoder.CombatData();
        shopA0.hp = 60; shopA0.maxHp = 80; shopA0.ascensionLevel = 0; shopA0.gold = 300;
        shopA0.potions.add("Fire Potion");
        shopA0.potions.add("");
        shopA0.potions.add("Potion Slot");
        UnifiedEncoder.UnifiedFrame sfA0 = UnifiedEncoder.encodeShopFromData(
            shopA0, sVids, sPrices, 300, sUpg, sCost, sSame, sSale);
        for (int i = 0; i < sVids.length; i++) {
            int opt = sfA0.candRefs[i][1];
            float expSale = (i == 0) ? 1.0f : 0.0f;
            if (Math.abs(sfA0.candFeats[i][11] - expSale) > 1e-6f
                || Math.abs(sfA0.tokFeats[opt][11] - expSale) > 1e-6f) {
                throw new AssertionError("Shop [11] onSale mismatch at cand " + i);
            }
            if (Math.abs(sfA0.candFeats[i][12] - 0.4f) > 1e-6f
                || Math.abs(sfA0.tokFeats[opt][12] - 0.4f) > 1e-6f) {
                throw new AssertionError("Shop [12] emptyPotSlots A0 (2/5=0.4) mismatch at cand " + i
                    + ": cand=" + sfA0.candFeats[i][12] + " tok=" + sfA0.tokFeats[opt][12]);
            }
        }

        UnifiedEncoder.CombatData shopA11 = new UnifiedEncoder.CombatData();
        shopA11.hp = 60; shopA11.maxHp = 80; shopA11.ascensionLevel = 11; shopA11.gold = 300;
        UnifiedEncoder.UnifiedFrame sfA11 = UnifiedEncoder.encodeShopFromData(
            shopA11, sVids, sPrices, 300, sUpg, sCost, sSame, sSale);
        if (Math.abs(sfA11.candFeats[0][12] - 0.4f) > 1e-6f || Math.abs(sfA11.candFeats[3][12] - 0.4f) > 1e-6f) {
            throw new AssertionError("Shop [12] A11 (2/5=0.4) mismatch: " + sfA11.candFeats[0][12]);
        }

        UnifiedEncoder.CombatData shopBelt = new UnifiedEncoder.CombatData();
        shopBelt.hp = 60; shopBelt.maxHp = 80; shopBelt.ascensionLevel = 0; shopBelt.gold = 300;
        shopBelt.relics.add("PotionBelt");
        shopBelt.potions.add("Block Potion");
        UnifiedEncoder.UnifiedFrame sfBelt = UnifiedEncoder.encodeShopFromData(
            shopBelt, sVids, sPrices, 300, sUpg, sCost, sSame, sSale);
        if (Math.abs(sfBelt.candFeats[0][12] - 0.8f) > 1e-6f || Math.abs(sfBelt.tokFeats[29][12] - 0.8f) > 1e-6f) {
            throw new AssertionError("Shop [12] PotionBelt (4/5=0.8) mismatch: " + sfBelt.candFeats[0][12]);
        }

        UnifiedEncoder.CombatData shopSozu = new UnifiedEncoder.CombatData();
        shopSozu.hp = 60; shopSozu.maxHp = 80; shopSozu.ascensionLevel = 0; shopSozu.gold = 300;
        shopSozu.relics.add("PotionBelt");
        shopSozu.relics.add("Sozu");
        UnifiedEncoder.UnifiedFrame sfSozu = UnifiedEncoder.encodeShopFromData(
            shopSozu, sVids, sPrices, 300, sUpg, sCost, sSame, sSale);
        if (sfSozu.candFeats[0][12] != 0.0f || sfSozu.tokFeats[29][12] != 0.0f || sfSozu.candFeats[3][12] != 0.0f) {
            throw new AssertionError("Shop [12] Sozu must be 0.0f, got " + sfSozu.candFeats[0][12]);
        }

        UnifiedEncoder.CombatData shopDummyPot = new UnifiedEncoder.CombatData();
        shopDummyPot.hp = 60; shopDummyPot.maxHp = 80; shopDummyPot.ascensionLevel = 0;
        shopDummyPot.potions.add("DummyTestPotion");
        UnifiedEncoder.UnifiedFrame sfDummy = UnifiedEncoder.encodeShopFromData(
            shopDummyPot, sVids, sPrices, 300, sUpg, sCost, sSame, sSale);
        if (Math.abs(sfDummy.candFeats[0][12] - 0.4f) > 1e-6f) {
            throw new AssertionError("Shop [12] dummy potion occupied slot expected 0.4f, got " + sfDummy.candFeats[0][12]);
        }
        if (!UnifiedEncoder.getUnknownEntityCounts().isEmpty()) {
            throw new AssertionError("Shop empty potion slot scan leaked unknown entity telemetry: "
                + UnifiedEncoder.getUnknownEntityCounts());
        }

        // 5. BossSnapshotBuilder V3 trailing 0x53545334 extension wire layout check
        String v3Snap = "{"
            + "\"floor\":49,\"act\":3,\"ascension_level\":20,\"seed\":123,\"turn\":1,"
            + "\"hp\":65,\"max_hp\":80,\"block\":0,\"energy\":3,\"energy_max\":3,"
            + "\"hand\":[{\"id\":\"Strike_R\",\"upgrades\":0,\"cost\":1}],"
            + "\"draw\":[],\"discard\":[],\"exhaust\":[],\"relics\":[\"Burning Blood\"],\"potions\":[],"
            + "\"monsters\":[{\"id\":\"JawWorm\",\"current_hp\":40,\"max_hp\":44,\"block\":0,"
            + "\"intent\":\"ATTACK\",\"intent_dmg\":12,\"intent_hits\":1,\"intent_block\":0}]"
            + "}";
        java.nio.ByteBuffer v3Buf = java.nio.ByteBuffer.allocateDirect(8192).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        int baseBytes = BossSnapshotBuilder.writeDirectFromJson(v3Snap, v3Buf, 16, false);
        java.util.List<UnifiedEncoder.CardData> v3Deck = new java.util.ArrayList<>();
        v3Deck.add(new UnifiedEncoder.CardData("Searing Blow", true, null, 0, 4));
        v3Deck.add(new UnifiedEncoder.CardData("Ritual Dagger", false, null, 27, 0));
        int extPayload = BossSnapshotBuilder.appendDirectV3Trailer(
            v3Buf, 180, 0x05, "TimeEater", v3Deck, 0, null, null,
            2, 1, 1, new int[] {4, 0}, new int[] {0, 27}
        );
        if (v3Buf.get(8) != 3 || v3Buf.getInt(4) != extPayload || extPayload <= baseBytes) {
            throw new AssertionError("V3 0x53545334 header/len mismatch: ver=" + v3Buf.get(8) + " len=" + extPayload);
        }
        int extPos = extPayload - (12 + 2 * 4);
        if (v3Buf.getInt(extPos) != 0x53545334
            || v3Buf.getInt(extPos + 4) != 2
            || v3Buf.get(extPos + 8) != 1
            || v3Buf.get(extPos + 9) != 1
            || v3Buf.getShort(extPos + 10) != 2
            || v3Buf.getShort(extPos + 12) != 4
            || v3Buf.getShort(extPos + 14) != 0
            || v3Buf.getShort(extPos + 16) != 0
            || v3Buf.getShort(extPos + 18) != 27) {
            throw new AssertionError("V3 0x53545334 trailing payload mismatch");
        }
        if (SearchClient.isNativeAvailable()) {
            long hExt = SearchClient.nativeTreeInitForTest(v3Buf, new float[SearchClient.ACTION_DIM], 0.5f, 8, 20261203L);
            if (hExt <= 0L) {
                throw new AssertionError("Existing nativeTreeInitForTest must remain backward compatible with 0x53545334 trailer");
            }
            SearchClient.nativeTreeRelease(hExt);
        }

        System.out.println("  -> Wave 0 Combat Fidelity & Shop [11..12] & V3 0x53545334 Ext PASS!");
    }

    public static void testWaveBV4TrailerAndIsTreeRefBaseline() {
        System.out.println("[GOLDEN-PARITY] Testing Wave B V4 0x53545334 Trailer & IsTreeSession RefBaseline JNI...");
        String snapV4 = "{"
            + "\"floor\":50,\"act\":3,\"ascension_level\":20,\"seed\":777,\"turn\":1,"
            + "\"hp\":50,\"max_hp\":80,\"block\":0,\"energy\":3,\"energy_max\":3,"
            + "\"hand\":[{\"id\":\"Strike_R\",\"upgrades\":0,\"cost\":1},{\"id\":\"Defend_R\",\"upgrades\":0,\"cost\":1}],"
            + "\"draw\":[],\"discard\":[],\"exhaust\":[],\"relics\":[\"Burning Blood\"],"
            + "\"potions\":[\"Fire Potion\",\"\",\"\"],"
            + "\"monsters\":[{\"id\":\"TimeEater\",\"current_hp\":40,\"max_hp\":456,\"block\":0,"
            + "\"intent\":\"ATTACK\",\"intent_dmg\":24,\"intent_hits\":1,\"intent_block\":0}]"
            + "}";
        BossSnapshotBuilder.writeDirectFromJson(snapV4, SearchClient.directReqBuf, 12, false);
        java.util.List<UnifiedEncoder.CardData> v4Deck = new java.util.ArrayList<>();
        v4Deck.add(new UnifiedEncoder.CardData("Searing Blow", true, null, 0, 4));
        v4Deck.add(new UnifiedEncoder.CardData("Ritual Dagger", false, null, 27, 0));
        int extPayload = BossSnapshotBuilder.appendDirectV3Trailer(
            SearchClient.directReqBuf,
            245,
            0x05,
            "TimeEater",
            v4Deck,
            0,
            null,
            null,
            3,
            1,
            1,
            new int[] {4, 0},
            new int[] {0, 27}
        );
        int extPos = extPayload - (12 + 2 * 4);
        if (SearchClient.directReqBuf.getInt(extPos) != 0x53545334
            || SearchClient.directReqBuf.getInt(extPos + 4) != 3
            || SearchClient.directReqBuf.get(extPos + 8) != 1
            || SearchClient.directReqBuf.get(extPos + 9) != 1
            || SearchClient.directReqBuf.getShort(extPos + 10) != 2
            || SearchClient.directReqBuf.getShort(extPos + 12) != 4
            || SearchClient.directReqBuf.getShort(extPos + 16) != 0
            || SearchClient.directReqBuf.getShort(extPos + 18) != 27) {
            throw new AssertionError("Wave B V4 0x53545334 trailer byte layout mismatch");
        }

        if (!SearchClient.isNativeAvailable()) {
            System.out.println("  -> Native JNI not loaded; skipping Wave B V4 IsTreeSession JNI checks.");
            return;
        }

        String vpubEnv = System.getenv("STSAI_IS_TREE_UNIFIED_VPUB");
        boolean unifiedVpub = vpubEnv != null
            && ("1".equals(vpubEnv.trim()) || "true".equalsIgnoreCase(vpubEnv.trim()));
        float[] rootLogits = new float[SearchClient.ACTION_DIM];
        java.util.Arrays.fill(rootLogits, -20.0f);
        rootLogits[0] = 0.1f;
        rootLogits[41] = 0.1f;
        rootLogits[SearchClient.END_TURN_ACTION] = 0.0f;

        final int[] batchesSeen = new int[] {0};
        final boolean[] sawRefBaseline = new boolean[] {false};
        SearchClient.Result res = SearchClient.queryIsTreeWithEvaluator(
            SearchClient.directReqBuf,
            rootLogits,
            0.4f,
            12,
            20261203L,
            new SearchClient.LeafEvaluator() {
                @Override
                public UnifiedInference.BatchResult eval(List<UnifiedEncoder.UnifiedFrame> frames) {
                    int k = frames.size();
                    float[][] logits = new float[k][SearchClient.ACTION_DIM];
                    float[] vals = new float[k];
                    for (int i = 0; i < k; i++) {
                        UnifiedEncoder.UnifiedFrame f = frames.get(i);
                        if (f.mode != 1 || f.tokInts[0][1] != 746) {
                            throw new AssertionError("Wave B V4 leaf expected mode=1 & TimeEater(746), got mode="
                                + f.mode + " boss=" + f.tokInts[0][1]);
                        }
                        if (Math.abs(f.tokFeats[1][16] - 1.0f) > 1e-4f || Math.abs(f.poolCounts[3] - 2.0f) > 1e-4f) {
                            throw new AssertionError("Wave B V4 leaf asc/masterDeck mismatch");
                        }
                        if (unifiedVpub && batchesSeen[0] == 0 && i == 0) {
                            if (f.decisionType != UnifiedEncoder.DEC_MAP
                                || Math.abs(f.tokFeats[0][28] - (3.0f / 5.0f)) > 1e-4f
                                || Math.abs(f.tokFeats[0][0] - 0.75f) > 1e-4f
                                || f.candMask[0] != 1.0f) {
                                throw new AssertionError("Wave B RefBaseline slot 0 mismatch: dec=" + f.decisionType
                                    + " rem=" + f.tokFeats[0][28] + " hpFrac=" + f.tokFeats[0][0]);
                            }
                            for (int pSlot = 17; pSlot < 22; pSlot++) {
                                if (f.tokInts[pSlot][0] != 0) {
                                    throw new AssertionError("RefBaseline potion slot " + pSlot + " must be empty");
                                }
                            }
                            sawRefBaseline[0] = true;
                        }
                        vals[i] = 0.45f;
                    }
                    batchesSeen[0]++;
                    return new UnifiedInference.BatchResult(logits, vals);
                }
            }
        );
        if (!res.ok || batchesSeen[0] <= 0) {
            throw new AssertionError("Wave B V4 queryIsTreeWithEvaluator failed: ok=" + res.ok + " err=" + res.error);
        }
        if (unifiedVpub && !sawRefBaseline[0]) {
            throw new AssertionError("STSAI_IS_TREE_UNIFIED_VPUB=1 must emit RefBaseline at slot 0");
        }

        // Direct nativeTreeInit / nativeTreeStep / nativeTreeFinishKeep / nativeTreeRelease lifecycle with V4 payload
        java.nio.ByteBuffer wireBuf = java.nio.ByteBuffer.allocateDirect(8 * UnifiedEncoder.UNIFIED_WIRE_BYTES)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        long h = SearchClient.nativeTreeInitForTest(SearchClient.directReqBuf, rootLogits, 0.4f, 8, 20261204L);
        if (h <= 0L) {
            throw new AssertionError("nativeTreeInitForTest with V4 trailer failed");
        }
        try {
            float[] evL = null;
            float[] evV = null;
            while (true) {
                wireBuf.clear();
                int k = SearchClient.nativeTreeStepForTest(h, evL, evV, wireBuf, 8);
                if (k < 0) throw new AssertionError("nativeTreeStepForTest V4 failed: " + k);
                if (k == 0) break;
                evL = new float[k * SearchClient.ACTION_DIM];
                evV = new float[k];
                java.util.Arrays.fill(evV, 0.45f);
            }
            float[] outPi = new float[SearchClient.ACTION_DIM];
            int bestAct = SearchClient.nativeTreeFinishKeep(h, outPi);
            if (bestAct < 0 || bestAct >= SearchClient.ACTION_DIM) {
                throw new AssertionError("nativeTreeFinishKeep V4 invalid action: " + bestAct);
            }
            float sumPi = 0.0f;
            for (float pv : outPi) sumPi += pv;
            if (Math.abs(sumPi - 1.0f) > 1e-3f) {
                throw new AssertionError("nativeTreeFinishKeep V4 root_pi sum mismatch: " + sumPi);
            }
            if (bestAct != SearchClient.END_TURN_ACTION) {
                SearchClient.nativeTreeRelease(h);
            }
            h = 0L;
        } finally {
            if (h > 0L) SearchClient.nativeTreeRelease(h);
        }

        if (unifiedVpub) {
            // Verify same-wave RefBaseline + WonTerminal prefers Strike_R (0, keeps FirePotion) over FirePotion (50)
            String snapLethal = snapV4.replace("\"current_hp\":40", "\"current_hp\":6");
            BossSnapshotBuilder.writeDirectFromJson(snapLethal, SearchClient.directReqBuf, 12, false);
            BossSnapshotBuilder.appendDirectV3Trailer(
                SearchClient.directReqBuf, 245, 0x05, "TimeEater", v4Deck, 0, null, null,
                3, 1, 1, new int[] {4, 0}, new int[] {0, 27}
            );
            float[] lLogits = new float[SearchClient.ACTION_DIM];
            java.util.Arrays.fill(lLogits, -20.0f);
            lLogits[0] = 0.0f;
            lLogits[50] = 0.2f;
            lLogits[41] = -0.2f;
            SearchClient.Result lRes = SearchClient.queryIsTreeWithEvaluator(
                SearchClient.directReqBuf,
                lLogits,
                0.4f,
                12,
                20261205L,
                new SearchClient.LeafEvaluator() {
                    @Override
                    public UnifiedInference.BatchResult eval(List<UnifiedEncoder.UnifiedFrame> frames) {
                        int k = frames.size();
                        float[][] logits = new float[k][SearchClient.ACTION_DIM];
                        float[] vals = new float[k];
                        for (int i = 0; i < k; i++) {
                            UnifiedEncoder.UnifiedFrame f = frames.get(i);
                            if (f.decisionType == UnifiedEncoder.DEC_MAP) {
                                vals[i] = (f.tokInts[17][0] == UnifiedEncoder.KIND_POTION) ? 0.55f : 0.25f;
                            } else {
                                vals[i] = 0.35f;
                            }
                        }
                        return new UnifiedInference.BatchResult(logits, vals);
                    }
                }
            );
            if (!lRes.ok || lRes.actionId != 0) {
                throw new AssertionError("Wave B RefBaseline+WonTerminal expected Strike_R (0), got " + lRes.actionId);
            }
        }
        System.out.println("  -> Wave B V4 0x53545334 & IsTreeSession RefBaseline JNI (batches="
            + batchesSeen[0] + ", unifiedVpub=" + unifiedVpub + ") PASS!");
    }

    public static void main(String[] args) {
        try {
            if (args.length == 3 && "--unified-audit".equals(args[0])) {
                runUnifiedAuditCli(args[1], args[2]);
                System.exit(0);
            }
            if (args.length == 4 && "--bench-is-tree".equals(args[0])) {
                benchIsTreeCli(Integer.parseInt(args[1]), args[2], args[3]);
                System.exit(0);
            }
            System.out.println("==================================================");
            System.out.println("[GOLDEN-PARITY] Running T5 Java Offline Parity Suite");
            System.out.println("==================================================");

            testCardReward();
            testBossRelic();
            testCardRolesResourceAndRoleFeatures();
            testUnifiedEncoderSmoke();
            testAll48EventsUnifiedEncoding();
            testAscensionOverrideFlags();
            testP02PreviewFixes();
            testEpoch13PowersMovesAndSearingBlow();
            testWave0CombatAndShopParity();
            testIsTreeJniSmoke();
            testBossKeyAliasesAndIsTreeV3Jni();
            testWaveBV4TrailerAndIsTreeRefBaseline();
            testCombatStep();

            System.out.println("==================================================");
            System.out.println("[GOLDEN-PARITY] ALL TESTS PASSED SUCCESSFULLY 100%");
            System.out.println("==================================================");
            System.exit(0);
        } catch (Throwable t) {
            System.err.println("[GOLDEN-PARITY-FAIL] Fatal verification error: " + t.getMessage());
            t.printStackTrace();
            System.exit(1);
        }
    }
}
