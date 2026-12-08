package com.stsai;

import com.megacrit.cardcrawl.actions.GameActionManager;
import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.cards.CardQueueItem;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.monsters.AbstractMonster;
import com.megacrit.cardcrawl.potions.AbstractPotion;
import com.megacrit.cardcrawl.potions.PotionSlot;
import com.megacrit.cardcrawl.rooms.MonsterRoomBoss;
import com.megacrit.cardcrawl.rooms.MonsterRoomElite;
import com.megacrit.cardcrawl.ui.panels.EnergyPanel;

import java.lang.reflect.Field;
import java.util.List;

/**
 * Combat decision driver: handles zero-copy JNI MCTS / Flat Rollout queries,
 * neural full-action policy fallback, 1-step Bellman lookahead, defensive potion safety net,
 * and concrete card/potion/end-turn action execution.
 */
public final class CombatAgentDriver {

    private static final boolean STRICT_PURE = "1".equals(System.getProperty("stsai.pure.strict", "0"));

    private static int parseSimBudgetProp(String sysProp, String envVar, int fallback) {
        try {
            String raw = System.getProperty(sysProp);
            if (raw == null || raw.trim().isEmpty()) {
                raw = System.getenv(envVar);
            }
            if (raw != null && !raw.trim().isEmpty()) {
                return Math.max(1, Math.min(512, Integer.parseInt(raw.trim())));
            }
        } catch (Throwable ignored) {}
        return fallback;
    }

    static int resolveIsTreeSimBudget(boolean isBoss, boolean isElite) {
        int base = parseSimBudgetProp("stsai.is_tree.sims", "STSAI_IS_TREE_SIMS", 32);
        if (isBoss) {
            return parseSimBudgetProp("stsai.is_tree.boss_sims", "STSAI_IS_TREE_BOSS_SIMS", base);
        }
        if (isElite) {
            return parseSimBudgetProp("stsai.is_tree.elite_sims", "STSAI_IS_TREE_ELITE_SIMS", base);
        }
        return parseSimBudgetProp("stsai.is_tree.hall_sims", "STSAI_IS_TREE_HALL_SIMS", base);
    }

    public void handleCombatTurn(AbstractPlayer p, ONNXInference model, ModLifecycleBridge bridge) {
        if (AbstractDungeon.isScreenUp) return;
        if (AbstractDungeon.getMonsters() == null || AbstractDungeon.getMonsters().areMonstersBasicallyDead()) return;

        GameActionManager am = AbstractDungeon.actionManager;
        if (am.phase != GameActionManager.Phase.WAITING_ON_USER) return;
        if (am.turnHasEnded || p.endTurnQueued) return;
        if (!am.cardQueue.isEmpty() || !am.actions.isEmpty()) return;

        if (AbstractDungeon.overlayMenu == null
            || AbstractDungeon.overlayMenu.endTurnButton == null
            || !AbstractDungeon.overlayMenu.endTurnButton.enabled) {
            return;
        }

        // Wait until first-turn monster intents exist (skip DEBUG placeholder frames).
        if (AbstractDungeon.getMonsters() != null) {
            for (AbstractMonster mchk : AbstractDungeon.getMonsters().monsters) {
                if (mchk.isDying || mchk.currentHealth <= 0) continue;
                if (mchk.intent == null || mchk.intent == AbstractMonster.Intent.DEBUG) {
                    return;
                }
            }
        }

        boolean isBoss = (AbstractDungeon.getCurrRoom() instanceof MonsterRoomBoss);
        boolean isElite = (AbstractDungeon.getCurrRoom() instanceof MonsterRoomElite);
        if (!isElite && !isBoss && AbstractDungeon.getMonsters() != null) {
            for (AbstractMonster m : AbstractDungeon.getMonsters().monsters) {
                if (m != null && !m.isDying && m.currentHealth > 0) {
                    if (m.type == AbstractMonster.EnemyType.ELITE) {
                        isElite = true;
                        break;
                    } else if (m.type == AbstractMonster.EnemyType.BOSS) {
                        isBoss = true;
                        break;
                    }
                }
            }
        }

        String searchProp = System.getProperty("stsai.search", System.getenv("STSAI_SEARCH"));
        String searchMode = System.getProperty("stsai.search_mode", System.getenv("STSAI_SEARCH_MODE"));
        boolean searchModeSpecified = (searchMode != null && !searchMode.trim().isEmpty()
            && !"pure".equalsIgnoreCase(searchMode.trim())
            && !"off".equalsIgnoreCase(searchMode.trim())
            && !"none".equalsIgnoreCase(searchMode.trim()));
        if (searchMode == null || searchMode.trim().isEmpty()) {
            searchMode = "all";
        }
        boolean searchExplicitlyDisabled = (searchProp != null && (
            "0".equals(searchProp.trim())
            || "false".equalsIgnoreCase(searchProp.trim())
            || "off".equalsIgnoreCase(searchProp.trim())
            || "no".equalsIgnoreCase(searchProp.trim())));
        boolean searchExplicitlyEnabled = (searchProp != null && (
            "1".equals(searchProp.trim())
            || "true".equalsIgnoreCase(searchProp.trim())
            || "on".equalsIgnoreCase(searchProp.trim())
            || "yes".equalsIgnoreCase(searchProp.trim())));
        boolean searchEnabled = searchExplicitlyEnabled || (searchModeSpecified && !searchExplicitlyDisabled);
        boolean shouldSearch;
        if ("all".equalsIgnoreCase(searchMode)) {
            shouldSearch = true;
        } else if ("boss_only".equalsIgnoreCase(searchMode)) {
            shouldSearch = isBoss;
        } else if ("elite_boss_act23".equalsIgnoreCase(searchMode)) {
            shouldSearch = (isBoss || isElite || AbstractDungeon.actNum >= 2);
        } else {
            shouldSearch = true;
        }

        try {
            TelemetryLogger.onDecision(p);
        } catch (Throwable t) {
            System.err.println("[STS-AI][WARN] TelemetryLogger.onDecision failed: " + t.getMessage());
        }

        if (searchEnabled && shouldSearch) {
            String battleType = isBoss ? "BOSS" : (isElite ? "ELITE" : "ACT" + AbstractDungeon.actNum + "_COMBAT");
            try {
                float[] preMask = StateEncoder.encodeActionMask(p);
                int validCount = 0;
                int singleAction = -1;
                for (int a = 0; a < preMask.length; a++) {
                    if (preMask[a] > 0.5f) {
                        validCount++;
                        singleAction = a;
                    }
                }
                if (validCount == 1 && singleAction >= 0) {
                    SearchClient.releaseCachedIsTree();
                    int chosen = singleAction;
                    System.out.println(String.format("[STS-AI] Turn %d | %s SINGLE LEGAL ACTION -> action %d (fast pruned search)",
                        AbstractDungeon.actionManager.turn, battleType, chosen));
                    try {
                        float[] obs = StateEncoder.encode(p);
                        float[] logits = model != null ? model.predictPolicy(obs) : new float[StateEncoder.ACTION_DIM];
                        ObsDumper.dump(obs, preMask, logits, chosen, p);
                    } catch (Throwable t) {
                        System.err.println("[STS-AI][WARN] ObsDumper single-action dump failed: " + t.getMessage());
                    }
                    executeCombatAction(p, chosen, 999.0f, bridge);
                    return;
                }

                String searchAlgoRaw = System.getProperty("stsai.search_algo", System.getenv("STSAI_SEARCH_ALGO"));
                UnifiedInference uniModelTree = UnifiedInference.getIfEnabled();
                boolean useIsTree;
                if (searchAlgoRaw != null && !searchAlgoRaw.trim().isEmpty()) {
                    useIsTree = "is_tree".equalsIgnoreCase(searchAlgoRaw.trim());
                } else {
                    // Default to IS-Tree V3 whenever UnifiedNet is active (override via -Dstsai.search_algo=mcts).
                    useIsTree = (uniModelTree != null);
                }
                if (useIsTree && uniModelTree != null && SearchClient.isNativeAvailable()) {
                    {
                        int isTreeSims = resolveIsTreeSimBudget(isBoss, isElite);
                        float[] rootLogits;
                        float rootLeafValue;
                        if (SearchClient.isIsTreeV3Enabled()) {
                            // Wave 1A: V3 DirectByteBuffer passes full CombatRunContext so leaves run in mode=1;
                            // root needs only 1 mode=1 forward pass for both policy logits and value!
                            UnifiedEncoder.UnifiedFrame rootFrame = UnifiedEncoder.encodeLiveCombat(p, 1);
                            UnifiedInference.Result rootRes = uniModelTree.infer(rootFrame);
                            rootLogits = rootRes.logits;
                            rootLeafValue = rootRes.value;
                        } else {
                            // Legacy V2 fallback: root policy uses mode=1, leaf/root value uses mode=0.
                            UnifiedEncoder.UnifiedFrame rootFrame = UnifiedEncoder.encodeLiveCombat(p, 1);
                            UnifiedEncoder.UnifiedFrame rootLeafFrame = UnifiedEncoder.encodeLiveCombat(p, 0);
                            UnifiedInference.BatchResult rootBatch = uniModelTree.inferBatch(
                                java.util.Arrays.asList(rootFrame, rootLeafFrame));
                            rootLogits = rootBatch.logits[0];
                            rootLeafValue = rootBatch.values[1];
                        }
                        int cardsPlayedSeed = (AbstractDungeon.actionManager != null && AbstractDungeon.actionManager.cardsPlayedThisTurn != null)
                            ? AbstractDungeon.actionManager.cardsPlayedThisTurn.size() : 0;
                        long treeSeed = ((long) cardsPlayedSeed << 48)
                            ^ ((long) AbstractDungeon.actionManager.turn << 32)
                            ^ ((long) AbstractDungeon.floorNum << 16)
                            ^ (long) (p.currentHealth & 0xFFFF);
                        SearchClient.Result treeRes = SearchClient.queryIsTree(
                            p, uniModelTree, rootLogits, rootLeafValue, isTreeSims, treeSeed);
                        if (treeRes.ok && treeRes.actionId >= 0 && treeRes.actionId < StateEncoder.ACTION_DIM
                            && preMask[treeRes.actionId] > 0.5f) {
                            System.out.println(String.format(java.util.Locale.US,
                                "[STS-AI] Turn %d | %s IS_TREE SEARCH [%s] -> %s (actionId: %d) in %.2f ms",
                                AbstractDungeon.actionManager.turn, battleType, treeRes.channel, treeRes.command,
                                treeRes.actionId, treeRes.latencyMs));
                            if (ObsDumper.enabled()) {
                                try {
                                    float[] obs = StateEncoder.encode(p);
                                    ObsDumper.dump(obs, preMask, rootLogits, treeRes.actionId, p);
                                } catch (Throwable t) {
                                    System.err.println("[STS-AI][WARN] ObsDumper is_tree dump failed: " + t.getMessage());
                                }
                            }
                            executeCombatAction(p, treeRes.actionId, 999.0f, bridge);
                            return;
                        }
                        SearchClient.releaseCachedIsTree();
                        System.err.println("[STS-AI][WARN] " + battleType + " IS_TREE unavailable ("
                            + (treeRes != null ? treeRes.error : "null") + ") -> fallback to policy");
                    }
                } else {
                    int act = AbstractDungeon.actNum;
                boolean intentsHidden = (p != null && p.hasRelic("Runic Dome"));
                int incoming = computeIncomingIntentDamage(p);
                int unblockedThreat = Math.max(0, incoming - p.currentBlock);

                int simulations;
                if (isBoss || isElite) {
                    simulations = (act <= 1) ? 80 : ((act == 2) ? 150 : 200);
                } else if (intentsHidden || unblockedThreat > 0) {
                    simulations = (act <= 1) ? 60 : ((act == 2) ? 120 : 140);
                } else {
                    simulations = (act <= 1) ? 40 : ((act == 2) ? 80 : 100);
                }

                int currEnergy = EnergyPanel.getCurrentEnergy();
                if (currEnergy == 0 && validCount <= 2) {
                    simulations = Math.min(simulations, 30);
                }

                float[] priorProbs = null;
                boolean forwardPrior = AIBattleController.isSearchPriorEnabled();
                if (model != null && forwardPrior) {
                    try {
                        float[] pObs = StateEncoder.encode(p);
                        float[] pLogits = model.predictPolicy(pObs);
                        float maxLogit = -1e9f;
                        for (int a = 0; a < StateEncoder.ACTION_DIM; a++) {
                            if (preMask[a] > 0.5f && pLogits[a] > maxLogit) {
                                maxLogit = pLogits[a];
                            }
                        }
                        float sumExp = 0.0f;
                        float[] probs = new float[StateEncoder.ACTION_DIM];
                        for (int a = 0; a < StateEncoder.ACTION_DIM; a++) {
                            if (preMask[a] > 0.5f) {
                                probs[a] = (float) Math.exp(pLogits[a] - maxLogit);
                                sumExp += probs[a];
                            }
                        }
                        if (sumExp > 1e-6f) {
                            for (int a = 0; a < StateEncoder.ACTION_DIM; a++) {
                                probs[a] = (preMask[a] > 0.5f) ? (probs[a] / sumExp) : 0.0f;
                            }
                            priorProbs = probs;
                        }
                    } catch (Throwable t) {
                        System.err.println("[STS-AI][WARN] Prior policy computation failed: " + t.getMessage());
                    }
                }

                // Zero-copy binary DirectByteBuffer JNI path when native library is loaded;
                // build JSON lazily only when ObsDumper needs it or socket fallback is invoked.
                SearchClient.Result res = null;
                if (SearchClient.isNativeAvailable()) {
                    if (ObsDumper.enabled()) {
                        ObsDumper.dumpSearchState(appendPriorToJson(BossSnapshotBuilder.build(p), priorProbs));
                    }
                    res = SearchClient.queryDirect(p, priorProbs, simulations);
                }
                if (res == null || !res.ok) {
                    if (res != null && !res.ok) {
                        System.err.println("[STS-AI][WARN] DirectByteBuffer JNI returned error (" + res.error + "), falling back to JSON/socket.");
                    }
                    String snapshotJson = appendPriorToJson(BossSnapshotBuilder.build(p), priorProbs);
                    if (ObsDumper.enabled() && !SearchClient.isNativeAvailable()) {
                        ObsDumper.dumpSearchState(snapshotJson);
                    }
                    res = SearchClient.query(snapshotJson, simulations, 1500);
                }

                if (res.ok && res.actionId >= 0 && res.actionId < StateEncoder.ACTION_DIM) {
                    float[] mask = StateEncoder.encodeActionMask(p);
                    if (mask[res.actionId] > 0.5f) {
                        System.out.println(String.format("[STS-AI] Turn %d | %s MCTS SEARCH [%s] -> %s (actionId: %d) in %.2f ms",
                            AbstractDungeon.actionManager.turn, battleType, res.channel, res.command, res.actionId, res.latencyMs));
                        try {
                            float[] obs = StateEncoder.encode(p);
                            float[] logits = model != null ? model.predictPolicy(obs) : new float[StateEncoder.ACTION_DIM];
                            ObsDumper.dump(obs, mask, logits, res.actionId, p);
                        } catch (Throwable t) {
                            System.err.println("[STS-AI][WARN] ObsDumper search decision dump failed: " + t.getMessage());
                        }
                        executeCombatAction(p, res.actionId, 999.0f, bridge);
                        return;
                    } else {
                        System.out.println(String.format("[STS-AI] %s search recommended masked action %d (%s) -> fallback to policy",
                            battleType, res.actionId, res.command));
                    }
                } else {
                        System.out.println("[STS-AI] " + battleType + " search unavailable (" + res.error + ") -> fallback to policy");
                    }
                }
            } catch (Throwable t) {
                SearchClient.releaseCachedIsTree();
                System.out.println("[STS-AI] " + battleType + " search exception: " + t.getMessage() + " -> fallback to policy");
            }
        }

        try {
            SearchClient.releaseCachedIsTree();
            UnifiedInference uniModel = UnifiedInference.getIfEnabled();
            float[] mask = StateEncoder.encodeActionMask(p);
            float[] logits;
            float[] obs = null;
            if (uniModel != null) {
                UnifiedEncoder.UnifiedFrame uFrame = UnifiedEncoder.encodeLiveCombat(p, 1);
                UnifiedInference.Result uRes = uniModel.infer(uFrame);
                logits = uRes.logits;
                for (int a = 0; a < Math.min(mask.length, uFrame.candMask.length); a++) {
                    if (uFrame.candMask[a] < 0.5f) {
                        mask[a] = 0.0f;
                    }
                }
                if (ObsDumper.enabled()) {
                    obs = StateEncoder.encode(p);
                }
            } else {
                obs = StateEncoder.encode(p);
                logits = model.predictPolicy(obs);
            }

            int bestAction = StateEncoder.END_TURN_ACTION;
            float maxCardLogit = -1e9f;
            boolean hasPlayableCards = false;

            for (int a = 0; a < StateEncoder.ACTION_DIM; a++) {
                if (mask[a] > 0.5f) {
                    if (a < 50) {
                        hasPlayableCards = true;
                    }
                    if (logits[a] > maxCardLogit) {
                        maxCardLogit = logits[a];
                        bestAction = a;
                    }
                }
            }

            boolean useSearch = searchEnabled && shouldSearch;
            String lookaheadProp = System.getProperty("stsai.lookahead", System.getenv("STSAI_LOOKAHEAD"));
            boolean isLookaheadEnabled = (lookaheadProp == null
                || (!"0".equals(lookaheadProp.trim()) && !"false".equalsIgnoreCase(lookaheadProp.trim())));
            if (!useSearch && STRICT_PURE) {
                isLookaheadEnabled = false;
            }

            if (uniModel == null && isLookaheadEnabled && SearchClient.isNativeAvailable() && model != null) {
                try {
                    java.util.List<Integer> validActs = new java.util.ArrayList<>(8);
                    for (int a = 0; a < StateEncoder.ACTION_DIM; a++) {
                        if (mask[a] > 0.5f) {
                            validActs.add(a);
                        }
                    }
                    if (validActs.size() > 1) {
                        validActs.sort((a1, a2) -> Float.compare(logits[a2], logits[a1]));
                        int k = Math.min(3, validActs.size());
                        if (logits[validActs.get(0)] - logits[validActs.get(1)] < 6.0f) {
                            int[] candidates = new int[k];
                            for (int i = 0; i < k; i++) candidates[i] = validActs.get(i);

                            String snapJson = BossSnapshotBuilder.build(p);
                            java.util.List<SearchClient.ActionPreview> previews = SearchClient.previewActions(snapJson, candidates);

                            if (previews != null && previews.size() == k) {
                                float[][] obsBatch = new float[k][StateEncoder.OBS_DIM];
                                for (int i = 0; i < k; i++) {
                                    obsBatch[i] = previews.get(i).obs;
                                }
                                float[] succValues = model.predictValues(obsBatch);

                                float wr = 0.25f;
                                float gamma = 0.99f;
                                float bestQ = -1e9f;
                                int bestCand = candidates[0];

                                boolean cardHasPositiveBenefit = false;
                                for (int i = 0; i < k; i++) {
                                    SearchClient.ActionPreview prev = previews.get(i);
                                    if (prev.action < StateEncoder.END_TURN_ACTION && prev.reward > 0.0f) {
                                        cardHasPositiveBenefit = true;
                                        break;
                                    }
                                }

                                for (int i = 0; i < k; i++) {
                                    SearchClient.ActionPreview prev = previews.get(i);
                                    float q = prev.isTerminal
                                        ? (prev.isWin ? Math.max(25.0f, prev.reward) : -25.0f)
                                        : (wr * prev.reward + gamma * succValues[i]);
                                    if (prev.action == StateEncoder.END_TURN_ACTION && cardHasPositiveBenefit) {
                                        q -= 0.5f;
                                    }
                                    if (q > bestQ) {
                                        bestQ = q;
                                        bestCand = prev.action;
                                    }
                                }

                                if (bestCand != bestAction) {
                                    System.out.println(String.format(java.util.Locale.US,
                                        "[STS-AI] Turn %d | 1-Step Lookahead switched action %d (logit: %.2f) -> %d (Q: %.3f)",
                                        AbstractDungeon.actionManager.turn, bestAction, logits[bestAction], bestCand, bestQ));
                                    bestAction = bestCand;
                                    maxCardLogit = logits[bestCand];
                                }
                            }
                        }
                    }
                } catch (Throwable t) {
                    System.err.println("[STS-AI][WARN] 1-step lookahead failed: " + t.getMessage());
                }
            }

            if (!hasPlayableCards || EnergyPanel.getCurrentEnergy() <= 0) {
                int safetyAction = (!useSearch && STRICT_PURE) ? -1 : pickSafetyPotionAction(p, mask);
                if (safetyAction >= 0) {
                    bestAction = safetyAction;
                    maxCardLogit = 999.0f;
                } else if (bestAction == StateEncoder.END_TURN_ACTION) {
                    float maskSum = 0.0f;
                    for (int i = 0; i < 50; i++) maskSum += mask[i];
                    int handSize = (p.hand == null) ? -1 : p.hand.size();
                    int handGroup = (p.hand == null || p.hand.group == null) ? -1 : p.hand.group.size();
                    if (EnergyPanel.getCurrentEnergy() > 0) {
                        System.out.println("[STS-AI] DiagEndTurn: energy=" + EnergyPanel.getCurrentEnergy()
                            + " handSize=" + handSize + " handGroup=" + handGroup
                            + " cardMaskSum=" + maskSum + " amPhase=" + AbstractDungeon.actionManager.phase);
                    }
                    float potLogit = -1e9f;
                    float potMaskSum = 0.0f;
                    for (int a = StateEncoder.POTION_BASE; a < StateEncoder.END_TURN_ACTION; a++) {
                        if (mask[a] > 0.5f) {
                            potMaskSum += 1.0f;
                            if (logits[a] > potLogit) potLogit = logits[a];
                        }
                    }
                    int nPots = 0;
                    if (p.potions != null) {
                        for (AbstractPotion pp : p.potions) {
                            if (pp != null && !(pp instanceof PotionSlot)) nPots++;
                        }
                    }
                    System.out.println(String.format("[STS-AI] DiagPotion: pots=%d potMaskSum=%.0f potLogit=%.3f endTurnLogit=%.3f",
                        nPots, potMaskSum, potLogit, logits[StateEncoder.END_TURN_ACTION]));
                }
            }

            if (ObsDumper.enabled() && obs != null) {
                ObsDumper.dump(obs, mask, logits, bestAction, p);
            }
            executeCombatAction(p, bestAction, maxCardLogit, bridge);

        } catch (Throwable t) {
            System.out.println("[STS-AI] CombatError: " + t.getClass().getSimpleName() + ": " + t.getMessage());
            StackTraceElement[] st = t.getStackTrace();
            for (int i = 0; i < Math.min(4, st.length); i++) {
                System.out.println("[STS-AI] CombatError at " + st[i]);
            }
            System.err.println("[STS-AI] Error during AI combat inference: " + t.getMessage());
            t.printStackTrace();
            triggerOfficialEndTurn(bridge);
        }
    }

    private static int computeIncomingIntentDamage(AbstractPlayer p) {
        if (p != null && p.hasRelic("Runic Dome")) {
            return 0;
        }
        int incoming = 0;
        if (AbstractDungeon.getMonsters() != null) {
            for (AbstractMonster m : AbstractDungeon.getMonsters().monsters) {
                if (m != null && !m.isDeadOrEscaped() && m.getIntentDmg() > 0) {
                    int hits = 1;
                    try {
                        Field fMulti = AbstractMonster.class.getDeclaredField("isMultiDmg");
                        fMulti.setAccessible(true);
                        if (fMulti.getBoolean(m)) {
                            Field fAmt = AbstractMonster.class.getDeclaredField("intentMultiAmt");
                            fAmt.setAccessible(true);
                            hits = Math.max(1, fAmt.getInt(m));
                        }
                    } catch (Throwable t) {
                        System.err.println("[STS-AI][WARN] intentMultiAmt reflection failed: " + t.getMessage());
                    }
                    incoming += Math.max(0, m.getIntentDmg()) * hits;
                }
            }
        }
        return incoming;
    }

    private static String appendPriorToJson(String snapshotJson, float[] priorProbs) {
        if (priorProbs == null) return snapshotJson;
        StringBuilder sbPrior = new StringBuilder(512);
        sbPrior.append("[");
        for (int a = 0; a < StateEncoder.ACTION_DIM; a++) {
            if (a > 0) sbPrior.append(",");
            float v = a < priorProbs.length ? priorProbs[a] : 0.0f;
            if (v > 0.0f) {
                sbPrior.append(String.format(java.util.Locale.US, "%.5f", v));
            } else {
                sbPrior.append("0.0");
            }
        }
        sbPrior.append("]");
        int lastBrace = snapshotJson.lastIndexOf('}');
        if (lastBrace >= 0) {
            return snapshotJson.substring(0, lastBrace) + ",\"prior\":" + sbPrior.toString() + "}";
        }
        return snapshotJson;
    }

    public int pickSafetyPotionAction(AbstractPlayer p, float[] mask) {
        if (p.potions == null) return -1;
        int incoming = computeIncomingIntentDamage(p);
        int unblocked = Math.max(0, incoming - p.currentBlock);
        if (unblocked <= 0) return -1;
        boolean lethal = unblocked >= p.currentHealth;
        if (!lethal && unblocked < 12) return -1;

        int slots = Math.min(StateEncoder.POTION_SLOTS, p.potions.size());
        for (int slot = 0; slot < slots; slot++) {
            AbstractPotion pot = p.potions.get(slot);
            if (pot == null || pot instanceof PotionSlot || !pot.canUse()) continue;
            if (pot instanceof com.megacrit.cardcrawl.potions.BlockPotion) {
                int act = StateEncoder.POTION_BASE + slot * 5 + 4;
                if (mask[act] > 0.5f) {
                    System.out.println(String.format("[STS-AI] SafetyNet: Block Potion vs unblocked %d%s",
                        unblocked, lethal ? " (LETHAL)" : ""));
                    return act;
                }
            }
        }
        if (lethal) {
            for (int slot = 0; slot < slots; slot++) {
                AbstractPotion pot = p.potions.get(slot);
                if (pot == null || pot instanceof PotionSlot || !pot.canUse()) continue;
                if (pot instanceof com.megacrit.cardcrawl.potions.BloodPotion) {
                    int act = StateEncoder.POTION_BASE + slot * 5 + 4;
                    if (mask[act] > 0.5f) {
                        System.out.println("[STS-AI] SafetyNet: Blood Potion vs LETHAL " + unblocked);
                        return act;
                    }
                }
            }
            for (int slot = 0; slot < slots; slot++) {
                AbstractPotion pot = p.potions.get(slot);
                if (pot == null || pot instanceof PotionSlot || !pot.canUse()) continue;
                String pid = pot.ID != null ? pot.ID.toLowerCase() : "";
                if (pid.contains("ghost") || pid.contains("heartofiron") || pid.contains("essenceofsteel")) {
                    int act = StateEncoder.POTION_BASE + slot * 5 + 4;
                    if (mask[act] > 0.5f) {
                        System.out.println("[STS-AI] SafetyNet: Defensive Potion " + pot.name + " vs LETHAL " + unblocked);
                        return act;
                    }
                }
            }
        }
        return -1;
    }

    public void triggerOfficialEndTurn(ModLifecycleBridge bridge) {
        System.out.println(String.format("[STS-AI] Turn %d | Energy: %d | HP: %d/%d -> Clicking [END TURN] Button",
            AbstractDungeon.actionManager.turn, EnergyPanel.getCurrentEnergy(),
            AbstractDungeon.player.currentHealth, AbstractDungeon.player.maxHealth));

        if (AbstractDungeon.overlayMenu != null
            && AbstractDungeon.overlayMenu.endTurnButton != null
            && AbstractDungeon.overlayMenu.endTurnButton.enabled) {
            AbstractDungeon.overlayMenu.endTurnButton.disable(true);
        } else {
            AbstractDungeon.player.endTurnQueued = true;
        }
        bridge.setDefaultCooldown();
    }

    public void executeCombatAction(AbstractPlayer p, int action, float score, ModLifecycleBridge bridge) {
        if (action == StateEncoder.END_TURN_ACTION) {
            SearchClient.releaseCachedIsTree();
            int savedBlock = p.currentBlock;
            int guaranteedBlock = 0;
            if (p.hasRelic("Orichalcum") && savedBlock == 0) {
                guaranteedBlock += 6;
            }
            if (p.hasPower("Metallicize")) {
                guaranteedBlock += p.getPower("Metallicize").amount;
            }
            if (p.hasPower("Plated Armor")) {
                guaranteedBlock += p.getPower("Plated Armor").amount;
            }
            try {
                p.currentBlock = savedBlock + guaranteedBlock;
                TelemetryLogger.onEndTurn(p);
            } finally {
                p.currentBlock = savedBlock;
            }
            triggerOfficialEndTurn(bridge);
            return;
        }

        if (action >= StateEncoder.POTION_BASE && action < StateEncoder.POTION_BASE + StateEncoder.POTION_SLOTS * 5) {
            int slot = (action - StateEncoder.POTION_BASE) / 5;
            int targetIdx = (action - StateEncoder.POTION_BASE) % 5;

            if (p.potions != null && slot < p.potions.size()) {
                AbstractPotion pot = p.potions.get(slot);
                if (pot != null && !(pot instanceof PotionSlot) && pot.canUse()) {
                    AbstractMonster target = null;
                    if (pot.targetRequired) {
                        List<AbstractMonster> living = StateEncoder.getLivingMonsters();
                        if (targetIdx >= 0 && targetIdx < living.size()) {
                            target = living.get(targetIdx);
                        }
                        if (target == null && !living.isEmpty()) {
                            target = living.get(0);
                        }
                    }
                    System.out.println(String.format("[STS-AI] Turn %d | Neural Decision -> Using Potion #%d: %s -> Target: %s (Logit: %.2f)",
                        AbstractDungeon.actionManager.turn, slot, pot.name, (target == null ? "Self/All" : target.name), score));
                    pot.use(target);
                    for (com.megacrit.cardcrawl.relics.AbstractRelic r : p.relics) {
                        r.onUsePotion();
                    }
                    if (p.potions.get(slot) == pot) {
                        p.potions.set(slot, new PotionSlot(slot));
                    }
                    try {
                        if (CardCrawlGame.metricData != null && CardCrawlGame.metricData.potions_floor_usage != null) {
                            CardCrawlGame.metricData.potions_floor_usage.add(AbstractDungeon.floorNum);
                        }
                    } catch (Exception e) {
                        System.err.println("[STS-AI][WARN] potion metric tracking failed: " + e.getMessage());
                    }
                    bridge.setDefaultCooldown();
                    return;
                }
            }
            SearchClient.releaseCachedIsTree();
            System.out.println("[STS-AI] Potion action #" + action + " not usable; skipping to next tick");
            bridge.setDefaultCooldown();
            return;
        }

        int handIdx;
        int targetIdx = -1;
        if (action < 40) {
            handIdx = action / 4;
            targetIdx = action % 4;
        } else if (action >= 40 && action < 50) {
            handIdx = action - 40;
            targetIdx = -1;
        } else {
            SearchClient.releaseCachedIsTree();
            System.out.println("[STS-AI] Unknown action #" + action + "; skipping to next tick");
            bridge.setDefaultCooldown();
            return;
        }

        List<AbstractCard> hand = p.hand.group;
        if (handIdx < 0 || handIdx >= hand.size()) {
            SearchClient.releaseCachedIsTree();
            System.out.println("[STS-AI] Card handIdx " + handIdx + " out of bounds (hand size: " + hand.size() + "); skipping to next tick");
            bridge.setDefaultCooldown();
            return;
        }

        AbstractCard card = hand.get(handIdx);
        AbstractMonster target = null;

        List<AbstractMonster> living = StateEncoder.getLivingMonsters();
        if (targetIdx >= 0 && targetIdx < living.size()) {
            target = living.get(targetIdx);
        }

        if ((card.target == AbstractCard.CardTarget.ENEMY || card.target == AbstractCard.CardTarget.SELF_AND_ENEMY) && target == null) {
            if (!living.isEmpty()) {
                target = living.get(0);
            }
        }

        if (card.costForTurn > 0 && !card.freeToPlay() && EnergyPanel.getCurrentEnergy() < card.costForTurn) {
            SearchClient.releaseCachedIsTree();
            System.out.println("[STS-AI] Not enough energy for card " + card.name + " (cost: " + card.costForTurn + ", energy: " + EnergyPanel.getCurrentEnergy() + "); skipping to next tick");
            bridge.setDefaultCooldown();
            return;
        }

        System.out.println(String.format("[STS-AI] Turn %d | Energy: %d | Neural Decision -> Playing: %s (Cost: %d) -> Target: %s (Logit: %.2f)",
            AbstractDungeon.actionManager.turn, EnergyPanel.getCurrentEnergy(),
            card.name + (card.upgraded ? "+" : ""), card.costForTurn,
            (target == null ? "All/None" : target.name), score));

        AbstractDungeon.actionManager.addCardQueueItem(new CardQueueItem(card, target), false);
        bridge.setDefaultCooldown();
    }
}
