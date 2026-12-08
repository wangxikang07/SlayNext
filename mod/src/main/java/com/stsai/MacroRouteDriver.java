package com.stsai;

import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.cards.CardGroup;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.events.AbstractImageEvent;
import com.megacrit.cardcrawl.events.GenericEventDialog;
import com.megacrit.cardcrawl.map.MapEdge;
import com.megacrit.cardcrawl.map.MapRoomNode;
import com.megacrit.cardcrawl.potions.AbstractPotion;
import com.megacrit.cardcrawl.potions.PotionSlot;
import com.megacrit.cardcrawl.relics.AbstractRelic;
import com.megacrit.cardcrawl.rewards.RewardItem;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import com.megacrit.cardcrawl.rooms.CampfireUI;
import com.megacrit.cardcrawl.rooms.MonsterRoomBoss;
import com.megacrit.cardcrawl.rooms.RestRoom;
import com.megacrit.cardcrawl.rooms.TreasureRoom;
import com.megacrit.cardcrawl.rooms.TreasureRoomBoss;
import com.megacrit.cardcrawl.screens.select.GridCardSelectScreen;
import com.megacrit.cardcrawl.shop.OnSaleTag;
import com.megacrit.cardcrawl.shop.ShopScreen;
import com.megacrit.cardcrawl.shop.StorePotion;
import com.megacrit.cardcrawl.shop.StoreRelic;
import com.megacrit.cardcrawl.ui.buttons.LargeDialogOptionButton;
import com.megacrit.cardcrawl.ui.campfire.AbstractCampfireOption;
import com.megacrit.cardcrawl.ui.campfire.RestOption;
import com.megacrit.cardcrawl.ui.campfire.SmithOption;
import com.megacrit.cardcrawl.vfx.FastCardObtainEffect;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Owns all Slay the Spire out-of-combat macro decisions:
 * map navigation, card/relic rewards, boss relics, campfires, events, treasure, shop, and grid selection.
 */
public final class MacroRouteDriver {

    private static final int SHOP_BEAM_WIDTH = Math.max(0, Integer.getInteger("stsai.shop.beam", 0));
    private static final float SHOP_KL_BETA = parseFloatProp("stsai.shop.kl_beta", 0.15f);
    // Promoted default to 1.5f after Gate W3-B (N=400 paired A0+A5 Pareto win; override with -Dstsai.map.key_bonus=0)
    private static final float MAP_KEY_BONUS = parseFloatProp("stsai.map.key_bonus", 1.5f);

    private static float parseFloatProp(String key, float defVal) {
        String raw = System.getProperty(key);
        if (raw == null || raw.trim().isEmpty()) {
            raw = System.getenv(key.toUpperCase(Locale.ROOT).replace('.', '_'));
        }
        if (raw == null || raw.trim().isEmpty()) return defVal;
        try {
            float v = Float.parseFloat(raw.trim());
            return Float.isFinite(v) ? Math.max(0.0f, v) : defVal;
        } catch (Exception ignored) {
            return defVal;
        }
    }

    private static volatile Field cachedSaleTagField = null;
    private static volatile boolean saleTagFieldLookupDone = false;

    private static OnSaleTag getShopSaleTag(ShopScreen shopScreen) {
        if (shopScreen == null) return null;
        try {
            if (!saleTagFieldLookupDone) {
                Field f = ShopScreen.class.getDeclaredField("saleTag");
                f.setAccessible(true);
                cachedSaleTagField = f;
                saleTagFieldLookupDone = true;
            }
            Field f = cachedSaleTagField;
            return f != null ? (OnSaleTag) f.get(shopScreen) : null;
        } catch (Exception ignored) {
            saleTagFieldLookupDone = true;
            return null;
        }
    }

    private static void addShopCardCandidate(
        AbstractPlayer p,
        int currentGold,
        AbstractCard c,
        boolean onSale,
        List<ShopCandidate> items,
        List<Integer> vIds,
        List<Integer> prices,
        List<Boolean> cardUpgraded,
        List<Integer> cardCosts,
        List<Integer> sameCnts,
        List<Boolean> onSaleList
    ) {
        if (c == null || c.price > currentGold || c.price <= 0 || c.price >= 9000) return;
        int cid = UnifiedEncoder.resolveCardIdx(c.cardID);
        int sameCnt = 0;
        if (p.masterDeck != null && p.masterDeck.group != null) {
            for (AbstractCard mc : p.masterDeck.group) {
                if (UnifiedEncoder.resolveCardIdx(mc.cardID) == cid) sameCnt++;
            }
        }
        items.add(new ShopCandidate("CARD", c, c.price, 0.0f));
        vIds.add(UnifiedEncoder.UNIFIED_CARD_BASE + cid);
        prices.add(c.price);
        cardUpgraded.add(c.upgraded);
        cardCosts.add(Math.max(0, c.cost));
        sameCnts.add(sameCnt);
        onSaleList.add(onSale);
    }

    private static final class ShopCandidate {
        final String type;
        final Object obj;
        final int price;
        final float deltaV;

        ShopCandidate(String type, Object obj, int price, float score) {
            this.type = type;
            this.obj = obj;
            this.price = price;
            this.deltaV = score;
        }
    }

    /**
     * Wave 3B-1 (Audit M3): BFS subset enumeration up to depth 4 so ALL depth-1 single purchases
     * are emitted before multi-item combinations (matching Rust {@code shop_search.rs} BFS parity).
     */
    private static void shopEnumerateBundles(
        List<ShopCandidate> items,
        Integer[] order,
        int take,
        int remGold,
        int remPotSlots,
        List<int[]> out,
        int maxOut
    ) {
        if (out.size() >= maxOut || take <= 0) {
            return;
        }
        final class Node {
            final int[] chosen;
            final int nextPos;
            final int gold;
            final int pots;
            final boolean purgeUsed;

            Node(int[] chosen, int nextPos, int gold, int pots, boolean purgeUsed) {
                this.chosen = chosen;
                this.nextPos = nextPos;
                this.gold = gold;
                this.pots = pots;
                this.purgeUsed = purgeUsed;
            }
        }
        List<Node> frontier = new ArrayList<>();
        frontier.add(new Node(new int[0], 0, remGold, remPotSlots, false));
        for (int depth = 1; depth <= 4 && !frontier.isEmpty() && out.size() < maxOut; depth++) {
            List<Node> next = new ArrayList<>();
            for (Node st : frontier) {
                if (out.size() >= maxOut) break;
                for (int k = st.nextPos; k < take; k++) {
                    if (out.size() >= maxOut) break;
                    int idx = order[k];
                    ShopCandidate sc = items.get(idx);
                    if (sc.price <= 0 || sc.price > st.gold) continue;
                    boolean isPot = "POTION".equals(sc.type);
                    boolean isPurge = "PURGE".equals(sc.type);
                    if (isPot && st.pots <= 0) continue;
                    if (isPurge && st.purgeUsed) continue;
                    int[] bundle = new int[st.chosen.length + 1];
                    System.arraycopy(st.chosen, 0, bundle, 0, st.chosen.length);
                    bundle[st.chosen.length] = idx;
                    out.add(bundle);
                    next.add(new Node(
                        bundle,
                        k + 1,
                        st.gold - sc.price,
                        isPot ? (st.pots - 1) : st.pots,
                        st.purgeUsed || isPurge
                    ));
                }
            }
            frontier = next;
        }
    }

    private final MacroCriticInference macroCritic;

    public MacroRouteDriver() {
        this(null);
    }

    public MacroRouteDriver(MacroCriticInference macroCritic) {
        this.macroCritic = macroCritic;
    }

    /**
     * Counterfactual purge selector: argmax_{c in purgeable} V(D \ {c}) via MacroCritic,
     * falling back cleanly to {@link #getBestPurgeCard(Collection)} when unavailable.
     */
    public AbstractCard selectBestPurgeCard(AbstractPlayer p, Collection<AbstractCard> candidates) {
        List<AbstractCard> ranked = rankCardsForPurge(p, candidates);
        return ranked.isEmpty() ? null : ranked.get(0);
    }

    public List<AbstractCard> rankCardsForPurge(AbstractPlayer p, Collection<AbstractCard> candidates) {
        List<AbstractCard> purgeable = new ArrayList<>();
        if (candidates != null) {
            for (AbstractCard c : candidates) {
                if (c != null && !isUnpurgeable(c)) {
                    purgeable.add(c);
                }
            }
        }
        if (purgeable.isEmpty()) {
            return purgeable;
        }
        if (purgeable.size() > 1 && macroCritic != null && macroCritic.isReady() && p != null) {
            try {
                float[][] batch = new float[purgeable.size()][];
                for (int i = 0; i < purgeable.size(); i++) {
                    batch[i] = MacroEncoder.encodeGlobalObsWithoutCard(p, purgeable.get(i));
                }
                float[] vals = macroCritic.predictValues(batch);
                if (vals != null && vals.length == purgeable.size()) {
                    List<Map.Entry<AbstractCard, Float>> scored = new ArrayList<>(purgeable.size());
                    for (int i = 0; i < purgeable.size(); i++) {
                        float v = vals[i];
                        scored.add(new java.util.AbstractMap.SimpleEntry<>(purgeable.get(i), Float.isFinite(v) ? v : -1e9f));
                    }
                    scored.sort((a, b) -> {
                        int cmp = Float.compare(b.getValue(), a.getValue());
                        if (cmp != 0) return cmp;
                        return Integer.compare(getPurgePriority(b.getKey()), getPurgePriority(a.getKey()));
                    });
                    List<AbstractCard> out = new ArrayList<>(scored.size());
                    for (Map.Entry<AbstractCard, Float> e : scored) {
                        out.add(e.getKey());
                    }
                    System.out.println(String.format(Locale.US,
                        "[STS-AI] MacroCritic Counterfactual Purge -> %s (V=%.4f)",
                        out.get(0).name, scored.get(0).getValue()));
                    return out;
                }
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] MacroCritic counterfactual purge scoring failed: " + e.getMessage());
            }
        }
        purgeable.sort((a, b) -> Integer.compare(getPurgePriority(b), getPurgePriority(a)));
        return purgeable;
    }

    public static boolean isPositiveHandSelect(com.megacrit.cardcrawl.screens.select.HandCardSelectScreen screen) {
        if (screen == null) return false;
        if (getPrivateBool(screen, "forUpgrade")) return true;
        if (getPrivateBool(screen, "forTransform")) return false;
        String reason = screen.selectionReason != null ? screen.selectionReason.toLowerCase(Locale.ROOT) : "";
        if (reason.contains("exhaust") || reason.contains("discard")
            || reason.contains("remove") || reason.contains("transform")) {
            return false;
        }
        if (reason.contains("upgrade") || reason.contains("copy") || reason.contains("duplicate")
            || reason.contains("retain") || reason.contains("top of") || reason.contains("put")
            || reason.contains("return") || reason.contains("choose")) {
            return true;
        }
        return false;
    }

    public static int scoreCardForHandSelect(AbstractCard c, boolean isPositive, boolean forUpgrade) {
        if (c == null) return Integer.MIN_VALUE;
        if (isPositive) {
            if (forUpgrade) {
                if (c.canUpgrade()) {
                    return 100 + Math.max(0, getSmithPriority(c));
                }
                return 0;
            }
            if (c.type == AbstractCard.CardType.CURSE) return -100;
            if (c.type == AbstractCard.CardType.STATUS) return -80;
            int score = 20;
            if (c.rarity == AbstractCard.CardRarity.RARE) score += 40;
            else if (c.rarity == AbstractCard.CardRarity.UNCOMMON) score += 20;
            if (c.type == AbstractCard.CardType.POWER) score += 25;
            else if (c.type == AbstractCard.CardType.ATTACK) score += 10;
            if (c.upgraded) score += 12;
            String id = c.cardID != null ? c.cardID : "";
            if (id.startsWith("Strike_") || id.startsWith("Defend_")) score -= 15;
            return score;
        } else {
            if (c.type == AbstractCard.CardType.STATUS) return 120;
            if (c.type == AbstractCard.CardType.CURSE) return 100;
            int prio = getPurgePriority(c);
            if (prio > 1) return prio;
            int neg = 10;
            if (c.rarity == AbstractCard.CardRarity.COMMON) neg += 5;
            else if (c.rarity == AbstractCard.CardRarity.UNCOMMON) neg -= 2;
            else if (c.rarity == AbstractCard.CardRarity.RARE) neg -= 8;
            if (c.upgraded) neg -= 3;
            return neg;
        }
    }

    public static AbstractCard pickBestHandSelectCard(List<AbstractCard> hand, boolean isPositive) {
        return pickBestHandSelectCard(hand, isPositive, false);
    }

    public static AbstractCard pickBestHandSelectCard(List<AbstractCard> hand, boolean isPositive, boolean forUpgrade) {
        if (hand == null || hand.isEmpty()) return null;
        AbstractCard best = hand.get(0);
        int bestScore = Integer.MIN_VALUE;
        for (AbstractCard c : hand) {
            if (c == null) continue;
            int s = scoreCardForHandSelect(c, isPositive, forUpgrade);
            if (s > bestScore) {
                bestScore = s;
                best = c;
            }
        }
        return best;
    }

    private int pickEventOptionWithUnified(
        UnifiedInference uniEv,
        List<LargeDialogOptionButton> options,
        String eventName
    ) {
        if (uniEv == null || options == null || options.isEmpty() || AbstractDungeon.player == null) {
            return -1;
        }
        List<Integer> enabledIdx = new ArrayList<>();
        for (int i = 0; i < options.size(); i++) {
            LargeDialogOptionButton btn = options.get(i);
            if (btn != null && !btn.isDisabled) {
                enabledIdx.add(i);
            }
        }
        if (enabledIdx.isEmpty()) {
            return -1;
        }
        try {
            UnifiedEncoder.UnifiedFrame uFrame = UnifiedEncoder.encodeLiveEvent(
                AbstractDungeon.player, eventName, enabledIdx.size());
            UnifiedInference.Result uRes = uniEv.infer(uFrame);
            int bestSlot = 0;
            float bestS = -1e9f;
            for (int i = 0; i < Math.min(7, enabledIdx.size()); i++) {
                if (uFrame.candMask[i] > 0.5f && uRes.logits[i] > bestS) {
                    bestS = uRes.logits[i];
                    bestSlot = i;
                }
            }
            int bestIdx = enabledIdx.get(bestSlot);
            LargeDialogOptionButton chosen = options.get(bestIdx);
            System.out.println(String.format(Locale.US,
                "[STS-AI] Event: UnifiedNet (%s, vid=%d) picked option #%d: %s (Score: %.4f)",
                eventName, uFrame.tokInts[29][1], bestIdx, chosen != null ? chosen.msg : "", bestS));
            return bestIdx;
        } catch (Exception e) {
            System.err.println("[STS-AI][WARN] Event UnifiedNet scoring failed: " + e.getMessage());
            return -1;
        }
    }

    public int pickEventOptionWithMacro(
        MacroInference macroModel,
        List<LargeDialogOptionButton> options,
        String eventName
    ) {
        if (options == null || options.isEmpty()) return -1;
        if (eventName != null && !"neow event".equalsIgnoreCase(eventName)) {
            int uniIdx = pickEventOptionWithUnified(UnifiedInference.getIfEnabled(), options, eventName);
            if (uniIdx >= 0) {
                return uniIdx;
            }
        }
        int bestIdx = -1;
        float bestScore = -1e9f;

        if (macroModel != null && macroModel.isReady()) {
            float[] globalObs = MacroEncoder.encodeGlobalObs(AbstractDungeon.player);
            for (int i = 0; i < options.size(); i++) {
                LargeDialogOptionButton btn = options.get(i);
                if (btn == null || btn.isDisabled) continue;
                if (btn.msg != null && options.size() > 1
                    && btn.msg.toLowerCase().contains("lose")
                    && btn.msg.toLowerCase().contains("hp")) {
                    java.util.regex.Matcher mat = java.util.regex.Pattern.compile(
                        "lose\\s*#?[a-z]?\\s*(\\d+)\\s*#?[a-z]?\\s*hp",
                        java.util.regex.Pattern.CASE_INSENSITIVE
                    ).matcher(btn.msg);
                    if (mat.find()) {
                        try {
                            int hpLoss = Integer.parseInt(mat.group(1));
                            if (AbstractDungeon.player != null && AbstractDungeon.player.currentHealth <= hpLoss) {
                                System.out.println("[STS-AI] Event Guard: skipping lethal option #" + i + " (" + hpLoss + " HP loss with " + AbstractDungeon.player.currentHealth + " HP)");
                                continue;
                            }
                        } catch (Exception e) {
                            System.err.println("[STS-AI][WARN] Event HP loss parse failed: " + e.getMessage());
                        }
                    }
                }
                boolean isLeave = btn.msg != null && (
                    btn.msg.toLowerCase().contains("leave")
                    || btn.msg.toLowerCase().contains("exit")
                    || btn.msg.toLowerCase().contains("ignore")
                );
                try {
                    float[] desc = MacroEncoder.encodeEventCandidate(eventName, i, isLeave, AbstractDungeon.player);
                    float[] input = MacroEncoder.buildInputVector(globalObs, desc);
                    float score = macroModel.score(input);
                    if (score > bestScore) {
                        bestScore = score;
                        bestIdx = i;
                    }
                } catch (Exception e) {
                    System.err.println("[STS-AI][WARN] MacroScorer event option #" + i + " scoring failed: " + e.getMessage());
                }
            }
            if (bestIdx >= 0) {
                return bestIdx;
            }
        }

        return EventOutcomeModel.evalSafeButtonChoice(AbstractDungeon.player, eventName, options);
    }

    public void handleMapNavigation(
        MacroInference macroModel,
        ONNXInference model,
        ModLifecycleBridge bridge
    ) {
        MapRoomNode curr = AbstractDungeon.getCurrMapNode();

        if (curr != null && (curr.y == 14 || (AbstractDungeon.id.equals("TheEnding") && curr.y == 2))) {
            System.out.println("[STS-AI] Map: Entering Boss Room!");
            curr.taken = true;
            for (MapEdge e : curr.getEdges()) {
                if (e != null) e.markAsTaken();
            }
            CardCrawlGame.music.fadeOutTempBGM();
            MapRoomNode bossNode = new MapRoomNode(-1, 15);
            bossNode.room = new MonsterRoomBoss();
            AbstractDungeon.nextRoom = bossNode;
            if (AbstractDungeon.pathY.size() > 1) {
                AbstractDungeon.pathX.add(AbstractDungeon.pathX.get(AbstractDungeon.pathX.size() - 1));
                AbstractDungeon.pathY.add(AbstractDungeon.pathY.get(AbstractDungeon.pathY.size() - 1) + 1);
            } else {
                AbstractDungeon.pathX.add(1);
                AbstractDungeon.pathY.add(15);
            }
            if (AbstractDungeon.dungeonMapScreen != null) {
                AbstractDungeon.dungeonMapScreen.closeInstantly();
            }
            AbstractDungeon.closeCurrentScreen();
            AbstractDungeon.nextRoomTransitionStart();
            bridge.setDefaultCooldown();
            return;
        }

        ArrayList<MapRoomNode> nextNodes = new ArrayList<>();
        if (curr == null || !AbstractDungeon.firstRoomChosen) {
            if (AbstractDungeon.map != null && !AbstractDungeon.map.isEmpty()) {
                for (MapRoomNode n : AbstractDungeon.map.get(0)) {
                    if (n != null && n.hasEdges()) {
                        nextNodes.add(n);
                    }
                }
            }
        } else {
            for (MapEdge edge : curr.getEdges()) {
                if (edge != null && edge.dstY < AbstractDungeon.map.size() && edge.dstX < AbstractDungeon.map.get(edge.dstY).size()) {
                    MapRoomNode targetNode = AbstractDungeon.map.get(edge.dstY).get(edge.dstX);
                    if (targetNode != null) {
                        nextNodes.add(targetNode);
                    }
                }
            }
        }

        if (nextNodes.isEmpty()) {
            if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.MAP) {
                System.out.println("[STS-AI] Map: no reachable next nodes -> closing map screen.");
                AbstractDungeon.closeCurrentScreen();
            }
            return;
        }

        MapRoomNode chosen = nextNodes.get(0);
        float bestScore = -1e9f;

        UnifiedInference uniMap = UnifiedInference.getIfEnabled();
        if (uniMap != null) {
            try {
                UnifiedEncoder.UnifiedFrame uFrame = UnifiedEncoder.encodeLiveMap(AbstractDungeon.player, nextNodes);
                UnifiedInference.Result uRes = uniMap.infer(uFrame);
                int take = Math.min(7, nextNodes.size());
                float[] mapBonus = new float[take];
                if (MAP_KEY_BONUS > 0.0f && take > 1 && Settings.isFinalActAvailable) {
                    int[][] reach = UnifiedEncoder.computeLiveMapKeyReachability(nextNodes);
                    if (reach != null && reach.length == take) {
                        int actNum = AbstractDungeon.actNum;
                        boolean anyFlame = false, allFlame = true;
                        boolean anyRest1 = false, allRest1 = true;
                        boolean anyRest2 = false, allRest2 = true;
                        for (int i = 0; i < take; i++) {
                            boolean cf = reach[i][0] > 0;
                            int mr = reach[i][1];
                            anyFlame |= cf;
                            allFlame &= cf;
                            anyRest1 |= (mr >= 1);
                            allRest1 &= (mr >= 1);
                            anyRest2 |= (mr >= 2);
                            allRest2 &= (mr >= 2);
                        }
                        if (!Settings.hasEmeraldKey && anyFlame && !allFlame) {
                            float wEm = (actNum == 3) ? (1.5f * MAP_KEY_BONUS) : (actNum == 2 ? (0.5f * MAP_KEY_BONUS) : 0.0f);
                            if (wEm > 0.0f) {
                                for (int i = 0; i < take; i++) {
                                    if (reach[i][0] > 0) mapBonus[i] += wEm;
                                }
                            }
                        }
                        if (!Settings.hasRubyKey && actNum == 3) {
                            if (anyRest1 && !allRest1) {
                                for (int i = 0; i < take; i++) {
                                    if (reach[i][1] >= 1) mapBonus[i] += MAP_KEY_BONUS;
                                }
                            } else if (anyRest2 && !allRest2) {
                                for (int i = 0; i < take; i++) {
                                    if (reach[i][1] >= 2) mapBonus[i] += 0.5f * MAP_KEY_BONUS;
                                }
                            }
                        }
                    }
                }
                for (int i = 0; i < take; i++) {
                    float sc = uRes.logits[i] + mapBonus[i];
                    if (uFrame.candMask[i] > 0.5f && sc > bestScore) {
                        bestScore = sc;
                        chosen = nextNodes.get(i);
                    }
                }
                System.out.println(String.format("[STS-AI] Map: UnifiedNet selected Floor %d Node (%d, %d) (Score: %.4f)",
                    chosen.y + 1, chosen.x, chosen.y, bestScore));
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] Unified Map scoring failed: " + e.getMessage());
            }
        } else if (macroModel != null && macroModel.isReady()) {
            float[] globalObs = MacroEncoder.encodeGlobalObs(AbstractDungeon.player);
            for (MapRoomNode n : nextNodes) {
                try {
                    float[] desc = MacroEncoder.encodeMapCandidate(n);
                    float[] input = MacroEncoder.buildInputVector(globalObs, desc);
                    float score = macroModel.score(input);
                    if (score > bestScore) {
                        bestScore = score;
                        chosen = n;
                    }
                } catch (Exception e) {
                    System.err.println("[STS-AI][WARN] Map candidate scoring failed: " + e.getMessage());
                }
            }
            System.out.println(String.format("[STS-AI] Map: MacroScorer selected Floor %d Node (%d, %d) Room: %s (Score: %.4f)",
                chosen.y + 1, chosen.x, chosen.y, (chosen.room == null ? "Unknown" : chosen.room.getClass().getSimpleName()), bestScore));
        } else {
            for (MapRoomNode n : nextNodes) {
                try {
                    float[] nodeObs = StateEncoder.encodeHypotheticalMapNode(AbstractDungeon.player, n);
                    float score = model.predictValue(nodeObs);
                    if (score > bestScore) {
                        bestScore = score;
                        chosen = n;
                    }
                } catch (Exception e) {
                    System.err.println("[STS-AI][WARN] Fallback map node value failed: " + e.getMessage());
                    chosen = n;
                }
            }
            System.out.println(String.format("[STS-AI] Map: Neural Value selected Floor %d Node (%d, %d) Room: %s (Value Head Score: %.4f)",
                chosen.y + 1, chosen.x, chosen.y, (chosen.room == null ? "Unknown" : chosen.room.getClass().getSimpleName()), bestScore));
        }

        CardCrawlGame.music.fadeOutTempBGM();
        if (!AbstractDungeon.firstRoomChosen) {
            AbstractDungeon.firstRoomChosen = true;
        } else if (curr != null) {
            curr.taken = true;
            MapEdge edge = curr.getEdgeConnectedTo(chosen);
            if (edge != null) {
                edge.markAsTaken();
            }
        }

        AbstractDungeon.nextRoom = chosen;
        AbstractDungeon.pathX.add(chosen.x);
        AbstractDungeon.pathY.add(chosen.y);
        if (chosen.getRoom() != null) {
            CardCrawlGame.metricData.path_taken.add(chosen.getRoom().getMapSymbol());
        }

        if (AbstractDungeon.dungeonMapScreen != null) {
            AbstractDungeon.dungeonMapScreen.closeInstantly();
        }
        AbstractDungeon.closeCurrentScreen();

        if (!AbstractDungeon.isDungeonBeaten) {
            AbstractDungeon.nextRoomTransitionStart();
        }

        bridge.setActionCooldown(0.5f);
    }

    public void handleCombatRewards(
        MacroInference macroModel,
        ONNXInference model,
        ModLifecycleBridge bridge
    ) {
        if (AbstractDungeon.combatRewardScreen == null) return;
        ArrayList<RewardItem> rewards = AbstractDungeon.combatRewardScreen.rewards;

        if (rewards != null && !rewards.isEmpty()) {
            RewardItem chestRelicReward = null;
            RewardItem sapphireKeyReward = null;
            for (RewardItem r : rewards) {
                if (r != null && !r.isDone && !r.ignoreReward) {
                    if (r.type == RewardItem.RewardType.RELIC && r.relicLink != null && r.relicLink.type == RewardItem.RewardType.SAPPHIRE_KEY) {
                        chestRelicReward = r;
                    } else if (r.type == RewardItem.RewardType.SAPPHIRE_KEY) {
                        sapphireKeyReward = r;
                    }
                }
            }

            if (chestRelicReward != null && sapphireKeyReward != null) {
                float[] globalObs = MacroEncoder.encodeGlobalObs(AbstractDungeon.player);
                String relicId = "";
                if (chestRelicReward.relic != null) {
                    relicId = chestRelicReward.relic.relicId != null ? chestRelicReward.relic.relicId : chestRelicReward.relic.name;
                }
                float[] descRelic = MacroEncoder.encodeChestRelicCandidate(relicId);
                float[] inputRelic = MacroEncoder.buildInputVector(globalObs, descRelic);

                float[] descKey = MacroEncoder.encodeChestKeyCandidate();
                float[] inputKey = MacroEncoder.buildInputVector(globalObs, descKey);

                float scoreRelic = 0.0f;
                float scoreKey = 0.0f;
                UnifiedInference uniChest = UnifiedInference.getIfEnabled();
                if (uniChest != null) {
                    try {
                        UnifiedEncoder.UnifiedFrame uFrame = UnifiedEncoder.encodeLiveTreasure(AbstractDungeon.player, relicId);
                        UnifiedInference.Result uRes = uniChest.infer(uFrame);
                        scoreRelic = uRes.logits[0];
                        scoreKey = uRes.logits[1];
                    } catch (Exception e) {
                        System.out.println("[STS-AI] Warning: Error scoring chest rewards via UnifiedNet: " + e);
                    }
                } else {
                    try {
                        if (macroModel != null && macroModel.isReady()) {
                            scoreRelic = macroModel.score(inputRelic);
                            scoreKey = macroModel.score(inputKey);
                        }
                    } catch (Exception e) {
                        System.out.println("[STS-AI] Warning: Error scoring chest rewards: " + e);
                    }
                }

                String relicName = chestRelicReward.relic != null ? chestRelicReward.relic.name : "Unknown";
                System.out.println(String.format("[STS-AI] Chest Choice: Relic (%s, score=%.4f) vs Sapphire Key (score=%.4f)",
                    relicName, scoreRelic, scoreKey));

                if (scoreKey > scoreRelic) {
                    System.out.println("[STS-AI] Chest Choice: Strategically selected SAPPHIRE KEY!");
                    sapphireKeyReward.claimReward();
                } else {
                    System.out.println("[STS-AI] Chest Choice: Strategically selected RELIC (" + relicName + ")!");
                    chestRelicReward.claimReward();
                }
                rewards.remove(chestRelicReward);
                rewards.remove(sapphireKeyReward);
                bridge.setDefaultCooldown();
                return;
            }

            autoManageOutOfCombatPotions(AbstractDungeon.player, false);
            Iterator<RewardItem> it = rewards.iterator();
            while (it.hasNext()) {
                RewardItem r = it.next();
                if (r == null || r.isDone) continue;

                if (r.type == RewardItem.RewardType.CARD) {
                    if (r.cards != null && !r.cards.isEmpty()) {
                        AbstractCard chosenCard = evaluateCardDraft(r.cards, AbstractDungeon.player, true, macroModel, model);
                        if (chosenCard != null) {
                            System.out.println(String.format("[STS-AI] Card Draft: Claimed %s -> Master Deck enriched!", chosenCard.name));
                            AbstractDungeon.effectsQueue.add(new FastCardObtainEffect(chosenCard, (float) Settings.WIDTH / 2.0f, (float) Settings.HEIGHT / 2.0f));
                        } else {
                            System.out.println("[STS-AI] Card Draft: Strategically SKIPPED (Deck Saturated)");
                        }
                    }
                    r.isDone = true;
                    r.ignoreReward = true;
                    it.remove();
                    bridge.setDefaultCooldown();
                    return;
                } else if (r.type == RewardItem.RewardType.POTION) {
                    autoManageOutOfCombatPotions(AbstractDungeon.player, true);
                    if (AbstractDungeon.player.hasRelic("Sozu") || !r.claimReward()) {
                        System.out.println("[STS-AI] Skipping Potion reward (Sozu or slots full).");
                        r.ignoreReward = true;
                        r.isDone = true;
                        it.remove();
                    } else {
                        System.out.println("[STS-AI] Claimed Potion reward.");
                        autoManageOutOfCombatPotions(AbstractDungeon.player, false);
                        it.remove();
                    }
                    bridge.setDefaultCooldown();
                    return;
                } else {
                    System.out.println("[STS-AI] Claiming reward: " + r.type);
                    r.claimReward();
                    autoManageOutOfCombatPotions(AbstractDungeon.player, false);
                    it.remove();
                    bridge.setDefaultCooldown();
                    return;
                }
            }
        }

        if (AbstractDungeon.getCurrRoom() instanceof MonsterRoomBoss) {
            System.out.println("[STS-AI] Boss Combat Rewards Claimed -> Proceeding to Boss Treasure/Relics!");
            if (AbstractDungeon.overlayMenu != null && AbstractDungeon.overlayMenu.proceedButton != null) {
                AbstractDungeon.overlayMenu.proceedButton.show();
                bridge.clickProceed();
            }
            bridge.setActionCooldown(0.5f);
            return;
        }
        if (AbstractDungeon.getCurrRoom() instanceof TreasureRoomBoss) {
            System.out.println("[STS-AI] Boss Chest Follow-up Rewards Claimed -> Proceeding natively to next Act.");
            AbstractDungeon.combatRewardScreen.clear();
            AbstractDungeon.closeCurrentScreen();
            if (AbstractDungeon.overlayMenu != null && AbstractDungeon.overlayMenu.proceedButton != null) {
                AbstractDungeon.overlayMenu.proceedButton.show();
                bridge.clickProceed();
            }
            bridge.setActionCooldown(0.5f);
            return;
        }

        System.out.println("[STS-AI] All rewards processed -> Opening map.");
        AbstractDungeon.combatRewardScreen.clear();
        AbstractDungeon.closeCurrentScreen();
        if (AbstractDungeon.dungeonMapScreen != null) {
            AbstractDungeon.dungeonMapScreen.open(false);
        }
        handleMapNavigation(macroModel, model, bridge);
        bridge.setDefaultCooldown();
    }

    private static boolean getPrivateBool(Object obj, String fieldName) {
        if (obj == null) return false;
        try {
            Field f = obj.getClass().getDeclaredField(fieldName);
            f.setAccessible(true);
            return f.getBoolean(obj);
        } catch (Exception e) {
            System.err.println("[STS-AI][WARN] getPrivateBool(" + fieldName + ") failed: " + e.getMessage());
            return false;
        }
    }

    public void handleCardRewardScreen(
        MacroInference macroModel,
        ONNXInference model,
        ModLifecycleBridge bridge
    ) {
        if (AbstractDungeon.cardRewardScreen == null || AbstractDungeon.cardRewardScreen.rewardGroup == null) {
            AbstractDungeon.closeCurrentScreen();
            return;
        }

        List<AbstractCard> cards = AbstractDungeon.cardRewardScreen.rewardGroup;
        if (!cards.isEmpty()) {
            boolean isDiscovery = getPrivateBool(AbstractDungeon.cardRewardScreen, "discovery");
            boolean isCodex = getPrivateBool(AbstractDungeon.cardRewardScreen, "codex");
            boolean isChooseOne = getPrivateBool(AbstractDungeon.cardRewardScreen, "chooseOne");
            boolean isSkippable = getPrivateBool(AbstractDungeon.cardRewardScreen, "skippable");
            boolean isCombatDiscovery = isDiscovery || isCodex || isChooseOne;
            boolean allowSkip = !isCombatDiscovery && isSkippable;
            AbstractCard chosenCard = evaluateCardDraft(cards, AbstractDungeon.player, allowSkip, isCombatDiscovery, macroModel, model);

            if (chosenCard != null) {
                System.out.println(String.format("[STS-AI] CardRewardScreen: Selected %s (discovery=%b)", chosenCard.name, isCombatDiscovery));
                if (isDiscovery) {
                    AbstractDungeon.cardRewardScreen.discoveryCard = chosenCard;
                } else if (isCodex) {
                    AbstractDungeon.cardRewardScreen.codexCard = chosenCard;
                } else if (isChooseOne) {
                    chosenCard.onChoseThisOption();
                    AbstractDungeon.effectList.add(new com.megacrit.cardcrawl.vfx.cardManip.ExhaustCardEffect(chosenCard));
                } else {
                    AbstractDungeon.effectsQueue.add(new FastCardObtainEffect(chosenCard, (float) Settings.WIDTH / 2.0f, (float) Settings.HEIGHT / 2.0f));
                }
            } else {
                System.out.println("[STS-AI] CardRewardScreen: Strategically SKIPPED");
                if (!isCombatDiscovery && AbstractDungeon.player != null && AbstractDungeon.player.hasRelic("Singing Bowl")) {
                    AbstractDungeon.player.getRelic("Singing Bowl").flash();
                    AbstractDungeon.player.increaseMaxHp(2, true);
                }
            }

            if (AbstractDungeon.cardRewardScreen.rItem != null
                && AbstractDungeon.combatRewardScreen != null
                && AbstractDungeon.combatRewardScreen.rewards != null) {
                AbstractDungeon.combatRewardScreen.rewards.remove(AbstractDungeon.cardRewardScreen.rItem);
            }
            AbstractDungeon.closeCurrentScreen();
        } else {
            AbstractDungeon.closeCurrentScreen();
        }
        bridge.setDefaultCooldown();
    }

    private AbstractCard evaluateCardDraft(
        List<AbstractCard> candidates,
        AbstractPlayer player,
        boolean allowSkip,
        MacroInference macroModel,
        ONNXInference model
    ) {
        return evaluateCardDraft(candidates, player, allowSkip, false, macroModel, model);
    }

    private AbstractCard evaluateCardDraft(
        List<AbstractCard> candidates,
        AbstractPlayer player,
        boolean allowSkip,
        boolean isCombatDiscovery,
        MacroInference macroModel,
        ONNXInference model
    ) {
        if (candidates == null || candidates.isEmpty()) return null;

        UnifiedInference uniDraft = UnifiedInference.getIfEnabled();
        if (uniDraft != null) {
            try {
                boolean inCombat = isCombatDiscovery
                    && AbstractDungeon.getCurrRoom() != null
                    && AbstractDungeon.getCurrRoom().phase == AbstractRoom.RoomPhase.COMBAT;
                UnifiedEncoder.UnifiedFrame uFrame = inCombat
                    ? UnifiedEncoder.encodeLiveCombatDiscovery(player, candidates)
                    : UnifiedEncoder.encodeLiveCardReward(player, candidates, allowSkip);
                UnifiedInference.Result uRes = uniDraft.infer(uFrame);
                int limit = Math.min(6, candidates.size());
                int skipSlot = limit;
                float bestS = allowSkip ? uRes.logits[skipSlot] : -1e9f;
                AbstractCard best = null;
                for (int i = 0; i < limit; i++) {
                    if (uFrame.candMask[i] > 0.5f && uRes.logits[i] > bestS) {
                        bestS = uRes.logits[i];
                        best = candidates.get(i);
                    }
                }
                System.out.println(String.format("[STS-AI] Draft UnifiedNet -> %s (Score: %.4f)",
                    best == null ? "SKIP" : best.name, bestS));
                return best;
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] UnifiedNet card draft failed: " + e.getMessage());
            }
        }

        if (macroModel != null && macroModel.isReady()) {
            float[] globalObs = MacroEncoder.encodeGlobalObs(player);
            float skipScore = -1e9f;
            if (allowSkip) {
                try {
                    float[] skipDesc = MacroEncoder.encodeCardCandidate(null, true);
                    float[] skipInput = MacroEncoder.buildInputVector(globalObs, skipDesc);
                    skipScore = macroModel.score(skipInput);
                } catch (Exception e) {
                    System.err.println("[STS-AI][WARN] MacroScorer skip candidate scoring failed: " + e.getMessage());
                }
            }

            AbstractCard best = null;
            float bestScore = allowSkip ? skipScore : -1e9f;

            for (AbstractCard c : candidates) {
                if (c == null) continue;
                try {
                    float[] cDesc = MacroEncoder.encodeCardCandidate(c, false);
                    float[] cInput = MacroEncoder.buildInputVector(globalObs, cDesc);
                    float score = macroModel.score(cInput);
                    if (score > bestScore) {
                        bestScore = score;
                        best = c;
                    }
                } catch (Exception e) {
                    System.err.println("[STS-AI][WARN] MacroScorer card candidate scoring failed (" + c.cardID + "): " + e.getMessage());
                }
            }
            System.out.println(String.format("[STS-AI] Draft MacroScorer -> %s (Score: %.4f vs Skip: %.4f, allowSkip: %b)",
                best == null ? "SKIP" : best.name, bestScore, skipScore, allowSkip));
            return best;
        }

        if (model == null) {
            return allowSkip ? null : candidates.get(0);
        }
        float skipVal = -1e9f;
        if (allowSkip) {
            try {
                skipVal = model.predictValue(StateEncoder.encodeHypotheticalCardDraft(player, null));
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] Fallback skip value scoring failed: " + e.getMessage());
            }
        }
        AbstractCard best = null;
        float bestVal = allowSkip ? skipVal : -1e9f;
        for (AbstractCard c : candidates) {
            if (c == null) continue;
            try {
                float v = model.predictValue(StateEncoder.encodeHypotheticalCardDraft(player, c));
                if (v > bestVal) {
                    bestVal = v;
                    best = c;
                }
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] Fallback card value scoring failed (" + c.cardID + "): " + e.getMessage());
            }
        }
        System.out.println(String.format("[STS-AI] Draft Value-Argmax -> %s (Value: %.4f vs Skip: %.4f)",
            best == null ? "SKIP" : best.name, bestVal, skipVal));
        return best;
    }

    public void handleBossRelicScreen(MacroInference macroModel, ModLifecycleBridge bridge) {
        if (AbstractDungeon.bossRelicScreen != null && !AbstractDungeon.bossRelicScreen.relics.isEmpty()) {
            List<AbstractRelic> relics = AbstractDungeon.bossRelicScreen.relics;
            AbstractRelic bestRelic = relics.get(0);

            float bestVal = -1e9f;
            StringBuilder trace = new StringBuilder();
            boolean haveScores = false;
            UnifiedInference uniBoss = UnifiedInference.getIfEnabled();
            if (uniBoss != null) {
                try {
                    List<String> relicIds = new ArrayList<>();
                    for (AbstractRelic r : relics) {
                        relicIds.add(r != null ? (r.relicId != null ? r.relicId : r.name) : "");
                    }
                    UnifiedEncoder.UnifiedFrame uFrame = UnifiedEncoder.encodeLiveBossRelics(AbstractDungeon.player, relicIds);
                    UnifiedInference.Result uRes = uniBoss.infer(uFrame);
                    for (int i = 0; i < Math.min(7, relics.size()); i++) {
                        AbstractRelic r = relics.get(i);
                        if (r != null && uFrame.candMask[i] > 0.5f) {
                            trace.append(String.format(" %s=%.4f", r.name, uRes.logits[i]));
                            if (uRes.logits[i] > bestVal) {
                                bestVal = uRes.logits[i];
                                bestRelic = r;
                            }
                        }
                    }
                    haveScores = true;
                } catch (Exception e) {
                    System.out.println("[STS-AI] Warning: Error scoring boss relics via UnifiedNet: " + e);
                }
            } else if (macroModel != null && macroModel.isReady()) {
                try {
                    float[] globalObs = MacroEncoder.encodeGlobalObs(AbstractDungeon.player);
                    for (AbstractRelic r : relics) {
                        if (r == null) continue;
                        String rid = r.relicId != null ? r.relicId : r.name;
                        float[] desc = MacroEncoder.encodeChestRelicCandidate(rid);
                        float v = macroModel.score(MacroEncoder.buildInputVector(globalObs, desc));
                        trace.append(String.format(" %s=%.4f", r.name, v));
                        if (v > bestVal) {
                            bestVal = v;
                            bestRelic = r;
                        }
                    }
                    haveScores = true;
                } catch (Exception e) {
                    System.out.println("[STS-AI] Warning: Error scoring boss relics: " + e);
                }
            }
            if (!haveScores) {
                System.out.println("[STS-AI] !! macroModel unavailable: boss relic choice fell back to the first candidate ("
                    + bestRelic.name + "). Deploy macro_model.onnx before trusting this run.");
            }

            System.out.println(String.format("[STS-AI] Boss Relic Macro Decision -> Picked: %s (scores:%s)",
                bestRelic.name, haveScores ? trace.toString() : " UNSCORED"));
            AbstractPlayer player = AbstractDungeon.player;
            String bestId = bestRelic.relicId != null ? bestRelic.relicId : "";
            if ("Black Blood".equals(bestId) && player != null && player.hasRelic("Burning Blood")) {
                int bbIdx = player.relics.indexOf(player.getRelic("Burning Blood"));
                if (bbIdx >= 0) {
                    bestRelic.instantObtain(player, bbIdx, true);
                } else {
                    bestRelic.instantObtain();
                }
            } else {
                bestRelic.instantObtain();
            }
            AbstractRoom bossRoom = AbstractDungeon.getCurrRoom();
            if (bossRoom instanceof TreasureRoomBoss) {
                ((TreasureRoomBoss) bossRoom).choseRelic = true;
            }
            AbstractDungeon.bossRelicScreen.relics.clear();
            try {
                Field doneField = AbstractDungeon.bossRelicScreen.getClass().getDeclaredField("isDone");
                doneField.setAccessible(true);
                doneField.setBoolean(AbstractDungeon.bossRelicScreen, true);
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] BossRelicSelectScreen.isDone set failed: " + e.getMessage());
            }
            boolean openedInteractiveScreen =
                AbstractDungeon.screen == AbstractDungeon.CurrentScreen.GRID
                || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.COMBAT_REWARD
                || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.CARD_REWARD
                || hasPendingCallingBell(player);
            if (openedInteractiveScreen) {
                System.out.println("[STS-AI] Boss Relic interactive follow-up screen active ("
                    + AbstractDungeon.screen + ") -> deferring Act transition.");
                bridge.setActionCooldown(0.4f);
                return;
            }
            AbstractDungeon.closeCurrentScreen();
            AbstractRoom curRoom = AbstractDungeon.getCurrRoom();
            if (curRoom != null) {
                curRoom.rewardPopOutTimer = 99999.0f;
                curRoom.phase = AbstractRoom.RoomPhase.COMPLETE;
            }
            if (AbstractDungeon.overlayMenu != null && AbstractDungeon.overlayMenu.proceedButton != null) {
                AbstractDungeon.overlayMenu.proceedButton.hide();
            }
            AbstractDungeon.isDungeonBeaten = true;
            AbstractDungeon.fadeOut();
            bridge.setActionCooldown(1.0f);
        }
    }

    private static boolean hasPendingCallingBell(AbstractPlayer player) {
        if (player == null || !player.hasRelic("Calling Bell")) {
            return false;
        }
        AbstractRelic bell = player.getRelic("Calling Bell");
        if (bell == null) {
            return false;
        }
        try {
            Field crField = bell.getClass().getDeclaredField("cardsReceived");
            crField.setAccessible(true);
            return !crField.getBoolean(bell);
        } catch (Exception e) {
            System.err.println("[STS-AI][WARN] CallingBell cardsReceived probe failed: " + e.getMessage());
            return false;
        }
    }

    public void handleBossTreasure(TreasureRoomBoss room, MacroInference macroModel, ModLifecycleBridge bridge) {
        if (room.chest != null && !room.chest.isOpen) {
            System.out.println("[STS-AI] Opening Boss Chest...");
            room.chest.open(true);
            room.chest.isOpen = true;
            bridge.setActionCooldown(0.5f);
            return;
        }
        if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.BOSS_REWARD
            || (AbstractDungeon.bossRelicScreen != null && AbstractDungeon.bossRelicScreen.relics != null && !AbstractDungeon.bossRelicScreen.relics.isEmpty())) {
            handleBossRelicScreen(macroModel, bridge);
            return;
        }
        if (hasPendingCallingBell(AbstractDungeon.player)) {
            bridge.setActionCooldown(0.3f);
            return;
        }
        if (AbstractDungeon.bossRelicScreen != null && AbstractDungeon.bossRelicScreen.relics != null && AbstractDungeon.bossRelicScreen.relics.isEmpty()) {
            if (AbstractDungeon.overlayMenu != null && AbstractDungeon.overlayMenu.proceedButton != null) {
                System.out.println("[STS-AI] Boss Relic claimed -> Clicking Proceed natively.");
                AbstractDungeon.overlayMenu.proceedButton.show();
                bridge.clickProceed();
                bridge.setActionCooldown(0.5f);
            }
        }
    }

    public static boolean isUnpurgeable(AbstractCard c) {
        if (c == null || c.cardID == null) return true;
        return c.cardID.equals("AscendersBane") || c.cardID.equals("CurseOfTheBell") || c.cardID.equals("Necronomicurse");
    }

    public static int getSmithPriority(AbstractCard c) {
        if (c == null || !c.canUpgrade()) return -1;
        if (c.type == AbstractCard.CardType.CURSE || c.rarity == AbstractCard.CardRarity.BASIC
            || c.cardID.startsWith("Strike_") || c.cardID.startsWith("Defend_")) {
            return 0;
        }
        int score = 1;
        if (c.rarity == AbstractCard.CardRarity.RARE) score = 8;
        else if (c.rarity == AbstractCard.CardRarity.UNCOMMON) score = 4;
        if (c.type == AbstractCard.CardType.POWER) score += 3;
        return score;
    }

    public static AbstractCard getBestSmithCard(Collection<AbstractCard> cards) {
        if (cards == null || cards.isEmpty()) return null;
        AbstractCard best = null;
        int bestScore = -1;
        for (AbstractCard c : cards) {
            int score = getSmithPriority(c);
            if (score > bestScore) {
                bestScore = score;
                best = c;
            }
        }
        if (best != null && bestScore > 0) return best;
        for (AbstractCard c : cards) {
            if (c != null && c.canUpgrade()) return c;
        }
        return null;
    }

    public static int getPurgePriority(AbstractCard c) {
        if (c == null || isUnpurgeable(c)) return -1;
        if (c.type == AbstractCard.CardType.CURSE && !c.cardID.equals("Clumsy")) return 100;
        if (!c.upgraded && (c.cardID.equals("Strike_R") || c.cardID.startsWith("Strike_"))) return 80;
        if (!c.upgraded && (c.cardID.equals("Defend_R") || c.cardID.startsWith("Defend_"))) return 60;
        if (c.cardID.equals("Strike_R") || c.cardID.startsWith("Strike_")) return 40;
        if (c.cardID.equals("Defend_R") || c.cardID.startsWith("Defend_")) return 20;
        return 1;
    }

    public static AbstractCard getBestPurgeCard(Collection<AbstractCard> cards) {
        if (cards == null || cards.isEmpty()) return null;
        AbstractCard best = null;
        int bestScore = -1;
        for (AbstractCard c : cards) {
            int score = getPurgePriority(c);
            if (score > bestScore) {
                bestScore = score;
                best = c;
            }
        }
        return best;
    }

    public void handleGridSelectScreen(ModLifecycleBridge bridge) {
        if (AbstractDungeon.gridSelectScreen == null || AbstractDungeon.gridSelectScreen.targetGroup == null) {
            return;
        }

        List<AbstractCard> cards = AbstractDungeon.gridSelectScreen.targetGroup.group;
        if (cards.isEmpty()) {
            boolean returningToShopPurge = (AbstractDungeon.previousScreen == AbstractDungeon.CurrentScreen.SHOP
                && AbstractDungeon.gridSelectScreen.forPurge);
            AbstractDungeon.closeCurrentScreen();
            if (!returningToShopPurge && AbstractDungeon.screen == AbstractDungeon.CurrentScreen.NONE) {
                AbstractDungeon.isScreenUp = false;
            }
            bridge.setDefaultCooldown();
            return;
        }

        int numToSelect = 1;
        try {
            Field numCardsField = GridCardSelectScreen.class.getDeclaredField("numCards");
            numCardsField.setAccessible(true);
            numToSelect = numCardsField.getInt(AbstractDungeon.gridSelectScreen);
        } catch (Exception e) {
            System.err.println("[STS-AI][WARN] GridCardSelectScreen.numCards read failed: " + e.getMessage());
        }
        if (numToSelect <= 0) numToSelect = 1;
        numToSelect = Math.min(numToSelect, cards.size());

        List<AbstractCard> chosenList = new ArrayList<>();
        UnifiedInference uniGrid = UnifiedInference.getIfEnabled();
        if (uniGrid != null && !cards.isEmpty()) {
            try {
                boolean inCombatGrid = AbstractDungeon.getCurrRoom() != null
                    && AbstractDungeon.getCurrRoom().phase == AbstractRoom.RoomPhase.COMBAT
                    && !AbstractDungeon.gridSelectScreen.forPurge
                    && !AbstractDungeon.gridSelectScreen.forUpgrade
                    && !AbstractDungeon.gridSelectScreen.forTransform;
                int kindCode = AbstractDungeon.gridSelectScreen.forPurge ? 2
                    : (AbstractDungeon.gridSelectScreen.forUpgrade ? 1
                    : (AbstractDungeon.gridSelectScreen.forTransform ? 3 : 4));
                int combatKindCode = (AbstractDungeon.player != null
                    && AbstractDungeon.gridSelectScreen.targetGroup == AbstractDungeon.player.exhaustPile) ? 5 : 4;
                List<AbstractCard> pool = new ArrayList<>();
                for (AbstractCard c : cards) {
                    if (inCombatGrid || kindCode != 1 || c.canUpgrade()) {
                        pool.add(c);
                    }
                }
                java.util.Set<AbstractCard> chosenSet = java.util.Collections.newSetFromMap(new java.util.IdentityHashMap<>());
                while (chosenList.size() < numToSelect && !pool.isEmpty()) {
                    UnifiedEncoder.UnifiedFrame uFrame = inCombatGrid
                        ? UnifiedEncoder.encodeLiveCombatSelect(
                            AbstractDungeon.player, pool, combatKindCode, true, false)
                        : UnifiedEncoder.encodeLiveDeckSelect(
                            AbstractDungeon.player, pool, kindCode, numToSelect - chosenList.size(), chosenSet);
                    UnifiedInference.Result uRes = uniGrid.infer(uFrame);
                    int bestSlot = 0;
                    float bestScore = -1e9f;
                    int lim = Math.min(UnifiedEncoder.N_CANDS, pool.size());
                    for (int i = 0; i < lim; i++) {
                        if (uFrame.candMask[i] > 0.5f && uRes.logits[i] > bestScore) {
                            bestScore = uRes.logits[i];
                            bestSlot = i;
                        }
                    }
                    AbstractCard picked = pool.remove(bestSlot);
                    chosenList.add(picked);
                    chosenSet.add(picked);
                }
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] GridSelectScreen UnifiedNet scoring failed: " + e.getMessage());
                chosenList.clear();
            }
        }
        if (chosenList.isEmpty()) {
            if (AbstractDungeon.gridSelectScreen.forPurge || AbstractDungeon.gridSelectScreen.forTransform) {
                List<AbstractCard> ranked = rankCardsForPurge(AbstractDungeon.player, cards);
                for (int i = 0; i < numToSelect && i < ranked.size(); i++) {
                    chosenList.add(ranked.get(i));
                }
            } else if (AbstractDungeon.gridSelectScreen.forUpgrade) {
                List<Map.Entry<AbstractCard, Integer>> scored = new ArrayList<>();
                for (AbstractCard c : cards) {
                    if (c.canUpgrade()) {
                        scored.add(new java.util.AbstractMap.SimpleEntry<>(c, getSmithPriority(c)));
                    }
                }
                scored.sort((a, b) -> Integer.compare(b.getValue(), a.getValue()));
                for (int i = 0; i < numToSelect && i < scored.size(); i++) {
                    chosenList.add(scored.get(i).getKey());
                }
                if (chosenList.size() < numToSelect) {
                    for (AbstractCard c : cards) {
                        if (!chosenList.contains(c)) {
                            chosenList.add(c);
                            if (chosenList.size() == numToSelect) break;
                        }
                    }
                }
            } else {
                for (int i = 0; i < numToSelect && i < cards.size(); i++) {
                    chosenList.add(cards.get(i));
                }
            }
        }

        if (chosenList.isEmpty() && !cards.isEmpty()) {
            chosenList.add(cards.get(0));
        }

        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < chosenList.size(); i++) {
            if (i > 0) sb.append(", ");
            sb.append(chosenList.get(i).name);
        }
        System.out.println(String.format("[STS-AI] GridSelectScreen: Selected %d/%d cards [%s] (Purge=%b, Upgrade=%b, Transform=%b)",
            chosenList.size(), numToSelect, sb.toString(),
            AbstractDungeon.gridSelectScreen.forPurge,
            AbstractDungeon.gridSelectScreen.forUpgrade,
            AbstractDungeon.gridSelectScreen.forTransform));

        boolean returningToShopPurge = (AbstractDungeon.previousScreen == AbstractDungeon.CurrentScreen.SHOP
            && AbstractDungeon.gridSelectScreen.forPurge);

        AbstractDungeon.gridSelectScreen.selectedCards.clear();
        AbstractDungeon.gridSelectScreen.selectedCards.addAll(chosenList);

        if (AbstractDungeon.gridSelectScreen.confirmButton != null && !AbstractDungeon.gridSelectScreen.confirmButton.isDisabled) {
            AbstractDungeon.gridSelectScreen.confirmButton.hb.clicked = true;
        }

        AbstractDungeon.closeCurrentScreen();
        if (!returningToShopPurge && AbstractDungeon.screen == AbstractDungeon.CurrentScreen.NONE) {
            AbstractDungeon.isScreenUp = false;
        }
        bridge.setDefaultCooldown();
    }

    public void handleHandSelectScreen(ModLifecycleBridge bridge) {
        if (AbstractDungeon.handCardSelectScreen == null) return;
        if (!AbstractDungeon.handCardSelectScreen.wereCardsRetrieved) {
            boolean isPositive = isPositiveHandSelect(AbstractDungeon.handCardSelectScreen);
            boolean forUpgrade = getPrivateBool(AbstractDungeon.handCardSelectScreen, "forUpgrade");
            boolean anyNumber = getPrivateBool(AbstractDungeon.handCardSelectScreen, "anyNumber");
            String reason = AbstractDungeon.handCardSelectScreen.selectionReason != null
                ? AbstractDungeon.handCardSelectScreen.selectionReason.toLowerCase(Locale.ROOT) : "";
            int kindCode = forUpgrade ? 2
                : ((reason.contains("copy") || reason.contains("duplicate")) ? 6
                : ((reason.contains("top of") || reason.contains("put") || reason.contains("return")) ? 3 : 1));
            boolean posFlag = (kindCode == 2 || kindCode == 4 || kindCode == 5 || kindCode == 6);
            UnifiedInference uniHand = UnifiedInference.getIfEnabled();
            while (AbstractDungeon.handCardSelectScreen.selectedCards.size() < AbstractDungeon.handCardSelectScreen.numCardsToSelect
                && AbstractDungeon.player != null
                && AbstractDungeon.player.hand != null
                && !AbstractDungeon.player.hand.group.isEmpty()) {
                AbstractCard c = null;
                boolean pickedStop = false;
                if (uniHand != null) {
                    try {
                        List<AbstractCard> handCands = new ArrayList<>(AbstractDungeon.player.hand.group);
                        UnifiedEncoder.UnifiedFrame uFrame = UnifiedEncoder.encodeLiveCombatSelect(
                            AbstractDungeon.player, handCands, kindCode, posFlag, true, anyNumber);
                        UnifiedInference.Result uRes = uniHand.infer(uFrame);
                        int nCands = Math.min(anyNumber ? (UnifiedEncoder.N_CANDS - 1) : UnifiedEncoder.N_CANDS, handCands.size());
                        int stopSlot = anyNumber && nCands < UnifiedEncoder.N_CANDS ? nCands : -1;
                        int totalSlots = stopSlot >= 0 ? (stopSlot + 1) : nCands;
                        int bestSlot = 0;
                        float bestScore = -1e9f;
                        for (int i = 0; i < totalSlots; i++) {
                            if (uFrame.candMask[i] > 0.5f && uRes.logits[i] > bestScore) {
                                bestScore = uRes.logits[i];
                                bestSlot = i;
                            }
                        }
                        if (stopSlot >= 0 && bestSlot == stopSlot) {
                            pickedStop = true;
                        } else {
                            c = handCands.get(bestSlot);
                        }
                    } catch (Exception e) {
                        System.err.println("[STS-AI][WARN] HandSelectScreen UnifiedNet scoring failed: " + e.getMessage());
                        c = null;
                    }
                }
                if (pickedStop) {
                    break;
                }
                if (c == null) {
                    if (anyNumber && !AbstractDungeon.handCardSelectScreen.selectedCards.isEmpty()) {
                        break;
                    }
                    c = pickBestHandSelectCard(AbstractDungeon.player.hand.group, isPositive, forUpgrade);
                }
                if (c == null) break;
                AbstractDungeon.player.hand.removeCard(c);
                AbstractDungeon.handCardSelectScreen.selectedCards.addToTop(c);
                c.untip();
                c.stopGlowing();
                System.out.println(String.format("[STS-AI] HandSelectScreen (%s): picked %s (%d/%d)",
                    isPositive ? "positive" : "negative", c.name,
                    AbstractDungeon.handCardSelectScreen.selectedCards.size(),
                    AbstractDungeon.handCardSelectScreen.numCardsToSelect));
            }
            if (AbstractDungeon.handCardSelectScreen.button != null && AbstractDungeon.handCardSelectScreen.button.hb != null) {
                AbstractDungeon.handCardSelectScreen.button.hb.clicked = true;
            }
        }
        bridge.setDefaultCooldown();
    }

    @SuppressWarnings("unchecked")
    public void handleCampfire(
        RestRoom room,
        AbstractPlayer p,
        MacroInference macroModel,
        ONNXInference model,
        ModLifecycleBridge bridge
    ) {
        if (room.campfireUI != null) {
            if (room.campfireUI.somethingSelected) {
                if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.GRID || AbstractDungeon.isScreenUp) {
                    bridge.setDefaultCooldown();
                    return;
                }
                if (AbstractDungeon.dungeonMapScreen != null) {
                    AbstractDungeon.dungeonMapScreen.open(false);
                    bridge.setDefaultCooldown();
                    return;
                }
            }

            try {
                Field btnField = CampfireUI.class.getDeclaredField("buttons");
                btnField.setAccessible(true);
                ArrayList<AbstractCampfireOption> buttons = (ArrayList<AbstractCampfireOption>) btnField.get(room.campfireUI);

                if (buttons != null && !buttons.isEmpty()) {
                    AbstractCampfireOption chosenOption = null;
                    float bestScore = -1e9f;

                    UnifiedInference uniCamp = UnifiedInference.getIfEnabled();
                    if (uniCamp != null) {
                        try {
                            List<AbstractCampfireOption> usableOpts = new ArrayList<>();
                            List<Integer> optIdxList = new ArrayList<>();
                            for (AbstractCampfireOption opt : buttons) {
                                if (!opt.usable) continue;
                                if (opt instanceof RestOption && p.currentHealth >= p.maxHealth && !p.hasRelic("Dream Catcher")) {
                                    continue;
                                }
                                int optIdx = MacroEncoder.getCampfireOptionIndex(opt);
                                if (optIdx >= 0) {
                                    usableOpts.add(opt);
                                    optIdxList.add(optIdx);
                                }
                            }
                            if (!usableOpts.isEmpty()) {
                                int[] optIds = new int[optIdxList.size()];
                                for (int i = 0; i < optIdxList.size(); i++) optIds[i] = optIdxList.get(i);
                                UnifiedEncoder.UnifiedFrame uFrame = UnifiedEncoder.encodeLiveCampfire(p, optIds);
                                UnifiedInference.Result uRes = uniCamp.infer(uFrame);
                                for (int i = 0; i < Math.min(7, usableOpts.size()); i++) {
                                    if (uFrame.candMask[i] > 0.5f && uRes.logits[i] > bestScore) {
                                        bestScore = uRes.logits[i];
                                        chosenOption = usableOpts.get(i);
                                    }
                                }
                            }
                        } catch (Exception e) {
                            System.out.println("[STS-AI] Campfire UnifiedNet inference failed: " + e);
                        }
                    } else if (macroModel != null && macroModel.isReady()) {
                        try {
                            float[] globalObs = MacroEncoder.encodeGlobalObs(p);
                            for (AbstractCampfireOption opt : buttons) {
                                if (!opt.usable) continue;
                                if (opt instanceof RestOption && p.currentHealth >= p.maxHealth && !p.hasRelic("Dream Catcher")) {
                                    continue;
                                }
                                int optIdx = MacroEncoder.getCampfireOptionIndex(opt);
                                if (optIdx < 0) continue;
                                float[] desc = MacroEncoder.encodeRestCandidate(optIdx, p);
                                float score = macroModel.score(MacroEncoder.buildInputVector(globalObs, desc));
                                System.out.println(String.format("[STS-AI] Campfire Candidate: %s (idx=%d) -> Score=%.4f",
                                    opt.getClass().getSimpleName(), optIdx, score));
                                if (score > bestScore) {
                                    bestScore = score;
                                    chosenOption = opt;
                                }
                            }
                        } catch (Exception e) {
                            System.out.println("[STS-AI] Campfire MacroScorer inference failed: " + e);
                        }
                    }

                    if (chosenOption == null && model != null) {
                        try {
                            float vRest = model.predictValue(StateEncoder.encodeHypotheticalCampfire(p, true));
                            float vSmith = model.predictValue(StateEncoder.encodeHypotheticalCampfire(p, false));
                            boolean preferRest = (vRest >= vSmith);
                            AbstractCampfireOption restOpt = null;
                            AbstractCampfireOption smithOpt = null;
                            for (AbstractCampfireOption opt : buttons) {
                                if (opt instanceof RestOption && opt.usable) {
                                    if (p.currentHealth < p.maxHealth || p.hasRelic("Dream Catcher")) {
                                        restOpt = opt;
                                    }
                                }
                                if (opt instanceof SmithOption && opt.usable) smithOpt = opt;
                            }
                            if (!preferRest && smithOpt != null) {
                                chosenOption = smithOpt;
                                bestScore = vSmith;
                            } else if (restOpt != null) {
                                chosenOption = restOpt;
                                bestScore = vRest;
                            } else if (smithOpt != null) {
                                chosenOption = smithOpt;
                                bestScore = vSmith;
                            }
                            System.out.println(String.format("[STS-AI] Campfire Value-Head: V(Smith)=%.4f V(Rest)=%.4f (preferRest=%b) | HP %d/%d (%d%%)",
                                vSmith, vRest, preferRest, p.currentHealth, p.maxHealth, (p.maxHealth > 0 ? p.currentHealth * 100 / p.maxHealth : 0)));
                        } catch (Exception e) {
                            System.out.println("[STS-AI] Campfire Value-Head evaluation failed: " + e);
                        }
                    }

                    if (chosenOption == null) {
                        for (AbstractCampfireOption opt : buttons) {
                            if (opt.usable) {
                                if (opt instanceof RestOption && p.currentHealth >= p.maxHealth && !p.hasRelic("Dream Catcher")) {
                                    continue;
                                }
                                chosenOption = opt;
                                break;
                            }
                        }
                    }

                    if (chosenOption != null) {
                        System.out.println(String.format("[STS-AI] Campfire: Choice -> %s | HP %d/%d (%d%%) | Score=%.4f",
                            chosenOption.getClass().getSimpleName(), p.currentHealth, p.maxHealth,
                            (p.maxHealth > 0 ? p.currentHealth * 100 / p.maxHealth : 0), bestScore));
                        String optClass = chosenOption.getClass().getSimpleName();
                        if (chosenOption instanceof SmithOption) {
                            AbstractCard bestCard = null;
                            UnifiedInference uniSmith = UnifiedInference.getIfEnabled();
                            if (uniSmith != null && p.masterDeck != null && p.masterDeck.group != null) {
                                try {
                                    List<AbstractCard> upgPool = new ArrayList<>();
                                    for (AbstractCard c : p.masterDeck.group) {
                                        if (c != null && c.canUpgrade()) upgPool.add(c);
                                    }
                                    if (!upgPool.isEmpty()) {
                                        UnifiedEncoder.UnifiedFrame uFrame = UnifiedEncoder.encodeLiveDeckSelect(p, upgPool, 1, 1);
                                        UnifiedInference.Result uRes = uniSmith.infer(uFrame);
                                        int bestSlot = 0;
                                        float bestLogit = -1e9f;
                                        for (int i = 0; i < Math.min(UnifiedEncoder.N_CANDS, upgPool.size()); i++) {
                                            if (uFrame.candMask[i] > 0.5f && uRes.logits[i] > bestLogit) {
                                                bestLogit = uRes.logits[i];
                                                bestSlot = i;
                                            }
                                        }
                                        bestCard = upgPool.get(bestSlot);
                                    }
                                } catch (Exception e) {
                                    System.err.println("[STS-AI][WARN] Campfire Smith UnifiedNet failed: " + e.getMessage());
                                    bestCard = null;
                                }
                            }
                            if (bestCard == null) {
                                bestCard = getBestSmithCard(p.masterDeck.group);
                            }
                            if (bestCard != null) {
                                bestCard.upgrade();
                                try {
                                    CardCrawlGame.metricData.campfire_upgraded++;
                                    CardCrawlGame.metricData.addCampfireChoiceData("SMITH", bestCard.getMetricID());
                                } catch (Exception e) {
                                    System.err.println("[STS-AI][WARN] SMITH metric update failed: " + e.getMessage());
                                }
                                AbstractDungeon.effectsQueue.add(new com.megacrit.cardcrawl.vfx.cardManip.ShowCardBrieflyEffect(bestCard.makeStatEquivalentCopy()));
                                System.out.println("[STS-AI] Campfire: SMITH direct-upgraded " + bestCard.name);
                            }
                            room.campfireUI.somethingSelected = true;
                            room.phase = AbstractRoom.RoomPhase.COMPLETE;
                            bridge.setDefaultCooldown();
                            return;
                        }
                        if (chosenOption instanceof RestOption) {
                            int healAmt = (int) (p.maxHealth * 0.3f);
                            if (p.hasRelic(com.megacrit.cardcrawl.relics.RegalPillow.ID)) {
                                healAmt += 15;
                            }
                            p.heal(healAmt, false);
                            for (AbstractRelic r : p.relics) {
                                try {
                                    r.onRest();
                                } catch (Exception e) {
                                    System.err.println("[STS-AI][WARN] Relic onRest failed (" + r.relicId + "): " + e.getMessage());
                                }
                            }
                            try {
                                CardCrawlGame.metricData.campfire_rested++;
                                CardCrawlGame.metricData.addCampfireChoiceData("REST");
                            } catch (Exception e) {
                                System.err.println("[STS-AI][WARN] REST metric update failed: " + e.getMessage());
                            }
                            System.out.println("[STS-AI] Campfire: REST direct-healed " + healAmt
                                + " HP (" + p.currentHealth + "/" + p.maxHealth + ")");
                            if (p.hasRelic("Dream Catcher")) {
                                AbstractRelic dc = p.getRelic("Dream Catcher");
                                if (dc != null) {
                                    dc.flash();
                                }
                                ArrayList<AbstractCard> rewardCards = AbstractDungeon.getRewardCards();
                                if (rewardCards != null && !rewardCards.isEmpty()) {
                                    AbstractDungeon.cardRewardScreen.open(rewardCards, null, "Add a Card to your Deck");
                                }
                            }
                            room.campfireUI.somethingSelected = true;
                            room.phase = AbstractRoom.RoomPhase.COMPLETE;
                            bridge.setDefaultCooldown();
                            return;
                        }
                        if ("LiftOption".equals(optClass)) {
                            AbstractRelic girya = p.getRelic("Girya");
                            if (girya != null) {
                                girya.counter++;
                                try {
                                    CardCrawlGame.metricData.addCampfireChoiceData("LIFT");
                                } catch (Exception e) {
                                    System.err.println("[STS-AI][WARN] LIFT metric update failed: " + e.getMessage());
                                }
                                System.out.println("[STS-AI] Campfire: LIFT direct-executed (Girya counter=" + girya.counter + ")");
                            }
                            room.campfireUI.somethingSelected = true;
                            room.phase = AbstractRoom.RoomPhase.COMPLETE;
                            bridge.setDefaultCooldown();
                            return;
                        }
                        if ("RecallOption".equals(optClass)) {
                            Settings.hasRubyKey = true;
                            try {
                                CardCrawlGame.metricData.addCampfireChoiceData("RECALL");
                            } catch (Exception e) {
                                System.err.println("[STS-AI][WARN] RECALL metric update failed: " + e.getMessage());
                            }
                            System.out.println("[STS-AI] Campfire: RECALL direct-executed (hasRubyKey=true)");
                            room.campfireUI.somethingSelected = true;
                            room.phase = AbstractRoom.RoomPhase.COMPLETE;
                            bridge.setDefaultCooldown();
                            return;
                        }
                        if ("TokeOption".equals(optClass)) {
                            AbstractCard worstCard = null;
                            if (p.masterDeck != null && p.masterDeck.getPurgeableCards() != null
                                && !p.masterDeck.getPurgeableCards().group.isEmpty()) {
                                List<AbstractCard> purgePool = p.masterDeck.getPurgeableCards().group;
                                UnifiedInference uniToke = UnifiedInference.getIfEnabled();
                                if (uniToke != null) {
                                    try {
                                        UnifiedEncoder.UnifiedFrame uFrame = UnifiedEncoder.encodeLiveDeckSelect(p, purgePool, 2, 1);
                                        UnifiedInference.Result uRes = uniToke.infer(uFrame);
                                        int bestSlot = 0;
                                        float bestLogit = -1e9f;
                                        for (int i = 0; i < Math.min(UnifiedEncoder.N_CANDS, purgePool.size()); i++) {
                                            if (uFrame.candMask[i] > 0.5f && uRes.logits[i] > bestLogit) {
                                                bestLogit = uRes.logits[i];
                                                bestSlot = i;
                                            }
                                        }
                                        worstCard = purgePool.get(bestSlot);
                                    } catch (Exception e) {
                                        System.err.println("[STS-AI][WARN] Campfire Toke UnifiedNet failed: " + e.getMessage());
                                        worstCard = null;
                                    }
                                }
                                if (worstCard == null) {
                                    worstCard = selectBestPurgeCard(p, purgePool);
                                }
                            }
                            if (worstCard != null) {
                                p.masterDeck.removeCard(worstCard);
                                try {
                                    CardCrawlGame.metricData.addCampfireChoiceData("PURGE", worstCard.getMetricID());
                                } catch (Exception e) {
                                    System.err.println("[STS-AI][WARN] TOKE metric update failed: " + e.getMessage());
                                }
                                AbstractDungeon.topLevelEffects.add(new com.megacrit.cardcrawl.vfx.cardManip.PurgeCardEffect(
                                    worstCard, (float) Settings.WIDTH / 2.0f, (float) Settings.HEIGHT / 2.0f));
                                System.out.println("[STS-AI] Campfire: TOKE direct-purged " + worstCard.name);
                            }
                            room.campfireUI.somethingSelected = true;
                            room.phase = AbstractRoom.RoomPhase.COMPLETE;
                            bridge.setDefaultCooldown();
                            return;
                        }
                        if ("DigOption".equals(optClass)) {
                            try {
                                AbstractRelic relic = AbstractDungeon.returnRandomRelic(AbstractDungeon.returnRandomRelicTier());
                                if (relic != null) {
                                    AbstractDungeon.getCurrRoom().spawnRelicAndObtain(
                                        Settings.WIDTH / 2.0f, Settings.HEIGHT / 2.0f, relic);
                                    try {
                                        CardCrawlGame.metricData.addCampfireChoiceData("DIG", relic.relicId);
                                    } catch (Exception e) {
                                        System.err.println("[STS-AI][WARN] DIG metric update failed: " + e.getMessage());
                                    }
                                    System.out.println("[STS-AI] Campfire: DIG direct-obtained " + relic.name);
                                }
                            } catch (Exception e) {
                                System.out.println("[STS-AI] Campfire DIG failed: " + e);
                            }
                            room.campfireUI.somethingSelected = true;
                            room.phase = AbstractRoom.RoomPhase.COMPLETE;
                            bridge.setDefaultCooldown();
                            return;
                        }

                        System.out.println("[STS-AI] Campfire WARNING: unknown option " + optClass + " via useOption()");
                        chosenOption.useOption();
                        room.campfireUI.somethingSelected = true;
                        bridge.setDefaultCooldown();
                        return;
                    }
                }
            } catch (Exception e) {
                System.err.println("[STS-AI] Error accessing campfire buttons: " + e.getMessage());
            }
        }

        if (AbstractDungeon.dungeonMapScreen != null) {
            AbstractDungeon.dungeonMapScreen.open(false);
        }
        handleMapNavigation(macroModel, model, bridge);
        bridge.setDefaultCooldown();
    }

    public void handleEvent(
        AbstractRoom room,
        MacroInference macroModel,
        ONNXInference model,
        ModLifecycleBridge bridge
    ) {
        if (room.event != null && handleMinigameEvent(room.event, bridge)) {
            return;
        }
        if (room.event != null && room.event instanceof AbstractImageEvent) {
            AbstractImageEvent imgEvent = (AbstractImageEvent) room.event;
            if (imgEvent.imageEventText != null && imgEvent.imageEventText.optionList != null) {
                String evName = room.event.getClass().getSimpleName();
                int uniIdx = pickEventOptionWithUnified(
                    UnifiedInference.getIfEnabled(), imgEvent.imageEventText.optionList, evName);
                if (uniIdx >= 0) {
                    GenericEventDialog.selectedOption = uniIdx;
                    GenericEventDialog.waitForInput = false;
                    bridge.setDefaultCooldown();
                    return;
                }
                if (macroModel != null && macroModel.isReady()) {
                    int bestIdx = pickEventOptionWithMacro(macroModel, imgEvent.imageEventText.optionList, evName);
                    if (bestIdx >= 0) {
                        LargeDialogOptionButton chosen = imgEvent.imageEventText.optionList.get(bestIdx);
                        System.out.println("[STS-AI] Event: MacroScorer picked option #" + bestIdx + ": " + chosen.msg);
                        GenericEventDialog.selectedOption = bestIdx;
                        GenericEventDialog.waitForInput = false;
                        bridge.setDefaultCooldown();
                        return;
                    }
                }
                try {
                    if (model != null) {
                        AbstractPlayer p = AbstractDungeon.player;
                        String cls = room.event.getClass().getSimpleName().toLowerCase();
                        float bestVal = -Float.MAX_VALUE;
                        int bestIdx = -1;
                        for (int i = 0; i < imgEvent.imageEventText.optionList.size(); i++) {
                            LargeDialogOptionButton btn = imgEvent.imageEventText.optionList.get(i);
                            if (btn.isDisabled) continue;
                            Integer simChoice = EventOutcomeModel.mapOptionToSimChoice(room.event, i, btn.msg);
                            if (simChoice == null) { bestIdx = -2; break; }
                            EventOutcomeModel.Outcome out = EventOutcomeModel.apply(p, cls, simChoice);
                            float[] obs = StateEncoder.encodeHypotheticalEventOutcome(
                                p, out.hp, out.maxHp, out.gold, out.deck, out.relics);
                            float v = model.predictValue(obs);
                            System.out.println("[STS-AI] Event option #" + i + " (sim=" + simChoice
                                + "): " + btn.msg + " -> V=" + String.format("%.4f", v));
                            if (v > bestVal) { bestVal = v; bestIdx = i; }
                        }
                        if (bestIdx >= 0) {
                            LargeDialogOptionButton chosen = imgEvent.imageEventText.optionList.get(bestIdx);
                            System.out.println("[STS-AI] Event: value-picked option #" + bestIdx + ": " + chosen.msg);
                            GenericEventDialog.selectedOption = bestIdx;
                            GenericEventDialog.waitForInput = false;
                            bridge.setDefaultCooldown();
                            return;
                        }
                    }
                } catch (Exception e) {
                    System.out.println("[STS-AI] Event value decision failed, falling back: " + e);
                }

                String evNameFallback = room.event.getClass().getSimpleName();
                int safeChoice = pickEventOptionWithMacro(macroModel, imgEvent.imageEventText.optionList, evNameFallback);
                if (safeChoice >= 0 && safeChoice < imgEvent.imageEventText.optionList.size()) {
                    LargeDialogOptionButton chosen = imgEvent.imageEventText.optionList.get(safeChoice);
                    System.out.println("[STS-AI] Event: 3-Tier Safe picked option #" + safeChoice + ": " + chosen.msg);
                    GenericEventDialog.selectedOption = safeChoice;
                    GenericEventDialog.waitForInput = false;
                    bridge.setDefaultCooldown();
                    return;
                }
            }
        }

        if (!AbstractDungeon.effectsQueue.isEmpty() && bridge.getEventDrainWaitTicks() < 40) {
            bridge.incrementEventDrainWaitTicks();
            bridge.setDefaultCooldown();
            return;
        }
        bridge.resetEventDrainWaitTicks();
        if (AbstractDungeon.dungeonMapScreen != null) {
            AbstractDungeon.dungeonMapScreen.open(false);
        }
        handleMapNavigation(macroModel, model, bridge);
        bridge.setDefaultCooldown();
    }

    @SuppressWarnings({"unchecked", "rawtypes"})
    public boolean handleMinigameEvent(com.megacrit.cardcrawl.events.AbstractEvent ev, ModLifecycleBridge bridge) {
        String cls = ev.getClass().getSimpleName();
        if (cls.contains("WheelGame")) {
            try {
                if (AbstractDungeon.isScreenUp && AbstractDungeon.screen == AbstractDungeon.CurrentScreen.MAP) {
                    return false;
                }
                Class<?> wc = ev.getClass();
                Field fScreen = wc.getDeclaredField("screen");
                fScreen.setAccessible(true);
                Object screenObj = fScreen.get(ev);
                String sName = screenObj != null ? screenObj.toString() : "";

                Field fStart = wc.getDeclaredField("startSpin");
                Field fFinish = wc.getDeclaredField("finishSpin");
                Field fDone = wc.getDeclaredField("doneSpinning");
                Field fBounce = wc.getDeclaredField("bounceTimer");
                Field fPressed = wc.getDeclaredField("buttonPressed");
                fStart.setAccessible(true);
                fFinish.setAccessible(true);
                fDone.setAccessible(true);
                fBounce.setAccessible(true);
                fPressed.setAccessible(true);

                boolean startSpin = fStart.getBoolean(ev);
                boolean finishSpin = fFinish.getBoolean(ev);
                boolean doneSpinning = fDone.getBoolean(ev);
                boolean pressed = fPressed.getBoolean(ev);

                java.lang.reflect.Method be = wc.getDeclaredMethod("buttonEffect", int.class);
                be.setAccessible(true);

                if ("INTRO".equals(sName)) {
                    if (!startSpin && !finishSpin && !doneSpinning && !pressed) {
                        System.out.println("[STS-AI] Event: Wheel of Change -> start spin dialog buttonEffect(0)");
                        be.invoke(ev, 0);
                        bridge.setDefaultCooldown();
                        return true;
                    }
                    if (startSpin && fBounce.getFloat(ev) == 0.0f && !pressed) {
                        System.out.println("[STS-AI] Event: Wheel of Change -> pressing SPIN button (reflection)");
                        fPressed.setBoolean(ev, true);
                        bridge.setDefaultCooldown();
                        return true;
                    }
                    bridge.setActionCooldown(0.2f);
                    return true;
                } else if ("COMPLETE".equals(sName)) {
                    System.out.println("[STS-AI] Event: Wheel of Change -> claiming reward via buttonEffect(0)");
                    be.invoke(ev, 0);
                    bridge.setDefaultCooldown();
                    return true;
                } else if ("LEAVE".equals(sName)) {
                    System.out.println("[STS-AI] Event: Wheel of Change -> leaving via buttonEffect(0)");
                    be.invoke(ev, 0);
                    bridge.setDefaultCooldown();
                    return true;
                }
                return false;
            } catch (Exception e) {
                System.out.println("[STS-AI] WheelGame reflection failed: " + e);
                return false;
            }
        }
        if (cls.contains("MatchGame")) {
            try {
                Field fScreen = ev.getClass().getDeclaredField("screen");
                fScreen.setAccessible(true);
                Object screen = fScreen.get(ev);
                if (screen != null && "PLAY".equals(screen.toString())) {
                    System.out.println("[STS-AI] Event: Match and Keep -> force-completing (minigame unsupported)");
                    Field fDone = ev.getClass().getDeclaredField("gameDone");
                    fDone.setAccessible(true);
                    fDone.setBoolean(ev, true);
                    Object cleanUp = Enum.valueOf((Class<? extends Enum>) screen.getClass(), "CLEAN_UP");
                    fScreen.set(ev, cleanUp);
                    bridge.setDefaultCooldown();
                    return true;
                }
                return false;
            } catch (Exception e) {
                System.out.println("[STS-AI] MatchGame reflection failed: " + e);
                return false;
            }
        }
        return false;
    }

    public void handleTreasure(
        TreasureRoom room,
        MacroInference macroModel,
        ONNXInference model,
        ModLifecycleBridge bridge
    ) {
        if (room.chest != null && !room.chest.isOpen) {
            System.out.println("[STS-AI] Opening Chest...");
            room.chest.open(false);
            bridge.setDefaultCooldown();
            return;
        }
        if (AbstractDungeon.combatRewardScreen != null && !AbstractDungeon.combatRewardScreen.rewards.isEmpty()) {
            handleCombatRewards(macroModel, model, bridge);
            return;
        }
        if (AbstractDungeon.dungeonMapScreen != null) {
            AbstractDungeon.dungeonMapScreen.open(false);
        }
        handleMapNavigation(macroModel, model, bridge);
        bridge.setDefaultCooldown();
    }

    @SuppressWarnings("unchecked")
    public void handleShop(
        MacroInference macroModel,
        ONNXInference model,
        ModLifecycleBridge bridge
    ) {
        if (AbstractDungeon.shopScreen == null) {
            if (AbstractDungeon.dungeonMapScreen != null) {
                AbstractDungeon.dungeonMapScreen.open(false);
            }
            bridge.setDefaultCooldown();
            return;
        }

        AbstractPlayer p = AbstractDungeon.player;
        int currentGold = p.gold;

        ArrayList<ShopCandidate> candidates = new ArrayList<>();

        UnifiedInference uniShop = UnifiedInference.getIfEnabled();
        if (uniShop != null) {
            try {
                List<ShopCandidate> items = new ArrayList<>();
                List<Integer> vIds = new ArrayList<>();
                List<Integer> prices = new ArrayList<>();
                List<Boolean> cardUpgraded = new ArrayList<>();
                List<Integer> cardCosts = new ArrayList<>();
                List<Integer> sameCnts = new ArrayList<>();
                List<Boolean> onSaleList = new ArrayList<>();

                OnSaleTag saleTag = getShopSaleTag(AbstractDungeon.shopScreen);
                AbstractCard saleCard = saleTag != null ? saleTag.card : null;
                if (AbstractDungeon.shopScreen.coloredCards != null) {
                    for (AbstractCard c : AbstractDungeon.shopScreen.coloredCards) {
                        addShopCardCandidate(p, currentGold, c, saleCard != null && saleCard == c,
                            items, vIds, prices, cardUpgraded, cardCosts, sameCnts, onSaleList);
                    }
                }
                if (AbstractDungeon.shopScreen.colorlessCards != null) {
                    for (AbstractCard c : AbstractDungeon.shopScreen.colorlessCards) {
                        addShopCardCandidate(p, currentGold, c, false,
                            items, vIds, prices, cardUpgraded, cardCosts, sameCnts, onSaleList);
                    }
                }
                try {
                    Field relicsField = ShopScreen.class.getDeclaredField("relics");
                    relicsField.setAccessible(true);
                    ArrayList<StoreRelic> relics = (ArrayList<StoreRelic>) relicsField.get(AbstractDungeon.shopScreen);
                    if (relics != null) {
                        for (StoreRelic r : relics) {
                            if (r != null && !r.isPurchased && r.price <= currentGold && r.price > 0 && r.relic != null) {
                                items.add(new ShopCandidate("RELIC", r, r.price, 0.0f));
                                vIds.add(UnifiedEncoder.canonicalRelicVocabId(r.relic.relicId));
                                prices.add(r.price);
                                cardUpgraded.add(false);
                                cardCosts.add(0);
                                sameCnts.add(0);
                                onSaleList.add(false);
                            }
                        }
                    }
                } catch (Exception ignored) {}
                // Epoch 12 Wave 2A/Audit H2: match Rust get_valid_shop_choices() order:
                // [coloredCards, colorlessCards, relics, PURGE, POTIONS, LEAVE].
                if (AbstractDungeon.shopScreen.purgeAvailable && ShopScreen.actualPurgeCost <= currentGold
                    && p.masterDeck != null && p.masterDeck.getPurgeableCards() != null) {
                    CardGroup shopPurgeGroup = CardGroup.getGroupWithoutBottledCards(p.masterDeck.getPurgeableCards());
                    AbstractCard bestPurge = shopPurgeGroup != null ? selectBestPurgeCard(p, shopPurgeGroup.group) : null;
                    if (bestPurge != null) {
                        items.add(new ShopCandidate("PURGE", bestPurge, ShopScreen.actualPurgeCost, 0.0f));
                        vIds.add(UnifiedEncoder.UNIFIED_ACTION_BASE + 4);
                        prices.add(ShopScreen.actualPurgeCost);
                        cardUpgraded.add(false);
                        cardCosts.add(0);
                        sameCnts.add(0);
                        onSaleList.add(false);
                    }
                }
                boolean hasEmptySlot = false;
                if (p.potions != null && !p.hasRelic("Sozu")) {
                    for (AbstractPotion pot : p.potions) {
                        if (pot instanceof PotionSlot) { hasEmptySlot = true; break; }
                    }
                }
                if (hasEmptySlot) {
                    try {
                        Field potionsField = ShopScreen.class.getDeclaredField("potions");
                        potionsField.setAccessible(true);
                        ArrayList<StorePotion> potions = (ArrayList<StorePotion>) potionsField.get(AbstractDungeon.shopScreen);
                        if (potions != null) {
                            for (StorePotion pot : potions) {
                                if (pot != null && !pot.isPurchased && pot.price <= currentGold && pot.price > 0 && pot.potion != null) {
                                    int pidx = UnifiedEncoder.canonicalPotionIdx(pot.potion.ID);
                                    if (pidx >= 0) {
                                        items.add(new ShopCandidate("POTION", pot, pot.price, 0.0f));
                                        vIds.add(UnifiedEncoder.UNIFIED_POTION_BASE + pidx);
                                        prices.add(pot.price);
                                        cardUpgraded.add(false);
                                        cardCosts.add(0);
                                        sameCnts.add(0);
                                        onSaleList.add(false);
                                    }
                                }
                            }
                        }
                    } catch (Exception ignored) {}
                }
                while (items.size() > 15) {
                    int last = items.size() - 1;
                    items.remove(last);
                    vIds.remove(last);
                    prices.remove(last);
                    cardUpgraded.remove(last);
                    cardCosts.remove(last);
                    sameCnts.remove(last);
                    onSaleList.remove(last);
                }
                items.add(new ShopCandidate("LEAVE", null, 0, 0.0f));
                vIds.add(UnifiedEncoder.UNIFIED_ACTION_BASE + 5);
                prices.add(0);
                cardUpgraded.add(false);
                cardCosts.add(0);
                sameCnts.add(0);
                onSaleList.add(false);

                int nShop = Math.min(16, items.size());
                int[] vArr = new int[nShop];
                int[] pArr = new int[nShop];
                boolean[] uArr = new boolean[nShop];
                int[] cArr = new int[nShop];
                int[] sArr = new int[nShop];
                boolean[] onSaleArr = new boolean[nShop];
                for (int i = 0; i < nShop; i++) {
                    vArr[i] = vIds.get(i);
                    pArr[i] = prices.get(i);
                    uArr[i] = cardUpgraded.get(i);
                    cArr[i] = cardCosts.get(i);
                    sArr[i] = sameCnts.get(i);
                    onSaleArr[i] = onSaleList.get(i);
                }
                UnifiedEncoder.UnifiedFrame uFrame = UnifiedEncoder.encodeLiveShop(p, vArr, pArr, currentGold, uArr, cArr, sArr, onSaleArr);
                UnifiedInference.Result uRes = uniShop.infer(uFrame);
                int leaveSlot = nShop - 1;
                float vLeave = uRes.logits[leaveSlot];

                boolean usedBeam = false;
                if (SHOP_BEAM_WIDTH > 0 && nShop > 1) {
                    int nonLeave = nShop - 1;
                    Integer[] order = new Integer[nonLeave];
                    for (int i = 0; i < nonLeave; i++) order[i] = i;
                    java.util.Arrays.sort(order, (a, b) -> Float.compare(uRes.logits[b], uRes.logits[a]));
                    int take = Math.min(SHOP_BEAM_WIDTH, nonLeave);
                    int emptyPotSlots = 0;
                    if (p.potions != null && !p.hasRelic("Sozu")) {
                        for (AbstractPotion pot : p.potions) {
                            if (pot instanceof PotionSlot) emptyPotSlots++;
                        }
                    }

                    List<int[]> bundles = new ArrayList<>();
                    bundles.add(new int[0]); // Leave baseline
                    int maxBundles = 24;
                    // Canonical subset BFS up to depth 4 (all depth-1 singles first)
                    shopEnumerateBundles(items, order, take, currentGold, emptyPotSlots, bundles, maxBundles);

                    if (bundles.size() > 1) {
                        List<UnifiedEncoder.UnifiedFrame> bFrames = new ArrayList<>(bundles.size());
                        for (int[] b : bundles) {
                            int spend = 0;
                            List<AbstractCard> addCards = new ArrayList<>();
                            AbstractCard purgeCard = null;
                            List<String> addRelics = new ArrayList<>();
                            List<String> addPotions = new ArrayList<>();
                            for (int idx : b) {
                                ShopCandidate sc = items.get(idx);
                                spend += sc.price;
                                if ("CARD".equals(sc.type)) addCards.add((AbstractCard) sc.obj);
                                else if ("PURGE".equals(sc.type)) purgeCard = (AbstractCard) sc.obj;
                                else if ("RELIC".equals(sc.type)) addRelics.add(((StoreRelic) sc.obj).relic.relicId);
                                else if ("POTION".equals(sc.type)) addPotions.add(((StorePotion) sc.obj).potion.ID);
                            }
                            bFrames.add(UnifiedEncoder.encodeLiveHypotheticalShopLeave(
                                p, Math.max(0, currentGold - spend), addCards, purgeCard, addRelics, addPotions));
                        }
                        UnifiedInference.BatchResult br = uniShop.inferBatch(bFrames);
                        if (br != null && br.values != null && br.values.length == bundles.size()) {
                            // Wave 3B-1: KL-anchored Shop Knapsack score = V_post(bundle) + beta * (log pi(first) - log pi(LEAVE))
                            float maxL = -1e9f;
                            for (int i = 0; i < nShop; i++) {
                                if (uFrame.candMask[i] > 0.5f && uRes.logits[i] > maxL) maxL = uRes.logits[i];
                            }
                            double sumExp = 0.0;
                            for (int i = 0; i < nShop; i++) {
                                if (uFrame.candMask[i] > 0.5f) sumExp += Math.exp(uRes.logits[i] - maxL);
                            }
                            float logZ = maxL + (float) Math.log(Math.max(1e-12, sumExp));
                            float logPiLeave = uRes.logits[leaveSlot] - logZ;

                            int bestB = 0;
                            float bestScore = br.values[0];
                            for (int bi = 1; bi < bundles.size(); bi++) {
                                int firstIdx = bundles.get(bi)[0];
                                float logPiFirst = uRes.logits[firstIdx] - logZ;
                                float klScore = br.values[bi] + SHOP_KL_BETA * (logPiFirst - logPiLeave);
                                if (klScore > bestScore) {
                                    bestScore = klScore;
                                    bestB = bi;
                                }
                            }
                            float baseV = br.values[0];
                            int bestFirstItem = bestB > 0 ? bundles.get(bestB)[0] : -1;
                            float bestGain = bestB > 0 ? Math.max(1e-4f, bestScore - baseV) : 0.0f;
                            for (int i = 0; i < nShop; i++) {
                                ShopCandidate sc = items.get(i);
                                float dVal = "LEAVE".equals(sc.type) ? 0.0f : (i == bestFirstItem ? bestGain : -1.0f);
                                candidates.add(new ShopCandidate(sc.type, sc.obj, sc.price, dVal));
                            }
                            usedBeam = true;
                        }
                    }
                }
                if (!usedBeam) {
                    for (int i = 0; i < nShop; i++) {
                        ShopCandidate sc = items.get(i);
                        float dVal = "LEAVE".equals(sc.type) ? 0.0f : (uRes.logits[i] - vLeave);
                        candidates.add(new ShopCandidate(sc.type, sc.obj, sc.price, dVal));
                    }
                }
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] Unified Shop scoring failed: " + e.getMessage());
                candidates.clear();
                candidates.add(new ShopCandidate("LEAVE", null, 0, 0.0f));
            }
        } else if (macroModel != null && macroModel.isReady()) {
            float[] globalObs = MacroEncoder.encodeGlobalObs(p);
            float vLeave = 0.0f;
            try {
                float[] leaveDesc = MacroEncoder.encodeShopCandidate(4, null, 0, true);
                vLeave = macroModel.score(MacroEncoder.buildInputVector(globalObs, leaveDesc));
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] Shop LEAVE score failed: " + e.getMessage());
            }

            candidates.add(new ShopCandidate("LEAVE", null, 0, 0.0f));

            ArrayList<AbstractCard> allShopCards = new ArrayList<>();
            if (AbstractDungeon.shopScreen.coloredCards != null) allShopCards.addAll(AbstractDungeon.shopScreen.coloredCards);
            if (AbstractDungeon.shopScreen.colorlessCards != null) allShopCards.addAll(AbstractDungeon.shopScreen.colorlessCards);

            for (AbstractCard c : allShopCards) {
                if (c != null && c.price <= currentGold && c.price > 0 && c.price < 9000) {
                    try {
                        float[] cDesc = MacroEncoder.encodeShopCandidate(0, c, c.price, false);
                        float s = macroModel.score(MacroEncoder.buildInputVector(globalObs, cDesc));
                        candidates.add(new ShopCandidate("CARD", c, c.price, s - vLeave));
                    } catch (Exception e) {
                        System.err.println("[STS-AI][WARN] Shop card scoring failed (" + c.cardID + "): " + e.getMessage());
                    }
                }
            }

            try {
                Field relicsField = ShopScreen.class.getDeclaredField("relics");
                relicsField.setAccessible(true);
                ArrayList<StoreRelic> relics = (ArrayList<StoreRelic>) relicsField.get(AbstractDungeon.shopScreen);
                if (relics != null) {
                    for (StoreRelic r : relics) {
                        if (r != null && !r.isPurchased && r.price <= currentGold && r.price > 0 && r.relic != null) {
                            try {
                                float[] rDesc = MacroEncoder.encodeShopCandidate(1, null, r.relic.relicId, null, r.price, false);
                                float s = macroModel.score(MacroEncoder.buildInputVector(globalObs, rDesc));
                                candidates.add(new ShopCandidate("RELIC", r, r.price, s - vLeave));
                            } catch (Exception e) {
                                System.err.println("[STS-AI][WARN] Shop relic scoring failed (" + r.relic.relicId + "): " + e.getMessage());
                            }
                        }
                    }
                }
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] ShopScreen.relics reflection failed: " + e.getMessage());
            }

            boolean hasEmptySlot = false;
            if (p.potions != null && !p.hasRelic("Sozu")) {
                for (AbstractPotion pot : p.potions) {
                    if (pot instanceof PotionSlot) {
                        hasEmptySlot = true;
                        break;
                    }
                }
            }

            if (hasEmptySlot) {
                try {
                    Field potionsField = ShopScreen.class.getDeclaredField("potions");
                    potionsField.setAccessible(true);
                    ArrayList<StorePotion> potions = (ArrayList<StorePotion>) potionsField.get(AbstractDungeon.shopScreen);
                    if (potions != null) {
                        for (StorePotion pot : potions) {
                            if (pot != null && !pot.isPurchased && pot.price <= currentGold && pot.price > 0 && pot.potion != null) {
                                try {
                                    float[] pDesc = MacroEncoder.encodeShopCandidate(2, null, null, pot.potion.ID, pot.price, false);
                                    float s = macroModel.score(MacroEncoder.buildInputVector(globalObs, pDesc));
                                    candidates.add(new ShopCandidate("POTION", pot, pot.price, s - vLeave));
                                } catch (Exception e) {
                                    System.err.println("[STS-AI][WARN] Shop potion scoring failed (" + pot.potion.ID + "): " + e.getMessage());
                                }
                            }
                        }
                    }
                } catch (Exception e) {
                    System.err.println("[STS-AI][WARN] ShopScreen.potions reflection failed: " + e.getMessage());
                }
            }

            if (AbstractDungeon.shopScreen.purgeAvailable && ShopScreen.actualPurgeCost <= currentGold
                && p.masterDeck != null && p.masterDeck.getPurgeableCards() != null) {
                CardGroup shopPurgeGroup = CardGroup.getGroupWithoutBottledCards(p.masterDeck.getPurgeableCards());
                AbstractCard bestPurge = shopPurgeGroup != null ? selectBestPurgeCard(p, shopPurgeGroup.group) : null;
                if (bestPurge != null) {
                    try {
                        float[] purgeDesc = MacroEncoder.encodeShopCandidate(3, bestPurge, null, null, ShopScreen.actualPurgeCost, false);
                        float sPurge = macroModel.score(MacroEncoder.buildInputVector(globalObs, purgeDesc));
                        candidates.add(new ShopCandidate("PURGE", bestPurge, ShopScreen.actualPurgeCost, sPurge - vLeave));
                    } catch (Exception e) {
                        System.err.println("[STS-AI][WARN] Shop purge scoring failed: " + e.getMessage());
                    }
                }
            }
        } else {
            float vLeave = 0.0f;
            try {
                vLeave = model.predictValue(StateEncoder.encodeHypotheticalCardDraft(p, null));
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] Fallback shop leave value failed: " + e.getMessage());
            }

            candidates.add(new ShopCandidate("LEAVE", null, 0, 0.0f));

            ArrayList<AbstractCard> allShopCards = new ArrayList<>();
            if (AbstractDungeon.shopScreen.coloredCards != null) allShopCards.addAll(AbstractDungeon.shopScreen.coloredCards);
            if (AbstractDungeon.shopScreen.colorlessCards != null) allShopCards.addAll(AbstractDungeon.shopScreen.colorlessCards);

            for (AbstractCard c : allShopCards) {
                if (c != null && c.price <= currentGold && c.price > 0 && c.price < 9000) {
                    try {
                        float vCard = model.predictValue(StateEncoder.encodeHypotheticalCardDraft(p, c));
                        candidates.add(new ShopCandidate("CARD", c, c.price, vCard - vLeave));
                    } catch (Exception e) {
                        System.err.println("[STS-AI][WARN] Fallback shop card scoring failed (" + c.cardID + "): " + e.getMessage());
                    }
                }
            }

            try {
                Field relicsField = ShopScreen.class.getDeclaredField("relics");
                relicsField.setAccessible(true);
                ArrayList<StoreRelic> relics = (ArrayList<StoreRelic>) relicsField.get(AbstractDungeon.shopScreen);
                if (relics != null) {
                    for (StoreRelic r : relics) {
                        if (r != null && !r.isPurchased && r.price <= currentGold && r.price > 0 && r.relic != null) {
                            float delta = 0.04f;
                            try {
                                float vRelic = model.predictValue(StateEncoder.encodeHypotheticalRelic(p, r.relic));
                                delta = vRelic - vLeave;
                            } catch (Exception e) {
                                System.err.println("[STS-AI][WARN] Fallback shop relic scoring failed: " + e.getMessage());
                            }
                            if (delta > 0.0f) {
                                candidates.add(new ShopCandidate("RELIC", r, r.price, delta));
                            }
                        }
                    }
                }
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] Fallback ShopScreen.relics reflection failed: " + e.getMessage());
            }

            boolean hasEmptySlot = false;
            if (p.potions != null && !p.hasRelic("Sozu")) {
                for (AbstractPotion pot : p.potions) {
                    if (pot instanceof PotionSlot) {
                        hasEmptySlot = true;
                        break;
                    }
                }
            }

            if (hasEmptySlot) {
                try {
                    Field potionsField = ShopScreen.class.getDeclaredField("potions");
                    potionsField.setAccessible(true);
                    ArrayList<StorePotion> potions = (ArrayList<StorePotion>) potionsField.get(AbstractDungeon.shopScreen);
                    if (potions != null) {
                        for (StorePotion pot : potions) {
                            if (pot != null && !pot.isPurchased && pot.price <= currentGold && pot.price > 0 && pot.potion != null) {
                                candidates.add(new ShopCandidate("POTION", pot, pot.price, 0.05f));
                            }
                        }
                    }
                } catch (Exception e) {
                    System.err.println("[STS-AI][WARN] Fallback ShopScreen.potions reflection failed: " + e.getMessage());
                }
            }

            if (AbstractDungeon.shopScreen.purgeAvailable && ShopScreen.actualPurgeCost <= currentGold
                && p.masterDeck != null && p.masterDeck.getPurgeableCards() != null) {
                CardGroup shopPurgeGroup = CardGroup.getGroupWithoutBottledCards(p.masterDeck.getPurgeableCards());
                AbstractCard bestPurge = shopPurgeGroup != null ? selectBestPurgeCard(p, shopPurgeGroup.group) : null;
                if (bestPurge != null) {
                    candidates.add(new ShopCandidate("PURGE", bestPurge, ShopScreen.actualPurgeCost, 1.0f));
                }
            }
        }

        ShopCandidate best = candidates.get(0);
        for (ShopCandidate cand : candidates) {
            if (cand.deltaV > best.deltaV) {
                best = cand;
            }
        }

        System.out.println(String.format("[STS-AI] Shop Neural Decision: Picked [%s] (Delta V: +%.4f, Cost: %d gold, Gold Left: %d)",
            best.type, best.deltaV, best.price, currentGold));

        if ("LEAVE".equals(best.type) || best.deltaV <= 0.0f) {
            AbstractDungeon.closeCurrentScreen();
            if (AbstractDungeon.dungeonMapScreen != null) {
                AbstractDungeon.dungeonMapScreen.open(false);
            }
            handleMapNavigation(macroModel, model, bridge);
            bridge.setDefaultCooldown();
            return;
        } else if ("RELIC".equals(best.type)) {
            ((StoreRelic) best.obj).purchaseRelic();
            bridge.setDefaultCooldown();
            return;
        } else if ("CARD".equals(best.type)) {
            AbstractCard c = (AbstractCard) best.obj;
            boolean nativePurchased = false;
            try {
                Method purchaseMethod = ShopScreen.class.getDeclaredMethod("purchaseCard", AbstractCard.class);
                purchaseMethod.setAccessible(true);
                purchaseMethod.invoke(AbstractDungeon.shopScreen, c);
                nativePurchased = true;
            } catch (Exception e) {
                System.err.println("[STS-AI][WARN] ShopScreen.purchaseCard reflection failed (" + e.getMessage() + "), applying direct fallback.");
            }
            if (!nativePurchased) {
                int price = c.price;
                p.loseGold(price);
                if (AbstractDungeon.shopScreen.coloredCards != null) {
                    AbstractDungeon.shopScreen.coloredCards.remove(c);
                }
                if (AbstractDungeon.shopScreen.colorlessCards != null) {
                    AbstractDungeon.shopScreen.colorlessCards.remove(c);
                }
                try {
                    CardCrawlGame.metricData.addShopPurchaseData(c.getMetricID());
                } catch (Exception me) {
                    System.err.println("[STS-AI][WARN] Shop card metricData update failed: " + me.getMessage());
                }
                if (p.masterDeck != null) {
                    p.masterDeck.addToTop(c);
                }
                if (p.relics != null) {
                    for (AbstractRelic r : p.relics) {
                        if (r != null) {
                            r.onObtainCard(c);
                            r.onMasterDeckChange();
                        }
                    }
                }
            }
            c.price = 9999;
            bridge.setDefaultCooldown();
            return;
        } else if ("POTION".equals(best.type)) {
            ((StorePotion) best.obj).purchasePotion();
            autoManageOutOfCombatPotions(p, false);
            bridge.setDefaultCooldown();
            return;
        } else if ("PURGE".equals(best.type)) {
            AbstractDungeon.previousScreen = AbstractDungeon.CurrentScreen.SHOP;
            AbstractDungeon.gridSelectScreen.open(
                CardGroup.getGroupWithoutBottledCards(AbstractDungeon.player.masterDeck.getPurgeableCards()),
                1, "Choose a card to remove.", false, false, false, true);
            bridge.setDefaultCooldown();
            return;
        }

        if (AbstractDungeon.dungeonMapScreen != null) {
            AbstractDungeon.dungeonMapScreen.open(false);
        }
        bridge.setDefaultCooldown();
    }

    /**
     * Epoch 12 Wave 2C: Mirror Rust `Player::auto_drink_out_of_combat_fruit_juice` &
     * `Player::try_make_room_with_blood_potion` so FruitJuice never becomes a permanent dead slot
     * and full belts with missing HP >= 20% Max HP drink BloodPotion before skipping a new potion.
     */
    public static boolean autoManageOutOfCombatPotions(AbstractPlayer p, boolean incomingPotionPending) {
        if (p == null || p.potions == null || p.potions.isEmpty()) return false;
        try {
            AbstractRoom room = AbstractDungeon.getCurrRoom();
            if (room != null && room.phase == AbstractRoom.RoomPhase.COMBAT) {
                return false;
            }
            if (room != null && room.event instanceof com.megacrit.cardcrawl.events.shrines.WeMeetAgain) {
                return false;
            }
        } catch (Throwable ignored) {}

        boolean acted = false;
        // 1. Always auto-drink FruitJuice out of combat (free +5/+10 Max HP & frees slot immediately).
        for (int slot = 0; slot < p.potions.size(); slot++) {
            AbstractPotion pot = p.potions.get(slot);
            if (pot instanceof com.megacrit.cardcrawl.potions.FruitJuice && pot.canUse()) {
                try {
                    pot.use(null);
                    if (p.relics != null) {
                        for (AbstractRelic r : p.relics) {
                            if (r != null) r.onUsePotion();
                        }
                    }
                    if (p.potions.get(slot) == pot) {
                        p.potions.set(slot, new PotionSlot(slot));
                    }
                    try {
                        if (CardCrawlGame.metricData != null && CardCrawlGame.metricData.potions_floor_usage != null) {
                            CardCrawlGame.metricData.potions_floor_usage.add(AbstractDungeon.floorNum);
                        }
                    } catch (Throwable ignored) {}
                    System.out.println("[STS-AI] Auto-drank FruitJuice out-of-combat (slot " + slot + ").");
                    acted = true;
                } catch (Throwable e) {
                    System.err.println("[STS-AI][WARN] Auto-drink FruitJuice failed: " + e.getMessage());
                }
            }
        }

        // 2. Before claiming an incoming potion, if belt is full and missing HP >= 20% Max HP (no Sozu / no Mark of the Bloom),
        //    auto-drink one BloodPotion to heal and free a belt slot.
        if (incomingPotionPending && !p.hasRelic("Sozu") && !p.hasRelic("Mark of the Bloom")) {
            boolean hasEmpty = false;
            for (AbstractPotion pot : p.potions) {
                if (pot instanceof PotionSlot) {
                    hasEmpty = true;
                    break;
                }
            }
            int missing = Math.max(0, p.maxHealth - p.currentHealth);
            if (!hasEmpty && missing * 5 >= Math.max(1, p.maxHealth)) {
                for (int slot = 0; slot < p.potions.size(); slot++) {
                    AbstractPotion pot = p.potions.get(slot);
                    if (pot instanceof com.megacrit.cardcrawl.potions.BloodPotion && pot.canUse()) {
                        try {
                            pot.use(null);
                            if (p.relics != null) {
                                for (AbstractRelic r : p.relics) {
                                    if (r != null) r.onUsePotion();
                                }
                            }
                            if (p.potions.get(slot) == pot) {
                                p.potions.set(slot, new PotionSlot(slot));
                            }
                            try {
                                if (CardCrawlGame.metricData != null && CardCrawlGame.metricData.potions_floor_usage != null) {
                                    CardCrawlGame.metricData.potions_floor_usage.add(AbstractDungeon.floorNum);
                                }
                            } catch (Throwable ignored) {}
                            System.out.println("[STS-AI] Auto-drank BloodPotion out-of-combat (slot " + slot + ", belt full & missing >= 20% HP).");
                            acted = true;
                            break;
                        } catch (Throwable e) {
                            System.err.println("[STS-AI][WARN] Auto-drink BloodPotion failed: " + e.getMessage());
                        }
                    }
                }
            }
        }
        return acted;
    }
}
