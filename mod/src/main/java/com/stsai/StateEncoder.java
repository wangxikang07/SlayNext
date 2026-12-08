package com.stsai;

import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.map.MapRoomNode;
import com.megacrit.cardcrawl.monsters.AbstractMonster;
import com.megacrit.cardcrawl.potions.AbstractPotion;
import com.megacrit.cardcrawl.potions.PotionSlot;
import com.megacrit.cardcrawl.powers.AbstractPower;
import com.megacrit.cardcrawl.relics.AbstractRelic;
import com.megacrit.cardcrawl.rooms.*;
import com.megacrit.cardcrawl.ui.panels.EnergyPanel;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * SlayNext 3.0 Entity-Level Transformer State Encoder (456-dim compact structured stream).
 * Perfectly aligned with Rust engine & Python EntityTransformer with ZERO feature drift.
 */
public class StateEncoder {

    public static final int OBS_DIM = 492;
    public static final int ACTION_DIM = 76;
    public static final int POTION_SLOTS = 5;
    public static final int MAX_HAND = 10;
    /** Macro deck window: first 20 master-deck cards (obs[96..256]). */
    public static final int MAX_DECK_WINDOW = 20;
    public static final int MAX_ENEMIES = 4;
    public static final int END_TURN_ACTION = 75;
    public static final int POTION_BASE = 50;

    private static final Map<String, Integer> CARD_ID_MAP = new HashMap<>();
    /** Rust CardId::Unknown slot — reserved for cards absent from the training enum.
     *  (368 = the real cards preceding Unknown in the Rust enum, incl. the
     *  fidelity13-appended Burning Pact; verified by
     *  tools/test_encoding_parity.py, do not hand-edit without re-running it.) */
    private static final int UNKNOWN_CARD_ID = 368;
    /** Rust enum contains two phantom entries never seen as real game cardIDs;
     *  they are kept as placeholders purely to preserve index parity. */
    private static final String[] PHANTOM_CARDS = {"UnderhandedStrike", "Bullseye"};

    static {
        String[] cards = {
            "Strike_R", "Defend_R", "Bash", "Cleave", "Iron Wave", "Pommel Strike", "Twin Strike", "Heavy Blade",
            "Body Slam", "Headbutt", "Thunderclap", "Clothesline", "Wild Strike", "Perfected Strike", "Clash", "Anger",
            "Havoc", "Sword Boomerang", "Shrug It Off", "True Grit", "Warcry", "Flex", "Armaments", "Uppercut",
            "Carnage", "Hemokinesis", "Pummel", "Dropkick", "Rampage", "Searing Blow", "Sever Soul", "Whirlwind",
            "Blood for Blood", "Spot Weakness", "Disarm", "Ghostly Armor", "Power Through", "Second Wind", "Entrench",
            "Flame Barrier", "Dual Wield", "Seeing Red", "Battle Trance", "Bloodletting", "Shockwave", "Intimidate",
            "Rage", "Infernal Blade", "Inflame", "Metallicize", "Combust", "Dark Embrace", "Evolve", "Feel No Pain",
            "Fire Breathing", "Rupture", "Bludgeon", "Feed", "Fiend Fire", "Immolate", "Reaper", "Impervious",
            "Offering", "Exhume", "Double Tap", "Limit Break", "Barricade", "Demon Form", "Corruption", "Juggernaut",
            "Brutality", "Berserk",
            "Strike_G", "Defend_G", "Neutralize", "Survivor", "Bane", "Dagger Spray", "Dagger Throw", "Flying Knee",
            "Poisoned Stab", "Quick Slash", "Slice", "Sneaky Strike", "Sucker Punch", "Acrobatics", "Backflip",
            "Cloak And Dagger", "Deadly Poison", "Deflect", "Dodge and Roll", "Outmaneuver", "Prepared", "Blade Dance",
            "All-Out Attack", "Backstab", "Choke", "Dash", "Endless Agony", "Eviscerate", "Finisher", "Flechettes",
            "Heel Hook", "Masterful Stab", "Predator", "Riddle with Holes", "Skewer", "UnderhandedStrike",
            "Blur", "Bouncing Flask",
            "Calculated Gamble", "Catalyst", "Crippling Poison", "Distraction", "Escape Plan", "Expertise", "Leg Sweep",
            "Reflex", "Setup", "Tactician", "Terror", "Piercing Wail", "Accuracy", "Caltrops", "Footwork", "Infinite Blades",
            "Noxious Fumes", "Well-Laid Plans", "A Thousand Cuts", "Die Die Die", "Glass Knife", "Grand Finale", "Unload",
            "Adrenaline", "Alchemize", "Bullet Time", "Burst", "Corpse Explosion", "Doppelganger", "Malaise", "Nightmare",
            "Phantasmal Killer", "Storm of Steel", "After Image", "Envenom", "Tools of the Trade", "Wraith Form",
            "Strike_B", "Defend_B", "Zap", "Dualcast", "Ball Lightning", "Barrage", "Beam Cell", "Cold Snap",
            "Compile Driver", "Claw", "Go for the Eyes", "Rebound", "Streamline", "Sweeping Beam", "Coolheaded",
            "Conserve Battery", "Hologram", "Leap", "Steam Barrier", "Turbo", "Stack", "Blizzard", "Bullseye", "Doom and Gloom",
            "FTL", "Genetic Algorithm", "Lock-On", "Melter", "Rip and Tear", "Scrape", "Sunder", "Aggregate",
            "Auto-Shields", "BootSequence", "Chaos", "Chill", "Consume", "Darkness", "Double Energy", "Equilibrium",
            "Force Field", "Fusion", "Glacier", "Overclock", "Recycle", "Reinforced Body", "Reprogram", "Skim",
            "Tempest", "White Noise", "Capacitor", "Defragment", "Heatsinks", "Hello World", "Loop", "Self Repair",
            "Static Discharge", "Storm", "All for One", "Core Surge", "Hyperbeam", "Meteor Strike", "Thunder Strike",
            "Amplify", "Fission", "Multi-Cast", "Rainbow", "Reboot", "Seek", "Biased Cognition", "Buffer",
            "Creative AI", "Echo Form", "Electrodynamics", "Machine Learning",
            "Strike_P", "Defend_P", "Eruption", "Vigilance", "Bowling Bash", "Consecrate", "Crush Joints", "Cut Through Fate",
            "Empty Fist", "Flurry of Blows", "Flying Sleeves", "Follow-Up", "Just Lucky", "Sash Whip", "Crescendo",
            "Empty Body", "Evaluate", "Halt", "Pressure Points", "Prostrate", "Protect", "Third Eye", "Tranquility",
            "Carve Reality", "Conclude", "Fear No Evil", "Reach Heaven", "Sands of Time", "Signature Move",
            "Talk to the Hand", "Tantrum", "Wallop", "Wave of the Hand", "Weave", "Wheel Kick", "Windmill Strike",
            "Collect", "Deceive Reality", "Empty Mind", "Foreign Influence", "Indignation", "Inner Peace", "Meditate",
            "Perseverance", "Pray", "Sanctity", "Simmering Fury", "Swivel", "Worship", "Wreath of Flame",
            "Battle Hymn", "Establishment", "Fasting", "Foresight", "Like Water", "Mental Fortress", "Nirvana", "Study",
            "Rushdown", "Recursion", "Brilliance", "Lesson Learned", "Ragnarok", "Alpha", "Blasphemy", "Conjure Blade",
            "Deus Ex Machina", "Judgement", "Omniscience", "Scrawl", "Vault", "Wish", "Deva Form", "Devotion",
            "Master Reality", "Spirit Shield",
            "Apparition", "Bite", "J.A.X.", "Ritual Dagger", "Sadistic Nature", "Panache", "Mind Blast", "Dark Shackles",
            "Deep Breath", "Discovery", "Dramatic Entrance", "Enlightenment", "Finesse", "Flash of Steel", "Forethought",
            "Good Instincts", "Impatience", "Jack of All Trades", "Madness", "Panic Button", "Purity", "Swift Strike",
            "Trip", "Blind", "Bandage Up", "Apotheosis", "Chrysalis", "Hand of Greed", "Magnetism", "Master of Strategy",
            "Mayhem", "Metamorphosis", "Panacea", "Secret Technique", "Secret Weapon", "The Bomb", "Thinking Ahead",
            "Transmutation", "Violence", "Shiv", "Smite", "Safety", "Insight", "Miracle", "Beta", "Omega", "Expunger",
            "Through Violence", "Dazed", "Wound", "Burn", "Slimed", "Void", "Ascender's Bane", "Clumsy", "Curse of the Bell",
            "Decay", "Doubt", "Injury", "Necronomicurse", "Normality", "Pain", "Parasite", "Pride", "Regret", "Shame", "Writhe",
            // Fidelity Aug 2026: appended to mirror the Rust CardId enum tail.
            "Reckless Charge", "Sentinel",
            // fidelity13 parity: Burning Pact appended to mirror the Rust enum.
            "Burning Pact"
        };
        for (int i = 0; i < cards.length; i++) {
            CARD_ID_MAP.put(normCardKey(cards[i]), i);
        }
        if (CARD_ID_MAP.containsKey("apparition")) {
            CARD_ID_MAP.put("ghostly", CARD_ID_MAP.get("apparition"));
        }
    }

    // =========================================================================
    // 1. COMBAT OBSERVATION ENCODING (456-dim)
    // =========================================================================
    public static float[] encode(AbstractPlayer player) {
        float[] obs = new float[OBS_DIM];

        // 1. Global Features (0..31)
        // NOTE: deck stats gold dim is aligned with the training engine, which always
        // encodes gold as 0 for in-combat observations. Passing live gold here would
        // inject a feature value never seen during training (feature drift).
        obs[0] = (float) player.currentHealth / Math.max(1, player.maxHealth);
        obs[1] = (float) EnergyPanel.getCurrentEnergy() / 5.0f;
        obs[2] = (float) player.currentBlock / 100.0f;
        obs[3] = getPowerAmount(player, "Strength") / 20.0f;
        obs[4] = getPowerAmount(player, "Dexterity") / 20.0f;
        obs[5] = getPowerAmount(player, "Vulnerable") / 5.0f;
        obs[6] = getPowerAmount(player, "Weakened") / 5.0f;
        obs[7] = getPowerAmount(player, "Frail") / 5.0f;
        obs[8] = player.hasPower("Barricade") ? 1.0f : 0.0f;
        obs[9] = getPowerAmount(player, "Demon Form") / 5.0f;
        obs[10] = getPowerAmount(player, "Feel No Pain") / 5.0f;
        obs[11] = getPowerAmount(player, "Dark Embrace") / 3.0f;
        obs[12] = player.hasPower("Corruption") ? 1.0f : 0.0f;
        // B2 parity fix: the real game applies the player-side Intangible power
        // under the ID "IntangiblePlayer" (Apparition, Wraith Form, Ghost in a
        // Jar, Incense Burner — see decompiled powers/IntangiblePlayerPower.java);
        // the bare "Intangible" ID belongs to monsters. The Rust engine sets
        // player.intangible from exactly those player sources, so training obs
        // lights obs[13] whenever either ID is present. Read both and take the
        // max — the two IDs are the same power and never stack on the player.
        float intangible = Math.max(getPowerAmount(player, "Intangible"),
                                    getPowerAmount(player, "IntangiblePlayer"));
        obs[13] = intangible / 3.0f;
        obs[14] = getPowerAmount(player, "Focus") / 10.0f;
        // fidelity7 parity fix: obs[15]/obs[16] must mirror the training encoder
        // (lightning-orb COUNT / frost-orb COUNT), not the combined orb count.
        int lightningOrbs = 0;
        int frostOrbs = 0;
        if (player.orbs != null) {
            for (com.megacrit.cardcrawl.orbs.AbstractOrb o : player.orbs) {
                if (o instanceof com.megacrit.cardcrawl.orbs.Lightning) lightningOrbs++;
                else if (o instanceof com.megacrit.cardcrawl.orbs.Frost) frostOrbs++;
            }
        }
        obs[15] = (float) lightningOrbs / 5.0f;
        obs[16] = (float) frostOrbs / 5.0f;
        obs[17] = getPowerAmount(player, "Mantra") / 10.0f;
        obs[18] = getStanceValue(player);

        // Potions (19..23 reserved for 5 slots)
        if (player.potions != null) {
            for (int slot = 0; slot < Math.min(5, player.potions.size()); slot++) {
                obs[19 + slot] = encodePotionVal(player.potions.get(slot));
            }
        }

        // Opportunity Cost (24..25)
        boolean isHardOrBoss = false;
        float floorsToBoss = 0.0f;
        try {
            if (AbstractDungeon.getCurrRoom() != null) {
                isHardOrBoss = (AbstractDungeon.getCurrRoom() instanceof MonsterRoomElite) ||
                               (AbstractDungeon.getCurrRoom() instanceof MonsterRoomBoss);
            }
            if (!isHardOrBoss && AbstractDungeon.getMonsters() != null && AbstractDungeon.getMonsters().monsters != null) {
                for (AbstractMonster m : AbstractDungeon.getMonsters().monsters) {
                    if (m != null && !m.isDeadOrEscaped() && (m.type == AbstractMonster.EnemyType.ELITE || m.type == AbstractMonster.EnemyType.BOSS)) {
                        isHardOrBoss = true;
                        break;
                    }
                }
            }
            int act = Math.max(1, AbstractDungeon.actNum);
            int floor = AbstractDungeon.floorNum;
            int actBossFloor = act == 1 ? 16 : (act == 2 ? 33 : (act == 3 ? 50 : 56));
            floorsToBoss = Math.max(0.0f, Math.min(1.0f, (float)(actBossFloor - floor) / 16.0f));
        } catch (Exception ignored) {}
        obs[24] = isHardOrBoss ? 1.0f : 0.0f;
        obs[25] = floorsToBoss;

        // Core player defensive/status counters (26..31)
        obs[26] = clampFloat(getPowerAmount(player, "Artifact") / 5.0f, 0.0f, 2.0f);
        obs[27] = clampFloat(getPowerAmount(player, "Buffer") / 3.0f, 0.0f, 2.0f);
        obs[28] = clampFloat(getPowerAmount(player, "Thorns") / 10.0f, 0.0f, 2.0f);
        obs[29] = clampFloat(getPowerAmount(player, "Metallicize") / 10.0f, 0.0f, 2.0f);
        obs[30] = clampFloat(getPowerAmount(player, "Plated Armor") / 10.0f, 0.0f, 2.0f);
        obs[31] = player.hasPower("Entangled") ? 1.0f : 0.0f;

        // Relics (32..63)
        fillRelics(obs, player.relics);

        // Global Deck Stats (64..95) — active cycle (draw+hand+discard) ONLY; excludes exhaustPile
        List<AbstractCard> activeDeck = new ArrayList<>();
        if (player.drawPile != null) activeDeck.addAll(player.drawPile.group);
        if (player.hand != null) activeDeck.addAll(player.hand.group);
        if (player.discardPile != null) activeDeck.addAll(player.discardPile.group);
        fillDeckStats(obs, activeDeck, player.maxHealth, 0, player.relics != null ? player.relics.size() : 0);

        // 2. Hand Card Tokens (96..175: 10 cards x 8 floats)
        List<AbstractCard> hand = player.hand != null ? player.hand.group : null;
        if (hand != null) {
            int handOffset = 96;
            for (int i = 0; i < MAX_HAND; i++) {
                if (i < hand.size()) {
                    AbstractCard c = hand.get(i);
                    int cardId = getCardId(c.cardID);
                    obs[handOffset] = (float) cardId / 367.0f;
                    obs[handOffset + 1] = Math.max(0, c.costForTurn) / 5.0f;
                    obs[handOffset + 2] = c.upgraded ? 1.0f : 0.0f;
                    obs[handOffset + 3] = (c.type == AbstractCard.CardType.ATTACK) ? 1.0f : 0.0f;
                    obs[handOffset + 4] = (c.type == AbstractCard.CardType.SKILL) ? 1.0f : 0.0f;
                    obs[handOffset + 5] = (c.type == AbstractCard.CardType.POWER) ? 1.0f : 0.0f;
                    obs[handOffset + 6] = (c.type == AbstractCard.CardType.CURSE || c.type == AbstractCard.CardType.STATUS) ? 1.0f : 0.0f;
                    obs[handOffset + 7] = 1.0f; // Valid card flag
                }
                handOffset += 8;
            }
        }

        // 3. Monster Entity Tokens (256..455: 4 monsters x 50 floats)
        // Region 176..255 (card slots 10..19) stays zero in battle: the hand never
        // exceeds 10 cards; those slots carry the deck window in macro observations.
        // Runic Dome parity (fidelity Aug 2026): the real game hides enemy intents
        // under Runic Dome; the training encoder zeroes the intent features too,
        // so deployment must do the same.
        boolean hideIntents = player.hasRelic("Runic Dome");
        List<AbstractMonster> living = getLivingMonsters();
        int monsterOffset = 256;
        float incoming = 0.0f; // fidelity11: summed threat for obs[456..460]
        float vulnStacks = getPowerAmount(player, "Vulnerable");
        boolean isSurrounded = player.hasPower("Surrounded") && living.size() > 1;
        for (int i = 0; i < MAX_ENEMIES; i++) {
            if (i < living.size()) {
                AbstractMonster m = living.get(i);
                obs[488 + i] = clampFloat((float) (Math.log1p(Math.max(0, m.currentHealth)) / 7.0), 0.0f, 1.5f);
                obs[monsterOffset] = (float) getMonsterId(m) / 64.0f;
                obs[monsterOffset + 1] = 1.0f; // Alive flag
                encodeMonsterBuffs(obs, monsterOffset + 2, m);

                int hits = 0;
                // Training-side semantics: intent damage = base damage + monster Strength
                // In Surrounded combat (Spire Shield & Spear): if monster is behind player, +50% backstab!
                int baseDmg = m.getIntentBaseDmg();
                int intentDmg = baseDmg >= 0 ? Math.max(0, baseDmg + (int) getPowerAmount(m, "Strength")) : 0;
                if (isSurrounded && intentDmg > 0) {
                    boolean isBehind = (m.drawX < player.drawX && !player.flipHorizontal) || (m.drawX > player.drawX && player.flipHorizontal);
                    if (isBehind) {
                        intentDmg = intentDmg + intentDmg / 2;
                    }
                }
                if (intentDmg > 0) {
                    hits = 1;
                    try {
                        Field fMulti = AbstractMonster.class.getDeclaredField("isMultiDmg");
                        fMulti.setAccessible(true);
                        if (fMulti.getBoolean(m)) {
                            Field fAmt = AbstractMonster.class.getDeclaredField("intentMultiAmt");
                            fAmt.setAccessible(true);
                            hits = Math.max(1, fAmt.getInt(m));
                        }
                    } catch (Exception ignored) {}
                }

                obs[monsterOffset + 42] = (float) m.currentHealth / Math.max(1, m.maxHealth);
                obs[monsterOffset + 43] = (float) m.currentBlock / 50.0f;
                if (!hideIntents) {
                    obs[monsterOffset + 44] = (float) intentDmg / 50.0f;
                    obs[monsterOffset + 45] = (float) hits / 5.0f;
                    obs[monsterOffset + 46] = hits > 1 ? 1.0f : 0.0f;
                    obs[monsterOffset + 47] = (intentDmg > 0) ? 1.0f : 0.0f;
                    // fidelity16: DEFEND_BUFF (TheCollector, JawWorm bellow, BronzeAutomaton boost)
                    // is classified as a buff intent across game and sim.
                    obs[monsterOffset + 48] = (m.intent == AbstractMonster.Intent.BUFF || m.intent == AbstractMonster.Intent.ATTACK_BUFF || m.intent == AbstractMonster.Intent.DEFEND_BUFF) ? 1.0f : 0.0f;
                    // fidelity12 parity census: 35 real STRONG_DEBUFF intents (boss
                    // moves like Hexaghost Tackle/Time Eater) read as no-debuff
                    // because this variant was missing. The Rust sim collapses
                    // those moves to plain Debuff, so flagging STRONG_DEBUFF here
                    // restores deployment<->training parity.
                    // fidelity17: DEFEND_DEBUFF (Time Eater Ripple, Spheric Guardian, Chosen)
                    // is classified as a debuff intent across game and sim.
                    obs[monsterOffset + 49] = (m.intent == AbstractMonster.Intent.DEBUFF || m.intent == AbstractMonster.Intent.ATTACK_DEBUFF || m.intent == AbstractMonster.Intent.STRONG_DEBUFF || m.intent == AbstractMonster.Intent.DEFEND_DEBUFF) ? 1.0f : 0.0f;
                    // fidelity11 defensive aggregate: same semantics as Rust
                    // encode_state (weak x0.75, vulnerable x1.5, per-hit sum).
                    // Hexaghost's ATTACK_BUFF Strengthen turn has baseDmg<0 so
                    // intentDmg==0 and it contributes nothing — matching Rust's
                    // explicit skip.
                    if (intentDmg > 0) {
                        float hit = intentDmg;
                        if (getPowerAmount(m, "Weakened") > 0) hit *= 0.75f;
                        if (vulnStacks > 0.0f) hit *= 1.5f;
                        incoming += hit * Math.max(1, hits);
                    }
                }
                // else: obs[44..50] remain 0.0 (intent hidden)
            }
            monsterOffset += 50;
        }

        // 4. fidelity11 explicit defensive features (456..460) — mirrors Rust
        // encode_state slot-for-slot (incoming/maxHp, net lethal/maxHp, lethal
        // flag, block coverage). Under Runic Dome intents are hidden -> all zero.
        if (!hideIntents) {
            float unblocked = Math.max(0.0f, incoming - player.currentBlock);
            float maxHp = Math.max(1, player.maxHealth);
            obs[456] = Math.min(2.0f, incoming / maxHp);
            obs[457] = Math.min(2.0f, unblocked / maxHp);
            obs[458] = (incoming > 0.0f && unblocked >= player.currentHealth) ? 1.0f : 0.0f;
            obs[459] = incoming > 0.0f ? Math.min(1.5f, player.currentBlock / incoming) : 0.0f;
        }

        // 5. Epoch 6 Separated Pile Features (460..475)
        int[] dCounts = countPileStats(player.drawPile != null ? player.drawPile.group : null);
        int[] hCounts = countPileStats(player.hand != null ? player.hand.group : null);
        int[] disCounts = countPileStats(player.discardPile != null ? player.discardPile.group : null);
        int[] exCounts = countPileStats(player.exhaustPile != null ? player.exhaustPile.group : null);
        obs[460] = (float) dCounts[0] / 40.0f;
        obs[461] = (float) dCounts[1] / 20.0f;
        obs[462] = (float) dCounts[2] / 20.0f;
        obs[463] = (float) dCounts[3] / 10.0f;
        obs[464] = (float) dCounts[4] / 10.0f;
        obs[465] = (float) disCounts[0] / 40.0f;
        obs[466] = (float) disCounts[1] / 20.0f;
        obs[467] = (float) disCounts[2] / 20.0f;
        obs[468] = (float) disCounts[4] / 10.0f;
        obs[469] = (float) exCounts[0] / 20.0f;
        obs[470] = (float) (exCounts[2] + exCounts[3]) / 15.0f;
        obs[471] = (float) exCounts[4] / 10.0f;
        obs[472] = (float) hCounts[0] / 10.0f;
        obs[473] = (float) hCounts[4] / 10.0f;
        obs[474] = (dCounts[0] <= 5) ? 1.0f : 0.0f;
        obs[475] = (float) (dCounts[0] + hCounts[0] + disCounts[0]) / 40.0f;

        // 6. Epoch 6 Extended Player Combat Counters (476..487)
        int cardsPlayed = (AbstractDungeon.actionManager != null && AbstractDungeon.actionManager.cardsPlayedThisTurn != null)
            ? AbstractDungeon.actionManager.cardsPlayedThisTurn.size() : 0;
        obs[476] = clampFloat((float) cardsPlayed / 12.0f, 0.0f, 2.0f);
        AbstractRelic penNib = player.getRelic("Pen Nib");
        if (penNib != null) {
            obs[477] = (player.hasPower("Pen Nib") || penNib.counter == 9)
                ? 1.0f : clampFloat((float) Math.max(0, penNib.counter) / 9.0f, 0.0f, 1.0f);
        }
        AbstractRelic incense = player.getRelic("Incense Burner");
        if (incense != null && incense.counter >= 0) {
            obs[478] = clampFloat((float) (incense.counter % 6) / 5.0f, 0.0f, 1.0f);
        }
        obs[479] = clampFloat(getPowerAmount(player, "Flame Barrier") / 10.0f, 0.0f, 2.0f);
        obs[480] = clampFloat(getPowerAmount(player, "Juggernaut") / 10.0f, 0.0f, 2.0f);
        obs[481] = clampFloat(getPowerAmount(player, "Combust") / 5.0f, 0.0f, 2.0f);
        obs[482] = clampFloat(getPowerAmount(player, "Brutality") / 3.0f, 0.0f, 2.0f);
        obs[483] = clampFloat(getPowerAmount(player, "Evolve") / 3.0f, 0.0f, 2.0f);
        obs[484] = clampFloat(getPowerAmount(player, "Fire Breathing") / 10.0f, 0.0f, 2.0f);
        obs[485] = clampFloat(getPowerAmount(player, "Double Tap") / 3.0f, 0.0f, 2.0f);
        obs[486] = clampFloat(getPowerAmount(player, "Rage") / 10.0f, 0.0f, 2.0f);
        obs[487] = player.hasPower("No Draw") ? 1.0f : 0.0f;

        return obs;
    }

    private static float clampFloat(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }

    private static int[] countPileStats(List<AbstractCard> cards) {
        int[] out = new int[5]; // [total, attacks, skills, powers, curses_or_status]
        if (cards == null) return out;
        out[0] = cards.size();
        for (AbstractCard c : cards) {
            if (c == null) continue;
            if (c.type == AbstractCard.CardType.ATTACK) out[1]++;
            else if (c.type == AbstractCard.CardType.SKILL) out[2]++;
            else if (c.type == AbstractCard.CardType.POWER) out[3]++;
            else if (c.type == AbstractCard.CardType.CURSE || c.type == AbstractCard.CardType.STATUS) out[4]++;
        }
        return out;
    }

    public static List<AbstractMonster> getLivingMonsters() {
        List<AbstractMonster> list = new ArrayList<>();
        if (AbstractDungeon.getMonsters() != null) {
            for (AbstractMonster m : AbstractDungeon.getMonsters().monsters) {
                if (m != null && !m.isDeadOrEscaped()) {
                    list.add(m);
                }
            }
        }
        return list;
    }

    // =========================================================================
    // fidelity13 telemetry helpers (prediction-vs-actual, charter §6)
    // =========================================================================

    /** Base intent damage (Strength NOT folded; -1/undefined -> 0). */
    public static int intentBaseDmg(AbstractMonster m) {
        int base = m.getIntentBaseDmg();
        return base >= 0 ? base : 0;
    }

    /** Multi-hit count of the current intent (reflection, mirrors encode()). */
    public static int intentHits(AbstractMonster m) {
        if (intentBaseDmg(m) <= 0) return 0;
        int hits = 1;
        try {
            java.lang.reflect.Field fMulti = AbstractMonster.class.getDeclaredField("isMultiDmg");
            fMulti.setAccessible(true);
            if (fMulti.getBoolean(m)) {
                java.lang.reflect.Field fAmt = AbstractMonster.class.getDeclaredField("intentMultiAmt");
                fAmt.setAccessible(true);
                hits = Math.max(1, fAmt.getInt(m));
            }
        } catch (Exception ignored) {}
        return hits;
    }

    /** Total incoming damage this enemy turn — SAME semantics as the obs[456]
     * aggregate (Strength folded, weak x0.75, player-vulnerable x1.5,
     * per-hit sum, Hexaghost-Strengthen skipped via baseDmg<0). This is the
     * model's prediction that telemetry checks against the real outcome. */
    public static float estimateIncomingDamage(AbstractPlayer player) {
        float incoming = 0.0f;
        float vulnStacks = getPowerAmount(player, "Vulnerable");
        for (AbstractMonster m : getLivingMonsters()) {
            int baseDmg = m.getIntentBaseDmg();
            int dmg = baseDmg >= 0 ? Math.max(0, baseDmg + (int) getPowerAmount(m, "Strength")) : 0;
            if (dmg > 0) {
                float hit = dmg;
                if (getPowerAmount(m, "Weakened") > 0) hit *= 0.75f;
                if (vulnStacks > 0.0f) hit *= 1.5f;
                incoming += hit * Math.max(1, intentHits(m));
            }
        }
        return incoming;
    }

    // =========================================================================
    // 2. MACRO VIRTUAL OBSERVATIONS
    // =========================================================================

    public static float[] encodeHypotheticalCampfire(AbstractPlayer player, boolean isRest) {
        float[] obs = new float[OBS_DIM];
        int simHp = player.currentHealth;
        if (isRest) {
            int heal = (int)(player.maxHealth * 0.3f);
            simHp = Math.min(player.maxHealth, simHp + heal);
        }

        List<AbstractCard> simDeck = new ArrayList<>(player.masterDeck.group);
        if (!isRest) {
            // Must mirror the training engine's smith target selection exactly:
            // prefer the first upgradable non-starter/non-curse card, otherwise the
            // first upgradable non-curse card. A mismatched hypothetical card would
            // train/predict value on a state that never actually occurs.
            int smithPos = bestSmithPos(simDeck);
            if (smithPos >= 0) {
                AbstractCard copy = simDeck.get(smithPos).makeStatEquivalentCopy();
                copy.upgrade();
                simDeck.set(smithPos, copy);
            }
        }

        fillGlobalFeatures(obs, simHp, player.maxHealth, AbstractDungeon.floorNum, AbstractDungeon.actNum, player.gold, 0.0f);
        fillBossIdentity(obs, AbstractDungeon.bossKey);
        fillPotions(obs, player);
        fillRelics(obs, player.relics);
        fillDeckStats(obs, simDeck, player.maxHealth, player.gold, player.relics != null ? player.relics.size() : 0);
        fillDeck(obs, simDeck);
        return obs;
    }

    public static float[] encodeHypotheticalCardDraft(AbstractPlayer player, AbstractCard cardToAdd) {
        float[] obs = new float[OBS_DIM];
        List<AbstractCard> simDeck = new ArrayList<>(player.masterDeck.group);
        if (cardToAdd != null) {
            simDeck.add(cardToAdd);
            if (simDeck.size() > MAX_DECK_WINDOW) {
                // Candidate-visibility guarantee (mirrors Rust get_hypothetical_card_obs):
                // force the candidate into slot 19 — and when slot 19 already holds
                // the SAME card (duplicate pick), backfill earlier slots with the
                // candidate until a differing card is displaced, so the draft
                // choice is NEVER invisible to the value head.
                AbstractCard cand = simDeck.remove(simDeck.size() - 1);
                while (simDeck.size() > MAX_DECK_WINDOW) {
                    simDeck.remove(simDeck.size() - 1);
                }
                int j = MAX_DECK_WINDOW - 1;
                while (j > 0 && simDeck.get(j).cardID.equals(cand.cardID)
                        && simDeck.get(j).upgraded == cand.upgraded) {
                    j--;
                }
                while (simDeck.size() > j) {
                    simDeck.remove(simDeck.size() - 1);
                }
                while (simDeck.size() < MAX_DECK_WINDOW) {
                    simDeck.add(cand);
                }
            }
        }
        fillGlobalFeatures(obs, player.currentHealth, player.maxHealth, AbstractDungeon.floorNum, AbstractDungeon.actNum, player.gold, 0.0f);
        fillBossIdentity(obs, AbstractDungeon.bossKey);
        fillPotions(obs, player);
        fillRelics(obs, player.relics);
        fillDeckStats(obs, simDeck, player.maxHealth, player.gold, player.relics != null ? player.relics.size() : 0);
        fillDeck(obs, simDeck);
        return obs;
    }

    public static float[] encodeHypotheticalMapNode(AbstractPlayer player, MapRoomNode targetNode) {
        float[] obs = new float[OBS_DIM];
        int simHp = player.currentHealth;
        int simFloor = AbstractDungeon.floorNum + 1;
        float roomEnc = 0.0f;

        if (targetNode.room instanceof RestRoom) {
            int heal = (int)(player.maxHealth * 0.3f);
            simHp = Math.min(player.maxHealth, simHp + heal);
            roomEnc = 0.6f;
        } else if (targetNode.room instanceof MonsterRoomElite) {
            simHp = Math.max(1, simHp - 15);
            roomEnc = 0.4f;
            obs[24] = 1.0f;
        } else if (targetNode.room instanceof MonsterRoom) {
            // Aligned with training-side get_hypothetical_map_obs (-5, not -6)
            simHp = Math.max(1, simHp - 5);
            roomEnc = 0.2f;
        } else if (targetNode.room instanceof ShopRoom) {
            roomEnc = 0.8f;
        } else if (targetNode.room instanceof EventRoom) {
            roomEnc = 1.0f;
        } else if (targetNode.room instanceof TreasureRoom) {
            roomEnc = 0.5f;
        } else if (targetNode.room instanceof MonsterRoomBoss) {
            roomEnc = 0.9f;
            obs[24] = 1.0f;
        }

        fillGlobalFeatures(obs, simHp, player.maxHealth, simFloor, AbstractDungeon.actNum, player.gold, roomEnc);
        fillBossIdentity(obs, AbstractDungeon.bossKey);
        fillPotions(obs, player);
        List<AbstractCard> masterDeck = player.masterDeck != null ? player.masterDeck.group : null;
        fillRelics(obs, player.relics);
        fillDeckStats(obs, masterDeck, player.maxHealth, player.gold, player.relics != null ? player.relics.size() : 0);
        fillDeck(obs, masterDeck);
        return obs;
    }

    public static float[] encodeHypotheticalRelic(AbstractPlayer player, AbstractRelic relicToAdd) {
        float[] obs = new float[OBS_DIM];
        List<AbstractRelic> simRelics = new ArrayList<>(player.relics != null ? player.relics : Collections.emptyList());
        if (relicToAdd != null) {
            simRelics.add(relicToAdd);
        }
        fillGlobalFeatures(obs, player.currentHealth, player.maxHealth, AbstractDungeon.floorNum, AbstractDungeon.actNum, player.gold, 0.0f);
        fillBossIdentity(obs, AbstractDungeon.bossKey);
        fillPotions(obs, player);
        fillRelics(obs, simRelics);
        List<AbstractCard> masterDeck = player.masterDeck != null ? player.masterDeck.group : null;
        fillDeckStats(obs, masterDeck, player.maxHealth, player.gold, simRelics.size());
        fillDeck(obs, masterDeck);
        return obs;
    }

    public static float[] encodeHypotheticalCardPurge(AbstractPlayer player, AbstractCard cardToRemove) {
        float[] obs = new float[OBS_DIM];
        List<AbstractCard> simDeck = new ArrayList<>(player.masterDeck.group);
        if (cardToRemove != null) {
            simDeck.remove(cardToRemove);
        }
        fillGlobalFeatures(obs, player.currentHealth, player.maxHealth, AbstractDungeon.floorNum, AbstractDungeon.actNum, player.gold, 0.0f);
        fillBossIdentity(obs, AbstractDungeon.bossKey);
        fillPotions(obs, player);
        fillRelics(obs, player.relics);
        fillDeckStats(obs, simDeck, player.maxHealth, player.gold, player.relics != null ? player.relics.size() : 0);
        fillDeck(obs, simDeck);
        return obs;
    }

    public static float[] encodeHypotheticalCardUpgrade(AbstractPlayer player, AbstractCard cardToUpgrade) {
        float[] obs = new float[OBS_DIM];
        List<AbstractCard> simDeck = new ArrayList<>(player.masterDeck.group);
        if (cardToUpgrade != null) {
            int idx = simDeck.indexOf(cardToUpgrade);
            if (idx >= 0) {
                AbstractCard copy = cardToUpgrade.makeStatEquivalentCopy();
                copy.upgrade();
                simDeck.set(idx, copy);
            }
        }
        fillGlobalFeatures(obs, player.currentHealth, player.maxHealth, AbstractDungeon.floorNum, AbstractDungeon.actNum, player.gold, 0.0f);
        fillBossIdentity(obs, AbstractDungeon.bossKey);
        fillPotions(obs, player);
        fillRelics(obs, player.relics);
        fillDeckStats(obs, simDeck, player.maxHealth, player.gold, player.relics != null ? player.relics.size() : 0);
        fillDeck(obs, simDeck);
        return obs;
    }

    public static float[] encodeHypotheticalEvent(AbstractPlayer player, int hpDelta, int goldDelta, List<AbstractCard> toAdd, List<AbstractCard> toRemove) {
        float[] obs = new float[OBS_DIM];
        int simHp = Math.max(1, Math.min(player.maxHealth, player.currentHealth + hpDelta));
        int simGold = Math.max(0, player.gold + goldDelta);

        List<AbstractCard> simDeck = new ArrayList<>(player.masterDeck.group);
        if (toRemove != null) {
            for (AbstractCard c : toRemove) simDeck.remove(c);
        }
        if (toAdd != null) {
            simDeck.addAll(toAdd);
        }

        fillGlobalFeatures(obs, simHp, player.maxHealth, AbstractDungeon.floorNum, AbstractDungeon.actNum, simGold, 0.0f);
        fillBossIdentity(obs, AbstractDungeon.bossKey);
        fillPotions(obs, player);
        fillRelics(obs, player.relics);
        fillDeckStats(obs, simDeck, player.maxHealth, simGold, player.relics != null ? player.relics.size() : 0);
        fillDeck(obs, simDeck);
        return obs;
    }

    /**
     * fidelity10 event alignment: encode the state AFTER applying an event
     * choice, mirroring Rust get_hypothetical_event_obs (resolve_choice on a
     * clone + fill_macro_obs). The sim deck/relic lists are fully explicit so
     * the caller (EventOutcomeModel) can express ANY outcome shape: absolute
     * hp/maxHp/gold, deck mutations (remove/add/upgrade), added relics.
     */
    public static float[] encodeHypotheticalEventOutcome(
            AbstractPlayer player, int simHp, int simMaxHp, int simGold,
            List<AbstractCard> simDeck, List<AbstractRelic> simRelics) {
        float[] obs = new float[OBS_DIM];
        fillGlobalFeatures(obs, Math.max(1, simHp), Math.max(1, simMaxHp),
                AbstractDungeon.floorNum, AbstractDungeon.actNum, Math.max(0, simGold), 0.0f);
        fillBossIdentity(obs, AbstractDungeon.bossKey);
        fillPotions(obs, player);
        fillRelics(obs, simRelics != null ? simRelics : player.relics);
        int relicCount = simRelics != null ? simRelics.size()
                : (player.relics != null ? player.relics.size() : 0);
        fillDeckStats(obs, simDeck, Math.max(1, simMaxHp), Math.max(0, simGold), relicCount);
        fillDeck(obs, simDeck);
        return obs;
    }

    // =========================================================================
    // 3. HELPER METHODS
    // =========================================================================

    private static void fillGlobalFeatures(float[] obs, int hp, int maxHp, int floor, int act, int gold, float roomEnc) {
        obs[0] = (float) hp / Math.max(1, maxHp);
        obs[1] = (float) floor / 50.0f;
        obs[2] = (float) act / 3.0f;
        obs[3] = (float) gold / 500.0f;
        if (roomEnc > 0.0f) {
            obs[13] = roomEnc;
        }
        int actBossFloor = act == 1 ? 16 : (act == 2 ? 33 : (act == 3 ? 50 : 56));
        obs[25] = Math.max(0.0f, Math.min(1.0f, (float)(actBossFloor - floor) / 16.0f));
    }

    private static void fillBossIdentity(float[] obs, String bossKey) {
        if (bossKey == null) {
            obs[4] = 1.0f;
            return;
        }
        String clean = bossKey.replace(" ", "").toLowerCase();
        if (clean.contains("guardian")) obs[4] = 1.0f;
        else if (clean.contains("hexaghost")) obs[5] = 1.0f;
        else if (clean.contains("slime")) obs[6] = 1.0f;
        else if (clean.contains("champ")) obs[7] = 1.0f;
        else if (clean.contains("automaton")) obs[8] = 1.0f;
        else if (clean.contains("collector")) obs[9] = 1.0f;
        else if (clean.contains("timeeater")) obs[10] = 1.0f;
        else if (clean.contains("awakened")) obs[11] = 1.0f;
        else if (clean.contains("donu") || clean.contains("deca")) obs[12] = 1.0f;
        else obs[4] = 1.0f;
    }

    private static void fillPotions(float[] obs, AbstractPlayer player) {
        if (player.potions != null) {
            for (int slot = 0; slot < Math.min(5, player.potions.size()); slot++) {
                obs[19 + slot] = encodePotionVal(player.potions.get(slot));
            }
        }
    }

    private static void fillDeck(float[] obs, List<AbstractCard> deck) {
        if (deck == null) return;
        int handOffset = 96;
        for (int i = 0; i < Math.min(MAX_DECK_WINDOW, deck.size()); i++) {
            AbstractCard c = deck.get(i);
            int cardId = getCardId(c.cardID);
            obs[handOffset] = (float) cardId / 367.0f;
            obs[handOffset + 1] = Math.max(0, c.cost) / 5.0f;
            obs[handOffset + 2] = c.upgraded ? 1.0f : 0.0f;
            obs[handOffset + 3] = (c.type == AbstractCard.CardType.ATTACK) ? 1.0f : 0.0f;
            obs[handOffset + 4] = (c.type == AbstractCard.CardType.SKILL) ? 1.0f : 0.0f;
            obs[handOffset + 5] = (c.type == AbstractCard.CardType.POWER) ? 1.0f : 0.0f;
            obs[handOffset + 6] = (c.type == AbstractCard.CardType.CURSE || c.type == AbstractCard.CardType.STATUS) ? 1.0f : 0.0f;
            obs[handOffset + 7] = 1.0f;
            handOffset += 8;
        }
    }

    public static void fillRelics(float[] obs, List<com.megacrit.cardcrawl.relics.AbstractRelic> relics) {
        if (relics == null) return;
        for (com.megacrit.cardcrawl.relics.AbstractRelic r : relics) {
            if (r == null || r.relicId == null) continue;
            String name = r.relicId.replace(" ", "").toLowerCase();
            if (name.contains("burningblood")) obs[32] = 1.0f;
            else if (name.contains("blackblood")) obs[33] = 1.0f;
            else if (name.contains("championbelt")) obs[34] = 1.0f;
            else if (name.contains("charon")) obs[35] = 1.0f;
            else if (name.contains("magicflower")) obs[36] = 1.0f;
            else if (name.contains("paperphrog") || name.contains("paperfrog")) obs[37] = 1.0f;
            else if (name.contains("redskull")) obs[38] = 1.0f;
            else if (name.contains("selfformingclay") || name.contains("clay")) obs[39] = 1.0f;
            else if (name.contains("torii")) obs[40] = 1.0f;
            else if (name.contains("tungsten")) obs[41] = 1.0f;
            else if (name.contains("helix")) obs[42] = 1.0f;
            else if (name.contains("incense")) obs[43] = 1.0f;
            else if (name.contains("pocketwatch")) obs[44] = 1.0f;
            else if (name.contains("pyramid")) obs[45] = 1.0f;
            else if (name.contains("snecko")) obs[46] = 1.0f;
            else if (name.contains("deadbranch") || name.contains("branch")) obs[47] = 1.0f;
            else if (name.contains("icecream")) obs[48] = 1.0f;
            else if (name.contains("top")) obs[49] = 1.0f;
            else if (name.contains("pennib")) obs[50] = 1.0f;
            else if (name.contains("shuriken")) obs[51] = 1.0f;
            else if (name.contains("kunai")) obs[52] = 1.0f;
            else if (name.contains("fan")) obs[53] = 1.0f;
            else if (name.contains("sundial")) obs[54] = 1.0f;
            else if (name.contains("calipers")) obs[55] = 1.0f;
            else if (name.contains("mummified")) obs[56] = 1.0f;
            else if (name.contains("anchor") || name.contains("horncleat") || name.contains("captain")) obs[57] = 1.0f;
            else if (name.contains("meat")) obs[58] = 1.0f;
            else if (name.contains("whitebeast")) obs[59] = 1.0f;
            else if (name.contains("sozu")) obs[60] = 1.0f;
            else if (name.contains("choker")) obs[61] = 1.0f;
            else if (name.contains("necronomicon")) obs[62] = 1.0f;
            else if (name.contains("medkit") || name.contains("candle")) obs[63] = 1.0f;
        }
    }

    // =========================================================================
    // DECK-STAT CARD SETS — LOCK-STEP WITH THE RUST ENGINE.
    //
    // These mirror, one-for-one, the `matches!(c.id, CardId::...)` arms of
    // `slay_next/rust_engine/src/player.rs::encode_deck_stats` (~line 210-229).
    // That function matches EXACT CardId variants, so every look-up here must
    // be an exact Set membership test — never `String.contains`.
    //
    // Why: Java cardIDs are space/hyphen-free CamelCase once normalised
    // ("Iron Wave" -> "IronWave", "Strike_R" -> "Strike_R"), i.e. byte-identical
    // to the Rust variant names, so an exact Set test reproduces the Rust
    // predicate exactly. The previous substring form misfired: Silent's
    // "Reflex" contains "Flex" and was counted as a strength scaler (obs[73]),
    // and "Feed"/"Reaper"/"Rampage"/"Bash" style substrings were latent landmines
    // for the same reason.
    //
    // If the Rust sets change, change these sets too. Do NOT add hand-written
    // game-balance heuristics: this is encoder parity, not policy.
    // =========================================================================
    /** Rust: CardId::Strike_R | Strike_G | Strike_B | Strike_P */
    private static final Set<String> DECK_STRIKES = new HashSet<>(Arrays.asList(
        "Strike_R", "Strike_G", "Strike_B", "Strike_P"));
    /** Rust: CardId::Defend_R | Defend_G | Defend_B | Defend_P */
    private static final Set<String> DECK_DEFENDS = new HashSet<>(Arrays.asList(
        "Defend_R", "Defend_G", "Defend_B", "Defend_P"));
    /** Rust: Inflame | SpotWeakness | DemonForm | Rupture | Flex */
    private static final Set<String> DECK_STRENGTH_SCALERS = new HashSet<>(Arrays.asList(
        "Inflame", "SpotWeakness", "DemonForm", "Rupture", "Flex"));
    /** Rust: HeavyBlade | TwinStrike | Pummel | Reaper | LimitBreak | SwordBoomerang */
    private static final Set<String> DECK_STRENGTH_PAYOFFS = new HashSet<>(Arrays.asList(
        "HeavyBlade", "TwinStrike", "Pummel", "Reaper", "LimitBreak", "SwordBoomerang"));
    /** Rust: Corruption | FeelNoPain | DarkEmbrace */
    private static final Set<String> DECK_EXHAUST_ENGINES = new HashSet<>(Arrays.asList(
        "Corruption", "FeelNoPain", "DarkEmbrace"));
    /** Rust: TrueGrit | SecondWind | FiendFire | SeverSoul | Exhume */
    private static final Set<String> DECK_EXHAUST_TRIGGERS = new HashSet<>(Arrays.asList(
        "TrueGrit", "SecondWind", "FiendFire", "SeverSoul", "Exhume"));
    /** Rust: Barricade | Entrench | Impervious */
    private static final Set<String> DECK_BARRICADE_ENGINES = new HashSet<>(Arrays.asList(
        "Barricade", "Entrench", "Impervious"));
    /** Rust: BodySlam */
    private static final Set<String> DECK_BODY_SLAM = new HashSet<>(Arrays.asList(
        "BodySlam"));
    /** Rust: ShrugItOff | FlameBarrier | PowerThrough | GhostlyArmor | IronWave */
    private static final Set<String> DECK_FRONTLOAD_DEF = new HashSet<>(Arrays.asList(
        "ShrugItOff", "FlameBarrier", "PowerThrough", "GhostlyArmor", "IronWave"));
    /** Rust: Cleave | Whirlwind | Immolate | Thunderclap */
    private static final Set<String> DECK_AOE_ATTACKS = new HashSet<>(Arrays.asList(
        "Cleave", "Whirlwind", "Immolate", "Thunderclap"));
    /** Rust: BattleTrance | PommelStrike | Offering | Warcry */
    private static final Set<String> DECK_DRAW_CARDS = new HashSet<>(Arrays.asList(
        "BattleTrance", "PommelStrike", "Offering", "Warcry"));
    /** Rust: Bloodletting | SeeingRed | Offering | Berserk */
    private static final Set<String> DECK_ENERGY_GEN = new HashSet<>(Arrays.asList(
        "Bloodletting", "SeeingRed", "Offering", "Berserk"));
    /** Rust: Bash | Uppercut | Shockwave | Thunderclap */
    private static final Set<String> DECK_VULN_SOURCES = new HashSet<>(Arrays.asList(
        "Bash", "Uppercut", "Shockwave", "Thunderclap"));
    /** Rust: Clothesline | Shockwave | Disarm | Intimidate */
    private static final Set<String> DECK_WEAK_SOURCES = new HashSet<>(Arrays.asList(
        "Clothesline", "Shockwave", "Disarm", "Intimidate"));
    /** Rust: Disarm */
    private static final Set<String> DECK_DISARM = new HashSet<>(Arrays.asList(
        "Disarm"));
    /** Rust: Reaper */
    private static final Set<String> DECK_REAPER = new HashSet<>(Arrays.asList(
        "Reaper"));
    /** Rust: Feed */
    private static final Set<String> DECK_FEED = new HashSet<>(Arrays.asList(
        "Feed"));
    /** Rust: Headbutt */
    private static final Set<String> DECK_HEADBUTT = new HashSet<>(Arrays.asList(
        "Headbutt"));
    /** Rust: Rampage */
    private static final Set<String> DECK_RAMPAGE = new HashSet<>(Arrays.asList(
        "Rampage"));
    /** Rust: PerfectedStrike */
    private static final Set<String> DECK_PERF_STRIKE = new HashSet<>(Arrays.asList(
        "PerfectedStrike"));

    public static void fillDeckStats(float[] obs, List<AbstractCard> deck, int maxHp, int gold, int relicCount) {
        if (deck == null || deck.isEmpty()) return;
        int n = deck.size();
        obs[64] = (float) n / 40.0f;

        int attacks = 0, skills = 0, powers = 0, cursesStatus = 0;
        int upgraded = 0, totalCost = 0, zeroCost = 0, highCost = 0;
        int strengthScalers = 0, strengthPayoffs = 0;
        int exhaustEngines = 0, exhaustTriggers = 0;
        int barricadeEngines = 0, bodySlam = 0, frontloadDef = 0;
        int aoeAttacks = 0, drawCards = 0, energyGen = 0;
        int vulnSources = 0, weakSources = 0, disarm = 0, reaper = 0, feed = 0;
        int headbutt = 0, rampage = 0, perfStrike = 0, strikes = 0, defends = 0;

        boolean corruption = AbstractDungeon.player != null && AbstractDungeon.player.hasPower("Corruption");
        for (AbstractCard c : deck) {
            if (c.upgraded) upgraded++;
            int cost = Math.max(0, c.costForTurn);
            if (corruption && c.type == AbstractCard.CardType.SKILL) {
                cost = 0;
            }
            totalCost += cost;
            if (cost == 0) zeroCost++;
            if (cost >= 2) highCost++;

            if (c.type == AbstractCard.CardType.ATTACK) attacks++;
            else if (c.type == AbstractCard.CardType.SKILL) skills++;
            else if (c.type == AbstractCard.CardType.POWER) powers++;
            else if (c.type == AbstractCard.CardType.CURSE || c.type == AbstractCard.CardType.STATUS) cursesStatus++;

            // Game cardIDs contain spaces/hyphens ("Iron Wave", "All-Out Attack");
            // Rust matches against space-free enum names, so normalize before matching.
            // The sets above hold Rust CardId variant names verbatim, so the test is
            // an EXACT membership check (substring matching is what made "Reflex"
            // read as "Flex"); case and underscores are preserved on purpose.
            String name = c.cardID != null ? c.cardID.replace(" ", "").replace("-", "") : "";
            if (DECK_STRIKES.contains(name)) strikes++;
            if (DECK_DEFENDS.contains(name)) defends++;
            if (DECK_STRENGTH_SCALERS.contains(name)) strengthScalers++;
            if (DECK_STRENGTH_PAYOFFS.contains(name)) strengthPayoffs++;
            if (DECK_EXHAUST_ENGINES.contains(name)) exhaustEngines++;
            if (DECK_EXHAUST_TRIGGERS.contains(name)) exhaustTriggers++;
            if (DECK_BARRICADE_ENGINES.contains(name)) barricadeEngines++;
            if (DECK_BODY_SLAM.contains(name)) bodySlam++;
            if (DECK_FRONTLOAD_DEF.contains(name)) frontloadDef++;
            if (DECK_AOE_ATTACKS.contains(name)) aoeAttacks++;
            if (DECK_DRAW_CARDS.contains(name)) drawCards++;
            if (DECK_ENERGY_GEN.contains(name)) energyGen++;
            if (DECK_VULN_SOURCES.contains(name)) vulnSources++;
            if (DECK_WEAK_SOURCES.contains(name)) weakSources++;
            if (DECK_DISARM.contains(name)) disarm++;
            if (DECK_REAPER.contains(name)) reaper++;
            if (DECK_FEED.contains(name)) feed++;
            if (DECK_HEADBUTT.contains(name)) headbutt++;
            if (DECK_RAMPAGE.contains(name)) rampage++;
            if (DECK_PERF_STRIKE.contains(name)) perfStrike++;
        }

        obs[65] = (float) attacks / 30.0f;
        obs[66] = (float) skills / 30.0f;
        obs[67] = (float) powers / 15.0f;
        obs[68] = (float) cursesStatus / 10.0f;
        obs[69] = (float) upgraded / (float) n;
        obs[70] = ((float) totalCost / (float) n) / 3.0f;
        obs[71] = (float) zeroCost / 10.0f;
        obs[72] = (float) highCost / 10.0f;
        obs[73] = (float) strengthScalers / 10.0f;
        obs[74] = (float) strengthPayoffs / 10.0f;
        obs[75] = (float) exhaustEngines / 5.0f;
        obs[76] = (float) exhaustTriggers / 10.0f;
        // Layout fix: obs[77] was a duplicated exhaustTriggers write, shifting the
        // next 19 dims by one slot relative to the Rust training-side encoder.
        obs[77] = (float) barricadeEngines / 5.0f;
        obs[78] = (float) bodySlam / 5.0f;
        obs[79] = (float) frontloadDef / 10.0f;
        obs[80] = (float) aoeAttacks / 5.0f;
        obs[81] = (float) drawCards / 10.0f;
        obs[82] = (float) energyGen / 5.0f;
        obs[83] = (float) vulnSources / 5.0f;
        obs[84] = (float) weakSources / 5.0f;
        obs[85] = (float) disarm / 3.0f;
        obs[86] = (float) reaper / 3.0f;
        obs[87] = (float) feed / 3.0f;
        obs[88] = (float) headbutt / 5.0f;
        obs[89] = (float) rampage / 3.0f;
        obs[90] = (float) perfStrike / 5.0f;
        obs[91] = (float) strikes / 10.0f;
        obs[92] = (float) defends / 10.0f;
        obs[93] = (float) maxHp / 100.0f;
        obs[94] = (float) gold / 500.0f;
        obs[95] = (float) relicCount / 20.0f;
    }

    public static int getMonsterId(AbstractMonster m) {
        if (m == null || m.id == null) return 59;
        String clean = m.id.replace(" ", "").toLowerCase();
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

    public static void encodeMonsterBuffs(float[] obs, int offset, AbstractMonster m) {
        if (m == null) return;
        String name = (m.id != null ? m.id : "").replace(" ", "").toLowerCase();
        if (m.hasPower("Anger")) obs[offset + 0] = clampFloat(getPowerAmount(m, "Anger") / 5.0f, 0.0f, 2.0f);
        else if (name.contains("gremlinnob")) obs[offset + 0] = 0.4f;
        if (m.hasPower("Curiosity")) obs[offset + 1] = 1.0f;
        if (m.hasPower("Hex") || name.contains("chosen")) obs[offset + 2] = 1.0f;
        if (m.hasPower("Time Warp")) {
            obs[offset + 3] = Math.max(0.0f, Math.min(1.0f, getPowerAmount(m, "Time Warp") / 12.0f));
        } else if (name.contains("timeeater")) {
            obs[offset + 3] = 0.0f;
        }
        if (m.hasPower("Invincible")) {
            com.megacrit.cardcrawl.powers.AbstractPower inv = m.getPower("Invincible");
            int maxAmt = 300;
            if (inv != null) {
                try {
                    java.lang.reflect.Field f = inv.getClass().getDeclaredField("maxAmt");
                    f.setAccessible(true);
                    maxAmt = f.getInt(inv);
                } catch (Exception ignored) {}
                obs[offset + 4] = Math.max(0.0f, Math.min(1.0f, (float) inv.amount / Math.max(1, maxAmt)));
            } else {
                obs[offset + 4] = 1.0f;
            }
        } else if (m.hasPower("BeatOfDeath") || name.contains("heart")) {
            obs[offset + 4] = 1.0f;
        }
        if (m.hasPower("Flight")) obs[offset + 5] = clampFloat(getPowerAmount(m, "Flight") / 4.0f, 0.0f, 1.5f);
        if (m.hasPower("Curl Up")) obs[offset + 6] = clampFloat(getPowerAmount(m, "Curl Up") / 15.0f, 0.0f, 1.5f);
        if ((name.contains("slime") || (name.contains("guardian") && !name.contains("spheric"))) && ((float)m.currentHealth / Math.max(1, m.maxHealth) <= 0.5f)) obs[offset + 7] = 1.0f;
        if (name.contains("exploder") && (m.intent == AbstractMonster.Intent.UNKNOWN || (m.moveHistory != null && m.moveHistory.size() >= 3))) obs[offset + 8] = 1.0f;
        float thornsAmt = Math.max(getPowerAmount(m, "Thorns"), getPowerAmount(m, "Sharp Hide"));
        if (thornsAmt > 0.0f) obs[offset + 9] = clampFloat(thornsAmt / 10.0f, 0.0f, 2.0f);
        else if (name.contains("spiker")) obs[offset + 9] = 0.3f;
        if (m.hasPower("Artifact")) obs[offset + 10] = clampFloat(getPowerAmount(m, "Artifact") / 5.0f, 0.0f, 2.0f);
        float mIntang = Math.max(getPowerAmount(m, "Intangible"), getPowerAmount(m, "IntangiblePlayer"));
        if (mIntang > 0.0f) obs[offset + 11] = clampFloat(mIntang / 3.0f, 0.0f, 1.5f);
        if (m.hasPower("Barricade") || name.contains("spheric")) obs[offset + 12] = 1.0f;
        if (m.hasPower("Strength")) obs[offset + 13] = clampFloat(getPowerAmount(m, "Strength") / 20.0f, -1.0f, 1.0f);
        if (m.hasPower("Ritual")) obs[offset + 14] = clampFloat(getPowerAmount(m, "Ritual") / 5.0f, 0.0f, 2.0f);
        else if (name.contains("cultist")) obs[offset + 14] = 0.6f;
        if (m.hasPower("Metallicize")) obs[offset + 15] = clampFloat(getPowerAmount(m, "Metallicize") / 10.0f, 0.0f, 2.0f);
        if (m.hasPower("Plated Armor")) obs[offset + 16] = clampFloat(getPowerAmount(m, "Plated Armor") / 20.0f, 0.0f, 2.0f);
        if (m.hasPower("Vulnerable")) obs[offset + 17] = clampFloat(getPowerAmount(m, "Vulnerable") / 5.0f, 0.0f, 2.0f);
        if (m.hasPower("Weakened")) obs[offset + 18] = clampFloat(getPowerAmount(m, "Weakened") / 5.0f, 0.0f, 2.0f);
        if (m.hasPower("Poison")) obs[offset + 19] = clampFloat(getPowerAmount(m, "Poison") / 20.0f, 0.0f, 2.0f);
        if (m.hasPower("Spore Cloud")) obs[offset + 20] = clampFloat(getPowerAmount(m, "Spore Cloud") / 3.0f, 0.0f, 2.0f);
        else if (name.contains("fungi")) obs[offset + 20] = 2.0f / 3.0f;
        if (m.hasPower("Malleable")) obs[offset + 21] = clampFloat(getPowerAmount(m, "Malleable") / 10.0f, 0.0f, 2.0f);
        else if (name.contains("snakeplant")) obs[offset + 21] = 0.3f;
        if (m.hasPower("Painful Stabs") || name.contains("bookofstabbing")) obs[offset + 22] = 1.0f;
        if (name.contains("looter") || name.contains("mugger")) obs[offset + 23] = 1.0f;
        if (name.contains("nemesis")) obs[offset + 24] = 1.0f;
        if (name.contains("lagavulin") && m.intent == AbstractMonster.Intent.SLEEP) obs[offset + 25] = 1.0f;
        if (name.contains("sentry") || name.contains("sentries")) obs[offset + 26] = 1.0f;
        if (name.contains("spheric")) obs[offset + 27] = 1.0f;
        if (name.contains("snakeplant")) obs[offset + 28] = 1.0f;
        if (name.contains("snecko")) obs[offset + 29] = 1.0f;
        if (name.contains("bookofstabbing")) obs[offset + 30] = 1.0f;
        if (name.contains("gremlinleader")) obs[offset + 31] = 1.0f;
        if (name.contains("taskmaster")) obs[offset + 32] = 1.0f;
        if (name.contains("reptomancer")) obs[offset + 33] = 1.0f;
        if (name.contains("gianthead")) obs[offset + 34] = 1.0f;
        if (name.contains("darkling")) obs[offset + 35] = 1.0f;
        if (name.contains("spiker")) obs[offset + 36] = 1.0f;
        if (name.contains("repulsor")) obs[offset + 37] = 1.0f;
        if (name.contains("orbwalker")) obs[offset + 38] = 1.0f;
        if (m.type == AbstractMonster.EnemyType.BOSS) obs[offset + 39] = 1.0f;
    }

    public static float encodePotionVal(AbstractPotion pot) {
        if (pot == null || pot instanceof PotionSlot) return 0.0f;
        String id = pot.ID != null ? pot.ID.replace(" ", "").toLowerCase() : "";
        if (id.contains("bloodpotion")) return 0.04f;
        if (id.contains("elixir")) return 0.08f;
        if (id.contains("heartofiron")) return 0.12f;
        if (id.contains("firepotion")) return 0.16f;
        if (id.contains("blockpotion")) return 0.20f;
        if (id.contains("strengthpotion")) return 0.24f;
        if (id.contains("flexpotion") || id.contains("steroidpotion")) return 0.26f;
        if (id.contains("speedpotion")) return 0.28f;
        if (id.contains("dexterity")) return 0.29f;
        if (id.contains("energypotion")) return 0.32f;
        if (id.contains("explosivepotion")) return 0.36f;
        if (id.contains("fearpotion")) return 0.40f;
        if (id.contains("weakpotion")) return 0.44f;
        if (id.contains("swiftpotion")) return 0.46f;
        if (id.contains("attackpotion")) return 0.48f;
        if (id.contains("skillpotion")) return 0.52f;
        if (id.contains("powerpotion")) return 0.56f;
        if (id.contains("blessingoftheforge")) return 0.58f;
        if (id.contains("colorlesspotion")) return 0.60f;
        if (id.contains("regenpotion")) return 0.64f;
        if (id.contains("duplicationpotion")) return 0.68f;
        if (id.contains("distilledchaos")) return 0.72f;
        if (id.contains("liquidmemories")) return 0.74f;
        if (id.contains("liquidbronze")) return 0.76f;
        if (id.contains("gamblersbrew")) return 0.80f;
        if (id.contains("essenceofsteel")) return 0.84f;
        if (id.contains("ancientpotion")) return 0.88f;
        if (id.contains("cultistpotion")) return 0.92f;
        if (id.contains("sneckooil")) return 0.94f;
        if (id.contains("fairyinabottle") || id.contains("fairypotion") || id.contains("fairy")) return 0.96f;
        if (id.contains("fruitjuice")) return 0.98f;
        if (id.contains("entropicbrew")) return 0.99f;
        if (id.contains("smokebomb")) return 1.00f;
        return 0.16f;
    }

    public static float[] getActionMask(AbstractPlayer player) {
        float[] mask = new float[ACTION_DIM];

        List<AbstractMonster> living = getLivingMonsters();
        List<AbstractCard> hand = player.hand.group;
        for (int i = 0; i < Math.min(MAX_HAND, hand.size()); i++) {
            AbstractCard c = hand.get(i);
            if (c.target == AbstractCard.CardTarget.ENEMY || c.target == AbstractCard.CardTarget.SELF_AND_ENEMY) {
                for (int m = 0; m < Math.min(MAX_ENEMIES, living.size()); m++) {
                    AbstractMonster monster = living.get(m);
                    if (monster != null && c.canUse(player, monster)) {
                        mask[i * 4 + m] = 1.0f; // Targeted actions 0..39
                    }
                }
            } else {
                if (c.canUse(player, null)) {
                    mask[40 + i] = 1.0f; // Non-targeted actions 40..49
                }
            }
        }

        // End Turn (75)
        mask[END_TURN_ACTION] = 1.0f;

        // Potions (50..74: 5 slots x 5 targets)
        if (player.potions != null) {
            int maxSlots = Math.min(POTION_SLOTS, Math.min(player.potionSlots, player.potions.size()));
            for (int slot = 0; slot < maxSlots; slot++) {
                AbstractPotion pot = player.potions.get(slot);
                if (pot != null && !(pot instanceof PotionSlot) && pot.canUse()) {
                    if (("BloodPotion".equals(pot.ID) || (pot.name != null && pot.name.contains("Blood"))) && player.currentHealth >= player.maxHealth) {
                        continue;
                    }
                    // Epoch 12 Wave 2C: FruitJuice is usable in combat (`FruitJuice.java:canUse`), matching Rust & UnifiedEncoder.
                    if (pot.targetRequired) {
                        for (int m = 0; m < Math.min(MAX_ENEMIES, living.size()); m++) {
                            mask[POTION_BASE + slot * 5 + m] = 1.0f;
                        }
                    } else {
                        mask[POTION_BASE + slot * 5 + 4] = 1.0f; // Self/All target index 4
                        mask[POTION_BASE + slot * 5 + 0] = 1.0f; // Dual compatibility with simulators using target 0
                    }
                }
            }
        }

        return mask;
    }

    public static float[] encodeActionMask(AbstractPlayer player) {
        return getActionMask(player);
    }

    public static float getPowerAmount(AbstractPlayer p, String powerId) {
        AbstractPower pow = p.getPower(powerId);
        return pow == null ? 0.0f : (float) pow.amount;
    }

    public static float getPowerAmount(AbstractMonster m, String powerId) {
        AbstractPower pow = m.getPower(powerId);
        return pow == null ? 0.0f : (float) pow.amount;
    }

    private static float getStanceValue(AbstractPlayer p) {
        if (p.stance == null) return 0.0f;
        String id = p.stance.ID;
        if ("Calm".equals(id)) return 0.33f;
        if ("Wrath".equals(id)) return 0.66f;
        if ("Divinity".equals(id)) return 1.0f;
        return 0.0f;
    }

    /** Mirrors Rust best_smith_pos: highest-value upgradable non-starter/non-curse card
     *  (rare=8, uncommon=4, common=1, power=+3), falling back to first upgradable non-curse card, or -1. */
    private static int bestSmithPos(List<AbstractCard> deck) {
        int bestIdx = -1;
        int bestScore = -1;
        for (int i = 0; i < deck.size(); i++) {
            AbstractCard c = deck.get(i);
            if (c == null || !c.canUpgrade() || isStarterOrCurse(c)) {
                continue;
            }
            int s = getRarityScore(c);
            if (c.type == AbstractCard.CardType.POWER || "Corruption".equalsIgnoreCase(c.cardID)) {
                s += 3;
            }
            if (s > bestScore) {
                bestScore = s;
                bestIdx = i;
            }
        }
        if (bestIdx >= 0) return bestIdx;
        for (int i = 0; i < deck.size(); i++) {
            AbstractCard c = deck.get(i);
            if (c != null && c.canUpgrade() && c.type != AbstractCard.CardType.CURSE) return i;
        }
        return -1;
    }

    private static int getRarityScore(AbstractCard c) {
        String n = c.cardID != null ? c.cardID.replace(" ", "") : "";
        if ("Bludgeon".equalsIgnoreCase(n) || "Feed".equalsIgnoreCase(n) || "FiendFire".equalsIgnoreCase(n)
                || "Immolate".equalsIgnoreCase(n) || "Reaper".equalsIgnoreCase(n) || "Offering".equalsIgnoreCase(n)
                || "LimitBreak".equalsIgnoreCase(n) || "SearingBlow".equalsIgnoreCase(n) || "Impervious".equalsIgnoreCase(n)
                || "Barricade".equalsIgnoreCase(n) || "Corruption".equalsIgnoreCase(n) || "DemonForm".equalsIgnoreCase(n)) {
            return 8;
        }
        if ("Clothesline".equalsIgnoreCase(n) || "HeavyBlade".equalsIgnoreCase(n) || "Rampage".equalsIgnoreCase(n)
                || "Uppercut".equalsIgnoreCase(n) || "Pummel".equalsIgnoreCase(n) || "Dropkick".equalsIgnoreCase(n)
                || "Hemokinesis".equalsIgnoreCase(n) || "SeverSoul".equalsIgnoreCase(n) || "BloodForBlood".equalsIgnoreCase(n)
                || "PerfectedStrike".equalsIgnoreCase(n) || "Carnage".equalsIgnoreCase(n) || "Whirlwind".equalsIgnoreCase(n)
                || "ShrugItOff".equalsIgnoreCase(n) || "SecondWind".equalsIgnoreCase(n) || "PowerThrough".equalsIgnoreCase(n)
                || "Entrench".equalsIgnoreCase(n) || "FlameBarrier".equalsIgnoreCase(n) || "DualWield".equalsIgnoreCase(n)
                || "SeeingRed".equalsIgnoreCase(n) || "BattleTrance".equalsIgnoreCase(n) || "Shockwave".equalsIgnoreCase(n)
                || "Intimidate".equalsIgnoreCase(n) || "Rage".equalsIgnoreCase(n) || "InfernalBlade".equalsIgnoreCase(n)
                || "Disarm".equalsIgnoreCase(n) || "SpotWeakness".equalsIgnoreCase(n) || "Inflame".equalsIgnoreCase(n)
                || "Combust".equalsIgnoreCase(n) || "DarkEmbrace".equalsIgnoreCase(n) || "Evolve".equalsIgnoreCase(n)
                || "FeelNoPain".equalsIgnoreCase(n) || "FireBreathing".equalsIgnoreCase(n) || "Rupture".equalsIgnoreCase(n)
                || "Juggernaut".equalsIgnoreCase(n) || "RecklessCharge".equalsIgnoreCase(n)) {
            return 4;
        }
        return 1;
    }

    private static boolean isStarterOrCurse(AbstractCard c) {
        if (c.type == AbstractCard.CardType.CURSE) return true;
        if (c.hasTag(AbstractCard.CardTags.STARTER_STRIKE) || c.hasTag(AbstractCard.CardTags.STARTER_DEFEND)) return true;
        String n = c.cardID != null ? c.cardID.replace(" ", "") : "";
        return n.startsWith("Strike_") || n.startsWith("Defend_") || "Strike".equals(n) || "Defend".equals(n);
    }

    private static String normCardKey(String name) {
        return name.replace(" ", "").replace("'", "").replace("-", "").replace(".", "").toLowerCase();
    }

    private static int getCardId(String name) {
        if (name == null) return UNKNOWN_CARD_ID;
        String clean = normCardKey(name);
        Integer id = CARD_ID_MAP.get(clean);
        // Unknown cards map to the Rust engine's CardId::Unknown slot (367) instead of
        // silently masquerading as Strike_R, which would inject wrong embeddings.
        return id != null ? id : UNKNOWN_CARD_ID;
    }
}
