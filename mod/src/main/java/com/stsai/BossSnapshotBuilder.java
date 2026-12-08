package com.stsai;

import com.megacrit.cardcrawl.cards.AbstractCard;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.monsters.AbstractMonster;
import com.megacrit.cardcrawl.potions.AbstractPotion;
import com.megacrit.cardcrawl.potions.PotionSlot;
import com.megacrit.cardcrawl.powers.AbstractPower;
import com.megacrit.cardcrawl.relics.AbstractRelic;
import com.megacrit.cardcrawl.ui.panels.EnergyPanel;

import java.lang.reflect.Field;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

public final class BossSnapshotBuilder {

    private BossSnapshotBuilder() {}

    public static String build(AbstractPlayer p) {
        StringBuilder sb = new StringBuilder(4096);
        sb.append('{');
        sb.append("\"seed\":").append(Settings.seed).append(',');
        int act = Math.max(1, AbstractDungeon.actNum);
        int floor = AbstractDungeon.floorNum;
        boolean isHardOrBoss = false;
        float floorsToBoss = 0.0f;
        try {
            if (AbstractDungeon.getCurrRoom() != null) {
                isHardOrBoss = (AbstractDungeon.getCurrRoom() instanceof com.megacrit.cardcrawl.rooms.MonsterRoomElite) ||
                               (AbstractDungeon.getCurrRoom() instanceof com.megacrit.cardcrawl.rooms.MonsterRoomBoss);
            }
            if (!isHardOrBoss && AbstractDungeon.getMonsters() != null && AbstractDungeon.getMonsters().monsters != null) {
                for (AbstractMonster m : AbstractDungeon.getMonsters().monsters) {
                    if (m != null && !m.isDeadOrEscaped() && (m.type == AbstractMonster.EnemyType.ELITE || m.type == AbstractMonster.EnemyType.BOSS)) {
                        isHardOrBoss = true;
                        break;
                    }
                }
            }
            int actBossFloor = act == 1 ? 16 : (act == 2 ? 33 : (act == 3 ? 50 : 56));
            floorsToBoss = Math.max(0.0f, Math.min(1.0f, (float)(actBossFloor - floor) / 16.0f));
        } catch (Exception ignored) {}
        sb.append("\"floor\":").append(floor).append(',');
        sb.append("\"act\":").append(act).append(',');
        sb.append("\"is_hard_or_boss\":").append(isHardOrBoss).append(',');
        sb.append("\"floors_to_boss\":").append(String.format(java.util.Locale.US, "%.4f", floorsToBoss)).append(',');
        sb.append("\"ascension_level\":").append(AbstractDungeon.ascensionLevel).append(',');
        String encName = AbstractDungeon.lastCombatMetricKey != null ? AbstractDungeon.lastCombatMetricKey : "";
        sb.append("\"encounter_name\":\"").append(encName).append("\",");

        // Relics
        sb.append("\"relics\":[");
        if (p.relics != null) {
            boolean first = true;
            for (AbstractRelic r : p.relics) {
                if (r == null || r.relicId == null) continue;
                if (!first) sb.append(',');
                first = false;
                sb.append("{\"id\":\"").append(r.relicId).append("\",\"counter\":").append(r.counter).append('}');
            }
        }
        sb.append("],");

        // Potions
        sb.append("\"potions\":[");
        if (p.potions != null) {
            boolean first = true;
            for (AbstractPotion pot : p.potions) {
                if (pot == null) continue;
                if (!first) sb.append(',');
                first = false;
                boolean isEmpty = (pot instanceof PotionSlot);
                String potId = isEmpty ? "Potion Slot" : pot.ID;
                boolean reqTarget = !isEmpty && pot.targetRequired;
                boolean canUse = !isEmpty && pot.canUse();
                sb.append("{\"id\":\"").append(potId)
                  .append("\",\"target_required\":").append(reqTarget)
                  .append(",\"can_use\":").append(canUse).append('}');
            }
        }
        sb.append("],");

        // Combat State
        sb.append("\"combat_state\":{");
        sb.append("\"turn\":").append(AbstractDungeon.actionManager.turn).append(',');
        sb.append("\"energy_per_turn\":").append(p.energy != null ? p.energy.energyMaster : 3).append(',');
        int cardsPlayedThisTurn = (AbstractDungeon.actionManager != null && AbstractDungeon.actionManager.cardsPlayedThisTurn != null)
            ? AbstractDungeon.actionManager.cardsPlayedThisTurn.size() : 0;
        sb.append("\"cards_played_this_turn\":").append(cardsPlayedThisTurn).append(',');
        sb.append("\"cards_discarded_this_turn\":0,");
        sb.append("\"times_damaged\":").append(p.damagedThisCombat).append(',');

        // Player
        sb.append("\"player\":{");
        sb.append("\"current_hp\":").append(p.currentHealth).append(',');
        sb.append("\"max_hp\":").append(p.maxHealth).append(',');
        sb.append("\"block\":").append(p.currentBlock).append(',');
        sb.append("\"energy\":").append(EnergyPanel.getCurrentEnergy()).append(',');
        sb.append("\"flip_horizontal\":").append(p.flipHorizontal).append(',');
        sb.append("\"stance\":\"").append(p.stance != null ? p.stance.ID : "Neutral").append("\",");
        sb.append("\"powers\":").append(playerPowersJson(p));
        sb.append("},");

        // Piles
        sb.append("\"hand\":").append(cardsJson(p.hand != null ? p.hand.group : null)).append(',');
        sb.append("\"draw_pile\":").append(cardsJson(p.drawPile != null ? p.drawPile.group : null)).append(',');
        sb.append("\"discard_pile\":").append(cardsJson(p.discardPile != null ? p.discardPile.group : null)).append(',');
        sb.append("\"exhaust_pile\":").append(cardsJson(p.exhaustPile != null ? p.exhaustPile.group : null)).append(',');

        // Monsters
        sb.append("\"monsters\":[");
        List<AbstractMonster> living = StateEncoder.getLivingMonsters();
        boolean first = true;
        for (AbstractMonster m : living) {
            if (m == null) continue;
            if (!first) sb.append(',');
            first = false;
            sb.append(monsterJson(p, m));
        }
        sb.append("],");

        // RNGs
        sb.append("\"rngs\":{");
        sb.append("\"ai\":").append(rngJson(AbstractDungeon.aiRng)).append(',');
        sb.append("\"card_random\":").append(rngJson(AbstractDungeon.cardRandomRng)).append(',');
        sb.append("\"misc\":").append(rngJson(AbstractDungeon.miscRng)).append(',');
        sb.append("\"monster_hp\":").append(rngJson(AbstractDungeon.monsterHpRng)).append(',');
        sb.append("\"potion\":").append(rngJson(AbstractDungeon.potionRng)).append(',');
        sb.append("\"shuffle\":").append(rngJson(AbstractDungeon.shuffleRng));
        sb.append("}");

        sb.append('}'); // end combat_state
        sb.append('}'); // end root
        return sb.toString();
    }

    private static final java.util.Map<String, Field> FIELD_CACHE = new java.util.concurrent.ConcurrentHashMap<>();
    private static final Field NO_SUCH_FIELD;
    static {
        Field sentinel = null;
        try {
            sentinel = BossSnapshotBuilder.class.getDeclaredField("FIELD_CACHE");
        } catch (Throwable ignored) {}
        NO_SUCH_FIELD = sentinel;
    }

    private static Field getCachedField(Class<?> clazz, String fieldName) {
        if (clazz == null || fieldName == null) return null;
        String key = clazz.getName() + "#" + fieldName;
        Field f = FIELD_CACHE.get(key);
        if (f != null) {
            return (f == NO_SUCH_FIELD) ? null : f;
        }
        Class<?> current = clazz;
        while (current != null && current != Object.class) {
            try {
                f = current.getDeclaredField(fieldName);
                f.setAccessible(true);
                FIELD_CACHE.put(key, f);
                return f;
            } catch (NoSuchFieldException e) {
                current = current.getSuperclass();
            } catch (Throwable t) {
                break;
            }
        }
        if (NO_SUCH_FIELD != null) {
            FIELD_CACHE.put(key, NO_SUCH_FIELD);
        }
        return null;
    }

    private static int getIntField(AbstractMonster m, String fieldName, int fallback) {
        if (m == null) return fallback;
        try {
            Field f = getCachedField(m.getClass(), fieldName);
            if (f != null) {
                return f.getInt(m);
            }
        } catch (Throwable ignored) {}
        return fallback;
    }

    private static boolean getBooleanField(AbstractMonster m, String fieldName, boolean fallback) {
        if (m == null) return fallback;
        try {
            Field f = getCachedField(m.getClass(), fieldName);
            if (f != null) {
                return f.getBoolean(m);
            }
        } catch (Throwable ignored) {}
        return fallback;
    }

    public static String monsterJson(AbstractMonster m) {
        return monsterJson(AbstractDungeon.player, m);
    }

    private static boolean shouldHideIntents(AbstractPlayer p) {
        return p != null && p.hasRelic("Runic Dome");
    }

    private static boolean isPublicSpecialIntent(AbstractMonster.Intent intent) {
        if (intent == null) return false;
        String name = intent.name();
        return "STUN".equals(name) || "SLEEP".equals(name) || "ESCAPE".equals(name);
    }

    private static int visibleMoveHistorySize(AbstractPlayer p, AbstractMonster m) {
        if (m == null || m.moveHistory == null) return 0;
        int size = m.moveHistory.size();
        if (size > 0 && shouldHideIntents(p) && m.nextMove != -1) {
            Byte last = m.moveHistory.get(size - 1);
            if (last != null && last == m.nextMove) {
                return size - 1;
            }
        }
        return size;
    }

    private static int visibleMoveFromEnd(AbstractMonster m, int visibleSize, int offsetFromEnd) {
        int idx = visibleSize - 1 - offsetFromEnd;
        if (m == null || m.moveHistory == null || idx < 0 || idx >= m.moveHistory.size()) {
            return -1;
        }
        Byte move = m.moveHistory.get(idx);
        return move != null ? (int) move : -1;
    }

    private static String sanitizedIntentName(boolean hideIntents, AbstractMonster m, String nullFallback) {
        if (m == null || m.intent == null) {
            return hideIntents ? "UNKNOWN" : nullFallback;
        }
        if (hideIntents && !isPublicSpecialIntent(m.intent)) {
            return "UNKNOWN";
        }
        return m.intent.name();
    }

    public static String monsterJson(AbstractPlayer p, AbstractMonster m) {
        if (m == null) return "{}";
        boolean hideIntents = shouldHideIntents(p);
        int visibleSize = visibleMoveHistorySize(p, m);
        int lastMove = visibleMoveFromEnd(m, visibleSize, 0);
        int secondLastMove = visibleMoveFromEnd(m, visibleSize, 1);
        int moveId = hideIntents ? -1 : (int) m.nextMove;
        String intentName = sanitizedIntentName(hideIntents, m, "?");
        int intentDmg = hideIntents ? 0 : intentBaseDmg(m);
        int intentHits = hideIntents ? 0 : intentHits(m);
        int intentBlock = hideIntents ? 0 : intentBlockKnown(m);
        int intentSlimed = hideIntents ? 0 : intentSlimedKnown(m);
        StringBuilder sb = new StringBuilder(256);
        sb.append('{');
        sb.append("\"id\":\"").append(m.id != null ? m.id : "").append("\",");
        sb.append("\"draw_x\":").append(m.drawX).append(',');
        sb.append("\"current_hp\":").append(m.currentHealth).append(',');
        sb.append("\"max_hp\":").append(m.maxHealth).append(',');
        sb.append("\"block\":").append(m.currentBlock).append(',');
        sb.append("\"move_id\":").append(moveId).append(',');
        sb.append("\"last_move_id\":").append(lastMove).append(',');
        sb.append("\"second_last_move_id\":").append(secondLastMove).append(',');
        sb.append("\"intent\":\"").append(intentName).append("\",");
        sb.append("\"intent_dmg\":").append(intentDmg).append(',');
        sb.append("\"intent_hits\":").append(intentHits).append(',');
        sb.append("\"intent_block\":").append(intentBlock).append(',');
        sb.append("\"intent_slimed\":").append(intentSlimed).append(',');
        sb.append("\"powers\":").append(powersJson(m.powers));
        int miscInfo = getMonsterMiscInfo(p, m);
        if (miscInfo != 0) {
            sb.append(",\"misc_info\":").append(miscInfo);
        }
        sb.append('}');
        return sb.toString();
    }

    private static int intentBaseDmg(AbstractMonster m) {
        if (m == null) return 0;
        int baseDmg = m.getIntentBaseDmg();
        return baseDmg >= 0 ? baseDmg : 0;
    }

    private static int intentHits(AbstractMonster m) {
        if (m == null || intentBaseDmg(m) <= 0) return 0;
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

    private static int readPositiveIntField(Object obj, String fieldName, int fallback) {
        if (obj == null) return fallback;
        try {
            java.lang.reflect.Field f = obj.getClass().getDeclaredField(fieldName);
            f.setAccessible(true);
            int val = f.getInt(obj);
            return val > 0 ? val : fallback;
        } catch (Throwable ignored) {}
        return fallback;
    }

    private static int safeAscensionLevel() {
        try {
            return AbstractDungeon.ascensionLevel;
        } catch (Throwable ignored) {
            return 0;
        }
    }

    private static int intentBlockKnown(AbstractMonster m) {
        if (m == null || m.intent == null || m.id == null) return 0;
        int asc = safeAscensionLevel();
        if ("Champ".equals(m.id)) {
            return (m.intent == AbstractMonster.Intent.DEFEND_BUFF || m.intent == AbstractMonster.Intent.DEFEND)
                ? readPositiveIntField(m, "blockAmt", asc >= 19 ? 20 : (asc >= 9 ? 18 : 15))
                : 0;
        }
        return intentBlockForAscension(m, asc);
    }

    static int intentBlockForAscension(AbstractMonster m, int ascensionLevel) {
        if (m == null || m.intent == null || m.id == null) return 0;
        switch (m.id) {
            case "TheGuardian":
                return m.intent == AbstractMonster.Intent.DEFEND ? 9 : 0;
            case "SphericGuardian":
                if (m.intent == AbstractMonster.Intent.DEFEND) return ascensionLevel >= 17 ? 35 : 25;
                if (m.intent == AbstractMonster.Intent.ATTACK_DEFEND) return 15;
                return 0;
            case "Champ":
                return (m.intent == AbstractMonster.Intent.DEFEND_BUFF || m.intent == AbstractMonster.Intent.DEFEND)
                    ? (ascensionLevel >= 19 ? 20 : (ascensionLevel >= 9 ? 18 : 15))
                    : 0;
            case "BronzeAutomaton":
                return m.intent == AbstractMonster.Intent.DEFEND_BUFF ? (ascensionLevel >= 9 ? 12 : 9) : 0;
            case "TheCollector":
                return m.intent == AbstractMonster.Intent.DEFEND_BUFF
                    ? (ascensionLevel >= 19 ? 23 : (ascensionLevel >= 9 ? 18 : 15))
                    : 0;
            case "TimeEater":
                if (m.intent == AbstractMonster.Intent.DEFEND_DEBUFF) return 20;
                if (m.intent == AbstractMonster.Intent.BUFF) return ascensionLevel >= 19 ? 32 : 0;
                return 0;
            case "GremlinLeader":
                return m.intent == AbstractMonster.Intent.DEFEND_BUFF ? (ascensionLevel >= 18 ? 10 : 6) : 0;
            case "SpireShield":
                if (m.intent == AbstractMonster.Intent.DEFEND) return 30;
                if (m.intent == AbstractMonster.Intent.ATTACK_DEFEND) {
                    return ascensionLevel >= 18 ? 99 : Math.max(0, m.getIntentDmg());
                }
                return 0;
            case "JawWorm":
                if (m.intent == AbstractMonster.Intent.DEFEND_BUFF || m.intent == AbstractMonster.Intent.BUFF) {
                    return ascensionLevel >= 17 ? 9 : 6;
                }
                return m.intent == AbstractMonster.Intent.ATTACK_DEFEND ? 5 : 0;
            case "Centurion":
                return m.intent == AbstractMonster.Intent.DEFEND ? (ascensionLevel >= 17 ? 20 : 15) : 0;
            case "GremlinTsundere":
                return m.intent == AbstractMonster.Intent.DEFEND
                    ? (ascensionLevel >= 17 ? 11 : (ascensionLevel >= 7 ? 8 : 7))
                    : 0;
            case "Mugger":
                return m.intent == AbstractMonster.Intent.DEFEND ? (ascensionLevel >= 17 ? 17 : 11) : 0;
            case "WrithingMass":
                return m.intent == AbstractMonster.Intent.ATTACK_DEFEND ? (ascensionLevel >= 2 ? 16 : 15) : 0;
            case "Hexaghost":
                return m.intent == AbstractMonster.Intent.DEFEND_BUFF ? 12 : 0;
            case "Looter":
                return m.intent == AbstractMonster.Intent.DEFEND ? 6 : 0;
            case "BronzeOrb":
                return m.intent == AbstractMonster.Intent.DEFEND ? 12 : 0;
            case "BanditBear":
                return m.intent == AbstractMonster.Intent.ATTACK_DEFEND ? 9 : 0;
            case "Darkling":
                return (!m.halfDead && m.currentHealth > 0
                    && (m.intent == AbstractMonster.Intent.DEFEND || m.intent == AbstractMonster.Intent.DEFEND_BUFF))
                    ? 12
                    : 0;
            case "Deca":
                return (m.intent == AbstractMonster.Intent.DEFEND || m.intent == AbstractMonster.Intent.DEFEND_BUFF)
                    ? 16
                    : 0;
            default:
                return 0;
        }
    }

    private static int intentSlimedKnown(AbstractMonster m) {
        if (m == null || m.id == null) return 0;
        int asc = safeAscensionLevel();
        if ("SlimeBoss".equals(m.id)
            && (m.intent == AbstractMonster.Intent.STRONG_DEBUFF || m.intent == AbstractMonster.Intent.DEBUFF)) {
            return asc >= 19 ? 5 : 3;
        }
        if (m.intent == AbstractMonster.Intent.ATTACK_DEBUFF) {
            if ("AcidSlime_L".equals(m.id) || "SpikeSlime_L".equals(m.id)) return 2;
            if ("AcidSlime_M".equals(m.id) || "SpikeSlime_M".equals(m.id)) return 1;
        }
        if (m.intent != AbstractMonster.Intent.DEBUFF) return 0;
        if (m.id.startsWith("Sentry")) return asc >= 18 ? 3 : 2;
        if ("Repulsor".equals(m.id)) return 2;
        return 0;
    }

    private static boolean hasExecutedMove(AbstractMonster m, int visibleSize, byte targetMove) {
        if (m == null || m.moveHistory == null) return false;
        int limit = Math.min(visibleSize, m.moveHistory.size());
        for (int idx = 0; idx < limit; idx++) {
            Byte move = m.moveHistory.get(idx);
            if (move != null && move == targetMove) {
                return true;
            }
        }
        return false;
    }

    private static int countExecutedMove(AbstractMonster m, int visibleSize, byte targetMove) {
        if (m == null || m.moveHistory == null) return 0;
        int limit = Math.min(visibleSize, m.moveHistory.size());
        int count = 0;
        for (int idx = 0; idx < limit; idx++) {
            Byte move = m.moveHistory.get(idx);
            if (move != null && move == targetMove) {
                count++;
            }
        }
        return count;
    }

    public static int getMonsterMiscInfo(AbstractMonster m) {
        return getMonsterMiscInfo(AbstractDungeon.player, m);
    }

    public static int getMonsterMiscInfo(AbstractPlayer p, AbstractMonster m) {
        if (m == null) return 0;
        String id = m.id != null ? m.id : "";

        // 1. Hexaghost: orbActiveCount (0..6) cycle counter
        if ("Hexaghost".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.exordium.Hexaghost)) {
            return getIntField(m, "orbActiveCount", 0);
        }

        // 2. BookOfStabbing: multi-stab hit counter (reflect stabCount, fallback to moveHistory)
        if ("BookOfStabbing".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.city.BookOfStabbing)) {
            if (shouldHideIntents(p)) {
                int visibleSize = visibleMoveHistorySize(p, m);
                int count = 1 + countExecutedMove(m, visibleSize, (byte) 1);
                return count;
            }
            int stabCount = getIntField(m, "stabCount", -1);
            if (stabCount > 0) return stabCount;
            if (m.moveHistory != null) {
                int count = 1;
                for (Byte move : m.moveHistory) {
                    if (move != null && move == 1) count++;
                }
                if (m.nextMove == 1) count++;
                return count;
            }
            return 1;
        }

        // 3. GremlinWizard: charge count before Ultimate Blast (reflect currentCharge)
        if ("GremlinWizard".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.exordium.GremlinWizard)) {
            return getIntField(m, "currentCharge", 0);
        }

        // 4. Champ: phase 2 enrage & defensive stance count
        // Under Runic Dome, Champ.getMove() pre-mutates thresholdReached and forgeTimes
        // before the telegraphed move executes; derive both strictly from visible moveHistory.
        if ("Champ".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.city.Champ)) {
            if (shouldHideIntents(p)) {
                int visibleSize = visibleMoveHistorySize(p, m);
                boolean phase2 = hasExecutedMove(m, visibleSize, (byte) 7);
                int forgeTimes = countExecutedMove(m, visibleSize, (byte) 2);
                return (phase2 ? 4 : 0) | (forgeTimes & 0x3);
            }
            boolean phase2 = getBooleanField(m, "thresholdReached", false);
            if (!phase2) {
                phase2 = getBooleanField(m, "phase2", false);
            }
            if (!phase2 && m.maxHealth > 0 && m.currentHealth <= m.maxHealth / 2) {
                phase2 = true;
            }
            int forgeTimes = getIntField(m, "forgeTimes", 0);
            return (phase2 ? 4 : 0) | (forgeTimes & 0x3);
        }

        // 5. TimeEater: half-HP haste usage flag
        // Under Runic Dome, TimeEater.getMove() pre-mutates usedHaste before HASTE (5) executes.
        if ("TimeEater".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.beyond.TimeEater)) {
            if (shouldHideIntents(p)) {
                int visibleSize = visibleMoveHistorySize(p, m);
                return hasExecutedMove(m, visibleSize, (byte) 5) ? 1 : 0;
            }
            return getBooleanField(m, "usedHaste", false) ? 1 : 0;
        }

        // 6. BronzeOrb: stasis card steal flag (do NOT read hidden usedStasis under Runic Dome)
        if ("BronzeOrb".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.city.BronzeOrb)) {
            if (shouldHideIntents(p)) {
                int visibleSize = visibleMoveHistorySize(p, m);
                return (m.hasPower("Stasis") || hasExecutedMove(m, visibleSize, (byte) 3)) ? 1 : 0;
            }
            boolean usedStasis = getBooleanField(m, "usedStasis", false);
            if (usedStasis || m.hasPower("Stasis")) {
                return 1;
            }
            return 0;
        }

        // 7. RedSlaver: entangle usage flag (reflect usedEntangle)
        if ("SlaverRed".equals(id) || "RedSlaver".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.exordium.SlaverRed)) {
            return getBooleanField(m, "usedEntangle", false) ? 1 : 0;
        }

        // 8. WrithingMass: parasite implant usage flag (reflect usedMegaDebuff or usedImplant)
        if ("WrithingMass".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.beyond.WrithingMass)) {
            boolean usedImplant = getBooleanField(m, "usedMegaDebuff", false) || getBooleanField(m, "usedImplant", false);
            return usedImplant ? 1 : 0;
        }

        // 9. Spiker: thorn buff usage count (reflect thornsCount)
        if ("Spiker".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.beyond.Spiker)) {
            return getIntField(m, "thornsCount", 0);
        }

        // 10. BronzeAutomaton: numTurns (0..4) charge counter before Hyperbeam
        // Under Runic Dome, BronzeAutomaton.getMove() resets numTurns when Hyperbeam (2) is rolled
        // and increments it on FLAIL (1) / BOOST (5); replay only visible executed moves.
        if ("BronzeAutomaton".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.city.BronzeAutomaton)) {
            if (shouldHideIntents(p)) {
                int visibleSize = visibleMoveHistorySize(p, m);
                int numTurns = 0;
                if (m.moveHistory != null) {
                    int limit = Math.min(visibleSize, m.moveHistory.size());
                    for (int idx = 0; idx < limit; idx++) {
                        Byte move = m.moveHistory.get(idx);
                        if (move == null) continue;
                        if (move == 4 || move == 2 || move == 3) {
                            numTurns = 0;
                        } else if (move == 1 || move == 5) {
                            numTurns = Math.min(4, numTurns + 1);
                        }
                    }
                }
                return numTurns;
            }
            return getIntField(m, "numTurns", 0);
        }

        // Lagavulin: isOut (bit 4) | (debuffTurnCount & 0xF)
        if ("Lagavulin".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.exordium.Lagavulin)) {
            boolean isOut = getBooleanField(m, "isOut", false);
            int debuffTurnCount = getIntField(m, "debuffTurnCount", 0);
            return (isOut ? 16 : 0) | (debuffTurnCount & 0xF);
        }

        // 11. AwakenedOne: phase 2 flag (no Unawakened power)
        if ("AwakenedOne".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.beyond.AwakenedOne)) {
            if (!m.hasPower("Unawakened")) {
                return 1;
            }
            return 0;
        }

        // 12. Lice: bite damage roll
        if ("LouseNormal".equals(id) || "FuzzyLouseNormal".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.exordium.LouseNormal)) {
            return getIntField(m, "biteDamage", 0);
        }
        if ("LouseDefensive".equals(id) || "FuzzyLouseDefensive".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.exordium.LouseDefensive)) {
            return getIntField(m, "biteDamage", 0);
        }

        // 13. Darkling: nip damage roll
        if ("Darkling".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.beyond.Darkling)) {
            return getIntField(m, "nipDmg", 0);
        }

        // 14. TheGuardian: mode shift damage threshold (30 base, increments by 10)
        if ("TheGuardian".equals(id) || (m instanceof com.megacrit.cardcrawl.monsters.exordium.TheGuardian)) {
            return getIntField(m, "dmgThreshold", 30);
        }

        // 15. Looter & Mugger: stolen gold tracking
        if ("Looter".equals(id) || "Mugger".equals(id)
                || (m instanceof com.megacrit.cardcrawl.monsters.exordium.Looter)
                || (m instanceof com.megacrit.cardcrawl.monsters.city.Mugger)) {
            return getIntField(m, "stolenGold", 0);
        }

        return 0;
    }

    private static String cardsJson(ArrayList<AbstractCard> cards) {
        StringBuilder sb = new StringBuilder(512);
        sb.append('[');
        if (cards != null) {
            boolean first = true;
            for (AbstractCard c : cards) {
                if (c == null) continue;
                if (!first) sb.append(',');
                first = false;
                sb.append('{');
                sb.append("\"id\":\"").append(c.cardID).append("\",");
                sb.append("\"cost\":").append(c.freeToPlayOnce ? 0 : c.costForTurn).append(',');
                sb.append("\"upgrades\":").append(c.timesUpgraded).append(',');
                sb.append("\"misc\":").append(c.misc);
                sb.append('}');
            }
        }
        sb.append(']');
        return sb.toString();
    }

    private static String playerPowersJson(AbstractPlayer p) {
        StringBuilder sb = new StringBuilder(256);
        sb.append('[');
        boolean first = true;
        if (p.powers != null) {
            for (AbstractPower pow : p.powers) {
                if (pow == null || pow.ID == null) continue;
                if (!first) sb.append(',');
                first = false;
                sb.append('{');
                sb.append("\"id\":\"").append(pow.ID).append("\",");
                sb.append("\"amount\":").append(pow.amount);
                sb.append('}');
            }
        }
        if (p.stance != null && !"Neutral".equals(p.stance.ID) && !"None".equals(p.stance.ID)) {
            if (!first) sb.append(',');
            first = false;
            sb.append('{');
            sb.append("\"id\":\"").append(p.stance.ID).append("\",");
            sb.append("\"amount\":1");
            sb.append('}');
        }
        sb.append(']');
        return sb.toString();
    }

    private static String powersJson(ArrayList<AbstractPower> powers) {
        StringBuilder sb = new StringBuilder(256);
        sb.append('[');
        if (powers != null) {
            boolean first = true;
            for (AbstractPower pow : powers) {
                if (pow == null || pow.ID == null) continue;
                if (!first) sb.append(',');
                first = false;
                sb.append('{');
                sb.append("\"id\":\"").append(pow.ID).append("\",");
                sb.append("\"amount\":").append(pow.amount);
                if (pow instanceof com.megacrit.cardcrawl.powers.StasisPower) {
                    AbstractCard c = getStasisCard((com.megacrit.cardcrawl.powers.StasisPower) pow);
                    if (c != null) {
                        sb.append(",\"card\":{")
                          .append("\"id\":\"").append(c.cardID).append("\",")
                          .append("\"cost\":").append(c.costForTurn).append(',')
                          .append("\"upgrades\":").append(c.timesUpgraded).append(',')
                          .append("\"misc\":").append(c.misc)
                          .append('}');
                    }
                }
                sb.append('}');
            }
        }
        sb.append(']');
        return sb.toString();
    }

    private static AbstractCard getStasisCard(com.megacrit.cardcrawl.powers.StasisPower stasis) {
        try {
            Field f = com.megacrit.cardcrawl.powers.StasisPower.class.getDeclaredField("card");
            f.setAccessible(true);
            return (AbstractCard) f.get(stasis);
        } catch (Throwable t) {
            return null;
        }
    }

    private static String rngJson(com.megacrit.cardcrawl.random.Random rng) {
        if (rng == null || rng.random == null) return "{}";
        return "{\"counter\":" + rng.counter +
               ",\"seed0\":\"" + Long.toUnsignedString(rng.random.getState(0)) + "\"" +
               ",\"seed1\":\"" + Long.toUnsignedString(rng.random.getState(1)) + "\"}";
    }

    public static final int DIRECT_REQ_MAGIC_V2 = 0x53545332;
    public static final int DIRECT_HEADER_BYTES = 68;
    private static final int FLAG_FLAT_MODE = 0x01;
    private static final int FLAG_HAS_PRIOR = 0x02;
    private static final int FLAG_HAS_RNG_STATE = 0x04;
    private static final int FLAG_HAS_IS_HARD_OR_BOSS = 0x08;
    private static final int FLAG_IS_HARD_OR_BOSS_VAL = 0x10;
    private static final int FLAG_HAS_FLOORS_TO_BOSS = 0x20;
    private static final int FLAG_HAS_PLAYER_FACING = 0x40;
    private static final int FLAG_HAS_V2_EXT = 0x80;
    private static final int CARD_COST_NONE = -99;

    private static void putDirectStr(ByteBuffer buf, String s) {
        if (s == null || s.isEmpty()) {
            buf.putShort((short) 0);
            return;
        }
        int len = s.length();
        boolean ascii = true;
        for (int i = 0; i < len; i++) {
            if (s.charAt(i) > 0x7F) {
                ascii = false;
                break;
            }
        }
        if (ascii) {
            int n = Math.min(len, 65535);
            buf.putShort((short) n);
            for (int i = 0; i < n; i++) {
                buf.put((byte) s.charAt(i));
            }
        } else {
            byte[] utf8 = s.getBytes(StandardCharsets.UTF_8);
            int n = Math.min(utf8.length, 65535);
            buf.putShort((short) n);
            buf.put(utf8, 0, n);
        }
    }

    private static void putDirectRng(ByteBuffer buf, com.megacrit.cardcrawl.random.Random rng) {
        if (rng == null || rng.random == null) {
            buf.putLong(0L);
            buf.putLong(0L);
            buf.putLong(0L);
        } else {
            buf.putLong((long) rng.counter);
            buf.putLong(rng.random.getState(0));
            buf.putLong(rng.random.getState(1));
        }
    }

    private static void putDirectCards(ByteBuffer buf, ArrayList<AbstractCard> cards) {
        if (cards == null) {
            buf.putShort((short) 0);
            return;
        }
        int n = Math.min(cards.size(), 512);
        buf.putShort((short) n);
        for (int i = 0; i < n; i++) {
            AbstractCard c = cards.get(i);
            putDirectStr(buf, c != null && c.cardID != null ? c.cardID : "");
            buf.putInt(c != null ? c.timesUpgraded : 0);
            buf.putInt(c != null ? (c.freeToPlayOnce ? 0 : c.costForTurn) : CARD_COST_NONE);
        }
    }

    private static void collectDirectCardMisc(
        ArrayList<AbstractCard> cards,
        int pileId,
        List<int[]> outEntries
    ) {
        if (cards == null) return;
        int n = Math.min(cards.size(), 512);
        for (int i = 0; i < n; i++) {
            AbstractCard c = cards.get(i);
            if (c != null && c.misc != 0) {
                outEntries.add(new int[]{pileId, i, c.misc});
            }
        }
    }

    public static int writeDirect(
        AbstractPlayer p,
        ByteBuffer reqBuf,
        float[] prior,
        int simulations,
        boolean flatMode
    ) {
        reqBuf.order(ByteOrder.LITTLE_ENDIAN);
        reqBuf.clear();
        for (int i = 0; i < DIRECT_HEADER_BYTES; i++) {
            reqBuf.put((byte) 0);
        }

        int act = Math.max(1, AbstractDungeon.actNum);
        int floor = AbstractDungeon.floorNum;
        boolean isHardOrBoss = false;
        float floorsToBoss = 0.0f;
        try {
            if (AbstractDungeon.getCurrRoom() != null) {
                isHardOrBoss = (AbstractDungeon.getCurrRoom() instanceof com.megacrit.cardcrawl.rooms.MonsterRoomElite) ||
                               (AbstractDungeon.getCurrRoom() instanceof com.megacrit.cardcrawl.rooms.MonsterRoomBoss);
            }
            if (!isHardOrBoss && AbstractDungeon.getMonsters() != null && AbstractDungeon.getMonsters().monsters != null) {
                for (AbstractMonster m : AbstractDungeon.getMonsters().monsters) {
                    if (m != null && !m.isDeadOrEscaped() && (m.type == AbstractMonster.EnemyType.ELITE || m.type == AbstractMonster.EnemyType.BOSS)) {
                        isHardOrBoss = true;
                        break;
                    }
                }
            }
            int actBossFloor = act == 1 ? 16 : (act == 2 ? 33 : (act == 3 ? 50 : 56));
            floorsToBoss = Math.max(0.0f, Math.min(1.0f, (float) (actBossFloor - floor) / 16.0f));
        } catch (Exception e) {
            System.err.println("[STS-AI][WARN] writeDirect room/floor probe failed: " + e.getMessage());
        }

        int flags = FLAG_HAS_RNG_STATE | FLAG_HAS_IS_HARD_OR_BOSS | FLAG_HAS_FLOORS_TO_BOSS
            | FLAG_HAS_PLAYER_FACING | FLAG_HAS_V2_EXT;
        if (flatMode) flags |= FLAG_FLAT_MODE;
        if (isHardOrBoss) flags |= FLAG_IS_HARD_OR_BOSS_VAL;
        if (prior != null && prior.length >= SearchClient.ACTION_DIM) {
            flags |= FLAG_HAS_PRIOR;
            for (int i = 0; i < SearchClient.ACTION_DIM; i++) {
                float v = prior[i];
                reqBuf.putFloat(Float.isFinite(v) ? v : 0.0f);
            }
        }

        // 6 RNG channels
        putDirectRng(reqBuf, AbstractDungeon.aiRng);
        putDirectRng(reqBuf, AbstractDungeon.cardRandomRng);
        putDirectRng(reqBuf, AbstractDungeon.miscRng);
        putDirectRng(reqBuf, AbstractDungeon.monsterHpRng);
        putDirectRng(reqBuf, AbstractDungeon.potionRng);
        putDirectRng(reqBuf, AbstractDungeon.shuffleRng);

        // Relics
        if (p.relics != null) {
            int nRelics = Math.min(p.relics.size(), 256);
            reqBuf.putShort((short) nRelics);
            for (int i = 0; i < nRelics; i++) {
                AbstractRelic r = p.relics.get(i);
                putDirectStr(reqBuf, r != null && r.relicId != null ? r.relicId : "");
                reqBuf.putInt(r != null ? r.counter : -1);
            }
        } else {
            reqBuf.putShort((short) 0);
        }

        // Potions
        if (p.potions != null) {
            int nPots = Math.min(p.potions.size(), 16);
            reqBuf.putShort((short) nPots);
            for (int i = 0; i < nPots; i++) {
                AbstractPotion pot = p.potions.get(i);
                boolean isEmpty = (pot == null) || (pot instanceof PotionSlot);
                putDirectStr(reqBuf, isEmpty || pot.ID == null ? "Potion Slot" : pot.ID);
            }
        } else {
            reqBuf.putShort((short) 0);
        }

        // Player powers + stance
        int stanceExtra = (p.stance != null && !"Neutral".equals(p.stance.ID) && !"None".equals(p.stance.ID)) ? 1 : 0;
        int nPow = (p.powers != null ? Math.min(p.powers.size(), 120) : 0);
        reqBuf.putShort((short) (nPow + stanceExtra));
        for (int i = 0; i < nPow; i++) {
            AbstractPower pow = p.powers.get(i);
            putDirectStr(reqBuf, pow != null && pow.ID != null ? pow.ID : "");
            reqBuf.putInt(pow != null ? pow.amount : 0);
        }
        if (stanceExtra == 1) {
            putDirectStr(reqBuf, p.stance.ID);
            reqBuf.putInt(1);
        }

        // Card piles
        ArrayList<AbstractCard> handCards = p.hand != null ? p.hand.group : null;
        ArrayList<AbstractCard> drawCards = p.drawPile != null ? p.drawPile.group : null;
        ArrayList<AbstractCard> discardCards = p.discardPile != null ? p.discardPile.group : null;
        ArrayList<AbstractCard> exhaustCards = p.exhaustPile != null ? p.exhaustPile.group : null;
        putDirectCards(reqBuf, handCards);
        putDirectCards(reqBuf, drawCards);
        putDirectCards(reqBuf, discardCards);
        putDirectCards(reqBuf, exhaustCards);

        // Monsters
        List<AbstractMonster> living = StateEncoder.getLivingMonsters();
        int nMon = living != null ? Math.min(living.size(), 8) : 0;
        reqBuf.putShort((short) nMon);
        final boolean hideIntents = shouldHideIntents(p);
        List<Integer> stasisMonsterIndices = new ArrayList<>();
        List<AbstractCard> stasisCards = new ArrayList<>();
        for (int i = 0; i < nMon; i++) {
            AbstractMonster m = living.get(i);
            int visibleSize = visibleMoveHistorySize(p, m);
            int lastMove = visibleMoveFromEnd(m, visibleSize, 0);
            int secondLastMove = visibleMoveFromEnd(m, visibleSize, 1);
            boolean alive = m.currentHealth > 0 && !m.isDeadOrEscaped() && !m.halfDead;

            putDirectStr(reqBuf, m.id != null ? m.id : "");
            reqBuf.putInt(m.currentHealth);
            reqBuf.putInt(Math.max(1, m.maxHealth));
            reqBuf.putInt(m.currentBlock);
            reqBuf.put((byte) (alive ? 1 : 0));
            putDirectStr(reqBuf, sanitizedIntentName(hideIntents, m, "UNKNOWN"));
            reqBuf.putInt(hideIntents ? 0 : intentBaseDmg(m));
            reqBuf.putInt(hideIntents ? 0 : intentHits(m));
            reqBuf.putInt(hideIntents ? 0 : intentBlockKnown(m));
            reqBuf.putInt(hideIntents ? 0 : intentSlimedKnown(m));
            reqBuf.putInt(hideIntents ? -1 : (int) m.nextMove);
            reqBuf.putInt(lastMove);
            reqBuf.putInt(secondLastMove);
            reqBuf.putInt(getMonsterMiscInfo(p, m));

            int mpCnt = (m.powers != null ? Math.min(m.powers.size(), 64) : 0);
            reqBuf.putShort((short) mpCnt);
            for (int j = 0; j < mpCnt; j++) {
                AbstractPower mp = m.powers.get(j);
                putDirectStr(reqBuf, mp != null && mp.ID != null ? mp.ID : "");
                reqBuf.putInt(mp != null ? mp.amount : 0);
                if (mp instanceof com.megacrit.cardcrawl.powers.StasisPower) {
                    AbstractCard sc = getStasisCard((com.megacrit.cardcrawl.powers.StasisPower) mp);
                    if (sc != null) {
                        stasisMonsterIndices.add(i);
                        stasisCards.add(sc);
                    }
                }
            }
        }

        // V2 extension payload (times_damaged, StasisPower stolen cards, card misc values)
        reqBuf.putInt(p.damagedThisCombat);
        int nStasis = Math.min(stasisCards.size(), 16);
        reqBuf.putShort((short) nStasis);
        for (int i = 0; i < nStasis; i++) {
            AbstractCard sc = stasisCards.get(i);
            reqBuf.putShort((short) stasisMonsterIndices.get(i).intValue());
            putDirectStr(reqBuf, sc.cardID != null ? sc.cardID : "");
            reqBuf.putInt(sc.timesUpgraded);
            reqBuf.putInt(sc.freeToPlayOnce ? 0 : sc.costForTurn);
            reqBuf.putInt(sc.misc);
        }
        List<int[]> cardMiscEntries = new ArrayList<>();
        collectDirectCardMisc(handCards, 0, cardMiscEntries);
        collectDirectCardMisc(drawCards, 1, cardMiscEntries);
        collectDirectCardMisc(discardCards, 2, cardMiscEntries);
        collectDirectCardMisc(exhaustCards, 3, cardMiscEntries);
        int nMisc = Math.min(cardMiscEntries.size(), 512);
        reqBuf.putShort((short) nMisc);
        for (int i = 0; i < nMisc; i++) {
            int[] e = cardMiscEntries.get(i);
            reqBuf.put((byte) e[0]);
            reqBuf.putShort((short) e[1]);
            reqBuf.putInt(e[2]);
        }

        int payloadBytes = reqBuf.position();
        int cardsPlayedThisTurn = (AbstractDungeon.actionManager != null && AbstractDungeon.actionManager.cardsPlayedThisTurn != null)
            ? AbstractDungeon.actionManager.cardsPlayedThisTurn.size() : 0;
        reqBuf.putInt(0, DIRECT_REQ_MAGIC_V2);
        reqBuf.putInt(4, payloadBytes);
        reqBuf.put(8, (byte) 2);
        reqBuf.put(9, (byte) flags);
        reqBuf.putShort(10, (short) Math.max(0, Math.min(20, AbstractDungeon.ascensionLevel)));
        reqBuf.putInt(12, Math.max(1, simulations));
        reqBuf.putLong(16, Settings.seed != null ? Settings.seed : 42L);
        reqBuf.putInt(24, floor);
        reqBuf.putInt(28, act);
        reqBuf.putInt(32, AbstractDungeon.actionManager != null ? AbstractDungeon.actionManager.turn : 1);
        reqBuf.putFloat(36, floorsToBoss);
        reqBuf.putInt(40, p.flipHorizontal ? 0 : 1);
        reqBuf.putInt(44, p.currentHealth);
        reqBuf.putInt(48, Math.max(1, p.maxHealth));
        reqBuf.putInt(52, p.currentBlock);
        reqBuf.putInt(56, EnergyPanel.getCurrentEnergy());
        reqBuf.putInt(60, p.energy != null ? p.energy.energyMaster : 3);
        reqBuf.putInt(64, cardsPlayedThisTurn);
        reqBuf.position(payloadBytes);
        return payloadBytes;
    }

    /**
     * Appends the V3 lightweight {@code CombatRunContext} trailer to an already-written V2 DirectByteBuffer
     * and upgrades its header version byte from {@code 2} to {@code 3}.
     */
    public static int appendDirectV3Trailer(
        ByteBuffer reqBuf,
        int gold,
        int keysMask,
        String bossKey,
        List<UnifiedEncoder.CardData> masterDeck,
        int nRoutes,
        int[][] routeInts,
        float[][] routeFeats
    ) {
        return appendDirectV3TrailerImpl(
            reqBuf, gold, keysMask, bossKey, masterDeck, nRoutes, routeInts, routeFeats,
            false, 0, 0, 0, null, null
        );
    }

    /**
     * Overloaded V3 trailer appending optional trailing {@code 0x53545334} run-context metadata
     * (shop purge count, emerald flame elite flag, Act 3 A20 double-boss pending flag, and master
     * deck {@code (timesUpgraded, misc)} pairs). Keeps header version byte {@code 3}.
     */
    public static int appendDirectV3Trailer(
        ByteBuffer reqBuf,
        int gold,
        int keysMask,
        String bossKey,
        List<UnifiedEncoder.CardData> masterDeck,
        int nRoutes,
        int[][] routeInts,
        float[][] routeFeats,
        int removalCount,
        int isFlameElite,
        int act3SecondBossPending,
        int[] masterTimesUpgraded,
        int[] masterMisc
    ) {
        return appendDirectV3TrailerImpl(
            reqBuf, gold, keysMask, bossKey, masterDeck, nRoutes, routeInts, routeFeats,
            true, removalCount, isFlameElite, act3SecondBossPending, masterTimesUpgraded, masterMisc
        );
    }

    private static int appendDirectV3TrailerImpl(
        ByteBuffer reqBuf,
        int gold,
        int keysMask,
        String bossKey,
        List<UnifiedEncoder.CardData> masterDeck,
        int nRoutes,
        int[][] routeInts,
        float[][] routeFeats,
        boolean appendV3Ext,
        int removalCount,
        int isFlameElite,
        int act3SecondBossPending,
        int[] masterTimesUpgraded,
        int[] masterMisc
    ) {
        if (reqBuf == null || reqBuf.position() < DIRECT_HEADER_BYTES) {
            throw new IllegalArgumentException("appendDirectV3Trailer requires a written V2 payload");
        }
        reqBuf.order(ByteOrder.LITTLE_ENDIAN);
        String safeBoss = bossKey != null ? bossKey : "";
        int take = Math.max(0, Math.min(7, nRoutes));
        // Reserve room for gold(4) + keys(1) + boss(2+len) + deckCnt(2) + routeCnt(1) + routes(take*112) + optional V4 ext
        int extBaseReserve = appendV3Ext ? 12 : 0;
        int minFixed = 4 + 1 + 2 + safeBoss.length() * 3 + 2 + 1 + take * 112 + extBaseReserve;
        if (reqBuf.remaining() < minFixed) {
            take = 0;
            minFixed = 4 + 1 + 2 + safeBoss.length() * 3 + 2 + 1 + extBaseReserve;
            if (reqBuf.remaining() < minFixed) {
                if (reqBuf.remaining() < 4 + 1 + 2 + safeBoss.length() * 3 + 2 + 1) {
                    throw new IllegalArgumentException("appendDirectV3Trailer buffer overflow: remaining=" + reqBuf.remaining());
                }
            }
        }
        reqBuf.putInt(gold);
        reqBuf.put((byte) (keysMask & 0x07));
        putDirectStr(reqBuf, safeBoss);
        int writtenDeck = 0;
        int maxDeckBytes = Math.max(0, reqBuf.remaining() - (2 + 1 + take * 112 + extBaseReserve));
        if (masterDeck == null || maxDeckBytes < 32) {
            reqBuf.putShort((short) 0);
        } else {
            int nDeck = Math.min(masterDeck.size(), 512);
            int deckCountPos = reqBuf.position();
            reqBuf.putShort((short) 0);
            for (int i = 0; i < nDeck; i++) {
                UnifiedEncoder.CardData cd = masterDeck.get(i);
                String cname = (cd != null && cd.name != null) ? cd.name : "";
                int needBytes = 2 + cname.length() * 3 + 8;
                int extReserve = appendV3Ext ? (12 + (writtenDeck + 1) * 4) : 0;
                if (reqBuf.remaining() < needBytes + 1 + take * 112 + extReserve) {
                    break;
                }
                putDirectStr(reqBuf, cname);
                reqBuf.putInt(cd != null && cd.upgraded ? 1 : 0);
                reqBuf.putInt(CARD_COST_NONE);
                writtenDeck++;
            }
            reqBuf.putShort(deckCountPos, (short) writtenDeck);
        }
        reqBuf.put((byte) take);
        for (int k = 0; k < take; k++) {
            int[] ri = (routeInts != null && k < routeInts.length && routeInts[k] != null) ? routeInts[k] : null;
            float[] rf = (routeFeats != null && k < routeFeats.length && routeFeats[k] != null) ? routeFeats[k] : null;
            for (int j = 0; j < 4; j++) {
                reqBuf.putInt(ri != null && j < ri.length ? ri[j] : 0);
            }
            for (int j = 0; j < 24; j++) {
                float fv = (rf != null && j < rf.length) ? rf[j] : 0.0f;
                reqBuf.putFloat(Float.isFinite(fv) ? fv : 0.0f);
            }
        }
        if (appendV3Ext && reqBuf.remaining() >= 12 + writtenDeck * 4) {
            reqBuf.putInt(0x53545334);
            reqBuf.putInt(Math.max(0, removalCount));
            reqBuf.put((byte) (isFlameElite & 0x01));
            reqBuf.put((byte) (act3SecondBossPending & 0x01));
            reqBuf.putShort((short) writtenDeck);
            for (int i = 0; i < writtenDeck; i++) {
                int tu = (masterTimesUpgraded != null && i < masterTimesUpgraded.length)
                    ? masterTimesUpgraded[i]
                    : ((masterDeck != null && i < masterDeck.size() && masterDeck.get(i) != null) ? masterDeck.get(i).timesUpgraded : 0);
                int mc = (masterMisc != null && i < masterMisc.length)
                    ? masterMisc[i]
                    : ((masterDeck != null && i < masterDeck.size() && masterDeck.get(i) != null) ? masterDeck.get(i).misc : 0);
                reqBuf.putShort((short) Math.max(Short.MIN_VALUE, Math.min(Short.MAX_VALUE, tu)));
                reqBuf.putShort((short) Math.max(Short.MIN_VALUE, Math.min(Short.MAX_VALUE, mc)));
            }
        }
        int finalPayloadBytes = reqBuf.position();
        reqBuf.putInt(4, finalPayloadBytes);
        reqBuf.put(8, (byte) 3);
        reqBuf.position(finalPayloadBytes);
        return finalPayloadBytes;
    }

    /**
     * Wave 1A: Zero-copy binary V3 DirectByteBuffer carrying full combat-invariant macro context
     * ({@code gold, keys, bossKey, masterDeck, routeSummary[0..7]}) so live Rust IS-Tree leaves
     * evaluate in exact full-run {@code mode=1} parity with training.
     */
    public static int writeDirectV3(
        AbstractPlayer p,
        ByteBuffer reqBuf,
        float[] prior,
        int simulations,
        boolean flatMode
    ) {
        if (p == null) {
            throw new IllegalArgumentException("AbstractPlayer is null");
        }
        writeDirect(p, reqBuf, prior, simulations, flatMode);
        int keysMask = (Settings.hasRubyKey ? 1 : 0)
            | (Settings.hasEmeraldKey ? 2 : 0)
            | (Settings.hasSapphireKey ? 4 : 0);
        String bossKey = AbstractDungeon.bossKey != null ? AbstractDungeon.bossKey : "";
        List<UnifiedEncoder.CardData> masterCards = new ArrayList<>();
        int deckCap = (p.masterDeck != null && p.masterDeck.group != null) ? p.masterDeck.group.size() : 0;
        int[] masterTimesUpgraded = new int[deckCap];
        int[] masterMisc = new int[deckCap];
        int deckIdx = 0;
        if (p.masterDeck != null && p.masterDeck.group != null) {
            for (AbstractCard c : p.masterDeck.group) {
                if (c != null) {
                    masterCards.add(new UnifiedEncoder.CardData(c.cardID, c.upgraded, null, c.misc, c.timesUpgraded));
                    masterTimesUpgraded[deckIdx] = c.timesUpgraded;
                    masterMisc[deckIdx] = c.misc;
                    deckIdx++;
                }
            }
        }
        if (deckIdx < deckCap) {
            masterTimesUpgraded = java.util.Arrays.copyOf(masterTimesUpgraded, deckIdx);
            masterMisc = java.util.Arrays.copyOf(masterMisc, deckIdx);
        }
        int removalCount = 0;
        try {
            removalCount = UnifiedEncoder.liveShopRemovalCount(null);
        } catch (Throwable ignored) {}
        int isFlameElite = 0;
        int act3SecondBossPending = 0;
        try {
            if (AbstractDungeon.getCurrMapNode() != null && AbstractDungeon.getCurrMapNode().hasEmeraldKey) {
                isFlameElite = 1;
            }
            if (AbstractDungeon.actNum == 3
                && AbstractDungeon.ascensionLevel >= 20
                && AbstractDungeon.bossList != null
                && AbstractDungeon.bossList.size() >= 2
                && AbstractDungeon.getCurrRoom() instanceof com.megacrit.cardcrawl.rooms.MonsterRoomBoss) {
                act3SecondBossPending = 1;
            }
        } catch (Throwable ignored) {}
        int[][] rInts = new int[7][4];
        float[][] rFeats = new float[7][24];
        int nRoutes = 0;
        try {
            nRoutes = UnifiedEncoder.fillLiveRouteTokens(rInts, rFeats);
        } catch (Throwable t) {
            System.err.println("[STS-AI][WARN] writeDirectV3 route summary failed: " + t.getMessage());
        }
        return appendDirectV3Trailer(
            reqBuf,
            p.gold,
            keysMask,
            bossKey,
            masterCards,
            nRoutes,
            rInts,
            rFeats,
            removalCount,
            isFlameElite,
            act3SecondBossPending,
            masterTimesUpgraded,
            masterMisc
        );
    }

    private static int optInt(JsonObject o, String k, int def) {
        if (o == null || !o.has(k) || o.get(k).isJsonNull()) return def;
        return o.get(k).getAsInt();
    }

    private static String optStr(JsonObject o, String k, String def) {
        if (o == null || !o.has(k) || o.get(k).isJsonNull()) return def;
        return o.get(k).getAsString();
    }

    private static void putJsonCards(
        ByteBuffer buf,
        JsonObject combat,
        String primaryKey,
        String altKey,
        String costsKey,
        int pileId,
        List<int[]> miscOut
    ) {
        JsonArray arr = combat.has(primaryKey) && combat.get(primaryKey).isJsonArray()
            ? combat.getAsJsonArray(primaryKey)
            : (altKey != null && combat.has(altKey) && combat.get(altKey).isJsonArray() ? combat.getAsJsonArray(altKey) : null);
        if (arr == null) {
            buf.putShort((short) 0);
            return;
        }
        JsonArray costs = (costsKey != null && combat.has(costsKey) && combat.get(costsKey).isJsonArray())
            ? combat.getAsJsonArray(costsKey) : null;
        int n = Math.min(arr.size(), 512);
        buf.putShort((short) n);
        for (int i = 0; i < n; i++) {
            JsonElement el = arr.get(i);
            int costFallback = (costs != null && i < costs.size() && !costs.get(i).isJsonNull())
                ? costs.get(i).getAsInt() : CARD_COST_NONE;
            if (el.isJsonPrimitive()) {
                String tok = el.getAsString();
                int plus = tok.lastIndexOf('+');
                int upg = 0;
                String id = tok;
                if (plus > 0) {
                    try {
                        upg = Integer.parseInt(tok.substring(plus + 1));
                        id = tok.substring(0, plus);
                    } catch (NumberFormatException ignored) {}
                }
                putDirectStr(buf, id);
                buf.putInt(upg);
                buf.putInt(costFallback);
            } else {
                JsonObject c = el.getAsJsonObject();
                putDirectStr(buf, optStr(c, "id", optStr(c, "name", "")));
                buf.putInt(optInt(c, "upgrades", 0));
                buf.putInt(c.has("cost") && !c.get("cost").isJsonNull() ? c.get("cost").getAsInt() : costFallback);
                int misc = optInt(c, "misc", 0);
                if (misc != 0 && miscOut != null) {
                    miscOut.add(new int[]{pileId, i, misc});
                }
            }
        }
    }

    private static void putJsonPowers(ByteBuffer buf, JsonElement powEl, int maxCap) {
        if (powEl == null || powEl.isJsonNull()) {
            buf.putShort((short) 0);
            return;
        }
        if (powEl.isJsonArray()) {
            JsonArray arr = powEl.getAsJsonArray();
            int n = Math.min(arr.size(), maxCap);
            buf.putShort((short) n);
            for (int i = 0; i < n; i++) {
                JsonObject po = arr.get(i).getAsJsonObject();
                putDirectStr(buf, optStr(po, "id", optStr(po, "name", "")));
                buf.putInt(optInt(po, "amount", 1));
            }
        } else if (powEl.isJsonObject()) {
            JsonObject obj = powEl.getAsJsonObject();
            int n = Math.min(obj.entrySet().size(), maxCap);
            buf.putShort((short) n);
            int written = 0;
            for (java.util.Map.Entry<String, JsonElement> e : obj.entrySet()) {
                if (written >= n) break;
                putDirectStr(buf, e.getKey());
                buf.putInt(!e.getValue().isJsonNull() ? e.getValue().getAsInt() : 1);
                written++;
            }
        } else {
            buf.putShort((short) 0);
        }
    }

    private static void putJsonRng(ByteBuffer buf, JsonObject rngs, String key) {
        JsonObject ch = rngs.has(key) && rngs.get(key).isJsonObject() ? rngs.getAsJsonObject(key) : rngs;
        long counter = ch.has("counter") ? ch.get("counter").getAsLong() : 0L;
        long seed0 = 0L;
        long seed1 = 0L;
        try {
            if (ch.has("seed0") && !ch.get("seed0").getAsString().trim().isEmpty()) {
                seed0 = Long.parseUnsignedLong(ch.get("seed0").getAsString().trim());
            }
            if (ch.has("seed1") && !ch.get("seed1").getAsString().trim().isEmpty()) {
                seed1 = Long.parseUnsignedLong(ch.get("seed1").getAsString().trim());
            }
        } catch (NumberFormatException ignored) {}
        buf.putLong(counter);
        buf.putLong(seed0);
        buf.putLong(seed1);
    }

    /** Encodes a serialized snapshot JSON packet into the zero-copy binary V2 request buffer (used for parity & offline validation). */
    public static int writeDirectFromJson(String snapshotJson, ByteBuffer reqBuf, int simulations, boolean flatMode) {
        JsonObject root = new JsonParser().parse(snapshotJson).getAsJsonObject();
        JsonObject combat = root.has("combat_state") && root.get("combat_state").isJsonObject()
            ? root.getAsJsonObject("combat_state")
            : (root.has("snap") && root.get("snap").isJsonObject() ? root.getAsJsonObject("snap") : root);
        JsonObject player = combat.has("player") && combat.get("player").isJsonObject()
            ? combat.getAsJsonObject("player") : combat;

        reqBuf.order(ByteOrder.LITTLE_ENDIAN);
        reqBuf.clear();
        for (int i = 0; i < DIRECT_HEADER_BYTES; i++) {
            reqBuf.put((byte) 0);
        }

        int floor = optInt(root, "floor", 0);
        int defaultAct = floor <= 16 ? 1 : (floor <= 33 ? 2 : (floor <= 50 ? 3 : 4));
        int act = optInt(root, "act", defaultAct);
        int turn = combat.has("turn") ? optInt(combat, "turn", 1) : optInt(root, "turn", 1);
        long seed = root.has("seed") && !root.get("seed").isJsonNull() ? root.get("seed").getAsLong() : 42L;
        int flags = (flatMode ? FLAG_FLAT_MODE : 0) | FLAG_HAS_V2_EXT;
        if (root.has("is_hard_or_boss") && !root.get("is_hard_or_boss").isJsonNull()) {
            flags |= FLAG_HAS_IS_HARD_OR_BOSS;
            if (root.get("is_hard_or_boss").getAsBoolean()) flags |= FLAG_IS_HARD_OR_BOSS_VAL;
        }
        float floorsToBoss = 0.0f;
        if (root.has("floors_to_boss") && !root.get("floors_to_boss").isJsonNull()) {
            flags |= FLAG_HAS_FLOORS_TO_BOSS;
            floorsToBoss = root.get("floors_to_boss").getAsFloat();
        }
        int playerFacing = -1;
        if (player.has("player_facing") && !player.get("player_facing").isJsonNull()) {
            flags |= FLAG_HAS_PLAYER_FACING;
            playerFacing = player.get("player_facing").getAsInt();
        } else if (player.has("flip_horizontal") && !player.get("flip_horizontal").isJsonNull()) {
            flags |= FLAG_HAS_PLAYER_FACING;
            playerFacing = player.get("flip_horizontal").getAsBoolean() ? 0 : 1;
        }

        if (root.has("prior") && root.get("prior").isJsonArray()) {
            flags |= FLAG_HAS_PRIOR;
            JsonArray pr = root.getAsJsonArray("prior");
            for (int i = 0; i < SearchClient.ACTION_DIM; i++) {
                reqBuf.putFloat(i < pr.size() ? pr.get(i).getAsFloat() : 0.0f);
            }
        }
        if (combat.has("rngs") && combat.get("rngs").isJsonObject()) {
            flags |= FLAG_HAS_RNG_STATE;
            JsonObject rngs = combat.getAsJsonObject("rngs");
            putJsonRng(reqBuf, rngs, "ai");
            putJsonRng(reqBuf, rngs, "card_random");
            putJsonRng(reqBuf, rngs, "misc");
            putJsonRng(reqBuf, rngs, "monster_hp");
            putJsonRng(reqBuf, rngs, "potion");
            putJsonRng(reqBuf, rngs, "shuffle");
        }

        // Relics
        JsonArray relics = root.has("relics") && root.get("relics").isJsonArray() ? root.getAsJsonArray("relics") : null;
        if (relics != null) {
            int n = Math.min(relics.size(), 256);
            reqBuf.putShort((short) n);
            for (int i = 0; i < n; i++) {
                JsonElement el = relics.get(i);
                if (el.isJsonPrimitive()) {
                    putDirectStr(reqBuf, el.getAsString());
                    reqBuf.putInt(-1);
                } else {
                    JsonObject ro = el.getAsJsonObject();
                    putDirectStr(reqBuf, optStr(ro, "id", optStr(ro, "name", "")));
                    reqBuf.putInt(optInt(ro, "counter", -1));
                }
            }
        } else {
            reqBuf.putShort((short) 0);
        }

        // Potions
        JsonArray pots = root.has("potions") && root.get("potions").isJsonArray()
            ? root.getAsJsonArray("potions")
            : (combat.has("potions") && combat.get("potions").isJsonArray() ? combat.getAsJsonArray("potions") : null);
        if (pots != null) {
            int n = Math.min(pots.size(), 16);
            reqBuf.putShort((short) n);
            for (int i = 0; i < n; i++) {
                JsonElement el = pots.get(i);
                String pid = el.isJsonPrimitive() ? el.getAsString()
                    : (el.isJsonObject() ? optStr(el.getAsJsonObject(), "id", optStr(el.getAsJsonObject(), "name", "")) : "");
                putDirectStr(reqBuf, pid);
            }
        } else {
            reqBuf.putShort((short) 0);
        }

        // Player powers
        JsonElement pPows = player.has("powers") ? player.get("powers") : combat.get("powers");
        putJsonPowers(reqBuf, pPows, 120);

        // Cards
        List<int[]> jsonMiscEntries = new ArrayList<>();
        putJsonCards(reqBuf, combat, "hand", null, "hand_costs", 0, jsonMiscEntries);
        putJsonCards(reqBuf, combat, "draw_pile", "draw", "draw_costs", 1, jsonMiscEntries);
        putJsonCards(reqBuf, combat, "discard_pile", "discard", "discard_costs", 2, jsonMiscEntries);
        putJsonCards(reqBuf, combat, "exhaust_pile", "exhaust", "exhaust_costs", 3, jsonMiscEntries);

        // Monsters
        JsonArray mons = combat.has("monsters") && combat.get("monsters").isJsonArray() ? combat.getAsJsonArray("monsters") : null;
        List<Integer> stasisJsonIndices = new ArrayList<>();
        List<JsonObject> stasisJsonCards = new ArrayList<>();
        if (mons != null) {
            int n = Math.min(mons.size(), 8);
            reqBuf.putShort((short) n);
            for (int i = 0; i < n; i++) {
                JsonObject m = mons.get(i).getAsJsonObject();
                int hp = m.has("current_hp") ? optInt(m, "current_hp", 0) : optInt(m, "hp", 0);
                int maxHp = m.has("max_hp") ? optInt(m, "max_hp", Math.max(1, hp))
                    : (m.has("max") ? optInt(m, "max", Math.max(1, hp)) : Math.max(1, hp));
                boolean isGone = m.has("is_gone") && m.get("is_gone").getAsBoolean();
                boolean halfDead = m.has("half_dead") && m.get("half_dead").getAsBoolean();
                int intentDmg = m.has("intent_dmg") ? optInt(m, "intent_dmg", 0) : optInt(m, "intent_damage", 0);
                int intentHits = m.has("intent_hits") ? optInt(m, "intent_hits", intentDmg > 0 ? 1 : 0) : (intentDmg > 0 ? 1 : 0);

                putDirectStr(reqBuf, optStr(m, "id", optStr(m, "name", "")));
                reqBuf.putInt(hp);
                reqBuf.putInt(Math.max(1, maxHp));
                reqBuf.putInt(optInt(m, "block", 0));
                reqBuf.put((byte) ((hp > 0 && !isGone && !halfDead) ? 1 : 0));
                putDirectStr(reqBuf, optStr(m, "intent", "UNKNOWN"));
                reqBuf.putInt(intentDmg);
                reqBuf.putInt(intentHits);
                reqBuf.putInt(optInt(m, "intent_block", 0));
                reqBuf.putInt(optInt(m, "intent_slimed", 0));
                reqBuf.putInt(optInt(m, "move_id", -1));
                reqBuf.putInt(optInt(m, "last_move_id", -1));
                reqBuf.putInt(optInt(m, "second_last_move_id", -1));
                reqBuf.putInt(optInt(m, "misc_info", 0));

                JsonElement mPows = m.get("powers");
                putJsonPowers(reqBuf, mPows, 64);
                if (mPows != null && mPows.isJsonArray()) {
                    for (JsonElement pe : mPows.getAsJsonArray()) {
                        if (pe != null && pe.isJsonObject()) {
                            JsonObject po = pe.getAsJsonObject();
                            if (po.has("card") && po.get("card").isJsonObject()) {
                                stasisJsonIndices.add(i);
                                stasisJsonCards.add(po.getAsJsonObject("card"));
                            }
                        }
                    }
                }
            }
        } else {
            reqBuf.putShort((short) 0);
        }

        // V2 extension payload
        int timesDamaged = combat.has("times_damaged") ? optInt(combat, "times_damaged", 0) : optInt(root, "times_damaged", 0);
        reqBuf.putInt(timesDamaged);
        int nStasisJson = Math.min(stasisJsonCards.size(), 16);
        reqBuf.putShort((short) nStasisJson);
        for (int i = 0; i < nStasisJson; i++) {
            JsonObject sc = stasisJsonCards.get(i);
            reqBuf.putShort((short) stasisJsonIndices.get(i).intValue());
            putDirectStr(reqBuf, optStr(sc, "id", optStr(sc, "name", "")));
            reqBuf.putInt(optInt(sc, "upgrades", 0));
            reqBuf.putInt(optInt(sc, "cost", CARD_COST_NONE));
            reqBuf.putInt(optInt(sc, "misc", 0));
        }
        int nMiscJson = Math.min(jsonMiscEntries.size(), 512);
        reqBuf.putShort((short) nMiscJson);
        for (int i = 0; i < nMiscJson; i++) {
            int[] e = jsonMiscEntries.get(i);
            reqBuf.put((byte) e[0]);
            reqBuf.putShort((short) e[1]);
            reqBuf.putInt(e[2]);
        }

        int payloadBytes = reqBuf.position();
        int playerHp = player.has("current_hp") ? optInt(player, "current_hp", 0)
            : (player.has("hp") ? optInt(player, "hp", 0) : optInt(root, "hp", 0));
        int playerMaxHp = player.has("max_hp") ? optInt(player, "max_hp", 80)
            : (player.has("max") ? optInt(player, "max", 80) : optInt(root, "max_hp", 80));
        int playerEnergy = player.has("energy") ? optInt(player, "energy", 0)
            : (combat.has("energy") ? optInt(combat, "energy", 0) : optInt(root, "energy", 0));
        int playerMaxEnergy = combat.has("energy_per_turn") ? optInt(combat, "energy_per_turn", 3)
            : optInt(root, "energy_max", 3);
        reqBuf.putInt(0, DIRECT_REQ_MAGIC_V2);
        reqBuf.putInt(4, payloadBytes);
        int ascJson = Math.max(0, Math.min(20, optInt(combat, "ascension_level", optInt(root, "ascension_level", 0))));
        reqBuf.put(8, (byte) 2);
        reqBuf.put(9, (byte) flags);
        reqBuf.putShort(10, (short) ascJson);
        reqBuf.putInt(12, Math.max(1, simulations));
        reqBuf.putLong(16, seed);
        reqBuf.putInt(24, floor);
        reqBuf.putInt(28, act);
        reqBuf.putInt(32, turn);
        reqBuf.putFloat(36, floorsToBoss);
        reqBuf.putInt(40, playerFacing);
        reqBuf.putInt(44, playerHp);
        reqBuf.putInt(48, Math.max(1, playerMaxHp));
        reqBuf.putInt(52, optInt(player, "block", 0));
        reqBuf.putInt(56, playerEnergy);
        reqBuf.putInt(60, Math.max(1, playerMaxEnergy));
        reqBuf.putInt(64, combat.has("cards_played_this_turn") ? optInt(combat, "cards_played_this_turn", 0) : optInt(root, "cards_played_this_turn", 0));
        reqBuf.position(payloadBytes);
        return payloadBytes;
    }
}
