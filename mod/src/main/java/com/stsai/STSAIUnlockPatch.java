package com.stsai;

import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePostfixPatch;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.helpers.Prefs;
import com.megacrit.cardcrawl.screens.charSelect.CharacterOption;
import com.megacrit.cardcrawl.screens.charSelect.CharacterSelectScreen;
import com.megacrit.cardcrawl.unlock.UnlockTracker;

import java.lang.reflect.Field;

/**
 * Guarantees full relic/card/character unlocks and Act 4 (Final Act) availability
 * even when running against fresh/incomplete local preferences or Steam Cloud sync.
 *
 * Opt-out flags (both default true):
 * <ul>
 *   <li>{@code -Dstsai.unlock_all=0} / {@code STSAI_UNLOCK_ALL=0}</li>
 *   <li>{@code -Dstsai.final_act=0} / {@code STSAI_FINAL_ACT=0}</li>
 * </ul>
 */
public final class STSAIUnlockPatch {

    private static final boolean UNLOCK_ALL =
        FastLoopPatch.readBoolFlag("stsai.unlock_all", "STSAI_UNLOCK_ALL", true);
    private static final boolean FINAL_ACT =
        UNLOCK_ALL && FastLoopPatch.readBoolFlag("stsai.final_act", "STSAI_FINAL_ACT", true);

    private static boolean loggedUnlock = false;
    private static boolean loggedFinalAct = false;
    private static boolean loggedAscensionUnlock = false;

    private STSAIUnlockPatch() {}

    /**
     * Reads requested Ascension level from {@code -Dstsai.ascension} or {@code STSAI_ASCENSION}.
     * Returns 0 (disabled / normal A0 behavior) when unset, invalid, or &lt;= 0, and clamps to [0, 20].
     */
    public static int readAscensionOverride() {
        String raw = System.getProperty("stsai.ascension");
        if (raw == null || raw.trim().isEmpty()) {
            raw = System.getenv("STSAI_ASCENSION");
        }
        if (raw == null || raw.trim().isEmpty()) {
            return 0;
        }
        try {
            int val = Integer.parseInt(raw.trim());
            return Math.max(0, Math.min(20, val));
        } catch (NumberFormatException ignored) {
            return 0;
        }
    }

    static void ensureOptionMaxAscension(CharacterOption opt, int targetAsc) {
        if (opt == null || targetAsc <= 0) {
            return;
        }
        int desiredMax = Math.max(20, targetAsc);
        try {
            Field f = CharacterOption.class.getDeclaredField("maxAscensionLevel");
            f.setAccessible(true);
            int cur = f.getInt(opt);
            if (cur < desiredMax) {
                f.setInt(opt, desiredMax);
            }
        } catch (Throwable ignored) {
        }
        if (opt.c != null) {
            try {
                Prefs pref = opt.c.getPrefs();
                if (pref != null) {
                    // Mutate in-memory map only (no flush) so later A0 runs stay clean.
                    if (pref.getInteger("ASCENSION_LEVEL", 0) < desiredMax) {
                        pref.putInteger("ASCENSION_LEVEL", desiredMax);
                    }
                    pref.putInteger("LAST_ASCENSION_LEVEL", targetAsc);
                }
            } catch (Throwable ignored) {
            }
        }
    }

    static void ensureScreenAscensionUnlocked(CharacterSelectScreen css) {
        if (css == null) {
            return;
        }
        try {
            Field f = CharacterSelectScreen.class.getDeclaredField("isAscensionModeUnlocked");
            f.setAccessible(true);
            f.setBoolean(css, true);
        } catch (Throwable ignored) {
        }
    }

    @SpirePatch(clz = UnlockTracker.class, method = "refresh")
    public static class UnlockTrackerRefreshPatch {
        @SpirePostfixPatch
        public static void Postfix() {
            if (!UNLOCK_ALL) {
                return;
            }
            int clearedCards = UnlockTracker.lockedCards.size();
            int clearedRelics = UnlockTracker.lockedRelics.size();
            int clearedChars = UnlockTracker.lockedCharacters.size();
            UnlockTracker.lockedCards.clear();
            UnlockTracker.lockedRelics.clear();
            UnlockTracker.lockedCharacters.clear();
            UnlockTracker.lockedLoadouts.clear();
            UnlockTracker.lockedRedCardCount = 0;
            UnlockTracker.lockedGreenCardCount = 0;
            UnlockTracker.lockedBlueCardCount = 0;
            UnlockTracker.lockedPurpleCardCount = 0;
            UnlockTracker.lockedRelicCount = 0;
            if (!loggedUnlock) {
                loggedUnlock = true;
                System.out.println(String.format(
                    "[STS-AI] UnlockPatch: cleared %d locked relics, %d locked cards, %d locked chars (unlock_all=true)",
                    clearedRelics, clearedCards, clearedChars
                ));
            }
        }
    }

    @SpirePatch(clz = Settings.class, method = "setFinalActAvailability")
    public static class FinalActAvailabilityPatch {
        @SpirePostfixPatch
        public static void Postfix() {
            if (!FINAL_ACT || Settings.isDailyRun || Settings.isTrial) {
                return;
            }
            boolean wasAvailable = Settings.isFinalActAvailable;
            Settings.isFinalActAvailable = true;
            if (!loggedFinalAct) {
                loggedFinalAct = true;
                System.out.println(String.format(
                    "[STS-AI] UnlockPatch: Settings.isFinalActAvailable=%b (was %b, final_act=true)",
                    Settings.isFinalActAvailable, wasAvailable
                ));
            }
        }
    }

    @SpirePatch(clz = UnlockTracker.class, method = "isAscensionUnlocked", paramtypez = {AbstractPlayer.class})
    public static class AscensionUnlockedPatch {
        @SpirePostfixPatch
        public static boolean Postfix(boolean __result, AbstractPlayer p) {
            int asc = readAscensionOverride();
            if (!UNLOCK_ALL || asc <= 0) {
                return __result;
            }
            if (!loggedAscensionUnlock) {
                loggedAscensionUnlock = true;
                System.out.println(String.format(
                    "[STS-AI] UnlockPatch: UnlockTracker.isAscensionUnlocked=true (was %b, ascension=%d)",
                    __result, asc
                ));
            }
            return true;
        }
    }

    @SpirePatch(clz = CharacterOption.class, method = "updateHitbox")
    public static class CharacterOptionAscensionPatch {
        @SpirePostfixPatch
        public static void Postfix(CharacterOption __instance) {
            int asc = readAscensionOverride();
            if (!UNLOCK_ALL || asc <= 0) {
                return;
            }
            ensureOptionMaxAscension(__instance, asc);
            if (__instance.selected && CardCrawlGame.mainMenuScreen != null
                    && CardCrawlGame.mainMenuScreen.charSelectScreen != null) {
                CharacterSelectScreen css = CardCrawlGame.mainMenuScreen.charSelectScreen;
                ensureScreenAscensionUnlocked(css);
                css.isAscensionMode = true;
                css.ascensionLevel = asc;
                if (CharacterSelectScreen.A_TEXT != null
                        && asc >= 1 && asc <= CharacterSelectScreen.A_TEXT.length) {
                    css.ascLevelInfoString = CharacterSelectScreen.A_TEXT[asc - 1];
                }
            }
        }
    }
}
