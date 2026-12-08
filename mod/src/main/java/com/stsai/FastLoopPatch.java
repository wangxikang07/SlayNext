package com.stsai;

import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.Graphics;
import com.badlogic.gdx.backends.lwjgl.LwjglApplicationConfiguration;
import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePostfixPatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePrefixPatch;
import com.evacipated.cardcrawl.modthespire.lib.SpireReturn;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.desktop.DesktopLauncher;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import com.megacrit.cardcrawl.screens.splash.SplashScreen;

import java.lang.reflect.Field;

/**
 * Opt-in evaluation loop acceleration patches (inactive by default unless explicitly enabled
 * via JVM properties or env vars):
 * <ul>
 *   <li>{@code -Dstsai.fps=<N>} / {@code STSAI_FPS}: overrides foreground &amp; background FPS caps
 *       and disables VSync so unfocused parallel windows never throttle to 30 FPS.</li>
 *   <li>{@code -Dstsai.window_small=1} / {@code STSAI_WINDOW_SMALL=1}: sets 800x450 minimum window.</li>
 *   <li>{@code -Dstsai.skip_intro=1} / {@code STSAI_SKIP_INTRO=1}: skips MegaCrit splash screen.</li>
 *   <li>{@code -Dstsai.fast_ticks=<K>} / {@code STSAI_FAST_TICKS}: runs up to {@code K} fixed-dt
 *       {@code CardCrawlGame.update()} sub-steps per frame during active gameplay, breaking early on
 *       screen/room transitions or AI search decisions so physics/effectsQueue timing never overshoots.</li>
 *   <li>{@code -Dstsai.render_every=<R>} / {@code STSAI_RENDER_EVERY}: skips OpenGL scene drawing
 *       during active gameplay on {@code (R-1)/R} frames while keeping updates and Display events alive.</li>
 * </ul>
 */
public final class FastLoopPatch {
    private static final int FAST_TICKS = readIntFlag("stsai.fast_ticks", "STSAI_FAST_TICKS", 1, 1, 24);
    private static final int RENDER_EVERY = readIntFlag("stsai.render_every", "STSAI_RENDER_EVERY", 1, 1, 30);
    private static final int FAST_FPS = readIntFlag("stsai.fps", "STSAI_FPS", 0, -1, 1000);
    private static final boolean WINDOW_SMALL = readBoolFlag("stsai.window_small", "STSAI_WINDOW_SMALL");
    private static final boolean SKIP_INTRO = readBoolFlag("stsai.skip_intro", "STSAI_SKIP_INTRO") || FAST_TICKS > 1;
    private static final boolean MUTE_AUDIO = readBoolFlag("stsai.mute_audio", "STSAI_MUTE_AUDIO");
    private static final float STEP_DT = readFloatFlag("stsai.step_dt", "STSAI_STEP_DT", 1.0f / 60.0f, 0.005f, 0.04f);

    private static volatile boolean dtFieldProbed = false;
    private static volatile Field dtField = null;
    private static long renderCounter = 0L;
    private static boolean loggedConfig = false;

    private FastLoopPatch() {}

    private static int readIntFlag(String prop, String env, int def, int minVal, int maxVal) {
        String raw = System.getProperty(prop);
        if (raw == null || raw.trim().isEmpty()) {
            raw = System.getenv(env);
        }
        if (raw == null || raw.trim().isEmpty()) {
            return def;
        }
        try {
            int v = Integer.parseInt(raw.trim());
            return Math.max(minVal, Math.min(maxVal, v));
        } catch (NumberFormatException ignored) {
            return def;
        }
    }

    static boolean readBoolFlag(String prop, String env, boolean defaultValue) {
        String raw = System.getProperty(prop);
        if (raw == null || raw.trim().isEmpty()) {
            raw = System.getenv(env);
        }
        if (raw == null || raw.trim().isEmpty()) {
            return defaultValue;
        }
        String s = raw.trim().toLowerCase(java.util.Locale.ROOT);
        if ("0".equals(s) || "false".equals(s) || "no".equals(s) || "off".equals(s)) {
            return false;
        }
        if ("1".equals(s) || "true".equals(s) || "yes".equals(s) || "on".equals(s)) {
            return true;
        }
        return defaultValue;
    }

    private static boolean readBoolFlag(String prop, String env) {
        return readBoolFlag(prop, env, false);
    }

    private static float readFloatFlag(String prop, String env, float def, float minVal, float maxVal) {
        String raw = System.getProperty(prop);
        if (raw == null || raw.trim().isEmpty()) {
            raw = System.getenv(env);
        }
        if (raw == null || raw.trim().isEmpty()) {
            return def;
        }
        try {
            float v = Float.parseFloat(raw.trim());
            if (!Float.isFinite(v)) {
                return def;
            }
            return Math.max(minVal, Math.min(maxVal, v));
        } catch (NumberFormatException ignored) {
            return def;
        }
    }

    private static boolean isAccelEnabled() {
        return FAST_TICKS > 1 || RENDER_EVERY > 1 || FAST_FPS != 0;
    }

    private static Field resolveDeltaTimeField(Graphics g) {
        if (!dtFieldProbed) {
            dtFieldProbed = true;
            if (g != null) {
                Class<?> c = g.getClass();
                while (c != null) {
                    try {
                        Field f = c.getDeclaredField("deltaTime");
                        f.setAccessible(true);
                        dtField = f;
                        break;
                    } catch (NoSuchFieldException ignored) {
                        c = c.getSuperclass();
                    }
                }
            }
        }
        return dtField;
    }

    private static void setDeltaTime(float dt) {
        Graphics g = Gdx.graphics;
        Field f = resolveDeltaTimeField(g);
        if (f != null && g != null) {
            try {
                f.setFloat(g, dt);
            } catch (IllegalAccessException ignored) {}
        }
    }

    private static boolean isInFastGameplay() {
        if (CardCrawlGame.mode != CardCrawlGame.GameMode.GAMEPLAY) {
            return false;
        }
        if (CardCrawlGame.dungeon == null || AbstractDungeon.player == null || AbstractDungeon.player.isDead) {
            return false;
        }
        if (AbstractDungeon.deathScreen != null || AbstractDungeon.victoryScreen != null) {
            return false;
        }
        AbstractDungeon.CurrentScreen scr = AbstractDungeon.screen;
        return scr != AbstractDungeon.CurrentScreen.DEATH && scr != AbstractDungeon.CurrentScreen.VICTORY;
    }

    @SpirePatch(clz = DesktopLauncher.class, method = "loadSettings")
    public static class DesktopLauncherSettingsPatch {
        @SpirePostfixPatch
        public static void Postfix(LwjglApplicationConfiguration config) {
            if (config == null) {
                return;
            }
            if (FAST_FPS != 0) {
                config.foregroundFPS = FAST_FPS;
                config.backgroundFPS = FAST_FPS;
                config.vSyncEnabled = false;
            }
            if (WINDOW_SMALL) {
                config.fullscreen = false;
                config.width = 800;
                config.height = 450;
            }
            if (isAccelEnabled() || WINDOW_SMALL || SKIP_INTRO || MUTE_AUDIO) {
                System.out.println(String.format(
                    "[STS-AI] FastLoopPatch enabled: fast_ticks=%d render_every=%d fps=%d step_dt=%.4f window=%dx%d skip_intro=%b mute_audio=%b",
                    FAST_TICKS, RENDER_EVERY, config.foregroundFPS, STEP_DT, config.width, config.height, SKIP_INTRO, MUTE_AUDIO
                ));
                loggedConfig = true;
            }
        }
    }

    /**
     * Low-memory automated evaluation patch (-Dstsai.mute_audio=1): skip decoding 368 .ogg SFX
     * into native OpenAL RAM buffers. Sfx.play/loop/stop/setVolume all null-guard `this.sound`.
     */
    @SpirePatch(clz = com.megacrit.cardcrawl.audio.Sfx.class, method = "initSound")
    public static class SfxMutePatch {
        @SpirePrefixPatch
        public static SpireReturn<com.badlogic.gdx.audio.Sound> Prefix(
            com.megacrit.cardcrawl.audio.Sfx __instance,
            com.badlogic.gdx.files.FileHandle file
        ) {
            if (MUTE_AUDIO) {
                return SpireReturn.Return(null);
            }
            return SpireReturn.Continue();
        }
    }

    @SpirePatch(clz = SplashScreen.class, method = "update")
    public static class SplashSkipPatch {
        @SpirePrefixPatch
        public static SpireReturn<Void> Prefix(SplashScreen __instance) {
            if (SKIP_INTRO && __instance != null) {
                __instance.isDone = true;
                return SpireReturn.Return(null);
            }
            return SpireReturn.Continue();
        }
    }

    @SpirePatch(clz = CardCrawlGame.class, method = "render")
    public static class CardCrawlGameRenderAccelPatch {
        @SpirePrefixPatch
        public static SpireReturn<Void> Prefix(CardCrawlGame __instance) {
            if (!isAccelEnabled()) {
                return SpireReturn.Continue();
            }
            if (!loggedConfig) {
                loggedConfig = true;
                System.out.println(String.format(
                    "[STS-AI] FastLoopPatch active: fast_ticks=%d render_every=%d fps=%d step_dt=%.4f",
                    FAST_TICKS, RENDER_EVERY, FAST_FPS, STEP_DT
                ));
            }
            if (!isInFastGameplay()) {
                // Prevent StS's (getRawDeltaTime() > 0.1f -> skip frame) drop when other parallel JVMs load CPU.
                if (Gdx.graphics != null && Gdx.graphics.getRawDeltaTime() > 0.05f) {
                    setDeltaTime(0.05f);
                }
                return SpireReturn.Continue();
            }

            for (int i = 0; i < FAST_TICKS - 1; i++) {
                if (!isInFastGameplay()) {
                    break;
                }
                AbstractDungeon.CurrentScreen prevScreen = AbstractDungeon.screen;
                int prevFloor = AbstractDungeon.floorNum;
                AbstractRoom prevRoomObj = AbstractDungeon.getCurrRoom();
                AbstractRoom.RoomPhase prevPhase = (prevRoomObj != null ? prevRoomObj.phase : null);
                boolean prevBeaten = AbstractDungeon.isDungeonBeaten;

                setDeltaTime(STEP_DT);
                long t0 = System.nanoTime();
                __instance.update();
                long elapsedNs = System.nanoTime() - t0;

                if (!isInFastGameplay()) {
                    break;
                }
                AbstractRoom afterRoomObj = AbstractDungeon.getCurrRoom();
                AbstractRoom.RoomPhase afterPhase = (afterRoomObj != null ? afterRoomObj.phase : null);
                if (AbstractDungeon.screen != prevScreen
                    || AbstractDungeon.floorNum != prevFloor
                    || afterPhase != prevPhase
                    || AbstractDungeon.isDungeonBeaten != prevBeaten
                    || elapsedNs > 3_000_000L) {
                    break;
                }
            }

            setDeltaTime(STEP_DT);
            if (isInFastGameplay() && RENDER_EVERY > 1 && (++renderCounter % RENDER_EVERY) != 0L) {
                __instance.update();
                return SpireReturn.Return(null);
            }
            return SpireReturn.Continue();
        }
    }
}
