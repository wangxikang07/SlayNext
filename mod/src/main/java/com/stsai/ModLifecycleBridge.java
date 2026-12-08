package com.stsai;

import com.badlogic.gdx.Gdx;
import com.megacrit.cardcrawl.characters.AbstractPlayer;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.events.GenericEventDialog;
import com.megacrit.cardcrawl.events.RoomEventDialog;
import com.megacrit.cardcrawl.helpers.Prefs;
import com.megacrit.cardcrawl.helpers.SeedHelper;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import com.megacrit.cardcrawl.rooms.EventRoom;
import com.megacrit.cardcrawl.rooms.MonsterRoom;
import com.megacrit.cardcrawl.rooms.MonsterRoomBoss;
import com.megacrit.cardcrawl.rooms.RestRoom;
import com.megacrit.cardcrawl.rooms.ShopRoom;
import com.megacrit.cardcrawl.rooms.TreasureRoom;
import com.megacrit.cardcrawl.rooms.TreasureRoomBoss;
import com.megacrit.cardcrawl.screens.charSelect.CharacterOption;
import com.megacrit.cardcrawl.screens.charSelect.CharacterSelectScreen;
import com.megacrit.cardcrawl.screens.mainMenu.MainMenuScreen;
import com.megacrit.cardcrawl.screens.mainMenu.MenuButton;
import com.megacrit.cardcrawl.ui.buttons.LargeDialogOptionButton;
import com.megacrit.cardcrawl.ui.buttons.ProceedButton;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.io.OutputStreamWriter;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Owns Slay the Spire frame cooldowns, main-menu auto-start/seed injection,
 * UI screen pause guards, Proceed button routing, and run-completion teardown.
 */
public final class ModLifecycleBridge {

    public static final float ACTION_DELAY = 0.15f;

    private boolean active = true;
    private float actionCooldown = 0.0f;
    // Bounded wait counter for delayed event effects before map open freezes them.
    private int eventDrainWaitTicks = 0;
    private static int lastInjectedAscensionLogged = 0;

    public void setActive(boolean active) {
        this.active = active;
    }

    public boolean isActive() {
        return active;
    }

    public void setActionCooldown(float seconds) {
        this.actionCooldown = seconds;
    }

    public void setDefaultCooldown() {
        this.actionCooldown = ACTION_DELAY;
    }

    public int getEventDrainWaitTicks() {
        return eventDrainWaitTicks;
    }

    public void incrementEventDrainWaitTicks() {
        this.eventDrainWaitTicks++;
    }

    public void resetEventDrainWaitTicks() {
        this.eventDrainWaitTicks = 0;
    }

    public void onUpdate(
        CombatAgentDriver combatDriver,
        MacroRouteDriver macroDriver,
        ONNXInference model,
        MacroInference macroModel
    ) {
        if (!active) return;

        if (actionCooldown > 0.0f) {
            actionCooldown -= Gdx.graphics.getDeltaTime();
            return;
        }

        try {
            // -1. Main Menu Auto-Start / Auto-Resume Handling
            if (CardCrawlGame.mainMenuScreen != null
                && (CardCrawlGame.dungeon == null || CardCrawlGame.mode != CardCrawlGame.GameMode.GAMEPLAY)) {
                handleMainMenuAutoStart();
                return;
            }

            if (CardCrawlGame.mode != CardCrawlGame.GameMode.GAMEPLAY) return;
            if (CardCrawlGame.dungeon == null) return;

            if (AbstractDungeon.ftue != null) {
                AbstractDungeon.ftue = null;
            }

            // 0. Death / Victory / Game Over Screen Auto-Restart
            if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.DEATH
                || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.VICTORY
                || AbstractDungeon.deathScreen != null
                || AbstractDungeon.victoryScreen != null
                || (AbstractDungeon.player != null && AbstractDungeon.player.isDead)) {

                int finalFloor = AbstractDungeon.floorNum;
                boolean isVictory = (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.VICTORY
                    || AbstractDungeon.victoryScreen != null
                    || AbstractDungeon.isDungeonBeaten);
                boolean isHeartWin = isVictory && (finalFloor >= 56);
                System.out.println(String.format(
                    "[STS-AI-RUN-RESULT] Run Complete -> Final Floor: %d | Victory: %b | HeartWin: %b",
                    finalFloor, isVictory, isHeartWin));

                flushUnknownEntityTelemetry(
                    new File("telemetry"),
                    finalFloor,
                    isVictory,
                    Settings.seed != null ? Settings.seed.longValue() : 0L
                );

                System.out.println("[STS-AI] Restart: waiting for .run file flush before clean exit.");
                System.out.flush();
                waitForRunFileFlush(System.currentTimeMillis());
                System.exit(0);
                return;
            }

            AbstractPlayer p = AbstractDungeon.player;
            if (p == null) return;
            Settings.FAST_MODE = true;

            // 1. UI Screen Guards
            if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.SETTINGS
                || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.INPUT_SETTINGS
                || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.MASTER_DECK_VIEW
                || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.GAME_DECK_VIEW
                || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.DISCARD_VIEW
                || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.EXHAUST_VIEW
                || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.DOOR_UNLOCK
                || AbstractDungeon.screen == AbstractDungeon.CurrentScreen.NO_INTERACT) {
                return;
            }

            if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.GRID) {
                SearchClient.releaseCachedIsTree();
                macroDriver.handleGridSelectScreen(this);
                return;
            }

            if (CardCrawlGame.dungeonTransitionScreen != null && !CardCrawlGame.dungeonTransitionScreen.isComplete) {
                CardCrawlGame.dungeonTransitionScreen.isComplete = true;
            }

            if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.HAND_SELECT) {
                SearchClient.releaseCachedIsTree();
                macroDriver.handleHandSelectScreen(this);
                return;
            }

            if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.COMBAT_REWARD) {
                SearchClient.releaseCachedIsTree();
                macroDriver.handleCombatRewards(macroModel, model, this);
                return;
            }

            if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.CARD_REWARD) {
                SearchClient.releaseCachedIsTree();
                macroDriver.handleCardRewardScreen(macroModel, model, this);
                return;
            }

            if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.BOSS_REWARD) {
                SearchClient.releaseCachedIsTree();
                macroDriver.handleBossRelicScreen(macroModel, this);
                return;
            }

            if (AbstractDungeon.overlayMenu != null && AbstractDungeon.overlayMenu.proceedButton != null) {
                try {
                    Field hiddenField = ProceedButton.class.getDeclaredField("isHidden");
                    hiddenField.setAccessible(true);
                    boolean hidden = hiddenField.getBoolean(AbstractDungeon.overlayMenu.proceedButton);
                    if (!hidden) {
                        if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.MAP) {
                            return;
                        }
                        System.out.println("[STS-AI] Auto-Clicking Proceed Button...");
                        clickProceed();
                        actionCooldown = ACTION_DELAY;
                        return;
                    }
                } catch (Exception e) {
                    System.err.println("[STS-AI][WARN] ProceedButton visibility probe failed: " + e.getMessage());
                }
            }

            // 2. Map Screen & Pathfinding
            if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.MAP) {
                SearchClient.releaseCachedIsTree();
                macroDriver.handleMapNavigation(macroModel, model, this);
                return;
            }

            // 3. Neow / Room Dialog Handling
            if (AbstractDungeon.getCurrRoom() instanceof com.megacrit.cardcrawl.neow.NeowRoom) {
                if (RoomEventDialog.optionList != null && !RoomEventDialog.optionList.isEmpty()) {
                    int bestIdx = -1;
                    UnifiedInference uniNeow = UnifiedInference.getIfEnabled();
                    if (uniNeow != null) {
                        try {
                            List<Integer> enabledIdx = new ArrayList<>();
                            List<String> enabledMsgs = new ArrayList<>();
                            for (int i = 0; i < RoomEventDialog.optionList.size(); i++) {
                                LargeDialogOptionButton b = RoomEventDialog.optionList.get(i);
                                if (!b.isDisabled) {
                                    enabledIdx.add(i);
                                    enabledMsgs.add(b.msg);
                                }
                            }
                            if (!enabledIdx.isEmpty()) {
                                UnifiedEncoder.UnifiedFrame uFrame = UnifiedEncoder.encodeLiveNeow(AbstractDungeon.player, enabledMsgs);
                                UnifiedInference.Result uRes = uniNeow.infer(uFrame);
                                int bestSlot = 0;
                                float bestScore = -1e9f;
                                for (int i = 0; i < Math.min(7, enabledIdx.size()); i++) {
                                    if (uFrame.candMask[i] > 0.5f && uRes.logits[i] > bestScore) {
                                        bestScore = uRes.logits[i];
                                        bestSlot = i;
                                    }
                                }
                                bestIdx = enabledIdx.get(bestSlot);
                            }
                        } catch (Exception e) {
                            System.err.println("[STS-AI][WARN] Neow UnifiedNet scoring failed: " + e.getMessage());
                            bestIdx = -1;
                        }
                    }
                    if (bestIdx < 0) {
                        bestIdx = macroDriver.pickEventOptionWithMacro(macroModel, RoomEventDialog.optionList, "neow event");
                    }
                    if (bestIdx >= 0) {
                        LargeDialogOptionButton btn = RoomEventDialog.optionList.get(bestIdx);
                        System.out.println("[STS-AI] Neow Dialog: Option #" + bestIdx + ": " + btn.msg);
                        btn.pressed = true;
                        if (btn.hb != null) {
                            btn.hb.clicked = true;
                            btn.hb.hovered = true;
                        }
                        RoomEventDialog.selectedOption = bestIdx;
                        RoomEventDialog.waitForInput = false;
                        actionCooldown = 0.4f;
                        return;
                    }
                }
                if (AbstractDungeon.dungeonMapScreen != null) {
                    AbstractDungeon.dungeonMapScreen.open(false);
                }
                macroDriver.handleMapNavigation(macroModel, model, this);
                return;
            }

            boolean inCombat = (AbstractDungeon.getCurrRoom() != null
                && AbstractDungeon.getCurrRoom().phase == AbstractRoom.RoomPhase.COMBAT);

            if (!inCombat) {
                MacroRouteDriver.autoManageOutOfCombatPotions(p, false);
            }

            if (!inCombat && RoomEventDialog.optionList != null && !RoomEventDialog.optionList.isEmpty()) {
                String evName = (AbstractDungeon.getCurrMapNode() != null
                    && AbstractDungeon.getCurrMapNode().room != null
                    && AbstractDungeon.getCurrMapNode().room.event != null)
                    ? AbstractDungeon.getCurrMapNode().room.event.getClass().getSimpleName() : "event";
                int bestIdx = macroDriver.pickEventOptionWithMacro(macroModel, RoomEventDialog.optionList, evName);
                if (bestIdx >= 0) {
                    LargeDialogOptionButton btn = RoomEventDialog.optionList.get(bestIdx);
                    System.out.println("[STS-AI] RoomEventDialog: Triggering option #" + bestIdx + ": " + btn.msg);
                    btn.pressed = true;
                    if (btn.hb != null) {
                        btn.hb.clicked = true;
                        btn.hb.hovered = true;
                    }
                    RoomEventDialog.selectedOption = bestIdx;
                    RoomEventDialog.waitForInput = false;
                    actionCooldown = ACTION_DELAY;
                    return;
                }
            }

            if (!inCombat && AbstractDungeon.getCurrMapNode() != null
                && AbstractDungeon.getCurrMapNode().room != null
                && AbstractDungeon.getCurrMapNode().room.event != null) {
                if (macroDriver.handleMinigameEvent(AbstractDungeon.getCurrMapNode().room.event, this)) {
                    return;
                }
                if (AbstractDungeon.getCurrMapNode().room.event.imageEventText != null
                    && AbstractDungeon.getCurrMapNode().room.event.imageEventText.optionList != null) {
                    String evName = AbstractDungeon.getCurrMapNode().room.event.getClass().getSimpleName();
                    int bestIdx = macroDriver.pickEventOptionWithMacro(
                        macroModel, AbstractDungeon.getCurrMapNode().room.event.imageEventText.optionList, evName);
                    if (bestIdx >= 0) {
                        LargeDialogOptionButton btn = AbstractDungeon.getCurrMapNode().room.event.imageEventText.optionList.get(bestIdx);
                        if (AbstractDungeon.getCurrMapNode().room.event instanceof com.megacrit.cardcrawl.events.city.KnowingSkull
                            && btn.msg != null && btn.msg.toLowerCase(java.util.Locale.ROOT).contains("potion")) {
                            MacroRouteDriver.autoManageOutOfCombatPotions(p, true);
                        }
                        System.out.println("[STS-AI] GenericEventDialog: Triggering option #" + bestIdx + ": " + btn.msg);
                        btn.pressed = true;
                        if (btn.hb != null) {
                            btn.hb.clicked = true;
                            btn.hb.hovered = true;
                        }
                        GenericEventDialog.selectedOption = bestIdx;
                        GenericEventDialog.waitForInput = false;
                        actionCooldown = ACTION_DELAY;
                        return;
                    }
                }
            }

            if (AbstractDungeon.getCurrMapNode() == null) {
                if (AbstractDungeon.dungeonMapScreen != null) {
                    AbstractDungeon.dungeonMapScreen.open(false);
                }
                macroDriver.handleMapNavigation(macroModel, model, this);
                return;
            }

            // 4. Room-Specific Dispatch
            AbstractRoom room = AbstractDungeon.getCurrMapNode().room;
            if (room == null) return;

            if (room instanceof MonsterRoomBoss) {
                MonsterRoomBoss bossRoom = (MonsterRoomBoss) room;
                if (bossRoom.phase == AbstractRoom.RoomPhase.COMBAT) {
                    combatDriver.handleCombatTurn(p, model, this);
                } else {
                    if (AbstractDungeon.combatRewardScreen != null
                        && !AbstractDungeon.combatRewardScreen.hasTakenAll
                        && !AbstractDungeon.combatRewardScreen.rewards.isEmpty()) {
                        if (AbstractDungeon.screen != AbstractDungeon.CurrentScreen.COMBAT_REWARD) {
                            AbstractDungeon.combatRewardScreen.open();
                        } else {
                            macroDriver.handleCombatRewards(macroModel, model, this);
                        }
                        actionCooldown = ACTION_DELAY;
                    } else if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.BOSS_REWARD) {
                        macroDriver.handleBossRelicScreen(macroModel, this);
                    } else if (AbstractDungeon.bossRelicScreen != null
                        && AbstractDungeon.bossRelicScreen.relics != null
                        && !AbstractDungeon.bossRelicScreen.relics.isEmpty()) {
                        macroDriver.handleBossRelicScreen(macroModel, this);
                    } else {
                        System.out.println("[STS-AI] Boss Room: clicking Proceed via native routing.");
                        if (AbstractDungeon.overlayMenu != null && AbstractDungeon.overlayMenu.proceedButton != null) {
                            AbstractDungeon.overlayMenu.proceedButton.show();
                            clickProceed();
                        }
                        actionCooldown = 1.0f;
                    }
                }
                return;
            }

            if (room instanceof TreasureRoomBoss) {
                macroDriver.handleBossTreasure((TreasureRoomBoss) room, macroModel, this);
                return;
            }

            if (room instanceof MonsterRoom) {
                if (room.phase == AbstractRoom.RoomPhase.COMBAT) {
                    combatDriver.handleCombatTurn(p, model, this);
                } else {
                    if (AbstractDungeon.combatRewardScreen != null
                        && !AbstractDungeon.combatRewardScreen.hasTakenAll
                        && !AbstractDungeon.combatRewardScreen.rewards.isEmpty()) {
                        if (AbstractDungeon.screen != AbstractDungeon.CurrentScreen.COMBAT_REWARD) {
                            AbstractDungeon.combatRewardScreen.open();
                        } else {
                            macroDriver.handleCombatRewards(macroModel, model, this);
                        }
                        actionCooldown = ACTION_DELAY;
                    } else {
                        if (AbstractDungeon.dungeonMapScreen != null) {
                            AbstractDungeon.dungeonMapScreen.open(false);
                        }
                        macroDriver.handleMapNavigation(macroModel, model, this);
                    }
                }
                return;
            }

            if (room instanceof RestRoom) {
                macroDriver.handleCampfire((RestRoom) room, p, macroModel, model, this);
                return;
            }

            if (room instanceof EventRoom) {
                if (room.phase == AbstractRoom.RoomPhase.COMBAT) {
                    combatDriver.handleCombatTurn(p, model, this);
                } else if (AbstractDungeon.combatRewardScreen != null
                        && !AbstractDungeon.combatRewardScreen.hasTakenAll
                        && !AbstractDungeon.combatRewardScreen.rewards.isEmpty()) {
                    if (AbstractDungeon.screen != AbstractDungeon.CurrentScreen.COMBAT_REWARD) {
                        AbstractDungeon.combatRewardScreen.open();
                    } else {
                        macroDriver.handleCombatRewards(macroModel, model, this);
                    }
                    actionCooldown = ACTION_DELAY;
                } else if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.COMBAT_REWARD) {
                    macroDriver.handleCombatRewards(macroModel, model, this);
                    actionCooldown = ACTION_DELAY;
                } else {
                    macroDriver.handleEvent(room, macroModel, model, this);
                }
                return;
            }

            if (room instanceof TreasureRoom) {
                macroDriver.handleTreasure((TreasureRoom) room, macroModel, model, this);
                return;
            }

            if (room instanceof ShopRoom) {
                macroDriver.handleShop(macroModel, model, this);
                return;
            }

        } catch (Throwable t) {
            System.out.println("[STS-AI] ControllerError: " + t.getClass().getSimpleName() + ": " + t.getMessage());
            System.err.println("[STS-AI] Safe caught exception in controller loop: " + t.getMessage());
            actionCooldown = ACTION_DELAY;
        }
    }

    public void clickProceed() {
        try {
            ProceedButton pb = AbstractDungeon.overlayMenu.proceedButton;
            Field hbField = ProceedButton.class.getDeclaredField("hb");
            hbField.setAccessible(true);
            com.megacrit.cardcrawl.helpers.Hitbox hb = (com.megacrit.cardcrawl.helpers.Hitbox) hbField.get(pb);
            if (hb != null) {
                hb.clicked = true;
            }
        } catch (Exception e) {
            System.out.println("[STS-AI] ControllerError: clickProceed failed: " + e);
        }
    }

    private void handleMainMenuAutoStart() {
        MainMenuScreen mm = CardCrawlGame.mainMenuScreen;
        if (mm == null) return;

        if (mm.screen == MainMenuScreen.CurScreen.MAIN_MENU) {
            if (mm.buttons != null) {
                for (MenuButton btn : mm.buttons) {
                    if (btn.result == MenuButton.ClickResult.PLAY) {
                        System.out.println("[STS-AI] Main Menu: Auto-Clicking Play (Fresh Standard Run)...");
                        UnifiedEncoder.snapshotAndResetUnknownEntities();
                        btn.hb.clicked = true;
                        actionCooldown = ACTION_DELAY;
                        return;
                    }
                }
                for (MenuButton btn : mm.buttons) {
                    if (btn.result == MenuButton.ClickResult.RESUME_GAME) {
                        System.out.println("[STS-AI] Main Menu: Auto-Resuming Game (Continue)...");
                        btn.hb.clicked = true;
                        actionCooldown = ACTION_DELAY;
                        return;
                    }
                }
            }
        } else if (mm.screen == MainMenuScreen.CurScreen.PANEL_MENU) {
            if (mm.panelScreen != null && mm.panelScreen.panels != null && !mm.panelScreen.panels.isEmpty()) {
                System.out.println("[STS-AI] Mode Select: Auto-Clicking Standard Run...");
                mm.panelScreen.panels.get(0).hb.clicked = true;
                actionCooldown = ACTION_DELAY;
                return;
            }
        } else if (mm.screen == MainMenuScreen.CurScreen.CHAR_SELECT) {
            if (mm.charSelectScreen != null) {
                if (!mm.charSelectScreen.options.isEmpty() && mm.charSelectScreen.options.get(0).hb != null) {
                    mm.charSelectScreen.options.get(0).hb.clicked = true;
                }
                injectSeedIfSpecified();
                injectAscensionIfSpecified(mm.charSelectScreen);
                if (mm.charSelectScreen.confirmButton != null && mm.charSelectScreen.confirmButton.hb != null) {
                    System.out.println("[STS-AI] Char Select: Auto-Clicking Embark...");
                    mm.charSelectScreen.confirmButton.hb.clicked = true;
                    actionCooldown = ACTION_DELAY;
                    return;
                }
            }
        }
    }

    private static void injectSeedIfSpecified() {
        if (Settings.seed != null && Settings.seedSet) return;
        String seedProp = System.getProperty("stsai.seed");
        if (seedProp == null || seedProp.trim().isEmpty()) {
            seedProp = System.getenv("STSAI_SEED");
        }
        if (seedProp == null || seedProp.trim().isEmpty()) {
            File sf = new File("stsai_seed.txt");
            if (sf.exists() && sf.isFile()) {
                try (BufferedReader br = new BufferedReader(new FileReader(sf))) {
                    seedProp = br.readLine();
                } catch (Exception e) {
                    System.err.println("[STS-AI][WARN] Failed reading stsai_seed.txt: " + e.getMessage());
                }
            }
        }
        if (seedProp != null && !seedProp.trim().isEmpty()) {
            String seedStr = seedProp.trim();
            try {
                long seed;
                try {
                    seed = Long.parseLong(seedStr);
                } catch (NumberFormatException nfe) {
                    seed = SeedHelper.getLong(seedStr);
                }
                Settings.seedSet = true;
                Settings.seed = seed;
                Settings.specialSeed = null;
                Settings.isDailyRun = false;
                SeedHelper.cachedSeed = null;
                System.out.println("[STS-AI] Injected fixed seed: " + seedStr + " -> Settings.seed=" + seed);
            } catch (Exception e) {
                System.err.println("[STS-AI] Failed to inject seed: " + e.getMessage());
            }
        }
    }

    private static void injectAscensionIfSpecified(CharacterSelectScreen charSelectScreen) {
        int asc = STSAIUnlockPatch.readAscensionOverride();
        if (asc <= 0) {
            return;
        }
        if (charSelectScreen != null) {
            if (charSelectScreen.options != null) {
                CharacterOption targetOpt = null;
                for (CharacterOption opt : charSelectScreen.options) {
                    if (opt != null && opt.selected) {
                        targetOpt = opt;
                        break;
                    }
                }
                if (targetOpt == null && !charSelectScreen.options.isEmpty()) {
                    targetOpt = charSelectScreen.options.get(0);
                }
                if (targetOpt != null) {
                    STSAIUnlockPatch.ensureOptionMaxAscension(targetOpt, asc);
                }
            }
            STSAIUnlockPatch.ensureScreenAscensionUnlocked(charSelectScreen);
            charSelectScreen.isAscensionMode = true;
            charSelectScreen.ascensionLevel = asc;
            if (CharacterSelectScreen.A_TEXT != null
                    && asc >= 1 && asc <= CharacterSelectScreen.A_TEXT.length) {
                charSelectScreen.ascLevelInfoString = CharacterSelectScreen.A_TEXT[asc - 1];
            }
        }
        AbstractDungeon.isAscensionMode = true;
        AbstractDungeon.ascensionLevel = asc;
        if (lastInjectedAscensionLogged != asc) {
            lastInjectedAscensionLogged = asc;
            System.out.println("[STS-AI] Injected Ascension level: " + asc);
        }
    }

    private static String escapeJson(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            if (ch == '\\') sb.append("\\\\");
            else if (ch == '"') sb.append("\\\"");
            else if (ch == '\n') sb.append("\\n");
            else if (ch == '\r') sb.append("\\r");
            else if (ch == '\t') sb.append("\\t");
            else if (ch < 0x20) sb.append(String.format("\\u%04x", (int) ch));
            else sb.append(ch);
        }
        return sb.toString();
    }

    static void flushUnknownEntityTelemetry(File runsDir, int finalFloor, boolean isVictory, long seed) {
        try {
            Map<String, Long> counts = UnifiedEncoder.snapshotAndResetUnknownEntities();
            if (runsDir == null) return;
            runsDir.mkdirs();
            File outFile = new File(runsDir, "unknown_entities.jsonl");
            StringBuilder sb = new StringBuilder();
            sb.append("{\"ts\":").append(System.currentTimeMillis());
            sb.append(",\"seed\":\"").append(seed).append("\"");
            sb.append(",\"floor\":").append(finalFloor);
            sb.append(",\"victory\":").append(isVictory ? "true" : "false");
            sb.append(",\"counts\":{");
            boolean first = true;
            for (Map.Entry<String, Long> e : counts.entrySet()) {
                if (!first) sb.append(',');
                first = false;
                sb.append('"').append(escapeJson(e.getKey())).append("\":").append(e.getValue());
            }
            sb.append("}}\n");
            try (BufferedWriter bw = new BufferedWriter(
                new OutputStreamWriter(new FileOutputStream(outFile, true), StandardCharsets.UTF_8)
            )) {
                bw.write(sb.toString());
            }
        } catch (Exception e) {
            System.err.println("[STS-AI][WARN] Failed to flush unknown_entities telemetry: " + e.getMessage());
        }
    }

    static boolean waitForRunFileFlush(long exitRequestedAtMs) {
        return waitForRunFileFlush(new File("runs", "IRONCLAD"), exitRequestedAtMs, 3000L);
    }

    static boolean waitForRunFileFlush(File runsDir, long exitRequestedAtMs, long timeoutMs) {
        long deadline = exitRequestedAtMs + Math.max(300L, timeoutMs);
        long minWaitUntil = exitRequestedAtMs + Math.min(50L, timeoutMs);
        while (true) {
            long now = System.currentTimeMillis();
            if (runsDir != null && runsDir.isDirectory() && now >= minWaitUntil) {
                File[] files = runsDir.listFiles();
                if (files != null) {
                    for (File f : files) {
                        if (f != null && f.isFile() && f.getName().endsWith(".run")
                            && f.length() > 0 && f.lastModified() >= exitRequestedAtMs - 5000L) {
                            return true;
                        }
                    }
                }
            }
            if (now >= deadline) {
                return false;
            }
            try {
                Thread.sleep(25L);
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
                return false;
            }
        }
    }
}
