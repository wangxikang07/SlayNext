package com.stsai;

import com.evacipated.cardcrawl.modthespire.lib.SpireInitializer;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.localization.UIStrings;

import basemod.BaseMod;
import basemod.interfaces.PostInitializeSubscriber;
import basemod.interfaces.PostUpdateSubscriber;

/**
 * Slay the Spire AI Mod entry point.
 *
 * Hooks into the game via BaseMod's PostInitialize to install an
 * AI controller that reads the game state, encodes it, runs the
 * exported ONNX policy network, and plays the chosen action.
 *
 * ModTheSpire requires the entry point to be annotated @SpireInitializer
 * with a static initialize() method; otherwise the class is never loaded.
 */
@SpireInitializer
public class STSAIMod implements PostInitializeSubscriber, PostUpdateSubscriber {

    public static final String MOD_ID = "stsai";
    public static final String MOD_NAME = "STS AI Controller";
    public static final String MOD_VERSION = "0.1.0";

    private static AIBattleController controller;

    /** Called by ModTheSpire on startup. */
    public static void initialize() {
        STSAIMod mod = new STSAIMod();
    }

    public STSAIMod() {
        BaseMod.subscribe(this);
    }

    @Override
    public void receivePostInitialize() {
        // fidelity11 deploy-integrity: print the EXACT build identity at boot so
        // every real-game log shows which jar/onnx is running (kills the stale-
        // jar incident class: two past evals ran outdated jars unnoticed).
        printBuildInfo();
        // Low-memory boot: when UnifiedNet is active (default Epoch 8+), skip loading the 3 legacy
        // ONNX sessions (ai_model / macro_model / macro_critic), saving ~150-250 MB native RAM/instance.
        if (UnifiedInference.getIfEnabled() != null) {
            controller = new AIBattleController(null, true);
            System.out.println("[STS-AI] Controller initialized (Unified mode: skipped 3 legacy ONNX sessions).");
        } else {
            ONNXInference model = new ONNXInference("/ai_model.onnx");
            controller = new AIBattleController(model);
            System.out.println("[STS-AI] Controller initialized. Legacy ONNX models loaded.");
            reportMacroDimTrim();
        }
    }

    /** Prints the MacroInference dim-trim warning (if any) during startup. */
    private static void reportMacroDimTrim() {
        String w = MacroInference.getLastTrimWarning();
        if (w == null) return;
        System.out.println("[STS-AI] !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
        System.out.println("[STS-AI] !! MACRO INPUT DIM MISMATCH (see MacroInference)");
        System.out.println("[STS-AI] !! " + w);
        System.out.println("[STS-AI] !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!");
    }

    private static void printBuildInfo() {
        java.util.Properties p = new java.util.Properties();
        try (java.io.InputStream is = STSAIMod.class.getResourceAsStream("/buildinfo.properties")) {
            if (is == null) {
                System.out.println("[STS-AI] BUILD: UNKNOWN (no buildinfo.properties in jar!)");
                return;
            }
            p.load(is);
        } catch (Exception e) {
            System.out.println("[STS-AI] BUILD: unreadable buildinfo (" + e + ")");
            return;
        }
        System.out.println("[STS-AI] BUILD tag=" + p.getProperty("build.tag", "?")
                + " | built=" + p.getProperty("build.timestamp", "?")
                + " | ckpt=" + p.getProperty("build.ckpt", "?")
                + " | onnx_sha256=" + p.getProperty("onnx.sha256", "?")
                + " | macro_onnx_sha256=" + p.getProperty("macro_onnx.sha256", "?")
                + " | macro_critic_sha256=" + p.getProperty("macro_critic.sha256", "?")
                + " | sim=" + p.getProperty("sim.version", "?"));
    }

    /** Called every game frame — drives the AI controller. */
    @Override
    public void receivePostUpdate() {
        if (controller != null) {
            controller.onUpdate();
        }
    }

    public static AIBattleController getController() {
        return controller;
    }
}
