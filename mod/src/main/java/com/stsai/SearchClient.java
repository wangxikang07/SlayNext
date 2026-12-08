package com.stsai;

import java.io.BufferedReader;
import java.io.File;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.io.PrintWriter;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

public class SearchClient {

    public static class Result {
        public final boolean ok;
        public final int actionId;
        public final String command;
        public final String desc;
        public final double latencyMs;
        public final String channel; // "JNI" | "SOCKET"
        public final String error;

        public Result(boolean ok, int actionId, String command, String desc, double latencyMs, String channel, String error) {
            this.ok = ok;
            this.actionId = actionId;
            this.command = command;
            this.desc = desc;
            this.latencyMs = latencyMs;
            this.channel = channel != null ? channel : "UNKNOWN";
            this.error = error;
        }

        public Result(boolean ok, int actionId, String command, String desc, double latencyMs, String error) {
            this(ok, actionId, command, desc, latencyMs, "UNKNOWN", error);
        }

        public static Result fail(String err, String channel) {
            return new Result(false, -1, "", "", 0.0, channel, err);
        }

        public static Result fail(String err) {
            return new Result(false, -1, "", "", 0.0, isNativeLoaded ? "JNI" : "SOCKET", err);
        }
    }

    public static final int ACTION_DIM = 76;
    public static final int END_TURN_ACTION = 75;

    public static final int DIRECT_RESP_MAGIC_V2 = 0x53545352;
    public static final int DIRECT_RESP_HEADER_BYTES = 24;

    // 128 KB pre-allocated off-heap direct buffers for zero-copy binary JNI V2/V3 search evaluation
    public static final java.nio.ByteBuffer directReqBuf =
        java.nio.ByteBuffer.allocateDirect(131072).order(java.nio.ByteOrder.LITTLE_ENDIAN);
    public static final java.nio.ByteBuffer directRespBuf =
        java.nio.ByteBuffer.allocateDirect(1024).order(java.nio.ByteOrder.LITTLE_ENDIAN);

    private static final String HOST = "127.0.0.1";
    private static final int PORT = 18080;

    private static final long INITIAL_BACKOFF_MS = 2000L;
    private static final long MAX_BACKOFF_MS = 30000L;
    private static volatile long socketNextAttemptTime = 0L;
    private static volatile int socketFailCount = 0;

    private static volatile boolean isNativeLoaded = false;
    private static Throwable nativeLoadError = null;
    private static String nativeLibraryPath = null;

    /**
     * Flat roll-out search instead of the PUCT tree. Off unless asked for, either
     * by JVM property (-Dstsai.search.flat=1) or by environment (STSAI_SEARCH_FLAT=1,
     * the same channel the gate already uses for STSAI_SEARCH / STSAI_SEARCH_MODE).
     * Declared before the loader block below, which prints it.
     */
    private static final boolean FLAT_SEARCH = readFlatSearch();
    private static final boolean IS_TREE_V3 = readIsTreeV3();
    private static final boolean IS_TREE_REUSE = readIsTreeReuse();

    private static boolean readBoolFlag(String sysProp, String envVar, boolean defaultVal) {
        String prop = System.getProperty(sysProp);
        if (prop == null) prop = System.getenv(envVar);
        if (prop == null || prop.trim().isEmpty()) return defaultVal;
        String v = prop.trim().toLowerCase();
        if (v.equals("1") || v.equals("true") || v.equals("yes") || v.equals("on")) return true;
        if (v.equals("0") || v.equals("false") || v.equals("no") || v.equals("off")) return false;
        return defaultVal;
    }

    private static boolean readFlatSearch() {
        return readBoolFlag("stsai.search.flat", "STSAI_SEARCH_FLAT", false);
    }

    private static boolean readIsTreeV3() {
        String leafMode = System.getenv("STSAI_IS_TREE_LEAF_MODE");
        if (leafMode != null && "0".equals(leafMode.trim())) {
            return false;
        }
        return readBoolFlag("stsai.is_tree.v3", "STSAI_IS_TREE_V3", true);
    }

    private static boolean readIsTreeReuse() {
        return readBoolFlag("stsai.is_tree.reuse", "STSAI_IS_TREE_REUSE", false);
    }

    public static boolean isIsTreeV3Enabled() {
        return IS_TREE_V3;
    }

    public static boolean isIsTreeReuseEnabled() {
        return IS_TREE_REUSE;
    }

    static {
        // Attempt loading native Rust search engine
        java.util.List<String> candidatePaths = new java.util.ArrayList<String>();
        String envPath = System.getenv("STSAI_DLL_PATH");
        if (envPath != null && !envPath.trim().isEmpty()) candidatePaths.add(envPath.trim());
        String propPath = System.getProperty("stsai.dll.path");
        if (propPath != null && !propPath.trim().isEmpty()) candidatePaths.add(propPath.trim());
        candidatePaths.add("sts_native_search.dll");
        candidatePaths.add("c:/made_in_AI/slay/sts_native_search.dll");
        candidatePaths.add("sts_rust_engine.dll");
        candidatePaths.add("sts_rust_engine.pyd");
        candidatePaths.add("c:/made_in_AI/slay/sts_rust_engine.pyd");
        candidatePaths.add("c:/made_in_AI/slay/slay_next/rust_engine/target/release/sts_rust_engine.dll");
        candidatePaths.add("slay_next/rust_engine/target/release/sts_rust_engine.dll");

        boolean loaded = false;
        for (String cp : candidatePaths) {
            try {
                File f = new File(cp);
                if (f.exists() && f.isFile()) {
                    System.load(f.getAbsolutePath());
                    loaded = true;
                    isNativeLoaded = true;
                    nativeLibraryPath = f.getAbsolutePath();
                    System.out.println("[STS-AI] *** NATIVE JNI ACCELERATION VERIFIED (sts_rust_engine) from: " + nativeLibraryPath + " ***");
                    break;
                }
            } catch (Throwable t) {
                System.out.println("[STS-AI][JNI-LOAD-ERROR] Failed to load " + cp + ": " + t.toString());
            }
        }
        if (!loaded) {
            try {
                System.loadLibrary("sts_rust_engine");
                isNativeLoaded = true;
                nativeLibraryPath = "java.library.path:sts_rust_engine";
                System.out.println("[STS-AI] *** NATIVE JNI ACCELERATION VERIFIED via System.loadLibrary ***");
            } catch (Throwable t) {
                nativeLoadError = t;
                System.out.println("[STS-AI] Native sts_rust_engine not loaded (" + t.getMessage() + "), using socket search fallback.");
            }
        }
        String rootMode = System.getProperty("stsai.search.root", System.getenv("STS_MCTS_ROOT") != null ? System.getenv("STS_MCTS_ROOT") : "puct");
        float priorTau = 1.6f;
        try {
            String tauProp = System.getProperty("stsai.search.prior.tau", System.getenv("STS_MCTS_PRIOR_TAU"));
            if (tauProp != null && !tauProp.trim().isEmpty()) {
                priorTau = Float.parseFloat(tauProp.trim());
            }
        } catch (Throwable ignored) {}
        System.out.println("[STS-AI] SEARCH MODE: "
                + (FLAT_SEARCH ? "flat roll-out (-Dstsai.search.flat=1)" : (rootMode + " tree (prior_tau=" + priorTau + ")"))
                + " | IS_TREE_V3=" + (IS_TREE_V3 ? "on" : "off")
                + " | IS_TREE_REUSE=" + (IS_TREE_REUSE ? "on" : "off"));
        if (isNativeLoaded) {
            try {
                nativeSetSearchConfig(rootMode, priorTau);
            } catch (Throwable t) {
                System.out.println("[STS-AI] Optional nativeSetSearchConfig skipped: " + t.getMessage());
            }
            loadBundledPlayoutWeights();
        }
    }

    private static void loadBundledPlayoutWeights() {
        try {
            java.io.InputStream is = SearchClient.class.getResourceAsStream("/playout_weights.json");
            if (is == null) {
                File f = new File("playout_weights.json");
                if (f.exists() && f.isFile()) {
                    is = new java.io.FileInputStream(f);
                }
            }
            if (is == null) {
                System.out.println("[STS-AI][WARN] playout_weights.json not found in jar or working dir — MCTS using default heuristic playout weights.");
                return;
            }
            try {
                java.io.ByteArrayOutputStream baos = new java.io.ByteArrayOutputStream();
                byte[] buf = new byte[4096];
                int nRead;
                while ((nRead = is.read(buf)) != -1) {
                    baos.write(buf, 0, nRead);
                }
                String payload = new String(baos.toByteArray(), StandardCharsets.UTF_8);
                int applied = nativeSetPlayoutWeights(payload);
                if (applied > 0) {
                    System.out.println("[STS-AI] Loaded playout_weights.json (" + applied + " weights)");
                }
            } finally {
                is.close();
            }
        } catch (Throwable t) {
            System.out.println("[STS-AI] Optional playout_weights.json load skipped: " + t.getMessage());
        }
    }

    public static boolean isNativeAvailable() {
        return isNativeLoaded;
    }

    public static String getNativeLibraryPath() {
        return nativeLibraryPath;
    }

    public static Throwable getNativeLoadError() {
        return nativeLoadError;
    }

    private static native String nativeSearch(String snapshotJson, int simulations);
    // Flat roll-out search: the same leaf evaluator as nativeSearch, but every
    // root action gets an equal share of the simulations and is played out
    // greedily to a real ending (no PUCT tree, no risk-averse vote). On the
    // trainer this structure measured +8.06 floors over the tree arm on the same
    // weights and seeds. Opt-in until it has been measured on this client:
    //   -Dstsai.search.flat=1
    private static native String nativeSearchFlat(String snapshotJson, int simulations);


    private static native String nativePlan(String snapshotJson);
    private static native int nativePreviewActions(String snapshotJson, int[] actions, float[] outRewards, int[] outFlags, float[] outObs);
    private static native int nativeSetPlayoutWeights(String weightsJson);
    private static native int nativeSetSearchConfig(String rootMode, float priorTau);
    public static native void evaluateDirect(java.nio.ByteBuffer reqBuf, java.nio.ByteBuffer respBuf);
    private static native long nativeTreeInit(ByteBuffer reqBuf, float[] rootLogits, float rootValue, int nSims, long seed);
    private static native int nativeTreeStep(long handle, float[] evalLogits, float[] evalValues, ByteBuffer outWireBuf, int maxBatch);
    private static native int nativeTreeFinish(long handle, float[] outPi);
    static native int nativeTreeFinishKeep(long handle, float[] outPi);
    static native int nativeTreeReRoot(long handle, int takenAction, ByteBuffer reqBuf, float[] rootLogits, float rootValue, int nSims, long seed);
    static native int nativeTreeRelease(long handle);

    static long nativeTreeInitForTest(ByteBuffer reqBuf, float[] rootLogits, float rootValue, int nSims, long seed) {
        return nativeTreeInit(reqBuf, rootLogits, rootValue, nSims, seed);
    }

    static int nativeTreeStepForTest(long handle, float[] evalLogits, float[] evalValues, ByteBuffer outWireBuf, int maxBatch) {
        return nativeTreeStep(handle, evalLogits, evalValues, outWireBuf, maxBatch);
    }

    private static long activeTreeHandle = 0L;
    private static int activeTreeFloor = -1;
    private static int activeTreeTurn = -1;
    private static int activeTreeLastAction = -1;
    private static int totalReuseAttempts = 0;
    private static int totalReuseHits = 0;

    public static synchronized void releaseCachedIsTree() {
        if (activeTreeHandle > 0L) {
            if (isNativeLoaded) {
                try {
                    nativeTreeRelease(activeTreeHandle);
                } catch (Throwable ignored) {}
            }
            activeTreeHandle = 0L;
        }
        activeTreeFloor = -1;
        activeTreeTurn = -1;
        activeTreeLastAction = -1;
    }

    public static synchronized int getTreeReuseHits() {
        return totalReuseHits;
    }

    public static synchronized int getTreeReuseAttempts() {
        return totalReuseAttempts;
    }

    private static final int IS_TREE_MAX_BATCH = 8;
    private static final ByteBuffer treeWireBuf =
        ByteBuffer.allocateDirect(IS_TREE_MAX_BATCH * UnifiedEncoder.UNIFIED_WIRE_BYTES).order(ByteOrder.LITTLE_ENDIAN);
    private static final float[][] fastLogitCache = new float[IS_TREE_MAX_BATCH + 1][];
    private static final float[][] fastValCache = new float[IS_TREE_MAX_BATCH + 1][];
    static {
        for (int k = 1; k <= IS_TREE_MAX_BATCH; k++) {
            fastLogitCache[k] = new float[k * ACTION_DIM];
            fastValCache[k] = new float[k];
        }
    }

    public interface LeafEvaluator {
        UnifiedInference.BatchResult eval(List<UnifiedEncoder.UnifiedFrame> frames) throws Exception;
    }

    public static synchronized Result queryIsTreeWithEvaluator(
        ByteBuffer reqBuf,
        float[] rootLogits,
        float rootValue,
        int nSims,
        long seed,
        LeafEvaluator evaluator
    ) {
        if (!isNativeLoaded) {
            return Result.fail("Native JNI search library not loaded", "JNI_IS_TREE");
        }
        long t0 = System.nanoTime();
        long handle = 0L;
        boolean finished = false;
        try {
            handle = nativeTreeInit(reqBuf, rootLogits, rootValue, Math.max(1, nSims), seed);
            if (handle <= 0L) {
                return Result.fail("nativeTreeInit returned invalid handle", "JNI_IS_TREE");
            }
            float[] evalLogits = null;
            float[] evalValues = null;
            while (true) {
                treeWireBuf.clear();
                treeWireBuf.order(ByteOrder.LITTLE_ENDIAN);
                int k = nativeTreeStep(handle, evalLogits, evalValues, treeWireBuf, IS_TREE_MAX_BATCH);
                if (k < 0) {
                    return Result.fail("nativeTreeStep failed code=" + k, "JNI_IS_TREE");
                }
                if (k == 0) {
                    break;
                }
                treeWireBuf.rewind();
                treeWireBuf.order(ByteOrder.LITTLE_ENDIAN);
                List<UnifiedEncoder.UnifiedFrame> frames = new ArrayList<UnifiedEncoder.UnifiedFrame>(k);
                for (int i = 0; i < k; i++) {
                    frames.add(UnifiedEncoder.readWireFrame(treeWireBuf));
                }
                UnifiedInference.BatchResult br = evaluator.eval(frames);
                if (br == null || br.values == null || br.logits == null || br.values.length != k || br.logits.length != k) {
                    return Result.fail("LeafEvaluator batch size mismatch for k=" + k, "JNI_IS_TREE");
                }
                evalLogits = new float[k * ACTION_DIM];
                evalValues = new float[k];
                for (int i = 0; i < k; i++) {
                    evalValues[i] = br.values[i];
                    System.arraycopy(br.logits[i], 0, evalLogits, i * ACTION_DIM, Math.min(ACTION_DIM, br.logits[i].length));
                }
            }
            float[] outPi = new float[ACTION_DIM];
            int bestAction = nativeTreeFinish(handle, outPi);
            finished = true;
            double latMs = (System.nanoTime() - t0) / 1_000_000.0;
            if (bestAction < 0 || bestAction >= ACTION_DIM) {
                return Result.fail("nativeTreeFinish invalid action=" + bestAction, "JNI_IS_TREE");
            }
            return new Result(true, bestAction, "ACTION " + bestAction, "Native JNI IS-Tree action " + bestAction, latMs, "JNI_IS_TREE", null);
        } catch (Throwable t) {
            return Result.fail(t.getClass().getSimpleName() + ": " + t.getMessage(), "JNI_IS_TREE");
        } finally {
            if (handle > 0L && !finished) {
                try {
                    nativeTreeFinish(handle, null);
                } catch (Throwable ignored) {}
            }
        }
    }

    /**
     * Zero-allocation fast path for {@link UnifiedInference}: unpacks directly from {@code treeWireBuf}
     * via pre-allocated flat buffers and writes `[jniNs, unpackNs, ortNs]` into optional `optTimingsNs`.
     */
    public static synchronized Result queryIsTreeFast(
        ByteBuffer reqBuf,
        float[] rootLogits,
        float rootValue,
        int nSims,
        long seed,
        UnifiedInference uniModel,
        long[] optTimingsNs
    ) {
        if (!isNativeLoaded) {
            return Result.fail("Native JNI search library not loaded", "JNI_IS_TREE");
        }
        if (uniModel == null) {
            return Result.fail("UnifiedInference unavailable", "JNI_IS_TREE");
        }
        long t0 = System.nanoTime();
        long handle = 0L;
        boolean finished = false;
        long jniNs = 0L;
        long unpackNs = 0L;
        long ortNs = 0L;
        long[] stepNs = new long[2];
        try {
            long tj0 = System.nanoTime();
            handle = nativeTreeInit(reqBuf, rootLogits, rootValue, Math.max(1, nSims), seed);
            jniNs += System.nanoTime() - tj0;
            if (handle <= 0L) {
                return Result.fail("nativeTreeInit returned invalid handle", "JNI_IS_TREE");
            }
            float[] evalLogits = null;
            float[] evalValues = null;
            while (true) {
                treeWireBuf.clear();
                treeWireBuf.order(ByteOrder.LITTLE_ENDIAN);
                long ts0 = System.nanoTime();
                int k = nativeTreeStep(handle, evalLogits, evalValues, treeWireBuf, IS_TREE_MAX_BATCH);
                jniNs += System.nanoTime() - ts0;
                if (k < 0) {
                    return Result.fail("nativeTreeStep failed code=" + k, "JNI_IS_TREE");
                }
                if (k == 0) {
                    break;
                }
                float[] lBuf = fastLogitCache[k];
                float[] vBuf = fastValCache[k];
                uniModel.inferWireBuffer(treeWireBuf, k, lBuf, vBuf, stepNs);
                unpackNs += stepNs[0];
                ortNs += stepNs[1];
                evalLogits = lBuf;
                evalValues = vBuf;
            }
            float[] outPi = new float[ACTION_DIM];
            long tf0 = System.nanoTime();
            int bestAction = nativeTreeFinish(handle, outPi);
            jniNs += System.nanoTime() - tf0;
            finished = true;
            if (optTimingsNs != null && optTimingsNs.length >= 3) {
                optTimingsNs[0] = jniNs;
                optTimingsNs[1] = unpackNs;
                optTimingsNs[2] = ortNs;
            }
            double latMs = (System.nanoTime() - t0) / 1_000_000.0;
            if (bestAction < 0 || bestAction >= ACTION_DIM) {
                return Result.fail("nativeTreeFinish invalid action=" + bestAction, "JNI_IS_TREE");
            }
            return new Result(true, bestAction, "ACTION " + bestAction, "Native JNI IS-Tree Fast action " + bestAction, latMs, "JNI_IS_TREE", null);
        } catch (Throwable t) {
            return Result.fail(t.getClass().getSimpleName() + ": " + t.getMessage(), "JNI_IS_TREE");
        } finally {
            if (handle > 0L && !finished) {
                try {
                    nativeTreeFinish(handle, null);
                } catch (Throwable ignored) {}
            }
        }
    }

    public static synchronized Result queryIsTree(
        com.megacrit.cardcrawl.characters.AbstractPlayer p,
        UnifiedInference uniModel,
        float[] rootLogits,
        float rootValue,
        int nSims,
        long seed
    ) {
        if (!isNativeLoaded) {
            return Result.fail("Native JNI search library not loaded", "JNI_IS_TREE");
        }
        if (uniModel == null) {
            return Result.fail("UnifiedInference unavailable", "JNI_IS_TREE");
        }
        boolean useV3 = IS_TREE_V3;
        String baseChannel = useV3 ? "JNI_IS_TREE_V3" : "JNI_IS_TREE";
        try {
            if (useV3) {
                BossSnapshotBuilder.writeDirectV3(p, directReqBuf, null, nSims, false);
            } else {
                BossSnapshotBuilder.writeDirect(p, directReqBuf, null, nSims, false);
            }
        } catch (Throwable t) {
            releaseCachedIsTree();
            return Result.fail(t.getClass().getSimpleName() + ": " + t.getMessage(), baseChannel);
        }

        if (!IS_TREE_REUSE) {
            if (activeTreeHandle > 0L) {
                releaseCachedIsTree();
            }
            Result r = queryIsTreeFast(directReqBuf, rootLogits, rootValue, nSims, seed, uniModel, null);
            if (!r.ok) return r;
            return new Result(r.ok, r.actionId, r.command, r.desc, r.latencyMs, baseChannel, r.error);
        }

        long t0 = System.nanoTime();
        int currFloor = com.megacrit.cardcrawl.dungeons.AbstractDungeon.floorNum;
        int currTurn = com.megacrit.cardcrawl.dungeons.AbstractDungeon.actionManager != null
            ? com.megacrit.cardcrawl.dungeons.AbstractDungeon.actionManager.turn : 1;
        long handle = 0L;
        boolean reused = false;
        boolean kept = false;
        try {
            if (activeTreeHandle > 0L
                && activeTreeFloor == currFloor
                && activeTreeTurn == currTurn
                && activeTreeLastAction >= 0
                && activeTreeLastAction != END_TURN_ACTION) {
                totalReuseAttempts++;
                int rr = nativeTreeReRoot(
                    activeTreeHandle,
                    activeTreeLastAction,
                    directReqBuf,
                    rootLogits,
                    rootValue,
                    Math.max(1, nSims),
                    seed
                );
                if (rr == 1) {
                    handle = activeTreeHandle;
                    reused = true;
                    totalReuseHits++;
                } else {
                    releaseCachedIsTree();
                }
            } else if (activeTreeHandle > 0L) {
                releaseCachedIsTree();
            }

            if (handle <= 0L) {
                handle = nativeTreeInit(directReqBuf, rootLogits, rootValue, Math.max(1, nSims), seed);
                if (handle <= 0L) {
                    return Result.fail("nativeTreeInit returned invalid handle", baseChannel);
                }
            }

            float[] evalLogits = null;
            float[] evalValues = null;
            long[] stepNs = new long[2];
            while (true) {
                treeWireBuf.clear();
                treeWireBuf.order(ByteOrder.LITTLE_ENDIAN);
                int k = nativeTreeStep(handle, evalLogits, evalValues, treeWireBuf, IS_TREE_MAX_BATCH);
                if (k < 0) {
                    return Result.fail("nativeTreeStep failed code=" + k, baseChannel);
                }
                if (k == 0) {
                    break;
                }
                float[] lBuf = fastLogitCache[k];
                float[] vBuf = fastValCache[k];
                uniModel.inferWireBuffer(treeWireBuf, k, lBuf, vBuf, stepNs);
                evalLogits = lBuf;
                evalValues = vBuf;
            }

            float[] outPi = new float[ACTION_DIM];
            int bestAction = nativeTreeFinishKeep(handle, outPi);
            double latMs = (System.nanoTime() - t0) / 1_000_000.0;
            if (bestAction < 0 || bestAction >= ACTION_DIM) {
                return Result.fail("nativeTreeFinishKeep invalid action=" + bestAction, baseChannel);
            }
            if (bestAction != END_TURN_ACTION) {
                activeTreeHandle = handle;
                activeTreeFloor = currFloor;
                activeTreeTurn = currTurn;
                activeTreeLastAction = bestAction;
                kept = true;
            } else {
                nativeTreeRelease(handle);
                activeTreeHandle = 0L;
                activeTreeFloor = -1;
                activeTreeTurn = -1;
                activeTreeLastAction = -1;
                kept = true;
            }
            String ch = reused ? (baseChannel + "_REUSE") : baseChannel;
            return new Result(true, bestAction, "ACTION " + bestAction,
                "Native JNI IS-Tree action " + bestAction + (reused ? " (reused)" : ""), latMs, ch, null);
        } catch (Throwable t) {
            releaseCachedIsTree();
            return Result.fail(t.getClass().getSimpleName() + ": " + t.getMessage(), baseChannel);
        } finally {
            if (handle > 0L && !kept) {
                try {
                    nativeTreeRelease(handle);
                } catch (Throwable ignored) {}
                if (activeTreeHandle == handle) {
                    activeTreeHandle = 0L;
                    activeTreeFloor = -1;
                    activeTreeTurn = -1;
                    activeTreeLastAction = -1;
                }
            }
        }
    }

    public static class ActionPreview {
        public final int action;
        public final float reward;
        public final boolean isTerminal;
        public final boolean isWin;
        public final float[] obs;

        public ActionPreview(int action, float reward, boolean isTerminal, boolean isWin, float[] obs) {
            this.action = action;
            this.reward = reward;
            this.isTerminal = isTerminal;
            this.isWin = isWin;
            this.obs = obs;
        }
    }

    public static java.util.List<ActionPreview> previewActions(String snapshotJson, int[] actions) {
        if (!isNativeLoaded || actions == null || actions.length == 0) {
            return java.util.Collections.emptyList();
        }
        int n = actions.length;
        float[] outRewards = new float[n];
        int[] outFlags = new int[n * 2];
        float[] outObs = new float[n * StateEncoder.OBS_DIM];

        try {
            int ret = nativePreviewActions(snapshotJson, actions, outRewards, outFlags, outObs);
            if (ret <= 0) {
                return java.util.Collections.emptyList();
            }
            java.util.List<ActionPreview> list = new java.util.ArrayList<>(ret);
            for (int i = 0; i < ret; i++) {
                float[] obs = new float[StateEncoder.OBS_DIM];
                System.arraycopy(outObs, i * StateEncoder.OBS_DIM, obs, 0, StateEncoder.OBS_DIM);
                boolean terminal = outFlags[i * 2] != 0;
                boolean win = outFlags[i * 2 + 1] != 0;
                list.add(new ActionPreview(actions[i], outRewards[i], terminal, win, obs));
            }
            return list;
        } catch (Throwable t) {
            System.out.println("[STS-AI] nativePreviewActions failed: " + t.getMessage());
            return java.util.Collections.emptyList();
        }
    }

    public static String queryPlan(String snapshotJson) {
        if (isNativeLoaded) {
            try {
                return nativePlan(snapshotJson);
            } catch (Throwable t) {
                System.out.println("[STS-AI] Native plan call failed: " + t.getMessage());
            }
        }
        return "{\"ok\":false,\"status\":\"error\",\"error\":\"Native library unavailable for plan\"}";
    }

    public static Result query(String snapshotJson, int simulations, int timeoutMs) {
        if (isNativeLoaded) {
            long t0 = System.currentTimeMillis();
            try {
                String respLine = FLAT_SEARCH
                        ? nativeSearchFlat(snapshotJson, simulations)
                        : nativeSearch(snapshotJson, simulations);
                if (respLine != null && !respLine.isEmpty()) {
                    if (isResponseOk(respLine)) {
                        int actionId = extractInt(respLine, "action_id");
                        if (actionId < 0 || actionId > END_TURN_ACTION) {
                            return Result.fail("invalid action id from native search: " + actionId, "JNI");
                        }
                        String cmd = extractString(respLine, "command");
                        String desc = extractString(respLine, "desc");
                        double lat = System.currentTimeMillis() - t0;
                        return new Result(true, actionId, cmd, desc, lat, "JNI", null);
                    } else {
                        String errMsg = extractString(respLine, "error");
                        if (errMsg.isEmpty()) errMsg = extractString(respLine, "message");
                        return Result.fail("native search error: " + errMsg, "JNI");
                    }
                }
            } catch (Throwable t) {
                System.out.println("[STS-AI] Native search call failed (" + t.getMessage() + "), falling back to socket.");
            }
        }
        return querySocket(snapshotJson, simulations, timeoutMs);
    }

    public static synchronized Result readDirectResponse(long elapsedNanos) {
        directRespBuf.order(java.nio.ByteOrder.LITTLE_ENDIAN);
        int magic = directRespBuf.getInt(0);
        if (magic != DIRECT_RESP_MAGIC_V2) {
            return Result.fail(String.format("bad direct response magic 0x%08x", magic), "JNI_DIRECT");
        }
        boolean ok = directRespBuf.get(4) != 0;
        boolean flatUsed = directRespBuf.get(5) != 0;
        int actionId = directRespBuf.getInt(8);
        int latUs = directRespBuf.getInt(16);
        int errLen = directRespBuf.getShort(20) & 0xFFFF;
        double latMs = latUs > 0 ? (latUs / 1000.0) : (elapsedNanos / 1_000_000.0);
        if (!ok) {
            String errMsg = "native direct evaluation failed";
            if (errLen > 0 && DIRECT_RESP_HEADER_BYTES + errLen <= directRespBuf.capacity()) {
                byte[] errBytes = new byte[errLen];
                for (int i = 0; i < errLen; i++) {
                    errBytes[i] = directRespBuf.get(DIRECT_RESP_HEADER_BYTES + i);
                }
                errMsg = new String(errBytes, StandardCharsets.UTF_8);
            }
            return Result.fail(errMsg, "JNI_DIRECT");
        }
        String label = flatUsed ? "Native JNI direct flat rollout action " : "Native JNI direct MCTS action ";
        return new Result(true, actionId, "ACTION " + actionId, label + actionId, latMs, "JNI_DIRECT", null);
    }

    public static boolean isFlatSearchEnabled() {
        return FLAT_SEARCH;
    }

    public static synchronized Result queryDirect(
        com.megacrit.cardcrawl.characters.AbstractPlayer p,
        float[] prior,
        int simulations
    ) {
        if (!isNativeAvailable()) {
            return Result.fail("Native JNI search library not loaded", "JNI_DIRECT");
        }
        try {
            BossSnapshotBuilder.writeDirect(p, directReqBuf, prior, simulations, FLAT_SEARCH);
            directRespBuf.order(java.nio.ByteOrder.LITTLE_ENDIAN);
            directRespBuf.putInt(0, 0);
            long t0 = System.nanoTime();
            evaluateDirect(directReqBuf, directRespBuf);
            return readDirectResponse(System.nanoTime() - t0);
        } catch (Throwable t) {
            System.err.println("[STS-AI][WARN] queryDirect failed: " + t.getClass().getSimpleName() + ": " + t.getMessage());
            return Result.fail(t.getClass().getSimpleName() + ": " + t.getMessage(), "JNI_DIRECT");
        }
    }

    public static Result queryJsonDirectCompare(String snapshotJson, int simulations, boolean flatMode) {
        if (!isNativeAvailable()) {
            return Result.fail("Native JNI search library not loaded", "JNI_DIRECT");
        }
        long t0 = System.currentTimeMillis();
        String respLine = flatMode ? nativeSearchFlat(snapshotJson, simulations) : nativeSearch(snapshotJson, simulations);
        if (respLine != null && !respLine.isEmpty() && isResponseOk(respLine)) {
            int actionId = extractInt(respLine, "action_id");
            String cmd = extractString(respLine, "command");
            String desc = extractString(respLine, "desc");
            double lat = System.currentTimeMillis() - t0;
            return new Result(true, actionId, cmd, desc, lat, "JNI", null);
        }
        return Result.fail("native search error", "JNI");
    }

    public static synchronized Result queryDirectFromJson(String snapshotJson, int simulations, boolean flatMode) {
        if (!isNativeAvailable()) {
            return Result.fail("Native JNI search library not loaded", "JNI_DIRECT");
        }
        try {
            BossSnapshotBuilder.writeDirectFromJson(snapshotJson, directReqBuf, simulations, flatMode);
            directRespBuf.order(java.nio.ByteOrder.LITTLE_ENDIAN);
            directRespBuf.putInt(0, 0);
            long t0 = System.nanoTime();
            evaluateDirect(directReqBuf, directRespBuf);
            return readDirectResponse(System.nanoTime() - t0);
        } catch (Throwable t) {
            return Result.fail(t.getClass().getSimpleName() + ": " + t.getMessage(), "JNI_DIRECT");
        }
    }

    public static Result querySocket(String snapshotJson, int simulations, int timeoutMs) {
        long now = System.currentTimeMillis();
        if (now < socketNextAttemptTime) {
            long remainingMs = socketNextAttemptTime - now;
            return Result.fail("Socket search offline (in backoff cooldown, " + remainingMs + "ms remaining)", "SOCKET");
        }

        long t0 = System.currentTimeMillis();
        try (Socket socket = new Socket()) {
            socket.connect(new InetSocketAddress(HOST, PORT), Math.min(timeoutMs, 200));
            socket.setSoTimeout(timeoutMs);

            PrintWriter out = new PrintWriter(new OutputStreamWriter(socket.getOutputStream(), StandardCharsets.UTF_8), true);
            BufferedReader in = new BufferedReader(new InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8));

            String req = "{\"cmd\":\"recommend\",\"simulations\":" + simulations + ",\"game_state\":" + snapshotJson + "}";
            out.println(req);

            String respLine = in.readLine();
            if (respLine == null || respLine.trim().isEmpty()) {
                recordSocketFailure("Empty response from search server");
                return Result.fail("empty response from search server", "SOCKET");
            }

            // Connection succeeded, reset circuit breaker
            socketFailCount = 0;
            socketNextAttemptTime = 0L;

            if (isResponseOk(respLine)) {
                int actionId = extractInt(respLine, "action_id");
                String cmd = extractString(respLine, "command");
                String desc = extractString(respLine, "desc");
                double lat = System.currentTimeMillis() - t0;
                return new Result(true, actionId, cmd, desc, lat, "SOCKET", null);
            } else {
                String errMsg = extractString(respLine, "message");
                if (errMsg.isEmpty()) errMsg = extractString(respLine, "error");
                return Result.fail("server error: " + errMsg, "SOCKET");
            }
        } catch (Throwable t) {
            recordSocketFailure(t.getClass().getSimpleName() + ": " + t.getMessage());
            return Result.fail(t.getClass().getSimpleName() + ": " + t.getMessage(), "SOCKET");
        }
    }

    private static synchronized void recordSocketFailure(String reason) {
        socketFailCount++;
        long backoff = Math.min(MAX_BACKOFF_MS, INITIAL_BACKOFF_MS * (1L << Math.min(socketFailCount - 1, 4)));
        socketNextAttemptTime = System.currentTimeMillis() + backoff;
        System.err.println(String.format(
            "[STS-AI][FAIL-FAST] JNI unavailable/failed and Socket search server unreachable (%s). Fail count=%d. Next retry in %d ms.",
            reason, socketFailCount, backoff
        ));
    }

    public static Result query(String snapshotJson, int simulations) {
        return query(snapshotJson, simulations, 2500);
    }

    static boolean isResponseOk(String respLine) {
        if (respLine == null || respLine.isEmpty()) return false;
        if (extractBoolean(respLine, "ok")) return true;
        String status = extractString(respLine, "status");
        return "ok".equalsIgnoreCase(status) || "success".equalsIgnoreCase(status);
    }

    private static int findKeyColon(String json, String key) {
        if (json == null || json.isEmpty() || key == null || key.isEmpty()) return -1;
        String pattern = "\"" + key + "\"";
        int fromIdx = 0;
        while (fromIdx < json.length()) {
            int idx = json.indexOf(pattern, fromIdx);
            if (idx < 0) return -1;
            int afterPattern = idx + pattern.length();
            int p = afterPattern;
            while (p < json.length() && Character.isWhitespace(json.charAt(p))) {
                p++;
            }
            if (p < json.length() && json.charAt(p) == ':') {
                return p;
            }
            fromIdx = afterPattern;
        }
        return -1;
    }

    static int extractInt(String json, String key) {
        int colon = findKeyColon(json, key);
        if (colon < 0) return -1;
        int start = colon + 1;
        while (start < json.length() && (Character.isWhitespace(json.charAt(start)) || json.charAt(start) == '"')) {
            start++;
        }
        int end = start;
        while (end < json.length() && (Character.isDigit(json.charAt(end)) || json.charAt(end) == '-')) {
            end++;
        }
        if (start == end) return -1;
        try {
            return Integer.parseInt(json.substring(start, end));
        } catch (Exception e) {
            return -1;
        }
    }

    static String extractString(String json, String key) {
        int colon = findKeyColon(json, key);
        if (colon < 0) return "";
        int q1 = colon + 1;
        while (q1 < json.length() && Character.isWhitespace(json.charAt(q1))) {
            q1++;
        }
        if (q1 >= json.length() || json.charAt(q1) != '"') return "";

        StringBuilder sb = new StringBuilder();
        boolean escaped = false;
        for (int i = q1 + 1; i < json.length(); i++) {
            char c = json.charAt(i);
            if (escaped) {
                sb.append(c);
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                return sb.toString();
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    static boolean extractBoolean(String json, String key) {
        int colon = findKeyColon(json, key);
        if (colon < 0) return false;
        int start = colon + 1;
        while (start < json.length() && (Character.isWhitespace(json.charAt(start)) || json.charAt(start) == '"')) {
            start++;
        }
        return json.startsWith("true", start) || json.startsWith("True", start);
    }

    static double extractDouble(String json, String key) {
        int colon = findKeyColon(json, key);
        if (colon < 0) return 0.0;
        int start = colon + 1;
        while (start < json.length() && (Character.isWhitespace(json.charAt(start)) || json.charAt(start) == '"')) {
            start++;
        }
        int end = start;
        while (end < json.length() && (Character.isDigit(json.charAt(end)) || json.charAt(end) == '-' || json.charAt(end) == '.')) {
            end++;
        }
        if (start == end) return 0.0;
        try {
            return Double.parseDouble(json.substring(start, end));
        } catch (Exception e) {
            return 0.0;
        }
    }
}

