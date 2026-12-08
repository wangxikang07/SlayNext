package com.stsai;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.Socket;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.nio.LongBuffer;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Epoch 8 Unified ONNX Runtime wrapper for {@code unified_model.onnx}.
 *
 * Strictly public-only: verifies all 9 public tensor inputs match the contract and rejects any
 * model exposing a {@code priv} input node. Safe no-op when {@code unified_model.onnx} is absent
 * and {@code -Dstsai.unified} is {@code auto} or {@code 0}.
 */
public final class UnifiedInference implements AutoCloseable {
    public static final String[] EXPECTED_INPUT_NAMES = new String[] {
        "tok_ints", "tok_feats", "pool_ids", "pool_feats", "pool_counts",
        "cand_refs", "cand_feats", "cand_mask", "mode_decision",
        "pw_ints", "pw_feats", "mv_ints", "mv_feats"
    };

    public static final class Result {
        public final float[] logits;
        public final float value;

        public Result(float[] logits, float value) {
            this.logits = logits;
            this.value = value;
        }
    }

    public static final class BatchResult {
        public final float[][] logits;
        public final float[] values;

        public BatchResult(float[][] logits, float[] values) {
            this.logits = logits;
            this.values = values;
        }
    }

    private static volatile boolean sInitialized = false;
    private static volatile UnifiedInference sInstance = null;

    private static final int MAX_FAST_BATCH = 64;
    private static final int GPU_PROTO_MAGIC = 0x53545335;
    private static final int WIRE_INTS_PER_FRAME = UnifiedEncoder.UNIFIED_WIRE_BYTES / 4; // 4451
    private static final int N_TOK_INTS = UnifiedEncoder.N_CORE * 4;
    private static final int N_TOK_FEATS = UnifiedEncoder.N_CORE * UnifiedEncoder.TOK_FEAT_DIM;
    private static final int N_POOL_IDS = UnifiedEncoder.N_POOLS * UnifiedEncoder.POOL_CAP;
    private static final int N_POOL_FEATS = UnifiedEncoder.N_POOLS * UnifiedEncoder.POOL_CAP * UnifiedEncoder.POOL_FEAT_DIM;
    private static final int N_POOL_COUNTS = UnifiedEncoder.N_POOLS;
    private static final int N_CAND_REFS = UnifiedEncoder.N_CANDS * 4;
    private static final int N_CAND_FEATS = UnifiedEncoder.N_CANDS * UnifiedEncoder.CAND_FEAT_DIM;
    private static final int N_CAND_MASK = UnifiedEncoder.N_CANDS;
    private static final int N_PW_INTS = UnifiedEncoder.PW_CAP * 2;
    private static final int N_PW_FEATS = UnifiedEncoder.PW_CAP * UnifiedEncoder.PW_FEAT_DIM;
    private static final int N_MV_INTS = UnifiedEncoder.MV_CAP * 2;
    private static final int N_MV_FEATS = UnifiedEncoder.MV_CAP * UnifiedEncoder.MV_FEAT_DIM;

    private OrtEnvironment env;
    private OrtSession session;
    private byte[] deferredModelBytes;
    private boolean closed = false;

    // Optional Wave 5 local shared GPU micro-batch TCP client (auto-fallback to CPU ORT on error/timeout)
    private final String gpuHost;
    private final int gpuPort;
    private final int gpuTimeoutMs;
    private Socket gpuSock = null;
    private OutputStream gpuOut = null;
    private DataInputStream gpuIn = null;
    private boolean gpuInCooldown = false;
    private long gpuCooldownUntilNs = 0L;
    private int gpuConsecutiveFails = 0;
    private boolean gpuPermanentlyDisabled = false;
    private long gpuSuccessCalls = 0L;
    private long gpuFallbackCalls = 0L;
    private final byte[] gpuRespHdrBuf = new byte[12];
    // 8-byte header prefix + wire payload enables single coalesced TCP write under TCP_NODELAY (Audit L1)
    private final byte[] gpuReqBuf = new byte[8 + MAX_FAST_BATCH * UnifiedEncoder.UNIFIED_WIRE_BYTES];
    private final byte[] gpuRespScratch = new byte[MAX_FAST_BATCH * (UnifiedEncoder.N_CANDS + 1) * 4];

    private final long[] fastTokInts = new long[MAX_FAST_BATCH * N_TOK_INTS];
    private final float[] fastTokFeats = new float[MAX_FAST_BATCH * N_TOK_FEATS];
    private final long[] fastPoolIds = new long[MAX_FAST_BATCH * N_POOL_IDS];
    private final float[] fastPoolFeats = new float[MAX_FAST_BATCH * N_POOL_FEATS];
    private final float[] fastPoolCounts = new float[MAX_FAST_BATCH * N_POOL_COUNTS];
    private final long[] fastCandRefs = new long[MAX_FAST_BATCH * N_CAND_REFS];
    private final float[] fastCandFeats = new float[MAX_FAST_BATCH * N_CAND_FEATS];
    private final float[] fastCandMask = new float[MAX_FAST_BATCH * N_CAND_MASK];
    private final long[] fastModeDec = new long[MAX_FAST_BATCH * 2];
    private final long[] fastPwInts = new long[MAX_FAST_BATCH * N_PW_INTS];
    private final float[] fastPwFeats = new float[MAX_FAST_BATCH * N_PW_FEATS];
    private final long[] fastMvInts = new long[MAX_FAST_BATCH * N_MV_INTS];
    private final float[] fastMvFeats = new float[MAX_FAST_BATCH * N_MV_FEATS];
    private final int[] scratchInt = new int[Math.max(N_CAND_REFS, N_POOL_IDS)];

    /** Shared ORT SessionOptions honoring -Dstsai.ort.threads / STSAI_ORT_THREADS to prevent 20-thread-per-JVM oversubscription. */
    public static OrtSession.SessionOptions createOrtSessionOptions(int defaultIntraThreads) throws OrtException {
        int threads = defaultIntraThreads;
        String prop = System.getProperty("stsai.ort.threads");
        if (prop == null || prop.trim().isEmpty()) {
            prop = System.getenv("STSAI_ORT_THREADS");
        }
        if (prop != null && !prop.trim().isEmpty()) {
            try {
                threads = Math.max(1, Math.min(8, Integer.parseInt(prop.trim())));
            } catch (NumberFormatException ignored) {}
        }
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(Math.max(1, threads));
        opts.setInterOpNumThreads(1);
        return opts;
    }

    public UnifiedInference(byte[] modelBytes) throws OrtException {
        this(modelBytes, readGpuServerSpec(), readGpuServerTimeoutMs());
    }

    public UnifiedInference(byte[] modelBytes, String gpuServerSpec, int gpuTimeoutMs) throws OrtException {
        String parsedHost = null;
        int parsedPort = 0;
        if (gpuServerSpec != null) {
            String spec = gpuServerSpec.trim();
            if (!spec.isEmpty()) {
                int colon = spec.lastIndexOf(':');
                if (colon > 0 && colon < spec.length() - 1) {
                    try {
                        String h = spec.substring(0, colon).trim();
                        int p = Integer.parseInt(spec.substring(colon + 1).trim());
                        if (!h.isEmpty() && p > 0 && p <= 65535) {
                            parsedHost = h;
                            parsedPort = p;
                        }
                    } catch (NumberFormatException ignored) {}
                }
                if (parsedHost == null || parsedPort <= 0) {
                    System.err.println("[STS-AI][WARN] Ignoring malformed stsai.gpu_server spec: '" + spec + "' (expected host:port)");
                }
            }
        }
        this.gpuHost = parsedHost;
        this.gpuPort = parsedPort;
        this.gpuTimeoutMs = Math.max(50, Math.min(2000, gpuTimeoutMs));
        this.deferredModelBytes = modelBytes;
        if (this.gpuHost != null && this.gpuPort > 0) {
            // Low-memory Wave 5 mode: defer loading onnxruntime.dll + 22 MB unified_model.onnx CPU session
            // unless a GPU-server fallback actually occurs (saves ~300-500 MB native RAM per JVM instance).
            System.out.println("[STS-AI] Wave 5 GPU inference client enabled -> "
                + this.gpuHost + ":" + this.gpuPort + " (timeout=" + this.gpuTimeoutMs + "ms, lazy CPU ORT fallback)");
        } else {
            ensureLocalOrtSession();
        }
    }

    /** Lazily initialize & contract-verify the in-process CPU OrtSession (eager when no GPU server is set). */
    private synchronized void ensureLocalOrtSession() throws OrtException {
        if (this.closed) {
            throw new IllegalStateException("UnifiedInference has been closed");
        }
        if (this.session != null) {
            return;
        }
        byte[] bytes = this.deferredModelBytes;
        if (bytes == null || bytes.length == 0) {
            try {
                bytes = loadModelBytes();
            } catch (Exception ex) {
                throw new IllegalStateException("Failed loading /unified_model.onnx for CPU ORT fallback: " + ex.getMessage(), ex);
            }
        }
        if (bytes == null || bytes.length == 0) {
            throw new IllegalStateException("Missing /unified_model.onnx for CPU ORT session");
        }
        OrtEnvironment e = OrtEnvironment.getEnvironment();
        OrtSession s;
        try (OrtSession.SessionOptions opts = createOrtSessionOptions(2)) {
            s = e.createSession(bytes, opts);
        }
        Set<String> inNames = s.getInputNames();
        for (String n : inNames) {
            if (n.toLowerCase(java.util.Locale.ROOT).contains("priv")) {
                s.close();
                throw new IllegalStateException("Refusing ONNX with privileged input: " + n);
            }
        }
        if (inNames.size() != EXPECTED_INPUT_NAMES.length) {
            s.close();
            throw new IllegalStateException("Unexpected unified ONNX input count: " + inNames);
        }
        for (String req : EXPECTED_INPUT_NAMES) {
            if (!inNames.contains(req)) {
                s.close();
                throw new IllegalStateException("Missing unified ONNX input: " + req);
            }
        }
        this.env = e;
        this.session = s;
        this.deferredModelBytes = null;
    }

    @Override
    public synchronized void close() {
        this.closed = true;
        closeGpuSocket();
        this.deferredModelBytes = null;
        if (session != null) {
            try {
                session.close();
            } catch (Exception ignored) {}
            session = null;
        }
    }

    public boolean isGpuClientConfigured() {
        return gpuHost != null && gpuPort > 0;
    }

    private static String readGpuServerSpec() {
        String prop = System.getProperty("stsai.gpu_server");
        if (prop == null || prop.trim().isEmpty()) {
            prop = System.getenv("STSAI_GPU_SERVER");
        }
        return prop == null ? "" : prop.trim();
    }

    private static int readGpuServerTimeoutMs() {
        String prop = System.getProperty("stsai.gpu_server.timeout_ms");
        if (prop == null || prop.trim().isEmpty()) {
            prop = System.getenv("STSAI_GPU_SERVER_TIMEOUT_MS");
        }
        if (prop != null && !prop.trim().isEmpty()) {
            try {
                return Integer.parseInt(prop.trim());
            } catch (NumberFormatException ignored) {}
        }
        return 200;
    }

    public synchronized long getGpuSuccessCalls() {
        return gpuSuccessCalls;
    }

    public synchronized long getGpuFallbackCalls() {
        return gpuFallbackCalls;
    }

    private void closeGpuSocket() {
        if (gpuSock != null) {
            try { gpuSock.close(); } catch (IOException ignored) {}
        }
        gpuSock = null;
        gpuOut = null;
        gpuIn = null;
    }

    private void recordGpuFailure(String reason) {
        closeGpuSocket();
        gpuFallbackCalls++;
        gpuConsecutiveFails++;
        if (gpuConsecutiveFails >= 5) {
            gpuPermanentlyDisabled = true;
            System.err.println("[STS-AI][WARN] GPU server failed 5 consecutive times (" + reason
                + "); permanently falling back to in-process CPU ORT for this run.");
        } else {
            gpuInCooldown = true;
            gpuCooldownUntilNs = System.nanoTime() + 5_000_000_000L;
            if (gpuConsecutiveFails == 1) {
                System.err.println("[STS-AI][WARN] GPU server unavailable (" + reason
                    + "); transparently falling back to CPU ORT (retry in 5s).");
            }
        }
    }

    private boolean canAttemptGpu() {
        if (closed || gpuHost == null || gpuPort <= 0 || gpuPermanentlyDisabled) {
            return false;
        }
        if (!gpuInCooldown) {
            return true;
        }
        if (System.nanoTime() - gpuCooldownUntilNs < 0L) {
            return false;
        }
        gpuInCooldown = false;
        return true;
    }

    /** Send `gpuReqBuf[0 .. 8 + B * UNIFIED_WIRE_BYTES]` in a single coalesced TCP write (Audit L1/M1/M4). */
    private boolean tryGpuInferReqBuf(int B, float[] outLogitsFlat, float[] outValues) {
        if (!canAttemptGpu() || B <= 0 || B > MAX_FAST_BATCH) {
            return false;
        }
        ByteBuffer hdr = ByteBuffer.wrap(gpuReqBuf, 0, 8).order(ByteOrder.LITTLE_ENDIAN);
        hdr.putInt(0, GPU_PROTO_MAGIC);
        hdr.putInt(4, B);
        int reqLen = 8 + B * UnifiedEncoder.UNIFIED_WIRE_BYTES;
        int totRespBytes = B * (UnifiedEncoder.N_CANDS + 1) * 4;

        for (int attempt = 0; attempt < 2; attempt++) {
            boolean reused = (gpuSock != null && !gpuSock.isClosed() && gpuSock.isConnected());
            try {
                if (!reused) {
                    Socket s = new Socket();
                    gpuSock = s; // Assigned before connect so failure always closes socket (Audit M1)
                    s.setTcpNoDelay(true);
                    s.connect(new InetSocketAddress(gpuHost, gpuPort), gpuTimeoutMs);
                    s.setSoTimeout(gpuTimeoutMs);
                    gpuOut = s.getOutputStream();
                    gpuIn = new DataInputStream(s.getInputStream());
                }
                gpuOut.write(gpuReqBuf, 0, reqLen);
                gpuOut.flush();

                gpuIn.readFully(gpuRespHdrBuf, 0, 12);
                ByteBuffer rh = ByteBuffer.wrap(gpuRespHdrBuf, 0, 12).order(ByteOrder.LITTLE_ENDIAN);
                int magic = rh.getInt(0);
                int status = rh.getInt(4);
                int bOut = rh.getInt(8);
                if (magic != GPU_PROTO_MAGIC || status != 0 || bOut != B) {
                    recordGpuFailure("bad response magic=" + magic + " status=" + status + " bOut=" + bOut);
                    return false;
                }
                gpuIn.readFully(gpuRespScratch, 0, totRespBytes);
                ByteBuffer rb = ByteBuffer.wrap(gpuRespScratch, 0, totRespBytes).order(ByteOrder.LITTLE_ENDIAN);
                FloatBuffer rfb = rb.asFloatBuffer();
                rfb.get(outLogitsFlat, 0, B * UnifiedEncoder.N_CANDS);
                rfb.get(outValues, 0, B);
                gpuConsecutiveFails = 0;
                gpuSuccessCalls++;
                return true;
            } catch (IOException ex) {
                // Retry once on a fresh socket if a reused keep-alive connection was closed by peer (Audit M4)
                if (reused && attempt == 0) {
                    closeGpuSocket();
                    continue;
                }
                recordGpuFailure(ex.getClass().getSimpleName() + ": " + ex.getMessage());
                return false;
            }
        }
        return false;
    }

    /** Serialize a `UnifiedFrame` into the exact 17,804-byte little-endian public wire layout. */
    public static void writeFrameToWire(UnifiedEncoder.UnifiedFrame f, ByteBuffer dst) {
        dst.order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < UnifiedEncoder.N_CORE; i++) {
            for (int j = 0; j < 4; j++) dst.putInt(f.tokInts[i][j]);
        }
        for (int i = 0; i < UnifiedEncoder.N_CORE; i++) {
            for (int j = 0; j < UnifiedEncoder.TOK_FEAT_DIM; j++) dst.putFloat(f.tokFeats[i][j]);
        }
        for (int p = 0; p < UnifiedEncoder.N_POOLS; p++) {
            for (int c = 0; c < UnifiedEncoder.POOL_CAP; c++) dst.putInt(f.poolIds[p][c]);
        }
        for (int p = 0; p < UnifiedEncoder.N_POOLS; p++) {
            for (int c = 0; c < UnifiedEncoder.POOL_CAP; c++) {
                for (int k = 0; k < UnifiedEncoder.POOL_FEAT_DIM; k++) dst.putFloat(f.poolFeats[p][c][k]);
            }
        }
        for (int p = 0; p < UnifiedEncoder.N_POOLS; p++) dst.putFloat(f.poolCounts[p]);
        for (int a = 0; a < UnifiedEncoder.N_CANDS; a++) {
            for (int j = 0; j < 4; j++) dst.putInt(f.candRefs[a][j]);
        }
        for (int a = 0; a < UnifiedEncoder.N_CANDS; a++) {
            for (int k = 0; k < UnifiedEncoder.CAND_FEAT_DIM; k++) dst.putFloat(f.candFeats[a][k]);
        }
        for (int a = 0; a < UnifiedEncoder.N_CANDS; a++) dst.putFloat(f.candMask[a]);
        dst.putInt(f.mode);
        dst.putInt(f.decisionType);
        for (int i = 0; i < UnifiedEncoder.PW_CAP; i++) {
            dst.putInt(f.pwInts[i][0]);
            dst.putInt(f.pwInts[i][1]);
        }
        for (int i = 0; i < UnifiedEncoder.PW_CAP; i++) {
            for (int k = 0; k < UnifiedEncoder.PW_FEAT_DIM; k++) dst.putFloat(f.pwFeats[i][k]);
        }
        for (int i = 0; i < UnifiedEncoder.MV_CAP; i++) {
            dst.putInt(f.mvInts[i][0]);
            dst.putInt(f.mvInts[i][1]);
        }
        for (int i = 0; i < UnifiedEncoder.MV_CAP; i++) {
            for (int k = 0; k < UnifiedEncoder.MV_FEAT_DIM; k++) dst.putFloat(f.mvFeats[i][k]);
        }
    }

    public static UnifiedInference getIfEnabled() {
        String prop = System.getProperty("stsai.unified", System.getenv("STSAI_UNIFIED"));
        String mode = prop == null ? "auto" : prop.trim().toLowerCase(java.util.Locale.ROOT);
        if ("0".equals(mode) || "false".equals(mode) || "off".equals(mode)) {
            return null;
        }
        if (sInitialized) {
            return sInstance;
        }
        synchronized (UnifiedInference.class) {
            if (sInitialized) {
                return sInstance;
            }
            try {
                String gpuSpec = readGpuServerSpec();
                boolean hasResource = hasModelResource();
                if (!gpuSpec.isEmpty() && hasResource) {
                    UnifiedInference inst = new UnifiedInference((byte[]) null);
                    sInstance = inst;
                    if (inst.isGpuClientConfigured()) {
                        System.out.println("[STS-AI] UnifiedInference ready (Wave 5 GPU client mode; CPU ORT deferred)");
                    } else {
                        System.out.println("[STS-AI] UnifiedInference ready (malformed gpu_server; CPU ORT active)");
                    }
                } else {
                    byte[] bytes = loadModelBytes();
                    if (bytes != null && bytes.length > 0) {
                        sInstance = new UnifiedInference(bytes);
                        System.out.println("[STS-AI] UnifiedInference ready (unified_model.onnx loaded, " + bytes.length + " bytes)");
                    } else if ("1".equals(mode) || "true".equals(mode) || "on".equals(mode)) {
                        System.err.println("[STS-AI][WARN] -Dstsai.unified=1 requested but unified_model.onnx not found");
                    }
                }
            } catch (Throwable t) {
                System.err.println("[STS-AI][WARN] Failed loading unified_model.onnx (" + t.getMessage() + "), staying on legacy ONNX.");
                sInstance = null;
            } finally {
                sInitialized = true;
            }
            return sInstance;
        }
    }

    private static boolean hasModelResource() {
        String customPath = System.getProperty("stsai.unified.model", System.getenv("STSAI_UNIFIED_MODEL"));
        if (customPath != null && !customPath.trim().isEmpty()) {
            java.io.File f = new java.io.File(customPath.trim());
            if (f.exists() && f.isFile() && f.length() > 0L) {
                return true;
            }
        }
        return UnifiedInference.class.getResource("/unified_model.onnx") != null;
    }

    private static byte[] loadModelBytes() throws Exception {
        String customPath = System.getProperty("stsai.unified.model", System.getenv("STSAI_UNIFIED_MODEL"));
        if (customPath != null && !customPath.trim().isEmpty()) {
            java.io.File f = new java.io.File(customPath.trim());
            if (f.exists() && f.isFile()) {
                return java.nio.file.Files.readAllBytes(f.toPath());
            }
        }
        try (InputStream is = UnifiedInference.class.getResourceAsStream("/unified_model.onnx")) {
            if (is == null) return null;
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[16384];
            int r;
            while ((r = is.read(buf)) >= 0) {
                bos.write(buf, 0, r);
            }
            return bos.toByteArray();
        }
    }

    public synchronized Result infer(UnifiedEncoder.UnifiedFrame frame) throws OrtException {
        java.util.List<UnifiedEncoder.UnifiedFrame> one = java.util.Collections.singletonList(frame);
        BatchResult br = inferBatch(one);
        return new Result(br.logits[0], br.values[0]);
    }

    public synchronized BatchResult inferBatch(List<UnifiedEncoder.UnifiedFrame> frames) throws OrtException {
        int B = frames.size();
        if (B <= 0) {
            return new BatchResult(new float[0][0], new float[0]);
        }
        if (B <= MAX_FAST_BATCH && canAttemptGpu()) {
            ByteBuffer wb = ByteBuffer.wrap(gpuReqBuf, 8, B * UnifiedEncoder.UNIFIED_WIRE_BYTES).order(ByteOrder.LITTLE_ENDIAN);
            for (int b = 0; b < B; b++) {
                writeFrameToWire(frames.get(b), wb);
            }
            float[] flatLogits = new float[B * UnifiedEncoder.N_CANDS];
            float[] valsOut = new float[B];
            if (tryGpuInferReqBuf(B, flatLogits, valsOut)) {
                float[][] logits2d = new float[B][UnifiedEncoder.N_CANDS];
                for (int b = 0; b < B; b++) {
                    System.arraycopy(flatLogits, b * UnifiedEncoder.N_CANDS, logits2d[b], 0, UnifiedEncoder.N_CANDS);
                }
                return new BatchResult(logits2d, valsOut);
            }
        }
        long[] tokInts = new long[B * UnifiedEncoder.N_CORE * 4];
        float[] tokFeats = new float[B * UnifiedEncoder.N_CORE * UnifiedEncoder.TOK_FEAT_DIM];
        long[] poolIds = new long[B * UnifiedEncoder.N_POOLS * UnifiedEncoder.POOL_CAP];
        float[] poolFeats = new float[B * UnifiedEncoder.N_POOLS * UnifiedEncoder.POOL_CAP * UnifiedEncoder.POOL_FEAT_DIM];
        float[] poolCounts = new float[B * UnifiedEncoder.N_POOLS];
        long[] candRefs = new long[B * UnifiedEncoder.N_CANDS * 4];
        float[] candFeats = new float[B * UnifiedEncoder.N_CANDS * UnifiedEncoder.CAND_FEAT_DIM];
        float[] candMask = new float[B * UnifiedEncoder.N_CANDS];
        long[] modeDec = new long[B * 2];
        long[] pwInts = new long[B * N_PW_INTS];
        float[] pwFeats = new float[B * N_PW_FEATS];
        long[] mvInts = new long[B * N_MV_INTS];
        float[] mvFeats = new float[B * N_MV_FEATS];

        for (int b = 0; b < B; b++) {
            UnifiedEncoder.UnifiedFrame f = frames.get(b);
            int tiOff = b * UnifiedEncoder.N_CORE * 4;
            int tfOff = b * UnifiedEncoder.N_CORE * UnifiedEncoder.TOK_FEAT_DIM;
            for (int i = 0; i < UnifiedEncoder.N_CORE; i++) {
                for (int j = 0; j < 4; j++) tokInts[tiOff + i * 4 + j] = f.tokInts[i][j];
                System.arraycopy(f.tokFeats[i], 0, tokFeats, tfOff + i * UnifiedEncoder.TOK_FEAT_DIM, UnifiedEncoder.TOK_FEAT_DIM);
            }
            int piOff = b * UnifiedEncoder.N_POOLS * UnifiedEncoder.POOL_CAP;
            int pfOff = b * UnifiedEncoder.N_POOLS * UnifiedEncoder.POOL_CAP * UnifiedEncoder.POOL_FEAT_DIM;
            for (int p = 0; p < UnifiedEncoder.N_POOLS; p++) {
                poolCounts[b * UnifiedEncoder.N_POOLS + p] = f.poolCounts[p];
                for (int c = 0; c < UnifiedEncoder.POOL_CAP; c++) {
                    poolIds[piOff + p * UnifiedEncoder.POOL_CAP + c] = f.poolIds[p][c];
                    int baseF = pfOff + (p * UnifiedEncoder.POOL_CAP + c) * UnifiedEncoder.POOL_FEAT_DIM;
                    System.arraycopy(f.poolFeats[p][c], 0, poolFeats, baseF, UnifiedEncoder.POOL_FEAT_DIM);
                }
            }
            int crOff = b * UnifiedEncoder.N_CANDS * 4;
            int cfOff = b * UnifiedEncoder.N_CANDS * UnifiedEncoder.CAND_FEAT_DIM;
            for (int a = 0; a < UnifiedEncoder.N_CANDS; a++) {
                for (int j = 0; j < 4; j++) candRefs[crOff + a * 4 + j] = f.candRefs[a][j];
                System.arraycopy(f.candFeats[a], 0, candFeats, cfOff + a * UnifiedEncoder.CAND_FEAT_DIM, UnifiedEncoder.CAND_FEAT_DIM);
                candMask[b * UnifiedEncoder.N_CANDS + a] = f.candMask[a];
            }
            modeDec[b * 2] = f.mode;
            modeDec[b * 2 + 1] = f.decisionType;
            int pwiOff = b * N_PW_INTS;
            int pwfOff = b * N_PW_FEATS;
            for (int i = 0; i < UnifiedEncoder.PW_CAP; i++) {
                pwInts[pwiOff + i * 2] = f.pwInts[i][0];
                pwInts[pwiOff + i * 2 + 1] = f.pwInts[i][1];
                System.arraycopy(f.pwFeats[i], 0, pwFeats, pwfOff + i * UnifiedEncoder.PW_FEAT_DIM, UnifiedEncoder.PW_FEAT_DIM);
            }
            int mviOff = b * N_MV_INTS;
            int mvfOff = b * N_MV_FEATS;
            for (int i = 0; i < UnifiedEncoder.MV_CAP; i++) {
                mvInts[mviOff + i * 2] = f.mvInts[i][0];
                mvInts[mviOff + i * 2 + 1] = f.mvInts[i][1];
                System.arraycopy(f.mvFeats[i], 0, mvFeats, mvfOff + i * UnifiedEncoder.MV_FEAT_DIM, UnifiedEncoder.MV_FEAT_DIM);
            }
        }

        ensureLocalOrtSession();
        Map<String, OnnxTensor> inputs = new HashMap<>(16);
        try {
            inputs.put("tok_ints", OnnxTensor.createTensor(env, LongBuffer.wrap(tokInts), new long[] { B, UnifiedEncoder.N_CORE, 4 }));
            inputs.put("tok_feats", OnnxTensor.createTensor(env, FloatBuffer.wrap(tokFeats), new long[] { B, UnifiedEncoder.N_CORE, UnifiedEncoder.TOK_FEAT_DIM }));
            inputs.put("pool_ids", OnnxTensor.createTensor(env, LongBuffer.wrap(poolIds), new long[] { B, UnifiedEncoder.N_POOLS, UnifiedEncoder.POOL_CAP }));
            inputs.put("pool_feats", OnnxTensor.createTensor(env, FloatBuffer.wrap(poolFeats), new long[] { B, UnifiedEncoder.N_POOLS, UnifiedEncoder.POOL_CAP, UnifiedEncoder.POOL_FEAT_DIM }));
            inputs.put("pool_counts", OnnxTensor.createTensor(env, FloatBuffer.wrap(poolCounts), new long[] { B, UnifiedEncoder.N_POOLS }));
            inputs.put("cand_refs", OnnxTensor.createTensor(env, LongBuffer.wrap(candRefs), new long[] { B, UnifiedEncoder.N_CANDS, 4 }));
            inputs.put("cand_feats", OnnxTensor.createTensor(env, FloatBuffer.wrap(candFeats), new long[] { B, UnifiedEncoder.N_CANDS, UnifiedEncoder.CAND_FEAT_DIM }));
            inputs.put("cand_mask", OnnxTensor.createTensor(env, FloatBuffer.wrap(candMask), new long[] { B, UnifiedEncoder.N_CANDS }));
            inputs.put("mode_decision", OnnxTensor.createTensor(env, LongBuffer.wrap(modeDec), new long[] { B, 2 }));
            inputs.put("pw_ints", OnnxTensor.createTensor(env, LongBuffer.wrap(pwInts), new long[] { B, UnifiedEncoder.PW_CAP, 2 }));
            inputs.put("pw_feats", OnnxTensor.createTensor(env, FloatBuffer.wrap(pwFeats), new long[] { B, UnifiedEncoder.PW_CAP, UnifiedEncoder.PW_FEAT_DIM }));
            inputs.put("mv_ints", OnnxTensor.createTensor(env, LongBuffer.wrap(mvInts), new long[] { B, UnifiedEncoder.MV_CAP, 2 }));
            inputs.put("mv_feats", OnnxTensor.createTensor(env, FloatBuffer.wrap(mvFeats), new long[] { B, UnifiedEncoder.MV_CAP, UnifiedEncoder.MV_FEAT_DIM }));

            try (OrtSession.Result res = session.run(inputs)) {
                OnnxValue v0 = res.get(0);
                OnnxValue v1 = res.get(1);
                float[][] logitsOut = (float[][]) v0.getValue();
                float[][] valRaw = (float[][]) v1.getValue();
                float[] valsOut = new float[B];
                for (int b = 0; b < B; b++) {
                    valsOut[b] = valRaw[b][0];
                }
                return new BatchResult(logitsOut, valsOut);
            }
        } finally {
            for (OnnxTensor t : inputs.values()) {
                if (t != null) {
                    try { t.close(); } catch (Exception ignored) {}
                }
            }
        }
    }

    /**
     * Zero-allocation wire inference reading `B` contiguous 16396-byte frames directly
     * from a little-endian DirectByteBuffer. Writes outputs into `outLogitsFlat` (`B * 76`)
     * and `outValues` (`B`). Optional `outUnpackOrtNs` (`length >= 2`) records `[unpackNs, ortNs]`.
     */
    public synchronized void inferWireBuffer(
        ByteBuffer wireBuf,
        int B,
        float[] outLogitsFlat,
        float[] outValues,
        long[] outUnpackOrtNs
    ) throws OrtException {
        if (B <= 0) {
            if (outUnpackOrtNs != null && outUnpackOrtNs.length >= 2) {
                outUnpackOrtNs[0] = 0L;
                outUnpackOrtNs[1] = 0L;
            }
            return;
        }
        if (B > MAX_FAST_BATCH) {
            throw new IllegalArgumentException("Batch exceeds MAX_FAST_BATCH=" + MAX_FAST_BATCH + ": " + B);
        }
        int nBytes = B * UnifiedEncoder.UNIFIED_WIRE_BYTES;
        if (wireBuf.capacity() < nBytes) {
            throw new IllegalArgumentException("wireBuf capacity " + wireBuf.capacity() + " < required " + nBytes);
        }
        if (canAttemptGpu()) {
            long tG0 = System.nanoTime();
            ByteBuffer dupGpu = wireBuf.duplicate().order(ByteOrder.LITTLE_ENDIAN);
            dupGpu.clear();
            dupGpu.get(gpuReqBuf, 8, nBytes);
            long tG1 = System.nanoTime();
            if (tryGpuInferReqBuf(B, outLogitsFlat, outValues)) {
                long tG2 = System.nanoTime();
                if (outUnpackOrtNs != null && outUnpackOrtNs.length >= 2) {
                    outUnpackOrtNs[0] = tG1 - tG0;
                    outUnpackOrtNs[1] = tG2 - tG1;
                }
                return;
            }
        }
        long tUnpack0 = System.nanoTime();
        wireBuf.order(ByteOrder.LITTLE_ENDIAN);
        ByteBuffer dup = wireBuf.duplicate().order(ByteOrder.LITTLE_ENDIAN);
        dup.position(0);
        IntBuffer ib = dup.asIntBuffer();
        FloatBuffer fb = dup.asFloatBuffer();

        for (int b = 0; b < B; b++) {
            int base = b * WIRE_INTS_PER_FRAME;
            ib.position(base);
            ib.get(scratchInt, 0, N_TOK_INTS);
            int tiOff = b * N_TOK_INTS;
            for (int j = 0; j < N_TOK_INTS; j++) fastTokInts[tiOff + j] = scratchInt[j];

            fb.position(base + N_TOK_INTS);
            fb.get(fastTokFeats, b * N_TOK_FEATS, N_TOK_FEATS);

            int pidStart = base + N_TOK_INTS + N_TOK_FEATS;
            ib.position(pidStart);
            ib.get(scratchInt, 0, N_POOL_IDS);
            int piOff = b * N_POOL_IDS;
            for (int j = 0; j < N_POOL_IDS; j++) fastPoolIds[piOff + j] = scratchInt[j];

            fb.position(pidStart + N_POOL_IDS);
            fb.get(fastPoolFeats, b * N_POOL_FEATS, N_POOL_FEATS);

            int pcStart = pidStart + N_POOL_IDS + N_POOL_FEATS;
            fb.position(pcStart);
            fb.get(fastPoolCounts, b * N_POOL_COUNTS, N_POOL_COUNTS);

            int crStart = pcStart + N_POOL_COUNTS;
            ib.position(crStart);
            ib.get(scratchInt, 0, N_CAND_REFS);
            int crOff = b * N_CAND_REFS;
            for (int j = 0; j < N_CAND_REFS; j++) fastCandRefs[crOff + j] = scratchInt[j];

            fb.position(crStart + N_CAND_REFS);
            fb.get(fastCandFeats, b * N_CAND_FEATS, N_CAND_FEATS);

            int cmStart = crStart + N_CAND_REFS + N_CAND_FEATS;
            fb.position(cmStart);
            fb.get(fastCandMask, b * N_CAND_MASK, N_CAND_MASK);

            int mdStart = cmStart + N_CAND_MASK;
            ib.position(mdStart);
            fastModeDec[b * 2] = ib.get();
            fastModeDec[b * 2 + 1] = ib.get();

            int pwiStart = mdStart + 2;
            ib.position(pwiStart);
            ib.get(scratchInt, 0, N_PW_INTS);
            int pwiOff = b * N_PW_INTS;
            for (int j = 0; j < N_PW_INTS; j++) fastPwInts[pwiOff + j] = scratchInt[j];

            int pwfStart = pwiStart + N_PW_INTS;
            fb.position(pwfStart);
            fb.get(fastPwFeats, b * N_PW_FEATS, N_PW_FEATS);

            int mviStart = pwfStart + N_PW_FEATS;
            ib.position(mviStart);
            ib.get(scratchInt, 0, N_MV_INTS);
            int mviOff = b * N_MV_INTS;
            for (int j = 0; j < N_MV_INTS; j++) fastMvInts[mviOff + j] = scratchInt[j];

            fb.position(mviStart + N_MV_INTS);
            fb.get(fastMvFeats, b * N_MV_FEATS, N_MV_FEATS);
        }
        long tUnpackEnd = System.nanoTime();

        ensureLocalOrtSession();
        Map<String, OnnxTensor> inputs = new HashMap<>(16);
        try {
            inputs.put("tok_ints", OnnxTensor.createTensor(env, LongBuffer.wrap(fastTokInts, 0, B * N_TOK_INTS), new long[] { B, UnifiedEncoder.N_CORE, 4 }));
            inputs.put("tok_feats", OnnxTensor.createTensor(env, FloatBuffer.wrap(fastTokFeats, 0, B * N_TOK_FEATS), new long[] { B, UnifiedEncoder.N_CORE, UnifiedEncoder.TOK_FEAT_DIM }));
            inputs.put("pool_ids", OnnxTensor.createTensor(env, LongBuffer.wrap(fastPoolIds, 0, B * N_POOL_IDS), new long[] { B, UnifiedEncoder.N_POOLS, UnifiedEncoder.POOL_CAP }));
            inputs.put("pool_feats", OnnxTensor.createTensor(env, FloatBuffer.wrap(fastPoolFeats, 0, B * N_POOL_FEATS), new long[] { B, UnifiedEncoder.N_POOLS, UnifiedEncoder.POOL_CAP, UnifiedEncoder.POOL_FEAT_DIM }));
            inputs.put("pool_counts", OnnxTensor.createTensor(env, FloatBuffer.wrap(fastPoolCounts, 0, B * N_POOL_COUNTS), new long[] { B, UnifiedEncoder.N_POOLS }));
            inputs.put("cand_refs", OnnxTensor.createTensor(env, LongBuffer.wrap(fastCandRefs, 0, B * N_CAND_REFS), new long[] { B, UnifiedEncoder.N_CANDS, 4 }));
            inputs.put("cand_feats", OnnxTensor.createTensor(env, FloatBuffer.wrap(fastCandFeats, 0, B * N_CAND_FEATS), new long[] { B, UnifiedEncoder.N_CANDS, UnifiedEncoder.CAND_FEAT_DIM }));
            inputs.put("cand_mask", OnnxTensor.createTensor(env, FloatBuffer.wrap(fastCandMask, 0, B * N_CAND_MASK), new long[] { B, UnifiedEncoder.N_CANDS }));
            inputs.put("mode_decision", OnnxTensor.createTensor(env, LongBuffer.wrap(fastModeDec, 0, B * 2), new long[] { B, 2 }));
            inputs.put("pw_ints", OnnxTensor.createTensor(env, LongBuffer.wrap(fastPwInts, 0, B * N_PW_INTS), new long[] { B, UnifiedEncoder.PW_CAP, 2 }));
            inputs.put("pw_feats", OnnxTensor.createTensor(env, FloatBuffer.wrap(fastPwFeats, 0, B * N_PW_FEATS), new long[] { B, UnifiedEncoder.PW_CAP, UnifiedEncoder.PW_FEAT_DIM }));
            inputs.put("mv_ints", OnnxTensor.createTensor(env, LongBuffer.wrap(fastMvInts, 0, B * N_MV_INTS), new long[] { B, UnifiedEncoder.MV_CAP, 2 }));
            inputs.put("mv_feats", OnnxTensor.createTensor(env, FloatBuffer.wrap(fastMvFeats, 0, B * N_MV_FEATS), new long[] { B, UnifiedEncoder.MV_CAP, UnifiedEncoder.MV_FEAT_DIM }));

            long tOrt0 = System.nanoTime();
            try (OrtSession.Result res = session.run(inputs)) {
                OnnxTensor tLogits = (OnnxTensor) res.get(0);
                OnnxTensor tVals = (OnnxTensor) res.get(1);
                tLogits.getFloatBuffer().get(outLogitsFlat, 0, B * UnifiedEncoder.N_CANDS);
                tVals.getFloatBuffer().get(outValues, 0, B);
            }
            long tOrtEnd = System.nanoTime();
            if (outUnpackOrtNs != null && outUnpackOrtNs.length >= 2) {
                outUnpackOrtNs[0] = tUnpackEnd - tUnpack0;
                outUnpackOrtNs[1] = tOrtEnd - tOrt0;
            }
        } finally {
            for (OnnxTensor t : inputs.values()) {
                if (t != null) {
                    try { t.close(); } catch (Exception ignored) {}
                }
            }
        }
    }
}
