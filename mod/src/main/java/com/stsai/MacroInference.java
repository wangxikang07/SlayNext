package com.stsai;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.util.HashMap;
import java.util.Map;

/**
 * Executes the Arm G MacroScorer ONNX model for out-of-combat decisions
 * (Map navigation, Card reward drafting, Campfire, Shop, and Events).
 *
 * Input: float[1, 788] (420 global obs + 368 candidate descriptor)
 * Output: float[1, 1] (candidate score)
 *
 * Older models were trained with a 780-dim input (412 global + 368 candidate,
 * i.e. WITHOUT the 8 deck stats at global [412..420)); newer ones use 788.
 * score() pads/trims between the two, and every trim is reported loudly via
 * getLastTrimWarning() because the 788 -> 780 path silently discards the whole
 * deck-stats feature group (audit §3.3-3).
 */
public class MacroInference {

    /** One-time, human-readable record of the last dim trim, or null. Read by
     *  STSAIMod at startup and by any tool that wants to prove which input width
     *  the model actually consumed. */
    private static volatile String LAST_TRIM_WARNING = null;

    /** Model path of the instance that produced LAST_TRIM_WARNING. */
    private static volatile String LAST_TRIM_MODEL_PATH = null;

    /** Set once per (model, direction) so the runtime log stays readable. */
    private static boolean trimWarned = false;

    private final OrtEnvironment env;
    private final OrtSession session;
    private final boolean ready;
    /** Resource path this instance was loaded from (for warning messages). */
    private final String modelPath;
    /** Input width the deployed graph reports (probed at load time). */
    private final int expectedDim;

    public MacroInference(String modelPath) {
        OrtEnvironment e = null;
        OrtSession s = null;
        boolean ok = false;
        int dim = -1;
        this.modelPath = modelPath;
        try {
            InputStream is = getClass().getResourceAsStream(modelPath);
            if (is != null) {
                e = OrtEnvironment.getEnvironment();
                byte[] modelBytes = readAll(is);
                try (OrtSession.SessionOptions opts = UnifiedInference.createOrtSessionOptions(1)) {
                    s = e.createSession(modelBytes, opts);
                }
                ok = true;
                System.out.println("[STS-AI] Arm G MacroScorer ONNX model loaded successfully (" + modelPath + ")!");
            } else {
                System.out.println("[STS-AI] MacroScorer model resource not found (" + modelPath + ") -> fallback mode active.");
            }
        } catch (Throwable t) {
            System.out.println("[STS-AI] Warning: Failed to load MacroScorer ONNX model: " + t);
        }
        this.env = e;
        this.session = s;
        // Probe the deployed graph's input width up front so non-791 models are caught at boot.
        if (ok) {
            try {
                ai.onnxruntime.TensorInfo info = (ai.onnxruntime.TensorInfo) session.getInputInfo().get("input").getInfo();
                dim = (int) info.getShape()[1];
            } catch (Exception ignored) {}
        }
        this.expectedDim = dim;

        boolean legacyAllowed = Boolean.parseBoolean(System.getProperty("stsai.macro.allow_legacy_dim", "false"))
                || "1".equals(System.getenv("STSAI_MACRO_ALLOW_LEGACY_DIM"));

        if (ok && dim != 860 && dim > 0) {
            if (!legacyAllowed) {
                this.ready = false;
                String err = "[STS-AI][FATAL] MacroScorer model " + modelPath + " input dimension is " + dim
                        + ", but production deployment strictly requires 860 (491 global + 369 candidate)!"
                        + " Silent truncation/padding is disabled (T13). Pass -Dstsai.macro.allow_legacy_dim=true (or STSAI_MACRO_ALLOW_LEGACY_DIM=1) to force legacy mode.";
                System.err.println(err);
                System.out.println(err);
                throw new IllegalStateException(err);
            } else {
                String w = macroTrimWarning(modelPath, dim, 860, dim);
                System.out.println("[STS-AI][LEGACY OVERRIDE] MacroScorer input width note: " + w);
                this.ready = ok;
            }
        } else {
            this.ready = ok;
        }
    }

    /** Builds the message for width alignment, and records it for getLastTrimWarning(). */
    private static String macroTrimWarning(String path, int modelDim, int have, int want) {
        String detail = "";
        if (have == 791 && want == 788) {
            detail = "DROPPED keys [420..423): 3 key features";
        } else if (have == 788 && want == 791) {
            detail = "ZERO-FILLED keys [420..423): 3 key features";
        } else if (have == 791 && want == 780) {
            detail = "DROPPED deck-stats [412..420) and keys [420..423)";
        } else if (have == 788 && want == 780) {
            detail = "DROPPED global obs [412..420): all 8 deck-stats features";
        } else {
            detail = "ZERO-FILLED missing features";
        }
        String w = "MacroScorer input dim " + modelDim + " != encoder dim " + have
                + " -> aligning " + have + " to " + want + ": " + detail
                + " (model=" + path + ")";
        LAST_TRIM_WARNING = w;
        LAST_TRIM_MODEL_PATH = path;
        return w;
    }

    /** The last dim-trim warning (see class doc), or null if none happened.
     *  STSAIMod calls this at startup so the log proves which input width the
     *  macro model actually consumed. */
    public static String getLastTrimWarning() {
        return LAST_TRIM_WARNING;
    }

    /** Model path that produced getLastTrimWarning() (null when no trim). */
    public static String getLastTrimModelPath() {
        return LAST_TRIM_MODEL_PATH;
    }

    public boolean isReady() {
        return ready;
    }

    private static byte[] readAll(InputStream is) throws java.io.IOException {
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        int n;
        while ((n = is.read(buf)) != -1) {
            out.write(buf, 0, n);
        }
        return out.toByteArray();
    }

    public synchronized float score(float[] inputVector) throws OrtException {
        if (!ready || session == null || env == null) {
            return 0.0f;
        }

        // Prefer the width probed at load time; re-probe only if that failed.
        int expectedDim = this.expectedDim;
        if (expectedDim <= 0) {
            try {
                ai.onnxruntime.TensorInfo info = (ai.onnxruntime.TensorInfo) session.getInputInfo().get("input").getInfo();
                expectedDim = (int) info.getShape()[1];
            } catch (Exception ignored) {}
        }

        boolean legacyAllowed = Boolean.parseBoolean(System.getProperty("stsai.macro.allow_legacy_dim", "false"))
                || "1".equals(System.getenv("STSAI_MACRO_ALLOW_LEGACY_DIM"));

        if ((expectedDim != 860 || inputVector.length != 860) && !legacyAllowed) {
            String err = "[STS-AI][FATAL] MacroInference strict 860-dim mismatch: model expects " + expectedDim
                    + ", input vector is " + inputVector.length + " (model=" + modelPath + ")!"
                    + " Pass -Dstsai.macro.allow_legacy_dim=true to enable legacy fallback.";
            System.err.println(err);
            throw new IllegalStateException(err);
        }

        float[] alignedInput = inputVector;
        if (expectedDim == 791 && inputVector.length == 860) {
            // Legacy 791 model against 860 encoder: preserve first 110 card slots, relics, stats, keys, and desc[0..368)
            alignedInput = new float[791];
            System.arraycopy(inputVector, 0, alignedInput, 0, 234);
            System.arraycopy(inputVector, 294, alignedInput, 234, 178);
            System.arraycopy(inputVector, 472, alignedInput, 412, 11);
            System.arraycopy(inputVector, 491, alignedInput, 423, 368);
            if (!trimWarned) {
                trimWarned = true;
                System.out.println("[STS-AI] WARNING (once): " + macroTrimWarning(modelPath, expectedDim, 860, 791));
            }
        } else if (expectedDim == 788 && inputVector.length == 791) {
            // 791 -> 788: slice out keys [420..423)
            alignedInput = new float[788];
            System.arraycopy(inputVector, 0, alignedInput, 0, 420);
            System.arraycopy(inputVector, 423, alignedInput, 420, 368);
            if (!trimWarned) {
                trimWarned = true;
                System.out.println("[STS-AI] WARNING (once): " + macroTrimWarning(modelPath, expectedDim, 791, 788));
            }
        } else if (expectedDim == 791 && inputVector.length == 788) {
            // 788 -> 791: zero-fill keys [420..423)
            alignedInput = new float[791];
            System.arraycopy(inputVector, 0, alignedInput, 0, 420);
            System.arraycopy(inputVector, 420, alignedInput, 423, 368);
            if (!trimWarned) {
                trimWarned = true;
                System.out.println("[STS-AI] WARNING (once): " + macroTrimWarning(modelPath, expectedDim, 788, 791));
            }
        } else if (expectedDim == 780 && inputVector.length == 791) {
            // 791 -> 780: slice out stats [412..420) and keys [420..423)
            alignedInput = new float[780];
            System.arraycopy(inputVector, 0, alignedInput, 0, 412);
            System.arraycopy(inputVector, 423, alignedInput, 412, 368);
            if (!trimWarned) {
                trimWarned = true;
                System.out.println("[STS-AI] WARNING (once): " + macroTrimWarning(modelPath, expectedDim, 791, 780));
            }
        } else if (expectedDim == 780 && inputVector.length == 788) {
            alignedInput = new float[780];
            System.arraycopy(inputVector, 0, alignedInput, 0, 412);
            System.arraycopy(inputVector, 420, alignedInput, 412, 368);
            if (!trimWarned) {
                trimWarned = true;
                System.out.println("[STS-AI] WARNING (once): " + macroTrimWarning(modelPath, expectedDim, 788, 780));
            }
        } else if (expectedDim == 791 && inputVector.length == 780) {
            alignedInput = new float[791];
            System.arraycopy(inputVector, 0, alignedInput, 0, 412);
            System.arraycopy(inputVector, 412, alignedInput, 423, 368);
            if (!trimWarned) {
                trimWarned = true;
                System.out.println("[STS-AI] WARNING (once): " + macroTrimWarning(modelPath, expectedDim, 780, 791));
            }
        }

        try (OnnxTensor tensor = OnnxTensor.createTensor(env, new float[][]{alignedInput})) {
            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put("input", tensor);
            try (OrtSession.Result result = session.run(inputs)) {
                float[][] scores = (float[][]) result.get(0).getValue();
                return scores[0][0];
            }
        }
    }

    public void close() throws OrtException {
        if (session != null) session.close();
        if (env != null) env.close();
    }
}
