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
 * Executes the MacroCritic ONNX model for counterfactual card valuation
 * V(D \ {c}) - V(D) to achieve 100% zero-bias neural card purge / transform.
 *
 * Input:  obs (float[1, 420])
 * Output: value (float[1] or float[1, 1])
 */
public class MacroCriticInference {

    private final OrtEnvironment env;
    private final OrtSession session;
    private final boolean ready;
    private final String modelPath;
    private final int expectedDim;

    public MacroCriticInference(String modelPath) {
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
                System.out.println("[STS-AI] MacroCritic ONNX model loaded successfully (" + modelPath + ")!");
            } else {
                System.out.println("[STS-AI] MacroCritic model resource not found (" + modelPath + ") -> fallback mode active.");
            }
        } catch (Throwable t) {
            System.out.println("[STS-AI] Warning: Failed to load MacroCritic ONNX model: " + t);
        }
        this.env = e;
        this.session = s;
        this.ready = ok;
        if (ok) {
            try {
                ai.onnxruntime.TensorInfo info = (ai.onnxruntime.TensorInfo) s.getInputInfo().get("obs").getInfo();
                dim = (int) info.getShape()[1];
            } catch (Exception ignored) {}
        }
        this.expectedDim = dim;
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

    private float[] alignObs(float[] obs) {
        if (obs == null) return null;
        if (expectedDim == 491 && obs.length == 491) {
            return obs;
        } else if (expectedDim == 423 && obs.length >= 491) {
            float[] a = new float[423];
            System.arraycopy(obs, 0, a, 0, 234);
            System.arraycopy(obs, 294, a, 234, 178);
            System.arraycopy(obs, 472, a, 412, 11);
            return a;
        } else if (expectedDim == 420 && obs.length >= 491) {
            float[] a = new float[420];
            System.arraycopy(obs, 0, a, 0, 234);
            System.arraycopy(obs, 294, a, 234, 178);
            System.arraycopy(obs, 472, a, 412, 8);
            return a;
        } else if (expectedDim == 420 && obs.length == 423) {
            float[] a = new float[420];
            System.arraycopy(obs, 0, a, 0, 420);
            return a;
        } else if (expectedDim == 423 && obs.length == 420) {
            float[] a = new float[423];
            System.arraycopy(obs, 0, a, 0, 420);
            return a;
        } else if (expectedDim == 412 && obs.length >= 412) {
            float[] a = new float[412];
            System.arraycopy(obs, 0, a, 0, 234);
            if (obs.length >= 491) {
                System.arraycopy(obs, 294, a, 234, 178);
            } else {
                System.arraycopy(obs, 234, a, 234, 178);
            }
            return a;
        }
        return obs;
    }

    public synchronized float predictValue(float[] obsVector) throws OrtException {
        if (!ready || session == null || env == null || obsVector == null) {
            return 0.0f;
        }

        float[] aligned = alignObs(obsVector);
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, new float[][]{aligned})) {
            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put("obs", tensor);
            try (OrtSession.Result result = session.run(inputs)) {
                Object valObj = result.get(0).getValue();
                if (valObj instanceof float[][]) {
                    return ((float[][]) valObj)[0][0];
                } else if (valObj instanceof float[]) {
                    return ((float[]) valObj)[0];
                }
                return 0.0f;
            }
        }
    }

    public synchronized float[] predictValues(float[][] obsBatch) throws OrtException {
        if (!ready || session == null || env == null || obsBatch == null || obsBatch.length == 0) {
            return new float[0];
        }

        float[][] alignedBatch = new float[obsBatch.length][];
        for (int i = 0; i < obsBatch.length; i++) {
            alignedBatch[i] = alignObs(obsBatch[i]);
        }

        try (OnnxTensor tensor = OnnxTensor.createTensor(env, alignedBatch)) {
            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put("obs", tensor);
            try (OrtSession.Result result = session.run(inputs)) {
                Object valObj = result.get(0).getValue();
                if (valObj instanceof float[][]) {
                    float[][] v = (float[][]) valObj;
                    float[] res = new float[v.length];
                    for (int i = 0; i < v.length; i++) {
                        res[i] = v[i][0];
                    }
                    return res;
                } else if (valObj instanceof float[]) {
                    return (float[]) valObj;
                }
                return new float[obsBatch.length];
            }
        }
    }

    public void close() throws OrtException {
        if (session != null) session.close();
        if (env != null) env.close();
    }
}
