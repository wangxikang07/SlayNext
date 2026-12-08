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
 * Wraps ONNX Runtime to execute the SlayTransformer network for real-time in-game inference.
 *
 * Inputs:  obs (float[1, 456])
 * Outputs: logits (float[1, 66]), value (float[1, 1])
 */
public class ONNXInference {

    private final OrtEnvironment env;
    private final OrtSession session;

    public ONNXInference(String modelPath) {
        try {
            env = OrtEnvironment.getEnvironment();
            InputStream is = getClass().getResourceAsStream(modelPath);
            if (is == null) {
                throw new IllegalStateException("Model resource not found: " + modelPath);
            }
            byte[] modelBytes = readAll(is);
            try (OrtSession.SessionOptions opts = UnifiedInference.createOrtSessionOptions(1)) {
                session = env.createSession(modelBytes, opts);
            }
            System.out.println("[STS-AI] SlayNext SlayTransformer ONNX Model loaded successfully!");
        } catch (Exception e) {
            throw new IllegalStateException("Failed to load ONNX model", e);
        }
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

    public float[] predictPolicy(float[] obs) throws OrtException {
        try (OnnxTensor obsTensor = OnnxTensor.createTensor(env, new float[][]{obs})) {
            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put("obs", obsTensor);
            try (OrtSession.Result result = session.run(inputs)) {
                float[][] logits = (float[][]) result.get(0).getValue();
                return logits[0];
            }
        }
    }

    public float predictValue(float[] obs) throws OrtException {
        try (OnnxTensor obsTensor = OnnxTensor.createTensor(env, new float[][]{obs})) {
            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put("obs", obsTensor);
            try (OrtSession.Result result = session.run(inputs)) {
                float[][] values = (float[][]) result.get(1).getValue();
                return values[0][0];
            }
        }
    }

    public float[] predictValues(float[][] obsBatch) throws OrtException {
        if (obsBatch == null || obsBatch.length == 0) {
            return new float[0];
        }
        try (OnnxTensor obsTensor = OnnxTensor.createTensor(env, obsBatch)) {
            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put("obs", obsTensor);
            try (OrtSession.Result result = session.run(inputs)) {
                float[][] values = (float[][]) result.get(1).getValue();
                float[] res = new float[values.length];
                for (int i = 0; i < values.length; i++) {
                    res[i] = values[i][0];
                }
                return res;
            }
        }
    }

    public void close() throws OrtException {
        session.close();
        env.close();
    }
}
