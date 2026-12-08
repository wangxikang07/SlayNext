import subprocess
import os

java_code = """package com.stsai;
import com.stsai.ONNXInference;

public class TestLoad {
    public static void main(String[] args) throws Exception {
        System.out.println("Testing SlayNext ONNX inference in Game JRE8...");
        ONNXInference inf = new ONNXInference("/ai_model.onnx");
        float[] obs = new float[460];
        float[] logits = inf.predictPolicy(obs);
        float val = inf.predictValue(obs);
        System.out.println("[SMOKE TEST SUCCESS] Logits length: " + logits.length + " | Value: " + val);
    }
}
"""

os.makedirs("mod/build", exist_ok=True)
with open("mod/build/TestLoad.java", "w", encoding="utf-8") as f:
    f.write(java_code)

print("Compiling TestLoad.java...")
r1 = subprocess.run(["javac", "--release", "8", "-cp", "mod/dist/stsai-mod.jar", "-d", "mod/build", "mod/build/TestLoad.java"], capture_output=True, text=True)
if r1.returncode != 0:
    print("Compilation failed:", r1.stderr)
    exit(1)

print("Executing in Game JRE 8...")
jre_bin = r"D:\SteamLibrary\steamapps\common\SlayTheSpire\jre\bin\java.exe"
r2 = subprocess.run([jre_bin, "-cp", "mod/dist/stsai-mod.jar;mod/build", "com.stsai.TestLoad"], capture_output=True, text=True)
print("Return code:", r2.returncode)
print("Stdout:\n" + r2.stdout)
if r2.stderr:
    print("Stderr:\n" + r2.stderr)
