#!/usr/bin/env bash
# 构建 stsai-mod.jar 并部署到游戏 mods 目录。
# 用法: bash build_mod.sh
set -euo pipefail

cd "$(dirname "$0")"
MOD_DIR="$(pwd)"
GAME_MODS="/d/SteamLibrary/steamapps/common/SlayTheSpire/mods"
JAVA8_BIN="/d/SteamLibrary/steamapps/common/SlayTheSpire/jre/bin/java"
CP="lib/desktop-1.0.jar;lib/BaseMod.jar;lib/ModTheSpire.jar;lib/onnxruntime.jar"

echo "[1/5] 编译 (--release 8)"
rm -rf build/classes
mkdir -p build/classes
javac --release 8 -encoding UTF-8 -Xlint:-options -proc:none -cp "$CP" \
    -d build/classes src/main/java/com/stsai/*.java

echo "[2/5] 校验 class 为 Java 8"
python - <<'PY'
import glob, struct
ok = True
for f in sorted(glob.glob('build/classes/com/stsai/*.class')):
    with open(f, 'rb') as fh:
        major = struct.unpack('>H', fh.read(8)[6:8])[0]
    status = 'OK' if major <= 52 else 'FAIL(Java%d)' % (major-44)
    print('  ', f.split('/')[-1], '-> major', major, status)
    if major > 52:
        ok = False
import sys
sys.exit(0 if ok else 1)
PY

echo "[3/5] 打包 (class + json + onnx + onnxruntime)"
rm -rf build/package dist
mkdir -p build/package dist
cp -r build/classes/com build/package/com
cp src/main/resources/ModTheSpire.json src/main/resources/ai_model.onnx build/package/
(cd build/package && jar xf ../../lib/onnxruntime.jar \
    && rm -rf META-INF/*.SF META-INF/*.DSA META-INF/*.RSA META-INF/MANIFEST.MF \
    && jar cf ../../dist/stsai-mod.jar .)

echo "[3.5/5] 校验入口类带 @SpireInitializer (运行时自动注册)"
python - <<'PY'
import zipfile, re
z = zipfile.ZipFile('dist/stsai-mod.jar')
src = z.read('com/stsai/STSAIMod.class').decode('latin1')
assert 'SpireInitializer' in src, 'STSAIMod.class 缺少 SpireInitializer 注解!'
print('  OK: STSAIMod 带 @SpireInitializer')
PY

echo "[4/5] 部署到游戏 mods/"
mkdir -p "$GAME_MODS"
# 防御: ModTheSpire 本体绝不能放在 mods/ 目录 (会被当作坏 mod 解析, 报版本错误)
rm -f "$GAME_MODS/ModTheSpire.jar"
cp dist/stsai-mod.jar "$GAME_MODS/stsai-mod.jar"
ls -la "$GAME_MODS"

echo "[5/5] 用游戏 JRE8 冒烟测试 ONNX 推理 (从 dist jar 加载)"
cat > /tmp/ModSmokeTest.java <<'JAVA'
import ai.onnxruntime.*;
import java.io.*;
import java.util.*;
public class ModSmokeTest {
  public static void main(String[] a) throws Exception {
    OrtEnvironment env = OrtEnvironment.getEnvironment();
    try (InputStream is = ModSmokeTest.class.getResourceAsStream("/ai_model.onnx")) {
      if (is == null) throw new IllegalStateException("no model resource");
      ByteArrayOutputStream bos = new ByteArrayOutputStream();
      byte[] buf = new byte[8192]; int n;
      while ((n = is.read(buf)) != -1) bos.write(buf, 0, n);
      byte[] bytes = bos.toByteArray();
      try (OrtSession s = env.createSession(bytes, new OrtSession.SessionOptions())) {
        float[] obs = new float[512]; float[] mask = new float[51];
        for (int i = 0; i < 512; i++) obs[i] = (float)(Math.random()*2-1);
        Arrays.fill(mask, 1f);
        Map<String,OnnxTensor> in = new HashMap<>();
        in.put("obs", OnnxTensor.createTensor(env, new float[][]{obs}));
        in.put("action_mask", OnnxTensor.createTensor(env, new float[][]{mask}));
        try (OrtSession.Result r = s.run(in)) {
          float[][] lg = (float[][]) r.get(0).getValue();
          float[][] v  = (float[][]) r.get(1).getValue();
          System.out.println("[SMOKE] policy_len=" + lg[0].length + " value=" + v[0][0]);
        }
      }
    }
    System.out.println("[SMOKE] OK");
  }
}
JAVA
rm -rf build/smoke && mkdir -p build/smoke
javac --release 8 -encoding UTF-8 -Xlint:-options -cp "lib/onnxruntime.jar" -d build/smoke /tmp/ModSmokeTest.java
# 把 dist jar 加入 classpath，模拟 mod 从自身 jar 加载 onnx 资源
"$JAVA8_BIN" -cp "dist/stsai-mod.jar;lib/onnxruntime.jar;build/smoke" ModSmokeTest

echo "=== 构建完成: dist/stsai-mod.jar ==="
