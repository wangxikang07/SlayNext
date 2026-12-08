# Build and Deploy SlayNext Game Mod (stsai-mod.jar) for Slay the Spire

$ErrorActionPreference = "Stop"

$MOD_DIR = "c:\made_in_AI\slay\mod"
$GAME_MODS = "D:\SteamLibrary\steamapps\common\SlayTheSpire\mods"
$CP = "$MOD_DIR\lib\desktop-1.0.jar;$MOD_DIR\lib\BaseMod.jar;$MOD_DIR\lib\ModTheSpire.jar;$MOD_DIR\lib\onnxruntime.jar"

Write-Host "=========================================================="
Write-Host "BUILDING SLAYNEXT 2.0 SLAY THE SPIRE GAME MOD"
Write-Host "=========================================================="

# 1. Compile Java 8 Bytecode
Write-Host "[1/5] Compiling Java classes with --release 8..."
if (Test-Path "$MOD_DIR\build\classes") { Remove-Item -Recurse -Force "$MOD_DIR\build\classes" }
New-Item -ItemType Directory -Force -Path "$MOD_DIR\build\classes" | Out-Null

javac --release 8 -encoding UTF-8 -Xlint:-options -proc:none -cp "$CP" -d "$MOD_DIR\build\classes" "$MOD_DIR\src\main\java\com\stsai\*.java"
# fidelity11 incident fix: javac failure previously went UNCHECKED — it emitted
# only partial classes and the script packaged a jar missing STSAIMod/StateEncoder,
# which ModTheSpire then silently skipped (game stuck at main menu). Fail hard now.
if ($LASTEXITCODE -ne 0) {
    throw "COMPILATION FAILED (javac exit $LASTEXITCODE) — aborting before packaging a broken jar."
}
# Belt & braces: the two load-bearing classes MUST exist before we package.
foreach ($cls in "STSAIMod.class", "StateEncoder.class", "AIBattleController.class", "ONNXInference.class", "CombatAgentDriver.class", "MacroRouteDriver.class", "ModLifecycleBridge.class") {
    if (-not (Test-Path "$MOD_DIR\build\classes\com\stsai\$cls")) {
        throw "BUILD INTEGRITY FAILURE: compiled class missing: com/stsai/$cls — javac claimed success but did not emit all units."
    }
}
Write-Host "  Compilation successful!"

# 2. Verify Java 8 Class Major Version (52)
Write-Host "[2/5] Verifying Class bytecode version..."
.venv\Scripts\python -c "
import glob, struct, sys, os
ok = True
for f in sorted(glob.glob('mod/build/classes/com/stsai/*.class')):
    with open(f, 'rb') as fh:
        major = struct.unpack('>H', fh.read(8)[6:8])[0]
    status = 'OK (Java 8)' if major <= 52 else f'FAIL (Java {major-44})'
    print(f'   {os.path.basename(f)} -> major {major} {status}')
    if major > 52: ok = False
if not ok: sys.exit(1)
"

# 2b. Model contract (2026-10-29). The Java loader throws at construction when the
# macro model is not 791 wide (T13), so packaging a stale resource produces a jar
# whose every macro decision fails -- silently, because SmokeTest only loads
# ai_model.onnx. deploy_model.py checks this too; this catches a standalone build.
Write-Host "[2b/5] Verifying ONNX input widths against the Java loader..."
$ROOT = Split-Path -Parent $MOD_DIR
& (Join-Path $ROOT ".venv\Scripts\python.exe") (Join-Path $ROOT "scripts\check_onnx_contract.py") --for-build
if ($LASTEXITCODE -ne 0) {
    throw "MODEL CONTRACT FAILURE: refusing to package an ONNX this build cannot load (see above)."
}

# 2c. Build identity (2026-10-29). buildinfo.properties is generated, not
# committed: it is stamped from the sha256 of the ONNX files this build is about
# to package, so a jar cannot claim to be a deployment it is not. deploy_model.py
# passes its tag in STSAI_BUILD_TAG; a standalone build says "local-build" and
# real_gate.py then refuses to compare its floors against the deployed baseline.
Write-Host "[2c/5] Stamping buildinfo from the bytes this jar will carry..."
& (Join-Path $ROOT ".venv\Scripts\python.exe") (Join-Path $ROOT "scripts\stamp_buildinfo.py")
if ($LASTEXITCODE -ne 0) {
    throw "BUILDINFO STAMP FAILURE: refusing to package a jar with no honest identity (see above)."
}

# 3. Package JAR
Write-Host "[3/5] Packaging stsai-mod.jar with ONNX Model and Runtime..."
if (Test-Path "$MOD_DIR\build\package") { Remove-Item -Recurse -Force "$MOD_DIR\build\package" }
if (Test-Path "$MOD_DIR\dist") { Remove-Item -Recurse -Force "$MOD_DIR\dist" }
New-Item -ItemType Directory -Force -Path "$MOD_DIR\build\package" | Out-Null
New-Item -ItemType Directory -Force -Path "$MOD_DIR\dist" | Out-Null

Copy-Item -Recurse -Force "$MOD_DIR\build\classes\com" "$MOD_DIR\build\package\com"
Copy-Item -Force "$MOD_DIR\src\main\resources\ModTheSpire.json" "$MOD_DIR\build\package\"
Copy-Item -Force "$MOD_DIR\src\main\resources\ai_model.onnx" "$MOD_DIR\build\package\"
if (Test-Path "$MOD_DIR\src\main\resources\macro_model.onnx") {
    Copy-Item -Force "$MOD_DIR\src\main\resources\macro_model.onnx" "$MOD_DIR\build\package\"
}
if (Test-Path "$MOD_DIR\src\main\resources\macro_critic.onnx") {
    Copy-Item -Force "$MOD_DIR\src\main\resources\macro_critic.onnx" "$MOD_DIR\build\package\"
}
if (Test-Path "$MOD_DIR\src\main\resources\unified_model.onnx") {
    Copy-Item -Force "$MOD_DIR\src\main\resources\unified_model.onnx" "$MOD_DIR\build\package\"
}
if (Test-Path "$MOD_DIR\src\main\resources\macro_card_vocab.json") {
    Copy-Item -Force "$MOD_DIR\src\main\resources\macro_card_vocab.json" "$MOD_DIR\build\package\"
}
if (Test-Path "$MOD_DIR\src\main\resources\macro_obs_cards.json") {
    Copy-Item -Force "$MOD_DIR\src\main\resources\macro_obs_cards.json" "$MOD_DIR\build\package\"
}
if (Test-Path "$MOD_DIR\src\main\resources\macro_obs_relics.json") {
    Copy-Item -Force "$MOD_DIR\src\main\resources\macro_obs_relics.json" "$MOD_DIR\build\package\"
}
if (-not (Test-Path "$MOD_DIR\src\main\resources\card_roles.json")) {
    throw "PACKAGE INTEGRITY FAILURE: missing required resource '$MOD_DIR\src\main\resources\card_roles.json'"
}
Copy-Item -Force "$MOD_DIR\src\main\resources\card_roles.json" "$MOD_DIR\build\package\"
$hasPlayoutWeights = Test-Path "$MOD_DIR\src\main\resources\playout_weights.json"
if ($hasPlayoutWeights) {
    Copy-Item -Force "$MOD_DIR\src\main\resources\playout_weights.json" "$MOD_DIR\build\package\"
}
# fidelity11 deploy-integrity: embed build provenance so the running game can
# print exactly which build it is using (kills the "stale jar" incident class).
# (2c already stamped it from the packaged bytes; there is no fallback identity,
# because a jar with no identity silently escaped the gate's comparability check.)
Copy-Item -Force "$MOD_DIR\src\main\resources\buildinfo.properties" "$MOD_DIR\build\package\"

# Unpack onnxruntime jar into package folder
Push-Location "$MOD_DIR\build\package"
try {
    jar xf "$MOD_DIR\lib\onnxruntime.jar"
    if (Test-Path "META-INF") {
        Get-ChildItem "META-INF" -Filter "*.SF" | Remove-Item -Force
        Get-ChildItem "META-INF" -Filter "*.DSA" | Remove-Item -Force
        Get-ChildItem "META-INF" -Filter "*.RSA" | Remove-Item -Force
    }
    jar cf "$MOD_DIR\dist\stsai-mod.jar" .
} finally {
    Pop-Location
}

$jarSize = (Get-Item "$MOD_DIR\dist\stsai-mod.jar").Length
Write-Host "  Successfully packaged stsai-mod.jar ($([math]::Round($jarSize / 1MB, 2)) MB)!"

# 4. Deploy to Game Mods Folder
Write-Host "[4/5] Deploying to game mods directory: $GAME_MODS..."
if (-not (Test-Path $GAME_MODS)) {
    New-Item -ItemType Directory -Force -Path $GAME_MODS | Out-Null
}
Copy-Item -Force "$MOD_DIR\dist\stsai-mod.jar" "$GAME_MODS\stsai-mod.jar"
Write-Host "  Deployed to $GAME_MODS\stsai-mod.jar!"

# 4c. fidelity11 incident guard: the DEPLOYED jar must actually contain the
# mod's entry point + encoder + models + role table. A jar missing STSAIMod.class
# is silently skipped by ModTheSpire; missing card_roles.json zeroes [483..490].
$jarTool = Join-Path (Split-Path (Get-Command javac).Source) "jar.exe"
$jarEntries = & $jarTool tf "$GAME_MODS\stsai-mod.jar"
foreach ($must in "ModTheSpire.json", "buildinfo.properties", "ai_model.onnx", "macro_model.onnx", "macro_critic.onnx", "card_roles.json", "com/stsai/STSAIMod.class", "com/stsai/StateEncoder.class", "com/stsai/AIBattleController.class", "com/stsai/ONNXInference.class", "com/stsai/CombatAgentDriver.class", "com/stsai/MacroRouteDriver.class", "com/stsai/ModLifecycleBridge.class") {
    if (-not ($jarEntries -contains $must)) {
        throw "DEPLOY INTEGRITY FAILURE: deployed jar is missing '$must' — ModTheSpire/model would silently break."
    }
}
if ($hasPlayoutWeights -and -not ($jarEntries -contains "playout_weights.json")) {
    throw "DEPLOY INTEGRITY FAILURE: playout_weights.json existed in resources but is missing from deployed jar."
}
Write-Host "  Jar content check OK: entry point + encoders + 3 ONNX models + card_roles.json all present."

# 4b. fidelity11 deploy-integrity: freshness self-check. Two past incidents:
# Java changed but jar stayed stale; ONNX re-exported but jar stayed stale.
# Fail loudly if the deployed jar is older than ANY source it was built from.
$jarTime = (Get-Item "$GAME_MODS\stsai-mod.jar").LastWriteTime
$srcLatest = Get-ChildItem "$MOD_DIR\src" -Recurse -Include *.java,*.onnx,*.json,*.properties |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($srcLatest.LastWriteTime -gt $jarTime) {
    throw "DEPLOY INTEGRITY FAILURE: source '$($srcLatest.FullName)' ($($srcLatest.LastWriteTime)) is NEWER than the deployed jar ($jarTime). The game would run a STALE build."
}
Write-Host "  Freshness check OK: jar is newer than all sources (latest source: $($srcLatest.Name) $($srcLatest.LastWriteTime))."

# 5. Smoke Test with Game JRE 8
Write-Host "[5/5] Smoke testing ONNX model inference & resources using Game JRE8..."
$smokeCode = @"
import ai.onnxruntime.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

public class SmokeTest {
    private static byte[] readResourceBytes(String resPath, boolean required) throws Exception {
        try (InputStream is = SmokeTest.class.getResourceAsStream(resPath)) {
            if (is == null) {
                if (required) throw new IllegalStateException("Missing required jar resource: " + resPath);
                return null;
            }
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int n;
            while ((n = is.read(buf)) != -1) bos.write(buf, 0, n);
            return bos.toByteArray();
        }
    }

    public static void main(String[] args) throws Exception {
        OrtEnvironment env = OrtEnvironment.getEnvironment();

        // 1. ai_model.onnx (492)
        byte[] aiBytes = readResourceBytes("/ai_model.onnx", true);
        try (OrtSession session = env.createSession(aiBytes, new OrtSession.SessionOptions())) {
            TensorInfo info = (TensorInfo) session.getInputInfo().get("obs").getInfo();
            int obsDim = (int) info.getShape()[1];
            if (obsDim != 492) {
                throw new IllegalStateException("Expected ai_model.onnx width 492, got " + obsDim);
            }
            float[] obs = new float[obsDim];
            for (int i = 0; i < obsDim; i++) obs[i] = (float)(Math.random() * 2 - 1);
            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put("obs", OnnxTensor.createTensor(env, new float[][]{obs}));
            try (OrtSession.Result res = session.run(inputs)) {
                float[][] logits = (float[][]) res.get(0).getValue();
                float[][] value = (float[][]) res.get(1).getValue();
                System.out.println("   [SMOKE AI] Logits length: " + logits[0].length + ", Value estimate: " + value[0][0]);
            }
        }

        // 2. macro_model.onnx (860)
        byte[] macroBytes = readResourceBytes("/macro_model.onnx", true);
        try (OrtSession session = env.createSession(macroBytes, new OrtSession.SessionOptions())) {
            String inName = session.getInputNames().iterator().next();
            TensorInfo info = (TensorInfo) session.getInputInfo().get(inName).getInfo();
            int macroDim = (int) info.getShape()[1];
            if (macroDim != 860) {
                throw new IllegalStateException("Expected macro_model.onnx width 860, got " + macroDim);
            }
            float[] x = new float[macroDim];
            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put(inName, OnnxTensor.createTensor(env, new float[][]{x}));
            try (OrtSession.Result res = session.run(inputs)) {
                System.out.println("   [SMOKE MACRO] Input=" + macroDim + ", Output=" + res.get(0).getValue().getClass().getSimpleName());
            }
        }

        // 3. macro_critic.onnx (420/423/491)
        byte[] criticBytes = readResourceBytes("/macro_critic.onnx", true);
        try (OrtSession session = env.createSession(criticBytes, new OrtSession.SessionOptions())) {
            String inName = session.getInputNames().iterator().next();
            TensorInfo info = (TensorInfo) session.getInputInfo().get(inName).getInfo();
            int criticDim = (int) info.getShape()[1];
            if (criticDim != 420 && criticDim != 423 && criticDim != 491) {
                throw new IllegalStateException("Unexpected macro_critic.onnx width: " + criticDim);
            }
            float[] obs = new float[criticDim];
            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put(inName, OnnxTensor.createTensor(env, new float[][]{obs}));
            try (OrtSession.Result res = session.run(inputs)) {
                System.out.println("   [SMOKE CRITIC] Input=" + criticDim + ", Output=" + res.get(0).getValue().getClass().getSimpleName());
            }
        }

        // 4. card_roles.json (required non-empty)
        byte[] rolesBytes = readResourceBytes("/card_roles.json", true);
        String rolesStr = new String(rolesBytes, StandardCharsets.UTF_8);
        if (rolesStr.trim().isEmpty() || !rolesStr.contains("\"roles\"")) {
            throw new IllegalStateException("card_roles.json is empty or missing 'roles'");
        }
        System.out.println("   [SMOKE ROLES] card_roles.json bytes=" + rolesBytes.length);

        // 5. playout_weights.json (optional, must be valid JSON object/non-empty if packaged)
        byte[] pwBytes = readResourceBytes("/playout_weights.json", false);
        if (pwBytes != null) {
            String pwStr = new String(pwBytes, StandardCharsets.UTF_8).trim();
            if (pwStr.isEmpty() || !pwStr.startsWith("{")) {
                throw new IllegalStateException("playout_weights.json in jar is empty or malformed");
            }
            System.out.println("   [SMOKE PLAYOUT] playout_weights.json bytes=" + pwBytes.length);
        }

        // 6. unified_model.onnx (optional Epoch 13+ public-only verifier)
        byte[] uniBytes = readResourceBytes("/unified_model.onnx", false);
        if (uniBytes != null) {
            try (OrtSession uSess = env.createSession(uniBytes, new OrtSession.SessionOptions())) {
                for (String nm : uSess.getInputNames()) {
                    if (nm.toLowerCase(java.util.Locale.ROOT).contains("priv")) {
                        throw new IllegalStateException("unified_model.onnx contains privileged input: " + nm);
                    }
                }
                if (uSess.getInputNames().size() != 13) {
                    throw new IllegalStateException("unified_model.onnx input count != 13: " + uSess.getInputNames());
                }
                System.out.println("   [SMOKE UNIFIED] unified_model.onnx public inputs=13 verified");
            }
        }
        System.out.println("   [SMOKE TEST PASSED] All models and resources verified cleanly!");
    }
}
"@

New-Item -ItemType Directory -Force -Path "$MOD_DIR\build\smoke" | Out-Null
[System.IO.File]::WriteAllText("$MOD_DIR\build\smoke\SmokeTest.java", $smokeCode)
javac --release 8 -encoding UTF-8 -Xlint:-options -cp "$MOD_DIR\lib\onnxruntime.jar" -d "$MOD_DIR\build\smoke" "$MOD_DIR\build\smoke\SmokeTest.java"

& "D:\SteamLibrary\steamapps\common\SlayTheSpire\jre\bin\java.exe" -cp "$MOD_DIR\dist\stsai-mod.jar;$MOD_DIR\lib\onnxruntime.jar;$MOD_DIR\build\smoke" SmokeTest
if ($LASTEXITCODE -ne 0) {
    throw "SMOKE TEST FAILED (exit $LASTEXITCODE) — the deployed ONNX/model is not runnable by the game JRE."
}

Write-Host "=========================================================="
Write-Host "MOD BUILD AND DEPLOYMENT COMPLETE 100% CLEANLY!"
Write-Host "=========================================================="
