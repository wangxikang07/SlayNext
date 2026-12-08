# Weekly real-machine gate: the only measurement that says whether the simulation
# ruler still points at the real game.
#
# Why: every optimisation in this repo is judged on a 600-seed SIM panel. The
# historical record says the two rulers can disagree in SIGN (search prior +4.8
# floors in sim, -15 floors on the device). A weekly, same-seed, dual-arm gate
# turns "the sim says 42.9" into "the game says X" on a fixed cadence.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/gate_weekly.ps1 -NoRun
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/gate_weekly.ps1 -Tag vol5c3
#
# Preflight is read-only and always safe. The actual gate needs Steam + the game
# running with the mod installed; without them this script stops before spending
# a single game-minute.
param(
    [string]$Tag = "",
    [int]$Total = 50,
    [int]$Parallel = 5,
    [string]$Seeds = "data/gate_seeds_50.json",
    [switch]$NoRun
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
function Say($m) { Write-Host ("[GATE-WEEKLY] " + $m) }
function Warn($m) { Write-Host ("[GATE-WEEKLY][WARN] " + $m) -ForegroundColor Yellow }
function Bad($m) { Write-Host ("[GATE-WEEKLY][FAIL] " + $m) -ForegroundColor Red; $script:bad = $true }
$script:bad = $false

# 1. deployed identity -----------------------------------------------------
Say "deployed build identity"
$bi = "mod/src/main/resources/buildinfo.properties"
if (Test-Path $bi) {
    Get-Content $bi | Where-Object { $_ -match "onnx_sha|sim.version|ckpt" } | ForEach-Object { "    $_" }
} else {
    Warn "no mod/src/main/resources/buildinfo.properties: jar not built (see scripts/deploy_model.py)"
}

# the newest training checkpoint, to notice a gem that has moved on
$ckpts = Get-ChildItem -Path "scratch" -Filter "latest_macro.pt" -Recurse -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($ckpts) {
    Say ("newest checkpoint: {0}  {1:yyyy-MM-dd HH:mm}" -f $ckpts.FullName, $ckpts.LastWriteTime)
} else {
    Warn "no scratch/*/latest_macro.pt found"
}

# 2. can the game be driven at all? ---------------------------------------
$names = @("SlayTheSpire", "java", "javaw", "ModTheSpire", "mts")
$procs = Get-Process -ErrorAction SilentlyContinue | Where-Object { $names -contains $_.ProcessName }
if ($procs) {
    foreach ($p in $procs) { Say ("game process: {0} (pid {1})" -f $p.ProcessName, $p.Id) }
} else {
    Warn "no Slay the Spire / java process found: start the game (mod installed) first"
}

if (-not (Test-Path $Seeds)) { Bad "seed file not found: $Seeds" }
if (-not (Test-Path "logs/real_gate_history.json")) { Warn "no gate history yet; this will be entry #1" }
if (-not $Tag) { $Tag = "weekly-" + (Get-Date -Format "yyyyMMdd") }

Say ("seeds={0}  total={1}  parallel={2}  tag={3}" -f $Seeds, $Total, $Parallel, $Tag)
Say "command: python scripts/real_gate.py --dual $Total $Parallel $Tag --seeds $Seeds --baseline-floor <same-seed baseline>"
Say "NOTE: a --seeds verdict needs --baseline-floor/-boss measured on THOSE seeds with the previous jar;"
Say "      without it real_gate prints NOT COMPARABLE by design."

if ($NoRun) { Say "preflight only (-NoRun)"; exit 1 }
if (-not $procs) { Bad "game not running, refusing to start a gate that would only fail"; exit 2 }
if ($script:bad) { exit 3 }

# 3. the gate --------------------------------------------------------------
$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Say "gate start $stamp"
& .venv\Scripts\python.exe scripts/real_gate.py --dual $Total $Parallel $Tag --seeds $Seeds
$rc = $LASTEXITCODE
Say "gate exit rc=$rc"
Say "history: logs/real_gate_history.json (append-only; judge on paired differences, never on cross-panel floors)"
exit $rc
