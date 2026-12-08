# PGO build for the Rust engine (memo section 8 S1).
#
# Usage:  .\scripts\pgo_build.ps1            # instrument, profile, rebuild
#         .\scripts\pgo_build.ps1 -Check      # just report whether the toolchain is there
#
# Why a script: the profile has to be collected from a REAL workload (rollout-heavy
# engine calls), merged with llvm-profdata, and consumed by a second build. Getting
# the three steps out of order silently produces an uninstrumented binary that looks
# identical and buys nothing.
#
# Yardstick (2026-10-30): rollout_cost_baseline measured 37.72 us/rollout on the
# plain release build and 37.10 us with -C target-cpu=native (noise). PGO stays only
# if the same test drops clearly below 32 us; otherwise record it and revert, the way
# target-cpu=native was recorded and reverted.
param([switch]$Check)

$ErrorActionPreference = "Stop"
$ROOT = Split-Path -Parent $PSScriptRoot
$ENG = Join-Path $ROOT "slay_next\rust_engine"
$PGO = Join-Path $ROOT "target_pgo"
$PROF = Join-Path $PGO "prof"

function Find-LlvmProfdata {
    $c = Get-ChildItem -Path (Join-Path $env:USERPROFILE ".rustup\toolchains") -Recurse -Filter "llvm-profdata.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c) { return $c.FullName }
    $c = Get-Command llvm-profdata -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    return $null
}

$profdata = Find-LlvmProfdata
if (-not $profdata) {
    Write-Host "[PGO][ABORT] llvm-profdata not found. Install it with:" -ForegroundColor Red
    Write-Host "  rustup component add llvm-tools-preview  (set RUSTUP_DIST_SERVER=https://rsproxy.cn first)"
    exit 1
}
Write-Host "[PGO] llvm-profdata: $profdata"

# -Cprofile-generate links the LLVM profiler runtime, which rustc takes from the target
# sysroot. The GNU host toolchain does not ship it at all (only the msvc one does), so the
# instrumented build dies with "error[E0463]: can't find crate for `profiler_builtins`"
# after compiling every dependency -- twenty lines that say nothing about the real cause.
$sysroot = (& rustc --print sysroot).Trim()
$hostTarget = ((& rustc -vV) | Select-String -Pattern "^host:").ToString().Split(" ")[1].Trim()
$rt = Get-ChildItem -Path (Join-Path $sysroot "lib\rustlib\$hostTarget\lib") -Filter "libprofiler_builtins*.rlib" -ErrorAction SilentlyContinue
if (-not $rt) {
    Write-Host "[PGO][ABORT] this toolchain has no profiler_builtins for $hostTarget" -ForegroundColor Red
    Write-Host "  host toolchain:  $sysroot"
    Write-Host "  why: -Cprofile-generate needs the LLVM profiler runtime in the target sysroot."
    Write-Host "       It is shipped for x86_64-pc-windows-msvc but NOT for x86_64-pc-windows-gnu."
    Write-Host "  options: (a) install VS C++ build tools + rustup default msvc, then re-run this script"
    Write-Host "           (b) nightly + -Z build-std=std,panic_abort to build the runtime from source"
    Write-Host "  measured 2026-10-30: (a) impossible here (vswhere -requires VC.Tools.x86.x64 finds nothing),"
    Write-Host "  so PGO is recorded as unavailable rather than silently producing an identical binary."
    exit 2
}
Write-Host "[PGO] profiler runtime: $($rt.FullName)"
if ($Check) {
    Write-Host "[PGO] toolchain ok (instrumentation not run)"
    exit 0
}

Write-Host "[PGO 1/5] instrumented build (-Cprofile-generate)"
if (Test-Path $PROF) { Remove-Item -Recurse -Force $PROF }
New-Item -ItemType Directory -Force -Path $PROF | Out-Null
$env:RUSTFLAGS = "-Cprofile-generate=$PROF"
$env:CARGO_TARGET_DIR = $PGO
Push-Location $ENG
try { cargo build --release --lib } finally { Pop-Location }

Write-Host "[PGO 2/5] collect a rollout-heavy profile from the library itself"
# The Python probe (tools/probe_rollout_ends.py) loads the INSTALLED sts_rust_engine.pyd,
# which is the plain target/ build -- running it here writes zero .profraw and the whole
# PGO pass silently degenerates into "identical binary, no gain". The instrumented code
# lives in $PGO, so the workload has to come from that build: its own lib tests cover
# rollouts (rollout_cost_baseline), greedy picking and MCTS sims.
Push-Location $ENG
try {
    cargo test --release --lib -- --test-threads=1 2>&1 | Select-String -Pattern "test result|FAILED"
} finally { Pop-Location }

Write-Host "[PGO 3/5] merge profiles"
$raw = Get-ChildItem -Path $PROF -Filter "*.profraw" -Recurse
if (-not $raw) { Write-Host "[PGO][ABORT] no .profraw produced -- the profiled binary was never loaded" -ForegroundColor Red; exit 1 }
$merged = Join-Path $PGO "merged.profdata"
& $profdata merge -output=$merged @($raw | ForEach-Object { $_.FullName })
if ($LASTEXITCODE -ne 0) { Write-Host "[PGO][ABORT] llvm-profdata merge failed" -ForegroundColor Red; exit 1 }

Write-Host "[PGO 4/5] optimized rebuild (-Cprofile-use)"
$env:RUSTFLAGS = "-Cprofile-use=$merged -Cllvm-args=-pgo-warn-missing-function"
Push-Location $ENG
try {
    cargo build --release --lib 2>&1 | Select-String -Pattern "no profile data|^error" | Select-Object -First 10
    cargo test --release --lib rollout_cost_baseline -- --nocapture 2>&1 | Select-String -Pattern "per_rollout|test result"
} finally { Pop-Location }

Write-Host "[PGO 5/5] done. Yardstick: keep only if per_rollout is clearly under 32 us (plain build 37.72 us)."
Write-Host "[PGO] If kept: .venv\Scripts\python.exe scripts\build_engine.py, then re-run the test on the shipped binary."
