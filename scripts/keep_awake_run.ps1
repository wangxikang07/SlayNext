<#
.SYNOPSIS
    Run a command (Windows or WSL2) while holding Windows SetThreadExecutionState(ES_CONTINUOUS |
    ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED) so Modern Standby (S0ix) display-idle timeout
    does not clamp laptop GPU TGP to 30W.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\keep_awake_run.ps1 -Command "wsl -e bash -lc 'cd ~/slay && nvidia-smi'"
#>
param(
    [Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)]
    [string[]]$Command
)

$ErrorActionPreference = "Stop"

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class Win32KeepAwakeRunner {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint esFlags);
}
"@

$ES_CONTINUOUS = [uint32]2147483648 # 0x80000000
$ES_AWAKE_FLAGS = [uint32]2147483651 # 0x80000003 (ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)

$cmdLine = ($Command -join " ").Trim()
if (-not $cmdLine) {
    throw "No command provided."
}

$prev = [Win32KeepAwakeRunner]::SetThreadExecutionState($ES_AWAKE_FLAGS)
if ($prev -eq 0) {
    Write-Warning "[KEEP-AWAKE] SetThreadExecutionState failed; continuing anyway."
} else {
    Write-Host "[KEEP-AWAKE] Active (0x80000003: system+display required)"
}
$preGpu = (nvidia-smi --query-gpu=power.draw,power.limit,temperature.gpu,clocks.sm --format=csv,noheader 2>$null) -join ""
if ($preGpu) { Write-Host "[KEEP-AWAKE][PRE]  nvidia-smi: $preGpu" }

$rc = 0
try {
    Invoke-Expression $cmdLine
    if ($null -ne $LASTEXITCODE) {
        $rc = [int]$LASTEXITCODE
    }
} finally {
    [void][Win32KeepAwakeRunner]::SetThreadExecutionState($ES_CONTINUOUS)
    $postGpu = (nvidia-smi --query-gpu=power.draw,power.limit,temperature.gpu,clocks.sm --format=csv,noheader 2>$null) -join ""
    if ($postGpu) { Write-Host "[KEEP-AWAKE][POST] nvidia-smi: $postGpu" }
    Write-Host "[KEEP-AWAKE] Released (0x80000000)"
}
exit $rc
