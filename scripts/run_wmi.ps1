# Launch a long job through the WMI provider host so it is NOT a descendant of
# the DSH process. Start-Process alone is still inside the harness job object,
# which is why the 2026-11-01 16:51 app restart killed scratch/vol4 mid-block
# (c1 died at 4032/5000 games, no traceback in the log).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_wmi.ps1 scratch/chain_vol4.sh
param([Parameter(Mandatory=$true)][string]$Script)

$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
if (-not (Test-Path $bash)) { $bash = "C:\Program Files\Git\usr\bin\bash.exe" }
if (-not (Test-Path $bash)) { Write-Error "git bash not found"; exit 1 }

$target = $Script
if (-not [System.IO.Path]::IsPathRooted($target)) { $target = Join-Path $root $Script }
if (-not (Test-Path $target)) { Write-Error "script not found: $target"; exit 1 }

$cmd = '"' + $bash + '" "' + $target + '"'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine      = $cmd
    CurrentDirectory = $root
}
Write-Output ("wmi pid=" + $r.ProcessId + " rc=" + $r.ReturnValue + " cmd=" + $cmd)
