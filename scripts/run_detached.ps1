# Launch a long job OUTSIDE the DSH process tree.
#
# Why: ops_bash background jobs are children of the harness process, so an app
# restart kills them mid-run (that is how the first E1 arm was lost on
# 2026-11-01). Start-Process detaches, so the job keeps going and a later
# session only has to read its log file.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_detached.ps1 scratch/resume_e1.sh
param([Parameter(Mandatory=$true)][string]$Script)

$root = Split-Path -Parent $PSScriptRoot
$bash = "C:\Program Files\Git\bin\bash.exe"
if (-not (Test-Path $bash)) { $bash = "C:\Program Files\Git\usr\bin\bash.exe" }
if (-not (Test-Path $bash)) { Write-Error "git bash not found"; exit 1 }

$target = $Script
if (-not [System.IO.Path]::IsPathRooted($target)) { $target = Join-Path $root $Script }
if (-not (Test-Path $target)) { Write-Error "script not found: $target"; exit 1 }

$p = Start-Process -FilePath $bash -ArgumentList $target -WorkingDirectory $root -WindowStyle Hidden -PassThru
Write-Output "launched detached pid=$($p.Id): $target"