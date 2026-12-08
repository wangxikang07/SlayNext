<#
.SYNOPSIS
    Synchronize SlayNext source code to WSL2 native ext4 (/home/wang/slay) or pull
    trained checkpoints back to Windows (c:\made_in_AI\slay\checkpoints).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\sync_wsl_repo.ps1 -Direction to-wsl
    powershell -ExecutionPolicy Bypass -File scripts\sync_wsl_repo.ps1 -Direction from-wsl-ckpt -CkptRelPath checkpoints/epoch9_wsl
#>
param(
    [ValidateSet("to-wsl", "from-wsl-ckpt", "to-wsl-ckpt")]
    [string]$Direction = "to-wsl",
    [string]$WslRepo = '$HOME/slay',
    [string]$WinRepoWsl = "/mnt/c/made_in_AI/slay",
    [string]$CkptRelPath = "checkpoints/epoch16"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

if ($Direction -eq "to-wsl") {
    $branch = (git -C $Root rev-parse --abbrev-ref HEAD).Trim()
    $dirty = (git -C $Root status --porcelain)
    Write-Host "[SYNC->WSL] Branch=$branch"
    $cmd = "set -euo pipefail; mkdir -p $WslRepo; if [ ! -d $WslRepo/.git ]; then git clone --branch $branch $WinRepoWsl $WslRepo; else git -C $WslRepo remote set-url origin $WinRepoWsl; git -C $WslRepo fetch origin $branch; git -C $WslRepo checkout $branch; git -C $WslRepo reset --hard origin/$branch; fi"
    wsl -e bash -lc $cmd
    if ($LASTEXITCODE -ne 0) { throw "Git sync to WSL failed" }
    if ($dirty) {
        Write-Host "[SYNC->WSL] Overlaying uncommitted working-tree files into $WslRepo..."
        $patchFile = Join-Path $Root "scratch\_wsl_sync_patch.diff"
        New-Item -ItemType Directory -Force -Path (Split-Path $patchFile) | Out-Null
        git -C $Root diff HEAD --binary --output="$patchFile" -- . ':!*.dll' ':!*.pyd'
        $untracked = git -C $Root ls-files --others --exclude-standard
        if ((Test-Path $patchFile) -and (Get-Item $patchFile).Length -gt 0) {
            wsl -e bash -lc "git -C $WslRepo apply --whitespace=nowarn $WinRepoWsl/scratch/_wsl_sync_patch.diff"
            if ($LASTEXITCODE -ne 0) { throw "Failed to apply uncommitted diff to WSL" }
        }
        foreach ($u in $untracked) {
            $uNorm = $u -replace '\\', '/'
            if ($uNorm -match '\.(pyd|dll|exe|log|pt|onnx)$' -or $uNorm -like 'scratch/*' -or $uNorm -like 'checkpoints/*') {
                continue
            }
            wsl -e bash -lc "d=`$(dirname `"$WslRepo/$uNorm`"); mkdir -p `"`$d`" && cp -f `"$WinRepoWsl/$uNorm`" `"$WslRepo/$uNorm`""
            if ($LASTEXITCODE -ne 0) { throw "Failed to copy untracked file $uNorm to WSL" }
        }
        Remove-Item -Force $patchFile -ErrorAction SilentlyContinue
    }
    Write-Host "[SYNC->WSL] Done."
} elseif ($Direction -eq "to-wsl-ckpt") {
    $relNorm = $CkptRelPath -replace '\\', '/'
    Write-Host "[SYNC-CKPT->WSL] $relNorm"
    wsl -e bash -lc "set -euo pipefail; mkdir -p `"$WslRepo/$relNorm`"; cp -rf `"$WinRepoWsl/$relNorm/.`" `"$WslRepo/$relNorm/`""
    if ($LASTEXITCODE -ne 0) { throw "Checkpoint push to WSL failed" }
    Write-Host "[SYNC-CKPT->WSL] Done."
} else {
    $relNorm = $CkptRelPath -replace '\\', '/'
    Write-Host "[SYNC-CKPT->WIN] $relNorm"
    wsl -e bash -lc "set -euo pipefail; mkdir -p `"$WinRepoWsl/$relNorm`"; cp -rf `"$WslRepo/$relNorm/.`" `"$WinRepoWsl/$relNorm/`""
    if ($LASTEXITCODE -ne 0) { throw "Checkpoint pull from WSL failed" }
    Write-Host "[SYNC-CKPT->WIN] Done."
}
