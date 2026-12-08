# Robust cleanup of _parallel_instances that does NOT follow junctions.
$base = "D:\SteamLibrary\steamapps\common\SlayTheSpire"
$pi = Join-Path $base "_parallel_instances"

function Remove-TreeNoFollow([string]$path) {
    if (-not (Test-Path $path -Force)) { return }
    $item = Get-Item $path -Force
    if ($item.PSIsContainer) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            [IO.Directory]::Delete($path)   # deletes the junction itself, not target
        } else {
            Get-ChildItem $path -Force | ForEach-Object { Remove-TreeNoFollow $_.FullName }
            [IO.Directory]::Delete($path)
        }
    } else {
        Remove-Item $path -Force
    }
}

if (Test-Path $pi -Force) { Remove-TreeNoFollow $pi }
Write-Host "cleanup done; exists now: $((Test-Path $pi -Force))"

# Fresh junction test to confirm junctions work on D: now
New-Item -ItemType Directory -Path $pi -Force | Out-Null
New-Item -ItemType Junction -Path (Join-Path $pi "jtest") -Target (Join-Path $base "lib") -Force | Out-Null
Write-Host "junction-to-lib ok: $((Test-Path (Join-Path $pi 'jtest')))"
Remove-TreeNoFollow $pi
Write-Host "final cleanup done; exists: $((Test-Path $pi -Force))"
