param(
    [ValidateSet("status", "apply", "revert")]
    [string]$Mode = "status",
    [string]$BackupPath = "scratch/powercfg_backup.json"
)

$ErrorActionPreference = "Stop"

$SubGroup = "54533251-82be-4824-96c1-47b60b740d00" # SUB_PROCESSOR

# Target settings for AC (plugged-in) training performance on Intel hybrid P/E CPUs
$Targets = @(
    @{ Name = "CPMINCORES1";             Guid = "0cc5b647-c1df-4637-891a-dec35c318584"; Value = 100; Desc = "Min P-cores unparked (%)" },
    @{ Name = "HETEROCONTAINMENTPOLICY"; Guid = "60fbe21b-efd9-49f2-b066-8674d8e9f423"; Value = 0;   Desc = "Disable background E-core containment" },
    @{ Name = "SCHEDPOLICY";             Guid = "93b8b6dc-0698-4d1c-9ee4-0644e900c85d"; Value = 2;   Desc = "Heterogeneous thread sched (2=Prefer P-cores)" },
    @{ Name = "SHORTSCHEDPOLICY";        Guid = "bae08b81-2d5e-4688-ad6a-13243356654b"; Value = 2;   Desc = "Short thread sched (2=Prefer P-cores)" },
    @{ Name = "PERFEPP";                 Guid = "36687f9e-e3a5-4dbf-b1dc-15eb381c6863"; Value = 0;   Desc = "Energy Perf Preference Class 0 (0=Max Perf)" },
    @{ Name = "PERFEPP1";                Guid = "36687f9e-e3a5-4dbf-b1dc-15eb381c6864"; Value = 0;   Desc = "Energy Perf Preference Class 1 (0=Max Perf)" }
)

function Get-ActiveSchemeGuid {
    $active = (powercfg /getactivescheme) -join " "
    if ($active -match "([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})") {
        return $Matches[1]
    }
    return "SCHEME_CURRENT"
}

function Get-CurrentAcIndex([string]$SettingGuid) {
    $out = powercfg /qh SCHEME_CURRENT $SubGroup $SettingGuid 2>&1
    if ($LASTEXITCODE -ne 0) {
        return $null
    }
    $hexVals = @()
    foreach ($line in $out) {
        if ($line -match "0x([0-9a-fA-F]+)\s*$") {
            $hexVal = $Matches[1]
            $hexVals += $hexVal
            # Match AC setting line explicitly when localized label contains AC/交流
            if ($line -match "AC|交流") {
                return [Convert]::ToInt32($hexVal, 16)
            }
        }
    }
    # Locale-independent fallback: powercfg /qh lists metadata then AC index (2nd-to-last) and DC index (last)
    if ($hexVals.Count -ge 2) {
        return [Convert]::ToInt32($hexVals[$hexVals.Count - 2], 16)
    }
    if ($hexVals.Count -eq 1) {
        return [Convert]::ToInt32($hexVals[0], 16)
    }
    return $null
}

function Show-Status {
    $active = (powercfg /getactivescheme) -join " "
    Write-Output "[POWERCFG] Active scheme: $active"
    foreach ($t in $Targets) {
        $ac = Get-CurrentAcIndex $t.Guid
        $acStr = if ($null -eq $ac) { "N/A" } else { "$ac (0x$($ac.ToString('x')))" }
        Write-Output ("  {0,-24} AC={1,-12} target={2,-4} | {3}" -f $t.Name, $acStr, $t.Value, $t.Desc)
    }
    $videoIdleOut = $null
    $standbyIdleOut = $null
    try { $videoIdleOut = powercfg /q SCHEME_CURRENT SUB_VIDEO VIDEOIDLE 2>$null } catch {}
    if ($LASTEXITCODE -ne 0) { $videoIdleOut = $null }
    try { $standbyIdleOut = powercfg /q SCHEME_CURRENT SUB_SLEEP STANDBYIDLE 2>$null } catch {}
    if ($LASTEXITCODE -ne 0) { $standbyIdleOut = $null }
    $videoHex = if ($videoIdleOut) { ($videoIdleOut | Where-Object { $_ -match "AC|交流" } | Select-Object -First 1) } else { $null }
    $standbyHex = if ($standbyIdleOut) { ($standbyIdleOut | Where-Object { $_ -match "AC|交流" } | Select-Object -First 1) } else { $null }
    $vSec = if ($videoHex -and $videoHex -match "0x([0-9a-fA-F]+)") { [Convert]::ToInt32($Matches[1], 16) } else { $null }
    $sSec = if ($standbyHex -and $standbyHex -match "0x([0-9a-fA-F]+)") { [Convert]::ToInt32($Matches[1], 16) } else { $null }
    Write-Output ("  {0,-24} AC={1,-12} note=train_unified keeps awake via SetThreadExecutionState" -f "VIDEOIDLE (sec)", $(if ($null -eq $vSec) { "N/A" } else { "$vSec" }))
    Write-Output ("  {0,-24} AC={1,-12} note=Modern Standby triggers 30W GPU cap on display-idle" -f "STANDBYIDLE (sec)", $(if ($null -eq $sSec) { "N/A" } else { "$sSec" }))
}

if ($Mode -eq "status") {
    Show-Status
    exit 0
}

if ($Mode -eq "apply") {
    if (-not (Test-Path $BackupPath)) {
        $backupDir = Split-Path -Parent $BackupPath
        if ($backupDir -and -not (Test-Path $backupDir)) {
            New-Item -ItemType Directory -Path $backupDir -Force | Out-Null
        }
        $backup = @{ SchemeGuid = (Get-ActiveSchemeGuid) }
        foreach ($t in $Targets) {
            $cur = Get-CurrentAcIndex $t.Guid
            if ($null -ne $cur) {
                $backup[$t.Name] = @{ Guid = $t.Guid; AcValue = $cur }
            }
        }
        $backup | ConvertTo-Json -Depth 4 | Set-Content -Path $BackupPath -Encoding UTF8
        Write-Output "[POWERCFG] Saved original AC settings backup to $BackupPath"
    } else {
        Write-Output "[POWERCFG] Using existing backup at $BackupPath"
    }

    foreach ($t in $Targets) {
        powercfg /setacvalueindex SCHEME_CURRENT $SubGroup $t.Guid $t.Value | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Failed to set $($t.Name) ($($t.Guid)) to $($t.Value)"
        }
    }
    powercfg /setactive SCHEME_CURRENT | Out-Null
    Write-Output "[POWERCFG] Applied AC training performance tuning:"
    Show-Status
    exit 0
}

if ($Mode -eq "revert") {
    if (-not (Test-Path $BackupPath)) {
        throw "Backup file not found: $BackupPath"
    }
    $raw = Get-Content -Path $BackupPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $scheme = "SCHEME_CURRENT"
    if ($raw.PSObject.Properties["SchemeGuid"] -and $raw.SchemeGuid) {
        $scheme = [string]$raw.SchemeGuid
    }
    foreach ($prop in $raw.PSObject.Properties) {
        if ($prop.Name -eq "SchemeGuid") { continue }
        $entry = $prop.Value
        if (-not $entry.PSObject.Properties["Guid"]) { continue }
        $guid = [string]$entry.Guid
        $val = [int]$entry.AcValue
        powercfg /setacvalueindex $scheme $SubGroup $guid $val | Out-Null
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Failed to revert $($prop.Name) ($guid) to $val on scheme $scheme"
        }
    }
    powercfg /setactive $scheme | Out-Null
    Write-Output "[POWERCFG] Reverted AC settings from ${BackupPath}:"
    Show-Status
    exit 0
}
