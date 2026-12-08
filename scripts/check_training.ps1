<#
.SYNOPSIS
    随时查看 SlayNext 协同演化训练实时进展的便捷脚本。
.EXAMPLE
    .\scripts\check_training.ps1            # 打印当前实时快照
    .\scripts\check_training.ps1 -Watch     # 终端每 3 秒自动刷新监听
    .\scripts\check_training.ps1 -Web       # 启动本地网页监控大屏 (http://127.0.0.1:8088)
    .\scripts\check_training.ps1 -List      # 列出所有历史与活跃训练任务
#>
param(
    [switch]$Watch,
    [switch]$Web,
    [switch]$List,
    [switch]$Json,
    [switch]$Menu,
    [int]$Port = 8088,
    [string]$CkptDir = "",
    [string]$Log = ""
)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

$pyArgs = @("tools/train_status.py")
if ($List) { $pyArgs += "--list" }
elseif ($Web) { $pyArgs += @("--web", "--port", "$Port") }
elseif ($Watch) { $pyArgs += "--watch" }
elseif ($Json) { $pyArgs += "--json" }
elseif (-not $Menu) { $pyArgs += "--once" }

if ($CkptDir) { $pyArgs += @("--ckpt-dir", $CkptDir) }
if ($Log) { $pyArgs += @("--log", $Log) }

& $py @pyArgs
exit $LASTEXITCODE
