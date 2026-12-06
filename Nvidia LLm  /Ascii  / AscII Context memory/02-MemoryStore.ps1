# 02-MemoryStore.ps1 - shared memory file (set $env:AMM_PATH to a shared folder/UNC path)
. "$PSScriptRoot\01-Protocol.ps1"
$script:AmmRoot = if ($env:AMM_PATH) { $env:AMM_PATH } else { Join-Path $PSScriptRoot 'mesh' }
$script:AmmFile = Join-Path $script:AmmRoot 'shared.mem'

function Initialize-AmmStore {
    if (-not (Test-Path $script:AmmRoot)) { New-Item -ItemType Directory -Path $script:AmmRoot | Out-Null }
    if (-not (Test-Path $script:AmmFile)) { New-Item -ItemType File -Path $script:AmmFile | Out-Null }
}

function Add-AmmMemory {
    param(
        [Parameter(Mandatory)][string]$From, [string]$To = '*', [string]$Type = 'fact',
        [string[]]$Tags = @(), [Parameter(Mandatory)][string]$Body, [int]$TtlMinutes = 0
    )
    Initialize-AmmStore
    $frame = New-AmmFrame -From $From -To $To -Type $Type -Tags $Tags -Body $Body -TtlMinutes $TtlMinutes
    $mx = New-Object System.Threading.Mutex($false, 'Global\AmmMesh')
    try {
        [void]$mx.WaitOne(5000)
        [IO.File]::AppendAllText($script:AmmFile, $frame + "`n`n")
    } finally { $mx.ReleaseMutex(); $mx.Dispose() }
    return $frame
}

function Get-AmmMemory {
    param([string]$For, [string]$Type, [string]$Tag, [int]$Last = 0)
    Initialize-AmmStore
    $all = ConvertFrom-AmmText ([IO.File]::ReadAllText($script:AmmFile)) | Where-Object { $_.Valid }
    if ($For)  { $all = $all | Where-Object { $_.To -eq '*' -or $_.To -eq $For } }
    if ($Type) { $all = $all | Where-Object { $_.Type -eq $Type } }
    if ($Tag)  { $all = $all | Where-Object { $_.Tags -contains $Tag } }
    if ($Last -gt 0) { $all = $all | Select-Object -Last $Last }
    return $all
}
