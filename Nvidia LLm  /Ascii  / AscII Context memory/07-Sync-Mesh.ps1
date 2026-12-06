# 07-Sync-Mesh.ps1 - merge another machine's shared.mem into yours (dedupe by id)
param([Parameter(Mandatory)][string]$RemoteFile)
. "$PSScriptRoot\02-MemoryStore.ps1"
Initialize-AmmStore
$local = (Get-AmmMemory).Id
$remote = ConvertFrom-AmmText ([IO.File]::ReadAllText($RemoteFile)) | Where-Object { $_.Valid }
$new = $remote | Where-Object { $local -notcontains $_.Id }
foreach ($f in $new) { [IO.File]::AppendAllText($script:AmmFile, $f.Raw + "`n`n") }
Write-Host "[OK] merged $(@($new).Count) new frames"
