# 11-Compact-Memory.ps1 - drop expired + duplicate frames, keep newest N, add a snapshot
param([int]$KeepLast = 200)
. "$PSScriptRoot\02-MemoryStore.ps1"
$now = (Get-Date).ToUniversalTime()
$all = Get-AmmMemory
$keep = $all | Where-Object {
    if ($_.Ttl -le 0) { return $true }
    $t = [datetime]::ParseExact($_.Time, "yyyyMMdd'T'HHmmss'Z'", $null, 'AssumeUniversal,AdjustToUniversal')
    ($now - $t).TotalMinutes -lt $_.Ttl
} | Group-Object { Get-AmmChecksum $_.Body } | ForEach-Object { $_.Group[0] } | Select-Object -Last $KeepLast
$text = ($keep | ForEach-Object { $_.Raw }) -join "`n`n"
[IO.File]::WriteAllText($script:AmmFile, $text + "`n`n")
$sum = "KEPT: $(@($keep).Count) of $(@($all).Count) frames"
Add-AmmMemory -From compactor -Type snapshot -Tags compact -Body $sum | Out-Null
Write-Host "[OK] $sum"
