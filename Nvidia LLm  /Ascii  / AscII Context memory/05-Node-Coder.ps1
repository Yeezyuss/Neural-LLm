# 05-Node-Coder.ps1 - reads facts addressed to coder, posts a result
. "$PSScriptRoot\02-MemoryStore.ps1"
$facts = Get-AmmMemory -For coder -Type fact | Select-Object -Last 3
$ctx = ($facts | ForEach-Object { $_.Body -split "`n" | Select-Object -First 1 }) -join "`n  "
$body = "RESULT: draft v1 [..]`nUSED:`n  $ctx`nNEXT: critic --> review"
Add-AmmMemory -From coder -To critic -Type result -Tags draft -Body $body | Out-Null
Write-Host '[OK] coder wrote result'
