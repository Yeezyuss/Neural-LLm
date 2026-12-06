# 04-Node-Retriever.ps1 - reads tasks, posts facts
. "$PSScriptRoot\02-MemoryStore.ps1"
$task = Get-AmmMemory -For retriever -Type task | Select-Object -Last 1
if (-not $task) { Write-Host '[??] no task'; return }
$body = "FACT: context for -> " + ($task.Body -split "`n")[0] + "`nSRC: local-store`nCONF: [OK] 0.8"
Add-AmmMemory -From retriever -To coder -Type fact -Tags context -Body $body | Out-Null
Write-Host '[OK] retriever wrote facts'
