# 06-Node-Critic.ps1 - reviews results, posts a decision
. "$PSScriptRoot\02-MemoryStore.ps1"
$r = Get-AmmMemory -For critic -Type result | Select-Object -Last 1
if (-not $r) { Write-Host '[??] nothing to review'; return }
$ok = $r.Body -match 'USED:'
$mark = if ($ok) { '[OK] approved' } else { '[!!] needs context' }
Add-AmmMemory -From critic -To '*' -Type decision -Tags review -Body "DECISION: $mark`nREF: $($r.Id)" | Out-Null
Write-Host "$mark"
