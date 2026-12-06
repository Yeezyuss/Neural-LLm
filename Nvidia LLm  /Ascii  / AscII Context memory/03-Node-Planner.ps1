# 03-Node-Planner.ps1 - splits a goal into tasks for other nodes
param([string]$Goal = 'Build a shared memory demo')
. "$PSScriptRoot\02-MemoryStore.ps1"
$body = @"
GOAL: $Goal
1. [>>] retriever : gather facts
2. [>>] coder     : implement
3. [>>] critic    : review
FLOW: planner --> retriever --> coder --> critic
"@
Add-AmmMemory -From planner -To '*' -Type task -Tags plan,goal -Body $body | Out-Null
Write-Host '[OK] planner wrote plan'
