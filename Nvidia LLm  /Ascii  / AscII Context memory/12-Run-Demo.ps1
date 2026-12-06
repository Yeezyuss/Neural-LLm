# 12-Run-Demo.ps1 - runs the whole mesh end to end
param([string]$Goal = 'Share memory between distributed LLMs')
$d = $PSScriptRoot
& "$d\09-Prompt-Primer.ps1"
& "$d\03-Node-Planner.ps1" -Goal $Goal
& "$d\04-Node-Retriever.ps1"
& "$d\05-Node-Coder.ps1"
& "$d\06-Node-Critic.ps1"
& "$d\10-Visualize-Memory.ps1"
& "$d\08-Pattern-Library.ps1"
Write-Host "`nNext: .\11-Compact-Memory.ps1  |  .\07-Sync-Mesh.ps1 -RemoteFile <other>\shared.mem"
