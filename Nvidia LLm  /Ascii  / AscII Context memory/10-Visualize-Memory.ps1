# 10-Visualize-Memory.ps1 - ASCII view of who talks to whom
. "$PSScriptRoot\02-MemoryStore.ps1"
$m = Get-AmmMemory
Write-Host "`n== MESH TRAFFIC ($(@($m).Count) frames) =="
$m | Group-Object From, To | Sort-Object Count -Descending | ForEach-Object {
    $p = $_.Name -split ', '
    '{0,-10} --> {1,-10} {2} {3}' -f $p[0], $p[1], ('#' * $_.Count), $_.Count
}
Write-Host "`n== LAST 5 =="
$m | Select-Object -Last 5 | ForEach-Object { '[{0}] {1} -> {2} ({3})' -f $_.Id, $_.From, $_.To, $_.Type }
