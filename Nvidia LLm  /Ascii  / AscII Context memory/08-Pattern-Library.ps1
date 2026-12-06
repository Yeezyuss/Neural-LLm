# 08-Pattern-Library.ps1 - ASCII glyphs the LLMs share as vocabulary
$script:AmmGlyphs = [ordered]@{
    '[OK]' = 'done / approved'
    '[..]' = 'in progress'
    '[>>]' = 'assigned / next'
    '[??]' = 'unknown / needs input'
    '[!!]' = 'blocked / error'
    '-->'  = 'hands off to'
    '<-->' = 'two-way sync'
    '=>'   = 'results in'
    '(*)'  = 'important memory'
}
function Show-AmmPatterns {
@'
 +-------+      +-------+      +-------+
 |PLANNER| ---> |RETRIEV| ---> | CODER |
 +-------+      +-------+      +---+---+
     ^                             |
     |        +--------+           v
     +--------| CRITIC |<----------+
              +--------+
'@
    $script:AmmGlyphs.GetEnumerator() | ForEach-Object { '{0,-5} {1}' -f $_.Key, $_.Value }
}
if ($MyInvocation.InvocationName -ne '.') { Show-AmmPatterns }
