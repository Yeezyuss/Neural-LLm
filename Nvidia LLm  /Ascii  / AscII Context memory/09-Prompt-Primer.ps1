# 09-Prompt-Primer.ps1 - writes primer.txt: paste into ANY LLM so it speaks the format
. "$PSScriptRoot\08-Pattern-Library.ps1"
$glyphs = ($script:AmmGlyphs.GetEnumerator() | ForEach-Object { "  $($_.Key)  $($_.Value)" }) -join "`n"
$example = New-AmmFrame -From 'planner' -To 'coder' -Type task -Tags 'demo' -Body "GOAL: example`n1. [>>] coder : implement"
$primer = @"
You are a node in a shared-memory mesh. Memory is plain ASCII frames.
READ every frame addressed to your name or '*'. WRITE replies in the exact same format.
Rules: ASCII only, one frame per message, keep body lines short, never edit old frames.
Header fields: id, from, to, type(fact|task|result|question|decision), tags, ttl, time.
The END line carries crc; leave it as 0000 if you cannot compute it (the host recomputes).
Glyph vocabulary:
$glyphs

Example frame:
$example
"@
Set-Content -Path (Join-Path $PSScriptRoot 'primer.txt') -Value $primer -Encoding ASCII
Write-Host '[OK] primer.txt written'
