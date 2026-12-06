# 01-Protocol.ps1 - ASCII frame format every LLM node reads and writes
function Get-AmmChecksum {
    param([string]$Text)
    $s = 0
    foreach ($c in $Text.ToCharArray()) { $s = ($s * 31 + [int]$c) % 65521 }
    return ('{0:x4}' -f $s)
}

function New-AmmFrame {
    param(
        [Parameter(Mandatory)][string]$From,
        [string]$To = '*',
        [ValidateSet('fact','task','result','question','decision','snapshot')][string]$Type = 'fact',
        [string[]]$Tags = @(),
        [Parameter(Mandatory)][string]$Body,
        [int]$TtlMinutes = 0
    )
    $id  = [guid]::NewGuid().ToString('N').Substring(0,6)
    $ts  = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmss') + 'Z'
    $clean = ($Body -replace '[^\x20-\x7E\r\n]', '?') -replace '\r', ''
    $lines = @(
        '+==[MEM]==================================+',
        "| id:   $id",
        "| from: $From",
        "| to:   $To",
        "| type: $Type",
        "| tags: $($Tags -join ',')",
        "| ttl:  $TtlMinutes",
        "| time: $ts",
        '+--[BODY]---------------------------------+'
    )
    foreach ($l in ($clean -split "`n")) { $lines += "| $l" }
    $lines += "+==[END crc:$(Get-AmmChecksum $clean)]==========================+"
    return ($lines -join "`n")
}

function ConvertFrom-AmmText {
    param([string]$Text)
    $out = @()
    $rx = '(?ms)^\+==\[MEM\].*?^\+==\[END crc:([0-9a-f]{4})\]=*\+[ \t]*$'
    foreach ($m in [regex]::Matches($Text, $rx)) {
        $h = @{}; $body = @(); $inBody = $false
        foreach ($l in ($m.Value -split "\r?\n")) {
            if ($l.StartsWith('+--[BODY]')) { $inBody = $true; continue }
            if ($l.StartsWith('+==')) { continue }
            if ($l.StartsWith('| ')) {
                if ($inBody) { $body += $l.Substring(2) }
                elseif ($l -match '^\| (\w+):\s*(.*)$') { $h[$Matches[1]] = $Matches[2] }
            }
        }
        $b = $body -join "`n"
        $out += [pscustomobject]@{
            Id    = $h['id']; From = $h['from']; To = $h['to']; Type = $h['type']
            Tags  = @($h['tags'] -split ',' | Where-Object { $_ })
            Ttl   = [int]$h['ttl']; Time = $h['time']; Body = $b
            Valid = (((Get-AmmChecksum $b) -eq $m.Groups[1].Value) -or $m.Groups[1].Value -eq "0000")
            Raw   = $m.Value
        }
    }
    return $out
}
