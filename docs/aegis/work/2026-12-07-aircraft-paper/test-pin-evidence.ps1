$ErrorActionPreference = 'Stop'
$base = Join-Path $env:TEMP ('aircraft-pin-test-' + [guid]::NewGuid().ToString('N'))
$live = Join-Path $base 'live'
$root = Join-Path $base 'isolated'
$out = Join-Path $base 'snapshot'
[void][IO.Directory]::CreateDirectory((Join-Path $live 'research_programme'))
[void][IO.Directory]::CreateDirectory($root)
$locked = Join-Path $live 'agents.md'
$accessible = Join-Path $live 'research_programme\GOAL.md'
[IO.File]::WriteAllText($locked, 'locked source must survive')
[IO.File]::WriteAllText($accessible, 'accessible source must be pinned')
$script = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'pin-evidence.ps1'))
$script = $script.Replace("`$live = 'D:\CodeProjects\research-paper'", "`$live = '$live'")
$script = $script.Replace("`$root = 'D:\CodeProjects\research-paper-codex-release-dec06'", "`$root = '$root'")
$script = [regex]::Replace($script, '(?m)^\$out = Join-Path \$root .+$', "`$out = '$out'")
$script = $script.Replace("`$git = 'D:\Git\cmd\git.exe'", "`$git = Join-Path `$PSScriptRoot 'fake-git.ps1'")
$fixture = Join-Path $base 'fixture.ps1'
[IO.File]::WriteAllText($fixture, $script)
[IO.File]::WriteAllText((Join-Path $base 'fake-git.ps1'), "param([Parameter(ValueFromRemainingArguments=`$true)]`$Arguments)`nWrite-Output 'fixture-head'")
$handle = [IO.File]::Open($locked, [IO.FileMode]::Open, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
try {
 try { & $fixture | Out-Null } catch { throw "FAIL: snapshot must finish and mark a sharing-locked source unavailable: $($_.Exception.Message)" }
 $manifest = Get-Content -LiteralPath (Join-Path $out 'manifest.json') -Raw | ConvertFrom-Json
 $busy = @($manifest.records | Where-Object {$_.relativePath -eq 'agents.md'})
 if ($busy.Count -ne 1 -or $busy[0].status -ne 'unavailable-busy' -or $busy[0].copied -or $busy[0].sha256) { throw 'FAIL: locked source falsely pinned or not classified unavailable-busy' }
 $ok = @($manifest.records | Where-Object {$_.relativePath -eq 'research_programme/GOAL.md'})
 if ($ok[0].status -ne 'pinned-copy') { throw 'FAIL: accessible source not copied' }
 if ($ok[0].sha256 -ne (Get-FileHash -LiteralPath $accessible).Hash.ToLowerInvariant()) { throw 'FAIL: source hash mismatch' }
 $rejected = $false
 try { & $fixture | Out-Null } catch { $rejected = $_.Exception.Message -match 'Snapshot already exists' }
 if (!$rejected) { throw 'FAIL: existing snapshot overwrite was not rejected' }
} finally { $handle.Dispose() }
if ([IO.File]::ReadAllText($locked) -ne 'locked source must survive') { throw 'FAIL: source was modified' }
Write-Output 'PASS: locked-file classification, accessible-copy hash, no-overwrite, source preservation (4 checks)'
Write-Output "Fixture retained: $base"
