param()
$ErrorActionPreference = 'Stop'
$live = 'D:\CodeProjects\research-paper'
$root = 'D:\CodeProjects\research-paper-codex-release-dec06'
$out = Join-Path $root 'docs\aegis\work\2026-12-07-aircraft-paper\evidence-v2'
if (Test-Path -LiteralPath $out) { throw 'Snapshot already exists; do not overwrite pinned evidence.' }
[void][IO.Directory]::CreateDirectory($out)
$small = @(
 'agents.md',
 'research_programme/GOAL.md','research_programme/STATUS.md','research_programme/RELEASE_CANDIDATE.md',
 'research_programme/gd/ldm.py','research_programme/gd/ldm_train.py','research_programme/gd/ldm_eval.py','research_programme/gd/ldm_fig.py',
 'research_programme/gd/regime.py','research_programme/gd/cond_model.py','research_programme/gd/cond_eval.py','research_programme/gd/aero_score.py',
 'research_programme/gd/split_alignment.py','research_programme/gd/split_audit.py','research_programme/gd/split_provenance.py','research_programme/gd/checkpoint_split.py',
 'research_programme/gd/structure_loss.py','research_programme/gd/stage_a.py',
 'research_programme/data/ldm_vae.json','research_programme/data/ldm_diff_s0.json','research_programme/data/ldm_pca.json',
 'research_programme/data/regime_targets.json','research_programme/data/regime_check.json','research_programme/data/regime_confusion.json',
 'research_programme/data/cond_train.json','research_programme/data/cond_eval.json','research_programme/data/aero_score.json',
 'research_programme/data/split_alignment.json','research_programme/data/split_audit.json','research_programme/data/split_provenance.json',
 'research_programme/data/structure_loss.json','research_programme/data/headline.json',
 'research_programme/data/ldm_diff2.log','research_programme/data/ldm_diff3.log','research_programme/data/ldm_diff_v4.log','research_programme/data/ldm_diff_v4.err','research_programme/data/ldm_diff_v5.log','research_programme/data/ldm_diff_v5.err',
 'research_programme/manuscript/main.tex',
 'research_programme/data/split_train.npy','research_programme/data/split_val.npy','research_programme/data/split_train_48.npy','research_programme/data/split_val_48.npy'
)
$hashOnly = @('research_programme/runs_ldm/vae.pt','research_programme/runs_ldm/diff_s0.pt','research_programme/runs_ldm/diff_s0_eps_v1.pt','research_programme/data/ldm_samples.npz','data/aircraftverse_2k/aircraftverse_manifest.jsonl')
$metadataOnly = @('research_programme/runs_ldm/latents.npz','research_programme/data/cache48.npy','research_programme/data/cache32.npy','research_programme/data/corpus96_packed.npy')
if (($small.Count + $hashOnly.Count + $metadataOnly.Count) -gt 80) { throw 'Inventory cap exceeded' }
$rows = @(); $totalHashed = 0L
foreach ($rel in ($small + $hashOnly + $metadataOnly)) {
 $src = Join-Path $live $rel
 if (!(Test-Path -LiteralPath $src -PathType Leaf)) { $rows += [ordered]@{relativePath=$rel;status='missing'}; continue }
 $before = Get-Item -LiteralPath $src
 $row = [ordered]@{relativePath=$rel;source=$src;bytes=$before.Length;lastWriteUtc=$before.LastWriteTimeUtc.ToString('o');status='metadata-only';sha256=$null;copied=$false}
 try {
 if ($rel -notin $metadataOnly) {
  if ($before.Length -gt 96MB -or ($totalHashed + $before.Length) -gt 256MB) { throw 'Streaming hash byte budget exceeded' }
  $hash = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLowerInvariant()
  $totalHashed += $before.Length
  $row.sha256 = $hash
  $row.status = 'hashed-not-copied'
  if ($rel -in $small) {
   if ($before.Length -gt 2MB) { throw "Small-file snapshot cap exceeded: $rel" }
   $dest = Join-Path $out $rel
   [void][IO.Directory]::CreateDirectory((Split-Path -Parent $dest))
   Copy-Item -LiteralPath $src -Destination $dest
   $row.copied = $true
   $row.snapshot = $dest
   $row.status = 'pinned-copy'
   if ((Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash.ToLowerInvariant() -ne $hash) { $row.status='unstable-copy' }
  }
  $after = Get-Item -LiteralPath $src
  if ($before.Length -ne $after.Length -or $before.LastWriteTimeUtc -ne $after.LastWriteTimeUtc) { $row.status='source-mutated-during-pin' }
 }
 } catch [System.IO.IOException] {
  $win32 = $_.Exception.HResult -band 0xFFFF
  if ($win32 -notin @(32, 33)) { throw }
  $row.status = 'unavailable-busy'
  $row.sha256 = $null
  $row.copied = $false
  $row.reason = 'Sharing or lock violation; source writer left untouched.'
 }
 $rows += $row
}
$git = 'D:\Git\cmd\git.exe'
$manifest = [ordered]@{
 schema=1; capturedUtc=[datetime]::UtcNow.ToString('o'); sourceRoot=$live; isolatedRoot=$root;
 isolatedHead=(& $git -C $root rev-parse HEAD); liveHead=(& $git -C $live rev-parse HEAD);
 liveStatus=@(& $git -C $live status --short); records=$rows;
 note='Historical source snapshot, not a scientific validation verdict. Checkpoints are streaming-hashed only, not loaded or copied. Metadata-only files are not content-pinned. No secrets or external uploads.'
}
$path = Join-Path $out 'manifest.json'
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $path -Encoding utf8
[ordered]@{manifest=$path;manifestSha256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant();records=$rows.Count;copied=@($rows | Where-Object {$_.copied}).Count;unstable=@($rows | Where-Object {$_.status -match 'unstable|mutated'}).Count;missing=@($rows | Where-Object {$_.status -eq 'missing'}).Count;totalHashedBytes=$totalHashed} | ConvertTo-Json -Compress
