# Batch-1 pipeline watchdog (read-only).
# Polls every IntervalSec, appends one status line per check to the watch log.
# Watches: prepare_aliccp stages (clean/stats/sample) + training (src.train / run_formal).
# Exits when: no target python process in 2 consecutive checks, or MaxHours reached.
# ASCII only, safe for Windows PowerShell 5.1.
param(
  [int]$IntervalSec = 600,
  [int]$MaxHours = 12
)
$ErrorActionPreference = 'SilentlyContinue'
$log      = 'E:\BISHE\artifacts\logs\batch1_watch_20261111.log'
$procRoot = 'E:\BISHE\data\aliccp\20_processed'
$repDir   = 'E:\BISHE\data\aliccp\90_reports\02_cleaning'
$runsDir  = 'E:\BISHE\artifacts\runs\main'

function Log($msg) {
  "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" | Out-File -FilePath $log -Append -Encoding utf8
}

$t0 = Get-Date
$idle = 0
Log ("=== WATCHDOG START pid=$PID interval=${IntervalSec}s maxHours=$MaxHours ===")
while ($true) {
  $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
           Where-Object { $_.CommandLine -match 'prepare_aliccp|src\.train|run_formal' }
  $prep  = @($procs | Where-Object { $_.CommandLine -match 'prepare_aliccp' })
  $train = @($procs | Where-Object { $_.CommandLine -match 'src\.train|run_formal' })

  $tr = @(Get-ChildItem "$procRoot\train" -Filter *.parquet).Count
  $va = @(Get-ChildItem "$procRoot\val"   -Filter *.parquet).Count
  $te = @(Get-ChildItem "$procRoot\test"  -Filter *.parquet).Count

  $os   = Get-CimInstance Win32_OperatingSystem
  $free = [math]::Round($os.FreePhysicalMemory/1MB, 2)

  $gpu = '-'
  $g = & nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>$null
  if ($LASTEXITCODE -eq 0 -and $g) { $gpu = ($g -join ' | ') }

  $newRep  = @(Get-ChildItem $repDir -Filter 'cleaning_report_*.json' |
               Where-Object { $_.LastWriteTime -gt $t0 }).Count
  $metrics = @(Get-ChildItem $runsDir -Recurse -Filter metrics.json |
               Where-Object { $_.FullName -notmatch '_stale' })

  Log ("prep={0} train={1} shards={2}/{3}/{4} freeGB={5} gpu={6} newCleanReports={7} metricsTotal={8}" -f
       $prep.Count, $train.Count, $tr, $va, $te, $free, $gpu, $newRep, $metrics.Count)

  if ($procs.Count -eq 0) {
    $idle++
    if ($idle -ge 2) { Log 'END no target python process in 2 consecutive checks'; break }
  } else { $idle = 0 }

  if (((Get-Date) - $t0).TotalHours -ge $MaxHours) { Log 'END max hours reached'; break }
  Start-Sleep -Seconds $IntervalSec
}
Log '=== WATCHDOG EXIT ==='
