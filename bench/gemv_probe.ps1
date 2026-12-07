# bench/gemv_probe.sh is the same script for Linux; the two must stay the same: change both together.
# Is the single-token IQ3_S GEMV limited by reading the weights or by decoding them? (issue #12)
#
#   .\bench\gemv_probe.ps1 -Model C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
#   .\bench\gemv_probe.ps1 -Model C:\hf\Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf -Shapes
#
# (each row's runz under bench\gpu_guard.ps1, as the .sh under bench/gpu_guard.sh)
# Runs `runz <model> --bench-pp 128 --n 32 --prof-gen` once per row and prints GPU us per launch of the FFN's gate /
# up / down GEMVs:
#   normal   the shipped gemv (local-window path; ARC_GV_IQ3S is not set)
#   words    ARC_GV_WORDS=1: the same gemv with IQ3_S's superblock read as 32-bit words (bit-identical; GPUs with
#            16-lane sub-groups only: Battlemage, Lunar / Panther Lake; elsewhere it is the normal row again)
#   masks    ARC_GV_SGNMASK=1: the codebook signs as byte masks from a local table, in gemv_v and in IQ3_S's gemv
#            (bit-identical; any GPU): the gate (IQ3_XXS), up and down (IQ3_S) columns all move
#   masks_v  ARC_GV_SGNMASK=1 ARC_GV_IQ3S=1: also IQ3_S (up / down) through gemv_v with the masks (bit-identical)
#   reads    ARC_GV_PROBE=1: same reads, no decode (the weights' bytes used as they are)
#   decode   ARC_GV_PROBE=2: full decode, but of the same two superblocks over and over (no streaming)
# The outputs of the probes are wrong on purpose (garbage tokens): only the times count.
# Reading: reads close to ~540 GB/s and normal at ~400 -> the decode is the limit (QUEUE steps 1 / 2 of issue #12);
# reads also at ~400 -> the access pattern is (step 3). decode ms per launch near the normal one -> ALU-bound.
# words / masks / masks_v below normal on a column -> fewer decode instructions pay on that matrix.
#
# -Shapes (2026-12-07, the B60's GEMV, #121): instead of the rows above, the GEMV's access-pattern switches, each
# once as it runs and once with ARC_GV_PROBE=1 (its reads alone), so one run shows which shape lifts the reads and
# whether the decode then keeps up:
#   normal / reads          as above
#   deepD / reads_dD        ARC_GEMV_DEEP=D (2, 4, 8, 16): D windows read ahead instead of one (gemv, IQ3_S up / down)
#   pf                      ARC_GEMV_PF=1 ARC_GEMV_DB=0: every row's reads of a step issued at once
#   grf256 / reads_256      ARC_GEMV_GRF=256: 256 registers a thread (half the threads, twice the registers)
#   deep8_256               the two together
#   rowsR                   ARC_GVROWS=R (1, 2, 8): rows per sub-group of gemv_v (the IQ3_XXS gate)
#   wave                    ARC_GEMV_WAVE=1: rows per sub-group by the GPU's thread count instead of by type
#   tile / tile_pf          ARC_IQ3S_TILE=1 (IQ3_S rows as planes, read straight into registers), and with the
#                           next pair read ahead (ARC_GEMV_PF=1)
#   gvdeepD                 ARC_GV_DEEP=D (4, 8, 16): gemv_v (the IQ3_XXS gate) reads D blocks ahead (16 builds with
#                           256 registers)
#   wide1 / wide2           ARC_GEMV_WIDE=1 / 2: gemv (IQ3_S up / down) reads a row's two steps in three wide block
#                           reads, every row's at once (2: the next two steps' too)
#   wide2_gv8               ARC_GEMV_WIDE=2 with ARC_GV_DEEP=8
# Every row but the reads* ones gives the same logits bit for bit. Each row says its register file and the GPU
# threads that gives (bin\clinfo's EUs x 8 at 128 registers, x 4 at 256). A row whose switch this runz does not have
# (an older release) is skipped with a note. Then bin\membw_probe's GPU read rate with 1, 2, 4, 8 and 16 loads of 16
# bytes in flight per work-item (256 bytes to 4 KB a sub-group): the bytes in flight the card needs to reach its
# bandwidth. The first lines: the expected time, the GPU, its driver, the model and the release.
param(
  [Parameter(Mandatory = $true)][string]$Model,
  [switch]$Shapes,
  [double]$PeakGBs = 0   # (not used; kept so older command lines still run)
)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
$runz = Join-Path $root "bin\runz.exe"
if (-not (Test-Path $runz)) { throw "bin\runz.exe not found" }
if (Get-Process serverz, runz -ErrorAction SilentlyContinue) { Write-Warning "a serverz / runz is running: stop it first (device-lost risk)" }
$inv = [Globalization.CultureInfo]::InvariantCulture
# (every switch a row may set, cleared before and after each row)
$names = @("ARC_GV_PROBE", "ARC_GV_IQ3S", "ARC_GV_WORDS", "ARC_GV_SGNMASK", "ARC_GEMV_DEEP", "ARC_GEMV_PF", "ARC_GEMV_DB",
  "ARC_GEMV_GRF", "ARC_GVROWS", "ARC_GEMV_WAVE", "ARC_IQ3S_TILE", "ARC_GV_DEEP", "ARC_GEMV_WIDE")

# the rows: name, register file, the switches ("NAME=VALUE NAME=VALUE")
if (-not $Shapes) {
  $rows = @("normal|128|", "words|128|ARC_GV_WORDS=1", "masks|128|ARC_GV_SGNMASK=1", "masks_v|128|ARC_GV_SGNMASK=1 ARC_GV_IQ3S=1",
    "reads|128|ARC_GV_PROBE=1", "decode|128|ARC_GV_PROBE=2")
} else {
  $rows = @("normal|128|", "reads|128|ARC_GV_PROBE=1")
  foreach ($d in 2, 4, 8, 16) { $rows += "deep$d|128|ARC_GEMV_DEEP=$d"; $rows += "reads_d$d|128|ARC_GV_PROBE=1 ARC_GEMV_DEEP=$d" }
  $rows += "pf|128|ARC_GEMV_PF=1 ARC_GEMV_DB=0", "grf256|256|ARC_GEMV_GRF=256", "reads_256|256|ARC_GV_PROBE=1 ARC_GEMV_GRF=256",
    "deep8_256|256|ARC_GEMV_DEEP=8 ARC_GEMV_GRF=256"
  foreach ($r in 1, 2, 8) { $rows += "rows$r|128|ARC_GVROWS=$r" }
  $rows += "wave|128|ARC_GEMV_WAVE=1", "tile|128|ARC_IQ3S_TILE=1", "tile_pf|128|ARC_IQ3S_TILE=1 ARC_GEMV_PF=1 ARC_GEMV_DB=0"
  $rows += "gvdeep4|128|ARC_GV_DEEP=4", "gvdeep8|128|ARC_GV_DEEP=8", "gvdeep16|256|ARC_GV_DEEP=16",
    "wide1|128|ARC_GEMV_WIDE=1", "wide2|128|ARC_GEMV_WIDE=2", "wide2_gv8|128|ARC_GEMV_WIDE=2 ARC_GV_DEEP=8"
}

# the header: the expected time first, then the GPU (bin\clinfo: the device with the most EUs, as a B-series card
# beside an iGPU), the model and the release (bin\PREBUILT.txt in a package; the git commit in a source folder)
Write-Host ("expected time: ~{0} min ({1} runs of runz, ~1.5 min each for a 27B; measured after the first)" -f [int][Math]::Floor($rows.Count * 3 / 2), $rows.Count)
$eus = 0; $gpu = "?"; $drv = "?"
$ci = Join-Path $root "bin\clinfo.exe"
if (Test-Path $ci) {
  $n = ""; $d = ""
  foreach ($l in (& $ci 2>$null)) {
    if ($l -match '^  device: (.*)$') { $n = $Matches[1] }
    elseif ($l -match '^  version: .*\| driver (.*)$') { $d = $Matches[1] }
    elseif ($l -match '^  compute units \(EUs\): (\d+)') {
      if ([int]$Matches[1] -gt $eus) { $eus = [int]$Matches[1]; $gpu = $n; $drv = $d }
    }
  }
}
$rel = "(not a package)"
$pb = Join-Path $root "bin\PREBUILT.txt"
if (Test-Path $pb) { $rel = (Get-Content $pb -Encoding UTF8 -TotalCount 1).Trim() }
$commit = ""
try { $commit = (& git -C $root rev-parse --short HEAD 2>$null) } catch { }
$cs = if ($commit) { ", commit $commit" } else { "" }
$sh = if ($Shapes) { " -Shapes" } else { "" }
Write-Host ("gemv_probe{0}: GPU {1}, driver {2}, {3} EUs; model {4}; release {5}{6}; {7}" -f $sh, $gpu, $drv, $eus,
  (Split-Path -Leaf $Model), $rel, $cs, (Get-Date).ToUniversalTime().ToString("yyyy-MM-dd HH:mm 'UTC'"))

function Get-Threads([string]$grf) {  # the register file -> the GPU's threads (EUs x 8 at 128, x 4 at 256)
  if ($eus -le 0) { return "?" }
  if ($grf -eq "256") { return [string]($eus * 4) } else { return [string]($eus * 8) }
}
$runzText = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($runz))

function Invoke-Row([string]$name, [string]$grf, [string]$sw) {
  $envs = @{}
  foreach ($v in ($sw -split ' ' | Where-Object { $_ })) {
    $k, $val = $v -split '=', 2
    if (-not $runzText.Contains($k)) {
      Write-Host ("{0,-10} {1,4} {2,7}  skipped: this runz has no {3} (an older release)" -f $name, $grf, (Get-Threads $grf), $k)
      return
    }
    $envs[$k] = $val
  }
  foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue }
  foreach ($e in $envs.GetEnumerator()) { Set-Item "Env:$($e.Key)" $e.Value }
  try {
    $o = & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "gpu_guard.ps1") -TimeoutS 1500 -- `
      $runz $Model --bench-pp 128 --n 32 --prof-gen 2>&1 | Out-String
  }
  finally { foreach ($n in $names) { Remove-Item "Env:$n" -ErrorAction SilentlyContinue } }
  # (step: the median of tg steps; gate_up: gate and up in one launch, where both have the same type; gate / up:
  #  the separate launches; us per launch = ms x 1000 / launches)
  $r = @{ step = ""; gate_up = ""; gate = ""; up = ""; down = "" }
  if ($o -match 'tg steps: min [\d.]+, median ([\d.]+)') { $r.step = [double]::Parse($Matches[1], $inv).ToString("F2", $inv) }
  foreach ($k in "gate_up", "gate", "up", "down") {
    if ($o -match "(?m)^\s*gemm_$k\s+([\d.]+) ms\s+[\d.]+%\s+\((\d+) launches\)") {
      $r[$k] = ([double]::Parse($Matches[1], $inv) / [double]$Matches[2] * 1000.0).ToString("F1", $inv)
    }
  }
  Write-Host ("{0,-10} {1,4} {2,7} {3,10} {4,10} {5,10} {6,10} {7,10}" -f $name, $grf, (Get-Threads $grf), $r.step, $r.gate_up,
    $r.gate, $r.up, $r.down)
}

Write-Host ("{0,-10} {1,4} {2,7} {3,10} {4,10} {5,10} {6,10} {7,10}" -f "variant", "grf", "threads", "step ms", "gate_up us",
  "gate us", "up us", "down us")
$first = $true
foreach ($row in $rows) {
  $name, $grf, $sw = $row -split '\|', 3
  $t0 = Get-Date
  Invoke-Row $name $grf $sw
  if ($first) {
    $first = $false
    $s = [int]((Get-Date) - $t0).TotalSeconds
    Write-Host ("  (the first run took {0} s: ~{1} min in all)" -f $s, [int][Math]::Floor(($s * $rows.Count + 59) / 60))
  }
}
if ($Shapes) {
  Write-Host ""
  $mb = Join-Path $root "bin\membw_probe.exe"
  if (Test-Path $mb) {
    Write-Host "membw_probe, the GPU reading alone (1 GiB, 2 s a test), by 16-byte loads in flight per work-item:"
    foreach ($u in 1, 2, 4, 8, 16) {
      $o = & $mb --seconds 2 --threads 1 --unroll $u 2>&1 | Out-String
      $g = if ($o -match '(?m)^GPU alone\s+-\s+([\d.]+)') { $Matches[1] } else { "?" }
      Write-Host ("  {0,2} loads ({1,5} bytes a sub-group): {2} GB/s" -f $u, ($u * 256), $g)
    }
  } else {
    Write-Host "bin\membw_probe.exe not found: the read-rate rows are skipped"
  }
}
Write-Host ""
Write-Host "gate / up read ~38 MB per launch on the 27B IQ3_S (17,408 x 5,120 x 3.44 bit): GB/s = 38.3e6 / (us * 1e3);"
Write-Host "gate_up reads both: GB/s = 76.6e6 / (us * 1e3)."
Write-Host "Paste this table in the issue."
