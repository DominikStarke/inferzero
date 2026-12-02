# Inkling 2's DSpark drafter (serverz --dspark FILE, zero/engine_dspark.h) for a model file, shared by zero-server.ps1
# and zero-launcher.ps1 (issue #119). serverz does not look for it itself, so the launchers do: unsloth publishes it as
# dspark-Inkling-2-Mini-Q8_0.gguf in the model's repository, but in another commit than the model, so in the Hugging
# Face cache it sits in another snapshot folder than the model file. Looked for, in this order:
#   1. next to the model, and in the folder above it (a model in a subfolder of a snapshot, e.g. Mainline_Support\);
#   2. every snapshot of the model's own Hugging Face repository;
#   3. the other repositories of the Hugging Face cache, a drafter whose name is the model's (dspark-Inkling-2-Mini-*
#      for Inkling-2-Mini-*.gguf: bartowski's file gets unsloth's drafter).
# Dot-sourced; Windows PowerShell 5.1 and PowerShell 7.
function Test-InklingArch([string]$arch) { return "$arch" -match '^inkling2' }
# the model family a drafter is for: dspark-Inkling-2-Mini-Q8_0.gguf -> Inkling-2-Mini
function Get-DSparkFamily([string]$name) {
  $s = [IO.Path]::GetFileNameWithoutExtension($name) -replace '^(?i)dspark-', ''
  return ($s -replace '(?i)-(UD-)?(I?Q\d.*|BF16.*|F16.*|F32.*|MXFP4.*|NVFP4.*)$', '')
}
function Get-DSparkHub {
  if ($env:HF_HUB_CACHE) { return $env:HF_HUB_CACHE }
  if ($env:HF_HOME) { return (Join-Path $env:HF_HOME "hub") }
  if ($env:USERPROFILE) { return (Join-Path $env:USERPROFILE ".cache\huggingface\hub") }
  return ""
}
# dspark-*.gguf files in a folder (with -Deep: in its subfolders too, two levels), by name
function Get-DSparkFiles([string]$dir, [switch]$Deep) {
  if (-not $dir -or -not (Test-Path -LiteralPath $dir -PathType Container)) { return @() }
  $f = $(if ($Deep) { Get-ChildItem -LiteralPath $dir -File -Recurse -Depth 2 -Filter "dspark-*.gguf" -ErrorAction SilentlyContinue }
         else { Get-ChildItem -LiteralPath $dir -File -Filter "dspark-*.gguf" -ErrorAction SilentlyContinue })
  return @($f | Sort-Object Name, FullName)
}
# the drafter's full path for a model file, or "" when none is found
function Find-DSpark([string]$modelPath, [string]$hub = "") {
  if (-not $modelPath -or -not (Test-Path -LiteralPath $modelPath -PathType Leaf)) { return "" }
  $full = [IO.Path]::GetFullPath($modelPath)
  $dir = Split-Path $full -Parent
  $name = Split-Path $full -Leaf
  # 1. next to the model, then the folder above
  foreach ($d in @($dir, (Split-Path $dir -Parent))) {
    $c = @(Get-DSparkFiles $d)
    if ($c.Count) { return $c[0].FullName }
  }
  # 2. the model's own repository: every snapshot (<hub>\models--org--name\snapshots\<commit>\...)
  $repo = ""
  if ($full -match '^(.*[\\/]models--[^\\/]+)[\\/]snapshots[\\/]') {
    $repo = $Matches[1]
    $c = @(Get-DSparkFiles (Join-Path $repo "snapshots") -Deep)
    if ($c.Count) { return $c[0].FullName }
    if (-not $hub) { $hub = Split-Path $repo -Parent }
  }
  # 3. the other repositories of the cache: a drafter for this model's family only
  if (-not $hub) { $hub = Get-DSparkHub }
  if (-not $hub -or -not (Test-Path -LiteralPath $hub -PathType Container)) { return "" }
  foreach ($r in @(Get-ChildItem -LiteralPath $hub -Directory -Filter "models--*" -ErrorAction SilentlyContinue | Sort-Object Name)) {
    if ($repo -and [IO.Path]::GetFullPath($r.FullName) -eq [IO.Path]::GetFullPath($repo)) { continue }
    foreach ($c in @(Get-DSparkFiles (Join-Path $r.FullName "snapshots") -Deep)) {
      $fam = Get-DSparkFamily $c.Name
      if ($fam -and $name.StartsWith($fam, [StringComparison]::OrdinalIgnoreCase)) { return $c.FullName }
    }
  }
  return ""
}
