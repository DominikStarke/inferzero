# No static std::string copy-initialized from a ?: whose result is a temporary std::string (2026-12-07):
# MSVC 19.51.36256 leaves such a variable empty, at every optimization level, for a function-local static, a
# namespace-scope static, an inline variable and a thread_local alike, with = or { } and with auto. GCC gets it
# right, so only the Windows builds lost the value: ARC_GEMM_DEFS and ARC_WH_FT did nothing there. Not affected: a
# plain local, ( ) initialization, branches that are both const char* or both named strings. The form that works
# everywhere: an immediately invoked lambda, static const std::string s = [] { ...; return ...; }();
#   powershell -NoProfile -ExecutionPolicy Bypass -File tests\test_static_ternary.ps1
# Prints "test_static_ternary: all passed" or each place, and exits 1 then.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$files = @(git ls-files "*.h" "*.hpp" "*.cpp" 2>$null | ForEach-Object { $_.Trim() } | Where-Object { $_ -and $_ -notmatch '^third_party/' })
if (-not $files.Count) {
  $files = @(Get-ChildItem -Recurse -Include *.h, *.hpp, *.cpp | ForEach-Object { $_.FullName.Substring($root.Length + 1) } |
    Where-Object { $_ -notmatch '^third_party[\\/]' })
}
# the declaration up to its first ';' (lines joined), with a ?: in it and a std::string made in a branch
$decl = [regex]'(?s)\b(?:static|thread_local|inline)\s+(?:const\s+)?(?:std::string|auto)\s+\w+\s*(?:=|\{)([^;]*)'
$bad = @()
foreach ($f in $files) {
  $t = [IO.File]::ReadAllText((Join-Path $root $f))
  foreach ($m in $decl.Matches($t)) {
    $init = $m.Groups[1].Value
    if ($init -match '^\s*\[') { continue }  # (an immediately invoked lambda)
    if ($init -notmatch '\?') { continue }
    if ($init -notmatch 'std::string\s*[\(\{]|std::to_string|\+') { continue }
    $line = ($t.Substring(0, $m.Index) -split "`n").Count
    $bad += "${f}:${line}: " + (($m.Value -split "`n")[0]).Trim()
  }
}
if ($bad.Count) {
  foreach ($b in $bad) { Write-Output $b }
  Write-Output "test_static_ternary: $($bad.Count) problem(s): MSVC leaves these empty; use an immediately invoked lambda"
  exit 1
}
Write-Output "test_static_ternary: all passed"
