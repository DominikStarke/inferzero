# The switch registry's first step (docs/design-shared-gemm.md 6.0a point 2; the plan's section 6): one row for every
# ARC_* switch any program reads (src/arc_switches.h, scripts\gen-switch-list.ps1), with its kind and its fate, in
# scripts/switches.tsv. Run from the repository root:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gen-switch-registry.ps1          write the file
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\gen-switch-registry.ps1 -Check   exit 1 when the file
#     is not what this script writes now (a switch added or gone), or a switch has no kind (tests\test_switch_registry.ps1)
# Columns:
#   switch   the name
#   kind     what it touches, by the family rules below (the glossary's groups: prompt GEMMs, the wide-tile XMX GEMM,
#            generation GEMVs, H8, attention, DeltaNet, experts, the expert cache, memory, multi-GPU, drafting, the
#            encoders, a model's own path, the NPU, the host CPU, the server, the kernels' build, logs and profiles,
#            tests, the failsafe); a switch no rule matches is **none** and fails -Check: add a rule
#   steers   yes when it picks a GEMM, GEMV, expert or attention form (the shared layer's catalog takes those over)
#   lists    where it is listed today: user (scripts/options.tsv), best (scripts/best-setups.tsv), sweep
#            (bench/gpu_sweep.ps1 / .sh), kind (docs/xe2-tuning.md's defaults per GPU kind), docs (another doc or the
#            CHANGELOG), or none (named only in the code)
#   fate     what the migration does with it:
#            - "stays: a user option": in options.tsv; the launcher's rows come from the registry later (plan step 1)
#            - "stays: the failsafe", "stays hidden: test / log / profile": not a setting a user tunes
#            - "catalog + tuner": a form choice with a measured default per GPU kind; it becomes catalog entries and a
#              tuner setting, the switch an alias for a release, then retired with its routes.md row
#            - "decide in Phase 1": a form choice in no list; kept as a catalog entry, or retired with its route
#            - "registry row": an engine setting outside the GEMM layer (memory, splits, drafting, a model's path),
#              kept, with its row filled in step 0 of the plan (values, applies, exactness, effect per GPU kind)
#            - "decide: named nowhere": in no list and in no doc; checked before Phase 1 ends (keep or retire)
# Windows PowerShell 5.1 and PowerShell 7.
param([string]$Out = "scripts\switches.tsv", [switch]$Check)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$utf8 = New-Object Text.UTF8Encoding $false
$names = @(Select-String -Path src\arc_switches.h -Pattern '"(ARC_\w+)"' -Encoding UTF8 | ForEach-Object { $_.Matches[0].Groups[1].Value })

# where each name is listed today
function Get-Names([string[]]$files) {
  $h = @{}
  foreach ($f in $files) {
    if (-not (Test-Path $f)) { continue }
    foreach ($m in [regex]::Matches([IO.File]::ReadAllText((Resolve-Path $f).Path), 'ARC_[A-Z0-9_]+')) { $h[$m.Value] = $true }
  }
  return $h
}
$user = Get-Names @("scripts\options.tsv")
$best = Get-Names @("scripts\best-setups.tsv")
$sweep = Get-Names @("bench\gpu_sweep.ps1", "bench\gpu_sweep.sh")
$kindL = Get-Names @("docs\xe2-tuning.md")
$docs = Get-Names (@(Get-ChildItem docs -Filter *.md | ForEach-Object { $_.FullName }) + @("CHANGELOG.md", "USAGE.md", "README.md", "CONTRIBUTING.md"))

# kind rules, the first that matches: (name regex without ARC_, kind, steers)
$rules = @(
  @('^(GPU_WAIT_S|GPU_FAULT_TEST|IGNORE_HANG|WAIT_STATS|ZE_WATCH|ZE_SYNC_EACH|TP_HANG|TP_TIMEOUT|XBUILD_STALL_S)$', 'the failsafe', 'no'),
  @('^(SELFTEST_|SELF_CHECK|TEST_DRIVER|FAKE_OOM|FAIL_PASS|XBUILD_TEST_|XBUILD_STALL_TEST|TP_SIM|TP_LINKS_SIM|TP_OOM|SPEECH_OOM|DSP_ORACLE|DSP_CHECK|DSP_CMP|EXPERTS_CHECK|PACK_CHECK|XCHECK|XVERIFY|XBUILD_VERIFY|GV_PROBE|GEMM_XW_DIAG|H8_E2E|ATTN_XEMU|GDN_XEMU|MOE_RG_XEMU)', 'tests', 'no'),
  @('^(DBG_|DEBUG_|DUMP_|INK_DUMP|DSP_DUMP|PROF|LAUNCH_STATS|GEMM_PLAN|XTRACE|XHIST|LOG_|BENCH_RUNS|KL_|KLIST)', 'logs, profiles and the KL tools', 'no'),
  @('^(140T|GEMM_XW|X8_W|XMX_|NO_XMX|NO_SG8|ARDEFS|ARSG|ARG_CACHE)', 'the wide-tile XMX GEMM and the GPU kind', 'yes'),
  @('^(X16)', 'the f16 GEMM', 'yes'),
  @('^(H8)', 'H8 (rotated int8 prompt GEMMs)', 'yes'),
  @('^(GEMM_|IQ3S_TILE|RG_IMUL|W8_MINS|W8_RESIDENT|W8_PARTIAL_GB|WIDE_ROWS|TIGHT_SMALL|NO_GU_FLT|NO_QKV_FLT|NO_QZ_FLT|NO_QZAB16|GPREP_GRF|CT$|VCG|VGDEFS|VWGY)', 'the prompt GEMMs', 'yes'),
  @('^(GEMV|GV|HEAD_Q)', 'the generation GEMVs and the head', 'yes'),
  @('^(ATTN_|FA_|QWEN_DSPLIT|QWEN_DS_S|QWEN_PS)', 'attention', 'yes'),
  @('^(GDN_|CONV_GRF)', 'DeltaNet', 'yes'),
  @('^(MOE_|TP_RG_GU|G4_RG_GU|G4_RTILE|NVFP4_FOLD|XSPLIT|XALL|XCPU|XDEEP_MIN)', 'the experts', 'yes'),
  @('^(XCACHE_GB|XRAM_|XBUF|XBUILD_|XCOPY|XPF_MIN|XPLACE|XSTAGE|XTMP_DAYS|XWARM|XLIST_SYNC|ZERO_NO_STREAM)', 'the expert cache and its file', 'no'),
  @('^(TP_)', 'multi-GPU', 'no'),
  @('^(COPY_|DFL_|DSP_|MTP_|DIST_KEEP|SELFTEST_DRAFT)', 'drafting', 'no'),
  @('^(NPU)', 'the NPU', 'yes'),
  @('^(HOST_CPU|HOST_GEMV)', 'the host CPU', 'yes'),
  @('^(WH_GEMV|WH_Q2|WH_ARSG|WH_RB|WH_FT|VIT_F32|VIT_Q2|ASR_Q2|VIS_LM)', 'the encoders (vision, audio, speech)', 'yes'),
  @('^(AUDIO_|ASR_|WH_|VIT_|VIS_|MEDIA_|HF_RATE)', 'the encoders (vision, audio, speech)', 'no'),
  @('^(FN_|HC_|HCF_|QSA)', 'a model''s own path: Flash Next', 'yes'),
  @('^(G4_)', 'a model''s own path: Gemma 4', 'yes'),
  @('^(DS_)', 'a model''s own path: DeepSeek-V4.1', 'yes'),
  @('^(INK_)', 'a model''s own path: Inkling 2', 'yes'),
  @('^(Q3_)', 'a model''s own path: Qwen3', 'yes'),
  @('^(GPU_MEM_GB|HOST_KEEP_GB|HOST_WEIGHTS_GB|DRIVER_RESERVE_GB|KCACHE_GB|FIT_PARTS|SLOT_BYTES|PROMPT_WARM)', 'memory and the memory plan', 'no'),
  @('^(BATCH|NO_BATCH|ECOQOS)', 'command submission', 'no'),
  @('^(NO_KCACHE|VCVARS|ZE_KPROPS)', 'the kernels'' build and cache', 'no'),
  @('^(DATA_DIR|MODEL_DIRS|JSON_PREFIX|TOOL_CONSTRAINT)', 'the server and its files', 'no')
)
$rows = New-Object System.Collections.ArrayList
$none = 0
foreach ($n in ($names | Sort-Object)) {
  $s = $n.Substring(4)
  $hit = $null
  foreach ($r in $rules) { if ($s -match $r[0]) { $hit = $r; break } }
  $kind = $(if ($hit) { $hit[1] } else { "**none**" })
  $steers = $(if ($hit) { $hit[2] } else { "-" })
  if (-not $hit) { $none++ }
  $lists = @()
  if ($user.ContainsKey($n)) { $lists += "user" }
  if ($best.ContainsKey($n)) { $lists += "best" }
  if ($sweep.ContainsKey($n)) { $lists += "sweep" }
  if ($kindL.ContainsKey($n)) { $lists += "kind" }
  if (-not $lists.Count -and $docs.ContainsKey($n)) { $lists += "docs" }
  $ls = $(if ($lists.Count) { $lists -join "," } else { "none" })
  $fate = $(
    if ($kind -eq "the failsafe") { "stays: the failsafe" }
    elseif ($kind -eq "tests" -or $kind -like "logs*") { "stays hidden: test / log / profile" }
    elseif ($user.ContainsKey($n)) { "stays: a user option" }
    elseif ($steers -eq "yes" -and ($sweep.ContainsKey($n) -or $kindL.ContainsKey($n) -or $best.ContainsKey($n))) { "catalog + tuner" }
    elseif ($steers -eq "yes" -and $ls -ne "none") { "decide in Phase 1" }
    elseif ($ls -ne "none") { "registry row" }
    else { "decide: named nowhere" })
  [void]$rows.Add("$n`t$kind`t$steers`t$ls`t$fate")
}
$text = "# scripts/switches.tsv: every ARC_* switch with its kind and fate (written by scripts\gen-switch-registry.ps1; do not`n" +
        "# edit, run it again; its header says what each column means). The registry's first step (design 6.0a point 2).`n" +
        "switch`tkind`tsteers`tlists`tfate`n" + (($rows | ForEach-Object { $_ }) -join "`n") + "`n"
if ($Check) {
  $cur = $(if (Test-Path $Out) { [IO.File]::ReadAllText((Resolve-Path $Out).Path) } else { "" })
  if ($none) { Write-Host "gen-switch-registry: $none switch(es) with no kind: add a rule" }
  if ($cur -ne $text) { Write-Host "gen-switch-registry: $Out is not current: run scripts\gen-switch-registry.ps1"; exit 1 }
  if ($none) { exit 1 }
  Write-Host "gen-switch-registry: $Out is current ($($rows.Count) switches)"
  exit 0
}
[IO.File]::WriteAllText((Join-Path $root $Out), $text, $utf8)
$fates = $rows | ForEach-Object { ($_ -split "`t")[4] } | Group-Object | Sort-Object Count -Descending | ForEach-Object { "$($_.Count) $($_.Name)" }
Write-Host "gen-switch-registry: $($rows.Count) switches, $none with no kind; $($fates -join '; ')"
