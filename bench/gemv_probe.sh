#!/usr/bin/env bash
# bench/gemv_probe.ps1 is the same script for Windows; the two must stay the same: change both together.
# Is the single-token IQ3_S GEMV limited by reading the weights or by decoding them? (issue #12)
#
#   bash bench/gemv_probe.sh /path/to/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
#   bash bench/gemv_probe.sh /path/to/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf --shapes
#
# Runs `runz <model> --bench-pp 128 --n 32 --prof-gen` once per row (each under bench/gpu_guard.sh) and prints GPU
# us per launch of the FFN's gate / up / down GEMVs:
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
# --shapes (2026-12-07, the B60's GEMV, #121): instead of the rows above, the GEMV's access-pattern switches, each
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
# threads that gives (bin/clinfo's EUs x 8 at 128 registers, x 4 at 256). A row whose switch this runz does not have
# (an older release) is skipped with a note. Then bin/membw_probe's GPU read rate with 1, 2, 4, 8 and 16 loads of 16
# bytes in flight per work-item (256 bytes to 4 KB a sub-group): the bytes in flight the card needs to reach its
# bandwidth. The first lines: the expected time, the GPU, its driver, the model and the release.
# Bash and the system's tools only (awk, grep): no Python.
set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUNZ="$ROOT/bin/runz"
if [ $# -lt 1 ]; then echo "usage: bash bench/gemv_probe.sh MODEL.gguf [--shapes]"; exit 1; fi
MODEL=$1
SHAPES=0
[ "${2:-}" = "--shapes" ] && SHAPES=1
if [ ! -x "$RUNZ" ]; then echo "bin/runz not found"; exit 1; fi
if pgrep -x serverz >/dev/null 2>&1 || pgrep -x runz >/dev/null 2>&1; then
  echo "warning: a serverz / runz is running: stop it first (device-lost risk)" >&2
fi

# the rows: name, register file, then NAME=VALUE pairs for env
ROWS=()
if [ $SHAPES -eq 0 ]; then
  ROWS=("normal|128|" "words|128|ARC_GV_WORDS=1" "masks|128|ARC_GV_SGNMASK=1" "masks_v|128|ARC_GV_SGNMASK=1 ARC_GV_IQ3S=1"
    "reads|128|ARC_GV_PROBE=1" "decode|128|ARC_GV_PROBE=2")
else
  ROWS=("normal|128|" "reads|128|ARC_GV_PROBE=1")
  for d in 2 4 8 16; do ROWS+=("deep$d|128|ARC_GEMV_DEEP=$d" "reads_d$d|128|ARC_GV_PROBE=1 ARC_GEMV_DEEP=$d"); done
  ROWS+=("pf|128|ARC_GEMV_PF=1 ARC_GEMV_DB=0" "grf256|256|ARC_GEMV_GRF=256" "reads_256|256|ARC_GV_PROBE=1 ARC_GEMV_GRF=256"
    "deep8_256|256|ARC_GEMV_DEEP=8 ARC_GEMV_GRF=256")
  for r in 1 2 8; do ROWS+=("rows$r|128|ARC_GVROWS=$r"); done
  ROWS+=("wave|128|ARC_GEMV_WAVE=1" "tile|128|ARC_IQ3S_TILE=1" "tile_pf|128|ARC_IQ3S_TILE=1 ARC_GEMV_PF=1 ARC_GEMV_DB=0")
  ROWS+=("gvdeep4|128|ARC_GV_DEEP=4" "gvdeep8|128|ARC_GV_DEEP=8" "gvdeep16|256|ARC_GV_DEEP=16"
    "wide1|128|ARC_GEMV_WIDE=1" "wide2|128|ARC_GEMV_WIDE=2" "wide2_gv8|128|ARC_GEMV_WIDE=2 ARC_GV_DEEP=8")
fi

# the header: the expected time first, then the GPU (bin/clinfo: the device with the most EUs, as a B-series card
# beside an iGPU), the model and the release (bin/PREBUILT.txt in a package; the git commit in a source folder)
echo "expected time: ~$(( ${#ROWS[@]} * 3 / 2 )) min (${#ROWS[@]} runs of runz, ~1.5 min each for a 27B; measured after the first)"
EUS=0 GPU="?" DRV="?"
if [ -x "$ROOT/bin/clinfo" ]; then
  read -r EUS GPU DRV < <("$ROOT/bin/clinfo" 2>/dev/null | awk '
    /^  device: / { n = substr($0, 11) }
    /^  version: .*\| driver / { d = $0; sub(/.*\| driver /, "", d) }
    /^  compute units \(EUs\): / { if ($4 + 0 > best) { best = $4 + 0; bn = n; bd = d } }
    END { gsub(/ /, "_", bn); printf "%d %s %s\n", best, (bn == "" ? "?" : bn), (bd == "" ? "?" : bd) }')
fi
REL="(not a package)"
[ -f "$ROOT/bin/PREBUILT.txt" ] && REL=$(head -1 "$ROOT/bin/PREBUILT.txt" | tr -d '\r')
COMMIT=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || true)
echo "gemv_probe$([ $SHAPES -eq 1 ] && echo " --shapes"): GPU ${GPU//_/ }, driver $DRV, $EUS EUs; model $(basename -- "$MODEL"); release $REL${COMMIT:+, commit $COMMIT}; $(date -u '+%Y-%m-%d %H:%M UTC')"

threads() {  # register file -> the GPU's threads (EUs x 8 at 128, x 4 at 256), or ? without clinfo
  if [ "$EUS" -gt 0 ]; then echo $(( $1 == 256 ? EUS * 4 : EUS * 8 )); else echo "?"; fi
}

run_row() {  # name, register file, the switches
  local name=$1 grf=$2 sw=$3 out v
  for v in $sw; do
    if ! grep -a -q "${v%%=*}" "$RUNZ"; then
      printf '%-10s %4s %7s  skipped: this runz has no %s (an older release)\n' "$name" "$grf" "$(threads "$grf")" "${v%%=*}"
      return
    fi
  done
  # (every switch a row may set is cleared first)
  # shellcheck disable=SC2086
  out=$(env -u ARC_GV_PROBE -u ARC_GV_IQ3S -u ARC_GV_WORDS -u ARC_GV_SGNMASK -u ARC_GEMV_DEEP -u ARC_GEMV_PF \
    -u ARC_GEMV_DB -u ARC_GEMV_GRF -u ARC_GVROWS -u ARC_GEMV_WAVE -u ARC_IQ3S_TILE -u ARC_GV_DEEP -u ARC_GEMV_WIDE $sw \
    bash "$ROOT/bench/gpu_guard.sh" --timeout 1500 -- "$RUNZ" "$MODEL" --bench-pp 128 --n 32 --prof-gen 2>&1)
  # (step: the median of tg steps; gate_up: gate and up in one launch, where both have the same type; gate / up:
  #  the separate launches; us per launch = ms x 1000 / launches)
  printf '%s\n' "$out" | awk -v name="$name" -v grf="$grf" -v thr="$(threads "$grf")" '
    /tg steps: min [0-9.]+, median [0-9.]+/ {
      for (i = 1; i <= NF; i++) if ($i == "median") { v = $(i + 1); gsub(/[^0-9.]/, "", v); step = v }
    }
    $1 ~ /^gemm_(gate_up|gate|up|down)$/ && $3 == "ms" {
      k = substr($1, 6); n = $5; gsub(/[^0-9]/, "", n)
      if (n + 0 > 0) us[k] = $2 * 1000.0 / n
    }
    END {
      printf "%-10s %4s %7s %10s %10s %10s %10s %10s\n", name, grf, thr, fmt(step, 2), fmt(us["gate_up"], 1),
        fmt(us["gate"], 1), fmt(us["up"], 1), fmt(us["down"], 1)
    }
    function fmt(v, d) { return v == "" ? "" : sprintf("%." d "f", v) }'
}

printf '%-10s %4s %7s %10s %10s %10s %10s %10s\n' variant grf threads "step ms" "gate_up us" "gate us" "up us" "down us"
first=1
for row in "${ROWS[@]}"; do
  IFS='|' read -r name grf sw <<< "$row"
  t0=$(date +%s)
  run_row "$name" "$grf" "$sw"
  if [ $first -eq 1 ]; then
    first=0
    s=$(( $(date +%s) - t0 ))
    echo "  (the first run took $s s: ~$(( (s * ${#ROWS[@]} + 59) / 60 )) min in all)"
  fi
done
if [ $SHAPES -eq 1 ]; then
  echo
  if [ -x "$ROOT/bin/membw_probe" ]; then
    echo "membw_probe, the GPU reading alone (1 GiB, 2 s a test), by 16-byte loads in flight per work-item:"
    for u in 1 2 4 8 16; do
      g=$("$ROOT/bin/membw_probe" --seconds 2 --threads 1 --unroll $u 2>&1 | awk '/^GPU alone/ { print $NF }')
      printf '  %2d loads (%5d bytes a sub-group): %s GB/s\n' "$u" $((u * 256)) "${g:-?}"
    done
  else
    echo "bin/membw_probe not found: the read-rate rows are skipped"
  fi
fi
echo
echo "gate / up read ~38 MB per launch on the 27B IQ3_S (17,408 x 5,120 x 3.44 bit): GB/s = 38.3e6 / (us * 1e3);"
echo "gate_up reads both: GB/s = 76.6e6 / (us * 1e3)."
echo "Paste this table in the issue."
