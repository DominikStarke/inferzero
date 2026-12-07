#!/usr/bin/env bash
# bench/gemv_probe.ps1 is the same script for Windows; the two must stay the same: change both together.
# Is the single-token IQ3_S GEMV limited by reading the weights or by decoding them? (issue #12)
#
#   bash bench/gemv_probe.sh /path/to/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf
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
# Bash and the system's tools only (awk, grep): no Python.
set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUNZ="$ROOT/bin/runz"
if [ $# -lt 1 ]; then echo "usage: bash bench/gemv_probe.sh MODEL.gguf"; exit 1; fi
MODEL=$1
if [ ! -x "$RUNZ" ]; then echo "bin/runz not found"; exit 1; fi
if pgrep -x serverz >/dev/null 2>&1 || pgrep -x runz >/dev/null 2>&1; then
  echo "warning: a serverz / runz is running: stop it first (device-lost risk)" >&2
fi

# one row: its name, then NAME=VALUE pairs for env
run_row() {
  local name=$1
  shift
  local out
  out=$(env -u ARC_GV_PROBE -u ARC_GV_IQ3S -u ARC_GV_WORDS -u ARC_GV_SGNMASK "$@" \
    bash "$ROOT/bench/gpu_guard.sh" --timeout 1500 -- "$RUNZ" "$MODEL" --bench-pp 128 --n 32 --prof-gen 2>&1)
  # (step: the median of tg steps; gate_up: gate and up in one launch, where both have the same type; gate / up:
  #  the separate launches; us per launch = ms x 1000 / launches)
  printf '%s\n' "$out" | awk -v name="$name" '
    /tg steps: min [0-9.]+, median [0-9.]+/ {
      for (i = 1; i <= NF; i++) if ($i == "median") { v = $(i + 1); gsub(/[^0-9.]/, "", v); step = v }
    }
    $1 ~ /^gemm_(gate_up|gate|up|down)$/ && $3 == "ms" {
      k = substr($1, 6); n = $5; gsub(/[^0-9]/, "", n)
      if (n + 0 > 0) us[k] = $2 * 1000.0 / n
    }
    END {
      printf "%-8s %10s %10s %10s %10s %10s\n", name, fmt(step, 2), fmt(us["gate_up"], 1), fmt(us["gate"], 1),
        fmt(us["up"], 1), fmt(us["down"], 1)
    }
    function fmt(v, d) { return v == "" ? "" : sprintf("%." d "f", v) }'
}

printf '%-8s %10s %10s %10s %10s %10s\n' variant "step ms" "gate_up us" "gate us" "up us" "down us"
run_row normal
run_row words ARC_GV_WORDS=1
run_row masks ARC_GV_SGNMASK=1
run_row masks_v ARC_GV_SGNMASK=1 ARC_GV_IQ3S=1
run_row reads ARC_GV_PROBE=1
run_row decode ARC_GV_PROBE=2
echo
echo "gate / up read ~38 MB per launch on the 27B IQ3_S (17,408 x 5,120 x 3.44 bit): GB/s = 38.3e6 / (us * 1e3);"
echo "gate_up reads both: GB/s = 76.6e6 / (us * 1e3)."
echo "Paste this table in the issue."
