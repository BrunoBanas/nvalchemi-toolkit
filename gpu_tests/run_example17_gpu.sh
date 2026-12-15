#!/usr/bin/env bash
# GPU check of examples/advanced/17_uma_hybrid_sgc_npt.py on NVIDIA/nvalchemi-toolkit#272
# (see gpu_tests/README.md, "Example 17").
#
# Usage:  gpu_tests/run_example17_gpu.sh
#   Runs the example twice on one GPU in a worktree pinned to REF:
#     dgl      NVALCHEMI_UMA_MOE_LAYER_TYPE=dgl  (fairchem_cpp segment_mm; a missing
#              extension is an error, not a silent fallback)
#     pytorch  NVALCHEMI_UMA_MOE_LAYER_TYPE=pytorch (fairchem's loop, the baseline)
#   then compares their per-block times.
#
# Environment (all optional unless marked):
#   REPO             clone of BrunoBanas/nvalchemi-toolkit          (default: $PWD)
#   WORK             worktree, environment and logs                 (default: $REPO/../gpu-tests-ex17)
#   CUDA_EXTRA       cu12 on Perlmutter (A100, CUDA 12)             (default: cu12)
#   FAIRCHEM_CPP     REQUIRED: a built fairchem_cpp wheel or source dir, installed into the
#                    UMA env after `uv sync` (which removes it). Build it from fairchem's
#                    `fairchem_cpp` branch, as for the earlier MoLE GPU test.
#   HF_TOKEN / HF_HOME / HF_HUB_OFFLINE  for the gated UMA checkpoint (uma-s-1p2)
# Nothing is committed or pushed. Logs: <WORK>/logs/{gpus.txt,example17-*.log,summary.txt}

set -uo pipefail

REPO=${REPO:-$PWD}
WORK=${WORK:-$REPO/../gpu-tests-ex17}
CUDA_EXTRA=${CUDA_EXTRA:-cu12}
REF=${REF:-5ac2776}  # pr/hybrid-mcmd: trimmed #272 with the generic example 17
LOGS=$WORK/logs
mkdir -p "$LOGS"
: "${FAIRCHEM_CPP:?set FAIRCHEM_CPP to a built fairchem_cpp wheel or source directory}"

git -C "$REPO" fetch -q origin pr/hybrid-mcmd
dir=$WORK/wt-hybrid
[[ -d $dir ]] || git -C "$REPO" worktree add -q --detach "$dir" "$REF"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  | tee "$LOGS/gpus.txt"

venv=.venv-uma-$CUDA_EXTRA
(cd "$dir" && UV_PROJECT_ENVIRONMENT=$venv \
  uv sync -q --extra "uma-$CUDA_EXTRA" --extra ase --no-group build \
  && uv pip install -q --python "$venv/bin/python" "$FAIRCHEM_CPP") \
  >"$LOGS/env.log" 2>&1 || { echo "environment setup failed, see $LOGS/env.log"; exit 1; }
"$dir/$venv/bin/python" -c "import fairchem_cpp" 2>>"$LOGS/env.log" \
  || { echo "fairchem_cpp does not import in $venv, see $LOGS/env.log"; exit 1; }

run() {  # run <moe layer type>
  local log=$LOGS/example17-$1.log
  (cd "$dir" && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
    NVALCHEMI_UMA_MOE_LAYER_TYPE=$1 PYTHONUNBUFFERED=1 \
    "$venv/bin/python" examples/advanced/17_uma_hybrid_sgc_npt.py) >"$log" 2>&1
  echo $?
}

declare -A CODE=()
for kind in dgl pytorch; do
  echo "== example 17, moe layers: $kind"
  CODE[$kind]=$(run "$kind")
done

# Mean seconds per block over the waves the example prints ("wave N: ... X s per block").
per_block() {
  grep -oE '[0-9.]+ s per block' "$LOGS/example17-$1.log" \
    | awk '{s+=$1; n++} END {if (n) printf "%.3f", s/n; else print "n/a"}'
}

{
  echo "commit:   $REF"
  echo "gpu:      $(cat "$LOGS/gpus.txt")"
  for kind in dgl pytorch; do
    log=$LOGS/example17-$kind.log
    echo
    echo "[$kind] exit=${CODE[$kind]}  $(grep -m1 'mixture-of-experts layers' "$log")"
    echo "[$kind] $(grep -m1 '^Batch width' "$log")   mean $(per_block "$kind") s per block"
    grep -E '^width ' "$log" | sed "s/^/[$kind]   /"
    grep -A20 'mu_B - mu_A' "$log" | sed "s/^/[$kind]   /"
    grep -m3 -E 'Traceback|Error' "$log" | sed "s/^/[$kind] !! /"
  done
  d=$(per_block dgl); p=$(per_block pytorch)
  echo
  awk -v d="$d" -v p="$p" 'BEGIN { if (d+0 > 0 && p+0 > 0) printf "speed-up dgl vs pytorch: %.2fx per block\n", p/d; else print "speed-up: n/a" }'
} | tee "$LOGS/summary.txt"
