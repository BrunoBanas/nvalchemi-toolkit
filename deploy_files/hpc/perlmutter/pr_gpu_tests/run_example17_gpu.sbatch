#!/bin/bash
# GPU check of the generic example 17 on the hybrid MC-MD PR (NVIDIA/nvalchemi-toolkit#272,
# pr/hybrid-mcmd) on one A100. Prepare first on a login node with prepare_example17.sh, then:
#
#   cd "$RUN_ROOT" && sbatch -A "$PM_ACCOUNT" $NVALCHEMI_DEPLOY_DIR/hpc/perlmutter/pr_gpu_tests/run_example17_gpu.sbatch
#
# Stages (logs, junit XML, example17.md and summary.md under $RUN_ROOT/pr_gpu_tests/example17_<jobid>/):
#   H1    --slow test/hybrid test/scheduling test/mc (standard env; CUDA sync checks, LJ hooks)
#   BUILD fairchem_cpp into the PR's UMA env
#   E17D  example 17 as shipped, NVALCHEMI_UMA_MOE_LAYER_TYPE=dgl (segment_mm; missing = error)
#   E17P  example 17 as shipped, NVALCHEMI_UMA_MOE_LAYER_TYPE=pytorch (fairchem's loop, baseline)
#   R17   example17_report.py: layers built, measured batch width, per-block times, dgl
#         speed-up, composition vs delta-mu -> example17.md (rc 1 on a failed check)
# Rerun a subset with STAGES="E17D E17P R17" (space-separated ids; the others are skipped).
#
#SBATCH --job-name=example17-gpu
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
: "${RUN_ROOT:?source hpc/perlmutter/env.sh in ~/.bashrc}"
: "${PSCRATCH:?}"
ROOT="${PR_TEST_ROOT:-$PSCRATCH/pr_gpu_tests}"
WT="$ROOT/wt/hybrid-mcmd"
STD="$WT/.venv/bin/python"
UMA="$WT/.venv-uma-cu12/bin/python"
HERE="${NVALCHEMI_DEPLOY_DIR:?}/hpc/perlmutter/pr_gpu_tests"
OUT="$RUN_ROOT/pr_gpu_tests/example17_${SLURM_JOB_ID:-manual}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/job.log") 2>&1

CACHE="$ROOT/cache/fairchem"   # isolated 2.22-branch cache: uma-s-1p2 (prepare_example17.sh)
GCC_MODULE="${GCC_MODULE:-gcc-native/13.2}"
CUDA_MODULE="${CUDA_MODULE:-cudatoolkit/12.9}"

# Production settings from env.sh must not leak into the tests.
unset NVALCHEMI_UMA_MOE_LAYER_TYPE NVALCHEMI_UMA_CHECKPOINT NVALCHEMI_UMA_CKPT PYTHONPATH VIRTUAL_ENV
export FAIRCHEM_CACHE_DIR="$CACHE" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR="$OUT/inductor_cache" TRITON_CACHE_DIR="$OUT/triton_cache"
module load "$GCC_MODULE"

echo "[job ${SLURM_JOB_ID:-}] $(hostname)  wt=$WT  out=$OUT"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv | tee "$OUT/gpu.txt"
cp "$ROOT/shas_example17.txt" "$OUT/shas.txt"; cat "$OUT/shas.txt"
printf 'id\tkind\trc\tseconds\tdescription\n' > "$OUT/stages.tsv"

# run_stage ID KIND GPUS TIMEOUT DESCRIPTION WORKDIR -- CMD...   (KIND: uma | mc | other)
run_stage() {
  local id=$1 kind=$2 gpus=$3 limit=$4 desc=$5 wd=$6; shift 7
  local t0=$SECONDS rc
  if [[ -n "${STAGES:-}" && " $STAGES " != *" $id "* ]]; then
    touch "$OUT/$id.done"; return 0
  fi
  echo "[$(date +%T)] start $id ($desc) on GPU $gpus"
  (cd "$wd" && CUDA_VISIBLE_DEVICES="$gpus" timeout --signal=TERM --kill-after=60 "$limit" "$@") \
    > "$OUT/$id.log" 2>&1
  rc=$?
  [[ $rc == 124 ]] && echo "[stage timeout after $limit]" >> "$OUT/$id.log"
  printf '%s\t%s\t%s\t%s\t%s\n' "$id" "$kind" "$rc" "$((SECONDS - t0))" "$desc" >> "$OUT/stages.tsv"
  echo "[$(date +%T)] end   $id rc=$rc ($((SECONDS - t0)) s)"
  touch "$OUT/$id.done"
}
# pytest_stage ID KIND GPUS TIMEOUT DESCRIPTION PYTHON [VAR=VALUE ...] -- PYTEST-ARGS...
pytest_stage() {
  local id=$1 kind=$2 gpus=$3 limit=$4 desc=$5 py=$6; shift 6
  local vars=()
  while [[ $# -gt 0 && $1 != -- ]]; do vars+=("$1"); shift; done
  shift
  run_stage "$id" "$kind" "$gpus" "$limit" "$desc" "$WT" -- \
    env ${vars[@]+"${vars[@]}"} "$py" -m pytest -p no:cacheprovider --timeout=2400 \
    --junitxml="$OUT/$id.xml" "$@"
}

echo "== versions"
for py in "$STD" "$UMA"; do
  CUDA_VISIBLE_DEVICES=0 "$py" -I - "$py" <<'PY'
import importlib.metadata as m, sys, torch
def v(p):
    try:
        return m.version(p)
    except m.PackageNotFoundError:
        return "-"
print(f"{sys.argv[1]}: torch {torch.__version__} cuda {torch.version.cuda} "
      f"available={torch.cuda.is_available()} fairchem-core {v('fairchem-core')} ops {v('nvalchemi-toolkit-ops')}")
PY
done 2>&1 | tee "$OUT/versions.txt"

build_fairchem_cpp() {  # runs inside run_stage: subshell, so the CUDA module stays local
  set -e
  type module >/dev/null 2>&1 || source "${LMOD_PKG:-/usr/share/lmod/lmod}/init/bash"
  module load "$CUDA_MODULE"
  export CC=gcc CXX=g++
  export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(which nvcc)")")}"
  nvcc --version | tail -1
  local tmaj nmaj
  tmaj=$("$UMA" -c "import torch; print(torch.version.cuda.split('.')[0])")
  nmaj=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
  [[ "$tmaj" == "$nmaj" ]] || { echo "nvcc CUDA $nmaj vs torch CUDA $tmaj"; return 3; }
  cd "$ROOT/fairchem_cpp_src/src/fairchem/fairchem_cpp"
  TORCH_CUDA_ARCH_LIST="8.0;9.0" USE_CUDA=1 MAX_JOBS=32 UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-$SLURM_JOB_ID" \
    "$HOME/.local/bin/uv" pip install --python "$UMA" --no-build-isolation --reinstall-package fairchem_cpp -e .
  "$UMA" - <<'PY'
import torch, fairchem_cpp
from fairchem.core.models.uma.nn import mole
print("fairchem_cpp", fairchem_cpp.__file__, "found =", mole.fairchem_cpp_found)
torch.manual_seed(0)
seglen = torch.tensor([37, 5, 120, 64], dtype=torch.int32)
A = torch.randn(int(seglen.sum()), 32, device="cuda")
B = torch.randn(len(seglen), 32, 48, device="cuda")
out = fairchem_cpp.ops.segment_mm(A, B, seglen)
ref = torch.cat([a @ b for a, b in zip(A.split(seglen.tolist()), B)])
err = (out - ref).abs().max().item()
print(f"segment_mm max abs err vs loop: {err:.3e}")
assert mole.fairchem_cpp_found and err < 1e-3
PY
}
export -f build_fairchem_cpp
export ROOT UMA CUDA_MODULE

EXAMPLE="$WT/examples/advanced/17_uma_hybrid_sgc_npt.py"

pytest_stage H1 mc 0 60m "PR #272 --slow test/hybrid test/scheduling test/mc (standard env)" "$STD" -- \
  --slow -rs test/hybrid test/scheduling test/mc
run_stage BUILD other 0 40m "build fairchem_cpp into the PR's UMA env" "$OUT" -- bash -c build_fairchem_cpp
mkdir -p "$OUT/E17D" "$OUT/E17P"
run_stage E17D uma 0 45m "example 17, MoLE layers dgl (fairchem_cpp segment_mm)" "$OUT/E17D" -- \
  env NVALCHEMI_UMA_MOE_LAYER_TYPE=dgl "$UMA" "$EXAMPLE"
run_stage E17P uma 0 45m "example 17, MoLE layers pytorch (fairchem's loop, baseline)" "$OUT/E17P" -- \
  env NVALCHEMI_UMA_MOE_LAYER_TYPE=pytorch "$UMA" "$EXAMPLE"
run_stage R17 other 0 5m "example 17 report: layers, batch width, dgl speed-up, x(delta-mu)" "$OUT" -- \
  "$UMA" -I "$HERE/example17_report.py" "$OUT"

echo "== summary"
"$UMA" -I "$HERE/summarize.py" "$OUT"
rm -rf "$OUT/inductor_cache" "$OUT/triton_cache"
echo "[job ${SLURM_JOB_ID:-}] done: $OUT/summary.md, $OUT/example17.md"
