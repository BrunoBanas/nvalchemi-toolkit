#!/usr/bin/env bash
# Perlmutter job for gpu_tests/run_example17_gpu.sh: one A100, both MoLE layer types.
# Submit from the clone:
#   FAIRCHEM_CPP=/path/to/fairchem_cpp.whl sbatch -A <account> gpu_tests/example17.sbatch
# The two example runs take a few minutes each; -q debug (30 min) is usually enough.
#SBATCH --job-name=nvalchemi-example17
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=example17-%j.out

set -uo pipefail
export REPO=${REPO:-$SLURM_SUBMIT_DIR}
export WORK=${WORK:-$SCRATCH/nvalchemi-example17-$SLURM_JOB_ID}
export HF_HOME=${HF_HOME:-$SCRATCH/hf_home}   # shared UMA checkpoint cache
export UV_CACHE_DIR=${UV_CACHE_DIR:-$SCRATCH/uv_cache}

bash "$REPO/gpu_tests/run_example17_gpu.sh"
