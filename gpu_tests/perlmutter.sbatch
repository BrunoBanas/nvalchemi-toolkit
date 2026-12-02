#!/usr/bin/env bash
# Perlmutter job for gpu_tests/run_gpu_tests.sh: one GPU node, 2 GPUs.
# Submit from the clone:   sbatch -A <account> gpu_tests/perlmutter.sbatch
# For a quick turnaround use -q debug (30 min limit; run fewer stages then).
#SBATCH --job-name=nvalchemi-gpu-tests
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=gpu-tests-%j.out

set -uo pipefail
export REPO=${REPO:-$SLURM_SUBMIT_DIR}
export WORK=${WORK:-$SCRATCH/nvalchemi-gpu-tests-$SLURM_JOB_ID}
export HF_HOME=${HF_HOME:-$SCRATCH/hf_home}   # shared UMA checkpoint cache
export UV_CACHE_DIR=${UV_CACHE_DIR:-$SCRATCH/uv_cache}

# 1-GPU stages use GPU 0; the multigpu stage sees both.
bash "$REPO/gpu_tests/run_gpu_tests.sh" core uma example multigpu
