#!/usr/bin/env bash
# GPU checks for the fixes pushed on 2026-12-01/02 (see gpu_tests/README.md).
#
# Usage:  gpu_tests/run_gpu_tests.sh [stage ...]
#   stages: core uma example multigpu   (default: all four)
#   core      1 GPU   main, pr/mc-samplers, pr/hybrid-mcmd: CUDA sync checks,
#                     FusedStage stream tests, device placement, MC/hybrid suites
#   uma       1 GPU   main: UMA tests incl. slow/CUDA ones and the hybrid smoke test
#   example   1 GPU   pr/hybrid-mcmd: examples/advanced/17_uma_hybrid_sgc_npt.py
#   multigpu  2 GPUs  main: UMA domain-decomposition tests on uma-s-1p2
#
# Environment (all optional):
#   REPO        clone of BrunoBanas/nvalchemi-toolkit        (default: $PWD)
#   WORK        where worktrees and logs go                  (default: $REPO/../gpu-tests)
#   CUDA_EXTRA  cu12 on Perlmutter (A100, CUDA 12)           (default: cu12)
#   HF_TOKEN / HF_HOME / HF_HUB_OFFLINE  for the gated UMA checkpoints
# Nothing is committed or pushed; each stage writes <WORK>/logs/<stage>-<target>.log.

set -uo pipefail

REPO=${REPO:-$PWD}
WORK=${WORK:-$REPO/../gpu-tests}
CUDA_EXTRA=${CUDA_EXTRA:-cu12}
LOGS=$WORK/logs
mkdir -p "$LOGS"

# Commits under test (fixed, so a later push does not change what is tested).
declare -A REF=(
  [main]=be37234        # port of the PR fixes + momentum conservation
  [mc]=63e98ce          # pr/mc-samplers (#270) with momentum conservation
  [hybrid]=ceb0abe      # pr/hybrid-mcmd with the MC fixes merged in
)

git -C "$REPO" fetch -q origin main pr/mc-samplers pr/hybrid-mcmd

worktree() {  # worktree <target> -> prints its path, created at REF[target]
  local dir=$WORK/wt-$1
  if [[ ! -d $dir ]]; then
    git -C "$REPO" worktree add -q --detach "$dir" "${REF[$1]}" >&2
  fi
  echo "$dir"
}

std_env() {  # std_env <dir>: standard CUDA env in <dir>/.venv
  (cd "$1" && uv sync -q --extra "$CUDA_EXTRA")
}

uma_env() {  # uma_env <dir>: separate UMA env in <dir>/.venv-uma-<extra>
  (cd "$1" && UV_PROJECT_ENVIRONMENT=.venv-uma-$CUDA_EXTRA \
    uv sync -q --extra "uma-$CUDA_EXTRA" --extra ase --no-group build)
}

declare -A RESULT=()
record() {  # record <name> <exit code> <log>
  local summary
  summary=$(grep -E "passed|failed|error" "$3" | tail -1)
  RESULT[$1]="exit=$2  ${summary:-see $3}"
}

stage_core() {
  local t dir paths
  for t in main mc hybrid; do
    dir=$(worktree "$t")
    std_env "$dir" || { RESULT[core-$t]="env setup failed"; continue; }
    paths=()
    for p in test/mc test/hybrid test/scheduling test/dynamics test/hooks; do
      [[ -d $dir/$p ]] && paths+=("$p")
    done
    (cd "$dir" && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
      uv run --no-sync --extra "$CUDA_EXTRA" pytest -p no:cacheprovider --slow -rs \
      "${paths[@]}") >"$LOGS/core-$t.log" 2>&1
    record "core-$t" $? "$LOGS/core-$t.log"
  done
}

stage_uma() {
  local dir log=$LOGS/uma-main.log
  dir=$(worktree main)
  uma_env "$dir" || { RESULT[uma-main]="env setup failed"; return; }
  (cd "$dir" && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
    UV_PROJECT_ENVIRONMENT=.venv-uma-$CUDA_EXTRA uv run --no-sync \
    pytest -p no:cacheprovider --slow -rs \
    test/models/test_uma.py test/models/test_uma_equivalence.py \
    test/models/test_uma_nve_stability.py test/hybrid/test_hybrid_sgc_npt_smoke.py) \
    >"$log" 2>&1
  record uma-main $? "$log"
}

stage_example() {
  local dir log=$LOGS/example-hybrid.log
  dir=$(worktree hybrid)
  uma_env "$dir" || { RESULT[example-hybrid]="env setup failed"; return; }
  (cd "$dir" && CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
    UV_PROJECT_ENVIRONMENT=.venv-uma-$CUDA_EXTRA uv run --no-sync \
    python examples/advanced/17_uma_hybrid_sgc_npt.py) >"$log" 2>&1
  local code=$?
  RESULT[example-hybrid]="exit=$code  (0 = ran to completion; see $log)"
}

stage_multigpu() {
  local dir log=$LOGS/multigpu-main.log
  dir=$(worktree main)
  uma_env "$dir" || { RESULT[multigpu-main]="env setup failed"; return; }
  (cd "$dir" && NVALCHEMI_FORCE_MULTIGPU=1 NVALCHEMI_UMA_CKPT=uma-s-1p2 \
    UV_PROJECT_ENVIRONMENT=.venv-uma-$CUDA_EXTRA uv run --no-sync \
    pytest -p no:cacheprovider -rs -m multigpu \
    test/distributed/model/test_uma_multigpu.py \
    test/distributed/model/test_uma_gp_partition_multigpu.py) >"$log" 2>&1
  record multigpu-main $? "$log"
}

stages=("$@")
[[ ${#stages[@]} -eq 0 ]] && stages=(core uma example multigpu)

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader \
  | tee "$LOGS/gpus.txt"
for s in "${stages[@]}"; do
  echo "== stage $s"
  "stage_$s"
done

echo
echo "== summary (logs in $LOGS)"
for k in "${!RESULT[@]}"; do
  printf '%-16s %s\n' "$k" "${RESULT[$k]}"
done | sort | tee "$LOGS/summary.txt"
