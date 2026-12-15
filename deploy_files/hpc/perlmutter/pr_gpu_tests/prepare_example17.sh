#!/usr/bin/env bash
# Prepare the GPU check of example 17 on the hybrid MC-MD PR (NVIDIA/nvalchemi-toolkit#272,
# branch pr/hybrid-mcmd; companion of prepare.sh and prepare_main.sh). Run on a LOGIN node
# (git, uv installs and checkpoint downloads only, no compute), after sourcing
# hpc/perlmutter/env.sh:
#
#   bash $NVALCHEMI_DEPLOY_DIR/hpc/perlmutter/pr_gpu_tests/prepare_example17.sh
#
# then submit run_example17_gpu.sbatch (see its header). Re-running it moves the worktree
# to the current branch tip and re-syncs the environments.
#
# Under $PR_TEST_ROOT (default $PSCRATCH/pr_gpu_tests), shared with prepare.sh:
#   src/                           clone of BrunoBanas/nvalchemi-toolkit
#   wt/hybrid-mcmd/                detached worktree at origin/pr/hybrid-mcmd (shas_example17.txt)
#   wt/hybrid-mcmd/.venv           standard env (--extra $STD_EXTRA --extra ase): hybrid/MC suite
#   wt/hybrid-mcmd/.venv-uma-cu12  UMA env (--extra uma-cu12 --extra ase --no-group build),
#                                  plus fairchem_cpp's build deps (the job builds it)
#   fairchem_cpp_src/              upstream fairchem `fairchem_cpp` branch
#   cache/fairchem/                ISOLATED checkpoint cache of the fairchem-2.22 branches
#
# pr/hybrid-mcmd locks fairchem-core 2.22 (it sits on #217, #270 and #271). Example 17
# loads uma-s-1p2, which goes to the 2.22 branches' isolated cache, never to the shared
# $FAIRCHEM_CACHE_DIR (fairchem 2.22 pulls HF `main` unpinned). $PM_ENV, $TOOLKIT_DIR and
# $FAIRCHEM_CPP_SRC are never written.
set -euo pipefail
: "${PSCRATCH:?run on Perlmutter}"
: "${HF_HOME:?source hpc/perlmutter/env.sh first}"

ROOT="${PR_TEST_ROOT:-$PSCRATCH/pr_gpu_tests}"
REPO_URL="${PR_TEST_REPO:-https://github.com/BrunoBanas/nvalchemi-toolkit.git}"
BRANCH="${HYBRID_BRANCH:-pr/hybrid-mcmd}"
STD_EXTRA="${STD_EXTRA:-cu13}"   # driver 580 / CUDA 13.2
UMA_EXTRA="uma-cu12"             # fairchem_cpp needs nvcc 12.9 = newest cudatoolkit here
CACHE="$ROOT/cache/fairchem"
WT="$ROOT/wt/hybrid-mcmd"

export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PSCRATCH/cache/uv}"
export UV_PYTHON_PREFERENCE=only-managed
export UV_PYTHON=3.12
unset UV_PROJECT_ENVIRONMENT VIRTUAL_ENV PYTHONPATH

log() { echo "[prepare-example17 $(date +%T)] $*"; }
mkdir -p "$ROOT/wt" "$CACHE"

log "1. worktree $WT at origin/$BRANCH"
[[ -d "$ROOT/src/.git" ]] || git clone -q "$REPO_URL" "$ROOT/src"
git -C "$ROOT/src" fetch -q --prune origin
if [[ -e "$WT/.git" ]]; then
  git -C "$WT" checkout -q --detach "origin/$BRANCH"
else
  git -C "$ROOT/src" worktree add -q --detach "$WT" "origin/$BRANCH"
fi
printf '%-18s %-30s %s\n' hybrid-mcmd "$BRANCH" "$(git -C "$WT" log -1 --format='%h %cI %s')" \
  | tee "$ROOT/shas_example17.txt"
# Example 17 needs moe_layer_type (#271) and SimulationBatchPlanner; fail early on an old tip.
grep -q 'moe_layer_type=MOE_LAYER_TYPE' "$WT/examples/advanced/17_uma_hybrid_sgc_npt.py" \
  || { echo "origin/$BRANCH does not carry the generic example 17"; exit 1; }

log "2. environments (uv $(uv --version | cut -d' ' -f2), Python $UV_PYTHON)"
uv python install "$UV_PYTHON"
(cd "$WT" && UV_PROJECT_ENVIRONMENT="$WT/.venv" uv sync --frozen --extra "$STD_EXTRA" --extra ase)
(cd "$WT" && UV_PROJECT_ENVIRONMENT="$WT/.venv-$UMA_EXTRA" uv sync --frozen --extra "$UMA_EXTRA" --extra ase --no-group build)
# fairchem_cpp build deps (the build itself needs a GPU node: setup.py checks torch.cuda)
uv pip install -q --python "$WT/.venv-$UMA_EXTRA/bin/python" setuptools ninja

log "3. fairchem_cpp source (upstream, unpatched)"
if [[ ! -d "$ROOT/fairchem_cpp_src/src/fairchem/fairchem_cpp" ]]; then
  git clone -q --depth 1 --branch fairchem_cpp https://github.com/facebookresearch/fairchem.git "$ROOT/fairchem_cpp_src"
fi
git -C "$ROOT/fairchem_cpp_src" log -1 --format='fairchem_cpp %h %cI' | tee -a "$ROOT/shas_example17.txt"

log "4. checkpoint uma-s-1p2 (example 17) -> isolated cache $CACHE"
FAIRCHEM_CACHE_DIR="$CACHE" HF_HUB_OFFLINE=0 "$WT/.venv-$UMA_EXTRA/bin/python" -I - <<'PY'
from fairchem.core.calculate import pretrained_mlip as pm
print("uma-s-1p2", pm.pretrained_checkpoint_path_from_name("uma-s-1p2"))
for kind in ("atom_refs", "form_elem_refs"):
    pm.get_reference_energies("uma-s-1p2", kind)
PY
FAIRCHEM_CACHE_DIR="$CACHE" HF_HUB_OFFLINE=1 "$WT/.venv-$UMA_EXTRA/bin/python" -I -c \
  "from fairchem.core.calculate import pretrained_mlip as pm; pm.pretrained_checkpoint_path_from_name('uma-s-1p2'); print('offline resolution OK')"

log "5. versions"
for env in "$WT/.venv" "$WT/.venv-$UMA_EXTRA"; do
  "$env/bin/python" -I - "$env" <<'PY'
import importlib.metadata as m, sys
def v(p):
    try:
        return m.version(p)
    except m.PackageNotFoundError:
        return "-"
import torch
print(f"{sys.argv[1]}: python {sys.version.split()[0]}, torch {torch.__version__} (cuda {torch.version.cuda}), "
      f"fairchem-core {v('fairchem-core')}, ops {v('nvalchemi-toolkit-ops')}")
PY
done
log "done. Submit with:"
echo "  cd \"\$RUN_ROOT\" && sbatch -A \"\$PM_ACCOUNT\" \$NVALCHEMI_DEPLOY_DIR/hpc/perlmutter/pr_gpu_tests/run_example17_gpu.sbatch"
