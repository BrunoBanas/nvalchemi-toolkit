# GPU checks for the 2026-12-01/02 fixes

These are the CUDA tests for the code pushed since the last GPU run. It covers
`main` (`be37234`), `pr/mc-samplers` (`63e98ce`, NVIDIA/nvalchemi-toolkit#270)
and `pr/hybrid-mcmd` (`ceb0abe`). The MoLE PR was already tested on an A100.

## Run

From a clone of `BrunoBanas/nvalchemi-toolkit` that has this `gpu_tests/`
directory (branch `claude/eloquent-pasteur-emxz2v`):

```bash
sbatch -A <account> gpu_tests/perlmutter.sbatch
```

Or, on an interactive node with 2 GPUs:

```bash
bash gpu_tests/run_gpu_tests.sh core uma example multigpu
```

The script checks out each commit in its own worktree under `WORK`, builds
its environments with `uv` (`--extra cu12`, plus a separate `uma-cu12` env),
and writes one log per stage and a `summary.txt`. It never commits or pushes.
UMA stages need access to the gated checkpoints: set `HF_TOKEN`, or set
`HF_HUB_OFFLINE=1` with a warm `HF_HOME`.

## Stages and what each must show

| Stage | Where | What it checks | Pass criteria |
| --- | --- | --- | --- |
| `core` | `main`, `mc`, `hybrid` | MC/hybrid/scheduling/dynamics/hooks suites with `--slow`, including the CUDA-only tests that skip or fail on CPU: MC steps make no device-to-host sync (`test/mc/test_common.py`), the `FusedStage` stream tests and default-CUDA test (`test/dynamics/test_single_loop.py`), and device placement (`test/dynamics/test_pipeline_stage.py::TestDevicePlacement`) | 0 failed on each target. The sync checks must run, not skip (`-rs` lists skips). |
| `uma` | `main` | `test_uma.py --slow` (turbo/compile on CUDA, checkpoint equivalence, the MoLE `TestMoLEDGLExtension` when `fairchem_cpp` is installed), UMA equivalence and NVE stability, and the CUDA hybrid SGC-NPT smoke test on the campaign checkpoint | 0 failed. The smoke test must run. `TestMoLEDGLExtension` may skip without `fairchem_cpp`. |
| `example` | `hybrid` | `examples/advanced/17_uma_hybrid_sgc_npt.py`, which now starts with hooked zero-step MD and runs on the caller's stream | Exit 0. The log ends without a traceback. |
| `multigpu` | `main` | UMA domain decomposition on 2 GPUs with `uma-s-1p2`, a UMA 1.2 checkpoint with charge/spin-balanced channels. This exercises the ported owned-only channel-balance fix. | 0 failed. |

## What changed since the last GPU run

- **MC momentum conservation:** swapped atoms trade velocities with their
  species. A transmuted atom is rescaled by `sqrt(m_old/m_new)` and the
  system's momentum change is removed uniformly. Covered by CPU tests; the
  `core` stage re-runs them on CUDA.
- **MC restart state:** per-graph masses, `Kawasaki.refresh_energy`, and the
  dropped baseline on restore.
- **`FusedStage`:** re-priming of graphs that leave MC after a rejected trial;
  on `main` it is adapted to the older `reprime_on_entry` API.
- **`HybridMCMD`:** hooked zero-step MD, and no private CUDA stream.
- **UMA:** MoLE override checks, and owned-only charge/spin balance under
  domain decomposition.

## Report back

- `summary.txt` and `gpus.txt`.
- For any failure, the failing test names and their assertion output from the
  stage log.
- Whether the sync checks in `test/mc/test_common.py` ran or were skipped.

## Example 17 (NVIDIA/nvalchemi-toolkit#272)

`run_example17_gpu.sh` checks the new generic example 17 on #272's head
(`5ac2776`). It runs the example twice on one GPU in a worktree pinned to that
commit:

- once with `NVALCHEMI_UMA_MOE_LAYER_TYPE=dgl`, which uses the `fairchem_cpp`
  `segment_mm` layers and turns a missing extension into an error;
- once with `NVALCHEMI_UMA_MOE_LAYER_TYPE=pytorch`, fairchem's loop, as the
  baseline.

It then writes `summary.txt` with the per-block speed-up. `uv sync` removes
`fairchem_cpp`, so the script installs it from `FAIRCHEM_CPP` (a built wheel or
source directory from fairchem's `fairchem_cpp` branch) after every sync.

```bash
FAIRCHEM_CPP=/path/to/fairchem_cpp.whl sbatch -A <account> gpu_tests/example17.sbatch
```

| Check | Pass criteria |
| --- | --- |
| Both runs complete | `exit=0` for `dgl` and `pytorch`; no traceback in either log. |
| Extension in use | The `dgl` run prints `UMA mixture-of-experts layers: dgl` with `MOLEDGL` layers (24 `MOLEDGL` and 3 `MOLE` on `uma-s-1p2`). The `pytorch` run prints `pytorch`. |
| Batch width is measured | Each run prints one `width N: ... walker-blocks/s, ... GiB` line per candidate width (1, 2, 4, 8; `oom` is allowed for the largest), then `Batch width: N`. |
| Speed-up | `dgl` is faster per block than `pytorch`. The MoLE PR measured 1.28x (one walker) to 1.53x (four walkers) for 500-atom Au-Pt SGC-NPT; the example's 108-atom cells may show less. Report the number either way. |
| Physics sanity | In each run, the `x_Ni` column does not fall as `mu_B - mu_A` rises (allow noise of a few hundredths). The chemical potentials are illustrative, so walkers at the ends may sit near a pure phase. |

Report back `summary.txt`, `gpus.txt`, and the full log of any run that fails.
