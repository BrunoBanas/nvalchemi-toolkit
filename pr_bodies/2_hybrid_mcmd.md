<!-- Title: feat(hybrid): add HybridMCMD for alternating Monte Carlo and MD, with batch planning -->
<!-- markdownlint-disable MD013-->
# ALCHEMI Toolkit Pull Request

## Description

Adds `nvalchemi.hybrid.HybridMCMD`, which alternates Monte Carlo and molecular-dynamics blocks on one batch of independent systems (for example semi-grand-canonical NPT). It works with any `nvalchemi.mc` sampler, any integrator and any model. It also adds `nvalchemi.scheduling.SimulationBatchPlanner`, which picks a batch width by profiling the real workload. The new example 17 shows the efficient way to run SGC-NPT with UMA.

**Depends on NVIDIA/nvalchemi-toolkit#270 (Monte Carlo samplers) and NVIDIA/nvalchemi-toolkit#271 (UMA `moe_layer_type`)**, which both sit on NVIDIA/nvalchemi-toolkit#217. This branch contains their commits, so until they merge the diff also shows them. Review only this PR's own commits: `HybridMCMD`, `nvalchemi.scheduling`, example 17, and the docs and tests for them. #270 and #271 are independent of each other and can be reviewed and merged in either order.

## Type of Change

- [ ] Bug fix (non-breaking change that fixes an issue)
- [x] New feature (non-breaking change that adds functionality)
- [ ] Breaking change (fix or feature that would cause existing functionality to not work as expected)
- [x] Performance improvement
- [x] Documentation update
- [ ] Refactoring (no functional changes)
- [ ] CI/CD or infrastructure change

## Related Issues

Depends on NVIDIA/nvalchemi-toolkit#270 and NVIDIA/nvalchemi-toolkit#271, both on NVIDIA/nvalchemi-toolkit#217.

## Changes Made

- `HybridMCMD(mc, md, mc_steps, md_steps, ...)`:
  - Runs a block of MC proposals, refreshes forces and stress for the accepted configuration, then runs MD from it.
  - `mc_energy_only=True` narrows `active_outputs` to `{"energy"}` for MC blocks (#217 then skips the backward pass) and restores the full outputs for MD.
  - MC and MD may use separate models of one potential. Each MC block then re-evaluates its baseline with the MC model, so acceptance never mixes evaluation paths.
  - `before_md_block` and `after_md_block` hooks; `run(on_block=...)` for per-block observables and early stopping; `md_steps=0` for MC-only blocks (for example a cell relaxation between rigid-lattice MC blocks).
  - Zero-step MD evaluations run MD's admission and compute hooks, so models with a neighbour-list hook work from a fresh batch. All work stays on the caller's CUDA stream.
  - Public `run_mc_block` and `run_md_block` for custom loops.
  - Velocities carry through: #270's samplers move velocities with the atoms and conserve each system's momentum, which matters here, where MD follows every MC block.
- `SimulationBatchPlanner` (`nvalchemi.scheduling`):
  - `profile` measures CUDA reserved memory and throughput at candidate widths for any runner with `run(batch, n_blocks=...)`.
  - `recommend_width` picks the smallest width near peak throughput that keeps memory headroom.
  - `infer_memory_model` and `estimate_width` extrapolate to other GPUs.
  - `assign_runs` packs runs into per-GPU serial waves.
- `examples/advanced/17_uma_hybrid_sgc_npt.py`: SGC-NPT on a generic binary alloy (Cu-Ni by default; species, crystal and thermodynamic state are inputs), set up for speed:
  - one shared UMA model with the unmerged `key=value` settings;
  - `moe_layer_type="auto"` for the `fairchem_cpp` `segment_mm` mixture-of-experts layers (#271);
  - energy-only MC;
  - one batch of walkers, each with its own chemical potential;
  - a profiled batch width, with walkers run in waves;
  - per-block observables kept on the device.
- Docs: "Hybrid MC-MD" and "Batch planning" sections in `docs/userguide/dynamics_simulations.md`; API pages `docs/modules/hybrid.rst` and `docs/modules/scheduling.rst`; CHANGELOG entries.
- Agent skill: hybrid bullet in `references/dynamics-optimization.md`; batch-width section and routing row for `nvalchemi.scheduling`.

## Testing

- [x] Unit tests pass on CPU: `test/hybrid test/scheduling test/mc --slow` gives 93 passed; the 4 skipped are CUDA-only sync checks. This includes a Lennard-Jones run from a fresh batch with neighbour-list hooks, and a check that `run` stays on the caller's stream.
- [x] Example 17 runs end to end on CPU with a stand-in model in place of UMA: walkers, per-walker chemical potentials, energy-only SGC with NPT, waves and on-device bookkeeping.
- [ ] Example 17 on a GPU with UMA and `fairchem_cpp`, including the profiled batch width.
- [x] Linting passes (pre-commit)
- [x] New tests added for new functionality meets coverage expectations?

## Checklist

- [x] I have read and understand the [Contributing Guidelines](../CONTRIBUTING.md)
- [x] I have updated the [CHANGELOG.md](../CHANGELOG.md)
- [x] I have performed a self-review of my code
- [x] I have added docstrings to new functions/classes
- [x] I have updated the documentation (if applicable)

## Additional Notes

Merging: #217 first, then #270 and #271 in either order, then this PR. With squash merges, update each open PR branch with `main` after each landing. The only conflicts that come up are duplicates of the code that just landed, where `main`'s copy of the file equals the landed PR's. Keep the branch side for those. A simulated run of both merge orders ends with `main` identical to this branch.

`FusedStage` (`mc + md`) is not a substitute for `HybridMCMD`. It runs MC and MD on different graphs, whereas alternating on the same graph needs a candidate-energy evaluation and an accepted-state force evaluation at different points in each block.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01HBtAWFoh4ViZnY6avLBFhg
