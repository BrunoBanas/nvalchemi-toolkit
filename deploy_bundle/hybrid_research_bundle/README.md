# Hybrid MC-MD research workflow: removed from NVIDIA/nvalchemi-toolkit#272

These files were trimmed from the hybrid MC-MD PR (`pr/hybrid-mcmd`, taken at
`ceb0abe`) because they encode one research workflow, not the general hybrid
method. Their natural home is the deploy repository, next to the drivers that
use them.

## Contents

| File | What it is | Origin in the toolkit |
| --- | --- | --- |
| `nvalchemi_scheduling/campaign.py` | `RunSpec`, `CampaignSpec` (`cooling_from_reference`, `delta_mu_scan_runs`, `delta_mu_scan_from_endpoints`), `CampaignScheduler`, `FinalStateStore`. These are dependency-ordered, restartable SGC state-point campaigns. `RunSpec` requires `chemical_potentials_ev` and defaults `method_key="hybrid_sgc_npt"`. | `nvalchemi/scheduling/campaign.py` |
| `tests/test_campaign.py` | Its tests (pytest; CPU only). | `test/scheduling/test_campaign.py` |
| `examples/17_uma_hybrid_sgc_npt_campaign.py` | The previous example 17: an Au-Pt UMA SGC-NPT campaign with a 3000 K reference, Δμ = ±0.1 eV scans, a cooling ladder, and a batch-width pre-run. | `examples/advanced/17_uma_hybrid_sgc_npt.py` |
| `docs/userguide_batch_planning_and_campaigns.md` | The user-guide section as it was. Its campaign half was removed from the PR; the batch-planning half stays there. | `docs/userguide/dynamics_simulations.md` |
| `docs/skill_note_batch_width_and_state_points.md` | The agent-skill text as it was, including the campaign bullet. | `skills/nvalchemi-toolkit/references/composition-and-extension.md` |
| `docs/scheduling.rst` | The API page as it was, with the campaign classes. | `docs/modules/scheduling.rst` |
| `docs/changelog_scheduling_entry.md` | The CHANGELOG entry as it was. | `CHANGELOG.md` |

`campaign.py` and `test_campaign.py` are byte-identical to the copies on the
fork's `main` (`ba12c2a`), which the Perlmutter drivers use today.

## What stays in the toolkit PR

- `HybridMCMD` with its tests and docs.
- `nvalchemi.scheduling.SimulationBatchPlanner` (`batching.py`): generic
  batch-width profiling and per-GPU waves.
- A new, generic example 17: a binary alloy with UMA, energy-only MC,
  `fairchem_cpp` MoLE layers, and a planned batch of walkers at several Δμ.

## Using it from the deploy repo

`campaign.py` needs only `torch` at import time; it imports
`nvalchemi.data.AtomicData` lazily, inside `FinalStateStore.load`. To use it:

1. Copy `nvalchemi_scheduling/campaign.py` into the deploy package, for
   example as `<pkg>/campaign.py`.
2. Change imports of the four classes in the drivers and tests from
   `from nvalchemi.scheduling import CampaignSpec, ...` to
   `from <pkg>.campaign import CampaignSpec, ...`.
   `SimulationBatchPlanner` keeps coming from `nvalchemi.scheduling`.

The drivers on `main` that import from `nvalchemi.scheduling` are in
`benchmark/hybrid_sgc_npt/` (`campaign_lib.py`, `run_campaign.py`,
`run_mu_ladder.py`, `run_phase_campaign.py`, `run_vcsgc_scan.py`,
`export_structures.py`, `submit_campaign.slurm`, `README.md`) and in
`benchmark/uma_efficiency/` (`benchmark_batched_pure_kawasaki.py`,
`benchmark_batched_pure_sgc.py`, `benchmark_hybrid_sgc_npt_single_point.py`,
`_run_diagnostics.py`). Nothing on `main` changes: it still ships
`nvalchemi.scheduling.campaign`, so the Perlmutter runs keep working until the
drivers move.
