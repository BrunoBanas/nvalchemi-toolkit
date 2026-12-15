## Batch planning and campaigns

`nvalchemi.scheduling` sizes and orders many independent simulations.

`SimulationBatchPlanner.profile` runs a workload at candidate batch widths and
records CUDA reserved memory and throughput; `recommend_width` returns the
smallest width near peak throughput that keeps memory headroom, and
`assign_runs` packs a campaign into per-GPU queues of serial waves:

```python
import torch

from nvalchemi.scheduling import SimulationBatchPlanner

planner = SimulationBatchPlanner(memory_fraction=0.85, throughput_fraction=0.95)
measurements = planner.profile(
    workload_factory=make_workload,  # (width, device) -> (runner, batch)
    widths=[1, 2, 4, 8, 16],
    device="cuda:0",
)
width = planner.recommend_width(
    measurements,
    total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
)
assignments = planner.assign_runs(total_runs=100, batch_width=width, gpu_ids=[0, 1])
```

The runner only needs `run(batch, n_blocks=...)`, so it can wrap MC, MD, an
optimizer or `HybridMCMD`. `infer_memory_model` and `estimate_width`
extrapolate a profile to a GPU with different memory; use the estimate only to
choose widths for a short profile on that GPU. For heterogeneous system sizes,
pass calibrated `max_atoms` / `max_edges` budgets to `SizeAwareSampler`.

`CampaignSpec` describes state points as `RunSpec` nodes. A run's `parent_id`
seeds it from the parent's final state (serial continuation, e.g. cooling);
`depends_on` adds barriers without passing state. `CampaignScheduler` exposes
only runs whose dependencies have a final state in its `FinalStateStore`, and
batches compatible ready runs even when their temperatures, pressures,
chemical potentials or sizes differ:

```python
from nvalchemi.scheduling import CampaignScheduler, CampaignSpec, FinalStateStore, RunSpec

reference = [
    RunSpec(run_id=f"mu_{dmu:.2f}", temperature_k=3000.0,
            pressure_ev_per_a3=6.324e-7, species=(79, 78),
            chemical_potentials_ev={79: 0.0, 78: dmu})
    for dmu in (-0.1, 0.1)
]
campaign = CampaignSpec.cooling_from_reference(
    reference, temperatures_k=[3000.0, 2800.0, 2600.0]
)
scheduler = CampaignScheduler(campaign, FinalStateStore("states/"))
for runs in scheduler.ready_batches(max_batch_size=width):
    ...  # build one batch, seeding each run from scheduler.parent_state(run)
    # then scheduler.complete(run.run_id, final_atomic_data) per run
```

`FinalStateStore` writes each final `AtomicData` atomically, and a restarted
scheduler rebuilds completion from the files on disk, so a campaign resumes
where it stopped. `SGC` accepts one chemical potential per graph and `NPT` one
temperature and pressure per graph, so a ready batch mixing state points runs
as one simulation.

