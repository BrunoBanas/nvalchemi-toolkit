## Batch width and many state points

`nvalchemi.scheduling` is newer than 0.3.0. It sizes and orders many
independent runs on one or more GPUs; reuse it before writing a job loop.

- `SimulationBatchPlanner.profile(workload_factory, widths, device=device)`
  measures memory and throughput of the real workload; `recommend_width`
  picks a width and `assign_runs` spreads runs over GPUs in waves. Do not size
  a batch from a memory estimate alone.
- A `CampaignSpec` of `RunSpec` state points (`cooling_from_reference`,
  `delta_mu_scan_runs`) runs through `CampaignScheduler`: it releases ready
  runs in compatible batches, seeds children with `parent_state(run)`, and
  records each finished run with `complete(run_id, final_state)` in a
  `FinalStateStore`. A restarted scheduler resumes from the store.

