- **Simulation scheduling** (`nvalchemi.scheduling`):
  - `SimulationBatchPlanner` profiles a workload at candidate batch widths
    (CUDA memory, throughput), recommends a width, extrapolates to GPUs of
    different memory, and packs runs into per-GPU waves.
  - `CampaignSpec` / `RunSpec` / `CampaignScheduler` / `FinalStateStore`:
    dependency-ordered, restartable campaigns of state points (cooling ladders,
    chemical-potential scans); compatible ready runs batch together across
    temperatures, pressures and chemical potentials.
- `examples/advanced/17_uma_hybrid_sgc_npt.py`: Au-Pt SGC-NPT with UMA.
