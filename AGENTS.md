# AGENTS.md - NVIDIA ALCHEMI Toolkit

Guidelines for AI coding agents operating in this repository.

## Project Overview

`nvalchemi-toolkit` provides the `nvalchemi` Python package: a GPU-first
framework for AI atomic simulation workflows. It covers graph-structured atomic
data, model wrappers for machine-learned interatomic potentials, batched
dynamics, hooks/reporting, and training/finetuning workflows.

- Python support: `>=3.11,<3.14`; CI and setup examples use Python 3.12.
- Package manager: `uv`; build backend: `hatchling`.
- Core dependencies: PyTorch, Pydantic v2, jaxtyping, TensorDict, Zarr, Rich,
  PhysicsNeMo, and `nvalchemi-toolkit-ops`.
- The project is in public beta. Public PRs may not be accepted immediately, but
  bug reports, feature requests, and scoped implementation discussions are welcome.

## Repository Practices

- Commits need DCO sign-off and Conventional Commits-style messages:
  `git commit -s -m "fix: describe change"`. Pre-commit hooks are required;
  PRs that skip them are not expected to be reviewed. See `CONTRIBUTING.md`
  for DCO details, hook setup, and CI stages.
- The PR template expects a short description, testing notes, changelog updates,
  docstring/docs updates where applicable, and the relevant type-of-change box.
- Keep work tightly scoped; read `docs/userguide/about/` before broad changes.

## CUDA And Environment Setup

First check CUDA availability:

```bash
nvidia-smi
```

- If `nvidia-smi` is missing or reports no usable device, use default `uv`
  commands without CUDA extras where possible.
- If it reports CUDA 12.x, pass `--extra cu12` to `uv` commands and
  `CUDA_EXTRA=cu12` to `make` targets.
- If it reports CUDA 13.x, `cu13` is the default Makefile extra; explicit
  commands can still use `--extra cu13` or `CUDA_EXTRA=cu13`.
- Do not use `uv sync --all-extras`: the CUDA variants and some model extras are
  mutually exclusive.

Common setup commands:

```bash
# Default development environment; Makefile currently defaults CUDA_EXTRA=cu13.
make install

# CUDA 12 development environment.
make install CUDA_EXTRA=cu12

# Add CUDA-aligned optional extras, for example MACE.
make install CUDA_EXTRA=cu12 OPTIONAL_EXTRAS=mace

# Direct uv equivalents.
uv sync --extra cu13
uv sync --extra cu12 --extra mace

# Include documentation dependencies when needed.
uv sync --extra cu13 --group docs
```

Optional extras include `aimnet`, `ase`, `cu12`, `cu13`, `mace`, `pymatgen`,
`tensorboard`, `uma`, `uma-cu12`, and `uma-cu13`. Use a standalone UMA CUDA
variant rather than combining `uma` with `cu12` or `cu13`; UMA also conflicts
with MACE and the default `build` group. Resolve it in its own environment, as
CI does with:

```bash
UV_PROJECT_ENVIRONMENT=.venv-uma-cu12 \
  uv sync --extra uma-cu12 --extra ase --no-group build
```

## Build, Lint, Test

Use Makefile targets when possible because they keep `uv run` aligned with the
selected CUDA extra.

```bash
make lint                         # whitespace, debug, ruff check/format
make lint-fix                     # ruff check/format auto-fix path
make format                       # ruff format plus ruff check --fix
make interrogate                  # docstring coverage
make license                      # SPDX/license header validation
make docs                         # build Sphinx docs
make build                        # build package artifacts
```

Testing uses `pytest-testmon` for affected-test selection. A `.testmondata`
database is populated by full runs and reused by fast selective runs.

```bash
make test                         # affected tests with testmon --testmon-nocollect
make test-all                     # all tests and rebuild testmon database
make pytest                       # all tests with coverage, no testmon
make testmon-coverage             # CI-style testmon plus coverage

# Narrow tests with Makefile pass-through.
make test PYTEST_ARGS="test/data/test_atomic_data.py"
make pytest PYTEST_ARGS="-k test_move_tensor test/"

# Direct uv commands must include the active CUDA extra.
uv run --extra cu13 pytest test/models/test_lj_model.py
uv run --extra cu12 pytest \
  test/data/test_data_mixin.py::TestMoveObjToDevice::test_move_tensor_to_device
```

Coverage: `pyproject.toml` sets `fail_under = 75`, but the local `make pytest`
and `make testmon-coverage` targets pass `--cov-fail-under=0` / `--fail-under=0`,
so local runs report coverage without enforcing the threshold; CI enforces it
separately. Interrogate docstring coverage requires 95%.

## Tooling And Style

- Ruff lint rules: `E`, `F`, `S`, `I`, and `PERF`; only import sorting (`I`) is
  marked auto-fixable in `pyproject.toml`.
- Ruff ignores: `E501`, `S311`, `F722`, and `F821`.
- Per-file ignores: `F401` in `__init__.py` and `docs/*.py`; `E402` and `S101`
  in `examples/*.py`; `S101` in `test/*.py`.
- Pre-commit also runs large-file checks, trailing-whitespace, end-of-file fixer,
  YAML checks, debug-statements, Ruff, interrogate, markdownlint with `MD024`
  disabled, and the local license hook.
- Every `.py` file must start with the exact SPDX header in
  `test/_license/header.txt`.
- New source files should use `from __future__ import annotations`.
- Keep imports ordered by Ruff/isort: standard library, third-party, local
  `nvalchemi`.
- Use `TYPE_CHECKING` for type-only imports and optional-heavy imports.
- Examples in the `examples` folder should follow `sphinx-gallery` style;
this implies no interactivity, and for distributed examples they should
be skippable with the `NVALCHEMI_SPHINX_BUILD` flag (see `docs/conf.py`)

## Coding Conventions

- All public functions and methods should be type annotated and documented with
  NumPy-style docstrings.
- Use jaxtyping and semantic aliases from `nvalchemi/_typing.py` for tensor shape
  and domain types.
- Use Pydantic v2 patterns: `Annotated[..., Field(description=...)]`,
  `@model_validator(mode="after")`, `ConfigDict`, and serializers where
  appropriate.
- Prefer `typing.Protocol` for structural interfaces and `TypeAlias` for named
  aliases.
- Keep errors precise: `ValueError`, `KeyError`, or `TypeError` for validation;
  `NotImplementedError` for abstract/unimplemented behavior; `RuntimeError` for
  internal consistency failures; `warnings.warn(..., UserWarning)` for capability
  mismatches.
- Guard optional integrations with `nvalchemi._optional.OptionalDependency` and
  raise `OptionalDependencyError` through that mechanism.
- Do not add private helper functions that only wrap a single obvious call unless
  the wrapper removes real complexity or matches an existing local pattern.
- Add short comments where they explain intent or non-obvious constraints; avoid
  comments that restate the code.

## Tests

- Test files mirror package areas under `test/`: `data`, `dynamics`, `hooks`,
  `models`, and `training`.
- Test classes use `Test*`; test methods use descriptive `test_*` names.
- Use `setup_method` for per-test class fixtures when local tests already follow
  that pattern.
- Use `unittest.mock.Mock`, `patch`, and `patch.object` for mocking.
- Mark slow tests with `@pytest.mark.slow`; deselect with `-m 'not slow'`.
- CLI tests use `@pytest.mark.cli`.
- `asyncio_mode = "auto"` is enabled.
- Prefer existing demo/test utilities such as `DemoModelWrapper`, `DemoDynamics`,
  and local `conftest.py` fixtures over bespoke scaffolding.
- CUDA-dependent tests guard with `torch.cuda.is_available()` (see
  `test/conftest.py`) and skip cleanly on CPU-only machines; the rest of the
  suite runs on CPU.
- Tests needing 2 GPUs must be marked with `@pytest.mark.multigpu`; the 2-GPU
  CI job selects on it. Gloo/CPU multi-rank tests are not `multigpu`.
- Add or update regression tests for behavior changes, especially model adapters,
  dynamics hooks, data serialization, training specs, and optional-dependency
  paths.

## Architecture Notes

- `nvalchemi/_typing.py`: central shape aliases and domain type aliases.
- `nvalchemi/_optional.py`: optional dependency registry and clean error path.
- `nvalchemi/_serialization.py`: tensor/model serialization helpers.
- `nvalchemi/data/`: `AtomicData`, `Batch`, data mixins, Zarr/level storage,
  datapipes, samplers, and transforms.
- `nvalchemi/models/`: `BaseModelMixin`, demo/LJ/DFTD3/Ewald/PME models,
  optional AIMNet2/MACE/UMA wrappers, neighbor filters, and composable pipelines.
- `nvalchemi/dynamics/`: base dynamics, demo dynamics, integrators, optimizers,
  sampler, sinks, hooks, and low-level ops; `dynamics/mep/` holds path
  interpolation, IDPP and batched NEB.
- `nvalchemi/hooks/`: shared hook protocol/registry/context plus reporting,
  periodic, neighbor-list, profiling, and timing hooks.
- `nvalchemi/mc/`: GPU-resident batched Monte Carlo on `BaseDynamics`
  (`BaseMonteCarlo`; `SGC`, `VCSGC`, `Kawasaki`, `NonlocalSwap`). One proposal
  per graph per step, sync-free acceptance, masses follow species.
- `nvalchemi/hybrid/`: `HybridMCMD`, alternating MC and MD blocks on one batch.
- `nvalchemi/scheduling/`: `SimulationBatchPlanner` (measured batch width, GPU
  waves).
- `nvalchemi/enhanced_sampling/`: bias potentials (metadynamics, ABF,
  umbrella), collective variables, replica exchange.
- `nvalchemi/csp/`, `nvalchemi/gen/`: crystal-structure prediction and
  generative-model drivers.
- `nvalchemi/training/`: CLI, strategy/spec validation, runtime, distributed
  helpers, finetuning, checkpoints, losses, optimizers, and training hooks.
- `nvalchemi/distributed/` (package): distributed utilities used by training
  and multi-stage workflows. The former runtime helpers (`DistributedManager`,
  `resolve_world_size`, `resolve_global_rank`, `collective_device`) now live in
  `nvalchemi/distributed/_runtime.py`, re-exported via
  `nvalchemi/distributed/__init__.py`.

Import from concrete modules when optional exports might pull unavailable extras.
For example, prefer `from nvalchemi.models.base import BaseModelMixin` in code
that should not import optional model backends.

## Setting Up a New Simulation

Compose existing pieces; do not copy-paste loops out of `benchmark/` scripts or examples.

1. **Structure**: `AtomicData.from_atoms(ase_atoms)` per system, then
   `Batch.from_data_list([...])`. Independent replicas or state points share one
   batch (one model call); per-graph `temperature` / `pressure` / chemical
   potentials are 1-D tensors of length `num_graphs`. Preallocate
   `batch.forces` (and `energy`, `stress` for NPT) before MD.
2. **Model**: a `BaseModelMixin` wrapper (`nvalchemi/models/`), e.g.
   `UMAWrapper.from_checkpoint(name, task_name=..., device=...,
   inference_settings=...)` or `MACEWrapper.from_checkpoint(...)`. Models with a
   `model_config.neighbor_config` (MACE, LJ, ...) need
   `NeighborListHook(model.model_config.neighbor_config,
   stage=DynamicsStage.BEFORE_COMPUTE)` on the stage; UMA builds its own graph
   and folds positions into the cell itself.
3. **Stage**: pick the class, then attach hooks (`nvalchemi/dynamics/hooks/`,
   `nvalchemi/hooks/`) for logging, snapshots, convergence, wrapping.

| Goal | Building blocks | Start from |
| --- | --- | --- |
| Relax geometry / cell | `FIRE2`, `LBFGS`, `*VariableCell`, `ConvergenceHook` | `examples/basic/02_*`, `06_*` |
| NVE / NVT / NPT MD | `NVE`, `NVTLangevin`, `NVTNoseHoover`, `NPT`, `initialize_velocities` | `examples/basic/04_*`, `05_*`, `examples/intermediate/03_*` |
| Many structures through stages | `FusedStage` (`a + b`), `SizeAwareSampler`, sinks | `examples/intermediate/01_*`, `04_*` |
| Fixed-composition MC | `Kawasaki` (neighbour swaps), `NonlocalSwap` | `docs/userguide/dynamics_simulations.md` "Monte Carlo" |
| Open-composition MC | `SGC` (Δμ), `VCSGC` (target c, inside gaps) | same |
| MC + MD (e.g. SGC-NPT) | `HybridMCMD(mc, md, mc_steps, md_steps, mc_energy_only=True)` | `examples/advanced/17_uma_hybrid_sgc_npt.py` |
| Batch width, multi-GPU waves | `SimulationBatchPlanner.profile` / `recommend_width` / `assign_runs` | `examples/advanced/17_uma_hybrid_sgc_npt.py` |
| Reaction paths | `nvalchemi.dynamics.mep` | `nvalchemi-mep` skill, `examples/advanced/11_*` |
| Biased / enhanced sampling | `nvalchemi.enhanced_sampling` | `examples/advanced/12_*`-`16_*` |
| New integrator or MC move | subclass `BaseDynamics` / `BaseMonteCarlo` | `nvalchemi-dynamics-implementation` skill |

Invariants that are easy to get wrong:

- `BaseDynamics.run()` evaluates forces before its first step, so never call
  `md.compute(batch)` right before `md.run(...)` (a wasted model call).
- Per-block observables in hybrid runs: `HybridMCMD.run(batch, n_blocks,
  on_block=fn)`; `fn(batch, block)` returning `True` stops early. Use
  `after_md_block` for between-block geometry work (e.g. cell relaxation with
  `md_steps=0`) and `before_md_block` to prepare a separate MD model. A custom
  loop must call `run_mc_block` / `run_md_block`, never `mc.run` / `md.run`.
- MC acceptance needs one energy per graph from one evaluation path:
  `mc_energy_only=True` (or `model.model_config.active_outputs = {"energy"}` for
  MC-only runs) lets `UMAWrapper` skip the forces/stress backward.
- UMA settings: never `merge_mole=True` when composition changes (SGC, VC-SGC)
  or batched walkers differ; compile only for long MD runs (see
  `docs/userguide/dynamics_simulations.md`, UMA settings for Monte Carlo).
- Exercise new code on CPU with `DemoModelWrapper` + `DemoDynamics` (see
  `test/hybrid/test_scheduler.py`) before spending GPU time.

## Benchmarks

`benchmark/distributed/` measures domain-decomposed inference and MD.
Research drivers and campaign workflows do not belong in this repository;
keep generated outputs out of git.

## Documentation

- User docs live in `docs/userguide/`; API docs live in `docs/modules/`; examples
  live in `examples/`.
- Project conventions, including virial/stress/pressure signs, are documented in
  `docs/userguide/about/conventions.md`.
- When docs, examples, or public APIs change, update related docs and consider
  `CHANGELOG.md` because the PR template asks for it.
- `CLAUDE.md` at the repo root only imports this file (`@AGENTS.md`); put
  agent guidance here, not there.

## Agent Skills

Agents working with `nvalchemi` read `skills/nvalchemi-toolkit/SKILL.md`
first; it scopes the request and routes to one note per kind of task.

### Maintaining the skill

The skill is one directory, `skills/nvalchemi-toolkit/`: `SKILL.md`, six
notes under `references/`, and the evaluation set under `evals/`. Follow
these rules when you edit it.

- Frontmatter: `name` equals the directory name; `description` states when
  the skill applies and when it does not; keep `license: Apache-2.0`.
- Keep `SKILL.md` and each note under 500 lines. `SKILL.md` holds only what
  applies to every request: scoping, the version check, routing, reuse, and
  workspace rules.
- Each note answers the same questions for its area: which docs page, API
  page, and example cover the task; which component fits which need; how
  the components connect; common mistakes; how to check the result.
- Link to the published docs and to examples on GitHub at a fixed ref, never
  to clone-relative paths. Link from `SKILL.md` to notes with relative paths.
  Name the installed source module for each API, because the wheel ships no
  docs or examples.
- Keep code short (about 15 lines) and only for patterns agents get wrong.
  Do not copy field tables, signatures, or full examples. Every import,
  class, and argument in a snippet must exist in the source tree; run it
  before you commit.
- Named scientific procedures appear only as choices a user can make.
- Never link to `evals/`, and never copy task names, scenarios, or expected
  answers from `evals/` or from held-back tasks into the skill text.
- If the docs miss something the skill needs, fix the docs too.
- Run `uv run pre-commit run markdownlint -a` (`make lint` does not run
  markdownlint) and check that the frontmatter parses as YAML.
