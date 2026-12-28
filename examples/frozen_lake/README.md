# FrozenLake

## Figure example

| Script | Purpose |
| --- | --- |
| [plots.py](plots.py) | Recreate the seven [example figures](assets/plots/). |

## Configured experiments

[experiment.yaml](experiment.yaml) defines both policies, the six seeds and
the shared training and evaluation settings. With five learning rates, three
epsilons per policy and three optimistic beta values, the plan contains
5 × (3 + 3 × 3) × 6 = 360 runs. Use the preview to check the count after edits.
Run these commands from the repository root with Poetry installed.

```bash
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment.yaml --dry-run
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment.yaml --workers 6
PYTHONPATH=src poetry run python examples/frozen_lake/compare.py --config examples/frozen_lake/experiment.yaml
```

The preview lists all requested runs, including cached ones, without training
or writing results. The runner validates the full plan before starting.

### Parallel runs

`--workers 6` schedules up to six independent configuration and seed pairs
at a time. The default is 1. Each worker uses a single PyTorch thread for
CPU operations and renders figures in the background. Reduce the worker
count if memory is tight.

The terminal shows the number of completed runs and configurations, elapsed
wall time and an estimated time remaining (ETA). The estimate uses the average
rate of completed runs, including reused ones. It can fluctuate early in a
sweep or when the cost of each run changes.

Each active configuration shows its parameters, progress across seeds,
completed seed count and elapsed time since its first seed was scheduled.
The bar includes training frames from the latest evaluation checkpoints and
reserves 100% for when every seed has finished saving its outputs. Workers
only report at evaluation checkpoints. The parent refreshes once per second
during parallel training and prints a summary when each configuration finishes.
Redirected output gets a plain line per run with its folder path. Use
`--no-progress` for the original counter and paths without timing or live bars.

Each run saves its own history and updates the shared CSV under a file lock.
CSV row order can change between runs. Match rows by configuration ID, seed
and frame. Ctrl+C stops scheduling new work and lets active workers finish.
Repeat the command to reuse completed runs, even with a different worker count.
The comparison command remains a separate step.

### Python API

In Python, each manager represents one resolved configuration and seed.

```python
from uqrl.experiments import ExperimentManager

plan = ExperimentManager.plan("examples/frozen_lake/experiment.yaml")
folders = [run.run() for run in plan]
```

A single-run YAML still works with `ExperimentManager(path).run()`.
The local `runs/` directory is ignored by Git.

Relative output paths resolve from the configuration file. Each configuration
has a directory with one subdirectory per seed. Repeating the same request
reads the saved history. For older directories, [import existing runs](#import-existing-runs) first.

- `config.yaml` contains the effective settings.
- `metrics.csv` records greedy evaluation at frame zero, at each interval and
  after the final frame. Evaluation uses the same seeds across checkpoints.
- `history.pt` stores tensors indexed by checkpoint, including the Q-table
  and, when enabled, posterior concentrations. Load with
  `torch.load(folder / "history.pt", weights_only=True)`.
- `plots/` contains the learning curve and optional uncertainty figures.
- `media/` contains an independent final greedy episode, with initial and final
  images and a GIF when the environment can render Pillow images.

Change `environment.is_slippery` to study stochastic dynamics. Set
`uncertainty.transition` to [state, requested action, next state]. The learner
and estimator observe the same training transitions. Scalar probability tracks
the selected outcome, while the entropy components describe all possible
outcomes for the selected state and action. The estimator never sees the exact
reference used to compute plotting errors.

The `epsilon_greedy` policy reads Q only. The estimator receives the collected
transition after Q-learning and updates its posterior. The `optimistic` policy
reads both Q and the posterior before selecting an action.

With epsilon-greedy exploration, omit `uncertainty` to train without UQ.
Optimistic policies require the shared Dirichlet estimator.
Set `policy.bonus` to `count` (default) or `epistemic`. Set `policy.beta` to a
non-negative weight. Set `policy.epsilon` to choose uniformly at random with
that probability during training (default 0 for optimistic policies). Otherwise
the policy maximises Q plus the bonus. Each frame triggers
one Q update with the environment reward and one posterior update when enabled.
Greedy evaluation always uses Q alone.

With both `output.plots` and `output.gif` enabled, `plots/learning.gif` compares
greedy policies from the first and last checkpoints and up to four intermediate
changes in the set of best actions. These are fresh seeded replays, not recorded
training trajectories. The success curve uses all evaluation checkpoints.
Arrows mark the best actions and dots indicate a four-way tie. Long episodes
are sampled at up to 25 frames, including the first and last state.

## Run a grid of configurations

Edit [experiment.yaml](experiment.yaml) directly. Each scalar setting in the
numerical sections can be a single value or a list. A list of mappings offers
alternative complete sections, each with its own parameters. For example,
replace the following three fields and keep the rest of the supplied file.

```yaml
seed: [42, 197, 623, 158, 24, 740]
algorithm:
  name: tabular_q_learning
  learning_rate: [0.1, 0.5]
  gamma: 0.99
policy:
  - name: epsilon_greedy
    epsilon: 0.2
  - name: optimistic
    bonus: epistemic
    beta: 1.0
    epsilon: [0.0, 0.05, 0.2]
```

This requests 6 seeds × 2 learning rates × (1 separate + 3 optimistic settings)
= 48 runs. Each list inside a policy applies only to that entry. CLI overrides
`--seeds`, `--learning-rates` and `--epsilons` replace the corresponding values
across the entire plan for that invocation. Repeated combinations count once.

- `environment`, `algorithm`, `policy`, `training`, `evaluation` and `uncertainty` accept either a mapping or a list of mappings.
- `environment.desc` and `uncertainty.transition` each hold one structured value. To change maps or tracked transitions, list complete environment or uncertainty sections.
- The current runner supports `frozen_lake`, `tabular_q_learning`, `epsilon_greedy`, `optimistic` and optional Dirichlet estimation. Unsupported components and incompatible combinations fail validation.
- `name`, `output_dir` and `output` apply to the entire plan.

To keep several choices together, add a top-level `variants` list. Each entry
inherits the shared settings and replaces the complete sections it specifies.
The runner combines choices within an entry, then takes the union of the
entries. The shared settings alone do not add another run. For example, remove
the top-level `policy` block and add the following.

```yaml
variants:
  - policy: {name: epsilon_greedy, epsilon: 0.2}
    uncertainty: {enabled: false}
  - policy: {name: optimistic, bonus: epistemic, beta: 1.0, epsilon: [0, 0.1]}
```

The second entry inherits the enabled Dirichlet estimator from the shared YAML.
You can also override `seed` within a variant.

Each completed run contributes one row per evaluation to `results.csv` in the
shared `output_dir`. Use the same output directory for experiments you want to
compare. The default 50,000-frame budget gives 51 rows per seed. The key is
`(config_id, seed, frames)`. Columns include the approach, parameters, map,
evaluation schedule, run path relative to the output directory, individual
metrics and TV and KL errors for the selected state-action pair. Fields that
require a posterior are empty when UQ is disabled.

```text
runs/
├── results.csv
├── separate_lr0.5_eps0.2_<config_id>/seed_42/
│   ├── config.yaml, history.pt, metrics.csv
│   ├── plots/   (seven PNGs and learning.gif)
│   └── media/   (start.png, final.png and episode.gif)
├── uncertainty_aware_lr0.1_eps0.05_<config_id>/seed_42/
│   ├── config.yaml, history.pt, metrics.csv
│   ├── plots/
│   └── media/
└── comparison/<timestamp>/
    ├── metrics.csv, final_metrics.csv, summary.csv, pairwise.csv
    ├── comparison PNGs
    ├── separate/
    └── uncertainty_aware/
```

The ID covers the environment, algorithm, policy, training, evaluation and UQ
settings. You can edit epsilon, beta or the learning rate without renaming the
experiment. Changing only the YAML name or output switches reuses the saved
history and fills in missing requested figures. The saved YAML records the
original run. Use a fresh output directory to isolate a different code version.

## Compare saved results

```bash
PYTHONPATH=src poetry run python examples/frozen_lake/compare.py
PYTHONPATH=src poetry run python examples/frozen_lake/compare.py --seeds 42 197 623 158 24 740
```

[compare.py](compare.py) reads only `results.csv` by default. It never trains.
Use `--config examples/frozen_lake/experiment.yaml` to select the exact
configuration and seed pairs in the YAML. Missing planned runs are reported
before plotting. The comparison reads the YAML on disk, so CLI-only
training overrides are best inspected with the CSV filters below.
Use `--runs-dir PATH` for another output directory and `--config-ids ID1 ID2`
with full IDs from the CSV to restrict the selection. With no filters it uses
all stored configurations and seeds. Each report goes into a new timestamped
folder. Different maps, slip settings, episode limits, training budgets or
evaluation schedules get separate reports.

- `metrics.csv` contains the selected checkpoints. `final_metrics.csv` keeps the last one per configuration and seed.
- `summary.csv` gives the number of seeds, mean and sample standard deviation of each final metric per configuration. A single seed has no sample standard deviation.
- `pairwise.csv` lists both configurations' parameters and compares them using only their shared seeds. Each difference is the mean of A minus B at the last checkpoint. The scope is `between`, `separate` or `uncertainty_aware`. Missing overlap leaves the difference blank. The file appears when at least two configurations are available.
- Curves show means across available seeds with pointwise 95% bootstrap bands for multiple seeds. Box plots show final performance. Each approach with multiple configurations also gets its own plots when both approaches are present. UQ curves require a common tracked transition and UQ data.
- Success rates come from sampled greedy evaluation episodes. The historical learning-rate study below used an additional exact calculation.

### Import existing runs

Before running a new grid over older data, rebuild the index once.

```bash
PYTHONPATH=src poetry run python examples/frozen_lake/compare.py --reindex
```

This rebuilds `results.csv` from complete run folders under the selected root,
including legacy timestamped folders and nested sweeps, then produces a report.
It leaves the originals in place. Duplicate configuration/seed pairs count once,
preferring the current layout, then shallower folders and conventional seed names.
Use this option only where you have the original run files. It replaces the
table, so a detached CSV alone should be compared without this flag.

## Learning-rate sweep

[lr_sweep.md](lr_sweep.md) repeats the comparison with 20 seeds and five
learning rates. It evaluates every greedy policy exactly against the true
dynamics and explains why the result at `learning_rate: 0.5` does not
generalise.
