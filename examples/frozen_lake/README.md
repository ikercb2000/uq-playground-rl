# FrozenLake

## Figure example

| Script | Purpose |
| --- | --- |
| [plots.py](plots.py) | Recreate the seven [example figures](assets/plots/). |

## Configured experiments

[experiment.yaml](experiment.yaml) defines both policies, the six seeds and
the shared training and evaluation settings. With three learning rates, three
nonzero epsilons, an extra epsilon of zero for the epistemic policy and three
bonus weights, the plan contains 3 × (3 + 4 × 3) × 6 = 270 runs.
Use the preview to check the count after edits.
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

Each run saves its own history and updates both CSVs under a temporary lock.
The runner releases and removes its lock files automatically. Leave them in
place while jobs are active.
CSV row order can change between runs. Match rows by configuration ID, seed
and frame. Ctrl+C stops scheduling new work and lets active workers finish.
Repeat the command to reuse completed runs, even with a different worker count.
The comparison command remains a separate step.

### Python API

In Python, each manager represents one resolved configuration and seed.

```python
from uqrl.experiments import ExperimentManager
from uqrl.experiments.runner import run_plan

plan = ExperimentManager.plan("examples/frozen_lake/experiment.yaml")
folders = list(run_plan(plan))
```

A single-run YAML still works with `ExperimentManager(path).run()`.
The local `runs/` directory is ignored by Git.

Relative output paths resolve from the configuration file. Each configuration
has one folder, with no subfolder per seed. Only the files that differ between
seeds carry the seed in their name. Repeating the same request reads the saved
history. For older directories, [import existing runs](#import-existing-runs) first.

- `config.yaml` contains the effective settings, shared by every seed. It is
  written by the execution that owns the folder.
- Each configuration has one `metrics.csv` shared by all its seeds. The
  `seed` and `frames` columns identify each evaluation, including frame zero
  and the final frame. Existing seeds stay in the table when running a subset.
- `history-seed-<seed>.pt` stores tensors indexed by checkpoint, including the
  Q-table and, when enabled, posterior concentrations. `run()` returns its path.
  Load with `torch.load(path, weights_only=True)`.
- `output.gif` controls the optional greedy episode in `media-seed-<seed>/`.
  The runner ignores the retired `images` switch in older YAML files.

### Choose the plot scope

```yaml
output:
  plots: mean  # mean, per_seed, or false
  gif: false
  log_scale: [transition_tv, transition_kl, epistemic]
```

- `mean` writes one set of figures to `mean_plots/` after the last requested
  seed of each configuration finishes. The CLI and `run_plan` include cached
  runs and respect seed filters. A standalone `run()` covers just its own seed.
  The file `seeds.json` records the seed IDs and history modification times.
  Changing the selection replaces the mean figures for that configuration.
- `per_seed` (also `true` for older YAML files) writes figures under
  `plots-seed-<seed>/`. Each seed keeps its history in both modes. Switching
  modes leaves existing figures in place.
- `false` skips the figures. Repeating the command with another plot mode
  reuses complete histories without training.
- `log_scale` lists the comparison curves drawn on a logarithmic y-axis. Errors
  and uncertainty fall by orders of magnitude, so a linear axis flattens their
  later differences. It applies to the curves, the `by_learning_rate/` grids and
  the matching panel of `final_performance.png`. Choose from `success_rate`,
  `mean_return`, `mean_episode_length`, `visits`, `epistemic`, `transition_tv`
  and `transition_kl`. The default `[]` keeps every axis linear. It does not
  change the configuration ID, so editing it never retrains.

Mean plots align seeds by training frame. The success curve includes a 95%
bootstrap band for multiple seeds. Heatmaps, visit counts, entropy components
and transition errors average the individual measurements. Posterior densities
use an equally weighted mixture of the seeds' Beta distributions. The interval
shows the middle 95% of that mixture. Its horizontal axis uses mean visits.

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

With `output.plots: per_seed` and `output.gif: true`, `plots-seed-<seed>/learning.gif` compares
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

This requests 6 seeds × 2 learning rates × (1 ε-greedy + 3 optimistic settings)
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

Each execution of the experiment command gets its own folder in `output_dir`,
named by its start time (`YYYYMMDD-HHMMSS-microseconds`). The terminal prints it
first. Inside, `per_config/` holds one folder per configuration and
`comparison/` holds the report. Each completed run contributes one row per
evaluation to the execution's `results.csv`. The default 50,000-frame budget
gives 51 rows per seed. The key is `(config_id, seed, frames)`. Columns include
the approach, parameters, map, evaluation schedule, run path relative to the
execution folder, individual metrics and TV and KL errors for the selected
state-action pair. Two columns also summarise all nonterminal state-action pairs.
`pairs_100` counts those with at least 100 visits and `mean_transition_tv` averages
the TV distance between the posterior mean and the exact transition distribution.
Unvisited pairs contribute their prior. Fields that require a posterior are empty
when UQ is disabled.

A configuration and seed that an earlier execution in the same `output_dir`
already trained is not trained again. Its history is hard-linked into the new
`per_config/`, so it takes no extra space. Each execution is complete on its own,
and deleting one never breaks another. Figures and `config.yaml` are not
shared. The new execution writes them according to its own YAML.

```text
runs/
└── 20261228-153038-154327/            (one folder per execution)
    ├── results.csv
    ├── per_config/
    │   ├── epsilon_greedy_lr0.5_eps0.2_<config_id>/
    │   │   ├── config.yaml, metrics.csv
    │   │   ├── history-seed-42.pt, history-seed-197.pt, ...
    │   │   ├── mean_plots/   (mean mode)
    │   │   ├── plots-seed-42/   (per_seed mode)
    │   │   └── media-seed-42/episode.gif   (optional)
    │   └── uncertainty_aware_lr0.1_eps0.05_<config_id>/ ...
    └── comparison/
        ├── metrics.csv, final_metrics.csv, summary.csv, pairwise.csv, top_6.csv
        ├── comparison PNGs, <bonus>_vs_epsilon_greedy.png
        ├── coverage_error.png, epsilon_averaged.png, success_differences.png
        ├── pure_<bonus>_vs_epsilon_greedy.png   (bonus runs with epsilon 0)
        ├── by_lr_epsilon/lr_0.1_eps_0.05/   (+ final_difference.png)
        ├── by_learning_rate/lr_0.1/, <metric>.png grids
        ├── by_epsilon/eps_0.05/
        ├── epsilon_greedy/
        └── uncertainty_aware/
```

The ID covers the environment, algorithm, policy, training, evaluation and UQ
settings. You can edit epsilon, beta or the learning rate without renaming the
experiment. Changing only the YAML name or output switches reuses the saved
history and fills in missing requested figures. The saved YAML records the
original run. Use a fresh `output_dir` to isolate a different code version,
because a new execution reuses every matching earlier run.

## Compare saved results

```bash
PYTHONPATH=src poetry run python examples/frozen_lake/compare.py
PYTHONPATH=src poetry run python examples/frozen_lake/compare.py --seeds 42 197 623 158 24 740
```

[compare.py](compare.py) reports on the most recent execution in `output_dir`.
It reads only that execution's `results.csv` and never trains. Use
`--execution NAME` for an earlier one. The report replaces the execution's
`comparison/` folder, so rerunning the command regenerates it.
Log axes follow `output.log_scale`, read from `--config` when given and
otherwise from the execution's saved `config.yaml` files. `--log-scale
transition_tv epistemic` overrides both, and a bare `--log-scale` makes every
axis linear.
Use `--config examples/frozen_lake/experiment.yaml` to select the exact
configuration and seed pairs in the YAML. Missing planned runs are reported
before plotting. The comparison reads the YAML on disk, so CLI-only
training overrides are best inspected with the CSV filters below.
Use `--runs-dir PATH` for another output directory, or for one execution folder
directly, and `--config-ids ID1 ID2` with full IDs from the CSV to restrict the
selection. With no filters it uses every configuration and seed of the
execution. Different maps, slip settings, episode limits, training budgets or
evaluation schedules get separate `protocol_<i>/` reports.

- `metrics.csv` contains the selected checkpoints. `final_metrics.csv` keeps the last one per configuration and seed.
- `summary.csv` gives the number of seeds, mean and sample standard deviation of each final metric per configuration. A single seed has no sample standard deviation.
- `pairwise.csv` lists both configurations' parameters and compares them using only their shared seeds. Each difference is the mean of A minus B at the last checkpoint. The scope is `between`, `epsilon_greedy` or `uncertainty_aware`. Missing overlap leaves the difference blank. The file appears when at least two configurations are available.
- Curves show means across available seeds with pointwise 95% bootstrap bands for multiple seeds. Box plots show final performance. Each approach with multiple configurations also gets its own plots when both approaches are present. UQ curves require a common tracked transition and UQ data.
- Success rates come from sampled greedy evaluation episodes. The historical learning-rate study below used an additional exact calculation.

### Epistemic exploration overview

Running `compare.py` with the default experiment writes three SciencePlots PNGs
in the selected execution's `comparison/` folder alongside the other plots.
For a CSV created before the two map-wide metrics were
added, run the comparison once with `--reindex` and the saved histories present.
This recomputes the metrics without training. An older standalone CSV still
supports the success comparison.

The overview and paired comparisons use blue for epsilon-greedy, purple for
hybrid and orange for pure epistemic exploration. Detailed curves use these
colours for the first setting of each family and additional tab20 colours for
the other settings. The heatmaps use viridis, as in the state and action plots.

- `coverage_error.png` averages coverage and TV across runs of each policy family at each checkpoint. The default map has 11 nonterminal states and four actions, giving 44 pairs. The TV axis follows the `transition_tv` log-scale setting.
- `epsilon_averaged.png` compares the hybrid policy with epsilon-greedy at the final checkpoint. Each cell averages over matching nonzero epsilons within each shared seed, then over seeds. Positive values mean higher success in percentage points, more covered pairs or lower TV error. Each panel has its own colour scale centred on zero.
- `success_differences.png` combines the hybrid and pure epistemic comparisons below in percentage points. The left panel averages all checkpoints, including step zero. The right panel uses the final checkpoint. Bars show 95% Student t intervals across paired seeds when at least two are available.

### Read the comparison plots

Start with `by_lr_epsilon/` to compare policies and bonus strengths at the same
learning rate and epsilon. Each observed pair gets the full set of applicable
plots. When the learning rate varies, `by_epsilon/` holds epsilon fixed and
shows every matching configuration. When epsilon varies, `by_learning_rate/lr_*/`
holds the learning rate fixed and averages each policy setting over epsilon, so
epsilon-greedy appears next to one curve per bonus strength `b`. The average is
taken checkpoint by checkpoint within each seed, over the seeds that every
epsilon value shares. Its legends and box plots name the setting, not a
configuration ID.

Epsilon 0 is left out of these averages. A bonus policy with epsilon 0 never
explores at random, so the bonus alone drives exploration. It appears as a
setting of its own, named pure, such as `Pure-epistemic b=1.0`, next to the
averaged ones.

Each bonus configuration is paired with the only epsilon-greedy configuration
that shares its learning rate, epsilon and gamma. The differences below use
only the seeds both have and subtract run by run, seed by seed.

- `by_lr_epsilon/*/final_difference.png` shows one box per bonus strength `b`: the final success rate and TV error of the bonus minus those of its epsilon-greedy pair.
- `by_learning_rate/lr_*/final_difference.png` does the same after averaging over epsilon. Each box is the bonus minus epsilon-greedy, both averaged over the same epsilon values, which equals the mean of the matched differences. A bonus setting with epsilon 0 has no epsilon-greedy run at the same epsilon, so it is compared with epsilon-greedy averaged over its nonzero epsilon values.
- `by_learning_rate/<metric>.png` puts one panel per learning rate in a three-column grid for mean return, success rate, TV and KL error. Each policy setting is averaged over its nonzero epsilon values within each seed, and epsilon 0 gets its own curve. The bands are 95% bootstrap intervals across seeds, and the y-axis is shared.
- `<bonus>_vs_epsilon_greedy.png` shows the success rate difference between the bonus and epsilon-greedy for each learning rate. Each seed's difference averages all matched epsilon and `b` pairs. The left panel averages it over every checkpoint, so it rewards learning sooner. The right panel uses the final checkpoint. Grey dots are seeds. Coloured markers show their mean with a 95% Student t interval. `All` averages each seed over learning rates. Its plotting function is `uqrl.evaluation.visualization.plot_paired_differences`. Epsilon 0 runs are not part of it, because epsilon-greedy has no run at epsilon 0.
- `pure_<bonus>_vs_epsilon_greedy.png` is the same plot for the pure bonus policy, with epsilon 0. Each seed's difference is the pure policy minus epsilon-greedy averaged over epsilon, then averaged over `b`.

All curves and final box plots outside `by_*` show up to six configurations.
The report root ranks the entire selection. The `epsilon_greedy/` and
`uncertainty_aware/` folders each rank their own approach. Each of these
folders includes a `top_6.csv` in plot order. Rankings use mean greedy success
rate across seeds at the final checkpoint, highest first. Configuration ID
breaks ties in ascending order. The four full CSV tables retain all selected
configurations. Run the comparison command again to regenerate the report
from saved results.

### Import existing runs

Before running a new grid over older data, rebuild the index once.

```bash
PYTHONPATH=src poetry run python examples/frozen_lake/compare.py --reindex
```

This rebuilds the selected execution's `results.csv` and each configuration's
`metrics.csv` from complete run folders under that execution,
including legacy timestamped folders, older `seed_<seed>/` folders with their
own `config.yaml` and `history.pt`, and nested sweeps, then produces a report.
It leaves the originals in place. Duplicate configuration/seed pairs count once,
preferring the current layout, then shallower folders and conventional seed names.
Use this option only where you have the original run files. It replaces the
table, so a detached CSV alone should be compared without this flag.

## Learning-rate sweep

[lr_sweep.md](lr_sweep.md) repeats the comparison with 20 seeds and five
learning rates. It evaluates every greedy policy exactly against the true
dynamics and explains why the result at `learning_rate: 0.5` does not
generalise.
