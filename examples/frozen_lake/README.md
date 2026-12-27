# FrozenLake

## Standalone examples

Run any script from the repository root, for example
`PYTHONPATH=src poetry run python examples/frozen_lake/q_learning.py`.

| Script | Purpose |
| --- | --- |
| [render.py](render.py) | Follow a fixed route and save a [PNG](assets/frozen_lake.png) and [GIF](assets/frozen_lake.gif). |
| [q_learning.py](q_learning.py) | Compare the greedy policy before and after training. |
| [bayesian_uq.py](bayesian_uq.py) | Estimate transitions on deterministic and slippery ice. |
| [plots.py](plots.py) | Recreate the seven [example figures](assets/plots/). |

## Configured experiments

There are two main experiments with the same slippery map and 50,000 training
steps. They share Q-learning and the Dirichlet estimator, but the estimator has
a different role.

| YAML | Relationship between policy and Bayesian UQ |
| --- | --- |
| [experiment_separate.yaml](experiment_separate.yaml) | Epsilon-greedy chooses actions. The Dirichlet estimator only learns and reports transition uncertainty. |
| [experiment_uncertainty_aware.yaml](experiment_uncertainty_aware.yaml) | `OptimisticPolicy` queries the Dirichlet posterior and uses epistemic uncertainty while choosing actions. |

The older [experiment.yaml](experiment.yaml) remains as a compact epsilon-greedy
example. The two files above make the architectural comparison explicit.

The local `runs/` directory is ignored by Git. The reference images
in `assets/` are tracked separately.

Run from the repository root with the Poetry environment installed.

```bash
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment_separate.yaml
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment_uncertainty_aware.yaml

# Additional exploration variants
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment.yaml
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment_count.yaml
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment_epistemic.yaml
```

The Python entry point returns the new run directory.

```python
from uqrl.experiments import ExperimentManager

folder = ExperimentManager("examples/frozen_lake/experiment_separate.yaml").run()
```

Each call starts a fresh CPU run. Relative output paths are resolved from the
configuration file. Each run has its own timestamped directory.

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

In `experiment_separate.yaml`, epsilon-greedy and Bayesian UQ run in parallel.
The policy reads Q only. The estimator receives the collected transition after
Q-learning and updates its posterior. In `experiment_uncertainty_aware.yaml`,
the policy reads both Q and the posterior before selecting an action.

With epsilon-greedy exploration, omit `uncertainty` to train without UQ.
Optimistic policies require the shared Dirichlet estimator.
Set `policy.bonus` to `count` (default) or `epistemic`. Set `policy.beta` to a
non-negative weight. Zero recovers greedy action selection. Each frame triggers
one Q update with the environment reward and one posterior update when enabled.
Greedy evaluation always uses Q alone.

With both `output.plots` and `output.gif` enabled, `plots/learning.gif` compares
greedy policies from the first and last checkpoints and up to four intermediate
changes in the set of best actions. These are fresh seeded replays, not recorded
training trajectories. The success curve uses all evaluation checkpoints.
Arrows mark the best actions and dots indicate a four-way tie. Long episodes
are sampled at up to 25 frames, including the first and last state.

## Compare the two experiments

```bash
PYTHONPATH=src poetry run python examples/frozen_lake/compare.py --seeds 42 43 44
```

[compare.py](compare.py) finishes all seeds for the separate experiment, then
all seeds for the uncertainty-aware experiment. Each training run has its own
environment, Q-table and Dirichlet posterior. The script respects each YAML's
`output` settings. With the supplied files, the first seed produces this layout.

```text
runs/
├── frozen_lake_separate/seed_42/
│   ├── config.yaml, history.pt, metrics.csv
│   ├── plots/   (seven PNGs and learning.gif)
│   └── media/   (start.png, final.png and episode.gif)
├── frozen_lake_uncertainty_aware/seed_42/
│   ├── config.yaml, history.pt, metrics.csv
│   ├── plots/
│   └── media/
└── comparison/<timestamp>/
    ├── metrics.csv, final_metrics.csv
    └── eight comparison PNGs
```

Repeating the command fills in missing individual outputs from saved histories.
This also works for older runs that disabled rendering. Their `config.yaml`
records the original settings. The current YAML controls which files to add.
If settings outside `output` differ, the manager refuses to reuse that seed
directory. Choose a new experiment `name` to train a separate variant.

After both experiments finish, the script creates a new comparison folder.

- `success_rate.png` and `mean_return.png` measure learned performance.
- `mean_episode_length.png` measures how long evaluation episodes last.
- `visits.png` measures evidence collected for the selected state-action pair.
- `epistemic.png` measures posterior epistemic uncertainty for the selected pair.
- `transition_tv.png` and `transition_kl.png` compare the posterior with the
  exact FrozenLake distribution over all successors of that pair.
- `final_performance.png` compares final success and transition error across
  seeds.

`metrics.csv` contains every checkpoint and seed. `final_metrics.csv` contains
the final checkpoint only. The learning curves show a bootstrap band across
seeds. Evaluation episodes reuse the same random seeds across checkpoints.

## Learning-rate sweep

[lr_sweep.md](lr_sweep.md) repeats the comparison with 20 seeds and five
learning rates. It evaluates every greedy policy exactly against the true
dynamics and explains why the result at `learning_rate: 0.5` does not
generalise.
