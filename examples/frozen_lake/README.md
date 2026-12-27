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

folder = ExperimentManager("examples/frozen_lake/experiment.yaml").run()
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

## Compare training seeds

```bash
PYTHONPATH=src poetry run python examples/frozen_lake/compare.py --seeds 42 43 44
```

[compare.py](compare.py) repeats each configuration on the same seeds. It skips
individual media and plots, keeps every training history and writes a combined
`metrics.csv` and [mean success curve](assets/plots/comparison.png) under
`runs/comparison/`. Each row identifies the original run relative to this
directory. The visits column counts the selected state-action pair across all
successors. The curve averages 100 greedy evaluation episodes per seed at each
checkpoint. Evaluation episodes reuse the same random seeds across checkpoints.
