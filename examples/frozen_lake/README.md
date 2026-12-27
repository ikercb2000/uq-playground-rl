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

## Configured experiment

Edit [experiment.yaml](experiment.yaml) to configure training and evaluation.
The local `runs/` directory is ignored by Git. The reference images
in `assets/` are tracked separately.

Run from the repository root with the Poetry environment installed.

```bash
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment.yaml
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

Omit `uncertainty` to train without UQ. The three output switches control plots,
images and GIFs independently. Each training frame triggers one update.

With both `output.plots` and `output.gif` enabled, `plots/learning.gif` compares
greedy policies from the first and last checkpoints and up to four intermediate
changes in the set of best actions. These are fresh seeded replays, not recorded
training trajectories. The success curve uses all evaluation checkpoints.
Arrows mark the best actions and dots indicate a four-way tie. Long episodes
are sampled at up to 25 frames, including the first and last state.
