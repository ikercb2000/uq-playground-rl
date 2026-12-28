# uq-playground-rl

An agent can learn to cross a lake and still be unsure about the ice. This package combines **reinforcement learning (RL)** and **uncertainty quantification (UQ)** to study two questions with the same experience.

- Which action should be chosen? Q-learning estimates the expected return of each action.
- What do we know about what will happen after choosing it? A Bayesian estimator learns a distribution over the probabilities of reaching each next state.

The package uses PyTorch and TensorDict. The CPU FrozenLake examples compare ε-greedy exploration with two ways of using the evidence collected by a Dirichlet estimator to choose actions.

[Implementation guide](docs/README.md) · [FrozenLake examples](examples/frozen_lake/README.md) · [Experiment settings](examples/frozen_lake/experiment.yaml)

## First experiment

You need Python `>=3.13,<4` and Poetry 2. Run the commands from the repository root. The project is called `uq-playground-rl` and the module Python imports is called `uqrl`. We use `--no-root` to install the dependencies and `PYTHONPATH=src` to run the local code directly.

```bash
poetry install --no-root
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment.yaml --seeds 42 --epsilons 0.1 --learning-rates 0.1
```

In PowerShell, set `$env:PYTHONPATH = "src"` and run the second command starting from `poetry run`.

This quick start runs both policies with seed 42, one epsilon and one learning rate, retaining all configured beta values. The terminal prints the execution folder, `examples/frozen_lake/runs/<start time>/`, and each run's history file inside its `per_config/`. Each run trains for 50,000 transitions and evaluates 100 episodes at the start and every 1,000 steps.

| File in a configuration folder | What you can inspect |
| --- | --- |
| `config.yaml` | Effective configuration, shared by every seed. |
| `metrics.csv` | One table per configuration with one row per seed and evaluation checkpoint. |
| `history-seed-<seed>.pt` | Q-tables and, with UQ, Dirichlet concentrations at each evaluation. |
| `mean_plots/` or `plots-seed-<seed>/` | Learning and UQ figures. Set `output.plots` to `mean`, `per_seed` or `false`. |
| `media-seed-<seed>/` | Optional GIF of a demonstration episode with the final policy. |

**Compare the two kinds of ice.** With `uncertainty.transition: [0, 1, 4]` you study the probability of moving from cell 0 to cell 4 when asking to go down. On the included map that probability is 1/3 with `environment.is_slippery: true` and 1 with `false`. The estimator updates every observed transition. The selection only decides which one is tracked in detail.

## Exploring with uncertainty

In each cell, [`OptimisticPolicy`](src/uqrl/policies/optimistic.py) chooses a uniformly random action with probability `policy.epsilon` (default 0). Otherwise it maximises the following score and breaks ties uniformly.

$$
\operatorname{score}(s,a) = Q(s,a) + \beta\,u(s,a)
$$

| Configuration | How it explores during training |
| --- | --- |
| ε-greedy (`epsilon_greedy`) | With probability 0.2 the agent chooses at random. The estimator observes the transitions and the policy only queries Q. |
| Uncertainty-aware policy | With `bonus: epistemic`, the policy queries the Dirichlet posterior and rewards actions by the information expected about their destinations. |
| Visits (optional) | With `bonus: count`, the policy uses $u=1/\sqrt{1+N(s,a)}$. It favours rarely tried actions. |

Edit the `policy` list in [experiment.yaml](examples/frozen_lake/experiment.yaml) to choose which policies to run. The count variant is commented out.

Both optimistic variants require `uncertainty.enabled: true`. The `policy.beta` parameter sets the weight of exploration. With zero, actions are chosen by Q. The visits example uses 0.5 and the epistemic one uses 1.0 as starting points, because the two measures have different scales. The second measures uncertainty about the transitions in nats. An action can remain slippery even when its probabilities are already well known.

The bonus only matters when choosing the action during training. Q-learning learns from the environment reward. Evaluations and GIFs show the greedy policy over Q. This lets you measure what the agent has learned once it stops exploring.

## Train once and compare saved results

The YAML defines the full experiment. Use a list for any scalar hyperparameter to try several values. Each policy entry has its own settings. The runner validates all combinations, reuses completed runs and generates the plots and GIFs requested by the YAML.

```bash
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment.yaml --dry-run
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment.yaml --workers 6
PYTHONPATH=src poetry run python examples/frozen_lake/compare.py --config examples/frozen_lake/experiment.yaml
```

Use [`--workers`](examples/frozen_lake/README.md#parallel-runs) to run independent configuration and seed pairs in parallel. The default is one process. Every run contributes one row per checkpoint to the execution's `results.csv`. Runs trained by an earlier execution are hard-linked, not retrained. The comparison command reads the latest execution's table without training and writes its `comparison/` folder. With `--config` it selects the exact configuration and seed pairs in the YAML. Omit the flag to compare the whole execution. See the [FrozenLake guide](examples/frozen_lake/README.md#run-a-grid-of-configurations) for variants, grids and importing older runs.

![Comparison of the policies during training on FrozenLake](examples/frozen_lake/assets/plots/comparison.png)

The curve shows the success of the greedy policy at each evaluation. With only three seeds, it is worth looking at the individual results too before drawing conclusions.

## Using it from Python

As an alternative to the terminal, open `PYTHONPATH=src poetry run python` from the root. This example trains or reuses an experiment and reads the last estimate.

```python
import torch

from uqrl.experiments import ExperimentManager
from uqrl.uncertainty.decomposition import entropy_decomposition

plan = ExperimentManager.plan("examples/frozen_lake/experiment.yaml")
path = plan[0].run()  # Inspect just the first policy and seed.
history = torch.load(path, weights_only=True)

alpha = history["alpha"][-1, 0, 1]  # Last checkpoint, state 0, action down
probabilities = alpha / alpha.sum()
print("P(next state = 4):", probabilities[4].item())
print("Epistemic uncertainty (nats):", entropy_decomposition(alpha)["epistemic"].item())
print("Final success rate:", history["success_rate"][-1].item())
```

The first number describes **one destination**. The epistemic uncertainty summarises what we still do not know about **all destinations** of that action. The success rate measures something else: the fraction of evaluation episodes that reach the goal.

## Who does what

| Component | Responsibility |
| --- | --- |
| `TensorSpec` and `CompositeSpec` | Describe the valid values and how they are grouped under the keys of a TensorDict. |
| `FrozenLakeEnv` | Applies the action, simulates a possible slip and returns the result under `"next"`. |
| `EpsilonGreedyPolicy` | Reads the observation, queries the Q-table and chooses an action. |
| `OptimisticPolicy` | Uses Q and the shared posterior to give a bonus to the actions worth exploring. |
| `StepCollector` | Chains decisions and transitions, resets episodes and delivers batches. |
| `TabularQLearning` | Updates the Q-table that the training and evaluation policies query. |
| `DirichletTransitionEstimator` | Accumulates evidence about the destinations of each requested action in each state. |
| `OnlineTrainer` | Passes the same batch to the algorithm and to the optional estimator. |
| `Evaluator` | Runs separate episodes without learning and returns a summary per episode. |
| `ExperimentManager` | Builds the components, schedules the evaluations and saves the results. |

## Choose the next step

- **Inspect a transition** with the [minimal example in the guide](docs/README.md#one-transition-step-by-step).
- **Interpret the figures** with the [visualisation example](examples/frozen_lake/plots.py) and its [seven figures](examples/frozen_lake/assets/plots/).
- **Implement a variant** following the [architecture guide](docs/README.md) and the [interface tests](tests/core/test_interfaces.py).
- **Check the package** with `PYTHONPATH=src poetry run python -m pytest -q`. On a machine without a display you can set `MPLBACKEND=Agg`.

The core supports nested keys and arbitrary batch dimensions. The included collector, evaluator and experiment work with a single environment. The [extension guide](docs/README.md#groups-and-parallel-environments) explains what would need to change for vectorised or multi-agent environments.
