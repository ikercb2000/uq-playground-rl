# uq-playground-rl

An agent can learn to cross a lake and still be unsure about the ice. This package combines **reinforcement learning (RL)** and **uncertainty quantification (UQ)** to study two questions with the same experience.

- Which action should be chosen? Q-learning estimates the expected return of each action.
- What do we know about what will happen after choosing it? A Bayesian estimator learns a distribution over the probabilities of reaching each next state.

The package uses PyTorch and TensorDict. The CPU FrozenLake examples compare ε-greedy exploration with two ways of using the evidence collected by a Dirichlet estimator to choose actions.

[Implementation guide](docs/README.md) · [FrozenLake examples](examples/frozen_lake/README.md) · [Separate experiment](examples/frozen_lake/experiment_separate.yaml) · [Uncertainty-aware experiment](examples/frozen_lake/experiment_uncertainty_aware.yaml)

## First experiment

You need Python `>=3.13,<4` and Poetry 2. Run the commands from the repository root. The project is called `uq-playground-rl` and the module Python imports is called `uqrl`. We use `--no-root` to install the dependencies and `PYTHONPATH=src` to run the local code directly.

```bash
poetry install --no-root
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment_separate.yaml
```

In PowerShell, set `$env:PYTHONPATH = "src"` and run the second command starting from `poetry run`.

The terminal prints the path of a new folder in `examples/frozen_lake/runs/frozen_lake_separate/`. This experiment trains for 50,000 transitions and evaluates 100 episodes at the start and every 1,000 steps, including the last one. To run the version that uses uncertainty when making decisions, replace the file with `experiment_uncertainty_aware.yaml`.

| Run file | What you can inspect |
| --- | --- |
| `config.yaml` | Effective configuration and seed of the run. |
| `metrics.csv` | Performance at each evaluation and, with UQ, how the selected transition evolves. |
| `history.pt` | Q-tables and, with UQ, Dirichlet concentrations at each evaluation. |
| `plots/` | Learning curve, UQ figures and a replay of the saved policies. |
| `media/` | Initial and final images and a demonstration episode with the final policy. |

**Compare the two kinds of ice.** With `uncertainty.transition: [0, 1, 4]` you study the probability of moving from cell 0 to cell 4 when asking to go down. On the included map that probability is 1/3 with `environment.is_slippery: true` and 1 with `false`. The estimator updates every observed transition. The selection only decides which one is tracked in detail.

## Exploring with uncertainty

In each cell, [`OptimisticPolicy`](src/uqrl/policies/optimistic.py) computes a score per action and breaks ties at random among the maxima.

$$
\operatorname{score}(s,a) = Q(s,a) + \beta\,u(s,a)
$$

| Configuration | How it explores during training |
| --- | --- |
| [Separate components](examples/frozen_lake/experiment_separate.yaml) | With probability 0.2 it chooses at random. The estimator observes the transitions and the policy only queries Q. |
| [Uncertainty-aware policy](examples/frozen_lake/experiment_uncertainty_aware.yaml) | With `bonus: epistemic`, it queries the Dirichlet posterior and rewards actions by the information expected about their destinations. |
| [Visits](examples/frozen_lake/experiment_count.yaml) | With `bonus: count`, it uses $u=1/\sqrt{1+N(s,a)}$. It favours rarely tried actions. |

To run only the experiment with the epistemic bonus, use

```bash
PYTHONPATH=src poetry run python -m uqrl.experiments examples/frozen_lake/experiment_uncertainty_aware.yaml
```

Both optimistic variants require `uncertainty.enabled: true`. The `policy.beta` parameter sets the weight of exploration. With zero, actions are chosen by Q. The visits example uses 0.5 and the epistemic one uses 1.0 as starting points, because the two measures have different scales. The second measures uncertainty about the transitions in nats. An action can remain slippery even when its probabilities are already well known.

The bonus only matters when choosing the action during training. Q-learning learns from the environment reward. Evaluations and GIFs show the greedy policy over Q. This lets you measure what the agent has learned once it stops exploring.

## Generating the individual figures and the comparison

From the root, a single command runs the two main experiments with the same seeds.

```bash
PYTHONPATH=src poetry run python examples/frozen_lake/compare.py --seeds 42 43 44
```

1. **ε-greedy with independent UQ.** Each seed has its own Q-table and its own posterior in `runs/frozen_lake_separate/seed_<seed>/`.
2. **Exploration with UQ.** The process is repeated in `runs/frozen_lake_uncertainty_aware/seed_<seed>/`. In both folders, each seed includes its seven figures and `learning.gif` in `plots/`, plus images and `episode.gif` in `media/`, according to the `output` block of its YAML.
3. **Comparison.** Once the six runs are ready, `runs/comparison/<timestamp>/` gathers the curves with bootstrap bands and the final results. `metrics.csv` keeps every evaluation per seed and `final_metrics.csv` summarises the last one. Paths are relative to `examples/frozen_lake/`.

If a compatible run already exists, the program uses `history.pt` to fill in any missing figures and GIFs. You can enable outputs in the YAML and repeat the command without training again. If you change parameters such as `beta` or the budget, use another `name` in the YAML to store the new experiment separately.

![Comparison of the policies during training on FrozenLake](examples/frozen_lake/assets/plots/comparison.png)

The curve shows the success of the greedy policy at each evaluation. With only three seeds, it is worth looking at the individual results too before drawing conclusions.

## Using it from Python

As an alternative to the terminal, open `PYTHONPATH=src poetry run python` from the root. This example runs a new experiment and reads the last estimate.

```python
import torch

from uqrl.experiments import ExperimentManager
from uqrl.uncertainty.decomposition import entropy_decomposition

folder = ExperimentManager("examples/frozen_lake/experiment_separate.yaml").run()
history = torch.load(folder / "history.pt", weights_only=True)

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
- **Train without YAML** with [Q-learning](examples/frozen_lake/q_learning.py) or [study the UQ of a fixed transition](examples/frozen_lake/bayesian_uq.py).
- **Interpret the figures** with the [visualisation example](examples/frozen_lake/plots.py) and its [seven figures](examples/frozen_lake/assets/plots/).
- **Implement a variant** following the [architecture guide](docs/README.md) and the [interface tests](tests/core/test_interfaces.py).
- **Check the package** with `PYTHONPATH=src poetry run python -m pytest -q`. On a machine without a display you can set `MPLBACKEND=Agg`.

The core supports nested keys and arbitrary batch dimensions. The included collector, evaluator and experiment work with a single environment. The [extension guide](docs/README.md#groups-and-parallel-environments) explains what would need to change for vectorised or multi-agent environments.
