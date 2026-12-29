# uq-playground-rl

<p align="center">
  <img src="examples/frozen_lake/assets/frozen_lake_training.gif" width="360"
       alt="First training episodes of Q-learning on FrozenLake: three falls into holes, then the first success">
</p>

An agent can learn to cross a lake and still be unsure about the ice. `uqrl` is a research playground that combines **reinforcement learning (RL)** and **uncertainty quantification (UQ)** to study two questions with the same experience.

- Which action should be chosen? Q-learning estimates the expected return of each action.
- What do we know about what will happen after choosing it? A Bayesian estimator learns a distribution over the probabilities of reaching each next state.

The package is built on PyTorch and TensorDict. Every component reads and writes named keys, so learners, policies and uncertainty estimators can share the same transitions without knowing about each other.

> **Status: under active development.** The tabular pipeline below is complete and tested, and it powers the first FrozenLake experiment. Most of the wider package is still being built. Many modules in `src/uqrl` are empty placeholders that sketch the planned scope. Interfaces may still change.

[Implementation guide](docs/README.md) · [FrozenLake examples](examples/frozen_lake/README.md) · [Experiment settings](examples/frozen_lake/experiment.yaml)

## What works today

| Area | Available now |
| --- | --- |
| Core | `TensorSpec` and `CompositeSpec`, plus base classes for environments, policies, algorithms, collectors and uncertainty estimators. They support nested keys and arbitrary batch dimensions. |
| Environment | `FrozenLakeEnv` with custom maps, optional slippery ice, time limits and a Pillow renderer for figures and GIFs. |
| Learning | Tabular Q-learning, a step collector and an online trainer that feeds the same batch to the learner and the estimator. |
| Exploration | `EpsilonGreedyPolicy` and `OptimisticPolicy`. The optimistic policy adds a count bonus or an epistemic information-gain bonus to Q. |
| Uncertainty | A Dirichlet posterior over transition probabilities. Measures include the entropy and variance decompositions into aleatoric and epistemic parts, mutual information, TV and KL divergences and credible intervals. |
| Evaluation | Greedy evaluation episodes, performance metrics and exact FrozenLake dynamics as a ground truth for the learned model. |
| Visualisation | SciencePlots figures: learning curves with bootstrap bands, state and action heatmaps, posterior and uncertainty plots, and seed-paired effect plots. |
| Experiments | YAML grids over any hyperparameter, parallel CPU workers, one folder per execution, reuse of trained runs across executions and comparison reports. |

**Planned.** Placeholder modules mark the intended scope. It covers deep value-based and actor-critic methods, model-based RL and planning, robust and credal MDPs with ambiguity sets, more UQ estimators (ensembles, bootstrap, MC dropout, conformal), imprecise-probability representations, sensitivity analysis, multi-agent RL, and adapters for Gymnasium, PettingZoo, OpenSpiel and TorchRL.

## First experiment: does epistemic exploration help on FrozenLake?

The GIF above shows the first four episodes of one training run. The agent starts with an empty Q-table, falls into three different holes and then reaches the goal for the first time. That demonstration uses deterministic ice so the paths are easy to follow. The experiment itself uses slippery ice.

**Question.** Does exploring where the transition model is still uncertain make tabular Q-learning learn faster or better than plain ε-greedy exploration? Does it also give a better model of the dynamics? And can the uncertainty bonus replace random exploration altogether?

**Setup** ([experiment.yaml](examples/frozen_lake/experiment.yaml)):

- **Environment.** The 4×4 map `SFFF/FHFH/FFFH/HFFG` with slippery ice and at most 100 steps per episode. The intended move happens with probability 1/3.
- **Learning.** Tabular Q-learning with γ = 0.99 and learning rates 0.05, 0.1 and 0.2.
- **Policies.** All three learn the same Dirichlet posterior over next states (prior 1). Only the last two use it to act.
  - **ε-greedy**, with ε ∈ {0.05, 0.1, 0.2}.
  - **Epistemic**: adds β times the epistemic uncertainty of the posterior to Q, with β ∈ {0.5, 1, 2.5}. It keeps the same ε values as ε-greedy.
  - **Pure-epistemic**: the same bonus with ε = 0. It never picks an action at random, so the bonus alone drives exploration.
- **Budget.** 6 seeds and 50,000 training steps per run, for 45 configurations and 270 runs.
- **Evaluation.** Every 1,000 steps, 100 episodes with the greedy policy over Q, without any bonus.

**Comparison.** Each epistemic run is paired with the ε-greedy run that has the same learning rate, ε and seed. The differences below average those pairs over ε and β. Pure-epistemic has no ε-greedy run at ε = 0. It is therefore paired by seed with ε-greedy averaged over its three ε values, and the differences average β. The ε = 0 runs are kept out of every average over ε. The intervals are 95% Student t intervals across the 6 seeds.

![Greedy success rate per learning rate, each policy averaged over epsilon](examples/frozen_lake/assets/results/success_rate_by_learning_rate.png)

The **hybrid** policy combines the epistemic bonus with random exploration. Across all 51 evaluations, it gains 7.5 percentage points over ε-greedy on average. The pure-epistemic policy loses 10.8 points. The right panel shows how these differences change by the final evaluation.

![Success rate differences from ε-greedy for hybrid and pure epistemic exploration by learning rate, averaged over training and at 50,000 steps](examples/frozen_lake/assets/results/success_differences.png)

**Results.**

- **It learns sooner.** Averaged over all checkpoints, the epistemic bonus raises the greedy success rate by **+0.075 [+0.003, +0.146]** across learning rates. The effect is largest with the smallest learning rate: +0.12 [+0.02, +0.22] at 0.05, against +0.03 [−0.01, +0.07] at 0.2.
- **It does not raise the ceiling.** At the final checkpoint the gain is +0.035 [−0.008, +0.079] across learning rates. It is clear only at learning rate 0.05, at +0.11 [+0.005, +0.21]. At 0.1 and 0.2 both policies end near 0.65–0.70. The six best configurations all finish between 0.71 and 0.72, and one of them is ε-greedy.
- **It learns a better model.** For the tracked transition (moving down from the start cell), the final TV distance between the posterior mean and the true dynamics is 0.020 with the bonus and 0.032 with ε-greedy. The paired difference is −0.012 [−0.022, −0.002], with the same estimate at every learning rate. The KL divergence agrees: −0.010 [−0.018, −0.002].
- **The bonus cannot replace random exploration.** At the final checkpoint pure-epistemic is clearly worse than ε-greedy at every learning rate. Its final success rate is 0.43 against 0.64, a paired difference of **−0.21 [−0.27, −0.16]**. Averaged over the learning curve it is −0.11 [−0.18, −0.04]. It keeps up for the first few thousand steps, then stalls: 0.35 at 10,000 steps and only 0.43 at 50,000. A larger bonus helps (0.31 with β = 0.5, 0.43 with β = 1 and 0.55 with β = 2.5), but none catches up. Its model of the tracked transition is no better than ε-greedy's either: +0.003 [−0.006, +0.012] in TV distance overall, and worse at learning rate 0.2, at +0.016 [+0.005, +0.027].

<details>
<summary>Success differences for individual seeds</summary>

![Seed-paired success difference between the epistemic bonus and epsilon-greedy](examples/frozen_lake/assets/results/epistemic_vs_epsilon_greedy.png)

![Seed-paired success difference between pure-epistemic and epsilon-greedy](examples/frozen_lake/assets/results/pure_epistemic_vs_epsilon_greedy.png)

</details>

### How much of the lake does each policy explore?

The lake has 11 nonterminal states and four actions per state. By 50,000 steps, the hybrid policy visits **35.4 of the 44 state-action pairs** at least 100 times on average, compared with 27.7 for ε-greedy and 25.1 for pure epistemic exploration. Its mean total variation (TV) error across all 44 pairs is also the lowest at 0.078.

![State-action pairs with at least 100 visits and mean transition TV error over training for all three policies](examples/frozen_lake/assets/results/coverage_error.png)

The next figure focuses on one state-action pair, moving down from the start cell.

![Transition TV error per learning rate on a log scale, each policy averaged over epsilon](examples/frozen_lake/assets/results/transition_tv_by_learning_rate.png)

The TV error is drawn on a log scale (`output.log_scale` in the YAML), so the late differences remain visible. The epistemic curves keep falling until the end. Most pure-epistemic curves level off early, which matches the stall in success rate.

### How does the bonus weight affect the results?

Each cell compares the hybrid policy with ε-greedy at 50,000 steps, averaged over matched nonzero ε values and seeds. At learning rate 0.05, **β = 1** gives the largest success gain (+13.4 percentage points), while **β = 2.5** covers the most additional pairs (+12.2) and reduces mean TV error the most (0.081).

![Final changes in success rate, state-action coverage and mean TV error by learning rate and epistemic bonus weight](examples/frozen_lake/assets/results/epsilon_averaged.png)

**Caveats.** Six seeds give wide intervals, and the results cover one small map. The bonus helps most when Q-learning itself is slow, which suggests it mainly speeds up exploration. A likely reason for the pure-epistemic stall is that the bonus shrinks as the posterior concentrates. The policy then turns greedy over a Q-table that is still wrong and stops trying the actions that could correct it. We have not tested this explanation. The [FrozenLake guide](examples/frozen_lake/README.md#epistemic-exploration-overview) describes every figure in the report. To reproduce the results, run the commands in [Train once and compare saved results](#train-once-and-compare-saved-results).

## Quick start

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
| Pure-epistemic | The epistemic bonus with `epsilon: 0`. The policy never acts at random, so only the bonus explores. Comparison reports keep it apart from the averages over epsilon. |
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
- **Interpret the figures** with the [visualisation example](examples/frozen_lake/plots.py), which generates seven reference figures.
- **Implement a variant** following the [architecture guide](docs/README.md) and the [interface tests](tests/core/test_interfaces.py).
- **Check the package** with `PYTHONPATH=src poetry run python -m pytest -q`. On a machine without a display you can set `MPLBACKEND=Agg`.

The core supports nested keys and arbitrary batch dimensions. The included collector, evaluator and experiment work with a single environment. The [extension guide](docs/README.md#groups-and-parallel-environments) explains what would need to change for vectorised or multi-agent environments.
