# uqrl implementation guide

[Back to the start](../README.md) · [Full example](../examples/frozen_lake/README.md) · [Core contracts](../tests/core/test_interfaces.py) · [Interpretation of results](resultados_frozen_lake.md)

This guide follows one transition from the decision to the evaluation. If you already know what you want to replace, go straight in through the question in the first column.

| I want to change… | Entry point | First check |
| --- | --- | --- |
| The keys, sizes or types | [TensorDict and specs](#data-and-specs) | Which axes does the algorithm iterate over? |
| The map, the rewards or the dynamics | [Environment](#environment) | Can it run a transition without a policy? |
| How exploration works | [Modules and policies](#modules-and-policies) | Does the action belong to the valid space? |
| The learning rule | [Algorithm](#algorithm) | Does one update match the hand calculation? |
| How batches are built or when learning happens | [Collector and trainer](#collection-and-training) | Is any transition lost or repeated? |
| What is estimated and how it is updated | [Uncertainty estimation](#uncertainty-estimation) | Which evidence changes the posterior? |
| How predictions and the policy are judged | [Evaluation and metrics](#evaluation-and-metrics) | Which data were known before predicting? |
| What is saved, plotted or configured | [Experiments and figures](#experiments-and-figures) | Can the result be reconstructed? |
| The number of environments or agents | [Groups and parallel environments](#groups-and-parallel-environments) | Who terminates and who is reset? |
| One piece from start to finish | [Extension exercise](#extension-exercise) | Does it work with the other objects without modifying them? |

The Python blocks are self-contained. Save one as `example.py` and run `PYTHONPATH=src poetry run python example.py` from the repository root.

## One transition step by step

Start with a one-row map, `SG`. When asking to go right from the start, the agent reaches the goal in one step. We know in advance what both components should learn.

```python
import torch

from uqrl.algorithms.model_free.value_based.q_learning import TabularQLearning
from uqrl.envs import FrozenLakeEnv
from uqrl.uncertainty.estimation import DirichletTransitionEstimator

env = FrozenLakeEnv(desc=("SG",), is_slippery=False)
learner = TabularQLearning(
    in_keys=["state", "action", ("next", "state"), ("next", "reward"), ("next", "terminated")],
    n_states=2, n_actions=4, learning_rate=0.5, gamma=0.99,
)
estimator = DirichletTransitionEstimator(2, 4, prior=1.0)

td = env.reset()
td.set("action", torch.tensor(2))  # Right
transition = env.step(td)
assert transition["state"].item() == 0
assert transition["next", "state"].item() == 1
assert transition["next", "done"].item()

metrics = learner.update(transition)
estimator.update(transition)
assert metrics["td_target"].item() == 1
assert learner.q_table[0, 2].item() == 0.5
assert estimator.alpha[0, 2].tolist() == [1.0, 2.0]
env.close()
```

**Why 0.5 and 2/3?** Q started at zero. Since the goal is terminal, the target is 1. With learning rate 0.5, Q covers half the distance to the target. The estimator started with concentrations `[1, 1]` and observed one arrival at state 1. Its posterior mean for that destination is `2 / (1 + 2)`. Q estimates a return and the Dirichlet describes transition probabilities. They can evolve at different rates.

### How that transition reaches each object

| Key in the example | Value | Who writes it and who reads it |
| --- | --- | --- |
| `"observation"` | 0 | The environment gives it to the policy. Here we choose the action by hand. |
| `"state"`, `"step_count"` | 0, 0 | The environment uses them to compute the move and the remaining time. |
| `"action"` | 2 | The policy proposes the action. The environment, Q-learning and the estimator read it. |
| `("next", "state")` | 1 | The environment produces the destination that both learning methods read. |
| `("next", "reward")`, `("next", "terminated")` | 1, True | Q-learning computes the return target from these values. |
| `("next", "done")` | True | The collector knows it must start another episode. |

In a full experiment, the manager coordinates these calls.

```text
ExperimentManager.run()
├── OnlineTrainer.step()
│   ├── StepCollector.collect()
│   │   └── observation → policy → action → env.step() → transition
│   ├── algorithm.update(batch) → updates Q and returns TD metrics
│   └── estimator.update(batch) → accumulates evidence, if enabled
├── Evaluator.evaluate() → separate episodes at the evaluation points
└── metrics, history, figures and demonstrations
```

The tree shows calls and composition. **Inheritance** is different. `ModuleBase` extends `TensorDictModuleBase`, which brings in the features of `torch.nn.Module`. `PolicyBase` and `UncertaintyBase` derive from `ModuleBase`. The probabilistic policy adds another level on top of `PolicyBase`. Environment, algorithm and collector have their own abstract classes. The trainer, the evaluator and the manager receive or build collaborators.

A method marked `@abstractmethod` defines what each variant must provide before it can be instantiated. A concrete method shares behaviour and can be specialised. A `@property` exposes a query as an attribute, for example `env.action_keys`, computed from the current spec.

## Data and specs

Sources · [Types](../src/uqrl/core/types.py) · [Specs](../src/uqrl/core/specs.py) · [Tests](../tests/core/test_interfaces.py)

A `TensorDict` groups tensors that share leading dimensions. With `batch[0]` you select the same experience across all keys. With `batch["next", "reward"]` you select one variable across all experiences. A plain `dict` requires coordinating those operations by hand.

| `uqrl.core` alias | When to use it |
| --- | --- |
| `Tensor` | A PyTorch tensor. |
| `TensorTree` | Input or output accepted by the `TensorDictBase` interface, including other compatible representations. |
| `TensorBatch` | Alias for the concrete `TensorDict` class. To build data you can also import `TensorDict` directly. |
| `NestedKey` | A name such as `"state"` or a path such as `("next", "state")`. `"next.state"` would be a single literal key. |
| `Shape`, `Dim`, `Device` | A sequence of sizes, an axis or tuple of axes, and a device given as a string or `torch.device`. |

They are aliases defined with the `type` statement. For runtime type checks use the real classes, for example `isinstance(td, TensorDictBase)`.

### What each axis means

Let `B` be the batch dimensions. An entry occupies `[*B, *shape]`, where `shape` describes a single datum. A scalar action has `shape=()`. An observation with four sensors has `shape=(4,)`.

| Case | `td.batch_size` | Scalar action | Four sensors |
| --- | --- | --- | --- |
| A direct transition | `[]` | `[]` | `[4]` |
| One collector step | `[1]` | `[1]` | `[1, 4]` |
| Two environments, five steps | `[2, 5]` | `[2, 5]` | `[2, 5, 4]` |

`torch.stack` adds an axis and requires compatible shapes. For episodes of different lengths, stack scalar summaries or keep lengths and masks if you need the sequences. `reshape(-1)` is enough to align scalar indices in Q-learning. A recurrent algorithm needs to preserve the order and the boundaries between episodes.

### Designing a spec

- `TensorSpec(shape, dtype, device, domain, space)` describes a leaf. The dtype determines the domain. With integers and `space=(0, 3)`, both endpoints are valid.
- `CompositeSpec` describes a tree. `set` creates the intermediate groups. Use `spec[key]` for required keys and `get` for optional values. `keys(True, True)` and `items(True, True)` walk the nested leaves.
- `rand` generates examples and `zero` allocates zeros, even when zero lies outside the interval. `is_in` validates without modifying. `project` converts and clamps values. It is better to detect an invalid index before updating the table than to clip it silently.
- `clone` and `to` return copies of the specs. `expand` changes the event shape of a leaf and the local batch of a group. With a `CompositeSpec`, `is_in` allows extra keys and checks the shape of each required entry.

## Environment

Sources · [EnvBase](../src/uqrl/core/env.py) · [FrozenLakeEnv](../src/uqrl/envs/frozen_lake.py) · [Tests](../tests/envs/test_frozen_lake.py)

To create an environment, first define what the agent sees and what the simulator needs to advance. In FrozenLake, `observation` and `state` contain the cell. The simulator also uses `step_count` for the time limit. The tabular agent only indexes the table by position.

| Method | Responsibility of the variant | What the base handles |
| --- | --- | --- |
| `__init__` | Build the specs and pass them to `super()`. Store the map and your own parameters. | Turns leaves into trees and creates the default flags. `input_spec` and `output_spec` group contracts by role. |
| `_reset(td)` | Return the initial state and observation with the correct batch and device. | `reset` checks the environment and fills in missing flags. |
| `_step(td)` | Read state and action. Return a new successor with state, observation, reward and termination causes. | `step` validates action keys, fills in `done` and adds the successor under `"next"` in the received TensorDict. |
| `_set_seed(seed)` | Initialise additional random sources. If you only use `self._generator`, an empty method is enough. | `set_seed` prepares the environment's local generator. |
| `to(device)`, `close()` | If you have auxiliary tables or external resources, move or release them and call the base. | Moves the specs, drops the generator when the device changes and marks the environment closed in `close`. |

**Avoid nesting the result twice.** If `_step` already returned `{"next": ...}`, the public wrapper would add another level. To decide whether the action has just ended the episode, read `transition["next", "done"]`. The root describes the previous instant.

| Arrival | Reward | `terminated` | `truncated` | `done` |
| --- | --- | --- | --- | --- |
| Ice with steps left | 0 | False | False | False |
| Hole | 0 | True | False | True |
| Goal | 1 | True | False | True |
| Ice when steps run out | 0 | False | True | True |

`_complete_flags` computes `done = terminated OR truncated` per group. FrozenLake gives priority to natural termination on the last step. An entry that has already finished stays still and receives no reward until it is reset.

**How to test the dynamics.** `rand_action(td)` adds actions. `rand_step(td)` also executes them. `rollout(T, policy)` stacks time after the batch and by default stops at the first `done` in any group. Disabling that stop does not reset episodes automatically. To continue manually, take `transition["next"].exclude(*env.reward_keys)` and reset when needed.

In FrozenLake, actions 0, 1, 2 and 3 mean left, down, right and up. Conceptually, the simulator gets row and column with `divmod(state, ncol)`, adds the offset, clamps the coordinates and goes back to `row * ncol + col`. On slippery ice it draws a turn of −1, 0 or +1. Keep **the requested action** in the transition so you estimate the dynamics the policy experiences. From 0, when asking to go left, two of the moves hit walls. That is why staying at 0 has probability 2/3.

## Modules and policies

Sources · [ModuleBase](../src/uqrl/core/module.py) · [Base policies](../src/uqrl/core/policy.py) · [ε-greedy](../src/uqrl/policies/epsilon_greedy.py) · [Tests](../tests/policies/test_epsilon_greedy.py)

1. Inherit from `ModuleBase` to transform a TensorDict. Declare the keys you read in `in_keys` and the ones you write in `out_keys`. In `forward(td)`, keep the information other components need. Call the module as `module(td)` to keep PyTorch's mechanisms.
2. Use `PolicyBase` when the output is an action. `action_spec` defines the space. `action_key` identifies the single action when there is only one leaf. Implement `reset(mask=None)` if there is recurrent memory.
3. Use `ProbabilisticPolicyBase` if you can also build a distribution. `get_distribution(td)` lets you inspect probabilities without acting. `forward` decides and writes the action. `log_prob(td)` scores the stored action and `entropy(td)` measures the spread of the policy. For joint actions, define their semantics and adapt these methods.
4. If you need to compose several transformations, try `TensorDictSequential` as in [the composition test](../tests/core/test_interfaces.py). The order must respect which keys the previous module has produced.

In ε-greedy, ε is spread over all actions and the rest over the actions tied at the maximum. With four actions, two maxima and ε = 0.2, each maximum gets 0.45 and each other action 0.05. Even with ε = 0 there can be random tie-breaks. The entropy of this distribution measures the agent's choice. The entropy of the transitions measures what can happen after choosing.

### Using the posterior to explore

[`OptimisticPolicy`](../src/uqrl/policies/optimistic.py) inherits from `EpsilonGreedyPolicy` with configurable ε (default 0). It overrides `_scores(states)` and reuses observation validation, uniform tie-breaking and sampling. In FrozenLake, `observation` and `state` identify the same cell. To use this policy in another environment, check that both indices correspond.

1. Before deciding, query `estimator.alpha[states]`. Its shape is `[*B, A, S]` because we still want to compare **all** actions. The estimator's usual query with state and action would only return `[*B, S]`.
2. Reduce the destination axis to get one bonus per action. With `count`, compute $N(s,a)=\sum_{s'}(\alpha_{sas'}-\mathrm{prior})$ and use $u=1/\sqrt{1+N(s,a)}$. With `epistemic`, use $u=H(\mathbb E[p])-\mathbb E[H(p)]$ through `entropy_decomposition`. This difference measures how much we expect to learn about the distribution by observing another destination.
3. Return $Q(s,a)+\beta u(s,a)$ with shape `[*B, A]`. Keep this score separate from the Q-table so the temporal-difference target keeps using the environment return.
4. The trainer passes the transition to the same estimator the policy queried. When the episode ends, `policy.reset()` keeps the posterior. Resetting the estimator would discard the experience from previous episodes.

For example, with $Q=[0.2,0]$, three visits to the first action and none to the second, `count` with β = 0.5 produces scores $[0.45,0.5]$. During training the second action is chosen. During evaluation the first one is chosen. You can follow this example in [the policy tests](../tests/policies/test_optimistic.py).

## Algorithm

Sources · [AlgorithmBase](../src/uqrl/core/algorithm.py) · [TabularQLearning](../src/uqrl/algorithms/model_free/value_based/q_learning.py) · [Tests](../tests/algorithms/test_tabular_q_learning.py)

Implement `_update(batch)` and call `update(batch)` from outside. The base checks that `in_keys` are present, runs the learning rule and increments `update_count` after a successful call. It can return a TensorDict of metrics or `None`. It does not require an optimiser.

For Q-learning, check the types, ranges, shapes and devices of **the whole batch** before modifying Q. The target, the temporal-difference error and the update are

$$
y = r + \gamma (1-\mathbf{1}_{\mathrm{terminated}})\max_b Q(s',b),
\qquad \delta = y-Q(s,a),
\qquad Q(s,a) \leftarrow Q(s,a)+\eta\delta.
$$

The implementation keeps the future value when truncating by time. If the horizon is part of the task, revisit that choice and consider including the remaining time in the state. The batch updates are applied sequentially. If two rows visit the same cell, the second sees the value updated by the first. The metrics `current_q_value`, `td_target` and `td_error` recover the batch shape.

**Persistence.** The base saves the counter in `state_dict()`. The tabular variant adds a copy of Q and uses `copy_` in `load_state_dict()` because the policies share that tensor. Replacing it with another would leave the policies querying the old table. In a neural variant, also save the weights and, if you plan to resume training, the optimiser state.

**Example variant.** For SARSA, the target uses the policy's next action. Before changing the formula, decide how you will obtain that action. The current batch does not include `("next", "action")`. Sampling it again and then choosing a different one when acting would break the correspondence with the executed experience.

## Collection and training

Sources · [CollectorBase](../src/uqrl/core/collector.py) · [StepCollector](../src/uqrl/collectors/step.py) · [OnlineTrainer](../src/uqrl/trainers/online.py) · [Collector tests](../tests/collectors/test_step.py) · [Trainer tests](../tests/trainers/test_online.py)

A **transition** or *frame* is one environment step. An **episode** ends at `done`. A **batch** is what `collect()` returns and can cross that boundary. An **update** is a successful call to `algorithm.update()`. With a budget of 12 and batches of 5, the sizes are 5, 5 and 2. The algorithm's counter increases three times and Q-learning processes twelve transitions.

### Implementing another collector

- Call the base constructor with environment, policy, budgets and devices. `device` indicates where interaction happens and `storing_device` where the batch is delivered. `StepCollector` requires the environment and execution devices to match.
- Implement `_collect(max_frames)`. The base computes the remaining budget and counts what you return. Deliver between one and `max_frames` transitions, without discarding extras if the simulator produces more. `__iter__` and `__next__` already allow `for batch in collector`.
- In `StepCollector`, `_current` keeps continuity between batches. The policy or `env.rand_action` adds the action. Store a copy of the transition **before** advancing. After an ending, reset the policy memory and the environment. Otherwise, continue from the successor without its reward.
- Keep `collector.reset()` for also resetting the budget. `set_seed` delegates to the environment. `shutdown()` closes the interaction and `collect()` raises `StopIteration` once closed or out of budget.

### Deciding when to learn

`OnlineTrainer.step()` collects one batch and returns the metrics of one update. `train()` consumes the remaining finite budget and stores the non-`None` metrics in a list. Both go through `_update`, which moves the batch to `algorithm.device` and passes it to the algorithm and then to the optional estimator. Place the estimator on that same device and keep the input keys during the update.

With `frames_per_batch=1`, the next decision sees the freshly updated table. With larger batches, the policy chooses every action in the batch before learning from them. Collection uses `torch.no_grad()`. Keep gradient computation enabled in the trainer for future neural algorithms.

**To add replay**, decide which component inserts experiences and which one samples them again. The same record can train a network several times. In the count model, each real observation must increment the posterior only once. If you count buffer samples again, the estimator will look more certain than the evidence justifies.

## Uncertainty estimation

Sources · [UncertaintyBase](../src/uqrl/core/uncertainty.py) · [DirichletTransitionEstimator](../src/uqrl/uncertainty/estimation/bayesian.py) · [Tests](../tests/uncertainty/test_bayesian.py)

Before choosing a representation, write down the variable you care about. Here we estimate the transition distribution $P(S' \mid s,a)$ for each requested action. The posterior over those probabilities does not by itself give a posterior over Q.

| Method or attribute | What it is for |
| --- | --- |
| `target`, `uncertainty_type`, `method` | Identify the uncertain object, its interpretation and the method. They help tell apart estimators whose outputs have similar shapes. |
| `forward(td)` | Required query. In the Dirichlet estimator it reads state and action and writes a copy of the concentrations to `("uncertainty", "alpha")`. |
| `update(batch)` | Incorporates evidence. It also needs `("next", "state")`, even if the arrival is terminal. The base allows omitting it, but the current trainer calls it whenever an estimator is passed. |
| `sample(td, sample_shape)` | Optional. In the Dirichlet estimator it writes probability vectors to `("uncertainty", "samples")`, with shape `[*B, *sample_shape, S]`. Sampling a destination would also require a categorical. |
| `reset()` | Restores the prior when starting another learning run. Resetting after every episode would erase the accumulated evidence. |
| `register_buffer` | Registers `alpha` and the prior so they move with `.to()` and persist with `state_dict()`, without an optimiser. |

In a `[S, A, S]` table, each row `alpha[s, a]` defines a Dirichlet. Each observed transition increments one cell. The implementation validates the indices before writing and uses `index_put_(..., accumulate=True)` to count repetitions within the batch. A batch with three copies of the same transition must take that concentration from 1 to 4.

$$
\alpha_{sas'} = \alpha_{sas'}^{(0)} + N(s,a,s'),
\qquad
m_i = \mathbb E[p_i] = \frac{\alpha_i}{\sum_j \alpha_j}.
$$

The current prior is symmetric and positive over the S destinations, including unreachable ones. With 16 states and prior 1, the total concentration starts at 16. For a variant that knows the geometry, represent the admissible categories explicitly. Putting zeros in `alpha` would break Dirichlet validation.

### Measures and decomposition

[Measures](../src/uqrl/uncertainty/measures/) · [Decompositions](../src/uqrl/uncertainty/decomposition/) · [Analytical tests](../tests/uncertainty/test_measures.py) · [Intervals and distances](../tests/uncertainty/test_transition_metrics.py)

| Question | Function | Shape with `alpha[S, A, S]` |
| --- | --- | --- |
| How spread out is each probability? | `posterior_variance` | `[S, A, S]` |
| How much uncertainty is there when predicting the next state? | `predictive_entropy` | `[S, A]` |
| How much randomness do we expect for given dynamics? | `expected_entropy` | `[S, A]` |
| How much information do we expect to gain by observing the destination? | `mutual_information` | `[S, A]` |
| Which posterior interval contains each probability? | `credible_interval`, `credible_interval_width` | Two bounds or a width of shape `[S, A, S]` |

`entropy_decomposition(alpha)` returns `total`, `aleatoric` and `epistemic` in nats. The total is the entropy of the posterior mean and the aleatoric part is the posterior mean of the entropy. Their difference is the mutual information. Compare `[1, 1]` with `[100, 100]`. The mean prediction is identical and the epistemic uncertainty is lower in the second case.

`variance_decomposition(alpha)` returns the same three keys, but keeps one value per destination. It decomposes the variance of the indicator of reaching each cell. Computing the variance of their numeric identifiers would give different results if the map were renumbered.

The intervals use equal-tailed Beta marginals, computed with SciPy on the CPU outside the gradient graph. The level is marginal per category. A central interval with positive parameters excludes the exact endpoints 0 and 1 in exact arithmetic. Keep this in mind when analysing coverage in a deterministic environment.

**For another estimator**, decide whether the output describes samples, parameters, bounds or a set of distributions. A credal set can expose bounds through `forward` without offering a sampling law. Create measures compatible with that representation. The current manager reads `alpha` and the prior explicitly, so its result logging will also need adapting.

## Evaluation and metrics

Sources · [Evaluator](../src/uqrl/evaluation/evaluator.py) · [Performance](../src/uqrl/evaluation/metrics/performance.py) · [Exact reference](../src/uqrl/evaluation/references/exact.py) · [Tests](../tests/evaluation/)

`evaluate_episode()` resets the policy memory, runs a rollout and summarises undiscounted return, length and stopping cause. `evaluate(n_episodes)` stacks those summaries even if the episodes lasted different lengths. A `cutoff` indicates that the evaluator's limit ran out while the environment was still active. In the current YAML both limits match.

- `mean_return`, `std_return` and `mean_episode_length` reduce the last axis of episodes. With a single sample, the sample standard deviation is undefined. Use `correction=0` if you want the population standard deviation.
- `success_rate` compares the return with a threshold of 1 by default. In FrozenLake, falling and reaching the goal both end the episode, but only the goal gives reward. For a new task, check whether the return really represents success.
- `truncation_rate` and `cutoff_rate` let you distinguish the two limits. A `[seeds, episodes]` tensor returns one number per seed.
- `torch.no_grad()` avoids building the graph during evaluation. If you add dropout or batch normalisation, also decide when to call `eval()` and how to restore training mode.

### Comparing the model with the environment

The following check starts from a real slippery transition. The estimator sees the result of the step and the exact distribution is only used for evaluation.

```python
import torch

from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.references.exact import frozen_lake_transitions
from uqrl.uncertainty.estimation import DirichletTransitionEstimator
from uqrl.uncertainty.measures import kl_divergence, total_variation_distance

env = FrozenLakeEnv(is_slippery=True)
env.set_seed(42)
estimator = DirichletTransitionEstimator(16, 4)
td = env.reset().set("action", torch.tensor(0))
estimator.update(env.step(td))

truth = frozen_lake_transitions(env)[0, 0]
alpha = estimator.alpha[0, 0]
prediction = alpha / alpha.sum()
print("TV:", total_variation_distance(truth, prediction).item())
print("KL:", kl_divergence(truth, prediction).item())
env.close()
```

TV is half the L1 distance and lies between 0 and 1. KL is directional and measured in nats. If the reference gives positive mass to a destination the model assigns zero, KL is infinite. Both functions take normalised probabilities. The reference enumerates the possible turns, adds up those that lead to the same destination and treats terminal cells as absorbing. It measures the dynamics before the time limit.

**To add calibration, Brier or NLL**, store the predictive distribution before incorporating the evaluated experience, or use independent data. With several steps per batch, decide whether you want to evaluate one frozen prediction for the whole batch or update it after each step. The current periodic history does not allow reconstructing the full order of those predictions.

## Experiments and figures

[Configuration](../src/uqrl/utils/configuration.py) · [Manager](../src/uqrl/experiments/manager.py) · [Outputs](../src/uqrl/experiments/artifacts.py) · [GIF](../src/uqrl/experiments/progress.py) · [Tests](../tests/experiments/test_manager.py)

1. [`ExperimentManager.plan(path)`](../src/uqrl/experiments/plan.py) expands the YAML into independent managers. Within each variant, section alternatives and scalar choices form a Cartesian product. Maps and transition triples stay intact. The full plan is validated and deduplicated by configuration ID and seed before execution. `ExperimentManager(path)` accepts a single run. `load_config` reads the resolved settings of a saved run.
2. `run()` looks up the effective configuration and seed under the YAML output directory. A missing run starts training. The evaluation environment and the greedy policy share, respectively, the configuration and the learned table with their training counterparts.
3. `_run()` evaluates at step zero, at each interval and when the budget runs out, even if a short stretch remains. The manager calls `trainer.step()` so it can interleave evaluations. The environment uses a local generator. The policy's tie-breaks use the PyTorch generator. The manager isolates that generator during evaluations and reuses its seeds to compare policies.
4. At each evaluation it saves aggregated metrics and copies of Q and, when applicable, of `alpha`. With `K` evaluations, `history.pt` holds a dictionary of tensors with `q_table[K, S, A]` and optionally `alpha[K, S, A, S]`. Compute `K = 1 + ceil(total_frames / every_frames)`, counting the initial evaluation. The CSV describes the pair and destination selected in the YAML. The history is used for analysis and replays. Resuming a run exactly would also require restoring the collector and the generators, among other state.
5. The manager discards the TD metrics of each step and the individual returns after aggregating them. To study TD errors, keep the return value of `trainer.step()`. To compute intervals over episodes, keep `results` before summarising them. To measure variability across independent training runs, use several seeds.

### Separating training, visualisation and comparison

[`results.py`](../src/uqrl/experiments/results.py) assigns a stable ID to the validated environment, algorithm, policy, training, evaluation and uncertainty settings. The seed names the history file, `history-seed-<seed>.pt`, next to one `config.yaml` shared by all seeds. File names, YAML names and output switches do not affect the ID. Each execution writes under `output_dir/<start time>/per_config/` and hard-links matching runs from earlier executions instead of retraining them. Use a separate output directory when changing the learning code.

The manager registers completed runs before rendering. It reads checkpoint metrics from `history.pt` and derives TV and KL errors from the posterior and the reference dynamics. The configuration's `metrics.csv` contains all its seeds. The execution's `results.csv` adds run metadata. A temporary lock protects both updates, which replace existing rows for the same configuration and seed. The lock disappears on release.

Use `run_plan` to group the requested seeds for `output.plots: mean`. The parent renders `mean_plots/` once all requested histories for a configuration are ready. With `per_seed`, each worker renders its own `plots-seed-<seed>/` directory. Cached histories support either mode. The GIF option saves an episode per seed and adds a policy replay in per-seed plot mode.

[`compare.py`](../examples/frozen_lake/compare.py) builds reports from that CSV. Each curve represents one configuration across seeds. The final tables include both per-configuration statistics and pairwise differences on shared seeds. Use `--reindex` to rebuild the table from complete run folders, including older layouts. See the [commands and output schema](../examples/frozen_lake/README.md#compare-saved-results).

### Adding a figure

See [the public functions](../src/uqrl/evaluation/visualization/__init__.py) and [the seven-figure example](../examples/frozen_lake/plots.py).

| Function | Data it needs |
| --- | --- |
| `plot_learning_curve` | Steps and a series `[K]` or `[seeds, K]`. With several seeds it builds a bootstrap band by resampling whole runs. |
| `plot_uncertainty_curves` | Visits and a decomposition with one value per component at each point. |
| `plot_state_heatmap` | One scalar per cell. Decide whether to aggregate actions by mean, maximum or policy weighting. |
| `plot_action_heatmaps` | A `[S, 4]` table with a common scale and masked terminals. |
| `plot_posterior_distributions`, `plot_credible_interval` | Concentrations `[K, S]` for one pair, the destination index and, optionally, the true probability. Use `[seeds, K, S]` for an equal mixture of the seed posteriors. |
| `plot_visits_uncertainty_error` | Visits, epistemic uncertainty and error with the same dimensions for the pairs studied. |

For a new metric, first test its value on a known case. Then decide whether it can be obtained from `history.pt` or needs new logging. The plotting function returns `Axes` or `Figure`. Add the saving and closing to `save_plots`. A confidence band across training runs and a credible interval over a probability answer different questions.

`save_rollout` uses `env.render(td)` when it returns Pillow images. `save_learning_gif` replays the initial policy, the final one and intermediate changes in the best actions. Its episodes are new simulations with the saved tables. If you change the map or the policy representation, also review the [environment drawing](../src/uqrl/envs/utils/rendering.py) and the GIF's action panel.

## Groups and parallel environments

The core lets you group agents with different spaces without artificially padding their observations. This example has four simulations, three scouts per simulation and a controller with one discrete action.

```python
import torch
from uqrl.core import CompositeSpec, TensorSpec

spec = CompositeSpec({
    "scouts": CompositeSpec({"observation": TensorSpec(shape=(2,))}, shape=(3,)),
    ("controller", "action"): TensorSpec(dtype=torch.long, space=(0, 3)),
})
data = spec.rand(batch_size=(4,))
assert data.batch_size == (4,)
assert data["scouts", "observation"].shape == (4, 3, 2)
assert data["controller", "action"].shape == (4,)
assert spec.is_in(data)
```

This checks the data structure. To train with it you will need to specify what a frame means, when the team terminates and whether a reset affects one agent, one simulation or the whole batch. The current `StepCollector` and `Evaluator` require an environment without batch axes. The former resets when it detects any `done`, and the latter reads scalar reward and flags at the root of the successor. Add tests with two groups of different sizes before changing these rules.

## Extension exercise

**Goal.** Replace ε-greedy with a policy that chooses among the actions with the highest Q and always breaks ties by the lowest index. This shows the effect of tie-breaking without changing learning.

```python
import torch

from uqrl.collectors.step import StepCollector
from uqrl.core import PolicyBase, TensorTree
from uqrl.envs import FrozenLakeEnv


class FirstMaxPolicy(PolicyBase):
    """Choose the first maximum for scalar discrete observations."""

    def __init__(self, table, action_spec):
        super().__init__(in_keys=["observation"], action_spec=action_spec)
        self.table = table

    def forward(self, tensordict: TensorTree) -> TensorTree:
        values = self.table[tensordict["observation"]]
        return tensordict.set(self.action_key, values.argmax(dim=-1))


env = FrozenLakeEnv(desc=("SG",), is_slippery=False)
table = torch.zeros(2, 4)
policy = FirstMaxPolicy(table, env.action_spec)
collector = StepCollector(env, policy, total_frames=2)
try:
    first = collector.collect()
    assert first["action"].item() == 0
    assert first["next", "state"].item() == 0
    table[0, 2] = 1  # Change the shared table without rebuilding the policy.
    second = collector.collect()
    assert second["next", "reward"].item() == 1
finally:
    collector.shutdown()
```

With Q initialised to zero, the fixed tie-break makes the agent ask for left repeatedly from the corner. The example changes Q by hand to show that the policy reads the same table. In an experiment, try this variant as the evaluation policy while training with exploration. Before generalising it, validate indices, shape, device and action-space compatibility as ε-greedy does.

### From prototype to package

1. **Test the piece from Python.** Place it next to its closest variant in `src/uqrl/`. If the only change is how you choose actions, you can keep the environment, the algorithm and the collector.
2. **Write tests in the matching folder under `tests/`.** Include the smallest case you can compute by hand, a batch, invalid inputs and the behaviour after a reset. If there is persistent state, save it and load it again.
3. **Wire up the YAML once it works.** The file currently accepts specific names and the manager imports the classes explicitly. To add another policy, extend the valid fields and names in `validate_config` and its construction in `ExperimentManager._run`. Decide which policy to evaluate and how to rebuild it in the GIF. For another environment, also review the exact reference, the actions, the success criterion and the rendering.
4. **Test the integration.** Check that the visit count matches the training data, that evaluation does not change Q or the posterior, that no run overwrites the previous one and that disabling UQ still works.

```bash
PYTHONPATH=src poetry run python -m pytest -q tests/core tests/experiments
PYTHONPATH=src poetry run python -m pytest -q
```
