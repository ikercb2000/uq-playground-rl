# Learning-rate sweep: separate vs uncertainty-aware exploration

The first comparison (6 seeds, `learning_rate: 0.5`) suggested that the
uncertainty-aware policy beat epsilon-greedy: final success 0.60 vs 0.40.
This sweep checks whether that holds for other learning rates and more seeds.

**Short answer: no.** The gap at 0.5 reverses at lower learning rates. At 0.05,
0.1 and 0.2, epsilon-greedy with a separate Dirichlet estimator is clearly
better (0.65–0.71 vs 0.37–0.51 exact success probability). Comparing each policy
at its own best learning rate, separate is ahead by 0.16. The earlier result came
from a learning rate that was too high for epsilon-greedy. It was not evidence
that the posterior-driven exploration helps.

## Setup

This section describes a historical study. The [current workflow](README.md#run-a-grid-of-configurations)
stores every learning rate directly under `runs/` with a configuration ID.
Use [the comparison filters](README.md#compare-saved-results) to select saved configurations.
The generated report uses sampled success rates. The exact probabilities below
come from the additional analysis of the saved Q-tables.

The historical sweep used the two policy settings now in [experiment.yaml](experiment.yaml) with the following overrides.

| Setting | Values |
| --- | --- |
| `algorithm.learning_rate` | 0.01, 0.05, 0.1, 0.2, 0.5 |
| `seed` | 42, 197, 623, 158, 24, 740 (the original six) and 1–14 |
| `name` | `separate_lr<lr>` / `optimistic_lr<lr>`, with `_` for the decimal point (`separate_lr0_05`) |
| `output_dir` | `runs` in the current layout |
| `output` | plots, images and GIFs disabled |

The shared settings were held fixed throughout the sweep.

- slippery 4×4 map, 50,000 training frames, γ = 0.99;
- epsilon = 0.2 for the separate policy;
- `bonus: epistemic` and β = 1 for the optimistic policy;
- Dirichlet prior 1.0.

That makes 2 × 5 × 20 = 200 independent runs. The six original seeds at
lr = 0.5 reproduce the earlier `final_metrics.csv` exactly.

### Metric: exact success probability

`success_rate` in `metrics.csv` is estimated from 100 episodes, which has a
standard error of about 0.05. The summary below uses a noise-free quantity
instead. For every Q-table snapshot in `history.pt`, the greedy policy is
evaluated exactly against the true FrozenLake dynamics
(`frozen_lake_transitions`). The result is the probability of reaching the goal
from the start within 100 steps. Tied greedy actions are split uniformly, as in
`EpsilonGreedyPolicy`.

The reference is the greedy policy of Q\* from value iteration with γ = 0.99.
It reaches the goal with probability **0.740**. Averaged over all runs, the
100-episode estimate agrees with the exact value to within 0.01.

Other quantities in the table:

- **Optimal policy**: share of seeds whose final greedy action is optimal in all
  11 non-terminal states.
- **Changes**: how many of the last 10 checkpoints changed the greedy action set
  in at least one non-terminal state. In s6, LEFT and RIGHT are exactly tied in
  Q\*, so a flip between them counts as a change but costs nothing.
- **Eval sd**: standard deviation of the 100-episode success rate over the
  last 10 checkpoints. It shows how much a single snapshot can mislead.
- **Rare pairs**: number of the 44 non-terminal (s, a) pairs with fewer than 100
  visits after training.
- **p**: permutation test on final exact success, optimistic vs separate, at the
  same learning rate.

## Results

Means over 20 seeds. The 95 % bootstrap interval is in brackets.

| lr | Policy | Exact success, final | Last 10 ckpts | Best ckpt | Optimal policy | Changes | Eval sd | Rare pairs | p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01 | separate | 0.14 [0.11, 0.17] | 0.13 | 0.14 | 0 % | 0.3 | 0.01 | 16.0 | |
| 0.01 | optimistic | 0.17 [0.13, 0.21] | 0.17 | 0.32 | 0 % | 0.2 | 0.00 | 8.7 | 0.34 |
| 0.05 | separate | **0.70** [0.66, 0.73] | 0.68 | 0.70 | 15 % | 1.5 | 0.03 | 11.9 | |
| 0.05 | optimistic | 0.37 [0.30, 0.45] | 0.37 | 0.39 | 0 % | 0.3 | 0.00 | 17.5 | < 0.001 |
| 0.1 | separate | **0.71** [0.69, 0.73] | **0.72** | 0.74 | 50 % | 4.3 | 0.04 | 9.3 | |
| 0.1 | optimistic | 0.46 [0.40, 0.51] | 0.46 | 0.47 | 0 % | 0.5 | 0.01 | 20.5 | < 0.001 |
| 0.2 | separate | 0.65 [0.61, 0.69] | 0.67 | 0.74 | 45 % | 7.7 | 0.12 | 7.4 | |
| 0.2 | optimistic | 0.51 [0.45, 0.56] | 0.51 | 0.52 | 0 % | 1.3 | 0.01 | 22.5 | < 0.001 |
| 0.5 | separate | 0.46 [0.35, 0.57] | 0.48 | 0.74 | 15 % | 9.4 | 0.23 | 4.3 | |
| 0.5 | optimistic | 0.55 [0.47, 0.62] | 0.56 | 0.62 | 20 % | 3.7 | 0.05 | 21.9 | 0.22 |

![Final exact success against learning rate](assets/lr_sweep/final_success_vs_lr.png)

![Learning curves for each learning rate](assets/lr_sweep/learning_curves_by_lr.png)

![Stability, value bias and coverage against learning rate](assets/lr_sweep/stability_bias_coverage.png)

## Interpretation

### Epsilon-greedy has a clear sweet spot at lr ≈ 0.05–0.1

- **lr = 0.01 is too slow.** After 50k frames the start-state value is still
  about 0.46 below V\*(s0) = 0.54, and no seed gets within 90 % of the optimum.
- **lr = 0.05–0.1 works well.** Final success is 0.70–0.71, close to the 0.74
  optimum. At 0.1, 17 of 20 seeds are at 0.67 or above and half of the final
  policies are exactly optimal. The value at s0 is essentially unbiased
  (+0.01). Median frames to reach 90 % of the optimum: 37.5k at 0.05, 18.5k at
  0.1.
- **lr = 0.2–0.5 learns faster but cannot settle.** 90 % of the optimum is
  reached at a median of 6.5k frames for lr = 0.5. However, each update moves Q
  by up to half the TD error. On slippery ice that noise is larger than the
  gaps between actions, so the greedy policy changes at nearly every checkpoint
  (9.4 of 10). The best checkpoint of every lr = 0.5 seed hits 0.74, yet the
  final snapshot ranges from 0.00 to 0.74. A 100-episode evaluation of one
  snapshot varies by sd ≈ 0.23. This explains the poor separate result in the
  original 6-seed comparison.

### The uncertainty-aware policy locks in early, worse at low learning rates

At every learning rate the optimistic policy stops changing its greedy policy
(eval sd ≤ 0.05), and it leaves about 20 of the 44 non-terminal pairs with fewer
than 100 visits. Few of its runs ever get within 90 % of the optimum: 0, 1, 1,
3 and 8 of 20 seeds, from lr = 0.01 to 0.5. Only at lr = 0.5 does any final
policy turn out optimal. Its final
success is spread widely between seeds, from 0.16 to 0.64 at lr = 0.1.

The mechanism follows from the scale of the bonus:

1. An untried pair has a Dirichlet(1, …, 1) posterior over 16 successors. Its
   epistemic term (expected information gain) is 0.39 nats, the value logged at
   frame 0. This is the largest bonus any action can ever get, and it shrinks
   roughly as 1/n with visits.
2. Q starts at 0, and the reward is sparse. Early on, all actions have equal Q,
   and the bonus spreads visits around while no value has propagated yet.
3. Once one action's Q exceeds the remaining bonuses, the other actions are
   never chosen again (epsilon = 0). Their Q stays near 0, so the error is
   never corrected. The start state alone shows this: only 15–40 % of
   optimistic runs end with the optimal LEFT at s0, against 95–100 % for
   separate at lr = 0.05–0.1. Optimistic runs whose start action is not LEFT are
   noticeably worse.

The lower the learning rate, the slower Q grows and the more of this lock-in
happens before any real value is known. That is why the optimistic curve rises
with lr, the opposite of epsilon-greedy. A plausible reading of its better result
at lr = 0.5 is that high-lr noise in Q causes occasional policy switches (3.7
changes in the last 10 checkpoints, against ≤ 1.3 at lower rates). Those switches
act as accidental exploration.

There is also a conceptual reason. The bonus measures uncertainty about the
transition distribution P(s′ | s, a), but Q-learning never uses that model to
compute values. Reducing model uncertainty therefore does not reduce
uncertainty about Q. In this setting the bonus does not direct exploration
towards actions that might have higher value.

### lr = 0.5 alone gave the wrong conclusion

At lr = 0.5 the optimistic policy is ahead by 0.09, but with 20 seeds that
difference is not significant (p = 0.22). It was the only learning rate at
which the optimistic policy was ahead at all. With each policy at its own best
learning rate (separate 0.1, optimistic 0.5), separate wins by **0.16**
(0.71 vs 0.55, permutation p < 0.001).

## Caveats

- Only the learning rate varied. β = 1, epsilon = 0.2, the epistemic bonus,
  the prior of 1.0 and the 50k-frame budget were all fixed. The optimistic
  policy might do better with a larger β, a count bonus (which decays as
  1/√n), optimistic Q initialisation or a small residual epsilon. Separate might
  do better with a decaying learning rate.
- Exact success measures the greedy policy only. It does not capture return
  during training.
- One map, one environment. The lock-in mechanism depends on sparse reward and
  Q initialised at zero.

## Files

- Current runs use `runs/<configuration>/seed_<seed>/` (ignored by Git), each
  with `config.yaml` and `history.pt`. The configuration holds one shared `metrics.csv`.
- Figures: [assets/lr_sweep/](assets/lr_sweep/).
