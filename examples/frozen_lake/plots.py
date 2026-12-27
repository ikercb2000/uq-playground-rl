"""Generate seven reproducible RL and uncertainty figures on FrozenLake."""

from pathlib import Path

import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from uqrl.algorithms.model_free.value_based.q_learning import TabularQLearning
from uqrl.collectors.step import StepCollector
from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.evaluator import Evaluator
from uqrl.evaluation.metrics import success_rate
from uqrl.evaluation.visualization import (
    plot_action_heatmaps,
    plot_credible_interval,
    plot_learning_curve,
    plot_posterior_distributions,
    plot_state_heatmap,
    plot_uncertainty_curves,
    plot_visits_uncertainty_error,
)
from uqrl.policies.epsilon_greedy import EpsilonGreedyPolicy
from uqrl.trainers.online import OnlineTrainer
from uqrl.uncertainty.decomposition import entropy_decomposition
from uqrl.uncertainty.estimation import DirichletTransitionEstimator
from uqrl.uncertainty.measures import total_variation_distance

OUTPUT = Path(__file__).parent / "assets" / "plots"


def save(fig: Figure, name: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{name}.png", dpi=150)
    plt.close(fig)
    print(f"Saved {name}", flush=True)


def learning_run(seed: int, frames: torch.Tensor) -> torch.Tensor:
    """Evaluate the same Q-table throughout one deterministic training run."""
    torch.manual_seed(seed)
    env = FrozenLakeEnv(is_slippery=False)
    test_env = FrozenLakeEnv(is_slippery=False)
    learner = TabularQLearning(
        in_keys=[
            "state",
            "action",
            ("next", "state"),
            ("next", "reward"),
            ("next", "terminated"),
        ],
        n_states=16,
        n_actions=4,
        learning_rate=0.5,
        gamma=0.99,
    )
    policy = EpsilonGreedyPolicy(learner.q_table, env.action_spec, epsilon=0.2)
    greedy = EpsilonGreedyPolicy(learner.q_table, test_env.action_spec, epsilon=0)
    collector = StepCollector(env, policy, total_frames=int(frames[-1]))
    trainer = OnlineTrainer(collector, learner)
    evaluator = Evaluator(test_env, greedy, max_steps=30)
    rates = []
    try:
        for checkpoint in frames.tolist():
            while collector.frames_collected < checkpoint:
                trainer.step()
            # Evaluation must not change the random choices during training.
            with torch.random.fork_rng(devices=[]):
                rates.append(success_rate(evaluator.evaluate(12)))
    finally:
        collector.shutdown()
        test_env.close()
    return torch.stack(rates)


def posterior_plots() -> None:
    """Repeat left at the top-left corner, where two directions hit walls."""
    env = FrozenLakeEnv(batch_size=(1000,), is_slippery=True)
    env.set_seed(42)
    data = env.reset()
    data["action"] = torch.zeros(env.batch_size, dtype=torch.long)
    batch = env.step(data)
    env.close()

    visits = torch.tensor([0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
    estimator = DirichletTransitionEstimator(16, 4)
    previous = 0
    history = []
    for n in visits.tolist():
        if n > previous:
            estimator.update(batch[previous:n])
        history.append(estimator.alpha[0, 0].clone())
        previous = n
    alpha = torch.stack(history)
    save(
        plot_uncertainty_curves(visits, entropy_decomposition(alpha)).figure,
        "02_uncertainty",
    )
    selected = [0, 4, 7, 10]
    save(
        plot_posterior_distributions(
            visits[selected], alpha[selected], 0, truth=2 / 3
        ).figure,
        "05_posterior",
    )
    save(plot_credible_interval(visits, alpha, 0, truth=2 / 3).figure, "06_interval")


def spatial_plots() -> None:
    """Measure exploration under a uniformly random policy on slippery ice."""
    env = FrozenLakeEnv(is_slippery=True)
    collector = StepCollector(env, frames_per_batch=3000)
    collector.set_seed(42)
    estimator = DirichletTransitionEstimator(16, 4)
    try:
        estimator.update(collector.collect())
    finally:
        collector.shutdown()
    alpha = estimator.alpha
    visits = (alpha - estimator.prior).sum(-1)
    parts = entropy_decomposition(alpha)
    epistemic = parts["epistemic"]
    active = torch.tensor([tile in "SF" for tile in "".join(env.desc)])

    # Enumerate left, straight and right slips. At walls outcomes can coincide.
    truth = torch.zeros_like(alpha)
    offsets = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    for state in range(16):
        row, col = divmod(state, 4)
        for action in range(4):
            for turn in (-1, 0, 1):
                dr, dc = offsets[(action + turn) % 4]
                r = min(3, max(0, row + dr))
                c = min(3, max(0, col + dc))
                truth[state, action, 4 * r + c] += 1 / 3
    error = total_variation_distance(truth, alpha / alpha.sum(-1, keepdim=True))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    fig.suptitle("Slippery lake  /  3,000 random steps", weight="bold", fontsize=15)
    for ax, (values, title, unit, fmt) in zip(
        axes.flat,
        [
            (visits.sum(-1), "Visits", "Count", ".0f"),
            (epistemic.mean(-1), "Mean epistemic uncertainty", "Nats", ".3f"),
            (parts["aleatoric"].mean(-1), "Mean aleatoric uncertainty", "Nats", ".2f"),
            (error.mean(-1), "Mean transition error", "TV distance", ".2f"),
        ],
        strict=True,
    ):
        plot_state_heatmap(values, env.desc, title=title, label=unit, fmt=fmt, ax=ax)
    save(fig, "03_states")
    save(
        plot_action_heatmaps(
            epistemic,
            env.desc,
            title="Epistemic uncertainty by action",
            label="Nats",
            fmt=".3f",
        ),
        "04_actions",
    )
    save(
        plot_visits_uncertainty_error(
            visits[active], epistemic[active], error[active]
        ).figure,
        "07_visits_error",
    )


if __name__ == "__main__":
    posterior_plots()
    spatial_plots()
    frames = torch.arange(0, 1501, 150)
    runs = torch.stack([learning_run(seed, frames) for seed in range(5)])
    ax = plot_learning_curve(
        frames, runs, ylabel="Success rate", label="Greedy evaluation", show_runs=True
    )
    ax.set_title("Q-learning on deterministic ice", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.02), frameon=False, ncols=2)
    ax.set_ylim(-0.03, 1.16)
    save(ax.figure, "01_learning")
