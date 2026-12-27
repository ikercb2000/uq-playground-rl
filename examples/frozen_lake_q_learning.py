"""Train tabular Q-learning and compare the greedy policy before and after."""

import torch

from uqrl.algorithms.model_free.value_based.q_learning import TabularQLearning
from uqrl.collectors.step import StepCollector
from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.evaluator import Evaluator
from uqrl.evaluation.metrics import mean_episode_length, success_rate
from uqrl.policies.epsilon_greedy import EpsilonGreedyPolicy
from uqrl.trainers.online import OnlineTrainer


def evaluate(evaluator: Evaluator, label: str) -> None:
    # Tie-breaking also uses randomness. Keep evaluation independent of training.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        results = evaluator.evaluate(n_episodes=100)
    print(
        f"{label:>6} | success {success_rate(results).item():6.1%}"
        f" | mean steps {mean_episode_length(results).item():5.2f}"
    )


def main() -> None:
    """Learn a route across the default 4 x 4 lake without slipping."""
    torch.manual_seed(42)
    env = FrozenLakeEnv(is_slippery=False)
    eval_env = FrozenLakeEnv(is_slippery=False)
    algorithm = TabularQLearning(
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

    # Both policies see the same Q-table, but only one explores deliberately.
    train_policy = EpsilonGreedyPolicy(algorithm.q_table, env.action_spec, epsilon=0.2)
    eval_policy = EpsilonGreedyPolicy(
        algorithm.q_table, eval_env.action_spec, epsilon=0.0
    )
    collector = StepCollector(env, train_policy, frames_per_batch=1, total_frames=3000)
    trainer = OnlineTrainer(collector, algorithm)
    evaluator = Evaluator(eval_env, eval_policy)

    try:
        evaluate(evaluator, "Before")
        trainer.train()
        evaluate(evaluator, "After")
        print(f"Updates: {algorithm.update_count}")
        print(
            "Q(start) [left, down, right, up]:", algorithm.q_table[env.start].tolist()
        )

        trajectory = eval_env.rollout(100, policy=eval_policy)
        route = [eval_env.start, *trajectory["next", "state"].tolist()]
        print("Greedy route:", " -> ".join(map(str, route)))
    finally:
        collector.shutdown()
        eval_env.close()


if __name__ == "__main__":
    main()
