"""Check online learning and the boundary between collection and updates."""

from unittest.mock import Mock

import pytest
import torch

from uqrl.algorithms.model_free.value_based.q_learning import TabularQLearning
from uqrl.collectors.step import StepCollector
from uqrl.core import AlgorithmBase
from uqrl.envs import FrozenLakeEnv
from uqrl.policies.epsilon_greedy import EpsilonGreedyPolicy
from uqrl.trainers.online import OnlineTrainer


def test_train_continues_after_step_and_uses_partial_final_batch():
    env = FrozenLakeEnv(desc=("SFG",), is_slippery=False)
    algorithm = TabularQLearning(
        in_keys=["state", "action", ("next", "state"), ("next", "reward"), ("next", "terminated")],
        n_states=3,
        n_actions=4,
        learning_rate=1.0,
        gamma=0.9,
    )
    algorithm.q_table[:, 2] = 0.1  # Prefer moving right.
    policy = EpsilonGreedyPolicy(algorithm.q_table, env.action_spec, epsilon=0.0)
    collector = StepCollector(env, policy, frames_per_batch=2, total_frames=5)
    trainer = OnlineTrainer(collector, algorithm)

    assert trainer.step().batch_size == (2,)
    assert algorithm.q_table[1, 2].item() == 1
    assert [metrics.batch_size for metrics in trainer.train()] == [(2,), (1,)]
    assert collector.frames_collected == 5
    assert algorithm.update_count == 3
    assert trainer.train() == []


def test_step_passes_transferred_batch_and_train_skips_missing_metrics():
    collector = StepCollector(FrozenLakeEnv(), total_frames=2)
    algorithm = Mock(spec=AlgorithmBase, device=torch.device("meta"))
    algorithm.update.return_value = None
    trainer = OnlineTrainer(collector, algorithm)

    assert trainer.step() is None
    assert trainer.train() == []
    assert algorithm.update.call_count == 2
    for call in algorithm.update.call_args_list:
        assert call.args[0]["state"].device == algorithm.device


def test_train_propagates_algorithm_stop_iteration():
    collector = StepCollector(FrozenLakeEnv(), total_frames=1)
    algorithm = Mock(spec=AlgorithmBase, device=torch.device("cpu"))
    algorithm.update.side_effect = StopIteration("learning failed")
    with pytest.raises(StopIteration, match="learning failed"):
        OnlineTrainer(collector, algorithm).train()
