"""Test episode statistics and the FrozenLake success criterion."""

import pytest
import torch
from tensordict import TensorDict

from uqrl.envs import FrozenLakeEnv
from uqrl.evaluation.evaluator import Evaluator
from uqrl.evaluation.metrics import (
    cutoff_rate,
    mean_episode_length,
    mean_return,
    std_return,
    success_rate,
    truncation_rate,
)
from uqrl.policies.epsilon_greedy import EpsilonGreedyPolicy


def test_performance_preserves_seed_axis():
    results = TensorDict(
        {
            "episode_return": torch.tensor([[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]]),
            "episode_length": torch.tensor([[1, 2, 3], [4, 4, 4]]),
            "truncated": torch.tensor([[True, False, False], [False] * 3]),
            "cutoff": torch.tensor([[False] * 3, [True] * 3]),
        },
        batch_size=[2, 3],
    )
    torch.testing.assert_close(mean_return(results), torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(std_return(results), torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(mean_episode_length(results), torch.tensor([2.0, 4.0]))
    torch.testing.assert_close(
        success_rate(results, threshold=2), torch.tensor([1 / 3, 0.0])
    )
    torch.testing.assert_close(truncation_rate(results), torch.tensor([1 / 3, 0.0]))
    torch.testing.assert_close(cutoff_rate(results), torch.tensor([0.0, 1.0]))


@pytest.mark.parametrize("row, success", [("SG", 1), ("SHG", 0)])
def test_frozen_lake_termination_is_not_always_success(row, success):
    env = FrozenLakeEnv(desc=(row,), is_slippery=False)
    table = torch.zeros(len(row), 4)
    table[:, 2] = 1
    policy = EpsilonGreedyPolicy(table, env.action_spec, epsilon=0.0)
    results = Evaluator(env, policy).evaluate(1)
    assert results["terminated"].all()
    assert success_rate(results).item() == success
    assert std_return(results, correction=0).item() == 0
    with pytest.raises(ValueError):
        std_return(results)


def test_empty_episode_axis():
    with pytest.raises(ValueError, match="episode axis"):
        mean_return(TensorDict({"episode_return": torch.empty(0)}, batch_size=[0]))
