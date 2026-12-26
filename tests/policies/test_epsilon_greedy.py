"""Check epsilon-greedy probabilities for scalar and batched observations."""

import pytest
import torch
from tensordict import TensorDict

from uqrl.core import TensorSpec
from uqrl.envs import FrozenLakeEnv
from uqrl.policies.epsilon_greedy import EpsilonGreedyPolicy


@pytest.mark.parametrize("epsilon", [0.0, 0.1, 1.0])
def test_distribution_tracks_shared_table(epsilon):
    env = FrozenLakeEnv()
    table = torch.zeros(16, 4)
    policy = EpsilonGreedyPolicy(table, env.action_spec, epsilon)
    data = env.reset()
    torch.testing.assert_close(
        policy.get_distribution(data).probs, torch.full((4,), 0.25)
    )
    table[0, 2] = 1
    expected = torch.full((4,), epsilon / 4)
    expected[2] += 1 - epsilon
    torch.testing.assert_close(policy.get_distribution(data).probs, expected)


def test_batched_ties_preserve_shape_and_dtype():
    table = torch.tensor([[1, 4, 4, 2], [1, 2, 3, 4]], dtype=torch.float64)
    policy = EpsilonGreedyPolicy(table, TensorSpec(dtype=torch.long, space=(0, 3)))
    data = TensorDict({"observation": torch.tensor([[0, 1]])}, batch_size=(1, 2))
    expected = table.new_tensor(
        [[[0.025, 0.475, 0.475, 0.025], [0.025, 0.025, 0.025, 0.925]]]
    )
    torch.testing.assert_close(policy.get_distribution(data).probs, expected)


@pytest.mark.parametrize("index, error", [(-1, ValueError), (16, IndexError)])
def test_invalid_state_in_batch(index, error):
    env = FrozenLakeEnv(batch_size=(2,))
    policy = EpsilonGreedyPolicy(torch.zeros(16, 4), env.action_spec)
    data = env.reset()
    data["observation"][1] = index
    with pytest.raises(error, match="states"):
        policy.get_distribution(data)
