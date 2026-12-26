"""Check episode boundaries and continuity between collected batches."""

from unittest.mock import patch

import torch

from uqrl.collectors.step import StepCollector
from uqrl.envs import FrozenLakeEnv
from uqrl.policies.epsilon_greedy import EpsilonGreedyPolicy


def test_random_actions_restart_after_truncation():
    env = FrozenLakeEnv(max_steps=1)
    collector = StepCollector(env, frames_per_batch=3)
    batch = collector.collect()

    assert batch["step_count"].tolist() == [0, 0, 0]
    assert batch["next", "truncated"].all()
    assert collector.frames_collected == 3


def test_terminal_step_is_saved_and_next_episode_starts_immediately():
    env = FrozenLakeEnv(desc=("SFG",), is_slippery=False)
    table = torch.zeros(3, 4)
    table[:, 2] = 1  # Always move right.
    policy = EpsilonGreedyPolicy(table, env.action_spec, epsilon=0.0)
    collector = StepCollector(env, policy, frames_per_batch=3, total_frames=4)

    with patch.object(policy, "reset", wraps=policy.reset) as reset:
        first = collector.collect()
        reset.assert_called_once_with()
        second = collector.collect()
        assert reset.call_count == 2

    assert first["state"].tolist() == [0, 1, 0]
    assert first["next", "state"].tolist() == [1, 2, 1]
    assert first["next", "terminated"].tolist() == [False, True, False]
    assert second["state"].tolist() == [1]
    assert second["next", "reward"].item() == 1
    assert collector.frames_collected == 4
