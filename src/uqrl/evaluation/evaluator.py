# import packages
import torch
from tensordict import TensorDict

# import modules
from uqrl.core import (
    EnvBase,
    PolicyBase,
    TensorTree,
)


class Evaluator:
    """Summarize policy rollouts in an unbatched environment with scalar rewards."""

    def __init__(
        self,
        env: EnvBase,
        policy: PolicyBase,
        *,
        max_steps: int = 100,
    ) -> None:
        if env.batch_size:
            raise ValueError("Evaluator requires an unbatched environment (batch_size=()).")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError("max_steps must be an integer.")
        if max_steps < 1:
            raise ValueError("max_steps must be positive.")
        self.env = env
        self.policy = policy
        self.max_steps = max_steps  # Limit execution even when the environment has no limit.

    @torch.no_grad()
    def evaluate_episode(self) -> TensorTree:
        """Return the episode return, length and reason for stopping."""
        self.policy.reset()
        trajectory = self.env.rollout(
            max_steps=self.max_steps,
            policy=self.policy,
            break_when_any_done=True,
        )
        final = trajectory["next"][-1]
        return TensorDict(
            {
                "episode_return": trajectory["next", "reward"].sum(),
                "episode_length": trajectory.batch_size[0],
                "terminated": final["terminated"],
                "truncated": final["truncated"],
                # Rollout stops on done or when the evaluator runs out of steps.
                "cutoff": ~final["done"],
            },
            batch_size=[],
            device=self.env.device,
        )

    @torch.no_grad()
    def evaluate(self, n_episodes: int) -> TensorTree:
        """Stack one summary per episode along the first batch dimension."""
        if isinstance(n_episodes, bool) or not isinstance(n_episodes, int):
            raise TypeError("n_episodes must be an integer.")
        if n_episodes < 1:
            raise ValueError("n_episodes must be positive.")
        episode_results = []
        for _ in range(n_episodes):
            result = self.evaluate_episode()
            episode_results.append(result)
        return torch.stack(episode_results, dim=0)
