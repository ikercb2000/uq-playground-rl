# import packages
import torch

# import modules
from uqrl.core import (
    CollectorBase,
    EnvBase,
    PolicyBase,
    TensorTree,
    Device,
)

# step collector class

class StepCollector(CollectorBase):
    """
    Collects the transitions of the interactions between the agent and the environment.
    """
    def __init__(
        self,
        env: EnvBase,
        policy: PolicyBase | None = None,
        *,
        frames_per_batch: int = 1,
        total_frames: int | None = None,
        device: Device | None = None,
        storing_device: Device | None = None,
    ) -> None:
        super().__init__(
            env=env,
            policy=policy,
            frames_per_batch=frames_per_batch,
            total_frames=total_frames,
            device=device,
            storing_device=storing_device,
        )
        if env.batch_size:
            raise ValueError("StepCollector requires an unbatched environment (batch_size=()).")
        if env.device != self.device:
            raise ValueError(
                f"Environment device ({env.device}) must match collector device ({self.device})."
            )

        # Remember where to resume after the last batch.
        self._current: TensorTree | None = None

    def reset(self) -> TensorTree:
        self._current = super().reset()
        return self._current

    @torch.no_grad()
    def _collect(self, max_frames: int) -> TensorTree:
        """Collect consecutive steps, starting new episodes as needed."""
        if self._current is None:
            self._current = self.env.reset()  # Initialise if there is no previous state.

        act = self.env.rand_action if self.policy is None else self.policy
        steps = []
        for _ in range(max_frames):
            # Add the action to the current state before stepping.
            step_input = act(self._current)
            transition = self.env.step(step_input)
            steps.append(transition.clone())

            # Check the result of this step, including nested groups as in rollout.
            successor = transition["next"]
            episode_done = any(
                successor[key].any()
                for key in self.env.done_keys
                if (key if isinstance(key, str) else key[-1]) == "done"
            )
            if episode_done:
                # Restart the episode without resetting the frame budget.
                if self.policy is not None:
                    self.policy.reset()
                self._current = self.env.reset()
            else:
                self._current = successor.exclude(*self.env.reward_keys)

        return torch.stack(steps, dim=0)
