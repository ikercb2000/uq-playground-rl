# import packages
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Self
import torch

# import modules
from .specs import CompositeSpec, TensorSpec
from .types import Device, NestedKey, Shape, TensorTree

# auxiliary CompositeSpec normalisation function
def tree(
    name: str, 
    spec: CompositeSpec | TensorSpec | None,
    device: Device
)-> CompositeSpec:
    if isinstance(spec, CompositeSpec):
        return spec.to(device)
    return CompositeSpec({name: spec} if spec else {}, device=device)

# environment base abstract class
class EnvBase(ABC):
    """Separate environment dynamics from action selection."""
    def __init__(
        self,
        *,
        device: Device = "cpu",
        batch_size: Shape = (),
        observation_spec: CompositeSpec | TensorSpec | None = None,
        action_spec: CompositeSpec | TensorSpec | None = None,
        reward_spec: CompositeSpec | TensorSpec | None = None,
        state_spec: CompositeSpec | TensorSpec | None = None,
        done_spec: CompositeSpec | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.batch_size = torch.Size(batch_size) # dimensions of episodes (vector) and agents (matrix)
        self._closed = False # has interaction with env finished
        self._generator = None # local random number generator
        self.observation_spec = tree("observation", observation_spec, self.device)
        self.state_spec = tree("state", state_spec, self.device)
        self.action_spec = tree("action", action_spec, self.device)
        self.reward_spec = tree("reward", reward_spec or TensorSpec(), self.device)
        if done_spec is None: # define some spec for finish if it does not exist
            done_spec = CompositeSpec(
                {
                    key: TensorSpec(dtype=torch.bool)
                    for key in ("terminated", "truncated", "done")
                }
            )
        self.done_spec = done_spec.to(self.device)

    @property
    def input_spec(self) -> CompositeSpec:
        """Returns which specifications do state and action need."""
        return CompositeSpec(
            {"state": self.state_spec, "action": self.action_spec},
            shape=self.batch_size,
            device=self.device,
        )

    @property
    def output_spec(self) -> CompositeSpec:
        """Returns specification of information needed produced after action."""
        return CompositeSpec(
            {
                "observation": self.observation_spec,
                "state": self.state_spec,
                "reward": self.reward_spec,
                "done": self.done_spec,
            },
            shape=self.batch_size,
            device=self.device,
        )

    @property
    def observation_keys(self) -> list[NestedKey]:
        return self.observation_spec.keys(True, True)

    @property
    def action_keys(self) -> list[NestedKey]:
        return self.action_spec.keys(True, True)

    @property
    def reward_keys(self) -> list[NestedKey]:
        return self.reward_spec.keys(True, True)

    @property
    def done_keys(self) -> list[NestedKey]:
        return self.done_spec.keys(True, True)

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _check(self, data: TensorTree | None) -> None: # check closure and size
        if self.is_closed:
            raise RuntimeError("Environment is closed")
        if data is not None and data.batch_size != self.batch_size:
            raise ValueError(
                f"Expected batch size {self.batch_size}, got {data.batch_size}"
            )

    def _complete_flags(self, data: TensorTree) -> TensorTree:
        """Record the causes of the episode ending inside current tensor information."""
        self._check(data)
        # Missing termination causes default to False.
        flags = self.done_spec.zero(self.batch_size)
        for key in self.done_keys:
            value = data.get(key, None)
            if value is not None:
                if value.dtype != torch.bool or value.shape != flags[key].shape:
                    raise ValueError(
                        f"Expected a boolean flag of shape {flags[key].shape} for {key}"
                    )
                flags.set(key, value)

        # Derive done only after both causes are available in every group.
        for key in self.done_keys:
            path = (key,) if isinstance(key, str) else key
            if path[-1] == "done":
                # For ("agents", "done"), read both causes from "agents".
                group = flags[path[:-1]] if len(path) > 1 else flags
                done = group["terminated"] | group["truncated"]
                if data.get(key, None) is not None and not torch.equal(data[key], done):
                    raise ValueError(f"{key} must equal terminated OR truncated")
                group["done"] = done
        data.update(flags)
        return data

    def reset(self, tensordict: TensorTree | None = None) -> TensorTree:
        """Initialize an episode and fill missing flags with false."""
        self._check(tensordict)
        return self._complete_flags(self._reset(tensordict))

    def step(self, tensordict: TensorTree) -> TensorTree:
        """Attach the successor to the supplied transition under 'next'."""
        self._check(tensordict)
        # Check all groups before advancing the simulator.
        for key in self.action_keys:
            if tensordict.get(key, None) is None:
                raise KeyError(key)
        successor = self._complete_flags(self._step(tensordict))
        # create level next with sublevels with the features of the information tensor
        return tensordict.set("next", successor)
    

    def set_seed(self, seed: int) -> int:
        """Seed local random actions and simulator randomness."""
        self._generator = torch.Generator(device=self.device).manual_seed(seed)
        # The simulator may use its own random number generator.
        self._set_seed(seed)
        return seed

    def rand_action(self, tensordict: TensorTree | None = None) -> TensorTree:
        """Populate all action groups without removing other existing inputs in tensor."""
        self._check(tensordict)
        actions = self.action_spec.rand(self.batch_size, generator=self._generator)
        if tensordict is None:
            return actions
        tensordict.update(actions)
        return tensordict # returns tensor with random action but unexecuted

    def rand_step(self, tensordict: TensorTree | None = None) -> TensorTree:
        """Take a random step, resetting first if no input is supplied."""
        if tensordict is None:
            tensordict = self.reset()
        return self.step(self.rand_action(tensordict)) # executes random action

    def rollout(
        self,
        max_steps: int,
        policy: Callable[[TensorTree], TensorTree] | None = None,
        *,
        tensordict: TensorTree | None = None,
        break_when_any_done: bool = True,
    ) -> TensorTree:
        """Execute multiple transitions in environment and save all inside a unique
        TensorDict (generates trajectory).
        """
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        current = self.reset() if tensordict is None else tensordict # choose reset start if not start
        act = self.rand_action if policy is None else policy # choose random policy if not policy
        steps = []
        for _ in range(max_steps):
            transition = self.step(act(current))
            # Keep a snapshot in case later steps reuse the same tensors.
            steps.append(transition.clone())
            successor = transition["next"]
            if break_when_any_done and any(
                successor[key].any()
                for key in self.done_keys
                if (key if isinstance(key, str) else key[-1]) == "done"
            ):
                break
            # The reward belongs to the step we just recorded, so eliminate reward already saved
            # to keep format of tensor information of every transition
            current = successor.exclude(*self.reward_keys)
        # Append time after the environment axes, e.g. [envs, steps].
        return torch.stack(steps, dim=len(self.batch_size))

    def close(self) -> None:
        """Mark the environment closed. Subclasses may release resources."""
        self._closed = True

    def to(self, device: Device) -> Self:
        """Move specs in place. Extend for simulator-specific buffers."""
        device = torch.device(device)
        if self.device != device:
            # A generator is tied to the device it was created on.
            self._generator = None
        self.device = device
        self.observation_spec = self.observation_spec.to(device)
        self.state_spec = self.state_spec.to(device)
        self.action_spec = self.action_spec.to(device)
        self.reward_spec = self.reward_spec.to(device)
        self.done_spec = self.done_spec.to(device)
        return self

    @abstractmethod
    def _reset(self, tensordict: TensorTree | None) -> TensorTree:
        """Return the initial observation and any explicit state."""

    @abstractmethod
    def _step(self, tensordict: TensorTree) -> TensorTree:
        """Return a fresh successor including reward and termination causes."""

    @abstractmethod
    def _set_seed(self, seed: int) -> None:
        """Seed simulator-specific randomness."""
