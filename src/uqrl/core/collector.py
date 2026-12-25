# import packages
from abc import ABC, abstractmethod
from typing import Self
import torch

# import modules
from .env import EnvBase
from .policy import PolicyBase
from .types import Device, TensorTree


class CollectorBase(ABC):
    """
    Iterate over batches with a shared transition budget. Retrieves interactions
    between agents and environment.
    """
    def __init__(
        self,
        env: EnvBase,
        policy: PolicyBase | None = None,
        *,
        frames_per_batch: int, # max transitions per batch
        total_frames: int | None = None, # max total transitions
        device: Device | None = None, # device where we execute
        storing_device: Device | None = None, # device where we store batches
    ) -> None:
        if frames_per_batch < 1 or (total_frames is not None and total_frames < 0):
            raise ValueError("Invalid frame budget")
        self.env = env
        self.policy = policy
        self.frames_per_batch = frames_per_batch
        self.total_frames = total_frames
        self.frames_collected = 0
        self.device = torch.device(device or env.device)
        self.storing_device = torch.device(storing_device or self.device)

    @abstractmethod
    def _collect(self, max_frames: int) -> TensorTree:
        """
        Return at most max_frames, retaining any overflow for later. Decides how to
        interact with environment, when to reset and how to construct batches
        """

    def collect(self) -> TensorTree:
        """Collect one batch and count actual transitions across batch axes."""
        limit = self.frames_per_batch
        if self.total_frames is not None:
            limit = min(limit, self.total_frames - self.frames_collected)
        if limit <= 0 or self.env.is_closed:
            raise StopIteration
        batch = self._collect(limit) # saves batch given collection mechanism
        count = batch.numel() # counts transitions collected through batch dimensions
        if not 0 < count <= limit:
            raise ValueError(f"Expected between 1 and {limit} frames, got {count}")
        batch = batch.to(self.storing_device) # stores batch in storage device
        self.frames_collected += count
        return batch

    def reset(self) -> TensorTree:
        """Restart the budget, policy memory and environment."""
        self.frames_collected = 0
        if self.policy is not None:
            self.policy.reset()
        return self.env.reset()

    def __iter__(self) -> Self: # converts to Python iterator
        return self

    def __next__(self) -> TensorTree: # converts to Python iterator
        return self.collect()

    def shutdown(self) -> None:
        """Release environment resources and stop iteration."""
        if not self.env.is_closed:
            self.env.close()

    def set_seed(self, seed: int) -> int:
        """Seed the environment and its random actions."""
        return self.env.set_seed(seed)
