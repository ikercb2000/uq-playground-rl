# import packages
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any
import torch

# import modules
from .types import Device, NestedKey, TensorTree

# algorithm base abstract class
class AlgorithmBase(ABC):
    """Track successful learning updates without requiring an optimizer. Tries to
    learn from experiences.
    """

    def __init__(self, in_keys: Sequence[NestedKey], device: Device = "cpu") -> None:
        self.in_keys = list(in_keys) # transform keys for TensorTree to list
        self.device = torch.device(device) # choose memory where tensor is
        self.update_count = 0

    def update(self, batch: TensorTree) -> TensorTree | None:
        """Validate required keys, learn once and return optional metrics."""
        for key in self.in_keys:
            if batch.get(key, None) is None: # if we cannot get key, then error
                raise KeyError(key)
        metrics = self._update(batch) # learn with batch
        self.update_count += 1
        return metrics

    @abstractmethod
    def _update(self, batch: TensorTree) -> TensorTree | None:
        """Apply one learning rule to a batch of experience. For the
        implementation of the algorithm to decide."""

    def state_dict(self) -> dict[str, Any]:
        """Return persistent learning state."""
        return {"update_count": self.update_count} # save state for checkpoint

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore learning progress on the current device."""
        self.update_count = state_dict["update_count"] # get info from saved state
