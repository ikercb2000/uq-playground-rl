"""Uncertainty estimation independent of decisions and learning."""

from abc import abstractmethod
from collections.abc import Sequence

from .module import ModuleBase
from .types import NestedKey, Shape, TensorTree


class UncertaintyBase(ModuleBase):
    """Describe what is uncertain, its interpretation and the method."""

    def __init__(
        self,
        in_keys: Sequence[NestedKey],
        out_keys: Sequence[NestedKey],
        *,
        target: str,
        uncertainty_type: str,
        method: str,
    ) -> None:
        super().__init__(in_keys, out_keys)
        self.target = target
        self.uncertainty_type = uncertainty_type
        self.method = method

    @abstractmethod
    def forward(self, tensordict: TensorTree) -> TensorTree:
        """Write the uncertainty representation to the declared keys."""

    def update(self, batch: TensorTree) -> None:
        """Incorporate evidence if the estimator maintains online state."""
        raise NotImplementedError("This estimator does not support online updates")

    def reset(self) -> None:
        """Clear optional estimator state."""

    def sample(self, tensordict: TensorTree, sample_shape: Shape = ()) -> TensorTree:
        """Draw samples when the representation defines a sampling law."""
        raise NotImplementedError("This estimator does not define a sampling law")
