# import packages
from abc import abstractmethod
from collections.abc import Sequence
from torch.distributions import Distribution

# import modules
from .module import ModuleBase
from .specs import CompositeSpec, TensorSpec
from .types import NestedKey, Tensor, TensorTree

# policy base abstract class, from ModuleBase
class PolicyBase(ModuleBase):
    """
    Write one action or a tree of actions. The forward() method is inherited
    and decides which action to take exactly.
    """
    def __init__(
        self,
        in_keys: Sequence[NestedKey],
        action_spec: TensorSpec | CompositeSpec,
        action_key: NestedKey = "action",
        *,
        out_keys: Sequence[NestedKey] | None = None,
    ) -> None:
        paths = [action_key]
        if isinstance(action_spec, CompositeSpec):
            paths = action_spec.keys(True, True)
        super().__init__(in_keys, paths if out_keys is None else out_keys)
        self.action_spec = action_spec
        self.action_key = paths[0] if len(paths) == 1 else None

    def reset(self, mask: Tensor | None = None) -> None:
        """Clear recurrent memory for selected entries, or all if omitted."""


class ProbabilisticPolicyBase(PolicyBase):
    """
    Expose the conditional action distribution given policy inputs. The forward() method is inherited
    and decides which action to take exactly.
    """
    @abstractmethod
    def get_distribution(self, tensordict: TensorTree) -> Distribution:
        """Construct the distribution without drawing an action. """

    def log_prob(self, tensordict: TensorTree) -> Tensor:
        """Evaluate log π(a | x). Override for structured joint actions."""
        if self.action_key is None:
            raise NotImplementedError("Define log_prob for joint actions")
        return self.get_distribution(tensordict).log_prob(tensordict[self.action_key])

    def entropy(self, tensordict: TensorTree) -> Tensor:
        """Return H(π) = E[-log π(A | x)] when supported."""
        return self.get_distribution(tensordict).entropy()
