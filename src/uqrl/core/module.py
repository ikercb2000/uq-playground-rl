# import packages
from abc import ABC, abstractmethod
from collections.abc import Sequence
from tensordict.nn import TensorDictModuleBase

# import modules
from .types import NestedKey, TensorTree

# module base abstract class
class ModuleBase(TensorDictModuleBase, ABC):
    """Receives a TensorDict, does something and returns TensorDict with results 
    embedded. Hence, goal is to do a transformation or computation instead of learning
    from experiences.
    """
    def __init__(
        self,
        in_keys: Sequence[NestedKey] | None = None, # what needs the module to read
        out_keys: Sequence[NestedKey] | None = None, # what things it outputs
    ) -> None:
        super().__init__() # initialise TensorDictModuleBase, mantaining params, train, etc
        if in_keys is not None:
            self.in_keys = list(in_keys)
        if out_keys is not None:
            self.out_keys = list(out_keys)

    @abstractmethod
    def forward(self, tensordict: TensorTree) -> TensorTree:
        """Read input entries and return a tree containing the outputs."""
