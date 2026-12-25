# import packages
from collections.abc import Sequence
import torch
from tensordict import TensorDict, TensorDictBase

# Type declaration
type Tensor = torch.Tensor
type NestedKey = str | tuple[str, ...]
type Device = str | torch.device
type Shape = Sequence[int]
type Dim = int | tuple[int, ...]
type TensorTree = TensorDictBase
type TensorBatch = TensorDict # dictionary with batch/transition automatically indicated