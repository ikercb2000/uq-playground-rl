# future
from __future__ import annotations

# import packages
from collections.abc import Iterator, Mapping
from copy import deepcopy
from typing import Self
import torch
from tensordict import TensorDict, TensorDictBase

# import modules
from .types import Device, NestedKey, Shape, Tensor, TensorTree


class TensorSpec:
    """Describes which features inside the tensors (data) an object expects."""
    def __init__(
        self,
        shape: Shape = (),
        dtype: torch.dtype = torch.float32,
        device: Device = "cpu",
        domain: str | None = None,
        space: tuple[int | float, int | float] | None = None,
    ) -> None:
        self.shape = torch.Size(shape) # dimensions of the data (scalar, vector, matrix, etc)
        self.dtype = dtype # type of data
        self.device = torch.device(device)
        self.domain = "continuous" if dtype.is_floating_point else "discrete"
        if dtype.is_complex or domain not in (None, self.domain):
            raise ValueError("Expected a real dtype consistent with domain")
        if any(size < 0 for size in shape):
            raise ValueError("Negative event dimension")
        if space is not None:
            low, high = space # interval of possible values
            if not low <= high:
                raise ValueError("Expected low <= high")
            if self.domain == "discrete":
                if not isinstance(low, int) or not isinstance(high, int):
                    raise TypeError("Discrete bounds must be integers")
                minimum = 0 if dtype == torch.bool else torch.iinfo(dtype).min
                maximum = 1 if dtype == torch.bool else torch.iinfo(dtype).max
                if low < minimum or high > maximum:
                    raise ValueError("Bounds outside dtype range")
        self.space = space

    def rand(
        self, batch_size: Shape = (), *, generator: torch.Generator | None = None
    ) -> Tensor:
        """Sample independent events with the given batch format."""
        size = torch.Size(batch_size) + self.shape # combine dimensions obs & features in obs
        value = torch.empty(size, dtype=self.dtype, device=self.device) # empty tensor
        if self.domain == "discrete":
            low, high = self.space or (0, 1)
            return value.random_(low, high + 1, generator=generator) # with multinomial
        if self.space is None:
            return value.normal_(generator=generator) # with random Normal
        return value.uniform_(*self.space, generator=generator) # with uniform

    def zero(self, batch_size: Shape = ()) -> Tensor:
        """Allocate zeros, even if zero lies outside the space."""
        return torch.zeros(
            (*batch_size, *self.shape), dtype=self.dtype, device=self.device
        )

    def is_in(self, value: Tensor) -> bool:
        """Check storage, event dimensions and membership of a tensor against spec."""
        if not isinstance(value, torch.Tensor) or value.dtype != self.dtype:
            return False
        if value.device != self.device:
            return False
        if self.shape and value.shape[-len(self.shape) :] != self.shape:
            return False
        if self.space is None:
            return bool(torch.isfinite(value).all())
        low, high = self.space
        return bool(((low <= value) & (value <= high)).all())

    def project(self, value: Tensor) -> Tensor:
        """Convert storage and clip values while preserving batch axes."""
        if self.shape and value.shape[-len(self.shape) :] != self.shape: # check shape
            raise ValueError(f"Expected trailing dimensions {self.shape}")
        value = value.to(self.device) # move to correct device
        if value.is_floating_point():
            value = value.nan_to_num()
            if self.domain == "discrete":
                value = value.round()
        if self.space is not None:
            value = value.clamp(*self.space)
        return value.to(self.dtype)

    def clone(self) -> Self:
        """Return an independent specification."""
        return deepcopy(self) # copy features, data and object

    def to(self, device: Device) -> Self:
        """Return a copy on the requested device."""
        result = self.clone()
        result.device = torch.device(device) # change device
        return result

    def expand(self, *shape: int) -> Self:
        """Broadcast the event to a target shape as in Tensor.expand."""
        result = self.clone()
        result.shape = torch.empty(self.shape, device="meta").expand(*shape).shape
        return result # expand shape


class CompositeSpec:
    """Describes a composition of TensorSpecs."""
    def __init__(
        self,
        specs: Mapping[NestedKey, TensorSpec | CompositeSpec] | None = None,
        *,
        shape: Shape = (),
        device: Device = "cpu",
    ) -> None:
        self.shape = torch.Size(shape)
        self.device = torch.device(device)
        self._specs: dict[str, TensorSpec | CompositeSpec] = {} # empty dict with TensorSpecs
        for key, spec in (specs or {}).items():
            self.set(key, spec) # insert TensorSpec or others to each key

    def set(self, key: NestedKey, spec: TensorSpec | CompositeSpec) -> Self:
        """Insert a specification, preserving existing sibling keys."""
        path = (key,) if isinstance(key, str) else key # create key tuple if str
        if not path or not all(isinstance(part, str) and part for part in path):
            raise KeyError(key) # every path must be non-empty str
        node = self # start tree from self
        for part in path[:-1]: # all paths except last
            # seeks or creates the key
            child = node._specs.setdefault(part, CompositeSpec(device=self.device))
            if not isinstance(child, CompositeSpec):
                raise KeyError(f"{part} is already a leaf")
            node = child # makes it a child stemming from self, then starts again from new
        node._specs[path[-1]] = (
            spec if spec.device == self.device else spec.to(self.device)
        ) # finally, insert last part as a leaf in the tree
        return self

    def get(self, key: NestedKey, default=None) -> TensorSpec | CompositeSpec | None:
        """Look up a nested key, returning default when absent."""
        node = self
        for part in (key,) if isinstance(key, str) else key:
            if not isinstance(node, CompositeSpec) or part not in node._specs:
                return default
            node = node._specs[part]
        return node # return spec or default

    def __getitem__(self, key: NestedKey) -> TensorSpec | CompositeSpec:
        spec = self.get(key)
        if spec is None:
            raise KeyError(key)
        return spec # same but without default, just error

    def items(
        self, include_nested: bool = False, leaves_only: bool = False
    ) -> Iterator[tuple[NestedKey, TensorSpec | CompositeSpec]]:
        """Iterate in insertion order, optionally descending into groups."""
        for key, spec in self._specs.items():
            if isinstance(spec, CompositeSpec):
                if not leaves_only: # run only final levels of nested levels (leafs)
                    yield key, spec
                if include_nested: # run every level (inside nested specifications)
                    for subkey, child in spec.items(True, leaves_only):
                        suffix = (subkey,) if isinstance(subkey, str) else subkey
                        yield (key, *suffix), child
            else:
                yield key, spec

    def keys(
        self, include_nested: bool = False, leaves_only: bool = False
    ) -> list[NestedKey]: # create list of keys
        """List keys with the same traversal rules as items."""
        return [key for key, _ in self.items(include_nested, leaves_only)]

    def rand(
        self, batch_size: Shape = (), *, generator: torch.Generator | None = None
    ) -> TensorDict:
        """Sample a TensorDict, retaining group-specific batch dimensions."""
        batch = torch.Size(batch_size) + self.shape
        data = {k: v.rand(batch, generator=generator) for k, v in self.items()}
        return TensorDict(data, batch_size=batch, device=self.device)

    def zero(self, batch_size: Shape = ()) -> TensorDict:
        """Allocate a matching tree of zeros."""
        batch = torch.Size(batch_size) + self.shape
        data = {k: v.zero(batch) for k, v in self.items()}
        return TensorDict(data, batch_size=batch, device=self.device)

    def is_in(self, value: TensorTree) -> bool:
        """Check required entries while allowing unrelated data."""
        if not isinstance(value, TensorDictBase):
            return False
        if self.shape and value.batch_size[-len(self.shape) :] != self.shape:
            return False
        for key, spec in self.items():
            entry = value.get(key, None)
            if not spec.is_in(entry):
                return False
            if entry.shape != value.batch_size + spec.shape:
                return False
        return True

    def project(self, value: TensorTree) -> TensorTree:
        """Project specified entries in a copy and retain extra keys."""
        result = value.clone().to(self.device)
        for key, spec in self.items():
            result.set(key, spec.project(result[key]))
        return result

    def clone(self) -> Self:
        """Copy the entire tree."""
        return deepcopy(self)

    def to(self, device: Device) -> Self:
        """Move all specifications into a new tree."""
        data = {k: v.to(device) for k, v in self.items()}
        return type(self)(data, shape=self.shape, device=device)

    def expand(self, *shape: int) -> Self:
        """Broadcast the local batch shape, leaving event shapes intact."""
        result = self.clone()
        result.shape = torch.empty(self.shape, device="meta").expand(*shape).shape
        return result
