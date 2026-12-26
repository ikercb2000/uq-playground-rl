# import packages
from math import isfinite

import torch

# import modules
from uqrl.core import Device, NestedKey, Shape, Tensor, TensorTree, UncertaintyBase
from uqrl.uncertainty.measures._dirichlet import posterior


# class Dirichlet transition estimator learner
class DirichletTransitionEstimator(UncertaintyBase):
    """Learn a Dirichlet posterior for each discrete state-action pair."""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        *,
        prior: float = 1.0,
        device: Device = "cpu",
        state_key: NestedKey = "state",
        action_key: NestedKey = "action",
        next_state_key: NestedKey = ("next", "state"),
        alpha_key: NestedKey = ("uncertainty", "alpha"),
        sample_key: NestedKey = ("uncertainty", "samples"),
    ) -> None:
        super().__init__(
            in_keys=[state_key, action_key],
            out_keys=[alpha_key],
            target="transition_probabilities",
            uncertainty_type="epistemic",
            method="dirichlet",
        )
        for name, size in (("n_states", n_states), ("n_actions", n_actions)):
            if isinstance(size, bool) or not isinstance(size, int):
                raise TypeError(f"{name} must be an integer.")
            if size < 1:
                raise ValueError(f"{name} must be positive.")
        if isinstance(prior, bool) or not isinstance(prior, (int, float)):
            raise TypeError("prior must be a real number.")
        if prior <= 0 or not isfinite(prior * n_states):
            raise ValueError("prior must be positive with finite total concentration.")

        self.n_states = n_states
        self.n_actions = n_actions
        self.state_key = state_key
        self.action_key = action_key
        self.next_state_key = next_state_key
        self.alpha_key = alpha_key
        self.sample_key = sample_key

        # Buffers follow .to() and state_dict() without requiring an optimizer.
        dtype = torch.float32 if torch.device(device).type == "mps" else torch.float64
        self.register_buffer("_prior", torch.tensor(prior, dtype=dtype, device=device))
        alpha = torch.full(
            (n_states, n_actions, n_states), prior, dtype=dtype, device=device
        )
        self.register_buffer("alpha", alpha)

    @property
    def device(self) -> torch.device:
        """Current device of the posterior table."""
        return self.alpha.device

    @property
    def prior(self) -> float:
        """Initial concentration per possible successor."""
        return self._prior.item()

    def _index(self, data: TensorTree, key: NestedKey, size: int) -> Tensor:
        """Validate one discrete index per batch entry."""
        index = data[key]
        if not isinstance(index, torch.Tensor) or index.dtype != torch.long:
            raise TypeError(f"{key} must be a torch.long tensor.")
        if index.shape != data.batch_size:
            raise ValueError(f"Expected one scalar per batch entry for {key}.")
        if index.device != self.device:
            raise ValueError(f"{key} must be on {self.device}.")
        if ((index < 0) | (index >= size)).any():
            raise IndexError(f"{key} must be in [0, {size}).")
        return index

    def _concentrations(self, data: TensorTree) -> Tensor:
        states = self._index(data, self.state_key, self.n_states)
        actions = self._index(data, self.action_key, self.n_actions)
        return self.alpha[states, actions]

    @torch.no_grad()
    def update(self, batch: TensorTree) -> None:
        """Count every observed transition, including terminal transitions."""
        states = self._index(batch, self.state_key, self.n_states)
        actions = self._index(batch, self.action_key, self.n_actions)
        next_states = self._index(batch, self.next_state_key, self.n_states)

        # Repeated transitions in the same batch must each add one count.
        indices = tuple(index.reshape(-1) for index in (states, actions, next_states))
        counts = torch.ones_like(indices[0], dtype=self.alpha.dtype)
        self.alpha.index_put_(indices, counts, accumulate=True)

    def forward(self, tensordict: TensorTree) -> TensorTree:
        """Write a snapshot of the requested concentrations without learning."""
        return tensordict.set(self.alpha_key, self._concentrations(tensordict).clone())

    @torch.no_grad()
    def reset(self) -> None:
        """Discard all evidence and restore the prior for a new experiment."""
        self.alpha.fill_(self._prior)

    def sample(self, tensordict: TensorTree, sample_shape: Shape = ()) -> TensorTree:
        """Draw probability vectors shaped (*batch_size, *sample_shape, n_states)."""
        distribution = posterior(self._concentrations(tensordict))
        draws = distribution.sample(torch.Size(sample_shape))
        # PyTorch prepends sample axes. TensorDict requires batch axes first.
        sample_axes = range(len(sample_shape))
        batch_dims = len(tensordict.batch_size)
        draws = draws.movedim(
            tuple(sample_axes), tuple(batch_dims + i for i in sample_axes)
        )
        return tensordict.set(self.sample_key, draws)
