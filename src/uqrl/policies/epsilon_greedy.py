# import packages
import torch
from torch.distributions import Categorical

# import modules
from uqrl.core import (
    CompositeSpec,
    NestedKey,
    ProbabilisticPolicyBase,
    Tensor,
    TensorSpec,
    TensorTree,
)


class EpsilonGreedyPolicy(ProbabilisticPolicyBase):
    """
    Choose one discrete action from a shared table of state-action values.
    """

    def __init__(
        self,
        q_table: Tensor,
        action_spec: TensorSpec | CompositeSpec,
        epsilon: float = 0.1,
        *,
        observation_key: NestedKey = "observation",
        action_key: NestedKey = "action",
    ) -> None:
        if not isinstance(action_spec, (TensorSpec, CompositeSpec)):
            raise TypeError("action_spec must be a TensorSpec or CompositeSpec.")
        super().__init__(
            in_keys=[observation_key],
            action_key=action_key,
            action_spec=action_spec,
        )
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1].")
        if not isinstance(q_table, torch.Tensor):
            raise TypeError("q_table must be a torch.Tensor.")
        if q_table.ndim != 2 or q_table.numel() == 0:
            raise ValueError("q_table must have shape (n_states, n_actions) with positive sizes.")
        if not q_table.is_floating_point():
            raise TypeError("q_table must have a floating-point dtype.")
        if not torch.isfinite(q_table).all():
            raise ValueError("q_table must contain only finite values.")
        if self.action_key is None:
            raise ValueError("Expected exactly one action key.")
        self.n_states, self.n_actions = q_table.shape

        action = action_spec
        if isinstance(action_spec, CompositeSpec):
            action = action_spec[self.action_key]
        if action.shape or action.dtype != torch.long:
            raise TypeError("Expected a scalar torch.long action.")
        if action.space != (0, self.n_actions - 1):
            raise ValueError(f"Expected action indices from 0 to {self.n_actions - 1}.")
        if action.device != q_table.device:
            raise ValueError("action_spec and q_table must be on the same device.")

        # Share the learner's tensor so updates are visible immediately.
        self.q_table = q_table
        self.epsilon = epsilon
        self.observation_key = observation_key

    def _scores(self, states: Tensor) -> Tensor:
        """Return one score per available action for each observation."""
        return self.q_table[states]

    def get_distribution(
        self,
        tensordict: TensorTree,
    ) -> Categorical:
        """Split exploitation equally among actions tied for the highest score."""
        states = tensordict[self.observation_key]  # states from different episodes
        if states.dtype != torch.long:
            raise TypeError("states values must be Long.")
        if states.device != self.q_table.device:
            raise ValueError("states device must coincide with q_table device.")
        if (states < 0).any():
            raise ValueError("states indices cannot be negative.")
        if (states >= self.n_states).any():
            raise IndexError("states must be less than the maximum number of states.")
        if states.shape != tensordict.batch_size:
            raise ValueError("states must coincide with batch size.")

        scores = self._scores(states)
        max_values = torch.amax(scores, dim=-1, keepdim=True)
        greedy_a_mask = scores == max_values
        greedy_a_count = greedy_a_mask.sum(dim=-1, keepdim=True)
        greedy_a_probs = greedy_a_mask.to(scores.dtype) / greedy_a_count
        action_probs = (
            (1 - self.epsilon) * greedy_a_probs + self.epsilon / self.n_actions
        )

        return Categorical(probs=action_probs)

    def forward(
        self,
        tensordict: TensorTree,
    ) -> TensorTree:
        sampled_action = self.get_distribution(tensordict=tensordict).sample()
        return tensordict.set(self.action_key,sampled_action)
