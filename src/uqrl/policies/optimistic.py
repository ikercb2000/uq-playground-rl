"""Explore tabular actions using evidence from the transition posterior."""

from math import isfinite
from typing import Literal

from uqrl.core import CompositeSpec, NestedKey, Tensor, TensorSpec
from uqrl.uncertainty.decomposition import entropy_decomposition
from uqrl.uncertainty.estimation import DirichletTransitionEstimator

from .epsilon_greedy import EpsilonGreedyPolicy


class OptimisticPolicy(EpsilonGreedyPolicy):
    """Apply epsilon-greedy exploration to Q(s, a) + beta * u(s, a).

    Parameters
    ----------
    q_table : Tensor
        Shared state-action values of shape (n_states, n_actions).
    action_spec : TensorSpec or CompositeSpec
        Specification of a single discrete action.
    estimator : DirichletTransitionEstimator
        Shared transition posterior updated by the trainer. Observations must
        index the same states as the estimator.
    beta : float
        Non-negative weight of the exploration bonus.
    epsilon : float
        Probability of choosing uniformly among all actions during training.
    bonus : {"count", "epistemic"}
        Use 1 / sqrt(1 + N(s, a)) or the expected information gain in nats
        about the transition probabilities from observing one more successor.
    observation_key, action_key : NestedKey
        Input and output keys of the policy.
    """

    def __init__(
        self,
        q_table: Tensor,
        action_spec: TensorSpec | CompositeSpec,
        estimator: DirichletTransitionEstimator,
        *,
        beta: float,
        epsilon: float = 0.0,
        bonus: Literal["count", "epistemic"] = "count",
        observation_key: NestedKey = "observation",
        action_key: NestedKey = "action",
    ) -> None:
        super().__init__(
            q_table,
            action_spec,
            epsilon=epsilon,
            observation_key=observation_key,
            action_key=action_key,
        )
        if not isinstance(estimator, DirichletTransitionEstimator):
            raise TypeError("Expected a DirichletTransitionEstimator.")
        if (estimator.n_states, estimator.n_actions) != q_table.shape:
            raise ValueError("Estimator dimensions must match q_table.")
        if estimator.device != q_table.device:
            raise ValueError("Estimator and q_table must share a device.")
        if type(beta) not in (int, float) or not isfinite(beta) or beta < 0:
            raise ValueError("beta must be finite and non-negative.")
        if bonus not in ("count", "epistemic"):
            raise ValueError("Expected a count or epistemic bonus.")
        self.estimator = estimator
        self.beta = beta
        self.bonus = bonus

    def _scores(self, states: Tensor) -> Tensor:
        # Compare all actions before observing the next state.
        alpha = self.estimator.alpha[states]
        if self.bonus == "count":
            # Remove prior evidence from every possible successor.
            visits = (alpha - self.estimator.prior).sum(dim=-1).round()
            uncertainty = (1 + visits).rsqrt()
        else:
            uncertainty = entropy_decomposition(alpha)["epistemic"]
        return self.q_table[states] + self.beta * uncertainty.to(self.q_table.dtype)
