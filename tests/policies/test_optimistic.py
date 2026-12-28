"""Check exploration decisions against small, known transition histories."""

import pytest
import torch
from tensordict import TensorDict

from uqrl.core import TensorSpec
from uqrl.policies.optimistic import OptimisticPolicy
from uqrl.uncertainty.estimation import DirichletTransitionEstimator

ACTION = TensorSpec(dtype=torch.long, space=(0, 1))


def test_optimistic_residual_exploration():
    policy = OptimisticPolicy(torch.tensor([[0.0, 1.0]]), ACTION,
                              DirichletTransitionEstimator(1, 2), beta=1, epsilon=0.2)
    data = TensorDict({"observation": torch.tensor(0)}, batch_size=[])
    torch.testing.assert_close(policy.get_distribution(data).probs, torch.tensor([0.1, 0.9]))


def test_counts_ignore_prior_and_respond_to_new_evidence():
    estimator = DirichletTransitionEstimator(2, 2, prior=2.5)
    q = torch.tensor([[0.2, 0.0], [0.0, 0.0]])
    policy = OptimisticPolicy(q, ACTION, estimator, beta=0.5)
    data = TensorDict({"observation": torch.tensor([[0, 1]])}, batch_size=(1, 2))
    expected = torch.tensor([[[1.0, 0.0], [0.5, 0.5]]])
    torch.testing.assert_close(policy.get_distribution(data).probs, expected)

    # Three visits reduce the first score from 0.7 to 0.45, below 0.5.
    estimator.update(
        TensorDict(
            {
                "state": torch.tensor([0, 0, 0]),
                "action": torch.tensor([0, 0, 0]),
                "next": {"state": torch.tensor([0, 1, 1])},
            },
            batch_size=[3],
        )
    )
    expected[0, 0] = torch.tensor([0.0, 1.0])
    torch.testing.assert_close(policy.get_distribution(data).probs, expected)
    assert policy(data)["action"][0, 0].item() == 1
    policy.reset()
    assert (estimator.alpha - 2.5).sum() == 3
    q[0, 0] = 0.3
    assert policy(data)["action"][0, 0].item() == 0


def test_epistemic_distinguishes_actions_with_equal_counts():
    estimator = DirichletTransitionEstimator(2, 2)
    estimator.alpha[0] = torch.tensor([[5, 1], [3, 3]])
    q = torch.zeros(2, 2)
    data = TensorDict({"observation": torch.tensor(0)}, batch_size=[])
    count = OptimisticPolicy(q, ACTION, estimator, beta=1)
    information = OptimisticPolicy(q, ACTION, estimator, beta=1, bonus="epistemic")
    torch.testing.assert_close(
        count.get_distribution(data).probs, torch.tensor([0.5, 0.5])
    )
    assert information(data)["action"].item() == 1
    # A heavily sampled, equally random transition is well understood.
    estimator.alpha[0, 1] = 1000
    assert information(data)["action"].item() == 0


def test_incompatible_estimator():
    with pytest.raises(ValueError, match="dimensions"):
        OptimisticPolicy(
            torch.zeros(2, 2), ACTION, DirichletTransitionEstimator(3, 2), beta=1
        )
